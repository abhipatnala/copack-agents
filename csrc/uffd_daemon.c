#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/userfaultfd.h>
#endif

#include "io_gate_shm.h"

/*
 * uffd_daemon: Layered O_DIRECT userfaultfd pager for Firecracker microVMs.
 *
 * Serves guest demand faults from:
 *   - Shared read-only base snapshot: mem.golden (O_DIRECT)
 *   - Sparse per-agent read-write delta: mem.delta (O_DIRECT)
 *   - 1-bit-per-page dirty bitmap: dirty.bm (0 = golden, 1 = delta)
 *
 * v2.1 Intelligent Optimizations (opt-in via flags, disabled in pure v2 mode):
 *   --cluster-kb N     Adaptive same-layer fault coalescing (4..256 KiB) to
 *                      amortize QD=1 random NVMe latency (~121 us).
 *   --prefetch-hot F   Demand-first background hot-set prefetching using a
 *                      persisted hot.bm bitmap, yielding immediately whenever
 *                      the 64-byte NVMe I/O gate signals active vLLM KV reads.
 *   --zero-fastpath    Use UFFDIO_ZEROPAGE for out-of-range/unallocated pages.
 */

#define PAGE_SIZE_4K     4096ULL
#define MAX_REGIONS      32
#define MAX_CLUSTER_KB   256
#define PREFETCH_RUN_KB  64

typedef struct {
    uint64_t base_host_virt_addr;
    uint64_t size;
    uint64_t offset;
    uint64_t page_size;
} fc_mem_region_t;

typedef struct {
    uint64_t demand_faults;
    uint64_t golden_pages;
    uint64_t delta_pages;
    uint64_t zero_pages;
    uint64_t coalesced_extra_pages;
    uint64_t prefetch_pages;
    uint64_t io_gate_yields;
    uint64_t eexist_races;
    uint64_t read_bytes;
} pager_stats_t;

static volatile sig_atomic_t g_stop = 0;
static uint64_t g_bad_page = UINT64_MAX; /* page index of the last fatal error */

static void handle_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static inline bool bm_test(const uint8_t *bm, uint64_t n_pages, uint64_t idx) {
    if (!bm || idx >= n_pages) return false;
    return (bm[idx >> 3] & (uint8_t)(1U << (idx & 7U))) != 0;
}

static inline void bm_set(uint8_t *bm, uint64_t n_pages, uint64_t idx) {
    if (!bm || idx >= n_pages) return;
    bm[idx >> 3] |= (uint8_t)(1U << (idx & 7U));
}

static int parse_u64_field(const char *obj_start, const char *obj_end,
                           const char *key, uint64_t *out) {
    char pat[64];
    int n = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (n <= 0 || (size_t)n >= sizeof(pat)) return -1;

    const char *p = obj_start;
    while (p < obj_end) {
        const char *hit = strstr(p, pat);
        if (!hit || hit >= obj_end) return -1;
        const char *q = hit + n;
        while (q < obj_end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
        if (q < obj_end && *q == ':') {
            q++;
            while (q < obj_end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
            if (q >= obj_end) return -1;
            char *endp = NULL;
            unsigned long long val = strtoull(q, &endp, 10);
            if (endp == q) return -1;
            *out = (uint64_t)val;
            return 0;
        }
        p = hit + 1;
    }
    return -1;
}

static int parse_fc_regions(const char *json, fc_mem_region_t *regions, int max_regions) {
    int count = 0;
    const char *p = json;
    while (*p && count < max_regions) {
        const char *open = strchr(p, '{');
        if (!open) break;
        const char *close = strchr(open, '}');
        if (!close) return -1;

        fc_mem_region_t r;
        memset(&r, 0, sizeof(r));
        if (parse_u64_field(open, close, "base_host_virt_addr", &r.base_host_virt_addr) != 0)
            return -1;
        if (parse_u64_field(open, close, "size", &r.size) != 0)
            return -1;
        if (parse_u64_field(open, close, "offset", &r.offset) != 0)
            return -1;
        if (parse_u64_field(open, close, "page_size", &r.page_size) != 0)
            r.page_size = PAGE_SIZE_4K;

        if (r.size == 0 || (r.base_host_virt_addr & (PAGE_SIZE_4K - 1)) != 0 ||
            (r.size & (PAGE_SIZE_4K - 1)) != 0 || (r.offset & (PAGE_SIZE_4K - 1)) != 0) {
            return -1;
        }
        regions[count++] = r;
        p = close + 1;
    }
    return count;
}

static int recv_uffd_and_regions(int conn_fd, int *out_uffd,
                                 fc_mem_region_t *regions, int max_regions) {
    char buf[16384];
    struct iovec iov = { .iov_base = buf, .iov_len = sizeof(buf) - 1 };
    union {
        char buf[CMSG_SPACE(sizeof(int))];
        struct cmsghdr align;
    } u;

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = u.buf;
    msg.msg_controllen = sizeof(u.buf);

    ssize_t n;
    do {
        n = recvmsg(conn_fd, &msg, 0);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) {
        perror("recvmsg");
        return -1;
    }
    buf[n] = '\0';

    int uffd = -1;
    for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg); cmsg != NULL;
         cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
            memcpy(&uffd, CMSG_DATA(cmsg), sizeof(int));
            break;
        }
    }
    if (uffd < 0) {
        fprintf(stderr, "uffd_daemon: missing SCM_RIGHTS uffd fd\n");
        return -1;
    }

    int nreg = parse_fc_regions(buf, regions, max_regions);
    if (nreg <= 0) {
        fprintf(stderr, "uffd_daemon: failed to parse regions JSON: %s\n", buf);
        close(uffd);
        return -1;
    }
    *out_uffd = uffd;
    return nreg;
}

static int find_region_for_addr(const fc_mem_region_t *regions, int nreg, uint64_t addr) {
    for (int i = 0; i < nreg; i++) {
        if (addr >= regions[i].base_host_virt_addr &&
            addr < regions[i].base_host_virt_addr + regions[i].size) {
            return i;
        }
    }
    return -1;
}

static int find_region_for_offset(const fc_mem_region_t *regions, int nreg, uint64_t off) {
    for (int i = 0; i < nreg; i++) {
        if (off >= regions[i].offset && off < regions[i].offset + regions[i].size) {
            return i;
        }
    }
    return -1;
}

/* Exit codes: 0 clean stop, 1 setup error, 3 snapshot integrity error (the
 * snapshot must not be served), 4 read error, 5 userfaultfd error. */
#define EXIT_INTEGRITY 3
#define EXIT_READ_ERR  4
#define EXIT_UFFD_ERR  5
#define READ_RETRIES   3

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t g_gate_stale_ns = 120ULL * 1000000000ULL;

static bool io_gate_busy(const coloc_io_gate_t *gate) {
    if (!gate) return false;
    if (__atomic_load_n(&gate->active_kv_reads, __ATOMIC_ACQUIRE) <= 0) return false;
    /* Same rule as NVMeIOGate.yield_if_kv_busy(): a holder that last entered
     * more than the stale timeout ago is treated as crashed. */
    if (g_gate_stale_ns > 0) {
        uint64_t last = __atomic_load_n(&gate->last_kv_ns, __ATOMIC_RELAXED);
        uint64_t now = now_ns();
        if (last > 0 && now > last && (now - last) > g_gate_stale_ns) return false;
    }
    return true;
}

static inline bool page_is_zero(const uint8_t *p) {
    uint64_t first;
    memcpy(&first, p, sizeof(first));
    return first == 0 && memcmp(p, p + sizeof(first), PAGE_SIZE_4K - sizeof(first)) == 0;
}

/* True when [off, off + 4 KiB) of the delta holds no data (a hole or past EOF).
 * A filesystem without SEEK_DATA reports the whole file as data. */
static bool delta_page_is_hole(int fd, uint64_t off) {
#ifdef SEEK_DATA
    off_t d = lseek(fd, (off_t)off, SEEK_DATA);
    if (d < 0) return errno == ENXIO;
    return (uint64_t)d >= off + PAGE_SIZE_4K;
#else
    (void)fd;
    (void)off;
    return false;
#endif
}

/* Walk every run of set bits and require data behind all of it.
 * Returns the first bad page index, or UINT64_MAX when the delta is sound. */
static uint64_t first_hole_behind_bit(int delta_fd, uint64_t delta_size,
                                      const uint8_t *bm, uint64_t total_pages) {
    uint64_t data_end = 0; /* [.., data_end) is known to be data */
    for (uint64_t p = 0; p < total_pages; p++) {
        if ((p & 7U) == 0 && bm[p >> 3] == 0) {
            p += 7;
            continue;
        }
        if ((bm[p >> 3] & (uint8_t)(1U << (p & 7U))) == 0) continue;
        uint64_t off = p * PAGE_SIZE_4K;
        if (delta_fd < 0 || off + PAGE_SIZE_4K > delta_size) return p;
        if (off + PAGE_SIZE_4K <= data_end) continue;
#ifdef SEEK_DATA
        off_t d = lseek(delta_fd, (off_t)off, SEEK_DATA);
        if (d < 0) {
            if (errno == ENXIO) return p;
            return UINT64_MAX; /* SEEK_DATA unsupported here: cannot check */
        }
        if ((uint64_t)d != off) return p;
        off_t h = lseek(delta_fd, (off_t)off, SEEK_HOLE);
        if (h < 0) return UINT64_MAX;
        if ((uint64_t)h < off + PAGE_SIZE_4K) return p;
        data_end = (uint64_t)h;
#endif
    }
    return UINT64_MAX;
}

static ssize_t pread_full_aligned(int fd, void *buf, size_t len, uint64_t off) {
    size_t done = 0;
    int tries = 0;
    while (done < len) {
        ssize_t r = pread(fd, (uint8_t *)buf + done, len - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == EIO && ++tries < READ_RETRIES) continue;
            return -1;
        }
        if (r == 0) {
            /* EOF on sparse delta file -> zero-fill remaining tail */
            memset((uint8_t *)buf + done, 0, len - done);
            break;
        }
        done += (size_t)r;
    }
    return (ssize_t)done;
}

#ifdef __linux__
static int copy_range_to_guest(int uffd, int golden_fd, int delta_fd,
                               uint64_t golden_size, uint64_t delta_size,
                               uint64_t dst_addr, uint64_t file_off,
                               uint64_t n_pages, bool from_delta,
                               void *io_buf, bool zero_fastpath,
                               pager_stats_t *stats) {
    size_t len = (size_t)(n_pages * PAGE_SIZE_4K);
    uint64_t src_size = from_delta ? delta_size : golden_size;

    if (from_delta && (delta_fd < 0 || file_off + len > src_size)) {
        /* A set bit that points past the end of the delta: never serve zeros. */
        g_bad_page = file_off / PAGE_SIZE_4K;
        return -3;
    }

    if (zero_fastpath && file_off >= src_size) {
        struct uffdio_zeropage zp;
        memset(&zp, 0, sizeof(zp));
        zp.range.start = dst_addr;
        zp.range.len = len;
        zp.mode = 0;
        if (ioctl(uffd, UFFDIO_ZEROPAGE, &zp) == 0) {
            stats->zero_pages += n_pages;
            return 0;
        }
        if (errno == EEXIST) {
            stats->eexist_races++;
            return 1;
        }
        /* Fall through to zeroed UFFDIO_COPY if zeropage unsupported */
        memset(io_buf, 0, len);
    } else {
        int fd = from_delta ? delta_fd : golden_fd;
        if (fd < 0 || file_off >= src_size) {
            memset(io_buf, 0, len);
        } else {
            ssize_t r = pread_full_aligned(fd, io_buf, len, file_off);
            if (r < 0) {
                perror("pread");
                g_bad_page = file_off / PAGE_SIZE_4K;
                return -4;
            }
            stats->read_bytes += (uint64_t)r;
            if (from_delta) {
                /* A real zero page is stored as data. An all-zero read that
                 * comes from a hole means the bitmap points at nothing. */
                for (uint64_t k = 0; k < n_pages; k++) {
                    if (page_is_zero((const uint8_t *)io_buf + k * PAGE_SIZE_4K) &&
                        delta_page_is_hole(fd, file_off + k * PAGE_SIZE_4K)) {
                        g_bad_page = file_off / PAGE_SIZE_4K + k;
                        return -3;
                    }
                }
            }
        }
    }

    struct uffdio_copy cp;
    memset(&cp, 0, sizeof(cp));
    cp.dst = dst_addr;
    cp.src = (uint64_t)(uintptr_t)io_buf;
    cp.len = len;
    cp.mode = 0;
    if (ioctl(uffd, UFFDIO_COPY, &cp) < 0) {
        if (errno == EEXIST) {
            stats->eexist_races++;
            return 1;
        }
        if (errno == ENOENT || errno == ESRCH || errno == EAGAIN) {
            return -2; /* VM exiting */
        }
        perror("UFFDIO_COPY");
        return -1;
    }

    if (from_delta) {
        stats->delta_pages += n_pages;
    } else {
        stats->golden_pages += n_pages;
    }
    return 0;
}
#endif

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --sock PATH --golden PATH --delta PATH --bitmap PATH\n"
            "          [--io-gate PATH] [--hot-bitmap PATH] [--cluster-kb N]\n"
            "          [--prefetch-hot] [--zero-fastpath] [--stats-out PATH]\n"
            "          [--verify-holes] [--gate-stale-ms N]\n",
            prog);
}

int main(int argc, char **argv) {
    const char *sock_path = NULL;
    const char *golden_path = NULL;
    const char *delta_path = NULL;
    const char *bitmap_path = NULL;
    const char *io_gate_path = NULL;
    const char *hot_bm_path = NULL;
    const char *stats_out_path = NULL;
    int cluster_kb = 4;
    bool prefetch_hot = false;
    bool zero_fastpath = false;
    bool verify_holes = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--sock") == 0 && i + 1 < argc) {
            sock_path = argv[++i];
        } else if (strcmp(argv[i], "--golden") == 0 && i + 1 < argc) {
            golden_path = argv[++i];
        } else if (strcmp(argv[i], "--delta") == 0 && i + 1 < argc) {
            delta_path = argv[++i];
        } else if (strcmp(argv[i], "--bitmap") == 0 && i + 1 < argc) {
            bitmap_path = argv[++i];
        } else if (strcmp(argv[i], "--io-gate") == 0 && i + 1 < argc) {
            io_gate_path = argv[++i];
        } else if (strcmp(argv[i], "--hot-bitmap") == 0 && i + 1 < argc) {
            hot_bm_path = argv[++i];
        } else if (strcmp(argv[i], "--stats-out") == 0 && i + 1 < argc) {
            stats_out_path = argv[++i];
        } else if (strcmp(argv[i], "--cluster-kb") == 0 && i + 1 < argc) {
            cluster_kb = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--prefetch-hot") == 0) {
            prefetch_hot = true;
        } else if (strcmp(argv[i], "--zero-fastpath") == 0) {
            zero_fastpath = true;
        } else if (strcmp(argv[i], "--verify-holes") == 0) {
            verify_holes = true;
        } else if (strcmp(argv[i], "--gate-stale-ms") == 0 && i + 1 < argc) {
            long ms = strtol(argv[++i], NULL, 10);
            g_gate_stale_ns = (ms > 0) ? (uint64_t)ms * 1000000ULL : 0;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    if (!sock_path || !golden_path || !delta_path || !bitmap_path) {
        usage(argv[0]);
        return 2;
    }
    if (cluster_kb < 4) cluster_kb = 4;
    if (cluster_kb > MAX_CLUSTER_KB) cluster_kb = MAX_CLUSTER_KB;
    uint64_t cluster_pages = (uint64_t)(cluster_kb / 4);
    if (cluster_pages == 0) cluster_pages = 1;

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_signal;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

#ifndef __linux__
    (void)io_gate_path;
    (void)hot_bm_path;
    (void)stats_out_path;
    (void)prefetch_hot;
    (void)zero_fastpath;
    (void)verify_holes;
    (void)now_ns;
    (void)io_gate_busy;
    (void)page_is_zero;
    (void)delta_page_is_hole;
    (void)first_hole_behind_bit;
    (void)cluster_pages;
    (void)bm_test;
    (void)bm_set;
    (void)recv_uffd_and_regions;
    (void)find_region_for_addr;
    (void)find_region_for_offset;
    (void)pread_full_aligned;
    fprintf(stderr, "uffd_daemon requires Linux userfaultfd\n");
    return 1;
#else
    int golden_fd = open(golden_path, O_RDONLY | O_DIRECT | O_NOFOLLOW);
    if (golden_fd < 0) {
        /* Fallback without O_DIRECT (e.g. tmpfs testing) */
        golden_fd = open(golden_path, O_RDONLY | O_NOFOLLOW);
        if (golden_fd < 0) {
            perror("open golden");
            return 1;
        }
    }
    struct stat gst;
    if (fstat(golden_fd, &gst) != 0) {
        perror("fstat golden");
        return 1;
    }
    uint64_t golden_size = (uint64_t)gst.st_size;
    uint64_t total_pages = (golden_size + PAGE_SIZE_4K - 1) / PAGE_SIZE_4K;
    size_t bm_bytes = (size_t)((total_pages + 7) / 8);

    int delta_fd = open(delta_path, O_RDONLY | O_DIRECT | O_NOFOLLOW);
    if (delta_fd < 0) {
        delta_fd = open(delta_path, O_RDONLY | O_NOFOLLOW);
    }
    uint64_t delta_size = 0;
    if (delta_fd >= 0) {
        struct stat dst;
        if (fstat(delta_fd, &dst) == 0) {
            delta_size = (uint64_t)dst.st_size;
        }
    }

    /* Hold a shared lock on the delta for as long as it is served. merge_diff
     * takes the exclusive lock, so no merge can rewrite pages under a running
     * pager, and the pager cannot start while a merge is still running. */
    if (delta_fd >= 0 && flock(delta_fd, LOCK_SH | LOCK_NB) != 0) {
        fprintf(stderr, "uffd_daemon: REFUSE %s: a merge is still running on the delta\n", delta_path);
        return EXIT_INTEGRITY;
    }

    /* A committed but unfinished merge (<delta>.redo) means the delta, the
     * bitmap and the vmstate may belong to different generations. Refuse. */
    char redo_path[1200];
    struct stat rst;
    if (snprintf(redo_path, sizeof(redo_path), "%s.redo", delta_path) < (int)sizeof(redo_path) &&
        lstat(redo_path, &rst) == 0) {
        fprintf(stderr,
                "uffd_daemon: REFUSE %s: unfinished merge journal %s; run merge_diff --recover first\n",
                delta_path, redo_path);
        return EXIT_INTEGRITY;
    }

    int bm_fd = open(bitmap_path, O_RDONLY | O_NOFOLLOW);
    uint8_t *dirty_bm = NULL;
    if (bm_fd >= 0) {
        struct stat bst;
        if (fstat(bm_fd, &bst) == 0 && (size_t)bst.st_size >= bm_bytes && bm_bytes > 0) {
            void *p = mmap(NULL, bm_bytes, PROT_READ, MAP_SHARED, bm_fd, 0);
            if (p != MAP_FAILED) dirty_bm = (uint8_t *)p;
        }
    }
    if (dirty_bm == NULL && bm_bytes > 0) {
        /* Without the bitmap every page would be served from golden. */
        fprintf(stderr, "uffd_daemon: REFUSE %s: dirty bitmap %s is missing or too short\n",
                delta_path, bitmap_path);
        return EXIT_INTEGRITY;
    }
    if (dirty_bm != NULL) {
        /* Always: no set bit may point past the end of the delta (O(bitmap)). */
        uint64_t hi = UINT64_MAX;
        for (size_t b = bm_bytes; b-- > 0;) {
            if (dirty_bm[b] != 0) {
                for (int bit = 7; bit >= 0; bit--) {
                    if (dirty_bm[b] & (uint8_t)(1U << bit)) {
                        hi = (uint64_t)b * 8ULL + (uint64_t)bit;
                        break;
                    }
                }
                break;
            }
        }
        uint64_t bad = UINT64_MAX;
        if (hi != UINT64_MAX && hi < total_pages &&
            (delta_fd < 0 || (hi + 1) * PAGE_SIZE_4K > delta_size)) {
            bad = hi;
        } else if (verify_holes) {
            bad = first_hole_behind_bit(delta_fd, delta_size, dirty_bm, total_pages);
        }
        if (bad != UINT64_MAX) {
            fprintf(stderr,
                    "uffd_daemon: REFUSE %s: page %" PRIu64 " is marked dirty in %s but the delta holds "
                    "no data there\n",
                    delta_path, bad, bitmap_path);
            return EXIT_INTEGRITY;
        }
    }

    /* Optional hot working-set bitmap: copy previous turn's hot pages for prefetch,
     * and record this turn's actual faults into cur_hot_bm for next restore. */
    uint8_t *prev_hot_bm = NULL;
    uint8_t *cur_hot_bm = NULL;
    int hot_fd = -1;
    if (hot_bm_path && bm_bytes > 0) {
        hot_fd = open(hot_bm_path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
        if (hot_fd >= 0) {
            struct stat hst;
            if (fstat(hot_fd, &hst) == 0) {
                if ((size_t)hst.st_size >= bm_bytes) {
                    prev_hot_bm = (uint8_t *)calloc(1, bm_bytes);
                    if (prev_hot_bm) {
                        ssize_t rr = pread(hot_fd, prev_hot_bm, bm_bytes, 0);
                        if (rr < 0) {
                            free(prev_hot_bm);
                            prev_hot_bm = NULL;
                        }
                    }
                }
                if (ftruncate(hot_fd, (off_t)bm_bytes) == 0) {
                    void *hp = mmap(NULL, bm_bytes, PROT_READ | PROT_WRITE,
                                    MAP_SHARED, hot_fd, 0);
                    if (hp != MAP_FAILED) {
                        cur_hot_bm = (uint8_t *)hp;
                        /* Keep previous hot bits only via prev_hot_bm; reset cur for fresh turn */
                        memset(cur_hot_bm, 0, bm_bytes);
                    }
                }
            }
        }
    }

    uint8_t *served_bm = (uint8_t *)calloc(1, bm_bytes > 0 ? bm_bytes : 1);
    if (!served_bm) {
        perror("calloc served_bm");
        return 1;
    }

    /* Optional 64-byte NVMe I/O gate */
    coloc_io_gate_t *io_gate = NULL;
    int gate_fd = -1;
    if (io_gate_path) {
        gate_fd = open(io_gate_path, O_RDWR | O_NOFOLLOW);
        if (gate_fd >= 0) {
            void *gp = mmap(NULL, COLOC_IO_GATE_SIZE, PROT_READ | PROT_WRITE,
                            MAP_SHARED, gate_fd, 0);
            if (gp != MAP_FAILED) {
                coloc_io_gate_t *g = (coloc_io_gate_t *)gp;
                if (g->magic == COLOC_IO_GATE_MAGIC) {
                    io_gate = g;
                } else {
                    munmap(gp, COLOC_IO_GATE_SIZE);
                }
            }
        }
    }

    size_t io_buf_bytes = (size_t)MAX_CLUSTER_KB * 1024ULL;
    void *io_buf = NULL;
    if (posix_memalign(&io_buf, PAGE_SIZE_4K, io_buf_bytes) != 0) {
        perror("posix_memalign");
        return 1;
    }

    /* Create UNIX domain listener for Firecracker UFFD handshake */
    unlink(sock_path);
    int srv_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        perror("socket");
        return 1;
    }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof(addr.sun_path)) {
        fprintf(stderr, "uffd_daemon: sock path too long\n");
        return 1;
    }
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);
    if (bind(srv_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        return 1;
    }
    chmod(sock_path, 0600);
    if (listen(srv_fd, 4) != 0) {
        perror("listen");
        return 1;
    }

    /* Wait for Firecracker to connect */
    struct pollfd apfd = { .fd = srv_fd, .events = POLLIN };
    int conn_fd = -1;
    while (!g_stop) {
        int pr = poll(&apfd, 1, 200);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr > 0 && (apfd.revents & POLLIN)) {
            conn_fd = accept(srv_fd, NULL, NULL);
            if (conn_fd >= 0) break;
        }
    }
    close(srv_fd);
    if (conn_fd < 0) {
        unlink(sock_path);
        return g_stop ? 0 : 1;
    }

    int uffd = -1;
    fc_mem_region_t regions[MAX_REGIONS];
    int nreg = recv_uffd_and_regions(conn_fd, &uffd, regions, MAX_REGIONS);
    close(conn_fd);
    if (nreg <= 0) {
        unlink(sock_path);
        return 1;
    }

    pager_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    int exit_code = 0;
    const char *exit_reason = "";

    uint64_t pf_cursor = 0;
    bool pf_active = prefetch_hot && (prev_hot_bm != NULL);
    uint64_t pf_max_run_pages = PREFETCH_RUN_KB / 4;
    uint64_t last_demand_pidx = UINT64_MAX;
    int locality_score = 0; /* 0..16 adaptive spatial locality tracker */

    while (!g_stop) {
        /* If prefetching has work and NVMe I/O gate is clear, use 0ms poll
         * so demand faults ALWAYS preempt prefetch immediately. */
        bool gate_busy = io_gate_busy(io_gate);
        int timeout_ms = (pf_active && !gate_busy) ? 0 : (pf_active ? 5 : 200);

        struct pollfd pfd = { .fd = uffd, .events = POLLIN };
        int pr = poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }

        if (pr > 0) {
            if (pfd.revents & (POLLERR | POLLNVAL)) {
                /* The userfaultfd is unusable (for example opened without
                 * O_NONBLOCK). Faults would stay unserved: say so, exit non-zero. */
                fprintf(stderr, "uffd_daemon: ERROR %s: userfaultfd poll failed (revents=0x%x)\n",
                        delta_path, (unsigned)pfd.revents);
                exit_code = EXIT_UFFD_ERR;
                exit_reason = "uffd_poll_error";
                break;
            }
            if (pfd.revents & POLLHUP) {
                break; /* the VM is gone */
            }
            if (pfd.revents & POLLIN) {
                struct uffd_msg msg;
                ssize_t rn = read(uffd, &msg, sizeof(msg));
                if (rn <= 0) {
                    if (rn < 0 && (errno == EINTR || errno == EAGAIN)) continue;
                    break;
                }
                if (msg.event != UFFD_EVENT_PAGEFAULT) {
                    continue;
                }

                uint64_t fault_addr = msg.arg.pagefault.address & ~(PAGE_SIZE_4K - 1);
                int ridx = find_region_for_addr(regions, nreg, fault_addr);
                if (ridx < 0) continue;

                const fc_mem_region_t *reg = &regions[ridx];
                uint64_t reg_off = fault_addr - reg->base_host_virt_addr;
                uint64_t file_off = reg->offset + reg_off;
                uint64_t pidx = file_off / PAGE_SIZE_4K;
                bool is_delta = bm_test(dirty_bm, total_pages, pidx);

                stats.demand_faults++;

                /* v2.2 Self-Adaptive Spatial-Locality Fault Coalescer:
                 * Tracks whether recent faults exhibit spatial locality (within +/-16
                 * pages of previous fault). Automatically shrinks to 4 KiB (1 page) on
                 * uniform-random workloads (zero RAM/read bloat!) and ramps up to
                 * cluster_pages (32 KiB) on sequential/clustered code & AST workloads! */
                if (last_demand_pidx != UINT64_MAX) {
                    uint64_t dist = (pidx > last_demand_pidx)
                                        ? (pidx - last_demand_pidx)
                                        : (last_demand_pidx - pidx);
                    if (dist > 0 && dist <= 16) {
                        locality_score += 2;
                        if (locality_score > 16) locality_score = 16;
                    } else if (dist > 32) {
                        locality_score -= 2;
                        if (locality_score < 0) locality_score = 0;
                    }
                }
                last_demand_pidx = pidx;

                uint64_t run_start_p = pidx;
                uint64_t run_pages = 1;
                uint64_t eff_cluster = 1;
                if (cluster_pages > 1) {
                    if (locality_score >= 12) {
                        eff_cluster = cluster_pages;
                    } else if (locality_score >= 8) {
                        eff_cluster = (cluster_pages > 4) ? 4 : cluster_pages;
                    } else if (locality_score >= 4) {
                        eff_cluster = (cluster_pages > 2) ? 2 : cluster_pages;
                    }
                    if (!is_delta && eff_cluster > 4) {
                        eff_cluster = 4; /* Cap shared-golden clustering at 16 KiB */
                    }
                }
                if (eff_cluster > 1) {
                    uint64_t reg_end_p = (reg->offset + reg->size) / PAGE_SIZE_4K;
                    uint64_t max_p = pidx + eff_cluster;
                    if (max_p > reg_end_p) max_p = reg_end_p;
                    if (max_p > total_pages) max_p = total_pages;

                    for (uint64_t p = pidx + 1; p < max_p; p++) {
                        if (bm_test(served_bm, total_pages, p)) break;
                        if (bm_test(dirty_bm, total_pages, p) != is_delta) break;
                        run_pages++;
                    }
                }

                uint64_t dst = reg->base_host_virt_addr +
                               (run_start_p * PAGE_SIZE_4K - reg->offset);
                int rc = copy_range_to_guest(uffd, golden_fd, delta_fd,
                                             golden_size, delta_size,
                                             dst, run_start_p * PAGE_SIZE_4K,
                                             run_pages, is_delta, io_buf,
                                             zero_fastpath, &stats);
                if (rc == 1 && run_pages > 1) {
                    /* Single-page fallback if a tail page already existed */
                    rc = copy_range_to_guest(uffd, golden_fd, delta_fd,
                                             golden_size, delta_size,
                                             fault_addr, file_off,
                                             1, is_delta, io_buf,
                                             zero_fastpath, &stats);
                    run_pages = 1;
                }
                if (rc == -2) break;
                if (rc == -3 || rc == -4 || rc == -1) {
                    /* The fault cannot be served correctly. Leaving it pending
                     * and carrying on would hang the vCPU without a trace, and
                     * serving zeros would corrupt the guest. Stop loudly; the
                     * coordinator sees the exit code and tears the VM down. */
                    if (rc == -3) {
                        fprintf(stderr,
                                "uffd_daemon: FATAL %s: page %" PRIu64 " is marked dirty in %s but the "
                                "delta holds no data there; refusing to serve zeros\n",
                                delta_path, g_bad_page, bitmap_path);
                        exit_code = EXIT_INTEGRITY;
                        exit_reason = "hole_behind_bit";
                    } else if (rc == -4) {
                        fprintf(stderr, "uffd_daemon: FATAL %s: read error at page %" PRIu64 " (%s)\n",
                                delta_path, g_bad_page, is_delta ? "delta" : "golden");
                        exit_code = EXIT_READ_ERR;
                        exit_reason = "read_error";
                    } else {
                        fprintf(stderr, "uffd_daemon: FATAL %s: UFFDIO_COPY failed at page %" PRIu64 "\n",
                                delta_path, pidx);
                        exit_code = EXIT_UFFD_ERR;
                        exit_reason = "uffd_copy_error";
                    }
                    break;
                }
                if (rc == 0) {
                    if (run_pages > 1) {
                        stats.coalesced_extra_pages += (run_pages - 1);
                    }
                    for (uint64_t k = 0; k < run_pages; k++) {
                        bm_set(served_bm, total_pages, run_start_p + k);
                    }
                    /* Record true demand-faulted page in cur_hot_bm */
                    bm_set(cur_hot_bm, total_pages, pidx);
                }
                continue;
            }
        }

        /* Background hot-set prefetch (only when idle & I/O gate clear) */
        if (pf_active) {
            if (gate_busy) {
                stats.io_gate_yields++;
                if (io_gate) {
                    __atomic_fetch_add(&io_gate->total_yields, 1, __ATOMIC_RELAXED);
                }
                continue;
            }

            /* Scan forward for next unserved hot page in dirty_bm (avoid bloating RAM
             * with cold untouched golden pages!) */
            while (pf_cursor < total_pages &&
                   (!bm_test(prev_hot_bm, total_pages, pf_cursor) ||
                    !bm_test(dirty_bm, total_pages, pf_cursor) ||
                    bm_test(served_bm, total_pages, pf_cursor))) {
                pf_cursor++;
            }
            if (pf_cursor >= total_pages) {
                pf_active = false;
                continue;
            }

            uint64_t start_off = pf_cursor * PAGE_SIZE_4K;
            int ridx = find_region_for_offset(regions, nreg, start_off);
            if (ridx < 0) {
                pf_cursor++;
                continue;
            }
            const fc_mem_region_t *reg = &regions[ridx];
            uint64_t reg_end_p = (reg->offset + reg->size) / PAGE_SIZE_4K;
            bool is_delta = bm_test(dirty_bm, total_pages, pf_cursor);

            uint64_t run_pages = 1;
            uint64_t limit_p = pf_cursor + pf_max_run_pages;
            if (limit_p > reg_end_p) limit_p = reg_end_p;
            if (limit_p > total_pages) limit_p = total_pages;

            while (pf_cursor + run_pages < limit_p) {
                uint64_t p = pf_cursor + run_pages;
                if (!bm_test(prev_hot_bm, total_pages, p)) break;
                if (bm_test(served_bm, total_pages, p)) break;
                if (bm_test(dirty_bm, total_pages, p) != is_delta) break;
                run_pages++;
            }

            uint64_t dst = reg->base_host_virt_addr + (start_off - reg->offset);
            int rc = copy_range_to_guest(uffd, golden_fd, delta_fd,
                                         golden_size, delta_size,
                                         dst, start_off, run_pages, is_delta,
                                         io_buf, zero_fastpath, &stats);
            if (rc == -2) break;
            if (rc == -3) {
                fprintf(stderr,
                        "uffd_daemon: FATAL %s: page %" PRIu64 " is marked dirty in %s but the delta "
                        "holds no data there; refusing to serve zeros\n",
                        delta_path, g_bad_page, bitmap_path);
                exit_code = EXIT_INTEGRITY;
                exit_reason = "hole_behind_bit";
                break;
            }
            if (rc == 0 || rc == 1) {
                /* A failed prefetch read is not marked served: the demand
                 * fault for that page retries and reports the error. */
                for (uint64_t k = 0; k < run_pages; k++) {
                    bm_set(served_bm, total_pages, pf_cursor + k);
                }
            }
            if (rc == 0) {
                stats.prefetch_pages += run_pages;
            }
            pf_cursor += run_pages;
        }
    }

    if (cur_hot_bm && bm_bytes > 0) {
        msync(cur_hot_bm, bm_bytes, MS_SYNC);
        munmap(cur_hot_bm, bm_bytes);
    }
    if (stats_out_path) {
        int sfd = open(stats_out_path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
        if (sfd >= 0) {
            dprintf(sfd,
                    "{\"demand_faults\":%" PRIu64 ",\"golden_pages\":%" PRIu64
                    ",\"delta_pages\":%" PRIu64 ",\"zero_pages\":%" PRIu64
                    ",\"coalesced_extra_pages\":%" PRIu64
                    ",\"prefetch_pages\":%" PRIu64
                    ",\"io_gate_yields\":%" PRIu64
                    ",\"eexist_races\":%" PRIu64
                    ",\"read_bytes\":%" PRIu64 ",\"exit_code\":%d,\"error\":\"%s\"}\n",
                    stats.demand_faults, stats.golden_pages, stats.delta_pages,
                    stats.zero_pages, stats.coalesced_extra_pages,
                    stats.prefetch_pages, stats.io_gate_yields,
                    stats.eexist_races, stats.read_bytes, exit_code, exit_reason);
            close(sfd);
        }
    }

    if (dirty_bm) munmap(dirty_bm, bm_bytes);
    if (io_gate) munmap(io_gate, COLOC_IO_GATE_SIZE);
    free(prev_hot_bm);
    free(served_bm);
    free(io_buf);
    if (uffd >= 0) close(uffd);
    if (golden_fd >= 0) close(golden_fd);
    if (delta_fd >= 0) close(delta_fd);
    if (bm_fd >= 0) close(bm_fd);
    if (hot_fd >= 0) close(hot_fd);
    if (gate_fd >= 0) close(gate_fd);
    unlink(sock_path);
    return exit_code;
#endif
}
