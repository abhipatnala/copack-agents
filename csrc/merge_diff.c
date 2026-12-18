#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "io_gate_shm.h"

/*
 * merge_diff: Sparse extent merger (SEEK_DATA / SEEK_HOLE) for Firecracker
 * incremental Diff snapshots.
 *
 * Copies only allocated sparse extents from <diff_file> into <target_file>
 * (either mem.delta in UFFD mode or mem.full in File mode), updates the
 * 1-bit-per-page dirty bitmap (and optional hot.bm) with MS_SYNC, flushes
 * target with fdatasync(), evicts page cache via POSIX_FADV_DONTNEED, and
 * yields briefly whenever the 64-byte NVMe I/O gate indicates urgent vLLM
 * KV-cache reads.
 *
 * Optional --direct mode writes extents directly with O_DIRECT on a
 * 4 KiB-aligned 2 MiB buffer; default buffered pwrite + fdatasync +
 * POSIX_FADV_DONTNEED coalesces scattered 4 KiB diffs while dropping page cache.
 */

#define PAGE_SIZE_4K 4096ULL
#define BUF_BYTES    (2ULL * 1024ULL * 1024ULL)

#if defined(__APPLE__)
#define STAT_MTIME_SEC(st)  ((int64_t)(st).st_mtimespec.tv_sec)
#define STAT_MTIME_NSEC(st) ((int64_t)(st).st_mtimespec.tv_nsec)
#else
#define STAT_MTIME_SEC(st)  ((int64_t)(st).st_mtim.tv_sec)
#define STAT_MTIME_NSEC(st) ((int64_t)(st).st_mtim.tv_nsec)
#endif

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline void set_bitmap_range(uint8_t *bm, uint64_t total_pages,
                                    uint64_t off, uint64_t len) {
    if (!bm || len == 0) return;
    uint64_t first = off / PAGE_SIZE_4K;
    uint64_t last = (off + len + PAGE_SIZE_4K - 1) / PAGE_SIZE_4K;
    if (last > total_pages) last = total_pages;
    for (uint64_t p = first; p < last; p++) {
        bm[p >> 3] |= (uint8_t)(1U << (p & 7U));
    }
}

static int pread_all(int fd, void *buf, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, (uint8_t *)buf + done, len - done, off + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += (size_t)r;
    }
    return (done == len) ? 0 : -1;
}

static int pwrite_all(int fd, const void *buf, size_t len, off_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, (const uint8_t *)buf + done, len - done, off + (off_t)done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        done += (size_t)w;
    }
    return 0;
}

static void maybe_yield_io_gate(coloc_io_gate_t *gate, uint64_t *yields) {
    if (!gate) return;
    int spins = 0;
    while (__atomic_load_n(&gate->active_kv_reads, __ATOMIC_ACQUIRE) > 0 && spins < 40) {
        (*yields)++;
        __atomic_fetch_add(&gate->total_yields, 1, __ATOMIC_RELAXED);
        struct timespec req = { .tv_sec = 0, .tv_nsec = 2500000L }; /* 2.5 ms */
        nanosleep(&req, NULL);
        spins++;
    }
}

static inline void hash_page_128(const uint8_t *page, uint64_t *h1, uint64_t *h2) {
    /* Fast deterministic 128-bit page fingerprint (two independent 64-bit lanes
     * over 512 uint64 words). Probability of accidental collision < 2^-128. */
    const uint64_t *w = (const uint64_t *)page;
    uint64_t a = 0x9e3779b97f4a7c15ULL;
    uint64_t b = 0xbf58476d1ce4e5b9ULL;
    for (size_t i = 0; i < PAGE_SIZE_4K / sizeof(uint64_t); i++) {
        uint64_t v = w[i];
        a = (a ^ (v + 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
        a ^= a >> 31;
        b = (b ^ ((v << 17) | (v >> 47))) * 0x94d049bb133111ebULL;
        b ^= b >> 29;
    }
    *h1 = a;
    *h2 = b;
}

#define H128_CACHE_MAGIC   0x434F4C4F48313238ULL /* "COLOH128" */
#define H128_CACHE_VERSION 1U

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t reserved;
    uint64_t golden_ino;
    uint64_t golden_size;
    int64_t  golden_mtime_sec;
    int64_t  golden_mtime_nsec;
    uint64_t total_pages;
} h128_header_t;

typedef struct {
    uint64_t h1;
    uint64_t h2;
} page_hash128_t;

static page_hash128_t *load_or_build_golden_hashes(const char *golden_path, uint64_t total_pages) {
    /* Cache 128-bit per-page hashes in <golden_path>.h128 (~2.6 MiB for 672 MiB VM),
     * keyed by (st_ino, st_size, st_mtim, total_pages) so rebuilding mem.golden at
     * the same size never reuses stale hashes. Built once per golden snapshot ->
     * zero NVMe reads of mem.golden on subsequent freezes. */
    char hpath[1024];
    int n = snprintf(hpath, sizeof(hpath), "%s.h128", golden_path);
    if (n <= 0 || (size_t)n >= sizeof(hpath)) return NULL;

    int gfd = open(golden_path, O_RDONLY | O_NOFOLLOW);
    if (gfd < 0) return NULL;
    struct stat gst;
    if (fstat(gfd, &gst) != 0) {
        close(gfd);
        return NULL;
    }

    size_t want_bytes = (size_t)(total_pages * sizeof(page_hash128_t));
    size_t want_file_bytes = sizeof(h128_header_t) + want_bytes;

    int hfd = open(hpath, O_RDONLY | O_NOFOLLOW);
    if (hfd >= 0) {
        struct stat st;
        h128_header_t hdr;
        if (fstat(hfd, &st) == 0 && (size_t)st.st_size == want_file_bytes &&
            pread_all(hfd, &hdr, sizeof(hdr), 0) == 0 &&
            hdr.magic == H128_CACHE_MAGIC &&
            hdr.version == H128_CACHE_VERSION &&
            hdr.golden_ino == (uint64_t)gst.st_ino &&
            hdr.golden_size == (uint64_t)gst.st_size &&
            hdr.golden_mtime_sec == STAT_MTIME_SEC(gst) &&
            hdr.golden_mtime_nsec == STAT_MTIME_NSEC(gst) &&
            hdr.total_pages == total_pages) {
            page_hash128_t *arr = (page_hash128_t *)malloc(want_bytes);
            if (arr && pread_all(hfd, arr, want_bytes, (off_t)sizeof(h128_header_t)) == 0) {
                close(hfd);
                close(gfd);
                return arr;
            }
            free(arr);
        }
        close(hfd);
    }

    page_hash128_t *arr = (page_hash128_t *)calloc(total_pages, sizeof(page_hash128_t));
    uint8_t *gbuf = (uint8_t *)malloc(BUF_BYTES);
    if (!arr || !gbuf) {
        free(arr);
        free(gbuf);
        close(gfd);
        return NULL;
    }

    uint64_t p = 0;
    bool read_ok = true;
    while (p < total_pages) {
        uint64_t batch_pages = total_pages - p;
        if (batch_pages > BUF_BYTES / PAGE_SIZE_4K) batch_pages = BUF_BYTES / PAGE_SIZE_4K;
        size_t len = (size_t)(batch_pages * PAGE_SIZE_4K);
        if (pread_all(gfd, gbuf, len, (off_t)(p * PAGE_SIZE_4K)) != 0) {
            read_ok = false;
            break;
        }
        for (uint64_t i = 0; i < batch_pages; i++) {
            hash_page_128(gbuf + i * PAGE_SIZE_4K, &arr[p + i].h1, &arr[p + i].h2);
        }
        p += batch_pages;
    }
#ifdef POSIX_FADV_DONTNEED
    (void)posix_fadvise(gfd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(gfd);
    free(gbuf);

    if (!read_ok) {
        free(arr);
        return NULL;
    }

    /* Atomically write validated header + hash table */
    h128_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = H128_CACHE_MAGIC;
    hdr.version = H128_CACHE_VERSION;
    hdr.golden_ino = (uint64_t)gst.st_ino;
    hdr.golden_size = (uint64_t)gst.st_size;
    hdr.golden_mtime_sec = STAT_MTIME_SEC(gst);
    hdr.golden_mtime_nsec = STAT_MTIME_NSEC(gst);
    hdr.total_pages = total_pages;

    char tmp[1088];
    snprintf(tmp, sizeof(tmp), "%s.%d.tmp", hpath, (int)getpid());
    int wfd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    if (wfd >= 0) {
        if (pwrite_all(wfd, &hdr, sizeof(hdr), 0) == 0 &&
            pwrite_all(wfd, arr, want_bytes, (off_t)sizeof(hdr)) == 0) {
            fdatasync(wfd);
            close(wfd);
            rename(tmp, hpath);
        } else {
            close(wfd);
            unlink(tmp);
        }
    }
    return arr;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --diff PATH --target PATH [--bitmap PATH] [--hot-bitmap PATH]\n"
            "          [--golden PATH] [--io-gate PATH] [--direct] [--no-fdatasync]\n",
            prog);
}

static inline bool bm_test(const uint8_t *bm, uint64_t total_pages, uint64_t p) {
    if (!bm || p >= total_pages) return false;
    return (bm[p >> 3] & (uint8_t)(1U << (p & 7U))) != 0;
}

int main(int argc, char **argv) {
    const char *diff_path = NULL;
    const char *target_path = NULL;
    const char *bitmap_path = NULL;
    const char *hot_bm_path = NULL;
    const char *golden_path = NULL;
    const char *io_gate_path = NULL;
    bool use_direct = false;
    bool skip_fdatasync = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--diff") == 0 && i + 1 < argc) {
            diff_path = argv[++i];
        } else if (strcmp(argv[i], "--target") == 0 && i + 1 < argc) {
            target_path = argv[++i];
        } else if (strcmp(argv[i], "--bitmap") == 0 && i + 1 < argc) {
            bitmap_path = argv[++i];
        } else if (strcmp(argv[i], "--hot-bitmap") == 0 && i + 1 < argc) {
            hot_bm_path = argv[++i];
        } else if (strcmp(argv[i], "--golden") == 0 && i + 1 < argc) {
            golden_path = argv[++i];
        } else if (strcmp(argv[i], "--io-gate") == 0 && i + 1 < argc) {
            io_gate_path = argv[++i];
        } else if (strcmp(argv[i], "--direct") == 0) {
            use_direct = true;
        } else if (strcmp(argv[i], "--no-fdatasync") == 0) {
            skip_fdatasync = true;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    if (!diff_path || !target_path) {
        usage(argv[0]);
        return 2;
    }

    uint64_t t0 = now_ns();

    int diff_fd = open(diff_path, O_RDONLY | O_NOFOLLOW);
    if (diff_fd < 0) {
        perror("open diff");
        return 1;
    }
    struct stat dst;
    if (fstat(diff_fd, &dst) != 0) {
        perror("fstat diff");
        close(diff_fd);
        return 1;
    }
    uint64_t diff_size = (uint64_t)dst.st_size;
    uint64_t total_pages = (diff_size + PAGE_SIZE_4K - 1) / PAGE_SIZE_4K;
    size_t bm_bytes = (size_t)((total_pages + 7) / 8);

    int target_flags = O_RDWR | O_CREAT | O_NOFOLLOW;
#ifdef O_DIRECT
    if (use_direct) target_flags |= O_DIRECT;
#endif
    int target_fd = open(target_path, target_flags, 0600);
    if (target_fd < 0 && use_direct) {
        /* Fallback cleanly if filesystem doesn't support O_DIRECT (e.g. tmpfs) */
        use_direct = false;
        target_fd = open(target_path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
    }
    if (target_fd < 0) {
        perror("open target");
        close(diff_fd);
        return 1;
    }

    struct stat tst;
    if (fstat(target_fd, &tst) != 0) {
        perror("fstat target");
        close(target_fd);
        close(diff_fd);
        return 1;
    }
    if ((uint64_t)tst.st_size < diff_size) {
        if (ftruncate(target_fd, (off_t)diff_size) != 0) {
            perror("ftruncate target");
            close(target_fd);
            close(diff_fd);
            return 1;
        }
    }

    int bm_fd = -1;
    uint8_t *dirty_bm = NULL;
    if (bitmap_path && strcmp(bitmap_path, "-") != 0 && bm_bytes > 0) {
        bm_fd = open(bitmap_path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
        if (bm_fd < 0) {
            perror("open bitmap");
            close(target_fd);
            close(diff_fd);
            return 1;
        }
        if (ftruncate(bm_fd, (off_t)bm_bytes) != 0) {
            perror("ftruncate bitmap");
            return 1;
        }
        void *p = mmap(NULL, bm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, bm_fd, 0);
        if (p == MAP_FAILED) {
            perror("mmap bitmap");
            return 1;
        }
        dirty_bm = (uint8_t *)p;
    }

    int hot_fd = -1;
    uint8_t *hot_bm = NULL;
    if (hot_bm_path && strcmp(hot_bm_path, "-") != 0 && bm_bytes > 0) {
        hot_fd = open(hot_bm_path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
        if (hot_fd >= 0 && ftruncate(hot_fd, (off_t)bm_bytes) == 0) {
            void *hp = mmap(NULL, bm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, hot_fd, 0);
            if (hp != MAP_FAILED) hot_bm = (uint8_t *)hp;
        }
    }

    int gate_fd = -1;
    coloc_io_gate_t *io_gate = NULL;
    if (io_gate_path && strcmp(io_gate_path, "-") != 0) {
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

    page_hash128_t *golden_hashes = NULL;
    if (golden_path && strcmp(golden_path, "-") != 0 && dirty_bm != NULL && total_pages > 0) {
        golden_hashes = load_or_build_golden_hashes(golden_path, total_pages);
    }

    void *buf = NULL;
    if (posix_memalign(&buf, PAGE_SIZE_4K, BUF_BYTES) != 0) {
        perror("posix_memalign");
        return 1;
    }

    uint64_t merged_bytes = 0;
    uint64_t skipped_clean_bytes = 0;
    uint64_t extents = 0;
    uint64_t yields = 0;

    off_t pos = 0;
    while ((uint64_t)pos < diff_size) {
#ifdef SEEK_DATA
        off_t data_off = lseek(diff_fd, pos, SEEK_DATA);
        if (data_off < 0) {
            if (errno == ENXIO) break;
            /* Fallback if filesystem doesn't support SEEK_DATA */
            data_off = pos;
        }
        off_t hole_off = lseek(diff_fd, data_off, SEEK_HOLE);
        if (hole_off < 0 || (uint64_t)hole_off > diff_size) {
            hole_off = (off_t)diff_size;
        }
#else
        off_t data_off = pos;
        off_t hole_off = (off_t)diff_size;
#endif
        if (hole_off <= data_off) {
            pos = data_off + (off_t)PAGE_SIZE_4K;
            continue;
        }

        /* Align extent bounds to 4 KiB for O_DIRECT compatibility */
        uint64_t aligned_start = ((uint64_t)data_off) & ~(PAGE_SIZE_4K - 1);
        uint64_t aligned_end = (((uint64_t)hole_off) + PAGE_SIZE_4K - 1) & ~(PAGE_SIZE_4K - 1);
        if (aligned_end > diff_size) aligned_end = diff_size;
        uint64_t remain = aligned_end - aligned_start;
        uint64_t cur = aligned_start;
        extents++;

        while (remain > 0) {
            maybe_yield_io_gate(io_gate, &yields);

            size_t chunk = (remain > BUF_BYTES) ? (size_t)BUF_BYTES : (size_t)remain;
            if (pread_all(diff_fd, buf, chunk, (off_t)cur) != 0) {
                perror("pread diff");
                return 1;
            }

            if (golden_hashes != NULL) {
                /* Zero-Read 128-bit Golden-Hash Filter: skip any dirty_bm==0
                 * page whose 128-bit fingerprint matches mem.golden without
                 * re-reading mem.golden from NVMe. */
                size_t n_chunk_pages = chunk / PAGE_SIZE_4K;
                uint64_t base_p = cur / PAGE_SIZE_4K;
                size_t run_start_k = 0;
                size_t run_len_k = 0;

                for (size_t k = 0; k < n_chunk_pages; k++) {
                    uint64_t gp_idx = base_p + k;
                    bool must_write = bm_test(dirty_bm, total_pages, gp_idx);
                    if (!must_write && gp_idx < total_pages) {
                        uint64_t h1 = 0, h2 = 0;
                        hash_page_128((const uint8_t *)buf + k * PAGE_SIZE_4K, &h1, &h2);
                        if (h1 != golden_hashes[gp_idx].h1 || h2 != golden_hashes[gp_idx].h2) {
                            must_write = true;
                        }
                    } else if (!must_write) {
                        must_write = true;
                    }

                    if (must_write) {
                        if (run_len_k == 0) run_start_k = k;
                        run_len_k++;
                    } else {
                        skipped_clean_bytes += PAGE_SIZE_4K;
                        if (run_len_k > 0) {
                            uint64_t woff = cur + run_start_k * PAGE_SIZE_4K;
                            size_t wlen = run_len_k * PAGE_SIZE_4K;
                            if (pwrite_all(target_fd, (const uint8_t *)buf + run_start_k * PAGE_SIZE_4K,
                                           wlen, (off_t)woff) != 0) {
                                perror("pwrite target");
                                return 1;
                            }
                            set_bitmap_range(dirty_bm, total_pages, woff, wlen);
                            if (hot_bm) set_bitmap_range(hot_bm, total_pages, woff, wlen);
                            merged_bytes += wlen;
                            run_len_k = 0;
                        }
                    }
                }
                if (run_len_k > 0) {
                    uint64_t woff = cur + run_start_k * PAGE_SIZE_4K;
                    size_t wlen = run_len_k * PAGE_SIZE_4K;
                    if (pwrite_all(target_fd, (const uint8_t *)buf + run_start_k * PAGE_SIZE_4K,
                                   wlen, (off_t)woff) != 0) {
                        perror("pwrite target");
                        return 1;
                    }
                    set_bitmap_range(dirty_bm, total_pages, woff, wlen);
                    if (hot_bm) set_bitmap_range(hot_bm, total_pages, woff, wlen);
                    merged_bytes += wlen;
                }
                cur += chunk;
                remain -= chunk;
                continue;
            }

            if (pwrite_all(target_fd, buf, chunk, (off_t)cur) != 0) {
                perror("pwrite target");
                return 1;
            }
            if (dirty_bm) {
                set_bitmap_range(dirty_bm, total_pages, cur, chunk);
            }
            if (hot_bm) {
                set_bitmap_range(hot_bm, total_pages, cur, chunk);
            }
            merged_bytes += chunk;
            cur += chunk;
            remain -= chunk;
        }

        pos = (off_t)aligned_end;
    }

    if (dirty_bm && bm_bytes > 0) {
        if (msync(dirty_bm, bm_bytes, MS_SYNC) != 0) {
            perror("msync bitmap");
            return 1;
        }
        munmap(dirty_bm, bm_bytes);
    }
    if (hot_bm && bm_bytes > 0) {
        msync(hot_bm, bm_bytes, MS_SYNC);
        munmap(hot_bm, bm_bytes);
    }
    if (!skip_fdatasync) {
        if (fdatasync(target_fd) != 0) {
            perror("fdatasync target");
            return 1;
        }
    }

#ifdef POSIX_FADV_DONTNEED
    /* Evict written target pages & source diff pages from host page cache */
    if (!use_direct) {
        (void)posix_fadvise(target_fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    (void)posix_fadvise(diff_fd, 0, 0, POSIX_FADV_DONTNEED);
#endif

    uint64_t elapsed_us = (now_ns() - t0) / 1000ULL;
    printf("{\"merged_bytes\":%" PRIu64 ",\"merged_mb\":%.3f,\"skipped_clean_mb\":%.3f"
           ",\"extents\":%" PRIu64 ",\"io_gate_yields\":%" PRIu64 ",\"direct\":%s,\"elapsed_ms\":%.3f}\n",
           merged_bytes, (double)merged_bytes / (1024.0 * 1024.0),
           (double)skipped_clean_bytes / (1024.0 * 1024.0),
           extents, yields, use_direct ? "true" : "false",
           (double)elapsed_us / 1000.0);

    if (io_gate) munmap(io_gate, COLOC_IO_GATE_SIZE);
    free(golden_hashes);
    free(buf);
    if (bm_fd >= 0) close(bm_fd);
    if (hot_fd >= 0) close(hot_fd);
    if (gate_fd >= 0) close(gate_fd);
    close(target_fd);
    close(diff_fd);
    return 0;
}
