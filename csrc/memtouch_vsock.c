#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/vm_sockets.h>
#include <sys/random.h>
#endif

/*
 * memtouch_vsock: Static C benchmark guest init daemon over AF_VSOCK.
 *
 * Runs as /sbin/init inside minimal Firecracker rootfs.ext4.
 * Every allocated 4 KiB page holds:
 *   - First 2048 B: ASCII code-like text + splitmix64 header tag (agent, idx, gen)
 *   - Last  2048 B: xorshift64 PRNG bytes + splitmix64 trailer tag (2:1 compressible)
 *
 * Commands over AF_VSOCK port 5252 (newline-delimited):
 *   PING
 *   RNG
 *   ALLOC <base_mb> <agent_id>
 *   TOUCH <dirty_mb> <mode:uniform|hotset|zipf> <seed> [sleep_ms]
 *   VERIFY | VERIFY_ALL      the two tags of every page
 *   VERIFY_DIRTY             the two tags of every page written after ALLOC
 *   VERIFY_PAGES             every byte of every page; the reply ends with a sum
 *   VERIFY_PAGES_DIRTY       every byte of every page written after ALLOC
 *   STATS
 *   QUIT
 */

#define VSOCK_PORT   5252
#define PAGE_SIZE_4K 4096ULL
#define PAGE_MAGIC   0x434F4C4F43504732ULL

typedef struct {
    uint64_t magic;
    uint64_t agent_id;
    uint64_t page_idx;
    uint64_t gen;
    uint64_t checksum;
} page_tag_t;

static uint8_t *g_mem = NULL;
static uint64_t g_num_pages = 0;
static uint64_t g_agent_id = 0;
static uint64_t *g_page_gen = NULL;
static uint8_t *g_ever_dirty = NULL;
static uint64_t g_ever_dirty_cnt = 0;
static uint64_t g_global_gen = 1;

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static inline uint64_t compute_tag_cksum(uint64_t agent_id, uint64_t idx, uint64_t gen) {
    return splitmix64(agent_id ^ splitmix64(idx ^ splitmix64(gen ^ PAGE_MAGIC)));
}

/* Every byte of the page (idx, gen) of agent tag_aid, written to p. The two
 * tags, the text and the PRNG bytes cover all 4096 bytes, so a page's content
 * is a function of (tag_aid, idx, gen) alone. */
static void fill_page(uint8_t *p, uint64_t idx, uint64_t gen, uint64_t tag_aid) {
    /* First half: repeatable ASCII code-like pattern (~2:1 compressible) */
    static const char code_pat[] =
        "def agent_step(ctx, tool_out): return parse_ast(ctx.state, tool_out)\n";
    const size_t pat_len = sizeof(code_pat) - 1;
    for (size_t off = sizeof(page_tag_t); off < 2048; off += pat_len) {
        size_t cp = (2048 - off < pat_len) ? (2048 - off) : pat_len;
        memcpy(p + off, code_pat, cp);
    }

    /* Second half: incompressible xorshift64 PRNG */
    uint64_t st = splitmix64((tag_aid + 1) * 1315423911ULL ^ (idx + 7) ^ (gen * 2654435761ULL));
    if (st == 0) st = 1;
    uint64_t *q = (uint64_t *)(p + 2048);
    size_t n_u64 = (2048 - sizeof(page_tag_t)) / sizeof(uint64_t);
    for (size_t i = 0; i < n_u64; i++) {
        q[i] = xorshift64(&st);
    }

    page_tag_t tag;
    tag.magic = PAGE_MAGIC;
    tag.agent_id = tag_aid;
    tag.page_idx = idx;
    tag.gen = gen;
    tag.checksum = compute_tag_cksum(tag_aid, idx, gen);

    memcpy(p, &tag, sizeof(tag));
    memcpy(p + PAGE_SIZE_4K - sizeof(tag), &tag, sizeof(tag));
}

static void stamp_page(uint64_t idx, uint64_t gen) {
    fill_page(g_mem + idx * PAGE_SIZE_4K, idx, gen, (gen == 1) ? 0ULL : g_agent_id);

    g_page_gen[idx] = gen;
    if (gen > 1 && g_ever_dirty && !g_ever_dirty[idx]) {
        g_ever_dirty[idx] = 1;
        g_ever_dirty_cnt++;
    }
}

static int verify_all_pages(uint64_t *bad_idx) {
    for (uint64_t i = 0; i < g_num_pages; i++) {
        const uint8_t *p = g_mem + i * PAGE_SIZE_4K;
        page_tag_t hdr, trl;
        memcpy(&hdr, p, sizeof(hdr));
        memcpy(&trl, p + PAGE_SIZE_4K - sizeof(trl), sizeof(trl));
        uint64_t exp_gen = g_page_gen[i];
        uint64_t exp_aid = (exp_gen == 1) ? 0ULL : g_agent_id;
        uint64_t exp_ck = compute_tag_cksum(exp_aid, i, exp_gen);

        if (hdr.magic != PAGE_MAGIC || trl.magic != PAGE_MAGIC ||
            hdr.agent_id != exp_aid || trl.agent_id != exp_aid ||
            hdr.page_idx != i || trl.page_idx != i ||
            hdr.gen != exp_gen || trl.gen != exp_gen ||
            hdr.checksum != exp_ck || trl.checksum != exp_ck) {
            *bad_idx = i;
            return -1;
        }
    }
    return 0;
}

/* The whole-page check: every byte of each page against the content that the
 * page's generation gives, not only the two tags. With dirty_only, the pages
 * that were written after ALLOC. *sum is a 64-bit sum of every byte checked, in
 * page order: two states of the guest's memory with other content have other
 * sums, so the host can tell which state a wake gave. */
static int verify_pages_whole(bool dirty_only, uint64_t *bad_idx, uint64_t *checked, uint64_t *sum) {
    uint8_t want[PAGE_SIZE_4K];
    uint64_t h = 0, n = 0;
    for (uint64_t i = 0; i < g_num_pages; i++) {
        if (dirty_only && !(g_ever_dirty && g_ever_dirty[i])) continue;
        const uint8_t *p = g_mem + i * PAGE_SIZE_4K;
        uint64_t gen = g_page_gen[i];
        fill_page(want, i, gen, (gen == 1) ? 0ULL : g_agent_id);
        if (memcmp(p, want, PAGE_SIZE_4K) != 0) {
            *bad_idx = i;
            return -1;
        }
        h = splitmix64(h ^ i);
        for (size_t w = 0; w < PAGE_SIZE_4K / sizeof(uint64_t); w++) {
            uint64_t v;
            memcpy(&v, p + w * sizeof(uint64_t), sizeof(v));
            h = splitmix64(h ^ v);
        }
        n++;
    }
    *checked = n;
    *sum = h;
    return 0;
}

static int cmd_alloc(uint64_t base_mb, uint64_t agent_id) {
    if (g_mem) {
        munmap(g_mem, g_num_pages * PAGE_SIZE_4K);
        free(g_page_gen);
        free(g_ever_dirty);
        g_mem = NULL;
    }
    uint64_t npages = (base_mb * 1024ULL * 1024ULL) / PAGE_SIZE_4K;
    if (npages == 0) return -1;

    void *ptr = mmap(NULL, npages * PAGE_SIZE_4K, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) return -1;

    g_page_gen = (uint64_t *)calloc(npages, sizeof(uint64_t));
    g_ever_dirty = (uint8_t *)calloc(npages, 1);
    if (!g_page_gen || !g_ever_dirty) {
        munmap(ptr, npages * PAGE_SIZE_4K);
        return -1;
    }

    g_mem = (uint8_t *)ptr;
    g_num_pages = npages;
    g_agent_id = agent_id;
    g_ever_dirty_cnt = 0;
    g_global_gen = 1;

    for (uint64_t i = 0; i < npages; i++) {
        stamp_page(i, 1);
    }
    return 0;
}

static void cmd_touch(double dirty_mb, const char *mode, uint64_t seed, uint64_t sleep_ms) {
    if (!g_mem || g_num_pages == 0) return;
    uint64_t n_touch = (uint64_t)((dirty_mb * 1024.0 * 1024.0) / (double)PAGE_SIZE_4K + 0.5);
    if (n_touch > g_num_pages) n_touch = g_num_pages;

    g_global_gen++;
    uint64_t st = seed ? seed : 0xCAFEBABE12345678ULL;
    uint64_t hot_limit = g_num_pages / 5; /* 20% hotset */
    if (hot_limit == 0) hot_limit = g_num_pages;

    for (uint64_t k = 0; k < n_touch; k++) {
        uint64_t r = xorshift64(&st);
        uint64_t idx = 0;
        if (strcmp(mode, "hotset") == 0) {
            if ((r % 100) < 80) {
                idx = xorshift64(&st) % hot_limit;
            } else {
                idx = hot_limit + (xorshift64(&st) % (g_num_pages - hot_limit + 1));
                if (idx >= g_num_pages) idx = g_num_pages - 1;
            }
        } else if (strcmp(mode, "zipf") == 0) {
            /* Fast skewed distribution favoring lower page indices */
            double u = (double)(r & 0xFFFFFFULL) / (double)0x1000000ULL;
            idx = (uint64_t)(u * u * (double)g_num_pages);
            if (idx >= g_num_pages) idx = g_num_pages - 1;
        } else if (strcmp(mode, "seq") == 0) {
            idx = (seed + k) % g_num_pages;
        } else {
            idx = r % g_num_pages;
        }
        stamp_page(idx, g_global_gen);
    }

    if (sleep_ms > 0) {
        struct timespec ts = {
            .tv_sec = (time_t)(sleep_ms / 1000ULL),
            .tv_nsec = (long)((sleep_ms % 1000ULL) * 1000000ULL)
        };
        nanosleep(&ts, NULL);
    }
}

static void get_rng_hex(char out[33]) {
    uint8_t b[16];
    memset(b, 0, sizeof(b));
#ifdef __linux__
    ssize_t n = getrandom(b, sizeof(b), 0);
    if (n != (ssize_t)sizeof(b)) {
        int fd = open("/dev/urandom", O_RDONLY);
        if (fd >= 0) {
            ssize_t r2 = read(fd, b, sizeof(b));
            (void)r2;
            close(fd);
        }
    }
#endif
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 16; i++) {
        out[i * 2] = hex[b[i] >> 4];
        out[i * 2 + 1] = hex[b[i] & 0x0F];
    }
    out[32] = '\0';
}

static void write_str(int fd, const char *s) {
    size_t len = strlen(s);
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, s + off, len - off);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            break;
        }
        off += (size_t)w;
    }
}

static void handle_client(int cfd) {
    char buf[1024];
    size_t used = 0;
    for (;;) {
        ssize_t r = read(cfd, buf + used, sizeof(buf) - 1 - used);
        if (r <= 0) break;
        used += (size_t)r;
        buf[used] = '\0';

        char *nl;
        while ((nl = strchr(buf, '\n')) != NULL) {
            *nl = '\0';
            if (nl > buf && *(nl - 1) == '\r') *(nl - 1) = '\0';

            char resp[256];
            if (strcmp(buf, "PING") == 0) {
                snprintf(resp, sizeof(resp), "PONG\n");
            } else if (strcmp(buf, "RNG") == 0) {
                char hex[33];
                get_rng_hex(hex);
                snprintf(resp, sizeof(resp), "RNG %s\n", hex);
            } else if (strncmp(buf, "ALLOC ", 6) == 0) {
                unsigned long long mb = 0, aid = 0;
                if (sscanf(buf + 6, "%llu %llu", &mb, &aid) >= 1) {
                    if (cmd_alloc((uint64_t)mb, (uint64_t)aid) == 0) {
                        snprintf(resp, sizeof(resp), "OK %" PRIu64 "\n", g_num_pages);
                    } else {
                        snprintf(resp, sizeof(resp), "ERR alloc_failed\n");
                    }
                } else {
                    snprintf(resp, sizeof(resp), "ERR bad_alloc\n");
                }
            } else if (strncmp(buf, "TOUCH ", 6) == 0) {
                double mb = 0.0;
                unsigned long long seed = 1, slp = 0;
                char mode[32] = "uniform";
                int nf = sscanf(buf + 6, "%lf %31s %llu %llu", &mb, mode, &seed, &slp);
                if (nf >= 1) {
                    cmd_touch(mb, mode, (uint64_t)seed, (uint64_t)slp);
                    snprintf(resp, sizeof(resp), "OK %" PRIu64 " %" PRIu64 "\n",
                             g_global_gen, g_ever_dirty_cnt);
                } else {
                    snprintf(resp, sizeof(resp), "ERR bad_touch\n");
                }
            } else if (strcmp(buf, "VERIFY_DIRTY") == 0) {
                /* Fast integrity check over ever-dirty pages only (avoids faulting
                 * all 131,072 cold golden pages during mid-run re-wakes!) */
                uint64_t bad = 0;
                uint64_t checked = 0;
                bool ok = true;
                for (uint64_t i = 0; i < g_num_pages; i++) {
                    if (g_ever_dirty && g_ever_dirty[i]) {
                        const uint8_t *p = g_mem + i * PAGE_SIZE_4K;
                        page_tag_t hdr, trl;
                        memcpy(&hdr, p, sizeof(hdr));
                        memcpy(&trl, p + PAGE_SIZE_4K - sizeof(trl), sizeof(trl));
                        uint64_t exp_gen = g_page_gen[i];
                        uint64_t exp_ck = compute_tag_cksum(g_agent_id, i, exp_gen);
                        if (hdr.magic != PAGE_MAGIC || trl.magic != PAGE_MAGIC ||
                            hdr.agent_id != g_agent_id || trl.agent_id != g_agent_id ||
                            hdr.page_idx != i || trl.page_idx != i ||
                            hdr.gen != exp_gen || trl.gen != exp_gen ||
                            hdr.checksum != exp_ck || trl.checksum != exp_ck) {
                            bad = i;
                            ok = false;
                            break;
                        }
                        checked++;
                    }
                }
                if (ok) {
                    snprintf(resp, sizeof(resp), "OK %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                             checked, g_ever_dirty_cnt, g_agent_id);
                } else {
                    snprintf(resp, sizeof(resp), "FAIL %" PRIu64 "\n", bad);
                }
            } else if (strcmp(buf, "VERIFY") == 0 || strcmp(buf, "VERIFY_ALL") == 0) {
                uint64_t bad = 0;
                if (verify_all_pages(&bad) == 0) {
                    snprintf(resp, sizeof(resp), "OK %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
                             g_num_pages, g_ever_dirty_cnt, g_agent_id);
                } else {
                    snprintf(resp, sizeof(resp), "FAIL %" PRIu64 "\n", bad);
                }
            } else if (strcmp(buf, "VERIFY_PAGES") == 0 || strcmp(buf, "VERIFY_PAGES_DIRTY") == 0) {
                /* Whole pages. The reply is that of VERIFY, with the sum after it. */
                uint64_t bad = 0, checked = 0, sum = 0;
                bool dirty_only = strcmp(buf, "VERIFY_PAGES_DIRTY") == 0;
                if (!g_mem) {
                    snprintf(resp, sizeof(resp), "ERR no_alloc\n");
                } else if (verify_pages_whole(dirty_only, &bad, &checked, &sum) == 0) {
                    snprintf(resp, sizeof(resp),
                             "OK %" PRIu64 " %" PRIu64 " %" PRIu64 " %016" PRIx64 "\n",
                             checked, g_ever_dirty_cnt, g_agent_id, sum);
                } else {
                    snprintf(resp, sizeof(resp), "FAIL %" PRIu64 "\n", bad);
                }
            } else if (strcmp(buf, "STATS") == 0) {
                snprintf(resp, sizeof(resp),
                         "STATS pages=%" PRIu64 " ever_dirty=%" PRIu64
                         " gen=%" PRIu64 " agent=%" PRIu64 "\n",
                         g_num_pages, g_ever_dirty_cnt, g_global_gen, g_agent_id);
            } else if (strncmp(buf, "SET_AGENT ", 10) == 0) {
                unsigned long long aid = 0;
                if (sscanf(buf + 10, "%llu", &aid) == 1) {
                    /* Re-tag existing clean pages only if requested for fresh fork identity */
                    g_agent_id = (uint64_t)aid;
                    snprintf(resp, sizeof(resp), "OK %" PRIu64 "\n", g_agent_id);
                } else {
                    snprintf(resp, sizeof(resp), "ERR bad_agent\n");
                }
            } else if (strcmp(buf, "QUIT") == 0) {
                write_str(cfd, "BYE\n");
                return;
            } else {
                snprintf(resp, sizeof(resp), "ERR unknown\n");
            }

            write_str(cfd, resp);

            size_t consumed = (size_t)(nl - buf) + 1;
            memmove(buf, buf + consumed, used - consumed);
            used -= consumed;
            buf[used] = '\0';
        }
        if (used >= sizeof(buf) - 1) used = 0;
    }
}

int main(void) {
#ifdef __linux__
    if (getpid() == 1) {
        (void)mount("proc", "/proc", "proc", 0, NULL);
        (void)mount("sysfs", "/sys", "sysfs", 0, NULL);
        (void)mount("devtmpfs", "/dev", "devtmpfs", 0, NULL);
    }
    signal(SIGPIPE, SIG_IGN);

    int sfd = socket(AF_VSOCK, SOCK_STREAM, 0);
    if (sfd < 0) {
        perror("socket AF_VSOCK");
        sleep(60);
        return 1;
    }
    struct sockaddr_vm addr;
    memset(&addr, 0, sizeof(addr));
    addr.svm_family = AF_VSOCK;
    addr.svm_port = VSOCK_PORT;
    addr.svm_cid = VMADDR_CID_ANY;

    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind AF_VSOCK");
        sleep(60);
        return 1;
    }
    if (listen(sfd, 16) != 0) {
        perror("listen AF_VSOCK");
        sleep(60);
        return 1;
    }

    for (;;) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            continue;
        }
        handle_client(cfd);
        close(cfd);
    }
#else
    (void)handle_client;
    fprintf(stderr, "memtouch_vsock is a Linux Firecracker guest binary\n");
    return 1;
#endif
}
