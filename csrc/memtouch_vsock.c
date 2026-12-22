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
 *
 * A line holds at most 1,023 bytes with its newline. The guest drops a longer
 * line whole, up to and including its newline, and answers nothing for it.
 * (The guest of 37ce9b9 dropped the first 1,023 bytes only and ran the rest
 * as a command of its own.)
 *
 * A line with a NUL byte gets no reply, and neither do the lines after it in
 * the same 1,023 bytes, as before. The line that crosses the end of those
 * 1,023 bytes is dropped whole, also when it is short. (The guest of 37ce9b9
 * ran its rest as a command.)
 *
 * Commands that tell which state of the guest a wake gave back. An <agent> and
 * an effect id are names of 1 to 31 characters (letters, digits, '_', '.', '-',
 * the first a letter or a digit); <n> is a decimal number with no sign:
 *   MARK <agent> <n>         keep (agent, n) in a variable and in the file
 *                            e3/mark of the tmpfs: e3/mark.tmp is written,
 *                            synced and renamed to e3/mark, the folder is
 *                            synced, and then the variable is set.
 *                            Reply: OK <agent> <n>
 *                            A failure before the rename removes e3/mark.tmp
 *                            and changes neither: ERR mark_file <errno>. A
 *                            failed sync of the folder after the rename:
 *                            ERR mark_dir_sync <errno>; the file then holds
 *                            the new mark, and so does the variable.
 *   READMARK                 Reply: OK <agent> <n> <file agent> <file n> <file bytes> <file path>
 *                            The first two are the variable, the next three are
 *                            read again from the file system. '-' = no mark was
 *                            set, or no file; '?' = the file holds other text.
 *   EFFECT <agent> <n|NEXT> [KEY]
 *                            Step n has an effect outside the VM. If the guest
 *                            holds the host's answer for (agent, n), it replies
 *                            OK <agent> <n> <effect id> kept
 *                            and asks nobody. If not, it asks the host on this
 *                            connection, before its reply:
 *                              guest: EFFECT_REQ <agent> <n> <key or ->
 *                              host:  EFFECT_ACK <agent> <n> <effect id>
 *                            keeps the answer in its memory and replies
 *                            OK <agent> <n> <effect id> asked
 *                            The host can refuse with EFFECT_NAK <reason>. The
 *                            replies then: ERR effect_refused, or
 *                            ERR effect_no_answer, or ERR effect_bad_answer.
 *                            The wire rule: the next line that the connection
 *                            sends after an EFFECT_REQ is the host's answer,
 *                            whatever it holds. A command sent in its place is
 *                            read as a wrong answer, and is not run. The guest
 *                            waits 10 s in all for that line (not 10 s for
 *                            each read). An answer with a NUL byte, or of more
 *                            than 159 bytes, is a wrong answer.
 *                            NEXT is the number after the highest n that the
 *                            guest holds for the agent. With KEY the request
 *                            carries the idempotence key <agent>.<n>. A guest
 *                            that went back to an earlier state does not hold
 *                            the answer, so it asks again by itself.
 *   EFFECTS                  Reply: OK <kept> <asked> [<agent>:<n>:<effect id>]...
 *                            the answers held (the last 64), the oldest first.
 *   FRAMES                   Reply: OK touched=<pages written after ALLOC>
 *                            present=<of these, in RAM> phys_2m=<distinct 2-MiB
 *                            frames of the guest's physical memory that hold
 *                            them> phys_runs=<runs of physical pages that follow
 *                            the virtual order> virt_2m=<distinct 2-MiB regions
 *                            of virtual addresses> pfn=<yes|hidden|nofile|none>
 *                            From /proc/self/pagemap. pfn=hidden: the kernel
 *                            gives this process no frame numbers, and phys_2m
 *                            and phys_runs are 0.
 */

#define VSOCK_PORT   5252
#define PAGE_SIZE_4K 4096ULL
#define PAGE_MAGIC   0x434F4C4F43504732ULL
#define NAME_MAX_LEN 32 /* an agent or an effect id with its end byte */
#define EFFECT_SLOTS 64
#define MARK_PATH_MAX 512 /* the mark file's path with its end byte; a host test's folder can be long */
#define FRAME_SHIFT  9  /* 512 pages of 4 KiB are one frame of 2 MiB */
#define FRAME_LIMIT  (1ULL << 24) /* frames below 32 TiB of physical address */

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

/* The mark: in this variable and in the file g_mark_dir/mark. The init sets the
 * folder; a host test sets its own folder, its own pagemap file and its own wait. */
static const char *g_mark_dir = "/run/e3";
static char g_mark_agent[NAME_MAX_LEN];
static uint64_t g_mark_n = 0;
static bool g_mark_set = false;

/* The host's answers to EFFECT, in the guest's memory only. A ring: answer
 * number k is in slot k % EFFECT_SLOTS. */
typedef struct {
    char agent[NAME_MAX_LEN];
    uint64_t n;
    char id[NAME_MAX_LEN];
} effect_t;

static effect_t g_effects[EFFECT_SLOTS];
static uint64_t g_effects_asked = 0;
static int g_effect_wait_ms = 10000;

static const char *g_pagemap_path = "/proc/self/pagemap";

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
        /* An ALLOC that fails below leaves no heap. The counters stay, so STATS
         * answers as before; the checks refuse to read the heap. */
        g_page_gen = NULL;
        g_ever_dirty = NULL;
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
        free(g_page_gen);
        free(g_ever_dirty);
        g_page_gen = NULL;
        g_ever_dirty = NULL;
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

/* A name: an agent or an effect id (see the list of commands). */
static bool name_ok(const char *s) {
    size_t len = strlen(s);
    if (len == 0 || len >= NAME_MAX_LEN) return false;
    for (size_t i = 0; i < len; i++) {
        char c = s[i];
        bool alnum = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        if (!alnum && (i == 0 || (c != '_' && c != '.' && c != '-'))) return false;
    }
    return true;
}

/* Copy a name that name_ok() passed. */
static void name_copy(char dst[NAME_MAX_LEN], const char *src) {
    size_t len = strlen(src);
    if (len >= NAME_MAX_LEN) len = NAME_MAX_LEN - 1;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

/* A decimal number below 2^64 with no sign and no leading zero. */
static bool parse_u64(const char *s, uint64_t *out) {
    if (*s == '\0' || (s[0] == '0' && s[1] != '\0')) return false;
    uint64_t v = 0;
    for (; *s; s++) {
        if (*s < '0' || *s > '9') return false;
        uint64_t d = (uint64_t)(*s - '0');
        if (v > (UINT64_MAX - d) / 10) return false;
        v = v * 10 + d;
    }
    *out = v;
    return true;
}

/* Split s at its spaces, in place. The number of words, or -1 for more than max. */
static int split_words(char *s, char *words[], int max) {
    int n = 0;
    while (*s) {
        while (*s == ' ') s++;
        if (*s == '\0') break;
        if (n == max) return -1;
        words[n++] = s;
        while (*s && *s != ' ') s++;
        if (*s) *s++ = '\0';
    }
    return n;
}

static int mark_path(char *out, size_t out_sz) {
    int len = snprintf(out, out_sz, "%s/mark", g_mark_dir);
    return (len < 0 || (size_t)len >= out_sz) ? -1 : 0;
}

/* "<agent> <n>\n" into the mark file. The text goes to mark.tmp, which is
 * synced, closed and renamed to mark; then the folder is synced. Returns 0;
 * or the errno of a failure before the rename (mark.tmp is removed, and the
 * mark file is as it was); or -errno if only the sync of the folder failed,
 * after the rename (the mark file holds the new text). */
static int mark_write_file(const char *agent, uint64_t n) {
    char path[MARK_PATH_MAX], tmp[MARK_PATH_MAX + 8], text[64];
    if (mark_path(path, sizeof(path)) != 0) return ENAMETOOLONG;
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (mkdir(g_mark_dir, 0755) != 0 && errno != EEXIST) return errno;
    int len = snprintf(text, sizeof(text), "%s %" PRIu64 "\n", agent, n);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return errno;
    int err = 0;
    size_t off = 0;
    while (off < (size_t)len) {
        ssize_t w = write(fd, text + off, (size_t)len - off);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) {
            err = (w < 0) ? errno : EIO;
            break;
        }
        off += (size_t)w;
    }
    if (err == 0 && fsync(fd) != 0) err = errno;
    if (close(fd) != 0 && err == 0) err = errno;
    if (err == 0 && rename(tmp, path) != 0) err = errno;
    if (err != 0) {
        (void)unlink(tmp);
        return err;
    }
    int dfd = open(g_mark_dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return -errno;
    if (fsync(dfd) != 0) err = -errno;
    close(dfd);
    return err;
}

/* READMARK: the variable, then the file as the file system gives it now. */
static void cmd_readmark(int cfd) {
    char path[MARK_PATH_MAX], out[MARK_PATH_MAX + 192];
    char v_agent[NAME_MAX_LEN] = "-", v_n[24] = "-";
    char f_agent[NAME_MAX_LEN] = "-", f_n[24] = "-", f_size[24] = "-";
    if (g_mark_set) {
        name_copy(v_agent, g_mark_agent);
        snprintf(v_n, sizeof(v_n), "%" PRIu64, g_mark_n);
    }
    int fd = -1;
    if (mark_path(path, sizeof(path)) == 0) {
        fd = open(path, O_RDONLY | O_CLOEXEC);
    } else {
        snprintf(path, sizeof(path), "-");
    }
    if (fd >= 0) {
        char text[96];
        struct stat st;
        bool sized = fstat(fd, &st) == 0;
        ssize_t got = read(fd, text, sizeof(text) - 1);
        close(fd);
        if (sized) snprintf(f_size, sizeof(f_size), "%lld", (long long)st.st_size);
        snprintf(f_agent, sizeof(f_agent), "?");
        snprintf(f_n, sizeof(f_n), "?");
        /* The whole file must be one line "<agent> <n>\n" and nothing else. */
        if (sized && got > 1 && (long long)got == (long long)st.st_size && text[got - 1] == '\n' &&
            memchr(text, '\0', (size_t)got) == NULL) {
            text[got - 1] = '\0';
            char *sp = strchr(text, ' ');
            uint64_t n = 0;
            if (sp != NULL) {
                *sp = '\0';
                if (name_ok(text) && parse_u64(sp + 1, &n)) {
                    name_copy(f_agent, text);
                    snprintf(f_n, sizeof(f_n), "%" PRIu64, n);
                }
            }
        }
    }
    snprintf(out, sizeof(out), "OK %s %s %s %s %s %s\n", v_agent, v_n, f_agent, f_n, f_size, path);
    write_str(cfd, out);
}

static uint64_t effects_kept(void) {
    return g_effects_asked < EFFECT_SLOTS ? g_effects_asked : EFFECT_SLOTS;
}

static const effect_t *effect_find(const char *agent, uint64_t n) {
    for (uint64_t k = 0; k < effects_kept(); k++) {
        const effect_t *e = &g_effects[k];
        if (e->n == n && strcmp(e->agent, agent) == 0) return e;
    }
    return NULL;
}

/* NEXT: the number after the highest n that the guest holds for the agent. */
static bool effect_next(const char *agent, uint64_t *n) {
    uint64_t top = 0;
    for (uint64_t k = 0; k < effects_kept(); k++) {
        const effect_t *e = &g_effects[k];
        if (strcmp(e->agent, agent) == 0 && e->n > top) top = e->n;
    }
    if (top == UINT64_MAX) return false;
    *n = top + 1;
    return true;
}

static int64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

/* The next line of the connection: from buf first, then from the socket, for
 * at most g_effect_wait_ms in all. 0 and the line in out; 1 for a line that
 * does not fit in out or holds a NUL byte (it is taken and dropped); -1 for no
 * line. A line that fills buf is dropped up to its newline: *drop is true
 * while that newline has not come, and the caller drops the rest. */
static int next_line(int cfd, char *buf, size_t *used, size_t cap, char *out, size_t out_sz, bool *drop) {
    const int64_t deadline = now_ms() + g_effect_wait_ms;
    for (;;) {
        char *nl = memchr(buf, '\n', *used);
        if (nl != NULL) {
            size_t len = (size_t)(nl - buf);
            size_t consumed = len + 1;
            int rc = (*drop || memchr(buf, '\0', len) != NULL) ? 1 : 0;
            *drop = false;
            if (len > 0 && buf[len - 1] == '\r') len--;
            if (len >= out_sz) rc = 1;
            if (rc == 0) {
                memcpy(out, buf, len);
                out[len] = '\0';
            }
            memmove(buf, buf + consumed, *used - consumed);
            *used -= consumed;
            buf[*used] = '\0';
            return rc;
        }
        if (*used >= cap - 1) {
            *used = 0;
            buf[0] = '\0';
            *drop = true;
        }
        int64_t left = deadline - now_ms();
        if (left <= 0) return -1;
        struct pollfd p = {.fd = cfd, .events = POLLIN, .revents = 0};
        int ready = poll(&p, 1, (int)left);
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0) return -1;
        ssize_t r = read(cfd, buf + *used, cap - 1 - *used);
        if (r <= 0) return -1;
        *used += (size_t)r;
        buf[*used] = '\0';
    }
}

/* EFFECT <agent> <n|NEXT> [KEY]. args is a copy of the words after the command.
 * buf holds what the connection sent after the command: the host's answer is
 * its next line. The answer is kept only after the host gave it, so a request
 * with no answer is asked again the next time. */
static void cmd_effect(int cfd, char *args, char *buf, size_t *used, size_t cap, bool *drop) {
    char *w[3];
    char agent[NAME_MAX_LEN], line[160], ans[160];
    uint64_t n = 0;
    int nw = split_words(args, w, 3);
    bool ok = nw >= 2 && name_ok(w[0]) && (nw == 2 || strcmp(w[2], "KEY") == 0);
    if (ok) ok = (strcmp(w[1], "NEXT") == 0) ? effect_next(w[0], &n) : parse_u64(w[1], &n);
    if (!ok) {
        write_str(cfd, "ERR bad_effect\n");
        return;
    }
    name_copy(agent, w[0]);

    const effect_t *held = effect_find(agent, n);
    if (held != NULL) {
        snprintf(line, sizeof(line), "OK %s %" PRIu64 " %s kept\n", agent, n, held->id);
        write_str(cfd, line);
        return;
    }

    if (nw == 3) {
        snprintf(line, sizeof(line), "EFFECT_REQ %s %" PRIu64 " %s.%" PRIu64 "\n", agent, n, agent, n);
    } else {
        snprintf(line, sizeof(line), "EFFECT_REQ %s %" PRIu64 " -\n", agent, n);
    }
    write_str(cfd, line);

    int got = next_line(cfd, buf, used, cap, ans, sizeof(ans), drop);
    if (got < 0) {
        write_str(cfd, "ERR effect_no_answer\n");
        return;
    }
    char *a[4];
    uint64_t an = 0;
    if (got == 0 && strncmp(ans, "EFFECT_NAK", 10) == 0) {
        write_str(cfd, "ERR effect_refused\n");
        return;
    }
    if (got != 0 || split_words(ans, a, 4) != 4 || strcmp(a[0], "EFFECT_ACK") != 0 || strcmp(a[1], agent) != 0 ||
        !parse_u64(a[2], &an) || an != n || !name_ok(a[3])) {
        write_str(cfd, "ERR effect_bad_answer\n");
        return;
    }
    effect_t *e = &g_effects[g_effects_asked % EFFECT_SLOTS];
    name_copy(e->agent, agent);
    e->n = n;
    name_copy(e->id, a[3]);
    g_effects_asked++;
    snprintf(line, sizeof(line), "OK %s %" PRIu64 " %s asked\n", e->agent, e->n, e->id);
    write_str(cfd, line);
}

/* EFFECTS: the answers held, the oldest first, as one line. */
static void cmd_effects(int cfd) {
    static char out[EFFECT_SLOTS * 96 + 64];
    uint64_t kept = effects_kept();
    int off = snprintf(out, sizeof(out), "OK %" PRIu64 " %" PRIu64, kept, g_effects_asked);
    for (uint64_t k = g_effects_asked - kept; k < g_effects_asked; k++) {
        const effect_t *e = &g_effects[k % EFFECT_SLOTS];
        off += snprintf(out + off, sizeof(out) - (size_t)off, " %s:%" PRIu64 ":%s", e->agent, e->n, e->id);
    }
    snprintf(out + off, sizeof(out) - (size_t)off, "\n");
    write_str(cfd, out);
}

/* The pagemap entry of the page with virtual page number vpn; 0 if the file has none. */
static uint64_t pagemap_entry(int fd, uint64_t vpn) {
    uint64_t e = 0;
    if (pread(fd, &e, sizeof(e), (off_t)(vpn * sizeof(e))) != (ssize_t)sizeof(e)) return 0;
    return e;
}

/* The frame number of a page that is in RAM; 0 for a page that is not, and for
 * a page whose frame number the kernel does not give to this process. */
static uint64_t pagemap_pfn(uint64_t entry) {
    return (entry >> 63) ? (entry & ((1ULL << 55) - 1)) : 0;
}

/* FRAMES: where the pages written after ALLOC are in the guest's physical
 * memory. The walk is in the order of the virtual addresses. */
static void cmd_frames(char *resp, size_t resp_sz) {
    if (!g_mem) {
        snprintf(resp, resp_sz, "ERR no_alloc\n");
        return;
    }
    if (sysconf(_SC_PAGESIZE) != (long)PAGE_SIZE_4K) {
        snprintf(resp, resp_sz, "ERR frames_page_size\n");
        return;
    }
    const uint64_t base_vpn = (uint64_t)(uintptr_t)g_mem / PAGE_SIZE_4K;
    uint64_t touched = 0, present = 0, with_pfn = 0, virt = 0, phys = 0, runs = 0;
    uint64_t last_region = UINT64_MAX, max_frame = 0, prev_pfn = 0, prev_idx = 0;
    int fd = open(g_pagemap_path, O_RDONLY | O_CLOEXEC);

    for (uint64_t i = 0; i < g_num_pages; i++) {
        if (!(g_ever_dirty && g_ever_dirty[i])) continue;
        touched++;
        uint64_t vpn = base_vpn + i;
        if ((vpn >> FRAME_SHIFT) != last_region) {
            last_region = vpn >> FRAME_SHIFT;
            virt++;
        }
        if (fd < 0) continue;
        uint64_t entry = pagemap_entry(fd, vpn);
        if (!(entry >> 63)) continue;
        present++;
        uint64_t pfn = pagemap_pfn(entry);
        if (pfn == 0) continue;
        /* A run goes on while the frame numbers step as the page indexes do. */
        if (with_pfn == 0 || pfn - prev_pfn != i - prev_idx) runs++;
        with_pfn++;
        prev_pfn = pfn;
        prev_idx = i;
        if ((pfn >> FRAME_SHIFT) > max_frame) max_frame = pfn >> FRAME_SHIFT;
    }

    if (with_pfn > 0) {
        /* The distinct frames: a second walk that marks each one in a bitmap. */
        uint8_t *seen = (max_frame < FRAME_LIMIT) ? (uint8_t *)calloc((size_t)(max_frame / 8 + 1), 1) : NULL;
        if (seen == NULL) {
            close(fd);
            snprintf(resp, resp_sz, "ERR frames_range\n");
            return;
        }
        for (uint64_t i = 0; i < g_num_pages; i++) {
            if (!g_ever_dirty[i]) continue;
            uint64_t pfn = pagemap_pfn(pagemap_entry(fd, base_vpn + i));
            uint64_t frame = pfn >> FRAME_SHIFT;
            /* A page that moved between the two walks can be past the bitmap. */
            if (pfn == 0 || frame > max_frame) continue;
            if (!(seen[frame / 8] & (1u << (frame % 8)))) {
                seen[frame / 8] |= (uint8_t)(1u << (frame % 8));
                phys++;
            }
        }
        free(seen);
    }
    if (fd >= 0) close(fd);

    const char *pfn_word = (fd < 0) ? "nofile" : (with_pfn > 0) ? "yes" : (present > 0) ? "hidden" : "none";
    snprintf(resp, resp_sz,
             "OK touched=%" PRIu64 " present=%" PRIu64 " phys_2m=%" PRIu64 " phys_runs=%" PRIu64
             " virt_2m=%" PRIu64 " pfn=%s\n",
             touched, present, phys, runs, virt, pfn_word);
}

static void handle_client(int cfd) {
    char buf[1024];
    size_t used = 0;
    bool drop = false; /* the rest of a line that did not fit in buf comes */
    for (;;) {
        ssize_t r = read(cfd, buf + used, sizeof(buf) - 1 - used);
        if (r <= 0) break;
        used += (size_t)r;
        buf[used] = '\0';

        if (drop) {
            char *end = memchr(buf, '\n', used);
            size_t taken = (end != NULL) ? (size_t)(end - buf) + 1 : used;
            memmove(buf, buf + taken, used - taken);
            used -= taken;
            buf[used] = '\0';
            drop = (end == NULL);
        }

        char *nl;
        while (!drop && (nl = strchr(buf, '\n')) != NULL) {
            *nl = '\0';
            if (nl > buf && *(nl - 1) == '\r') *(nl - 1) = '\0';

            char resp[256];
            bool answered = false; /* a command that wrote its own reply */
            if (strncmp(buf, "EFFECT ", 7) == 0) {
                /* The host's answer is the next line of this connection, so
                 * the command leaves buf before the guest asks. */
                char args[128];
                size_t len = strlen(buf + 7);
                bool fits = len < sizeof(args);
                if (fits) memcpy(args, buf + 7, len + 1);
                size_t taken = (size_t)(nl - buf) + 1;
                memmove(buf, buf + taken, used - taken);
                used -= taken;
                buf[used] = '\0';
                if (fits) {
                    cmd_effect(cfd, args, buf, &used, sizeof(buf), &drop);
                } else {
                    write_str(cfd, "ERR bad_effect\n");
                }
                continue;
            }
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
            } else if (!g_mem && g_num_pages > 0 &&
                       (strcmp(buf, "VERIFY_DIRTY") == 0 || strcmp(buf, "VERIFY") == 0 ||
                        strcmp(buf, "VERIFY_ALL") == 0)) {
                /* An ALLOC failed after an earlier one: the heap is gone, the
                 * page count is not. The guest of 37ce9b9 read a null pointer here. */
                snprintf(resp, sizeof(resp), "ERR no_alloc\n");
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
            } else if (strncmp(buf, "MARK ", 5) == 0) {
                char *w[2];
                char agent[NAME_MAX_LEN] = "";
                uint64_t n = 0;
                int err = 0;
                bool ok = split_words(buf + 5, w, 2) == 2 && name_ok(w[0]) && parse_u64(w[1], &n);
                if (ok) name_copy(agent, w[0]);
                if (!ok) {
                    snprintf(resp, sizeof(resp), "ERR bad_mark\n");
                } else if ((err = mark_write_file(agent, n)) > 0) {
                    snprintf(resp, sizeof(resp), "ERR mark_file %d\n", err);
                } else {
                    /* The variable changes after the rename, so it holds what
                     * the file holds, also when only the folder sync failed. */
                    name_copy(g_mark_agent, agent);
                    g_mark_n = n;
                    g_mark_set = true;
                    if (err < 0) {
                        snprintf(resp, sizeof(resp), "ERR mark_dir_sync %d\n", -err);
                    } else {
                        snprintf(resp, sizeof(resp), "OK %s %" PRIu64 "\n", g_mark_agent, g_mark_n);
                    }
                }
            } else if (strcmp(buf, "READMARK") == 0) {
                cmd_readmark(cfd);
                answered = true;
            } else if (strcmp(buf, "EFFECTS") == 0) {
                cmd_effects(cfd);
                answered = true;
            } else if (strcmp(buf, "FRAMES") == 0) {
                cmd_frames(resp, sizeof(resp));
            } else if (strcmp(buf, "QUIT") == 0) {
                write_str(cfd, "BYE\n");
                return;
            } else {
                snprintf(resp, sizeof(resp), "ERR unknown\n");
            }

            if (!answered) write_str(cfd, resp);

            size_t consumed = (size_t)(nl - buf) + 1;
            memmove(buf, buf + consumed, used - consumed);
            used -= consumed;
            buf[used] = '\0';
        }
        if (used >= sizeof(buf) - 1) {
            /* A full buffer is dropped, as before. It ends inside a line unless
             * its last byte is a newline, and the rest of that line is dropped
             * up to its newline. The buffer can hold a newline and still end
             * inside a line: strchr does not reach a newline behind a NUL byte,
             * so the bytes after that newline are the start of a later line. */
            drop = buf[used - 1] != '\n';
            used = 0;
        }
    }
}

int main(void) {
#ifdef __linux__
    if (getpid() == 1) {
        (void)mount("proc", "/proc", "proc", 0, NULL);
        (void)mount("sysfs", "/sys", "sysfs", 0, NULL);
        (void)mount("devtmpfs", "/dev", "devtmpfs", 0, NULL);
        /* A tmpfs for the mark file. Its pages are guest memory, so a snapshot
         * holds the file as it holds the variable. The root file system is
         * read-only: the image must have the folder /run. An image without it
         * gets the tmpfs at /tmp, and READMARK tells the path. */
        (void)mkdir("/run", 0755);
        if (mount("tmpfs", "/run", "tmpfs", MS_NOSUID | MS_NODEV, "mode=0755") != 0 &&
            mount("tmpfs", "/tmp", "tmpfs", MS_NOSUID | MS_NODEV, "mode=0755") == 0) {
            g_mark_dir = "/tmp/e3";
        }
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
