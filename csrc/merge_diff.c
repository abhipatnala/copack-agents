#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "io_gate_shm.h"

/*
 * merge_diff: crash-safe sparse extent merger (SEEK_DATA / SEEK_HOLE) for
 * Firecracker incremental Diff snapshots.
 *
 * A snapshot generation is the set {target pages, dirty bitmap, vmstate}.
 * merge_diff moves the target (mem.delta in UFFD mode, mem.full in File mode)
 * from generation k to k+1 so that a kill or a power loss at any point leaves
 * either generation k or generation k+1 on disk, never a mix:
 *
 *   1. PREPARE. Pages that generation k does not reference (bitmap bit clear)
 *      are written in place: generation k cannot see them. Pages that
 *      generation k does reference are appended to a redo journal
 *      (<target>.redo.tmp) together with the new bitmap and the new vmstate.
 *      The target is fdatasync()ed, then the journal.
 *   2. COMMIT. rename(<target>.redo.tmp, <target>.redo) + fsync(directory).
 *      This single rename is the commit point of generation k+1.
 *   3. APPLY (idempotent). Journal pages are copied into the target and
 *      synced. Bitmap, vmstate and the generation record (<target>.gen) are
 *      each replaced with write-new + fdatasync + rename, the directory is
 *      synced, and the journal is unlinked last.
 *
 * `--recover` finishes step 3 from a committed journal (roll forward) or
 * drops an uncommitted one (generation k is untouched). The pager refuses to
 * start while <target>.redo exists. The bitmap is never mapped MAP_SHARED, so
 * no bit can become durable before the data it points to.
 *
 * In File mode there is no bitmap, so generation k references every page and
 * every merged page goes through the journal.
 *
 * Optional --direct mode writes the target with O_DIRECT on a 4 KiB-aligned
 * 2 MiB buffer; default buffered pwrite + fdatasync + POSIX_FADV_DONTNEED
 * coalesces scattered 4 KiB diffs while dropping page cache.
 */

#define PAGE_SIZE_4K 4096ULL
#define BUF_BYTES    (2ULL * 1024ULL * 1024ULL)
#define PATH_BUF     1200
#define VMSTATE_MAX  (256ULL * 1024ULL * 1024ULL)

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

/* ---- Fault injection for the crash tests --------------------------------
 * COPACK_FAULT_KILL_AT=N  SIGKILL this process just before durability step N.
 * COPACK_FAULT_TORN=1     with KILL_AT on a pwrite: write the first half, then die.
 * COPACK_FAULT_LOG=1      print one "FAULTPOINT n <step>" line per step to stderr.
 * Unset in production: the cost is one counter increment per step. */
static long g_fault_kill_at = -1;
static long g_fault_ops = 0;
static bool g_fault_torn = false;
static bool g_fault_log = false;

/* A stop before a named step, for a crash driver that acts at that step:
 * COPACK_FAULT_STOP_AT=<step>    one name of STOP_STEPS, as written there
 * COPACK_FAULT_STOP_MARKER=PATH  a file that does not exist yet; needed with STOP_AT
 * COPACK_FAULT_STOP_NTH=N        stop the N-th time that the step is reached (default 1)
 * COPACK_FAULT_STOP_AGENT=TEXT   copied into the marker; [A-Za-z0-9_.-], at most 64
 * At the step the helper makes the marker ("create, fail if it exists"), writes
 * one JSON line, syncs the file and its folder, and stops itself with SIGSTOP.
 * SIGCONT goes on with the step; SIGKILL ends the helper with the step not done.
 * A marker that exists already makes no stop. Read only when STOP_AT is set. */
static const char *const STOP_STEPS[] = {
    "pwrite target (new page, in place)", "pwrite journal (page image)",
    "fdatasync target (new pages)", "fdatasync target (base image)", "fdatasync gen (old record)",
    "pwrite journal (page index)", "pwrite journal (new bitmap)", "pwrite journal (new vmstate)",
    "pwrite journal (header)", "fdatasync journal", "rename journal (COMMIT)", "fsync dir (commit)",
    "pwrite target (redo page)", "fdatasync target (redo pages)",
    "pwrite bitmap.tmp", "fdatasync bitmap.tmp", "rename bitmap",
    "pwrite vmstate.tmp", "fdatasync vmstate.tmp", "rename vmstate",
    "pwrite gen.tmp", "fdatasync gen.tmp", "rename gen",
    "fsync dir (apply)", "fsync bitmap dir (apply)", "fsync vmstate dir (apply)", "unlink journal",
};
#define N_STOP_STEPS (sizeof(STOP_STEPS) / sizeof(STOP_STEPS[0]))
static const char *g_stop_at = NULL;
static const char *g_stop_marker = NULL;
static const char *g_stop_agent = "";
static long g_stop_nth = 1;
static long g_stop_seen = 0;
static uint64_t g_stop_gen = 0;    /* the generation that this run writes, when known */
static bool g_stop_recover = false;

/* Returns 0, or 2 after it printed why the stop's variables are refused. */
static int fault_init(void) {
    const char *k = getenv("COPACK_FAULT_KILL_AT");
    if (k && *k) g_fault_kill_at = strtol(k, NULL, 10);
    const char *t = getenv("COPACK_FAULT_TORN");
    g_fault_torn = (t && *t == '1');
    const char *l = getenv("COPACK_FAULT_LOG");
    g_fault_log = (l && *l == '1');

    const char *s = getenv("COPACK_FAULT_STOP_AT");
    if (!s || !*s) return 0;
    bool known = false;
    for (size_t i = 0; i < N_STOP_STEPS; i++) known = known || strcmp(s, STOP_STEPS[i]) == 0;
    if (!known) {
        fprintf(stderr, "merge_diff: COPACK_FAULT_STOP_AT is not a step name: %s\nThe step names, in order:\n", s);
        for (size_t i = 0; i < N_STOP_STEPS; i++) fprintf(stderr, "  %s\n", STOP_STEPS[i]);
        return 2;
    }
    const char *m = getenv("COPACK_FAULT_STOP_MARKER");
    if (!m || !*m) {
        fprintf(stderr, "merge_diff: COPACK_FAULT_STOP_AT needs COPACK_FAULT_STOP_MARKER, the path of the marker\n");
        return 2;
    }
    const char *n = getenv("COPACK_FAULT_STOP_NTH");
    if (n && *n) {
        char *end = NULL;
        errno = 0;
        long long v = strtoll(n, &end, 10);
        if (errno != 0 || end == n || *end != '\0' || v < 1 || v > 2147483647LL || n[0] < '0' || n[0] > '9') {
            fprintf(stderr, "merge_diff: COPACK_FAULT_STOP_NTH needs a whole number of 1 to 2147483647, got %s\n", n);
            return 2;
        }
        g_stop_nth = (long)v;
    }
    const char *a = getenv("COPACK_FAULT_STOP_AGENT");
    if (a) {
        size_t len = strlen(a);
        bool ok = len <= 64;
        for (size_t i = 0; ok && i < len; i++) {
            char c = a[i];
            ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                 c == '_' || c == '.' || c == '-';
        }
        if (!ok) {
            fprintf(stderr, "merge_diff: COPACK_FAULT_STOP_AGENT may hold only A-Z a-z 0-9 _ . - and at most "
                            "64 characters\n");
            return 2;
        }
        g_stop_agent = a;
    }
    g_stop_at = s;
    g_stop_marker = m;
    return 0;
}

static void die_now(void) {
    fflush(NULL);
    kill(getpid(), SIGKILL);
    for (;;) pause();
}

static int pwrite_raw(int fd, const void *buf, size_t len, off_t off);
static int dir_of(const char *path, char *out, size_t out_len);

/* Make the marker, make it durable, and stop. No stop when the marker cannot be made,
 * and then no marker either: a marker on disk always means a stop. */
static void stop_here(const char *step) {
    char dir[PATH_BUF];
    if (dir_of(g_stop_marker, dir, sizeof(dir)) != 0) {
        /* Named before the marker exists, so that a path too long for it leaves no marker. */
        fprintf(stderr, "merge_diff: no stop before %s: the folder of the marker %s cannot be named "
                        "(its path is too long)\n", step, g_stop_marker);
        return;
    }
    int fd = open(g_stop_marker, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) {
        if (errno != EEXIST)
            fprintf(stderr, "merge_diff: no stop before %s: cannot make %s: %s\n", step, g_stop_marker,
                    strerror(errno));
        return;
    }
    uint64_t ns = now_ns();
    char line[512];
    int len = snprintf(line, sizeof(line),
                       "{\"schema\": \"copack-helper-stop/1\", \"agent\": \"%s\", \"gen\": %" PRIu64
                       ", \"step\": \"%s\", \"nth\": %ld, \"pid\": %ld, \"mono_ms\": %" PRIu64 ".%06" PRIu64
                       ", \"recover\": %s}\n",
                       g_stop_agent, g_stop_gen, step, g_stop_nth, (long)getpid(), (uint64_t)(ns / 1000000U),
                       (uint64_t)(ns % 1000000U), g_stop_recover ? "true" : "false");
    bool ok = len > 0 && (size_t)len < sizeof(line) && pwrite_raw(fd, line, (size_t)len, 0) == 0;
    ok = ok && fsync(fd) == 0;
    close(fd);
    if (ok) {
        int dfd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        ok = dfd >= 0 && fsync(dfd) == 0;
        if (dfd >= 0) close(dfd);
    }
    if (!ok) {
        /* The helper does not stop, so the marker must not say that it did. */
        int saved = errno;
        bool gone = unlink(g_stop_marker) == 0;
        fprintf(stderr, "merge_diff: no stop before %s: the marker %s could not be written and synced (%s)%s\n",
                step, g_stop_marker, strerror(saved), gone ? "; it was removed" : "; it could not be removed");
        return;
    }
    fflush(NULL);
    kill(getpid(), SIGSTOP);
}

/* Returns true when the caller is the step chosen to die. */
static bool fault_point(const char *step) {
    g_fault_ops++;
    if (g_fault_log) fprintf(stderr, "FAULTPOINT %ld %s\n", g_fault_ops, step);
    if (g_stop_at && strcmp(step, g_stop_at) == 0 && ++g_stop_seen == g_stop_nth) stop_here(step);
    return g_fault_kill_at > 0 && g_fault_ops == g_fault_kill_at;
}

static inline void bm_set_range(uint8_t *bm, uint64_t total_pages,
                                uint64_t off, uint64_t len) {
    if (!bm || len == 0) return;
    uint64_t first = off / PAGE_SIZE_4K;
    uint64_t last = (off + len + PAGE_SIZE_4K - 1) / PAGE_SIZE_4K;
    if (last > total_pages) last = total_pages;
    for (uint64_t p = first; p < last; p++) {
        bm[p >> 3] |= (uint8_t)(1U << (p & 7U));
    }
}

static inline bool bm_test(const uint8_t *bm, uint64_t total_pages, uint64_t p) {
    if (!bm || p >= total_pages) return false;
    return (bm[p >> 3] & (uint8_t)(1U << (p & 7U))) != 0;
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

static int pwrite_raw(int fd, const void *buf, size_t len, off_t off) {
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

/* Every write, sync, rename and unlink that matters for durability goes
 * through one of the x_* wrappers, so each one is a fault point. */
static int x_pwrite(int fd, const void *buf, size_t len, off_t off, const char *step) {
    if (fault_point(step)) {
        if (g_fault_torn && len >= 2 * PAGE_SIZE_4K) {
            size_t half = (len / 2) & ~((size_t)PAGE_SIZE_4K - 1);
            (void)pwrite_raw(fd, buf, half, off);
        }
        die_now();
    }
    return pwrite_raw(fd, buf, len, off);
}

static int x_sync(int fd, const char *step) {
    if (fault_point(step)) die_now();
    return fdatasync(fd);
}

static int x_rename(const char *from, const char *to, const char *step) {
    if (fault_point(step)) die_now();
    return rename(from, to);
}

static int x_unlink(const char *path, const char *step) {
    if (fault_point(step)) die_now();
    return unlink(path);
}

static int dir_of(const char *path, char *out, size_t out_len) {
    const char *slash = strrchr(path, '/');
    if (!slash) {
        if (out_len < 2) return -1;
        strcpy(out, ".");
        return 0;
    }
    size_t n = (size_t)(slash - path);
    if (n == 0) n = 1; /* "/file" -> "/" */
    if (n + 1 > out_len) return -1;
    memcpy(out, path, n);
    out[n] = '\0';
    return 0;
}

static int x_sync_dir_of(const char *path, const char *step) {
    char dir[PATH_BUF];
    if (dir_of(path, dir, sizeof(dir)) != 0) return -1;
    int dfd = open(dir, O_RDONLY | O_DIRECTORY);
    if (dfd < 0) return -1;
    if (fault_point(step)) die_now();
    int rc = fsync(dfd);
    close(dfd);
    return rc;
}

/* ---- Checksums ---------------------------------------------------------- */

static uint32_t g_crc_table[256];
static bool g_crc_ready = false;

static uint32_t crc32_update(uint32_t crc, const void *data, size_t len) {
    /* Standard reflected CRC-32 (polynomial 0xEDB88320), same as zlib.crc32. */
    if (!g_crc_ready) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            g_crc_table[i] = c;
        }
        g_crc_ready = true;
    }
    const uint8_t *p = (const uint8_t *)data;
    crc = ~crc;
    for (size_t i = 0; i < len; i++) crc = g_crc_table[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8);
    return ~crc;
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

/* Order-dependent 64-bit sum over the journaled (page index, page image) pairs. */
static inline uint64_t journal_sum_step(uint64_t sum, uint64_t page_idx, const uint8_t *page) {
    uint64_t h1 = 0, h2 = 0;
    hash_page_128(page, &h1, &h2);
    sum = (sum ^ h1 ^ (page_idx * 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
    sum ^= sum >> 29;
    sum = (sum ^ h2) * 0x94d049bb133111ebULL;
    sum ^= sum >> 31;
    return sum;
}

/* ---- NVMe I/O gate ------------------------------------------------------- */

static uint64_t g_gate_stale_ns = 120ULL * 1000000000ULL;

static bool io_gate_busy(const coloc_io_gate_t *gate) {
    if (__atomic_load_n(&gate->active_kv_reads, __ATOMIC_ACQUIRE) <= 0) return false;
    /* Same rule as NVMeIOGate.yield_if_kv_busy(): a holder that last entered
     * more than the stale timeout ago is treated as crashed. last_kv_ns is
     * CLOCK_MONOTONIC ns, written by the holder on every enter. */
    if (g_gate_stale_ns > 0) {
        uint64_t last = __atomic_load_n(&gate->last_kv_ns, __ATOMIC_RELAXED);
        uint64_t now = now_ns();
        if (last > 0 && now > last && (now - last) > g_gate_stale_ns) return false;
    }
    return true;
}

/* --gate-budget-ms N: this run waits at the gate for at most N ms over all of
 * its chunks. A wait counts as its nominal 2.5 ms, so the budget is a count of
 * waits: N * 2 / 5, rounded down. When it is spent, the run asks the gate no
 * more and waits no more. Off (the default) when the option is not given. */
static bool g_gate_budget_on = false;
static uint64_t g_gate_budget_ms = 0;
static uint64_t g_gate_budget_yields = 0;
static bool g_gate_budget_spent = false;

static void maybe_yield_io_gate(coloc_io_gate_t *gate, uint64_t *yields) {
    if (!gate) return;
    int spins = 0;
    while (!g_gate_budget_spent && io_gate_busy(gate) && spins < 40) {
        if (g_gate_budget_on && *yields >= g_gate_budget_yields) {
            g_gate_budget_spent = true;
            break;
        }
        (*yields)++;
        __atomic_fetch_add(&gate->total_yields, 1, __ATOMIC_RELAXED);
        struct timespec req = { .tv_sec = 0, .tv_nsec = 2500000L }; /* 2.5 ms */
        nanosleep(&req, NULL);
        spins++;
    }
}

/* ---- Golden hash cache --------------------------------------------------- */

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
        if (pwrite_raw(wfd, &hdr, sizeof(hdr), 0) == 0 &&
            pwrite_raw(wfd, arr, want_bytes, (off_t)sizeof(hdr)) == 0) {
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

/* ---- Generation record (<target>.gen) ------------------------------------ */

typedef struct {
    bool present;
    uint64_t gen;
    uint64_t total_pages;
    uint64_t target_size;
    uint64_t bm_bytes;
    uint64_t bm_crc;
    uint64_t vmstate_bytes;
    uint64_t vmstate_crc;
    uint64_t fork_id;   /* optional fields: 0 when the record does not have them */
    uint64_t wit_set;
    uint64_t wit_page;
    uint64_t wit_crc;
} gen_record_t;

static int json_u64(const char *txt, const char *key, uint64_t *out) {
    char pat[64];
    int n = snprintf(pat, sizeof(pat), "\"%s\":", key);
    if (n <= 0 || (size_t)n >= sizeof(pat)) return -1;
    const char *hit = strstr(txt, pat);
    if (!hit) return -1;
    const char *q = hit + n;
    while (*q == ' ') q++;
    char *endp = NULL;
    unsigned long long v = strtoull(q, &endp, 10);
    if (endp == q) return -1;
    *out = (uint64_t)v;
    return 0;
}

/* 0 = read or absent (rec->present tells which), -1 = present but unreadable. */
static int read_gen_record(const char *path, gen_record_t *rec) {
    memset(rec, 0, sizeof(*rec));
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return (errno == ENOENT) ? 0 : -1;
    char buf[2048];
    ssize_t r = pread(fd, buf, sizeof(buf) - 1, 0);
    close(fd);
    if (r <= 0) return -1;
    buf[r] = '\0';
    uint64_t fmt = 0;
    if (json_u64(buf, "format", &fmt) != 0 || fmt != 1) return -1;
    if (json_u64(buf, "gen", &rec->gen) != 0 ||
        json_u64(buf, "total_pages", &rec->total_pages) != 0 ||
        json_u64(buf, "target_size", &rec->target_size) != 0 ||
        json_u64(buf, "bm_bytes", &rec->bm_bytes) != 0 ||
        json_u64(buf, "bm_crc", &rec->bm_crc) != 0 ||
        json_u64(buf, "vmstate_bytes", &rec->vmstate_bytes) != 0 ||
        json_u64(buf, "vmstate_crc", &rec->vmstate_crc) != 0) {
        return -1;
    }
    (void)json_u64(buf, "fork_id", &rec->fork_id);
    (void)json_u64(buf, "wit_set", &rec->wit_set);
    (void)json_u64(buf, "wit_page", &rec->wit_page);
    (void)json_u64(buf, "wit_crc", &rec->wit_crc);
    rec->present = true;
    return 0;
}

/* ---- Redo journal (<target>.redo) ---------------------------------------- */

#define REDO_MAGIC   0x314F444552504B43ULL /* "CKPREDO1" little-endian */
#define REDO_VERSION 1U
#define REDO_HDR_BYTES 4096U

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t header_crc;   /* crc32 of the 4096-byte header with this field 0 */
    uint64_t gen;          /* generation this journal commits */
    uint64_t total_pages;
    uint64_t target_size;
    uint64_t n_pages;      /* journaled page images */
    uint64_t data_off;
    uint64_t idx_off;
    uint64_t bm_off;
    uint64_t bm_bytes;     /* 0 = no bitmap (File mode) */
    uint64_t vm_off;
    uint64_t vm_bytes;     /* 0 = vmstate not managed by merge_diff */
    uint64_t file_size;
    uint64_t data_sum;
    uint32_t idx_crc;
    uint32_t bm_crc;
    uint32_t vm_crc;
    uint32_t reserved;
    uint64_t merged_pages; /* pages written for this generation (in place + journal) */
    uint64_t base_ino;     /* identity of the golden base, 0 if not given */
    uint64_t base_size;
    int64_t  base_mtime_sec;
    int64_t  base_mtime_nsec;
    /* Added later; a journal written before they existed holds zeros here.
     * fork_id: the random id of the cold fork this snapshot belongs to (from
     *   its record, 0 = none). A generation number starts at 0 again for
     *   every fork, so only this id says whose journal it is.
     * witness: one page that this generation wrote, with its CRC-32. A
     *   restore reads it back from the target, so a target file that belongs
     *   to another fork does not pass as this generation. */
    uint64_t fork_id;
    uint64_t wit_page;
    uint32_t wit_crc;
    uint32_t wit_set;
} redo_header_t;

_Static_assert(sizeof(redo_header_t) <= REDO_HDR_BYTES, "redo header must fit one block");

typedef struct {
    const char *target_path;
    const char *bitmap_path;  /* NULL = none */
    const char *vmstate_path; /* NULL = none */
    char redo_path[PATH_BUF];
    char redo_tmp_path[PATH_BUF];
    char gen_path[PATH_BUF];
    int target_fd;
    bool skip_sync;
    coloc_io_gate_t *io_gate;
    uint64_t *yields;
    void *buf; /* BUF_BYTES, 4 KiB aligned */
} merge_ctx_t;

static int replace_file(const char *path, const void *data, size_t len, bool skip_sync,
                        const char *step_write, const char *step_sync, const char *step_rename) {
    char tmp[PATH_BUF];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (n <= 0 || (size_t)n >= sizeof(tmp)) return -1;
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (len > 0 && x_pwrite(fd, data, len, 0, step_write) != 0) {
        close(fd);
        return -1;
    }
    if (!skip_sync && x_sync(fd, step_sync) != 0) {
        close(fd);
        return -1;
    }
    if (close(fd) != 0) return -1;
    return x_rename(tmp, path, step_rename);
}

/* Roll a committed journal forward. Idempotent: it may run any number of
 * times, and a kill at any step leaves the journal in place for the next run.
 * verify=true checks every checksum first (recovery after a crash). */
static int apply_journal(merge_ctx_t *ctx, bool verify, uint64_t *out_gen, uint64_t *out_pages) {
    int rc = -1;
    uint64_t *idx = NULL;
    uint8_t *bm = NULL;
    uint8_t *vm = NULL;
    uint8_t hdr_block[REDO_HDR_BYTES];
    redo_header_t hdr;

    int jfd = open(ctx->redo_path, O_RDONLY | O_NOFOLLOW);
    if (jfd < 0) {
        fprintf(stderr, "merge_diff: cannot open redo journal %s: %s\n", ctx->redo_path, strerror(errno));
        return -1;
    }
    struct stat jst;
    if (fstat(jfd, &jst) != 0 || pread_all(jfd, hdr_block, sizeof(hdr_block), 0) != 0) {
        fprintf(stderr, "merge_diff: redo journal %s is corrupt (short header)\n", ctx->redo_path);
        goto out;
    }
    memcpy(&hdr, hdr_block, sizeof(hdr));
    uint32_t want_crc = hdr.header_crc;
    memset(hdr_block + offsetof(redo_header_t, header_crc), 0, sizeof(hdr.header_crc));
    if (hdr.magic != REDO_MAGIC || hdr.version != REDO_VERSION ||
        crc32_update(0, hdr_block, sizeof(hdr_block)) != want_crc ||
        (uint64_t)jst.st_size < hdr.file_size ||
        hdr.data_off != REDO_HDR_BYTES ||
        hdr.n_pages > hdr.total_pages ||
        hdr.idx_off != hdr.data_off + hdr.n_pages * PAGE_SIZE_4K ||
        hdr.vm_bytes > VMSTATE_MAX ||
        hdr.bm_bytes > (hdr.total_pages + 7) / 8) {
        fprintf(stderr, "merge_diff: redo journal %s is corrupt (bad header)\n", ctx->redo_path);
        goto out;
    }
    g_stop_gen = hdr.gen; /* for a stop's marker: the generation that this journal commits */
    if (hdr.bm_bytes > 0 && !ctx->bitmap_path) {
        fprintf(stderr, "merge_diff: redo journal %s holds a bitmap; pass --bitmap\n", ctx->redo_path);
        goto out;
    }
    if (hdr.vm_bytes > 0 && !ctx->vmstate_path) {
        fprintf(stderr, "merge_diff: redo journal %s holds a vmstate; pass --vmstate\n", ctx->redo_path);
        goto out;
    }

    if (hdr.n_pages > 0) {
        idx = (uint64_t *)malloc((size_t)hdr.n_pages * sizeof(uint64_t));
        if (!idx || pread_all(jfd, idx, (size_t)hdr.n_pages * sizeof(uint64_t), (off_t)hdr.idx_off) != 0) {
            fprintf(stderr, "merge_diff: redo journal %s is corrupt (index)\n", ctx->redo_path);
            goto out;
        }
    }
    if (hdr.bm_bytes > 0) {
        bm = (uint8_t *)malloc((size_t)hdr.bm_bytes);
        if (!bm || pread_all(jfd, bm, (size_t)hdr.bm_bytes, (off_t)hdr.bm_off) != 0) {
            fprintf(stderr, "merge_diff: redo journal %s is corrupt (bitmap)\n", ctx->redo_path);
            goto out;
        }
    }
    if (hdr.vm_bytes > 0) {
        vm = (uint8_t *)malloc((size_t)hdr.vm_bytes);
        if (!vm || pread_all(jfd, vm, (size_t)hdr.vm_bytes, (off_t)hdr.vm_off) != 0) {
            fprintf(stderr, "merge_diff: redo journal %s is corrupt (vmstate)\n", ctx->redo_path);
            goto out;
        }
    }

    if (verify) {
        bool ok = true;
        if (hdr.n_pages > 0 &&
            crc32_update(0, idx, (size_t)hdr.n_pages * sizeof(uint64_t)) != hdr.idx_crc) ok = false;
        if (ok && hdr.bm_bytes > 0 && crc32_update(0, bm, (size_t)hdr.bm_bytes) != hdr.bm_crc) ok = false;
        if (ok && hdr.vm_bytes > 0 && crc32_update(0, vm, (size_t)hdr.vm_bytes) != hdr.vm_crc) ok = false;
        uint64_t sum = 0;
        for (uint64_t i = 0; ok && i < hdr.n_pages;) {
            uint64_t batch = hdr.n_pages - i;
            if (batch > BUF_BYTES / PAGE_SIZE_4K) batch = BUF_BYTES / PAGE_SIZE_4K;
            if (pread_all(jfd, ctx->buf, (size_t)(batch * PAGE_SIZE_4K),
                          (off_t)(hdr.data_off + i * PAGE_SIZE_4K)) != 0) {
                ok = false;
                break;
            }
            for (uint64_t k = 0; k < batch; k++) {
                if (idx[i + k] >= hdr.total_pages) ok = false;
                sum = journal_sum_step(sum, idx[i + k], (const uint8_t *)ctx->buf + k * PAGE_SIZE_4K);
            }
            i += batch;
        }
        if (!ok || sum != hdr.data_sum) {
            fprintf(stderr, "merge_diff: redo journal %s is corrupt (checksum)\n", ctx->redo_path);
            goto out;
        }

        /* A journal belongs to this snapshot only when it commits the
         * generation after the record's, or the record's own generation (the
         * apply step was cut short after it wrote the record). Any other
         * journal came from somewhere else, for example a restored copy of
         * an older state: replaying it would lay old pages over newer ones. */
        gen_record_t cur;
        if (read_gen_record(ctx->gen_path, &cur) != 0) {
            fprintf(stderr,
                    "merge_diff: generation record %s is unreadable; refusing to replay journal %s\n",
                    ctx->gen_path, ctx->redo_path);
            goto out;
        }
        uint64_t cur_gen = cur.present ? cur.gen : 0;
        uint64_t cur_fork = cur.present ? cur.fork_id : 0;
        if (hdr.fork_id != cur_fork) {
            fprintf(stderr,
                    "merge_diff: redo journal %s belongs to another fork of this snapshot (fork id %" PRIu64
                    ", the record has %" PRIu64 "); refusing to replay it\n",
                    ctx->redo_path, hdr.fork_id, cur_fork);
            goto out;
        }
        if (hdr.gen != cur_gen && hdr.gen != cur_gen + 1) {
            fprintf(stderr,
                    "merge_diff: redo journal %s commits generation %" PRIu64 " but the snapshot is at "
                    "generation %" PRIu64 "; refusing to replay it\n",
                    ctx->redo_path, hdr.gen, cur_gen);
            goto out;
        }
    }

    /* 3a. Journaled page images -> target, then sync. */
    struct stat tst;
    if (fstat(ctx->target_fd, &tst) != 0) goto io_err;
    if ((uint64_t)tst.st_size < hdr.target_size) {
        if (hdr.bm_bytes == 0) {
            /* No bitmap (File mode): every byte of the target is guest
             * memory. A short target has lost pages that the journal does not
             * hold, and padding it would hand the guest zeros. */
            fprintf(stderr,
                    "merge_diff: target %s is shorter than generation %" PRIu64 " needs (%" PRIu64
                    " < %" PRIu64 " bytes) and there is no bitmap; refusing to pad it with zeros\n",
                    ctx->target_path, hdr.gen, (uint64_t)tst.st_size, hdr.target_size);
            goto out;
        }
        if (ftruncate(ctx->target_fd, (off_t)hdr.target_size) != 0) goto io_err;
    }
    for (uint64_t i = 0; i < hdr.n_pages;) {
        uint64_t run = 1;
        uint64_t max_run = BUF_BYTES / PAGE_SIZE_4K;
        while (i + run < hdr.n_pages && run < max_run && idx[i + run] == idx[i] + run) run++;
        /* No yield to the I/O gate here. The prepare step already yielded
         * once for each chunk of this diff, as the merge did before the
         * journal existed. A second round of yields would double the time
         * under a live gate holder and hold the diff slot for as long. */
        size_t len = (size_t)(run * PAGE_SIZE_4K);
        if (pread_all(jfd, ctx->buf, len, (off_t)(hdr.data_off + i * PAGE_SIZE_4K)) != 0) goto io_err;
        if (x_pwrite(ctx->target_fd, ctx->buf, len, (off_t)(idx[i] * PAGE_SIZE_4K),
                     "pwrite target (redo page)") != 0) goto io_err;
        i += run;
    }
    if (hdr.n_pages > 0 && !ctx->skip_sync &&
        x_sync(ctx->target_fd, "fdatasync target (redo pages)") != 0) goto io_err;

    /* 3b. Bitmap, vmstate, generation record: write-new, sync, rename. */
    if (hdr.bm_bytes > 0 &&
        replace_file(ctx->bitmap_path, bm, (size_t)hdr.bm_bytes, ctx->skip_sync,
                     "pwrite bitmap.tmp", "fdatasync bitmap.tmp", "rename bitmap") != 0) goto io_err;
    if (hdr.vm_bytes > 0 &&
        replace_file(ctx->vmstate_path, vm, (size_t)hdr.vm_bytes, ctx->skip_sync,
                     "pwrite vmstate.tmp", "fdatasync vmstate.tmp", "rename vmstate") != 0) goto io_err;
    char gen_txt[1024];
    int gl = snprintf(gen_txt, sizeof(gen_txt),
                      "{\"format\":1,\"gen\":%" PRIu64 ",\"total_pages\":%" PRIu64
                      ",\"target_size\":%" PRIu64 ",\"bm_bytes\":%" PRIu64 ",\"bm_crc\":%" PRIu32
                      ",\"vmstate_bytes\":%" PRIu64 ",\"vmstate_crc\":%" PRIu32
                      ",\"merged_pages\":%" PRIu64 ",\"journal_pages\":%" PRIu64
                      ",\"base_ino\":%" PRIu64 ",\"base_size\":%" PRIu64
                      ",\"base_mtime_ns\":%" PRId64 ",\"fork_id\":%" PRIu64
                      ",\"wit_set\":%" PRIu32 ",\"wit_page\":%" PRIu64 ",\"wit_crc\":%" PRIu32 "}\n",
                      hdr.gen, hdr.total_pages, hdr.target_size, hdr.bm_bytes, hdr.bm_crc,
                      hdr.vm_bytes, hdr.vm_crc, hdr.merged_pages, hdr.n_pages,
                      hdr.base_ino, hdr.base_size,
                      (int64_t)(hdr.base_mtime_sec * 1000000000LL + hdr.base_mtime_nsec),
                      hdr.fork_id, hdr.wit_set, hdr.wit_page, hdr.wit_crc);
    if (gl <= 0 || (size_t)gl >= sizeof(gen_txt)) goto io_err;
    if (replace_file(ctx->gen_path, gen_txt, (size_t)gl, ctx->skip_sync,
                     "pwrite gen.tmp", "fdatasync gen.tmp", "rename gen") != 0) goto io_err;

    /* 3c. Make the renames durable, then drop the journal. The unlink needs
     * no directory sync: a journal that reappears after a power loss is
     * replayed again, and a replay is idempotent. */
    if (!ctx->skip_sync) {
        if (x_sync_dir_of(ctx->gen_path, "fsync dir (apply)") != 0) goto io_err;
        if (hdr.bm_bytes > 0) {
            char d1[PATH_BUF], d2[PATH_BUF];
            if (dir_of(ctx->gen_path, d1, sizeof(d1)) == 0 &&
                dir_of(ctx->bitmap_path, d2, sizeof(d2)) == 0 && strcmp(d1, d2) != 0 &&
                x_sync_dir_of(ctx->bitmap_path, "fsync bitmap dir (apply)") != 0) goto io_err;
        }
        if (hdr.vm_bytes > 0) {
            char d1[PATH_BUF], d2[PATH_BUF];
            if (dir_of(ctx->gen_path, d1, sizeof(d1)) == 0 &&
                dir_of(ctx->vmstate_path, d2, sizeof(d2)) == 0 && strcmp(d1, d2) != 0 &&
                x_sync_dir_of(ctx->vmstate_path, "fsync vmstate dir (apply)") != 0) goto io_err;
        }
    }
    if (x_unlink(ctx->redo_path, "unlink journal") != 0 && errno != ENOENT) goto io_err;

    if (out_gen) *out_gen = hdr.gen;
    if (out_pages) *out_pages = hdr.n_pages;
    rc = 0;
    goto out;

io_err:
    fprintf(stderr, "merge_diff: applying redo journal %s failed: %s\n", ctx->redo_path, strerror(errno));
out:
    free(idx);
    free(bm);
    free(vm);
    close(jfd);
    return rc;
}

static bool file_exists(const char *path) {
    struct stat st;
    return lstat(path, &st) == 0;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --diff PATH --target PATH [--bitmap PATH] [--hot-bitmap PATH]\n"
            "          [--golden PATH] [--base PATH] [--io-gate PATH] [--gate-stale-ms N]\n"
            "          [--gate-budget-ms N]\n"
            "          [--vmstate-new PATH --vmstate PATH] [--direct] [--no-fdatasync]\n"
            "       %s --recover --target PATH [--bitmap PATH] [--vmstate PATH]\n",
            prog, prog);
}

int main(int argc, char **argv) {
    const char *diff_path = NULL;
    const char *target_path = NULL;
    const char *bitmap_path = NULL;
    const char *hot_bm_path = NULL;
    const char *golden_path = NULL;
    const char *base_path = NULL;
    const char *io_gate_path = NULL;
    const char *vmstate_new_path = NULL;
    const char *vmstate_path = NULL;
    bool use_direct = false;
    bool skip_fdatasync = false;
    bool recover_only = false;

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
        } else if (strcmp(argv[i], "--base") == 0 && i + 1 < argc) {
            base_path = argv[++i];
        } else if (strcmp(argv[i], "--io-gate") == 0 && i + 1 < argc) {
            io_gate_path = argv[++i];
        } else if (strcmp(argv[i], "--gate-stale-ms") == 0 && i + 1 < argc) {
            long ms = strtol(argv[++i], NULL, 10);
            g_gate_stale_ns = (ms > 0) ? (uint64_t)ms * 1000000ULL : 0;
        } else if (strcmp(argv[i], "--gate-budget-ms") == 0 && i + 1 < argc) {
            /* A whole number of 1 to 2147483647. Anything else is refused before any work. */
            const char *txt = argv[++i];
            char *end = NULL;
            errno = 0;
            long long ms = strtoll(txt, &end, 10);
            if (errno != 0 || end == txt || *end != '\0' || ms < 1 || ms > 2147483647LL) {
                fprintf(stderr, "merge_diff: --gate-budget-ms needs a whole number of 1 to 2147483647, got %s\n", txt);
                return 2;
            }
            g_gate_budget_on = true;
            g_gate_budget_ms = (uint64_t)ms;
            g_gate_budget_yields = (uint64_t)ms * 2ULL / 5ULL;
        } else if (strcmp(argv[i], "--vmstate-new") == 0 && i + 1 < argc) {
            vmstate_new_path = argv[++i];
        } else if (strcmp(argv[i], "--vmstate") == 0 && i + 1 < argc) {
            vmstate_path = argv[++i];
        } else if (strcmp(argv[i], "--direct") == 0) {
            use_direct = true;
        } else if (strcmp(argv[i], "--no-fdatasync") == 0) {
            skip_fdatasync = true;
        } else if (strcmp(argv[i], "--recover") == 0) {
            recover_only = true;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    if (bitmap_path && strcmp(bitmap_path, "-") == 0) bitmap_path = NULL;
    if (hot_bm_path && strcmp(hot_bm_path, "-") == 0) hot_bm_path = NULL;
    if (golden_path && strcmp(golden_path, "-") == 0) golden_path = NULL;
    if (!target_path || (!recover_only && !diff_path) ||
        ((vmstate_new_path != NULL) != (vmstate_path != NULL) && !recover_only)) {
        usage(argv[0]);
        return 2;
    }
    if (fault_init() != 0) return 2;
    g_stop_recover = recover_only;

    uint64_t t0 = now_ns();
    uint64_t yields = 0;

    merge_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.target_path = target_path;
    ctx.bitmap_path = bitmap_path;
    ctx.vmstate_path = vmstate_path;
    ctx.skip_sync = skip_fdatasync;
    ctx.yields = &yields;
    if (snprintf(ctx.redo_path, sizeof(ctx.redo_path), "%s.redo", target_path) >= (int)sizeof(ctx.redo_path) ||
        snprintf(ctx.redo_tmp_path, sizeof(ctx.redo_tmp_path), "%s.redo.tmp", target_path) >=
            (int)sizeof(ctx.redo_tmp_path) ||
        snprintf(ctx.gen_path, sizeof(ctx.gen_path), "%s.gen", target_path) >= (int)sizeof(ctx.gen_path)) {
        fprintf(stderr, "merge_diff: target path too long\n");
        return 2;
    }

    void *buf = NULL;
    if (posix_memalign(&buf, PAGE_SIZE_4K, BUF_BYTES) != 0) {
        perror("posix_memalign");
        return 1;
    }
    ctx.buf = buf;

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
    ctx.io_gate = io_gate;

    /* ---- Recovery only ---------------------------------------------------- */
    if (recover_only) {
        int tfd = open(target_path, O_RDWR | O_NOFOLLOW);
        if (tfd < 0) {
            if (errno == ENOENT && !file_exists(ctx.redo_path)) {
                printf("{\"recovered\":\"clean\",\"gen\":0,\"journal_pages\":0}\n");
                return 0;
            }
            fprintf(stderr, "merge_diff: cannot open target %s: %s\n", target_path, strerror(errno));
            return 1;
        }
        if (flock(tfd, LOCK_EX) != 0) {
            perror("flock target");
            return 1;
        }
        ctx.target_fd = tfd;
        const char *what = "clean";
        uint64_t gen = 0, pages = 0;
        if (file_exists(ctx.redo_path)) {
            if (apply_journal(&ctx, true, &gen, &pages) != 0) return 3;
            what = "replayed";
        } else if (file_exists(ctx.redo_tmp_path)) {
            what = "discarded_uncommitted";
        }
        /* Leftovers of an unfinished run; none of them is part of a generation. */
        (void)unlink(ctx.redo_tmp_path);
        char tmp[PATH_BUF];
        if (bitmap_path && snprintf(tmp, sizeof(tmp), "%s.tmp", bitmap_path) < (int)sizeof(tmp)) (void)unlink(tmp);
        if (vmstate_path && snprintf(tmp, sizeof(tmp), "%s.tmp", vmstate_path) < (int)sizeof(tmp)) (void)unlink(tmp);
        if (snprintf(tmp, sizeof(tmp), "%s.tmp", ctx.gen_path) < (int)sizeof(tmp)) (void)unlink(tmp);
        if (gen == 0) {
            gen_record_t gr;
            if (read_gen_record(ctx.gen_path, &gr) == 0 && gr.present) gen = gr.gen;
        }
        printf("{\"recovered\":\"%s\",\"gen\":%" PRIu64 ",\"journal_pages\":%" PRIu64
               ",\"elapsed_ms\":%.3f}\n",
               what, gen, pages, (double)((now_ns() - t0) / 1000ULL) / 1000.0);
        close(tfd);
        return 0;
    }

    /* ---- Merge ------------------------------------------------------------ */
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
    bool have_bm = (bitmap_path != NULL && bm_bytes > 0);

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
    /* One writer per target, and never under a running pager (it holds a
     * shared lock). A merge does not wait: if the coordinator that started it
     * died and the agent was restored meanwhile, a late merge of a stale diff
     * must change nothing. */
    if (flock(target_fd, LOCK_EX | LOCK_NB) != 0) {
        fprintf(stderr, "merge_diff: target %s is in use by a pager or another merge; nothing changed\n",
                target_path);
        return 4;
    }
    ctx.target_fd = target_fd;

    /* A committed journal from an earlier, unfinished run goes first. */
    if (file_exists(ctx.redo_path)) {
        if (apply_journal(&ctx, true, NULL, NULL) != 0) return 3;
    }

    gen_record_t old_gen;
    if (read_gen_record(ctx.gen_path, &old_gen) != 0) {
        fprintf(stderr, "merge_diff: generation record %s is unreadable; refusing to merge\n", ctx.gen_path);
        return 3;
    }
    g_stop_gen = (old_gen.present ? old_gen.gen : 0) + 1;

    struct stat tst;
    if (fstat(target_fd, &tst) != 0) {
        perror("fstat target");
        return 1;
    }
    bool grew = false;
    if ((uint64_t)tst.st_size < diff_size) {
        if (!have_bm && old_gen.present && (uint64_t)tst.st_size < old_gen.target_size) {
            /* File mode: the record says this file holds a whole guest image.
             * It does not any more, and growing it would add zeros. */
            fprintf(stderr,
                    "merge_diff: target %s is shorter than generation %" PRIu64 " needs (%" PRIu64
                    " < %" PRIu64 " bytes) and there is no bitmap; refusing to merge\n",
                    target_path, old_gen.gen, (uint64_t)tst.st_size, old_gen.target_size);
            return 3;
        }
        if (ftruncate(target_fd, (off_t)diff_size) != 0) {
            perror("ftruncate target");
            return 1;
        }
        grew = true;
    }

    /* Committed bitmap of generation k, read into private memory. */
    uint8_t *old_bm = NULL;
    uint8_t *new_bm = NULL;
    uint8_t *this_bm = NULL; /* pages written by this merge (for hot.bm) */
    if (have_bm) {
        old_bm = (uint8_t *)calloc(1, bm_bytes);
        new_bm = (uint8_t *)calloc(1, bm_bytes);
        if (!old_bm || !new_bm) {
            perror("calloc bitmap");
            return 1;
        }
        int bfd = open(bitmap_path, O_RDONLY | O_NOFOLLOW);
        if (bfd >= 0) {
            struct stat bst;
            if (fstat(bfd, &bst) != 0) {
                perror("fstat bitmap");
                return 1;
            }
            size_t have = ((size_t)bst.st_size < bm_bytes) ? (size_t)bst.st_size : bm_bytes;
            if (have > 0 && pread_all(bfd, old_bm, have, 0) != 0) {
                perror("pread bitmap");
                return 1;
            }
            close(bfd);
        } else if (errno != ENOENT) {
            perror("open bitmap");
            return 1;
        }
        if (old_gen.present && old_gen.bm_bytes > 0 &&
            (old_gen.bm_bytes != bm_bytes ||
             (uint64_t)crc32_update(0, old_bm, bm_bytes) != old_gen.bm_crc)) {
            fprintf(stderr,
                    "merge_diff: bitmap %s does not match generation %" PRIu64 " in %s; refusing to merge\n",
                    bitmap_path, old_gen.gen, ctx.gen_path);
            return 3;
        }
        memcpy(new_bm, old_bm, bm_bytes);
    }
    if (hot_bm_path && bm_bytes > 0) {
        this_bm = (uint8_t *)calloc(1, bm_bytes);
    }

    page_hash128_t *golden_hashes = NULL;
    if (golden_path && have_bm && total_pages > 0) {
        golden_hashes = load_or_build_golden_hashes(golden_path, total_pages);
    }

    /* ---- 1. PREPARE ------------------------------------------------------- */
    int jfd = open(ctx.redo_tmp_path, O_RDWR | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    if (jfd < 0) {
        fprintf(stderr, "merge_diff: cannot create %s: %s\n", ctx.redo_tmp_path, strerror(errno));
        return 1;
    }
    uint64_t *jidx = (uint64_t *)malloc((size_t)(total_pages ? total_pages : 1) * sizeof(uint64_t));
    if (!jidx) {
        perror("malloc journal index");
        return 1;
    }

    uint64_t merged_bytes = 0;
    uint64_t chunks = 0; /* pieces of at most BUF_BYTES; the gate is asked before each */
    uint64_t inplace_bytes = 0;
    uint64_t skipped_clean_bytes = 0;
    uint64_t extents = 0;
    uint64_t n_journal = 0;
    uint64_t data_sum = 0;
    uint64_t wit_page = 0;
    uint32_t wit_crc = 0;
    uint32_t wit_set = 0;

    enum { PG_SKIP = 0, PG_INPLACE = 1, PG_JOURNAL = 2 };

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
            chunks++;

            size_t chunk = (remain > BUF_BYTES) ? (size_t)BUF_BYTES : (size_t)remain;
            if (pread_all(diff_fd, buf, chunk, (off_t)cur) != 0) {
                perror("pread diff");
                return 1;
            }
            if (chunk % PAGE_SIZE_4K != 0) {
                /* Tail of a diff whose size is not a page multiple: zero-pad. */
                size_t padded = (chunk + PAGE_SIZE_4K - 1) & ~((size_t)PAGE_SIZE_4K - 1);
                memset((uint8_t *)buf + chunk, 0, padded - chunk);
            }

            size_t n_chunk_pages = (chunk + PAGE_SIZE_4K - 1) / PAGE_SIZE_4K;
            uint64_t base_p = cur / PAGE_SIZE_4K;
            size_t run_start_k = 0;
            size_t run_len_k = 0;
            int run_class = PG_SKIP;

            for (size_t k = 0; k <= n_chunk_pages; k++) {
                int cls = PG_SKIP;
                if (k < n_chunk_pages) {
                    uint64_t gp_idx = base_p + k;
                    /* Does generation k reference this page of the target? */
                    bool in_old = have_bm ? bm_test(old_bm, total_pages, gp_idx) : true;
                    bool must_write = true;
                    if (golden_hashes != NULL && !in_old && gp_idx < total_pages) {
                        /* Zero-Read 128-bit Golden-Hash Filter: skip any clean
                         * page whose fingerprint matches mem.golden without
                         * re-reading mem.golden from NVMe. */
                        uint64_t h1 = 0, h2 = 0;
                        hash_page_128((const uint8_t *)buf + k * PAGE_SIZE_4K, &h1, &h2);
                        if (h1 == golden_hashes[gp_idx].h1 && h2 == golden_hashes[gp_idx].h2) {
                            must_write = false;
                        }
                    }
                    if (!must_write) {
                        skipped_clean_bytes += PAGE_SIZE_4K;
                    } else {
                        cls = in_old ? PG_JOURNAL : PG_INPLACE;
                    }
                }
                if (cls == run_class && run_len_k > 0) {
                    run_len_k++;
                    continue;
                }
                if (run_len_k > 0 && run_class != PG_SKIP) {
                    uint64_t woff = cur + run_start_k * PAGE_SIZE_4K;
                    size_t wlen = run_len_k * PAGE_SIZE_4K;
                    if (woff + wlen > diff_size) wlen = (size_t)(diff_size - woff);
                    const uint8_t *src = (const uint8_t *)buf + run_start_k * PAGE_SIZE_4K;
                    if (!wit_set && woff + PAGE_SIZE_4K <= diff_size) {
                        /* The first whole page this generation writes is its witness. */
                        wit_page = woff / PAGE_SIZE_4K;
                        wit_crc = crc32_update(0, src, PAGE_SIZE_4K);
                        wit_set = 1;
                    }
                    if (run_class == PG_INPLACE) {
                        if (x_pwrite(target_fd, src, wlen, (off_t)woff, "pwrite target (new page, in place)") != 0) {
                            perror("pwrite target");
                            return 1;
                        }
                        inplace_bytes += wlen;
                    } else {
                        size_t jlen = run_len_k * PAGE_SIZE_4K;
                        if (x_pwrite(jfd, src, jlen, (off_t)(REDO_HDR_BYTES + n_journal * PAGE_SIZE_4K),
                                     "pwrite journal (page image)") != 0) {
                            perror("pwrite journal");
                            return 1;
                        }
                        for (size_t j = 0; j < run_len_k; j++) {
                            uint64_t pidx = base_p + run_start_k + j;
                            jidx[n_journal++] = pidx;
                            data_sum = journal_sum_step(data_sum, pidx, src + j * PAGE_SIZE_4K);
                        }
                    }
                    bm_set_range(new_bm, total_pages, woff, wlen);
                    bm_set_range(this_bm, total_pages, woff, wlen);
                    merged_bytes += wlen;
                }
                run_start_k = k;
                run_len_k = 1;
                run_class = cls;
            }
            cur += chunk;
            remain -= chunk;
        }

        pos = (off_t)aligned_end;
    }
    uint64_t t_scan = now_ns();

    /* New pages are on disk before the commit record can name them. */
    if (!skip_fdatasync && (inplace_bytes > 0 || grew)) {
        if (x_sync(target_fd, "fdatasync target (new pages)") != 0) {
            perror("fdatasync target");
            return 1;
        }
    } else if (!skip_fdatasync && !have_bm) {
        /* File mode: the journal holds only the pages of this diff. Every
         * other page of the new generation is whatever the target holds now,
         * and a cold fork copies the target without a sync. Make the whole
         * base durable before the commit can rely on it. On a target that is
         * already clean this costs no I/O. */
        if (x_sync(target_fd, "fdatasync target (base image)") != 0) {
            perror("fdatasync target");
            return 1;
        }
    }

    /* The record of generation k must be readable after a power loss for as
     * long as a journal of generation k+1 can exist: recovery checks the
     * journal against it. The coordinator writes the record of a fresh fork
     * without a sync, so sync it here. Clean record: no I/O. */
    if (!skip_fdatasync && old_gen.present) {
        int gfd = open(ctx.gen_path, O_RDONLY | O_NOFOLLOW);
        if (gfd < 0 || x_sync(gfd, "fdatasync gen (old record)") != 0) {
            perror("fdatasync generation record");
            return 1;
        }
        close(gfd);
    }

    /* New vmstate travels inside the journal, so it commits with the pages. */
    uint8_t *vm_buf = NULL;
    uint64_t vm_bytes = 0;
    if (vmstate_new_path) {
        int vfd = open(vmstate_new_path, O_RDONLY | O_NOFOLLOW);
        struct stat vst;
        if (vfd < 0 || fstat(vfd, &vst) != 0 || vst.st_size <= 0 || (uint64_t)vst.st_size > VMSTATE_MAX) {
            fprintf(stderr, "merge_diff: cannot read new vmstate %s\n", vmstate_new_path);
            return 1;
        }
        vm_bytes = (uint64_t)vst.st_size;
        vm_buf = (uint8_t *)malloc((size_t)vm_bytes);
        if (!vm_buf || pread_all(vfd, vm_buf, (size_t)vm_bytes, 0) != 0) {
            fprintf(stderr, "merge_diff: cannot read new vmstate %s\n", vmstate_new_path);
            return 1;
        }
        close(vfd);
    }

    uint8_t hdr_block[REDO_HDR_BYTES];
    memset(hdr_block, 0, sizeof(hdr_block));
    redo_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = REDO_MAGIC;
    hdr.version = REDO_VERSION;
    hdr.gen = (old_gen.present ? old_gen.gen : 0) + 1;
    hdr.total_pages = total_pages;
    hdr.target_size = diff_size;
    hdr.n_pages = n_journal;
    hdr.data_off = REDO_HDR_BYTES;
    hdr.idx_off = hdr.data_off + n_journal * PAGE_SIZE_4K;
    hdr.bm_off = hdr.idx_off + n_journal * sizeof(uint64_t);
    hdr.bm_bytes = have_bm ? bm_bytes : 0;
    hdr.vm_off = hdr.bm_off + hdr.bm_bytes;
    hdr.vm_bytes = vm_bytes;
    hdr.file_size = hdr.vm_off + hdr.vm_bytes;
    hdr.data_sum = data_sum;
    hdr.idx_crc = n_journal ? crc32_update(0, jidx, (size_t)n_journal * sizeof(uint64_t)) : 0;
    hdr.bm_crc = have_bm ? crc32_update(0, new_bm, bm_bytes) : 0;
    hdr.vm_crc = vm_bytes ? crc32_update(0, vm_buf, (size_t)vm_bytes) : 0;
    hdr.merged_pages = merged_bytes / PAGE_SIZE_4K;
    hdr.fork_id = old_gen.present ? old_gen.fork_id : 0;
    if (wit_set) {
        hdr.wit_set = 1;
        hdr.wit_page = wit_page;
        hdr.wit_crc = wit_crc;
    } else if (old_gen.present && old_gen.wit_set) {
        /* This merge wrote no page: the older witness page is untouched. */
        hdr.wit_set = 1;
        hdr.wit_page = old_gen.wit_page;
        hdr.wit_crc = (uint32_t)old_gen.wit_crc;
    }
    const char *base_id_path = base_path ? base_path : golden_path;
    if (base_id_path) {
        struct stat gst;
        if (stat(base_id_path, &gst) == 0) {
            hdr.base_ino = (uint64_t)gst.st_ino;
            hdr.base_size = (uint64_t)gst.st_size;
            hdr.base_mtime_sec = STAT_MTIME_SEC(gst);
            hdr.base_mtime_nsec = STAT_MTIME_NSEC(gst);
        }
    }
    memcpy(hdr_block, &hdr, sizeof(hdr));
    hdr.header_crc = crc32_update(0, hdr_block, sizeof(hdr_block));
    memcpy(hdr_block, &hdr, sizeof(hdr));

    if ((n_journal > 0 &&
         x_pwrite(jfd, jidx, (size_t)n_journal * sizeof(uint64_t), (off_t)hdr.idx_off,
                  "pwrite journal (page index)") != 0) ||
        (have_bm && x_pwrite(jfd, new_bm, bm_bytes, (off_t)hdr.bm_off, "pwrite journal (new bitmap)") != 0) ||
        (vm_bytes > 0 &&
         x_pwrite(jfd, vm_buf, (size_t)vm_bytes, (off_t)hdr.vm_off, "pwrite journal (new vmstate)") != 0) ||
        x_pwrite(jfd, hdr_block, sizeof(hdr_block), 0, "pwrite journal (header)") != 0) {
        perror("pwrite journal");
        return 1;
    }
    if (!skip_fdatasync && x_sync(jfd, "fdatasync journal") != 0) {
        perror("fdatasync journal");
        return 1;
    }
    /* The journal stays in the page cache: the apply step reads it back at
     * once, and the unlink at the end of the apply step frees it. */
    close(jfd);
    uint64_t t_prepared = now_ns();

    /* ---- 2. COMMIT -------------------------------------------------------- */
    if (x_rename(ctx.redo_tmp_path, ctx.redo_path, "rename journal (COMMIT)") != 0) {
        perror("rename journal");
        return 1;
    }
    if (!skip_fdatasync && x_sync_dir_of(ctx.redo_path, "fsync dir (commit)") != 0) {
        perror("fsync dir");
        return 1;
    }
    /* CLOCK_MONOTONIC, taken when the commit's directory sync has returned: the
     * new generation is durable from here on. The caller holds the moment at
     * which it killed the VM on the same clock, so the difference is the time
     * in which the state was in the diff slot only. */
    uint64_t t_committed = now_ns();
    /* What the diff slot holds in memory at that moment (allocated bytes). */
    uint64_t slot_bytes_at_commit = 0;
    {
        struct stat cst;
        if (fstat(diff_fd, &cst) == 0) slot_bytes_at_commit = (uint64_t)cst.st_blocks * 512ULL;
    }

    /* ---- 3. APPLY --------------------------------------------------------- */
    if (apply_journal(&ctx, false, NULL, NULL) != 0) return 1;

    /* hot.bm is a prefetch hint only: a lost update costs latency, never data. */
    if (this_bm && hot_bm_path) {
        int hot_fd = open(hot_bm_path, O_RDWR | O_CREAT | O_NOFOLLOW, 0600);
        if (hot_fd >= 0) {
            uint8_t *hot = (uint8_t *)calloc(1, bm_bytes);
            if (hot) {
                ssize_t hr = pread(hot_fd, hot, bm_bytes, 0);
                (void)hr;
                for (size_t i = 0; i < bm_bytes; i++) hot[i] |= this_bm[i];
                (void)pwrite_raw(hot_fd, hot, bm_bytes, 0);
                free(hot);
            }
            close(hot_fd);
        }
    }

#ifdef POSIX_FADV_DONTNEED
    /* Evict written target pages & source diff pages from host page cache */
    if (!use_direct) {
        (void)posix_fadvise(target_fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    (void)posix_fadvise(diff_fd, 0, 0, POSIX_FADV_DONTNEED);
#endif

    uint64_t t_end = now_ns();
    /* start_mono_ns is t0 on the clock of commit_mono_ns: scan_ms, prepare_sync_ms
     * and commit_ms are the three parts of the time between the two stamps. */
    printf("{\"merged_bytes\":%" PRIu64 ",\"merged_mb\":%.3f,\"skipped_clean_mb\":%.3f"
           ",\"extents\":%" PRIu64 ",\"io_gate_yields\":%" PRIu64 ",\"direct\":%s,\"elapsed_ms\":%.3f"
           ",\"gen\":%" PRIu64 ",\"inplace_mb\":%.3f,\"journal_mb\":%.3f"
           ",\"skipped_clean_bytes\":%" PRIu64 ",\"journal_bytes\":%" PRIu64
           ",\"scan_ms\":%.3f,\"prepare_sync_ms\":%.3f,\"commit_ms\":%.3f,\"apply_ms\":%.3f"
           ",\"commit_mono_ns\":%" PRIu64 ",\"commit_synced\":%s,\"slot_bytes_at_commit\":%" PRIu64
           ",\"start_mono_ns\":%" PRIu64 ",\"chunks\":%" PRIu64,
           merged_bytes, (double)merged_bytes / (1024.0 * 1024.0),
           (double)skipped_clean_bytes / (1024.0 * 1024.0),
           extents, yields, use_direct ? "true" : "false",
           (double)((t_end - t0) / 1000ULL) / 1000.0,
           hdr.gen, (double)inplace_bytes / (1024.0 * 1024.0),
           (double)(n_journal * PAGE_SIZE_4K) / (1024.0 * 1024.0),
           skipped_clean_bytes, (uint64_t)(n_journal * PAGE_SIZE_4K),
           (double)((t_scan - t0) / 1000ULL) / 1000.0,
           (double)((t_prepared - t_scan) / 1000ULL) / 1000.0,
           (double)((t_committed - t_prepared) / 1000ULL) / 1000.0,
           (double)((t_end - t_committed) / 1000ULL) / 1000.0,
           t_committed, skip_fdatasync ? "false" : "true", slot_bytes_at_commit, t0, chunks);
    /* Only with --gate-budget-ms: without it the line ends as it always did. */
    if (g_gate_budget_on) {
        printf(",\"gate_budget_ms\":%" PRIu64 ",\"gate_budget_spent\":%s",
               g_gate_budget_ms, g_gate_budget_spent ? "true" : "false");
    }
    printf("}\n");

    if (io_gate) munmap(io_gate, COLOC_IO_GATE_SIZE);
    free(golden_hashes);
    free(jidx);
    free(old_bm);
    free(new_bm);
    free(this_bm);
    free(vm_buf);
    free(buf);
    if (gate_fd >= 0) close(gate_fd);
    close(target_fd);
    close(diff_fd);
    return 0;
}
