/*
 * Host driver for the C guest's commands (tests/test_mem_harness_pages.py,
 * tests/test_e3_guest.py).
 *
 * It includes csrc/memtouch_vsock.c whole, so the code under test is the
 * guest's own. It has two ways to run.
 *
 * With no argument, each line of stdin is one command. A guest command goes
 * through handle_client() over a socket pair, and all that the guest wrote is
 * printed. The driver's own commands:
 *   FLIP <page> <offset>      flip one bit of one byte of the guest's memory
 *   FIRSTDIRTY                print the index of the first page written after ALLOC
 *   DUMP <page>               print the page's 4096 bytes as hex
 *   PAGEMAP <path>            FRAMES reads this file in place of /proc/self/pagemap
 *   PFN <page> <count> <pfn> <step>
 *                             write pagemap entries into that file: page + k of
 *                             the heap is in RAM at frame number pfn + k * step
 *   NOPFN <page> <count>      write entries of pages that are not in RAM
 *   SNAP                      keep the mark (variable and file) and the effect
 *                             answers, as a snapshot keeps the guest's memory
 *   ROLLBACK                  put them back, as a wake from that snapshot does
 *
 * With `--serve <socket path>` it stands in for one VM behind Firecracker's
 * vsock socket: it prints READY, then takes connections. Each connection
 * starts with the line `CONNECT <port>`, which gets `OK <port>`, as
 * Firecracker answers. Then one of the driver's own commands, or any number of
 * guest commands. The host's side of EFFECT can only run this way.
 *
 * The environment sets what the init sets in a VM, and one wait:
 *   MEMTOUCH_MARK_DIR         the folder of the mark file (if not set, MARK is refused)
 *   MEMTOUCH_EFFECT_WAIT_MS   how long the guest waits for the host's answer
 */
#define main memtouch_guest_main
#include "../csrc/memtouch_vsock.c"
#undef main

#include <sys/un.h>

typedef struct {
    bool taken;
    char mark_agent[NAME_MAX_LEN];
    uint64_t mark_n;
    bool mark_set;
    effect_t effects[EFFECT_SLOTS];
    uint64_t asked;
    char file[96];
    ssize_t file_len; /* -1: no mark file */
} guest_state_t;

static guest_state_t s_snap;
static char s_pagemap[256];

static void guest_cmd(const char *line) {
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        perror("socketpair");
        exit(2);
    }
    write_str(sv[0], line);
    write_str(sv[0], "\n");
    shutdown(sv[0], SHUT_WR);
    handle_client(sv[1]);
    close(sv[1]);
    char reply[512];
    ssize_t n;
    while ((n = read(sv[0], reply, sizeof(reply))) > 0) {
        fwrite(reply, 1, (size_t)n, stdout);
    }
    close(sv[0]);
}

static void snap_take(void) {
    char path[MARK_PATH_MAX];
    memset(&s_snap, 0, sizeof(s_snap));
    memcpy(s_snap.mark_agent, g_mark_agent, sizeof(g_mark_agent));
    s_snap.mark_n = g_mark_n;
    s_snap.mark_set = g_mark_set;
    memcpy(s_snap.effects, g_effects, sizeof(g_effects));
    s_snap.asked = g_effects_asked;
    s_snap.file_len = -1;
    int fd = (mark_path(path, sizeof(path)) == 0) ? open(path, O_RDONLY) : -1;
    if (fd >= 0) {
        s_snap.file_len = read(fd, s_snap.file, sizeof(s_snap.file));
        close(fd);
    }
    s_snap.taken = true;
}

static bool snap_put_back(void) {
    char path[MARK_PATH_MAX];
    if (!s_snap.taken || mark_path(path, sizeof(path)) != 0) return false;
    memcpy(g_mark_agent, s_snap.mark_agent, sizeof(g_mark_agent));
    g_mark_n = s_snap.mark_n;
    g_mark_set = s_snap.mark_set;
    memcpy(g_effects, s_snap.effects, sizeof(g_effects));
    g_effects_asked = s_snap.asked;
    if (s_snap.file_len < 0) {
        return unlink(path) == 0 || errno == ENOENT;
    }
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    bool ok = write(fd, s_snap.file, (size_t)s_snap.file_len) == s_snap.file_len;
    return close(fd) == 0 && ok;
}

/* Entries of the stand-in pagemap for `count` heap pages from `page`. */
static bool pagemap_put(uint64_t page, uint64_t count, bool in_ram, uint64_t pfn, uint64_t step) {
    if (!g_mem || s_pagemap[0] == '\0' || page >= g_num_pages || count > g_num_pages - page) return false;
    int fd = open(s_pagemap, O_WRONLY | O_CREAT, 0644);
    if (fd < 0) return false;
    bool ok = true;
    uint64_t base_vpn = (uint64_t)(uintptr_t)g_mem / PAGE_SIZE_4K;
    for (uint64_t k = 0; k < count && ok; k++) {
        uint64_t entry = in_ram ? ((1ULL << 63) | (pfn + k * step)) : 0;
        off_t at = (off_t)((base_vpn + page + k) * sizeof(entry));
        ok = pwrite(fd, &entry, sizeof(entry), at) == (ssize_t)sizeof(entry);
    }
    return close(fd) == 0 && ok;
}

/* One of the driver's own commands: its reply goes to out. False for a guest command. */
static bool own_cmd(const char *line, FILE *out) {
    unsigned long long page = 0, off = 0, count = 0, pfn = 0, step = 0;
    char path[256];
    if (sscanf(line, "FLIP %llu %llu", &page, &off) == 2) {
        if (!g_mem || page >= g_num_pages || off >= PAGE_SIZE_4K) {
            fputs("ERR flip\n", out);
        } else {
            g_mem[page * PAGE_SIZE_4K + off] ^= 0x01;
            fputs("FLIPPED\n", out);
        }
    } else if (strcmp(line, "FIRSTDIRTY") == 0) {
        long long first = -1;
        for (uint64_t i = 0; g_ever_dirty && i < g_num_pages; i++) {
            if (g_ever_dirty[i]) {
                first = (long long)i;
                break;
            }
        }
        fprintf(out, "DIRTY %lld\n", first);
    } else if (sscanf(line, "DUMP %llu", &page) == 1) {
        if (!g_mem || page >= g_num_pages) {
            fputs("ERR dump\n", out);
        } else {
            for (uint64_t i = 0; i < PAGE_SIZE_4K; i++) {
                fprintf(out, "%02x", g_mem[page * PAGE_SIZE_4K + i]);
            }
            fputc('\n', out);
        }
    } else if (sscanf(line, "PAGEMAP %255s", path) == 1) {
        memcpy(s_pagemap, path, strlen(path) + 1);
        g_pagemap_path = s_pagemap;
        fputs("PAGEMAP\n", out);
    } else if (sscanf(line, "PFN %llu %llu %llu %llu", &page, &count, &pfn, &step) == 4) {
        fputs(pagemap_put(page, count, true, pfn, step) ? "PFN\n" : "ERR pfn\n", out);
    } else if (sscanf(line, "NOPFN %llu %llu", &page, &count) == 2) {
        fputs(pagemap_put(page, count, false, 0, 0) ? "NOPFN\n" : "ERR nopfn\n", out);
    } else if (strcmp(line, "SNAP") == 0) {
        snap_take();
        fputs("SNAPPED\n", out);
    } else if (strcmp(line, "ROLLBACK") == 0) {
        fputs(snap_put_back() ? "ROLLED_BACK\n" : "ERR rollback\n", out);
    } else {
        return false;
    }
    return true;
}

/* One connection of the stand-in VM. */
static void serve_one(int cfd) {
    char line[256];
    size_t len = 0;
    /* The handshake, byte by byte, so that the command after it stays unread. */
    for (;;) {
        char c;
        if (read(cfd, &c, 1) != 1 || len >= sizeof(line) - 1) return;
        if (c == '\n') break;
        line[len++] = c;
    }
    line[len] = '\0';
    unsigned port = 0;
    if (sscanf(line, "CONNECT %u", &port) != 1) return;
    snprintf(line, sizeof(line), "OK %u\n", port);
    write_str(cfd, line);

    /* Look at the command without taking it: a guest command is the guest's to read. */
    char *nl = NULL;
    ssize_t got = 0;
    bool closed = false; /* the client has half-closed: no more bytes come */
    while (nl == NULL) {
        got = recv(cfd, line, sizeof(line) - 1, MSG_PEEK);
        if (got <= 0) return;
        nl = memchr(line, '\n', (size_t)got);
        if (nl == NULL) {
            /* A long line, or a short one with no newline that will stay so:
             * the guest's code reads it, and answers what the guest answers. */
            if ((size_t)got >= sizeof(line) - 1 || closed) break;
            struct pollfd p = {.fd = cfd, .events = POLLRDHUP, .revents = 0};
            if (poll(&p, 1, 1) > 0 && (p.revents & (POLLRDHUP | POLLHUP))) closed = true;
        }
    }
    if (nl != NULL) {
        size_t taken = (size_t)(nl - line) + 1;
        *nl = '\0';
        int ofd = dup(cfd);
        FILE *out = (ofd >= 0) ? fdopen(ofd, "w") : NULL;
        if (out == NULL) return;
        bool own = own_cmd(line, out);
        fclose(out);
        if (own) {
            ssize_t r = read(cfd, line, taken);
            (void)r;
            return;
        }
    }
    handle_client(cfd);
}

static int serve(const char *path) {
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(path) >= sizeof(addr.sun_path)) {
        fprintf(stderr, "socket path too long\n");
        return 2;
    }
    memcpy(addr.sun_path, path, strlen(path) + 1);
    signal(SIGPIPE, SIG_IGN);
    int sfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (sfd < 0 || bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(sfd, 16) != 0) {
        perror("serve");
        return 2;
    }
    puts("READY");
    fflush(stdout);
    for (;;) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) continue;
        serve_one(cfd);
        close(cfd);
    }
}

int main(int argc, char **argv) {
    const char *mark_dir = getenv("MEMTOUCH_MARK_DIR");
    const char *wait_ms = getenv("MEMTOUCH_EFFECT_WAIT_MS");
    /* Never the folder of a real VM: a test must not write under /run of this
     * host. With no folder named, MARK fails (a folder under a device file). */
    g_mark_dir = mark_dir ? mark_dir : "/dev/null/e3";
    if (wait_ms) g_effect_wait_ms = atoi(wait_ms);

    if (argc == 3 && strcmp(argv[1], "--serve") == 0) return serve(argv[2]);
    if (argc != 1) {
        fprintf(stderr, "usage: %s [--serve <socket path>]\n", argv[0]);
        return 2;
    }

    char line[256];
    while (fgets(line, sizeof(line), stdin) != NULL) {
        line[strcspn(line, "\r\n")] = '\0';
        if (!own_cmd(line, stdout)) guest_cmd(line);
    }
    return 0;
}
