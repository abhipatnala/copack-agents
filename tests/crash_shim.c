/* LD_PRELOAD shim for the freeze crash tests.
 *
 * 1. Power-loss trace. With COPACK_SHIM_TRACE=<file> and COPACK_SHIM_PREFIX=<dir>,
 *    every open, pwrite, ftruncate, fsync/fdatasync, rename, unlink and close that
 *    touches a path under <dir> is appended to <file>, with the written bytes.
 *    tests/crashsafe_support.py replays the trace into a model file system that
 *    keeps only what was synced, which is what a power loss leaves behind.
 *    A write() or a writable shared mmap on a traced file is logged as an
 *    unsupported step, so the model fails instead of missing a write.
 * 2. Read errors. With COPACK_SHIM_EIO_PATH=<file>, every pread on that file
 *    fails with EIO.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

#define MAX_FD 4096

static int g_trace_fd = -2;
static const char *g_prefix = NULL;
static size_t g_prefix_len = 0;
static const char *g_eio_path = NULL;
static unsigned char g_tracked[MAX_FD];
static unsigned char g_eio[MAX_FD];

static void shim_init(void) {
    if (g_trace_fd != -2) return;
    g_trace_fd = -1;
    const char *trace = getenv("COPACK_SHIM_TRACE");
    g_prefix = getenv("COPACK_SHIM_PREFIX");
    g_prefix_len = g_prefix ? strlen(g_prefix) : 0;
    g_eio_path = getenv("COPACK_SHIM_EIO_PATH");
    if (trace && g_prefix_len > 0) {
        g_trace_fd = (int)syscall(SYS_open, trace, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    }
}

static int under_prefix(const char *path) {
    return g_trace_fd >= 0 && path && strncmp(path, g_prefix, g_prefix_len) == 0;
}

static void emit(const char *buf, size_t len) {
    while (len > 0) {
        long w = syscall(SYS_write, g_trace_fd, buf, len);
        if (w <= 0) return;
        buf += w;
        len -= (size_t)w;
    }
}

static void emitf(const char *fmt, ...) {
    char line[4096];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    if (n > 0) emit(line, (size_t)n < sizeof(line) ? (size_t)n : sizeof(line) - 1);
}

static int tracked(int fd) {
    return g_trace_fd >= 0 && fd >= 0 && fd < MAX_FD && g_tracked[fd];
}

int open(const char *path, int flags, ...) {
    static int (*real)(const char *, int, ...) = NULL;
    if (!real) real = (int (*)(const char *, int, ...))dlsym(RTLD_NEXT, "open");
    shim_init();
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    int fd = real(path, flags, mode);
    if (fd >= 0 && fd < MAX_FD) {
        g_tracked[fd] = 0;
        g_eio[fd] = (g_eio_path && path && strcmp(path, g_eio_path) == 0) ? 1 : 0;
        if (under_prefix(path)) {
            g_tracked[fd] = 1;
            emitf("O %d %d %s\n", fd, flags, path);
        }
    }
    return fd;
}

int open64(const char *path, int flags, ...) {
    mode_t mode = 0;
    if (flags & O_CREAT) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    return open(path, flags, mode);
}

static ssize_t do_pwrite(int fd, const void *buf, size_t n, off_t off) {
    static ssize_t (*real)(int, const void *, size_t, off_t) = NULL;
    if (!real) real = (ssize_t (*)(int, const void *, size_t, off_t))dlsym(RTLD_NEXT, "pwrite");
    shim_init();
    ssize_t w = real(fd, buf, n, off);
    if (w > 0 && tracked(fd)) {
        static const char hex[] = "0123456789abcdef";
        size_t len = (size_t)w;
        char *line = (char *)malloc(len * 2 + 96);
        if (line) {
            int h = snprintf(line, 96, "W %d %lld %zu ", fd, (long long)off, len);
            const unsigned char *p = (const unsigned char *)buf;
            for (size_t i = 0; i < len; i++) {
                line[h + 2 * i] = hex[p[i] >> 4];
                line[h + 2 * i + 1] = hex[p[i] & 15];
            }
            line[h + 2 * len] = '\n';
            emit(line, (size_t)h + 2 * len + 1);
            free(line);
        }
    }
    return w;
}

ssize_t pwrite(int fd, const void *buf, size_t n, off_t off) { return do_pwrite(fd, buf, n, off); }
ssize_t pwrite64(int fd, const void *buf, size_t n, off_t off) { return do_pwrite(fd, buf, n, off); }

ssize_t write(int fd, const void *buf, size_t n) {
    shim_init();
    if (tracked(fd)) emitf("X %d write\n", fd);
    return (ssize_t)syscall(SYS_write, fd, buf, n);
}

static ssize_t do_pread(int fd, void *buf, size_t n, off_t off) {
    static ssize_t (*real)(int, void *, size_t, off_t) = NULL;
    if (!real) real = (ssize_t (*)(int, void *, size_t, off_t))dlsym(RTLD_NEXT, "pread");
    shim_init();
    if (fd >= 0 && fd < MAX_FD && g_eio[fd]) {
        errno = EIO;
        return -1;
    }
    return real(fd, buf, n, off);
}

ssize_t pread(int fd, void *buf, size_t n, off_t off) { return do_pread(fd, buf, n, off); }
ssize_t pread64(int fd, void *buf, size_t n, off_t off) { return do_pread(fd, buf, n, off); }

static int do_ftruncate(int fd, off_t len) {
    static int (*real)(int, off_t) = NULL;
    if (!real) real = (int (*)(int, off_t))dlsym(RTLD_NEXT, "ftruncate");
    shim_init();
    int rc = real(fd, len);
    if (rc == 0 && tracked(fd)) emitf("T %d %lld\n", fd, (long long)len);
    return rc;
}

int ftruncate(int fd, off_t len) { return do_ftruncate(fd, len); }
int ftruncate64(int fd, off_t len) { return do_ftruncate(fd, len); }

int fdatasync(int fd) {
    static int (*real)(int) = NULL;
    if (!real) real = (int (*)(int))dlsym(RTLD_NEXT, "fdatasync");
    shim_init();
    int rc = real(fd);
    if (rc == 0 && tracked(fd)) emitf("S %d\n", fd);
    return rc;
}

int fsync(int fd) {
    static int (*real)(int) = NULL;
    if (!real) real = (int (*)(int))dlsym(RTLD_NEXT, "fsync");
    shim_init();
    int rc = real(fd);
    if (rc == 0 && tracked(fd)) emitf("S %d\n", fd);
    return rc;
}

int rename(const char *from, const char *to) {
    static int (*real)(const char *, const char *) = NULL;
    if (!real) real = (int (*)(const char *, const char *))dlsym(RTLD_NEXT, "rename");
    shim_init();
    int rc = real(from, to);
    if (rc == 0 && (under_prefix(from) || under_prefix(to))) emitf("R %s\t%s\n", from, to);
    return rc;
}

int unlink(const char *path) {
    static int (*real)(const char *) = NULL;
    if (!real) real = (int (*)(const char *))dlsym(RTLD_NEXT, "unlink");
    shim_init();
    int rc = real(path);
    if (rc == 0 && under_prefix(path)) emitf("U %s\n", path);
    return rc;
}

int close(int fd) {
    shim_init();
    if (tracked(fd)) emitf("C %d\n", fd);
    if (fd >= 0 && fd < MAX_FD) {
        g_tracked[fd] = 0;
        g_eio[fd] = 0;
    }
    return (int)syscall(SYS_close, fd);
}

void *mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    static void *(*real)(void *, size_t, int, int, int, off_t) = NULL;
    if (!real) real = (void *(*)(void *, size_t, int, int, int, off_t))dlsym(RTLD_NEXT, "mmap");
    shim_init();
    if (tracked(fd) && (flags & MAP_SHARED) && (prot & PROT_WRITE)) emitf("X %d mmap-shared-write\n", fd);
    return real(addr, len, prot, flags, fd, off);
}
