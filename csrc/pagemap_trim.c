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
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

/*
 * pagemap_trim: Crash-safe clean file-backed page trimmer for Firecracker VMs
 * on the File backend.
 *
 * Inspects /proc/<pid>/maps and /proc/<pid>/pagemap to find ONLY resident,
 * clean, file-backed pages in the guest RAM mapping, then invokes
 * process_madvise(MADV_PAGEOUT) in coalesced iovec batches.
 *
 * Why MADV_PAGEOUT (not MADV_DONTNEED)?
 * On Linux 7.0, cross-process process_madvise(MADV_DONTNEED) returns EINVAL,
 * whereas MADV_PAGEOUT drops clean file-backed pages immediately with zero
 * swap and zero disk writes while leaving dirty anonymous pages untouched!
 *
 * Also supports --drop-shadow PATH for a non-blocking single-syscall
 * POSIX_FADV_DONTNEED drop on the backing mem.full file after each turn.
 */

#define PAGE_SIZE_4K       4096ULL
#define PM_PRESENT         (1ULL << 63)
#define PM_SWAPPED         (1ULL << 62)
#define PM_FILE_OR_SHMEM   (1ULL << 61)
#define PM_SOFT_DIRTY      (1ULL << 55)

#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434
#endif

#ifndef SYS_process_madvise
#define SYS_process_madvise 440
#endif

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int drop_shadow_file(const char *path) {
    uint64_t t0 = now_ns();
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) {
        perror("open shadow");
        return 1;
    }
#ifdef POSIX_FADV_DONTNEED
    int rc = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#else
    int rc = 0;
#endif
    close(fd);
    uint64_t us = (now_ns() - t0) / 1000ULL;
    printf("{\"op\":\"drop_shadow\",\"rc\":%d,\"elapsed_ms\":%.3f}\n",
           rc, (double)us / 1000.0);
    return (rc == 0) ? 0 : 1;
}

static int find_guest_mapping(pid_t pid, const char *match_path,
                              uint64_t min_bytes,
                              uint64_t *out_start, uint64_t *out_end) {
    char maps_path[128];
    snprintf(maps_path, sizeof(maps_path), "/proc/%d/maps", (int)pid);
    FILE *f = fopen(maps_path, "r");
    if (!f) {
        perror("fopen maps");
        return -1;
    }

    char line[1024];
    uint64_t best_start = 0, best_end = 0, best_len = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long s = 0, e = 0;
        char perms[8] = {0};
        char path[512] = {0};
        int nf = sscanf(line, "%llx-%llx %7s %*x %*s %*u %511[^\n]", &s, &e, perms, path);
        if (nf < 3) continue;
        if (perms[0] != 'r' || perms[1] != 'w') continue;

        uint64_t len = (uint64_t)(e - s);
        if (len < min_bytes) continue;

        if (match_path && match_path[0] != '\0') {
            if (nf >= 4 && strstr(path, match_path) != NULL) {
                best_start = (uint64_t)s;
                best_end = (uint64_t)e;
                best_len = len;
                break;
            }
        } else {
            /* Pick largest rw-p mapping matching a snapshot file (or largest rw-p) */
            if (perms[3] == 'p' && len > best_len) {
                best_start = (uint64_t)s;
                best_end = (uint64_t)e;
                best_len = len;
            }
        }
    }
    fclose(f);
    if (best_len == 0) return -1;
    *out_start = best_start;
    *out_end = best_end;
    return 0;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage:\n"
            "  %s --pid PID [--match SUBSTR] [--min-mb N] [--dry-run]\n"
            "  %s --drop-shadow FILE_PATH\n",
            prog, prog);
}

int main(int argc, char **argv) {
    pid_t pid = -1;
    const char *match_path = NULL;
    const char *shadow_path = NULL;
    uint64_t min_mb = 64;
    bool dry_run = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--pid") == 0 && i + 1 < argc) {
            pid = (pid_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--match") == 0 && i + 1 < argc) {
            match_path = argv[++i];
        } else if (strcmp(argv[i], "--min-mb") == 0 && i + 1 < argc) {
            min_mb = (uint64_t)atoll(argv[++i]);
        } else if (strcmp(argv[i], "--drop-shadow") == 0 && i + 1 < argc) {
            shadow_path = argv[++i];
        } else if (strcmp(argv[i], "--dry-run") == 0) {
            dry_run = true;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    if (shadow_path) {
        return drop_shadow_file(shadow_path);
    }
    if (pid <= 0) {
        usage(argv[0]);
        return 2;
    }

#ifndef __linux__
    (void)match_path;
    (void)min_mb;
    (void)dry_run;
    (void)find_guest_mapping;
    fprintf(stderr, "pagemap_trim requires Linux /proc/<pid>/pagemap and process_madvise\n");
    return 1;
#else
    uint64_t t0 = now_ns();

    uint64_t vma_start = 0, vma_end = 0;
    if (find_guest_mapping(pid, match_path, min_mb * 1024ULL * 1024ULL,
                           &vma_start, &vma_end) != 0) {
        fprintf(stderr, "pagemap_trim: guest mapping not found for pid %d\n", (int)pid);
        return 1;
    }

    char pm_path[128];
    snprintf(pm_path, sizeof(pm_path), "/proc/%d/pagemap", (int)pid);
    int pm_fd = open(pm_path, O_RDONLY);
    if (pm_fd < 0) {
        perror("open pagemap");
        return 1;
    }

    int pidfd = (int)syscall(SYS_pidfd_open, pid, 0);
    if (pidfd < 0) {
        perror("pidfd_open");
        close(pm_fd);
        return 1;
    }

    uint64_t total_pages = (vma_end - vma_start) / PAGE_SIZE_4K;
    uint64_t clean_file_pages = 0;
    uint64_t dirty_anon_pages = 0;
    uint64_t trimmed_bytes = 0;
    uint64_t syscalls = 0;

    const size_t chunk_pages = 16384; /* 64 MiB per pagemap read */
    uint64_t *entries = (uint64_t *)malloc(chunk_pages * sizeof(uint64_t));
    if (!entries) {
        perror("malloc");
        close(pidfd);
        close(pm_fd);
        return 1;
    }

    struct iovec iovs[1024];
    int niov = 0;

    uint64_t run_start = 0;
    uint64_t run_len = 0;

    for (uint64_t p = 0; p < total_pages; p += chunk_pages) {
        uint64_t n = total_pages - p;
        if (n > chunk_pages) n = chunk_pages;
        off_t pm_off = (off_t)(((vma_start / PAGE_SIZE_4K) + p) * sizeof(uint64_t));
        ssize_t r = pread(pm_fd, entries, (size_t)(n * sizeof(uint64_t)), pm_off);
        if (r <= 0) break;
        uint64_t got = (uint64_t)r / sizeof(uint64_t);

        for (uint64_t i = 0; i < got; i++) {
            uint64_t e = entries[i];
            bool present = (e & PM_PRESENT) != 0;
            bool is_file = (e & PM_FILE_OR_SHMEM) != 0;
            uint64_t addr = vma_start + (p + i) * PAGE_SIZE_4K;

            if (present && is_file) {
                clean_file_pages++;
                if (run_len == 0) {
                    run_start = addr;
                    run_len = PAGE_SIZE_4K;
                } else if (run_start + run_len == addr) {
                    run_len += PAGE_SIZE_4K;
                } else {
                    iovs[niov].iov_base = (void *)(uintptr_t)run_start;
                    iovs[niov].iov_len = (size_t)run_len;
                    niov++;
                    run_start = addr;
                    run_len = PAGE_SIZE_4K;
                }
            } else {
                if (present && !is_file) {
                    dirty_anon_pages++;
                }
                if (run_len > 0) {
                    iovs[niov].iov_base = (void *)(uintptr_t)run_start;
                    iovs[niov].iov_len = (size_t)run_len;
                    niov++;
                    run_len = 0;
                }
            }

            if (niov == 1024) {
                if (!dry_run) {
                    ssize_t mr = syscall(SYS_process_madvise, pidfd, iovs,
                                         (size_t)niov, MADV_PAGEOUT, 0U);
                    if (mr > 0) trimmed_bytes += (uint64_t)mr;
                    syscalls++;
                }
                niov = 0;
            }
        }
    }

    if (run_len > 0) {
        iovs[niov].iov_base = (void *)(uintptr_t)run_start;
        iovs[niov].iov_len = (size_t)run_len;
        niov++;
    }
    if (niov > 0 && !dry_run) {
        ssize_t mr = syscall(SYS_process_madvise, pidfd, iovs,
                             (size_t)niov, MADV_PAGEOUT, 0U);
        if (mr > 0) trimmed_bytes += (uint64_t)mr;
        syscalls++;
    }

    uint64_t elapsed_us = (now_ns() - t0) / 1000ULL;
    printf("{\"pid\":%d,\"scanned_pages\":%" PRIu64 ",\"clean_file_pages\":%" PRIu64
           ",\"dirty_anon_pages\":%" PRIu64 ",\"trimmed_mb\":%.3f,\"syscalls\":%" PRIu64
           ",\"elapsed_ms\":%.3f}\n",
           (int)pid, total_pages, clean_file_pages, dirty_anon_pages,
           (double)trimmed_bytes / (1024.0 * 1024.0), syscalls,
           (double)elapsed_us / 1000.0);

    free(entries);
    close(pidfd);
    close(pm_fd);
    return 0;
#endif
}
