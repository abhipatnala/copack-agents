/*
 * Host driver for the C guest's commands (tests/test_mem_harness_faults.py).
 *
 * It includes csrc/memtouch_vsock.c whole, so the code under test is the
 * guest's own. Each line of stdin is one command. A guest command goes through
 * handle_client() over a socket pair, and its reply is printed. Three commands
 * are the driver's own:
 *   FLIP <page> <offset>      flip one bit of one byte of the guest's memory
 *   FIRSTDIRTY                print the index of the first page written after ALLOC
 *   DUMP <page>               print the page's 4096 bytes as hex
 */
#define main memtouch_guest_main
#include "../csrc/memtouch_vsock.c"
#undef main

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
    ssize_t n = read(sv[0], reply, sizeof(reply) - 1);
    close(sv[0]);
    if (n < 0) n = 0;
    reply[n] = '\0';
    fputs(reply, stdout);
}

int main(void) {
    char line[256];
    while (fgets(line, sizeof(line), stdin) != NULL) {
        line[strcspn(line, "\r\n")] = '\0';
        unsigned long long page = 0, off = 0;
        if (sscanf(line, "FLIP %llu %llu", &page, &off) == 2) {
            if (!g_mem || page >= g_num_pages || off >= PAGE_SIZE_4K) {
                puts("ERR flip");
            } else {
                g_mem[page * PAGE_SIZE_4K + off] ^= 0x01;
                puts("FLIPPED");
            }
        } else if (strcmp(line, "FIRSTDIRTY") == 0) {
            long long first = -1;
            for (uint64_t i = 0; g_ever_dirty && i < g_num_pages; i++) {
                if (g_ever_dirty[i]) {
                    first = (long long)i;
                    break;
                }
            }
            printf("DIRTY %lld\n", first);
        } else if (sscanf(line, "DUMP %llu", &page) == 1) {
            if (!g_mem || page >= g_num_pages) {
                puts("ERR dump");
            } else {
                for (uint64_t i = 0; i < PAGE_SIZE_4K; i++) {
                    printf("%02x", g_mem[page * PAGE_SIZE_4K + i]);
                }
                putchar('\n');
            }
        } else {
            guest_cmd(line);
        }
    }
    return 0;
}
