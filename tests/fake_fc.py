"""Stand-in for Firecracker's UFFD handshake, to drive uffd_daemon on a host without KVM.

Creates a userfaultfd, registers an anonymous region in MISSING mode, sends the fd plus
Firecracker-style region JSON to uffd_daemon over a UNIX socket, then reads every page
(each read faults and is served by the daemon) and appends the bytes to OUT_FILE one
page at a time, so a caller can see how far the read got if the pager stops.

Usage: fake_fc.py SOCK N_PAGES OUT_FILE [--blocking]
  --blocking  open the userfaultfd without O_NONBLOCK (poll() then reports POLLERR)
"""
import ctypes
import fcntl
import json
import os
import socket
import struct
import sys
import time

PAGE = 4096
NR_USERFAULTFD = 323          # x86_64
UFFDIO_API = 0xC018AA3F       # _IOWR(0xAA, 0x3F, struct uffdio_api)
UFFDIO_REGISTER = 0xC020AA00  # _IOWR(0xAA, 0x00, struct uffdio_register)
UFFD_API = 0xAA
UFFD_USER_MODE_ONLY = 1
MODE_MISSING = 1

libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]


def main() -> int:
    sock_path, n_pages, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    blocking = "--blocking" in sys.argv[4:]
    size = n_pages * PAGE
    # Firecracker opens the uffd with O_NONBLOCK: Linux poll() on a blocking uffd returns POLLERR.
    flags = os.O_CLOEXEC | (0 if blocking else os.O_NONBLOCK)
    # UFFD_USER_MODE_ONLY (Linux 5.11+) lets an unprivileged process create a
    # userfaultfd when vm.unprivileged_userfaultfd = 0. Older kernels reject the
    # flag with EINVAL; then try without it.
    uffd = libc.syscall(NR_USERFAULTFD, flags | UFFD_USER_MODE_ONLY)
    if uffd < 0:
        uffd = libc.syscall(NR_USERFAULTFD, flags)
    if uffd < 0:
        print("userfaultfd failed errno", ctypes.get_errno(), file=sys.stderr)
        return 2
    api = bytearray(struct.pack("QQQ", UFFD_API, 0, 0))
    fcntl.ioctl(uffd, UFFDIO_API, api)
    addr = libc.mmap(None, size, 3, 0x22, -1, 0)  # RW, MAP_PRIVATE|MAP_ANONYMOUS
    reg = bytearray(struct.pack("QQQQ", addr, size, MODE_MISSING, 0))
    fcntl.ioctl(uffd, UFFDIO_REGISTER, reg)

    deadline = time.monotonic() + 10
    while not os.path.exists(sock_path):
        if time.monotonic() > deadline:
            print("daemon socket never appeared", file=sys.stderr)
            return 3
        time.sleep(0.005)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sock_path)
    regions = [{"base_host_virt_addr": addr, "size": size, "offset": 0, "page_size": PAGE}]
    socket.send_fds(s, [json.dumps(regions).encode()], [uffd])
    s.close()

    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        for i in range(n_pages):
            os.write(fd, ctypes.string_at(addr + i * PAGE, PAGE))  # faults, served by the daemon
    finally:
        os.close(fd)
    os.close(uffd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
