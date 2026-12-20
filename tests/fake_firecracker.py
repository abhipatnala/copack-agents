"""Stand-in for a Firecracker process, to drive the coordinator's load, resume and freeze
calls on a host without KVM.

Usage: fake_firecracker.py API_SOCK VSOCK_UDS LOG N_PAGES OUT_FILE [--dirty GEN:PAGE,PAGE,...]

It listens on API_SOCK and answers the API calls that the coordinator sends. Every request
is appended to LOG as one line: "<request line> <body>".

  PUT /snapshot/load   With the Uffd backend it does Firecracker's handshake with the pager:
                       it makes a userfaultfd, registers an anonymous region of N_PAGES and
                       sends the fd and the layout over the pager's socket. It touches no
                       page of the region. The VM is then Paused. If the body has
                       "resume_vm": true, it resumes at once.
  PATCH /vm Resumed    The guest runs: it reads every page of the region (each read faults
                       and the pager serves it), appends the bytes to OUT_FILE one page at a
                       time, and answers PING on VSOCK_UDS. A second resume is ignored, as
                       Firecracker's document says.
  PATCH /vm Paused     Accepted.
  PUT /snapshot/create Writes a sparse diff file to mem_file_path with the pages of --dirty
                       (content page(GEN, i) of tests/crashsafe_support.py) and a small
                       vmstate to snapshot_path.

Before a resume OUT_FILE does not exist and VSOCK_UDS is not bound, so a test can see that
the guest did not run.
"""
import ctypes
import fcntl
import json
import os
import socket
import struct
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import page, write_sparse  # noqa: E402
from fake_fc import MODE_MISSING, NR_USERFAULTFD, PAGE, UFFD_API, UFFD_USER_MODE_ONLY, UFFDIO_API, UFFDIO_REGISTER, libc  # noqa: E402

libc.memcpy.restype = ctypes.c_void_p
libc.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]


class FakeVm:
    def __init__(self, vsock_uds: str, n_pages: int, out_path: str, dirty: tuple[int, list[int]]) -> None:
        self.vsock_uds, self.n_pages, self.out_path, self.dirty = vsock_uds, n_pages, out_path, dirty
        self.addr = 0
        self.state = "Not started"

    def load(self, body: dict) -> None:
        backend = body.get("mem_backend", {})
        if backend.get("backend_type") == "Uffd":
            size = self.n_pages * PAGE
            flags = os.O_CLOEXEC | os.O_NONBLOCK
            uffd = libc.syscall(NR_USERFAULTFD, flags | UFFD_USER_MODE_ONLY)
            if uffd < 0:
                uffd = libc.syscall(NR_USERFAULTFD, flags)
            if uffd < 0:
                raise OSError(ctypes.get_errno(), "userfaultfd failed")
            fcntl.ioctl(uffd, UFFDIO_API, bytearray(struct.pack("QQQ", UFFD_API, 0, 0)))
            self.addr = libc.mmap(None, size, 3, 0x22, -1, 0)  # RW, MAP_PRIVATE|MAP_ANONYMOUS
            fcntl.ioctl(uffd, UFFDIO_REGISTER, bytearray(struct.pack("QQQQ", self.addr, size, MODE_MISSING, 0)))
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(backend["backend_path"])
            regions = [{"base_host_virt_addr": self.addr, "size": size, "offset": 0, "page_size": PAGE}]
            socket.send_fds(s, [json.dumps(regions).encode()], [uffd])
            s.close()
        self.state = "Paused"
        if body.get("resume_vm") is True:
            self.resume()

    def resume(self) -> None:
        if self.state != "Paused":
            return  # successive resumes are ignored
        self.state = "Running"
        threading.Thread(target=self._guest, daemon=True).start()

    def _guest(self) -> None:
        if self.addr:
            buf = ctypes.create_string_buffer(PAGE)
            fd = os.open(self.out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                for i in range(self.n_pages):
                    libc.memcpy(buf, self.addr + i * PAGE, PAGE)  # faults, served by the pager
                    os.write(fd, buf.raw)
            finally:
                os.close(fd)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(self.vsock_uds)
        srv.listen(4)
        while True:
            conn, _ = srv.accept()
            try:
                f = conn.makefile("rwb")
                if f.readline().startswith(b"CONNECT"):
                    f.write(b"OK 1073741824\n")
                    f.flush()
                    cmd = f.readline().strip()
                    f.write(b"PONG\n" if cmd == b"PING" else b"OK\n")
                    f.flush()
            except OSError:
                pass
            finally:
                conn.close()

    def snapshot_create(self, body: dict) -> None:
        gen, pages = self.dirty
        write_sparse(Path(body["mem_file_path"]), self.n_pages, {i: page(gen, i) for i in pages})
        Path(body["snapshot_path"]).write_bytes(b"fake vmstate of generation %d\n" % gen)


def read_request(conn: socket.socket) -> tuple[str, bytes]:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(65536)
        if not chunk:
            break
        data += chunk
    head, _, body = data.partition(b"\r\n\r\n")
    length = 0
    for line in head.split(b"\r\n")[1:]:
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            length = int(value.strip())
    while len(body) < length:
        chunk = conn.recv(65536)
        if not chunk:
            break
        body += chunk
    return head.split(b"\r\n")[0].decode("ascii", "replace"), body


def main() -> int:
    api_sock, vsock_uds, log, n_pages, out_path = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    dirty: tuple[int, list[int]] = (2, [])
    if "--dirty" in sys.argv[6:]:
        gen, _, pages = sys.argv[sys.argv.index("--dirty") + 1].partition(":")
        dirty = (int(gen), [int(p) for p in pages.split(",") if p])
    os.umask(0o077)
    vm = FakeVm(vsock_uds, n_pages, out_path, dirty)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(api_sock)
    srv.listen(4)
    while True:
        conn, _ = srv.accept()
        try:
            line, raw = read_request(conn)
            with open(log, "ab") as f:
                f.write(line.encode() + b" " + raw + b"\n")
            body = json.loads(raw) if raw else {}
            method, path = line.split()[0], line.split()[1]
            if (method, path) == ("PUT", "/snapshot/load"):
                vm.load(body)
            elif (method, path) == ("PATCH", "/vm") and body.get("state") == "Resumed":
                vm.resume()
            elif (method, path) == ("PUT", "/snapshot/create"):
                vm.snapshot_create(body)
            conn.sendall(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
        except Exception as exc:  # noqa: BLE001
            msg = json.dumps({"fault_message": str(exc)}).encode()
            conn.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: %d\r\n\r\n" % len(msg) + msg)
        finally:
            conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
