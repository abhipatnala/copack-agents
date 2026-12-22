"""Stand-in for a Firecracker process whose guest keeps its whole state in guest memory.

Usage: fake_firecracker_marks.py [--pages N] API_SOCK VSOCK_UDS

It answers the API calls of a boot (the golden VM), of a snapshot load and of a
freeze, as tests/fake_firecracker.py does for a load and a freeze. Its guest
answers the commands of the C guest that the crash driver sends: PING, ALLOC,
SET_AGENT, TOUCH, VERIFY_PAGES_DIRTY, MARK, READMARK, EFFECT and EFFECTS.

What makes it a fair stand-in for a guest that comes back from a snapshot: the
guest has no state outside its memory region. The mark's variable, the mark's
file, the table of written pages and the effect answers are in pages of the
region, and every command reads them from there. After a load the region is
served by the real pager from the golden file and the agent's delta, so what
the guest says is what the freeze committed and the pager gave back.

  page 0   the guest's variables: one JSON object (heap, agent, generation,
           the mark, the tag of every written heap page)
  page 1   the mark's file of the guest's tmpfs: a length and the text
  page 2   the effect answers that the guest holds
  page 4.. the heap that TOUCH writes

A Diff snapshot writes the pages that were written since the load or since the
last snapshot. A Full snapshot writes every page. The process holds the set of
written pages, as a real VM process holds the dirty log.
"""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import os
import random
import re
import socket
import struct
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import write_sparse  # noqa: E402
from fake_fc import MODE_MISSING, NR_USERFAULTFD, PAGE, UFFD_API, UFFD_USER_MODE_ONLY, UFFDIO_API, UFFDIO_REGISTER, libc  # noqa: E402
from fake_firecracker import read_request  # noqa: E402

HEAP_FIRST = 4
MARK_PATH = "/run/e3/mark"
KEPT_EFFECTS = 32
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,30}")
NUMBER = re.compile(r"0|[1-9][0-9]{0,19}")


def heap_page(tag: int, idx: int) -> bytes:
    return struct.pack("<QQ", tag, idx) * (PAGE // 16)


class MarksVm:
    def __init__(self, vsock_uds: str, n_pages: int) -> None:
        self.vsock_uds, self.n_pages = vsock_uds, n_pages
        self.pinned = ""   # the vsock path of PUT /vsock, or of the loaded snapshot: every snapshot pins it
        self.addr = 0
        self.state = "Not started"
        self.written: set[int] = set()   # the dirty log of this process

    # --- guest memory ---

    def _map(self) -> None:
        self.addr = libc.mmap(None, self.n_pages * PAGE, 3, 0x22, -1, 0)  # RW, MAP_PRIVATE|MAP_ANONYMOUS

    def read(self, idx: int) -> bytes:
        return ctypes.string_at(self.addr + idx * PAGE, PAGE)   # faults, served by the pager

    def write(self, idx: int, data: bytes) -> None:
        ctypes.memmove(self.addr + idx * PAGE, data.ljust(PAGE, b"\0"), PAGE)
        self.written.add(idx)

    def variables(self) -> dict:
        raw = self.read(0).rstrip(b"\0")
        return json.loads(raw) if raw else {"heap": 0, "agent": 0, "gen": 1, "mark": None, "pages": {}}

    def keep(self, variables: dict) -> None:
        self.write(0, json.dumps(variables, separators=(",", ":")).encode("ascii"))

    # --- the API ---

    def boot(self) -> None:
        self._map()
        self.state = "Paused"
        self.resume()

    def load(self, body: dict) -> None:
        backend = body.get("mem_backend", {})
        if backend.get("backend_type") != "Uffd":
            raise ValueError("this stand-in loads with the Uffd backend only")
        self.restore_vsock(Path(body["snapshot_path"]))
        size = self.n_pages * PAGE
        flags = os.O_CLOEXEC | os.O_NONBLOCK
        uffd = libc.syscall(NR_USERFAULTFD, flags | UFFD_USER_MODE_ONLY)
        if uffd < 0:
            uffd = libc.syscall(NR_USERFAULTFD, flags)
        if uffd < 0:
            raise OSError(ctypes.get_errno(), "userfaultfd failed")
        fcntl.ioctl(uffd, UFFDIO_API, bytearray(struct.pack("QQQ", UFFD_API, 0, 0)))
        self._map()
        fcntl.ioctl(uffd, UFFDIO_REGISTER, bytearray(struct.pack("QQQQ", self.addr, size, MODE_MISSING, 0)))
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(backend["backend_path"])
        regions = [{"base_host_virt_addr": self.addr, "size": size, "offset": 0, "page_size": PAGE}]
        socket.send_fds(s, [json.dumps(regions).encode()], [uffd])
        s.close()
        self.written = set()
        self.state = "Paused"
        if body.get("resume_vm") is True:
            self.resume()

    def resume(self) -> None:
        if self.state != "Paused":
            return
        first = not hasattr(self, "_thread")
        self.state = "Running"
        if first:
            self._thread = threading.Thread(target=self._guest, daemon=True)
            self._thread.start()

    def snapshot_create(self, body: dict) -> None:
        full = body.get("snapshot_type") == "Full"
        pages = range(self.n_pages) if full else sorted(self.written)
        write_sparse(Path(body["mem_file_path"]), self.n_pages, {i: self.read(i) for i in pages})
        Path(body["snapshot_path"]).write_bytes(b"stand-in vmstate, %d page(s) written\n" % len(pages)
                                                + (f"vsock {self.pinned}\n".encode() if self.pinned else b""))
        self.written = set()

    def restore_vsock(self, vmstate: Path) -> None:
        """As Firecracker does at a load: the vsock device binds its socket at the path that the
        snapshot pins (the uds_path of the golden VM's PUT /vsock). A folder that is not there
        fails the load. The coordinator starts each VM with its slot folder bound onto the VM's
        own socket folder (E3_STANDIN_SLOT names the slot folder): a socket pinned in that
        folder lands in the VM's socket folder, one pinned in another folder lands there."""
        pinned = next((ln[6:] for ln in vmstate.read_text(errors="replace").splitlines() if ln.startswith("vsock ")), "")
        if not pinned:
            return   # a snapshot of a VM that set no vsock path
        if not Path(pinned).parent.is_dir():
            raise OSError(2, f"Failed to restore devices: VsockUnixBackend(UnixBind(No such file or directory)): "
                             f"{pinned}")
        slot = os.environ.get("E3_STANDIN_SLOT", "")
        if slot and Path(pinned).parent != Path(slot):
            self.vsock_uds = pinned   # not the folder that the slot binds: the guest is not where the host looks
        self.pinned = pinned

    # --- the guest ---

    def _guest(self) -> None:
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(self.vsock_uds)
        srv.listen(8)
        while True:
            conn, _ = srv.accept()
            try:
                f = conn.makefile("rwb")
                if f.readline().startswith(b"CONNECT"):
                    f.write(b"OK 1073741824\n")
                    f.flush()
                    cmd = f.readline().decode("ascii", "replace").strip()
                    f.write(self.command(cmd, f).encode("ascii") + b"\n")
                    f.flush()
            except (OSError, ValueError):
                pass
            finally:
                conn.close()

    def command(self, cmd: str, f) -> str:  # noqa: ANN001 - the connection, for EFFECT
        w = cmd.split()
        if cmd == "PING":
            return "PONG"
        v = self.variables()
        heap = list(range(HEAP_FIRST, self.n_pages))
        if w[:1] == ["ALLOC"] and len(w) >= 2:
            v.update(heap=len(heap), agent=int(w[2]) if len(w) > 2 else 0)
            self.keep(v)
            return f"OK {len(heap)}"
        if w[:1] == ["SET_AGENT"] and len(w) == 2 and w[1].isdigit():
            v["agent"] = int(w[1])
            self.keep(v)
            return f"OK {v['agent']}"
        if w[:1] == ["TOUCH"] and len(w) >= 2:
            if not v["heap"]:
                return "ERR bad_touch"
            seed = int(w[3]) if len(w) > 3 else 1
            count = max(1, min(len(heap), int(float(w[1]) * 4)))
            v["gen"] += 1
            tag = (v["agent"] << 32) | v["gen"]
            for idx in random.Random(seed).sample(heap, count):
                self.write(idx, heap_page(tag, idx))
                v["pages"][str(idx)] = tag
            self.keep(v)
            return f"OK {v['gen']} {len(v['pages'])}"
        if cmd == "VERIFY_PAGES_DIRTY":
            if not v["heap"]:
                return "ERR no_alloc"
            total = hashlib.blake2b(digest_size=8)
            for idx in sorted(int(k) for k in v["pages"]):
                data = self.read(idx)
                if data != heap_page(v["pages"][str(idx)], idx):
                    return f"FAIL {idx}"
                total.update(data)
            return f"OK {len(v['pages'])} {len(v['pages'])} {v['agent']} {total.hexdigest()}"
        if w[:1] == ["MARK"]:
            if len(w) != 3 or not NAME.fullmatch(w[1]) or not NUMBER.fullmatch(w[2]):
                return "ERR bad_mark"
            text = f"{w[1]} {w[2]}\n".encode("ascii")
            self.write(1, struct.pack("<I", len(text)) + text)   # the file first, then the variable
            v["mark"] = [w[1], int(w[2])]
            self.keep(v)
            # E3_STANDIN_MARK_DIR_SYNC=<agent>:<n>: the C guest's reply when the sync of the
            # mark's folder fails after the rename. The mark is set, in the file and the variable.
            if os.environ.get("E3_STANDIN_MARK_DIR_SYNC") == f"{w[1]}:{w[2]}":
                return "ERR mark_dir_sync 5"
            return f"OK {w[1]} {w[2]}"
        if cmd == "READMARK":
            var = v["mark"] or ["-", "-"]
            if var[0] == os.environ.get("E3_STANDIN_HANG_READMARK", ""):
                threading.Event().wait()   # a guest that came up and does not answer
            raw = self.read(1)
            size = struct.unpack_from("<I", raw)[0]
            text = raw[4:4 + size].decode("ascii", "replace")
            m = re.fullmatch(r"(\S+) (\d+)\n", text)
            if size == 0:
                held = ["-", "-", "-"]
            else:
                held = [m[1], m[2], str(size)] if m else ["?", "?", str(size)]
            return f"OK {var[0]} {var[1]} {held[0]} {held[1]} {held[2]} {MARK_PATH}"
        if w[:1] == ["EFFECT"]:
            return self.effect(w, f)
        if cmd == "EFFECTS":
            e = self.effects()
            return " ".join([f"OK {len(e['kept'])} {e['asked']}"] + [f"{a}:{n}:{i}" for a, n, i in e["kept"]])
        return "ERR unknown"

    def effects(self) -> dict:
        raw = self.read(2).rstrip(b"\0")
        return json.loads(raw) if raw else {"asked": 0, "kept": []}

    def effect(self, w: list[str], f) -> str:  # noqa: ANN001
        key = w[-1] == "KEY"
        if key:
            w = w[:-1]
        if len(w) != 3 or not NAME.fullmatch(w[1]) or not (w[2] == "NEXT" or NUMBER.fullmatch(w[2])):
            return "ERR bad_effect"
        e = self.effects()
        agent = w[1]
        n = (max([k[1] for k in e["kept"] if k[0] == agent], default=0) + 1) if w[2] == "NEXT" else int(w[2])
        for held in e["kept"]:
            if held[0] == agent and held[1] == n:
                return f"OK {agent} {n} {held[2]} kept"
        f.write(f"EFFECT_REQ {agent} {n} {agent + '.' + str(n) if key else '-'}\n".encode("ascii"))
        f.flush()
        answer = f.readline().decode("ascii", "replace").split()
        # E3_STANDIN_NO_ANSWER=<agent>:<n>:<flag file>: once, the host's answer for this
        # step counts as too late. The host has applied the request; the guest keeps
        # nothing and says that it got no answer, as the C guest does after its wait.
        late = os.environ.get("E3_STANDIN_NO_ANSWER", "").split(":")
        if len(late) == 3 and late[:2] == [agent, str(n)] and not os.path.exists(late[2]):
            Path(late[2]).touch()
            answer = []
        if not answer:
            return "ERR effect_no_answer"
        if answer[0] == "EFFECT_NAK":
            return "ERR effect_refused"
        if len(answer) != 4 or answer[:3] != ["EFFECT_ACK", agent, str(n)] or not NAME.fullmatch(answer[3]):
            return "ERR effect_bad_answer"
        e["asked"] += 1
        e["kept"] = (e["kept"] + [[agent, n, answer[3]]])[-KEPT_EFFECTS:]
        self.write(2, json.dumps(e, separators=(",", ":")).encode("ascii"))
        return f"OK {agent} {n} {answer[3]} asked"


def main() -> int:
    args = sys.argv[1:]
    n_pages = 64
    if args[:1] == ["--pages"]:
        n_pages, args = int(args[1]), args[2:]
    api_sock, vsock_uds = args[0], args[1]
    os.umask(0o077)
    vm = MarksVm(vsock_uds, n_pages)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(api_sock)
    srv.listen(4)
    while True:
        conn, _ = srv.accept()
        try:
            line, raw = read_request(conn)
            body = json.loads(raw) if raw else {}
            method, path = line.split()[0], line.split()[1]
            if (method, path) == ("PUT", "/actions") and body.get("action_type") == "InstanceStart":
                vm.boot()
            elif (method, path) == ("PUT", "/vsock"):
                vm.pinned = str(body.get("uds_path", ""))
            elif (method, path) == ("PUT", "/snapshot/load"):
                if os.environ.get("E3_STANDIN_EXIT_AT_LOAD") == "1":
                    print("stand-in VM: exit 1 at the snapshot load", file=sys.stderr, flush=True)
                    os._exit(1)   # a VM process that dies at its first load
                vm.load(body)
            elif (method, path) == ("PATCH", "/vm") and body.get("state") == "Resumed":
                vm.resume()
            elif (method, path) == ("PATCH", "/vm") and body.get("state") == "Paused":
                vm.state = "Paused"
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
