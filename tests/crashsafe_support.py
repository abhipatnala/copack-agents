"""Shared helpers for the freeze crash-safety tests (no KVM needed).

- Page images that carry (generation, page index), so a test can name the
  generation of every page a restore returns.
- A thaw harness: the real uffd_daemon serving a fake guest (tests/fake_fc.py).
- A scratch folder per test run: one folder, one sub-folder per case that is
  removed when the case passes, the whole folder removed at the end. After a
  failure the folder is kept and its path and size are printed.
- A model file system for the power-loss test: it replays the trace that
  tests/crash_shim.c records and keeps only what was synced.
"""
from __future__ import annotations

import contextlib
import ctypes
import faulthandler
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

TESTS = Path(__file__).resolve().parent
BIN = Path(os.environ.get("COPACK_BIN_DIR", str(REPO / "bin")))
PAGE = 4096
GATE_MAGIC = 0x434F4C4F43494F32
# The longest one test of the freeze record, the gate budget and the helper's stop may run.
TEST_LIMIT_S = 120


def descendants() -> set[int]:
    """The live processes whose chain of parents leads to this test process: its children,
    their children, and so on. Never another process, also not one of the same group."""
    me, parent = os.getpid(), {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8", errors="replace") as f:
                fields = f.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        # After the name: state, ppid. A zombie holds no pipe and runs no code.
        if fields[0] != "Z":
            parent[int(name)] = int(fields[1])
    out = set()
    for pid in parent:
        up, steps = pid, 0
        while up in parent and up != me and steps < 4096:  # the count ends a chain that a reused pid closed
            up, steps = parent[up], steps + 1
        if up == me and pid != me:
            out.add(pid)
    return out


class LimitedTest(unittest.TestCase):
    """A test that runs past TEST_LIMIT_S prints every thread's stack and ends the test
    process with exit code 1, so that a broken freeze fails the run instead of hanging it.

    At its clean-up, also after a failure, the test ends each descendant of the test process
    that started during the test: the fake VM and the pager, whose output pipes a caller that
    captures the output would wait for. It ends no other process: not the runner, and not a
    process of another test that runs in the same process group. A descendant whose parent
    ended before the clean-up is no longer found. The limit's own exit runs no clean-up.
    """

    def setUp(self) -> None:
        super().setUp()
        before = descendants()
        self.addCleanup(self._end_new_descendants, before)
        faulthandler.dump_traceback_later(TEST_LIMIT_S, exit=True)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)

    @staticmethod
    def _end_new_descendants(before: set[int]) -> None:
        left = descendants() - before
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        deadline = time.monotonic() + 5.0
        while left and time.monotonic() < deadline:
            time.sleep(0.02)
            left &= descendants()


def require_binaries(*names: str) -> None:
    """Fail (never skip) when a helper binary is missing."""
    for name in names:
        p = BIN / name
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise AssertionError(
                f"helper binary {p} is missing: run `make bin/merge_diff bin/uffd_daemon bin/pagemap_trim`"
            )


# ---- Page images ------------------------------------------------------------

def page(gen: int, idx: int) -> bytes:
    return struct.pack("<QQ", gen, idx) * (PAGE // 16)


def write_full(path: Path, n: int, gen: int) -> None:
    with open(path, "wb") as f:
        for i in range(n):
            f.write(page(gen, i))


def write_sparse(path: Path, n: int, pages: dict[int, bytes]) -> None:
    with open(path, "wb") as f:
        f.truncate(n * PAGE)
    fd = os.open(path, os.O_WRONLY)
    try:
        for idx, data in pages.items():
            os.pwrite(fd, data, idx * PAGE)
    finally:
        os.close(fd)


def make_empty(path: Path, size: int) -> None:
    with open(path, "wb") as f:
        f.truncate(size)


def write_gate(path: Path, active: int, last_kv_ns: int = 0) -> None:
    path.write_bytes(struct.pack("<QiiQQQ", GATE_MAGIC, active, 2, 0, 0, last_kv_ns) + b"\0" * 24)


def bits_set(bm: Path, n: int) -> list[int]:
    b = bm.read_bytes()
    return [i for i in range(n) if i >> 3 < len(b) and b[i >> 3] & (1 << (i & 7))]


def classify(buf: bytes, n: int) -> list[str]:
    """Label every page: 'g<gen>' when it is exactly page(gen, i), else 'zero', 'short' or 'other'."""
    labels = []
    for i in range(n):
        p = buf[i * PAGE:(i + 1) * PAGE]
        if len(p) < PAGE:
            labels.append("short")
        elif p == b"\0" * PAGE:
            labels.append("zero")
        else:
            gen, idx = struct.unpack_from("<QQ", p, 0)
            labels.append(f"g{gen}" if (idx == i and p == page(gen, idx)) else "other")
    return labels


def counts(labels: list[str]) -> dict[str, int]:
    c: dict[str, int] = {}
    for x in labels:
        c[x] = c.get(x, 0) + 1
    return c


def image(n: int, base_gen: int, layers: list[tuple[int, list[int]]]) -> bytes:
    """Expected guest memory: golden of base_gen, then each (gen, pages) layer on top."""
    gens = [base_gen] * n
    for gen, pages in layers:
        for i in pages:
            gens[i] = gen
    return b"".join(page(g, i) for i, g in enumerate(gens))


def punch_hole(path: Path, offset: int, length: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
    fd = os.open(path, os.O_RDWR)
    try:
        if libc.fallocate(fd, 0x01 | 0x02, offset, length) != 0:  # KEEP_SIZE | PUNCH_HOLE
            raise OSError(ctypes.get_errno(), "fallocate(PUNCH_HOLE) failed")
    finally:
        os.close(fd)


def copy_sparse(src: Path, dst: Path) -> None:
    """Copy a directory tree and keep holes as holes."""
    subprocess.run(["cp", "-a", "--sparse=always", str(src), str(dst)], check=True)


# ---- Scratch folder ---------------------------------------------------------

class Scratch:
    """One scratch folder per test run."""

    def __init__(self) -> None:
        self.root: Path | None = None
        self.kept: list[Path] = []

    def _ensure(self) -> Path:
        if self.root is None:
            self.root = Path(tempfile.mkdtemp(prefix="copack-crashsafe-", dir=os.environ.get("COPACK_TEST_TMPDIR")))
        return self.root

    @contextlib.contextmanager
    def case(self, name: str) -> Iterator[Path]:
        d = self._ensure() / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        try:
            yield d
        except BaseException:
            self.kept.append(d)
            raise
        else:
            shutil.rmtree(d, ignore_errors=True)

    def finish(self) -> None:
        if self.root is None:
            return
        if self.kept:
            du = subprocess.run(["du", "-sh", str(self.root)], capture_output=True, text=True, check=False)
            size = du.stdout.split()[0] if du.stdout else "?"
            print(f"\nSCRATCH KEPT after failure: {self.root} ({size}); failed cases: "
                  f"{', '.join(p.name for p in self.kept)}", file=sys.stderr)
        else:
            shutil.rmtree(self.root, ignore_errors=True)
        self.root = None
        self.kept = []


SCRATCH = Scratch()


@contextlib.contextmanager
def short_link(target_dir: Path) -> Iterator[Path]:
    """A short path to target_dir, for AF_UNIX sockets (a socket path holds at most 107 bytes).

    Makes one symlink in the system tmp folder and removes it again. All data
    stays under target_dir.
    """
    link = Path(tempfile.gettempdir()) / f"cpk-{os.getpid()}-{time.monotonic_ns() % 10**9}"
    os.symlink(target_dir, link)
    try:
        yield link
    finally:
        os.unlink(link)


# ---- merge_diff and the pager ----------------------------------------------

def run_merge(args: list[str], env: dict[str, str] | None = None, timeout: float = 120.0
              ) -> tuple[int, dict, str]:
    e = dict(os.environ)
    if env:
        e.update(env)
    r = subprocess.run([str(BIN / "merge_diff"), *args], capture_output=True, text=True, env=e, timeout=timeout)
    info: dict = {}
    if r.stdout.strip():
        try:
            info = json.loads(r.stdout.strip().splitlines()[-1])
        except ValueError:
            pass
    return r.returncode, info, r.stderr


@dataclass
class Thaw:
    served_all: bool           # the fake guest read every page
    data: bytes                # what it read (may be short when the pager stopped)
    pages_read: int
    daemon_rc: int | None
    daemon_stderr: str
    stats: dict = field(default_factory=dict)


def thaw(work: Path, golden: Path, delta: Path, bm: Path, n: int, extra: list[str] | None = None,
         fake_fc_args: list[str] | None = None, env: dict[str, str] | None = None,
         timeout_s: float = 90.0) -> Thaw:
    """Serve a fake guest through the real uffd_daemon and return every page it sees.

    If the pager stops before the guest has read everything, the guest is
    killed (a real vCPU would hang on the fault) and the result says so.
    """
    work.mkdir(parents=True, exist_ok=True)
    sock = work / "u.sock"
    stats = work / "uffd_stats.json"
    out = work / "thawed.bin"
    err_path = work / "uffd.stderr"
    for p in (sock, stats, out):
        if p.exists():
            p.unlink()
    # The socket is named relative to cwd: an AF_UNIX path holds at most 107 bytes.
    cmd = [str(BIN / "uffd_daemon"), "--sock", sock.name, "--golden", str(golden), "--delta", str(delta),
           "--bitmap", str(bm), "--stats-out", str(stats)] + (extra or [])
    e = dict(os.environ)
    if env:
        e.update(env)
    with open(err_path, "wb") as errf:
        daemon = subprocess.Popen(cmd, stderr=errf, env=e, cwd=work)
    guest = subprocess.Popen([sys.executable, str(TESTS / "fake_fc.py"), sock.name, str(n), str(out),
                              *(fake_fc_args or [])], stderr=subprocess.PIPE, cwd=work)
    deadline = time.monotonic() + timeout_s
    served_all = False
    try:
        while True:
            grc = guest.poll()
            if grc is not None:
                served_all = grc == 0
                break
            if daemon.poll() is not None:
                # Give the guest a moment: a clean pager exit can race the last page.
                try:
                    served_all = guest.wait(timeout=0.5) == 0
                except subprocess.TimeoutExpired:
                    served_all = False
                break
            if time.monotonic() > deadline:
                raise TimeoutError(f"thaw did not finish within {timeout_s}s")
            time.sleep(0.005)
        if daemon.poll() is None:
            daemon.send_signal(signal.SIGTERM)  # as the coordinator does at freeze time
            daemon.wait(timeout=10)
    finally:
        for proc in (guest, daemon):
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if guest.stderr is not None:
            guest.stderr.close()
    if guest.returncode == 2:
        raise AssertionError(
            "the fake guest could not create a userfaultfd: run as root or set "
            "vm.unprivileged_userfaultfd=1 (these tests need Linux userfaultfd, not KVM)"
        )
    data = out.read_bytes() if out.exists() else b""
    st = {}
    if stats.exists():
        try:
            st = json.loads(stats.read_text())
        except ValueError:
            st = {}
    return Thaw(served_all=served_all, data=data, pages_read=len(data) // PAGE, daemon_rc=daemon.returncode,
                daemon_stderr=err_path.read_text(errors="replace"), stats=st)


def reconstruct(golden: Path, delta: Path, bm: Path, n: int) -> bytes:
    """Offline view of guest memory: delta where the bit is set, golden elsewhere."""
    g = golden.read_bytes()
    d = delta.read_bytes() if delta.exists() else b""
    b = bm.read_bytes() if bm.exists() else b""
    out = bytearray()
    for i in range(n):
        use_delta = (i >> 3) < len(b) and b[i >> 3] & (1 << (i & 7))
        src = d if use_delta else g
        out += src[i * PAGE:(i + 1) * PAGE].ljust(PAGE, b"\0")
    return bytes(out)


# ---- Coordinator fixture ----------------------------------------------------

def make_coordinator(root: Path, backend: str = "uffd", snapshots_dir: Path | None = None, **kw):
    """An FCCoordinator whose file paths live under root. No VM is ever started."""
    from copack_agents.config import CoordinatorConfig, PathsConfig
    from copack_agents.fc_coordinator import FCCoordinator

    paths = PathsConfig(
        work_dir=str(root / "work"),
        snapshots_dir=str(snapshots_dir or (root / "snapshots")),
        sockets_dir=str(root / "sockets"),
        logs_dir=str(root / "logs"),
        golden_dir=str(root / "golden"),
        kv_dir=str(root / "kv"),
        diff_ring_path=str(root / "diff.slot"),
        io_gate_path=str(root / "gate.shm"),
        phase_map_path=str(root / "phases.json"),
        bin_dir=str(BIN),
    )
    cfg = CoordinatorConfig(backend=backend, memory_max_mb=512, enable_io_gate=False, paths=paths)
    return FCCoordinator(cfg, mock_runtime=True, **kw)


def lay_out_fork(coord, rec, vmstate_golden: Path, golden: Path) -> None:
    """What a cold fork writes into the agent's snapshot folder."""
    prepare = getattr(coord, "_prepare_cold_fork", None)
    if prepare is not None:
        prepare(rec, vmstate_golden, golden)
        return
    # Layout of the code before the crash-safety work (for the baseline run).
    shutil.copy2(vmstate_golden, rec.vmstate_path)
    size = golden.stat().st_size
    make_empty(rec.mem_delta_path, size)
    make_empty(rec.dirty_bm_path, ((size + 4095) // 4096 + 7) // 8)


class RestoreRefused(Exception):
    """A restore refused to serve the snapshot. str() is the error text."""


def restore(coord, rec, golden: Path, n: int, work: Path) -> bytes:
    """The coordinator's restore path up to the pager, then a fake guest reads all memory.

    Returns the guest memory. Raises RestoreRefused when any step refuses.
    """
    extra: list[str] = []
    prepare = getattr(coord, "_prepare_restore", None)
    if prepare is not None:
        try:
            prepare(rec)
        except Exception as exc:  # SnapshotIntegrityError
            raise RestoreRefused(str(exc)) from exc
        extra = coord._pager_integrity_args(rec)
    if coord.cfg.backend == "file":
        return rec.mem_full_path.read_bytes()
    t = thaw(work, golden, rec.mem_delta_path, rec.dirty_bm_path, n, extra=extra)
    if not t.served_all:
        raise RestoreRefused(f"pager exit {t.daemon_rc} after {t.pages_read} pages: {t.daemon_stderr.strip()}")
    return t.data


# ---- Power-loss model -------------------------------------------------------

class CrashFS:
    """Replays a crash_shim trace and keeps two views of the traced folder:
    what a running system sees, and what survives a power loss.

    Durability rules (strict):
      - file content and size survive only up to the last fsync/fdatasync of that file;
      - a create, rename or unlink survives only after an fsync of its directory;
      - a file whose name survived but whose content was never synced is empty.
    """

    def __init__(self, root: Path, durable: bool = True, reflinked: tuple[str, ...] = ()) -> None:
        """Model the files under root.

        durable=True: every file found counts as synced (name and content).
        durable=False: nothing found was ever synced, as after a cold fork:
          each name is an unsynced link and each 4 KiB block an unsynced write.
        reflinked: file names (durable=False only) that a reflink clone made.
          Their blocks are shared with a durable file, so only the metadata is
          unsynced: after a power loss such a file is whole or empty, never
          partly written. This is a model of a clone, not a test on a file
          system that has reflinks.
        """
        self.inodes: dict[int, list] = {}   # id -> [volatile bytearray, durable bytes | None]
        self.vol: dict[str, int] = {}
        self.dur: dict[str, int] = {}
        self.fds: dict[int, object] = {}    # fd -> inode id, or ("dir", path)
        self.dirs = {str(root)}
        self.pending: dict[int, list] = {}      # inode -> unsynced ("w", off, data) / ("t", size) steps
        self.ns_pending: dict[str, list] = {}   # directory -> unsynced name changes, in order
        self.atomic: set[int] = set()           # inodes whose unsynced steps survive all or none
        self._next = 1
        for p in sorted(root.rglob("*")):
            if p.is_dir():
                self.dirs.add(str(p))
            elif p.is_file():
                data = p.read_bytes()
                if durable:
                    ino = self._new(bytearray(data), bytes(data))
                    self.dur[str(p)] = ino
                else:
                    ino = self._new(bytearray(data), None)
                    self.pending[ino] = [("w", off, data[off:off + PAGE]) for off in range(0, len(data), PAGE)]
                    self.ns_pending.setdefault(str(p.parent), []).append(("link", str(p), ino))
                    if p.name in reflinked:
                        self.atomic.add(ino)
                self.vol[str(p)] = ino

    def _new(self, vol: bytearray, dur: bytes | None) -> int:
        ino = self._next
        self._next += 1
        self.inodes[ino] = [vol, dur]
        return ino

    def apply(self, line: str) -> str:
        """Apply one trace line. Returns a short name for the step."""
        kind, _, rest = line.rstrip("\n").partition(" ")
        if kind == "O":
            fd_s, flags_s, path = rest.split(" ", 2)
            fd, flags = int(fd_s), int(flags_s)
            if path in self.dirs:
                self.fds[fd] = ("dir", path)
                return f"open dir {Path(path).name}"
            if path not in self.vol:
                if not flags & os.O_CREAT:
                    raise AssertionError(f"trace opens unknown file without O_CREAT: {path}")
                self.vol[path] = self._new(bytearray(), None)
                self.ns_pending.setdefault(os.path.dirname(path), []).append(("link", path, self.vol[path]))
            ino = self.vol[path]
            if flags & os.O_TRUNC:
                self.inodes[ino][0] = bytearray()
                self.pending.setdefault(ino, []).append(("t", 0))
            self.fds[fd] = ino
            return f"open {Path(path).name}"
        if kind == "W":
            fd_s, off_s, len_s, hexdata = rest.split(" ", 3)
            ino = self.fds[int(fd_s)]
            off, data = int(off_s), bytes.fromhex(hexdata)
            assert len(data) == int(len_s)
            buf = self.inodes[ino][0]
            if len(buf) < off + len(data):
                buf.extend(b"\0" * (off + len(data) - len(buf)))
            buf[off:off + len(data)] = data
            for o in range(0, len(data), PAGE):  # a power loss can keep any 4 KiB block of a write
                self.pending.setdefault(ino, []).append(("w", off + o, data[o:o + PAGE]))
            return f"pwrite {self._name(ino)} off={off} len={len(data)}"
        if kind == "T":
            fd_s, len_s = rest.split(" ")
            ino = self.fds[int(fd_s)]
            buf, size = self.inodes[ino][0], int(len_s)
            if len(buf) > size:
                del buf[size:]
            else:
                buf.extend(b"\0" * (size - len(buf)))
            self.pending.setdefault(ino, []).append(("t", size))
            return f"ftruncate {self._name(ino)} {size}"
        if kind == "S":
            target = self.fds[int(rest)]
            if isinstance(target, tuple):
                d = target[1]
                for p in [p for p in self.dur if os.path.dirname(p) == d and p not in self.vol]:
                    del self.dur[p]
                for p, ino in self.vol.items():
                    if os.path.dirname(p) == d:
                        self.dur[p] = ino
                self.ns_pending[d] = []
                return f"fsync dir {Path(d).name}"
            self.inodes[target][1] = bytes(self.inodes[target][0])
            self.pending[target] = []
            self.atomic.discard(target)
            return f"fsync {self._name(target)}"
        if kind == "R":
            old, new = rest.split("\t")
            self.vol[new] = self.vol.pop(old)
            self.ns_pending.setdefault(os.path.dirname(new), []).append(("rename", old, new, self.vol[new]))
            return f"rename {Path(old).name} -> {Path(new).name}"
        if kind == "U":
            self.vol.pop(rest, None)
            self.ns_pending.setdefault(os.path.dirname(rest), []).append(("unlink", rest))
            return f"unlink {Path(rest).name}"
        if kind == "C":
            self.fds.pop(int(rest), None)
            return "close"
        raise AssertionError(f"unsupported step in trace: {line[:80]!r}")

    def _name(self, ino: int) -> str:
        for p, i in self.vol.items():
            if i == ino:
                return Path(p).name
        return f"inode{ino}"

    def after_power_loss(self) -> dict[str, bytes]:
        return {p: (self.inodes[i][1] or b"") for p, i in self.dur.items()}

    def after_kill(self) -> dict[str, bytes]:
        return {p: bytes(self.inodes[i][0]) for p, i in self.vol.items()}

    def after_power_loss_partial(self, rng, names_mode: str = "rand", data_mode: str = "rand") -> dict[str, bytes]:
        """A power loss that also keeps a part of the unsynced work.

        names_mode: "rand" keeps a random prefix of the unsynced name changes
          of each directory (a journaling file system replays them in order),
          "all" keeps all of them, "none" keeps none.
        data_mode: "rand" keeps each unsynced 4 KiB block write and each
          truncate with p = 0.5, "all" keeps all, "none" keeps none. A
          reflinked file keeps all of its unsynced steps or none.
        """
        names = dict(self.dur)
        for ops in self.ns_pending.values():
            k = len(ops) if names_mode == "all" else 0 if names_mode == "none" else rng.randint(0, len(ops))
            for op in ops[:k]:
                if op[0] == "link":
                    names[op[1]] = op[2]
                elif op[0] == "rename":
                    names.pop(op[1], None)
                    names[op[2]] = op[3]
                else:
                    names.pop(op[1], None)
        out: dict[str, bytes] = {}
        for path, ino in names.items():
            buf = bytearray(self.inodes[ino][1] or b"")
            whole = None
            if ino in self.atomic:
                whole = data_mode == "all" or (data_mode == "rand" and rng.random() < 0.5)
            for op in self.pending.get(ino, []):
                keep = whole if whole is not None else (
                    data_mode == "all" or (data_mode == "rand" and rng.random() < 0.5))
                if not keep:
                    continue
                if op[0] == "t":
                    if len(buf) > op[1]:
                        del buf[op[1]:]
                    else:
                        buf.extend(b"\0" * (op[1] - len(buf)))
                else:
                    off, data = op[1], op[2]
                    if len(buf) < off + len(data):
                        buf.extend(b"\0" * (off + len(data) - len(buf)))
                    buf[off:off + len(data)] = data
            out[path] = bytes(buf)
        return out


def materialize(files: dict[str, bytes], old_root: Path, new_root: Path) -> None:
    """Write a model state to disk under new_root. All-zero 4 KiB pages become holes."""
    for path, data in files.items():
        dst = new_root / Path(path).relative_to(old_root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as f:
            f.truncate(len(data))
        fd = os.open(dst, os.O_WRONLY)
        try:
            zero = b"\0" * PAGE
            for off in range(0, len(data), PAGE):
                chunk = data[off:off + PAGE]
                if chunk != zero[:len(chunk)]:
                    os.pwrite(fd, chunk, off)
        finally:
            os.close(fd)
        os.chmod(dst, 0o600)


def build_shim(dest_dir: Path) -> Path:
    so = dest_dir / "crash_shim.so"
    r = subprocess.run(["cc", "-O1", "-Wall", "-shared", "-fPIC", "-o", str(so), str(TESTS / "crash_shim.c"), "-ldl"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise AssertionError(f"cannot build tests/crash_shim.c: {r.stderr}")
    return so
