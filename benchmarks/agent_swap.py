"""Agent-aware swap: every VM stays alive, and the harness tells the kernel
when a VM goes idle and when it is needed again.

Each VM has its own cgroup v2 folder under the parent cgroup of the run. The
harness calls `AgentSwap` at these moments:

  turn_idle(vm, pid)    only marks the VM as idle and reads what it holds.
                        Memory leaves an idle VM when the pressure rule
                        below selects it.
  turn_ended(vm, pid)   the other rule: marks the VM as idle and writes
                        "<bytes> swappiness=<n>" to the VM's own
                        memory.reclaim at once; the bytes are a share of the
                        VM's memory.current.
  pressure_check()      one run of the pressure rule. watch_pressure() runs
                        it on a thread every 250 ms.
  start_wake(vm, pid)   starts the read-back and returns at once. The
                        read-back finds the VM's swapped pages in
                        /proc/<pid>/pagemap, makes room for them under the
                        parent's limit, and reads them through
                        process_vm_readv in batches on a few threads.
  finish_wake(vm)       waits for the rest of the read-back; returns its record.
  before_wake(vm, pid)  start_wake and finish_wake in one call.
  parked(vm, pid)       writes nothing; reads what the idle VM still holds.

Each call returns one record and never raises for a kernel refusal: the record
says what happened in `status` and `error`. Every size is a whole number of
KiB. This module writes to cgroup control files only, and it keeps state for
each VM, never for each cycle.

Why process_vm_readv and not madvise: in mm/madvise.c of Linux 7.0,
MADV_WILLNEED reads swap back only for a mapping with no file and for shmem.
For any other file mapping it asks for file readahead, so the swapped private
pages of a guest that is mapped from a snapshot file stay in swap. A read
through process_vm_readv takes a normal page fault in the VM's address space,
which brings the page back whatever the mapping is.

The pressure rule: when the parent's memory.current, plus what the read-backs
in flight will bring back, is above `room_frac` (90%) of the parent's
memory.max, the class selects idle VMs and asks each one's own memory.reclaim
for `reclaim_frac` (80%) of its memory.current, until what left is as much as
the excess. The order is `room_order`: "largest" (the VM with the most memory
first) or "lru" (the VM whose turn ended longest ago first). A VM is selected
at most once after each turn end. A read-back runs the same rule before it
reads, with its own pages counted in: they are charged to the VM's cgroup and
so to the parent.
"""

from __future__ import annotations

import ctypes
import errno
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

PAGE = os.sysconf("SC_PAGE_SIZE")
# A pagemap entry is 64 bits. Bit 62 says "not present and not empty", bit 63
# "present" and bit 58 "guard region"; all three are in the entry's top byte,
# and none needs CAP_SYS_ADMIN to read.
PM_SWAP = 0x40
PM_PRESENT = 0x80
_PM_GUARD = 0x04
# Bits 0 to 4 are the swap type. A page in migration, a poisoned page and a
# marker use the types from MAX_SWAPFILES up, and MAX_SWAPFILES is 24 or more
# (include/linux/swap.h of Linux 7.0). The kernel shows the type only to a
# caller with CAP_SYS_ADMIN; other callers read 0 and count such a page as swap.
# shortcut: a host with more than 24 swap areas is miscounted; read /proc/swaps then.
_FIRST_OTHER_TYPE = 24
_TOP, _LOW = (7, 0) if sys.byteorder == "little" else (0, 7)
_SWAP_TOP = bytes(1 if b & (PM_SWAP | PM_PRESENT | _PM_GUARD) == PM_SWAP else 0 for b in range(256))
_SWAP_LOW = bytes(1 if b & 0x1F < _FIRST_OTHER_TYPE else 0 for b in range(256))
_SCAN_PAGES = 1 << 16  # pagemap entries per read
_BATCH = 1 << 20       # bytes per process_vm_readv call

_VM_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
ROOM_ORDERS = ("largest", "lru", "off")

TOTALS = (
    "turn_idle", "reclaim_writes", "reclaim_refused", "reclaim_short", "reclaim_interrupted", "reclaim_skipped",
    "asked_kib", "reclaimed_kib", "swap_out_kib",
    "readbacks", "swap_seen_kib", "readback_kib", "unread_kib", "swap_after_kib", "void",
    "pressure_checks", "pressure_events", "pressure_errors",
    "room_need_kib", "room_taken_kib", "room_short_kib", "room_victims",
    "parked", "vm_gone", "removed", "remove_refused",
)


class _IoVec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


_libc = ctypes.CDLL(None, use_errno=True)
_libc.write.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
_libc.write.restype = ctypes.c_ssize_t


def _vm_read(pid: int, addr: int, length: int, base: int) -> int:
    """One process_vm_readv call into the memory at `base`. Returns the bytes
    read; raises OSError. `base` is an address, not a ctypes object: a cast
    object would keep its buffer alive until a full garbage collection."""
    call = getattr(_libc, "process_vm_readv", None)
    if call is None:
        raise OSError(errno.ENOSYS, "process_vm_readv is not in the C library")
    call.restype = ctypes.c_ssize_t
    local = _IoVec(base, length)
    remote = _IoVec(addr, length)
    got = call(ctypes.c_int(pid), ctypes.byref(local), ctypes.c_ulong(1),
               ctypes.byref(remote), ctypes.c_ulong(1), ctypes.c_ulong(0))
    if got < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return int(got)


def _vmas(maps_text: str) -> Iterator[tuple[int, int]]:
    """Address ranges of the readable mappings in a /proc/<pid>/maps text."""
    for line in maps_text.splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[1].startswith("r") or parts[-1] == "[vsyscall]":
            continue
        lo, _, hi = parts[0].partition("-")
        yield int(lo, 16), int(hi, 16)


def _marks(raw: bytes, got: int, mask: int) -> bytes:
    """One byte for each of `got` pagemap entries: 1 where the entry counts."""
    tops = raw[_TOP:got * 8:8]
    if mask != PM_SWAP:
        return tops.translate(bytes(1 if b & mask else 0 for b in range(256)))
    marks = tops.translate(_SWAP_TOP)
    if b"\x01" not in marks:
        return marks
    lows = raw[_LOW:got * 8:8].translate(_SWAP_LOW)
    both = int.from_bytes(marks, "little") & int.from_bytes(lows, "little")
    return both.to_bytes(got, "little")


def flag_ranges(pid: int, proc_root: str | Path = "/proc", mask: int = PM_SWAP) -> list[tuple[int, int]]:
    """Address ranges of the process whose pagemap entries have `mask` set.

    With PM_SWAP an entry counts only when it is a page in swap: not present,
    no guard-region marker, and a swap type below the special types.
    Raises OSError when maps or pagemap cannot be read. A short read (the
    process is exiting) ends that mapping without an error.
    """
    base = Path(proc_root) / str(pid)
    maps = (base / "maps").read_text(encoding="utf-8")
    out: list[tuple[int, int]] = []
    fd = os.open(base / "pagemap", os.O_RDONLY)
    try:
        for lo, hi in _vmas(maps):
            vpn, end = lo // PAGE, hi // PAGE
            while vpn < end:
                n = min(_SCAN_PAGES, end - vpn)
                raw = os.pread(fd, n * 8, vpn * 8)
                got = len(raw) // 8
                marks = _marks(raw, got, mask)
                pos = marks.find(1)
                while pos >= 0:
                    stop = marks.find(0, pos)
                    if stop < 0:
                        stop = got
                    a, b = (vpn + pos) * PAGE, (vpn + stop) * PAGE
                    if out and out[-1][1] == a:
                        out[-1] = (out[-1][0], b)
                    else:
                        out.append((a, b))
                    pos = marks.find(1, stop)
                if got < n:
                    break
                vpn += n
    finally:
        os.close(fd)
    return out


def _read_span(pid: int, lo: int, hi: int, base: int, size: int) -> tuple[int, int]:
    """Read [lo, hi) in calls of at most `size` bytes. Returns (bytes read,
    errno). A page that cannot be read (EFAULT: unmapped since the scan) is
    skipped and the read goes on. Any other error ends the span."""
    done = 0
    err = 0
    addr = lo
    while addr < hi:
        want = min(size, hi - addr)
        try:
            got = _vm_read(pid, addr, want, base)
        except OSError as exc:
            if exc.errno != errno.EFAULT:
                return done, exc.errno or errno.EIO
            got = 0
        done += got
        addr += got
        if got < want:
            # The page at `addr` cannot be read: step over it.
            err = errno.EFAULT
            addr = (addr // PAGE + 1) * PAGE
    return done, err


def read_ranges(pid: int, ranges: list[tuple[int, int]], threads: int = 1,
                batch: int = _BATCH) -> tuple[int, int, int]:
    """Read every range of the process through process_vm_readv, in batches
    of `batch` bytes on up to `threads` threads.

    Returns (bytes read, bytes not read, errno). After EFAULT the read goes
    on, and errno is EFAULT. Any other error (ESRCH, EPERM, ENOSYS) is the
    same for every later batch, so the read stops and the rest counts as not
    read.
    """
    total = sum(hi - lo for lo, hi in ranges)
    jobs = [(a, min(a + batch, hi)) for lo, hi in ranges for a in range(lo, hi, batch)]
    lock = threading.Lock()
    state = {"next": 0, "done": 0, "err": 0, "stop": 0}

    def work() -> None:
        buf = ctypes.create_string_buffer(batch)
        base = ctypes.addressof(buf)
        while True:
            with lock:
                if state["stop"] or state["next"] >= len(jobs):
                    return
                lo, hi = jobs[state["next"]]
                state["next"] += 1
            done, err = _read_span(pid, lo, hi, base, batch)
            with lock:
                state["done"] += done
                if err and err != errno.EFAULT:
                    state["err"], state["stop"] = err, 1
                elif err and not state["stop"]:
                    state["err"] = err

    helpers = [threading.Thread(target=work, name="aswap-read", daemon=True)
               for _ in range(min(threads, len(jobs)) - 1)]
    for t in helpers:
        t.start()
    work()
    for t in helpers:
        t.join()
    return state["done"], total - state["done"], state["err"]


def busy_children(parent_cgroup: str | Path) -> list[str]:
    """Child folders of a cgroup, at any depth, whose cgroup.procs lists a
    process. An empty list means that no child holds a process."""
    top = Path(parent_cgroup)
    out: list[str] = []
    for root, dirs, _ in os.walk(top):
        dirs.sort()
        here = Path(root)
        if here != top and (_read(here / "cgroup.procs") or "").split():
            out.append(str(here.relative_to(top)))
    return out


def _errname(code: int | None) -> str:
    return errno.errorcode.get(code or 0, str(code))


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    try:
        return int((_read(path) or "").strip())
    except ValueError:
        return None


def _kib(value: int | None) -> int | None:
    return None if value is None else value // 1024


def _ms(since: float) -> float:
    return round((time.monotonic() - since) * 1000.0, 3)


def _write(path: Path, text: str) -> None:
    """Write a control file that exists, with one write call. Never creates a
    file. A write that a signal interrupts raises EINTR and is not repeated:
    the kernel would start the whole request a second time."""
    data = text.encode("ascii")
    fd = os.open(path, os.O_WRONLY | os.O_TRUNC)
    try:
        got = _libc.write(fd, data, len(data))
        if got < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        if got != len(data):
            raise OSError(errno.EIO, "short write")
    finally:
        os.close(fd)


_STAT_KEYS = ("anon", "file", "kernel", "pagetables")


class _Wake:
    """One read-back in flight."""

    def __init__(self, rec: dict[str, Any]) -> None:
        self.rec = rec
        self.t0 = time.monotonic()
        self.read_done = threading.Event()
        self.thread: threading.Thread | None = None


class AgentSwap:
    """Reclaim at turn end, read-back before a wake, one cgroup for each VM."""

    def __init__(self, parent_cgroup: str | Path, proc_root: str | Path = "/proc",
                 reclaim_frac: float = 0.8, swappiness: int = 100, threads: int = 4,
                 room_order: str = "largest", room_frac: float = 0.9) -> None:
        if not 0.0 < reclaim_frac <= 1.0:
            raise ValueError(f"reclaim_frac must be in (0, 1], got {reclaim_frac!r}")
        if not 0 <= swappiness <= 200:
            raise ValueError(f"swappiness must be 0 to 200, got {swappiness!r}")
        if not 1 <= threads <= 64:
            raise ValueError(f"threads must be 1 to 64, got {threads!r}")
        if room_order not in ROOM_ORDERS:
            raise ValueError(f"room_order must be one of {ROOM_ORDERS}, got {room_order!r}")
        if not 0.0 < room_frac <= 1.0:
            raise ValueError(f"room_frac must be in (0, 1], got {room_frac!r}")
        self.parent = Path(parent_cgroup)
        self.proc = Path(proc_root)
        self.reclaim_frac = reclaim_frac
        self.swappiness = swappiness
        self.threads = threads
        self.room_order = room_order
        self.room_frac = room_frac
        # 1 only when the harness puts the wake behind the coordinator's own
        # admission gate. This mode's own rule is the room rule above.
        self.admission = 0
        self._lock = threading.Lock()
        self._room_lock = threading.Lock()
        self._cycle: dict[str, int] = {}
        # VMs whose turn has ended: name -> (pid, order of the turn end, bytes
        # that went to swap since then or None when not known, True when the
        # pressure rule has selected the VM since then).
        self._idle: dict[str, tuple[int, int, int | None, bool]] = {}
        # VMs that a pass of the pressure rule is writing to at this moment. A
        # read-back of such a VM waits (on _cond) until the write has ended.
        self._writing: set[str] = set()
        self._cond = threading.Condition(self._lock)
        self._watch: threading.Thread | None = None
        self._watch_stop = threading.Event()
        self._wakes: dict[str, _Wake] = {}
        self._seq = 0
        self._inflight = 0  # bytes that the read-backs in flight will bring back
        self._tot = dict.fromkeys(TOTALS, 0)
        self._ms = {"readback_ms": 0.0, "wait_ms": 0.0, "rule_wait_ms": 0.0}

    # --- the per-VM cgroup ---

    def cgroup_dir(self, vm: str) -> Path:
        if not _VM_NAME.fullmatch(vm):
            raise ValueError(f"VM name {vm!r} is not a plain name")
        return self.parent / f"vm_{vm}"

    def make_cgroup(self, vm: str) -> Path:
        """At launch: the VM's own cgroup folder, with the memory controller on.

        Raises OSError when the parent is not a cgroup v2 folder or refuses
        the controller (EBUSY when a process sits in the parent itself).
        """
        ctl = self.parent / "cgroup.subtree_control"
        if "memory" not in ctl.read_text(encoding="utf-8"):
            _write(ctl, "+memory\n")
        path = self.cgroup_dir(vm)
        path.mkdir(exist_ok=True)
        return path

    def remove_cgroup(self, vm: str) -> dict[str, Any]:
        """At teardown, after the VM's process has ended: remove the VM's
        cgroup folder and forget the VM."""
        cg = self.cgroup_dir(vm)
        rec: dict[str, Any] = {"event": "removed", "vm": vm, "cgroup": cg.name, "status": "ok", "error": ""}
        add = {"removed": 1}
        try:
            os.rmdir(cg)
        except FileNotFoundError:
            rec["status"] = "missing"
        except OSError as exc:
            add = {"remove_refused": 1}
            rec.update(status="refused", error=(
                f"rmdir {cg.name}: {_errname(exc.errno)}; the kernel removes a cgroup only when it "
                "holds no process and no child"))
        if rec["status"] != "refused":
            with self._lock:
                self._cycle.pop(vm, None)
                self._idle.pop(vm, None)
                self._wakes.pop(vm, None)
        self._count(add)
        return rec

    def memory_sum(self) -> dict[str, Any]:
        """The parent's memory.current beside the sum over the VM folders."""
        sizes = [_read_int(p / "memory.current") for p in sorted(self.parent.glob("vm_*")) if p.is_dir()]
        known = [s for s in sizes if s is not None]
        return {"parent_kib": _kib(_read_int(self.parent / "memory.current")),
                "children_kib": sum(known) // 1024, "children": len(sizes),
                "children_unread": len(sizes) - len(known)}

    # --- the moments ---

    def _turn(self, vm: str, pid: int, event: str) -> tuple[dict[str, Any], Path, int | None, int]:
        """The start of a turn end: the cycle, the checks and the record.
        Status "ok" here: the process is alive, is in the VM's cgroup, and the
        cgroup's size can be read."""
        cg = self.cgroup_dir(vm)
        with self._lock:
            cycle = self._cycle[vm] = self._cycle.get(vm, 0) + 1
            self._seq += 1
            seq = self._seq
        cur = _read_int(cg / "memory.current")
        rec: dict[str, Any] = {
            "event": event, "vm": vm, "cycle": cycle, "cgroup": cg.name, "resident_kib": _kib(cur),
            "swap_kib": _kib(_read_int(cg / "memory.swap.current")), "status": "ok", "error": "",
        }
        procs = (_read(cg / "cgroup.procs") or "").split()
        if self._gone(pid):
            rec.update(status="vm_gone", error=f"process {pid} is gone: no reclaim written")
            self._count({"vm_gone": 1})
        elif str(pid) not in procs:
            rec.update(status="pid_not_in_cgroup",
                       error=f"process {pid} is not in {cg.name}/cgroup.procs: no reclaim written")
            self._count({"reclaim_skipped": 1})
        elif cur is None:
            rec.update(status="no_memory_current", error=f"{cg.name}/memory.current cannot be read")
            self._count({"reclaim_skipped": 1})
        return rec, cg, cur, seq

    def turn_idle(self, vm: str, pid: int) -> dict[str, Any]:
        """The VM's turn ended: only mark it as idle and record what it holds.
        Nothing is written. The pressure rule may select the VM from now on."""
        t0 = time.monotonic()
        rec, _, _, seq = self._turn(vm, pid, "turn_idle")
        if rec["status"] == "ok":
            with self._lock:
                self._idle[vm] = (pid, seq, 0, False)
            self._count({"turn_idle": 1})
        rec["ms"] = _ms(t0)
        return rec

    def turn_ended(self, vm: str, pid: int) -> dict[str, Any]:
        """The VM's turn ended: mark it as idle and ask the kernel at once to
        reclaim a share of its memory."""
        t0 = time.monotonic()
        rec, cg, cur, seq = self._turn(vm, pid, "turn_ended")
        rec.update(swappiness=self.swappiness, asked_kib=0, reclaimed_kib=0, swap_out_kib=None)
        rise: int | None = None
        if rec["status"] == "ok" and cur is not None:
            want = int(cur * self.reclaim_frac) // 1024 * 1024
            if want <= 0:
                rec["status"] = "nothing_resident"
                self._count({"reclaim_skipped": 1})
            else:
                status, error, freed, rise = self._reclaim(cg, cur, want)
                rec.update(status=status, error=error, asked_kib=want // 1024, reclaimed_kib=freed // 1024,
                           swap_out_kib=_kib(rise))
        if rec["status"] not in ("vm_gone", "pid_not_in_cgroup"):
            with self._lock:
                self._idle[vm] = (pid, seq, rise, False)
        rec["ms"] = _ms(t0)
        return rec

    def pressure_check(self) -> dict[str, Any]:
        """One run of the pressure rule. The record says what the parent held,
        what had to leave, and what the rule took and from which VMs."""
        rec = self._relieve(0)
        self._count({"pressure_checks": 1, "pressure_events": 1 if rec["need_kib"] else 0})
        return rec

    def watch_pressure(self, interval_s: float = 0.25) -> None:
        """Run the pressure rule on a thread every `interval_s` seconds, until
        stop_watch(). Its work is in the totals of columns()."""
        if self._watch is not None and self._watch.is_alive():
            return
        self._watch_stop.clear()

        def loop() -> None:
            while not self._watch_stop.wait(interval_s):
                try:
                    self.pressure_check()
                except Exception:  # the watch must not end on one bad read
                    self._count({"pressure_errors": 1})

        self._watch = threading.Thread(target=loop, name="aswap-pressure", daemon=True)
        self._watch.start()

    def stop_watch(self) -> None:
        self._watch_stop.set()
        if self._watch is not None:
            self._watch.join()
            self._watch = None

    def start_wake(self, vm: str, pid: int) -> None:
        """The VM will be used soon: start its read-back and return at once.
        A second start for a VM whose read-back is in flight does nothing."""
        cg = self.cgroup_dir(vm)
        with self._lock:
            if vm in self._wakes:
                return
            idle = self._idle.pop(vm, None)
            wake = self._wakes[vm] = _Wake(self._wake_record(vm, cg))
        wake.thread = threading.Thread(target=self._wake_run, args=(wake, vm, pid, cg, idle),
                                       name="aswap-wake", daemon=True)
        wake.thread.start()

    def finish_wake(self, vm: str, since: float | None = None) -> dict[str, Any]:
        """The VM is needed now: wait for the rest of its read-back.

        `ms` is the whole read-back, from its start to its last read. `wait_ms`
        is the part that the caller waited for: the time of this call, or the
        time from `since` (a time.monotonic() value) when the caller's wait
        began before this call. `rule_wait_ms` is the part of `ms` in which
        the read-back waited for reclaim writes that it did not start: a write
        in flight on this VM, and a pass of the rule that another caller ran. `void` is 1 when the record cannot show that
        the read-back did its work.
        """
        t0 = time.monotonic() if since is None else since
        with self._lock:
            wake = self._wakes.pop(vm, None)
        if wake is None:
            rec = self._wake_record(vm, self.cgroup_dir(vm))
            rec.update(status="not_started", void=1, error=f"no read-back of {vm} is in flight: nothing read back")
            self._count({"readbacks": 1, "void": 1})
            return rec
        wake.read_done.wait()
        rec = wake.rec
        rec["wait_ms"] = _ms(t0)
        if wake.thread is not None:
            wake.thread.join()
        with self._lock:
            self._ms["readback_ms"] += rec["ms"]
            self._ms["wait_ms"] += rec["wait_ms"]
            self._ms["rule_wait_ms"] += rec["rule_wait_ms"]
        return rec

    def before_wake(self, vm: str, pid: int) -> dict[str, Any]:
        """The VM is about to be used: read its swapped pages back, and wait.
        The caller waits for the whole call, so `wait_ms` counts the start too."""
        t0 = time.monotonic()
        self.start_wake(vm, pid)
        return self.finish_wake(vm, since=t0)

    def parked(self, vm: str, pid: int) -> dict[str, Any]:
        """The VM is parked (idle and alive): what it still holds. No kernel write."""
        cg = self.cgroup_dir(vm)
        rec: dict[str, Any] = {
            "event": "parked", "vm": vm, "cycle": self._cycle.get(vm, 0), "cgroup": cg.name,
            "resident_kib": _kib(_read_int(cg / "memory.current")),
            "swap_kib": _kib(_read_int(cg / "memory.swap.current")),
            "status": "ok", "error": "",
        }
        stat = dict(line.split()[:2] for line in (_read(cg / "memory.stat") or "").splitlines() if " " in line)
        for key in _STAT_KEYS:
            rec[f"{key}_kib"] = int(stat[key]) // 1024 if stat.get(key, "").isdigit() else None
        add = {"parked": 1}
        if self._gone(pid):
            rec.update(status="vm_gone", error=f"process {pid} is gone")
            add = {"vm_gone": 1}
        elif rec["resident_kib"] is None:
            rec.update(status="no_memory_current", error=f"{cg.name}/memory.current cannot be read")
        self._count(add)
        return rec

    # --- totals for the run's row ---

    def columns(self) -> dict[str, Any]:
        with self._lock:
            out: dict[str, Any] = {f"aswap_{name}": value for name, value in self._tot.items()}
            out.update({f"aswap_{name}": round(value, 3) for name, value in self._ms.items()})
        out.update(aswap_admission=self.admission, aswap_swappiness=self.swappiness,
                   aswap_reclaim_pct=round(self.reclaim_frac * 100), aswap_threads=self.threads,
                   aswap_room_order=self.room_order, aswap_room_pct=round(self.room_frac * 100))
        return out

    # --- inside ---

    def _count(self, add: dict[str, int]) -> None:
        with self._lock:
            for name, value in add.items():
                self._tot[name] += value

    def _gone(self, pid: int) -> bool:
        """True when the process has ended: no folder in /proc, or a process
        that was killed and not yet reaped (state Z or X)."""
        base = self.proc / str(pid)
        if not base.exists():
            return True
        stat = _read(base / "stat")
        if stat is None:
            return False
        return stat.rpartition(")")[2].split()[:1] in (["Z"], ["X"])

    def _yama(self) -> str:
        value = (_read(self.proc / "sys" / "kernel" / "yama" / "ptrace_scope") or "").strip()
        return (f"kernel.yama.ptrace_scope is {value or 'not set'}: with 1 the caller must be an ancestor "
                "of the VM process or hold CAP_SYS_PTRACE, with 3 every caller is refused")

    def _write_reclaim(self, path: Path, text: str) -> None:
        _write(path, text)

    def _reclaim(self, cg: Path, cur: int, want: int) -> tuple[str, str, int, int | None]:
        """One write to the cgroup's memory.reclaim. Returns the status, the
        error line, the bytes that left memory.current, and the bytes that
        memory.swap.current rose by (None when it cannot be read)."""
        swap0 = _read_int(cg / "memory.swap.current")
        status, error = "ok", ""
        try:
            self._write_reclaim(cg / "memory.reclaim", f"{want} swappiness={self.swappiness}\n")
        except OSError as exc:
            if exc.errno == errno.EAGAIN:
                status, error = "short", "memory.reclaim: EAGAIN, the kernel reclaimed less than asked"
            elif exc.errno == errno.EINTR:
                status, error = "interrupted", "memory.reclaim: EINTR, a signal interrupted the write; it is not sent again"
            else:
                status, error = "refused", (
                    f"memory.reclaim: {_errname(exc.errno)}; the caller needs write access to the "
                    "cgroup file (root or the cgroup's owner) and a kernel with the swappiness key")
        after = _read_int(cg / "memory.current")
        swap1 = _read_int(cg / "memory.swap.current")
        freed = max(0, cur - (cur if after is None else after))
        rise = max(0, swap1 - swap0) if swap0 is not None and swap1 is not None else None
        self._count({{"ok": "reclaim_writes", "short": "reclaim_short", "interrupted": "reclaim_interrupted",
                      "refused": "reclaim_refused"}[status]: 1,
                     "asked_kib": want // 1024, "reclaimed_kib": freed // 1024, "swap_out_kib": (rise or 0) // 1024})
        return status, error, freed, rise

    def _wake_record(self, vm: str, cg: Path) -> dict[str, Any]:
        return {
            "event": "before_wake", "vm": vm, "cycle": self._cycle.get(vm, 0), "cgroup": cg.name,
            "ranges": 0, "cgroup_swap_kib": None, "swap_before_kib": None,
            "room_need_kib": 0, "room_asked_kib": 0, "room_taken_kib": 0, "room_short_kib": 0, "room_victims": 0,
            "readback_kib": 0, "unread_kib": 0, "swap_after_kib": None, "void": 0, "status": "ok", "error": "",
            "threads": self.threads, "ms": 0.0, "wait_ms": 0.0, "rule_wait_ms": 0.0, "room_ms": 0.0,
            "verify_ms": 0.0,
        }

    def _wake_run(self, wake: _Wake, vm: str, pid: int, cg: Path,
                  idle: tuple[int, int, int | None, bool] | None) -> None:
        rec = wake.rec
        add = {"readbacks": 1}
        ranges: list[tuple[int, int]] | None = None
        before = held = 0
        try:
            # The VM left the idle VMs when this read-back started, so no pass of
            # the rule selects it from now on. A write that was in flight then
            # must end before the scan, or the scan misses the pages it moves.
            rec["rule_wait_ms"] = self._wait_for_write(vm)
            ranges = self._wake_scan(rec, add, pid, cg, idle)
            if ranges:
                before = sum(hi - lo for lo, hi in ranges)
                held = self._make_room(rec, before)
                self._wake_read(rec, add, pid, ranges, before)
        except Exception as exc:  # a fault in this module must not look like a read-back
            rec.update(status="error", void=1, error=f"{type(exc).__name__}: {exc}")
        rec["ms"] = _ms(wake.t0)
        wake.read_done.set()
        if held:
            with self._lock:
                self._inflight -= held
        if ranges and rec["status"] not in ("vm_gone", "error"):
            t1 = time.monotonic()
            try:
                after = sum(hi - lo for lo, hi in flag_ranges(pid, self.proc))
            except OSError:
                after = None
            rec["verify_ms"] = _ms(t1)
            if after is not None:
                rec["swap_after_kib"] = after // 1024
                add["swap_after_kib"] = after // 1024
                if rec["void"] == 0 and after >= before:
                    rec.update(status="still_in_swap", void=1, error=(
                        f"{after // 1024} KiB are in swap after the read-back of {before // 1024} KiB: "
                        "the read did not bring the pages back"))
        add["void"] = rec["void"]
        self._count(add)

    def _wake_scan(self, rec: dict[str, Any], add: dict[str, int], pid: int, cg: Path,
                   idle: tuple[int, int, int | None, bool] | None) -> list[tuple[int, int]] | None:
        """Check the process and find its swapped ranges. None: no read-back."""
        procs = (_read(cg / "cgroup.procs") or "").split()
        cg_swap = _read_int(cg / "memory.swap.current")
        rec["cgroup_swap_kib"] = _kib(cg_swap)
        if self._gone(pid):
            rec.update(status="vm_gone", error=f"process {pid} is gone: nothing read back")
            add["vm_gone"] = 1
            return None
        if str(pid) not in procs:
            rec.update(status="pid_not_in_cgroup", void=1, error=(
                f"process {pid} is not in {cg.name}/cgroup.procs: nothing read back"))
            return None
        try:
            ranges = flag_ranges(pid, self.proc)
        except OSError as exc:
            if exc.errno == errno.ESRCH or self._gone(pid):
                rec.update(status="vm_gone", error=f"process {pid} is gone: nothing read back")
                add["vm_gone"] = 1
            else:
                rec.update(status="pagemap_unreadable", void=1, error=(
                    f"pagemap of process {pid}: {_errname(exc.errno)}; the caller needs the VM's "
                    "user and a dumpable VM process, or root"))
            return None
        before = sum(hi - lo for lo, hi in ranges)
        rec.update(ranges=len(ranges), swap_before_kib=before // 1024)
        add["swap_seen_kib"] = before // 1024
        if not ranges and cg_swap:
            # The kernel can keep a swap slot for a page that was read back, so swap
            # in the cgroup with none in the page table is void only when a reclaim
            # since the turn end moved memory to swap, or when no turn end is known.
            known_zero = idle is not None and idle[2] == 0
            rec.update(status="swap_not_found", void=0 if known_zero else 1, swap_after_kib=0, error=(
                f"{cg.name} holds {cg_swap // 1024} KiB of swap and the page table of process {pid} shows "
                "none: guest memory on shmem, or the wrong process"))
        elif not ranges:
            rec.update(status="nothing_in_swap", swap_after_kib=0)
        return ranges

    def _wake_read(self, rec: dict[str, Any], add: dict[str, int], pid: int,
                   ranges: list[tuple[int, int]], before: int) -> None:
        done, unread, err = read_ranges(pid, ranges, self.threads)
        rec.update(readback_kib=done // 1024, unread_kib=unread // 1024)
        add.update(readback_kib=done // 1024, unread_kib=unread // 1024)
        if err == errno.ESRCH or (done == 0 and self._gone(pid)):
            rec.update(status="vm_gone", error=f"process {pid} went away during the read-back")
            add["vm_gone"] = 1
        elif done == 0:
            rec.update(status="void_zero_readback", void=1, error=(
                f"process_vm_readv: {_errname(err)}, read 0 of {before // 1024} KiB in swap; {self._yama()}"))
        elif unread:
            rec.update(status="partial", error=f"process_vm_readv: {_errname(err)} on {unread // 1024} KiB")

    def _wait_for_write(self, vm: str) -> float:
        """Wait until no reclaim write of the rule is in flight on this VM.
        Returns the wait in ms."""
        t0 = time.monotonic()
        with self._cond:
            while vm in self._writing:
                self._cond.wait()
        return _ms(t0)

    def _victims(self) -> list[tuple[str, int]]:
        """Idle VMs that the rule has not selected since their turn end, in the
        order of selection. A VM leaves the idle VMs when its read-back starts."""
        with self._lock:
            idle = [(name, pid, seq) for name, (pid, seq, _, selected) in self._idle.items() if not selected]
        if self.room_order == "lru":
            idle.sort(key=lambda item: item[2])
        else:
            sizes = {name: _read_int(self.cgroup_dir(name) / "memory.current") or 0 for name, _, _ in idle}
            idle.sort(key=lambda item: (-sizes[item[0]], item[2]))
        return [(name, pid) for name, pid, _ in idle]

    def _relieve(self, extra: int) -> dict[str, Any]:
        """The pressure rule, once. `extra` is what a read-back is about to
        bring back; it then counts as in flight."""
        t0 = time.monotonic()
        took: list[dict[str, Any]] = []
        with self._room_lock:
            lock_wait = _ms(t0)  # the wait for a pass that another caller runs
            limit = _read_int(self.parent / "memory.max")  # "max" reads as None: no limit
            cur = _read_int(self.parent / "memory.current")
            with self._lock:
                inflight = self._inflight
            need = 0
            if limit is not None and cur is not None and self.room_order != "off":
                need = max(0, cur + inflight + extra - int(limit * self.room_frac))
            asked = taken = 0
            for name, vpid in self._victims() if need else ():
                if taken >= need:
                    break
                vcg = self.cgroup_dir(name)
                vcur = _read_int(vcg / "memory.current")
                want = int((vcur or 0) * self.reclaim_frac) // 1024 * 1024
                if self._gone(vpid):
                    continue
                with self._lock:
                    entry = self._idle.get(name)
                    if entry is None or entry[3]:
                        continue  # its read-back started after this pass made its list
                    if want <= 0:
                        self._idle[name] = (*entry[:3], True)  # not looked at again before its next turn end
                    else:
                        self._writing.add(name)
                if want <= 0:
                    if vcur is None:  # a live idle VM that the rule cannot ask
                        self._count({"reclaim_skipped": 1})
                    continue
                rise: int | None = None
                try:
                    status, _, freed, rise = self._reclaim(vcg, vcur or 0, want)
                finally:
                    with self._cond:
                        self._writing.discard(name)
                        if name in self._idle:
                            self._idle[name] = (*self._idle[name][:2], rise, True)
                        self._cond.notify_all()
                asked += want
                taken += freed
                took.append({"vm": name, "asked_kib": want // 1024, "taken_kib": freed // 1024,
                             "swap_out_kib": _kib(rise), "status": status})
            with self._lock:
                self._inflight += extra
        short = max(0, need - taken)
        self._count({"room_need_kib": need // 1024, "room_taken_kib": taken // 1024,
                     "room_short_kib": short // 1024, "room_victims": len(took)})
        return {"event": "pressure", "limit_kib": _kib(limit), "in_use_kib": _kib(cur),
                "in_flight_kib": (inflight + extra) // 1024, "need_kib": need // 1024,
                "asked_kib": asked // 1024, "taken_kib": taken // 1024, "short_kib": short // 1024,
                "victims": len(took), "from": took, "lock_wait_ms": lock_wait, "ms": _ms(t0)}

    def _make_room(self, rec: dict[str, Any], need: int) -> int:
        """The pressure rule before a read-back that will bring `need` bytes
        back. Returns the bytes now counted as in flight."""
        room = self._relieve(need)
        rec.update(room_need_kib=room["need_kib"], room_asked_kib=room["asked_kib"],
                   room_taken_kib=room["taken_kib"], room_short_kib=room["short_kib"],
                   room_victims=room["victims"], room_ms=room["ms"],
                   rule_wait_ms=round(rec["rule_wait_ms"] + room["lock_wait_ms"], 3))
        return need
