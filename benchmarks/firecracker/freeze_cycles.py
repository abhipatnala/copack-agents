"""Freeze and wake cycles of one agent (experiment E-MEM-10).

What repeated cycles do to the delta file and to the woken VM. After the
density ramp and its last check, the harness forks a pair of fresh VMs from
the golden snapshot: one that is frozen and woken N times, and a clone that
is never frozen. Both do the same work: the first turn, then in each cycle
one check of every dirty page and one write of new pages. One row for each
cycle goes to the side file density-cycles.jsonl. It holds the size of the
delta file, the pages in it, how many of them equal their golden page, what
the freeze wrote, and the resident size of the woken VM beside the clone's.

Run it through this file. It takes the two options of the cycles and gives
every other argument to the density harness:

    python3 -m benchmarks.freeze_cycles --cycles 10 --cycle-agents 32 \\
        --modes V2_uffd_noswap --max-vms 32 ...

The density harness calls `after_ramp` at one place. Without a count from
this file that call returns at once, so a plain density run is unchanged.

The pairs run one after the other, so the cycles add at most two live VMs to
the VMs of the ramp. A cycled VM is held busy from its fork to its end, so
the coordinator's reaper never parks it: every freeze in a row is this
file's, and each wake reads the delta that the row describes.
"""

from __future__ import annotations

import argparse
import contextlib
import mmap
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from benchmarks.firecracker import mem_harness as mh
from benchmarks.firecracker import mem_modes
from copack_agents.fc_coordinator import AgentPhase, VMState, drop_file_page_cache

PAGE = mem_modes.PAGE
SCHEMA = "copack-density-cycles/1"
ROWS_FILE = "density-cycles.jsonl"
MAX_CYCLES = 1000
MAX_AGENTS = 256
RUN_PAGES = 256  # pages in one read of a run of delta pages (1 MiB)
# The mock VM: 45 MiB with no page of its heap in memory (the base mock's figure),
# and 4 KiB more for each heap page that it wrote or read since its last wake.
MOCK_BASE_KB = 45 * 1024


# --- The plan: how many cycles, for how many agents --------------------------------------


@dataclass(frozen=True)
class Plan:
    cycles: int = 0  # 0: no cycles, the density harness runs as it always did
    agents: int = 1  # pairs of one cycled VM and its clone, one pair after the other


_plan = Plan()


def plan() -> Plan:
    return _plan


@contextlib.contextmanager
def planned(new: Plan) -> Iterator[None]:
    """The plan for the density runs inside the block, and none after it."""
    global _plan
    old, _plan = _plan, new
    try:
        yield
    finally:
        _plan = old


def check_plan(cycles: int, agents: int) -> Plan:
    if not 1 <= cycles <= MAX_CYCLES:
        raise ValueError(f"--cycles must be 1 to {MAX_CYCLES}, got {cycles}")
    if not 1 <= agents <= MAX_AGENTS:
        raise ValueError(f"--cycle-agents must be 1 to {MAX_AGENTS}, got {agents}")
    return Plan(cycles, agents)


def check_mode(mode: str) -> str:
    """Cycles need a scheduled mode that keeps a layered delta file and its
    bitmap: CoPack with the pager (with or without the page fingerprint) and
    the keep-alive delta. Any other mode is refused before a VM starts."""
    base = mh.base_mode(mode)
    style = mem_modes.snapshot_style(base)
    layered = base.startswith("V2_") and (
        style == "keepalive" or (style == "copack" and mem_modes.mode_backend(base) == "uffd")
    )
    if not layered:
        raise ValueError(
            f"--cycles: mode {mode!r} keeps no layered delta file; use V2_uffd_noswap, "
            f"V2_smart_uffd_noswap or V2_keepalive_noswap (or a registered mode on one of them)"
        )
    return base


# --- What the delta file holds -----------------------------------------------------------


def bitmap_pages(bitmap_path: str | Path) -> list[int]:
    """The page numbers whose bit is set, in order (bit p of the file is bit
    p % 8 of byte p // 8, as csrc/merge_diff.c writes it)."""
    out: list[int] = []
    for i, byte in enumerate(Path(bitmap_path).read_bytes()):
        if byte:
            out.extend(i * 8 + bit for bit in range(8) if byte >> bit & 1)
    return out


class _Pages:
    """Reads runs of whole pages of one file.

    With O_DIRECT when the file system takes it: the read then leaves nothing
    in the page cache, so it cannot make the next wake of the VM faster than
    it would be. A file system that refuses O_DIRECT (tmpfs on an older kernel)
    is read through the page cache.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.direct = True
        try:
            self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECT)
        except OSError:
            self.direct = False
            self.fd = os.open(self.path, os.O_RDONLY)
        self.buf = mmap.mmap(-1, RUN_PAGES * PAGE)  # page-aligned, as O_DIRECT needs

    def _read_into(self, offset: int, want: int) -> int:
        with memoryview(self.buf) as view, view[:want] as part:
            return os.preadv(self.fd, [part], offset)

    def read(self, page: int, n_pages: int) -> bytes:
        """Up to `n_pages` pages from page number `page`; shorter at the file's end."""
        want = n_pages * PAGE
        try:
            got = self._read_into(page * PAGE, want)
        except OSError:
            if not self.direct:
                raise
            # Some file systems take the flag at the open and refuse the read.
            os.close(self.fd)
            self.fd = os.open(self.path, os.O_RDONLY)
            self.direct = False
            got = self._read_into(page * PAGE, want)
        return self.buf[:got]

    def close(self) -> None:
        os.close(self.fd)
        self.buf.close()


def _runs(pages: list[int]) -> Iterator[tuple[int, int]]:
    """(first page, count) of each run of pages that follow one another."""
    start = prev = -1
    for p in pages:
        if start < 0:
            start = prev = p
        elif p == prev + 1 and p - start < RUN_PAGES:
            prev = p
        else:
            yield start, prev - start + 1
            start = prev = p
    if start >= 0:
        yield start, prev - start + 1


def delta_counts(delta_path: str | Path, bitmap_path: str | Path, golden_mem: str | Path) -> dict[str, int]:
    """What a layered delta file holds, read from the files themselves.

    delta_kb         the space the file takes on the disk (it is sparse), in KiB
    delta_pages      the pages that the bitmap names as the delta's
    delta_eq_golden  how many of those pages are byte-equal to the same page of
                     the golden memory file: pages that the delta did not need
    """
    pages = bitmap_pages(bitmap_path)
    equal = 0
    delta, golden = _Pages(delta_path), _Pages(golden_mem)
    try:
        for first, count in _runs(pages):
            d, g = delta.read(first, count), golden.read(first, count)
            for i in range(count):
                dp = d[i * PAGE:(i + 1) * PAGE]
                # A page past the end of either file is not a whole page: not equal.
                if len(dp) == PAGE and dp == g[i * PAGE:(i + 1) * PAGE]:
                    equal += 1
    finally:
        buffered = not delta.direct
        delta.close()
        golden.close()
    if buffered:
        # The delta is the frozen VM's own file, and nothing maps it now.
        try:
            drop_file_page_cache(Path(delta_path))
        except OSError:
            pass
    return {
        "delta_kb": os.stat(delta_path).st_blocks * 512 // 1024,
        "delta_pages": len(pages),
        "delta_eq_golden": equal,
    }


# --- The resident size of a VM -----------------------------------------------------------

_STATUS_KEYS = {"VmRSS": "rss_kb", "RssAnon": "rss_anon_kb", "RssFile": "rss_file_kb",
                "RssShmem": "rss_shmem_kb"}


def proc_rss_kb(pid: int, proc_root: str | Path = "/proc") -> dict[str, int]:
    """Resident size of a process in KiB, split as /proc/<pid>/status has it.
    A process that has gone, or a status with no VmRSS, is an error: a row
    must not hold 0 for a VM that could not be read."""
    out = dict.fromkeys(_STATUS_KEYS.values(), 0)
    try:
        text = (Path(proc_root) / str(pid) / "status").read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"no resident size for process {pid}: {type(exc).__name__}") from None
    seen = False
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in _STATUS_KEYS and rest.split():
            out[_STATUS_KEYS[key]] = int(rest.split()[0])
            seen = seen or key == "VmRSS"
    if not seen:
        raise RuntimeError(f"no resident size for process {pid}: its status has no VmRSS")
    return out


# --- The cycles ----------------------------------------------------------------------------


class Cycles:
    """Runs the pairs of one cell on the cell's own coordinator."""

    def __init__(self, coord: Any, workload: str, runs: mh.RunsWriter, run_id: str, mode: str,
                 stop: threading.Event | None = None, proc_root: str | Path = "/proc",
                 touch_mb: float = 36.5) -> None:
        self.coord = coord
        self.workload = workload
        self.touch_mb = touch_mb  # the first turn's size (--touch-mb)
        self.runs = runs
        self.run_id = run_id
        self.mode = mode
        self.stop = stop
        self.proc_root = Path(proc_root)
        self.rows: list[dict[str, Any]] = []
        self.t0 = time.monotonic()
        # Mock runtime: the heap pages of each VM that are in memory.
        self._mock_pages: dict[str, set[int]] = {}

    # The guest commands are those of the density ramp (benchmarks/density_stress.py).

    def _cmd(self, aid: str, cmd: str) -> str:
        rep = self.coord.run_guest_cmd(aid, cmd, timeout_s=60.0)
        if self.coord.mock_runtime:
            guest = self.coord._guests[aid]
            pages = self._mock_pages.setdefault(aid, set())
            pages |= guest.ram_pages               # what it wrote is in memory
            if cmd.startswith("VERIFY"):
                pages |= set(guest.page_gen)       # a check reads every dirty page back
        return str(rep)

    def _must(self, aid: str, cmd: str) -> str:
        rep = self._cmd(aid, cmd)
        if not rep.startswith("OK"):
            raise RuntimeError(f"{cmd.split()[0]} failed on {aid}: {rep}")
        return rep

    def _first_turn(self, aid: str, idx: int) -> None:
        if self.workload == "calib_c":
            self._must(aid, f"SET_AGENT {idx + 1}")
            self._must(aid, f"TOUCH {self.touch_mb} uniform {10000 + idx} 0")
        else:
            self._must(aid, f"TURN1 {idx + 1}")

    def _verify(self, aid: str, idx: int) -> None:
        rep = self._cmd(aid, "VERIFY_DIRTY" if self.workload == "calib_c" else f"VERIFY {idx + 1}")
        if not rep.startswith("OK"):
            # The ramp's wording, so that the run ends as a failed check (sweep_failed).
            raise RuntimeError(f"VERIFY failed for {aid}: {rep}")

    def _work(self, aid: str, idx: int, cycle: int) -> None:
        """The cycle's writes. A new seed in each cycle, so that the C guest
        writes other pages than the cycle before and the delta can grow."""
        if self.workload == "calib_c":
            self._must(aid, f"TOUCH 4.0 uniform {60000 + idx + 4096 * cycle} 0")
        else:
            self._must(aid, f"MUTATE {idx + 1} 2")

    def _ever_dirty(self, aid: str) -> int | str:
        """The guest's own count of the pages it has made dirty ("" when the
        guest has no such count: the Python guest)."""
        rep = self._cmd(aid, "STATS")
        for part in rep.split():
            if part.startswith("ever_dirty="):
                return int(part.partition("=")[2])
        return ""

    def rss_kb(self, aid: str) -> dict[str, int]:
        rec = self.coord._agents[aid]
        if self.coord.mock_runtime:
            kb = MOCK_BASE_KB + 4 * len(self._mock_pages.get(aid, ()))
            return {"rss_kb": kb, "rss_anon_kb": kb, "rss_file_kb": 0, "rss_shmem_kb": 0}
        return proc_rss_kb(rec.fc_pid, self.proc_root)

    def freeze(self, aid: str) -> dict[str, Any]:
        """Freeze a VM that this thread holds busy, as the coordinator's reclaim
        step does. Returns the freeze's time and what it wrote."""
        coord, rec = self.coord, self.coord._agents[aid]
        with coord._lock:
            bytes0, merges0 = coord.stats.diff_bytes_merged, coord.stats.diffs_merged
        mock_written = 0
        if coord.mock_runtime:
            # The mock coordinator counts an estimate. The mock guest writes each
            # page that is in its memory, so that is what the freeze writes.
            mock_written = len(coord._guests[aid].ram_pages) * PAGE
        # With the admission reserve the coordinator keeps a reservation for each
        # admitted VM. Its reclaim step notes the VM's size before the freeze and
        # drops the reservation after it. This freeze does the same.
        note = getattr(coord, "_note_size_at_freeze_unlocked", None)
        drop = getattr(coord, "_drop_reservation_unlocked", None)
        if note is not None and getattr(coord, "admission_reserve", False):
            with coord._lock:
                note(rec)
        t0 = time.monotonic()
        coord._freeze_vm(rec)
        ms = (time.monotonic() - t0) * 1000.0
        now = time.monotonic()
        with coord._lock:
            if drop is not None:
                drop(rec)
            rec.last_freeze_ts = now
            rec.state = VMState.FROZEN
            rec.last_state_change_ts = now
            coord.stats.freezes += 1
            written = coord.stats.diff_bytes_merged - bytes0
            merges = coord.stats.diffs_merged - merges0
        if coord.mock_runtime:
            written, merges = mock_written, 1
            if coord.style != "keepalive":
                self._mock_pages[aid] = set()  # the process has gone, and its memory with it
        # The counter is the coordinator's for every VM. When the reaper froze
        # another VM in the same moment, the difference is not this freeze's alone.
        return {"freeze_ms": round(ms, 1), "written_kb": written // 1024,
                "written_exact": 1 if merges == 1 else 0}

    def _fork(self, aid: str, idx: int) -> None:
        self.coord.register_agent(aid, idx + 1, tier_mb=self.coord.cfg.guest_mem_mb)
        self.coord.acquire_hot(aid, timeout_s=60.0)  # busy from here to the pair's end
        self._first_turn(aid, idx)

    def run_pair(self, j: int, idx: int, cycles: int) -> None:
        """One cycled VM and its clone that is never frozen, through `cycles` cycles."""
        coord = self.coord
        woken, clone = f"w{j:04d}", f"n{j:04d}"
        golden_mem = coord._golden_paths[coord.cfg.guest_mem_mb][1]
        try:
            self._fork(woken, idx)
            self._fork(clone, idx)
            rec = coord._agents[woken]
            for cycle in range(1, cycles + 1):
                if self.stop is not None and self.stop.is_set():
                    return
                # The guest's own count, at the moment that the freeze will save.
                ever_dirty = self._ever_dirty(woken)
                before = self.rss_kb(woken)["rss_kb"]
                try:
                    frz = self.freeze(woken)
                finally:
                    coord.release_after_turn(woken, AgentPhase.IDLE, expected_idle_s=60.0)
                held = delta_counts(rec.mem_delta_path, rec.dirty_bm_path, golden_mem)
                _, wake_ms = coord.acquire_hot(woken, timeout_s=60.0)
                kind = str(coord.last_wake()["kind"])
                if kind != "thaw":
                    raise RuntimeError(f"cycle {cycle} of {woken}: the wake was a {kind}, not a thaw")
                at_wake = self.rss_kb(woken)["rss_kb"]
                self._verify(woken, idx)  # the command between this wake and the next freeze
                at_cmd = self.rss_kb(woken)["rss_kb"]
                self._work(woken, idx, cycle)
                at_work = self.rss_kb(woken)
                self._verify(clone, idx)
                clone_cmd = self.rss_kb(clone)["rss_kb"]
                self._work(clone, idx, cycle)
                clone_work = self.rss_kb(clone)
                row = {
                    "schema": SCHEMA, "run_id": self.run_id, "mode": self.mode,
                    "workload": self.workload, "size_unit": mh.SIZE_UNIT,
                    "agent": woken, "clone": clone, "cycle": cycle, "cycles": cycles,
                    **frz, **held,
                    "guest_ever_dirty": ever_dirty,
                    "wake_kind": kind, "wake_ms": round(wake_ms, 1),
                    "rss_before_kb": before,   # before this cycle's freeze
                    "rss_wake_kb": at_wake,    # after the wake, before a command
                    "rss_cmd_kb": at_cmd,      # after the first command
                    "rss_work_kb": at_work["rss_kb"],  # after the cycle's work
                    "rss_anon_kb": at_work["rss_anon_kb"],
                    "rss_file_kb": at_work["rss_file_kb"],
                    "rss_shmem_kb": at_work["rss_shmem_kb"],
                    "pager_rss_kb": self._pager_kb(rec),
                    "clone_rss_cmd_kb": clone_cmd,
                    "clone_rss_work_kb": clone_work["rss_kb"],
                    "clone_rss_anon_kb": clone_work["rss_anon_kb"],
                    "clone_rss_file_kb": clone_work["rss_file_kb"],
                    "elapsed_s": round(time.monotonic() - self.t0, 2),
                }
                self.rows.append(row)
                self.runs.append_or_rescue(ROWS_FILE, row)
        finally:
            # Both VMs end here, also after an error: no cycle VM outlives its pair.
            for aid in (woken, clone):
                if aid in coord._agents:
                    coord.destroy_agent(aid)
                self._mock_pages.pop(aid, None)

    def _pager_kb(self, rec: Any) -> int:
        """Resident size of the VM's pager process; 0 when the VM has none."""
        if self.coord.mock_runtime or rec.uffd_pid <= 0:
            return 0
        return proc_rss_kb(rec.uffd_pid, self.proc_root)["rss_kb"]

    def run(self, cycles: int, agents: int, first_idx: int) -> list[dict[str, Any]]:
        for j in range(agents):
            if self.stop is not None and self.stop.is_set():
                break
            n0 = len(self.rows)
            self.run_pair(j, first_idx + j, cycles)
            new = self.rows[n0:]
            if new:
                last = new[-1]
                print(
                    f"[cycles/{self.mode}] {last['agent']}: {len(new)} cycle(s), delta "
                    f"{last['delta_kb']} KiB in {last['delta_pages']} pages "
                    f"({last['delta_eq_golden']} equal to golden), woken {last['rss_work_kb']} KiB, "
                    f"clone {last['clone_rss_work_kb']} KiB",
                    flush=True,
                )
        return self.rows


def after_ramp(coord: Any, workload: str, max_vms: int, runs: mh.RunsWriter, run_id: str,
               mode: str, ok: bool = True, stop: threading.Event | None = None,
               touch_mb: float = 36.5) -> list[dict[str, Any]]:
    """The density harness's one call: run the planned cycles on the cell's
    coordinator. With no plan it does nothing. `max_vms` is the ramp's target:
    the cycle VMs take the numbers after it. `ok` is False when the ramp or
    its last check failed, and then no cycle runs. `touch_mb` is the size of
    the first turn's touch (--touch-mb), the same as the ramp's VMs get."""
    p = _plan
    if p.cycles <= 0:
        return []
    if coord is None:
        raise ValueError(f"--cycles: mode {mode!r} has no coordinator that can freeze a VM")
    if not ok:
        print(f"[cycles/{mode}] not run: the ramp did not end at its target", flush=True)
        return []
    return Cycles(coord, workload, runs, run_id, mode, stop, touch_mb=touch_mb).run(p.cycles, p.agents, max_vms)


# --- The command line ------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Freeze and wake cycles after a density ramp (E-MEM-10).",
        epilog="Every other argument is the density harness's (benchmarks/density_stress.py).",
        allow_abbrev=False,
    )
    ap.add_argument("--cycles", type=int, required=True,
                    help=f"freeze and wake cycles of each cycled VM, 1 to {MAX_CYCLES}")
    ap.add_argument("--cycle-agents", type=int, default=1,
                    help="pairs of a cycled VM and its never-frozen clone, one after the other "
                         f"(default 1, at most {MAX_AGENTS})")
    own, rest = ap.parse_known_args(argv)
    from benchmarks.firecracker import density_stress  # here: that file imports this one at its call

    args = density_stress.build_arg_parser().parse_args(rest)
    # Like the density harness: every refusal comes before any VM, cgroup or file.
    new = check_plan(own.cycles, own.cycle_agents)
    for mode in args.modes:
        check_mode(mode)
    with planned(new):
        return density_stress.main(rest)


if __name__ == "__main__":
    # As `python3 -m benchmarks.freeze_cycles` this file is the module __main__. The
    # density harness imports benchmarks.freeze_cycles, which would be a second copy
    # with no plan. So the work is given to that one copy.
    from benchmarks.firecracker import freeze_cycles as _the_module

    raise SystemExit(_the_module.main())
