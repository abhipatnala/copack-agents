"""What a wake costs, by dirty-set size and by restore path (experiment E-MEM-7).

One VM of the C guest. It writes `--heap-mb` MiB of its heap, page after page,
and is then frozen and woken `--wakes` times. After each wake its first command
checks every page of the dirty set (the heap check). One call is one set: one
heap size on one restore path.

The three paths are three built-in modes of the memory harness:

    pager      V2_uffd_noswap        the pager
    clustered  V2_smart_uffd_noswap  the pager with 32 KiB clusters and the hot set
    file       V2_file_noswap        the File backend on the VM's own full file

The driver is a mode on the seam of the memory harness, as the wake burst is
(benchmarks/wake_burst.py), and edits no file of it. The density harness ramps
to one VM of its own, which stays beside the measured VM and is checked at the
end as in any run. The measured VM is this driver's own agent. The set's
columns go into the run's row of density.jsonl, each as a list with one value
for each wake.

A row never says more than the run did. A heap check that did not pass, a wake
that failed, or a dirty set that is not the size that was asked give
`cost_valid` 0 and a `cost_end` that names the case, and the density row does
not end as `target_reached`.

    python3 -m benchmarks.wake_cost --path clustered --heap-mb 256 --memory-max-mb 5120 ...
    python3 -m benchmarks.wake_cost --path file --heap-mb 1024 --guest-mem-mb 2048 ...
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from benchmarks import mem_harness as mh
from benchmarks import wake_burst
from copack_agents.fc_coordinator import AgentPhase

PATHS = {"pager": "V2_uffd_noswap", "clustered": "V2_smart_uffd_noswap", "file": "V2_file_noswap"}
KIB = 1024
AGENT = "h0000"
MAX_WAKES = 1000
FRESH_BASE_MB = 64.0   # a fresh VM with no heap page written, for the admission reserve
CMD_TIMEOUT_S = 300.0  # a write or a check of 1 GiB of heap through the pager
PAGER_KEYS = ("demand_faults", "delta_pages", "golden_pages", "zero_pages", "prefetch_pages", "read_bytes")


class WakeCostVoid(RuntimeError):
    """The set ran and its result is not a good measurement."""


def mode_name(path: str, heap_mb: int) -> str:
    return f"wakecost_{path}_h{heap_mb}"


def check_plan(path: str, heap_mb: int, wakes: int, workload: str, guest_mem_mb: int,
               memory_max_mb: int) -> None:
    """Refuse a set that cannot run, before any VM, cgroup or file."""
    if path not in PATHS:
        raise ValueError(f"--path must be one of {', '.join(PATHS)}, got {path!r}")
    if workload != "calib_c":
        raise ValueError("the wake cost runs the C guest: its heap sizes are that guest's (--workload calib_c)")
    room = mh.Shape(guest_mem_mb=guest_mem_mb).heap_mb()
    if not 0 <= heap_mb <= room:
        raise ValueError(f"--heap-mb must be from 0 to {room}, the heap of a guest of {guest_mem_mb} MiB, "
                         f"got {heap_mb}")
    if not 1 <= wakes <= MAX_WAKES:
        raise ValueError(f"--wakes must be from 1 to {MAX_WAKES}, got {wakes}")
    need = heap_mb + FRESH_BASE_MB + 2 * 82.0  # the VM, and room for the ramp's own VM
    if need > memory_max_mb * 0.88:
        raise ValueError(f"a VM with {heap_mb} MiB of heap needs about {need:.0f} MiB below the admission "
                         f"cap of --memory-max-mb {memory_max_mb}")


def heap_as_asked(dirty_pages: int, heap_mb: int) -> bool:
    """Is the guest's count of dirty 4 KiB pages the heap that was asked, within 1%?"""
    return abs(dirty_pages * 4 - heap_mb * 1024) <= heap_mb * 1024 * 0.01


def proc_counters(pid: int, proc_root: Path) -> dict[str, int]:
    """Faults and bytes read of one process, from /proc. -1 where it cannot be read."""
    out = {"minflt": -1, "majflt": -1, "read_kb": -1}
    if pid <= 0:
        return out
    try:
        fields = (proc_root / str(pid) / "stat").read_text(encoding="utf-8", errors="replace") \
            .rpartition(")")[2].split()
        out["minflt"], out["majflt"] = int(fields[7]), int(fields[9])
    except (OSError, ValueError, IndexError):
        pass
    try:
        for line in (proc_root / str(pid) / "io").read_text(encoding="utf-8").splitlines():
            if line.startswith("read_bytes:"):
                out["read_kb"] = int(line.split()[1]) // KIB
    except (OSError, ValueError, IndexError):
        pass
    return out


class WakeCost(mh.ModeHooks):
    """The mode of one set. `make_mode` gives each set its own subclass."""

    name = "wake_cost"
    base = PATHS["pager"]
    path = "pager"
    heap_mb = 0
    wakes = 10
    seed = 42
    wake_timeout_s = 60.0
    proc_root = Path("/proc")

    def __init__(self, parent_cgroup: Path, runtime: str) -> None:
        super().__init__(parent_cgroup, runtime)
        self.res: dict[str, object] = {
            "cost_path": self.path, "cost_heap_mb": self.heap_mb, "cost_wakes": self.wakes,
            "cost_end": "not_run", "cost_valid": 0,
        }

    def cell_setup(self) -> None:
        global _current
        if self.coordinator is None:
            raise RuntimeError("wake cost: the base mode has no coordinator")
        _current = self

    def cell_teardown(self) -> None:
        global _current
        if _current is self:
            _current = None

    def columns(self) -> dict[str, object]:
        return dict(self.res)

    # --- the set ------------------------------------------------------------------------

    def _rss_kb(self, rec: Any) -> int:
        return int(self.coordinator._vm_rss_bytes(rec)) // KIB

    def _cmd(self, cmd: str) -> str:
        reply = self.coordinator.run_guest_cmd(AGENT, cmd, timeout_s=CMD_TIMEOUT_S)
        if not reply.startswith("OK") and not reply.startswith("STATS"):
            what = "VERIFY" if cmd.startswith("VERIFY") else cmd.split()[0]
            raise RuntimeError(f"{what} failed on {AGENT}: {reply}")
        return reply

    def _dirty_pages(self) -> int:
        found = re.search(r"ever_dirty=(\d+)", self._cmd("STATS"))
        if found is None:
            raise RuntimeError(f"STATS of {AGENT} has no count of dirty pages")
        return int(found.group(1))

    def run_cost(self) -> None:
        """Run the set and write its columns. Raises unless it is a good measurement."""
        coord = self.coordinator
        res = self.res
        res["cost_end"] = "setup_failed"
        guest_mb = int(coord.cfg.guest_mem_mb)
        res["cost_guest_mem_mb"] = guest_mb
        numeric = max((int(r.numeric_id) for r in coord._agents.values()), default=0) + 1
        rec = coord.register_agent(AGENT, numeric, tier_mb=guest_mb,
                                   fresh_vm_mb=float(self.heap_mb) + FRESH_BASE_MB)
        pager: list[dict[str, int]] = []  # the pager's own counts, one for each of its exits

        def collect(r: Any) -> None:
            # The pager writes its counts when it ends, at the freeze after its wake.
            # The coordinator reads four of them and removes the file: read it first.
            if r is rec:
                try:
                    data = json.loads(r.uffd_stats_path.read_text(encoding="utf-8"))
                    pager.append({k: int(data.get(k, -1)) for k in PAGER_KEYS})
                except (OSError, ValueError, TypeError):
                    pager.append(dict.fromkeys(PAGER_KEYS, -1))
            real_collect(r)

        real_collect = coord._collect_uffd_stats
        coord._collect_uffd_stats = collect
        rows: list[dict[str, Any]] = []
        held = False
        end = "setup_failed"  # the stage that is under way: it names the end when it raises
        kills0 = int(coord.cgroup.snapshot().oom_kill_events)
        try:
            _, fork_ms = coord.acquire_hot(AGENT, timeout_s=self.wake_timeout_s)
            held = True
            self._cmd(f"SET_AGENT {numeric}")
            t1 = time.monotonic()
            if self.heap_mb > 0:
                # Page after page from the seed's offset: the dirty set is the size that was asked.
                self._cmd(f"TOUCH {self.heap_mb} seq {10000 + self.seed} 0")
            dirty = self._dirty_pages()
            res.update({"cost_fork_ms": round(fork_ms, 1), "cost_touch_ms": round((time.monotonic() - t1) * 1000.0, 1),
                        "cost_dirty_pages": dirty, "cost_dirty_kb": dirty * 4})
            if not coord.mock_runtime and not heap_as_asked(dirty, self.heap_mb):
                # (The mock guest keeps 1 page for 64 and picks them at random.)
                end = "void_heap"
                raise WakeCostVoid(f"wake cost: the guest has {dirty * 4} KiB dirty, asked {self.heap_mb} MiB")
            for n in range(1, self.wakes + 1):
                row: dict[str, Any] = {"rss_before_kb": self._rss_kb(rec)}
                with coord._lock:
                    merged0, freezes0 = int(coord.stats.diff_bytes_merged), int(coord.stats.freezes)
                tf = time.monotonic()
                held = False  # freeze_held gives the busy mark back, also when the freeze fails
                end = "freeze_failed"
                wake_burst.freeze_held(coord, rec)
                row["freeze_ms"] = round((time.monotonic() - tf) * 1000.0, 1)
                with coord._lock:
                    row["ssd_kb"] = (int(coord.stats.diff_bytes_merged) - merged0) // KIB
                    # 0: the reaper froze another VM in the same moment, and ssd_kb holds both.
                    row["ssd_exact"] = int(int(coord.stats.freezes) - freezes0 == 1)
                end = "wake_failed"
                _, wake_ms = coord.acquire_hot(AGENT, timeout_s=self.wake_timeout_s)
                held = True
                split = coord.last_wake()
                if split["kind"] != "thaw":
                    raise RuntimeError(f"wake {n} of {AGENT} was a {split['kind']}, not a thaw")
                row.update({"wake_ms": round(wake_ms, 1), "admit_wait_ms": round(float(split["admit_wait_ms"]), 1),
                            "restore_ms": round(float(split["step_ms"]), 1), "rss_wake_kb": self._rss_kb(rec)})
                # The first command after the wake is the heap check: every page of the dirty set.
                end = "heap_check_failed"
                tc = time.monotonic()
                parts = self._cmd("VERIFY_DIRTY").split()
                row["first_cmd_ms"] = round((time.monotonic() - tc) * 1000.0, 1)
                if len(parts) < 4 or [int(parts[1]), int(parts[2]), int(parts[3])] != [dirty, dirty, numeric]:
                    raise RuntimeError(f"VERIFY failed on {AGENT}: wake {n} checked {' '.join(parts[1:4])}, "
                                       f"and the dirty set has {dirty} pages of agent {numeric}")
                end = "wake_failed"
                row["rss_cmd_kb"] = self._rss_kb(rec)
                vm = proc_counters(0 if coord.mock_runtime else int(rec.fc_pid), self.proc_root)
                pg = proc_counters(0 if coord.mock_runtime else int(getattr(rec, "uffd_pid", 0)), self.proc_root)
                row.update({"vm_minflt": vm["minflt"], "vm_majflt": vm["majflt"], "vm_read_kb": vm["read_kb"],
                            "pager_read_kb": pg["read_kb"]})
                rows.append(row)
            # One more freeze, so that the pager of the last wake ends and writes its counts.
            held = False
            end = "freeze_failed"
            wake_burst.freeze_held(coord, rec)
            end = "ok"
        except BaseException as exc:
            res["cost_first_error"] = mh.safe_text(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            del coord._collect_uffd_stats  # the instance's wrapper; the class's method is back
            try:
                if held:
                    coord.release_after_turn(AGENT, AgentPhase.IDLE, expected_idle_s=60.0)
                coord.destroy_agent(AGENT)
            finally:
                try:
                    kills = int(coord.cgroup.snapshot().oom_kill_events) - kills0
                except Exception:  # noqa: BLE001 - the columns are written whatever the cgroup says
                    kills = 0
                res["cost_oom_kills"] = kills
                if kills > 0:
                    end = "oom_kill"  # a failure in a set with a kill is the kill's doing
                # pager[0] is the pager of the fork (the File backend and the mock have none).
                counts = pager[1:] if len(pager) == len(rows) + 1 else []
                for i, row in enumerate(rows):
                    got = counts[i] if i < len(counts) else dict.fromkeys(PAGER_KEYS, -1)
                    row.update({"pager_faults": got["demand_faults"], "pager_delta_pages": got["delta_pages"],
                                "pager_golden_pages": got["golden_pages"], "pager_zero_pages": got["zero_pages"],
                                "pager_prefetch_pages": got["prefetch_pages"],
                                "pager_bytes_kb": got["read_bytes"] // KIB if got["read_bytes"] >= 0 else -1})
                res.update({"cost_end": end, "cost_valid": int(end == "ok" and len(rows) == self.wakes),
                            "cost_wakes_ok": len(rows)})
                for key in ("freeze_ms", "ssd_kb", "ssd_exact", "wake_ms", "admit_wait_ms", "restore_ms", "first_cmd_ms",
                            "rss_before_kb", "rss_wake_kb", "rss_cmd_kb", "vm_minflt", "vm_majflt", "vm_read_kb",
                            "pager_read_kb", "pager_faults", "pager_delta_pages", "pager_golden_pages",
                            "pager_zero_pages", "pager_prefetch_pages", "pager_bytes_kb"):
                    res[f"cost_{key}"] = [row.get(key, -1) for row in rows]
                for key in ("freeze_ms", "wake_ms", "restore_ms", "first_cmd_ms", "rss_cmd_kb", "ssd_kb"):
                    res[f"cost_{key}_p50"] = mh.percentile([float(row[key]) for row in rows if key in row], 50)
                print(
                    f"[wake_cost/{self.name}] heap {self.heap_mb} MiB in {guest_mb} MiB, {len(rows)} of "
                    f"{self.wakes} wakes: freeze p50 {res['cost_freeze_ms_p50']} ms, wake p50 "
                    f"{res['cost_wake_ms_p50']} ms, first command p50 {res['cost_first_cmd_ms_p50']} ms, "
                    f"{res['cost_ssd_kb_p50']:.0f} KiB written for each freeze, "
                    f"{res['cost_rss_cmd_kb_p50']:.0f} KiB resident after the first command: {end}",
                    flush=True,
                )


# The mode object of the set that runs now. Set in cell_setup, cleared in cell_teardown.
_current: WakeCost | None = None


def after_ramp(coord: Any, _base_runner: Any = None) -> None:
    """The call after the ramp and before the last check: run the set."""
    mode = _current
    if mode is None or coord is None or mode.coordinator is not coord:
        return
    mode.run_cost()


def make_mode(path: str, heap_mb: int, **settings: Any) -> type[WakeCost]:
    name = mode_name(path, heap_mb)
    attrs = {"name": name, "base": PATHS[path], "path": path, "heap_mb": int(heap_mb),
             "__module__": __name__, **settings}
    return type(name, (WakeCost,), attrs)


# --- The command line ------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="What a wake costs, by dirty-set size and by restore path (E-MEM-7).",
        epilog="Every other argument is the density harness's (benchmarks/density_stress.py). "
               "--modes and --max-vms are not taken: the path names the mode, and the ramp has one VM.",
        allow_abbrev=False,
    )
    ap.add_argument("--path", choices=tuple(PATHS), required=True, help="the restore path")
    ap.add_argument("--heap-mb", type=int, required=True,
                    help="MiB of heap that the VM writes before its first freeze, 0 to the guest's heap")
    ap.add_argument("--wakes", type=int, default=WakeCost.wakes, help="wakes of the set (default %(default)s)")
    ap.add_argument("--wake-timeout-s", type=float, default=WakeCost.wake_timeout_s)
    own, rest = ap.parse_known_args(argv)
    from benchmarks import density_stress

    for word in ("--modes", "--max-vms"):
        if any(a == word or a.startswith(word + "=") for a in rest):
            raise ValueError(f"{word} is not an option of the wake cost: the path names the mode, "
                             f"and the ramp has one VM")
    args = density_stress.build_arg_parser().parse_args([*rest, "--modes", PATHS[own.path]])
    # Like the density harness: every refusal comes before any VM, cgroup or file.
    check_plan(own.path, own.heap_mb, own.wakes, args.workload, args.guest_mem_mb, args.memory_max_mb)
    wake_burst._finite("--wake-timeout-s", own.wake_timeout_s, 0.1, 3600.0)
    cls = make_mode(own.path, own.heap_mb, wakes=own.wakes, seed=args.seed, wake_timeout_s=own.wake_timeout_s)
    mh.register_mode(cls)
    try:
        with wake_burst.installed(after_ramp):
            return density_stress.main([*rest, "--modes", cls.name, "--max-vms", "1"])
    finally:
        # The mode is this call's own: a later run of the density harness does not find it.
        if mh.MODE_HOOKS.get(cls.name) is cls:
            del mh.MODE_HOOKS[cls.name]


if __name__ == "__main__":
    raise SystemExit(main())
