"""Wakes at once from a pool of frozen VMs (experiment E-MEM-7b).

The question of the cell: do N wakes that start at once, and the growth of each
woken VM back to its size before the freeze, pass the cap? With the admission
reserve on and off.

What one run does:

1. The density harness ramps to `--max-vms` VMs on the CoPack base mode. Each VM
   has its first turn, and the reaper freezes VMs as the cap fills.
2. After the ramp, and before the harness's last check, this driver freezes
   every VM that is still live. The pool is then `--max-vms` frozen VMs.
3. `--wakes` threads wait for one common instant and then each wakes one VM of
   the pool. Each woken VM reads every page that its freeze saved (the check
   command of the workload), which brings it back to its size, and is released.
4. The harness's last check then wakes and verifies every VM, as in any run.

The driver is a mode on the seam of the memory harness (mem_harness.ModeHooks)
and edits no file of it. Its own command line registers the mode of the cell,
`wake<N>_res` or `wake<N>_nores`, and gives every other argument to the density
harness. The cell's columns go into the run's row of density.jsonl.

A row never says more than the run did. A wake that failed, a VM that did not
grow back, an OOM kill, a peak above the cap, or wakes that did not start
together give `burst_valid` 0 and a `burst_end` that names the case, and the
density row does not end as `target_reached`.

    python3 -m benchmarks.wake_burst --wakes 32 --admission-reserve on \\
        --max-vms 256 --memory-max-mb 5120 --workload calib_c ...
"""

from __future__ import annotations

import argparse
import contextlib
import math
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from benchmarks import mem_harness as mh
from copack_agents.fc_coordinator import AgentPhase, VMState

BASE_MODE = "V2_uffd_noswap"  # the CoPack base: Diff snapshot, exit, restore through the pager
KIB = 1024
LIVE_STATES = (VMState.HOT, VMState.TRIMMED)
WAITED_MS = 1.0     # a wake "waited" when admission held it for at least this long
START_LEAD_S = 0.05  # the common instant is this far ahead, so that every thread sleeps to it
START_SWITCH_S = 0.0001  # the interpreter's thread switch interval while the wakes start
END_NAMES = (
    "ok", "oom_kill", "cap_passed", "wake_failed", "void_not_at_once", "void_no_growth",
    "void_pool", "not_run",
)


class WakeBurstVoid(RuntimeError):
    """The burst ran and its result is not a good measurement."""


def mode_name(wakes: int, reserve: bool) -> str:
    return f"wake{wakes}_{'res' if reserve else 'nores'}"


def _finite(name: str, value: float, low: float, high: float) -> float:
    if not (math.isfinite(value) and low <= value <= high):
        raise ValueError(f"{name} must be a number from {low:g} to {high:g}, got {value}")
    return float(value)


def check_plan(wakes: int, pool: int, fresh_vm_mb: float, burst_mb: float | None,
               at_once_ms: float, grown_pct: float, wake_timeout_s: float) -> None:
    """Refuse a cell that cannot run, before any VM, cgroup or file."""
    if not 1 <= wakes <= pool:
        raise ValueError(
            f"--wakes must be from 1 to the pool of --max-vms ({pool}) frozen VMs, got {wakes}")
    _finite("--fresh-vm-mb", fresh_vm_mb, 1.0, 65536.0)
    if burst_mb is not None:
        _finite("--admission-burst-mb", burst_mb, 0.0, 65536.0)
    _finite("--at-once-ms", at_once_ms, 0.001, 60000.0)
    _finite("--grown-pct", grown_pct, 1.0, 100.0)
    _finite("--wake-timeout-s", wake_timeout_s, 0.1, 3600.0)


def freeze_held(coord: Any, rec: Any) -> None:
    """Freeze a live VM that the caller has marked busy: the reclaim step's freeze,
    without the choice of a victim. The VM is frozen and not busy when this
    returns. When the freeze raises, the VM is not busy either, and its state is
    what the freeze left."""
    try:
        if coord.admission_reserve:
            with coord._lock:
                coord._note_size_at_freeze_unlocked(rec)
        coord._freeze_vm(rec)
        now = time.monotonic()
        with coord._lock:
            coord._drop_reservation_unlocked(rec)
            if (now - rec.last_freeze_ts) < coord.cfg.thrash_window_s:
                rec.recent_freeze_count += 1
            else:
                rec.recent_freeze_count = 1
            rec.last_freeze_ts = now
            rec.state = VMState.FROZEN
            rec.last_state_change_ts = now
            coord.stats.freezes += 1
    finally:
        with coord._admit_cond:
            rec.busy = False
            coord._admit_cond.notify_all()


class _Wake:
    """One wake of the burst."""

    def __init__(self, agent: str, before_kb: int) -> None:
        self.agent = agent
        self.before_kb = before_kb  # the VM's size before its freeze
        self.start = 0.0            # monotonic time just before acquire_hot; 0 = never started
        self.done = 0.0             # monotonic time when acquire_hot returned or raised
        self.wake_ms = 0.0
        self.wait_ms = 0.0
        self.kind = ""
        self.wake_kb = 0            # size after the wake, before a command
        self.after_kb = 0           # size after the growth
        self.stage = ""             # where it failed: "start", "wake" or "growth"
        self.exc: BaseException | None = None
        self.dead = False           # its process was gone when its growth failed


class WakeBurst(mh.ModeHooks):
    """The mode of one cell. `make_mode` gives each cell its own subclass."""

    name = "wake_burst"
    base = BASE_MODE
    wakes = 1
    reserve = True
    fresh_vm_mb = 82.0
    burst_mb: float | None = None  # None: the coordinator's default margin
    at_once_ms = 50.0
    grown_pct = 90.0
    wake_timeout_s = 60.0
    seed = 42
    workload = "calib_c"
    proc_root = Path("/proc")

    def __init__(self, parent_cgroup: Path, runtime: str) -> None:
        super().__init__(parent_cgroup, runtime)
        self._lock = threading.Lock()
        self._size_kb: dict[str, int] = {}  # each VM's size at the end of its last turn
        self._turns: dict[str, int] = {}
        self._fresh_seen_kb = 0
        self._largest_vm_kb = 0
        self.res: dict[str, object] = {
            "burst_wakes": self.wakes, "burst_end": "not_run", "burst_valid": 0,
            "burst_at_once_ms": self.at_once_ms, "burst_grown_pct": self.grown_pct,
        }

    # --- the seam -----------------------------------------------------------------------

    def cell_setup(self) -> None:
        global _current
        coord = self.coordinator
        if coord is None:
            raise RuntimeError("wake burst: the base mode has no coordinator")
        # The harness makes the coordinator with its defaults. The cell's switch and
        # the size of a fresh VM are set here, before the first VM.
        coord.admission_reserve = bool(self.reserve)
        coord.fresh_vm_mb = float(self.fresh_vm_mb)
        if self.burst_mb is not None:
            coord.admission_burst_mb = float(self.burst_mb)
        _current = self

    def cell_teardown(self) -> None:
        global _current
        if _current is self:
            _current = None

    def turn_ended(self, vm: mh.VmRef) -> None:
        self._note_size(vm.name)

    def _note_size(self, name: str) -> int:
        """Record the VM's size now, as its size before its next freeze."""
        coord = self.coordinator
        rec = coord._agents.get(name)
        if rec is None:
            return 0
        kb = int(coord._vm_rss_bytes(rec)) // KIB
        with self._lock:
            n = self._turns.get(name, 0) + 1
            self._turns[name] = n
            self._size_kb[name] = kb
            if n == 1 and kb > self._fresh_seen_kb:
                self._fresh_seen_kb = kb
            if kb > self._largest_vm_kb:
                self._largest_vm_kb = kb
        return kb

    def columns(self) -> dict[str, object]:
        out = dict(self.res)
        coord = self.coordinator
        if coord is not None:
            st = coord.stats
            cap_mb = coord.cgroup.memory_max_bytes / mh.MIB
            out.update({
                # The run's totals, as the coordinator's summary names them.
                "admission_reserve": bool(coord.admission_reserve),
                "admission_burst_mb": float(coord.admission_burst_mb),
                "fresh_vm_mb": float(coord.fresh_vm_mb),
                "admission_escapes": int(st.admission_escapes),
                "margin_overruns": int(st.margin_overruns),
                "reserve_waits": int(st.reserve_waits),
                "peak_reserved_mb": round(st.peak_reserved_bytes / mh.MIB, 2),
                "memory_max_mb": round(cap_mb, 2),
                "admission_cap_mb": round(cap_mb * coord.cfg.admit_cap_frac, 2),
            })
        with self._lock:
            out["fresh_seen_kb"] = self._fresh_seen_kb
            out["largest_vm_kb"] = self._largest_vm_kb
        return out

    # --- the pool -----------------------------------------------------------------------

    def _freeze_live(self) -> int:
        """Freeze every VM that is live: the reclaim step's freeze, without the choice
        of a victim. Returns how many VMs this froze."""
        coord = self.coordinator
        frozen = 0
        for name in sorted(coord._agents):
            rec = coord._agents[name]
            deadline = time.monotonic() + self.wake_timeout_s
            with coord._admit_cond:
                while rec.busy:  # the reaper has it: wait for that freeze to end
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"wake burst: VM {name} stayed busy before the pool was frozen")
                    coord._admit_cond.wait(timeout=0.02)
                if rec.state not in LIVE_STATES:
                    continue
                rec.busy = True
            try:
                self._note_size(name)  # its size before this freeze
            except BaseException:
                with coord._admit_cond:
                    rec.busy = False
                    coord._admit_cond.notify_all()
                raise
            freeze_held(coord, rec)
            frozen += 1
        return frozen

    # --- is a process there? --------------------------------------------------------------

    def _pid_alive(self, pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            text = (self.proc_root / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        return text.rpartition(")")[2].split()[:1] not in (["Z"], ["X"])  # the letter after the name

    def _vm_alive(self, rec: Any) -> bool:
        coord = self.coordinator
        if coord.mock_runtime:
            return rec.agent_id in getattr(coord, "_guests", {})
        return self._pid_alive(int(rec.fc_pid))

    def _dead_vms(self, woken: set[str], seen: set[str]) -> dict[str, int]:
        """VMs that the coordinator holds as live and whose process is gone, and
        pager processes that are gone under a live VM. `seen` are the woken VMs
        that were found dead when their growth failed."""
        coord = self.coordinator
        dead = {"woken": len(seen), "other": 0, "pager": 0}
        for name, rec in list(coord._agents.items()):
            if name in seen:
                continue
            with coord._lock:
                live = rec.state in LIVE_STATES and not rec.busy
            if not live:
                continue
            vm_alive = self._vm_alive(rec)
            pager_gone = (not coord.mock_runtime and int(getattr(rec, "uffd_pid", 0)) > 0
                          and not self._pid_alive(int(rec.uffd_pid)))
            with coord._lock:
                if not (rec.state in LIVE_STATES and not rec.busy):
                    continue  # the reaper took it meanwhile: its process ended by a freeze
            if not vm_alive:
                dead["woken" if name in woken else "other"] += 1
            elif pager_gone:
                dead["pager"] += 1
        return dead

    # --- the burst ----------------------------------------------------------------------

    def _one_wake(self, w: _Wake, ready: threading.Semaphore, go: threading.Event,
                  t_go: list[float], live_peak: list[int], started: threading.Semaphore) -> None:
        coord = self.coordinator
        ready.release()
        if not go.wait(timeout=120.0):
            w.stage, w.exc = "start", TimeoutError("wake burst: the start signal did not come")
            return
        delay = t_go[0] - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        w.start = time.monotonic()
        started.release()
        try:
            rec, wake_ms = coord.acquire_hot(w.agent, timeout_s=self.wake_timeout_s)
        except BaseException as exc:  # noqa: BLE001 - the row must count every wake
            w.done = time.monotonic()
            w.stage, w.exc = "wake", exc
            return
        w.done = time.monotonic()
        try:
            split = coord.last_wake()
            w.wake_ms, w.wait_ms, w.kind = wake_ms, float(split["admit_wait_ms"]), str(split["kind"])
            w.wake_kb = int(coord._vm_rss_bytes(rec)) // KIB
            live = coord.live_vm_count()
            with self._lock:
                live_peak[0] = max(live_peak[0], live)
            if w.kind != "thaw":
                raise RuntimeError(f"the wake of {w.agent} was a {w.kind}, not a thaw")
            # The growth: the guest reads every page that its freeze saved.
            cmd = "VERIFY_DIRTY" if self.workload == "calib_c" else f"VERIFY {rec.numeric_id}"
            reply = coord.run_guest_cmd(w.agent, cmd, timeout_s=60.0)
            if not reply.startswith("OK"):
                raise RuntimeError(f"VERIFY failed on {w.agent}: {reply}")
            w.after_kb = int(coord._vm_rss_bytes(rec)) // KIB
            with self._lock:
                self._largest_vm_kb = max(self._largest_vm_kb, w.after_kb)
        except Exception as exc:  # noqa: BLE001
            w.stage, w.exc = "growth", exc
            # Still busy here, so no freeze can have ended its process: gone means killed.
            w.dead = not self._vm_alive(rec)
        finally:
            coord.release_after_turn(w.agent, AgentPhase.IDLE, expected_idle_s=60.0)

    def _grew(self, w: _Wake) -> bool:
        return w.before_kb > 0 and w.after_kb * 100.0 >= w.before_kb * self.grown_pct

    def run_burst(self) -> None:
        """Freeze the pool, wake `wakes` VMs at once, and write the cell's columns.
        Raises unless the burst is a good measurement."""
        coord = self.coordinator
        res = self.res
        res["burst_end"] = "void_pool"
        res["burst_pool_froze_live"] = self._freeze_live()
        with coord._lock:
            pool = sorted(n for n, r in coord._agents.items() if r.state == VMState.FROZEN)
            total = len(coord._agents)
        res["burst_pool"], res["burst_pool_target"] = len(pool), total
        if len(pool) < total or self.wakes > len(pool):
            raise WakeBurstVoid(
                f"wake burst: the pool has {len(pool)} frozen VMs of {total}, for {self.wakes} wakes")
        picks = random.Random(self.seed).sample(pool, self.wakes)
        with self._lock:
            wakes = [_Wake(a, self._size_kb.get(a, 0)) for a in picks]

        st = coord.stats
        with coord._lock:
            before = {k: int(getattr(st, k)) for k in (
                "reserve_waits", "admit_waits", "admission_escapes", "margin_overruns",
                "freezes", "restores", "wake_errors")}
        cg0 = coord.cgroup.snapshot()
        cap_mb = coord.cgroup.memory_max_bytes / mh.MIB
        margin_mb = float(coord.admission_burst_mb)
        gap_mb = cap_mb * (1.0 - coord.cfg.admit_cap_frac)

        ready = threading.Semaphore(0)
        go = threading.Event()
        t_go = [0.0]
        live_peak = [0]
        sampled = {"cur": 0, "live": 0}
        over = threading.Event()

        def sample() -> None:
            while True:
                cur, live = coord.cgroup.read_memory_current(), coord.live_vm_count()
                sampled["cur"], sampled["live"] = max(sampled["cur"], cur), max(sampled["live"], live)
                if over.wait(0.005):
                    return

        started_sem = threading.Semaphore(0)
        threads = [threading.Thread(target=self._one_wake, args=(w, ready, go, t_go, live_peak, started_sem),
                                    name=f"wake-{w.agent}", daemon=True) for w in wakes]
        sampler = threading.Thread(target=sample, name="wake-burst-sampler", daemon=True)
        old_switch = sys.getswitchinterval()
        t_burst = time.monotonic()
        try:
            for t in threads:
                t.start()
            for _ in threads:
                ready.acquire(timeout=30.0)
            sampler.start()
            # A short switch interval until every wake has started: a thread that is
            # in its wake gives the interpreter to the next one sooner, so the start
            # times lie closer together. It is put back for the wakes themselves.
            sys.setswitchinterval(START_SWITCH_S)
            try:
                t_go[0] = time.monotonic() + START_LEAD_S
                go.set()
                for _ in threads:
                    started_sem.acquire(timeout=30.0)
            finally:
                sys.setswitchinterval(old_switch)
            for t in threads:
                t.join(timeout=self.wake_timeout_s + 180.0)
        finally:
            over.set()
            sampler.join(timeout=5.0)
        burst_s = time.monotonic() - t_burst
        for w, t in zip(wakes, threads):
            if t.is_alive() and w.exc is None:
                w.stage, w.exc = w.stage or "wake", TimeoutError(f"the wake of {w.agent} did not end")

        cg1 = coord.cgroup.snapshot()
        with coord._lock:
            after = {k: int(getattr(st, k)) for k in before}
            gated = bool(coord._admission_gated())
        kills = int(cg1.oom_kill_events) - int(cg0.oom_kill_events)
        dead = self._dead_vms(set(picks), {w.agent for w in wakes if w.dead})
        good = [w for w in wakes if w.exc is None]
        failed = [w for w in wakes if w.exc is not None]
        not_grown = [w for w in good if not self._grew(w)]
        started = [w.start for w in wakes if w.start > 0.0]
        spread_ms = (max(started) - min(started)) * 1000.0 if len(started) == len(wakes) else -1.0
        t_first = min(started) if started else 0.0
        first_done = min((w.done for w in wakes if w.done > 0.0), default=0.0)
        waited = [w.wait_ms for w in good if w.wait_ms >= WAITED_MS]
        wake_ms = [w.wake_ms for w in good]
        past_kb = max((w.after_kb - w.before_kb for w in good), default=0)
        peak_live = max(live_peak[0], sampled["live"])
        peak_mb = float(cg1.memory_peak_mb)

        if kills > 0:
            end = "oom_kill"
        elif peak_mb > cap_mb:
            end = "cap_passed"  # only a stand-in cgroup can show this: a real one kills
        elif failed:
            end = "wake_failed"
        elif spread_ms < 0.0 or spread_ms > self.at_once_ms:
            end = "void_not_at_once"
        elif not_grown:
            end = "void_no_growth"
        else:
            end = "ok"

        cond12 = int(past_kb <= margin_mb * 1024.0 and not failed and not not_grown)
        cond3 = int(coord.fresh_vm_mb > 0 and self._fresh_seen_kb <= coord.fresh_vm_mb * 1024.0)
        cond4 = int(peak_live * margin_mb <= gap_mb)
        d = {k: after[k] - before[k] for k in before}
        res.update({
            "burst_end": end, "burst_valid": int(end == "ok"),
            "burst_wakes_ok": len(good), "burst_wakes_failed": len(failed),
            "burst_not_grown": len(not_grown),
            "burst_first_error": mh.safe_text(
                f"{failed[0].agent} at {failed[0].stage}: {type(failed[0].exc).__name__}: {failed[0].exc}"
            ) if failed else "",
            # Did the wakes start at once?
            "burst_start_spread_ms": round(spread_ms, 3),
            "burst_started_before_first_done": sum(1 for s in started if first_done <= 0.0 or s <= first_done),
            "burst_s": round(burst_s, 3),
            # Wake times, and the wakes that admission held.
            "burst_wake_p50_ms": round(mh.percentile(wake_ms, 50), 1),
            "burst_wake_p95_ms": round(mh.percentile(wake_ms, 95), 1),
            "burst_wake_max_ms": round(max(wake_ms, default=0.0), 1),
            "burst_wakes_waited": len(waited),
            "burst_wait_p50_ms": round(mh.percentile(waited, 50), 1),
            "burst_wait_p95_ms": round(mh.percentile(waited, 95), 1),
            "burst_wait_max_ms": round(max(waited, default=0.0), 1),
            # The cap.
            "burst_oom_kills": kills,
            "burst_dead_woken": dead["woken"], "burst_dead_other": dead["other"],
            "burst_dead_pager": dead["pager"],
            "burst_kills_unplaced": max(0, kills - sum(dead.values())),
            "burst_peak_before_mb": round(float(cg0.memory_peak_mb), 2),
            "burst_peak_mb": round(peak_mb, 2),
            "burst_peak_over_max": round(peak_mb / cap_mb, 4) if cap_mb > 0 else 0.0,
            "burst_sampled_max_mb": round(sampled["cur"] / mh.MIB, 2),
            "burst_peak_live_vms": peak_live,
            # The four admission conditions, for a person to check.
            "burst_admission_gated": gated,
            "burst_reserve_waits": d["reserve_waits"], "burst_admit_waits": d["admit_waits"],
            "burst_admission_escapes": d["admission_escapes"],
            "burst_margin_overruns": d["margin_overruns"],
            "burst_freezes": d["freezes"], "burst_restores": d["restores"],
            "burst_wake_errors": d["wake_errors"],
            "burst_largest_growth_kb": max((w.after_kb - w.wake_kb for w in good), default=0),
            "burst_largest_past_before_kb": past_kb,
            "burst_room_for_live_vms": int(gap_mb // margin_mb) if margin_mb > 0 else -1,
            "burst_cond1_growth_within_margin": cond12,
            "burst_cond2_margin_covers_growth": cond12,
            "burst_cond3_fresh_size_given": cond3,
            "burst_cond4_margins_fit": cond4,
            "burst_bound_claimable": int(
                end == "ok" and bool(coord.admission_reserve) and gated and cond12 and cond3 and cond4
                and d["admission_escapes"] == 0 and d["margin_overruns"] == 0),
            # Each wake, in the order of the pick.
            "burst_agents": [w.agent for w in wakes],
            "burst_start_ms": [round((w.start - t_first) * 1000.0, 3) if w.start > 0.0 else -1.0 for w in wakes],
            "burst_wake_ms": [round(w.wake_ms, 1) for w in wakes],
            "burst_wait_ms": [round(w.wait_ms, 1) for w in wakes],
            "burst_before_kb": [w.before_kb for w in wakes],
            "burst_wake_kb": [w.wake_kb for w in wakes],
            "burst_after_kb": [w.after_kb for w in wakes],
            "burst_failed_at": [w.stage for w in wakes],
        })
        print(
            f"[wake_burst/{self.name}] {len(wakes)} wakes, start spread {spread_ms:.2f} ms, "
            f"{len(good)} ok, {len(failed)} failed, {len(not_grown)} not grown, {len(waited)} waited "
            f"(p95 {res['burst_wait_p95_ms']} ms), wake p50/p95 {res['burst_wake_p50_ms']}/"
            f"{res['burst_wake_p95_ms']} ms, peak {peak_mb:.1f} of {cap_mb:.0f} MiB with {peak_live} live, "
            f"kills {kills}: {end}",
            flush=True,
        )
        if end == "ok":
            return
        if end == "wake_failed" and isinstance(failed[0].exc, Exception):
            raise failed[0].exc  # the harness names the end from the error itself
        raise WakeBurstVoid(f"wake burst: {end} ({len(failed)} failed, {len(not_grown)} not grown, "
                            f"start spread {spread_ms:.2f} ms, {kills} kills)")


# The mode object of the cell that runs now. Set in cell_setup, cleared in cell_teardown.
_current: WakeBurst | None = None


def after_ramp(coord: Any, _base_runner: Any = None) -> None:
    """The call after the ramp and before the last check: run the cell's burst."""
    mode = _current
    if mode is None or coord is None or mode.coordinator is not coord:
        return
    mode.run_burst()


@contextlib.contextmanager
def installed(call: Any = None) -> Iterator[None]:
    """Put `call` (default: `after_ramp`) at the density harness's call after the
    ramp, for the block. A call that was there before still runs, after it."""
    from benchmarks import density_stress

    old = density_stress._SWEEP_HOOK
    call = call or after_ramp

    def hook(coord: Any, base_runner: Any) -> None:
        call(coord, base_runner)
        if old is not None:
            old(coord, base_runner)

    density_stress._SWEEP_HOOK = hook
    try:
        yield
    finally:
        density_stress._SWEEP_HOOK = old


def make_mode(wakes: int, reserve: bool, **settings: Any) -> type[WakeBurst]:
    """The class of one cell, under the cell's name."""
    name = mode_name(wakes, reserve)
    attrs = {"name": name, "wakes": int(wakes), "reserve": bool(reserve),
             "__module__": __name__, **settings}
    return type(name, (WakeBurst,), attrs)


# --- The command line ------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Wakes at once from a pool of frozen VMs (E-MEM-7b).",
        epilog="Every other argument is the density harness's (benchmarks/density_stress.py). "
               "The pool is --max-vms. --modes is not taken: the cell names its mode.",
        allow_abbrev=False,
    )
    ap.add_argument("--wakes", type=int, required=True, help="wakes that start at once, 1 to --max-vms")
    ap.add_argument("--admission-reserve", choices=("on", "off"), required=True)
    ap.add_argument("--fresh-vm-mb", type=float, default=WakeBurst.fresh_vm_mb,
                    help="the size of a fresh VM after its first turn, given to the coordinator "
                         "(default %(default)s, the C guest's)")
    ap.add_argument("--admission-burst-mb", type=float, default=None,
                    help="the reserve's margin for a tool burst (default: the coordinator's)")
    ap.add_argument("--at-once-ms", type=float, default=WakeBurst.at_once_ms,
                    help="the wakes started at once when their start times lie within this (default %(default)s)")
    ap.add_argument("--grown-pct", type=float, default=WakeBurst.grown_pct,
                    help="a woken VM grew back when it reached this share of its size before the freeze "
                         "(default %(default)s)")
    ap.add_argument("--wake-timeout-s", type=float, default=WakeBurst.wake_timeout_s)
    own, rest = ap.parse_known_args(argv)
    from benchmarks import density_stress

    if any(a == "--modes" or a.startswith("--modes=") for a in rest):
        raise ValueError("--modes is not an option of the wake burst: the cell names its mode")
    args = density_stress.build_arg_parser().parse_args([*rest, "--modes", BASE_MODE])
    # Like the density harness: every refusal comes before any VM, cgroup or file.
    pool = mh.check_max_vms(args.max_vms or (1024 if args.workload == "calib_c" else 512))
    check_plan(own.wakes, pool, own.fresh_vm_mb, own.admission_burst_mb, own.at_once_ms,
               own.grown_pct, own.wake_timeout_s)
    cls = make_mode(
        own.wakes, own.admission_reserve == "on",
        fresh_vm_mb=own.fresh_vm_mb, burst_mb=own.admission_burst_mb, at_once_ms=own.at_once_ms,
        grown_pct=own.grown_pct, wake_timeout_s=own.wake_timeout_s, seed=args.seed, workload=args.workload,
    )
    mh.register_mode(cls)
    try:
        with installed():
            return density_stress.main([*rest, "--modes", cls.name])
    finally:
        # The mode is this call's own: a later run of the density harness does not find it.
        if mh.MODE_HOOKS.get(cls.name) is cls:
            del mh.MODE_HOOKS[cls.name]


if __name__ == "__main__":
    raise SystemExit(main())
