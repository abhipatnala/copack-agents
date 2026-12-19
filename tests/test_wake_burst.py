"""Wakes at once from a pool of frozen VMs (benchmarks/wake_burst.py, E-MEM-7b).

Every run is on the mock runtime. Two stand-ins are the tests' own:

- `lazy_vms`: a thawed VM wakes small and grows back to its size before the
  freeze when it reads its pages, as a VM behind the pager does. The plain mock
  gives a thawed VM its whole size at the wake, so it cannot pass a cap by growth.
- `kill_in_growth`: the stand-in cgroup counts an OOM kill, and one woken VM is
  gone when it reads its pages.
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import threading
import time
import unittest
from typing import Any, Iterator
from unittest import mock

from benchmarks import density_stress, mem_modes, wake_burst
from benchmarks import mem_harness as mh
from copack_agents.cgroup import CgroupV2Controller
from copack_agents.fc_coordinator import VMState
from tests.test_mem_harness_common import FAKE_ENV, TEST_COMMIT, MockRun, env

MIB = 1024 * 1024
HC = mem_modes.HarnessCoordinator
HOLD_S = 2.0 * wake_burst.WAITED_MS / 1000.0  # twice the time after which the driver says that a wake waited
GATE_TIMEOUT_S = 60.0  # a gate of the stand-in that is still shut then fails its wake


def in_burst() -> bool:
    """True in a thread of the burst (the driver names them wake-<agent>)."""
    return threading.current_thread().name.startswith("wake-")


class BurstRun(MockRun):
    """One mock run through the wake burst's own command line."""

    def __init__(self, tmp: str, wakes: int, reserve: str, *extra: str,
                 max_vms: int = 24, memory_max_mb: int = 512) -> None:
        super().__init__(tmp, *extra, max_vms=max_vms, memory_max_mb=memory_max_mb)
        i = self.argv.index("--modes")
        del self.argv[i:i + 2]  # the cell names its mode
        self.argv = ["--wakes", str(wakes), "--admission-reserve", reserve, *self.argv]

    def run(self, **env_values: str | None) -> "BurstRun":
        buf = io.StringIO()
        base = {**FAKE_ENV, "COPACK_RAW_DIR": str(self.tmp / "raw"),
                "COPACK_COMMIT": TEST_COMMIT, "COPACK_PATCH_SHA": ""}
        with env(**{**base, **env_values}), contextlib.redirect_stdout(buf), \
                mock.patch.object(density_stress, "REPO_DIR", self.tmp / "no-git"):
            self.rc = wake_burst.main(self.argv)
        self.stdout = buf.getvalue()
        return self

    def row(self) -> dict[str, Any]:
        rows = self.jsonl("density.jsonl")
        assert len(rows) == 1, self.stdout[-2000:]
        return rows[0]


@contextlib.contextmanager
def lazy_vms(grow: bool = True, small_mb: float = 8.0, past_mb: float = 0.0, together: int = 0) -> Iterator[None]:
    """Stand-in VMs that wake at `small_mb` and, with `grow`, reach their size
    before the freeze (and `past_mb` more) at their first check after the wake.

    A stand-in wakes and grows in a few milliseconds. On a host with few or busy
    CPUs the wakes of a burst then run one after the other, and the growth of one
    VM is over and released before the next wake asks for room. With `together`
    (the number of wakes of the burst) the stand-in makes the wakes overlap
    itself, whatever the scheduler does:

    - No woken VM of the burst grows before every wake is in flight: the wake
      has ended and its VM stands before its growth, or the wake waits in
      admission. With the reserve off a wake waits in admission only for other
      wakes that are under way, and those end, so only the first case counts.
    - The gate then stays shut for `HOLD_S` more, so that a wake that waits in
      admission has waited for longer than the driver's bound for a wait.
    - The VMs that stood before their growth all grow before one of them goes
      on to its release.

    A gate that does not open in `GATE_TIMEOUT_S` fails the wake. It hides
    nothing: the row then has a failed wake.
    """
    sizes: dict[str, int] = {}
    standing: set[str] = set()   # woken VMs of the burst before their growth
    first: set[str] = set()      # the VMs that stood there when every wake was in flight
    grown: set[str] = set()      # VMs of `first` whose growth is over
    opened, all_grown = threading.Event(), threading.Event()
    real_freeze, real_restore, real_cmd = HC._freeze_vm, HC._restore_frozen, HC.run_guest_cmd

    def before_growth(coord: Any, agent_id: str) -> None:
        deadline = time.monotonic() + GATE_TIMEOUT_S
        with coord._lock:
            standing.add(agent_id)
        while not opened.is_set():
            with coord._lock:
                # Under the lock, every wake that is counted here has been refused and waits.
                held = coord._waiting_admitters if coord.admission_reserve else 0
                if len(standing) + held >= together:
                    if not first:
                        first.update(standing)
                    break
            if time.monotonic() > deadline:
                raise RuntimeError(f"the stand-in's gate did not open: {len(standing)} of {together} wakes "
                                   f"stand before their growth and {held} wait in admission")
            opened.wait(0.002)
        else:
            return
        time.sleep(HOLD_S)
        opened.set()

    def after_growth(coord: Any, agent_id: str) -> None:
        with coord._lock:
            if agent_id not in first:
                return  # a wake that admission let in after the gate opened
            grown.add(agent_id)
            if grown >= first:
                all_grown.set()
        if not all_grown.wait(GATE_TIMEOUT_S):
            raise RuntimeError(f"the stand-in's gate did not open: {len(grown)} of {len(first)} VMs grew")

    def freeze(self: Any, rec: Any) -> None:
        sizes[rec.agent_id] = int(self._mock_vm_rss_bytes.get(rec.agent_id, 0))
        real_freeze(self, rec)

    def restore(self: Any, rec: Any) -> None:
        real_restore(self, rec)
        with self._lock:
            self._mock_vm_rss_bytes[rec.agent_id] = int(small_mb * MIB)
            self._sync_mock_cgroup()
            self._reserved_dirty = True

    def read_and_grow(self: Any, agent_id: str, text: str, timeout_s: float) -> str:
        reply = real_cmd(self, agent_id, text, timeout_s)
        if grow and text.startswith("VERIFY") and agent_id in self._mock_vm_rss_bytes:
            with self._lock:
                now = self._mock_vm_rss_bytes[agent_id]
                self._mock_vm_rss_bytes[agent_id] = max(now, sizes.get(agent_id, now) + int(past_mb * MIB))
                self._sync_mock_cgroup()
                self._reserved_dirty = True
        return reply

    def cmd(self: Any, agent_id: str, text: str, timeout_s: float = 60.0) -> str:
        if not (together and in_burst() and text.startswith("VERIFY")):
            return read_and_grow(self, agent_id, text, timeout_s)
        before_growth(self, agent_id)
        try:
            return read_and_grow(self, agent_id, text, timeout_s)
        finally:
            after_growth(self, agent_id)  # also for a VM whose growth failed: the others must not wait for it

    with mock.patch.object(HC, "_freeze_vm", freeze), mock.patch.object(HC, "_restore_frozen", restore), \
            mock.patch.object(HC, "run_guest_cmd", cmd):
        yield


@contextlib.contextmanager
def no_work_before_all_started(wakes: int) -> Iterator[None]:
    """No wake of the burst does its work before all `wakes` threads have taken
    their start time. The mock wake is Python code, and the interpreter runs one
    thread at a time, so on few CPUs a late thread would take its start time
    only after the wakes of the earlier threads: the stand-in's work, and not
    the driver's start, would then fill the time between the first start and
    the last. A wake of a VM waits for its process and for its files instead."""
    barrier = threading.Barrier(wakes, timeout=GATE_TIMEOUT_S)
    real = HC.acquire_hot

    def acquire(self: Any, agent_id: str, timeout_s: float = 60.0) -> Any:
        if in_burst():
            barrier.wait()  # the driver took this thread's start time just before this call
        return real(self, agent_id, timeout_s)

    with mock.patch.object(HC, "acquire_hot", acquire):
        yield


@contextlib.contextmanager
def kill_in_growth(victims: int = 1) -> Iterator[list[str]]:
    """The first `victims` VMs of the burst are gone when they read their pages,
    and the stand-in cgroup counts one OOM kill for each."""
    killed: list[str] = []
    lock = threading.Lock()
    real_cmd, real_snap = HC.run_guest_cmd, CgroupV2Controller.snapshot

    def cmd(self: Any, agent_id: str, text: str, timeout_s: float = 60.0) -> str:
        if in_burst() and text.startswith("VERIFY"):
            with lock:
                hit = len(killed) < victims
                if hit:
                    killed.append(agent_id)
            if hit:
                self._guests.pop(agent_id, None)
                with self._lock:
                    self._mock_vm_rss_bytes.pop(agent_id, None)
                    self._sync_mock_cgroup()
                raise mem_modes.VMDead(f"mock guest {agent_id} is not running")
        return real_cmd(self, agent_id, text, timeout_s)

    def snap(self: Any) -> Any:
        out = real_snap(self)
        out.oom_kill_events = len(killed)
        return out

    with mock.patch.object(HC, "run_guest_cmd", cmd), mock.patch.object(CgroupV2Controller, "snapshot", snap):
        yield killed


class BurstTest(unittest.TestCase):
    def tearDown(self) -> None:
        self.assertIsNone(density_stress._SWEEP_HOOK)  # the call after the ramp is given back
        self.assertIsNone(wake_burst._current)
        self.assertEqual([m for m in mh.MODE_HOOKS if m.startswith("wake")], [])

    # --- a good cell ---

    def test_a_cell_wakes_n_vms_of_a_frozen_pool_and_each_grows_back(self) -> None:
        with tempfile.TemporaryDirectory() as td, lazy_vms():
            run = BurstRun(td, 2, "on").run()
            row = run.row()
        self.assertEqual(run.rc, 0, run.stdout[-2000:])
        self.assertEqual((row["mode"], row["end_cause"], row["n_ok"]), ("wake2_res", "target_reached", 24))
        self.assertEqual((row["burst_end"], row["burst_valid"], row["hook_errors"]), ("ok", 1, 0))
        self.assertEqual((row["burst_wakes"], row["burst_wakes_ok"], row["burst_wakes_failed"]), (2, 2, 0))
        self.assertEqual((row["burst_pool"], row["burst_pool_target"]), (24, 24))  # every VM was frozen
        self.assertGreater(row["burst_pool_froze_live"], 0)  # the driver froze the VMs that were live
        self.assertEqual(row["burst_restores"], 2)  # two thaws, no other wake during the burst
        self.assertEqual(len(row["burst_agents"]), 2)
        for before, woke, after in zip(row["burst_before_kb"], row["burst_wake_kb"], row["burst_after_kb"]):
            self.assertEqual(woke, 8 * 1024)        # the stand-in wakes small
            self.assertGreater(before, 40 * 1024)   # its size before the freeze
            self.assertEqual(after, before)         # and it grew back to it
        self.assertEqual(row["burst_not_grown"], 0)
        self.assertGreater(row["burst_wake_p95_ms"], 0.0)
        self.assertLessEqual(row["burst_peak_mb"], row["memory_max_mb"])
        self.assertEqual(row["burst_oom_kills"], 0)

    def test_the_row_lets_a_person_check_the_four_conditions(self) -> None:
        with tempfile.TemporaryDirectory() as td, lazy_vms():
            run = BurstRun(td, 2, "on").run()
            row = run.row()
            summary = run.summary()[-1]["coordinator_summary"]
        # The switch and the size of a fresh VM reached the coordinator.
        self.assertEqual((summary["admission_reserve"], summary["fresh_vm_mb"]), (True, 82.0))
        self.assertEqual((row["admission_reserve"], row["fresh_vm_mb"], row["admission_burst_mb"]),
                         (True, 82.0, 16.0))
        self.assertEqual((row["memory_max_mb"], row["admission_cap_mb"]), (512.0, 450.56))
        self.assertEqual(row["burst_room_for_live_vms"], 3)  # 61.44 MiB between the caps, 16 MiB each
        self.assertLessEqual(row["burst_peak_live_vms"], 3)
        self.assertLessEqual(row["fresh_seen_kb"], 82 * 1024)  # the given size was true
        self.assertGreaterEqual(row["largest_vm_kb"], row["fresh_seen_kb"])
        self.assertEqual(row["burst_largest_past_before_kb"], 0)
        # The growth during the one tool of the burst: from 8 MiB to the size before the freeze.
        self.assertEqual(row["burst_largest_growth_kb"], max(row["burst_before_kb"]) - 8 * 1024)
        self.assertEqual([row[f"burst_cond{n}"] for n in (
            "1_growth_within_margin", "2_margin_covers_growth", "3_fresh_size_given", "4_margins_fit")],
            [1, 1, 1, 1])
        self.assertEqual((row["burst_admission_escapes"], row["burst_margin_overruns"]), (0, 0))
        self.assertEqual((row["admission_escapes"], row["margin_overruns"]), (0, 0))
        self.assertEqual(row["burst_bound_claimable"], 1)
        for key in ("reserve_waits", "peak_reserved_mb", "burst_admission_gated", "burst_reserve_waits"):
            self.assertIn(key, row)

    def test_growth_past_the_size_before_the_freeze_shows_and_the_bound_is_not_claimed(self) -> None:
        with tempfile.TemporaryDirectory() as td, lazy_vms(past_mb=20.0):
            run = BurstRun(td, 2, "on").run()
            row = run.row()
        self.assertEqual((row["burst_end"], row["burst_valid"]), ("ok", 1))  # the wakes ran and the cap held
        self.assertEqual(row["burst_largest_past_before_kb"], 20 * 1024)   # above the margin of 16 MiB
        self.assertEqual((row["burst_cond1_growth_within_margin"], row["burst_cond2_margin_covers_growth"]), (0, 0))
        self.assertEqual(row["burst_bound_claimable"], 0)

    # --- the reserve on and off, with VMs that grow after the wake ---

    def test_with_the_reserve_on_wakes_wait_and_the_cap_holds(self) -> None:
        with tempfile.TemporaryDirectory() as td, lazy_vms(together=8), no_work_before_all_started(8):
            run = BurstRun(td, 8, "on").run()
            row = run.row()
        self.assertEqual(run.rc, 0, run.stdout[-2000:])
        self.assertEqual((row["burst_end"], row["burst_wakes_ok"], row["end_cause"]), ("ok", 8, "target_reached"))
        self.assertLessEqual(row["burst_peak_mb"], 512.0)
        self.assertLessEqual(row["burst_peak_over_max"], 1.0)
        self.assertGreater(row["burst_wakes_waited"], 0)  # 8 VMs of 81.5 MiB do not fit in 450 MiB
        self.assertGreater(row["burst_wait_p95_ms"], 0.0)
        self.assertGreater(row["burst_reserve_waits"], 0)
        # Each VM counts with 81.5 MiB and a margin of 16 MiB: four fit under 450 MiB, and four wait.
        self.assertEqual(row["burst_reserve_waits"], 4)
        self.assertGreaterEqual(row["burst_wakes_waited"], 4)
        self.assertEqual(sum(1 for ms in row["burst_wait_ms"] if ms >= 1.0), row["burst_wakes_waited"])
        print(f"reserve on: {row['burst_wakes_waited']} of 8 waited, p95 {row['burst_wait_p95_ms']} ms, "
              f"peak {row['burst_peak_mb']} of 512 MiB with {row['burst_peak_live_vms']} live ... ",
              end="", file=sys.stderr, flush=True)

    def test_with_the_reserve_off_the_growth_passes_the_cap_and_the_cell_is_not_good(self) -> None:
        with tempfile.TemporaryDirectory() as td, lazy_vms(together=8), no_work_before_all_started(8):
            run = BurstRun(td, 8, "off").run()
            row = run.row()
            summary = run.summary()[-1]["coordinator_summary"]
        self.assertEqual(summary["admission_reserve"], False)
        self.assertEqual((row["mode"], row["admission_reserve"]), ("wake8_nores", False))
        self.assertEqual((row["burst_end"], row["burst_valid"]), ("cap_passed", 0))
        self.assertGreater(row["burst_peak_mb"], 512.0)  # 8 x 81.5 MiB
        self.assertGreater(row["burst_peak_over_max"], 1.0)
        self.assertEqual(row["burst_peak_mb"], 652.0)    # all 8 had grown before one was released
        self.assertEqual(row["burst_peak_live_vms"], 8)
        self.assertEqual(row["burst_wakes_ok"], 8)       # every wake went in and grew
        self.assertEqual(row["burst_reserve_waits"], 0)
        self.assertEqual(row["burst_bound_claimable"], 0)
        self.assertNotEqual(row["end_cause"], "target_reached")
        self.assertEqual(run.rc, 1)
        print(f"reserve off: peak {row['burst_peak_mb']} of 512 MiB with {row['burst_peak_live_vms']} live ... ",
              end="", file=sys.stderr, flush=True)

    def test_the_reserve_off_on_the_plain_mock_is_a_good_cell(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = BurstRun(td, 4, "off").run()
            row = run.row()
        self.assertEqual((run.rc, row["burst_end"], row["end_cause"]), (0, "ok", "target_reached"))
        self.assertEqual((row["admission_reserve"], row["burst_bound_claimable"]), (False, 0))

    # --- the wakes start at once ---

    def test_the_wakes_of_the_plans_largest_cell_start_within_the_bound(self) -> None:
        # The shape of the cell: 96 wakes from a pool of 256 under 5 GiB.
        with tempfile.TemporaryDirectory() as td, no_work_before_all_started(96):
            run = BurstRun(td, 96, "on", max_vms=256, memory_max_mb=5120).run()
            row = run.row()
        self.assertEqual(row["burst_wakes_ok"], 96, run.stdout[-2000:])
        self.assertEqual(row["burst_started_before_first_done"], 96)
        self.assertEqual(len(row["burst_start_ms"]), 96)
        self.assertEqual(min(row["burst_start_ms"]), 0.0)
        self.assertAlmostEqual(max(row["burst_start_ms"]), row["burst_start_spread_ms"], places=2)
        self.assertLess(row["burst_start_spread_ms"], row["burst_at_once_ms"])
        self.assertEqual(row["burst_at_once_ms"], 50.0)
        self.assertNotEqual(row["burst_end"], "void_not_at_once")
        # Outside the rule: 96 live VMs need 1,536 MiB between the caps, and 614 MiB are there.
        self.assertEqual((row["burst_room_for_live_vms"], row["burst_bound_claimable"]), (38, 0))
        print(f"96 wakes started within {row['burst_start_spread_ms']} ms; "
              f"{row['burst_started_before_first_done']} had started before the first wake ended ... ",
              end="", file=sys.stderr, flush=True)

    def test_wakes_that_did_not_start_together_make_the_cell_void(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = BurstRun(td, 8, "on", "--at-once-ms", "0.001").run()
            row = run.row()
        self.assertGreater(row["burst_start_spread_ms"], 0.001)
        self.assertEqual((row["burst_end"], row["burst_valid"], row["end_cause"]),
                         ("void_not_at_once", 0, "harness_error"))
        self.assertEqual(run.rc, 1)

    # --- the nearby cases ---

    def test_vms_that_did_not_grow_back_make_the_cell_void(self) -> None:
        with tempfile.TemporaryDirectory() as td, lazy_vms(grow=False):
            run = BurstRun(td, 4, "off").run()
            row = run.row()
        self.assertEqual((row["burst_end"], row["burst_valid"], row["burst_not_grown"]), ("void_no_growth", 0, 4))
        self.assertEqual(row["burst_after_kb"], [8 * 1024] * 4)  # the row has the sizes
        self.assertTrue(all(kb > 40 * 1024 for kb in row["burst_before_kb"]))
        self.assertEqual((row["end_cause"], run.rc), ("harness_error", 1))

    def test_a_wake_that_fails_is_counted_and_the_cell_is_not_good(self) -> None:
        real = HC._restore_frozen
        failed: list[str] = []

        def restore(self: Any, rec: Any) -> None:
            if in_burst() and not failed:
                failed.append(rec.agent_id)
                raise RuntimeError("the pager did not start")
            real(self, rec)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(HC, "_restore_frozen", restore):
            run = BurstRun(td, 4, "on").run()
            row = run.row()
        self.assertEqual((row["burst_end"], row["burst_valid"]), ("wake_failed", 0))
        self.assertEqual((row["burst_wakes_ok"], row["burst_wakes_failed"], row["burst_wake_errors"]), (3, 1, 1))
        self.assertEqual(row["burst_failed_at"].count("wake"), 1)
        self.assertEqual(row["burst_agents"][row["burst_failed_at"].index("wake")], failed[0])
        self.assertIn("the pager did not start", row["burst_first_error"])
        self.assertEqual((row["end_cause"], run.rc), ("harness_error", 1))

    def test_a_wake_that_admission_never_lets_in_names_the_end(self) -> None:
        # 8 VMs that grow do not fit, and nothing is freed in 0.2 s when no VM is released.
        with tempfile.TemporaryDirectory() as td, lazy_vms(), \
                mock.patch.object(HC, "release_after_turn",
                                  lambda self, aid, *a, **k: None if in_burst() else
                                  mem_modes.FCCoordinator.release_after_turn(self, aid, *a, **k)):
            run = BurstRun(td, 8, "on", "--wake-timeout-s", "0.2").run()
            row = run.row()
        self.assertEqual(row["burst_end"], "wake_failed")
        self.assertGreater(row["burst_wakes_failed"], 0)
        self.assertIn("AdmissionTimeoutError", row["burst_first_error"])
        self.assertEqual(row["end_cause"], "admission_timeout")
        self.assertLessEqual(row["burst_peak_mb"], 512.0)  # the wakes that did not fit stayed out

    def test_a_kill_during_the_growth_is_counted_with_its_victim(self) -> None:
        with tempfile.TemporaryDirectory() as td, lazy_vms(), kill_in_growth() as killed:
            run = BurstRun(td, 4, "off").run()
            row = run.row()
        self.assertEqual(len(killed), 1)
        self.assertEqual((row["burst_end"], row["burst_valid"]), ("oom_kill", 0))
        self.assertEqual((row["burst_oom_kills"], row["burst_dead_woken"], row["burst_dead_other"],
                          row["burst_dead_pager"], row["burst_kills_unplaced"]), (1, 1, 0, 0, 0))
        self.assertEqual((row["burst_wakes_ok"], row["burst_wakes_failed"]), (3, 1))
        self.assertEqual(row["burst_agents"][row["burst_failed_at"].index("growth")], killed[0])
        self.assertEqual((row["end_cause"], row["oom_kills"]), ("oom_kill", 1))

    def test_a_killed_vm_that_is_frozen_before_the_look_at_the_end_is_still_a_victim(self) -> None:
        # The reaper may take a released VM at once. Here the killed VM is held as frozen
        # right after its release, so the look over the live VMs at the end cannot find it.
        real = HC.release_after_turn

        def release(self: Any, agent_id: str, *args: Any, **kwargs: Any) -> None:
            real(self, agent_id, *args, **kwargs)
            if in_burst() and agent_id not in self._guests:
                with self._lock:
                    self._agents[agent_id].state = VMState.FROZEN

        with tempfile.TemporaryDirectory() as td, lazy_vms(), kill_in_growth() as killed, \
                mock.patch.object(HC, "release_after_turn", release):
            run = BurstRun(td, 4, "off").run()
            row = run.row()
        self.assertEqual(len(killed), 1)
        self.assertEqual((row["burst_end"], row["burst_oom_kills"], row["burst_dead_woken"],
                          row["burst_kills_unplaced"]), ("oom_kill", 1, 1, 0))

    def test_a_wake_that_is_not_a_thaw_is_a_failed_wake(self) -> None:
        real = HC.last_wake
        seen: list[str] = []

        def last_wake(self: Any) -> dict[str, Any]:
            out = real(self)
            if in_burst() and not seen:
                seen.append("x")
                out["kind"] = "fork"  # as if the VM had lost its snapshot and started fresh
            return out

        with tempfile.TemporaryDirectory() as td, mock.patch.object(HC, "last_wake", last_wake):
            run = BurstRun(td, 4, "on").run()
            row = run.row()
        self.assertEqual((row["burst_end"], row["burst_valid"], row["burst_wakes_ok"], row["burst_wakes_failed"]),
                         ("wake_failed", 0, 3, 1))
        self.assertIn("was a fork, not a thaw", row["burst_first_error"])
        self.assertEqual(row["burst_failed_at"].count("growth"), 1)
        self.assertNotEqual(row["end_cause"], "target_reached")

    def test_a_pool_that_is_not_all_frozen_makes_the_cell_void(self) -> None:
        real = wake_burst.WakeBurst._freeze_live

        def freeze_live(self: Any) -> int:
            n = real(self)
            self.coordinator._agents["a0003"].state = VMState.ERROR  # one VM lost its snapshot
            return n

        with tempfile.TemporaryDirectory() as td, mock.patch.object(wake_burst.WakeBurst, "_freeze_live", freeze_live):
            run = BurstRun(td, 4, "on").run()
            row = run.row()
        self.assertEqual((row["burst_end"], row["burst_valid"]), ("void_pool", 0))
        self.assertEqual((row["burst_pool"], row["burst_pool_target"]), (23, 24))
        self.assertNotIn("burst_wakes_ok", row)  # no wake ran
        self.assertEqual((row["end_cause"], run.rc), ("harness_error", 1))

    def test_a_ramp_that_fails_gives_a_row_with_no_wake(self) -> None:
        real = HC.acquire_hot

        def acquire(self: Any, agent_id: str, timeout_s: float = 60.0) -> Any:
            if agent_id == "a0005":
                raise RuntimeError("the VM did not start")
            return real(self, agent_id, timeout_s)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(HC, "acquire_hot", acquire):
            run = BurstRun(td, 4, "on").run()
            row = run.row()
        self.assertEqual((row["burst_end"], row["burst_valid"], row["burst_wakes"]), ("not_run", 0, 4))
        self.assertNotIn("burst_pool", row)
        self.assertNotEqual(row["end_cause"], "target_reached")

    def test_the_mode_without_its_call_after_the_ramp_says_that_no_wake_ran(self) -> None:
        # The density harness with the cell's mode, and no burst: the row must not read as a good cell.
        cls = wake_burst.make_mode(4, True)
        mh.register_mode(cls)
        try:
            with tempfile.TemporaryDirectory() as td:
                run = MockRun(td, modes=(cls.name,), max_vms=24).run()
                row = run.jsonl("density.jsonl")[0]
        finally:
            del mh.MODE_HOOKS[cls.name]
        self.assertEqual((row["end_cause"], row["burst_end"], row["burst_valid"]), ("target_reached", "not_run", 0))


class CommandLineTest(unittest.TestCase):
    def refused(self, td: str, *argv: str, wakes: int = 4, max_vms: int = 24) -> str:
        run = BurstRun(td, wakes, "on", *argv, max_vms=max_vms)
        with self.assertRaises(ValueError) as caught:
            run.run()
        self.assertFalse((run.tmp / "out").exists())  # before any file
        self.assertFalse((run.tmp / "work").exists())
        self.assertFalse((run.tmp / "runs").exists())
        self.assertEqual([m for m in mh.MODE_HOOKS if m.startswith("wake")], [])
        return str(caught.exception)

    def test_no_wake_and_more_wakes_than_the_pool_are_refused_before_any_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertIn("--wakes must be from 1 to the pool", self.refused(td, wakes=0))
            self.assertIn("--wakes must be from 1 to the pool", self.refused(td, wakes=-1))
            self.assertIn("(24) frozen VMs, got 25", self.refused(td, wakes=25))
            self.assertIn("(24) frozen VMs, got 96", self.refused(td, wakes=96))

    def test_bad_settings_are_refused_before_any_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for argv in (("--fresh-vm-mb", "nan"), ("--fresh-vm-mb", "0"), ("--admission-burst-mb", "-1"),
                         ("--admission-burst-mb", "inf"), ("--at-once-ms", "0"), ("--grown-pct", "101"),
                         ("--grown-pct", "nan"), ("--wake-timeout-s", "inf"), ("--wake-timeout-s", "0")):
                with self.subTest(argv=argv):
                    self.assertIn(argv[0], self.refused(td, *argv))
            self.assertIn("--modes is not an option", self.refused(td, "--modes", "V2_file_noswap"))

    def test_the_reserve_switch_must_be_given(self) -> None:
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            wake_burst.main(["--wakes", "8", "--max-vms", "24", "--runtime", "mock"])

    def test_each_cell_of_the_plan_passes_the_check_with_nothing_started(self) -> None:
        for wakes in (1, 8, 32, 96):
            for reserve in ("on", "off"):
                with self.subTest(wakes=wakes, reserve=reserve), tempfile.TemporaryDirectory() as td:
                    run = BurstRun(td, wakes, reserve, "--check-only", "--fd-limit", "4096",
                                   max_vms=256, memory_max_mb=5120).run()
                    self.assertEqual(run.rc, 0, run.stdout)
                    self.assertIn("every check passed for 1 mode(s) with 256 VMs", run.stdout)
                    self.assertFalse((run.tmp / "work").exists())
                    self.assertEqual(run.jsonl("density.jsonl"), [])

    def test_the_cell_has_its_name_in_the_row(self) -> None:
        self.assertEqual(wake_burst.mode_name(96, True), "wake96_res")
        self.assertEqual(wake_burst.mode_name(1, False), "wake1_nores")
        cls = wake_burst.make_mode(32, False, seed=7)
        self.assertEqual((cls.name, cls.base, cls.wakes, cls.reserve, cls.seed),
                         ("wake32_nores", "V2_uffd_noswap", 32, False, 7))


if __name__ == "__main__":
    unittest.main()
