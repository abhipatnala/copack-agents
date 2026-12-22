"""Edges of the fleet runtime with snap_full and the swap File backend.

  - The mock's Full snapshot gives back the parked VM's admission reservation,
    as CoPack's mock freeze does.
  - parks_in_flight counts a park whose agent is destroyed meanwhile.
  - The break-even skip of smart_mode holds for snap_full as for copack.
  - A VM that never takes a Diff snapshot is loaded without dirty-page
    tracking, and a VM of CoPack keeps the tracking.
  - In the agent-aware swap modes the wait for the read-back inside a wake
    ends at the caller's wake limit.

No KVM is needed: the mock runtime, and tests/fake_firecracker.py with the
real pager for the loads of CoPack.
"""

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import benchmarks.fc_sandbox_runtime as fcr
from benchmarks.agent_swap import AgentSwap
from copack_agents.fc_coordinator import AgentPhase, FCCoordinator, VMState
from copack_agents.vllm_phase_policy import PHASE_IDLE

from crashsafe_support import require_binaries
from test_fleet_vm_snap_full import SWAP_MB, coord_with, standin_vms, turn
from test_harness_fc_runtime import rpc, wait_for
from test_harness_fc_support import make_repos, patched, short_tmpdir
from test_resume_vm_keyword import loads_in

CAP_MB = 400      # the reaper's watermark is 288 MiB and the admission cap 328 MiB
RSS_MB = 150.0    # one VM fits below the watermark, two do not
MIB = 1024 * 1024


def fleet(td: Path, overlay: dict[str, Any], n: int, cap_mb: int = CAP_MB) -> tuple[Any, list[str]]:
    coord = coord_with(td, overlay, ram_mb=cap_mb)
    repos = make_repos(td / "repos")
    ids = [f"a{i:02d}" for i in range(n)]
    for i, aid in enumerate(ids):
        coord.register(aid, repos[i % len(repos)], RSS_MB)
    return coord, ids


def reaper_wants(fc: Any) -> bool:
    limit = fc.cgroup.memory_max_bytes
    return fc._reaper_needs_reclaim(int(limit * fc._current_wm_frac), int(limit * fc.cfg.admit_cap_frac))


def hold_parks(fc: Any) -> tuple[threading.Event, threading.Event, list[str]]:
    """Make each park of the reaper wait after the VM's memory went. Returns (parked, go, the victims)."""
    parked, go = threading.Event(), threading.Event()
    victims: list[str] = []
    park = fc._freeze_vm

    def held(rec: Any) -> None:
        park(rec)
        victims.append(rec.agent_id)
        parked.set()
        go.wait(15.0)   # the park has not ended

    fc._freeze_vm = held
    return parked, go, victims


class TestAHeldPark(unittest.TestCase):
    def test_a_parked_vm_keeps_no_reservation_in_either_mode(self) -> None:
        got: dict[str, Any] = {}
        for mode in fcr.PARK_MODES:
            with self.subTest(mode=mode), short_tmpdir() as td:
                coord, ids = fleet(td, {"sandbox_mode": mode}, 2)
                rt, fc = coord._fc, coord._fc.fc
                parked, go, _ = hold_parks(fc)
                try:
                    coord.start()
                    turn(coord, ids[0])
                    turn(coord, ids[1])
                    self.assertTrue(parked.wait(10.0), "the reaper parked a VM")
                    at_once = (reaper_wants(fc), rt.parks_in_flight())
                    # Past the 50 ms for which the VM manager keeps its sum of reservations.
                    time.sleep(0.3)
                    with fc._lock:
                        reserved_mb = fc._reserved_bytes_unlocked() // MIB
                    later = (reaper_wants(fc), rt.parks_in_flight())
                    got[mode] = (at_once, later, reserved_mb, fc.cgroup.read_memory_current() // MIB)
                    # One VM of 150 MiB is left below a watermark of 288 MiB: the
                    # reaper wants no second park, and the one under way counts.
                    self.assertEqual(reserved_mb, 0)
                    self.assertEqual((at_once, later), ((False, 1), (False, 1)))
                finally:
                    go.set()
                    coord.stop()
        print(f"RESULT a held park, (wants, parks) at once and 0.3 s later, reserved MiB, in use MiB: {got}",
              file=sys.stderr)
        self.assertEqual(got.get("copack"), got.get("snap_full"))

    def test_a_park_whose_agent_is_destroyed_meanwhile_is_still_counted(self) -> None:
        for mode in fcr.PARK_MODES:
            with self.subTest(mode=mode), short_tmpdir() as td:
                coord, ids = fleet(td, {"sandbox_mode": mode}, 2)
                rt, fc = coord._fc, coord._fc.fc
                parked, go, victims = hold_parks(fc)
                destroyer: threading.Thread | None = None
                try:
                    coord.start()
                    turn(coord, ids[0])
                    turn(coord, ids[1])
                    self.assertTrue(parked.wait(10.0), "the reaper parked a VM")
                    self.assertTrue(wait_for(lambda: rt.parks_in_flight() == 1), "one park under way, none wanted")
                    victim = victims[0]
                    destroyer = threading.Thread(target=coord.destroy_agent, args=(victim,), daemon=True)
                    destroyer.start()
                    slot, rec = coord._slots[victim], fc._agents[victim]
                    self.assertTrue(wait_for(lambda: slot.state == "DESTROYED" and slot.busy), "the destroy waits")
                    seen = [rt.parks_in_flight() for _ in range(5)]
                    print(f"RESULT {mode}: park of {victim} held and its agent destroyed meanwhile: "
                          f"parks_in_flight reads {seen}, the destroy still waits: {destroyer.is_alive()}",
                          file=sys.stderr)
                    self.assertTrue(rec.busy and destroyer.is_alive(), "the reaper still holds the VM")
                    self.assertEqual(seen, [1] * 5)
                    go.set()
                    destroyer.join(15.0)
                    self.assertFalse(destroyer.is_alive())
                    # The park and the destroy have ended: nothing is counted for that sandbox.
                    self.assertTrue(wait_for(lambda: rt.parks_in_flight() == 0))
                    self.assertEqual((slot.state, rec.busy), ("DESTROYED", False))
                finally:
                    go.set()
                    if destroyer is not None:
                        destroyer.join(15.0)
                    coord.stop()


class TestTheReapersChoice(unittest.TestCase):
    def victim_of(
        self, mode: str, phases: list[tuple[AgentPhase, float, float]], emergency: bool = False
    ) -> tuple[Any, ...]:
        """(the victim, the action, break-even skips, busy marks left).

        One VM for each entry: its phase, its expected idle time, and the
        seconds since it was last active.
        """
        with short_tmpdir() as td:
            coord, ids = fleet(td, {"sandbox_mode": mode}, len(phases), cap_mb=4096)
            try:
                coord._fc._ensure_golden()
                fc = coord._fc.fc
                for aid in ids:
                    turn(coord, aid)
                with fc._lock:
                    for aid, (phase, idle_s, age_s) in zip(ids, phases):
                        rec = fc._agents[aid]
                        rec.phase, rec.expected_idle_s = phase, idle_s
                        rec.last_active_ts = time.monotonic() - age_s
                    victim, action = fc._pick_victim_unlocked(emergency)
                    busy = sorted(r.agent_id for r in fc._agents.values() if r.busy)
                return (victim.agent_id if victim is not None else None, action, fc.stats.breakeven_skips, busy)
            finally:
                coord.stop()

    def test_a_vm_that_thinks_for_a_short_time_is_parked_in_neither_mode(self) -> None:
        short = [(AgentPhase.THINKING, 0.2, 100.0)]
        got = {mode: self.victim_of(mode, short) for mode in fcr.PARK_MODES}
        print(f"RESULT a THINKING VM with an expected idle time of 0.2 s (victim, action, skips, busy): {got}",
              file=sys.stderr)
        self.assertEqual(got["copack"], (None, "", 1, []))
        self.assertEqual(got["snap_full"], got["copack"])

    def test_the_other_vms_are_chosen_as_in_copack(self) -> None:
        for phases, want in (
            # The VM that is passed over is the reaper's first choice by its
            # score (idle for 1,000 s), and it does not hide the next one.
            ([(AgentPhase.THINKING, 0.2, 1000.0), (AgentPhase.IDLE, 10.0, 1.0)], ("a01", "freeze", 1, [])),
            # A longer thought, an idle VM: parked.
            ([(AgentPhase.THINKING, 0.5, 100.0)], ("a00", "freeze", 0, [])),
            ([(AgentPhase.IDLE, 0.2, 100.0)], ("a00", "freeze", 0, [])),
        ):
            for mode in fcr.PARK_MODES:
                self.assertEqual(self.victim_of(mode, phases), want, (mode, phases))
        # A wake that waits for room takes the VM in both modes.
        for mode in fcr.PARK_MODES:
            self.assertEqual(self.victim_of(mode, [(AgentPhase.THINKING, 0.2, 100.0)], emergency=True),
                             ("a00", "freeze", 0, []), mode)


class TestDirtyPageTracking(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("uffd_daemon")

    def first_loads(self, overlay: dict[str, Any] | None, real_pager: bool = False) -> tuple[list[dict], str]:
        """The snapshot loads of two first starts, and the VM manager's class."""
        with short_tmpdir() as td, standin_vms(td, overlay, 2, real_pager=real_pager) as (coord, ids, log, _mark):
            for aid in ids:
                turn(coord, aid)
            return loads_in(log), type(coord._fc.fc).__name__

    def test_a_vm_that_never_takes_a_diff_snapshot_is_loaded_without_tracking(self) -> None:
        plain = {"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB, fcr.SWAP_FILE_BACKEND_KEY: True}
        agent = {"sandbox_mode": "swap_agent", "swap_max_mb": SWAP_MB, fcr.SWAP_FILE_BACKEND_KEY: True}
        for overlay in (plain, agent, {"sandbox_mode": "snap_full"}):
            loads, manager = self.first_loads(overlay)
            print(f"RESULT first loads of {overlay['sandbox_mode']} on the File backend: manager={manager} "
                  f"track_dirty_pages={[b['track_dirty_pages'] for b in loads]}", file=sys.stderr)
            self.assertEqual([b["track_dirty_pages"] for b in loads], [False, False], overlay)
            self.assertEqual({b["mem_backend"]["backend_type"] for b in loads}, {"File"}, overlay)
            # The request has the fields of every load and no other.
            self.assertEqual(sorted(loads[0]), ["mem_backend", "resume_vm", "snapshot_path", "track_dirty_pages"])

    def test_a_vm_of_copack_and_of_swap_on_the_pager_keeps_the_tracking(self) -> None:
        for overlay, backend in (
            (None, "Uffd"),
            ({"sandbox_mode": "copack"}, "Uffd"),
            ({"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB}, "Uffd"),
            ({"sandbox_mode": "copack", "backend": "file"}, "File"),
        ):
            loads, manager = self.first_loads(overlay, real_pager=True)
            print(f"RESULT first loads of {overlay}: manager={manager} backend={backend} "
                  f"track_dirty_pages={[b['track_dirty_pages'] for b in loads]}", file=sys.stderr)
            self.assertEqual(manager, "FCCoordinator", overlay)
            self.assertEqual([b["track_dirty_pages"] for b in loads], [True, True], overlay)
            self.assertEqual({b["mem_backend"]["backend_type"] for b in loads}, {backend}, overlay)

    def test_only_the_swap_file_backend_gets_the_class_without_tracking(self) -> None:
        swap = {"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB}
        with short_tmpdir() as td:
            for overlay, want in (
                ({**swap, fcr.SWAP_FILE_BACKEND_KEY: True}, fcr._UntrackedCoordinator),
                ({**swap, fcr.SWAP_FILE_BACKEND_KEY: False}, FCCoordinator),
                (swap, FCCoordinator),
                ({"sandbox_mode": "copack"}, FCCoordinator),
                ({"sandbox_mode": "dram"}, FCCoordinator),
                (None, FCCoordinator),
            ):
                coord = coord_with(td, overlay, ram_mb=4096)
                try:
                    self.assertIs(type(coord._fc.fc), want, overlay)
                finally:
                    coord.stop()


def blocking_swap(block: str, release: threading.Event, calls: list[tuple[str, str, str]]) -> type:
    """The real swap class, whose `block` call (turn_ended or finish_wake) waits for `release`."""

    class Blocking(AgentSwap):
        def turn_ended(self, vm: str, pid: int) -> dict[str, Any]:
            out = super().turn_ended(vm, pid)
            if block == "turn_ended":
                release.wait(20.0)
            calls.append(("turn_ended", vm, threading.current_thread().name))
            return out

        def finish_wake(self, vm: str, since: float | None = None) -> dict[str, Any]:
            if block == "finish_wake":
                release.wait(20.0)
            out = super().finish_wake(vm, since)
            calls.append(("finish_wake", vm, threading.current_thread().name))
            return out

    return Blocking


class TestTheWakeLimitOnTheReadBack(unittest.TestCase):
    OVERLAY = {"sandbox_mode": "swap_agent_turn_end", "swap_max_mb": SWAP_MB}
    LIMIT_S = 0.4

    def idle_vm(self, td: Path, block: str, release: threading.Event, calls: list) -> Any:
        """A coordinator with one VM whose turn has ended, so that its next wake needs a read-back."""
        with patched(fcr, AgentSwap=blocking_swap(block, release, calls)):
            coord, _ = fleet(td, self.OVERLAY, 1, cap_mb=4096)
        coord.start()
        turn(coord, "a00")
        coord.llm_submitted("a00")   # the turn ends: the VM is idle for the swap class
        return coord

    def test_a_read_back_past_the_limit_ends_the_wake_with_a_timeout(self) -> None:
        for block in ("finish_wake", "turn_ended"):
            release, calls = threading.Event(), []
            with self.subTest(block=block), short_tmpdir() as td:
                coord = self.idle_vm(td, block, release, calls)
                rt, fc = coord._fc, coord._fc.fc
                slot, rec = coord._slots["a00"], fc._agents["a00"]
                try:
                    t0 = time.monotonic()
                    with self.assertRaises(TimeoutError) as ctx:
                        coord.acquire_hot("a00", timeout_s=self.LIMIT_S)
                    took_s = time.monotonic() - t0
                    print(f"RESULT {block} that does not end: the wake ended after {took_s:.2f} s with "
                          f"{type(ctx.exception).__name__}: {ctx.exception}", file=sys.stderr)
                    self.assertGreaterEqual(took_s, self.LIMIT_S - 0.05)
                    self.assertLess(took_s, self.LIMIT_S + 5.0)
                    self.assertIn("within the wake limit", str(ctx.exception))
                    # As after any failed wake: nobody holds the VM, and nothing is reserved for it.
                    self.assertEqual((slot.busy, rec.busy, rec.wake_under_way), (False, False, False))
                    self.assertEqual((rec.state, rt._wake_reserved_bytes, rt._wake_reservations), (VMState.HOT, 0, {}))
                    self.assertEqual(coord._tool_burst_reserved_bytes, 0)
                    self.assertEqual(rt.counters()["wake_failures"], 0, "the VM manager's own wake did not fail")
                    # The class's call is still under way, and it ends by itself.
                    self.assertEqual([c for c in calls if c[0] == block], [])
                    release.set()
                    # The next wake of the VM waits for that same call and gets the VM.
                    got, _ = coord.acquire_hot("a00", timeout_s=10.0)
                    self.assertTrue(rpc(got, op="ANALYZE", query="", max_chars=2000)["ok"])
                    coord.release("a00", PHASE_IDLE)
                    self.assertEqual([c[0] for c in calls].count("finish_wake"), 1)
                    self.assertEqual((rt._readbacks, rt._readback_waits), (set(), {}))
                finally:
                    release.set()
                    coord.stop()

    def test_with_a_limit_that_holds_the_wake_is_the_wake_of_before(self) -> None:
        release, calls = threading.Event(), []
        release.set()   # nothing waits
        with short_tmpdir() as td:
            coord = self.idle_vm(td, "finish_wake", release, calls)
            rt = coord._fc
            try:
                for limit in (30.0, None):
                    got, _ = coord.acquire_hot("a00", timeout_s=limit)
                    coord.release("a00", PHASE_IDLE)
                    coord.llm_submitted("a00")
                self.assertEqual((rt._readbacks, rt._readback_waits), (set(), {}))
                waits = [c for c in calls if c[0] == "finish_wake"]
                self.assertEqual(len(waits), 2)
                # With a limit the class's wait is on a thread of its own. With no
                # limit it is on the caller's thread, as before the limit existed.
                self.assertEqual(waits[0][2], "aswap-finish-wake")
                self.assertEqual(waits[1][2], threading.current_thread().name)
            finally:
                coord.stop()

    def test_a_destroy_after_the_timeout_does_not_wait_for_the_read_back(self) -> None:
        release, calls = threading.Event(), []
        with short_tmpdir() as td:
            coord = self.idle_vm(td, "finish_wake", release, calls)
            rt = coord._fc
            try:
                with self.assertRaises(TimeoutError):
                    coord.acquire_hot("a00", timeout_s=self.LIMIT_S)
                t0 = time.monotonic()
                coord.destroy_agent("a00")
                self.assertLess(time.monotonic() - t0, 5.0)
                self.assertEqual((rt._readbacks, rt._readback_waits), (set(), {}))
            finally:
                release.set()
                coord.stop()


if __name__ == "__main__":
    unittest.main()
