"""Admission reserve of FCCoordinator: the cases that passed the cap or kept a reservation.

Each test builds one case in which the stand-in cgroup went above its cap, a
reservation stayed with no VM live, or a wait ended late or with another error.

Everything here runs with stand-in VMs and a stand-in cgroup (mock_runtime):
no KVM, no helper binary. A fork starts at 64 MiB, a thaw comes back at 85 MiB
and a trim leaves 55% of a VM, as in the mock.
"""
from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import copack_agents.fc_coordinator as fc  # noqa: E402
from copack_agents.active_set import AdmissionTimeoutError  # noqa: E402
from copack_agents.config import CoordinatorConfig, PathsConfig  # noqa: E402
from copack_agents.fc_coordinator import FCCoordinator, VMState  # noqa: E402

MIB = 1024 * 1024
CAP_MB = 384          # memory.max of the stand-in cgroup; the admission cap is 337.9 MiB
TIER_MB = 672


def make(td: str, cap_mb: int = CAP_MB, inflight_reserve_mb: float = 80, cls=FCCoordinator, **kw) -> FCCoordinator:
    paths = PathsConfig(
        work_dir=td, snapshots_dir=f"{td}/snaps", sockets_dir=f"{td}/socks", logs_dir=f"{td}/logs",
        golden_dir=f"{td}/golden", kv_dir=f"{td}/kv", diff_ring_path=f"{td}/diff.slot",
        io_gate_path=f"{td}/gate.shm", phase_map_path=f"{td}/phases.json",
    )
    cfg = CoordinatorConfig(
        backend="uffd", cgroup_name="bench_admit_last", memory_max_mb=cap_mb, swap_max_mb=0,
        high_wm_frac=0.72, admit_cap_frac=0.88, inflight_reserve_mb=inflight_reserve_mb, cooldown_s=0.05,
        smart_mode=False, enable_io_gate=False, paths=paths,
    )
    coord = cls(cfg, mock_runtime=True, **kw)
    coord.build_golden_snapshot(TIER_MB)
    return coord


def reg(coord: FCCoordinator, names, **kw) -> None:
    for i, a in enumerate(names):
        coord.register_agent(a, i + 1, tier_mb=TIER_MB, **kw)


def hold(coord: FCCoordinator, agent: str, mb: float) -> None:
    """The stand-in VM of this agent now holds mb MiB (the mock adds its own 45 MiB base)."""
    coord.run_guest_cmd(agent, f"TOUCH {mb - 45.0:.1f}")


def reclaim(coord: FCCoordinator, agent: str, action: str = "freeze") -> bool:
    """Freeze or trim this idle VM, the way the reaper does."""
    rec = coord._agents[agent]
    assert rec.state in (VMState.HOT, VMState.TRIMMED) and not rec.busy, (agent, rec.state, rec.busy)
    pick = coord._pick_victim_unlocked
    coord._pick_victim_unlocked = lambda emergency: (rec, action)
    try:
        return coord._reclaim_one_victim(emergency=True)
    finally:
        coord._pick_victim_unlocked = pick


def turn_freeze(coord: FCCoordinator, agent: str, mb: float) -> None:
    coord.acquire_hot(agent, timeout_s=2.0)
    hold(coord, agent, mb)
    coord.release_after_turn(agent)
    assert reclaim(coord, agent)


def try_wake(coord: FCCoordinator, agent: str, timeout_s: float = 0.3) -> tuple[str, float]:
    """('vm' or the name of the error, seconds)."""
    t0 = time.monotonic()
    try:
        coord.acquire_hot(agent, timeout_s=timeout_s)
        return "vm", time.monotonic() - t0
    except BaseException as exc:  # noqa: BLE001
        return type(exc).__name__, time.monotonic() - t0


def peak_mb(coord: FCCoordinator) -> float:
    return coord.cgroup.snapshot().memory_peak_mb


def reserved_mb(coord: FCCoordinator) -> float:
    return coord.reserved_bytes() / MIB


def live(coord: FCCoordinator) -> list[str]:
    return sorted(a for a, r in coord._agents.items() if r.state in (VMState.HOT, VMState.TRIMMED))


class SizesThatAdmissionExpects(unittest.TestCase):
    def test_refreeze_keeps_the_size_still_expected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            names = ["a", "b", "c"]
            reg(c, names)
            for a in names:
                turn_freeze(c, a, 148)
            for a in names:
                self.assertEqual(try_wake(c, a)[0], "vm")
                c.release_after_turn(a)      # a short turn: the VM stays at 85 MiB
                self.assertTrue(reclaim(c, a))  # frozen again before it grew back
            sizes = [c._agents[a].frozen_rss_bytes / MIB for a in names]
            self.assertEqual(sizes, [148.0] * 3, "a short turn must not make the next thaw look small")
            got = [try_wake(c, a, 0.2)[0] for a in names]
            for a in live(c):
                hold(c, a, 148 + 8 + 16)
            print(f"RESULT refreeze: frozen sizes {sizes} MiB, wakes {got}, peak {peak_mb(c):.0f} of {CAP_MB} MiB",
                  file=sys.stderr)
            self.assertEqual(got.count("vm"), 2)
            self.assertLessEqual(peak_mb(c), CAP_MB)

    def test_trim_keeps_the_size_from_before_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            reg(c, ["a", "b", "c"])
            turn_freeze(c, "c", 150)
            for a in ("a", "b"):
                self.assertEqual(try_wake(c, a)[0], "vm")
                hold(c, a, 150)
                c.release_after_turn(a)
            self.assertEqual(reserved_mb(c), 0)   # both have reached their size, as the reaper would see it
            with c._lock:
                c._reserved_bytes_unlocked()      # the kept sum is fresh: only a mark makes the next read count again
            self.assertTrue(reclaim(c, "a", "trim") and reclaim(c, "b", "trim"))
            with c._lock:
                kept = c._reserved_bytes_unlocked() / MIB
            self.assertAlmostEqual(kept, 2 * (150 - 82.5), delta=1.0,
                                   msg="a trim must mark the sum as changed, and the trimmed VMs still count")
            third, _ = try_wake(c, "c", 0.2)
            for a in ("a", "b"):
                self.assertEqual(try_wake(c, a, 0.2)[0], "vm")   # TRIMMED to HOT
            for a in live(c):
                hold(c, a, 150)                                   # back to the size each had, no burst
            print(f"RESULT trim: {kept:.0f} MiB reserved after the trim, third wake {third}, "
                  f"peak {peak_mb(c):.0f} of {CAP_MB} MiB", file=sys.stderr)
            self.assertEqual(third, "AdmissionTimeoutError", "the room that a trim makes is not free room")
            self.assertLessEqual(peak_mb(c), CAP_MB)
            # A freeze after a trim records the size from before the trim.
            c.release_after_turn("a")
            self.assertTrue(reclaim(c, "a", "trim") and reclaim(c, "a", "freeze"))
            self.assertEqual(c._agents["a"].frozen_rss_bytes / MIB, 150.0)

    def test_snapshot_of_unknown_size_counts_the_guest_size(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            names = ["a", "b", "c", "d"]
            reg(c, names)
            for a in names:  # frozen on disk, and nobody recorded the size
                rec = c._agents[a]
                rec.state, rec.has_snapshot, rec.frozen_rss_bytes, rec.first_cycle = VMState.FROZEN, True, 0, False
            self.assertEqual(c._expected_bytes(c._agents["a"], False), TIER_MB * MIB)
            got = [try_wake(c, a, 0.2)[0] for a in names]
            for a in live(c):
                hold(c, a, 148 + 8 + 16)
            print(f"RESULT unknown size: wakes {got}, peak {peak_mb(c):.0f} of {CAP_MB} MiB", file=sys.stderr)
            self.assertEqual(got, ["vm"] + ["AdmissionTimeoutError"] * 3)
            self.assertLessEqual(peak_mb(c), CAP_MB)
        # A cold fork that will adopt a snapshot from disk is such a case too.
        with tempfile.TemporaryDirectory() as td:
            c = make(td, existing_snapshot_policy="adopt")
            reg(c, ["a"])
            rec = c._agents["a"]
            c.mock_runtime = False
            self.assertLess(c._expected_bytes(rec, True), TIER_MB * MIB)
            fc.snapshot_gen_path(c._snapshot_target(rec)).write_text("{}")
            self.assertEqual(c._expected_bytes(rec, True), TIER_MB * MIB)
            rec.discard_snapshot = True   # destroy_agent gave the snapshot up: a plain first wake
            self.assertLess(c._expected_bytes(rec, True), TIER_MB * MIB)
            c.mock_runtime = True

    def test_caller_gives_the_size_of_a_fresh_vm(self) -> None:
        for how in ("keyword", "register_agent"):
            with tempfile.TemporaryDirectory() as td:
                c = make(td, **({"fresh_vm_mb": 140} if how == "keyword" else {}))
                names = [f"v{i}" for i in range(6)]
                reg(c, names, **({} if how == "keyword" else {"fresh_vm_mb": 140}))
                got = [try_wake(c, a, 0.2)[0] for a in names]   # six first wakes, nothing learned yet
                for a in live(c):
                    hold(c, a, 140 + 16)
                print(f"RESULT fresh size by {how}: {got.count('vm')} of 6 admitted, "
                      f"peak {peak_mb(c):.0f} of {CAP_MB} MiB", file=sys.stderr)
                self.assertEqual(got.count("vm"), 2, how)
                self.assertLessEqual(peak_mb(c), CAP_MB, how)
        with tempfile.TemporaryDirectory() as td:
            c = make(td, fresh_vm_mb=100)
            reg(c, ["a", "b"])
            reg(c, ["big"], fresh_vm_mb=200)
            turn_freeze(c, "a", 164)   # teaches 164
            self.assertEqual(c._expected_bytes(c._agents["b"], True), 164 * MIB, "the larger of given and learned")
            self.assertEqual(c._expected_bytes(c._agents["big"], True), 200 * MIB)
            self.assertEqual(c.summary()["fresh_vm_mb"], 100)

    def test_margin_and_fresh_size_must_be_finite_numbers(self) -> None:
        for name in ("admission_burst_mb", "fresh_vm_mb"):
            for bad in (float("nan"), float("inf"), float("-inf"), -1.0):
                with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError, msg=f"{name}={bad}"):
                    make(td, **{name: bad})
            for good in (0.0, 1e9):
                with tempfile.TemporaryDirectory() as td:
                    make(td, **{name: good})
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            with self.assertRaises(ValueError):
                c.register_agent("a", 1, tier_mb=TIER_MB, fresh_vm_mb=float("nan"))


class ReservationsComeBack(unittest.TestCase):
    def test_subclass_that_replaces_the_freeze(self) -> None:
        class OwnFreeze(FCCoordinator):
            def _freeze_vm(self, rec):  # ends the VM its own way and knows nothing of the reserve
                self._mock_vm_rss_bytes.pop(rec.agent_id, None)
                self._sync_mock_cgroup()

        with tempfile.TemporaryDirectory() as td:
            c = make(td, cls=OwnFreeze)
            names = ["a", "b", "c", "d"]
            reg(c, names)
            for i, a in enumerate(names):
                self.assertEqual(try_wake(c, a)[0], "vm", a)
                hold(c, a, 148 if i == 0 else 120)
                reserved_mb(c)
                c.release_after_turn(a)
                self.assertTrue(reclaim(c, a))
            parked = reserved_mb(c)
            second = [try_wake(c, a, 0.2)[0] for a in names]
            print(f"RESULT own freeze: {parked:.0f} MiB reserved with no VM live, second wakes {second}",
                  file=sys.stderr)
            self.assertEqual(parked, 0, "no VM is live, so nothing may be reserved")
            self.assertGreater(c._agents["b"].frozen_rss_bytes, 0, "the size at the freeze is noted for a subclass too")
            self.assertEqual(second[:2], ["vm", "vm"])

    def test_wake_ended_by_keyboard_interrupt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            reg(c, ["a", "big"])
            turn_freeze(c, "a", 148)
            turn_freeze(c, "big", 350)
            real = c._restore_frozen

            def interrupted(rec):
                real(rec)                      # the VM is there, then the wake is cut
                raise KeyboardInterrupt()

            c._restore_frozen = interrupted
            got, _ = try_wake(c, "a", 0.2)
            c._restore_frozen = real
            rec = c._agents["a"]
            left = reserved_mb(c)
            print(f"RESULT interrupted wake: {got}, {left:.0f} MiB reserved, busy={rec.busy}, "
                  f"errors={c.stats.errors}", file=sys.stderr)
            self.assertEqual(got, "KeyboardInterrupt")
            self.assertEqual((left, rec.busy, rec.state, live(c)), (0, False, VMState.FROZEN, []))
            self.assertNotIn("a", c._mock_vm_rss_bytes, "the VM of the wake that was cut must not stay")
            self.assertEqual(c.stats.errors, 0, "an interrupt is not a failed wake")
            self.assertEqual(try_wake(c, "big", 0.3)[0], "vm", "the empty fleet lets the large VM in again")

    def test_destroy_during_a_wake_leaves_no_vm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            reg(c, ["a", "b"])
            turn_freeze(c, "a", 200)
            turn_freeze(c, "b", 200)
            real = c._restore_frozen

            def destroying(rec):
                if rec.agent_id == "a":
                    t0 = time.monotonic()
                    c.destroy_agent("a")       # the agent is busy with this wake
                    self.assertLess(time.monotonic() - t0, 0.1, "destroy_agent must not wait for a busy VM")
                real(rec)

            c._restore_frozen = destroying
            got_a, _ = try_wake(c, "a", 0.3)
            c._restore_frozen = real
            rec = c._agents["a"]
            got_b, _ = try_wake(c, "b", 0.2)
            for a in live(c):
                hold(c, a, 200 + 16)
            print(f"RESULT destroy in a wake: wake {got_a}, state {rec.state.value}, live {live(c)}, "
                  f"peak {peak_mb(c):.0f} of {CAP_MB} MiB", file=sys.stderr)
            self.assertEqual((got_a, rec.state, rec.busy), ("RuntimeError", VMState.COLD, False))
            self.assertNotIn("a", c._mock_vm_rss_bytes)
            self.assertEqual((got_b, live(c)), ("vm", ["b"]))
            self.assertLessEqual(peak_mb(c), CAP_MB)


class WaitsAndCounters(unittest.TestCase):
    def test_one_budget_and_one_error_type_for_a_wake(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            reg(c, ["hold", "x"])
            turn_freeze(c, "hold", 200)
            turn_freeze(c, "x", 200)
            self.assertEqual(try_wake(c, "hold")[0], "vm")
            rec = c._agents["x"]
            rec.busy = True                    # as while the reaper works on this VM

            def unbusy():
                time.sleep(0.3)
                with c._admit_cond:
                    rec.busy = False
                    c._admit_cond.notify_all()

            threading.Thread(target=unbusy, daemon=True).start()
            got, took = try_wake(c, "x", 0.4)  # 0.3 s busy, then no room
            rec.busy = True
            busy_only, took2 = try_wake(c, "x", 0.1)
            rec.busy = False
            print(f"RESULT one budget: {got} after {took:.2f} s of 0.4 s; busy only: {busy_only} after {took2:.2f} s",
                  file=sys.stderr)
            self.assertEqual((got, busy_only), ("AdmissionTimeoutError", "AdmissionTimeoutError"))
            self.assertLess(took, 0.4 + 0.15, "the waits of one wake share one timeout")

    def test_stop_ends_a_waiting_wake(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            reg(c, ["hold", "x"])
            turn_freeze(c, "hold", 200)
            turn_freeze(c, "x", 200)
            c.start()
            self.assertEqual(try_wake(c, "hold")[0], "vm")
            res: dict = {}
            th = threading.Thread(target=lambda: res.update(x=try_wake(c, "x", 3.0)), daemon=True)
            th.start()
            time.sleep(0.2)
            c.stop()
            th.join(timeout=5)
            self.assertFalse(th.is_alive())
            got, took = res["x"]
            print(f"RESULT stop: the waiting wake ended with {got} after {took:.2f} s of 3.0 s", file=sys.stderr)
            self.assertEqual(got, "AdmissionTimeoutError")
            self.assertLess(took, 1.0)
            self.assertEqual((c._agents["x"].state, c._agents["x"].busy), (VMState.FROZEN, False))

    def test_escape_is_logged_and_counted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td, cap_mb=256)
            reg(c, ["a"])
            turn_freeze(c, "a", 300)           # the stand-in cgroup does not kill
            self.assertEqual(c.summary()["admission_escapes"], 0, "a first wake that fits is no escape")
            with self.assertLogs("copack_agents.fc_coordinator", level="WARNING") as logs:
                self.assertEqual(try_wake(c, "a", 0.2)[0], "vm")   # 316 MiB counted, admission cap 225 MiB
            self.assertEqual(c.summary()["admission_escapes"], 1)
            self.assertTrue(any("above its rule" in line for line in logs.output), logs.output)

    def test_tool_starts_of_live_vms_that_do_not_fit_are_counted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td, cap_mb=1024, inflight_reserve_mb=60)
            names = [f"v{i:02d}" for i in range(16)]
            reg(c, names)
            for a in names:                    # one after the other, each idle before the next asks
                if try_wake(c, a, 0.1)[0] != "vm":
                    break
                hold(c, a, 64)
                c.release_after_turn(a)
            n = len(live(c))
            starts = [try_wake(c, a, 0.1) for a in live(c)]   # every live VM starts a tool
            self.assertTrue(all(g == "vm" and s < 0.05 for g, s in starts), "a live VM is not held back")
            over = c.summary()["margin_overruns"]
            print(f"RESULT live tool starts: {n} live VMs of 64 MiB, {over} starts at which the margins "
                  f"did not fit below 1024 MiB", file=sys.stderr)
            self.assertEqual(n, 13)
            self.assertEqual(over, 13, "13 margins of 16 MiB on 832 MiB are 1,040 MiB: no start fits below the cap")
        with tempfile.TemporaryDirectory() as td:
            c = make(td, fresh_vm_mb=140)      # two live VMs whose margins fit: nothing is counted
            reg(c, ["a", "b"])
            for a in ("a", "b"):
                self.assertEqual(try_wake(c, a)[0], "vm")
                hold(c, a, 150)
                c.release_after_turn(a)
            for a in ("a", "b"):
                self.assertEqual(try_wake(c, a)[0], "vm")
            self.assertEqual(c.summary()["margin_overruns"], 0)


if __name__ == "__main__":
    unittest.main()
