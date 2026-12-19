"""Admission reserve of FCCoordinator: an admitted VM counts at the size it is expected to reach.

The fault these tests pin down: a VM that was just thawed is small. It grows
back while its tool runs. Admission counted it by what it held at that moment,
with a reserve that ended when the wake ended, so it let in more VMs than the
memory cap holds.

Everything here runs with stand-in VMs and a stand-in cgroup (mock_runtime):
no KVM, no helper binary. A stand-in VM holds what the test tells it to hold.
A fork starts at 64 MiB and a thaw comes back at 85 MiB, as in the mock.

The shape is the one of the run that showed the fault: 6 VMs under a 384 MiB
cap, each about 150 MiB when it works.

Optional environment:
  COPACK_ADMIT_OUT   write the cost numbers of the fleet test to this JSON file
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from copack_agents.active_set import AdmissionTimeoutError  # noqa: E402
from copack_agents.config import CoordinatorConfig, PathsConfig  # noqa: E402
from copack_agents.fc_coordinator import FCCoordinator, VMState  # noqa: E402

MIB = 1024 * 1024
CAP_MB = 384          # memory.max of the stand-in cgroup
ADMIT_FRAC = 0.88     # admission cap: 337.9 MiB
TIER_MB = 672
BURST_MB = 16         # what a stand-in tool adds on top for a moment (the default margin)


def make_coord(td: str, swap_max_mb: int = 0, **kw) -> FCCoordinator:
    """A coordinator over stand-in VMs. Keywords go to FCCoordinator as they are."""
    paths = PathsConfig(
        work_dir=td, snapshots_dir=f"{td}/snaps", sockets_dir=f"{td}/socks", logs_dir=f"{td}/logs",
        golden_dir=f"{td}/golden", kv_dir=f"{td}/kv", diff_ring_path=f"{td}/diff.slot",
        io_gate_path=f"{td}/gate.shm", phase_map_path=f"{td}/phases.json",
    )
    cfg = CoordinatorConfig(
        backend="uffd", cgroup_name="bench_admit_test", memory_max_mb=CAP_MB, swap_max_mb=swap_max_mb,
        high_wm_frac=0.72, admit_cap_frac=ADMIT_FRAC, inflight_reserve_mb=80, cooldown_s=0.05,
        smart_mode=False, enable_io_gate=False, paths=paths,
    )
    coord = FCCoordinator(cfg, mock_runtime=True, **kw)
    coord.build_golden_snapshot(TIER_MB)
    return coord


def hold(coord: FCCoordinator, agent: str, mb: float) -> None:
    """The stand-in VM of this agent now holds mb MiB (the mock adds its own 45 MiB base)."""
    coord.run_guest_cmd(agent, f"TOUCH {mb - 45.0:.1f}")


def freeze(coord: FCCoordinator, agent: str) -> None:
    """Freeze this idle VM, the way the reaper does."""
    rec = coord._agents[agent]
    assert rec.state == VMState.HOT and not rec.busy
    pick = coord._pick_victim_unlocked
    coord._pick_victim_unlocked = lambda emergency: (rec, "freeze")
    try:
        assert coord._reclaim_one_victim(emergency=True)
    finally:
        coord._pick_victim_unlocked = pick
    assert rec.state == VMState.FROZEN


def one_turn_then_freeze(coord: FCCoordinator, agent: str, mb: float) -> None:
    coord.acquire_hot(agent, timeout_s=2.0)
    hold(coord, agent, mb)
    coord.release_after_turn(agent)
    freeze(coord, agent)


def peak_mb(coord: FCCoordinator) -> float:
    return coord.cgroup.snapshot().memory_peak_mb


def three_thawed_vms_grow_back(coord: FCCoordinator) -> tuple[bool, float]:
    """The evidence in one thread, with no race: three VMs of 148 MiB were frozen. Two are
    thawed and busy (85 MiB each). A third wake asks. Then every live VM grows back during
    its tool to what it held, plus 8 MiB of new state, plus a 16 MiB burst.

    Returns (was the third wake admitted, peak of the stand-in cgroup in MiB).
    """
    agents = [f"dev_{i:03d}" for i in range(6)]
    for i, a in enumerate(agents):
        coord.register_agent(a, i + 1, tier_mb=TIER_MB)
    for a in agents[:3]:
        one_turn_then_freeze(coord, a, 148)
    coord.acquire_hot(agents[0], timeout_s=2.0)
    coord.acquire_hot(agents[1], timeout_s=2.0)
    try:
        coord.acquire_hot(agents[2], timeout_s=0.3)
        third = True
    except AdmissionTimeoutError:
        third = False
    for a in agents[:3]:
        if coord._agents[a].state == VMState.HOT:
            hold(coord, a, 148 + 8 + BURST_MB)
    return third, peak_mb(coord)


class AdmissionReserve(unittest.TestCase):
    def test_thawed_vms_that_grow_back_stay_below_the_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord = make_coord(td)  # default arguments
            third, peak = three_thawed_vms_grow_back(coord)
            print(f"RESULT thawed_vms_grow_back: third_wake_admitted={third} peak_mb={peak:.0f} cap_mb={CAP_MB}",
                  file=sys.stderr)
            self.assertLessEqual(peak, CAP_MB, f"the stand-in cgroup peaked at {peak:.0f} MiB under a "
                                               f"{CAP_MB} MiB cap: admission let in a VM it had no room for")
            self.assertFalse(third)
            summ = coord.summary()
            self.assertIs(summ["admission_reserve"], True)
            self.assertEqual(summ["admission_burst_mb"], 16.0)
            self.assertEqual(summ["reserve_waits"], 1, "one wake waited because of the reserve")
            # Largest sum, at the moment the second wake is admitted: the first thawed VM has
            # (148 - 85) to grow back + 16 of margin, the second holds nothing yet: 148 + 16.
            self.assertEqual(summ["peak_reserved_mb"], (148 - 85 + 16) + (148 + 16))

    def test_hold_one_acquire_another_ends_within_its_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord = make_coord(td)
            for i, a in enumerate(("a", "b", "big")):
                coord.register_agent(a, i + 1, tier_mb=TIER_MB)
            one_turn_then_freeze(coord, "a", 200)
            one_turn_then_freeze(coord, "b", 200)

            coord.acquire_hot("a", timeout_s=2.0)  # the caller holds a (85 MiB now, 200 before)
            result: dict = {}

            def second() -> None:
                t0 = time.monotonic()
                try:
                    coord.acquire_hot("b", timeout_s=0.4)
                    result["got"] = "vm"
                except AdmissionTimeoutError:
                    result["got"] = "AdmissionTimeoutError"
                except Exception as exc:  # anything else is a failure of the contract
                    result["got"] = repr(exc)
                result["s"] = time.monotonic() - t0

            th = threading.Thread(target=second, daemon=True)
            th.start()
            th.join(timeout=5.0)
            self.assertFalse(th.is_alive(), "acquire_hot did not end: an endless wait")
            self.assertIn(result["got"], ("vm", "AdmissionTimeoutError"))
            self.assertLess(result["s"], 0.4 + 0.5, "the wait must end within the caller's timeout")
            # Both tools run: each live VM grows back to what it held, plus a burst.
            for a in ("a", "b"):
                if coord._agents[a].state == VMState.HOT:
                    hold(coord, a, 200 + BURST_MB)
            peak = peak_mb(coord)
            print(f"RESULT hold_one_acquire_another: second={result['got']} after_s={result['s']:.2f} "
                  f"peak_mb={peak:.0f} cap_mb={CAP_MB}", file=sys.stderr)
            self.assertLessEqual(peak, CAP_MB, f"both VMs were let in and grew to {peak:.0f} MiB")
            self.assertEqual(result["got"], "AdmissionTimeoutError", "two VMs of 200 MiB do not fit below the cap")
            self.assertFalse(coord._agents["b"].busy, "a wake that was not admitted must not leave the agent busy")

            # Once the first VM is released and frozen, the same wake goes in.
            coord.release_after_turn("a")
            freeze(coord, "a")
            rec, _ = coord.acquire_hot("b", timeout_s=0.4)
            self.assertEqual(rec.state, VMState.HOT)
            coord.release_after_turn("b")
            freeze(coord, "b")

            # The escape for an empty fleet: a VM that alone is larger than the admission cap
            # (350 MiB against 337.9) is still admitted when nothing else is live or reserved.
            one_turn_then_freeze(coord, "big", 350)
            self.assertEqual(coord.live_vm_count(), 0)
            rec, _ = coord.acquire_hot("big", timeout_s=0.4)
            self.assertEqual(rec.state, VMState.HOT)

    def test_reservation_goes_back_at_freeze_failed_wake_and_stop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord = make_coord(td)
            for i, a in enumerate(("a", "b")):
                coord.register_agent(a, i + 1, tier_mb=TIER_MB)
            one_turn_then_freeze(coord, "a", 148)
            one_turn_then_freeze(coord, "b", 148)
            self.assertEqual(coord.reserved_bytes(), 0)

            rec, _ = coord.acquire_hot("a", timeout_s=2.0)          # thawed at 85 MiB, busy
            self.assertEqual(coord.reserved_bytes(), (148 - 85 + 16) * MIB)
            self.assertEqual((rec.reserve_expect_bytes, rec.reserve_margin_bytes), (148 * MIB, 16 * MIB))
            hold(coord, "a", 120)                                   # it grows back: less is left to reserve
            self.assertEqual(coord.reserved_bytes(), (148 - 120 + 16) * MIB)
            coord.release_after_turn("a")                           # the tool is over: the margin goes back
            self.assertEqual(coord.reserved_bytes(), (148 - 120) * MIB)
            hold(coord, "a", 150)                                   # it has reached its size
            self.assertEqual(coord.reserved_bytes(), 0)
            self.assertEqual(rec.reserve_expect_bytes, 148 * MIB, "the expected size stays as a floor until the freeze")
            coord.acquire_hot("a", timeout_s=2.0)                   # a live VM starts a tool: margin only
            self.assertEqual(coord.reserved_bytes(), 16 * MIB)
            coord.release_after_turn("a")

            # Frozen again while it still had something reserved.
            rec_b, _ = coord.acquire_hot("b", timeout_s=2.0)
            coord.release_after_turn("b")
            self.assertEqual(coord.reserved_bytes(), (148 - 85) * MIB)
            freeze(coord, "b")
            self.assertEqual(coord.reserved_bytes(), 0, "a VM that is frozen again gives its reservation back")
            self.assertEqual((rec_b.reserve_expect_bytes, rec_b.reserve_margin_bytes), (0, 0))

            # A wake that fails.
            real_restore = coord._restore_frozen

            def broken(r):
                self.assertGreater(coord.reserved_bytes(), 0)  # reserved while the wake runs
                raise RuntimeError("the VM did not come up")

            coord._restore_frozen = broken
            with self.assertRaises(RuntimeError):
                coord.acquire_hot("b", timeout_s=2.0)
            coord._restore_frozen = real_restore
            self.assertEqual(coord.reserved_bytes(), 0, "a wake that fails gives its reservation back")
            self.assertFalse(rec_b.busy)

            # stop() with VMs live and reserved.
            coord.acquire_hot("b", timeout_s=2.0)
            self.assertGreater(coord.reserved_bytes(), 0)
            coord.stop()
            self.assertEqual(coord.reserved_bytes(), 0, "nothing is reserved after stop()")
            self.assertEqual(coord.summary()["reserved_mb"], 0.0)

    def test_switch_off_brings_the_old_numbers_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord = make_coord(td, admission_reserve=False)
            seen: list[int] = []
            real_restore = coord._restore_frozen

            def watching(rec):
                seen.append(coord._inflight_est_bytes)  # the reserve of the wake in flight
                real_restore(rec)

            coord._restore_frozen = watching
            third, peak = three_thawed_vms_grow_back(coord)
            print(f"RESULT switch_off: third_wake_admitted={third} peak_mb={peak:.0f} cap_mb={CAP_MB}", file=sys.stderr)
            # As before the reserve: the third wake goes in, and three VMs of 172 MiB pass the cap.
            self.assertTrue(third)
            self.assertEqual(peak, 3 * (148 + 8 + BURST_MB))
            # The reserve is the fixed in-flight one (80 MiB here), held for the wake only.
            self.assertEqual(seen, [80 * MIB] * 3)
            self.assertEqual(coord._inflight_est_bytes, 0)
            summ = coord.summary()
            self.assertIs(summ["admission_reserve"], False)
            self.assertEqual((summ["reserve_waits"], summ["peak_reserved_mb"], summ["reserved_mb"]), (0, 0.0, 0.0))
            self.assertTrue(all(r.reserve_expect_bytes == 0 and r.reserve_margin_bytes == 0
                                for r in coord._agents.values()))

        # The margin is a setting too, and the row of a run can say what it was.
        with tempfile.TemporaryDirectory() as td:
            coord = make_coord(td, admission_burst_mb=40.0)
            self.assertEqual(coord.summary()["admission_burst_mb"], 40.0)
            coord.register_agent("a", 1, tier_mb=TIER_MB)
            one_turn_then_freeze(coord, "a", 148)
            coord.acquire_hot("a", timeout_s=2.0)
            self.assertEqual(coord.reserved_bytes(), (148 - 85 + 40) * MIB)
        with self.assertRaises(ValueError):
            with tempfile.TemporaryDirectory() as td:
                make_coord(td, admission_burst_mb=-1.0)

    def test_swap_baseline_path_is_not_gated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord = make_coord(td, swap_max_mb=8192)  # swap, and no reaper started: the plain baseline
            self.assertIs(coord.summary()["admission_reserve"], True)
            agents = [f"s{i}" for i in range(6)]
            for i, a in enumerate(agents):
                coord.register_agent(a, i + 1, tier_mb=TIER_MB)
            t0 = time.monotonic()
            for a in agents:
                coord.acquire_hot(a, timeout_s=0.3)   # never waits, never raises
                hold(coord, a, 172)
            self.assertLess(time.monotonic() - t0, 1.0)
            self.assertEqual(coord.live_vm_count(), 6)
            self.assertGreater(peak_mb(coord), CAP_MB, "the baseline is meant to go past the cap into swap")
            summ = coord.summary()
            self.assertEqual((summ["admit_waits"] if "admit_waits" in summ else coord.stats.admit_waits), 0)
            self.assertEqual((summ["reserve_waits"], summ["peak_reserved_mb"]), (0, 0.0))
            self.assertEqual(coord.reserved_bytes(), 0, "the ungated path reserves nothing")
            for a in agents:
                coord.release_after_turn(a)
                coord.acquire_hot(a, timeout_s=0.3)   # a live VM starts a tool: still nothing reserved
            self.assertEqual(coord.reserved_bytes(), 0)


class AdmissionReserveCost(unittest.TestCase):
    """A fleet of 6 stand-in VMs, 3 turns each, with the reaper running: what the reserve costs."""

    TURNS = 3
    RUNS = 3

    def _fleet(self, **kw) -> dict:
        with tempfile.TemporaryDirectory() as td:
            coord = make_coord(td, **kw)
            # The harness knows how large its sandboxes get (140 MiB). Without the reserve that
            # number went into the fixed in-flight reserve; a first wake still starts from it.
            coord.cfg.inflight_reserve_mb = 140
            agents = [f"dev_{i:03d}" for i in range(6)]
            for i, a in enumerate(agents):
                coord.register_agent(a, i + 1, tier_mb=TIER_MB)
            errors: list[str] = []

            def agent(a: str) -> None:
                try:
                    for turn in range(1, self.TURNS + 1):
                        coord.acquire_hot(a, timeout_s=60.0)
                        size = 140 + 8 * turn
                        time.sleep(0.03)
                        hold(coord, a, size + BURST_MB)   # the tool pages its memory back in, with a burst
                        time.sleep(0.12)
                        hold(coord, a, size)
                        coord.release_after_turn(a, expected_idle_s=0.2)
                        time.sleep(0.15)                  # the agent thinks
                except Exception as exc:
                    errors.append(f"{a}: {exc!r}")

            coord.start()
            t0 = time.monotonic()
            threads = [threading.Thread(target=agent, args=(a,), daemon=True) for a in agents]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=120.0)
            makespan = time.monotonic() - t0
            alive = [th for th in threads if th.is_alive()]
            summ = coord.summary()
            coord.stop()
            return {"peak_mb": peak_mb(coord), "makespan_s": round(makespan, 2), "errors": errors,
                    "threads_left": len(alive), "reserve_waits": summ.get("reserve_waits"),
                    "peak_reserved_mb": summ.get("peak_reserved_mb"), "admit_wait_loops": coord.stats.admit_waits,
                    "freezes": summ["freezes"], "restores": summ["restores"], "peak_live": summ["peak_live_vms"]}

    def test_fleet_of_six_stays_below_the_cap_and_shows_the_cost(self) -> None:
        on = [self._fleet() for _ in range(self.RUNS)]  # default arguments: the reserve is on
        for i, r in enumerate(on):
            print(f"RESULT fleet reserve=on run={i + 1}: {json.dumps(r)}", file=sys.stderr)
        for r in on:
            self.assertEqual((r["errors"], r["threads_left"]), ([], 0))
            self.assertLessEqual(r["peak_mb"], CAP_MB,
                                 f"the fleet peaked at {r['peak_mb']:.0f} MiB under a {CAP_MB} MiB cap")
        off = [self._fleet(admission_reserve=False) for _ in range(self.RUNS)]
        for i, r in enumerate(off):
            print(f"RESULT fleet reserve=off run={i + 1}: {json.dumps(r)}", file=sys.stderr)
        for r in off:
            self.assertEqual((r["errors"], r["threads_left"], r["reserve_waits"]), ([], 0, 0))
        self.assertTrue(all(r["reserve_waits"] > 0 for r in on), "with the reserve on, some wakes wait for it")

        def stat(rows: list[dict], key: str) -> str:
            vals = [float(r[key]) for r in rows]
            return f"{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f} ({min(vals):.2f}-{max(vals):.2f})"

        cost = {arm: {k: stat(rows, k) for k in ("makespan_s", "reserve_waits", "peak_mb", "peak_reserved_mb",
                                                 "freezes", "restores", "peak_live")}
                for arm, rows in (("on", on), ("off", off))}
        print(f"RESULT fleet cost, mean ± sd (min-max) over {self.RUNS} runs: {json.dumps(cost)}", file=sys.stderr)
        out = os.environ.get("COPACK_ADMIT_OUT")
        if out:
            Path(out).write_text(json.dumps({"on": on, "off": off, "cost": cost}, indent=1) + "\n")


if __name__ == "__main__":
    unittest.main()
