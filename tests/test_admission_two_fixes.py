"""Admission reserve: a VM that gets smaller and grows back, and a destroy with a second wake.

Each test builds one case that passed the cap, lost a busy mark, waited without end or
left a VM behind, with stand-in VMs and a stand-in cgroup (mock_runtime).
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

from test_admission_last_step import (  # noqa: E402
    CAP_MB, MIB, TIER_MB, hold, live, make, peak_mb, reclaim, reg, reserved_mb, try_wake, turn_freeze,
)

from copack_agents.fc_coordinator import FCCoordinator, VMState  # noqa: E402


class SlowFork(FCCoordinator):
    """A fork that takes 0.3 s, so that another call can run in the middle of a wake."""

    def _fork_from_golden(self, rec):
        time.sleep(0.3)
        super()._fork_from_golden(rec)


class SmallerAndBackAgain(unittest.TestCase):
    def test_live_vm_that_shrinks_and_grows_back_stays_in_the_sum(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td, fresh_vm_mb=200)
            reg(c, ["a", "b"])
            self.assertEqual(try_wake(c, "a")[0], "vm")
            hold(c, "a", 200)
            c.release_after_turn("a")
            self.assertEqual(reserved_mb(c), 0)        # a has reached its size, and the sum was read
            hold(c, "a", 100)                          # it gets smaller while it is idle
            kept = reserved_mb(c)
            second, _ = try_wake(c, "b", 0.2)
            hold(c, "a", 200)                          # and grows back to the size it had, no burst
            for x in live(c):
                if x != "a":
                    hold(c, x, 200)
            print(f"RESULT shrink and grow back: {kept:.0f} MiB reserved for the VM at 100 of 200, "
                  f"second wake {second}, peak {peak_mb(c):.0f} of {CAP_MB} MiB", file=sys.stderr)
            self.assertEqual(kept, 100, "a VM below a size it has reached still counts at that size")
            self.assertEqual(second, "AdmissionTimeoutError")
            self.assertLessEqual(peak_mb(c), CAP_MB)

    def test_thawed_vms_that_shrink_while_idle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            reg(c, ["a", "b", "c"])
            for x in ("a", "b", "c"):
                turn_freeze(c, x, 148)
            for x in ("a", "b"):
                self.assertEqual(try_wake(c, x)[0], "vm")
                hold(c, x, 148)
                c.release_after_turn(x)
            reserved_mb(c)
            for x in ("a", "b"):
                hold(c, x, 85)                         # both fall to 85 while idle
            third, _ = try_wake(c, "c", 0.2)
            for x in ("a", "b"):
                self.assertEqual(try_wake(c, x)[0], "vm")
            for x in live(c):
                hold(c, x, 148)                        # all grow back, no burst
            print(f"RESULT two thawed VMs fall to 85: third wake {third}, peak {peak_mb(c):.0f} of {CAP_MB} MiB",
                  file=sys.stderr)
            self.assertEqual(third, "AdmissionTimeoutError")
            self.assertLessEqual(peak_mb(c), CAP_MB)

    def test_freeze_does_not_lower_the_record_of_a_vm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            names = ["a", "b", "c"]
            reg(c, names)
            for x in names:
                turn_freeze(c, x, 148)
            for x in names:
                self.assertEqual(try_wake(c, x)[0], "vm")
                hold(c, x, 148)                        # it reaches its size
                reserved_mb(c)                         # the sum is read, as the reaper reads it
                hold(c, x, 85)                         # its tool ends at 85
                c.release_after_turn(x)
                self.assertTrue(reclaim(c, x))         # and it is frozen at 85
            sizes = [c._agents[x].frozen_rss_bytes / MIB for x in names]
            got = [try_wake(c, x, 0.2)[0] for x in names]
            for x in live(c):
                hold(c, x, 148 + 16)
            print(f"RESULT freeze at 85 after 148: recorded {sizes} MiB, {got.count('vm')} of 3 thawed together, "
                  f"peak {peak_mb(c):.0f} of {CAP_MB} MiB", file=sys.stderr)
            self.assertEqual(sizes, [148.0] * 3, "a freeze must not lower the size recorded for this VM")
            self.assertEqual(got.count("vm"), 2)
            self.assertLessEqual(peak_mb(c), CAP_MB)


class DestroyStopAndTimeout(unittest.TestCase):
    def test_destroy_in_a_wake_then_a_second_wake_at_once(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td, cls=SlowFork, fresh_vm_mb=148)
            reg(c, ["a", "b", "c"])
            self.assertEqual(try_wake(c, "b")[0], "vm")
            hold(c, "b", 148)
            c.release_after_turn("b")
            reserved_mb(c)
            res: dict = {}

            def wake(tag: str, agent: str) -> None:
                res[tag] = try_wake(c, agent, 3.0)[0]

            t1 = threading.Thread(target=wake, args=("first", "a"))
            t1.start()
            time.sleep(0.1)
            c.destroy_agent("a")                       # the first wake of a is in its fork
            busy_after_destroy = c._agents["a"].busy
            t2 = threading.Thread(target=wake, args=("second", "a"))
            t2.start()
            t1.join(5)
            t3 = threading.Thread(target=wake, args=("third", "c"))
            t3.start()
            t2.join(5)
            t3.join(5)
            rec = c._agents["a"]
            for x in live(c):
                hold(c, x, 148 + 16 if x != "b" else 148)
            print(f"RESULT destroy in a wake, second wake at once: {res}, a busy={rec.busy}, live {live(c)}, "
                  f"peak {peak_mb(c):.0f} of {CAP_MB} MiB", file=sys.stderr)
            self.assertTrue(busy_after_destroy, "the busy mark is the wake's until it ends")
            self.assertEqual((res["first"], res["second"]), ("RuntimeError", "vm"))
            self.assertTrue(rec.busy, "the caller that holds the VM keeps its busy mark")
            self.assertGreater(rec.reserve_expect_bytes + rec.reserve_margin_bytes, 0, "and its VM keeps its reservation")
            self.assertEqual(res["third"], "AdmissionTimeoutError")
            self.assertLessEqual(peak_mb(c), CAP_MB)

    def test_stop_during_a_fork_leaves_no_vm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td, cls=SlowFork, fresh_vm_mb=148)
            reg(c, ["a"])
            c.start()
            res: dict = {}
            t1 = threading.Thread(target=lambda: res.update(a=try_wake(c, "a", 3.0)[0]))
            t1.start()
            time.sleep(0.1)
            c.stop()
            t1.join(5)
            rec = c._agents["a"]
            print(f"RESULT stop during a fork: wake {res.get('a')}, state {rec.state.value}, live {live(c)}, "
                  f"stand-in memory {sorted(c._mock_vm_rss_bytes)}", file=sys.stderr)
            self.assertEqual(res.get("a"), "RuntimeError")
            self.assertEqual((live(c), sorted(c._mock_vm_rss_bytes), rec.busy, reserved_mb(c)), ([], [], False, 0))
            # A wake that starts after the stop is not such a wake.
            c.start()
            self.assertEqual(try_wake(c, "a", 3.0)[0], "vm")
            c.stop()

    def test_timeout_that_is_not_a_finite_number_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            reg(c, ["a"])
            c._agents["a"].busy = True                 # a wait on NaN would never end here
            for bad in (float("nan"), float("inf"), float("-inf")):
                t0 = time.monotonic()
                with self.assertRaises(ValueError, msg=str(bad)):
                    c.acquire_hot("a", timeout_s=bad)
                self.assertLess(time.monotonic() - t0, 0.5)
            self.assertTrue(c._agents["a"].busy, "a refused call changes nothing")
            c._agents["a"].busy = False
            self.assertEqual(try_wake(c, "a", 0.0)[0], "vm")


class WhatTheCountersSay(unittest.TestCase):
    def test_margin_overruns_is_zero_while_the_margins_fit_below_the_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            cap_bytes = int(c.cgroup.memory_max_bytes * c.cfg.admit_cap_frac)
            y_mb = (cap_bytes - 150 * MIB - 16 * MIB) / MIB   # the sum at admission equals the admission cap
            c.register_agent("x", 1, tier_mb=TIER_MB, fresh_vm_mb=150)
            c.register_agent("y", 2, tier_mb=TIER_MB, fresh_vm_mb=y_mb)
            for x, mb in (("x", 150), ("y", y_mb)):
                self.assertEqual(try_wake(c, x)[0], "vm")
                hold(c, x, mb)
                c.release_after_turn(x)
                reserved_mb(c)
            self.assertEqual([try_wake(c, "x")[0], try_wake(c, "y")[0]], ["vm", "vm"])   # two tool starts together
            hold(c, "x", 150 + 16)
            hold(c, "y", y_mb + 16)
            s = c.summary()
            print(f"RESULT two live VMs, 32 MiB of margins in a gap of 46 MiB: peak {peak_mb(c):.1f} of {CAP_MB} MiB, "
                  f"margin_overruns={s['margin_overruns']}", file=sys.stderr)
            self.assertLessEqual(peak_mb(c), CAP_MB)
            self.assertEqual(s["margin_overruns"], 0, "the margins fit below the cap, so nothing is counted")
            self.assertIs(s["admission_gated"], True)

    def test_summary_says_when_admission_was_not_gated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c = make(td)
            c.cfg.swap_max_mb = 1024                   # the plain swap baseline: swap on, no reaper
            self.assertIs(c.summary()["admission_gated"], False)


if __name__ == "__main__":
    unittest.main()
