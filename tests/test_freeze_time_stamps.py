"""Time stamps of a freeze: the kill of the VM, the durable commit, and the bytes in the slot at each.

The coordinator's own freeze runs against tests/fake_firecracker.py and the real merge_diff.
Today's order is "kill first": the VM is ended, and its state becomes durable later. So the
time between the two stamps is a window in which the state is in the diff slot alone.
Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
A missing binary is a failure, not a skip.
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import PAGE, SCRATCH, image, require_binaries, short_link  # noqa: E402
from test_freeze_crash_safe import AGENT, new_snapshot  # noqa: E402
from test_resume_vm_keyword import N, Fixture, loads_in, requests_in, resumes_in  # noqa: E402

from copack_agents.fc_coordinator import VMState  # noqa: E402

GEN1 = [(2, [5, 6])]             # what the fixture's snapshot holds
GEN2 = GEN1 + [(3, [6, 7])]      # after a freeze in which the fake VM dirtied pages 6 and 7


def tearDownModule() -> None:
    SCRATCH.finish()


def running_vm(d: Path, short: Path) -> Fixture:
    """A live VM (the fake) that was restored from generation 1 and will dirty pages 6 and 7."""
    fx = Fixture(d, short, dirty="3:6,7")
    fx.coord._restore_frozen(fx.rec)
    fx.rec.state = VMState.HOT
    return fx


def freeze_by_reaper(fx: Fixture) -> tuple[bool, int, int]:
    """The reaper's freeze of this VM. Returns (it worked, time before, time after) on the freeze's clock."""
    coord, rec = fx.coord, fx.rec
    coord._pick_victim_unlocked = lambda emergency: (rec, "freeze")
    before = time.monotonic_ns()
    ok = coord._reclaim_one_victim(emergency=True)
    return ok, before, time.monotonic_ns()


class FreezeTimeStamps(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def test_kill_first_order_has_a_window_above_zero(self) -> None:
        with SCRATCH.case("stamps_window") as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                vm = rec.fc_proc
                ok, before, after = freeze_by_reaper(fx)
                self.assertTrue(ok)
                self.assertIsNotNone(vm.poll(), "the freeze ended the VM process")
                self.assertEqual(len(coord.freeze_timings), 1)
                t = coord.freeze_timings[0]
                print(f"RESULT freeze, kill first: window {t['loss_window_ms']:.3f} ms, exact={t['durable_exact']}, "
                      f"slot {t['slot_bytes_at_kill']} bytes at the kill and {t['slot_bytes_at_durable']} at the commit",
                      file=sys.stderr)
                self.assertEqual((t["agent_id"], t["gen"], t["order"], t["committed"]), (AGENT, 2, "kill_first", True))
                self.assertTrue(t["durable_exact"], "the stamp of the commit is merge_diff's own")
                self.assertTrue(before <= t["kill_mono_ns"] < t["durable_mono_ns"] <= after,
                                "the kill comes before the durable commit, and both lie inside the freeze")
                self.assertGreater(t["loss_window_ms"], 0, "kill first: the state is at risk for a time above 0")
                self.assertAlmostEqual(t["loss_window_ms"], (t["durable_mono_ns"] - t["kill_mono_ns"]) / 1e6)
                # The slot holds the two dirty pages at the kill, and still holds them when the commit is durable.
                self.assertGreaterEqual(t["slot_bytes_at_kill"], 2 * PAGE)
                self.assertGreaterEqual(t["slot_bytes_at_durable"], 2 * PAGE)
                self.assertEqual((rec.freeze_kill_ns, rec.freeze_durable_ns, rec.freeze_durable_exact),
                                 (t["kill_mono_ns"], t["durable_mono_ns"], True))
                self.assertEqual((rec.freeze_slot_bytes_at_kill, rec.freeze_slot_bytes_at_durable),
                                 (t["slot_bytes_at_kill"], t["slot_bytes_at_durable"]))
                row = coord.loss_window_summary()
                self.assertEqual((row["freeze_order"], row["freezes_timed"], row["freezes_not_committed"]), ("kill_first", 1, 0))
                self.assertEqual((row["loss_window_ms_p50"], row["loss_window_ms_p95"], row["loss_window_ms_max"]),
                                 (t["loss_window_ms"],) * 3)
                # The calls that the fake VM got, in order, and a wake after the freeze: a plain load again.
                self.assertEqual([(m, p) for m, p, _ in requests_in(fx.log)],
                                 [("PUT", "/snapshot/load"), ("PATCH", "/vm"), ("PUT", "/snapshot/create")])
                coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertEqual(([b["resume_vm"] for b in loads_in(fx.log)], resumes_in(fx.log)), ([True, True], 0))
                self.assertEqual(fx.out.read_bytes(), image(N, 1, GEN2), "the wake is on the generation of the freeze")
            finally:
                fx.close()

    def test_freeze_that_fails_between_the_kill_and_the_commit(self) -> None:
        with SCRATCH.case("stamps_failed") as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                bad = d / "failing_merge.sh"
                bad.write_text('#!/bin/sh\necho "disk on fire" >&2\nexit 1\n')
                bad.chmod(0o755)
                good, coord.merge_bin = coord.merge_bin, str(bad)
                ok, before, after = freeze_by_reaper(fx)
                coord.merge_bin = good
                self.assertFalse(ok)
                self.assertEqual(len(coord.freeze_timings), 1, "a freeze that killed its VM leaves an entry")
                t = coord.freeze_timings[0]
                print(f"RESULT freeze that did not commit: kill stamp set={t['kill_mono_ns'] > 0}, "
                      f"durable={t['durable_mono_ns']}, window={t['loss_window_ms']}, committed={t['committed']}",
                      file=sys.stderr)
                self.assertTrue(before <= t["kill_mono_ns"] <= after)
                self.assertEqual((t["committed"], t["durable_mono_ns"], t["loss_window_ms"], t["slot_bytes_at_durable"]),
                                 (False, 0, None, 0), "no commit, so no durable stamp and no window")
                self.assertGreaterEqual(t["slot_bytes_at_kill"], 2 * PAGE)
                self.assertEqual((rec.freeze_kill_ns, rec.freeze_durable_ns), (t["kill_mono_ns"], 0))
                row = coord.loss_window_summary()
                self.assertEqual((row["freezes_timed"], row["freezes_not_committed"], row["loss_window_ms_p50"]), (1, 1, None))
                # The state of that turn is lost, and the wake says so.
                got, _ = coord.acquire_hot(AGENT, timeout_s=20.0)
                self.assertTrue(got.woke_from_rollback)
                self.assertEqual(fx.out.read_bytes(), image(N, 1, GEN1))
                self.assertEqual(resumes_in(fx.log), 0)
            finally:
                fx.close()

    def test_commit_that_only_a_recovery_finds_has_a_late_stamp(self) -> None:
        with SCRATCH.case("stamps_late") as d, short_link(d) as short:
            fx = running_vm(d, short)
            coord, rec = fx.coord, fx.rec
            try:
                # A merge that does all its work and then ends with exit code 1. Recovery runs untouched.
                wrapper = d / "merge_then_fail.sh"
                wrapper.write_text(
                    '#!/bin/sh\n'
                    f'for a in "$@"; do [ "$a" = "--recover" ] && exec "{coord.merge_bin}" "$@"; done\n'
                    f'"{coord.merge_bin}" "$@" > /dev/null\n'
                    'exit 1\n')
                wrapper.chmod(0o755)
                coord.merge_bin = str(wrapper)
                ok, before, after = freeze_by_reaper(fx)
                self.assertTrue(ok, "the generation is on disk, so the freeze counts")
                t = coord.freeze_timings[0]
                print(f"RESULT commit found by recovery: window {t['loss_window_ms']:.3f} ms, exact={t['durable_exact']}",
                      file=sys.stderr)
                self.assertEqual((t["committed"], t["durable_exact"], t["gen"]), (True, False, 2))
                self.assertTrue(before <= t["kill_mono_ns"] < t["durable_mono_ns"] <= after)
                self.assertGreater(t["loss_window_ms"], 0)
            finally:
                fx.close()

    def test_stand_in_freeze_leaves_no_entry(self) -> None:
        with SCRATCH.case("stamps_mock") as d:
            coord, rec, golden, vm0 = new_snapshot(d, N)       # mock_runtime: no VM is killed
            coord.acquire_hot(AGENT, timeout_s=5.0)
            coord.release_after_turn(AGENT)
            coord._pick_victim_unlocked = lambda emergency: (rec, "freeze")
            self.assertTrue(coord._reclaim_one_victim(emergency=True))
            self.assertEqual((len(coord.freeze_timings), rec.freeze_kill_ns), (0, 0))
            self.assertEqual(coord.loss_window_summary()["freezes_timed"], 0)


if __name__ == "__main__":
    unittest.main()
