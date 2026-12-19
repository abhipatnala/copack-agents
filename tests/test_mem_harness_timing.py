"""Resident and frozen counts, the wake split, freeze cost and SSD bytes per freeze."""

from __future__ import annotations

import tempfile
import unittest

from benchmarks import mem_harness as mh
from tests.test_mem_harness_common import MockRun


class StepTimesTest(unittest.TestCase):
    def test_columns(self) -> None:
        t = mh.StepTimes()
        for ms in (10.0, 20.0, 30.0):
            t.add("fork", ms)
        t.add("thaw", 5.0)
        t.add_freeze(100.0, 40 * 1024 * 1024)
        t.add_freeze(300.0, 20 * 1024 * 1024)
        c = t.columns()
        self.assertEqual(list(c), mh.STEP_COLUMNS)
        self.assertEqual((c["forks"], c["thaws"], c["freezes"]), (3, 1, 2))
        self.assertEqual((c["fork_p50_ms"], c["fork_p95_ms"]), (20.0, 30.0))
        self.assertEqual(c["ssd_mb_per_freeze"], 30.0)
        self.assertEqual(c["freeze_mb_s"], 150.0)  # 60 MiB in 0.4 s

    def test_empty(self) -> None:
        c = mh.StepTimes().columns()
        self.assertEqual(c["freezes"], 0)
        self.assertEqual(c["ssd_mb_per_freeze"], 0.0)
        self.assertEqual(c["freeze_mb_s"], 0.0)

    def test_step_columns_are_in_the_csv_list(self) -> None:
        start = mh.DENSITY_NEW_COLUMNS.index(mh.STEP_COLUMNS[0])
        self.assertEqual(mh.DENSITY_NEW_COLUMNS[start:start + len(mh.STEP_COLUMNS)], mh.STEP_COLUMNS)


class MockTimingTest(unittest.TestCase):
    def test_copack_run_reports_the_split(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--verify-sweep", "full", max_vms=48).run()
            last = run.csv_rows()[-1]
            summ = run.summary()[0]["coordinator_summary"]
            self.assertEqual(int(last["forks"]), 48)
            self.assertEqual(int(last["freezes"]), summ["freezes"])
            self.assertEqual(int(last["thaws"]), summ["restores"])
            self.assertGreater(int(last["freezes"]), 0)
            self.assertGreater(float(last["ssd_mb_per_freeze"]), 0.0)
            # The row reads its VM counts before its samples and its freeze count after
            # them. On a busy host a freeze can land between the two, so the row's count
            # of parked VMs can be one freeze behind the summary's.
            self.assertLessEqual(int(last["frozen_vms"]), summ["frozen_vms"])
            self.assertEqual(int(last["peak_live_vms"]), summ["peak_live_vms"])
            self.assertEqual(int(last["frozen_vms"]) + int(last["live_vms"]), 48)
            row = run.jsonl("density.jsonl")[0]
            for name in mh.STEP_COLUMNS:
                self.assertIn(name, row)

    def test_baseline_run_has_launches_and_no_freezes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("S1_swap_8g_golden",), max_vms=32).run()
            last = run.csv_rows()[-1]
            self.assertEqual(int(last["forks"]), 32)
            self.assertEqual((last["thaws"], last["freezes"], last["frozen_vms"]), ("0", "0", "0"))
            self.assertEqual(last["peak_live_vms"], "32")
            # A mock re-wake takes microseconds, so the column rounds to 0.0; it must still be there.
            self.assertGreaterEqual(float(last["rewake_verify_p95_ms"]), 0.0)
            self.assertEqual(last["admit_wait_p95_ms"], "0.0")


if __name__ == "__main__":
    unittest.main()
