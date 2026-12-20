"""Teardown and rebuild (mock runtime)."""

from __future__ import annotations

import tempfile
import unittest

from tests.test_mem_harness_modes import run_mode


class TeardownTest(unittest.TestCase):
    def test_teardown_rebuilds_and_the_ledger_follows(self) -> None:
        for workload in ("calib_c", "py314"):
            with self.subTest(workload=workload), tempfile.TemporaryDirectory() as td:
                run = run_mode(td, "V2_teardown_noswap", workload)
                last = run.csv_rows()[-1]
                self.assertEqual(last["park_style"], "teardown")
                self.assertGreater(int(last["rebuilds"]), 0)
                self.assertEqual(int(last["rebuilds"]), int(last["thaws"]))
                # Nothing is written when a VM is torn down.
                self.assertEqual(last["ssd_mb_per_freeze"], "0.0")
                self.assertEqual(last["parked_alive"], "0")
                self.assertEqual(last["status"], "CAP_OK:48/48")


if __name__ == "__main__":
    unittest.main()
