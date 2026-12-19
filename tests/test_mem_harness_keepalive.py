"""The Ambar-style keep-alive delta (mock runtime)."""

from __future__ import annotations

import tempfile
import unittest

from tests.test_mem_harness_modes import GUEST_MB, run_mode


class KeepAliveTest(unittest.TestCase):
    def test_keepalive_keeps_the_process_and_wakes_by_resume(self) -> None:
        # A parked VM keeps its dirty pages (no swap), so 48 need a larger cap than CoPack's.
        for workload in ("calib_c", "py314"):
            with self.subTest(workload=workload), tempfile.TemporaryDirectory() as td:
                run = run_mode(td, "V2_keepalive_noswap", workload, memory_max_mb=4096)
                last = run.csv_rows()[-1]
                self.assertEqual(last["status"], "CAP_OK:48/48")
                self.assertEqual(last["park_style"], "keepalive")
                # A parked VM keeps its process: it is in parked_alive only.
                self.assertGreater(int(last["parked_alive"]), 0)
                self.assertEqual(last["frozen_vms"], "0")
                # The three counts do not overlap and add up to the VMs launched.
                self.assertEqual(int(last["live_vms"]) + int(last["parked_alive"]), 48)
                self.assertLessEqual(float(last["ram_peak_mb"]), 4096 * 0.88 + 1)
                self.assertGreater(int(last["freezes"]), 0)
                self.assertGreater(int(last["thaws"]), 0)
                # Only the dirty pages are written, never the whole guest.
                self.assertLess(float(last["ssd_mb_per_freeze"]), float(GUEST_MB))
                self.assertEqual(last["sweep_ok"], "48")


if __name__ == "__main__":
    unittest.main()
