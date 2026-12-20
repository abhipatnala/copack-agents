"""The stock Firecracker Full snapshot + exit baseline, and the mode names that
the keep-alive and teardown styles share (tests/test_mem_harness_keepalive.py, _teardown.py).

The mock runtime proves the harness logic: mode names, rows, the ledger and the
counts. What the modes cost in memory and time needs Firecracker on KVM.
"""

from __future__ import annotations

import tempfile
import unittest

from benchmarks import mem_modes
from tests.test_mem_harness_common import MockRun

GUEST_MB = 672


class ModeNameTest(unittest.TestCase):
    def test_styles_and_backends(self) -> None:
        expect = {
            "V2_uffd_noswap": ("copack", "uffd"),
            "V2_smart_uffd_noswap": ("copack", "uffd"),
            "V2_file_noswap": ("copack", "file"),
            "V2_fullsnap_noswap": ("fullsnap", "file"),
            "V2_keepalive_noswap": ("keepalive", "file"),
            "V2_teardown_noswap": ("teardown", "uffd"),
        }
        for mode, (style, backend) in expect.items():
            self.assertEqual(mem_modes.snapshot_style(mode), style, mode)
            self.assertEqual(mem_modes.mode_backend(mode), backend, mode)

    def test_unknown_style_is_refused(self) -> None:
        from copack_agents.config import CoordinatorConfig
        with self.assertRaises(ValueError):
            mem_modes.HarnessCoordinator(CoordinatorConfig(), mock_runtime=True, style="balloon")


def run_mode(td: str, mode: str, workload: str = "calib_c", max_vms: int = 48,
             memory_max_mb: int = 512) -> MockRun:
    return MockRun(td, "--verify-sweep", "full", modes=(mode,), max_vms=max_vms, workload=workload,
                   memory_max_mb=memory_max_mb).run()


class MockModesTest(unittest.TestCase):
    def test_fullsnap_writes_all_guest_memory_per_freeze(self) -> None:
        for workload in ("calib_c", "py314"):
            with self.subTest(workload=workload), tempfile.TemporaryDirectory() as td:
                run = run_mode(td, "V2_fullsnap_noswap", workload)
                last = run.csv_rows()[-1]
                self.assertEqual(last["status"], "CAP_OK:48/48")
                self.assertEqual(last["park_style"], "fullsnap")
                self.assertGreater(int(last["freezes"]), 0)
                self.assertEqual(float(last["ssd_mb_per_freeze"]), float(GUEST_MB))
                self.assertEqual(last["parked_alive"], "0")
                self.assertGreater(int(last["thaws"]), 0)

    def test_copack_and_baseline_rows_name_their_style(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(run_mode(td, "V2_uffd_noswap", max_vms=16).csv_rows()[-1]["park_style"], "copack")
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(run_mode(td, "S0_noswap_golden", max_vms=16).csv_rows()[-1]["park_style"], "live")


if __name__ == "__main__":
    unittest.main()
