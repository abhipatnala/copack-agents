"""The TMO-style proactive reclaim loop."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from benchmarks import mem_harness as mh
from tests.test_mem_harness_common import MockRun

MIB = 1024 * 1024


def fake_cgroup(root: Path, psi_avg10: float, current_mb: int) -> Path:
    (root / "memory.pressure").write_text(
        f"some avg10={psi_avg10:.2f} avg60=0.00 avg300=0.00 total=0\n"
        f"full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
    (root / "memory.current").write_text(f"{current_mb * MIB}\n")
    return root


class ReclaimTest(unittest.TestCase):
    def test_policy(self) -> None:
        p = mh.ReclaimPolicy(psi_target_avg10=0.1, step_frac=0.005, min_step_mb=1.0)
        self.assertEqual(p.step_bytes(0.0, 4096 * MIB), int(4096 * MIB * 0.005))
        self.assertEqual(p.step_bytes(0.05, 4096 * MIB), int(4096 * MIB * 0.005 * 0.5))
        self.assertEqual(p.step_bytes(0.1, 4096 * MIB), 0)
        self.assertEqual(p.step_bytes(3.0, 4096 * MIB), 0)
        self.assertEqual(p.step_bytes(0.0, 10 * MIB), MIB)  # at least the minimum step
        self.assertEqual(p.step_bytes(0.0, 0), 0)

    def test_step_writes_memory_reclaim(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cg = fake_cgroup(Path(td), 0.0, 4096)
            r = mh.ProactiveReclaimer(cg, mh.ReclaimPolicy())
            self.assertEqual(r.step(), int(4096 * MIB * 0.005))
            self.assertEqual((cg / "memory.reclaim").read_text(), f"{int(4096 * MIB * 0.005)}\n")
            fake_cgroup(cg, 2.5, 4096)
            self.assertEqual(r.step(), 0)
            self.assertEqual(r.columns(), {"reclaim_writes": 1, "reclaim_errors": 0,
                                           "reclaim_asked_mb": round(4096 * 0.005, 1)})

    def test_a_refused_write_is_counted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cg = fake_cgroup(Path(td), 0.0, 4096)
            (cg / "memory.reclaim").mkdir()  # writing a directory fails, as EAGAIN would
            r = mh.ProactiveReclaimer(cg, mh.ReclaimPolicy())
            self.assertEqual(r.step(), 0)
            self.assertEqual(r.errors, 1)

    def test_loop_runs_and_stops(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cg = fake_cgroup(Path(td), 0.0, 1024)
            r = mh.ProactiveReclaimer(cg, mh.ReclaimPolicy(), interval_s=0.01)
            r.start()
            time.sleep(0.2)
            r.stop()
            self.assertGreater(r.writes, 3)

    def test_mock_run_with_reclaim_on(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--proactive-reclaim", "psi", "--reclaim-interval-s", "0.01",
                          modes=("S_swap_golden",)).run_with_swap(96)
            last = run.csv_rows()[-1]
            # The mock cgroup has no files, so the loop runs and asks for nothing.
            self.assertEqual((last["reclaim_mode"], last["reclaim_writes"]), ("psi", "0"))
            self.assertIn("reclaim=psi", run.jsonl("density.jsonl")[0]["cell_extra"])


if __name__ == "__main__":
    unittest.main()
