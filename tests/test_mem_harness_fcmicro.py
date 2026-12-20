"""fc_micro_bench.py: contract rows and the file-descriptor limit. The bench itself needs KVM,
so its two run functions are replaced by stand-ins that return recorded-looking results."""

from __future__ import annotations

import json
import resource
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from benchmarks import fc_micro_bench
from tests.test_mem_harness_common import TEST_COMMIT, env


def fake_integrity(backend: str, smart: bool, paths: object, cycles: int = 25) -> dict[str, object]:
    return {"backend": backend, "smart_mode": smart, "cycles": cycles, "passed": True,
            "final_verify": "OK 131072 81575 42", "wake_p50_ms": 56.2, "avg_diff_mb": 516.87}


def fake_rng(backend: str, paths: object) -> dict[str, object]:
    return {"backend": backend, "rng_a": "RNG " + "ab" * 16, "rng_b": "RNG " + "cd" * 16, "rng_unique": True}


class FcMicroRowsTest(unittest.TestCase):
    def run_bench(self, td: str, *extra: str) -> list[dict[str, object]]:
        out = Path(td) / "fc_micro.json"
        argv = ["--out", str(out), "--runs-dir", str(Path(td) / "runs"), "--cycles", "3", *extra]
        with mock.patch.object(fc_micro_bench, "run_25_cycle_integrity", fake_integrity), \
                mock.patch.object(fc_micro_bench, "run_rng_uniqueness", fake_rng), \
                mock.patch.object(fc_micro_bench, "REPO_DIR", Path(td) / "no-git"), \
                env(COPACK_PROVENANCE_FAKE="1", COPACK_EXPERIMENT_ID="DRY", COPACK_LEAK_PATTERNS_FILE=None,
                    COPACK_COMMIT=TEST_COMMIT, COPACK_PATCH_SHA="", COPACK_RAW_DIR=str(Path(td) / "raw")):
            self.assertEqual(fc_micro_bench.main(argv), 0)
        self.assertEqual(len(json.loads(out.read_text())["integrity"]), 3)
        path = Path(td) / "runs" / "DRY" / "fc_micro.jsonl"
        return [json.loads(x) for x in path.read_text().splitlines()]

    def test_one_row_per_result(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rows = self.run_bench(td)
            self.assertEqual(len(rows), 5)
            self.assertEqual({r["harness"] for r in rows}, {"fc_micro"})
            self.assertEqual([r["cell_extra"].split(";")[1] for r in rows],
                             ["cycles=3"] * 5)
            self.assertIn("kind=integrity", rows[0]["cell_extra"])
            self.assertIn("kind=rng", rows[4]["cell_extra"])
            # A size in the rows file is a whole number of KiB; the report file keeps MiB.
            self.assertEqual(rows[1]["avg_diff_kb"], round(516.87 * 1024))
            self.assertEqual(rows[1]["size_unit"], "KiB")
            self.assertFalse([k for r in rows for k in r if k.endswith("_mb")])
            report = json.loads((Path(td) / "fc_micro.json").read_text())
            self.assertEqual(report["integrity"][1]["avg_diff_mb"], 516.87)
            self.assertEqual(rows[0]["fc_version"], "0.0.0-test")

    def test_fd_limit(self) -> None:
        saved = resource.getrlimit(resource.RLIMIT_NOFILE)
        try:
            with tempfile.TemporaryDirectory() as td:
                rows = self.run_bench(td, "--fd-limit", "4096")
                self.assertIn("fd_limit=4096", rows[0]["cell_extra"])
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, saved)

    def test_no_runs_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "fc_micro.json"
            with mock.patch.object(fc_micro_bench, "run_25_cycle_integrity", fake_integrity), \
                    mock.patch.object(fc_micro_bench, "run_rng_uniqueness", fake_rng):
                fc_micro_bench.main(["--out", str(out), "--runs-dir", ""])
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["fc_micro.json"])


if __name__ == "__main__":
    unittest.main()
