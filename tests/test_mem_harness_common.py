"""Shared helpers for the tests/test_mem_harness_*.py files (no tests of its own)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
from pathlib import Path
from typing import Any, Iterator
from unittest import mock

from benchmarks import density_stress

FAKE_ENV = {"COPACK_PROVENANCE_FAKE": "1", "COPACK_EXPERIMENT_ID": "DRY"}
# Digit runs that the leak rule must refuse are built here from short parts, so
# that no line of a test file holds a value that looks like an account number.
D12 = "".join(str(i % 10) for i in range(1, 13))  # twelve digits
GROUPED = "-".join((D12[0:4], D12[4:8], D12[8:12]))
TEST_COMMIT = "df43d56833c6888fa08ed88415686c9242996a54"


@contextlib.contextmanager
def env(**values: str | None) -> Iterator[None]:
    """Set (or with None, unset) environment variables for the block."""
    old = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class MockRun:
    """One mock-runtime run of density_stress.main in a scratch folder."""

    def __init__(self, tmp: str, *extra: str, modes: tuple[str, ...] = ("V2_uffd_noswap",),
                 max_vms: int = 16, memory_max_mb: int = 512, workload: str = "calib_c") -> None:
        self.tmp = Path(tmp)
        self.csv_path = self.tmp / "out" / "density.csv"
        self.runs_dir = self.tmp / "runs"
        self.argv = [
            "--runtime", "mock", "--workload", workload, "--modes", *modes,
            "--max-vms", str(max_vms), "--memory-max-mb", str(memory_max_mb),
            "--work-dir", str(self.tmp / "work"), "--nvme-mount", str(self.tmp),
            "--out-csv", str(self.csv_path), "--runs-dir", str(self.runs_dir), *extra,
        ]
        self.stdout = ""
        self.rc = -1

    def run(self, **env_values: str | None) -> "MockRun":
        buf = io.StringIO()
        # The harness reads its commit from the environment, as on a kit's tree with
        # no .git, so a test does not depend on the state of this worktree.
        base = {**FAKE_ENV, "COPACK_RAW_DIR": str(self.tmp / "raw"),
                "COPACK_COMMIT": TEST_COMMIT, "COPACK_PATCH_SHA": ""}
        with env(**{**base, **env_values}), contextlib.redirect_stdout(buf), \
                mock.patch.object(density_stress, "REPO_DIR", self.tmp / "no-git"):
            self.rc = density_stress.main(self.argv)
        self.stdout = buf.getvalue()
        return self

    def run_with_swap(self, swap_gb: int, **env_values: str | None) -> "MockRun":
        self.argv += ["--swap-gb", str(swap_gb)]
        return self.run(**env_values)

    def csv_header(self) -> list[str]:
        with self.csv_path.open(newline="", encoding="utf-8") as f:
            return next(csv.reader(f))

    def csv_rows(self) -> list[dict[str, str]]:
        with self.csv_path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def jsonl(self, name: str) -> list[dict[str, Any]]:
        path = self.runs_dir / "DRY" / name
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def raw_files(self) -> list[Path]:
        root = self.tmp / "raw" / "runs" / "DRY"
        return sorted(root.iterdir()) if root.exists() else []

    def summary(self) -> list[dict[str, Any]]:
        return json.loads(self.csv_path.with_suffix(".summary.json").read_text(encoding="utf-8"))
