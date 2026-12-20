"""The checker that reads the rows of a pathfinder run and says PASS or FAIL."""

from __future__ import annotations

import contextlib
import csv
import io
import unittest
from pathlib import Path

import benchmarks.fc_pathfinder_check as chk
import benchmarks.real_agent_stress as ras

from test_harness_fc_support import StubLLM, env, fake_pytest, main_env, make_repos, short_tmpdir


def mock_rows(td: Path) -> Path:
    """Rows of a mock run against the stub endpoint, labelled as the pathfinder labels them."""
    make_repos(td / "repos")
    out = td / "results" / "rows.csv"  # the raw folder must be outside the results folder
    with StubLLM() as llm, main_env(td), env(COPACK_PARENT_CGROUP="copack_colo"):
        ras.main([
            "--base-url", llm.base_url, "--model", "stub-model", "--server", "vllm",
            "--mode", "coloc_v24", "--priority", "--no-active-gate", "--sandbox-runtime", "mock",
            "--n-list", "2,6", "--turns", "3", "--idle-s", "0.3", "--sandbox-ram-mb", "384",
            "--repos-dir", str(td / "repos"), "--work-dir", str(td / "work"),
            "--phase-map", str(td / "p.json"), "--phase-shm", str(td / "p.shm"),
            "--io-gate", str(td / "g.shm"), "--nvme-mount", str(td),
            "--pytest-bin", fake_pytest(td), "--out-csv", str(out),
        ])
    return out


def run_checker(*argv: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = chk.main(list(argv))
    return code, buf.getvalue()


class TestPathfinderCheck(unittest.TestCase):
    def test_mock_rows_pass_as_mock_and_fail_as_firecracker(self) -> None:
        with short_tmpdir() as td:
            out = mock_rows(td)
            code, text = run_checker(str(out), "--runtime", "mock", "--no-gpu")
            self.assertEqual(code, 0, text)
            self.assertNotIn("FAIL", text)
            self.assertTrue(text.rstrip().endswith("\nPATHFINDER: PASS (2 rows, runtime mock)"), text)
            self.assertIn("row 2 (N=6): the fleet is larger than the cap", text)
            self.assertIn("parent cgroup peak", text)
            self.assertRegex(text, r"note  row 2 \(N=6\): about \d+ MiB per live sandbox at the peak, cap 384 MiB")

            # The same rows are no proof of the firecracker runtime, and none of a GPU.
            code, text = run_checker(str(out))
            self.assertEqual(code, 1)
            self.assertIn("FAIL  row 1 (N=2): sandbox_runtime is 'mock', wanted 'firecracker'", text)
            self.assertIn("FAIL  row 1 (N=2): Firecracker version is ''", text)
            self.assertIn("FAIL  row 1 (N=2): GPU memory peak", text)
            self.assertTrue(text.rstrip().endswith("\nPATHFINDER: FAIL (2 rows, runtime firecracker)"), text)

            procs = td / "procs.txt"
            procs.write_text("0\n3\n12\n4\n", encoding="utf-8")
            _, text = run_checker(str(out), "--runtime", "mock", "--no-gpu", "--vm-procs-file", str(procs))
            self.assertIn("ok    up to 12 firecracker processes", text)
            procs.write_text("0\n0\n", encoding="utf-8")
            code, text = run_checker(str(out), "--runtime", "mock", "--no-gpu", "--vm-procs-file", str(procs))
            self.assertEqual(code, 1)
            self.assertIn("FAIL  up to 0 firecracker processes", text)

    def test_each_broken_row_fails(self) -> None:
        with short_tmpdir() as td:
            with mock_rows(td).open(newline="", encoding="utf-8") as f:
                good = list(csv.DictReader(f))

            def verdict(rows) -> bool:
                return all(ok is not False for ok, _ in chk.check_rows(rows, runtime="mock", need_gpu=False))

            self.assertTrue(verdict(good))
            self.assertFalse(verdict([]))
            self.assertFalse(verdict(good[:1]))  # no fleet larger than the cap: no freeze was needed
            # A first, small step fits the cap on purpose. Then no freeze is asked for, and the verdict says so.
            small = chk.check_rows(good[:1], runtime="mock", need_gpu=False, fits_the_cap=True)
            self.assertTrue(all(ok is not False for ok, _ in small))
            self.assertIn((None, "this run was asked to fit the cap: it does not show freeze and thaw"), small)
            one = td / "one.csv"
            with one.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(good[0]))
                w.writeheader()
                w.writerow(good[0])
            code, text = run_checker(str(one), "--runtime", "mock", "--no-gpu", "--fits-the-cap")
            self.assertEqual(code, 0, text)
            self.assertTrue(text.rstrip().endswith("\nPATHFINDER: PASS (1 rows, runtime mock, no freeze asked for)"), text)
            script = (Path(ras.__file__).resolve().parents[1] / "scripts" / "run_fc_colo_pathfinder.sh").read_text(encoding="utf-8")
            self.assertIn("if (( MAX_N * 140 <= SB_CAP_MB )); then\n  CHECK_FLAGS+=(--fits-the-cap)", script)
            for key, value in (
                ("errors", "2"), ("oom_kills", "1"), ("verified_agents", "5"), ("completed_turns", "17"),
                ("server", "none"), ("server_version", "unknown"), ("restores", "0"), ("gen_toks_per_s", "0.0"),
                ("sb_ram_peak_mb", "0.0"), ("parent_cg_ram_peak_mb", "1.0"),
                ("end_cause", "step_timeout"), ("freeze_rollbacks", "1"), ("freeze_failures", "2"),
            ):
                broken = [dict(good[0]), dict(good[1], **{key: value})]
                self.assertFalse(verdict(broken), key)
            # A row of a run without a parent cgroup has empty parent columns. That is no failure.
            no_parent = [dict(r, parent_cg_ram_peak_mb="") for r in good]
            self.assertTrue(verdict(no_parent))


if __name__ == "__main__":
    unittest.main()
