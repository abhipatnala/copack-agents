"""Tests for the one entry point: a results folder in, numbers and figures out."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import build, loaders, macros, pdfcheck, schema, synth

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
CONFIG = REPO / "analysis" / "contrasts.example.json"
EXP = "E11a"  # the experiment of the example config

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_macros import fleet_rows  # noqa: E402


def results_with_new_rows(root: Path) -> Path:
    """A copy of the old results plus invented rows of one experiment (and one DRY file that must be dropped)."""
    res = root / "results"
    shutil.copytree(RESULTS, res, ignore=shutil.ignore_patterns("archive"))
    synth.write_csv(res / "runs" / EXP / "messy.csv", fleet_rows(exp=EXP))
    synth.write_csv(res / "runs" / "DRY" / "messy.csv",
                    [synth.make_row({"makespan_s": 1.0}, experiment_id="DRY", seed=7)])
    return res


class TestBuild(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_old_results_only(self) -> None:
        out = self.root / "out"
        summary = build.build(RESULTS, out, config=CONFIG)
        self.assertEqual((summary["old"], summary["new"], summary["stop_rule"]), (806, 0, 0))
        self.assertEqual(sorted(p.name for p in (out / "figures").glob("*.pdf"))[0], "fig1_architecture.pdf")
        self.assertEqual(len(macros.parse((out / "numbers.tex").read_text(encoding="utf-8"))), 806)
        self.assertEqual((out / "stop_rule.csv").read_text(encoding="utf-8").count("\n"), 1)

    def test_old_and_new_rows(self) -> None:
        res = results_with_new_rows(self.root)
        out = self.root / "out"
        summary = build.build(res, out, config=CONFIG, resamples=500)
        text = (out / "numbers.tex").read_text(encoding="utf-8")
        got = {m.name: m for m in macros.parse(text)}
        self.assertEqual(summary["old"], 806)
        self.assertIn("NumFleetAbVftNFourEightMakespanGain", got)
        self.assertIn("NumFleetAbVftNFourEightMakespanGainOld", got)  # the OLD twin of the same number
        self.assertIn("NumFleetAbVftNFourEightMakespanSec", got)
        self.assertIn("NumFleetAbVftNFourEightMakespanSecOld", got)
        self.assertIn("NumFleetAbVftNFourEightVllmTotalKvHitDiff", got)
        self.assertEqual(got["NumFleetSeeds"].value, "5")
        self.assertEqual(got["NumFleetAbVftNFourEightMakespanGain"].claims, ("I33", "C-KV-1"))
        report = (out / "build_report.txt").read_text(encoding="utf-8")
        self.assertIn("Rows dropped: DRY row 1", report)
        for name in ("fig_contrasts_double.pdf", "fig_contrasts_single.pdf", f"fig_cells_{EXP}_double.pdf",
                     f"fig_cells_{EXP}_single.pdf"):
            self.assertTrue(pdfcheck.all_embedded(out / "figures" / name), name)
        rows = (out / "stop_rule.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(rows[0], ",".join(build.STOP_RULE_COLUMNS))
        self.assertEqual(len(rows) - 1, summary["stop_rule"])

    def test_two_builds_are_equal_byte_for_byte(self) -> None:
        res = results_with_new_rows(self.root)
        a, b = self.root / "a", self.root / "b"
        build.build(res, a, config=CONFIG, resamples=500)
        build.build(res, b, config=CONFIG, resamples=500)
        files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
        self.assertGreater(len(files), 10)
        for rel in files:
            self.assertEqual((a / rel).read_bytes(), (b / rel).read_bytes(), str(rel))

    def test_bad_row_stops_the_build_before_any_output(self) -> None:
        res = results_with_new_rows(self.root)
        bad = synth.make_row({"makespan_s": 1.0}, kernel="/home/someone/linux", seed=99, experiment_id=EXP)
        synth.write_csv(res / "runs" / EXP / "more.csv", [bad])
        out = self.root / "out"
        with self.assertRaises(schema.RowError):
            build.build(res, out, config=CONFIG)
        self.assertFalse(out.exists())

    def test_duplicate_row_stops_the_build(self) -> None:
        res = results_with_new_rows(self.root)
        dup = synth.make_row({"makespan_s": 1.0}, evict="lru", sched="fcfs", seed=42, fleet_n=48, experiment_id=EXP)
        synth.write_csv(res / "runs" / EXP / "again.csv", [dup])
        with self.assertRaises(loaders.DuplicateRowError):
            build.build(res, self.root / "out", config=CONFIG)

    def test_missing_old_file_stops_the_build(self) -> None:
        res = self.root / "results"
        shutil.copytree(RESULTS, res, ignore=shutil.ignore_patterns("archive", "stats_14b_auto.json"))
        with self.assertRaises(FileNotFoundError):
            build.build(res, self.root / "out")

    def test_command_line_without_a_display(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
        out = self.root / "cli"
        run = subprocess.run([sys.executable, "-B", "-m", "analysis", "--results", str(RESULTS), "--out", str(out),
                              "--config", str(CONFIG)], cwd=REPO, env=env, capture_output=True, text=True,
                             check=False)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("numbers.tex: 806 OLD and 0 NEW macros", run.stdout)
        self.assertEqual(len(list((out / "figures").glob("*.pdf"))), 9)

    def test_no_host_value_in_any_output(self) -> None:
        res = results_with_new_rows(self.root)
        out = self.root / "out"
        build.build(res, out, config=CONFIG, resamples=500)
        for p in out.rglob("*"):
            if p.is_file() and p.suffix in (".tex", ".csv", ".txt"):
                text = p.read_text(encoding="utf-8")
                self.assertEqual(schema.leak_matches(text.replace("+", " ")), [], p.name)
                self.assertNotIn(str(self.root), text)


if __name__ == "__main__":
    unittest.main()
