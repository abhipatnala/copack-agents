"""The report of the SSD contention cells (scripts/e3/cell_report.py).

The run folders are made up here: a cell.json as the cell runner writes it,
and freeze entries with the keys of `FCCoordinator.freeze_entries()`.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from copack_agents import leak_check

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "e3" / "cell_report.py"


def load_report() -> Any:
    spec = importlib.util.spec_from_file_location("e3_cell_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def entry(seq: int, exit_ms: float | None, yields: int = 0, **changes: Any) -> dict[str, Any]:
    """One freeze entry. `exit_ms` None: the freeze did not commit."""
    committed = exit_ms is not None
    record = {
        "schema": "copack-density-freezes/1", "run_id": "made-up", "agent_id": f"a{seq:04d}", "gen": 1,
        "order": "kill_first", "committed": committed, "seq": seq,
        "durable_exact": committed, "exit_exact": True, "helper_runs": 1 if committed else 2,
        "loss_window_ms": exit_ms + 4.0 if committed else None,
        "exit_window_ms": exit_ms,
        "scan_ms": 1.0 + 2.5 * yields if committed else None,
        "prepare_sync_ms": 6.0 if committed else None,
        "commit_ms": 2.0 if committed else None,
        "io_gate_yields": yields if committed else None,
        "extents": 40 if committed else None,
    }
    record.update(changes)
    return record


class ReportCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = load_report()

    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.out = Path(self.td.name)

    def add_run(self, cell: str, run: int, entries: list[dict[str, Any]], counts: bool = True,
                budget: float = 250.0, folder_name: str = "", **more: Any) -> None:
        folder = self.out / (folder_name or f"{cell}-run{run}")
        (folder / "runs" / "DRY").mkdir(parents=True)
        (folder / "cell.json").write_text(json.dumps({
            "cell": cell, "run": run, "counts": counts, "counts_why": "" if counts else "made up: no load",
            "merge_gate_budget_ms": budget, "command_rc": 0, "timed_out": False, **more}), encoding="utf-8")
        lines = "".join(json.dumps(e) + "\n" for e in entries)
        (folder / "runs" / "DRY" / "density-freezes.jsonl").write_text(lines, encoding="utf-8")

    def add_c0(self, medians: tuple[float, ...] = (10.0, 11.0, 12.0)) -> None:
        for run, median in enumerate(medians, 1):
            self.add_run("C0", run, [entry(i, median + d) for i, d in enumerate((-1.0, 0.0, 1.0), 1)])

    def run_of(self, report: dict[str, Any], cell: str, run: int = 1) -> dict[str, Any]:
        every = report["runs"] + report["runs_as_coded"]
        return next(r for r in every if (r["cell"], r["run"]) == (cell, run))


class SpreadTest(ReportCase):
    def test_the_margin_is_the_spread_of_the_c0_medians(self) -> None:
        self.add_c0()
        self.add_run("C3", 1, [entry(i, 14.5, yields=4) for i in range(1, 4)])  # over 12 + 2
        self.add_run("C2", 1, [entry(i, 13.5) for i in range(1, 4)])            # over 12, inside the margin
        self.add_run("C1", 1, [entry(i, 7.5) for i in range(1, 4)])             # under 10 - 2
        report = self.report.build(self.out)
        self.assertEqual(report["c0_runs"], 3)
        self.assertEqual(report["c0"]["exit_window_ms"], {"medians": [10.0, 11.0, 12.0], "lo": 10.0, "hi": 12.0,
                                                          "margin": 2.0})
        self.assertEqual(self.run_of(report, "C3")["against_c0"]["exit_window_ms"], "above")
        self.assertEqual(self.run_of(report, "C2")["against_c0"]["exit_window_ms"], "within")
        self.assertEqual(self.run_of(report, "C1")["against_c0"]["exit_window_ms"], "below")
        # The waits at the gate are a key of their own: C0 has none, C3 has 4 for a freeze.
        self.assertEqual(report["c0"]["io_gate_yields"]["margin"], 0.0)
        self.assertEqual(self.run_of(report, "C3")["against_c0"]["io_gate_yields"], "above")
        self.assertEqual(self.run_of(report, "C3")["against_c0"]["scan_ms"], "above")
        self.assertEqual(self.run_of(report, "C2")["against_c0"]["commit_ms"], "within")
        self.assertIsNone(self.run_of(report, "C0", 2)["against_c0"])

    def test_one_c0_run_gives_no_spread_and_no_answer(self) -> None:
        self.add_c0((10.0,))
        self.add_run("C3", 1, [entry(1, 500.0)])
        report = self.report.build(self.out)
        self.assertEqual(report["c0"]["exit_window_ms"]["margin"], None)
        self.assertEqual(set(self.run_of(report, "C3")["against_c0"].values()), {None})

    def test_a_run_that_does_not_count_gets_no_answer_and_is_not_in_the_c0_spread(self) -> None:
        self.add_c0()
        self.add_run("C0", 4, [entry(1, 99.0)], counts=False)
        self.add_run("C3", 1, [entry(1, 500.0)], counts=False)
        report = self.report.build(self.out)
        self.assertEqual((report["c0_runs"], report["c0"]["exit_window_ms"]["hi"]), (3, 12.0))
        run = self.run_of(report, "C3")
        self.assertEqual((run["counts"], run["against_c0"], run["counts_why"]), (False, None, "made up: no load"))


class BudgetTest(ReportCase):
    def test_the_runs_as_coded_are_kept_apart_from_the_runs_with_a_budget(self) -> None:
        self.add_c0()
        self.add_run("C3", 1, [entry(i, 14.5, yields=4) for i in range(1, 4)])
        self.add_run("C3-coded", 1, [entry(i, 900.0, yields=350) for i in range(1, 4)], budget=0.0)
        self.add_run("C4", 1, [entry(i, 260.0, yields=100) for i in range(1, 4)])
        self.add_run("C4-coded", 1, [entry(1, None), entry(2, None)], budget=0.0)
        self.add_run("C0-dense", 1, [entry(i, 8.5) for i in range(1, 4)])
        report = self.report.build(self.out)
        self.assertEqual([(r["cell"], r["merge_gate_budget_ms"]) for r in report["runs_as_coded"]],
                         [("C3-coded", 0.0), ("C4-coded", 0.0)])
        self.assertEqual(sorted({r["cell"] for r in report["runs"]}), ["C0", "C0-dense", "C3", "C4"])
        self.assertTrue(all(r["merge_gate_budget_ms"] == 250.0 for r in report["runs"]))
        # Each run has its own answer against C0, and the one-piece run is not in the C0 spread.
        self.assertEqual(report["c0"]["exit_window_ms"]["medians"], [10.0, 11.0, 12.0])
        self.assertEqual(self.run_of(report, "C3-coded")["against_c0"]["exit_window_ms"], "above")
        self.assertEqual(self.run_of(report, "C0-dense")["against_c0"]["exit_window_ms"], "within")
        self.assertEqual(self.run_of(report, "C4-coded")["stats"]["not_committed"], 2)


class StopAndAnswerTest(ReportCase):
    def report_of(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(SCRIPT), "--out-dir", str(self.out),
                               "--json", str(self.out / "report.json")], cwd=REPO, capture_output=True,
                              text=True, timeout=300)

    def test_a_rollback_in_a_c0_run_that_does_not_count_still_stops_and_no_run_gets_an_answer(self) -> None:
        self.add_c0()
        self.add_run("C0", 4, [entry(1, 10.0), entry(2, None)], counts=False)  # stopped by a signal, for one
        self.add_run("C3", 1, [entry(i, 500.0) for i in range(1, 4)])
        done = self.report_of()
        self.assertEqual(done.returncode, 4, done.stdout + done.stderr)
        self.assertIn("STOP: 1 freeze(s) of C0 did not commit. No run gets an answer.", done.stdout)
        self.assertNotIn("(above)", done.stdout)
        written = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((written["stop"], written["c0_rollbacks"], written["c0_runs"]), (True, 1, 3))
        c3 = self.run_of(written, "C3")
        self.assertEqual((c3["against_c0"], c3["answer"]), (None, "none: a freeze of C0 did not commit"))

    def test_lines_of_another_schema_are_said(self) -> None:
        self.add_c0()
        lines = [entry(i, 14.5) for i in range(1, 4)] + [{**entry(4, None), "schema": "copack-density-freezes/2"}]
        self.add_run("C3", 1, lines)
        done = self.report_of()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("C3 run 1 (budget 250 ms, command code 0): 3 freezes, 0 not committed (0.0%), "
                      "1 line(s) of another schema not read", done.stdout)

    def test_the_values_of_a_freeze_that_did_not_commit_are_in_no_median(self) -> None:
        # A rollback that still carries numbers: they are not a window.
        lost = {**entry(4, 5000.0, yields=2000), "committed": False}
        stats = self.report.run_stats([entry(1, 10.0), entry(2, 11.0), entry(3, 12.0), lost])
        self.assertEqual((stats["not_committed"], stats["not_committed_share"]), (1, 0.25))
        for key in self.report.KEYS:
            self.assertEqual(stats[key]["n"], 3, key)
        self.assertEqual((stats["exit_window_ms"]["max"], stats["io_gate_yields"]["max"]), (12.0, 0.0))

    def test_a_run_in_which_too_few_freezes_committed_gets_the_share_as_its_answer(self) -> None:
        self.add_c0()
        self.add_run("C4-coded", 1, [entry(1, 11.0)] + [entry(i, None) for i in range(2, 11)], budget=0.0)
        self.add_run("C3", 1, [entry(i, 11.0) for i in range(1, 20)] + [entry(20, None)])  # 95% committed
        done = self.report_of()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("C4-coded run 1 (budget 0 ms, command code 0): 10 freezes, 9 not committed (90.0%); "
                      "no window answer: fewer than 95% of the freezes committed", done.stdout)
        written = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        c4 = self.run_of(written, "C4-coded")
        self.assertEqual((c4["against_c0"], c4["answer"]), (None, "the share of freezes that did not commit"))
        self.assertEqual(c4["stats"]["not_committed_share"], 0.9)
        self.assertEqual(self.run_of(written, "C3")["against_c0"]["exit_window_ms"], "within")

    def test_a_c0_run_whose_command_failed_or_was_cut_is_not_in_the_spread(self) -> None:
        self.add_c0()
        self.add_run("C0", 4, [entry(1, 40.0)], command_rc=1)
        self.add_run("C0", 5, [entry(1, 80.0)], command_rc=-15, timed_out=True)
        self.add_run("C3", 1, [entry(i, 60.0) for i in range(1, 4)])
        done = self.report_of()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("C0 exit_window_ms: medians [10.0, 11.0, 12.0], margin 2.0", done.stdout)
        self.assertIn("C0 run 4 (budget 250 ms, command code 1): 1 freezes", done.stdout)
        self.assertIn("C0 run 5 (budget 250 ms, command code -15, cut at the time limit): 1 freezes", done.stdout)
        self.assertIn("exit_window_ms p50 60.0 (above)", done.stdout)

    def test_freezes_that_had_not_ended_before_the_runners_stop_are_left_out(self) -> None:
        self.add_c0()
        early = {**entry(1, 20.0), "kill_mono_ms": 1000.0, "durable_mono_ms": 1020.0}
        late = {**entry(2, 900.0), "kill_mono_ms": 4000.0, "durable_mono_ms": 5900.0}   # committed after the stop
        cut = {**entry(3, None), "kill_mono_ms": 4950.0, "durable_mono_ms": 0}          # in flight at the stop
        self.add_run("C4", 1, [early, late, cut], command_stop_mono_ms=5000.0, timed_out=True, command_rc=-15)
        report = self.report.build(self.out)
        run = self.run_of(report, "C4")
        self.assertEqual((run["left_out_at_stop"], run["stats"]["freezes"], run["stats"]["not_committed"]), (2, 1, 0))
        self.assertEqual(run["stats"]["exit_window_ms"]["max"], 20.0)
        # Without a stop of the runner every entry is taken: a rollback that ended by itself is a result.
        self.assertEqual(self.report.before_stop([early, late, cut], 0), ([early, late, cut], 0))
        # A rollback that is not the last entry had ended before the stop.
        kept, left = self.report.before_stop([{**cut, "seq": 1}, {**early, "seq": 2}], 5000.0)
        self.assertEqual((len(kept), left), (2, 0))

    def test_a_folder_that_is_not_a_run_folder_is_listed_and_not_read(self) -> None:
        self.add_c0()
        self.add_run("C0", 1, [entry(1, 99.0)], folder_name="C0-run1.old")  # a kept copy
        self.add_run("C0", 2, [entry(1, 77.0)], folder_name="C0-run7")      # the file of another run
        # The name is exactly <cell>-run<N>: a number written another way is not that run.
        self.add_run("C0", 1, [entry(1, 55.0)], folder_name="C0-run01")
        self.add_run("C0", 2, [entry(1, 44.0)], folder_name="C0-run+2")
        done = self.report_of()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("IGNORED: C0-run1.old is not a run folder", done.stdout)
        self.assertIn("IGNORED: C0-run7 is not a run folder", done.stdout)
        self.assertIn("IGNORED: C0-run01 is not a run folder", done.stdout)
        written = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((written["c0_runs"], written["ignored_folders"]),
                         (3, ["C0-run+2", "C0-run01", "C0-run1.old", "C0-run7"]))
        self.assertEqual((written["c0"]["exit_window_ms"]["hi"], written["c0"]["exit_window_ms"]["margin"]), (12.0, 2.0))

    def test_a_rollback_in_the_one_piece_run_of_c0_stops_as_one_in_c0_does(self) -> None:
        self.add_c0()
        self.add_run("C0-dense", 1, [entry(i, 8.5) for i in range(1, 40)] + [entry(40, None)])
        self.add_run("C3", 1, [entry(i, 500.0) for i in range(1, 4)])
        done = self.report_of()
        self.assertEqual(done.returncode, 4, done.stdout + done.stderr)
        self.assertIn("STOP: 1 freeze(s) of C0-dense did not commit. No run gets an answer.", done.stdout)
        written = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((written["stop"], written["stop_cells"], written["idle_rollbacks"], written["c0_rollbacks"]),
                         (True, ["C0-dense"], 1, 0))
        self.assertEqual(self.run_of(written, "C3")["answer"], "none: a freeze of C0-dense did not commit")
        self.assertIsNone(self.run_of(written, "C0-dense")["against_c0"])
        # A rollback in a cell with a load is a result and stops nothing.
        self.assertFalse(self.run_of(written, "C3")["idle"])

    def test_the_spread_takes_only_c0_runs_with_the_plans_budget(self) -> None:
        self.add_c0()
        self.add_run("C0", 4, [entry(1, 30.0)], budget=0.0)  # a run that was made with another plan file
        self.add_run("C3", 1, [entry(i, 14.5) for i in range(1, 4)])
        done = self.report_of()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("C0 exit_window_ms: medians [10.0, 11.0, 12.0], margin 2.0", done.stdout)
        self.assertIn("C0 run 4 (budget 0 ms, command code 0): 1 freezes, 0 not committed (0.0%); "
                      "not in the C0 spread", done.stdout)
        written = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((written["c0_runs"], written["c0_budget_ms"]), (3, 250.0))
        self.assertEqual(self.run_of(written, "C3")["against_c0"]["exit_window_ms"], "above")
        # With a plan whose C0 runs as coded, that run is the only one in the spread.
        other = {"cells": {"C0": {"load": "none", "merge_gate_budget_ms": 0}}}
        self.assertEqual(self.report.build(self.out, other)["c0_runs"], 1)

    def test_a_value_that_is_not_a_number_is_an_error_with_its_file_and_line(self) -> None:
        self.add_c0()
        self.add_run("C3", 1, [entry(1, 14.5), {**entry(2, 14.5), "exit_window_ms": "soon"}])
        done = self.report_of()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("ERROR: C3-run1/runs/DRY/density-freezes.jsonl:2: exit_window_ms is 'soon', not a number",
                      done.stdout)
        self.assertNotIn("Traceback", done.stdout + done.stderr)

    def test_the_median_is_the_nearest_rank(self) -> None:
        stats = self.report.run_stats([entry(i, v) for i, v in enumerate((1.0, 2.0, 3.0, 100.0), 1)])
        self.assertEqual(stats["exit_window_ms"]["p50"], 3.0)


class EntriesTest(ReportCase):
    def test_a_rollback_is_counted_and_is_in_no_window(self) -> None:
        self.add_c0()
        self.add_run("C4", 1, [entry(1, 20.0), entry(2, None), entry(3, None), entry(4, 22.0, helper_runs=2)])
        report = self.report.build(self.out)
        stats = self.run_of(report, "C4")["stats"]
        self.assertEqual((stats["freezes"], stats["not_committed"], stats["helper_ran_twice"]), (4, 2, 3))
        self.assertEqual(stats["exit_window_ms"], {"n": 2, "p50": 20.0, "p95": 22.0, "max": 22.0})
        self.assertEqual(report["c0_rollbacks"], 0)

    def test_a_stamp_that_is_not_exact_is_in_no_window(self) -> None:
        late = entry(2, 900.0, durable_exact=False)
        no_exit = entry(3, 800.0, exit_exact=False)
        stats = self.report.run_stats([entry(1, 10.0), late, no_exit])
        self.assertEqual((stats["exit_window_ms"]["n"], stats["exit_window_ms"]["max"]), (1, 10.0))
        self.assertEqual((stats["loss_window_ms"]["n"], stats["loss_window_ms"]["max"]), (2, 804.0))
        self.assertEqual(stats["commit_ms"]["n"], 3)  # the helper's own split does not rest on those stamps

    def test_a_rollback_in_c0_is_named(self) -> None:
        self.add_run("C0", 1, [entry(1, 10.0), entry(2, None)])
        self.add_run("C0", 2, [entry(1, 11.0)])
        self.assertEqual(self.report.build(self.out)["c0_rollbacks"], 1)

    def test_a_run_with_no_freeze_file_and_lines_of_another_schema_give_no_entry(self) -> None:
        self.add_run("C0", 1, [{"schema": "another/1", "committed": True, "exit_window_ms": 5.0}])
        (self.out / "C0-run2").mkdir()
        (self.out / "C0-run2" / "cell.json").write_text(json.dumps({"cell": "C0", "run": 2, "counts": True}),
                                                        encoding="utf-8")
        report = self.report.build(self.out)
        self.assertEqual([self.run_of(report, "C0", n)["stats"]["freezes"] for n in (1, 2)], [0, 0])
        self.assertEqual(self.run_of(report, "C0", 1)["stats"]["exit_window_ms"]["p50"], None)
        # A cell file with no budget is a run of the helper as coded.
        self.assertEqual([r["folder"] for r in report["runs_as_coded"]], ["C0-run2"])

    def test_the_keys_are_those_of_the_freeze_entries(self) -> None:
        # An example record of the freeze entries, shortened to its keys.
        # Its clock stamps are in ms on disk. The report reads none of them, only the durations.
        example = ("agent_id gen order kill_mono_ms durable_mono_ms durable_exact loss_window_ms "
                   "slot_bytes_at_kill slot_bytes_at_durable committed seq chosen_mono_ms slot_locked_mono_ms "
                   "slot_wait_ms exit_mono_ms exit_exact exit_window_ms helper_runs helper_start_mono_ms scan_ms "
                   "prepare_sync_ms commit_ms apply_ms io_gate_yields extents merged_mb journal_mb").split()
        for key in (*self.report.KEYS, "committed", "durable_exact", "exit_exact", "helper_runs", "extents"):
            self.assertIn(key, example)


class CommandLineTest(ReportCase):
    def test_the_report_is_printed_and_written(self) -> None:
        self.add_c0()
        self.add_run("C3", 1, [entry(i, 30.0, yields=8) for i in range(1, 4)])
        self.add_run("C4", 1, [entry(1, None)], counts=False)
        self.add_run("C3-coded", 1, [entry(i, 900.0) for i in range(1, 4)], budget=0.0)
        done = subprocess.run([sys.executable, str(SCRIPT), "--out-dir", str(self.out),
                               "--json", str(self.out / "report.json")], cwd=REPO, capture_output=True,
                              text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("C0 exit_window_ms: medians [10.0, 11.0, 12.0], margin 2.0", done.stdout)
        self.assertIn("has no error rate", done.stdout)
        self.assertIn("C3 run 1 (budget 250 ms, command code 0): 3 freezes, 0 not committed (0.0%); "
                      "exit_window_ms p50 30.0 (above)", done.stdout)
        self.assertIn("C4 run 1 (budget 250 ms, command code 0): 1 freezes, 1 not committed (100.0%); "
                      "does not count: made up: no load", done.stdout)
        self.assertNotIn("STOP", done.stdout)
        # The run as coded is printed after the others, under its own line.
        heading = done.stdout.index("Runs with the helper as coded")
        self.assertLess(done.stdout.index("C4 run 1 (budget 250 ms"), heading)
        self.assertLess(heading, done.stdout.index("C3-coded run 1 (budget 0 ms, command code 0): 3 freezes"))
        written = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((written["schema"], len(written["runs"]), len(written["runs_as_coded"])),
                         ("copack-e3-report/1", 5, 1))
        leak_check.check_tree(written)  # the report's file passes the leak rule

    def test_a_reason_with_a_path_is_in_the_reports_file_without_the_path(self) -> None:
        self.add_c0()
        folder = os.path.join(os.sep, "made", "up", "folder")
        self.add_run("C3", 1, [entry(1, 14.5)], counts=False, counts_why=f"made up: no such file in {folder}")
        done = subprocess.run([sys.executable, str(SCRIPT), "--out-dir", str(self.out),
                               "--json", str(self.out / "report.json")], cwd=REPO, capture_output=True,
                              text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr)
        text = (self.out / "report.json").read_text(encoding="utf-8")
        self.assertNotIn(folder, text)
        self.assertIn("<path>", self.run_of(json.loads(text), "C3")["counts_why"])


if __name__ == "__main__":
    unittest.main()
