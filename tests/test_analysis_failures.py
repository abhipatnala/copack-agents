"""Tests for failed runs: a failed run never vanishes and never counts as a good run."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import loaders, macros, new_numbers, schema, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_macros import CONFIG, fleet_rows  # noqa: E402

BAD_ID = "messy-00000000000000bd"


def pick(rows, evict="lru", seed=44, n=48):
    return next(r for r in rows if r["evict"] == evict and r["seed"] == seed and r["fleet_n"] == n)


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.config_path = Path(self.tmp.name) / "contrasts.json"
        self.cfg = json.loads(json.dumps(CONFIG))

    def build(self, rows, name: str = "messy.csv") -> new_numbers.NewResult:
        self.cfg["experiments"]["E03"].setdefault("replicates", synth.plan_of(rows))  # the plan is the rows
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        synth.write_csv(self.results / "runs" / "E03" / name, rows)
        return new_numbers.build_new(loaders.load_new(self.results), new_numbers.load_config(self.config_path),
                                     self.results, resamples=300)

    def list_run(self, action: str, reason: str = "the host lost power") -> None:
        self.cfg["experiments"]["E03"]["runs"] = {BAD_ID: {"reason": reason, "action": action}}

    def failed_error(self):
        from analysis import failures
        return failures.FailedRunError


class TestNoValue(Base):
    def test_run_with_no_value_stops_the_build(self) -> None:
        for text in ("", "TIMEOUT", "nan", "inf"):
            rows = fleet_rows()
            hit = pick(rows)
            hit["makespan_s"], hit["run_id"] = text, BAD_ID
            with self.assertRaises(self.failed_error()) as cm:
                self.build(rows)
            self.assertIn(BAD_ID, str(cm.exception))
            self.assertIn("no value for makespan_s", str(cm.exception))

    def test_run_with_no_value_cannot_be_kept(self) -> None:
        # Every cell uses the same replicates, so a run cannot stay for one metric and leave another.
        rows = fleet_rows()
        hit = pick(rows)
        hit["makespan_s"], hit["run_id"] = "", BAD_ID
        self.list_run("keep")
        with self.assertRaises(self.failed_error()) as cm:
            self.build(rows)
        self.assertIn(BAD_ID, str(cm.exception))
        self.assertIn("a run with no value cannot stay in the statistics: list it with exclude", str(cm.exception))

    def test_excluded_run_takes_its_replicate_out_of_every_cell(self) -> None:
        rows = fleet_rows()
        hit = pick(rows)
        hit["makespan_s"], hit["run_id"] = "", BAD_ID
        self.list_run("exclude")
        res = self.build(rows)
        got = {m.name: m for m in res.macros}
        # Seed 44 is out of all four cells, so one Seeds macro stands for the experiment.
        self.assertEqual((got["NumFleetSeeds"].value, got["NumFleetLeftOut"].value), ("4", "1"))
        self.assertEqual(got["NumFleetLruFcfsNFourEightFailed"].value, "1")
        self.assertIn(BAD_ID, got["NumFleetLruFcfsNFourEightFailed"].src)
        self.assertNotIn(BAD_ID, got["NumFleetLruFcfsNFourEightGenToksPerS"].src)
        self.assertEqual(got["NumFleetAbVftNFourEightFailed"].value, "0")
        other = pick(rows, evict="auto_belady", n=96)  # a good run of seed 44 in another cell
        self.assertNotIn(str(other["run_id"]), got["NumFleetAbVftNNineSixMakespanSec"].src)
        self.assertIn(str(other["run_id"]), got["NumFleetLeftOut"].src)
        self.assertIn("E03: 1 of the 5 planned replicate(s) are out of every cell, because one of their runs is "
                      "absent or excluded: 44", res.notes)
        macros.check(res.macros)


class TestFleetRule(Base):
    def test_failed_run_that_still_has_a_value_stops_the_build(self) -> None:
        for column, value, text in (("errors", 41, "errors=41"), ("oom_kills", 2, "oom_kills=2"),
                                    ("verified_agents", 47, "verified_agents=47 of 48"),
                                    ("completed_turns", 3, "completed_turns=3 of 192")):
            rows = fleet_rows()
            hit = pick(rows, evict="auto_belady")
            hit[column], hit["makespan_s"], hit["run_id"] = value, 30.0, BAD_ID
            with self.assertRaises(self.failed_error()) as cm:
                self.build(rows)
            self.assertIn(text, str(cm.exception), column)
            self.assertIn(BAD_ID, str(cm.exception))

    def test_failed_run_listed_with_exclude_or_keep(self) -> None:
        for action, seeds, failed in (("exclude", "4", "1"), ("keep", "5", "0")):
            rows = fleet_rows()
            hit = pick(rows, evict="auto_belady")
            hit["errors"], hit["makespan_s"], hit["run_id"] = 41, 30.0, BAD_ID
            self.list_run(action)
            res = self.build(rows)
            got = {m.name: m.value for m in res.macros}
            # exclude: the replicate of the run leaves every cell. keep: the run and its replicate stay.
            self.assertEqual(got["NumFleetSeeds"], seeds, action)
            self.assertEqual(got["NumFleetLeftOut"], failed, action)
            self.assertEqual(got["NumFleetAbVftNFourEightFailed"], failed, action)
            self.assertTrue(any(BAD_ID in n and "errors=41" in n for n in res.notes), action)

    def test_run_the_rule_cannot_judge_stops_the_build(self) -> None:
        rows = fleet_rows()
        for r in rows:
            del r["errors"], r["end_cause"]
        with self.assertRaises(self.failed_error()) as cm:
            self.build(rows)
        self.assertIn("no errors value", str(cm.exception))
        self.assertIn("no end_cause, so the failure rule cannot judge the run", str(cm.exception))

    def test_run_with_a_rollback_is_a_failed_run(self) -> None:
        from analysis import config
        rows = fleet_rows()
        for r in rows:
            r[config.DEFAULT_ROLLBACK_COLUMN] = 0
        self.assertTrue(self.build(rows).macros)
        hit = pick(rows)
        hit[config.DEFAULT_ROLLBACK_COLUMN], hit["run_id"] = 2, BAD_ID
        with self.assertRaises(self.failed_error()) as cm:
            self.build(rows)
        self.assertIn(f"{config.DEFAULT_ROLLBACK_COLUMN}=2", str(cm.exception))

    def test_rollback_column_name_comes_from_the_config(self) -> None:
        rows = fleet_rows()
        for r in rows:
            r["fc_rollbacks"] = 0
        pick(rows)["fc_rollbacks"] = 1
        self.assertTrue(self.build(rows).macros)  # the default column is not in these rows
        self.cfg["experiments"]["E03"]["rollback_column"] = "fc_rollbacks"
        with self.assertRaises(self.failed_error()) as cm:
            self.build(rows)
        self.assertIn("fc_rollbacks=1", str(cm.exception))
        rows = fleet_rows()  # the config names the column, so a row without it cannot be judged
        with self.assertRaises(self.failed_error()):
            self.build(rows)

    def test_planned_turns_from_the_config(self) -> None:
        rows = fleet_rows()
        for r in rows:
            del r["planned_turns"]
        with self.assertRaises(self.failed_error()):
            self.build(rows)
        self.cfg["experiments"]["E03"]["planned_turns"] = {"48": 192, "96": 384}
        self.assertTrue(self.build(rows).macros)
        self.cfg["experiments"]["E03"]["planned_turns"] = {"48": 193, "96": 384}
        with self.assertRaises(self.failed_error()):
            self.build(rows)

    def test_listed_run_needs_a_reason_and_an_action(self) -> None:
        from analysis import config
        for entry in ({"action": "exclude"}, {"reason": "", "action": "exclude"}, {"reason": "x", "action": "drop"}):
            self.cfg["experiments"]["E03"]["runs"] = {BAD_ID: entry}
            self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
            with self.assertRaises(config.ConfigError):
                new_numbers.load_config(self.config_path)


class TestOtherRules(Base):
    def density_rows(self):
        return [synth.make_row({"n_ok": 904 + s, "oom_kills": 7, "status": "DONE:OOM (7 kills) at N=905",
                                "end_cause": "oom_kill", "swap_full": 0},
                               harness="density", server="none", server_version="", model="", evict="none",
                               sched="none", io_gate=0, admit_order="none", sandbox_runtime="firecracker",
                               offload=0, enforce_eager=0, fleet_n=1024, seed=s) for s in (42, 43)]

    def test_density_run_that_ends_in_oom_is_not_a_failure(self) -> None:
        self.cfg = {"experiments": {"E03": {"factors": [], "metrics": {"n_ok": {"scale": "linear"}}}}}
        res = self.build(self.density_rows(), "density.csv")
        got = {m.name: m.value for m in res.macros}
        self.assertEqual((got["NumDenSeeds"], got["NumDenFailed"]), ("2", "0"))

    def test_harness_without_a_default_rule_must_name_one(self) -> None:
        rows = [synth.make_row({"makespan_s": 100.0 + s}, harness="vllm_bench", seed=s) for s in (42, 43)]
        self.cfg = {"experiments": {"E03": {"factors": [], "metrics": {"makespan_s": {"scale": "log", "unit": "Sec"}}}}}
        with self.assertRaises(self.failed_error()):
            self.build(rows, "sweep.csv")
        self.cfg["experiments"]["E03"]["failure"] = "none"
        self.assertTrue(self.build(rows, "sweep.csv").macros)


class TestEndCause(Base):
    def with_end(self, rows, cause="target_reached"):
        for r in rows:
            r["end_cause"] = cause
        return rows

    def test_validator_refuses_a_value_outside_the_closed_list(self) -> None:
        for value in ("timeout", "", "TARGET_REACHED"):
            row = synth.make_row({"makespan_s": 5.0, "end_cause": value})
            self.assertTrue(any("end_cause=" in p for p in schema.check_row(row)), value)
        self.assertEqual(schema.check_row(synth.make_row({"end_cause": "oom_kill", "swap_full": 1})), [])
        self.assertTrue(any("swap_full" in p for p in schema.check_row(synth.make_row({"swap_full": 2}))))

    def test_latency_experiment_wants_target_reached(self) -> None:
        self.assertTrue(self.build(self.with_end(fleet_rows())).macros)
        for cause in ("oom_kill", "admission_timeout", "step_timeout", "ttft_limit", "rpc_timeout", "harness_error",
                      "sweep_failed", "disk_full"):
            rows = self.with_end(fleet_rows())
            hit = pick(rows)
            hit["end_cause"], hit["run_id"] = cause, BAD_ID
            with self.assertRaises(self.failed_error()) as cm:
                self.build(rows)
            self.assertIn(f"end_cause={cause}", str(cm.exception))

    def test_row_with_end_cause_does_not_need_the_other_columns(self) -> None:
        rows = self.with_end(fleet_rows())
        for r in rows:
            del r["errors"], r["planned_turns"], r["completed_turns"]
        self.assertTrue(self.build(rows).macros)
        pick(rows)["oom_kills"] = 1  # a count it does have still marks the run
        with self.assertRaises(self.failed_error()):
            self.build(rows)

    def density_rows(self, causes):
        return [synth.make_row({"n_ok": 900 + s, "end_cause": c, "swap_full": 0}, harness="density", server="none",
                               server_version="", model="", evict="none", sched="none", io_gate=0,
                               admit_order="none", sandbox_runtime="firecracker", offload=0, enforce_eager=0,
                               fleet_n=1024, seed=s) for s, c in enumerate(causes, 42)]

    def test_density_experiment_ends(self) -> None:
        self.cfg = {"experiments": {"E03": {"factors": [], "metrics": {"n_ok": {"scale": "linear"}}}}}
        res = self.build(self.density_rows(["oom_kill", "admission_timeout", "target_reached"]), "density.csv")
        self.assertEqual({m.name: m.value for m in res.macros}["NumDenSeeds"], "3")
        for cause in ("harness_error", "sweep_failed", "rpc_timeout", "step_timeout", "ttft_limit"):
            with self.assertRaises(self.failed_error()):
                self.build(self.density_rows(["oom_kill", cause]), "density.csv")

    def test_config_can_change_the_valid_ends_with_a_reason(self) -> None:
        from analysis import config
        rows = self.density_rows(["oom_kill", "step_timeout"])
        self.cfg = {"experiments": {"E03": {"factors": [], "metrics": {"n_ok": {"scale": "linear"}}, "end_causes": {
            "valid": ["oom_kill", "step_timeout"], "reason": "the step limit is this experiment's stop"}}}}
        self.assertTrue(self.build(rows, "density.csv").macros)
        self.cfg["experiments"]["E03"]["end_causes"] = {"valid": ["oom_kill"], "reason": ""}
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        with self.assertRaises(config.ConfigError):
            new_numbers.load_config(self.config_path)

    def test_always_failed_ends_under_the_rule_none(self) -> None:
        rows = [synth.make_row({"makespan_s": 100.0 + s, "end_cause": c}, harness="vllm_bench", seed=s)
                for s, c in ((42, "ttft_limit"), (43, "target_reached"))]
        self.cfg = {"experiments": {"E03": {"factors": [], "metrics": {"makespan_s": {"scale": "log", "unit": "Sec"}}, "failure": "none"}}}
        self.assertTrue(self.build(rows, "sweep.csv").macros)
        rows[0]["end_cause"] = "disk_full"
        with self.assertRaises(self.failed_error()):
            self.build(rows, "sweep.csv")


class TestNegativeValues(unittest.TestCase):
    def test_negative_time_or_count_is_refused(self) -> None:
        for column, value in (("makespan_s", -1), ("ttft_p50_ms", "-1"), ("errors", -1), ("seed", -3),
                              ("completed_turns", "-2"), ("mix_simple", -1.0)):
            row = synth.make_row({"makespan_s": 5.0, "ttft_p50_ms": 1.0})
            row[column] = value
            problems = schema.check_row(row)
            self.assertTrue(any("must not be negative" in p and column in p for p in problems), (column, problems))

    def test_negative_value_of_another_column_passes(self) -> None:
        row = synth.make_row({"host_avail_drop_gb": -0.4, "makespan_s": 0})
        self.assertEqual(schema.check_row(row), [])


if __name__ == "__main__":
    unittest.main()
