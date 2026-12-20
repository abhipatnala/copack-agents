"""Tests for inputs that must not pass without a word.

A key twice in the config, a pair with no workload hash, a row without a
named cell_extra factor, a number that is not a plain decimal number, a value
too small to print, a metric named like a statistic.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import config, failures, loaders, macros, new_numbers, schema, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_cells import rows_of  # noqa: E402
from test_analysis_macros import CONFIG  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.config_path = Path(self.tmp.name) / "contrasts.json"
        self.cfg = json.loads(json.dumps(CONFIG))

    def load_config(self) -> config.Config:
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        return new_numbers.load_config(self.config_path)

    def build(self, rows, name: str = "messy.csv", plan=None) -> new_numbers.NewResult:
        # The plan is the rows, unless the test names one.
        self.cfg["experiments"]["E03"]["replicates"] = plan or synth.plan_of(rows)
        synth.write_csv(self.results / "runs" / "E03" / name, rows)
        return new_numbers.build_new(loaders.load_new(self.results), self.load_config(), self.results,
                                     resamples=300)

    def two_cells(self, **common):
        return rows_of("lru", "fcfs", 100.0, range(42, 47), **common) \
            + rows_of("auto_belady", "vft", 90.0, range(42, 47), **common)


class TestConfigKeyTwice(Base):
    def test_a_key_that_comes_twice_is_an_error(self) -> None:
        exp = json.dumps(CONFIG["experiments"]["E03"])
        metrics = json.dumps(CONFIG["experiments"]["E03"]["metrics"]["makespan_s"])
        entry = '{"reason": "the host lost power", "action": "exclude"}'
        texts = {
            # a second entry for the experiment would replace the first, with its failure rule
            "E03": '{"experiments": {"E03": %s, "E03": %s}}' % (exp, exp),
            # a second entry for a metric would change its scale
            "makespan_s": '{"experiments": {"E03": {"factors": [], "metrics": {"makespan_s": %s, "makespan_s": %s}}}}'
                          % (metrics, metrics),
            # a second entry for a run id would change what happens to the run
            "messy-00000000000000bd": '{"experiments": {"E03": {"factors": [], "metrics": {"makespan_s": %s}, '
                                      '"runs": {"messy-00000000000000bd": %s, "messy-00000000000000bd": %s}}}}'
                                      % (metrics, entry, entry),
            "experiments": '{"experiments": {}, "experiments": {}}',
        }
        for key, text in texts.items():
            self.config_path.write_text(text, encoding="utf-8")
            with self.assertRaises(config.ConfigError) as cm:
                new_numbers.load_config(self.config_path)
            self.assertIn(f"the key {key!r} comes twice", str(cm.exception))
        self.assertEqual(list(self.load_config().experiments), ["E03"])  # the same config with each key once


class TestWorkloadHash(Base):
    def test_empty_hash_in_a_run_of_a_contrast_is_an_error(self) -> None:
        # Both cells have an empty hash, and the two runs of each pair ran two workloads.
        rows = rows_of("lru", "fcfs", 100.0, range(42, 47), workload_sha="") \
            + rows_of("auto_belady", "vft", 90.0, range(42, 47), workload_sha="")
        for r in rows[5:]:
            r["workload_id"] = str(r["workload_id"]).replace("-s4", "-s14")
        with self.assertRaises(new_numbers.ComparableError) as cm:
            self.build(rows)
        self.assertIn("10 run(s) of the contrast have an empty workload_sha", str(cm.exception))

    def test_one_empty_hash_is_an_error_too(self) -> None:
        rows = self.two_cells()
        rows[7]["workload_sha"] = ""
        with self.assertRaises(new_numbers.ComparableError) as cm:
            self.build(rows)
        self.assertIn(f"1 run(s) of the contrast have an empty workload_sha ({rows[7]['run_id']})", str(cm.exception))

    def test_runs_with_a_hash_build(self) -> None:
        self.assertTrue([m for m in self.build(self.two_cells()).macros if m.name.endswith("MakespanGain")])


class TestNamedExtraFactor(Base):
    def test_row_without_a_named_cell_extra_factor_is_an_error(self) -> None:
        self.cfg["contrasts"] = []
        self.cfg["experiments"]["E03"]["factors"] = ["evict", "sched", "fleet_n", "x_fd_limit"]
        with_limit = rows_of("lru", "fcfs", 100.0, range(42, 47), extra="cpu_kv_gb=3.0;fd_limit=1024")
        without = rows_of("lru", "fcfs", 130.0, range(42, 45))
        with self.assertRaises(schema.RowError) as cm:
            self.build(with_limit + without)
        text = str(cm.exception)
        self.assertIn("E03: the config's factors name x_fd_limit, but 3 row(s) have no fd_limit in cell_extra", text)
        self.assertIn(str(without[0]["run_id"]), text)

    def test_every_row_with_the_factor_builds(self) -> None:
        self.cfg["contrasts"] = []
        self.cfg["experiments"]["E03"]["factors"] = ["evict", "sched", "fleet_n", "x_fd_limit"]
        rows = rows_of("lru", "fcfs", 100.0, range(42, 47), extra="cpu_kv_gb=3.0;fd_limit=1024") \
            + rows_of("lru", "fcfs", 120.0, range(42, 47), extra="cpu_kv_gb=3.0;fd_limit=65536")
        names = {m.name for m in self.build(rows).macros}
        self.assertIn("NumFleetLruFcfsNFourEightFdLimitOneZeroTwoFourMakespanSec", names)

    def test_a_named_factor_that_no_row_has_is_an_error(self) -> None:
        self.cfg["experiments"]["E03"]["factors"] = ["evict", "sched", "fleet_n", "x_swap_gb"]
        with self.assertRaises(schema.RowError):
            self.build(self.two_cells())


class TestPlainNumbers(Base):
    def test_only_a_plain_decimal_number_is_a_number(self) -> None:
        for text, want in (("10", 10.0), ("-0.5", -0.5), ("+3", 3.0), (".5", 0.5), ("5.", 5.0), ("1e3", 1000.0),
                           ("1.5E-2", 0.015), (" 7 ", 7.0)):
            self.assertEqual(schema.as_number(text), want, text)
            self.assertEqual(loaders.number(text), want, text)
            self.assertFalse(schema.odd_number_text(text), text)
        wide = "".join(chr(0xFF10 + int(d)) for d in "12")  # the digits 1 and 2 in full width
        for text in ("1_0", "1_000.5", wide, "0x10", "nan", "inf", "", "TIMEOUT", "1e", "1,000"):
            self.assertIsNone(schema.as_number(text), text)
            self.assertIsNone(loaders.number(text), text)
        self.assertEqual([t for t in ("1_0", wide, "nan", "TIMEOUT", "0x10") if schema.odd_number_text(t)],
                         ["1_0", wide])

    def test_value_that_python_reads_and_that_is_not_plain_is_refused(self) -> None:
        self.cfg["contrasts"] = []
        self.cfg["experiments"]["E03"]["metrics"]["nvme_read_gb"] = {"scale": "log", "better": "lower"}
        wide = "".join(chr(0xFF10 + int(d)) for d in "12")
        for text in ("1_0", wide):
            rows = rows_of("lru", "fcfs", 100.0, range(42, 47))
            for r in rows:
                r["nvme_read_gb"] = 10.0
            rows[2]["nvme_read_gb"] = text
            with self.assertRaises(schema.RowError) as cm:
                self.build(rows)
            self.assertIn("column nvme_read_gb", str(cm.exception))
            self.assertIn("is not a plain decimal number", str(cm.exception))

    def test_value_too_small_to_print_stops_with_a_clear_message(self) -> None:
        self.cfg["contrasts"] = []
        self.cfg["experiments"]["E03"]["metrics"]["nvme_read_gb"] = {"scale": "log", "better": "lower"}
        rows = rows_of("lru", "fcfs", 100.0, range(42, 47))
        for r in rows:
            r["nvme_read_gb"] = "5e-324"
        with self.assertRaises(new_numbers.ScaleError) as cm:
            self.build(rows)
        self.assertIn("nvme_read_gb: the cell value", str(cm.exception))
        self.assertIn("is too small to print", str(cm.exception))
        for r in rows:
            r["nvme_read_gb"] = "2.5e-7"  # small, and it can be printed
        got = {m.name: m.value for m in self.build(rows).macros}
        self.assertEqual([v for n, v in got.items() if "NvmeRead" in n], ["0.0000002500"])


class TestMetricNamedLikeAStatistic(Base):
    def test_metric_whose_token_is_a_statistic_name_is_refused(self) -> None:
        for column, token in (("seeds", "Seeds"), ("runs", "Runs"), ("blocks", "Blocks"), ("gain", "Gain")):
            self.cfg = json.loads(json.dumps(CONFIG))
            self.cfg["contrasts"] = []
            self.cfg["experiments"]["E03"]["metrics"][column] = {"scale": "linear"}
            rows = rows_of("lru", "fcfs", 100.0, range(42, 47))
            for r in rows:
                r[column] = 5
            with self.assertRaises(macros.MacroError) as cm:
                self.build(rows)
            self.assertIn(f"the column {column} gives the name token {token}, which is the name of a statistic",
                          str(cm.exception))


def density_rows(causes, **metrics):
    return [synth.make_row({"n_ok": 900 + s, "end_cause": c, "swap_full": 0, **metrics}, harness="density",
                           server="none", server_version="", model="", evict="none", sched="none", io_gate=0,
                           admit_order="none", sandbox_runtime="firecracker", offload=0, enforce_eager=0,
                           fleet_n=1024, seed=s) for s, c in enumerate(causes, 42)]


DENSITY = {"experiments": {"E03": {"factors": [], "metrics": {"n_ok": {"scale": "linear"}}}}}


class TestRunsThatCannotBeJudged(Base):
    def setUp(self) -> None:
        super().setUp()
        self.cfg["contrasts"] = []

    def failed(self, rows, name: str = "messy.csv") -> str:
        with self.assertRaises(failures.FailedRunError) as cm:
            self.build(rows, name)
        return str(cm.exception)

    def test_row_without_end_cause_stops_the_build_under_every_rule(self) -> None:
        rows = rows_of("lru", "fcfs", 100.0, range(42, 47))  # the fleet rule; every count is good
        for r in rows:
            del r["end_cause"]
        self.assertIn("5 run(s) failed", self.failed(rows))
        self.assertIn("no end_cause, so the failure rule cannot judge the run", self.failed(rows))
        self.cfg = json.loads(json.dumps(DENSITY))  # the density rule
        self.results = Path(self.tmp.name) / "density-results"
        rows = density_rows(["oom_kill"] * 3, oom_kills=5, status="FAILED")
        for r in rows:
            del r["end_cause"]
        self.assertIn("no end_cause, so the failure rule cannot judge the run", self.failed(rows, "density.csv"))
        self.cfg["experiments"]["E03"]["failure"] = "none"  # no rule by counts
        self.assertIn("no end_cause, so the failure rule cannot judge the run", self.failed(rows, "density.csv"))

    def test_listed_run_without_end_cause_is_named_in_the_report(self) -> None:
        rows = rows_of("lru", "fcfs", 100.0, range(42, 47))
        del rows[1]["end_cause"]
        synth.write_jsonl(self.results / "runs" / "E03" / "messy.jsonl", rows)
        self.cfg["experiments"]["E03"]["runs"] = {
            str(rows[1]["run_id"]): {"reason": "the harness of that day wrote no end cause", "action": "keep"}}
        res = new_numbers.build_new(loaders.load_new(self.results), self.load_config(), self.results, resamples=300)
        self.assertTrue(any("is kept: failed (no end_cause" in n and "the harness of that day" in n
                            for n in res.notes))

    def test_count_that_is_not_a_number_is_a_row_error(self) -> None:
        rows = rows_of("lru", "fcfs", 100.0, range(42, 47))
        rows[2]["errors"] = "many"
        with self.assertRaises(schema.RowError) as cm:
            self.build(rows)
        self.assertIn("column errors is a count and must hold a number, got 'many'", str(cm.exception))
        self.assertTrue(schema.is_count("errors") and schema.is_count("oom_kills") and schema.is_count("n_ok"))
        self.assertFalse(schema.is_count("makespan_s") or schema.is_count("first_error"))

    def test_count_column_that_is_there_and_empty_cannot_be_judged(self) -> None:
        rows = rows_of("lru", "fcfs", 100.0, range(42, 47))
        rows[2]["errors"] = ""
        text = self.failed(rows)
        self.assertIn("1 run(s) failed", text)
        self.assertIn("no errors value, so the failure rule cannot judge the run", text)

    def test_completed_turns_without_planned_turns_cannot_be_judged(self) -> None:
        rows = rows_of("lru", "fcfs", 100.0, range(42, 47))
        for r in rows:
            del r["planned_turns"]
            r["completed_turns"] = 3
        self.assertIn("no planned turns", self.failed(rows))
        self.assertIn("so completed_turns cannot be judged", self.failed(rows))
        self.cfg["experiments"]["E03"]["planned_turns"] = 3  # the config can give them
        self.assertTrue(self.build(rows).macros)

    def test_oom_kill_without_swap_full_cannot_be_judged(self) -> None:
        self.cfg = json.loads(json.dumps(DENSITY))
        rows = density_rows(["oom_kill"] * 3)
        for r in rows:
            del r["swap_full"]
        text = self.failed(rows, "density.csv")
        self.assertIn("end_cause=oom_kill with no swap_full, so the limit that ended the run is not known", text)
        self.assertTrue(self.build(density_rows(["oom_kill"] * 3), "density.csv").macros)

    def test_config_cannot_make_a_broken_harness_a_valid_end(self) -> None:
        for cause in config.NEVER_VALID_ENDS:
            self.cfg = json.loads(json.dumps(DENSITY))
            self.cfg["experiments"]["E03"]["end_causes"] = {"valid": ["oom_kill", cause],
                                                            "reason": "a try to count a broken run"}
            with self.assertRaises(config.ConfigError) as cm:
                self.load_config()
            self.assertIn(f"end_causes.valid cannot hold {cause}", str(cm.exception))
        self.assertEqual(config.NEVER_VALID_ENDS, ("harness_error", "sweep_failed", "rpc_timeout"))

    def test_reason_of_an_own_end_list_is_in_the_report(self) -> None:
        self.cfg = json.loads(json.dumps(DENSITY))
        self.cfg["experiments"]["E03"]["end_causes"] = {"valid": ["oom_kill", "ttft_limit"],
                                                        "reason": "the first-token limit is this experiment's stop"}
        res = self.build(density_rows(["oom_kill", "ttft_limit", "oom_kill"]), "density.csv")
        self.assertIn("E03: the config gives the experiment its own valid ends (oom_kill, ttft_limit). Reason in "
                      "the config: the first-token limit is this experiment's stop", res.notes)

    def test_first_error_on_a_good_run_gets_a_note(self) -> None:
        rows = rows_of("lru", "fcfs", 100.0, range(42, 47))
        for r in rows:
            r["first_error"] = ""
        self.assertFalse([n for n in self.build(rows).notes if "first_error" in n])
        rows[3]["first_error"] = "timeout after 600 s"
        notes = [n for n in self.build(rows).notes if "first_error" in n]
        self.assertEqual(notes, [f"E03: run {rows[3]['run_id']} counts as a good run, and its first_error is not empty"])


class TestStall(Base):
    def setUp(self) -> None:
        super().setUp()
        self.cfg = json.loads(json.dumps(DENSITY))

    def test_stall_with_its_limit_is_a_valid_end_of_a_density_run(self) -> None:
        for limit in schema.STALL_LIMITS:
            rows = density_rows(["oom_kill", "step_timeout", "target_reached"], stall_limit="")
            rows[1]["stall_limit"] = limit
            got = {m.name: m.value for m in self.build(rows, "density.csv").macros}
            self.assertEqual((got["NumDenSeeds"], got["NumDenFailed"]), ("3", "0"), limit)
        self.assertEqual(schema.STALL_LIMITS, ("memory.max", "memory.high"))

    def test_step_timeout_without_the_limit_stays_a_failed_run(self) -> None:
        for rows in (density_rows(["oom_kill", "step_timeout"]), density_rows(["oom_kill", "step_timeout"],
                                                                              stall_limit="")):
            with self.assertRaises(failures.FailedRunError) as cm:
                self.build(rows, "density.csv")
            self.assertIn("failed (end_cause=step_timeout)", str(cm.exception))

    def test_stall_limit_is_one_of_the_two_memory_limits(self) -> None:
        rows = density_rows(["oom_kill", "step_timeout"], stall_limit="")
        rows[1]["stall_limit"] = "cpu.max"
        with self.assertRaises(schema.RowError) as cm:
            self.build(rows, "density.csv")
        self.assertIn("stall_limit must be empty or one of memory.max, memory.high, got 'cpu.max'", str(cm.exception))

    def test_stall_is_a_failed_run_in_a_latency_experiment(self) -> None:
        self.cfg = json.loads(json.dumps(CONFIG))
        self.cfg["contrasts"] = []
        rows = rows_of("lru", "fcfs", 100.0, range(42, 47), )
        for r in rows:
            r["stall_limit"] = ""
        rows[0]["end_cause"], rows[0]["stall_limit"] = "step_timeout", "memory.max"
        with self.assertRaises(failures.FailedRunError) as cm:
            self.build(rows)
        self.assertIn("failed (end_cause=step_timeout)", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
