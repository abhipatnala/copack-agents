"""Tests for what makes a cell and what its runs must share.

One build for every run of an experiment. The trace seed pairs runs and does
not name a cell. The open-file limit names a cell. A density experiment's
valid ends.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import config, failures, loaders, macros, new_numbers, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_macros import CONFIG  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
EXAMPLE = REPO / "analysis" / "contrasts.example.json"
GOOD = {"errors": 0, "oom_kills": 0, "verified_agents": 48, "completed_turns": 192, "planned_turns": 192}
OTHER_BUILD = {"server_version": "0.36.0"}


def rows_of(evict: str, sched: str, base: float, runs, extra: str = "cpu_kv_gb=3.0", **common):
    """Rows of one cell. ``runs`` is a list of seeds, or of (seed, trace seed)."""
    out = []
    for i, run in enumerate(runs):
        seed, trace = run if isinstance(run, tuple) else (run, None)
        cell_extra = extra if trace is None else f"{extra};trace_seed={trace}"
        out.append(synth.make_row({"makespan_s": base + 3 * i, "gen_toks_per_s": 4000.0 / (base + i),
                                   "vllm_total_kv_hit_pct": 50.0 + i, **GOOD}, evict=evict, sched=sched,
                                  seed=seed, fleet_n=48, cell_extra=cell_extra, **common))
    return out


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


class TestOneBuild(Base):
    def setUp(self) -> None:
        super().setUp()
        self.cfg["contrasts"] = []  # no contrast compares the cells

    def test_two_cells_from_two_builds_stop_the_build_without_a_contrast(self) -> None:
        for column, value in (("commit", "0" * 40), ("server_version", "0.36.0"), ("kernel", "6.9.0-generic"),
                              ("fc_version", "1.8.0")):
            rows = rows_of("lru", "fcfs", 100.0, range(42, 47)) \
                + rows_of("arc", "fcfs", 90.0, range(42, 47), **{column: value})
            with self.assertRaises(new_numbers.ComparableError) as cm:
                self.build(rows)
            text = str(cm.exception)
            self.assertIn(f"E03: the runs come from 2 builds (they differ in {column})", text)
            self.assertIn("0 cell(s) hold rows of more than one build", text)
            # The message says which values, with the count of runs of each.
            self.assertIn(f"The values: {column}: ", text)
            self.assertIn(f"{value} (5 run(s))", text)
            self.assertIn("build_difference", text)

    def test_one_cell_with_rows_of_two_builds_stops_the_build(self) -> None:
        rows = rows_of("lru", "fcfs", 100.0, range(42, 46)) + rows_of("lru", "fcfs", 112.0, [46], **OTHER_BUILD)
        self.assertEqual(len({loaders.cell_key(r) for r in rows}), 1)
        with self.assertRaises(new_numbers.ComparableError) as cm:
            self.build(rows)
        self.assertIn("1 cell(s) hold rows of more than one build", str(cm.exception))
        # A run that the config excludes is in no number, so its build does not count.
        self.cfg["experiments"]["E03"]["runs"] = {
            str(rows[-1]["run_id"]): {"reason": "the server was updated before this run", "action": "exclude"}}
        got = {m.name: m.value for m in self.build(rows).macros}
        self.assertEqual(got["NumFleetSeeds"], "4")
        self.assertEqual([v for n, v in got.items() if n.endswith("Failed")], ["1"])

    def test_reason_on_the_experiment_builds_with_a_note(self) -> None:
        rows = rows_of("lru", "fcfs", 100.0, range(42, 47)) \
            + rows_of("arc", "fcfs", 90.0, range(42, 47), **OTHER_BUILD)
        self.cfg["experiments"]["E03"]["build_difference"] = "the fix for the server crash is in 0.36.0 only"
        res = self.build(rows)
        self.assertIn("NumFleetArcFcfsNFourEightMakespanSec", {m.name for m in res.macros})
        notes = [n for n in res.notes if "builds" in n]
        self.assertEqual(notes, ["E03: the runs come from 2 builds (they differ in server_version); 0 cell(s) hold "
                                 "rows of more than one build. Reason in the config: the fix for the server crash "
                                 "is in 0.36.0 only"])

    def test_reason_is_a_key_of_the_experiment_and_not_of_a_contrast(self) -> None:
        self.cfg = json.loads(json.dumps(CONFIG))
        self.cfg["contrasts"][0]["build_difference"] = "a reason in the old place"
        with self.assertRaises(config.ConfigError) as cm:
            self.load_config()
        self.assertIn("unknown key(s) ['build_difference']", str(cm.exception))
        del self.cfg["contrasts"][0]["build_difference"]
        for bad in ("", "  ", 1, None):
            self.cfg["experiments"]["E03"]["build_difference"] = bad
            with self.assertRaises(config.ConfigError):
                self.load_config()
        self.cfg["experiments"]["E03"]["build_difference"] = "two kernels by design"
        self.assertEqual(self.load_config().experiments["E03"]["build_difference"], "two kernels by design")


class TestTraceSeed(Base):
    def test_trace_seed_does_not_split_a_cell(self) -> None:
        rows = rows_of("lru", "fcfs", 100.0, [(42, t) for t in range(1, 6)])
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        new = loaders.load_new(self.results)
        cells = new.of("E03")
        self.assertEqual(len(cells), 1)
        self.assertEqual(sorted(cells[0].runs), [("", 42, str(t)) for t in range(1, 6)])
        self.assertNotIn("x_trace_seed", dict(cells[0].key))
        self.assertIn("trace_seed", loaders.CONTRACT_CELL_EXTRA_KEYS)
        self.assertEqual([n for n in new.notes if "cell_extra key" in n], [])

    def test_same_seed_and_trace_seed_twice_is_a_duplicate(self) -> None:
        rows = rows_of("lru", "fcfs", 100.0, [(42, 1), (42, 2)]) + rows_of("lru", "fcfs", 150.0, [(42, 2)])
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        with self.assertRaises(loaders.DuplicateRowError) as cm:
            loaders.load_new(self.results)
        self.assertIn("(42:t2)", str(cm.exception))

    def test_a_pair_is_the_same_seed_and_trace_seed(self) -> None:
        # Both cells have trace seeds 1 to 5, and the treatment's runs are 10% faster.
        base = rows_of("lru", "fcfs", 100.0, [(42, t) for t in range(1, 6)])
        treat = rows_of("auto_belady", "vft", 90.0, [(42, t) for t in range(5, 0, -1)])  # written in another order
        for t in treat:
            b = next(b for b in base if loaders.run_key(b) == loaders.run_key(t))
            t["makespan_s"] = 0.9 * float(b["makespan_s"])  # type: ignore[arg-type]
        res = self.build(base + treat)
        row = next(r for r in res.stop_rule if r["metric"] == "makespan_s")
        self.assertEqual((row["pairs"], row["value"], row["lo"]), ("5", "10.0", ""))  # the same ratio in every pair
        self.assertEqual([m.name for m in res.macros if "Trace" in m.name], [])
        macros.check(res.macros)

    def test_seeds_counts_the_run_seed_with_the_trace_seed(self) -> None:
        # One run seed and five trace seeds are five draws. Two run seeds by two trace seeds are four.
        got = {m.name: m.value for m in self.build(
            rows_of("lru", "fcfs", 100.0, [(42, t) for t in range(1, 6)])
            + rows_of("auto_belady", "vft", 90.0, [(42, t) for t in range(1, 6)])).macros}
        self.assertEqual(got["NumFleetSeeds"], "5")
        self.cfg["contrasts"] = []
        got = {m.name: m.value for m in self.build(
            rows_of("lru", "fcfs", 100.0, [(s, t) for s in (42, 43) for t in (1, 2)])).macros}
        self.assertEqual(got["NumFleetSeeds"], "4")


class TestFdLimit(Base):
    def test_fd_limit_names_the_cell_and_gets_no_note(self) -> None:
        rows = rows_of("lru", "fcfs", 100.0, range(42, 45), extra="cpu_kv_gb=3.0;fd_limit=4096") \
            + rows_of("lru", "fcfs", 100.0, range(42, 45), extra="cpu_kv_gb=3.0;fd_limit=65536")
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        new = loaders.load_new(self.results)
        self.assertIn("fd_limit", loaders.CONTRACT_CELL_EXTRA_KEYS)
        self.assertNotIn("fd_limit", loaders.NUISANCE_EXTRA)
        self.assertEqual([n for n in new.notes if "cell_extra key" in n], [])
        self.assertEqual(sorted(dict(c.key)["x_fd_limit"] for c in new.of("E03")), ["4096", "65536"])


class TestDensityEnds(Base):
    def density_rows(self, causes):
        return [synth.make_row({"n_ok": 900 + s, "end_cause": c, "swap_full": 0}, harness="density", server="none",
                               server_version="", model="", evict="none", sched="none", io_gate=0,
                               admit_order="none", sandbox_runtime="firecracker", offload=0, enforce_eager=0,
                               fleet_n=1024, seed=s) for s, c in enumerate(causes, 42)]

    def test_limits_of_the_system_are_valid_and_limits_of_the_harness_are_not(self) -> None:
        self.cfg = {"experiments": {"E03": {"factors": [], "metrics": {"n_ok": {"scale": "linear"}}}}}
        res = self.build(self.density_rows(["target_reached", "oom_kill", "admission_timeout", "disk_full"]),
                         "density.csv")
        got = {m.name: m.value for m in res.macros}
        self.assertEqual((got["NumDenSeeds"], got["NumDenFailed"]), ("4", "0"))
        for cause in ("step_timeout", "ttft_limit", "harness_error", "sweep_failed", "rpc_timeout"):
            with self.assertRaises(failures.FailedRunError) as cm:
                self.build(self.density_rows(["oom_kill", cause]), "density.csv")
            self.assertIn(f"end_cause={cause}", str(cm.exception))

    def test_oom_with_full_swap_is_a_valid_end(self) -> None:
        rows = self.density_rows(["oom_kill", "oom_kill"])
        rows[1]["swap_full"] = 1
        self.cfg = {"experiments": {"E03": {"factors": [], "metrics": {"n_ok": {"scale": "linear"}}}}}
        self.assertEqual({m.name: m.value for m in self.build(rows, "density.csv").macros}["NumDenFailed"], "0")

    def test_example_config_writes_the_default_out_as_a_setting(self) -> None:
        cfg = new_numbers.load_config(EXAMPLE)
        density = {e: s for e, s in cfg.experiments.items() if s.get("failure") == "density"}
        self.assertEqual(list(density), ["E01"])
        ends = density["E01"]["end_causes"]
        self.assertEqual(tuple(ends["valid"]), config.VALID_ENDS["density"])
        self.assertEqual(set(ends["valid"]), {"target_reached", "oom_kill", "admission_timeout", "disk_full"})
        self.assertTrue(ends["reason"].strip())
        # It is a setting: the experiment's own list wins over the default of the rule.
        row = self.density_rows(["disk_full"])[0]
        self.assertEqual(failures.run_failure("density", row, density["E01"]), [])
        own = dict(density["E01"], end_causes={"valid": ["oom_kill"], "reason": "a disk limit is a set-up fault here"})
        self.assertEqual(failures.run_failure("density", row, own), ["end_cause=disk_full"])


if __name__ == "__main__":
    unittest.main()
