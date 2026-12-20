"""Tests for replicates: one value per replicate, and one set of replicates per experiment.

A replicate is a seed with its trace seed. The config names the plan of an
experiment. Every cell is left with the same replicates, so that a reader can
work a printed Gain out from the two printed cell values.
"""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import config, loaders, macros, new_numbers, stats, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_cells import rows_of  # noqa: E402
from test_analysis_macros import CONFIG  # noqa: E402

SEEDS = range(42, 47)
PLAN = {"seeds": [42, 43, 44, 45, 46]}
BASE = "NumFleetLruFcfsNFourEightMakespanSec"
TREAT = "NumFleetAbVftNFourEightMakespanSec"
GAIN = "NumFleetAbVftNFourEightMakespanGain"


def in_block(block: int, evict: str, sched: str, base: float, runs=SEEDS, **common):
    return rows_of(evict, sched, base, runs, extra=f"block={block};cpu_kv_gb=3.0", **common)


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.config_path = Path(self.tmp.name) / "contrasts.json"
        self.cfg = json.loads(json.dumps(CONFIG))
        self.spec = self.cfg["experiments"]["E03"]

    def load_config(self) -> config.Config:
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        return new_numbers.load_config(self.config_path)

    def build(self, rows, plan=None) -> new_numbers.NewResult:
        self.spec["replicates"] = plan or PLAN
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        return new_numbers.build_new(loaders.load_new(self.results), self.load_config(), self.results,
                                     resamples=300)

    def stopped(self, rows, plan=None) -> str:
        with self.assertRaises(new_numbers.ReplicateError) as cm:
            self.build(rows, plan)
        return str(cm.exception)


def reader_gain(got: dict[str, str]) -> float:
    """The gain that a reader works out from the two printed cell values (lower is better)."""
    return 100.0 * (1.0 - macros.number(got[TREAT]) / macros.number(got[BASE]))


class TestOneValuePerReplicate(Base):
    BLOCKS = {"seeds": [42, 43, 44, 45, 46], "blocks": ["1", "2"]}

    def test_replicate_values(self) -> None:
        runs = {("1", 42, ""): 100.0, ("2", 42, ""): 400.0, ("1", 43, ""): 0.1 + 0.2, ("1", 42, "7"): 9.0}
        got = new_numbers.replicate_values(runs, "log")
        self.assertEqual(sorted(got), [(42, ""), (42, "7"), (43, "")])
        self.assertAlmostEqual(got[(42, "")], 200.0, places=9)  # the geometric mean of its two blocks
        self.assertEqual(got[(43, "")], 0.1 + 0.2)  # one run: the value as it is, with no log and back
        self.assertEqual(new_numbers.replicate_values(runs, "linear")[(42, "")], 250.0)

    def test_cell_interval_uses_the_number_of_replicates(self) -> None:
        self.cfg["contrasts"] = []
        rows = in_block(1, "lru", "fcfs", 100.0) + in_block(2, "lru", "fcfs", 140.0)
        got = {m.name: m.value for m in self.build(rows, self.BLOCKS).macros}
        self.assertEqual((got["NumFleetSeeds"], got["NumFleetRuns"], got["NumFleetBlocks"]), ("5", "10", "2"))
        by = {}
        for r in rows:
            by.setdefault(r["seed"], []).append(math.log(float(r["makespan_s"])))
        logs = [sum(v) / 2.0 for v in by.values()]  # one value per replicate
        half = stats.t975(4) * stats.sd(logs) / math.sqrt(5)  # 4 degrees of freedom, not 9
        want = [math.exp(stats.mean(logs) + d) for d in (0.0, -half, half)]
        for name, value in zip((BASE, BASE + "Lo", BASE + "Hi"), want):
            self.assertAlmostEqual(macros.number(got[name]), value, delta=0.06, msg=name)
        ten = stats.cell_interval([float(r["makespan_s"]) for r in rows], "log", seed="x")
        self.assertGreater(abs(ten.lo - want[1]), 0.5)  # ten values as ten draws give another interval

    def test_gain_has_one_log_ratio_per_replicate(self) -> None:
        base = in_block(1, "lru", "fcfs", 100.0) + in_block(2, "lru", "fcfs", 140.0)
        treat = in_block(1, "auto_belady", "vft", 90.0) + in_block(2, "auto_belady", "vft", 120.0)
        rng = random.Random(8)
        for r in treat:
            r["makespan_s"] = round(float(r["makespan_s"]) * math.exp(rng.gauss(0.0, 0.05)), 2)
        res = self.build(base + treat, self.BLOCKS)
        got = {m.name: m.value for m in res.macros}
        row = next(r for r in res.stop_rule if r["metric"] == "makespan_s")
        self.assertEqual(row["pairs"], "5")
        ratio = {}
        for a, b in zip(treat, base):
            self.assertEqual(loaders.run_key(a), loaders.run_key(b))
            ratio.setdefault(a["seed"], []).append(math.log(float(a["makespan_s"]) / float(b["makespan_s"])))
        logs = [sum(v) / 2.0 for v in ratio.values()]
        half = stats.t975(4) * stats.sd(logs) / math.sqrt(5)
        want = [100.0 * (1.0 - math.exp(stats.mean(logs) + d)) for d in (0.0, half, -half)]
        for name, value in zip((GAIN, GAIN + "Lo", GAIN + "Hi"), want):
            self.assertAlmostEqual(macros.number(got[name]), value, delta=0.06, msg=name)
        self.assertAlmostEqual(reader_gain(got), macros.number(got[GAIN]), delta=0.1 + 1e-9)

    def test_rows_with_a_block_beside_rows_without_one_stop_the_build(self) -> None:
        self.cfg["contrasts"] = []
        rows = rows_of("lru", "fcfs", 100.0, SEEDS) + in_block(1, "lru", "fcfs", 300.0, [44])
        text = self.stopped(rows, {"seeds": [42, 43, 44, 45, 46], "blocks": ["1"]})
        self.assertIn("E03: some rows name a block in cell_extra and others do not", text)

    def test_rows_with_a_trace_seed_beside_rows_without_one_stop_the_build(self) -> None:
        self.cfg["contrasts"] = []
        rows = rows_of("lru", "fcfs", 100.0, [42, 43]) + rows_of("lru", "fcfs", 100.0, [(43, 7)])
        text = self.stopped(rows, {"seeds": [42, 43], "trace_seeds": ["7"]})
        self.assertIn("E03: some rows name a trace_seed in cell_extra and others do not", text)


class TestUnbalancedBlocks(Base):
    """An unbalanced design: two blocks that hold different seeds."""

    PLAN = {"seeds": list(range(1, 11)), "blocks": ["1", "2"]}

    def rows(self):
        return (in_block(1, "lru", "fcfs", 100.0, range(1, 6)) + in_block(2, "lru", "fcfs", 150.0, range(6, 11))
                + in_block(1, "auto_belady", "vft", 80.0, range(1, 6))
                + in_block(2, "auto_belady", "vft", 120.0, range(6, 11)))

    def test_cell_whose_blocks_hold_different_replicates_stops_the_build(self) -> None:
        text = self.stopped(self.rows(), self.PLAN)
        self.assertIn("E03: 20 planned run(s) have no row (AbVftNFourEight 2/1; LruFcfsNFourEight 2/1;", text)
        self.assertIn("when the blocks of a cell hold different replicates by design, list the cell under "
                      "unbalanced_cells", text)

    def test_listed_cell_prints_its_value_with_no_interval(self) -> None:
        self.spec["unbalanced_cells"] = [
            {"cell": {"evict": "lru"}, "reason": "the second host ran other seeds"},
            {"cell": {"evict": "auto_belady"}, "reason": "the second host ran other seeds"}]
        res = self.build(self.rows(), self.PLAN)
        got = {m.name: m.value for m in res.macros}
        for name in (BASE, TREAT, GAIN):
            self.assertIn(name, got)
            self.assertNotIn(name + "Lo", got)
            self.assertNotIn(name + "Hi", got)
        self.assertEqual((got["NumFleetSeeds"], got["NumFleetBlocks"], got["NumFleetLeftOut"]), ("10", "2", "0"))
        self.assertAlmostEqual(reader_gain(got), macros.number(got[GAIN]), delta=0.1 + 1e-9)
        self.assertIn("E03 LruFcfsNFourEight: the blocks of the cell need not hold the same replicates. Reason in "
                      "the config: the second host ran other seeds", res.notes)
        self.assertTrue(any("its blocks do not hold the same replicates, so no interval" in n for n in res.notes))
        self.assertTrue(any("is listed under unbalanced_cells, so Gain has no interval" in n for n in res.notes))
        # The stop-rule table says why the row has no interval. It does not ask for more seeds.
        row = next(r for r in res.stop_rule if r["metric"] == "makespan_s")
        self.assertEqual((row["pairs"], row["lo"], row["hi"], row["rule_half_width"]), ("10", "", "", ""))
        self.assertEqual(row["decision"], "no interval: the blocks hold different replicates")

    def test_listed_cell_still_needs_every_replicate(self) -> None:
        self.cfg["contrasts"] = []
        self.spec["unbalanced_cells"] = [{"cell": {"evict": "lru"}, "reason": "the second host ran other seeds"}]
        rows = in_block(1, "lru", "fcfs", 100.0, range(1, 6)) + in_block(2, "lru", "fcfs", 150.0, range(6, 10))
        self.assertIn("E03: 2 planned run(s) have no row (LruFcfsNFourEight 1/10; LruFcfsNFourEight 2/10)",
                      self.stopped(rows, self.PLAN))


class TestOneSetOfReplicates(Base):
    def two_cells(self, treat_seeds=SEEDS):
        return rows_of("lru", "fcfs", 100.0, SEEDS) + rows_of("auto_belady", "vft", 90.0, treat_seeds)

    def test_config_must_name_the_plan(self) -> None:
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", self.two_cells())
        del self.spec["replicates"]
        with self.assertRaises(config.ConfigError) as cm:
            new_numbers.build_new(loaders.load_new(self.results), self.load_config(), self.results, resamples=300)
        self.assertIn("E03: the config must name the planned replicates of the experiment", str(cm.exception))

    def test_plan_is_checked_when_the_config_is_read(self) -> None:
        bad_plans = ({}, {"seeds": []}, {"seeds": [42, 42]}, {"seeds": ["42"]}, {"seeds": [42], "lanes": [1]},
                     {"seeds": [42], "blocks": []}, {"seeds": [42], "trace_seeds": [""]}, {"seeds": [42.5]},
                     {"seeds": [42], "blocks": [1, "1"]})
        for plan in bad_plans:
            self.spec["replicates"] = plan
            with self.assertRaises(config.ConfigError, msg=plan):
                self.load_config()
        self.spec["replicates"] = {"seeds": [42, 43], "trace_seeds": [7, "8"], "blocks": [1, 2]}
        self.assertEqual(config.planned(self.load_config().experiments["E03"]),
                         (["1", "2"], [(42, "7"), (42, "8"), (43, "7"), (43, "8")]))
        for absent in ({"47": "no such replicate"}, {"42:t9": "no such trace seed"}, {"42:t7": ""}):
            self.spec["absent"] = absent
            with self.assertRaises(config.ConfigError, msg=absent):
                self.load_config()
        self.spec["absent"] = {"42:t7": "the host lost power"}
        self.spec["unbalanced_cells"] = [{"cell": {"evict": "lru"}}]
        with self.assertRaises(config.ConfigError):
            self.load_config()

    def test_planned_run_with_no_row_stops_the_build(self) -> None:
        text = self.stopped(self.two_cells([42, 43, 45, 46]))
        self.assertIn("E03: 1 planned run(s) have no row (AbVftNFourEight 44). List the replicate under absent "
                      "with a reason", text)

    def test_row_outside_the_plan_stops_the_build(self) -> None:
        text = self.stopped(self.two_cells(), {"seeds": [42, 43, 44, 45]})
        self.assertIn("E03: 1 run(s) are not in the plan that the config's replicates name", text)
        self.assertIn("[46]", text)

    def test_listed_absent_run_takes_its_replicate_out_of_every_cell(self) -> None:
        rows = self.two_cells([42, 43, 45, 46])
        slow = next(r for r in rows if r["evict"] == "lru" and r["seed"] == 44)
        slow["makespan_s"] = 900.0  # the baseline run of the absent pair; it would move the baseline cell
        self.spec["absent"] = {"44": "the host lost power before the treatment run"}
        res = self.build(rows)
        got = {m.name: m for m in res.macros}
        self.assertEqual((got["NumFleetSeeds"].value, got["NumFleetLeftOut"].value), ("4", "1"))
        self.assertNotIn(str(slow["run_id"]), got[BASE].src)
        self.assertIn(str(slow["run_id"]), got["NumFleetLeftOut"].src)
        self.assertLess(macros.number(got[BASE].value), 120.0)
        values = {name: m.value for name, m in got.items()}
        self.assertAlmostEqual(reader_gain(values), macros.number(values[GAIN]), delta=0.1 + 1e-9)
        self.assertEqual(next(r for r in res.stop_rule if r["metric"] == "makespan_s")["pairs"], "4")
        self.assertIn("E03: replicate 44 is absent (1 planned run(s) have no row). Reason in the config: the host "
                      "lost power before the treatment run", res.notes)
        self.assertIn("E03: 1 of the 5 planned replicate(s) are out of every cell, because one of their runs is "
                      "absent or excluded: 44", res.notes)

    def test_excluded_run_in_one_block_takes_the_replicate_out_of_both_blocks(self) -> None:
        rows = (in_block(1, "lru", "fcfs", 100.0) + in_block(2, "lru", "fcfs", 140.0)
                + in_block(1, "auto_belady", "vft", 90.0) + in_block(2, "auto_belady", "vft", 120.0))
        hit = next(r for r in rows if r["evict"] == "lru" and r["seed"] == 45 and "block=2" in str(r["cell_extra"]))
        hit["errors"] = 2
        self.spec["runs"] = {str(hit["run_id"]): {"reason": "the server crashed", "action": "exclude"}}
        res = self.build(rows, {"seeds": [42, 43, 44, 45, 46], "blocks": ["1", "2"]})
        got = {m.name: m.value for m in res.macros}
        self.assertEqual((got["NumFleetSeeds"], got["NumFleetRuns"], got["NumFleetBlocks"], got["NumFleetLeftOut"]),
                         ("4", "8", "2", "1"))
        self.assertEqual((got["NumFleetLruFcfsNFourEightFailed"], got["NumFleetAbVftNFourEightFailed"]), ("1", "0"))
        self.assertAlmostEqual(reader_gain(got), macros.number(got[GAIN]), delta=0.1 + 1e-9)

    def test_one_replicate_gives_a_diff_with_no_interval(self) -> None:
        self.cfg["contrasts"][0]["metrics"] = {"vllm_total_kv_hit_pct": "diff"}
        rows = rows_of("lru", "fcfs", 100.0, [42]) + rows_of("auto_belady", "vft", 90.0, [42])
        rows[1]["vllm_total_kv_hit_pct"] = 62.5
        got = {m.name: m.value for m in self.build(rows, {"seeds": [42]}).macros}
        self.assertEqual(got["NumFleetAbVftNFourEightVllmTotalKvHitDiff"], "12.5")
        self.assertNotIn("NumFleetAbVftNFourEightVllmTotalKvHitDiffLo", got)

    def test_absent_entry_for_a_replicate_that_ran_is_named(self) -> None:
        self.spec["absent"] = {"44": "written before the run was made"}
        res = self.build(self.two_cells())
        got = {m.name: m.value for m in res.macros}
        self.assertEqual((got["NumFleetSeeds"], got["NumFleetLeftOut"]), ("5", "0"))
        self.assertIn("E03: the config lists replicate 44 as absent, but every planned run of it has a row, so it "
                      "stays", res.notes)

    def test_reader_can_work_the_gain_out_from_the_two_cells(self) -> None:
        # Invented data sets in which one run failed or is absent. Before, Gain used the common
        # pairs and the cells used all runs, so the two could differ by tens of points.
        worst = 0.0
        for trial in range(40):
            rng = random.Random(f"reader:{trial}")
            rows = self.two_cells()
            for r in rows:
                r["makespan_s"] = round(100.0 * math.exp(rng.gauss(0.0, 0.6)) * (0.85 if r["evict"] != "lru" else 1.0), 2)
            hit = rows[rng.randrange(len(rows))]
            self.spec.pop("absent", None)
            self.spec["runs"] = {}
            if trial % 2:
                rows = [r for r in rows if r is not hit]
                self.spec["absent"] = {str(hit["seed"]): "the run was not made"}
            else:
                hit["errors"] = 3
                self.spec["runs"] = {str(hit["run_id"]): {"reason": "the server crashed", "action": "exclude"}}
            got = {m.name: m.value for m in self.build(rows).macros}
            self.assertEqual((got["NumFleetSeeds"], got["NumFleetLeftOut"]), ("4", "1"), trial)
            gap = abs(reader_gain(got) - macros.number(got[GAIN]))
            worst = max(worst, gap)
            self.assertLessEqual(gap, 0.1 + 1e-9, trial)
        print(f"reader's gain against the printed Gain, 40 data sets with one run out: largest gap {worst:.2f}")


class TestFilesThatAreNotRead(Base):
    def test_file_that_is_neither_read_nor_a_side_file_gets_a_note(self) -> None:
        folder = self.results / "runs" / "E03"
        rows = rows_of("lru", "fcfs", 100.0, SEEDS)
        synth.write_csv(folder / "messy.csv", rows)
        for name in ("messy-failed.CSV", "messy-failed.csv.bak", "messy-failed.json"):
            synth.write_csv(folder / name, rows_of("lru", "fcfs", 500.0, [47]))
        (folder / "commands.csv").write_text("schema,run_id,agent_id,turn,step\n", encoding="utf-8")
        notes = [n for n in loaders.load_new(self.results).notes if "is not read" in n]
        self.assertEqual(notes, [f"results/runs/E03/{name}: the file is not read: it is not a .csv or .jsonl "
                                 "results file and not a known side file"
                                 for name in ("messy-failed.CSV", "messy-failed.csv.bak", "messy-failed.json")])


class TestWorkloadIds(Base):
    """The workload ids that the fleet harness writes."""

    def test_run_with_a_trace_seed_beside_runs_without_one_stops_the_build(self) -> None:
        # The id of seed 43 without a trace seed and the id of trace seed 7 can name the same
        # workload or two workloads. The build does not guess which runs pair.
        self.cfg["contrasts"] = []
        rows = rows_of("lru", "fcfs", 100.0, [42, 43]) + rows_of("lru", "fcfs", 100.0, [(43, 7)])
        for r, workload_id in zip(rows, ("messy-n48-s42", "messy-n48-s43", "messy-n48-s7")):
            r["workload_id"] = workload_id
        self.assertEqual(len({loaders.cell_key(r) for r in rows}), 1)
        text = self.stopped(rows, {"seeds": [42, 43], "trace_seeds": ["7"]})
        self.assertIn("some rows name a trace_seed in cell_extra and others do not", text)
        self.assertEqual({m.name: m.value for m in self.build(rows[:2], {"seeds": [42, 43]}).macros}["NumFleetSeeds"],
                         "2")

    def key(self, workload_id: str, seed: int, extra: str = "cpu_kv_gb=3.0", sha: str = "", n: int = 48):
        return loaders.cell_key(synth.make_row({"makespan_s": 1.0}, workload_id=workload_id, seed=seed, fleet_n=n,
                                               cell_extra=extra, workload_sha=sha))

    def test_seed_and_trace_seed_in_a_real_id_do_not_split_a_cell(self) -> None:
        # A synthetic run: messy-n<N>-s<S>, where S is the run seed, or the trace seed when one is given.
        plain = self.key("messy-n48-s42", 42)
        self.assertEqual(plain, self.key("messy-n48-s43", 43))
        self.assertEqual(plain, self.key("messy-n48-s7", 43, "cpu_kv_gb=3.0;trace_seed=7"))
        self.assertEqual(dict(plain)["workload"], "messy")
        # A run from a fleet file: the file's own id for every seed, and one hash.
        sha = "d53bcd6c427c1e9e"
        replay = self.key("example-n3-s42", 42, sha=sha, n=3)
        self.assertEqual(replay, self.key("example-n3-s42", 43, sha=sha, n=3))
        self.assertEqual(replay, self.key("example-n3-s42", 43, "cpu_kv_gb=3.0;trace_seed=7", sha=sha, n=3))
        self.assertEqual(dict(replay)["workload"], "example")
        self.assertNotEqual(dict(plain)["workload"], dict(replay)["workload"])
        # A fleet file made from a trace (the workload line's forms): the selection seed is the
        # -s<digits> part. The window, the factor and the horizon stay, and so does -scale.
        trace = self.key("ghcp-n48-s42-0601T1400w120f60h600", 42, sha=sha)
        self.assertEqual(trace, self.key("ghcp-n48-s43-0601T1400w120f60h600", 43, sha=sha))
        self.assertEqual(dict(trace)["workload"], "ghcp-0601T1400w120f60h600")
        self.assertEqual(dict(self.key("ghcp-n3-s42-0601T1400f60", 42, sha=sha, n=3))["workload"], "ghcp-0601T1400f60")
        scaled = self.key("ghcp-n48-s42-0601T1400w120f60h600-scale", 42, sha=sha)
        self.assertEqual(dict(scaled)["workload"], "ghcp-0601T1400w120f60h600-scale")
        self.assertNotEqual(trace, scaled)  # another prompt rule is another workload


if __name__ == "__main__":
    unittest.main()
