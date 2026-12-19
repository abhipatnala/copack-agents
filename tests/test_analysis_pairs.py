"""Tests for comparable cells: one set of run ids, pairs by block and seed, one build."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import loaders, macros, new_numbers, schema, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_macros import CONFIG  # noqa: E402

GOOD = {"errors": 0, "oom_kills": 0, "verified_agents": 48, "completed_turns": 192, "planned_turns": 192}


def cell_rows(evict: str, sched: str, base: float, seeds=range(42, 47), **common) -> list[dict[str, object]]:
    return [synth.make_row({"makespan_s": base + 3 * i, "gen_toks_per_s": 4000.0 / (base + i),
                            "vllm_total_kv_hit_pct": 50.0 + i, **GOOD}, evict=evict, sched=sched, seed=s,
                           fleet_n=48, **common) for i, s in enumerate(seeds)]


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.config_path = Path(self.tmp.name) / "contrasts.json"
        self.cfg = json.loads(json.dumps(CONFIG))

    def build(self, rows, plan=None) -> new_numbers.NewResult:
        # The plan is the rows, unless the test names one.
        self.cfg["experiments"]["E03"]["replicates"] = plan or synth.plan_of(rows)
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        return new_numbers.build_new(loaders.load_new(self.results), new_numbers.load_config(self.config_path),
                                     self.results, resamples=300)


class TestRunIds(Base):
    def test_same_run_id_in_two_files_is_refused(self) -> None:
        a = cell_rows("lru", "fcfs", 100.0)
        b = cell_rows("auto_belady", "vft", 90.0)
        b[0]["run_id"] = a[0]["run_id"]
        synth.write_csv(self.results / "runs" / "E03" / "a.csv", a)
        synth.write_csv(self.results / "runs" / "E03" / "b.csv", b)
        with self.assertRaises(schema.RowError) as cm:
            loaders.load_new(self.results)
        self.assertIn(str(a[0]["run_id"]), str(cm.exception))
        self.assertIn("results/runs/E03/a.csv:2", str(cm.exception))

    def test_same_run_id_in_two_experiments_is_refused(self) -> None:
        a = cell_rows("lru", "fcfs", 100.0)
        b = cell_rows("lru", "fcfs", 100.0, experiment_id="E04")
        b[0]["run_id"] = a[0]["run_id"]
        synth.write_csv(self.results / "runs" / "E03" / "a.csv", a)
        synth.write_csv(self.results / "runs" / "E04" / "b.csv", b)
        with self.assertRaises(schema.RowError):
            loaders.load_new(self.results)


class TestBlocks(Base):
    def blocked(self, evict, sched, base, block, seeds=range(42, 47)):
        return cell_rows(evict, sched, base, seeds, cell_extra=f"block={block};cpu_kv_gb=3.0")

    def test_block_is_not_a_cell_factor_and_not_in_a_name(self) -> None:
        rows = (self.blocked("lru", "fcfs", 100.0, 1) + self.blocked("lru", "fcfs", 101.0, 2)
                + self.blocked("auto_belady", "vft", 90.0, 1) + self.blocked("auto_belady", "vft", 91.0, 2))
        res = self.build(rows)
        got = {m.name: m.value for m in res.macros}
        self.assertFalse([n for n in got if "Block" in n and not n.endswith("Blocks")])
        self.assertIn("NumFleetAbVftNFourEightMakespanSec", got)
        # Seeds and blocks are counted apart: 5 seeds, 2 blocks, 10 values in each cell.
        self.assertEqual((got["NumFleetSeeds"], got["NumFleetBlocks"], got["NumFleetRuns"]), ("5", "2", "10"))
        row = next(r for r in res.stop_rule if r["metric"] == "makespan_s")
        self.assertEqual(row["pairs"], "5")  # a pair is a replicate: its two blocks are averaged first
        macros.check(res.macros)

    def test_runs_are_keyed_by_block_and_seed(self) -> None:
        rows = self.blocked("lru", "fcfs", 100.0, 1) + self.blocked("lru", "fcfs", 101.0, 2)
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        cells = loaders.load_new(self.results).of("E03")
        self.assertEqual(len(cells), 1)
        self.assertEqual(sorted(cells[0].runs)[:2], [("1", 42, ""), ("1", 43, "")])
        self.assertEqual(len(cells[0].runs), 10)
        again = self.blocked("lru", "fcfs", 150.0, 2, seeds=[42])  # the same cell, block and seed once more
        synth.write_csv(self.results / "runs" / "E03" / "again.csv", again)
        with self.assertRaises(loaders.DuplicateRowError):
            loaders.load_new(self.results)

    def test_cell_that_lacks_a_block_stops_the_build(self) -> None:
        # Block 1 has seeds 42 to 44 in both cells. Block 2 has the baseline only.
        rows = (self.blocked("lru", "fcfs", 100.0, 1, range(42, 45)) + self.blocked("lru", "fcfs", 300.0, 2, range(42, 45))
                + self.blocked("auto_belady", "vft", 90.0, 1, range(42, 45)))
        with self.assertRaises(new_numbers.ReplicateError) as cm:
            self.build(rows)
        self.assertIn("E03: 3 planned run(s) have no row (AbVftNFourEight 2/42; AbVftNFourEight 2/43; "
                      "AbVftNFourEight 2/44)", str(cm.exception))

    def test_cells_that_ran_in_different_blocks_only_stop_the_build(self) -> None:
        rows = self.blocked("lru", "fcfs", 100.0, 1) + self.blocked("auto_belady", "vft", 90.0, 2)
        with self.assertRaises(new_numbers.ReplicateError) as cm:
            self.build(rows)
        self.assertIn("E03: 10 planned run(s) have no row", str(cm.exception))


class TestComparable(Base):
    def test_pair_with_two_workloads_is_an_error(self) -> None:
        a = cell_rows("lru", "fcfs", 100.0, workload_sha="aaaaaaaaaaaaaaaa")
        b = cell_rows("auto_belady", "vft", 90.0, workload_sha="aaaaaaaaaaaaaaaa")
        b[2]["workload_sha"] = "bbbbbbbbbbbbbbbb"
        with self.assertRaises(new_numbers.ComparableError) as cm:
            self.build(a + b)
        self.assertIn("pair(s) [44] have different workload_sha", str(cm.exception))

    def test_cells_from_two_builds_stop_the_build(self) -> None:
        for column, value in (("commit", "0" * 40), ("server_version", "0.36.0"), ("kernel", "6.9.0-generic"),
                              ("fc_version", "1.8.0")):
            rows = cell_rows("lru", "fcfs", 100.0) + cell_rows("auto_belady", "vft", 90.0, **{column: value})
            with self.assertRaises(new_numbers.ComparableError) as cm:
                self.build(rows)
            self.assertIn(f"differ in {column}", str(cm.exception))

    def test_dirty_patch_in_one_cell_stops_the_build(self) -> None:
        rows = cell_rows("lru", "fcfs", 100.0) + cell_rows("auto_belady", "vft", 90.0, dirty=1,
                                                             patch_sha="5b0c7e19aa01c3f4")
        with self.assertRaises(new_numbers.ComparableError) as cm:
            self.build(rows)
        self.assertIn("differ in patch_sha", str(cm.exception))

    def test_listed_contrast_builds_with_a_note(self) -> None:
        rows = cell_rows("lru", "fcfs", 100.0) + cell_rows("auto_belady", "vft", 90.0, server_version="0.36.0")
        self.cfg["experiments"]["E03"]["build_difference"] = "the fix for the server crash is in 0.36.0 only"
        res = self.build(rows)
        self.assertTrue([m for m in res.macros if m.name.endswith("MakespanGain")])
        self.assertTrue(any("differ in server_version" in n and "Reason in the config: the fix" in n
                            for n in res.notes))


if __name__ == "__main__":
    unittest.main()
