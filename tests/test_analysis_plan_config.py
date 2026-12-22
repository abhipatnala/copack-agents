"""Tests for analysis/contrasts.json: the plan's experiments, their replicates, and the marks for what is open."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import config, loaders, naming, new_numbers, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_cells import GOOD  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PLAN_CONFIG = REPO / "analysis" / "contrasts.json"
FIVE, TAIL = [42, 43, 44, 45, 46], [47, 48, 49, 50, 51]
# The ids of the plan's part C.1 that write rows. E14 is offline, and E30 has no new run.
MEMORY = ["E01", "E02", "E02b", "E02c", "E03", "E03c", "E03d", "E04", "E04b", "E05", "E05b", "E06", "E07", "E07b",
          "E08", "E10"]
# Entries with no rows of their own id: each builds rows of another kind that carry the id of
# another entry (cells_from with moved). E02s: the screening launch of E-MEM-2, one host, seed 42.
# E06s: the shape cells of the second kit. E11e: the launches of E-KV-1b under the deadline key.
# E12s: the launches of E-KV-2 with single factors, which write the factorial's two control cells again.
ROWS_OF_ANOTHER_ID = {"E02s": "E02", "E06s": "E06", "E11e": "E11b", "E12s": "E12"}
REPLAY_KV = ["E11b", "E11d", "E12", "E19", "E43"]
ONE_HOST = ["E21", "E22", "E23"]
OTHER = {"E09": "launch_and_fleet_file", "E18": "launch", "E13": "seed", "E41": "seed", "E42": "seed", "E50": "seed"}
# The entries that are conditional or optional, as a whole or in some of their cells.
ON_REVISION = ["E03d", "E04b", "E05b", "E09", "E11d", "E19", "E21", "E22", "E23", "E42", "E43"]


class TestPlanConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = new_numbers.load_config(PLAN_CONFIG)
        cls.exps = cls.cfg.experiments

    def test_it_loads_and_names_every_experiment_that_writes_rows(self) -> None:
        self.assertEqual(sorted(self.exps),
                         sorted(MEMORY + REPLAY_KV + ONE_HOST + list(OTHER) + list(ROWS_OF_ANOTHER_ID)))
        self.assertEqual(len(self.exps), 30 + len(ROWS_OF_ANOTHER_ID))
        for exp, other in ROWS_OF_ANOTHER_ID.items():
            taken = [item for item in self.exps[exp]["cells_from"] if item["from"] == other]
            self.assertTrue(taken and all(item.get("moved") for item in taken), exp)
        for exp, spec in self.exps.items():
            self.assertRegex(exp, r"^E\d\d[a-z]?$")
            self.assertIn(spec["area"], naming.AREAS, exp)
            self.assertIn(spec["failure"], config.FAILURE_RULES, exp)
            self.assertTrue(spec["metrics"], exp)

    def test_every_entry_has_the_replicates_of_the_plan(self) -> None:
        unit = {**{e: "launch" for e in MEMORY}, **{e: "launch_and_fleet_file" for e in REPLAY_KV},
                **{e: ("launch" if other in MEMORY else "launch_and_fleet_file")
                   for e, other in ROWS_OF_ANOTHER_ID.items()},
                **{e: "fleet_file" for e in ONE_HOST}, **OTHER}
        for exp, spec in self.exps.items():
            plan = spec["replicates"]
            self.assertEqual(plan.get("unit", "seed"), unit[exp], exp)
            if exp == "E13":  # the replicate is the repeat of a probe, in the blocks of its own cell
                self.assertEqual((plan["seeds"], plan["repeats"], plan["blocks"]), ([42], [0, 1, 2, 3, 4], "per cell"))
                continue
            self.assertNotIn("blocks", plan, exp)  # no experiment of the plan runs a replicate in every block
        # E02s: one host, seed 42. E21: the one-host launches run seeds 42 to 45.
        five = [e for e in self.exps if e not in ("E13", "E41", "E42", "E50", "E02s", "E21")]
        for exp in five:
            self.assertEqual(self.exps[exp]["replicates"]["seeds"], FIVE, exp)
        self.assertEqual(self.exps["E50"]["replicates"]["seeds"], list(range(200, 210)))
        for exp in ("E41", "E42"):
            self.assertEqual(self.exps[exp]["replicates"]["seeds"], [42], exp)
        # E42: the plan gives no seeds, so one seed stands in, and the entry says so. E41 runs on seed 42
        # by the plan's line: one cell at 48 agents.
        self.assertIn("seed 42 stands in", self.exps["E42"]["pending"])
        self.assertEqual(self.exps["E41"]["cells"], [{"evict": "phase_eta_v1", "sched": "vft", "fleet_n": "48"}])
        # E-WL-3: four cells on the sessions that fit and two at idle factor 10, all at 48 agents.
        parts = [c["x_part"] for c in self.exps["E43"]["cells"]]
        self.assertEqual((parts.count("fit"), parts.count("idle_ten")), (4, 2))
        self.assertEqual({c["fleet_n"] for c in self.exps["E43"]["cells"]}, {"48"})

    def test_ten_seeds_for_the_tail_contrasts_only(self) -> None:
        with_tail = {e for e, s in self.exps.items() if "tail" in s["replicates"]}
        self.assertEqual(with_tail, {"E09"})  # the one host runs seeds 42 to 45 and has no tail
        for exp in with_tail:
            self.assertEqual(self.exps[exp]["replicates"]["tail"]["seeds"], TAIL, exp)
            self.assertEqual(config.planned(self.exps[exp])[1] + config.tail_replicates(self.exps[exp]),
                             [(s, "") for s in FIVE + TAIL], exp)
        self.assertEqual(self.exps["E21"]["replicates"]["seeds"], [42, 43, 44, 45])
        self.assertEqual(sorted(self.exps["E21"]["one_host"]["cells"]), ["A", "C", "C_tight", "D", "I", "J"])
        self.assertEqual([c["sandbox_mode"] for c in self.exps["E09"]["replicates"]["tail"]["cells"]],
                         ["copack", "swap_agent", "dram"])
        # The floor cell of the map has 768 agents and five seeds.
        self.assertEqual({c["fleet_n"] for c in self.exps["E09"]["replicates"]["tail"]["cells"]}, {256})

    def test_entries_that_depend_on_the_revision_are_marked(self) -> None:
        marked = sorted(e for e, s in self.exps.items() if "depends_on_revision" in s)
        self.assertEqual(marked, ON_REVISION)
        for exp in marked:
            text = self.exps[exp]["depends_on_revision"]
            self.assertTrue("conditional" in text or "optional" in text, exp)
        for exp, spec in self.exps.items():  # every entry says what is not fixed yet
            for words in ("money", "hand-over", "plan/k2/", "desktop", "task D"):  # facts of the experiment only
                self.assertNotIn(words, spec.get("pending", "") + spec.get("depends_on_revision", ""), exp)
            self.assertGreater(len(spec.get("pending", "")), 20, exp)

    def test_names_of_two_experiments_cannot_collide(self) -> None:
        tokens = [(s["area"], s["token"]) for s in self.exps.values()]
        self.assertEqual(len(set(tokens)), len(tokens))
        for _, token in tokens:
            self.assertRegex(token, r"^[A-Z][A-Za-z]+$")

    def test_contrasts_name_cells_with_one_plan(self) -> None:
        self.assertEqual(sorted({c["experiment"] for c in self.cfg.contrasts}), ["E11b", "E11e", "E12", "E21"])
        # E11b and E11e hold one scheduler each, and a contrast names cells of one entry only.
        self.assertEqual([c["treatment"] for c in self.cfg.contrasts if c["experiment"] == "E11e"],
                         [c["treatment"] for c in self.cfg.contrasts if c["experiment"] == "E11b"])
        planned = self.exps["E21"]["cells"]
        for c in (c for c in self.cfg.contrasts if c["experiment"] == "E21"):
            self.assertIn(c["treatment"], planned)  # both cells of a one-host contrast run on the four seeds
            self.assertIn(c["baseline"], planned)
            self.assertNotIn("gate_closed_share_pct", c["metrics"])  # never compared with a cell that has no gate

    def test_key_twice_in_the_file_would_be_an_error(self) -> None:
        text = PLAN_CONFIG.read_text(encoding="utf-8")
        # The five top-level names: the entries of E1 (returns) and E3 (recovery) have readers of their own.
        self.assertEqual(config.TOP_LEVEL_KEYS, ("about", "experiments", "contrasts", "returns", "recovery"))
        self.assertLessEqual(set(json.loads(text)), set(config.TOP_LEVEL_KEYS))
        # With E3's entry in the file, the plan config holds all five.
        self.assertEqual(json.loads(text).keys(), {"about", "experiments", "contrasts", "returns", "recovery"})
        with tempfile.TemporaryDirectory() as d:
            for key, loads in (("recovery", True), ("returns", True), ("other", False)):
                one = Path(d) / f"{key}.json"
                one.write_text(json.dumps({"about": "", key: {}}), encoding="utf-8")
                if loads:
                    new_numbers.load_config(one)
                else:
                    with self.assertRaisesRegex(config.ConfigError, "unknown top-level key"):
                        new_numbers.load_config(one)
        with tempfile.TemporaryDirectory() as d:
            twice = Path(d) / "contrasts.json"
            twice.write_text(text.replace('"experiments": {', '"experiments": {"E01": {}, ', 1), encoding="utf-8")
            with self.assertRaises(config.ConfigError):
                new_numbers.load_config(twice)


class TestBuildWithThePlanConfig(unittest.TestCase):
    """Made-up rows of E11b under the real config: one launch and one fleet file for each seed."""

    def rows(self, evict: str, factor: float, seeds=FIVE, block=lambda s: f"g2a-{s}"):
        out = []
        for s in seeds:
            base = 100.0 + 3 * (s - 42)
            out.append(synth.make_row(
                {"makespan_s": round(factor * base, 2), "ttft_p50_ms": round(factor * 400.0, 1),
                 "ttft_p95_ms": round(factor * (900.0 + s), 1), "nvme_read_gb": round(factor * (5.0 + 0.1 * (s - 42)), 3),
                 **GOOD}, experiment_id="E11b", evict=evict, sched="fcfs", seed=s, fleet_n=48,
                cell_extra=f"block={block(s)};cpu_kv_gb=3.0", workload_sha=f"{s:04x}beef" * 2))
        return out

    def build(self, rows):
        with tempfile.TemporaryDirectory() as d:
            results = Path(d) / "results"
            synth.write_csv(results / "runs" / "E11b" / "messy.csv", rows)
            return new_numbers.build_new(loaders.load_new(results), new_numbers.load_config(PLAN_CONFIG), results,
                                         resamples=300)

    def test_known_answer_and_the_marks_in_the_report(self) -> None:
        res = self.build(self.rows("lru", 1.0) + self.rows("phase_eta_v1", 0.8))
        got = {m.name: m.value for m in res.macros}
        gm = math.exp(sum(math.log(100.0 + 3 * i) for i in range(5)) / 5)
        self.assertEqual(got["NumFleetEvictLruFcfsNFourEightMakespanSec"], f"{gm:.2f}")
        self.assertEqual(got["NumFleetEvictPhaseEtaVOneFcfsNFourEightVsLruMakespanGain"], "20.0")
        self.assertEqual((got["NumFleetEvictSeeds"], got["NumFleetEvictBlocks"], got["NumFleetEvictLeftOut"]),
                         ("5", "5", "0"))
        self.assertTrue(any(n.startswith("E11b: the config entry is marked pending: ") for n in res.notes))

    def test_a_seed_on_another_fleet_file_in_one_cell_is_refused(self) -> None:
        rows = self.rows("lru", 1.0) + self.rows("phase_eta_v1", 0.8)
        rows[7]["workload_sha"] = "ffff0000ffff0000"
        with self.assertRaises(new_numbers.ComparableError) as cm:
            self.build(rows)
        self.assertIn("E11b: the replicate is the fleet file", str(cm.exception))

    def test_two_seeds_in_one_launch_are_refused(self) -> None:
        rows = self.rows("lru", 1.0, block=lambda s: "g2a-42" if s == 43 else f"g2a-{s}")
        with self.assertRaises(new_numbers.ReplicateError) as cm:
            self.build(rows)
        self.assertIn("E11b: one launch runs one seed", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
