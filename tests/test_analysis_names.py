"""Tests for names: required factors, published names, the plan's ids, claim ids, unit tokens, cell tokens."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import build, loaders, macros, naming, new_numbers, old_numbers, schema, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_macros import CONFIG, fleet_rows  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
EXAMPLE = REPO / "analysis" / "contrasts.example.json"
IDS = "experiment_id,plan_name,plan_section,title\nE03,E-MEM-3,3,Stock snapshot-and-exit\n" \
      'E11a,E-KV-1a,4,"Eviction x scheduler, synthetic fleet"\n'


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.results = self.root / "results"
        self.config_path = self.root / "contrasts.json"
        self.cfg = json.loads(json.dumps(CONFIG))

    def build_new(self, rows) -> new_numbers.NewResult:
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        return new_numbers.build_new(loaders.load_new(self.results), new_numbers.load_config(self.config_path),
                                     self.results, resamples=300)

    def refused(self, text: str) -> None:
        from analysis import config
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        with self.assertRaises(config.ConfigError) as cm:
            new_numbers.load_config(self.config_path)
        self.assertIn(text, str(cm.exception))


class TestFactors(Base):
    def test_factors_are_required(self) -> None:
        del self.cfg["experiments"]["E03"]["factors"]
        self.refused("factors is required")

    def test_names_do_not_change_when_a_cell_is_added(self) -> None:
        before = {m.name for m in self.build_new(fleet_rows(sizes=(48,))).macros}
        after = {m.name for m in self.build_new(fleet_rows(sizes=(48, 96))).macros}
        self.assertIn("NumFleetAbVftNFourEightMakespanSec", before)
        self.assertEqual(before - after, set())
        self.assertGreater(len(after), len(before))

    def test_factor_that_varies_but_is_not_named_gets_a_note_or_stops(self) -> None:
        self.cfg["experiments"]["E03"]["factors"] = ["evict", "sched"]
        res = self.build_new(fleet_rows(sizes=(48,)))  # one fleet size: the names are still unique
        self.assertIn("NumFleetAbVftMakespanSec", {m.name for m in res.macros})
        with self.assertRaises(macros.MacroError):  # two sizes: two cells would get one name
            self.build_new(fleet_rows(sizes=(48, 96)))


class TestPublishedNames(Base):
    def test_tracked_list_starts_empty(self) -> None:
        self.assertEqual(macros.read_published(build.DEFAULT_PUBLISHED), [])
        self.assertTrue(build.DEFAULT_PUBLISHED.is_file())

    def test_published_name_that_is_gone_stops_the_build(self) -> None:
        listed = self.root / "published.txt"
        listed.write_text("# names the paper uses\nNumDenBaseCVmsOld\nNumFleetAbVftNFourEightMakespanGainOld\n",
                          encoding="utf-8")
        out = self.root / "out"
        build.build(RESULTS, out, figs=False, published=listed)
        listed.write_text("NumDenBaseCVmsOld\nNumFleetAbVftNFourEightMakespanOld\n", encoding="utf-8")
        with self.assertRaises(macros.MacroError) as cm:
            build.build(RESULTS, self.root / "out2", figs=False, published=listed)
        self.assertIn("NumFleetAbVftNFourEightMakespanOld", str(cm.exception))
        self.assertFalse((self.root / "out2").exists())


class TestExperimentIds(Base):
    def setUp(self) -> None:
        super().setUp()
        self.ids = self.root / "experiment-ids.csv"
        self.ids.write_text(IDS, encoding="utf-8")

    def results_with(self, exp: str) -> Path:
        shutil.copytree(RESULTS, self.results, ignore=shutil.ignore_patterns("archive"))
        synth.write_csv(self.results / "runs" / exp / "messy.csv", fleet_rows(exp=exp))
        synth.write_csv(self.results / "runs" / "DRY" / "messy.csv",
                        [synth.make_row({"makespan_s": 1.0}, experiment_id="DRY", seed=7)])
        return self.results

    def test_plan_name_is_printed_beside_the_id(self) -> None:
        self.assertEqual(loaders.read_experiment_ids(self.ids), {"E03": "E-MEM-3", "E11a": "E-KV-1a"})
        out = self.root / "out"
        build.build(self.results_with("E11a"), out, config=EXAMPLE, experiment_ids=self.ids, resamples=300, svg=True)
        self.assertIn("NEW experiments: E11a (E-KV-1a)", (out / "build_report.txt").read_text(encoding="utf-8"))
        rows = (out / "stop_rule.csv").read_text(encoding="utf-8").splitlines()
        self.assertTrue(rows[0].startswith("experiment,plan_name,contrast,"))
        self.assertTrue(all(r.startswith("E11a,E-KV-1a,NumFleet") for r in rows[1:]))
        svg = (out / "figures" / "fig_contrasts_single.svg").read_text(encoding="utf-8")
        self.assertIn(">E11a (E-KV-1a)<", svg)

    def test_row_whose_id_the_table_does_not_hold_is_refused(self) -> None:
        cfg = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        cfg["experiments"]["E99"] = cfg["experiments"].pop("E11a")
        cfg["contrasts"][0]["experiment"] = "E99"
        self.config_path.write_text(json.dumps(cfg), encoding="utf-8")
        res = self.results_with("E99")
        with self.assertRaises(schema.RowError) as cm:
            build.build(res, self.root / "out", config=self.config_path, experiment_ids=self.ids)
        self.assertIn("E99 is not in the plan's id table", str(cm.exception))
        build.build(res, self.root / "out", config=self.config_path, figs=False, resamples=300)  # no table: no check

    def test_table_without_its_columns_is_refused(self) -> None:
        self.ids.write_text("id,name\nE03,E-MEM-3\n", encoding="utf-8")
        with self.assertRaises(schema.RowError):
            loaders.read_experiment_ids(self.ids)


class TestClaimIds(unittest.TestCase):
    def test_plan_claim_ids_are_accepted(self) -> None:
        m = macros.Macro("NumFleetMakespanGain", "9.2", "results/runs/E11a/messy.csv", "E11a", ("I33", "C-KV-1"), "NEW")
        text = macros.render([m])
        self.assertIn("claim=I33,C-KV-1 NEW", text)
        self.assertEqual(macros.parse(text)[0].claims, ("I33", "C-KV-1"))

    def test_other_forms_are_refused(self) -> None:
        for claim in ("C-kv-1", "C-KV", "CKV-1", "X1", "C-KV-1a"):
            m = macros.Macro("NumFleetMakespanGain", "9.2", "results/runs/E11a/messy.csv", "E11a", (claim,), "NEW")
            with self.assertRaises(macros.MacroError):
                macros.render([m])


class TestUnitTokens(Base):
    def test_value_token(self) -> None:
        self.assertEqual(naming.value_token("makespan_s"), "MakespanSec")
        self.assertEqual(naming.value_token("wake_p50_ms"), "WakePFiveZeroMs")
        self.assertEqual(naming.value_token("ttft_p50_ms", "Sec"), "TtftPFiveZeroSec")
        self.assertEqual(naming.value_token("gen_toks_per_s"), "GenToksPerS")  # a rate, not a time
        self.assertEqual(naming.value_token("nvme_read_gb"), "NvmeRead")
        self.assertEqual((naming.unit_factor("ttft_p50_ms", "Sec"), naming.unit_factor("makespan_s", "Ms")), (0.001, 1000.0))
        with self.assertRaises(ValueError):
            naming.value_token("nvme_read_gb", "Sec")
        with self.assertRaises(ValueError):
            naming.value_token("makespan_s", "Min")

    def test_time_metric_without_a_unit_is_an_error(self) -> None:
        del self.cfg["experiments"]["E03"]["metrics"]["makespan_s"]["unit"]
        self.refused("is a time and needs a unit")

    def test_unit_on_a_metric_that_is_not_a_time_is_an_error(self) -> None:
        self.cfg["experiments"]["E03"]["metrics"]["gen_toks_per_s"]["unit"] = "Sec"
        self.refused("is not a time")

    def test_new_time_macro_carries_its_unit_and_is_printed_in_it(self) -> None:
        rows = fleet_rows(sizes=(48,))
        metrics = self.cfg["experiments"]["E03"]["metrics"]
        metrics["ttft_p50_ms"] = {"scale": "log", "better": "lower", "unit": "Sec"}
        sec = {m.name: m.value for m in self.build_new(rows).macros}
        metrics["ttft_p50_ms"]["unit"] = "Ms"
        ms = {m.name: m.value for m in self.build_new(rows).macros}
        self.assertNotIn("NumFleetAbVftNFourEightTtftPFiveZero", sec)
        self.assertAlmostEqual(macros.number(sec["NumFleetAbVftNFourEightTtftPFiveZeroSec"]) * 1000.0,
                               macros.number(ms["NumFleetAbVftNFourEightTtftPFiveZeroMs"]), delta=6.0)
        self.assertIn("NumFleetAbVftNFourEightTtftPFiveZeroSecLo", sec)

    def test_old_time_macros_carry_a_unit_and_match_their_new_twins(self) -> None:
        old = {x.name for x in old_numbers.build_old(loaders.load_old(RESULTS))}
        for name in ("NumDenBaseCWakePFiveZeroMsOld", "NumDenBaseCElapsedSecOld", "NumMicFileWakePFiveZeroMsOld",
                     "NumFleetAbVftNFourEightTtftPFiveZeroSecOld", "NumFleetAbVftNFourEightMakespanSecOld",
                     "NumSweepHiqVftVsLoqVftOneFourBMakespanSecDiffOld", "NumFleetAbVftNFourEightMakespanGainOld"):
            self.assertIn(name, old)
        for x in old:  # no value of a time without a unit token
            self.assertNotRegex(x, r"(Makespan|WakeP[A-Za-z]+?(Zero|Five)|WakeMax|Elapsed|AvgDone|TtftP[A-Za-z]+?(Zero|Five))Old$", x)
        self.cfg["experiments"]["E03"]["metrics"]["ttft_p50_ms"] = {"scale": "log", "better": "lower", "unit": "Sec"}
        new = {m.name for m in self.build_new(fleet_rows()).macros}
        for name in ("NumFleetAbVftNFourEightMakespanSec", "NumFleetLruFcfsNNineSixTtftPFiveZeroSec",
                     "NumFleetAbVftNFourEightMakespanGain", "NumFleetAbVftNNineSixGenToksPerS"):
            self.assertIn(name, new)
            self.assertIn(name + "Old", old)


class TestTokens(unittest.TestCase):
    def test_statistic_list(self) -> None:
        for stat in ("Seeds", "Failed", "Diff", "Gain", "Ratio", "Lo", "Hi", "Blocks", "Runs", "LeftOut"):
            self.assertIn(stat, naming.STATISTICS)

    def test_every_old_cell_token_is_in_the_table_or_made_by_a_rule(self) -> None:
        tokens = old_numbers.old_cell_tokens(loaders.load_old(RESULTS))
        self.assertGreater(len(tokens), 40)
        self.assertEqual(sorted(t for t in tokens if not naming.is_cell_token(t)), [])
        fixed = {t for t in tokens if t in naming.CELL_TOKENS}
        for token in ("Base", "Clus", "Unsched", "Ab", "Vft", "Lru", "Fcfs", "C", "Py"):
            self.assertIn(token, fixed)

    def test_tokens_of_the_common_columns_come_from_the_table(self) -> None:
        for factor, values in (("sched", schema.ENUMS["sched"]), ("admit_order", schema.ENUMS["admit_order"]),
                               ("sandbox_runtime", schema.ENUMS["sandbox_runtime"]), ("io_gate", ("0", "1")),
                               ("offload", ("0", "1")), ("enforce_eager", ("0", "1")),
                               ("evict", ("lru", "arc", "auto_belady", "high_queue", "low_queue", "none"))):
            for value in values:
                token = naming.factor_token(factor, value)
                self.assertTrue(token == "" or naming.CELL_TOKENS[token] == f"{factor}={value}", (factor, value))
        with self.assertRaises(ValueError):
            naming.factor_token("io_gate", "2")

    def test_rule_made_tokens(self) -> None:
        for token in ("NFourEight", "OneFourB", "BufTwoDotZeroG", "CtxEightOneNineTwo", "VsArcVft", "VsLoqVft"):
            self.assertTrue(naming.is_cell_token(token), token)
        for token in ("Bogus", "Vs", "VsBogus", "N48"):
            self.assertFalse(naming.is_cell_token(token), token)


class TestCellExtraKeys(Base):
    def test_key_that_no_contract_names_gets_a_note_and_still_names_the_cell(self) -> None:
        rows = fleet_rows(sizes=(48,))
        for r in rows:
            r["cell_extra"] = "cpu_kv_gb=3.0;fc_backend=uffd;guest_mem_mb=512;my_knob=7;parent_cgroup=1;turns=4"
        res = self.build_new(rows)
        notes = [n for n in res.notes if "cell_extra key" in n]
        self.assertEqual(notes, ["E03: cell_extra key my_knob is not a contract key; it still names the cell"])
        cell = loaders.load_new(self.results).of("E03")[0]
        self.assertEqual(dict(cell.key)["x_my_knob"], "7")
        for key in ("fc_backend", "fc_reaper", "guest_mem_mb", "parent_cgroup", "turns", "target_rss_mb", "idle_s",
                    "swap_gb", "sandbox_ram_mb", "block", "fc_config"):
            self.assertIn(key, loaders.CONTRACT_CELL_EXTRA_KEYS)


if __name__ == "__main__":
    unittest.main()
