"""Tests for the number macros (interface contract 5): names, OLD numbers against the audit, NEW numbers."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from analysis import loaders, macros, naming, new_numbers, old_numbers, schema, synth

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
EXAMPLE = REPO / "analysis" / "testdata" / "numbers-example.tex"
AUDIT = REPO / "analysis" / "reference" / "audit_rows.json"


class TestNaming(unittest.TestCase):
    def test_tokens(self) -> None:
        self.assertEqual(naming.spell("48"), "FourEight")
        self.assertEqual(naming.spell("2.0"), "TwoDotZero")
        self.assertEqual(naming.metric_token("makespan_s"), "Makespan")
        self.assertEqual(naming.metric_token("ttft_p50_ms"), "TtftPFiveZero")
        self.assertEqual(naming.metric_token("gen_toks_per_s"), "GenToksPerS")
        self.assertEqual(naming.metric_token("n_ok"), "Vms")
        self.assertEqual(naming.factor_token("evict", "auto_belady"), "Ab")
        self.assertEqual(naming.factor_token("evict", "phase_eta_v1"), "PhaseEtaVOne")
        self.assertEqual(naming.factor_token("offload", "0"), "NoOff")
        self.assertEqual(naming.factor_token("fleet_n", "48"), "NFourEight")
        self.assertEqual(naming.factor_token("model", "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ"), "OneFourB")
        self.assertEqual(naming.factor_token("x_cpu_kv_gb", "3.0"), "CpuKvGbThreeDotZero")

    def test_names(self) -> None:
        self.assertEqual(naming.macro_name("Fleet", ["Ab", "Vft", "NFourEight"], "Makespan", "Gain"),
                         "NumFleetAbVftNFourEightMakespanGain")
        self.assertEqual(naming.macro_name("Den", ["Base", "C"], "Vms", old=True), "NumDenBaseCVmsOld")
        with self.assertRaises(ValueError):
            naming.macro_name("Other", [], "Makespan")
        with self.assertRaises(ValueError):
            naming.macro_name("Fleet", ["N48"], "Makespan")
        with self.assertRaises(ValueError):
            naming.macro_name("Fleet", [], "Makespan", "Median")

    def test_values(self) -> None:
        self.assertEqual(naming.fmt_value(1024, 0), "1,024")
        self.assertEqual(naming.fmt_value(13.217, 1), "13.2")
        self.assertEqual(naming.fmt_value(-0.04, 1), "0.0")
        self.assertEqual(naming.fmt_value(-1.438, 1), "-1.4")
        self.assertEqual(naming.fmt_value(345.45, 1), "345.5")  # binary rounding would give 345.4
        self.assertEqual(naming.fmt_value(-2.25, 1), "-2.3")
        self.assertEqual(naming.fmt_value(1234567.5, 0), "1,234,568")
        self.assertEqual(macros.number("59,876"), 59876.0)


class TestFileFormat(unittest.TestCase):
    def test_contract_example_round_trip(self) -> None:
        text = EXAMPLE.read_text(encoding="utf-8")
        got = macros.parse(text)
        self.assertEqual(len(got), 6)
        self.assertEqual(macros.render(got), text)

    def test_order_of_input_does_not_matter(self) -> None:
        got = macros.parse(EXAMPLE.read_text(encoding="utf-8"))
        shuffled = list(got)
        random.Random(5).shuffle(shuffled)
        self.assertEqual(macros.render(shuffled), macros.render(got))

    def test_bad_sets_are_refused(self) -> None:
        ok = macros.Macro("NumFleetMakespanOld", "1.0", "results/x.csv:2")
        for bad in (
            [ok, ok],  # a name twice
            [macros.Macro("NumFleetMakespanOld", "1.0 s", "results/x.csv:2")],  # a unit in the value
            [macros.Macro("NumFleetMakespan", "1.0", "results/x.csv:2")],  # OLD without Old
            [macros.Macro("NumFleetMakespan", "1.0", "results/x.csv", "E03", (), "NEW")],  # NEW not from runs
            [macros.Macro("NumFleetMakespanOld", "1.0", "results/runs/E03/x.csv")],  # OLD from runs
            [macros.Macro("NumFleetMakespanOld", "1.0", "results/x.csv", "-", ("C1",))],  # not a claim id
            [macros.Macro("NumFleetMakespanOld", "1.0", "/home/someone/x.csv:2")],  # a leak
            [macros.Macro("NumFleet48Old", "1.0", "results/x.csv:2")],  # a digit in the name
        ):
            with self.assertRaises(macros.MacroError):
                macros.render(bad)


class TestOldNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nums = old_numbers.build_old(loaders.load_old(RESULTS))
        cls.text = macros.render([x.macro() for x in cls.nums])
        cls.audit = json.loads(AUDIT.read_text(encoding="utf-8"))["rows"]

    def test_the_two_old_lines_of_the_contract_example(self) -> None:
        example = [ln for ln in EXAMPLE.read_text(encoding="utf-8").splitlines() if ln.endswith(" OLD")]
        self.assertEqual(len(example), 2)
        for line in example:
            self.assertIn(line + "\n", self.text)

    def test_every_view_equals_the_audit(self) -> None:
        views: dict[str, list[tuple[old_numbers.OldNumber, float, bool]]] = {}
        for x in self.nums:
            for i, (text, val) in enumerate(x.views):
                views.setdefault(text, []).append((x, val, i == 0))
        equal, differ, kinds = 0, [], {"code": 0, "listed": 0, "open": 0, "no source": 0}
        text_equal, text_open, text_differ = 0, 0, []
        for r in self.audit:
            source, rec = r["source"], r["recomputed"]
            if source == "-":
                kinds["no source"] += 1
            elif source not in views:
                kinds[old_numbers.audit_source_kind(source)] += 1
            else:
                digits = len(rec.split(".")[1]) if "." in rec else 0
                audit = float(rec.replace(",", ""))
                for x, val, first in views[source]:
                    # 1. The full value, at the audit's digits.
                    if f"{val:,.{digits}f}" == rec:
                        equal += 1
                    else:
                        differ.append((x.name, f"{val:,.{digits}f}", rec, r["where"]))
                    # 2. The printed macro text. A second view is the same number in the other sign.
                    printed, dm = x.macro().value, x.decimals
                    want = audit if first else -audit
                    if dm >= digits:  # the macro has the audit's digits or more: round the macro down to them
                        same = naming.fmt_value(macros.number(printed), digits) == naming.fmt_value(want, digits)
                    elif digits == dm + 1 and rec.endswith("5"):
                        text_open += 1  # the audit's last digit is a rounded 5: rounding it again proves nothing
                        continue
                    else:  # the audit has more digits: round its value to the macro's
                        same = naming.fmt_value(want, dm) == printed
                    if same:
                        text_equal += 1
                    else:
                        text_differ.append((x.name, printed, rec, r["where"]))
        print(f"audit rows: {len(self.audit)}; equal {equal}; differ {len(differ)}; not covered {kinds}")
        print(f"printed macro text against the audit: equal {text_equal}; differ {len(text_differ)}; "
              f"not decided (the audit's value ends in a rounded 5) {text_open}")
        self.assertEqual(text_differ, [])
        self.assertEqual(text_equal + text_open, equal)
        self.assertEqual(differ, [])
        self.assertEqual(kinds["open"], 0)
        self.assertEqual(equal + sum(kinds.values()), len(self.audit))
        self.assertEqual((len(self.audit), equal, kinds["no source"]), (627, 573, 18))

    def test_where_the_paper_is_wrong_the_macro_has_the_recomputed_value(self) -> None:
        by_name = {x.name: x.macro().value for x in self.nums}
        self.assertEqual(by_name["NumDenSwapEightGCKernelGibOld"], "0.99")  # the paper says 1.01
        self.assertEqual(by_name["NumSimTThreeSwapSbReadGibOld"], "205.4")  # the paper says 210.3
        self.assertEqual(by_name["NumMicBackendsRngUniqueOld"], "2")  # the paper says all three
        self.assertEqual(by_name["NumFleetNFourEightMixSimplePctOld"], "50.0")  # the paper says 45

    def test_headline_values(self) -> None:
        by_name = {x.name: x.macro() for x in self.nums}
        for name, value in (
            ("NumFleetAbVftNFourEightMakespanGainOld", "13.2"),
            ("NumFleetAbVftNNineSixMakespanGainOld", "-1.4"),
            ("NumFleetAbVftNFourEightGenToksPerSGainOld", "21.4"),
            ("NumFleetAbVftNFourEightVllmTotalKvHitDiffOld", "13.6"),
            ("NumSweepAbVftVsArcVftOneFourBMakespanGainOld", "5.9"),
            ("NumSweepAbVftOneFourBTtftPFiveZeroRatioOld", "4.10"),
            ("NumDenSwapThreeTwoGCOomAtOld", "905"),
            ("NumFleetAbVftEvictionsOld", "59,876"),
        ):
            self.assertEqual(by_name[name].value, value, name)
        self.assertEqual(by_name["NumSweepAbVftVsArcVftOneFourBMakespanGainOld"].src, "results/vllm_t4_14b.csv:3,6")
        self.assertEqual(by_name["NumDenClusPyDiskDeltaGainOld"].src,
                         "results/density_py.csv:37+results/density_py_v22_smart.csv:14")

    def test_two_builds_are_equal_byte_for_byte(self) -> None:
        again = macros.render([x.macro() for x in old_numbers.build_old(loaders.load_old(RESULTS))])
        self.assertEqual(again.encode("utf-8"), self.text.encode("utf-8"))
        self.assertEqual(len(macros.parse(self.text)), len(self.nums))

    def test_not_covered_list_is_current(self) -> None:
        sources = {r["source"] for r in self.audit}
        for source in list(old_numbers.NOT_COVERED) + list(old_numbers.FROM_CODE):
            self.assertIn(source, sources)


def fleet_rows(seeds=range(42, 47), sizes=(48, 96), exp="E03") -> list[dict[str, object]]:
    """Two cells at each fleet size. CoPack is about 10% faster on every seed."""
    rng = random.Random(3)
    rows = []
    for n in sizes:
        for s in seeds:
            base = 10.0 * n + rng.gauss(0.0, 0.4 * n)  # the fleet of this seed
            for evict, sched, factor in (("lru", "fcfs", 1.0), ("auto_belady", "vft", 0.9)):
                rows.append(synth.make_row(
                    {"makespan_s": round(base * factor + rng.gauss(0.0, 2.0), 2),
                     "gen_toks_per_s": round(40.0 / factor + rng.gauss(0.0, 0.3), 1),
                     "vllm_total_kv_hit_pct": round(56.0 + 140.0 * (1.0 - factor) + rng.gauss(0.0, 1.0), 1),
                     "ttft_p50_ms": round(450.0 * n * factor * factor + rng.gauss(0.0, 40.0), 1),
                     "nvme_read_gb": round(3.8 * n * factor + rng.gauss(0.0, 1.0), 2),
                     # A good run by the fleet failure rule.
                     "errors": 0, "oom_kills": 0, "verified_agents": n, "completed_turns": 4 * n,
                     "planned_turns": 4 * n},
                    evict=evict, sched=sched, seed=s, fleet_n=n, experiment_id=exp))
    return rows


METRICS = {"makespan_s": {"scale": "log", "better": "lower", "unit": "Sec"},
           "gen_toks_per_s": {"scale": "log", "better": "higher"},
           "vllm_total_kv_hit_pct": {"scale": "linear", "better": "higher"}}
CONFIG = {
    "experiments": {"E03": {"claims": ["I33"], "factors": ["evict", "sched", "fleet_n"], "metrics": METRICS,
                            "replicates": {"seeds": [42, 43, 44, 45, 46]}}},
    "contrasts": [{"experiment": "E03", "treatment": {"evict": "auto_belady", "sched": "vft"},
                   "baseline": {"evict": "lru", "sched": "fcfs"},
                   "metrics": {"makespan_s": "gain", "gen_toks_per_s": "gain"}}],
}


class TestNewNumbers(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.config_path = Path(self.tmp.name) / "contrasts.json"
        self.config_path.write_text(json.dumps(CONFIG), encoding="utf-8")

    def build(self, rows, exp: str = "E03") -> new_numbers.NewResult:
        synth.write_csv(self.results / "runs" / exp / "messy.csv", rows)
        return new_numbers.build_new(loaders.load_new(self.results), new_numbers.load_config(self.config_path),
                                     self.results, resamples=500)

    def test_names_of_the_contract_example(self) -> None:
        res = self.build(fleet_rows())
        by_name = {m.name: m for m in res.macros}
        for name in ("NumFleetAbVftNFourEightMakespanGain", "NumFleetAbVftNFourEightMakespanGainLo",
                     "NumFleetAbVftNFourEightMakespanGainHi", "NumFleetSeeds",
                     "NumFleetLruFcfsNNineSixMakespanSec", "NumFleetLruFcfsNNineSixMakespanSecLo"):
            self.assertIn(name, by_name)
        gain = by_name["NumFleetAbVftNFourEightMakespanGain"]
        self.assertEqual((gain.exp, gain.claims, gain.status), ("E03", ("I33",), "NEW"))
        self.assertTrue(gain.src.startswith("results/runs/E03/messy.csv:messy-"))
        self.assertEqual(gain.src.count(","), 9)  # ten run ids: five seeds of two cells
        self.assertEqual(by_name["NumFleetSeeds"].value, "5")
        mid = macros.number(gain.value)
        lo = macros.number(by_name["NumFleetAbVftNFourEightMakespanGainLo"].value)
        hi = macros.number(by_name["NumFleetAbVftNFourEightMakespanGainHi"].value)
        self.assertAlmostEqual(mid, 10.0, delta=1.0)  # makespan fell by 10%: lower is better, so the gain is +10
        self.assertLess(lo, mid)
        self.assertGreater(hi, mid)
        self.assertGreater(lo, 5.0)
        toks = macros.number(by_name["NumFleetAbVftNFourEightGenToksPerSGain"].value)
        self.assertAlmostEqual(toks, 11.1, delta=1.5)  # higher is better: 1/0.9 - 1
        macros.check(res.macros)

    def test_stop_rule_table(self) -> None:
        res = self.build(fleet_rows())
        rows = {(r["contrast"], r["metric"]): r for r in res.stop_rule}
        row = rows[("NumFleetAbVftNFourEightMakespanGain", "makespan_s")]
        self.assertEqual((row["pairs"], row["decision"], row["interval_excludes_zero"]), ("5", "resolved", "yes"))
        self.assertEqual((row["scale"], row["statistic"], row["far_run"]), ("log", "Gain", ""))

    def test_two_builds_are_equal_byte_for_byte(self) -> None:
        a = macros.render(self.build(fleet_rows()).macros)
        b = macros.render(self.build(fleet_rows()).macros)
        self.assertEqual(a.encode("utf-8"), b.encode("utf-8"))

    def test_one_seed_only(self) -> None:
        cfg = json.loads(json.dumps(CONFIG))
        cfg["experiments"]["E03"]["replicates"] = {"seeds": [42]}
        self.config_path.write_text(json.dumps(cfg), encoding="utf-8")
        res = self.build(fleet_rows(seeds=[42]))
        names = {m.name for m in res.macros}
        self.assertIn("NumFleetAbVftNFourEightMakespanSec", names)
        self.assertIn("NumFleetAbVftNFourEightMakespanGain", names)
        self.assertNotIn("NumFleetAbVftNFourEightMakespanSecLo", names)
        self.assertNotIn("NumFleetAbVftNFourEightMakespanGainLo", names)
        self.assertTrue(any("one value, so no interval" in n for n in res.notes))
        self.assertEqual({r["decision"] for r in res.stop_rule}, {"run the first 5 seeds"})

    def test_missing_cell_value(self) -> None:
        rows = fleet_rows()
        hit = next(r for r in rows if r["evict"] == "lru" and r["seed"] == 44 and r["fleet_n"] == 48)
        hit["makespan_s"] = ""
        hit["run_id"] = "messy-00000000000000aa"
        cfg = json.loads(json.dumps(CONFIG))
        cfg["experiments"]["E03"]["runs"] = {hit["run_id"]: {"reason": "the timer broke", "action": "exclude"}}
        self.config_path.write_text(json.dumps(cfg), encoding="utf-8")
        res = self.build(rows)
        self.assertTrue(any("1 of the 5 planned replicate(s) are out of every cell" in n for n in res.notes))
        # Seed 44 is out of every cell and every metric, so each contrast has 4 pairs.
        self.assertEqual({r["pairs"] for r in res.stop_rule}, {"4"})
        row = next(r for r in res.stop_rule if r["contrast"] == "NumFleetAbVftNFourEightMakespanGain")
        self.assertEqual(row["decision"], "run the first 5 seeds")

    def test_missing_baseline_cell(self) -> None:
        rows = [r for r in fleet_rows() if not (r["evict"] == "lru" and r["fleet_n"] == 96)]
        res = self.build(rows)
        names = {m.name for m in res.macros}
        self.assertIn("NumFleetAbVftNFourEightMakespanGain", names)
        self.assertNotIn("NumFleetAbVftNNineSixMakespanGain", names)
        self.assertTrue(any("the baseline cell has no rows" in n for n in res.notes))

    def test_experiment_without_a_config_entry_is_refused(self) -> None:
        self.config_path.write_text(json.dumps({"experiments": {}, "contrasts": []}), encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            self.build(fleet_rows())
        self.assertIn("the config does not name the experiment", str(cm.exception))

    def test_same_names_in_two_experiments_are_refused_until_a_token_is_set(self) -> None:
        e04 = [synth.make_row({k: v for k, v in r.items() if k not in schema.COMMON_NAMES}, evict=r["evict"],
                              sched=r["sched"], seed=r["seed"], fleet_n=r["fleet_n"], experiment_id="E04")
               for r in fleet_rows()]
        synth.write_csv(self.results / "runs" / "E04" / "messy.csv", e04)
        cfg = json.loads(json.dumps(CONFIG))
        cfg["experiments"]["E04"] = {"factors": ["evict", "sched", "fleet_n"], "metrics": METRICS,
                                     "replicates": {"seeds": [42, 43, 44, 45, 46]}}
        self.config_path.write_text(json.dumps(cfg), encoding="utf-8")
        res = self.build(fleet_rows())
        with self.assertRaises(macros.MacroError) as cm:
            macros.render(res.macros)
        self.assertIn("defined twice", str(cm.exception))
        cfg["experiments"]["E04"]["token"] = "Replay"
        self.config_path.write_text(json.dumps(cfg), encoding="utf-8")
        res = self.build(fleet_rows())
        names = {m.name for m in res.macros}
        self.assertIn("NumFleetReplayAbVftNFourEightMakespanSec", names)
        self.assertIn("NumFleetReplaySeeds", names)
        macros.check(res.macros)

    def test_two_cells_with_the_same_tokens_are_refused(self) -> None:
        cfg = json.loads(json.dumps(CONFIG))
        cfg["experiments"]["E03"]["factors"] = ["evict", "sched"]  # leaves fleet_n out of the names
        self.config_path.write_text(json.dumps(cfg), encoding="utf-8")
        with self.assertRaises(macros.MacroError):
            self.build(fleet_rows())

    def test_config_with_an_unknown_key_is_refused(self) -> None:
        self.config_path.write_text(json.dumps({"experiments": {"E03": {"colour": "red", "metrics": METRICS}}}),
                                    encoding="utf-8")
        with self.assertRaises(ValueError):
            new_numbers.load_config(self.config_path)


if __name__ == "__main__":
    unittest.main()
