"""Tests for what a NEW number is: scales, geometric means, Gain from log ratios."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import figures, loaders, macros, naming, new_numbers, stats, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_macros import CONFIG, fleet_rows  # noqa: E402

GOOD = {"errors": 0, "oom_kills": 0, "verified_agents": 48, "completed_turns": 192, "planned_turns": 192}


class TestStatistics(unittest.TestCase):
    def test_log_scale_cell_value_is_the_geometric_mean(self) -> None:
        iv = stats.cell_interval([1.0, 100.0], "log", seed=1)
        self.assertAlmostEqual(iv.mean, 10.0)
        self.assertAlmostEqual(math.log(iv.hi) - math.log(10.0), math.log(10.0) - math.log(iv.lo))  # even in logs
        half = stats.t975(1) * stats.sd([0.0, math.log(100.0)]) / math.sqrt(2)
        self.assertAlmostEqual(math.log(iv.hi / 10.0), half)
        self.assertEqual(iv.method, "log-t")

    def test_zero_or_less_on_a_log_scale_is_an_error(self) -> None:
        for bad in (0.0, -1.0):
            with self.assertRaises(ValueError):
                stats.cell_interval([1.0, bad, 3.0], "log", seed=1)
            with self.assertRaises(ValueError):
                stats.paired_log({1: 5.0, 2: bad}, {1: 5.0, 2: 6.0})

    def test_linear_scale_keeps_the_arithmetic_mean(self) -> None:
        xs = [3.0, 0.0, -2.0, 7.0, 1.0]
        iv = stats.cell_interval(xs, "linear", seed=1)
        self.assertAlmostEqual(iv.mean, 1.8)
        self.assertEqual(iv.method, "t")
        self.assertEqual((iv.lo, iv.hi), (stats.bootstrap_ci(xs, seed=1).lo, stats.bootstrap_ci(xs, seed=1).hi))

    def test_equal_values_and_one_value_give_no_interval(self) -> None:
        for scale in ("log", "linear"):
            for xs in ([4.0, 4.0, 4.0, 4.0, 4.0], [4.0]):
                iv = stats.cell_interval(xs, scale, seed=1)
                self.assertEqual((iv.mean, iv.lo, iv.hi), (4.0, None, None), (scale, xs))

    def test_gain_is_the_change_between_the_geometric_means(self) -> None:
        b = {s: v for s, v in zip(range(5), (100.0, 150.0, 80.0, 300.0, 120.0))}
        a = {s: v for s, v in zip(range(5), (90.0, 100.0, 85.0, 150.0, 110.0))}
        geo = lambda d: math.exp(sum(math.log(v) for v in d.values()) / len(d))  # noqa: E731
        p = stats.paired_log(a, b)
        gain, lo, hi = p.gain(True)
        self.assertAlmostEqual(gain, 100.0 * (1.0 - geo(a) / geo(b)))  # base: the baseline cell
        self.assertGreater(gain, 0)  # lower is better and the treatment is lower
        self.assertLess(lo, gain)
        self.assertGreater(hi, gain)
        up, ulo, uhi = p.gain(False)  # the same data as a higher-is-better metric: the treatment is worse
        self.assertAlmostEqual(up, 100.0 * (geo(a) / geo(b) - 1.0))
        self.assertLess(up, 0)
        self.assertLess(ulo, uhi)
        factor, flo, fhi = p.factor(True)
        self.assertAlmostEqual(factor, geo(b) / geo(a))
        self.assertLess(flo, fhi)

    def test_gain_uses_the_common_pairs(self) -> None:
        p = stats.paired_log({1: 8.0, 2: 9.0, 3: 5.0}, {2: 10.0, 3: 10.0, 4: 7.0})
        self.assertEqual((p.pairs, p.only_a, p.only_b), ([2, 3], [1], [4]))
        self.assertIsNone(stats.paired_log({1: 1.0}, {2: 1.0}))

    def test_t_quantile_has_six_decimals(self) -> None:
        self.assertEqual((stats.t975(4), stats.t975(9), stats.t975(35)), (2.776445, 2.262157, 2.042272))

    def test_t_table_is_the_quantile_to_six_decimals(self) -> None:
        # An own check: the area of the t density from 0 to the table's value is 0.475.
        def density(x: float, df: int) -> float:
            c = math.exp(math.lgamma((df + 1) / 2.0) - math.lgamma(df / 2.0)) / math.sqrt(df * math.pi)
            return c * (1.0 + x * x / df) ** (-(df + 1) / 2.0)

        def area(t: float, df: int, steps: int = 4000) -> float:
            h = t / steps
            odd = math.fsum(density((2 * i + 1) * h, df) for i in range(steps // 2))
            even = math.fsum(density(2 * i * h, df) for i in range(1, steps // 2))
            return (density(0.0, df) + density(t, df) + 4.0 * odd + 2.0 * even) * h / 3.0

        for df, t in stats._T975_EXACT.items():
            self.assertEqual(round(t, 6), t)
            # Half a unit of the sixth decimal moves the area by the density times 5e-7.
            self.assertLess(abs(area(t, df) - 0.475), density(t, df) * 5.5e-7, df)
        # The small-sample branch of the linear interval reads the same table.
        iv = stats.bootstrap_ci([1.0, 2.0, 4.0], seed="x")
        self.assertAlmostEqual(iv.hi - iv.mean, 4.302653 * stats.sd([1.0, 2.0, 4.0]) / math.sqrt(3), places=12)

    def test_far_run_rule(self) -> None:
        self.assertEqual(stats.far_run([100.0, 104.0, 98.0, 101.0, 205.0], "log"), "largest")
        self.assertEqual(stats.far_run([100.0, 104.0, 98.0, 101.0, 40.0], "log"), "smallest")
        self.assertEqual(stats.far_run([100.0, 104.0, 98.0, 101.0, 110.0], "log"), "")
        self.assertEqual(stats.far_run([0.0, 1.0, 2.0, 1.0, 30.0], "linear"), "largest")
        self.assertEqual(stats.far_run([100.0, 101.0, 205.0], "log"), "")  # too few values for the rule
        self.assertEqual(stats.far_run([5.0, 5.0, 5.0, 5.0], "linear"), "")


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.config_path = Path(self.tmp.name) / "contrasts.json"
        self.cfg = json.loads(json.dumps(CONFIG))

    def build(self, rows) -> new_numbers.NewResult:
        self.cfg["experiments"]["E03"]["replicates"] = synth.plan_of(rows)  # the plan is the rows
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        return new_numbers.build_new(loaders.load_new(self.results), new_numbers.load_config(self.config_path),
                                     self.results, resamples=300)

    def two_cells(self, base, treat):
        """One fleet size, two cells, seeds 42.. with the given makespans."""
        rows = []
        for evict, sched, vals in (("lru", "fcfs", base), ("auto_belady", "vft", treat)):
            for s, v in enumerate(vals, 42):
                rows.append(synth.make_row({"makespan_s": v, "gen_toks_per_s": 40.0 + s / 10,
                                            "vllm_total_kv_hit_pct": 50.0 + s % 3, **GOOD},
                                           evict=evict, sched=sched, seed=s, fleet_n=48))
        return rows


class TestNewNumbers(Base):
    def test_gain_macro_equals_the_gain_from_the_two_cell_macros(self) -> None:
        # The case: the treatment has 0.8 times the same five values, on other seeds.
        base = [100.0, 110.0, 120.0, 140.0, 250.0]
        res = self.build(self.two_cells(base, [0.8 * v for v in (base[3:] + base[:3])]))
        got = {m.name: m.value for m in res.macros}
        t = macros.number(got["NumFleetAbVftNFourEightMakespanSec"])
        b = macros.number(got["NumFleetLruFcfsNFourEightMakespanSec"])
        self.assertEqual(got["NumFleetAbVftNFourEightMakespanGain"], "20.0")
        self.assertAlmostEqual(100.0 * (1.0 - t / b), 20.0, delta=0.1)
        geo = math.exp(sum(math.log(v) for v in base) / 5)
        self.assertAlmostEqual(b, geo, delta=0.05)  # the cell value is the geometric mean, not the mean (144.0)

    def test_every_gain_of_the_fixture_agrees_with_its_cells(self) -> None:
        self.cfg["contrasts"][0]["metrics"] = {"makespan_s": "gain", "gen_toks_per_s": "gain"}
        res = self.build(fleet_rows())
        got = {m.name: m.value for m in res.macros}
        checked = 0
        for n in ("NFourEight", "NNineSix"):
            for token, unit, lower in (("Makespan", "Sec", True), ("GenToksPerS", "", False)):
                t = macros.number(got[f"NumFleetAbVft{n}{token}{unit}"])
                b = macros.number(got[f"NumFleetLruFcfs{n}{token}{unit}"])
                gain = 100.0 * (1.0 - t / b) if lower else 100.0 * (t / b - 1.0)
                printed = macros.number(got[f"NumFleetAbVft{n}{token}Gain"])
                self.assertLessEqual(abs(gain - printed), 0.1 + 1e-9, (n, token, gain, printed))
                checked += 1
        self.assertEqual(checked, 4)

    def test_build_stops_when_the_cells_are_printed_too_coarse_for_the_gain(self) -> None:
        self.cfg["experiments"]["E03"]["metrics"]["makespan_s"]["decimals"] = 0
        base = [1.2, 1.3, 1.4, 1.5, 1.6]
        with self.assertRaises(macros.MacroError) as cm:
            self.build(self.two_cells(base, [0.8 * v for v in base]))
        self.assertIn("more decimals", str(cm.exception))

    def test_ratio_and_diff(self) -> None:
        self.cfg["contrasts"][0]["metrics"] = {"makespan_s": "ratio", "vllm_total_kv_hit_pct": "diff"}
        base = [100.0, 110.0, 120.0, 140.0, 250.0]
        rows = self.two_cells(base, [v / 2.0 for v in base])
        for r in rows:
            if r["evict"] == "auto_belady":
                r["vllm_total_kv_hit_pct"] = float(r["vllm_total_kv_hit_pct"]) + 12.0 + r["seed"] % 2
        res = self.build(rows)
        got = {m.name: m.value for m in res.macros}
        self.assertEqual(got["NumFleetAbVftNFourEightMakespanRatio"], "2.00")  # the treatment is 2.00 times better
        self.assertNotIn("NumFleetAbVftNFourEightMakespanRatioLo", got)  # every pair has the same ratio
        self.assertEqual(got["NumFleetAbVftNFourEightVllmTotalKvHitDiff"], "12.4")
        self.assertIn("NumFleetAbVftNFourEightVllmTotalKvHitDiffLo", got)

    def test_zero_on_a_log_metric_stops_the_build_and_names_the_run(self) -> None:
        rows = self.two_cells([100.0, 110.0, 120.0], [80.0, 0.0, 96.0])
        bad = next(r for r in rows if r["makespan_s"] == 0.0)
        with self.assertRaises(new_numbers.ScaleError) as cm:
            self.build(rows)
        self.assertIn(str(bad["run_id"]), str(cm.exception))

    def test_equal_counts_print_no_lo_and_hi(self) -> None:
        self.cfg["experiments"]["E03"]["metrics"]["oom_kills"] = {"scale": "linear"}
        res = self.build(fleet_rows())
        got = {m.name: m.value for m in res.macros}
        self.assertEqual(got["NumFleetAbVftNFourEightOomKills"], "0")
        self.assertNotIn("NumFleetAbVftNFourEightOomKillsLo", got)
        self.assertNotIn("NumFleetAbVftNFourEightOomKillsHi", got)
        self.assertIn("NumFleetAbVftNFourEightMakespanSecLo", got)

    def test_stop_rule_reads_the_log_scale_interval(self) -> None:
        res = self.build(fleet_rows())
        row = next(r for r in res.stop_rule if r["contrast"] == "NumFleetAbVftNFourEightMakespanGain")
        gain = macros.number(row["value"])
        self.assertAlmostEqual(float(row["rule_effect"]), -math.log(1.0 - gain / 100.0), delta=0.002)
        self.assertLess(float(row["rule_half_width"]), float(row["rule_effect"]) / 2)
        self.assertEqual(row["decision"], "resolved")

    def test_far_run_gets_a_flag_in_the_notes_and_the_stop_rule_table(self) -> None:
        base = [100.0, 104.0, 98.0, 101.0, 210.0]  # one slow run in five
        res = self.build(self.two_cells(base, [80.0, 83.0, 78.0, 81.0, 84.0]))
        self.assertTrue(any(n.startswith("FAR RUN E03 LruFcfsNFourEight makespan_s: the largest") for n in res.notes))
        row = next(r for r in res.stop_rule if r["metric"] == "makespan_s")
        self.assertEqual(row["far_run"], "baseline:largest")
        flagged = [s for s in res.cells if s.far]
        self.assertEqual([(s.label, s.metric) for s in flagged], [("LruFcfsNFourEight", "makespan_s")])


class TestConfigScales(Base):
    def refused(self, text: str) -> None:
        from analysis import config
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        with self.assertRaises(config.ConfigError) as cm:
            new_numbers.load_config(self.config_path)
        self.assertIn(text, str(cm.exception))

    def test_metric_without_a_scale_is_an_error(self) -> None:
        self.cfg["experiments"]["E03"]["metrics"]["makespan_s"] = {"better": "lower"}
        self.refused("needs a scale")

    def test_experiment_without_metrics_is_an_error(self) -> None:
        del self.cfg["experiments"]["E03"]["metrics"]
        self.refused("names at least one metric")

    def test_gain_on_a_linear_metric_is_an_error(self) -> None:
        self.cfg["contrasts"][0]["metrics"] = {"vllm_total_kv_hit_pct": "gain"}
        self.refused("log-scale metrics only")

    def test_diff_on_a_log_metric_is_an_error(self) -> None:
        self.cfg["contrasts"][0]["metrics"] = {"makespan_s": "diff"}
        self.refused("gets gain or ratio")

    def test_gain_without_a_direction_is_an_error(self) -> None:
        del self.cfg["experiments"]["E03"]["metrics"]["makespan_s"]["better"]
        self.refused("needs a direction")

    def test_contrast_on_a_metric_the_experiment_does_not_name(self) -> None:
        self.cfg["contrasts"][0]["metrics"] = {"ttft_p50_ms": "gain"}
        self.refused("has no scale")


class TestWording(Base):
    def test_no_name_and_no_label_says_median_or_typical(self) -> None:
        res = self.build(fleet_rows())
        texts = [m.name for m in res.macros] + sorted(naming.STATISTICS) + new_numbers.STOP_RULE_COLUMNS
        for single in (True, False):
            for canvas in (figures.fig_contrasts(res.contrasts, single=single),
                           figures.fig_cells("E03", res.cells, single=single)):
                texts += canvas.svg
        self.assertGreater(len(texts), 100)
        for t in texts:
            self.assertNotRegex(t.lower(), r"median|typical", t)

    def test_figures_draw_every_run(self) -> None:
        res = self.build(fleet_rows())
        cells = figures.fig_cells("E03", res.cells, single=False)
        points = sum(1 for s in cells.svg if f'fill="{figures.POINT}"' in s)
        self.assertEqual(points, sum(len(s.values) for s in res.cells))
        self.assertEqual(points, 4 * 3 * 5)  # four cells, three metrics, five runs
        contrasts = figures.fig_contrasts(res.contrasts, single=False)
        points = sum(1 for s in contrasts.svg if f'fill="{figures.POINT}"' in s)
        self.assertEqual(points, sum(len(c.pair_values) for c in res.contrasts if c.statistic == "Gain"))


if __name__ == "__main__":
    unittest.main()
