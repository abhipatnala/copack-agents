"""Tests for the regime map: the outcome of each cell, the floor mark, the table and the figure."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from analysis import pdfcheck, regime_map, stats

SEEDS = [42, 43, 44, 45, 46]
K = 3.2  # MiB of kernel memory for each idle VM


def values(base: float, noise=(0.00, 0.02, -0.02, 0.01, -0.01)) -> dict[int, float]:
    """A mode's metric by replicate: ``base`` times a small known factor for each seed."""
    return {s: base * math.exp(e) for s, e in zip(SEEDS, noise)}


def made_up_map() -> list[regime_map.MapCell]:
    """Six cells with a known answer: two budgets by three idle ratios, 256 agents.

    The swap mode's slowdown is 2.0 in every cell. The freeze mode's is 2.0
    times a factor: 0.8 (20% better), 1.25 (25% worse) or about 1.0.
    """
    cells = []
    plan = {  # (budget MiB, idle ratio) -> the freeze mode's factor and its noise
        (51200.0, 3.1): (1.25, (0.03, -0.01, 0.02, 0.00, 0.01)), (51200.0, 15.8): (1.0, (0.05, -0.05, 0.03, -0.03, 0.0)),
        (51200.0, 47.0): (0.8, (0.03, -0.01, 0.02, 0.00, 0.01)),
        (2048.0, 3.1): (1.0, (0.05, -0.05, 0.03, -0.03, 0.0)), (2048.0, 15.8): (0.8, (0.03, -0.01, 0.02, 0.00, 0.01)),
        (2048.0, 47.0): (0.8, (0.03, -0.01, 0.02, 0.00, 0.01)),
    }
    for (budget, idle), (factor, noise) in plan.items():
        cells.append(regime_map.map_cell(values(2.0 * factor, noise), values(2.0, (0.0,) * 5), agents=256,
                                         budget_mib=budget, idle_per_active=idle, kernel_mib_per_vm=K))
    return cells


class TestCell(unittest.TestCase):
    def test_outcome_rule(self) -> None:
        self.assertEqual(regime_map.outcome_of(20.0, 15.0, 24.0), "freeze better")
        self.assertEqual(regime_map.outcome_of(-25.0, -31.0, -19.0), "swap better")
        self.assertEqual(regime_map.outcome_of(2.0, -3.0, 7.0), "no difference shown")
        self.assertEqual(regime_map.outcome_of(2.0, 0.0, 7.0), "no difference shown")  # an end at 0 holds 0
        self.assertEqual(regime_map.outcome_of(20.0, None, None), "no difference shown")  # one pair
        self.assertEqual(regime_map.outcome_of(20.0, None, None, exact=True), "freeze better")
        self.assertEqual(regime_map.outcome_of(0.0, None, None, exact=True), "no difference shown")

    def test_known_answer(self) -> None:
        noise = (0.03, -0.01, 0.02, 0.00, 0.01)
        cell = regime_map.map_cell(values(1.6, noise), values(2.0, (0.0,) * 5), agents=256, budget_mib=2048.0,
                                   idle_per_active=15.8, kernel_mib_per_vm=K)
        # The log ratios are ln 0.8 plus the noise. Their mean is ln 0.8 + 0.01.
        self.assertAlmostEqual(cell.gain, 100.0 * (1.0 - 0.8 * math.exp(0.01)), places=9)
        half = stats.t975(4) * stats.sd(list(noise)) / math.sqrt(5)
        self.assertAlmostEqual(cell.lo, 100.0 * (1.0 - 0.8 * math.exp(0.01 + half)), places=9)
        self.assertAlmostEqual(cell.hi, 100.0 * (1.0 - 0.8 * math.exp(0.01 - half)), places=9)
        self.assertEqual((cell.outcome, cell.pairs, cell.budget_mib_per_agent, cell.agents), ("freeze better", 5, 8.0, 256))

    def test_a_metric_where_higher_is_better(self) -> None:
        cell = regime_map.map_cell(values(96.0), values(80.0), agents=256, budget_mib=2048.0, idle_per_active=4.0,
                                   kernel_mib_per_vm=K, lower_is_better=False)
        self.assertEqual(cell.outcome, "freeze better")
        self.assertAlmostEqual(cell.gain, 20.0, delta=0.5)

    def test_one_pair_shows_no_difference_and_the_same_ratio_in_every_pair_does(self) -> None:
        one = regime_map.map_cell({42: 1.6}, {42: 2.0}, agents=256, budget_mib=2048.0, idle_per_active=4.0,
                                  kernel_mib_per_vm=K)
        self.assertEqual((one.outcome, one.lo, one.pairs), ("no difference shown", None, 1))
        same = regime_map.map_cell({s: 1.6 for s in SEEDS}, {s: 2.0 for s in SEEDS}, agents=256, budget_mib=2048.0,
                                   idle_per_active=4.0, kernel_mib_per_vm=K)
        self.assertEqual((same.outcome, same.lo), ("freeze better", None))

    def test_modes_must_have_the_same_replicates(self) -> None:
        with self.assertRaises(regime_map.MapError) as cm:
            regime_map.map_cell({42: 1.0, 43: 1.0}, {42: 1.0}, agents=256, budget_mib=2048.0, idle_per_active=4.0,
                                kernel_mib_per_vm=K)
        self.assertIn("use the same replicates", str(cm.exception))


class TestFloor(unittest.TestCase):
    def test_kernel_share_of_the_plan(self) -> None:
        # The plan's floor cell: 768 agents, a budget of 5,491 MiB. All VMs live hold 45% of it as kernel memory.
        self.assertAlmostEqual(regime_map.kernel_share(768, K, 5491.0), 0.4476, places=4)
        # 48 agents in 3 GiB: 5%.
        self.assertAlmostEqual(regime_map.kernel_share(48, K, 3072.0), 0.05, places=9)
        with self.assertRaises(regime_map.MapError):
            regime_map.kernel_share(0, K, 100.0)

    def test_floor_mark_is_set_by_the_design_and_not_by_the_outcome(self) -> None:
        same = {s: 2.0 for s in SEEDS}
        floor = regime_map.map_cell(same, same, agents=768, budget_mib=5491.0, idle_per_active=3.1, kernel_mib_per_vm=K)
        self.assertEqual((floor.floor_binds, floor.outcome), (True, "no difference shown"))
        for freeze in (values(1.0), values(4.0)):  # the freeze wins or loses: the mark does not move
            cell = regime_map.map_cell(freeze, values(2.0), agents=256, budget_mib=2048.0, idle_per_active=3.1,
                                       kernel_mib_per_vm=K)
            self.assertTrue(cell.floor_binds)  # 256 x 3.2 / 2,048 is exactly 40%
            self.assertAlmostEqual(cell.kernel_share, 0.40, places=12)
        roomy = regime_map.map_cell(same, same, agents=256, budget_mib=2049.0, idle_per_active=3.1, kernel_mib_per_vm=K)
        self.assertFalse(roomy.floor_binds)
        other = regime_map.map_cell(same, same, agents=256, budget_mib=2049.0, idle_per_active=3.1, kernel_mib_per_vm=K,
                                    floor_share=0.30)
        self.assertTrue(other.floor_binds)


class TestTableAndFigure(unittest.TestCase):
    def test_table_of_the_made_up_map(self) -> None:
        rows = regime_map.table(made_up_map())
        self.assertEqual([(r["budget_mib_per_agent"], r["idle_per_active"], r["outcome"], r["floor"]) for r in rows], [
            ("200.0", "3.1", "swap better", ""), ("200.0", "15.8", "no difference shown", ""),
            ("200.0", "47.0", "freeze better", ""),
            ("8.0", "3.1", "no difference shown", "binds"), ("8.0", "15.8", "freeze better", "binds"),
            ("8.0", "47.0", "freeze better", "binds")])
        self.assertEqual((rows[0]["kernel_share_pct"], rows[3]["kernel_share_pct"]), ("1.6", "40.0"))
        self.assertEqual(rows[2]["gain_pct"], f"{100.0 * (1.0 - 0.8 * math.exp(0.01)):.1f}")
        self.assertEqual(rows[0]["gain_pct"], f"{100.0 * (1.0 - 1.25 * math.exp(0.01)):.1f}")
        self.assertEqual({r["pairs"] for r in rows}, {"5"})
        self.assertTrue(float(rows[1]["lo"]) < 0 < float(rows[1]["hi"]))

    def test_figure_marks_the_floor_cells_and_keeps_its_text_on_the_page(self) -> None:
        cells = made_up_map()
        for single in (True, False):
            c = regime_map.figure(cells, single=single)
            self.assertEqual(c.texts_outside_the_page(), [], single)
            svg = c.to_svg()
            self.assertEqual(svg.count(">floor<"), 3)  # the three cells of the tight budget
            for text in (">200.0<", ">8.0<", ">3.1<", ">15.8<", ">47.0<", ">freeze better<", ">swap better<",
                         ">no difference shown<"):
                self.assertIn(text, svg)
            gain = f"{100.0 * (1.0 - 0.8 * math.exp(0.01)):+.1f}"
            self.assertEqual(svg.count(f">{gain}<"), 3)  # three cells with the 20% factor
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "map.pdf"
                c.save(path)
                self.assertTrue(pdfcheck.all_embedded(path))  # every font of the PDF is embedded

    def test_two_figures_from_the_same_cells_are_the_same_bytes(self) -> None:
        cells = made_up_map()
        self.assertEqual(regime_map.figure(cells, single=True).to_bytes(),
                         regime_map.figure(list(reversed(cells)), single=True).to_bytes())

    def test_cell_that_was_not_run_is_drawn_as_not_run(self) -> None:
        svg = regime_map.figure(made_up_map()[:5], single=True).to_svg()
        self.assertEqual(svg.count(">not run<"), 1)
        with self.assertRaises(regime_map.MapError):
            regime_map.figure([], single=True)
        with self.assertRaises(regime_map.MapError):
            regime_map.figure(made_up_map()[:1] * 2, single=True)


if __name__ == "__main__":
    unittest.main()
