"""Coverage of the 95% intervals on a skewed shape, with fixed seeds.

Shape: 100 x exp(normal(0, 1.0)), a lognormal with s = 1.0. 1,000
trials each. The cell value of a log-scale metric is the geometric mean
(truth: 100). ``Gain`` is the percent change between two geometric means
(truth: 20% for a treatment that is 0.8 times an independent draw).

The two helpers fall back to the statistics of commit abcaf2d when the
log-scale functions do not exist, so this file can run on that commit: there
the cell test and the 10-seed Gain test fail on coverage (the old cell
interval covered about 90% and the old Gain interval about 77%).
"""

from __future__ import annotations

import math
import random
import unittest

from analysis import stats

TRIALS = 1000


def draw(rng: random.Random) -> float:
    return 100.0 * math.exp(rng.gauss(0.0, 1.0))


def cell_interval(xs: list[float], seed: str) -> tuple[float, float, float]:
    """(lo, hi, truth) of the cell value."""
    if hasattr(stats, "cell_interval"):
        iv = stats.cell_interval(xs, "log", seed=seed)
        return iv.lo, iv.hi, 100.0
    iv = stats.bootstrap_ci(xs, seed=seed, resamples=1000)  # abcaf2d: the mean with the bootstrap-t interval
    return iv.lo, iv.hi, 100.0 * math.exp(0.5)


def gain_interval(a: dict, b: dict, seed: str) -> tuple[float, float, float]:
    """(lo, hi, truth) of the gain of a against b, lower is better."""
    if hasattr(stats, "paired_log"):
        _, lo, hi = stats.paired_log(a, b).gain(True)
        return lo, hi, 20.0
    iv = stats.paired(a, b, seed=seed, kind="pct", resamples=1000).interval  # abcaf2d: mean of percent changes
    return iv.lo, iv.hi, -20.0


def coverage(n: int, what: str) -> float:
    hit = 0
    for trial in range(TRIALS):
        rng = random.Random(f"skew:{what}:{n}:{trial}")
        xs = [draw(rng) for _ in range(n)]
        if what == "cell":
            lo, hi, truth = cell_interval(xs, f"t{trial}")
        else:
            ys = [draw(rng) for _ in range(n)]
            lo, hi, truth = gain_interval({i: 0.8 * y for i, y in enumerate(ys)}, dict(enumerate(xs)), f"t{trial}")
        hit += lo <= truth <= hi
    return 100.0 * hit / TRIALS


class TestSkewedCoverage(unittest.TestCase):
    def check(self, n: int, what: str) -> None:
        got = coverage(n, what)
        print(f"coverage lognormal s=1.0 n={n} {what}: {got:.1f}% of {TRIALS} trials")
        self.assertGreaterEqual(got, 93.0)
        self.assertLessEqual(got, 97.0)

    def test_cell_value_at_five_seeds(self) -> None:
        self.check(5, "cell")

    def test_gain_at_five_seeds(self) -> None:
        self.check(5, "gain")

    def test_gain_at_ten_seeds(self) -> None:
        self.check(10, "gain")

    def test_cell_value_at_three_and_ten_seeds(self) -> None:
        self.check(3, "cell")
        self.check(10, "cell")


class TestTwoBlockCoverage(unittest.TestCase):
    """A cell whose replicates ran in two blocks: one value per replicate, 4,000 trials, fixed seeds.

    Two designs: n seeds
    in each of two blocks, ln x = ln 100 + seed effect + block effect (sd 0.1)
    + noise (sd 0.05); the treatment is 0.8 times the baseline, and in the
    second design its gain differs by seed (sd 0.1). The build's statistic is under test:
    ``new_numbers.replicate_values`` and then the cell and the paired interval.

    The cell is held against its value in the two blocks that ran. Two blocks
    cannot show how far another pair of blocks would move the cell, so against
    the value over all possible blocks the same interval covers less when the
    seeds differ little. A design whose two blocks hold different seeds
    stops the build: tests/test_analysis_replicates.py.
    """

    TRIALS = 4000

    def cover(self, sigma: float, n: int) -> dict[str, float]:
        from analysis import new_numbers
        hit = {"cell": 0, "cell over all blocks": 0, "gain, same on every seed": 0, "gain, differs by seed": 0}
        for trial in range(self.TRIALS):
            rng = random.Random(f"second-fixes-cov:lognormal s={sigma:g}:{n}:{trial}")
            seed_eff = {s: rng.gauss(0.0, sigma) for s in range(1, n + 1)}
            blk = {bl: rng.gauss(0.0, 0.1) for bl in ("1", "2")}
            b = {(bl, s, ""): 100.0 * math.exp(seed_eff[s] + blk[bl] + rng.gauss(0.0, 0.05))
                 for bl in blk for s in seed_eff}
            a8 = {k: 0.8 * v * math.exp(0.03 * rng.gauss(0.0, 1.0)) for k, v in b.items()}
            u = {s: rng.gauss(0.0, 0.1) for s in seed_eff}
            a9 = {k: 0.8 * v * math.exp(u[k[1]] + 0.03 * rng.gauss(0.0, 1.0)) for k, v in b.items()}
            rb = new_numbers.replicate_values(b, "log")
            self.assertEqual(len(rb), n)
            iv = stats.cell_interval(list(rb.values()), "log", seed="x")
            hit["cell"] += iv.lo <= 100.0 * math.exp((blk["1"] + blk["2"]) / 2.0) <= iv.hi
            hit["cell over all blocks"] += iv.lo <= 100.0 <= iv.hi
            for name, a in (("gain, same on every seed", a8), ("gain, differs by seed", a9)):
                _, lo, hi = stats.paired_log(new_numbers.replicate_values(a, "log"), rb).gain(True)
                hit[name] += lo <= 20.0 <= hi
        return {name: 100.0 * h / self.TRIALS for name, h in hit.items()}

    def test_cell_and_gain_cover_at_five_seeds_in_two_blocks(self) -> None:
        for sigma in (0.25, 0.5, 1.0):
            got = self.cover(sigma, 5)
            print(f"coverage two blocks lognormal s={sigma:g} n=5: "
                  + ", ".join(f"{name} {pct:.1f}%" for name, pct in got.items()) + f" of {self.TRIALS} trials")
            for name in ("cell", "gain, same on every seed", "gain, differs by seed"):
                self.assertGreaterEqual(got[name], 93.0, (sigma, name))
                self.assertLessEqual(got[name], 97.0, (sigma, name))


class TestFarRunRate(unittest.TestCase):
    """How often the far-run flag fires, with fixed seeds, 5,000 samples of 5 runs."""

    def rate(self, make) -> float:
        fired = total = 0
        for trial in range(5000):
            xs = make(random.Random(f"far:{trial}"))
            if xs is None:
                continue
            total += 1
            fired += bool(stats.far_run(xs, "log"))
        return 100.0 * fired / total

    def test_normal_data_is_seldom_flagged(self) -> None:
        got = self.rate(lambda rng: [rng.gauss(100.0, 10.0) for _ in range(5)])
        print(f"far-run flag on normal data, n=5: {got:.1f}%")
        self.assertLess(got, 5.0)

    def test_one_slow_run_in_five_is_flagged(self) -> None:
        def two_mode(rng: random.Random):
            slow = [rng.random() >= 0.8 for _ in range(5)]
            if sum(slow) != 1:
                return None
            return [rng.gauss(200.0, 10.0) if s else rng.gauss(100.0, 5.0) for s in slow]

        got = self.rate(two_mode)
        print(f"far-run flag on the two-mode shape with exactly one slow run, n=5: {got:.1f}%")
        self.assertGreater(got, 90.0)


if __name__ == "__main__":
    unittest.main()
