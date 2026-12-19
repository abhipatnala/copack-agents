"""Tests for the statistics: seeded bootstrap intervals, paired contrasts, the stop rule."""

from __future__ import annotations

import random
import unittest

from analysis import stats

TRIALS = 1000


def coverage(n: int, method: str, trials: int = TRIALS, resamples: int = 1000) -> float:
    """Percent of trials whose 95% interval holds the known mean of normal samples."""
    rng = random.Random(f"coverage:normal:{n}")
    hit = 0
    for trial in range(trials):
        xs = [rng.gauss(100.0, 5.0) for _ in range(n)]
        iv = stats.bootstrap_ci(xs, seed=f"t:{trial}", resamples=resamples, method=method)
        hit += iv.lo <= 100.0 <= iv.hi
    return 100.0 * hit / trials


class TestCoverage(unittest.TestCase):
    def test_interval_covers_a_known_mean_at_five_seeds(self) -> None:
        got = coverage(5, "t")
        print(f"coverage n=5 bootstrap-t: {got:.1f}% of {TRIALS} trials")
        self.assertGreaterEqual(got, 93.0)
        self.assertLessEqual(got, 97.0)

    def test_interval_covers_a_known_mean_at_ten_seeds(self) -> None:
        got = coverage(10, "t")
        print(f"coverage n=10 bootstrap-t: {got:.1f}% of {TRIALS} trials")
        self.assertGreaterEqual(got, 93.0)
        self.assertLessEqual(got, 97.0)

    def test_interval_covers_a_known_mean_at_three_seeds(self) -> None:
        got = coverage(3, "t")  # three values: the Student t interval
        print(f"coverage n=3 student-t: {got:.1f}% of {TRIALS} trials")
        self.assertGreaterEqual(got, 93.0)
        self.assertLessEqual(got, 97.0)

    def test_percentile_interval_is_too_narrow_at_five_seeds(self) -> None:
        # This is why the default method is the bootstrap-t interval. The long-run value is
        # 83.7% (80,000 trials). This sample of 1,000 trials gives 80.7%, a low draw.
        got = coverage(5, "percentile")
        print(f"coverage n=5 percentile: {got:.1f}% of {TRIALS} trials")
        self.assertLess(got, 90.0)


class TestInterval(unittest.TestCase):
    XS = [501.2, 498.7, 510.3, 495.1, 503.9]

    def test_same_seed_gives_the_same_interval(self) -> None:
        a = stats.bootstrap_ci(self.XS, seed=7)
        b = stats.bootstrap_ci(self.XS, seed=7)
        c = stats.bootstrap_ci(self.XS, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual((a.lo, a.hi), (c.lo, c.hi))
        self.assertAlmostEqual(a.mean, sum(self.XS) / 5)
        self.assertLess(a.lo, a.mean)
        self.assertGreater(a.hi, a.mean)
        self.assertEqual((a.n, a.method), (5, "t"))

    def test_one_seed_gives_no_interval(self) -> None:
        iv = stats.bootstrap_ci([42.0], seed=1)
        self.assertEqual((iv.mean, iv.lo, iv.hi, iv.n, iv.method), (42.0, None, None, 1, "none"))
        self.assertIsNone(iv.half_width)
        self.assertFalse(iv.excludes_zero())

    def test_equal_values_give_a_zero_width_interval(self) -> None:
        iv = stats.bootstrap_ci([3.0, 3.0, 3.0], seed=1)
        self.assertEqual((iv.lo, iv.hi, iv.method), (3.0, 3.0, "degenerate"))
        # Nine values of 0.03: their mean is not 0.03 in binary, so their spread is not 0.0.
        self.assertNotEqual(stats.sd([0.03] * 9), 0.0)
        iv = stats.bootstrap_ci([0.03] * 9, seed=1)
        self.assertEqual((iv.mean, iv.lo, iv.hi, iv.method), (0.03, 0.03, 0.03, "degenerate"))

    def test_two_or_three_values_use_the_student_t_interval(self) -> None:
        iv = stats.bootstrap_ci([1.0, 2.0], seed=1)
        self.assertEqual(iv.method, "student-t")
        self.assertAlmostEqual(iv.half_width, 12.706205 * 0.5, places=9)
        iv = stats.bootstrap_ci([1.0, 2.0, 3.0], seed=1)
        self.assertEqual(iv.method, "student-t")
        self.assertAlmostEqual(iv.half_width, 4.302653 / 3**0.5, places=9)
        self.assertEqual(stats.bootstrap_ci([1.0, 2.0, 3.0, 5.0], seed=1).method, "t")

    def test_resample_of_equal_values_is_not_used(self) -> None:
        # 0.1 + 0.2 style values: the mean of three equal values is not the value itself,
        # so a deviation test against 0.0 would let a huge statistic through.
        xs = [0.1, 0.7, 1.3, 2.9]
        iv = stats.bootstrap_ci(xs, seed=3, resamples=4000)
        self.assertLess(iv.hi - iv.lo, 100 * stats.sd(xs))

    def test_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            stats.bootstrap_ci([], seed=1)
        with self.assertRaises(ValueError):
            stats.bootstrap_ci([1.0, 2.0], seed=1, method="bca")
        with self.assertRaises(ValueError):
            stats.bootstrap_ci([1.0, 2.0], seed=1, level=1.5)

    def test_helpers(self) -> None:
        self.assertAlmostEqual(stats.sd([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]), 2.13809, places=5)
        self.assertAlmostEqual(stats.cv_pct([90.0, 100.0, 110.0]), 10.0)
        self.assertIsNone(stats.cv_pct([5.0]))
        self.assertEqual(stats.quantile([1.0, 2.0, 3.0, 4.0], 0.5), 2.5)


class TestPaired(unittest.TestCase):
    def test_shared_noise_cancels(self) -> None:
        rng = random.Random(11)
        noise = {s: rng.gauss(0.0, 40.0) for s in range(42, 47)}  # the fleet of each seed
        b = {s: 500.0 + noise[s] for s in noise}
        a = {s: 0.9 * b[s] + rng.gauss(0.0, 1.0) for s in noise}  # 10% faster on every seed
        p = stats.paired(a, b, seed="x", kind="pct")
        self.assertEqual(p.seeds, [42, 43, 44, 45, 46])
        self.assertAlmostEqual(p.interval.mean, -10.0, delta=0.5)
        self.assertLess(p.interval.half_width, 1.0)
        self.assertTrue(p.interval.excludes_zero())
        unpaired = stats.bootstrap_ci(list(a.values()), seed="y")
        self.assertGreater(unpaired.half_width, 20.0)  # the same data without pairing

    def test_missing_seed_is_left_out_and_listed(self) -> None:
        a = {42: 10.0, 43: 11.0, 44: 12.0}
        b = {42: 20.0, 44: 24.0, 45: 30.0}
        p = stats.paired(a, b, seed=1, kind="diff")
        self.assertEqual((p.seeds, p.only_a, p.only_b), ([42, 44], [43], [45]))
        self.assertEqual(p.interval.mean, -11.0)

    def test_no_common_seed(self) -> None:
        self.assertIsNone(stats.paired({42: 1.0}, {43: 1.0}, seed=1))

    def test_one_common_seed_has_no_interval(self) -> None:
        p = stats.paired({42: 90.0}, {42: 100.0}, seed=1)
        self.assertEqual((p.interval.mean, p.interval.lo), (-10.0, None))

    def test_zero_baseline(self) -> None:
        with self.assertRaises(ZeroDivisionError):
            stats.paired({42: 1.0}, {42: 0.0}, seed=1, kind="pct")


class TestStopRule(unittest.TestCase):
    def test_rule(self) -> None:
        self.assertEqual(stats.stop_rule(10.0, 4.0, 5), stats.RESOLVED)
        self.assertEqual(stats.stop_rule(-10.0, 5.0, 5), stats.RESOLVED)  # half-width equal to half the effect
        self.assertEqual(stats.stop_rule(10.0, 6.0, 5), stats.EXTEND)
        self.assertEqual(stats.stop_rule(10.0, 6.0, 9), stats.EXTEND)
        self.assertEqual(stats.stop_rule(10.0, 6.0, 10), stats.NO_DIFFERENCE)
        self.assertEqual(stats.stop_rule(10.0, 1.0, 10), stats.RESOLVED)
        self.assertEqual(stats.stop_rule(10.0, 1.0, 4), stats.RUN_FIRST_BATCH)
        self.assertEqual(stats.stop_rule(10.0, None, 1), stats.RUN_FIRST_BATCH)
        self.assertEqual(stats.stop_rule(0.0, 0.5, 10), stats.NO_DIFFERENCE)

    def test_seeds_needed_equals_the_audit_table(self) -> None:
        # audit/numbers-recompute.md, "Seeds per arm for a 95% interval on the difference".
        # The effects are the audit's recomputed values before rounding.
        for effect, n2, n5, n10 in ((5.873, 5, 24, 90), (17.091, 3, 5, 12), (13.217, 3, 6, 19),
                                    (21.370, 3, 4, 9), (28.299, 3, 3, 6), (1.438, 60, 200, 200),
                                    (28.794, 3, 3, 6), (16.801, 3, 5, 13)):
            self.assertEqual((stats.seeds_needed(effect, 2.0), stats.seeds_needed(effect, 5.0),
                              stats.seeds_needed(effect, 10.0)), (n2, n5, n10), effect)

    def test_slope(self) -> None:
        b, a = stats.slope([(64.0, 300.0), (128.0, 500.0), (256.0, 900.0)])
        self.assertAlmostEqual(b, 3.125)
        self.assertAlmostEqual(a, 100.0)
        with self.assertRaises(ValueError):
            stats.slope([(1.0, 2.0), (1.0, 3.0)])


if __name__ == "__main__":
    unittest.main()
