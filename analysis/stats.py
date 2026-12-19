"""Statistics for repeated runs: seeded bootstrap intervals, paired contrasts, the stop rule.

Standard library only. Every random draw comes from a ``random.Random`` that
the caller seeds, so the same input gives the same interval on every host.

The default interval is the bootstrap-t (studentized) interval of the mean.
The plan runs 5 to 10 seeds per cell. With so few values the plain percentile
bootstrap is too narrow (it covers a known mean in 83.7% of trials at n = 5,
measured over 80,000 trials; one sample of 1,000 trials lies 2 to 3 points
from that, see tests/test_analysis_stats.py), and the bootstrap-t interval
keeps its level.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

DEFAULT_RESAMPLES = 2000
MIN_BOOTSTRAP_N = 4  # below this the interval is the Student t interval
MIN_SEEDS = 5  # the plan's first batch
MAX_SEEDS = 10  # the plan's limit after one extension


def mean(xs: list[float]) -> float:
    return math.fsum(xs) / len(xs)


def sd(xs: list[float]) -> float:
    """Sample standard deviation (n - 1). 0.0 for one value."""
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def cv_pct(xs: list[float]) -> float | None:
    """Coefficient of variation in percent. None for one value or a zero mean."""
    if len(xs) < 2 or mean(xs) == 0:
        return None
    return 100.0 * sd(xs) / abs(mean(xs))


def quantile(sorted_xs: list[float], q: float) -> float:
    """Linear-interpolation quantile of a sorted list (the common type 7 rule)."""
    if not sorted_xs:
        raise ValueError("quantile of no values")
    pos = q * (len(sorted_xs) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


@dataclass(frozen=True)
class Interval:
    """A mean with its interval. ``lo`` and ``hi`` are None when no interval exists (n = 1)."""

    mean: float
    lo: float | None
    hi: float | None
    n: int
    level: float
    method: str  # "t", "percentile", "student-t" (n = 2 or 3), "degenerate" (equal values), "none" (n = 1)

    @property
    def half_width(self) -> float | None:
        return None if self.lo is None or self.hi is None else (self.hi - self.lo) / 2.0

    def excludes_zero(self) -> bool:
        return self.lo is not None and self.hi is not None and (self.lo > 0 or self.hi < 0)


def bootstrap_ci(xs: list[float], *, seed: int | str, level: float = 0.95, resamples: int = DEFAULT_RESAMPLES,
                 method: str = "t") -> Interval:
    """Interval for the mean of ``xs`` from ``resamples`` seeded resamples.

    ``method="t"``: resample, studentize each resample mean with its own
    standard error, and invert the quantiles of that statistic. A resample
    whose values are all equal has no standard error and is drawn again.
    ``method="percentile"``: the quantiles of the resample means.
    One value gives no interval. Equal values give a zero-width interval.
    Two or three values give the Student t interval (``method`` is then
    ``student-t`` in the result), because they are too few to resample.
    """
    if not xs:
        raise ValueError("an interval needs at least one value")
    if method not in ("t", "percentile"):
        raise ValueError(f"unknown method {method!r}")
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1")
    n, m, s = len(xs), mean(xs), sd(xs)
    if n == 1:
        return Interval(m, None, None, 1, level, "none")
    if s == 0.0 or min(xs) == max(xs):
        # Equal values: the mean of nine values of 0.05 is not 0.05 in binary, so the spread
        # around it is a rounding error above 0, and no resample would have a spread of its own.
        m = m if s == 0.0 else xs[0]
        return Interval(m, m, m, n, level, "degenerate")
    if n < MIN_BOOTSTRAP_N:
        # Two or three values have too few different resamples: the bootstrap-t
        # interval covered a known mean in 81% of 1,000 trials at n = 3. The
        # Student t interval is exact for normal data and is used in its place.
        if abs(level - 0.95) > 1e-12:
            raise ValueError("with fewer than 4 values only the 95% level is supported")
        half = t975(n - 1) * s / math.sqrt(n)
        return Interval(m, m - half, m + half, n, level, "student-t")
    rng = random.Random(seed)
    alpha = 1.0 - level
    root_n = math.sqrt(n)
    stats: list[float] = []
    tries = 0
    while len(stats) < resamples:
        tries += 1
        if tries > 20 * resamples:
            raise RuntimeError("too many resamples with equal values")
        r = rng.choices(xs, k=n)
        rm = math.fsum(r) / n
        if method == "percentile":
            stats.append(rm)
            continue
        if min(r) == max(r):
            # No spread, so no standard error. Compared by value: the computed
            # deviation of equal values can be a rounding error above zero.
            continue
        rs = math.sqrt(math.fsum((x - rm) ** 2 for x in r) / (n - 1))
        stats.append((rm - m) / (rs / root_n))
    stats.sort()
    q_lo, q_hi = quantile(stats, alpha / 2), quantile(stats, 1 - alpha / 2)
    if method == "percentile":
        return Interval(m, q_lo, q_hi, n, level, method)
    se = s / root_n
    return Interval(m, m - q_hi * se, m - q_lo * se, n, level, method)


@dataclass(frozen=True)
class Paired:
    """A contrast of two cells over the seeds that both have."""

    interval: Interval  # of the per-seed statistic
    seeds: list[int]  # the seeds used
    only_a: list[int]  # seeds that only the first cell has
    only_b: list[int]
    kind: str  # "diff" or "pct"


def paired(a: dict[int, float], b: dict[int, float], *, seed: int | str, kind: str = "pct",
           level: float = 0.95, resamples: int = DEFAULT_RESAMPLES, method: str = "t") -> Paired | None:
    """Compare cell ``a`` with baseline ``b``, seed by seed.

    ``kind="diff"``: the per-seed value is a - b. ``kind="pct"``: it is
    100 x (a - b) / b, the change of a against b in percent. The interval is
    for the mean of the per-seed values, so the run-to-run noise that both
    cells share for one seed (the same fleet) cancels. Seeds that one cell
    lacks are left out and listed. No common seed gives None.
    """
    if kind not in ("diff", "pct"):
        raise ValueError(f"unknown kind {kind!r}")
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    if kind == "pct" and any(b[s] == 0 for s in seeds):
        raise ZeroDivisionError("a baseline value is 0, so a percent change does not exist")
    vals = [a[s] - b[s] if kind == "diff" else 100.0 * (a[s] - b[s]) / b[s] for s in seeds]
    iv = bootstrap_ci(vals, seed=seed, level=level, resamples=resamples, method=method)
    return Paired(iv, seeds, sorted(set(a) - set(b)), sorted(set(b) - set(a)), kind)


# ------------------------------------------------------------------ scales
#
# Every metric has a scale. ``log``: positive values on a ratio scale (times,
# rates, sizes). The cell value is the geometric mean, and its interval is the
# Student t interval on the log values, turned back. ``linear``: counts and
# anything that can be 0 or negative. The cell value is the arithmetic mean
# with the bootstrap-t interval above.
SCALES = ("log", "linear")

# 97.5% Student t quantiles by degrees of freedom, six decimals: a cell prints
# four or five digits, so three decimals moved the last digit of Lo and Hi.
# At a key the value is the quantile rounded to six decimals. Between two keys
# (31 to 39, 41 to 59, 61 to 119, above 120) the lookup takes the smaller key,
# whose quantile is larger, so the interval is a little too wide there.
_T975_EXACT = {1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582, 6: 2.446912, 7: 2.364624,
               8: 2.306004, 9: 2.262157, 10: 2.228139, 11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787,
               15: 2.131450, 16: 2.119905, 17: 2.109816, 18: 2.100922, 19: 2.093024, 20: 2.085963, 21: 2.079614,
               22: 2.073873, 23: 2.068658, 24: 2.063899, 25: 2.059539, 26: 2.055529, 27: 2.051831, 28: 2.048407,
               29: 2.045230, 30: 2.042272, 40: 2.021075, 60: 2.000298, 120: 1.979930}


def t975(df: int) -> float:
    """The 97.5% Student t quantile for ``df`` degrees of freedom, to six decimals at the table's keys."""
    if df < 1:
        raise ValueError("a t quantile needs at least 1 degree of freedom")
    return _T975_EXACT[max(k for k in _T975_EXACT if k <= df)]


def t_interval(xs: list[float]) -> Interval:
    """The 95% Student t interval of the mean. No interval for one value or for equal values."""
    if not xs:
        raise ValueError("an interval needs at least one value")
    n, m = len(xs), mean(xs)
    if n == 1:
        return Interval(m, None, None, 1, 0.95, "none")
    if max(xs) - min(xs) <= 1e-12 * max(1.0, abs(m)):  # equal, up to the rounding of a log or a ratio
        return Interval(m, None, None, n, 0.95, "degenerate")
    half = t975(n - 1) * sd(xs) / math.sqrt(n)
    return Interval(m, m - half, m + half, n, 0.95, "student-t")


def logs(xs: list[float]) -> list[float]:
    """Natural logs. A value of 0 or less has no log, so it is an error on a log-scale metric."""
    bad = [x for x in xs if x <= 0]
    if bad:
        raise ValueError(f"a log-scale metric needs values above 0, got {bad[0]:g}")
    return [math.log(x) for x in xs]


def cell_interval(xs: list[float], scale: str, *, seed: int | str,
                  resamples: int = DEFAULT_RESAMPLES) -> Interval:
    """The value of one cell and its 95% interval.

    ``log``: the geometric mean, with the Student t interval on the log
    values turned back (method ``log-t``). ``linear``: the arithmetic mean
    with the bootstrap-t interval. Equal values and one value give no
    interval on either scale.
    """
    if scale == "log":
        iv = t_interval(logs(xs))
        lo = None if iv.lo is None else math.exp(iv.lo)
        hi = None if iv.hi is None else math.exp(iv.hi)
        return Interval(math.exp(iv.mean), lo, hi, iv.n, 0.95, "log-t" if lo is not None else iv.method)
    if scale != "linear":
        raise ValueError(f"unknown scale {scale!r}")
    iv = bootstrap_ci(xs, seed=seed, resamples=resamples)
    if iv.method == "degenerate":
        return Interval(iv.mean, None, None, iv.n, iv.level, iv.method)
    return iv


@dataclass(frozen=True)
class PairedLog:
    """A contrast of two cells on the log scale, over the pairs that both have."""

    interval: Interval  # of the per-pair log ratio ln(a / b); lo and hi are None for one pair or equal ratios
    pairs: list  # the pair keys used
    only_a: list
    only_b: list

    def ratio(self) -> tuple[float, float | None, float | None]:
        """Geometric mean of a over geometric mean of b, with its interval."""
        iv = self.interval
        return (math.exp(iv.mean), None if iv.lo is None else math.exp(iv.lo),
                None if iv.hi is None else math.exp(iv.hi))

    def gain(self, lower_is_better: bool) -> tuple[float, float | None, float | None]:
        """Percent change of a against b, positive when a is better. The base is b."""
        r, lo, hi = self.ratio()
        if lower_is_better:  # a reduction: 100 x (1 - r); a larger ratio is a smaller gain
            return 100.0 * (1.0 - r), None if hi is None else 100.0 * (1.0 - hi), None if lo is None else 100.0 * (1.0 - lo)
        return 100.0 * (r - 1.0), None if lo is None else 100.0 * (lo - 1.0), None if hi is None else 100.0 * (hi - 1.0)

    def factor(self, lower_is_better: bool) -> tuple[float, float | None, float | None]:
        """The factor by which a is better than b: b over a for a lower-is-better metric."""
        r, lo, hi = self.ratio()
        if lower_is_better:
            return 1.0 / r, None if hi is None else 1.0 / hi, None if lo is None else 1.0 / lo
        return r, lo, hi


def paired_log(a: dict, b: dict) -> PairedLog | None:
    """Compare cell ``a`` with baseline ``b`` on the log scale, pair by pair.

    The statistic is the mean of ln(a / b) over the common pairs, with the
    Student t interval. Its exponent is the ratio of the two geometric means
    over those pairs. No common pair gives None.
    """
    pairs = sorted(set(a) & set(b))
    if not pairs:
        return None
    la, lb = logs([a[k] for k in pairs]), logs([b[k] for k in pairs])
    iv = t_interval([x - y for x, y in zip(la, lb)])
    return PairedLog(iv, pairs, sorted(set(a) - set(b)), sorted(set(b) - set(a)))


# A run that stands far from the rest. Five runs cannot see a mode that one run
# in five has, and no interval repairs that. So a cell whose largest (or
# smallest) value is far from the others gets a flag. The rule: sort the
# values (their logs on the log scale). The cell is flagged when the gap
# between the end value and its neighbour is more than FAR_RUN_K times the
# range of all the other values. The ratio does not change with the unit or
# the spread. It needs FAR_RUN_MIN_N values.
FAR_RUN_K = 3.0
FAR_RUN_MIN_N = 4


def far_run(xs: list[float], scale: str) -> str:
    """``largest``, ``smallest`` or ``""``: which end value stands far from the rest."""
    if len(xs) < FAR_RUN_MIN_N:
        return ""
    v = sorted(logs(xs) if scale == "log" else xs)
    if v[-1] - v[-2] > FAR_RUN_K * (v[-2] - v[0]):
        return "largest"
    if v[1] - v[0] > FAR_RUN_K * (v[-1] - v[1]):
        return "smallest"
    return ""


# The plan's stop rule (experiment plan, part 4): run 5 seeds, then, for each key
# contrast whose 95% half-width is above half the effect, add 5 seeds on that
# contrast only. A contrast that is still open at 10 seeds is reported as
# "no difference shown".
RUN_FIRST_BATCH = "run the first 5 seeds"
RESOLVED = "resolved"
EXTEND = "add 5 seeds"
NO_DIFFERENCE = "no difference shown"
# Not a decision of the rule: the contrast has no interval, because a cell of it holds
# different replicates in its blocks. More seeds do not change that.
UNBALANCED = "no interval: the blocks hold different replicates"


def stop_rule(effect: float, half_width: float | None, n: int) -> str:
    """Decide what the plan's stop rule says for one contrast with ``n`` paired seeds."""
    if n < MIN_SEEDS or half_width is None:
        return RUN_FIRST_BATCH
    if half_width <= abs(effect) / 2.0:
        return RESOLVED
    if n < MAX_SEEDS:
        return EXTEND
    return NO_DIFFERENCE


# 97.5% Student t quantiles by degrees of freedom. The table is the numbers
# audit's, so seeds_needed gives the audit's planning table. Above 60 degrees
# of freedom it uses 1.96, which is about 1% low at 61 to 120.
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
         11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
         20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000}


def _t975(df: int) -> float:
    for k in sorted(_T975):
        if df <= k:
            return _T975[k]
    return 1.96


def seeds_needed(effect_pct: float, cv: float, *, limit: int = 200) -> int:
    """Seeds per arm so that the 95% half-width of an unpaired difference is at most half the effect.

    Two arms with equal n and the same coefficient of variation ``cv`` (in
    percent of the mean). Returns ``limit`` when no n below it is enough.
    This is the planning rule of the numbers audit.
    """
    for n in range(3, limit):
        if _t975(2 * n - 2) * cv * math.sqrt(2.0 / n) <= abs(effect_pct) / 2.0:
            return n
    return limit


def slope(points: list[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares line through (x, y) points: (slope, intercept). Needs two different x."""
    n = len(points)
    if n < 2:
        raise ValueError("a slope needs at least two points")
    mx = math.fsum(x for x, _ in points) / n
    my = math.fsum(y for _, y in points) / n
    sxx = math.fsum((x - mx) ** 2 for x, _ in points)
    if sxx == 0:
        raise ValueError("a slope needs two different x values")
    b = math.fsum((x - mx) * (y - my) for x, y in points) / sxx
    return b, my - b * mx
