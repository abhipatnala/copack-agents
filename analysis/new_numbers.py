"""NEW numbers: cell values, intervals and paired contrasts from the rows under results/runs/.

What a number is (the config names each metric's scale):

- A ``log`` metric (positive values on a ratio scale: times, rates, sizes).
  The cell value is the **geometric mean** over runs. ``Lo`` and ``Hi`` are
  the 95% Student t interval on the log values, turned back.
- A ``linear`` metric (counts, and anything that can be 0 or negative). The
  cell value is the **arithmetic mean**. ``Lo`` and ``Hi`` are the 95%
  bootstrap-t interval (Student t for 2 or 3 values).
- A statistic has one value per replicate (a seed with its trace seed). The
  runs of a replicate in several blocks are averaged first, on the metric's
  scale, so an interval has the number of replicates minus one as its degrees
  of freedom.
- Every cell of an experiment uses the same replicates: the plan that the
  config names, without the replicates that have an absent or an excluded
  run (``_apply_plan``).
- No ``Lo`` and ``Hi`` for one value, for equal values, or for a cell whose
  blocks hold different replicates.
- A metric with ``spread: range`` in the config has no interval. Its cell
  value stands with ``Min`` and ``Max``, the smallest and the largest
  replicate value. This is the form of a density (a count in batches, whose
  values tie, so that a bootstrap interval can lie on one side of its own
  mean) and of the repeats of one probe.
- A time of 0 in a run that had no event of its kind is no value
  (``failures.mark_no_event``). A metric of ``sample_slopes`` is worked out
  from the samples file of each run (``_sample_slopes``).
- Each experiment is built on its own. With ``keep_going`` a stop of one
  experiment leaves the others, and ``NewResult.stopped`` names it.
- ``Gain`` and ``Ratio`` exist for log metrics only. ``Gain`` is the percent
  change between the two cells' geometric means, from one log ratio per
  replicate, with the Student t interval on the log scale. The base is the
  baseline cell. It is positive when the treatment is better, and the config
  names each metric's direction. ``Ratio`` is the factor by which the
  treatment is better. For a linear metric the contrast is ``Diff``: the mean
  of treatment minus baseline over the pairs.
- ``Gain`` equals the gain worked out from the two printed cell values within
  one unit of its last digit (it comes from unrounded values). The build
  checks it for every ``Gain`` and ``Ratio``.
- No number here is a median or a typical value.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from . import failures, naming, stats
from .config import load_config  # noqa: F401  (load_config is part of this module's interface)
from .config import (BLOCKS_PER_CELL, MIN_SLOPE_R2, Config, ConfigError, planned, replicate_label, slope_field,
                     tail_replicates)
from .loaders import (CYCLES_FILE, FACTORS, Cell, DuplicateRowError, NewRows, density_own_rows, number, per_vm_fit,
                      read_cycle_rows, read_density_samples, run_label, run_labels, seed_of)
from .macros import Macro, MacroError
from .schema import RowError

STOCK_BASELINE = {"evict": "lru", "sched": "fcfs"}  # the control whose tokens a contrast name leaves out
MIN_SIGNIFICANT = 4  # digits of a log-scale cell value, so that a reader can work the gain out from two cells
MAX_DECIMALS = 12  # a log-scale cell value that needs more decimals than this is too small to print
GAIN_DECIMALS = 1
RATIO_DECIMALS = 2
STOP_RULE_COLUMNS = ["experiment", "plan_name", "contrast", "metric", "scale", "statistic", "pairs", "value", "lo", "hi",
                     "rule_effect", "rule_half_width", "cv_treatment_pct", "cv_baseline_pct",
                     "interval_excludes_zero", "far_run", "decision"]


BUILD_COLUMNS = ("commit", "patch_sha", "server_version", "fc_version", "kernel")
# A row with no fleet file has an empty workload_sha (contract 2.1). Two such rows are a pair
# when they have the same block and seed and equal, non-empty values here: the generated
# workload (its name, size and seed), the guest program, and the golden snapshot that each
# VM starts from (the density harness's hash of its state file and its memory file).
NO_FILE_PAIR_COLUMNS = ("workload_id", "workload", "golden_sha")


class ScaleError(ValueError):
    """A value does not fit its metric's scale (0 or less on a log scale)."""


class ComparableError(ValueError):
    """The two cells of a contrast are not comparable, or a pair is not a pair."""


class ReplicateError(ValueError):
    """The rows of an experiment are not the runs that its plan in the config names."""


def replicate_values(values: dict, scale: str) -> dict[tuple[int, str], float]:
    """One value per replicate, from run key -> value.

    A replicate is a seed with its trace seed. When it ran in more than one
    block, its runs are averaged on the metric's scale: the geometric mean
    for a log metric, the arithmetic mean for a linear one.
    """
    by: dict[tuple[int, str], list[float]] = {}
    for key in sorted(values):
        by.setdefault(seed_of(key), []).append(values[key])
    return {rep: xs[0] if len(xs) == 1 else math.exp(stats.mean(stats.logs(xs))) if scale == "log" else stats.mean(xs)
            for rep, xs in by.items()}


@dataclass
class CellStat:
    """One cell and metric: what the macros print and what a figure draws."""

    experiment: str
    label: str
    metric: str
    scale: str
    values: list[float]  # the per-run values the statistic uses
    value: float
    lo: float | None
    hi: float | None
    decimals: int
    far: str  # "", "largest" or "smallest"
    token: str = ""  # the metric token of the macro, with the unit of a time (the values are in that unit)
    short: str = ""  # the values of the config's factors (128 / 4096): a figure's label when the tokens do not fit
    key: tuple = ()  # the cell's key, so that the same cell under another entry can be found (repeat_of)


@dataclass
class ContrastStat:
    experiment: str
    name: str  # the macro name
    label: str
    metric: str
    statistic: str  # Gain, Ratio or Diff
    value: float
    lo: float | None
    hi: float | None
    pair_values: list[float]  # the same statistic for each pair alone
    decision: str
    decimals: int


@dataclass
class NewResult:
    macros: list[Macro]
    stop_rule: list[dict[str, str]]  # one row per contrast and metric
    notes: list[str]
    cells: list[CellStat] = field(default_factory=list)
    contrasts: list[ContrastStat] = field(default_factory=list)
    numbers: list[dict[str, str]] = field(default_factory=list)  # one row per NEW macro (NUMBERS_COLUMNS)
    stopped: dict[str, str] = field(default_factory=dict)  # experiment -> why no number of it is built
    missing_cells: list[str] = field(default_factory=list)  # planned cells that have no row


# The numbers file: every NEW macro with its value as the build holds it, before rounding.
# value is in the unit of the macro (a time in the unit of its name). replicates is the
# number of replicates under a cell value or a contrast, and the count itself for a count.
# A value that is not a count is written with 17 significant digits (1.2500000000000000e+02),
# which gives the stored number back exactly. Its digits stand in runs of 1, 16 and 2, so
# no value can look like a 12-digit account id to the leak rule.
NUMBERS_COLUMNS = ["macro", "experiment", "cell", "metric", "statistic", "value", "printed", "replicates", "source"]


def _put(out: NewResult, macro: Macro, *, cell: str, metric: str, statistic: str, value: float, n: int) -> None:
    """Add a NEW macro, and its unrounded value with its source rows and replicate count."""
    out.macros.append(macro)
    out.numbers.append({"macro": macro.name, "experiment": macro.exp, "cell": cell, "metric": metric,
                        "statistic": statistic, "printed": macro.value,
                        "value": str(value) if isinstance(value, int) else format(value, ".16e"),
                        "replicates": str(n), "source": macro.src})


def varying_factors(cells: list[Cell]) -> list[str]:
    """Factors with more than one value in the experiment: eviction, scheduler, then the rest."""
    values: dict[str, set[str]] = {}
    names: list[str] = []
    for c in cells:
        for k, _ in c.key:
            if k not in names:
                names.append(k)
    for c in cells:
        d = dict(c.key)
        for k in names:
            values.setdefault(k, set()).add(d.get(k, ""))
    order = ["evict", "sched"] + [f for f in FACTORS if f not in ("evict", "sched")] + ["workload"]
    order += sorted(k for k in names if k.startswith("x_"))
    return [k for k in order if len(values.get(k, ())) > 1]


def cell_tokens(cell: Cell, factors: list[str]) -> list[str]:
    d = dict(cell.key)
    return [naming.factor_token(f, d[f]) for f in factors if f in d]


def _merge_src(parts: list[str]) -> str:
    by_file: dict[str, list[str]] = {}
    for part in parts:
        for piece in part.split("+"):
            f, _, ids = piece.partition(":")
            got = by_file.setdefault(f, [])
            got += [i for i in ids.split(",") if i and i not in got]
    return "+".join(f + (":" + ",".join(ids) if ids else "") for f, ids in sorted(by_file.items()))


def _rows_src(rows: list[dict[str, object]]) -> str:
    """``<file>:<run ids>`` for rows, files joined with ``+``."""
    by_file: dict[str, list[str]] = {}
    for row in rows:
        by_file.setdefault(str(row["_file"]), []).append(str(row["run_id"]))
    return "+".join(f"{f}:{','.join(ids)}" for f, ids in sorted(by_file.items()))


def _decimals(mspec: dict, metric: str, scale: str, values: list[float]) -> int:
    """Decimals of a metric's cell values: the config's, or enough for MIN_SIGNIFICANT digits on a log scale."""
    if "decimals" in mspec:
        return int(mspec["decimals"])
    base = naming.default_decimals(metric)
    if mspec.get("unit") == "Sec" and naming.time_unit(metric) == "Ms":
        base = 2  # milliseconds printed in seconds
    if scale != "log":
        return base
    need = [MIN_SIGNIFICANT - 1 - math.floor(math.log10(abs(v))) for v in values if v]
    if max(need, default=0) > MAX_DECIMALS:
        small = min(abs(v) for v in values if v)
        raise ScaleError(f"{metric}: the cell value {small:g} is too small to print: {MIN_SIGNIFICANT} digits of it "
                         f"need {max(need)} decimals, and the limit is {MAX_DECIMALS}. Write the column in a "
                         "smaller unit")
    return max([base] + need)


@dataclass
class _Experiment:
    """The working state of one experiment while its macros are made."""

    exp: str
    spec: dict
    area_of: dict[tuple, str] = field(default_factory=dict)  # cell key -> area
    tokens: dict[tuple, list[str]] = field(default_factory=dict)  # cell key -> name tokens
    printed: dict[tuple, tuple[str, int]] = field(default_factory=dict)  # (cell key, metric) -> (text, decimals)
    far: dict[tuple, str] = field(default_factory=dict)  # (cell key, metric) -> flag
    decimals: dict[str, int] = field(default_factory=dict)  # metric -> decimals of its cell values
    origin: dict[str, str] = field(default_factory=dict)  # macro name -> the column it comes from
    unbalanced: dict[tuple, str] = field(default_factory=dict)  # cell key -> the config's reason
    left_out: int = 0  # replicates that are out of every cell

    def claim(self, name: str, metric: str) -> str:
        """Record that ``name`` belongs to ``metric``. Two columns that give one name stop the build."""
        other = self.origin.setdefault(name, metric)
        if other != metric:
            raise MacroError(f"{self.exp}: the columns {other} and {metric} give the same macro name {name}. "
                             "Rename one column, or leave one out of the config's metrics")
        return name


def cell_text(want: dict) -> str:
    """A planned cell as text: ``swap_gb=32, fd_limit=4096``."""
    names = [(k[2:] if k.startswith("x_") else k, v) for k, v in want.items()]
    return ", ".join(f"no {k}" if v is None else f"{k}={v}" for k, v in names)  # None: the cell has no such key


def build_new(new: NewRows, config: Config, results_dir: Path | str, *, seed: int = 1,
              resamples: int = stats.DEFAULT_RESAMPLES, keep_going: bool = False,
              fleet_demand: dict[tuple[str, str], dict[str, float | None]] | None = None,
              stop_on_missing_cells: bool = False) -> NewResult:
    """Make the NEW macros and the stop-rule table. The same rows and seed give the same output.

    Each experiment is built on its own, and its numbers are added only when
    it is whole. ``keep_going``: an experiment that stops does not stop the
    others. None of its numbers is built, and ``stopped`` says why. Without
    it the first stop is raised.
    """
    out = NewResult([], [], list(new.notes), stopped=dict(new.stopped))
    routed = _route_cells(new, config)
    for exp in sorted(routed):
        part = NewResult([], [], [])
        try:
            _build_experiment(part, routed[exp], config, exp, results_dir, seed, resamples, fleet_demand,
                              stop_on_missing_cells)
        except ValueError as e:  # every stop of this package is a ValueError
            if not keep_going:
                raise
            out.stopped[exp] = f"{type(e).__name__}: {e}"
            out.notes += part.notes  # what the build said before the stop
            out.missing_cells += part.missing_cells
            continue
        for name in ("macros", "stop_rule", "notes", "cells", "contrasts", "numbers", "missing_cells"):
            getattr(out, name).extend(getattr(part, name))
    _repeats(out, config)
    # An experiment that the config lists as not run, and that has no row: every name of every
    # planned cell is defined with the value NOTRUN, and the experiment's count of seeds is 0.
    for exp, spec in sorted(config.experiments.items()):
        if "not_run_experiment" in spec and exp not in routed and exp not in new.stopped:
            reason = spec["not_run_experiment"]
            part = NewResult([], [], [])
            _not_run_macros(part, exp, spec, [{"cell": want, "reason": reason} for want in spec["cells"]],
                            [c for c in config.contrasts if c["experiment"] == exp])
            whole = naming.macro_name(spec["area"], [spec["token"]] if spec.get("token") else [], "", "Seeds")
            if whole not in {m.name for m in part.macros}:
                src = f"results/runs/{exp}"
                part.macros.append(Macro(whole, "0", src, exp, tuple(spec.get("claims", ())), "NEW"))
                part.numbers.append({"macro": whole, "experiment": exp, "cell": spec.get("token", ""), "metric": "",
                                     "statistic": "Seeds", "printed": "0", "value": "0", "replicates": "0", "source": src})
            part.notes.append(f"{exp}: THE EXPERIMENT DID NOT RUN. The config lists it as not run: {reason}. Every name "
                              f"of its {len(spec['cells'])} planned cell(s) has the value {NOT_RUN}")
            for name in ("macros", "notes", "numbers"):
                getattr(out, name).extend(getattr(part, name))
    # An experiment with planned cells and no row at all: every planned cell is missing.
    for exp, spec in sorted(config.experiments.items()):
        if "not_run_experiment" in spec and exp not in routed and exp not in new.stopped:
            continue
        if "cells" in spec and exp not in routed:
            why = "its rows were not read" if exp in new.stopped else "the experiment has no row"
            out.missing_cells += [f"{exp}: {cell_text(want)} ({why})" for want in spec["cells"]]
    out.notes = sorted(set(out.notes))
    return out


def _repeats(out: NewResult, config: Config) -> None:
    """Lines of the report for a cell that two entries built from rows of two kinds (``repeat_of``).

    Two kits can run the same cell under one id, and each kit's rows are
    built by an entry of their own. The two values are a repeat of the cell
    on another build of the harness, at another time. They are printed side
    by side for each metric that both entries have. They are never pooled,
    and no contrast is made of them: no number of the build reads this.
    """
    for exp, spec in sorted(config.experiments.items()):
        other = spec.get("repeat_of")
        if other is None:
            continue
        theirs = {(c.key, c.metric): c for c in out.cells if c.experiment == other}
        for mine in (c for c in out.cells if c.experiment == exp):
            first = theirs.get((mine.key, mine.metric))
            if first is None:
                continue
            out.notes.append(
                f"{exp} {mine.label}: THE SAME CELL RAN UNDER {other} ({first.label}). {mine.metric}: "
                f"{first.value:.{first.decimals}f} there ({len(first.values)} run(s)) and "
                f"{mine.value:.{mine.decimals}f} here ({len(mine.values)} run(s)), side by side as a repeat. "
                "The two are not pooled, and no contrast is made of them")


NOT_RUN = "NOTRUN"  # the value of every name of a planned cell that the config lists as not run


class PlannedCellError(ValueError):
    """A planned cell has no row and the config does not list it as not run, or a listed one has rows."""


def _same_cell(a: dict, b: dict) -> bool:
    """Two planned cells of the config, as text: the same factors with the same values."""
    return {k: None if v is None else str(v) for k, v in a.items()} == {k: None if v is None else str(v) for k, v in b.items()}


def _not_run_macros(out: NewResult, exp: str, spec: dict, items: list[dict], contrasts: list[dict]) -> None:
    """Define every name of a planned cell that did not run, with the value ``NOTRUN``.

    A cell that the config lists under ``not_run`` has no row, by design: its
    line did not fit before a machine's hard end, or a failed test step
    stopped its experiment on the host. Its names must not vanish from the
    numbers file: the paper prints "did not run" for a name with this value.
    The names are those that the cell would have with rows: each metric of
    the entry that is for the cell, with ``Lo`` and ``Hi`` (or ``Min`` and
    ``Max``), and the names of each contrast that the cell is a part of. The
    cell's counts stay numbers: ``Seeds`` is 0, for the cell and for each
    metric, and ``Failed`` is 0. The source of such a name is the
    experiment's folder, because no row stands behind it.
    """
    area, token, factors = spec["area"], spec.get("token", ""), spec["factors"]
    src, claims = f"results/runs/{exp}", tuple(spec.get("claims", ()))
    done = {m.name for m in out.macros}

    def define(name: str, cell: str, metric: str, statistic: str, value: str = NOT_RUN) -> None:
        if name in done:
            return
        done.add(name)
        out.macros.append(Macro(name, value, src, exp, claims, "NEW"))
        out.numbers.append({"macro": name, "experiment": exp, "cell": cell, "metric": metric, "statistic": statistic,
                            "printed": value, "value": value, "replicates": "0", "source": src})

    def tokens(want: dict) -> list[str]:
        return ([token] if token else []) + [naming.factor_token(f, str(want[f])) for f in factors
                                             if want.get(f) is not None]

    def is_for(want: dict, only: list[dict]) -> bool:
        return any(all((want.get(k) is None) if v is None else str(want.get(k)) == str(v) for k, v in o.items())
                   for o in only)

    absent = [item["cell"] for item in items]
    for item in items:
        want = item["cell"]
        toks = tokens(want)
        label = "".join(toks)
        for metric, mspec in spec["metrics"].items():
            if "only" in mspec and not is_for(want, mspec["only"]):
                continue
            name = naming.macro_name(area, toks, naming.value_token(metric, mspec.get("unit")))
            for suffix in ("", "Min", "Max") if mspec.get("spread") == "range" else ("", "Lo", "Hi"):
                define(name + suffix, label, metric, suffix or "not run")
            define(naming.macro_name(area, toks, naming.metric_token(metric), "Seeds"), label, metric, "Seeds", "0")
        define(naming.macro_name(area, toks, "", "Seeds"), label, "", "Seeds", "0")
        define(naming.macro_name(area, toks, "", "Failed"), label, "", "Failed", "0")
        if "one_host" in spec:  # a cell that did not run has no level that a server could confirm
            define(naming.macro_name(area, toks, ONE_HOST_FLAG), label, ONE_HOST_FLAG, "flag", "0")
        out.notes.append(f"{exp} {label or 'the cell'}: NOT RUN ({cell_text(want)}). The config lists the planned cell "
                         f"as not run: {item['reason']}. Every name of the cell has the value {NOT_RUN}, and its "
                         "count of seeds is 0")
    # A contrast with a cell that did not run has no value either.
    for contrast in contrasts:
        treatment, baseline = contrast["treatment"], contrast["baseline"]
        vs = [] if baseline == STOCK_BASELINE else [
            "Vs" + "".join(naming.factor_token(k, str(v)) for k, v in baseline.items())]
        for planned in spec.get("cells", []):
            if not is_for(planned, [treatment]):
                continue
            other = {**planned, **baseline}
            if not any(_same_cell(planned, a) or _same_cell(other, a) for a in absent):
                continue
            toks = tokens(planned) + vs
            for metric, kind in contrast["metrics"].items():
                mspec = spec["metrics"][metric]
                statistic = {"gain": "Gain", "ratio": "Ratio", "diff": "Diff"}[kind]
                part = naming.value_token(metric, mspec.get("unit")) if kind == "diff" else naming.metric_token(metric)
                name = naming.macro_name(area, toks, part, statistic)
                for suffix in ("", "Lo", "Hi"):
                    define(name + suffix, "".join(toks), metric, statistic + suffix)
    # The miss-gap names of a cell that did not run, and of every cell when the baseline did not.
    if "kv_reference" in spec:
        gap = spec["kv_reference"]
        _miss_gap_not_run(out, exp, spec, [w for w in gap["cells"] if any(_same_cell(w, a) for a in absent)])
        if any(_same_cell(gap["baseline"], a) for a in absent):
            _miss_gap_not_run(out, exp, spec, gap["cells"], closed_only=True)


def _planned_cells(out: NewResult, exp: str, spec: dict, cells: list[Cell], stop: bool = False) -> None:
    """Hold the cells that have rows against the config's list of planned cells (``cells``).

    A planned cell with no row is listed in the report. With ``stop`` (the
    command line sets it) it also stops the experiment, unless the config
    lists it as not run (``not_run``): a cell must not vanish without a
    word. A listed cell that has rows stops the experiment in every case.
    """
    if "cells" not in spec:
        return
    listed = [item["cell"] for item in spec.get("not_run", [])]
    ran = [want for want in listed if any(_matches(c, want) for c in cells)]
    if ran:
        raise PlannedCellError(f"{exp}: the config lists {len(ran)} cell(s) as not run, and they have rows: "
                               + "; ".join(cell_text(want) for want in ran))
    unlisted = [want for want in spec["cells"]
                if not any(_matches(c, want) for c in cells) and not any(_same_cell(want, a) for a in listed)]
    out.missing_cells += [f"{exp}: {cell_text(want)}" for want in unlisted]
    if unlisted and stop:
        raise PlannedCellError(
            f"{exp}: {len(unlisted)} planned cell(s) have no row, and the config does not list them as not run: "
            + "; ".join(cell_text(want) for want in unlisted[:8]) + (" and more" if len(unlisted) > 8 else "")
            + ". List a cell that did not run under not_run with a reason: its names then get the value " + NOT_RUN)
    for c in cells:
        if not any(_matches(c, want) for want in spec["cells"]):
            out.notes.append(f"{exp} {''.join(cell_tokens(c, spec['factors'])) or 'a cell'}: the cell has rows, "
                             "and the config's list of planned cells does not name it")


def resolve_twins(exp: str, spec: dict, cells: list[Cell]) -> list[str]:
    """Two rows with one key: the rows that the config excludes make room for the one that counts.

    A failed run stays in the results as a failed row, and its replacement
    comes from a later launch with the same block and seed. The config
    lists the run that does not count under ``runs`` with ``exclude`` and
    a reason. That row leaves, and the other row stands in the cell. The
    replicate stays, because the replacement holds its place. The excluded
    row stays in ``Cell.twins`` and is counted in ``Failed``. Two rows of
    one key that the config does not tell apart stop the build.
    """
    listed = spec.get("runs", {})
    notes: list[str] = []
    for cell in cells:
        for key in sorted(cell.twins):
            rows = [cell.runs[key]] + cell.twins[key]
            gone = [r for r in rows if listed.get(str(r["run_id"]), {}).get("action") == "exclude"]
            left = [r for r in rows if not any(r is g for g in gone)]
            if len(left) > 1:
                raise DuplicateRowError(
                    f"{exp}: two rows have the same experiment, cell, block, seed and trace seed "
                    f"({run_label(key)}): " + " and ".join(f"{r['run_id']} ({r['_file']})" for r in left)
                    + ". When one of them is a failed run that a later launch replaced, list its run id in the "
                      "config's runs with exclude and a reason")
            if not left:  # every row of the key is excluded: one stays for the failure rule to exclude
                left, gone = gone[:1], gone[1:]
            cell.runs[key] = left[0]
            cell.twins[key] = gone
            for r in gone:
                notes.append(f"{exp}: run {r['run_id']} ({r['_file']}) has the key of run {left[0]['run_id']} "
                             f"({run_label(key)}) and is excluded by the config, so run {left[0]['run_id']} "
                             f"stands in its place (end_cause={r.get('end_cause', '')}). Reason in the config: "
                             f"{listed[str(r['run_id'])]['reason']}")
    return notes


ROW_DENSITY_COLUMN = "density"  # the density as the harness works it out, in the last row of a cell


def _row_density(out: NewResult, exp: str, spec: dict, cells: list[Cell], results_dir: Path | str) -> None:
    """Give each run its density (the config's ``density_metric``) from the ``density`` column of its row.

    The contract row of a run is the last line of its cell in the harness's
    CSV, and only that line's density counts: an earlier line keeps the
    count of its own moment. The row's count of good VMs (``n_ok``) is never
    the density. With a kill it also counts the wave in which the kill came.

    - ``end_cause`` is ``oom_kill``, or ``oom_kills`` is 0: the row's
      density is right, and it is taken.
    - ``target_reached`` with ``oom_kills`` above 0: a kill was counted
      between the harness's two reads at the end, and the row's density is
      one wave too high. The build takes its own count from the milestone
      lines of the harness's CSV: the last line with no kill, below the size
      at which a line first shows the kill. A note names the run. Where the
      lines cannot show it, the experiment stops and names the run.
    - Any other end with ``oom_kills`` above 0 is a failed run
      (``failures.run_failure``), and the run has no density.

    A row without the ``density`` or the ``oom_kills`` column stops the
    experiment.
    """
    metric = spec.get("density_metric")
    if metric is None:
        return
    folders: dict[Path, dict[str, list[dict[str, str]]]] = {}
    taken = lower = corner = 0
    for cell in cells:
        for row in cell.runs.values():
            where = f"{exp}: run {row['run_id']} ({row['_file']})"
            own, count, kills = (number(row.get(c)) for c in (ROW_DENSITY_COLUMN, metric, "oom_kills"))
            cause = row.get("end_cause")
            if own is None or kills is None:
                raise RowError(f"{where}: the density needs the row's {ROW_DENSITY_COLUMN} and oom_kills columns. "
                               f"{metric} is not the density: with a kill it also counts the wave in which the "
                               "kill came")
            if count is not None and own > count:
                raise RowError(f"{where}: the row's {ROW_DENSITY_COLUMN} of {own:g} is above its {metric} of "
                               f"{count:g}")
            row[metric] = None
            if cause == "oom_kill" or kills == 0:
                row[metric] = int(own)
                taken += 1
                if count is not None and own < count:
                    lower += 1
                    out.notes.append(f"{where}: the density is {own:g}, below the row's {metric} of {count:g} "
                                     f"(end_cause={cause})")
            elif cause == "target_reached":
                folder = Path(results_dir) / Path(str(row["_file"])).relative_to("results").parent
                if folder not in folders:
                    folders[folder] = density_own_rows(folder)
                before = _density_before_kill(where, folders[folder].get(str(row["run_id"]), []))
                row[metric] = before
                corner += 1
                out.notes.append(f"{where}: KILL AT THE END: the run ended target_reached with oom_kills={kills:g}, "
                                 f"so the row's {ROW_DENSITY_COLUMN} of {own:g} is one wave too high. The density "
                                 f"is the last milestone with no kill: {before}")
    if taken or corner:
        out.notes.append(f"{exp}: the density of {taken} run(s) is the row's {ROW_DENSITY_COLUMN} column ({lower} "
                         f"below {metric}); {corner} run(s) with a kill at the end take the last milestone with "
                         "no kill")


def _density_before_kill(where: str, lines: list[dict[str, str]]) -> int:
    """The count of the last milestone line with no kill, below the size at which a line first shows a kill."""
    seen = [tuple(number(line.get(c)) for c in ("oom_kills", "n_ok", ROW_DENSITY_COLUMN)) for line in lines]
    cannot = (f"{where}: the run ended target_reached with oom_kills above 0, and the milestone lines of the "
              "harness's own CSV cannot show the wave of the kill: ")
    if not seen or any(x is None for line in seen for x in line):
        raise RowError(cannot + ("no line of the run is in a harness CSV beside the row" if not seen else
                                 f"a line has no number in oom_kills, n_ok or {ROW_DENSITY_COLUMN}"))
    first = next((i for i, line in enumerate(seen) if line[0] > 0), None)  # type: ignore[operator]
    if first is None:
        raise RowError(cannot + "no line shows a kill")
    size = seen[first][1]
    before = [int(d) for k, _, d in seen[:first] if k == 0 and d < size]  # type: ignore[operator, arg-type]
    if not before:
        raise RowError(cannot + f"no line with no kill stands below the size of {size:g}")
    return before[-1]


def _rewake_bounds(out: NewResult, exp: str, spec: dict, cells: list[Cell], results_dir: Path | str) -> None:
    """The largest milestone count at which the re-wake p95 stayed within a bound (``rewake_bounds``).

    The harness's own CSV has one line for each milestone of a run, with
    the re-wakes since the line before: their number (``rewake_win_n``)
    and their p95 (``rewake_win_p95_ms``), as the harness wrote it. The
    windows of a run are its milestone lines, and its end line when the
    run reached its target (the re-wakes of the last check). The end line
    of a run that stopped before is no window: its re-wakes came during or
    after the stop. A window's count is its own ``density`` cell, and a
    window above the run's density is left out: that size did not hold.

    A window with no re-wake is no evidence: it does not end the count and
    does not raise it. The count at a bound is the count of the last
    window with re-wakes and a p95 at or below the bound, before the first
    window with re-wakes and a p95 above it. It is 0 when the first window
    with re-wakes is above the bound. A run with no re-wake in any window
    has no value. One note for each cell gives the smallest and the median
    number of re-wakes in a window that had some.
    """
    bounds = spec.get("rewake_bounds", {})
    if not bounds:
        return
    folders: dict[Path, dict[str, list[dict[str, str]]]] = {}
    for cell in cells:
        sizes: list[int] = []
        empty = 0
        for row in cell.runs.values():
            folder = Path(results_dir) / Path(str(row["_file"])).relative_to("results").parent
            if folder not in folders:
                folders[folder] = density_own_rows(folder)
            lines = folders[folder].get(str(row["run_id"]), [])
            where = f"{exp}: run {row['run_id']} ({row['_file']})"
            if not lines or "rewake_win_n" not in lines[0] or "rewake_win_p95_ms" not in lines[0]:
                raise RowError(f"{where}: the counts at the re-wake bounds need the run's milestone lines in the "
                               "harness's own CSV beside the row, with the columns rewake_win_n and "
                               "rewake_win_p95_ms, and " + ("the file has no such columns" if lines else
                                                            "no such file holds a line of the run"))
            # A milestone above the run's density did not hold (a kill came later), so it is no window.
            top = number(row.get(spec["density_metric"])) if "density_metric" in spec else None
            windows: list[tuple[float, float]] = []  # (count, p95) of each window with re-wakes
            for line in lines:
                ended = str(line.get("end_cause") or "").strip()
                if ended and ended != "target_reached":
                    continue
                n = number(line.get("rewake_win_n")) or 0
                if n <= 0:
                    empty += 1
                    continue
                count = number(line.get(ROW_DENSITY_COLUMN)) if ROW_DENSITY_COLUMN in line else number(line.get("n_ok"))
                p95 = number(line.get("rewake_win_p95_ms"))
                if count is None or p95 is None:
                    raise RowError(f"{where}: a window with {n:g} re-wake(s) has no count or no "
                                   "rewake_win_p95_ms in the harness's own CSV")
                if top is not None and count > top:
                    continue
                sizes.append(int(n))
                windows.append((count, p95))
            for metric, bound in bounds.items():
                if metric in row:
                    raise RowError(f"{where} has a column {metric}, and the config makes that metric from the "
                                   "milestone lines. Give the config's metric another name")
                if not windows:
                    row[metric] = None
                    row[failures.NO_EVENT_KEY] = set(row.get(failures.NO_EVENT_KEY, ())) | {metric}  # type: ignore[call-overload]
                    continue
                held = 0.0
                for count, p95 in windows:
                    if p95 > bound:
                        break
                    held = count
                row[metric] = int(held)
        label = "".join(cell_tokens(cell, spec["factors"])) or "the cell"
        if sizes:
            out.notes.append(f"{exp} {label}: re-wakes in a window that had some: smallest {min(sizes)}, median "
                             f"{statistics.median(sizes):g} ({len(sizes)} window(s) of {len(cell.runs)} run(s); "
                             f"{empty} window(s) had none)")
        elif cell.runs:
            out.notes.append(f"{exp} {label}: no window of its {len(cell.runs)} run(s) had a re-wake, so the "
                             "counts at the re-wake bounds have no value")


GATE_MIN_SAMPLES_PER_S = 500.0  # below this a closed time of the gate can fall between two samples
# The cgroup's total of a cell with huge pages from the pool holds no guest memory: pool pages
# count in the memory controller only with a mount option that the hosts do not set. Such a
# cell compares with the cold control in the kernel-memory keys only, so these have no value.
CGROUP_TOTAL_COLUMNS = ("ram_cur_mb", "ram_peak_mb")
# The guest's scattered turn draws TOUCH_DRAWS page numbers with repeats, so it dirties fewer
# pages in a small heap. SCATTERED_DIRTY_PAGES: distinct pages by heap size in MiB. The three
# counts were measured once, on the draw of the guest program (csrc/memtouch_vsock.c, TOUCH in
# the mode uniform). No command of this tree counts them again. For another heap size
# scattered_dirty_mib() gives the expected count of draws with repeats, and says that it is
# not measured. A dense turn dirties TOUCH_DRAWS pages at every size.
TOUCH_DRAWS = 9344
SCATTERED_DIRTY_PAGES = {64: 7064, 512: 9013, 1888: 9262}


def scattered_dirty_mib(heap_mb: float, touch: str) -> tuple[float, str]:
    """The memory that one turn dirties, in MiB, and where the number comes from."""
    if touch == "dense":
        return TOUCH_DRAWS * 4 / 1024, "every draw is its own page"
    pages = SCATTERED_DIRTY_PAGES.get(int(heap_mb))
    if pages is not None:
        return pages * 4 / 1024, "measured on the guest program"
    slots = heap_mb * 256  # 4 KiB pages in the heap
    return slots * (1 - (1 - 1 / slots) ** TOUCH_DRAWS) * 4 / 1024, "expected for draws with repeats, not measured"


def _shape_rules(out: NewResult, exp: str, spec: dict, cells: list[Cell]) -> None:
    """Rules for the rows of a cell with a shape (guest size, page size, tracking), by the row's columns.

    - ``page_size`` ``2m``: the metrics of ``CGROUP_TOTAL_COLUMNS`` have no
      value in the row, with one note for the experiment.
    - A live baseline from the golden snapshot (``boot`` ``golden``, a mode
      that is not scheduled) has dirty-page tracking off, whatever its
      ``track_dirty`` column says: the load request of such a VM sends no
      tracking key. The column is read as 0, with a note.
    - One line for each cell with a guest size: the memory that one turn of
      its touch pattern dirties, so that a comparison by guest size is not
      read as one at equal dirty memory.
    """
    pool = tracked = 0
    sized: list[tuple] = []  # (cell label, guest MiB, heap MiB, touch pattern)
    for cell in cells:
        for row in cell.runs.values():
            if str(row.get("page_size") or "") == "2m":
                hit = [m for m in spec["metrics"] if m in CGROUP_TOTAL_COLUMNS]
                for metric in hit:
                    row[metric] = None
                    row[failures.NO_EVENT_KEY] = set(row.get(failures.NO_EVENT_KEY, ())) | {metric}  # type: ignore[call-overload]
                pool += 1 if hit else 0
            live_golden = row.get("boot") == "golden" and not str(row.get("mode") or "").startswith("V2_")
            if live_golden and number(row.get("track_dirty")) not in (None, 0):
                row["track_dirty"] = 0
                tracked += 1
        rows = list(cell.runs.values())
        heaps = {(number(r.get("guest_mem_mb")), number(r.get("guest_heap_mb")), str(r.get("touch") or "")) for r in rows}
        if len(heaps) == 1 and None not in next(iter(heaps))[:2]:
            sized.append((("".join(cell_tokens(cell, spec["factors"])) or "the cell"), *next(iter(heaps))))
    if len({guest for _, guest, _, _ in sized}) > 1:  # the experiment compares guest sizes
        for label, guest, heap, touch in sized:
            mib, source = scattered_dirty_mib(heap, touch)
            out.notes.append(f"{exp} {label}: guest of {guest:g} MiB with a heap of {heap:g} MiB, "
                             f"{touch or 'scattered'} touches: one turn dirties {mib:.1f} MiB ({source})")
    if pool:
        out.notes.append(f"{exp}: {pool} row(s) of a cell with huge pages from the pool have no value for "
                         f"{', '.join(m for m in spec['metrics'] if m in CGROUP_TOTAL_COLUMNS)}: their cgroup's "
                         "total holds no guest memory. Compare such a cell with the cold control in the "
                         "kernel-memory keys only")
    if tracked:
        out.notes.append(f"{exp}: {tracked} row(s) of a live baseline from the golden snapshot say track_dirty 1, "
                         "and their VMs have tracking off: the load request of such a VM sends no tracking key. "
                         "The build reads the column as 0")


def _mode_notes(out: NewResult, exp: str, spec: dict, cells: list[Cell], results_dir: Path | str) -> None:
    """Lines of the report that a mode's own columns ask for. No number reads them.

    - ``tuned_ksm`` with ``tuned_ksm_sharing_max`` 0: KSM merged nothing in
      the run, so the cell is not a KSM result.
    - Agent-aware swap: the ``aswap_void`` of each run of a cell. It does
      not make a row void (``failures.mode_failure``).
    - ``husk_uffd``: ``admission_escapes`` of each run, from
      ``coordinator_summary`` in the harness's summary file beside the row.
      When every VM is a parked husk, a wake can go in above the admission
      cap, and only that file counts it.
    - The one-host gate: a row with fewer than 500 samples for each second
      of ``gate_observed_s``. Its share of closed time can miss short closed
      times.
    """
    summaries: dict[Path, dict[str, object]] = {}
    for cell in cells:
        label = "".join(cell_tokens(cell, spec["factors"])) or "the cell"
        rows = [cell.runs[k] for k in sorted(cell.runs)]
        modes = {str(r.get("mode") or "") for r in rows}
        nothing = [r for r in rows if r.get("mode") == "tuned_ksm" and number(r.get("tuned_ksm_sharing_max")) == 0]
        if nothing:
            out.notes.append(f"{exp} {label}: KSM MERGED NOTHING in {len(nothing)} of {len(rows)} run(s) "
                             "(tuned_ksm_sharing_max is 0): the cell's numbers are not a KSM result")
        if modes & set(failures.ASWAP_MODES):
            voids = [number(r.get("aswap_void")) for r in rows]
            out.notes.append(f"{exp} {label}: aswap_void of its {len(rows)} run(s): "
                             + ", ".join("no value" if v is None else f"{v:g}" for v in voids)
                             + ". It does not make a row void: the kernel can push pages out again at the limit")
            waits = [(number(r.get("aswap_readback_ms")), number(r.get("aswap_rule_wait_ms"))) for r in rows]
            if any(w is not None for _, w in waits):
                # The wait of a read-back behind the rule (reclaim writes that it did not start) is a
                # part of the read-backs' time, so the two stand side by side for each run.
                out.notes.append(f"{exp} {label}: read-back time and, in it, the wait behind the rule, in ms for each "
                                 "run: " + ", ".join(f"{'no value' if t is None else format(t, 'g')} / "
                                                     f"{'no value' if w is None else format(w, 'g')}" for t, w in waits))
                # The re-wake clock holds the hook, and the hook holds the wait. The row has the
                # wait as a total only, so a median without it cannot be made: the totals with and
                # without it stand beside the median, with the mean wait of one re-wake. The wait is
                # never exactly 0 (read-backs at once wait for each other's check of the limit), so
                # no value of it is read as "the rule did not write".
                parts = []
                for r, (t, w) in zip(rows, waits):
                    n = number(r.get("hook_before_rewake_n"))
                    p50 = number(r.get("wake_p50_ms"))
                    text = f"re-wake p50 {'no value' if p50 is None else format(p50, 'g')}"
                    if t is not None and w is not None:
                        text += f", read-backs {t:g} with the wait and {t - w:g} without it"
                    if w is not None and n:
                        text += f", mean wait {w / n:.3g} in each of {n:g} re-wake(s)"
                    parts.append(text)
                out.notes.append(f"{exp} {label}: re-wake time with the wait behind the rule and without it, in ms "
                                 "for each run (the median holds the wait; the row gives the wait as a total only): "
                                 + "; ".join(parts))
        if failures.HUSK_MODE in modes:
            escapes = []
            for r in rows:
                folder = Path(results_dir) / Path(str(r["_file"])).relative_to("results").parent
                if folder not in summaries:
                    summaries[folder] = {}
                    for path in sorted(folder.glob("*.summary.json")):
                        try:
                            entries = json.loads(path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                        for entry in entries if isinstance(entries, list) else []:
                            if isinstance(entry, dict) and isinstance(entry.get("coordinator_summary"), dict):
                                summaries[folder][str(entry.get("run_id"))] = entry["coordinator_summary"].get(
                                    "admission_escapes")
                got, own = number(summaries[folder].get(str(r["run_id"]))), number(r.get("husk_admission_escapes"))
                if got is not None and own is not None and got != own:
                    escapes.append(f"{got:g} (the row's husk_admission_escapes says {own:g})")
                elif got is None and own is not None:
                    escapes.append(f"{own:g} (from the row's husk_admission_escapes; not in a summary file)")
                else:
                    escapes.append("not in a summary file" if got is None else f"{got:g}")
            dead = [number(r.get("husk_dead_wakes")) for r in rows]
            out.notes.append(f"{exp} {label}: admission_escapes of its {len(rows)} run(s), from coordinator_summary "
                             f"in the summary file: {', '.join(escapes)}. With every VM parked as a husk, a wake "
                             "can go in above the admission cap. husk_dead_wakes: "
                             + ", ".join("no value" if d is None else f"{d:g}" for d in dead))
        slow = []
        for r in rows:
            samples, seconds = number(r.get("gate_samples")), number(r.get("gate_observed_s"))
            if samples is not None and seconds is not None and seconds > 0 and samples / seconds < GATE_MIN_SAMPLES_PER_S:
                slow.append(f"{r['run_id']} ({samples / seconds:.0f} for each second)")
        if slow:
            out.notes.append(f"{exp} {label}: GATE SAMPLED SLOWLY in {len(slow)} run(s): fewer than "
                             f"{GATE_MIN_SAMPLES_PER_S:g} samples for each second of gate_observed_s, so the share "
                             f"of closed time can miss short closed times: {', '.join(slow)}")


def _cycle_rows(out: NewResult, exp: str, spec: dict, cells: list[Cell], results_dir: Path | str) -> None:
    """Hold each run with cycles against its lines in ``density-cycles.jsonl`` (``cycle_rows``).

    A failed freeze or wake in a cycle writes no line for that cycle, and
    the side file does not say so. So a run counts only when the file
    beside its row holds cycles times pairs lines of the run. A run with
    another number is a failed run, named with the two counts. The run's
    value of a ``cycle_rows`` metric is the mean of the named column over
    its lines.
    """
    plan = spec.get("cycle_rows")
    if plan is None:
        return
    want = plan["cycles"] * plan["pairs"]
    files: dict[Path, dict[str, list[dict[str, object]]]] = {}
    for cell in cells:
        for row in cell.runs.values():
            path = Path(results_dir) / Path(str(row["_file"])).relative_to("results").parent / CYCLES_FILE
            if path not in files:
                files[path] = read_cycle_rows(path)
            lines = files[path].get(str(row["run_id"]), [])
            if len(lines) != want:
                row[failures.BUILD_FAILURE_KEY] = [
                    f"{CYCLES_FILE} holds {len(lines)} line(s) of the run, and {plan['cycles']} cycles of "
                    f"{plan['pairs']} pairs are {want}: a freeze or a wake of a cycle failed, or the file is not "
                    "beside the row"]
            for metric, column in plan["metrics"].items():
                values = [number(line.get(column)) for line in lines]
                row[metric] = stats.mean(values) if values and None not in values else None  # type: ignore[arg-type]
    out.notes.append(f"{exp}: each run is held against {want} lines of {CYCLES_FILE} ({plan['cycles']} cycles of "
                     f"{plan['pairs']} pairs). The cycled VM and its clone are compared in the sizes that both "
                     "have; the size after the wake (rss_wake_kb) has no twin for the clone and is in no number")


def _fault_notes(out: NewResult, exp: str, spec: dict, cells: list[Cell]) -> None:
    """The verdicts of the runs with injected faults, for each cell, and what a verdict does not say."""
    if spec.get("failure") != "faults":
        return
    for cell in cells:
        label = "".join(cell_tokens(cell, spec["factors"])) or "the cell"
        rows = [cell.runs[k] for k in sorted(cell.runs)]
        verdicts: dict[str, int] = {}
        for r in rows:
            verdict = str(r.get(failures.FAULT_VERDICT_COLUMN) or "no verdict")
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
        out.notes.append(f"{exp} {label}: fault_verdict of its {len(rows)} run(s): "
                         + ", ".join(f"{v} in {n}" for v, n in sorted(verdicts.items())))
        unread = [(r, number(r.get("fault_no_answer")) or 0, number(r.get("fault_refused")) or 0) for r in rows
                  if r.get(failures.FAULT_VERDICT_COLUMN) == "no_mixed_state"]
        unread = [(r, a, b) for r, a, b in unread if a > 0 or b > 0]
        if unread:
            out.notes.append(
                f"{exp} {label}: NO MIXED STATE IN A WAKE, AND WAKES WITH NO STATE: in {len(unread)} run(s) the "
                "verdict is no_mixed_state while some wakes gave no answer or were refused ("
                + ", ".join(f"{r['run_id']}: no_answer {a:g}, refused {b:g}" for r, a, b in unread)
                + "). The verdict says that no wake gave a mixed state. It does not say that no VM has mixed "
                  "files: nobody read the files of those VMs")


EVICT_SOURCE_RESTS_ON = {
    "launched": "the command that started the server: the server's log did not name the level",
}


def _kv_notes(out: NewResult, exp: str, spec: dict, cells: list[Cell]) -> None:
    """Lines of the report for the rows of a GPU fleet with a KV tier. No number reads them.

    - ``evict_source``: where the row's eviction level was read. ``server``
      means that the server's log named it. Any other value gets a line that
      says what the level rests on.
    - ``kv_capacity_blocks`` and ``kv_chunk_bytes``: the chunks that the
      server made, and the chunk size that the run script named. The true
      size of a chunk is the tier's size (``cpu_kv_gb``) over the count. A
      difference from the named size is reported: every byte size of the
      run's access log is then wrong by that factor.
    """
    from .kv_working_set import AccessLogError, chunk_bytes_of_tier

    for cell in cells:
        label = "".join(cell_tokens(cell, spec["factors"])) or "the cell"
        rows = [cell.runs[k] for k in sorted(cell.runs)]
        sources: dict[str, int] = {}
        for r in rows:
            source = str(r.get("evict_source") or "").strip()
            if source and source != "server":
                sources[source] = sources.get(source, 0) + 1
        for source, n in sorted(sources.items()):
            rests = EVICT_SOURCE_RESTS_ON.get(source, f"the row's evict_source, {source!r}, which this build does not know")
            out.notes.append(f"{exp} {label}: EVICTION LEVEL NOT READ FROM THE SERVER in {n} of {len(rows)} run(s) "
                             f"(evict_source={source}): the level rests on {rests}")
        tier_gb = number(dict(cell.key).get("x_cpu_kv_gb"))
        odd = []
        for r in rows:
            blocks, chunk = number(r.get("kv_capacity_blocks")), number(r.get("kv_chunk_bytes"))
            if blocks is None or chunk is None or tier_gb is None:
                continue
            try:
                true, ratio, differs = chunk_bytes_of_tier(tier_gb * 2 ** 30, blocks, chunk)
            except AccessLogError:
                odd.append(f"{r['run_id']} (kv_capacity_blocks {blocks:g}, kv_chunk_bytes {chunk:g}: not above 0)")
                continue
            if differs:
                odd.append(f"{r['run_id']} ({blocks:g} chunks in the tier of {tier_gb:g} GiB are {true:.0f} bytes "
                           f"each, {ratio:.3f} times the named {chunk:g})")
        # ttl_hold charges a cost for each block that it holds. That cost was traced for a tier
        # of 219 chunks only, so a ttl_hold row of a tier with another count gets a mark.
        if dict(cell.key).get("evict") == TTL_HOLD:
            other = [f"{r['run_id']} ({number(r.get('kv_capacity_blocks')):g})" for r in rows
                     if number(r.get("kv_capacity_blocks")) not in (None, float(KV_BLOCKS_TRACED))]
            if other:
                out.notes.append(f"{exp} {label}: TTL_HOLD WITH A CHUNK COUNT THAT IS NOT {KV_BLOCKS_TRACED} in "
                                 f"{len(other)} of {len(rows)} run(s): the order's cost for each block was traced "
                                 f"for {KV_BLOCKS_TRACED} chunks only, so these rows are marked: " + ", ".join(other))
        if odd:
            out.notes.append(f"{exp} {label}: CHUNK SIZE DIFFERS in {len(odd)} of {len(rows)} run(s): the byte "
                             "sizes of the access log are wrong by that factor, and counts in chunks stay right. "
                             "The true size is the tier's size over kv_capacity_blocks: " + ", ".join(odd))
    # Three numbers of the experiment that the paper prints beside its table: the runs that say
    # where their eviction level was read, how many of them say that the server named it, and
    # the chunk count of the tier. The count is a macro only when every run has the same one.
    used = [r for c in cells for _, r in sorted(c.runs.items())]
    sourced = [r for r in used if str(r.get("evict_source") or "").strip()]
    whole = [spec["token"]] if spec.get("token") else []

    def put(metric: str, value: float, rows: list[dict[str, object]], statistic: str, decimals: int = 0) -> None:
        area = spec.get("area") or naming.HARNESS_AREA[str(rows[0]["harness"])]  # as for the cells of the entry
        _put(out, Macro(naming.macro_name(area, whole, metric), naming.fmt_value(value, decimals), _rows_src(rows), exp,
                        tuple(spec.get("claims", ())), "NEW"),
             cell="".join(whole), metric=metric, statistic=statistic, value=value, n=len(rows))

    if sourced:
        put("EvictSourceRows", len(sourced), sourced, "count")
        put("EvictSourceServer", sum(1 for r in sourced if str(r["evict_source"]).strip() == "server"), sourced, "count")
    # Two settings of the experiment's runs, each a macro only when every run has the same
    # value: the size of the server's CPU tier in GiB, and the horizon of the fleet file in s.
    # The horizon is printed and nothing else: no rule and no other number reads its value.
    tiers = {number(dict(c.key).get("x_cpu_kv_gb")) for c in cells if c.runs} - {None}
    if len(tiers) == 1 and next(iter(tiers)) == int(next(iter(tiers))):  # type: ignore[arg-type]
        put("CpuKvGb", int(next(iter(tiers))), used, "value")  # type: ignore[arg-type]
    # Two more settings, each a macro only when every run of the entry has it and has the same
    # value: the calls that each agent keeps in a short twin of its fleet file (the m of the
    # workload id), and the bound of "at once" of a burst of wakes, in ms.
    kept = {m.group(1) if m else None for m in (_CALLS_KEPT_PART.search(str(r.get("workload_id") or "")) for r in used)}
    if used and len(kept) == 1 and None not in kept:
        put("CallsKept", int(next(iter(kept))), used, "value")  # type: ignore[arg-type]
    bounds = {number(r.get(BURST_BOUND_COLUMN)) for r in used}
    if used and len(bounds) == 1 and None not in bounds and next(iter(bounds)) == int(next(iter(bounds))):  # type: ignore[arg-type]
        put("BurstAtOnceMs", int(next(iter(bounds))), used, "value")  # type: ignore[arg-type]
    # The KV memory that the server's log named for the GPU, in GiB, where every run that has
    # the value has the same one.
    sized = [r for r in used if number(r.get(KV_MEMORY_GIB_COLUMN)) is not None]
    sizes = {number(r.get(KV_MEMORY_GIB_COLUMN)) for r in sized}
    if len(sizes) == 1:
        put("GpuKvGb", next(iter(sizes)), sized, "value", 2)  # type: ignore[arg-type]
    timed = [r for r in used if number(r.get(HORIZON_COLUMN)) is not None]
    horizons = {number(r.get(HORIZON_COLUMN)) for r in timed}
    if len(horizons) == 1 and next(iter(horizons)) % 1000 == 0:  # type: ignore[operator]
        put("HorizonSec", int(next(iter(horizons)) // 1000), timed, "value")  # type: ignore[operator]
    # Facts of the server that a cell asks for and that the server's log did not show: the rows
    # stay, and their count is a macro, so that the text can say "not confirmed by the log".
    for column, metric in ((failures.KV_MEMORY_OK, "KvMemoryNotConfirmed"), (failures.CUDA_GRAPHS, "CudaGraphsNotConfirmed"),
                           (failures.PHASE_TABLE, "PhaseTableNotConfirmed")):
        asked = [r for r in used if failures.server_facts(r)[column]]
        if asked:
            put(metric, sum(1 for r in asked if failures.not_confirmed(r, column)), asked, "count")
    counted = [r for r in used if number(r.get("kv_capacity_blocks")) is not None]
    counts = sorted({number(r.get("kv_capacity_blocks")) for r in counted})
    if len(counts) == 1 and counts[0] == int(counts[0]):
        put("KvCapacityBlocks", int(counts[0]), counted, "value")
    elif counts:
        out.notes.append(f"{exp}: the runs do not all have one chunk count (kv_capacity_blocks: "
                         f"{', '.join(format(x, 'g') for x in counts)}), so the experiment has no macro for it")


def _host_note(out: NewResult, exp: str, spec: dict, cells: list[Cell]) -> None:
    """One line when rows come from a host other than the planned one (``planned_host``)."""
    for column, planned_value in sorted(spec.get("planned_host", {}).items()):
        got: dict[str, int] = {}
        for cell in cells:
            for row in cell.runs.values():
                got[str(row[column])] = got.get(str(row[column]), 0) + 1
        other = {value: n for value, n in got.items() if value != planned_value}
        if other:
            out.notes.append(f"{exp}: OTHER HOST: the plan names {column} {planned_value}, and "
                             + ", ".join(f"{n} row(s) have {value}" for value, n in sorted(other.items())))


def _sample_slopes(out: NewResult, exp: str, spec: dict, cells: list[Cell], results_dir: Path | str) -> None:
    """Give each run its ``sample_slopes`` metrics: MiB of a memory.stat field per live VM.

    The slope is the least-squares line over the milestones of the run
    (the samples with status ``ok`` in ``density-samples.jsonl`` beside the
    row's file). A fit with an R-squared below ``MIN_SLOPE_R2``, or a run
    with no sample in the file, gets no value: the build then stops on the
    run unless the config excludes it. A run with fewer than two milestones
    has no line; it stays a good run with no value for the metric.
    """
    fdsizes: dict[tuple, dict[str, float]] = {}  # cell -> run id -> vm_fdsize of its last sample that has one
    for metric, value in spec.get("sample_slopes", {}).items():
        stat_field, poor_fit_stops = slope_field(value)  # type: ignore[misc]
        by_file: dict[Path, dict[str, list[dict[str, object]]]] = {}
        r2s: list[float] = []
        for cell in cells:
            for row in cell.runs.values():
                if metric in row:
                    raise RowError(f"{exp}: run {row['run_id']} has a column {metric}, and the config makes "
                                   "that metric from the samples. Give the config's metric another name")
                rel = Path(str(row["_file"])).relative_to("results").parent / "density-samples.jsonl"
                path = Path(results_dir) / rel
                if path not in by_file:
                    if not path.is_file():
                        raise RowError(f"{exp}: {metric} is a slope over the samples of each run, and "
                                       f"results/{rel.as_posix()} does not exist")
                    by_file[path] = {}
                    for s in read_density_samples(path):
                        by_file[path].setdefault(str(s["run_id"]), []).append(s)
                samples = by_file[path].get(str(row["run_id"]), [])
                sized = [x for x in (number(s.get(FDSIZE_SAMPLE_KEY)) for s in samples) if x is not None]
                if sized:
                    fdsizes.setdefault(cell.key, {})[str(row["run_id"])] = sized[-1]
                row[metric] = None
                try:
                    slope, r2, n = per_vm_fit(samples, stat_field) if samples else (0.0, 0.0, 0)
                except ValueError as e:
                    # Fewer than two milestones with different VM counts (a limit at which no VM
                    # starts): the run has no line. That is a result and not a failed run.
                    row[failures.NO_EVENT_KEY] = set(row.get(failures.NO_EVENT_KEY, ())) | {metric}  # type: ignore[call-overload]
                    out.notes.append(f"{exp}: run {row['run_id']}: no slope of stat.{stat_field} ({e}), so "
                                     f"{metric} has no value in it")
                    continue
                if n == 0:
                    out.notes.append(f"{exp}: run {row['run_id']}: results/{rel.as_posix()} holds no sample of it")
                elif r2 < MIN_SLOPE_R2:
                    if not poor_fit_stops:  # the config lets this metric go without a number
                        row[failures.NO_EVENT_KEY] = set(row.get(failures.NO_EVENT_KEY, ())) | {metric}  # type: ignore[call-overload]
                    out.notes.append(f"{exp}: run {row['run_id']}: the slope of stat.{stat_field} over {n} "
                                     f"milestones has an R-squared of {r2:.4f}, below {MIN_SLOPE_R2:g}, so the "
                                     f"run has no value for {metric}")
                else:
                    row[metric] = slope / 2.0 ** 20
                    r2s.append(r2)
        if r2s:
            out.notes.append(f"{exp}: {metric} is the slope of stat.{stat_field} over the live VMs of each run's "
                             f"milestones, in MiB per VM; {len(r2s)} run(s), smallest R-squared {min(r2s):.4f}")
    for cell in cells:
        got = fdsizes.get(cell.key)
        if got:
            label = "".join(cell_tokens(cell, spec["factors"])) or "the cell"
            out.notes.append(f"{exp} {label}: {FDSIZE_SAMPLE_KEY} at the last milestone that has one, in {len(got)} "
                             f"of {len(cell.runs)} run(s): {min(got.values()):g} to {max(got.values()):g}. It is "
                             "the size of the descriptor table of a VM process, not the limit of the cell; a "
                             "sample with no VM process has none")


def _build_experiment(out: NewResult, cells: list[Cell], config: Config, exp: str, results_dir: Path | str,
                      seed: int, resamples: int,
                      fleet_demand: dict[tuple[str, str], dict[str, float | None]] | None = None,
                      stop_on_missing_cells: bool = False) -> None:
    """The macros, numbers and notes of one experiment, into ``out``. ``cells``: those of ``_route_cells``."""
    if exp not in config.experiments:
        raise ConfigError(f"{exp}: rows exist under results/runs/{exp}, but the config does not name the "
                          "experiment (its metrics and their scales, its failure rule)")
    spec = config.experiments[exp]
    if "not_run_experiment" in spec:
        raise PlannedCellError(f"{exp}: the config lists the experiment as not run, and it has rows under "
                               f"results/runs. Take the experiment off that list, or take its rows out")
    claims = tuple(spec.get("claims", ()))
    token = spec.get("token", "")
    factors = spec["factors"]
    _check_one_tree(exp, cells)
    if "budget_cells" in spec:
        cells = _budget_cells(exp, spec["budget_cells"]["percents"], cells)
    if "workload_parts" in spec:
        cells = _workload_parts(exp, spec["workload_parts"], cells)
    if "one_host" in spec:
        cells = _one_host_cells(out, exp, spec, cells, results_dir)
    if "slowdown" in spec:
        _slowdowns(out, exp, spec, cells, results_dir)
    _burst_rules(out, exp, spec, cells)
    read = [c for c in cells if c.experiment_id != exp]
    if read:
        # The rows that this entry reads from another id. A run that the config excludes under
        # that id is excluded here too, with the same reason.
        ids = {str(r["run_id"]) for c in read for rows in [list(c.runs.values())] + list(c.twins.values()) for r in rows}
        theirs = {run_id: entry for item in spec.get("cells_from", [])
                  for run_id, entry in config.experiments[item["from"]].get("runs", {}).items() if run_id in ids}
        spec = dict(spec, runs={**theirs, **spec.get("runs", {})})
        by_id: dict[str, list[str]] = {}
        for c in read:
            by_id.setdefault(c.experiment_id, []).append("".join(cell_tokens(c, factors)) or "a cell")
        for other, labels in sorted(by_id.items()):
            out.notes.append(f"{exp}: {len(labels)} cell(s) are read from the rows of {other}: "
                             f"{', '.join(sorted(labels))}")
    # A cell_extra factor that the config names must be in every row. A row without it
    # would form a cell with a plain name, and its value of that factor is not known.
    for f in (f for f in factors if f.startswith("x_") and f not in spec.get("optional_factors", [])):
        lacks = sorted(str(r["run_id"]) for c in cells if f not in dict(c.key) for r in c.runs.values())
        if lacks:
            raise RowError(f"{exp}: the config's factors name {f}, but {len(lacks)} row(s) have no "
                           f"{f[2:]} in cell_extra ({', '.join(lacks[:5])}{', ...' if len(lacks) > 5 else ''})")
    _planned_cells(out, exp, spec, cells, stop_on_missing_cells)
    unnamed = [f for f in varying_factors(cells) if f not in factors]
    if unnamed:
        out.notes.append(f"{exp}: the cells differ in {', '.join(unnamed)}, which the config's factors do not name")
    if "pending" in spec:
        out.notes.append(f"{exp}: the config entry is marked pending: {spec['pending']}")
    if "depends_on_revision" in spec:
        out.notes.append(f"{exp}: the config entry says what is conditional: {spec['depends_on_revision']}")
    out.notes += resolve_twins(exp, spec, cells)  # an excluded row makes room for its replacement
    _host_note(out, exp, spec, cells)
    _mode_notes(out, exp, spec, cells, results_dir)
    _kv_notes(out, exp, spec, cells)
    if spec.get("file_idle"):
        _file_idle(out, exp, spec, cells, fleet_demand)
    _fault_notes(out, exp, spec, cells)
    _cycle_rows(out, exp, spec, cells, results_dir)
    _shape_rules(out, exp, spec, cells)
    _row_density(out, exp, spec, cells, results_dir)
    _rewake_bounds(out, exp, spec, cells, results_dir)
    _sample_slopes(out, exp, spec, cells, results_dir)
    out.notes += failures.mark_no_event(exp, spec, cells)
    _resolve_reruns(out, exp, spec, cells)  # a replaced launch leaves before its failed run can stop the build
    out.notes += failures.screen(exp, spec, cells)  # failed runs stop the build or leave cell.runs
    st = _Experiment(exp, spec)
    _apply_plan(out, st, cells)  # every cell is left with the same replicates
    _check_one_build(out, exp, spec, cells)
    by_tokens: dict[tuple[str, ...], Cell] = {}
    for cell in cells:
        area = spec.get("area") or naming.HARNESS_AREA[cell.factor("harness")]
        toks = ([token] if token else []) + cell_tokens(cell, factors)
        if tuple([area] + toks) in by_tokens:
            raise MacroError(f"{exp}: two cells get the same name tokens {''.join(toks)!r}; "
                             "name more factors for this experiment in the config")
        by_tokens[tuple([area] + toks)] = cell
        st.area_of[cell.key], st.tokens[cell.key] = area, toks
    used: dict[tuple[str, ...], dict[str, list]] = {k: {} for k in by_tokens}  # the run keys each statistic uses
    for metric, mspec in spec["metrics"].items():
        _cell_macros(out, st, by_tokens, used, metric, mspec, claims, seed, resamples)
    # Blocks counts launches or lanes. The blocks of a per-cell plan are the reloads at once of
    # a probe, which the cell's own name gives, so no Blocks macro stands for them.
    _count_macros(out, exp, token, by_tokens, used, claims, st.left_out,
                  count_blocks=spec["replicates"].get("blocks") != BLOCKS_PER_CELL,
                  per_cell_seeds=bool(spec.get("cell_seeds")))
    for contrast in (c for c in config.contrasts if c["experiment"] == exp):
        _contrast(out, st, cells, factors, contrast, seed, resamples)
    if "one_host" in spec:
        _one_host_order(out, st, cells)
        _one_host_flags(out, st, cells)
    if "kv_reference" in spec:
        _miss_gap(out, st, cells, results_dir, stop_on_missing_cells)
    if spec.get("not_run"):
        _not_run_macros(out, exp, spec, spec["not_run"], [c for c in config.contrasts if c["experiment"] == exp])


def _cell_macros(out: NewResult, st: _Experiment, by_tokens: dict[tuple[str, ...], Cell],
                 used: dict[tuple[str, ...], dict[str, int]], metric: str, mspec: dict, claims: tuple[str, ...],
                 seed: int, resamples: int) -> None:
    """The value, ``Lo`` and ``Hi`` of one metric in every cell of an experiment."""
    exp, scale = st.exp, mspec["scale"]
    token = naming.value_token(metric, mspec.get("unit"))  # a time carries its unit token
    if token.endswith("Old"):
        raise MacroError(f"{exp}: the column {metric} gives a macro name that ends in Old, and only OLD numbers "
                         "end in Old. Rename the column, or leave it out of the config's metrics")
    if naming.metric_token(metric) in naming.STATISTICS:
        raise MacroError(f"{exp}: the column {metric} gives the name token {naming.metric_token(metric)}, which is "
                         "the name of a statistic, so its macro would read as that statistic. Rename the column, "
                         "or leave it out of the config's metrics")
    factor = naming.unit_factor(metric, mspec.get("unit"))
    spread = mspec.get("spread", "interval")
    found: list[tuple[tuple[str, ...], Cell, dict, stats.Interval]] = []
    for key, cell in by_tokens.items():
        vals = cell.values(metric)
        used[key][metric] = list(vals)
        label = "".join(key[1:])
        if not vals:
            out.notes.append(f"{exp} {label}: no value for {metric}")
            continue
        if scale == "log":
            bad = [f"run {cell.runs[k]['run_id']} has {v:g}" for k, v in vals.items() if v <= 0]
            if bad:
                raise ScaleError(f"{exp} {label} {metric}: a log-scale metric needs values above 0, and "
                                 + "; ".join(bad))
        name = naming.macro_name(key[0], list(key[1:]), token)
        # One value per replicate, so the interval has the number of replicates minus one as its
        # degrees of freedom. Two runs of one replicate in two blocks are not two draws.
        reps = replicate_values(vals, scale)
        if spread == "range":  # the value with the smallest and the largest replicate value, and no interval
            xs = list(reps.values())
            mid = math.exp(stats.mean(stats.logs(xs))) if scale == "log" else stats.mean(xs)
            iv = stats.Interval(mid, None, None, len(xs), 0.95, "range")
        else:
            iv = stats.cell_interval(list(reps.values()), scale, seed=f"{seed}:{name}", resamples=resamples)
        # Print in the metric's unit. A positive factor moves a mean, a geometric mean and an interval alike.
        iv = stats.Interval(iv.mean * factor, None if iv.lo is None else iv.lo * factor,
                            None if iv.hi is None else iv.hi * factor, iv.n, iv.level, iv.method)
        if cell.key in st.unbalanced:  # the block effect and the replicates cannot be told apart
            iv = stats.Interval(iv.mean, None, None, iv.n, iv.level, "unbalanced")
        found.append((key, cell, vals, reps, iv))
    dec = _decimals(mspec, metric, scale, [iv.mean for *_, iv in found])
    st.decimals[metric] = dec
    for key, cell, vals, reps, iv in found:
        label = "".join(key[1:])
        name = naming.macro_name(key[0], list(key[1:]), token)
        src = _rows_src([cell.runs[k] for k in sorted(vals)])
        text = naming.fmt_value(iv.mean, dec)
        st.printed[(cell.key, metric)] = (text, dec)
        for made in (name, name + "Lo", name + "Hi", name + "Min", name + "Max"):
            st.claim(made, metric)
        n = len(reps)

        def put(suffix: str, x: float) -> None:
            _put(out, Macro(name + suffix, naming.fmt_value(x, dec), src, exp, claims, "NEW"), cell=label,
                 metric=metric, statistic=suffix or ("geometric mean" if scale == "log" else "mean"), value=x, n=n)

        put("", iv.mean)
        if spread == "range":
            # Min and Max are replicate values, in the macro's unit. One replicate gives three equal macros.
            put("Min", min(reps.values()) * factor)
            put("Max", max(reps.values()) * factor)
        elif iv.lo is None or iv.hi is None:
            why = ("its blocks do not hold the same replicates" if iv.method == "unbalanced"
                   else "one value" if iv.n == 1 else "equal values")
            out.notes.append(f"{exp} {label} {metric}: {why}, so no interval")
        else:
            put("Lo", iv.lo)
            put("Hi", iv.hi)
        far = stats.far_run(list(reps.values()), scale)
        st.far[(cell.key, metric)] = far
        if far:
            out.notes.append(f"FAR RUN {exp} {label} {metric}: the {far} of {len(reps)} values stands far from the "
                             f"rest (rule: gap above {stats.FAR_RUN_K:g} times the range of the others). "
                             "Look at the per-run points before you trust the interval")
        d = dict(cell.key)
        short = " / ".join(d[f] for f in st.spec["factors"] if f in d)
        out.cells.append(CellStat(exp, label, metric, scale, [reps[k] * factor for k in sorted(reps)], iv.mean,
                                  iv.lo, iv.hi, dec, far, token, short, cell.key))


def _count_macros(out: NewResult, exp: str, token: str, cells: dict[tuple[str, ...], Cell],
                  used: dict[tuple[str, ...], dict[str, int]], claims: tuple[str, ...], left_out: int = 0,
                  count_blocks: bool = True, per_cell_seeds: bool = False) -> None:
    """``Seeds`` counts the replicates a statistic uses. ``Failed`` counts the runs the config excludes.

    With ``per_cell_seeds`` (the entry's ``cell_seeds``) every cell also has
    its own ``<cell>Seeds``, whatever the rule below gives: the count of
    seeds whose run counts for the cell. A cell with rows and no run that
    counts has 0. A row of a table reads this name and no other.

    ``Seeds`` is one macro for the experiment when every cell and metric uses
    the same count. If not, it is one macro per cell, and one per cell and
    metric where the metrics of a cell differ. ``Failed`` is one macro per cell.
    Seeds and blocks are counted apart: ``Seeds`` is the number of different
    replicates (a seed with its trace seed) among the values, ``Blocks`` the
    number of different blocks in the experiment (printed when rows name a
    block), and ``Runs`` the number of values, printed only where a replicate
    ran in more than one block. ``LeftOut`` is one macro for the experiment:
    the planned replicates that are out of every cell.
    """
    def rows_of(cell: Cell) -> list[dict[str, object]]:
        return ([cell.runs[k] for k in sorted(cell.runs)] or [cell.failed[k] for k in sorted(cell.failed)]
                or [cell.left_out[k] for k in sorted(cell.left_out)])

    def emit(area: str, toks: list[str], metric: str, count: tuple[int, int], src: str) -> None:
        seeds, runs = count
        count_macro(naming.macro_name(area, toks, metric, "Seeds"), seeds, src, "".join(toks), "Seeds")
        if runs != seeds:  # a seed ran in more than one block
            count_macro(naming.macro_name(area, toks, metric, "Runs"), runs, src, "".join(toks), "Runs")

    made: set[str] = set()

    def count_macro(name: str, count: int, src: str, cell: str, statistic: str) -> None:
        made.add(name)
        _put(out, Macro(name, str(count), src, exp, claims, "NEW"), cell=cell, metric="", statistic=statistic,
             value=count, n=count)

    # (distinct seeds, values) of each cell and metric
    counts = {key: {m: (len({seed_of(k) for k in keys}), len(keys)) for m, keys in per.items()}
              for key, per in used.items()}
    per_cell = {key: (set(m.values()) or {(0, 0)}) for key, m in counts.items()}
    every = set().union(*per_cell.values())
    if len(every) == 1:
        area = next(iter(cells))[0]
        emit(area, [token] if token else [], "", every.pop(), _merge_src([_rows_src(rows_of(c)) for c in cells.values()]))
    else:
        out.notes.append(f"{exp}: the cells and metrics do not all use the same number of values; "
                         "Seeds is printed per cell")
        # The experiment's own Seeds macro keeps its name when a metric has no value in some
        # runs: it is the largest count of a cell, where every cell has the same largest count.
        # Cells that differ by design (tail seeds) have no such count, and no such macro.
        tops = {max(seeds for seeds, _ in counts_of) for counts_of in per_cell.values()}
        whole = [token] if token else []
        if len(tops) == 1:
            top = tops.pop()
            emit(next(iter(cells))[0], whole, "", (top, top),
                 _merge_src([_rows_src(rows_of(c)) for c in cells.values()]))
        for key, cell in cells.items():
            area, toks, src = key[0], list(key[1:]), _rows_src(rows_of(cell))
            if len(per_cell[key]) == 1 and toks == whole and len(tops) == 0:
                continue  # the experiment's macro above has this name and this count
            if len(per_cell[key]) == 1:
                emit(area, toks, "", next(iter(per_cell[key])), src)
                continue
            for metric, count in counts[key].items():
                emit(area, toks, naming.metric_token(metric), count, src)
    if per_cell_seeds:
        for key, cell in cells.items():
            name = naming.macro_name(key[0], list(key[1:]), "", "Seeds")
            if name not in made:  # the rule above gave the cell no Seeds of its own
                count_macro(name, len({seed_of(k) for k in cell.runs}), _rows_src(rows_of(cell)),
                            "".join(key[1:]), "Seeds")
    blocks = sorted({k[0] for per in used.values() for keys in per.values() for k in keys})
    if blocks != [""] and blocks and count_blocks:
        area = next(iter(cells))[0]
        src = _merge_src([_rows_src(rows_of(c)) for c in cells.values()])
        name = naming.macro_name(area, [token] if token else [], "", "Blocks")
        count_macro(name, len(blocks), src, token, "Blocks")
    area = next(iter(cells))[0]
    gone = [r for c in cells.values() for d in (c.left_out, c.failed) for _, r in sorted(d.items())]
    src = _rows_src(gone) if left_out and gone else _merge_src([_rows_src(rows_of(c)) for c in cells.values()])
    name = naming.macro_name(area, [token] if token else [], "", "LeftOut")
    count_macro(name, left_out, src, token, "LeftOut")
    for key, cell in cells.items():
        # A failed run that a later launch replaced (a twin) is a failed run too.
        failed = [cell.failed[k] for k in sorted(cell.failed)] + [r for k in sorted(cell.twins) for r in cell.twins[k]]
        name = naming.macro_name(key[0], list(key[1:]), "", "Failed")
        count_macro(name, len(failed), _rows_src(failed or rows_of(cell)), "".join(key[1:]), "Failed")


FDSIZE_SAMPLE_KEY = "vm_fdsize"  # FDSize of a VM process, in a milestone sample of the memory harness
TTL_HOLD, KV_BLOCKS_TRACED = "ttl_hold", 219  # the eviction order whose cost per block was traced at this count
BUDGET_MODE_COLUMN, BUDGET_REFERENCE_MODE = "sandbox_mode", "dram"  # a column of the fleet runtime; the all-in-DRAM run
BUDGET_CAP_KEY, BUDGET_PEAK_COLUMN = "x_sandbox_ram_mb", "sb_ram_peak_mb"
BUDGET_KEY, IDLE_FACTOR_KEY = "x_budget_pct", "x_idle_factor"
# The idle factor of a built fleet file is in its id only: ghcp-n256-s42-0601T1400w600f4h1200-mark.
# A twin of a file has more parts after the horizon (m9: every agent keeps its first 9 calls;
# d600: the draw's horizon), with no dash, so nothing is asked of what follows the horizon.
_IDLE_FACTOR_PART = re.compile(r"w\d+f(\d+)h\d+")
# The m of a twin M stands right after the horizon part: ...h600m9, ...h780m16-fit.
_CALLS_KEPT_PART = re.compile(r"w\d+f\d+h\d+m(\d+)(?=-|$|[a-z])")
BURST_BOUND_COLUMN = "burst_at_once_ms"  # a setting of a burst of wakes: the bound of "at once"


def _budget_cells(exp: str, percents: list[int], cells: list[Cell]) -> list[Cell]:
    """The cells of a map: each row under its sandbox mode and its share of the reference's peak (``budget_cells``).

    The cap of a run (``sandbox_ram_mb`` in ``cell_extra``) is a share of the
    peak of the reference run of the same launch and fleet file, so its MiB
    value cannot name a cell. The row's ``sandbox_mode`` is a column and is
    not in the loader's key, so two modes under one cap arrive as two rows of
    one key. This step gives every row its key again: the mode, the share
    in percent (as ``benchmarks.fleet_budgets`` makes a budget: the whole
    MiB of peak x percent / 100), and the idle factor from the fleet file's
    id. A row whose reference is missing, or whose cap is no listed share of
    it, stops the experiment and is named. Two rows of one new key and run
    are twins, and the build stops on them as on any two.
    """
    rows = [(c.key, k, r) for c in cells for k in sorted(set(c.runs) | set(c.twins))
            for r in ([c.runs[k]] if k in c.runs else []) + list(c.twins.get(k, []))]
    refs: dict[tuple, dict[str, object]] = {}
    for _, k, r in rows:
        if str(r.get(BUDGET_MODE_COLUMN) or "").strip() == BUDGET_REFERENCE_MODE:
            refs.setdefault((k, str(r["workload_sha"])), r)
    out: dict[tuple, Cell] = {}
    for key, k, r in rows:
        mode = str(r.get(BUDGET_MODE_COLUMN) or "").strip()
        if not mode:
            raise RowError(f"{exp}: run {r['run_id']} has no {BUDGET_MODE_COLUMN} value, so its cell of the map "
                           "cannot be named")
        named = [(f, v) for f, v in key if f != BUDGET_CAP_KEY] + [(BUDGET_MODE_COLUMN, mode)]
        factor = _IDLE_FACTOR_PART.search(str(r["workload_id"]))
        if factor:
            named.append((IDLE_FACTOR_KEY, factor.group(1)))
        if mode != BUDGET_REFERENCE_MODE:
            cap = number(dict(key).get(BUDGET_CAP_KEY))
            ref = refs.get((k, str(r["workload_sha"])))
            peak = number(ref.get(BUDGET_PEAK_COLUMN)) if ref else None
            if ref is None or peak is None or cap is None:
                raise ComparableError(
                    f"{exp}: run {r['run_id']} ({mode}): " + (
                        f"no reference row ({BUDGET_MODE_COLUMN} {BUDGET_REFERENCE_MODE}) of its launch and fleet file"
                        if ref is None else f"the reference {ref['run_id']} has no {BUDGET_PEAK_COLUMN} value"
                        if peak is None else f"no {BUDGET_CAP_KEY[2:]} in cell_extra") + ", so its budget cannot be named")
            share = [p for p in percents if int(peak * p / 100.0) == int(cap)]
            if len(share) != 1:
                raise ComparableError(
                    f"{exp}: run {r['run_id']} ({mode}): its cap of {cap:g} MiB is none of "
                    f"{', '.join(f'{p}% ({int(peak * p / 100.0)} MiB)' for p in percents)} of the peak of the reference "
                    f"{ref['run_id']} ({peak:g} MiB)")
            named.append((BUDGET_KEY, str(share[0])))
            why = _tree_and_tuned_failure(r, mode, cap)
            if why:
                r[failures.BUILD_FAILURE_KEY] = list(r.get(failures.BUILD_FAILURE_KEY, ())) + why  # type: ignore[call-overload]
        new_key = tuple(named)
        cell = out.setdefault(new_key, Cell(exp, new_key))
        if k in cell.runs:
            cell.twins.setdefault(k, []).append(r)
        else:
            cell.runs[k] = r
    return [out[key] for key in sorted(out)]


TUNED_MODE, TUNED_APPLIED_COLUMN, TUNED_HIGH_COLUMN = "swap_tuned", "tuned_applied", "tuned_memory_high"
TUNED_HIGH_PCT = 95  # memory.high of a tuned cell: this share of the cap in whole MiB, as bytes
# The column that only a row of the fleet runtime from the answer-signal fix on has, in every
# mode (empty outside the tuned mode). A row without it is a row of an earlier tree.
TREE_MARK_COLUMN = TUNED_HIGH_COLUMN


def tuned_memory_high_bytes(cap_mb: float) -> int:
    """What ``memory.high`` of a tuned cell must be: 95% of the cap, in whole MiB, as bytes."""
    return int(int(cap_mb) * TUNED_HIGH_PCT / 100.0) * 1024 * 1024


def _tree_and_tuned_failure(row: dict[str, object], mode: str, cap: float) -> list[str]:
    """Why a map row of a mode with a budget does not count, by the tree that wrote it and by the tuned setting.

    - An agent-aware row counts only from the tree with the answer-signal
      fix. That tree gives every row the column ``tuned_memory_high``, so a
      row without the column is a row of an earlier tree.
    - A tuned row counts only with ``tuned_applied`` 1 and with
      ``tuned_memory_high`` equal to 95% of the row's cap in whole MiB, as
      bytes. The run script's own rules (the restore at the end) are not in
      the row.
    """
    why = []
    if mode in failures.ASWAP_MODES and TREE_MARK_COLUMN not in row:
        why.append(f"a row of the mode {mode} with no column {TREE_MARK_COLUMN}: it comes from a tree before the "
                   "answer-signal fix, and an agent-aware row counts only from that fix on")
    if mode == TUNED_MODE:
        applied, high, want = number(row.get(TUNED_APPLIED_COLUMN)), number(row.get(TUNED_HIGH_COLUMN)), tuned_memory_high_bytes(cap)
        if applied != 1:
            why.append(f"{TUNED_APPLIED_COLUMN}={'no value' if applied is None else format(applied, 'g')} in a row of "
                       f"the mode {mode}: the tuned setting was not applied")
        if high != want:
            why.append(f"{TUNED_HIGH_COLUMN}={'no value' if high is None else format(high, '.0f')}, and {TUNED_HIGH_PCT}% of "
                       f"the cap of {cap:g} MiB in whole MiB is {want} bytes")
    return why


def _check_one_tree(exp: str, cells: list[Cell]) -> None:
    """Stop an experiment whose rows of the fleet runtime come from two trees.

    The mark is the column ``tuned_memory_high``: the tree with the
    answer-signal fix writes it into every row, and an earlier tree into
    none. Rows with and rows without it must not stand in one table.
    """
    rows = [r for c in cells for rs in [list(c.runs.values())] + list(c.twins.values()) for r in rs if TUNED_APPLIED_COLUMN in r]
    with_mark = [r for r in rows if TREE_MARK_COLUMN in r]
    if with_mark and len(with_mark) != len(rows):
        old = sorted({str(r["_file"]) for r in rows if TREE_MARK_COLUMN not in r})
        new = sorted({str(r["_file"]) for r in with_mark})
        raise ComparableError(
            f"{exp}: ROWS OF TWO TREES: {len(with_mark)} row(s) of the fleet runtime have the column {TREE_MARK_COLUMN} "
            f"({', '.join(new[:3])}) and {len(rows) - len(with_mark)} have not ({', '.join(old[:3])}). Rows of the tree "
            "before the answer-signal fix and rows of the tree with it do not go into one table")


HORIZON_COLUMN, SEND_LATE_COLUMN = "horizon_ms", "send_late_p99_ms"
KV_MEMORY_GIB_COLUMN = "kv_memory_log_gib"  # the KV memory of the GPU as the server's log names it
SEND_LATE_SHARE = 0.10  # the plan's proposal: a caveat above this share of the reference's median command time
# The metrics that the slowdown step gives a run. An entry builds those that its metrics name.
SLOWDOWN_PART_METRIC = {"admission": "slowdown_admission_part", "wake": "slowdown_wake_part"}
# The wake part of an agent-aware mode, split by the two waits that the fleet runtime's row has
# as sums over the run, each of them inside the wake times: the wait of a command for the rest
# of a read-back, and the wait of an answer for a turn-end reclaim. The third is what is left.
WAKE_WAIT_METRIC = {"aswap_wait_ms": "slowdown_wake_readback_part", "turn_end_wait_ms": "slowdown_wake_turn_end_part"}
WAKE_OTHER_METRIC = "slowdown_wake_other_part"
SLOWDOWN_METRICS = ("slowdown_p50", "slowdown_p95", "slowdown_rest_p50", "slowdown_rest_p95", "slowdown_of_sums",
                    "slowdown_rest_part", *SLOWDOWN_PART_METRIC.values(), *WAKE_WAIT_METRIC.values(), WAKE_OTHER_METRIC)
LEASE_METRICS = ("lease_wait_p50_ms", "lease_wait_p95_ms")


def _slowdowns(out: NewResult, exp: str, spec: dict, cells: list[Cell], results_dir: Path | str) -> None:
    """Give each run its next-command slowdown against the reference run of its launch and fleet file (``slowdown``).

    The reference of a run is the run of the entry's reference cell with the
    same block, seed and ``workload_sha``. The commands of both come from
    ``commands.csv`` beside the row's file, by run id. In this order:

    1. The commands that start at or after the horizon are dropped, in the
       cell and in the reference. The horizon is the row's ``horizon_ms``;
       a row without one drops nothing. No other value of a horizon is read.
    2. The lease wait of each tool's first command is taken apart, as its
       p50 and p95 over the run (``lease_wait_p50_ms``, ``_p95_ms``), for
       the reference too. It stays inside the command's time.
    3. ``slowdown.split`` pairs the commands. A run with fewer than 90% of
       the reference's commands in a pair is void, and so is a run with a
       failed command: both fail the run, with the reason.
    4. The part that is taken off the slowdown is the admission wait where
       the commands have that column, and the wake where they have not. The
       wake holds the wait at admission and the restore together. A run has
       a value for the part that its file holds, and none for the other.

    A cell gets one caveat line when the ``send_late_p99_ms`` of a run is
    above 10% of the median command time of its reference: the harness's
    own lateness is then as large as the effect.
    """
    from . import slowdown as sd
    from .loaders import read_commands

    want = spec["slowdown"]["reference"]
    refs: dict[tuple, dict[str, object]] = {}
    for c in cells:
        if _matches(c, want):
            for k, r in c.runs.items():
                refs.setdefault((k, str(r["workload_sha"])), r)
    files: dict[Path, dict[str, list[dict]]] = {}

    def window(row: dict[str, object]) -> tuple[list[dict], int]:
        rel = Path(str(row["_file"])).relative_to("results").parent / "commands.csv"
        path = Path(results_dir) / rel
        if path not in files:
            if not path.is_file():
                raise RowError(f"{exp}: the slowdown needs the commands of each run, and results/{rel.as_posix()} "
                               "does not exist")
            files[path] = {}
            for cmd in read_commands(path):
                files[path].setdefault(str(cmd["run_id"]), []).append(cmd)
        cmds = files[path].get(str(row["run_id"]), [])
        horizon = number(row.get(HORIZON_COLUMN))
        return sd.before_horizon(cmds, horizon) if horizon is not None else (cmds, 0)

    def no_value(row: dict[str, object], metrics) -> None:
        row[failures.NO_EVENT_KEY] = set(row.get(failures.NO_EVENT_KEY, ())) | set(metrics)  # type: ignore[call-overload]

    def fail(row: dict[str, object], text: str) -> None:
        row[failures.BUILD_FAILURE_KEY] = list(row.get(failures.BUILD_FAILURE_KEY, ())) + [text]  # type: ignore[call-overload]
        no_value(row, SLOWDOWN_METRICS + LEASE_METRICS)

    parts: dict[str, int] = {}
    split_runs = 0
    for c in cells:
        label = "".join(cell_tokens(c, spec["factors"])) or "the cell"
        is_ref = _matches(c, want)
        dropped, late, unsplit = [], [], []
        for k in sorted(c.runs):
            row = c.runs[k]
            # In an agent-aware mode the wake time can hold a wait from before the tool's arrival
            # (the read-back at the turn's end), so start - arrival - wake is not the lease wait
            # there, and the run gets none. The send lateness and the wake are never added: one
            # wait can be in both.
            agent_aware = str(row.get(BUDGET_MODE_COLUMN) or "").strip() in failures.ASWAP_MODES
            try:
                cmds, n_dropped = window(row)
                waits = [] if agent_aware else sorted(sd.lease_waits(cmds).values())
                if waits:
                    row[LEASE_METRICS[0]], row[LEASE_METRICS[1]] = sd.percentile(waits, 0.50), sd.percentile(waits, 0.95)
                else:
                    no_value(row, LEASE_METRICS)
                if n_dropped:
                    dropped.append(f"{row['run_id']} ({n_dropped})")
                if is_ref:
                    no_value(row, SLOWDOWN_METRICS)
                    continue
                ref = refs.get((k, str(row["workload_sha"])))
                if ref is None:
                    fail(row, "no reference run of its launch and fleet file "
                              f"({', '.join(f'{f} {v}' for f, v in want.items())}), so it has no slowdown")
                    continue
                ref_cmds, _ = window(ref)
                s = sd.split(cmds, ref_cmds)
            except sd.SlowdownError as e:
                fail(row, f"no slowdown: {e}")
                continue
            row.update(slowdown_p50=s.p50, slowdown_p95=s.p95, slowdown_rest_p50=s.rest_p50,
                       slowdown_rest_p95=s.rest_p95, slowdown_of_sums=s.of_sums, slowdown_rest_part=s.rest_part)
            row[SLOWDOWN_PART_METRIC[s.part]] = s.wait_part
            no_value(row, [m for p, m in SLOWDOWN_PART_METRIC.items() if p != s.part])
            parts[s.part] = parts.get(s.part, 0) + 1
            # The wake part, split by the two wait columns of the row. A row that lacks one of
            # them (every mode that is not agent-aware) gets no split. The columns are sums
            # over the whole run, so a row whose two sums are above the wake time of its
            # pairs gets none either, with a line.
            inside = [number(row.get(column)) for column in WAKE_WAIT_METRIC]
            wake_ms = s.wait_part * s.reference_ms
            if s.part != "wake" or None in inside or min(inside) < 0:  # type: ignore[type-var]
                no_value(row, [*WAKE_WAIT_METRIC.values(), WAKE_OTHER_METRIC])
            elif math.fsum(inside) > wake_ms + 1e-6:  # type: ignore[arg-type]
                no_value(row, [*WAKE_WAIT_METRIC.values(), WAKE_OTHER_METRIC])
                unsplit.append(f"{row['run_id']} ({' + '.join(f'{x:g}' for x in inside)} ms against {wake_ms:g} ms)")
            else:
                for metric, x in zip(WAKE_WAIT_METRIC.values(), inside):
                    row[metric] = x / s.reference_ms  # type: ignore[operator]
                row[WAKE_OTHER_METRIC] = (wake_ms - math.fsum(inside)) / s.reference_ms  # type: ignore[arg-type]
                split_runs += 1
            sent_late = number(row.get(SEND_LATE_COLUMN))
            times = [cmd[sd.SINCE_COLUMN] for cmd in ref_cmds if cmd.get("op") not in sd.NOT_A_COMMAND]
            median = sd.percentile(times, 0.50)
            if sent_late is not None and sent_late > SEND_LATE_SHARE * median:
                late.append(f"{row['run_id']} ({sent_late:g} ms against a median of {median:g} ms)")
        if unsplit:
            out.notes.append(f"{exp} {label}: WAKE PART NOT SPLIT in {len(unsplit)} of {len(c.runs)} run(s): the row's "
                             f"two waits ({' + '.join(WAKE_WAIT_METRIC)}) are sums over the whole run, and they are "
                             "above the wake time of the run's paired commands: " + ", ".join(unsplit))
        if dropped:
            out.notes.append(f"{exp} {label}: COMMANDS PAST THE HORIZON in {len(dropped)} of {len(c.runs)} run(s), "
                             "dropped before a pair is made (run and count): " + ", ".join(dropped))
        if late:
            out.notes.append(f"{exp} {label}: SEND LATENESS ABOVE {SEND_LATE_SHARE:.0%} of the reference's median "
                             f"command time in {len(late)} of {len(c.runs)} run(s): the harness's own lateness is as "
                             "large as an effect of this size. " + ", ".join(late))
    if parts:
        said = {"wake": "the wake before the command, which holds the wait at admission and the restore together",
                "admission": "the admission wait"}
        out.notes.append(f"{exp}: the slowdown of a run is against the reference run of its launch and fleet file, "
                         "command by command. The part that is taken off it: "
                         + "; ".join(f"{said[p]} in {n} run(s)" for p, n in sorted(parts.items()))
                         + ". The lease wait of a tool's first command is reported apart and stays in the command's time")
    if split_runs:
        out.notes.append(f"{exp}: the wake part of {split_runs} run(s) is split by the two wait columns of the row: "
                         "the wait of a command for the rest of a read-back (aswap_wait_ms), the wait of an answer "
                         "for a turn-end reclaim (turn_end_wait_ms), and what is left of the wake. The two columns "
                         "are sums over the whole run: where commands were dropped past the horizon or had no "
                         "pair, the two shares can hold waits of those commands and are upper values")


FILE_IDLE_METRIC = "FileIdlePerActive"  # the name says that the value is the fleet file's, not a measured one


def _file_idle(out: NewResult, exp: str, spec: dict, cells: list[Cell],
               demand: dict[tuple[str, str], dict[str, float | None]] | None) -> None:
    """The idle agents for each active one of the fleet files that an entry's runs used (``file_idle``).

    No row column holds this: it is a property of the fleet file. The value
    of a file is (agents - active) / active, with ``active`` the mean count
    of agents in an LLM call or a tool at one time, as the workload line's
    command ``benchmarks.trace_replay.demand`` gives it from the file's own
    call times. The build takes that command's JSON output as an input (the
    option ``--fleet-demand``), and finds a row's file by its
    ``workload_id`` and ``workload_sha``.

    The macros are the mean, the smallest and the largest value over the
    files of each idle factor, and the smallest and the largest over all
    files of the entry. With no input, or when the input lacks the file of
    one run or its active count, the entry has none of these macros, and
    one line of the report says why: a number over a part of the files
    would not be the entry's.
    """
    if demand is None:
        out.notes.append(f"{exp}: NO FLEET DEMAND INPUT (the option --fleet-demand), so the idle agents for each "
                         "active one of the fleet files have no macro")
        return
    used = [(c, r) for c in cells for _, r in sorted(c.runs.items())]
    by_file: dict[tuple[str, str], float] = {}
    lacking: list[str] = []
    for _, r in used:
        key = (str(r["workload_id"]), str(r["workload_sha"]))
        if key in by_file:
            continue
        entry = demand.get(key)
        active = entry["active_mean"] if entry else None
        if entry is None or active is None or active <= 0:
            text = f"{key[0]} ({key[1]}): " + ("not in the input" if entry is None else "no active count")
            if text not in lacking:
                lacking.append(text)
            continue
        by_file[key] = (entry["agents"] - active) / active  # type: ignore[operator]
    if lacking or not by_file:
        out.notes.append(f"{exp}: THE FLEET DEMAND INPUT LACKS {len(lacking)} FILE(S) of the entry's runs, so the idle "
                         "agents for each active one have no macro: " + "; ".join(lacking[:6])
                         + (" and more" if len(lacking) > 6 else ""))
        return
    area = spec.get("area") or naming.HARNESS_AREA[str(used[0][1]["harness"])]
    whole = [spec["token"]] if spec.get("token") else []

    def put(tokens: list[str], statistic: str, value: float, rows: list[dict[str, object]], n: int) -> None:
        _put(out, Macro(naming.macro_name(area, tokens, FILE_IDLE_METRIC, statistic), naming.fmt_value(value, 2),
                        _rows_src(rows), exp, tuple(spec.get("claims", ())), "NEW"),
             cell="".join(tokens), metric="file_idle_per_active", statistic=statistic or "mean", value=value, n=n)

    groups: dict[str, dict[tuple[str, str], list[dict[str, object]]]] = {}
    for c, r in used:
        factor = dict(c.key).get(IDLE_FACTOR_KEY)
        if factor is not None:
            groups.setdefault(factor, {}).setdefault((str(r["workload_id"]), str(r["workload_sha"])), []).append(r)
    for factor, files in sorted(groups.items(), key=lambda item: float(item[0])):
        values = [by_file[key] for key in sorted(files)]
        rows = [rs[0] for _, rs in sorted(files.items())]
        tokens = whole + [naming.factor_token(IDLE_FACTOR_KEY, factor)]
        put(tokens, "", math.fsum(values) / len(values), rows, len(values))
        put(tokens, "Min", min(values), rows, len(values))
        put(tokens, "Max", max(values), rows, len(values))
    first = {key: r for _, r in used for key in [(str(r["workload_id"]), str(r["workload_sha"]))]}
    rows = [first[key] for key in sorted(by_file)]
    put(whole, "Min", min(by_file.values()), rows, len(by_file))
    put(whole, "Max", max(by_file.values()), rows, len(by_file))
    out.notes.append(f"{exp}: the idle agents for each active one are those of the {len(by_file)} fleet file(s) of the "
                     "entry's runs, from the file's own call times: (agents - active) / active. They are not measured "
                     "in a run")


PART_KEY = "x_part"


def _workload_parts(exp: str, parts: dict[str, str], cells: list[Cell]) -> list[Cell]:
    """The cells of an entry whose parts differ in the fleet file alone: each row under its part (``workload_parts``).

    The plan's lines of such an experiment name the same cells of the server
    on two families of fleet files (the sessions that fit; idle factor 10).
    No row column names the family: the fleet file's id does. Each part has
    a pattern, and a row belongs to the part whose pattern its
    ``workload_id`` holds. A row whose id holds no pattern, or two, stops
    the experiment and is named.
    """
    made: dict[tuple, Cell] = {}
    for c in cells:
        for k in sorted(set(c.runs) | set(c.twins)):
            for r in ([c.runs[k]] if k in c.runs else []) + list(c.twins.get(k, [])):
                hits = [name for name, pattern in parts.items() if re.search(pattern, str(r["workload_id"]))]
                if len(hits) != 1:
                    raise RowError(f"{exp}: run {r['run_id']}: the workload id {r['workload_id']} "
                                   + ("is of no part of the experiment" if not hits else f"is of the parts {hits}")
                                   + f" ({', '.join(f'{n}: {p}' for n, p in parts.items())})")
                key = tuple([(f, v) for f, v in c.key if f != PART_KEY] + [(PART_KEY, hits[0])])
                cell = made.setdefault(key, Cell(exp, key))
                if k in cell.runs:
                    cell.twins.setdefault(k, []).append(r)
                else:
                    cell.runs[k] = r
    return [made[key] for key in sorted(made)]


ONE_HOST_CELL_KEY = "x_cell"
# What a harness row takes from the script's row of its call. The exit code is not among them:
# no rule of the build reads it.
ONE_HOST_COPIED = ("gate_closed_share_pct", "gate_samples", "gate_observed_s", "gate_longest_closed_ms",
                   "cpu_tier_binds", "held_fleet", "not_held_because", "attempt", "kv_memory_log_gib")
GATE_SHARE_COLUMN = "gate_closed_share_pct"
ONE_HOST_ORDER_COLUMN = "c_before_a"  # 1 in the script's row: cell C of the seed ran before cell A
ONE_HOST_TAG_COLUMN = "run_tag"  # the tag of one call of the lane: in the script's row, and at the end of the harness file's name
ONE_HOST_FLAG = "LevelConfirmed"  # <cell>LevelConfirmed: 1 when the server's log confirmed the cell's level and KV memory
ONE_HOST_ORDER_CELLS = ("A", "C")  # the two cells that change places
BUDGET_BINDS_SHARE = 0.90  # a sandbox budget binds when the peak is at least this share of the cap, or a wake waited


def _one_host_cells(out: NewResult, exp: str, spec: dict, cells: list[Cell], results_dir: Path | str) -> list[Cell]:
    """The cells of the one-host run: each harness row under the cell that the script's rows file names (``one_host``).

    The harness's row does not name its cell, and its cap differs by seed
    (the budgets come from the peak of the seed's cell J). The script's rows
    file beside it names, for each call, the harness's file, the cell, the
    attempt and the script's verdict. This step gives each row the key
    ``cell`` and takes the cap out of the key. Then it holds each row
    against its cell, and every reason below fails the run:

    - The script's verdict (``held_fleet``) is not 1. A call that the clock
      cut is among them: the script writes it as not held, whatever the
      harness's row says. Where a later attempt of the same seed and cell
      held, the earlier attempts leave the build with a line in the report.
    - The row's ``sandbox_mode``, ``evict`` or ``sched`` is not the cell's,
      or its ``evict`` is not the one that the script asked for. The script
      holds the fleet file's hash and the sandbox mode against the cell,
      and not the other two. The script's own ``sched`` is not compared: it
      is the lane's word (``priority``), and the row has the harness's.

    The reason of a run that did not hold is printed as the script's row has
    it (``not_held_because``). The rows file has no column that tells a cut
    at the time limit from a cut at the hard end, and the build reads none.
    Each row also takes the order of its seed's cells from the script's row
    (``c_before_a``); a row without it stops the entry.
    - A cell with no gate has a value in the gate's share.
    - A cell whose budget must bind: the sandbox peak is under 90% of the
      cap and no wake waited at admission. The report says which one held.

    The exit code of a call is never read.
    """
    from .loaders import ONE_HOST_FILE_COLUMN, read_one_host_rows

    plan = spec["one_host"]["cells"]
    script: dict[Path, dict[str, dict[str, str]]] = {}
    rows = [(c.key, k, r) for c in cells for k in sorted(set(c.runs) | set(c.twins))
            for r in ([c.runs[k]] if k in c.runs else []) + list(c.twins.get(k, []))]
    named: list[tuple[tuple, tuple, dict[str, object], dict[str, str]]] = []
    for key, k, r in rows:
        rel = Path(str(r["_file"])).relative_to("results")
        folder = Path(results_dir) / rel.parent
        if folder not in script:
            script[folder] = read_one_host_rows(folder)
        mine = script[folder].get(rel.name)
        if mine is None:
            raise RowError(f"{exp}: run {r['run_id']} ({r['_file']}): no row of a one-host rows file beside it names "
                           f"the file in {ONE_HOST_FILE_COLUMN}, so its cell is not known")
        name = (mine.get("cell") or "").strip()
        if name not in plan:
            raise RowError(f"{exp}: run {r['run_id']}: the script's row names the cell {name!r}, which the config's "
                           f"one_host cells do not hold ({', '.join(plan)})")
        tag = (mine.get(ONE_HOST_TAG_COLUMN) or "").strip()
        if tag and not rel.name.endswith(f"_{tag}.csv"):
            raise RowError(f"{exp}: run {r['run_id']}: the script's row of cell {name} has the {ONE_HOST_TAG_COLUMN} {tag}, "
                           f"and the harness's file that it names is {rel.name}: the two are not of one call")
        named.append((key, k, r, mine))
    # A row of the script that names a harness file with no row in it. If the script says that
    # the cell held, a file is lost, and the entry stops. If it says "not held", the harness
    # stopped before the fleet (a server that named another level than the cell's): the cell
    # did not run on that seed, and the config lists it as absent with the script's reason.
    read = {Path(str(r["_file"])).name for _, _, r, _ in named}
    for folder in sorted(script):
        for file, mine in sorted(script[folder].items()):
            if file in read:
                continue
            where = f"cell {(mine.get('cell') or '').strip() or '?'}, seed {mine.get('seed', '?')}, attempt {mine.get('attempt', '?')}"
            if (mine.get("held_fleet") or "").strip() == "1":
                raise RowError(f"{exp}: HARNESS FILE MISSING: {where}: the script's row says that the cell held its fleet "
                               f"and names {file} in {ONE_HOST_FILE_COLUMN}, and no row of that file is under "
                               f"results/runs/{exp}. The server's facts of the cell are in that file")
            out.notes.append(f"{exp}: NO ROW OF THE HARNESS: {where}: the script's row says not held "
                             f"({mine.get('not_held_because', '') or 'no reason given'}) and its file {file} has no row. "
                             "If no other attempt of the seed and cell has a row, the cell did not run on that seed: "
                             "list it in the config as absent (absent_cells, or not_run for a cell with no row at all) "
                             "with this reason")
    held = {(k, mine["cell"]) for _, k, _, mine in named if (mine.get("held_fleet") or "").strip() == "1"}
    made: dict[tuple, Cell] = {}
    for key, k, r, mine in named:
        name = mine["cell"].strip()
        is_held = (mine.get("held_fleet") or "").strip() == "1"
        if not is_held and (k, mine["cell"]) in held:
            out.notes.append(f"{exp} {name}: run {r['run_id']} (attempt {mine.get('attempt', '')}) did not hold its "
                             f"fleet ({mine.get('not_held_because', '')}), and a later attempt of the seed and cell "
                             "held: the run that held counts, and this one is in no number")
            continue
        for column in ONE_HOST_COPIED:
            if column not in r or r[column] in (None, ""):
                r[column] = mine.get(column, "")
        why: list[str] = [str(x) for x in r.get(failures.BUILD_FAILURE_KEY, ())]  # type: ignore[union-attr]
        if not is_held:
            why.append(f"the cell did not hold its fleet, by the script's verdict (held_fleet={mine.get('held_fleet', '')!r}: "
                       f"{mine.get('not_held_because', '') or 'no reason given'})")
        want = plan[name]
        mode = str(r.get(BUDGET_MODE_COLUMN) or "").strip()
        if mode != want["sandbox_mode"]:
            why.append(f"{BUDGET_MODE_COLUMN}={mode or 'empty'}, and cell {name} runs {want['sandbox_mode']}")
        asked = (mine.get("evict") or "").strip()
        if asked and str(r["evict"]) != asked:
            why.append(f"evict={r['evict']}, and the script asked for {asked}")
        for column in ("evict", "sched"):  # the script's verdict does not hold these two against the cell
            if str(r.get(column) or "").strip() != want[column]:
                why.append(f"{column}={str(r.get(column) or '').strip() or 'empty'}, and cell {name} runs {want[column]}")
        order = (mine.get(ONE_HOST_ORDER_COLUMN) or "").strip()
        if order not in ("0", "1"):
            raise RowError(f"{exp}: run {r['run_id']}: the script's row of cell {name} has {ONE_HOST_ORDER_COLUMN}="
                           f"{order or 'empty'}, so the order of the seed's cells is not known (1: cell C ran before "
                           "cell A; 0: A before C)")
        r[ONE_HOST_ORDER_COLUMN] = int(order)
        share = number(r.get(GATE_SHARE_COLUMN))
        if not want.get("gate", True) and share is not None:
            why.append(f"{GATE_SHARE_COLUMN}={share:g} in cell {name}, which has no gate")
        if want.get("budget_binds"):
            cap, peak = number(dict(key).get(BUDGET_CAP_KEY)), number(r.get(BUDGET_PEAK_COLUMN))
            waits = number(r.get("admit_waits"))
            by_peak = cap is not None and peak is not None and peak >= BUDGET_BINDS_SHARE * cap
            by_wait = waits is not None and waits > 0
            if by_peak or by_wait:
                out.notes.append(
                    f"{exp} {name}: run {r['run_id']}: the sandbox budget binds: " + " and ".join(
                        ([f"the peak of {peak:g} MiB is at least {BUDGET_BINDS_SHARE:.0%} of the cap of {cap:g} MiB"]
                         if by_peak else []) + ([f"{waits:g} wake(s) waited at admission"] if by_wait else [])))
            else:
                why.append(f"the sandbox budget did not bind in cell {name}: the peak "
                           f"({'no value' if peak is None else format(peak, 'g')} MiB) is under "
                           f"{BUDGET_BINDS_SHARE:.0%} of the cap ({'no value' if cap is None else format(cap, 'g')} MiB), "
                           f"and admit_waits is {'no value' if waits is None else format(waits, 'g')}")
        if why:
            r[failures.BUILD_FAILURE_KEY] = why
        new_key = tuple([(f, v) for f, v in key if f not in (BUDGET_CAP_KEY, ONE_HOST_CELL_KEY)]
                        + [(ONE_HOST_CELL_KEY, name)])
        cell = made.setdefault(new_key, Cell(exp, new_key))
        if k in cell.runs:
            cell.twins.setdefault(k, []).append(r)
        else:
            cell.runs[k] = r
    return [made[key] for key in sorted(made)]


def _one_host_flags(out: NewResult, st: _Experiment, cells: list[Cell]) -> None:
    """One flag for each cell of the one-host run: did the server's side confirm what the cell asked for?

    ``<cell>LevelConfirmed`` is 1 when every run that counts for the cell has
    ``evict_source`` ``server`` and ``kv_memory_ok`` 1 in the harness's own
    row, and, in a cell of the eviction plugin, an access log with bytes in
    it. It is 0 if not (also for a cell with no run that counts). The cell's
    values print in both cases: the paper puts a mark on a cell with 0
    ("level as launched, not confirmed from the server's log").
    """
    exp, spec = st.exp, st.spec
    for cell in cells:
        rows = [cell.runs[k] for k in sorted(cell.runs)]
        def confirmed(r: dict[str, object]) -> bool:
            # A cell of the eviction plugin writes an access log, and the server's side names its level
            # in that log's side file. A cell of the server's own LRU writes none, and that is right.
            plugin = str(r.get("evict") or "") not in failures.STOCK_ORDERS
            log = number(r.get(failures.ACCESS_LOG_BYTES))
            return (str(r.get("evict_source") or "").strip() == "server" and number(r.get(failures.KV_MEMORY_OK)) == 1
                    and (not plugin or (log is not None and log > 0)))

        good = [r for r in rows if confirmed(r)]
        flag = int(bool(rows) and len(good) == len(rows))
        toks = st.tokens[cell.key]
        shown = rows or [cell.failed[k] for k in sorted(cell.failed)] or [cell.left_out[k] for k in sorted(cell.left_out)]
        _put(out, Macro(st.claim(naming.macro_name(st.area_of[cell.key], toks, ONE_HOST_FLAG), ONE_HOST_FLAG), str(flag),
                        _rows_src(shown), exp, tuple(spec.get("claims", ())), "NEW"),
             cell="".join(toks), metric=ONE_HOST_FLAG, statistic="flag", value=flag, n=len(rows))
        if rows and not flag:
            out.notes.append(f"{exp} {''.join(toks)}: LEVEL NOT CONFIRMED in {len(rows) - len(good)} of {len(rows)} run(s): "
                             "evict_source is not server, kv_memory_ok is not 1, or a cell of the eviction plugin has "
                             "no access log. The cell's values print, and "
                             f"{ONE_HOST_FLAG} is 0")


def _one_host_order(out: NewResult, st: _Experiment, cells: list[Cell]) -> None:
    """The order of each seed's cells in the one-host run: one macro, and the lines of C against A.

    ``SeedsCFirst`` is the count of seeds, among those with a run that
    counts, whose cell C ran before cell A (``c_before_a`` is 1 in the
    script's rows). A seed whose runs name two orders stops the entry.

    For each metric that cells A and C both have, the report gives C
    against A on all seeds that both cells hold, and beside it on the seeds
    of each order, so that a reader sees whether the order moves the value:
    the geometric mean of C over A for a log-scale metric, the mean of C
    minus A for a linear one. No macro is made from these lines.
    """
    exp, spec = st.exp, st.spec
    order: dict[tuple[int, str], set[int]] = {}
    rows: list[dict[str, object]] = []
    for cell in cells:
        for k in sorted(cell.runs):
            order.setdefault(seed_of(k), set()).add(int(cell.runs[k][ONE_HOST_ORDER_COLUMN]))  # type: ignore[call-overload]
            rows.append(cell.runs[k])
    two = sorted(s[0] for s, seen in order.items() if len(seen) > 1)
    if two:
        raise RowError(f"{exp}: the runs of seed(s) {', '.join(map(str, two))} name two orders of the cells A and C "
                       f"({ONE_HOST_ORDER_COLUMN} 0 and 1), so the order of the seed is not known")
    if not rows:
        return
    c_first = sorted(s for s, seen in order.items() if seen == {1})
    a_first = sorted(s for s in order if s not in c_first)
    whole = [spec["token"]] if spec.get("token") else []
    area = spec.get("area") or naming.HARNESS_AREA[str(rows[0]["harness"])]
    _put(out, Macro(naming.macro_name(area, whole, "SeedsCFirst"), str(len(c_first)), _rows_src(rows), exp,
                    tuple(spec.get("claims", ())), "NEW"),
         cell="".join(whole), metric="SeedsCFirst", statistic="count", value=len(c_first), n=len(order))

    def seeds(reps: list[tuple[int, str]]) -> str:
        return ", ".join(str(s[0]) for s in reps) or "none"

    out.notes.append(f"{exp}: ORDER OF THE CELLS: cell C ran before cell A on {len(c_first)} of {len(order)} seed(s) "
                     f"with a run that counts (seeds {seeds(c_first)}), and A before C on the others "
                     f"(seeds {seeds(a_first)})")
    named = {dict(cell.key).get(ONE_HOST_CELL_KEY): cell for cell in cells}
    a, c = (named.get(name) for name in ONE_HOST_ORDER_CELLS)
    if a is None or c is None:
        return
    for metric, mspec in spec["metrics"].items():
        scale = mspec["scale"]
        of_a, of_c = replicate_values(a.values(metric), scale), replicate_values(c.values(metric), scale)
        both = sorted(set(of_a) & set(of_c))
        if not both:
            continue

        def value(reps: list[tuple[int, str]]) -> str:
            if not reps:
                return "no value (no seed)"
            if scale == "log":
                x = math.exp(stats.mean([math.log(of_c[s] / of_a[s]) for s in reps]))
            else:
                x = stats.mean([of_c[s] - of_a[s] for s in reps])
            return f"{x:.4g} ({len(reps)} seed(s): {seeds(reps)})"

        what = "C over A (geometric mean)" if scale == "log" else "C minus A (mean)"
        out.notes.append(f"{exp} C AGAINST A BY ORDER, {metric}, {what}: all seeds {value(both)}; "
                         f"C first {value([s for s in both if s in c_first])}; "
                         f"A first {value([s for s in both if s in a_first])}")


KV_GAP_COUNTS = (("KvRequests", "refs"), ("KvLiveMisses", "live_misses"), ("KvReferenceMisses", "reference_misses"),
                 ("MissGapBlocks", "gap_blocks"), ("MissGapTokens", "gap_tokens"), ("MissGapBytes", "gap_bytes"))
MISS_GAP, MISS_GAP_CLOSED = "MissGap", "MissGapClosedPct"  # <cell>MissGapSeeds, <cell>MissGapClosedPct
MISS_GAP_PER_THOUSAND = "MissGapPerThousand"  # the gap in blocks for each 1,000 requests of the run
MISS_GAP_RANGED = ("MissGapBlocks", MISS_GAP_PER_THOUSAND, MISS_GAP_CLOSED)  # these have Min and Max beside them
MISS_GAP_DECIMALS = {MISS_GAP_PER_THOUSAND: 2}  # every other miss-gap name has 1 decimal
MISS_GAP_UNEVEN = 0.02  # a pair whose request counts differ by more than this share gets a line


def _gap_tokens(spec: dict, want: dict) -> list[str]:
    """The name tokens of a planned cell, as its cell with rows gets them."""
    return ([spec["token"]] if spec.get("token") else []) + [
        naming.factor_token(f, str(want[f])) for f in spec["factors"] if want.get(f) is not None]


def _miss_gap_not_run(out: NewResult, exp: str, spec: dict, wants: list[dict], closed_only: bool = False) -> None:
    """Define the miss-gap names of planned cells that have no number, with the value ``NOTRUN`` and 0 seeds.

    ``wants``: cells of the entry's ``kv_reference``. With ``closed_only``
    the cell has its own counts, and only the share of the baseline's gap
    that it closed has no number (the baseline has none).
    """
    plan = spec["kv_reference"]
    # The source is the experiment's folder, as for every name of a cell that did not run.
    area, src, claims = spec["area"], f"results/runs/{exp}", tuple(spec.get("claims", ()))
    done = {m.name for m in out.macros}

    def define(name: str, cell: str, metric: str, statistic: str, value: str) -> None:
        if name not in done:
            done.add(name)
            out.macros.append(Macro(name, value, src, exp, claims, "NEW"))
            out.numbers.append({"macro": name, "experiment": exp, "cell": cell, "metric": metric, "statistic": statistic,
                                "printed": value, "value": value, "replicates": "0", "source": src})

    for want in wants:
        toks = _gap_tokens(spec, want)
        label = "".join(toks)
        mine = [] if closed_only else [token for token, _ in KV_GAP_COUNTS] + [MISS_GAP_PER_THOUSAND]
        for token in mine + ([] if _same_cell(want, plan["baseline"]) else [MISS_GAP_CLOSED]):
            for suffix in ("", "Min", "Max") if token in MISS_GAP_RANGED else ("",):
                define(naming.macro_name(area, toks, token, suffix), label, token, suffix or "not run", NOT_RUN)
        if not closed_only:
            define(naming.macro_name(area, toks, MISS_GAP, "Seeds"), label, MISS_GAP, "Seeds", "0")
        if not _same_cell(want, plan["baseline"]):
            define(naming.macro_name(area, toks, MISS_GAP_CLOSED, "Seeds"), label, MISS_GAP_CLOSED, "Seeds", "0")


def _miss_gap(out: NewResult, st: _Experiment, cells: list[Cell], results_dir: Path | str, stop: bool = False) -> None:
    """The miss gap to the offline reference, for the cells of the entry's ``kv_reference``.

    The numbers come from ``results/kv_reference/<experiment id>/kv_reference.csv``
    (``benchmarks/kv_reference.py``, one line for each call), joined to the
    runs that count on ``run_id``. The file's id is the row's own id.

    - A line with the status ``ok`` gives the call's numbers. ``no_operation``
      is a real zero of requests and gives no other number. Every other
      status, and a run with no line, is "no number"; the report names the
      run with its status and the file's note.
    - Each cell gets the mean over its runs of the requests for a block of
      the CPU tier (``KvRequests``), of the misses under the order that ran
      and under the reference (``KvLiveMisses``, ``KvReferenceMisses``) and
      of the gap in blocks, tokens and bytes (``MissGapBlocks``,
      ``MissGapTokens``, ``MissGapBytes``), of the gap in blocks for each
      1,000 requests of the run (``MissGapPerThousand``), and
      ``MissGapSeeds``: the seeds with an ``ok`` line. Each mean is over
      the runs that have the value. The gap in blocks and the gap for each
      1,000 requests have the smallest and the largest run beside them
      (``Min``, ``Max``).
    - ``MissGapClosedPct`` of a cell that is not the baseline: the share by
      which the cell's gap, on its own request sequence, is below the
      baseline's gap on its own sequence. A pair is one launch and seed
      that both cells have with an ``ok`` line. Each gap is taken for each
      request of its run, so a pair of runs with other request counts is
      fair; a pair whose counts differ by more than 2% gets a line. The
      value is pooled: 100 times (1 minus the sum of the cell's gaps over
      the sum of the baseline's gaps), over the pairs. It is no mean of
      ratios, so one pair with a small baseline gap does not move it.
      ``Min`` and ``Max`` are the smallest and the largest pair's share,
      and ``MissGapClosedPctSeeds`` is the count of pairs. A share below 0
      stays. A pair whose baseline gap is 0 is left out, with a line. With
      no pair left the share has no number: ``NOTRUN``, with a line.

    A cell with no ``ok`` line has no number. Its names get ``NOTRUN`` when
    the config lists the cell (``kv_reference.absent``, or ``not_run`` for a
    cell with no row). If it is not listed, the report says so, and with
    ``stop`` (the command line sets it) the experiment stops. A listed cell
    that has an ``ok`` line stops the experiment in every case.
    """
    from .loaders import KV_REFERENCE_DIR, KV_REFERENCE_NO_OPERATION, KV_REFERENCE_OK, read_kv_reference

    exp, spec = st.exp, st.spec
    plan, claims = spec["kv_reference"], tuple(spec.get("claims", ()))
    absent = {cell_text(w): i["reason"] for w in plan["cells"] for i in plan.get("absent", [])
              if _same_cell(w, i["cell"])}
    not_run = [i["cell"] for i in spec.get("not_run", [])]
    files: dict[str, dict[str, dict[str, str]] | None] = {}

    def line_of(row: dict[str, object]) -> dict[str, str] | None:
        folder = str(row["experiment_id"])
        if folder not in files:
            files[folder] = read_kv_reference(results_dir, folder)
            if files[folder] is None:
                out.notes.append(f"{exp}: NO REFERENCE FILE: results/{KV_REFERENCE_DIR}/{folder}/kv_reference.csv "
                                 "does not exist, so no run of this id has a miss gap")
        return (files[folder] or {}).get(str(row["run_id"]))

    def halt(text: str) -> None:
        out.notes.append(text)
        if stop:
            raise PlannedCellError(text + ". List the cell under kv_reference.absent with a reason: its miss-gap "
                                   f"names then get the value {NOT_RUN}")

    def put(area: str, toks: list[str], token: str, suffix: str, x: float, src: str, n: int) -> None:
        name = st.claim(naming.macro_name(area, toks, token, suffix), token)
        _put(out, Macro(name, naming.fmt_value(x, MISS_GAP_DECIMALS.get(token, 1)), src, exp, claims, "NEW"),
             cell="".join(toks), metric=token, statistic=suffix or ("pooled" if token == MISS_GAP_CLOSED else "mean"),
             value=x, n=n)

    gaps: dict[str, dict[tuple, float]] = {}  # cell text -> run key -> the gap for each 1,000 requests of an ok line
    requests: dict[str, dict[tuple, float]] = {}  # cell text -> run key -> the run's requests
    kept: dict[str, tuple[Cell, list[str]]] = {}
    for want in plan["cells"]:
        text = cell_text(want)
        if any(_same_cell(want, a) for a in not_run):
            continue  # no row at all: _not_run_macros defines the names
        found = [c for c in cells if _matches(c, want)]
        cell = found[0] if found else None
        toks = st.tokens[cell.key] if cell else _gap_tokens(spec, want)
        label = "".join(toks) or "the cell"
        values: dict[str, dict[tuple, float]] = {column: {} for _, column in KV_GAP_COUNTS}
        ok: list[tuple] = []
        none: list[str] = []
        for k in sorted(cell.runs) if cell else []:
            row = cell.runs[k]  # type: ignore[union-attr]
            line = line_of(row)
            status = "no line in the file" if line is None else line["status"]
            if line is not None and status == KV_REFERENCE_OK:
                ok.append(k)
                for _, column in KV_GAP_COUNTS:
                    x = number(line[column])
                    if x is not None:
                        values[column][k] = x
            elif line is not None and status == KV_REFERENCE_NO_OPERATION:
                values["refs"][k] = 0.0  # a real zero of requests, and no other number
                none.append(f"{row['run_id']} ({status}: 0 requests)")
            else:
                note = "" if line is None else line["note"].strip()
                none.append(f"{row['run_id']} ({status}{': ' + note if note else ''})")
        if none:
            out.notes.append(f"{exp} {label}: NO MISS GAP for {len(none)} of {len(cell.runs)} run(s), by the "  # type: ignore[union-attr]
                             "reference file's status: " + "; ".join(none))
        if text in absent:
            if ok:
                raise PlannedCellError(f"{exp} {label}: the config lists the cell's miss gap as absent, and "
                                       f"{len(ok)} of its runs have an ok line in the reference file. Take the "
                                       "cell off kv_reference.absent")
            _miss_gap_not_run(out, exp, spec, [want])
            out.notes.append(f"{exp} {label}: MISS GAP NOT RUN ({text}). The config lists it as absent: "
                             f"{absent[text]}. Its miss-gap names have the value {NOT_RUN}, and its count of seeds is 0")
            continue
        if not ok:
            halt(f"{exp} {label}: the cell ({text}) has no run with an ok line in the reference file, so it has "
                 "no miss gap, and the config does not list it as absent")
            continue
        assert cell is not None
        area = st.area_of[cell.key]
        # The gap of a run for each 1,000 of its own requests. An ok line has requests above 0.
        per = {k: 1000.0 * values["gap_blocks"][k] / values["refs"][k] for k in ok if values["refs"].get(k)}
        kept[text], gaps[text], requests[text] = (cell, toks), per, values["refs"]
        for token, xs in [(token, values[column]) for token, column in KV_GAP_COUNTS] + [(MISS_GAP_PER_THOUSAND, per)]:
            if not xs:
                out.notes.append(f"{exp} {label}: no line of the reference file gives {token} a value")
                continue
            src = _rows_src([cell.runs[k] for k in sorted(xs)])
            put(area, toks, token, "", stats.mean([xs[k] for k in sorted(xs)]), src, len({seed_of(k) for k in xs}))
            if token in MISS_GAP_RANGED:  # the smallest and the largest run beside the mean
                put(area, toks, token, "Min", min(xs.values()), src, len({seed_of(k) for k in xs}))
                put(area, toks, token, "Max", max(xs.values()), src, len({seed_of(k) for k in xs}))
        n = len({seed_of(k) for k in ok})
        _put(out, Macro(naming.macro_name(area, toks, MISS_GAP, "Seeds"), str(n), _rows_src([cell.runs[k] for k in ok]),
                        exp, claims, "NEW"), cell="".join(toks), metric=MISS_GAP, statistic="Seeds", value=n, n=n)
    base = next(cell_text(w) for w in plan["cells"] if _same_cell(w, plan["baseline"]))
    for want in plan["cells"]:
        text = cell_text(want)
        if text == base or text not in kept:
            continue  # the baseline, or a cell with no number of its own (its names are made above or at the end)
        cell, toks = kept[text]
        label = "".join(toks) or "the cell"
        if base not in kept:
            _miss_gap_not_run(out, exp, spec, [want], closed_only=True)
            out.notes.append(f"{exp} {label}: the baseline of the miss gap ({base}) has no number, so "
                             f"{MISS_GAP_CLOSED} has the value {NOT_RUN}")
            continue
        theirs = kept[base][0]
        pairs = sorted(set(gaps[text]) & set(gaps[base]))
        zero = [str(cell.runs[k]["run_id"]) for k in pairs if gaps[base][k] <= 0]
        if zero:
            out.notes.append(f"{exp} {label}: the baseline's gap is 0 blocks in the pair of {len(zero)} run(s), so "
                             "there is no gap to close and the pair is left out: " + ", ".join(zero))
        pairs = [k for k in pairs if gaps[base][k] > 0]
        uneven = [f"{cell.runs[k]['run_id']} ({requests[text][k]:g} requests against {requests[base][k]:g})"
                  for k in pairs if abs(requests[text][k] - requests[base][k]) > MISS_GAP_UNEVEN * requests[base][k]]
        if uneven:
            out.notes.append(f"{exp} {label}: REQUEST COUNTS DIFFER by more than {MISS_GAP_UNEVEN:.0%} in "
                             f"{len(uneven)} of {len(pairs)} pair(s) with the baseline. Each gap is taken for each "
                             "request of its own run, so the pair stays: " + ", ".join(uneven))
        if not pairs:
            _miss_gap_not_run(out, exp, spec, [want], closed_only=True)
            out.notes.append(f"{exp} {label}: NO SHARE OF THE GAP: no launch and seed has an ok line in both this "
                             f"cell and the baseline ({base}) with a baseline gap above 0, so {MISS_GAP_CLOSED} "
                             f"has no number: its value is {NOT_RUN}, and its count of seeds is 0")
            continue
        # Pooled over the pairs, and no mean of ratios: one pair with a small baseline gap does not
        # move the value. A share below 0 (a larger gap than the baseline's) stays as it is.
        x = 100.0 * (1.0 - math.fsum(gaps[text][k] for k in pairs) / math.fsum(gaps[base][k] for k in pairs))
        shares = [100.0 * (1.0 - gaps[text][k] / gaps[base][k]) for k in pairs]
        src = _rows_src([c.runs[k] for k in pairs for c in (cell, theirs)])
        area = st.area_of[cell.key]
        for suffix, value in (("", x), ("Min", min(shares)), ("Max", max(shares))):
            put(area, toks, MISS_GAP_CLOSED, suffix, value, src, len(pairs))
        _put(out, Macro(naming.macro_name(area, toks, MISS_GAP_CLOSED, "Seeds"), str(len(pairs)), src, exp, claims,
                        "NEW"), cell="".join(toks), metric=MISS_GAP_CLOSED, statistic="Seeds", value=len(pairs),
             n=len(pairs))
    out.notes.append(f"{exp}: the miss gap of a run is its misses under the order that ran minus the misses of the "
                     "offline reference on the same recorded sequence, in blocks. The reference is no bound for "
                     f"another run. {MISS_GAP_CLOSED} is the share by which the cell's gap to the offline reference, "
                     f"on its own request sequence, is below the gap of the baseline ({base}) on its own sequence: "
                     "100 x (1 - the sum of the cell's gaps over the sum of the baseline's), each gap for each "
                     "request of its run, over the pairs of one launch and seed. Min and Max are the smallest and "
                     "the largest pair. It is not the share of one sequence's gap to its optimum")


BURST_COND_COLUMNS = ("burst_cond1_growth_within_margin", "burst_cond2_margin_covers_growth",
                      "burst_cond3_fresh_size_given", "burst_cond4_margins_fit")


def _burst_rules(out: NewResult, exp: str, spec: dict, cells: list[Cell]) -> None:
    """Report lines for the cells of wakes at once, and the claim on the reserve, pair by pair.

    - A cell with the reserve off that ended with a kill is a result. Its
      burst has no whole set of wake times, so a metric with no number in
      such a row has no value there, by design.
    - The peak: ``burst_peak_mb`` is the peak of the whole run. It is printed
      beside ``burst_peak_before_mb``, the peak before the burst. Where the
      two are equal the burst did not raise the run's peak.
      ``burst_sampled_max_mb`` is never read as a peak.
    - The claim "the reserve held the cap" for a wake count is made only as
      a pair of one launch: the cell with the reserve off and the cell with
      it on, with the same wake count, block and seed. The reserve-off cell
      must have ended with a kill, or its peak reached the cap. The
      reserve-on cell must be a good cell with 0 kills in the burst,
      reserve waits above 0, and the four condition columns at 1. A pair
      whose reserve-off cell did not bind says nothing: "the reserve had
      nothing to hold". The run's own ``margin_overruns`` and
      ``admission_escapes`` stand beside each pair.
    """
    by_count: dict[str, dict[str, Cell]] = {}
    for c in cells:
        m = failures.BURST_MODE_RE.match(str(dict(c.key).get("x_mode", "")))
        if not m:
            continue
        by_count.setdefault(m.group(1), {})[m.group(2)] = c
        label = "".join(cell_tokens(c, spec["factors"])) or "the cell"
        same, peaks = 0, []
        for k in sorted(c.runs):
            row = c.runs[k]
            if m.group(2) == "nores" and str(row.get("end_cause") or "") == "oom_kill":
                lack = [name for name in spec.get("metrics", {}) if number(row.get(name)) is None]
                row[failures.NO_EVENT_KEY] = set(row.get(failures.NO_EVENT_KEY, ())) | set(lack)  # type: ignore[call-overload]
            peak, before = number(row.get("burst_peak_mb")), number(row.get("burst_peak_before_mb"))
            if peak is not None and before is not None:
                peaks.append(f"{before:g} / {peak:g}")
                same += peak == before
        if peaks:
            out.notes.append(f"{exp} {label}: the run's peak before the burst and after it, in MiB for each run: "
                             + ", ".join(peaks) + (f". In {same} of {len(peaks)} run(s) the two are equal: the burst "
                                                   "did not raise the run's peak" if same else ""))
    for count, pair in sorted(by_count.items(), key=lambda item: int(item[0])):
        if set(pair) != {"res", "nores"}:
            continue
        on, off = pair["res"], pair["nores"]
        words: dict[str, list[str]] = {}
        for k in sorted(set(on.runs) & set(off.runs)):
            r_on, r_off = on.runs[k], off.runs[k]
            beside = (f"margin_overruns {r_on.get('margin_overruns', 'no value')}, "
                      f"admission_escapes {r_on.get('admission_escapes', 'no value')}")
            peak, cap = number(r_off.get("burst_peak_mb")), number(r_off.get("memory_max_mb"))
            kills = number(r_off.get("burst_oom_kills"))
            binds = (str(r_off.get("end_cause") or "") == "oom_kill" or (kills is not None and kills > 0)
                     or (peak is not None and cap is not None and peak >= cap))
            if not binds:
                verdict = "the reserve had nothing to hold"
            else:
                lacks = failures.mode_failure(r_on)
                if number(r_on.get("burst_oom_kills")) != 0:
                    lacks.append("kills in the burst with the reserve on")
                waits = number(r_on.get("burst_reserve_waits"))
                if waits is None or waits <= 0:
                    lacks.append("no wake waited for the reserve")
                lacks += [f"{c} is not 1" for c in BURST_COND_COLUMNS if number(r_on.get(c)) != 1]
                verdict = "the reserve held the cap" if not lacks else "not shown (" + "; ".join(lacks) + ")"
            words.setdefault(verdict, []).append(f"{run_label(k)} ({beside})")
        for verdict, runs in sorted(words.items()):
            out.notes.append(f"{exp}: {count} wake(s) at once, the pair of one launch with the reserve off and on: "
                             f"{verdict.upper() if verdict.startswith('the reserve') else verdict} in {len(runs)} "
                             "pair(s). The run with the reserve on: " + ", ".join(runs))


def _matches(cell: Cell, want: dict) -> bool:
    """A cell against factor to value. A value of None (null in the config) means that the cell has no such key."""
    d = dict(cell.key)
    return all((k not in d) if v is None else d.get(k) == str(v) for k, v in want.items())


def _route_cells(new: NewRows, config: Config) -> dict[str, list[Cell]]:
    """The cells that each config entry builds: experiment id to cells (``cells_from``).

    An entry builds the rows of its own id, without the rows that another
    entry takes with ``moved``, and copies of the rows that it reads from
    another id. A copy keeps the id of its rows, so a macro's source still
    names the file that holds the row.
    """
    def row_ok(row: dict[str, object], entry: dict) -> bool:
        return all(str(row.get(c) if row.get(c) is not None else "").strip() for c in entry.get("rows_with", []))

    taken: dict[str, list[Cell]] = {}
    moved: dict[str, set[tuple]] = {}
    for exp, spec in config.experiments.items():
        for entry in spec.get("cells_from", []):
            blocks = None
            if "blocks_with" in entry:  # the launches that hold a row of one of the named cells
                blocks = {k[0] for cell in new.of(entry["from"])
                          if any(_matches(cell, want) for want in entry["blocks_with"])
                          for k in list(cell.runs) + list(cell.twins)}
            for cell in new.of(entry["from"]):
                if "cells" in entry and not any(_matches(cell, want) for want in entry["cells"]):
                    continue
                runs = {k: dict(r) for k, r in cell.runs.items()
                        if row_ok(r, entry) and (blocks is None or k[0] in blocks)}
                if not runs:
                    continue
                twins = {k: [dict(r) for r in rows] for k, rows in cell.twins.items() if k in runs}
                taken.setdefault(exp, []).append(Cell(cell.experiment_id, cell.key, runs, twins=twins))
                if entry.get("moved"):
                    moved.setdefault(entry["from"], set()).update((cell.key, k) for k in runs)
    routed: dict[str, list[Cell]] = {}
    for exp in sorted(set(new.experiments()) | set(taken)):
        cells = []
        for cell in new.of(exp):
            for key, run in [m for m in moved.get(exp, ()) if m[0] == cell.key]:
                cell.runs.pop(run, None)
                cell.twins.pop(run, None)
            if cell.runs:
                cells.append(cell)
        if cells or taken.get(exp):
            routed[exp] = cells + taken.get(exp, [])
    return routed


def _from_cells(statistic: str, lower: bool, a_text: str, b_text: str) -> float:
    """The gain or ratio that a reader works out from the two printed cell values."""
    a, b = float(a_text.replace(",", "")), float(b_text.replace(",", ""))
    if statistic == "Gain":
        return 100.0 * (1.0 - a / b) if lower else 100.0 * (a / b - 1.0)
    return b / a if lower else a / b


def _check_pairs(out: NewResult, a: Cell, b: Cell, label: str) -> None:
    """A pair of a contrast must be a pair.

    A pair is the same block, seed and trace seed in both cells. Its two runs
    must have the same ``workload_sha``. (That the two cells come from one
    build is checked for the whole experiment: ``_check_one_build``.)
    """
    common = sorted(set(a.runs) & set(b.runs))
    # Two empty hashes are equal as text, and they prove nothing about the workload. A row
    # with no fleet file has an empty hash by the contract. It is then held by the columns
    # that say what each guest does and from what image it starts (NO_FILE_PAIR_COLUMNS).
    empty = sorted(str(r["run_id"]) for cell in (a, b) for r in cell.runs.values()
                   if not r["workload_sha"] and any(not str(r.get(c) or "").strip() for c in NO_FILE_PAIR_COLUMNS))
    if empty:
        raise ComparableError(f"{label}: {len(empty)} run(s) of the contrast have an empty workload_sha "
                              f"({', '.join(empty[:5])}{', ...' if len(empty) > 5 else ''}), so the build cannot "
                              "tell that the two runs of a pair ran the same workload. A row with no fleet file "
                              f"needs a value in each of {', '.join(NO_FILE_PAIR_COLUMNS)}")
    for k in common:
        ra, rb = a.runs[k], b.runs[k]
        if ra["workload_sha"] or rb["workload_sha"]:
            continue  # a pair with a fleet file: the hashes are compared below
        differ = [c for c in NO_FILE_PAIR_COLUMNS if str(ra[c]) != str(rb[c])]
        if differ:
            raise ComparableError(f"{label}: the two runs of pair {run_label(k)} have no fleet file and differ in "
                                  f"{', '.join(differ)} ({ra['run_id']} and {rb['run_id']}), so they did not run "
                                  "the same guests from the same image and are not a pair")
    bad = [k for k in common if a.runs[k]["workload_sha"] != b.runs[k]["workload_sha"]]
    if bad:
        raise ComparableError(f"{label}: the two runs of pair(s) {run_labels(bad)} have different workload_sha "
                              "values, so they did not run the same workload and are not pairs")
    if not common and {seed_of(k) for k in a.runs} & {seed_of(k) for k in b.runs}:
        out.notes.append(f"{label}: the two cells ran in different blocks only, so no pair exists")


def _resolve_reruns(out: NewResult, exp: str, spec: dict, cells: list[Cell]) -> None:
    """Take out the runs of a replicate that a rerun of the replicate replaced.

    Where each replicate has one block (its launch), a replicate that was
    run again has rows in two blocks. The config names the block that counts
    (``reruns``: replicate to ``block`` and ``reason``). Every run of the
    replicate in another block leaves every cell: its failed run, and its
    good runs of other cells too, because a pair is the same block and a
    replicate is one launch. The report names each replaced run with its
    ``end_cause``.

    No run is chosen: a rerun replaces a launch that failed or did not
    finish. If the replaced block holds a good run of the replicate in every
    cell that the rerun has, the build stops.
    """
    reruns = spec.get("reruns", {})
    if not reruns:
        return
    rule = failures.failure_rule(exp, spec, cells)
    metrics = list(spec.get("metrics") or [])

    def not_good(row: dict[str, object]) -> list[str]:
        return failures.run_failure(rule, row, spec) + [f"no value for {m}" for m in failures.lacking(row, metrics)]

    for label, entry in sorted(reruns.items()):
        rows = [(c, k) for c in cells for k in c.runs if replicate_label(*seed_of(k)) == label]
        blocks = sorted({k[0] for _, k in rows})
        if len(blocks) < 2:
            out.notes.append(f"{exp}: the config names a rerun of replicate {label}, but its rows are in "
                             f"{'one block' if blocks else 'no block'}; nothing is replaced")
            continue
        if entry["block"] not in blocks:
            raise ReplicateError(f"{exp}: the rerun of replicate {label} names the block {entry['block']!r}, and "
                                 f"the replicate has rows in the blocks {blocks}")
        new_cells = {c.key for c, k in rows if k[0] == entry["block"]}
        for old in (b for b in blocks if b != entry["block"]):
            in_old = [(c, k) for c, k in rows if k[0] == old]
            if not any(not_good(c.runs[k]) for c, k in in_old) and new_cells <= {c.key for c, _ in in_old}:
                raise ReplicateError(
                    f"{exp}: replicate {label} has a good run in every cell in the block {old!r} and a rerun in "
                    f"the block {entry['block']!r}. A rerun replaces a launch that failed or did not finish. The "
                    "config cannot choose between two good launches")
            for c, k in in_old:
                row = c.replaced[k] = c.runs.pop(k)
                why = not_good(row)
                out.notes.append(
                    f"{exp}: run {row['run_id']} of replicate {label} in block {old} is replaced by the rerun in "
                    f"block {entry['block']} (end_cause={row.get('end_cause', '')}"
                    f"{'; ' + ', '.join(why) if why else '; a good run of a replaced launch'}). Reason in the "
                    f"config: {entry['reason']}")


def _plan_group(unit: str, cell: Cell) -> str:
    """The cells that one launch of a replicate holds: all of them, or those of one fleet file's source.

    With the unit ``launch_and_fleet_file`` a seed can have a fleet file for
    each value of a factor that the file holds (the map's idle factor), and
    one launch for each. The source of the file (the cell's ``workload``,
    its id without seed and size) names the group. Every other unit has one
    group.
    """
    return dict(cell.key).get("workload", "") if unit == "launch_and_fleet_file" else ""


def _check_launches(exp: str, unit: str, held: dict[tuple[int, str], set[str]]) -> None:
    """The replicate is the launch: every row names its block, and a block holds one replicate."""
    if unit not in ("launch", "launch_and_fleet_file"):
        return
    if any("" in blocks for blocks in held.values()):
        raise ReplicateError(f"{exp}: the replicate is the launch, so every row names its block (the launch) in "
                             "cell_extra")
    by_block: dict[str, set[tuple[int, str]]] = {}
    for rep, blocks in held.items():
        for block in blocks:
            by_block.setdefault(block, set()).add(rep)
    shared = {block: sorted(reps) for block, reps in by_block.items() if len(reps) > 1}
    if shared:
        raise ReplicateError(
            f"{exp}: one launch runs one seed, but " + "; ".join(
                f"the block {block} holds the replicates {[replicate_label(*r) for r in reps]}"
                for block, reps in sorted(shared.items())))


def _check_fleet_files(exp: str, unit: str, cells: list[Cell]) -> None:
    """The replicate is the fleet file: one ``workload_sha`` per replicate in every cell, and no file twice."""
    if unit not in ("fleet_file", "launch_and_fleet_file"):
        return
    # A seed has one fleet file for each fleet size (48 and 96 agents of one launch), so the
    # rule holds for the cells of one size, and of one source of the file.
    shas: dict[tuple[tuple[int, str], str], set[str]] = {}
    for c in cells:
        size = f"{dict(c.key).get('fleet_n', '')} agents"
        for k, row in c.runs.items():
            group = ", ".join(x for x in (_plan_group(unit, c), size) if x)
            shas.setdefault((seed_of(k), group), set()).add(str(row["workload_sha"]))
    bad = {rep: sorted(s) for rep, s in shas.items() if len(s) != 1 or "" in s}
    if bad:
        raise ComparableError(
            f"{exp}: the replicate is the fleet file, so every run of a replicate has the same workload_sha, in "
            "every cell. " + "; ".join(f"replicate {replicate_label(*rep)} has {s}" + (f" on the fleet files of {g}" if g else "")
                                       for (rep, g), s in sorted(bad.items())))
    owners: dict[str, list[tuple[int, str]]] = {}
    for (rep, _), s in sorted(shas.items()):
        owners.setdefault(next(iter(s)), []).append(rep)
    twice = {sha: reps for sha, reps in owners.items() if len(reps) > 1}
    if twice:
        raise ComparableError(
            f"{exp}: seed s runs on the fleet file with selection seed s, but " + "; ".join(
                f"the replicates {[replicate_label(*r) for r in reps]} ran on one file (workload_sha {sha})"
                for sha, reps in sorted(twice.items())))


def _apply_plan(out: NewResult, st: _Experiment, cells: list[Cell]) -> None:
    """Hold the rows of an experiment against its plan, and leave every cell the same replicates.

    The config names the planned replicates (seeds, trace seeds) and blocks.
    Every cell runs every replicate in every block. So that a reader can work
    a printed ``Gain`` out from the two printed cell values, every cell must
    use the same replicates:

    - A row outside the plan stops the build. So do rows with a block beside
      rows without one, and rows with a trace seed beside rows without one:
      the build cannot tell which of them pair.
    - A planned run with no row stops the build, unless the config lists its
      replicate under ``absent`` with a reason.
    - The replicate of an absent run, and of a run that the config excludes,
      leaves every cell of the experiment. Its other runs move to
      ``cell.left_out``. The report and the ``LeftOut`` macro give the count.
    - A cell that the config lists under ``unbalanced_cells`` may hold each
      replicate in some of the blocks only. Its value is printed with no
      interval.
    - With no list of blocks in the plan, each replicate has one block (its
      launch). A replicate with rows in two blocks stops the build
      (``_resolve_reruns`` takes a replaced launch out before this check).
    - ``replicates.unit`` adds the rule of the launch (``_check_launches``)
      or of the fleet file (``_check_fleet_files``).
    - ``replicates.tail`` plans more seeds for the cells it names, and for
      no other cell.
    """
    exp, spec = st.exp, st.spec
    if "replicates" not in spec:
        raise ConfigError(f"{exp}: the config must name the planned replicates of the experiment (replicates: its "
                          "seeds, and its trace_seeds and blocks when the rows name them)")
    blocks, base = planned(spec)
    tail, tail_cells = tail_replicates(spec), spec["replicates"].get("tail", {}).get("cells", [])
    unit = spec["replicates"].get("unit", "seed")
    keys = {k for c in cells for k in list(c.runs) + list(c.failed)}
    for what, i in (("block", 0), ("trace_seed", 2)):
        if len({k[i] != "" for k in keys}) > 1:
            raise ReplicateError(f"{exp}: some rows name a {what} in cell_extra and others do not, so the build "
                                 f"cannot tell which runs pair. In one experiment every row names a {what} or "
                                 "none does")

    def reps_of(cell: Cell) -> list[tuple[int, str]]:
        """The replicates planned for a cell: the experiment's, and the tail seeds for a tail cell."""
        return base + (tail if any(_matches(cell, want) for want in tail_cells) else [])

    reps = base + tail
    per_cell = spec["replicates"].get("blocks") == BLOCKS_PER_CELL
    if per_cell:
        # Every replicate of a cell ran in that cell's blocks (the reloads at once of a sweep probe).
        in_cell = {c.key: sorted({k[0] for k in list(c.runs) + list(c.failed)}) or [""] for c in cells}

        def blocks_for(rep: tuple[int, str], cell: Cell | None = None) -> list[str]:
            return in_cell[cell.key] if cell is not None else sorted({b for bs in in_cell.values() for b in bs})
    elif "blocks" in spec["replicates"]:
        def blocks_for(rep: tuple[int, str], cell: Cell | None = None) -> list[str]:  # every replicate in every block
            return blocks
    else:
        # Each replicate has one block: its launch, or the block in which its seed ran whole.
        # Where the replicate is a launch and a fleet file, a seed has one launch for each fleet
        # file of its own (the map: one launch for each idle factor), so the rule holds in each
        # group of cells that share a fleet file's source (_plan_group).
        held_in: dict[str, dict[tuple[int, str], set[str]]] = {}
        for c in cells:
            for k in list(c.runs) + list(c.failed):
                held_in.setdefault(_plan_group(unit, c), {}).setdefault(seed_of(k), set()).add(k[0])
        two = {(rep, g): sorted(b) for g, held in held_in.items() for rep, b in held.items() if len(b) > 1}
        if two:
            raise ReplicateError(
                f"{exp}: " + "; ".join(f"replicate {replicate_label(*rep)} has rows in the blocks {b}"
                                       + (f" on the fleet files of {g}" if g else "")
                                       for (rep, g), b in sorted(two.items()))
                + ". When a replicate was run again, name the block that counts under reruns. When every "
                  "replicate ran in every block, give replicates.blocks")

        def blocks_for(rep: tuple[int, str], cell: Cell | None = None) -> list[str]:
            if cell is not None:
                return sorted(held_in.get(_plan_group(unit, cell), {}).get(rep, {""}))
            return sorted({b for held in held_in.values() for b in held.get(rep, ())} or {""})
        for g in sorted(held_in):
            _check_launches(exp, unit, held_in[g])
    _check_fleet_files(exp, unit, cells)
    stray = sorted(keys - {(b, s, t) for s, t in reps for b in blocks_for((s, t))})
    if stray:
        raise ReplicateError(f"{exp}: {len(stray)} run(s) are not in the plan that the config's replicates name "
                             f"(block/seed:trace seed): {run_labels(stray[:8])}{' and more' if len(stray) > 8 else ''}")
    for c in cells:  # a tail seed is planned for the cells that the tail names, and for no other
        extra = sorted(k for k in set(c.runs) | set(c.failed) if seed_of(k) not in reps_of(c))
        if extra:
            raise ReplicateError(
                f"{exp} {''.join(cell_tokens(c, spec['factors'])) or 'the cell'}: {len(extra)} run(s) have a tail "
                f"seed, and replicates.tail.cells does not name this cell: {run_labels(extra[:8])}"
                f"{' and more' if len(extra) > 8 else ''}")
    for entry in spec.get("unbalanced_cells", []):
        hit = [c for c in cells if _matches(c, entry["cell"])]
        if not hit:
            out.notes.append(f"{exp}: unbalanced_cells names a cell that no row has")
        for c in hit:
            st.unbalanced[c.key] = entry["reason"]
            out.notes.append(f"{exp} {''.join(cell_tokens(c, spec['factors']))}: the blocks of the cell need not "
                             f"hold the same replicates. Reason in the config: {entry['reason']}")
    absent: dict[tuple[int, str], list[str]] = {}
    # absent_cells: a replicate that did not run in named cells only (a launch that ran its
    # first cells and had no time for the rest). It leaves those cells, all of them, and stays
    # in every other cell.
    scoped = spec.get("absent_cells", [])
    scoped_lacking: dict[int, list[str]] = {}

    def scope_of(rep: tuple[int, str], cell: Cell) -> int | None:
        return next((i for i, e in enumerate(scoped) if e["replicate"] == replicate_label(*rep)
                     and any(_matches(cell, want) for want in e["cells"])), None)

    for c in cells:
        have = set(c.runs) | set(c.failed)
        label = "".join(cell_tokens(c, spec["factors"])) or "the cell"
        for rep in reps_of(c):
            lacking = [b for b in blocks_for(rep, c) if (b, rep[0], rep[1]) not in have]
            if c.key in st.unbalanced and len(lacking) < len(blocks_for(rep, c)):
                continue  # the replicate ran in a block of this cell
            i = scope_of(rep, c)
            if i is not None:
                scoped_lacking.setdefault(i, []).extend(f"{label} {run_label((b, rep[0], rep[1]))}" for b in lacking)
                continue
            absent.setdefault(rep, []).extend(f"{label} {run_label((b, rep[0], rep[1]))}" for b in lacking)
    for i, entry in enumerate(scoped):
        if not scoped_lacking.get(i):
            out.notes.append(f"{exp}: absent_cells lists replicate {entry['replicate']} for cells in which every "
                             "planned run of it has a row, so it stays in them")
            continue
        out_of = []
        for c in cells:
            keys = [k for k in c.runs if replicate_label(*seed_of(k)) == entry["replicate"]]
            if any(_matches(c, want) for want in entry["cells"]):
                for k in keys:
                    c.left_out[k] = c.runs.pop(k)
                out_of.append("".join(cell_tokens(c, spec["factors"])) or "the cell")
        out.notes.append(f"{exp}: replicate {entry['replicate']} is absent in the cells that absent_cells names "
                         f"({len(scoped_lacking[i])} planned run(s) have no row). It is out of {len(out_of)} cell(s) "
                         f"and stays in the others. Reason in the config: {entry['reason']}")
    absent = {rep: runs for rep, runs in absent.items() if runs}
    listed = {rep: spec["absent"][replicate_label(*rep)] for rep in reps
              if replicate_label(*rep) in spec.get("absent", {})}
    unlisted = [text for rep in sorted(set(absent) - set(listed)) for text in absent[rep]]
    if unlisted:
        raise ReplicateError(
            f"{exp}: {len(unlisted)} planned run(s) have no row ({'; '.join(unlisted[:8])}"
            f"{' and more' if len(unlisted) > 8 else ''}). List the replicate under absent with a reason (it then "
            "leaves every cell), or, when the blocks of a cell hold different replicates by design, list the cell "
            "under unbalanced_cells")
    for rep, reason in sorted(listed.items()):
        if rep in absent:
            out.notes.append(f"{exp}: replicate {replicate_label(*rep)} is absent ({len(absent[rep])} planned "
                             f"run(s) have no row). Reason in the config: {reason}")
        else:
            out.notes.append(f"{exp}: the config lists replicate {replicate_label(*rep)} as absent, but every "
                             "planned run of it has a row, so it stays")
    gone = {seed_of(k) for c in cells for k in c.failed} | (set(listed) & set(absent))
    for c in cells:
        for k in [k for k in c.runs if seed_of(k) in gone]:
            c.left_out[k] = c.runs.pop(k)
    st.left_out = len(gone)
    if gone:
        out.notes.append(f"{exp}: {len(gone)} of the {len(reps)} planned replicate(s) are out of every cell, "
                         f"because one of their runs is absent or excluded: "
                         f"{', '.join(replicate_label(*r) for r in sorted(gone))}")


def _check_one_build(out: NewResult, exp: str, spec: dict, cells: list[Cell]) -> None:
    """Every run that an experiment's numbers use comes from one build.

    A build is ``BUILD_COLUMNS``. Numbers of two builds are not comparable:
    a difference between two cells could come from the code and not from the
    cell. So two cells from different builds stop the build, also when no
    contrast compares them, and so do rows of several builds inside one cell.
    The build goes on only when the config gives the experiment a
    ``build_difference`` reason. Runs that were excluded as failed are not
    counted: no number uses them.
    """
    of_cell = {c.key: {tuple(str(r[col]) for col in BUILD_COLUMNS) for r in c.runs.values()} for c in cells}
    builds = set().union(*of_cell.values()) if of_cell else set()
    if len(builds) <= 1:
        return
    differ = [col for i, col in enumerate(BUILD_COLUMNS) if len({b[i] for b in builds}) > 1]
    mixed = sum(1 for b in of_cell.values() if len(b) > 1)
    # Which values: each column that differs, with its values and the count of runs of each.
    runs = [r for c in cells for r in c.runs.values()]
    which = "; ".join(
        f"{col}: " + ", ".join(f"{v or 'empty'} ({sum(1 for r in runs if str(r[col]) == v)} run(s))"
                               for v in sorted({str(r[col]) for r in runs})) for col in differ)
    what = (f"{exp}: the runs come from {len(builds)} builds (they differ in {', '.join(differ)}); "
            f"{mixed} cell(s) hold rows of more than one build")
    reason = spec.get("build_difference")
    if not reason:
        raise ComparableError(f"{what}. The values: {which}. Cells of one experiment must come from one build. To "
                              "build anyway, give the experiment a build_difference reason in the config")
    out.notes.append(f"{what}. Reason in the config: {reason}")
    out.notes.append(f"{exp}: the values that differ between its runs: {which}")


def _one_pair(ratio: float, kind: str, lower: bool) -> float:
    """The gain or the factor of one pair, from its ratio treatment over baseline."""
    if kind == "gain":
        return 100.0 * (1.0 - ratio) if lower else 100.0 * (ratio - 1.0)
    return 1.0 / ratio if lower else ratio


def _contrast(out: NewResult, st: _Experiment, cells: list[Cell], factors: list[str], contrast: dict,
              seed: int, resamples: int) -> None:
    exp, spec = st.exp, st.spec
    treatment, baseline = contrast["treatment"], contrast["baseline"]
    claims = tuple(contrast.get("claims") or spec.get("claims", ()))
    vs = [] if baseline == STOCK_BASELINE else ["Vs" + "".join(naming.factor_token(k, str(v)) for k, v in baseline.items())]
    found = False
    for a in (c for c in cells if _matches(c, treatment)):
        want = dict(a.key)
        want.update({k: str(v) for k, v in baseline.items()})
        b = next((c for c in cells if dict(c.key) == want), None)
        toks = st.tokens[a.key]
        label = f"{exp} {''.join(toks)} against {''.join(cell_tokens(b, factors)) if b else 'its baseline'}"
        if b is None:
            out.notes.append(f"{label}: the baseline cell has no rows")
            continue
        found = True
        _check_pairs(out, a, b, label)
        # The figure's label: short, from the config. The macro name is too long for one column.
        d = dict(a.key)
        rest = [f"N={d[f]}" if f == "fleet_n" else naming.factor_token(f, d[f])
                for f in factors if f in d and f not in treatment]
        short = contrast.get("label") or "".join(naming.factor_token(k, str(v)) for k, v in treatment.items())
        for metric, kind in contrast["metrics"].items():
            fig_label = " ".join([short] + rest + [spec["metrics"][metric].get(
                "label", naming.COLUMN_MEANING.get(metric, metric))])
            _contrast_metric(out, st, a, b, toks + vs, label, metric, kind, claims, seed, resamples, fig_label)
    if not found:
        out.notes.append(f"{exp}: a contrast in the config matched no pair of cells")


def _contrast_metric(out: NewResult, st: _Experiment, a: Cell, b: Cell, toks: list[str], label: str, metric: str,
                     kind: str, claims: tuple[str, ...], seed: int, resamples: int, fig_label: str = "") -> None:
    exp, mspec = st.exp, st.spec["metrics"][metric]
    scale = mspec["scale"]
    statistic = {"gain": "Gain", "ratio": "Ratio", "diff": "Diff"}[kind]
    lower = mspec.get("better") == "lower"
    runs_a, runs_b = a.values(metric), b.values(metric)
    # One value per replicate in each cell, so a pair is a replicate and the contrast has one
    # value per replicate. The plan check gave both cells the same replicates.
    va, vb = replicate_values(runs_a, scale), replicate_values(runs_b, scale)
    if set(va) != set(vb):
        raise ReplicateError(f"{label} {metric}: the two cells do not use the same replicates ({len(va)} against "
                             f"{len(vb)}), so the two printed cell values would not give the contrast. A cell "
                             "with the tail seeds stands against a cell with the tail seeds only")
    unbalanced = a.key in st.unbalanced or b.key in st.unbalanced
    # Gain and Ratio have no unit. A Diff is in the metric's unit, so a time's Diff carries the unit token.
    token = naming.value_token(metric, mspec.get("unit")) if kind == "diff" else naming.metric_token(metric)
    name = naming.macro_name(st.area_of[a.key], toks, token, statistic)
    for made in (name, name + "Lo", name + "Hi"):
        st.claim(made, metric)
    if scale == "log":
        p = stats.paired_log(va, vb)
        if p is None:
            out.notes.append(f"{label} {metric}: the two cells share no pair of runs")
            return
        pairs = p.pairs
        value, lo, hi = p.gain(lower) if kind == "gain" else p.factor(lower)
        dec = GAIN_DECIMALS if kind == "gain" else RATIO_DECIMALS
        pair_values = [_one_pair(va[k] / vb[k], kind, lower) for k in pairs]  # each pair alone, for the figure
        rule_iv = p.interval  # the stop rule reads the log-scale interval
    else:
        q = stats.paired(va, vb, seed=f"{seed}:{name}", kind="diff", resamples=resamples)
        if q is None:
            out.notes.append(f"{label} {metric}: the two cells share no pair of runs")
            return
        pairs = q.seeds
        rule_iv = q.interval
        factor = naming.unit_factor(metric, mspec.get("unit"))  # a Diff of times is printed in the metric's unit
        value = rule_iv.mean * factor
        # No interval for equal differences, and none for one pair (its lo and hi are None).
        no_interval = rule_iv.method == "degenerate" or rule_iv.lo is None or rule_iv.hi is None
        lo, hi = (None, None) if no_interval else (rule_iv.lo * factor, rule_iv.hi * factor)
        dec = st.decimals[metric]
        pair_values = [(va[k] - vb[k]) * factor for k in pairs]
    if unbalanced:
        # The two cells have the same replicates, so the value stands. Their blocks differ, so the
        # block effect does not cancel inside a pair, and the interval would not hold it.
        lo = hi = None
        rule_iv = stats.Interval(rule_iv.mean, None, None, rule_iv.n, rule_iv.level, "unbalanced")
        out.notes.append(f"{label} {metric}: a cell of the contrast is listed under unbalanced_cells, so "
                         f"{statistic} has no interval")
    src = _merge_src([_rows_src([a.runs[k] for k in sorted(runs_a)]), _rows_src([b.runs[k] for k in sorted(runs_b)])])
    text = naming.fmt_value(value, dec)
    if scale == "log":
        # One number: the macro and the gain a reader works out from the two cell macros.
        other = _from_cells(statistic, lower, st.printed[(a.key, metric)][0], st.printed[(b.key, metric)][0])
        if abs(other - float(text.replace(",", ""))) > 10.0 ** -dec + 1e-9:
            raise MacroError(
                f"{name}: the macro prints {text}, but the two cell macros give {other:.{dec + 2}f}. Print the "
                f"cell values of {metric} with more decimals (the metric's decimals in the config)")
    for suffix, x in (("", value), ("Lo", lo), ("Hi", hi)):
        if x is not None and (suffix == "" or (lo is not None and hi is not None)):
            _put(out, Macro(name + suffix, naming.fmt_value(x, dec), src, exp, claims, "NEW"), cell=label,
                 metric=metric, statistic=statistic + suffix, value=x, n=len(pairs))
    cva = stats.cv_pct([va[k] for k in pairs])
    cvb = stats.cv_pct([vb[k] for k in pairs])
    far = ";".join(f"{side}:{flag}" for side, flag in (("treatment", st.far.get((a.key, metric), "")),
                                                       ("baseline", st.far.get((b.key, metric), ""))) if flag)
    decision = stats.UNBALANCED if unbalanced else stats.stop_rule(rule_iv.mean, rule_iv.half_width, len(pairs))
    out.stop_rule.append({
        "experiment": exp, "plan_name": "", "contrast": name, "metric": metric, "scale": scale,
        "statistic": statistic,
        "pairs": str(len(pairs)), "value": text, "lo": "" if lo is None else naming.fmt_value(lo, dec),
        "hi": "" if hi is None else naming.fmt_value(hi, dec),
        "rule_effect": f"{abs(rule_iv.mean):.4f}",
        "rule_half_width": "" if rule_iv.half_width is None else f"{rule_iv.half_width:.4f}",
        "cv_treatment_pct": "" if cva is None else f"{cva:.2f}",
        "cv_baseline_pct": "" if cvb is None else f"{cvb:.2f}",
        "interval_excludes_zero": "yes" if rule_iv.excludes_zero() else "no",
        "far_run": far, "decision": decision,
    })
    out.contrasts.append(ContrastStat(exp, name, fig_label or name.removeprefix("Num"), metric, statistic, value,
                                      lo, hi, pair_values, decision, dec))
