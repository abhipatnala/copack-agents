"""The tracked config of the NEW numbers: what the rows cannot say.

One JSON file (``analysis/contrasts.json``; ``contrasts.example.json`` shows
the form). It names, for each experiment under ``results/runs/``: its claim
ids, its name tokens, its metrics, its failure rule, and every run that the
build may leave out or keep in spite of a failure, each with a reason. It also
names the contrasts. An unknown key is an error, so a typing mistake cannot
switch a check off.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import naming, schema

FAILURE_RULES = ("fleet", "density", "none", "faults")
# Harnesses whose rows have a default failure rule. Every other experiment names its rule.
DEFAULT_FAILURE_RULE = {"messy": "fleet", "real_agent": "fleet", "density": "density"}
RUN_ACTIONS = ("exclude", "keep")
# The column with a run's rollback count. The Firecracker harness writes it under this name;
# change it here, or per experiment with the config key rollback_column.
DEFAULT_ROLLBACK_COLUMN = "freeze_rollbacks"
# The ends that are valid under each failure rule. Every other end is a failed run. An
# experiment's config can give its own valid list, with a reason (end_causes).
# harness_error, sweep_failed and rpc_timeout are valid under no rule: the harness broke, not
# the system under test.
VALID_ENDS = {
    # A latency experiment: only a run that reached its target has a latency to report.
    "fleet": ("target_reached",),
    # A density experiment measures where the system stops. Each of these ends is a limit of
    # the system under test: memory (oom_kill; the row's swap_full column says whether swap
    # was full), admission, disk. A step or first-token time limit is the harness's limit.
    "density": ("target_reached", "oom_kill", "admission_timeout", "disk_full"),
    "none": ("target_reached", "oom_kill", "admission_timeout", "step_timeout", "ttft_limit"),
    # A run with injected faults is judged by its fault columns, and its end is not read
    # (failures.fault_failure): a run in which a wake gave a mixed state still ends target_reached.
    "faults": (),
}
NEVER_VALID_ENDS = ("harness_error", "sweep_failed", "rpc_timeout")
# What a replicate is, beyond a seed with its trace seed.
# launch: one seed is one machine launch, so each block (launch) holds one replicate.
# fleet_file: seed s runs on the fleet file with selection seed s in every cell, so a replicate
# has one workload_sha in the whole experiment, and no two replicates share one.
REPLICATE_UNITS = ("seed", "launch", "fleet_file", "launch_and_fleet_file")
BLOCKS_PER_CELL = "per cell"  # replicates.blocks: every replicate of a cell ran in that cell's own blocks
_EXPERIMENT_KEYS = {"area", "claims", "token", "factors", "metrics", "failure", "planned_turns", "runs",
                    "rollback_column", "end_causes", "build_difference", "replicates", "absent", "unbalanced_cells",
                    "reruns", "pending", "depends_on_revision", "cells", "sample_slopes", "density_metric",
                    "rewake_bounds", "settled", "planned_host", "cells_from", "optional_factors", "cycle_rows",
                    "budget_cells", "above_zero", "absent_cells", "repeat_of", "one_host", "slowdown",
                    "workload_parts", "file_idle", "not_run", "not_run_experiment", "cell_seeds", "kv_reference"}
# cell_seeds: true for an entry whose every cell gets its own Seeds macro (<cell>Seeds): the
# count of seeds whose run counts for that cell. A table of the paper reads it for each row,
# so that a cell that ran on 3 of 5 seeds never prints the count of the whole experiment.
# kv_reference: the entry builds the miss gap to the offline reference from
# results/kv_reference/<experiment id>/kv_reference.csv (benchmarks/kv_reference.py), joined
# on run_id. cells: the planned cells that the gap is built for. baseline: the one of them
# that the others are held against (the share of its gap that a cell closed). absent: cells
# whose reference has no number, each with a reason: their miss-gap names get NOTRUN.
_KV_REFERENCE_KEYS = {"cells", "baseline", "absent"}
# not_run: planned cells that did not run, each with a reason (a line that did not fit before a
# machine's hard end; a test step that failed on the host). Every name of such a cell is
# defined with the value NOTRUN, and its count of seeds is 0. A planned cell with no row that
# is not listed stops its experiment. not_run_experiment: the reason why no cell of the
# experiment ran: every planned cell then gets its names in the same way.
# file_idle: true for an entry that prints the idle agents for each active one of the fleet
# files that its runs used. The value is the file's own, from the fleet demand input of the
# build, and not a measured one.
# slowdown: the entry's runs get the next-command slowdown against the run of the reference
# cell in the same launch and on the same fleet file (analysis/slowdown.py), from commands.csv
# beside each row. The entry's metrics name which of the step's numbers are built.
# repeat_of: another entry that built the same cells from rows of another kind (another kit
# under the same id). Where both have a cell, the report prints the two values side by side.
# budget_cells: the cells of a map of sandbox modes under memory budgets. The cap of a run is
# a share of the peak of the reference run of its launch and fleet file, so its value in MiB
# differs in every launch and cannot name the cell. The entry lists the shares in percent
# (percents), and the build names each cell by the row's sandbox_mode and by its share.
_BUDGET_CELLS_KEYS = {"percents"}
# above_zero: a void rule of the plan by a count of the row. A run of one of the named cells
# counts only when the column holds a number above 0; why says what a 0 means, for the report.
_ABOVE_ZERO_KEYS = {"cells", "column", "why"}
# one_host: the cells of the one-host run. The harness's row does not name its cell: the
# script's rows file beside it does. Each cell gives the sandbox mode that its rows must
# show, the eviction order and the scheduler that its rows must show (evict, sched: the
# script does not compare these two), gate: false for a cell with no gate, and
# budget_binds: true for a cell that is void when its sandbox budget did not bind.
_ONE_HOST_CELL_KEYS = {"sandbox_mode", "evict", "sched", "gate", "budget_binds"}
GATE_SHARE_METRIC = "gate_closed_share_pct"
# cycle_rows: a run with freeze and wake cycles writes one line for each cycle of each pair
# (a cycled VM and its clone) to density-cycles.jsonl. A failed freeze or wake writes no
# line, so a run counts only with cycles x pairs lines. metrics: metric to a column of those
# lines; the run's value is the mean over its lines. The cycled VM and the clone are
# compared only in the sizes that both have, so a size is named together with its twin
# (rss_work_kb with clone_rss_work_kb); the size after the wake has no twin and is not taken.
_CYCLE_ROWS_KEYS = {"cycles", "pairs", "metrics"}
# cells_from: rows that an entry reads from the folder of another experiment id. A control
# cell is written once, under the id of the first experiment that it serves in its launch,
# and every other experiment of the launch reads it from there. Each item names the id
# (from) and may name the cells (cells, as in a contrast; none means every cell) and columns
# that a row must hold a value in (rows_with). With "moved": true the rows are built by this
# entry only and leave the entry of the id that they carry: for rows of another kind under
# one id (a screening launch, the cells of another kit).
# blocks_with: the item takes the rows of whole launches. A launch (a block) is taken when it
# holds a row of one of the named cells. For two kinds of launch that run some of the same
# cells under one id, where only the block tells their rows apart: each kind is then built by
# its own entry, and a cell is paired with the control of its own launch.
_CELLS_FROM_KEYS = {"from", "cells", "rows_with", "moved", "blocks_with"}
# A metric's spread: what stands beside its cell value. "interval" (the default) prints Lo and
# Hi. "range" prints Min and Max, the smallest and the largest replicate value, and no
# interval: for a density, whose values come in batches and often tie, and for the repeats
# of one probe.
SPREADS = ("interval", "range")
# sample_slopes: a metric that is the slope of a memory.stat field over the live VMs of a
# run's milestones, in MiB per VM, from density-samples.jsonl beside the row's file. A fit
# with an R-squared below this gives the run no value for the metric (the plan's void rule).
MIN_SLOPE_R2 = 0.95
_CONTRAST_KEYS = {"experiment", "treatment", "baseline", "metrics", "claims", "label"}
# A metric: its scale (required), its direction (required for Gain and Ratio), its decimals.
SCALES = ("log", "linear")
DIRECTIONS = ("lower", "higher")
CONTRAST_KINDS = ("gain", "ratio", "diff")
# label: the short name in a figure. spread: see SPREADS. no_event: the column that is 0 when
# the run had no event of the metric's kind (wake_max_ms for a wake time, freezes for a freeze
# time). A harness writes 0 for a time over no event; with no_event that 0 is no value.
# only: the cells that the metric is for (as in a contrast). A run of another cell has no
# value for it and is not held to it: a column of one mode, beside the control cells.
# column: the row column that the metric reads, where the metric cannot have the column's
# name (a column fault_old would give a macro name that ends in Old).
_METRIC_KEYS = {"scale", "better", "decimals", "unit", "label", "spread", "no_event", "only", "column"}


class ConfigError(ValueError):
    """The config breaks its own rules. Nothing is built."""


@dataclass
class Config:
    experiments: dict[str, dict] = field(default_factory=dict)
    contrasts: list[dict] = field(default_factory=list)


def _check_runs(exp: str, runs: object) -> None:
    if not isinstance(runs, dict):
        raise ConfigError(f"config: experiment {exp}: runs must be an object of run id to reason and action")
    for run_id, entry in runs.items():
        if not isinstance(entry, dict) or set(entry) != {"reason", "action"}:
            raise ConfigError(f"config: experiment {exp}: run {run_id} needs exactly the keys reason and action")
        if not isinstance(entry["reason"], str) or not entry["reason"].strip():
            raise ConfigError(f"config: experiment {exp}: run {run_id} needs a reason")
        if entry["action"] not in RUN_ACTIONS:
            raise ConfigError(f"config: experiment {exp}: run {run_id}: action must be one of {RUN_ACTIONS}")


def _check_experiment(exp: str, spec: dict) -> None:
    extra = set(spec) - _EXPERIMENT_KEYS
    if extra:
        raise ConfigError(f"config: experiment {exp} has unknown key(s) {sorted(extra)}")
    if "area" in spec and spec["area"] not in naming.AREAS:
        raise ConfigError(f"config: experiment {exp} has unknown area {spec['area']!r}")
    # The factors that go into the macro names, in name order. They are required: a name
    # that follows the factors that happen to vary today changes when a cell is added.
    factors = spec.get("factors")
    if not isinstance(factors, list) or any(not isinstance(f, str) for f in factors):
        raise ConfigError(f"config: experiment {exp}: factors is required: the list of factors in the macro "
                          "names (an empty list for an experiment with one cell)")
    # Why this experiment may use runs of more than one build. Without it such runs stop the build.
    reason = spec.get("build_difference", "x")
    if not isinstance(reason, str) or not reason.strip():
        raise ConfigError(f"config: experiment {exp}: build_difference is the reason, as text")
    # What in this entry is not settled yet (a column name, a count, a cell list). The build
    # report prints it for every experiment that has rows, so a draft entry is never used silently.
    # depends_on_revision: whether the experiment or one of its cells is conditional, so that
    # it may not run. It is printed in the same way.
    for key in ("pending", "depends_on_revision"):
        text = spec.get(key, "x")
        if not isinstance(text, str) or not text.strip():
            raise ConfigError(f"config: experiment {exp}: {key} says what is not settled, as text")
    if "failure" in spec and spec["failure"] not in FAILURE_RULES:
        raise ConfigError(f"config: experiment {exp}: failure must be one of {FAILURE_RULES}")
    turns = spec.get("planned_turns")
    if turns is not None:
        values = list(turns.values()) if isinstance(turns, dict) else [turns]
        if not values or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values):
            raise ConfigError(f"config: experiment {exp}: planned_turns is a whole number, or one per fleet size")
    ends = spec.get("end_causes")
    if ends is not None:
        if not isinstance(ends, dict) or set(ends) != {"valid", "reason"}:
            raise ConfigError(f"config: experiment {exp}: end_causes needs exactly the keys valid and reason")
        if not isinstance(ends["reason"], str) or not ends["reason"].strip():
            raise ConfigError(f"config: experiment {exp}: end_causes needs a reason")
        if not isinstance(ends["valid"], list) or any(c not in schema.END_CAUSES for c in ends["valid"]):
            raise ConfigError(f"config: experiment {exp}: end_causes.valid holds values of {schema.END_CAUSES}")
        never = [c for c in ends["valid"] if c in NEVER_VALID_ENDS]
        if never:
            raise ConfigError(f"config: experiment {exp}: end_causes.valid cannot hold {', '.join(never)}: the "
                              "harness broke in such a run, so it is a failed run under every rule")
    _check_plan(exp, spec)
    _check_runs(exp, spec.get("runs", {}))
    _check_metrics(exp, spec.get("metrics"))
    # The planned cells, each as factor to value (as in a contrast). The report lists every
    # planned cell that has no row, and every cell with rows that the list does not name.
    cells = spec.get("cells")
    if cells is not None and (not isinstance(cells, list) or not cells
                              or any(not isinstance(c, dict) or not c for c in cells)):
        raise ConfigError(f"config: experiment {exp}: cells is the list of the planned cells, each factor to value")
    # density_metric: the metric whose macros print the density. Its value is the density column
    # of the run's row, never the row's own value of the metric (new_numbers._row_density).
    if "density_metric" in spec and spec["density_metric"] not in spec["metrics"]:
        raise ConfigError(f"config: experiment {exp}: density_metric names a column that is not one of the "
                          "experiment's metrics")
    # sample_slopes: metric to memory.stat field. The field as text: a run with a poor fit has
    # no value, which stops the experiment. As {"field": ..., "poor_fit": "no value"}: such a
    # run has no value for this metric and gets a note, and the experiment goes on.
    slopes = spec.get("sample_slopes", {})
    if not isinstance(slopes, dict) or any(not slope_field(f) for f in slopes.values()):
        raise ConfigError(f"config: experiment {exp}: sample_slopes is an object of metric to memory.stat field, "
                          'or to {"field": <field>, "poor_fit": "no value"}')
    # rewake_bounds: metric to a bound in ms on the re-wake p95 of a milestone's window. The
    # metric is the largest milestone count within the bound (new_numbers._rewake_bounds).
    bounds = spec.get("rewake_bounds", {})
    if not isinstance(bounds, dict) or any(isinstance(b, bool) or not isinstance(b, (int, float)) or b <= 0
                                           for b in bounds.values()):
        raise ConfigError(f"config: experiment {exp}: rewake_bounds is an object of metric to a bound in ms above 0")
    for metric in list(slopes) + list(bounds):
        if metric not in spec["metrics"]:
            raise ConfigError(f"config: experiment {exp}: sample_slopes and rewake_bounds name {metric}, which is "
                              "not one of the experiment's metrics, so it has no scale")
    # planned_host: the host columns that the plan names for the experiment (instance_type,
    # gpu_class). Rows from another host get one line in the report. No number reads it.
    for entry in spec.get("cells_from", []) if isinstance(spec.get("cells_from", []), list) else [None]:
        ok = isinstance(entry, dict) and "from" in entry and not set(entry) - _CELLS_FROM_KEYS \
            and isinstance(entry["from"], str) and isinstance(entry.get("moved", False), bool) \
            and isinstance(entry.get("cells", []), list) and all(isinstance(c, dict) and c for c in entry.get("cells", [])) \
            and isinstance(entry.get("rows_with", []), list) and all(isinstance(c, str) and c for c in entry.get("rows_with", [])) \
            and isinstance(entry.get("blocks_with", [{}]), list) and entry.get("blocks_with", [{"x": 1}]) \
            and all(isinstance(c, dict) and c for c in entry.get("blocks_with", []))
        if not ok or entry["from"] == exp:
            raise ConfigError(f"config: experiment {exp}: cells_from is a list of items with from (another "
                              "experiment id), and cells, rows_with, blocks_with and moved when they apply")
    cycle = spec.get("cycle_rows")
    if cycle is not None:
        whole = isinstance(cycle, dict) and set(cycle) == _CYCLE_ROWS_KEYS and all(
            isinstance(cycle[k], int) and not isinstance(cycle[k], bool) and cycle[k] > 0 for k in ("cycles", "pairs"))
        if not whole or not isinstance(cycle["metrics"], dict) or any(m not in spec["metrics"] for m in cycle["metrics"]):
            raise ConfigError(f"config: experiment {exp}: cycle_rows needs cycles and pairs (whole numbers above 0) "
                              "and metrics, an object of one of the entry's metrics to a column of the cycle lines")
        columns = set(cycle["metrics"].values())
        lone = sorted(c for c in columns
                      if (c[len("clone_"):] if c.startswith("clone_") else "clone_" + c) not in columns)
        if lone:
            raise ConfigError(f"config: experiment {exp}: cycle_rows names {', '.join(lone)} without the same size "
                              "of the other VM of the pair. The cycled VM and its clone are compared only in the "
                              "sizes that both have")
    # workload_parts: the parts of an experiment that differ in the fleet file alone. Each part
    # (a word of lower-case letters and _) has a pattern, and a row is of the part whose pattern
    # its workload_id holds. The part names the cell as the cell_extra factor x_part.
    wparts = spec.get("workload_parts")
    if wparts is not None:
        ok = isinstance(wparts, dict) and wparts and all(
            isinstance(n, str) and re.fullmatch(r"[a-z_]+", n) and isinstance(p, str) and p for n, p in wparts.items())
        if ok:
            try:
                for p in wparts.values():
                    re.compile(p)
            except re.error:
                ok = False
        if not ok or "x_part" not in factors:
            raise ConfigError(f"config: experiment {exp}: workload_parts is an object of part (lower-case letters "
                              "and _) to a pattern of the workload id, and the entry's factors name x_part")
    if not isinstance(spec.get("file_idle", False), bool):
        raise ConfigError(f"config: experiment {exp}: file_idle is true or false")
    not_run, whole = spec.get("not_run", []), spec.get("not_run_experiment")
    if "not_run" in spec or whole is not None:
        planned = spec.get("cells")
        if not isinstance(planned, list) or not planned or "area" not in spec:
            raise ConfigError(f"config: experiment {exp}: not_run and not_run_experiment need the entry's area and "
                              "its list of planned cells (cells): the names of a cell with no row come from them")

        def text(cell: dict) -> dict:
            return {k: None if v is None else str(v) for k, v in cell.items()}

        if not isinstance(not_run, list) or any(
                not isinstance(i, dict) or set(i) != {"cell", "reason"} or not isinstance(i["cell"], dict)
                or not isinstance(i["reason"], str) or not i["reason"].strip()
                or not any(isinstance(p, dict) and text(p) == text(i["cell"]) for p in planned) for i in not_run):
            raise ConfigError(f"config: experiment {exp}: not_run is a list of items with cell (one of the entry's "
                              "planned cells, with the same factors and values) and reason")
        if whole is not None and (not isinstance(whole, str) or not whole.strip() or not_run):
            raise ConfigError(f"config: experiment {exp}: not_run_experiment is the reason as text, and it does not "
                              "go with a list of single cells under not_run")
    slow = spec.get("slowdown")
    if slow is not None and (not isinstance(slow, dict) or set(slow) != {"reference"}
                             or not isinstance(slow["reference"], dict) or not slow["reference"]):
        raise ConfigError(f"config: experiment {exp}: slowdown needs reference, the cell (factor to value) whose "
                          "run of the same launch and fleet file every other run is held against")
    one_host = spec.get("one_host")
    if one_host is not None:
        plan = one_host.get("cells") if isinstance(one_host, dict) and set(one_host) == {"cells"} else None
        if not isinstance(plan, dict) or not plan or any(
                not isinstance(v, dict) or set(v) - _ONE_HOST_CELL_KEYS or not isinstance(v.get("sandbox_mode"), str)
                or any(not isinstance(v.get(k), str) or not v[k] for k in ("evict", "sched"))
                or not isinstance(v.get("gate", True), bool)
                or not isinstance(v.get("budget_binds", False), bool) for v in plan.values()):
            raise ConfigError(f"config: experiment {exp}: one_host needs cells, an object of cell name to "
                              "sandbox_mode, evict and sched, and gate and budget_binds where they apply")
        if "cells_from" in spec or "budget_cells" in spec or "cycle_rows" in spec:
            raise ConfigError(f"config: experiment {exp}: an entry with one_host names its cells from the script's "
                              "rows file, and cannot have cells_from, budget_cells or cycle_rows")
    if not isinstance(spec.get("cell_seeds", False), bool):
        raise ConfigError(f"config: experiment {exp}: cell_seeds is true or false")
    gap = spec.get("kv_reference")
    if gap is not None:
        def text(cell: object) -> object:
            return {k: None if v is None else str(v) for k, v in cell.items()} if isinstance(cell, dict) else None

        planned = [text(c) for c in spec.get("cells", [])] if isinstance(spec.get("cells"), list) else []
        ok = isinstance(gap, dict) and not set(gap) - _KV_REFERENCE_KEYS and "area" in spec \
            and isinstance(gap.get("cells"), list) and gap["cells"] \
            and all(isinstance(c, dict) and text(c) in planned for c in gap["cells"]) \
            and text(gap.get("baseline")) in [text(c) for c in gap["cells"]] \
            and isinstance(gap.get("absent", []), list) and all(
                isinstance(i, dict) and set(i) == {"cell", "reason"} and isinstance(i["reason"], str)
                and i["reason"].strip() and text(i["cell"]) in [text(c) for c in gap["cells"]]
                for i in gap.get("absent", []))
        if not ok:
            raise ConfigError(f"config: experiment {exp}: kv_reference needs the entry's area, cells (planned cells "
                              "of the entry), baseline (one of them), and under absent a list of items with cell "
                              "(one of them) and reason")
    if not isinstance(spec.get("repeat_of", "x"), str) or spec.get("repeat_of") in ("", exp):
        raise ConfigError(f"config: experiment {exp}: repeat_of is the id of another experiment")
    above = spec.get("above_zero", [])
    if not isinstance(above, list) or any(
            not isinstance(a, dict) or set(a) != _ABOVE_ZERO_KEYS or not isinstance(a["cells"], list) or not a["cells"]
            or any(not isinstance(c, dict) or not c for c in a["cells"])
            or any(not isinstance(a[k], str) or not a[k] for k in ("column", "why")) for a in above):
        raise ConfigError(f"config: experiment {exp}: above_zero is a list of items with cells (a list of cells), "
                          "column and why")
    budget = spec.get("budget_cells")
    if budget is not None:
        percents = budget.get("percents") if isinstance(budget, dict) and set(budget) == _BUDGET_CELLS_KEYS else None
        if not isinstance(percents, list) or not percents or len(set(percents)) != len(percents) or any(
                not isinstance(p, int) or isinstance(p, bool) or not 0 < p < 100 for p in percents):
            raise ConfigError(f"config: experiment {exp}: budget_cells needs percents, a list of different whole "
                              "numbers above 0 and below 100")
        if "cells_from" in spec or "cycle_rows" in spec:
            raise ConfigError(f"config: experiment {exp}: an entry with budget_cells names its cells from its own "
                              "rows, and cannot have cells_from or cycle_rows")
    # optional_factors: factors that a row may lack, because its harness writes the key only
    # when it differs from the harness's default. Such a cell gets no token for the factor.
    optional = spec.get("optional_factors", [])
    if not isinstance(optional, list) or any(f not in factors for f in optional):
        raise ConfigError(f"config: experiment {exp}: optional_factors is a list of names from the entry's factors")
    host = spec.get("planned_host", {})
    if not isinstance(host, dict) or set(host) - {"instance_type", "gpu_class"} \
            or any(not isinstance(v, str) or not v for v in host.values()):
        raise ConfigError(f"config: experiment {exp}: planned_host takes instance_type and gpu_class, as text")
    _settle(exp, spec)


def slope_field(value: object) -> tuple[str, bool] | None:
    """A ``sample_slopes`` value as (memory.stat field, a poor fit stops the experiment). None: not valid."""
    if isinstance(value, str) and value:
        return value, True
    if isinstance(value, dict) and set(value) == {"field", "poor_fit"} and isinstance(value["field"], str) \
            and value["field"] and value["poor_fit"] == "no value":
        return value["field"], False
    return None


def _settle(exp: str, spec: dict) -> None:
    """Put the experiment's settled values into its planned cells.

    ``settled`` names a value once (the descriptor limit that the hosts
    settle from their limit cells). A planned cell refers to it as
    ``@<name>``. Two planned cells that become equal are one cell: the
    hosts do not run a cell twice.
    """
    settled = spec.get("settled", {})
    if not isinstance(settled, dict) or any(not isinstance(v, str) or not v for v in settled.values()):
        raise ConfigError(f"config: experiment {exp}: settled is an object of name to value, as text")
    if "cells" not in spec:
        if settled:
            raise ConfigError(f"config: experiment {exp}: settled values are for the planned cells (cells)")
        return
    cells: list[dict] = []
    used: set[str] = set()
    for cell in spec["cells"]:
        new = {}
        for factor, value in cell.items():
            if isinstance(value, str) and value.startswith("@"):
                if value[1:] not in settled:
                    raise ConfigError(f"config: experiment {exp}: a planned cell names {value}, and settled does "
                                      "not give that value")
                used.add(value[1:])
                value = settled[value[1:]]
            new[factor] = value
        if new not in cells:
            cells.append(new)
    unused = sorted(set(settled) - used)
    if unused:
        raise ConfigError(f"config: experiment {exp}: no planned cell uses the settled value(s) {unused}")
    spec["cells"] = cells


def replicate_label(seed: int, draw: str) -> str:
    """How a replicate is written in the config and the report.

    ``44``, ``44:t7`` with trace seed 7, ``44:r2`` for repeat 2 of a probe.
    """
    if draw == "":
        return str(seed)
    return f"{seed}:{draw}" if draw.startswith("r") else f"{seed}:t{draw}"


def _draws(plan: dict) -> list[str]:
    """The second part of a replicate: a trace seed, a repeat (written ``r<n>``), or nothing."""
    if "repeats" in plan:
        return [f"r{int(n)}" for n in plan["repeats"]]
    return [str(t) for t in plan.get("trace_seeds", [""])]


def planned(spec: dict) -> tuple[list[str], list[tuple[int, str]]]:
    """The plan of an experiment: its blocks and its replicates (seed, trace seed or repeat).

    A row without a block has the block ``""``, and a row without a trace
    seed or a repeat has ``""`` in its place. Every cell runs every replicate
    in every block.
    """
    plan = spec["replicates"]
    blocks = plan.get("blocks", [""])
    # "per cell": a cell's replicates all ran in the blocks of that cell (the sweep's reloads at
    # once), and two cells need not have the same blocks. The plan then names no block.
    blocks = [""] if blocks == BLOCKS_PER_CELL else [str(b) for b in blocks]
    return blocks, [(int(s), t) for s in plan["seeds"] for t in _draws(plan)]


def tail_replicates(spec: dict) -> list[tuple[int, str]]:
    """The replicates of the tail seeds: planned for the cells of ``replicates.tail.cells`` only."""
    plan = spec["replicates"]
    if "tail" not in plan:
        return []
    return [(int(s), t) for s in plan["tail"]["seeds"] for t in _draws(plan)]


def _check_plan(exp: str, spec: dict) -> None:
    """``replicates``, ``absent``, ``reruns`` and ``unbalanced_cells``. An experiment with rows must have ``replicates``."""
    plan = spec.get("replicates")
    if plan is None:
        if "absent" in spec or "unbalanced_cells" in spec or "reruns" in spec:
            raise ConfigError(f"config: experiment {exp}: absent, reruns and unbalanced_cells need replicates")
        return
    where = f"config: experiment {exp}: replicates"
    if not isinstance(plan, dict) or set(plan) - {"seeds", "trace_seeds", "repeats", "blocks", "unit", "tail"} \
            or "seeds" not in plan:
        raise ConfigError(f"{where} takes seeds, and trace_seeds, repeats and blocks when the rows name them, "
                          "unit and tail")
    if "repeats" in plan and "trace_seeds" in plan:
        raise ConfigError(f"{where} takes trace_seeds or repeats, not both")
    if plan.get("unit", "seed") not in REPLICATE_UNITS:
        raise ConfigError(f"{where}.unit is one of {REPLICATE_UNITS}")
    if "blocks" in plan and (plan.get("unit", "seed") in ("launch", "launch_and_fleet_file") or "reruns" in spec):
        raise ConfigError(f"{where}.blocks names blocks that every replicate ran in. It does not go with a unit "
                          "of one launch per replicate, or with reruns, where each replicate has one block")
    tail = plan.get("tail")
    if tail is not None:
        cells_ok = isinstance(tail, dict) and set(tail) == {"seeds", "cells"} and isinstance(tail["cells"], list) \
            and tail["cells"] and all(isinstance(c, dict) and c for c in tail["cells"])
        if not cells_ok:
            raise ConfigError(f"{where}.tail needs exactly seeds and cells (a list of cells, each factor to value)")
    for key, values in [(k, v) for k, v in plan.items()
                        if k not in ("unit", "tail") and not (k == "blocks" and v == BLOCKS_PER_CELL)] \
            + ([("tail.seeds", tail["seeds"])] if tail else []):
        whole = [isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in values] \
            if isinstance(values, list) else [False]
        text = [isinstance(v, str) and v != "" for v in values] if isinstance(values, list) else [False]
        numbers_only = key in ("seeds", "tail.seeds", "repeats")
        ok = all(whole) if numbers_only else all(w or t for w, t in zip(whole, text))
        if not values or not ok or len({str(v) for v in values}) != len(values):
            raise ConfigError(f"{where}.{key} is a list of different values, with at least one "
                              f"({'whole numbers' if numbers_only else 'whole numbers or text'})")
    if tail and set(tail["seeds"]) & set(plan["seeds"]):
        raise ConfigError(f"{where}.tail.seeds are seeds beyond the experiment's seeds, not one of them")
    labels = {replicate_label(s, t) for s, t in planned(spec)[1] + tail_replicates(spec)}
    reruns = spec.get("reruns", {})
    if not isinstance(reruns, dict):
        raise ConfigError(f"config: experiment {exp}: reruns is an object of replicate to block and reason")
    for label, entry in reruns.items():
        if label not in labels:
            raise ConfigError(f"config: experiment {exp}: reruns names {label!r}, which is not a planned replicate")
        if not isinstance(entry, dict) or set(entry) != {"block", "reason"} \
                or not all(isinstance(entry[k], str) and entry[k].strip() for k in ("block", "reason")):
            raise ConfigError(f"config: experiment {exp}: rerun of replicate {label} needs exactly block (the "
                              "block whose runs count) and reason, both as text")
    absent = spec.get("absent", {})
    if not isinstance(absent, dict):
        raise ConfigError(f"config: experiment {exp}: absent is an object of replicate to reason")
    for label, reason in absent.items():
        if label not in labels:
            raise ConfigError(f"config: experiment {exp}: absent names {label!r}, which is not a planned replicate "
                              f"(for example {sorted(labels)[0]!r})")
        if not isinstance(reason, str) or not reason.strip():
            raise ConfigError(f"config: experiment {exp}: absent replicate {label} needs a reason")
    # absent_cells: a replicate that is absent in named cells only. It leaves those cells and
    # stays in the others (a launch that ran its first cells and had no time for the rest).
    scoped = spec.get("absent_cells", [])
    if not isinstance(scoped, list) or any(
            not isinstance(e, dict) or set(e) != {"replicate", "cells", "reason"} or e["replicate"] not in labels
            or not isinstance(e["cells"], list) or not e["cells"] or any(not isinstance(c, dict) or not c for c in e["cells"])
            or not isinstance(e["reason"], str) or not e["reason"].strip() for e in scoped):
        raise ConfigError(f"config: experiment {exp}: absent_cells is a list of items with replicate (a planned "
                          "replicate), cells (a list of cells) and reason")
    if any(e["replicate"] in absent for e in scoped):
        raise ConfigError(f"config: experiment {exp}: a replicate is under absent (out of every cell) or under "
                          "absent_cells (out of named cells), not under both")
    cells = spec.get("unbalanced_cells", [])
    if not isinstance(cells, list):
        raise ConfigError(f"config: experiment {exp}: unbalanced_cells is a list of cell and reason")
    for entry in cells:
        if not isinstance(entry, dict) or set(entry) != {"cell", "reason"} or not isinstance(entry["cell"], dict):
            raise ConfigError(f"config: experiment {exp}: an unbalanced_cells entry needs exactly cell (factor "
                              "to value, as in a contrast) and reason")
        if not isinstance(entry["reason"], str) or not entry["reason"].strip():
            raise ConfigError(f"config: experiment {exp}: an unbalanced_cells entry needs a reason")


def _check_metrics(exp: str, metrics: object) -> None:
    """Every metric names its scale. A metric with no scale is an error."""
    if not isinstance(metrics, dict) or not metrics:
        raise ConfigError(f"config: experiment {exp}: metrics is an object of column name to scale and direction, "
                          "and it names at least one metric")
    for metric, mspec in metrics.items():
        if not isinstance(mspec, dict) or set(mspec) - _METRIC_KEYS:
            raise ConfigError(f"config: experiment {exp}: metric {metric} takes the keys {sorted(_METRIC_KEYS)}")
        if mspec.get("scale") not in SCALES:
            raise ConfigError(f"config: experiment {exp}: metric {metric} needs a scale, one of {SCALES}")
        if "better" in mspec and mspec["better"] not in DIRECTIONS:
            raise ConfigError(f"config: experiment {exp}: metric {metric}: better is one of {DIRECTIONS}")
        if mspec.get("spread", "interval") not in SPREADS:
            raise ConfigError(f"config: experiment {exp}: metric {metric}: spread is one of {SPREADS}")
        if not isinstance(mspec.get("no_event", "x"), str) or not mspec.get("no_event", "x"):
            raise ConfigError(f"config: experiment {exp}: metric {metric}: no_event is a column name")
        if not isinstance(mspec.get("column", "x"), str) or not mspec.get("column", "x") \
                or mspec.get("column") == metric:
            raise ConfigError(f"config: experiment {exp}: metric {metric}: column is the name of another row column")
        only = mspec.get("only", [{"x": 1}])
        if not isinstance(only, list) or not only or any(not isinstance(c, dict) or not c for c in only):
            raise ConfigError(f"config: experiment {exp}: metric {metric}: only is a list of cells, each factor "
                              "to value")
        native = naming.time_unit(metric)
        if native is None and "unit" in mspec:
            raise ConfigError(f"config: experiment {exp}: metric {metric} is not a time, so it takes no unit")
        if native is not None and mspec.get("unit") not in naming.UNITS:
            raise ConfigError(f"config: experiment {exp}: metric {metric} is a time and needs a unit, one of "
                              f"{naming.UNITS}; its macros carry the unit token")
        dec = mspec.get("decimals", 0)
        if isinstance(dec, bool) or not isinstance(dec, int) or not 0 <= dec <= 6:
            raise ConfigError(f"config: experiment {exp}: metric {metric}: decimals is a whole number from 0 to 6")


def _check_contrast(i: int, c: dict, experiments: dict[str, dict]) -> None:
    extra = set(c) - _CONTRAST_KEYS
    missing = {"experiment", "treatment", "baseline", "metrics"} - set(c)
    if extra or missing:
        raise ConfigError(f"config: contrast {i} has unknown key(s) {sorted(extra)} or lacks {sorted(missing)}")
    if c["experiment"] not in experiments:
        raise ConfigError(f"config: contrast {i} names experiment {c['experiment']}, which the config does not have")
    metrics = experiments[c["experiment"]]["metrics"]
    if not isinstance(c["metrics"], dict) or not c["metrics"]:
        raise ConfigError(f"config: contrast {i}: metrics is an object of column name to gain, ratio or diff")
    for metric, kind in c["metrics"].items():
        where = f"config: contrast {i}, metric {metric}"
        if metric not in metrics:
            raise ConfigError(f"{where}: the experiment's metrics do not name it, so it has no scale")
        if kind not in CONTRAST_KINDS:
            raise ConfigError(f"{where}: the statistic is one of {CONTRAST_KINDS}")
        scale = metrics[metric]["scale"]
        if scale == "linear" and kind != "diff":
            raise ConfigError(f"{where}: Gain and Ratio exist for log-scale metrics only; a linear metric gets diff")
        if scale == "log" and kind == "diff":
            raise ConfigError(f"{where}: a log-scale metric gets gain or ratio, not diff")
        if kind != "diff" and "better" not in metrics[metric]:
            raise ConfigError(f"{where}: the metric needs a direction (better: lower or higher) for its sign")
        # The gate's share is empty in a cell with no gate, so it is never compared with such a
        # cell: the difference would be the gate's own presence and not a load on it.
        plan = experiments[c["experiment"]].get("one_host", {}).get("cells", {})
        no_gate = sorted(name for side in ("treatment", "baseline") for name in [str(c[side].get("x_cell", ""))]
                         if name in plan and not plan[name].get("gate", True))
        if metric == GATE_SHARE_METRIC and no_gate:
            raise ConfigError(f"{where}: cell {' and cell '.join(no_gate)} has no gate, so its share of closed time "
                              "is empty and is never compared")


def _no_repeated_key(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """A JSON object of the config. A key that comes twice is an error.

    Python's reader keeps the last value of a repeated key without a word, so a
    second entry for an experiment, a metric or a run id would replace the first.
    """
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ConfigError(f"config: the key {key!r} comes twice in one object; each key is given once")
        out[key] = value
    return out


TOP_LEVEL_KEYS = ("about", "experiments", "contrasts", "returns", "recovery")


def load_config(path: Path | str | None) -> Config:
    """Read the config. No path means an empty config. An unknown key is an error."""
    if path is None:
        return Config()
    doc = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_no_repeated_key)
    # "returns" is the entry of E1 and "recovery" that of E3. Each has its own reader (analysis/e1_returns.py for
    # returns, analysis/e3_recovery.py for recovery), which checks it, and this build skips both.
    extra_top = set(doc) - set(TOP_LEVEL_KEYS)
    if extra_top:
        raise ConfigError(f"config: unknown top-level key(s) {sorted(extra_top)}")
    experiments = doc.get("experiments", {})
    contrasts = doc.get("contrasts", [])
    for exp, spec in experiments.items():
        _check_experiment(exp, spec)
        for entry in spec.get("cells_from", []):
            if entry["from"] not in experiments:
                raise ConfigError(f"config: experiment {exp}: cells_from names {entry['from']}, which the config "
                                  "does not have")
            if ("cycle_rows" in spec) != ("cycle_rows" in experiments[entry["from"]]):
                # The forks, freezes and times of the cycles are in the density row of such a run.
                raise ConfigError(f"config: experiment {exp}: cells_from reads {entry['from']}, and one of the two "
                                  "has runs with cycles (cycle_rows). The density row of a run with cycles is "
                                  "changed by the cycles and is never pooled with a row of a run without them")
    for i, c in enumerate(contrasts):
        _check_contrast(i, c, experiments)
    return Config(experiments, contrasts)
