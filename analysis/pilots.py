"""Build the numbers of the AWS pilots from their result files (``results/aws-pilots/``).

    python -m analysis.pilots --results results --out <folder>

It writes two files into ``--out``:

- ``numbers_pilots.tex``: one ``\\newcommand`` for each macro (``\\NumPilot...``).
- ``numbers_pilots.csv``: for each macro its value as printed and unrounded,
  and where it comes from: the file, the rows (as the conditions that pick
  them, and their count), the column, and the formula.

A macro is an arithmetic formula over one or more terms. A term picks the
rows of one result file by conditions on its columns, reads one column of
them (or the sum of several, or one column over another, row by row), and
takes one value of the rows: the only one (``value``), ``min``, ``max``,
``mean``, ``sum``, their ``count``, or the ``first`` or ``last`` in the
file's order (the harness writes its rows in the order of a run). A term that picks no row, a ``value``
term that picks more than one, and a cell with no number stop the build:
no macro is ever filled in. A few macros print text and no number
(``text_macro``): the one text that the picked rows hold in a column, or
fixed words for the end of that text. Rows with two texts, a text with no
known end, and a text that TeX reads as a command stop the build. The list
of macros is ``pilot_macros()`` below;
the same result files give the same two files, byte for byte.

A pilot number is a measurement of one to three runs with no interval. The
kit numbers (``python -m analysis``) do not read these files, and this
command does not read the kits' rows.
"""
from __future__ import annotations

import argparse
import ast
import csv
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import naming
from .loaders import number

PILOT_DIR = "aws-pilots"
NUMBERS_COLUMNS = ("macro", "printed", "value", "file", "rows", "row_count", "column", "formula", "what")
AGGREGATES = ("value", "min", "max", "mean", "sum", "count", "first", "last")  # first, last: in the file's order
TEXT = "text"  # a term of a text macro: the one text that its rows hold in a column
TEX_SPECIAL = set("\\{}%$&#_^~")  # a text with one of these does not go into a macro as it is


class PilotError(ValueError):
    """A result file of the pilots does not give a macro its value."""


@dataclass(frozen=True)
class Term:
    """Rows of one file, one column of them, and one value of those."""

    file: str
    where: tuple[tuple[str, object], ...]  # column -> a value, or ("min", x), ("max", x), ("in", (..))
    column: str | tuple[str, ...]  # one column, or several that are added row by row
    agg: str = "value"
    per: str = ""  # a column that the value of each row is divided by

    def text(self) -> str:
        column = self.column if isinstance(self.column, str) else " + ".join(self.column)
        return f"{self.agg}({column}{' / ' + self.per if self.per else ''})"

    def rows_text(self) -> str:
        def one(k: str, v: object) -> str:
            if isinstance(v, tuple):
                return f"{k} {'>=' if v[0] == 'min' else '<=' if v[0] == 'max' else 'in'} " + (
                    "|".join(map(str, v[1])) if v[0] == "in" else str(v[1]))
            return f"{k}={v}"
        return "; ".join(one(k, v) for k, v in self.where) or "every row"


@dataclass(frozen=True)
class PilotMacro:
    name: str
    terms: dict[str, Term]
    expr: str = "x"  # arithmetic over the terms' names: + - * / and numbers
    decimals: int = 0
    what: str = ""
    words: tuple[tuple[str, str], ...] = ()  # a text macro: (an end of the cell's text, the words to print for it)


def term(file: str, column: str | tuple[str, ...], agg: str = "value", per: str = "", **where: object) -> Term:
    if agg not in AGGREGATES:
        raise PilotError(f"unknown aggregate {agg!r}")
    return Term(file, tuple(where.items()), column, agg, per)


def macro(name: str, x: Term, decimals: int = 0, what: str = "", expr: str = "x", **more: Term) -> PilotMacro:
    return PilotMacro("NumPilot" + name, {"x": x, **more}, expr, decimals, what)


def text_macro(name: str, file: str, column: str, what: str = "", words: tuple[tuple[str, str], ...] = (), **where: object) -> PilotMacro:
    """A macro that prints text: the one text of a column in the picked rows, or the words for the end of that text."""
    return PilotMacro("NumPilot" + name, {"x": Term(file, tuple(where.items()), column, TEXT)}, what=what, words=words)


def term_text(tables: dict[str, list[dict[str, str]]], t: Term, name: str) -> tuple[str, int]:
    """The one text that the rows of a term hold in its column, and the count of those rows."""
    if t.file not in tables:
        raise PilotError(f"{name}: the result file {t.file} is not in results/{PILOT_DIR}")
    rows = [r for r in tables[t.file] if _matches(r, t.where, t.file)]
    texts = {r.get(str(t.column), "") for r in rows}
    if len(texts) != 1 or "" in texts:
        raise PilotError(f"{name}: the rows of {t.file} with {t.rows_text()} hold {len(texts)} texts in {t.column}, "
                         "and the macro reads one that is not empty")
    return texts.pop(), len(rows)


def evaluate(expr: str, values: dict[str, float]) -> float:
    """The value of an arithmetic expression over named values: + - * /, brackets and numbers only."""
    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in values:
            return values[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Div):
                if b == 0:
                    raise PilotError(f"the formula {expr} divides by 0")
                return a / b
            return a + b if isinstance(node.op, ast.Add) else a - b if isinstance(node.op, ast.Sub) else a * b
        raise PilotError(f"the formula {expr} holds something that is not + - * /, a number or a term's name")
    return walk(ast.parse(expr, mode="eval"))


@dataclass
class PilotResult:
    numbers: list[dict[str, str]] = field(default_factory=list)

    def printed(self) -> dict[str, str]:
        return {n["macro"]: n["printed"] for n in self.numbers}


def read_tables(results_dir: Path | str) -> dict[str, list[dict[str, str]]]:
    """Every CSV file of ``<results>/aws-pilots``, by file name. Every cell is text, as written."""
    folder = Path(results_dir) / PILOT_DIR
    if not folder.is_dir():
        raise PilotError(f"the folder results/{PILOT_DIR} does not exist")
    out = {}
    for path in sorted(folder.glob("*.csv")):
        with path.open(newline="", encoding="utf-8") as fh:
            out[path.name] = list(csv.DictReader(fh))
    return out


def _matches(row: dict[str, str], where: tuple[tuple[str, object], ...], file: str) -> bool:
    for column, want in where:
        if column not in row:
            raise PilotError(f"{file}: no column {column}")
        have = row[column]
        if isinstance(want, tuple):
            kind, bound = want
            if kind == "in":
                if have not in [str(b) for b in bound]:  # type: ignore[union-attr]
                    return False
                continue
            x = number(have)
            if x is None or (kind == "min" and x < bound) or (kind == "max" and x > bound):  # type: ignore[operator]
                return False
        elif have != str(want):
            return False
    return True


def term_value(tables: dict[str, list[dict[str, str]]], t: Term, name: str) -> tuple[float, int]:
    """The value of a term and the count of rows that it picked."""
    if t.file not in tables:
        raise PilotError(f"{name}: the result file {t.file} is not in results/{PILOT_DIR}")
    rows = [r for r in tables[t.file] if _matches(r, t.where, t.file)]
    if not rows:
        raise PilotError(f"{name}: no row of {t.file} has {t.rows_text()}")
    if t.agg == "count":
        return float(len(rows)), len(rows)
    if t.agg == "value" and len(rows) != 1:
        raise PilotError(f"{name}: {len(rows)} rows of {t.file} have {t.rows_text()}, and the macro reads one")
    xs = []
    for r in rows:
        columns = (t.column,) if isinstance(t.column, str) else t.column
        parts = [number(r.get(c)) for c in columns] + ([number(r.get(t.per))] if t.per else [])
        if None in parts:
            raise PilotError(f"{name}: a row of {t.file} with {t.rows_text()} has no number in "
                             f"{', '.join(columns)}{' or ' + t.per if t.per else ''}")
        x = math.fsum(parts[:len(columns)])  # type: ignore[arg-type]
        if t.per:
            if parts[-1] == 0:
                raise PilotError(f"{name}: a row of {t.file} has 0 in {t.per}")
            x /= parts[-1]  # type: ignore[operator]
        xs.append(x)
    value = {"value": lambda: xs[0], "first": lambda: xs[0], "last": lambda: xs[-1], "min": lambda: min(xs), "max": lambda: max(xs),
             "mean": lambda: math.fsum(xs) / len(xs), "sum": lambda: math.fsum(xs)}[t.agg]()
    return value, len(rows)


def _row_at(rows: list[dict[str, str]], cell: str, count: int) -> float:
    """The group's kernel memory in the one harness row of a run with ``count`` started VMs and the status ok, MiB."""
    picked = [r for r in rows if r["cell"] == cell and r["status"] == "ok" and number(r["n_ok"]) == count]
    if len(picked) != 1 or number(picked[0]["kernel_mb"]) is None:
        raise PilotError(f"{ROWS}: the run {cell} has {len(picked)} rows with {count} started VMs, the status ok and a kernel_mb, "
                         "and a slope reads one")
    return number(picked[0]["kernel_mb"])  # type: ignore[return-value]


def with_derived(tables: dict[str, list[dict[str, str]]]) -> dict[str, list[dict[str, str]]]:
    """The tables, and two more that the build works out from the harness's rows. Neither is a file.

    ``EARLY``: one row for each baseline run that an OOM kill stopped with
    swap that was not full, so at the kernel-memory floor. ``kernel_per_vm_mb``
    is the slope of the group's kernel memory between the harness's rows of
    ``EARLY_ROWS[0]`` and ``EARLY_ROWS[1]`` started VMs, ``floor_vms`` is the
    memory limit over it, and ``stop_over_floor`` is the run's live VMs at
    its stop over that floor. Each of these values is computed after the
    run, from the run's own rows.

    ``CHECKS``: one row for each setup check of 16 VMs. ``slope_mb`` is the
    slope between its rows of 8 and 16 started VMs, ``ratio_mb`` is the
    kernel memory at 16 VMs over 16, and ``fixed_mb`` is the kernel memory
    at 16 VMs less 16 times the slope: the part that does not grow with
    the count.

    The harness writes ``kernel_mb`` to 0.1 MiB, so a slope over 48 VMs is
    good to about 0.004 MiB, and one over 8 VMs to about 0.025 MiB.
    """
    if CELLS not in tables or ROWS not in tables:
        return tables
    out = dict(tables)
    lo, hi = EARLY_ROWS
    early = []
    for c in tables[CELLS]:
        if not (c["mode"] in BASELINE_MODES and c["status"].startswith("DONE:OOM") and c["swap_full_at_stop"] == "0"
                and (number(c["swap_gib"]) or 0) > 0 and c["batch"] in EARLY_BATCHES):
            continue
        stop = number(c["live_vms_at_stop"])
        if stop is None:
            raise PilotError(f"{CELLS}: the run {c['cell']} stopped at the floor and has no live_vms_at_stop")
        slope = (_row_at(tables[ROWS], c["cell"], hi) - _row_at(tables[ROWS], c["cell"], lo)) / (hi - lo)
        if slope <= 0:
            raise PilotError(f"{ROWS}: the kernel memory of the run {c['cell']} does not grow from {lo} to {hi} VMs")
        floor = LIMIT_MB / slope
        row = {"cell": c["cell"], "fd_limit": c["fd_limit"], "kernel_per_vm_mb": format(slope, ".10g"),
               "floor_vms": format(floor, ".10g"), "stop_vms": format(stop, ".10g"),
               "stop_over_floor": format(stop / floor, ".10g"), "stop_below_floor": str(int(stop < floor))}
        later = EARLY_LATER.get(int(number(c["fd_limit"]) or 0))
        if later is None:
            raise PilotError(f"{CELLS}: the run {c['cell']} stopped at the floor at a limit on open files that EARLY_LATER does not name")
        for name, (a, b) in zip(("mid", "late"), later):
            row[f"{name}_from"], row[f"{name}_to"] = str(a), str(b)
            row[f"{name}_kernel_per_vm_mb"] = format((_row_at(tables[ROWS], c["cell"], b) - _row_at(tables[ROWS], c["cell"], a)) / (b - a),
                                                     ".10g")
        early.append(row)
    out[EARLY] = early
    checks = []
    for cell in CHECK_CELLS:
        at8, at16 = _row_at(tables[ROWS], cell, 8), _row_at(tables[ROWS], cell, 16)
        slope = (at16 - at8) / 8
        checks.append({"cell": cell, "slope_mb": format(slope, ".10g"), "ratio_mb": format(at16 / 16, ".10g"),
                       "fixed_mb": format(at16 - 16 * slope, ".10g")})
    out[CHECKS] = checks
    # The end check of a freeze run that reached its target: the harness writes "CAP_OK:<passed>/<sample>" as the status
    # of the run's last row. It woke a sample of the sandboxes, and a sandbox that failed would have ended the run with
    # another status.
    ends = []
    for cell, _, _ in COPACK_RUNS:
        status = [c["status"] for c in tables[CELLS] if c["cell"] == cell]
        found = END_STATUS.fullmatch(status[0]) if len(status) == 1 else None
        if found is None:
            raise PilotError(f"{CELLS}: the freeze run {cell} has no status of the form CAP_OK:<passed>/<sample>")
        ends.append({"cell": cell, "passed": found.group(1), "sample": found.group(2)})
    out[END_CHECKS] = ends
    return out


def build_pilots(tables: dict[str, list[dict[str, str]]], macros: list[PilotMacro] | None = None) -> PilotResult:
    out = PilotResult()
    seen: set[str] = set()
    tables = with_derived(tables)
    for m in pilot_macros() if macros is None else macros:
        if m.name in seen or not m.name.isalpha():
            raise PilotError(f"{m.name}: a macro name has letters only and is used once")
        seen.add(m.name)
        if m.terms["x"].agg == TEXT:
            t = m.terms["x"]
            text, count = term_text(tables, t, m.name)
            printed = next((words for end, words in m.words if text.endswith(end)), "" if m.words else text)
            if not printed:
                raise PilotError(f"{m.name}: the text of {t.column} in {t.file} [{t.rows_text()}] "
                                 "has none of the ends that the macro knows")
            if TEX_SPECIAL & set(printed):
                raise PilotError(f"{m.name}: the text of {t.column} in {t.file} [{t.rows_text()}] "
                                 "holds a character that TeX reads as a command")
            out.numbers.append({"macro": m.name, "printed": printed, "value": text, "file": t.file, "rows": t.rows_text(),
                                "row_count": str(count), "column": str(t.column),
                                "formula": f"words for the end of text({t.column})" if m.words else f"text({t.column})", "what": m.what})
            continue
        values, counts = {}, {}
        for key, t in m.terms.items():
            values[key], counts[key] = term_value(tables, t, m.name)
        x = evaluate(m.expr, values)
        many = len(m.terms) > 1
        formula = m.expr if many else m.terms["x"].text() if m.expr == "x" else m.expr.replace("x", m.terms["x"].text())
        if many:
            formula += ", with " + "; ".join(f"{k} = {t.text()} of {t.file} [{t.rows_text()}]" for k, t in m.terms.items())
        first = m.terms["x"]
        out.numbers.append({
            # Ten significant digits: more than any pilot value has, and no long run of digits in the file.
            "macro": m.name, "printed": naming.fmt_value(x, m.decimals), "value": format(x, ".10g"),
            "file": " + ".join(sorted({f for t in m.terms.values() for f in DERIVED.get(t.file, (t.file,))})),
            "rows": first.rows_text(),
            "row_count": str(counts["x"]), "column": first.column if isinstance(first.column, str) else " + ".join(first.column),
            "formula": formula, "what": m.what})
    return out


def render_tex(result: PilotResult) -> str:
    head = ("% Numbers of the AWS pilots. Made by `python -m analysis.pilots` from results/aws-pilots/.\n"
            "% Do not edit: change a result file or the list of macros, and build again.\n")
    return head + "".join(f"\\newcommand{{\\{n['macro']}}}{{{n['printed']}}}% src=results/{PILOT_DIR}/{n['file']}\n"
                          for n in sorted(result.numbers, key=lambda n: n["macro"]))


def write(result: PilotResult, out_dir: Path | str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "numbers_pilots.tex").write_text(render_tex(result), encoding="utf-8")
    with (out_dir / "numbers_pilots.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(NUMBERS_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(result.numbers, key=lambda n: n["macro"]))


# ------------------------------------------------------------------ the macros

PAPER = {"batch": "batch 2 (paper setting)", "tuned": 0}  # the setting of the paper: 65,536 open files, untuned
SWAP_SIZES = ((0, "Zero"), (8, "Eight"), (32, "ThreeTwo"), (48, "FourEight"), (64, "SixFour"), (96, "NineSix"),
              (128, "OneTwoEight"))
STOP_FIELDS = (("pagetables", "Pagetables"), ("sec_pagetables", "SecPagetables"), ("slab_unreclaimable", "SlabUnreclaimable"),
               ("slab_reclaimable", "SlabReclaimable"), ("kernel_stack", "KernelStack"), ("percpu", "Percpu"),
               ("vmalloc", "Vmalloc"), ("kernel_other", "Other"), ("kernel", "Kernel"))
# The run of each column of the paper's table of fields: the limit on open files, its cell, its name token.
LIMIT_CELLS = ((4096, "noswap_nofile4k", "FourK"), (65536, "s096_a", "SixtyFiveK"), (1048576, "s096_r1", "OneM"))
RELOAD_CELLS = [(tier, t, ctx, c) for tier, t in (("2.0", "TierTwo"), ("6.0", "TierSix"))
                for ctx, c in ((8192, "CtxEightK"), (16384, "CtxSixteenK"), (24576, "CtxTwentyFourK"))]
LIMIT_MB = 5120  # memory.max of the sandbox group in every pilot run
TUNED_CELLS = ("tuned096_a", "tuned096_b", "tz096_a", "tzu096_a", "th096_a")
MIN_SAMPLES = 10  # a run with fewer one-second samples has no "live VMs at the stop" from the sampler
# The runs with fewer samples, apart from the setup checks: the cell, its name token, its limit on open files.
SHORT_RUNS = (("noswap_nofile4k", "FourK", "4,096"), ("noswap_a", "SixtyFiveK", "65,536"), ("noswap_r1", "OneM", "1,048,576"))
CELLS, ROWS, MODEL, FIT = "kvm_cells.csv", "kvm_rows.csv", "kvm_model.csv", "kvm_copack_fit.csv"
OH_VMS, OH_LLM, OH_HOST = "one_host_vms.csv", "one_host_llm.csv", "one_host_host.csv"
RELOAD, LAMBDA, PUNCH = "reload_sweep.csv", "lambda_resumes.csv", "hole_punch_runs.csv"
SOFT_LIMIT_MB = 4608  # memory.high of the three tuned runs that had a soft limit
# The cost model (kvm_model.csv): the five runs that its key cells_used names, and the setup checks of 16 VMs.
MODEL_CELLS = ("s032_r1", "s096_r1", "s048_r1", "s064_r1", "s128_r1")
CHECK_CELLS = ("smoke", "smoke (m2)", "smoke (m3)")
BASELINE_MODES = ("S0_noswap_golden", "S1_swap_8g_golden", "S2_swap_32g_golden", "S_swap_48g_golden", "S_swap_64g_golden",
                  "S_swap_96g_golden", "S_swap_128g_golden")
# The five tuned runs: the cell, its name token, and what the run's options turned on (the column extra_args).
TUNED_RUNS = (("tuned096_a", "ZswapCapSoftA", "zswap with a pool of 1,024 MiB and a soft limit, first run"),
              ("tuned096_b", "ZswapCapSoftB", "zswap with a pool of 1,024 MiB and a soft limit, second run"),
              ("tz096_a", "ZswapCap", "zswap with a pool of 1,024 MiB"),
              ("tzu096_a", "ZswapOnly", "zswap with no cap on its pool"),
              ("th096_a", "SoftOnly", "a soft limit and no zswap"))
# How a tuned run ended: the end of its status text, and the words for it.
TUNED_ENDS = (("timed out", "a call of the harness timed out"), ("Connection refused", "a connection of the harness was refused"))
# CoPack's four freeze runs: the cell, its name token, its target.
COPACK_RUNS = (("copack1024_a", "OneKSixtyFiveK", 1024), ("copack2048_a", "TwoKSixtyFiveK", 2048),
               ("copack1024_r1", "OneKOneM", 1024), ("copack2048_r1", "TwoKOneM", 2048))
# Two tables that the build works out from the harness's rows (with_derived): their names, and the files that they read.
EARLY, CHECKS = "the early rows of the runs at the floor", "the rows of the setup checks"
END_CHECKS = "the end checks of the freeze runs"
END_STATUS = re.compile(r"CAP_OK:(\d+)/(\d+)")
DERIVED = {EARLY: ("kvm_cells.csv", "kvm_rows.csv"), CHECKS: ("kvm_rows.csv",), END_CHECKS: ("kvm_cells.csv",)}
EARLY_ROWS = (16, 64)  # the two counts of started VMs between which a run's early slope is taken
EARLY_BATCHES = ("batch 1 (fd limit 1,048,576)", "batch 2 (paper setting)")  # the untuned baseline runs
EARLY_LIMITS = ((65536, "SixtyFiveK"), (1048576, "OneM"))
# Two later stretches of each run's ramp, (from, to) in started VMs, for the slope further on: every run at the
# limit has a harness row at each count (the runs at 1,048,576 stop near 456, so their last stretch ends at 384).
EARLY_LATER = {65536: ((64, 512), (512, 1536)), 1048576: ((64, 256), (256, 384))}
KERNEL_STEP_MB = 0.1  # the harness writes kernel_mb to 0.1 MiB, so each value is known to half of that
# The record of the prediction that was written before the runs at 65,536 open files (kvm_prediction.csv).
# No command makes this file: it is the record itself, and its values do not change.
PRED = "kvm_prediction.csv"
PRED_CHECK = "smoke"  # the setup check that gave the prediction its kernel memory for each VM: the record's key runs_before
LATER_CHECKS = ("smoke (m2)", "smoke (m3)")  # the setup checks of the two machines that started after the prediction
# The stops that the prediction puts where the swap is full: the swap size, its name token, the record's key.
PRED_SWAP_FULL = ((8, "Eight", "live_vms_swap_8"), (32, "ThreeTwo", "live_vms_swap_32"), (48, "FourEight", "live_vms_swap_48"))


def pilot_macros() -> list[PilotMacro]:
    """Every macro of the pilots. The order is the order of the paper's sections."""
    out: list[PilotMacro] = []
    swap = {**PAPER, "swap_gib": ("min", 1)}  # the runs with swap at the paper's setting
    floor = {**PAPER, "swap_gib": ("min", 64)}  # those that stopped with swap not full
    # --- the swap baseline by swap size (the table of swap sizes)
    for size, token in SWAP_SIZES:
        cell = {**PAPER, "mode": ("in", ("S0_noswap_golden",)) if size == 0 else ("in", (
            "S1_swap_8g_golden", "S2_swap_32g_golden", f"S_swap_{size}g_golden")), "swap_gib": size}
        for suffix, agg in (("Min", "min"), ("Max", "max")):
            out += [
                macro(f"Swap{token}Vms{suffix}", term(CELLS, "live_vms_at_stop", agg, **cell), 0,
                      f"swap {size} GiB: live VMs in the last sample before the first OOM kill, {agg} over the runs"),
                macro(f"Swap{token}SwapUsedGib{suffix}", term(CELLS, "swap_used_mb", agg, **cell), 1,
                      f"swap {size} GiB: swap in use in that sample, GiB, {agg}", expr="x / 1024"),
                macro(f"Swap{token}KernelSharePct{suffix}", term(CELLS, "kernel_mb", agg, **cell), 1,
                      f"swap {size} GiB: kernel memory in that sample as a share of the limit, {agg}",
                      expr=f"100 * x / {LIMIT_MB}"),
            ]
        out += [macro(f"Swap{token}Runs", term(CELLS, "cell", "count", **cell), 0, f"swap {size} GiB: runs"),
                macro(f"Swap{token}SwapFullRuns", term(CELLS, "swap_full_at_stop", "sum", **cell), 0,
                      f"swap {size} GiB: runs that stopped with swap full")]
    out += [
        macro("SwapRuns", term(CELLS, "cell", "count", **swap), 0, "runs with swap at the paper's setting"),
        macro("SwapFullRuns", term(CELLS, "swap_full_at_stop", "sum", **swap), 0, "of those, runs that stopped with swap full"),
        macro("FloorRuns", term(CELLS, "cell", "count", **floor, swap_full_at_stop=0), 0,
              "runs with 64 GiB of swap or more, all stopped with swap not full"),
        macro("FloorVmsMin", term(CELLS, "live_vms_at_stop", "min", **floor), 0, "live VMs at the stop, 64 GiB or more, min"),
        macro("FloorVmsMax", term(CELLS, "live_vms_at_stop", "max", **floor), 0, "the same, max"),
        macro("FloorVmsMean", term(CELLS, "live_vms_at_stop", "mean", **floor), 0, "the same, mean"),
        macro("FloorSwapUsedGibMin", term(CELLS, "swap_used_mb", "min", **floor), 1, "swap in use at the stop, GiB, min", expr="x / 1024"),
        macro("FloorSwapUsedGibMax", term(CELLS, "swap_used_mb", "max", **floor), 1, "the same, max", expr="x / 1024"),
        macro("FloorKernelSharePctMin", term(CELLS, "kernel_mb", "min", **floor), 1,
              "kernel memory at the stop as a share of the limit, min", expr=f"100 * x / {LIMIT_MB}"),
        macro("FloorKernelSharePctMax", term(CELLS, "kernel_mb", "max", **floor), 1, "the same, max", expr=f"100 * x / {LIMIT_MB}"),
        # --- the cost of one live VM
        macro("KernelPerVmRuns", term(CELLS, "cell", "count", **PAPER, mode=("in", (
            "S0_noswap_golden", "S1_swap_8g_golden", "S2_swap_32g_golden", "S_swap_48g_golden", "S_swap_64g_golden",
            "S_swap_96g_golden", "S_swap_128g_golden"))), 0, "baseline runs at the paper's setting, with and without swap"),
        macro("KernelPerVmMin", term(CELLS, "kernel_per_vm_mb", "min", **PAPER, mode=("in", (
            "S0_noswap_golden", "S1_swap_8g_golden", "S2_swap_32g_golden", "S_swap_48g_golden", "S_swap_64g_golden",
            "S_swap_96g_golden", "S_swap_128g_golden"))), 3, "kernel memory for each live VM at the stop, MiB, min over those runs"),
        macro("KernelPerVmMax", term(CELLS, "kernel_per_vm_mb", "max", **PAPER, mode=("in", (
            "S0_noswap_golden", "S1_swap_8g_golden", "S2_swap_32g_golden", "S_swap_48g_golden", "S_swap_64g_golden",
            "S_swap_96g_golden", "S_swap_128g_golden"))), 3, "the same, max"),
        macro("KernelPerVm", term(CELLS, "kernel_per_vm_mb", "mean", **PAPER, mode=("in", (
            "S0_noswap_golden", "S1_swap_8g_golden", "S2_swap_32g_golden", "S_swap_48g_golden", "S_swap_64g_golden",
            "S_swap_96g_golden", "S_swap_128g_golden"))), 2, "the same, mean"),
        macro("RamSwapPerVmMin", term(CELLS, "slope_anon_plus_swap_mb", "min", **swap), 1,
              "RAM and swap for each VM, MiB: the slope of anon plus swap over the VM count of a run, min over the runs with swap"),
        macro("RamSwapPerVmMax", term(CELLS, "slope_anon_plus_swap_mb", "max", **swap), 1, "the same, max"),
        macro("RamSwapPerVm", term(CELLS, "slope_anon_plus_swap_mb", "mean", **swap), 1, "the same, mean"),
        # --- the model (a prediction, not a measurement)
        macro("ModelFloorVms", term(MODEL, "value", key="floor_live_vms_predicted_default_limit"), 0,
              "the model's floor in live VMs: a prediction"),
        macro("ModelFloorSwapGib", term(MODEL, "value", key="swap_gib_needed_to_reach_floor"), 1,
              "the model's swap in use at the floor, GiB: a prediction"),
        macro("ModelKernelPerVm", term(MODEL, "value", key="kernel_mb_per_vm_default_limit_smoke_16vms"), 3,
              "the kernel memory for each VM that the model was fed with, MiB (the setup check of 16 VMs)"),
    ]
    # --- kernel memory by field at three limits on open files (the table of fields)
    for limit, cell, token in LIMIT_CELLS:
        out.append(macro(f"Limit{token}Vms", term(CELLS, "live_vms_at_stop", cell=cell), 0,
                         f"limit {limit}: live VMs at the stop of the column's run ({cell})"))
        for column, name in STOP_FIELDS:
            out.append(macro(f"Limit{token}{name}PerVm", term(CELLS, f"{column}_per_vm_mb", cell=cell), 3,
                             f"limit {limit}: {column} for each live VM at the stop, MiB ({cell})"))
    out += [
        macro("LimitSixtyFiveKPageTablesBothPerVm", term(CELLS, ("pagetables_per_vm_mb", "sec_pagetables_per_vm_mb"), cell="s096_a"), 2,
              "limit 65,536: pagetables plus sec_pagetables for each live VM, MiB"),
        macro("LimitOneMKernelPerVmMean", term(CELLS, "kernel_per_vm_mb", "mean", batch="batch 1 (fd limit 1,048,576)",
                                         mode=("in", ("S0_noswap_golden", "S1_swap_8g_golden", "S2_swap_32g_golden", "S_swap_48g_golden",
                                                      "S_swap_64g_golden", "S_swap_96g_golden", "S_swap_128g_golden"))), 1,
              "limit 1,048,576: kernel memory for each live VM, MiB, mean over the seven baseline runs"),
        macro("LimitOneMFloorVmsMin", term(CELLS, "live_vms_at_stop", "min", batch="batch 1 (fd limit 1,048,576)", swap_gib=("min", 32)), 0,
              "limit 1,048,576: live VMs at the stop with 32 GiB of swap or more, min"),
        macro("LimitOneMFloorVmsMax", term(CELLS, "live_vms_at_stop", "max", batch="batch 1 (fd limit 1,048,576)", swap_gib=("min", 32)), 0,
              "the same, max"),
        macro("LimitOneMFloorRuns", term(CELLS, "cell", "count", batch="batch 1 (fd limit 1,048,576)", swap_gib=("min", 32),
                                       swap_full_at_stop=0), 0, "the same: runs, all with swap not full"),
        # Bytes for each slot of the limit, from the step in kernel memory for each VM between two limits.
        macro("SlotBytesNoSwapLow", term(CELLS, "kernel_per_vm_mb", cell="noswap_a"), 2,
              "bytes for each slot, 4,096 to 65,536, from the two runs without swap",
              expr="(x - y) * 1048576 / (65536 - 4096)", y=term(CELLS, "kernel_per_vm_mb", cell="noswap_nofile4k")),
        macro("SlotBytesNoSwapHigh", term(CELLS, "kernel_per_vm_mb", cell="noswap_r1"), 2,
              "bytes for each slot, 65,536 to 1,048,576, from the two runs without swap",
              expr="(x - y) * 1048576 / (1048576 - 65536)", y=term(CELLS, "kernel_per_vm_mb", cell="noswap_a")),
        macro("SlotBytesTableLow", term(CELLS, "kernel_per_vm_mb", cell="s096_a"), 2,
              "bytes for each slot, 4,096 to 65,536, from the runs of the table of fields",
              expr="(x - y) * 1048576 / (65536 - 4096)", y=term(CELLS, "kernel_per_vm_mb", cell="noswap_nofile4k")),
        macro("SlotBytesTableHigh", term(CELLS, "kernel_per_vm_mb", cell="s096_r1"), 2,
              "bytes for each slot, 65,536 to 1,048,576, from the runs of the table of fields",
              expr="(x - y) * 1048576 / (1048576 - 65536)", y=term(CELLS, "kernel_per_vm_mb", cell="s096_a")),
        macro("LimitShareOfKernelPerVm", term(CELLS, ("slab_unreclaimable_per_vm_mb", "vmalloc_per_vm_mb"), cell="s096_a"), 2,
              "MiB for each VM at 65,536 that the limit adds over 4,096: slab_unreclaimable plus vmalloc, less the same at 4,096",
              expr="x - y", y=term(CELLS, ("slab_unreclaimable_per_vm_mb", "vmalloc_per_vm_mb"), cell="noswap_nofile4k")),
        # --- the run without swap: the sampler's count against the harness's rows
        macro("NoSwapSamplerVms", term(CELLS, "live_vms_at_stop", cell="noswap_a"), 0,
              "no swap: VM processes in the last one-second sample before the first kill"),
        macro("NoSwapSamplerMemoryMb", term(CELLS, "memory_current_mb", cell="noswap_a"), 1, "no swap: memory.current in that sample, MiB"),
        macro("NoSwapSamples", term(CELLS, "samples", cell="noswap_a"), 0, "no swap: samples in the whole run"),
        macro("NoSwapLaunchedOk", term(CELLS, "n_ok", cell="noswap_a"), 0, "no swap: VMs started before the first kill was seen"),
        macro("NoSwapLiveAfterKills", term(CELLS, "live_after_run", cell="noswap_a"), 0, "no swap: live VMs after the kills"),
        macro("NoSwapRamPerVm", term(ROWS, "ram_cur_mb", cell="noswap_a", n_ok=96), 1,
              "no swap: memory.current for each VM with 96 VMs live, MiB (the last row before the limit)", expr="x / 96"),
        macro("NoSwapVmsByRamPerVm", term(ROWS, "ram_cur_mb", cell="noswap_a", n_ok=96), 0,
              "no swap: the limit over that cost, in VMs", expr=f"{LIMIT_MB} / (x / 96)"),
    ]
    # --- runs too short for the one-second sampler: the stop from the harness's own rows.
    # A run with fewer than MIN_SAMPLES samples has no "live VMs at the stop": its last sample
    # before the kill can be a second old. The harness's rows bracket the stop: the last row with
    # no kill, and the first row with one. The three runs without swap are such runs.
    for cell, token, limit in SHORT_RUNS:
        calm, killed = {"cell": cell, "oom_kills": 0}, {"cell": cell, "oom_kills": ("min", 1)}
        what = f"no swap, limit {limit} ({cell})"
        out += [
            macro(f"NoSwap{token}Samples", term(CELLS, "samples", cell=cell), 0, f"{what}: one-second samples in the whole run"),
            macro(f"NoSwap{token}RunSec", term(CELLS, "elapsed_s", cell=cell), 2, f"{what}: the run's time, s"),
            macro(f"NoSwap{token}SamplerVms", term(CELLS, "live_vms_at_stop", cell=cell), 0,
                  f"{what}: VM processes in the last sample before the first kill. Not a stop: the run is too short"),
            macro(f"NoSwap{token}StartedNoKill", term(ROWS, "n_ok", "last", **calm), 0,
                  f"{what}: started VMs in the harness's last row with no kill"),
            macro(f"NoSwap{token}StartedAtKill", term(ROWS, "n_ok", "first", **killed), 0,
                  f"{what}: started VMs in the harness's first row with a kill"),
            macro(f"NoSwap{token}Kills", term(ROWS, "oom_kills", "first", **killed), 0, f"{what}: OOM kills in that row"),
            macro(f"NoSwap{token}LiveAfterKills", term(ROWS, "live_vms", "first", **killed), 0,
                  f"{what}: live VMs in that row, after the kills"),
            macro(f"NoSwap{token}RamPerVm", term(ROWS, "ram_cur_mb", "last", per="n_ok", **calm), 1,
                  f"{what}: memory.current for each VM in the last row with no kill, MiB"),
            macro(f"NoSwap{token}VmsByRamPerVm", term(ROWS, "ram_cur_mb", "last", per="n_ok", **calm), 0,
                  f"{what}: the limit of {LIMIT_MB} MiB over that cost, in VMs", expr=f"{LIMIT_MB} / x"),
            macro(f"NoSwap{token}KernelPerVm", term(ROWS, "kernel_mb", "last", per="n_ok", **calm), 3,
                  f"{what}: the group's kernel memory for each VM in the last row with no kill, MiB"),
            macro(f"NoSwap{token}PagetablesPerVm", term(ROWS, "pagetables_mb", "last", per="n_ok", **calm), 3,
                  f"{what}: the harness's page-table column for each VM in that row, MiB"),
            macro(f"NoSwap{token}KernelSharePct", term(ROWS, "kernel_mb", "last", **calm), 1,
                  f"{what}: kernel memory in that row as a share of the limit", expr=f"100 * x / {LIMIT_MB}"),
        ]
    low = term(ROWS, "kernel_mb", "last", per="n_ok", cell="noswap_nofile4k", oom_kills=0)
    mid = term(ROWS, "kernel_mb", "last", per="n_ok", cell="noswap_a", oom_kills=0)
    high = term(ROWS, "kernel_mb", "last", per="n_ok", cell="noswap_r1", oom_kills=0)
    out += [
        macro("SlotBytesRowsLow", mid, 2, "bytes for each slot, 4,096 to 65,536, from the harness's rows of the two runs without swap",
              expr="(x - y) * 1048576 / (65536 - 4096)", y=low),
        macro("SlotBytesRowsHigh", high, 2, "bytes for each slot, 65,536 to 1,048,576, from the harness's rows",
              expr="(x - y) * 1048576 / (1048576 - 65536)", y=mid),
        macro("ShortRuns", term(CELLS, "cell", "count", samples=("max", MIN_SAMPLES - 1), n_ok=("min", 17)), 0,
              f"runs with fewer than {MIN_SAMPLES} samples, the setup checks of 16 VMs apart"),
        # --- the count of runs behind each column of the table of fields
        *[macro(f"Limit{token}Runs", term(CELLS, "cell", "count", cell=cell), 0, f"limit {limit}: runs behind the column ({cell})")
          for limit, cell, token in LIMIT_CELLS],
        # --- tuned swap (not a result of the paper: five runs that the harness gave up)
        macro("TunedRuns", term(CELLS, "cell", "count", cell=("in", TUNED_CELLS)), 0,
              "runs at 96 GiB with zswap, with a soft limit (memory.high) or with both"),
        macro("TunedOomKills", term(CELLS, "oom_kills", "sum", cell=("in", TUNED_CELLS)), 0, "OOM kills in those runs"),
        macro("TunedAtHardLimitRuns", term(CELLS, "cell", "count", cell=("in", TUNED_CELLS), memory_high_mb="",
                                         memory_current_mb=("min", LIMIT_MB - 1)), 0,
              "of those, runs with no soft limit that were within 1 MiB of memory.max when the harness gave up"),
        macro("TunedSoftLimitRuns", term(CELLS, "cell", "count", cell=("in", TUNED_CELLS), memory_high_mb="4608.0"), 0,
              "of those, runs with a soft limit of 4,608 MiB (two were at it and one was above it)"),
        # The split of those three by memory.current when the harness gave up: within 1 MiB of the soft limit, or above that.
        macro("TunedAtSoftLimitRuns", term(CELLS, "cell", "count", cell=("in", TUNED_CELLS), memory_high_mb="4608.0",
                                         memory_current_mb=("min", SOFT_LIMIT_MB - 1)), 0,
              "of the runs with a soft limit, those within 1 MiB of it when the harness gave up", expr="x - y",
              y=term(CELLS, "cell", "count", cell=("in", TUNED_CELLS), memory_high_mb="4608.0",
                     memory_current_mb=("min", SOFT_LIMIT_MB + 1))),
        macro("TunedAboveSoftLimitRuns", term(CELLS, "cell", "count", cell=("in", TUNED_CELLS), memory_high_mb="4608.0",
                                            memory_current_mb=("min", SOFT_LIMIT_MB + 1)), 0,
              "of the runs with a soft limit, those more than 1 MiB above it when the harness gave up"),
        macro("TunedZswapOnlyVms", term(CELLS, "live_vms_at_stop", cell="tzu096_a"), 0,
              "zswap with no cap: VM processes when the harness gave up"),
        macro("TunedZswapOnlyKernelSharePct", term(CELLS, "kernel_mb", cell="tzu096_a"), 1,
              "the same run: kernel memory as a share of the limit", expr=f"100 * x / {LIMIT_MB}"),
    ]
    # --- CoPack's runs of 1,024 and 2,048 VMs at the paper's setting
    big, ramp = {"cell": "copack2048_a"}, {"n_ok": ("min", 128), "status": "ok"}
    both = {"cell": ("in", ("copack1024_a", "copack2048_a"))}
    out += [
        macro("CopackCreated", term(CELLS, "n_ok", **big), 0, "CoPack, target 2,048: VMs created and frozen or live"),
        macro("CopackOomKills", term(CELLS, "oom_kills", **big), 0, "the same run: OOM kills"),
        macro("CopackSwapPeakMb", term(ROWS, "swap_peak_mb", "max", **big), 0, "the same run: swap peak, MiB"),
        macro("CopackLiveMin", term(ROWS, "live_vms", "min", **big, **ramp), 0,
              "the same run: live VMs in the harness's rows from 128 VMs on, min"),
        macro("CopackLiveMax", term(ROWS, "live_vms", "max", **big, **ramp), 0, "the same, max"),
        macro("CopackLiveAtTarget", term(ROWS, "live_vms", **big, n_ok=2048, status="ok"), 0,
              "the same run: live VMs when 2,048 were created"),
        macro("CopackFrozenAtTarget", term(ROWS, "live_vms", **big, n_ok=2048, status="ok"), 0,
              "the same run: frozen VMs when 2,048 were created", expr="2048 - x"),
        macro("CopackRamPeakMb", term(ROWS, "ram_peak_mb", "max", **big), 0, "the same run: peak of memory.current, MiB"),
        macro("CopackRamPerLiveVm", term(ROWS, "ram_peak_mb", "max", **big), 0,
              "the same run: the peak over the live VMs when 2,048 were created, MiB", expr="x / y",
              y=term(ROWS, "live_vms", **big, n_ok=2048, status="ok")),
        macro("CopackKernelPerLiveVm", term(ROWS, "kernel_mb", "mean", per="live_vms", **big, **ramp), 1,
              "the same run: the group's kernel memory over its live VMs, MiB, mean over the rows from 128 VMs on"),
        # Kernel memory for each frozen VM with the live count held fixed: the fit of each run on its
        # live and its frozen count together (kvm_copack_fit.csv). The slope over the frozen count
        # alone moves with the choice of rows, and no macro prints it.
        macro("CopackFitRuns", term(FIT, "cell", "count"), 0, "CoPack runs with a fit of kernel memory on the live and the frozen count"),
        macro("CopackFrozenVmKernelMibMin", term(FIT, "kernel_mb_per_frozen_vm", "min"), 4,
              "kernel memory for each frozen VM with the live count held fixed, MiB: the smallest of the four runs"),
        macro("CopackFrozenVmKernelMibMax", term(FIT, "kernel_mb_per_frozen_vm", "max"), 4, "the same, the largest of the four runs"),
        macro("CopackFrozenVmKernelMibSixtyFiveKMin", term(FIT, "kernel_mb_per_frozen_vm", "min", fd_limit=65536), 4,
              "the same, the smaller of the two runs at 65,536 open files"),
        macro("CopackFrozenVmKernelMibSixtyFiveKMax", term(FIT, "kernel_mb_per_frozen_vm", "max", fd_limit=65536), 4,
              "the same, the larger of the two runs at 65,536 open files"),
        macro("CopackFitLiveVmKernelMibMin", term(FIT, "kernel_mb_per_live_vm", "min", fd_limit=65536), 2,
              "kernel memory for each live VM from the same fit, MiB: the smaller of the two runs at 65,536 open files"),
        macro("CopackFitLiveVmKernelMibMax", term(FIT, "kernel_mb_per_live_vm", "max", fd_limit=65536), 2, "the same, the larger"),
        macro("CopackFitLiveVmKernelMibOneMMin", term(FIT, "kernel_mb_per_live_vm", "min", fd_limit=1048576), 2,
              "the same at 1,048,576 open files, the smaller of the two runs"),
        macro("CopackFitLiveVmKernelMibOneMMax", term(FIT, "kernel_mb_per_live_vm", "max", fd_limit=1048576), 2, "the same, the larger"),
        macro("CopackFitRowsMin", term(FIT, "rows_used", "min"), 0, "rows of the harness in a run's fit, the fewest"),
        macro("CopackFitRowsMax", term(FIT, "rows_used", "max"), 0, "the same, the most"),
        macro("CopackFrozenMax", term(CELLS, "copack_frozen_hi", "max", **both), 0, "the largest count of frozen VMs in that slope"),
        macro("CopackDiskGibAtOneKMin", term(ROWS, "disk_delta_gb", "min", **both, n_ok=1024, status="ok"), 1,
              "disk use when 1,024 VMs were created, GiB, min of the two runs"),
        macro("CopackDiskGibAtOneKMax", term(ROWS, "disk_delta_gb", "max", **both, n_ok=1024, status="ok"), 1, "the same, max"),
        macro("CopackDiskGibAtTwoK", term(ROWS, "disk_delta_gb", **big, n_ok=2048, status="ok"), 1,
              "disk use when 2,048 VMs were created, GiB"),
        macro("CopackDiskMibPerVmAtTwoK", term(ROWS, "disk_delta_gb", **big, n_ok=2048, status="ok"), 1,
              "the same for each created VM, MiB (1 GiB is 1,024 MiB)", expr="x * 1024 / 2048"),
        macro("CopackDiskMibPerFrozenVm", term(ROWS, "disk_delta_gb", **big, n_ok=2048, status="ok"), 1,
              "the same for each frozen VM, MiB", expr="x * 1024 / (2048 - y)",
              y=term(ROWS, "live_vms", **big, n_ok=2048, status="ok")),
        macro("CopackDiskMibPerVmAtOneKMin", term(ROWS, "disk_delta_gb", "min", **both, n_ok=1024, status="ok"), 1,
              "disk use for each created VM at 1,024, MiB, min of the two runs", expr="x * 1024 / 1024"),
        macro("CopackDiskMibPerVmAtOneKMax", term(ROWS, "disk_delta_gb", "max", **both, n_ok=1024, status="ok"), 1, "the same, max",
              expr="x * 1024 / 1024"),
        macro("CopackWakeColumnPNineFiveSecMin", term(CELLS, "wake_p95_ms", "min", **both), 1,
              "the harness's wake column at p95, s, min of the two runs (it mixes first starts with wakes)", expr="x / 1000"),
        macro("CopackWakeColumnPNineFiveSecMax", term(CELLS, "wake_p95_ms", "max", **both), 1, "the same, max", expr="x / 1000"),
    ]
    # --- the one-host pilot
    beside, alone = {"run": "with_vllm_256"}, {"run": "alone_256"}
    done = {"n_ok": 256, "status": "CAP_OK:100/100"}
    window = "monitor.vms_beside_vllm_n_256."
    out += [
        macro("OneHostVms", term(OH_VMS, "n_ok", **beside, **done), 0, "one host: microVMs created beside the server"),
        macro("OneHostOomKills", term(OH_VMS, "oom_kills", "max", **beside), 0, "one host: OOM kills of that run"),
        macro("OneHostLiveMin", term(OH_VMS, "live_vms", "min", **beside, n_ok=("min", 96), status="ok"), 0,
              "one host: live VMs in the rows from 96 VMs on, min"),
        macro("OneHostLiveMax", term(OH_VMS, "live_vms", "max", **beside, n_ok=("min", 96), status="ok"), 0, "the same, max"),
        macro("OneHostRamPeakMb", term(OH_VMS, "ram_peak_mb", "max", **beside), 0, "one host: peak of the VMs' memory.current, MiB"),
        macro("OneHostRampSecBeside", term(OH_VMS, "elapsed_s", **beside, **done), 1, "one host: the run to 256 VMs beside the server, s"),
        macro("OneHostRampSecAlone", term(OH_VMS, "elapsed_s", **alone, **done), 1, "one host: the same run alone, s"),
        macro("OneHostTtftPFiveZeroMsBeside", term(OH_LLM, "ttft_p50_ms", phase="with_density"), 0,
              "one host: time to first token at p50 beside the VM runs, ms"),
        macro("OneHostTtftPFiveZeroMsAloneAfter", term(OH_LLM, "ttft_p50_ms", phase="alone2"), 0, "the same, alone afterwards"),
        macro("OneHostTtftPFiveZeroMsAloneBefore", term(OH_LLM, "ttft_p50_ms", phase="alone1"), 0, "the same, alone before"),
        macro("OneHostTtftPNineFiveMsBeside", term(OH_LLM, "ttft_p95_ms", phase="with_density"), 0,
              "one host: time to first token at p95 beside the VM runs, ms"),
        macro("OneHostTtftPNineFiveMsAloneAfter", term(OH_LLM, "ttft_p95_ms", phase="alone2"), 0,
              "one host: time to first token at p95 in the load phase after the VM runs, ms"),
        macro("OneHostTtftPNineFiveMsAloneBefore", term(OH_LLM, "ttft_p95_ms", phase="alone1"), 0,
              "one host: time to first token at p95 in the load phase before the VM runs, ms"),
        macro("OneHostLlmErrors", term(OH_LLM, "errors", "sum"), 0, "one host: failed requests in all four load phases"),
        macro("OneHostLlmRequestsBeside", term(OH_LLM, "n", phase="with_density"), 0, "one host: requests beside the VM runs"),
        macro("OneHostStreams", term(OH_HOST, "value", key="streams_beside_the_vms"), 0, "one host: closed-loop streams"),
        macro("OneHostCpuPctBeside", term(OH_HOST, "value", key=window + "cpu_user_mean"), 1,
              "one host: mean CPU use beside the server, user plus system, %", expr="x + y",
              y=term(OH_HOST, "value", key=window + "cpu_sys_mean")),
        macro("OneHostCpuIowaitPctBeside", term(OH_HOST, "value", key=window + "cpu_iowait_mean"), 1,
              "one host: mean I/O wait in the same window, %"),
        macro("OneHostMemoryPressureMax", term(OH_HOST, "value", key=window + "psi_memory_avg10_max"), 2,
              "one host: largest memory pressure (avg10) in the same window"),
        macro("OneHostCpuTierGib", term(OH_HOST, "value", key="cpu_tier_bytes"), 1, "one host: the server's CPU tier, GiB",
              expr="x / 1073741824"),
    ]
    # --- the reload sweep
    for tier, t, ctx, c in RELOAD_CELLS:
        row = {"tier_gib": tier, "ctx_tokens": ctx}
        out += [macro(f"Reload{t}{c}PrefillMs", term(RELOAD, "cold_ms", **row), 0,
                      f"tier {tier} GiB, {ctx} tokens: prefill from an empty cache, ms"),
                macro(f"Reload{t}{c}ReloadMs", term(RELOAD, "reload_ms", **row), 0, "the same cell: reload of offloaded KV, ms"),
                macro(f"Reload{t}{c}Ratio", term(RELOAD, "cold_ms", **row), 2, "the same cell: prefill over reload",
                      expr="x / y", y=term(RELOAD, "reload_ms", **row)),
                macro(f"Reload{t}{c}Runs", term(RELOAD, "runs", **row), 0, "the same cell: runs")]
    # --- the resumes of Lambda MicroVMs
    short, long_ = {"part": "e5", "gap_s": ("max", 300)}, {"part": "e5", "gap_s": ("min", 900)}
    out += [
        macro("LambdaCells", term(LAMBDA, "resumes", "count", part="e5"), 0, "Lambda: cells of heap and idle gap"),
        macro("LambdaResumesPerCellMin", term(LAMBDA, "ok", "min"), 0, "Lambda: resumes that ended well in a cell, min over all cells"),
        macro("LambdaResumeSecShortGapMin", term(LAMBDA, "resume_median_ms", "min", **short), 2,
              "Lambda: median resume, s, idle gaps of 10 s to 5 min, min over the cells", expr="x / 1000"),
        macro("LambdaResumeSecShortGapMax", term(LAMBDA, "resume_median_ms", "max", **short), 2, "the same, max", expr="x / 1000"),
        macro("LambdaResumeSecLongGapMin", term(LAMBDA, "resume_median_ms", "min", **long_), 2,
              "Lambda: median resume, s, idle gaps of 15 to 60 min, min over the cells", expr="x / 1000"),
        macro("LambdaResumeSecLongGapMax", term(LAMBDA, "resume_median_ms", "max", **long_), 2, "the same, max", expr="x / 1000"),
        macro("LambdaResumeSecByHeapMin", term(LAMBDA, "resume_median_ms", "min", part="e5", gap_s=60), 2,
              "Lambda: median resume, s, heaps of 0 to 1,024 MiB at a gap of 60 s, min", expr="x / 1000"),
        macro("LambdaResumeSecByHeapMax", term(LAMBDA, "resume_median_ms", "max", part="e5", gap_s=60), 2, "the same, max",
              expr="x / 1000"),
        macro("LambdaHeapMibMax", term(LAMBDA, "heap_mib", "max", part="e5"), 0, "Lambda: the largest heap, MiB"),
        macro("LambdaGapSecMax", term(LAMBDA, "gap_s", "max", part="e5"), 0, "Lambda: the longest idle gap, s"),
    ]
    # --- the hole-punch probe on the L4: prompts of the second pass whose text is not the text of the first pass
    for run, token, what in (("q1_punch", "", "the run with the hole"), ("q1_control", "Control", "the control run, with no hole")):
        last = {"launch": "l4", "run": run, "phase": "fill_pass2"}
        out += [
            macro(f"HolePunch{token}Prompts", term(PUNCH, "prompts", **last), 0,
                  f"hole punch on the L4, {what}: prompts of the second pass"),
            macro(f"HolePunch{token}OtherText", term(PUNCH, "prompts", **last), 0,
                  f"hole punch on the L4, {what}: prompts of the second pass that got another text than in the first pass",
                  expr="x - y", y=term(PUNCH, "same_text_as_first_pass", **last)),
        ]
    # --- the cost model again, from its inputs: the floor is the limit over the kernel memory for each VM, and the
    # swap at the floor is the floor times the RAM and swap for each VM (floor * (kernel + swappable) - limit is the same).
    fed_kernel = term(MODEL, "value", key="kernel_mb_per_vm_default_limit_smoke_16vms")
    fed_swappable = term(MODEL, "value", key="swappable_mb_per_vm")
    measured = term(CELLS, "kernel_per_vm_mb", cell="s096_a")  # the run of the table of fields at 65,536 open files
    measured_mean = term(CELLS, "kernel_per_vm_mb", "mean", **PAPER, mode=("in", BASELINE_MODES))
    check = {"cell": ("in", CHECK_CELLS), "n_ok": 16, "status": "ok"}
    out += [
        macro("ModelSwappablePerVm", fed_swappable, 2, "the RAM and swap for each VM that the model was fed with, MiB"),
        macro("ModelSwappablePerVmFromRuns", term(CELLS, "slope_anon_plus_swap_mb", "mean", cell=("in", MODEL_CELLS)), 2,
              "the same from the runs: the mean slope of anon plus swap of the five runs at 1,048,576 open files that the model names"),
        macro("ModelSwappableRuns", term(CELLS, "cell", "count", cell=("in", MODEL_CELLS)), 0, "the runs behind that slope"),
        macro("ModelKernelCheckRuns", term(ROWS, "cell", "count", **check), 0, "setup checks: rows of the harness with 16 started VMs"),
        macro("ModelKernelCheckVms", term(ROWS, "n_ok", "max", **check), 0, "started VMs in such a row"),
        macro("ModelKernelPerVmCheckMin", term(ROWS, "kernel_mb", "min", per="n_ok", **check), 3,
              "the source of the model's kernel memory for each VM: the group's kernel memory over 16 VMs in a setup check, MiB, min"),
        macro("ModelKernelPerVmCheckMax", term(ROWS, "kernel_mb", "max", per="n_ok", **check), 3, "the same, max of the setup checks"),
        macro("ModelFloorVmsFromInput", fed_kernel, 0,
              f"the model's floor again: the limit of {LIMIT_MB} MiB over its kernel memory for each VM", expr=f"{LIMIT_MB} / x"),
        macro("ModelFloorSwapGibFromInput", fed_kernel, 1,
              "the model's swap at the floor again, GiB: that floor times its RAM and swap for each VM (from the rounded inputs)",
              expr=f"{LIMIT_MB} / x * y / 1024", y=fed_swappable),
        macro("ModelFloorVmsFromMeasured", measured, 0,
              "the same formula with the measured kernel memory for each live VM of the run at 65,536 open files in the table of fields",
              expr=f"{LIMIT_MB} / x"),
        macro("ModelFloorVmsFromMeasuredMean", measured_mean, 0,
              "the same formula with the mean kernel memory for each live VM of the baseline runs at the paper's setting",
              expr=f"{LIMIT_MB} / x"),
        macro("ModelFloorSwapGibFromMeasured", measured, 1, "the swap at that floor, GiB, with the model's RAM and swap for each VM",
              expr=f"{LIMIT_MB} / x * y / 1024", y=fed_swappable),
    ]
    # --- each tuned run: the VMs at its end, and how it ended (TunedZswapOnlyVms and its kernel share have their macros above)
    for cell, token, what in TUNED_RUNS:
        what = f"tuned run, {what} ({cell})"
        if token != "ZswapOnly":
            out += [macro(f"Tuned{token}Vms", term(CELLS, "live_vms_at_stop", cell=cell), 0,
                          f"{what}: VM processes when the harness gave up"),
                    macro(f"Tuned{token}KernelSharePct", term(CELLS, "kernel_mb", cell=cell), 1,
                          f"{what}: kernel memory as a share of the limit", expr=f"100 * x / {LIMIT_MB}")]
        out += [
            macro(f"Tuned{token}Started", term(CELLS, "n_ok", cell=cell), 0, f"{what}: started VMs in the harness's last row"),
            macro(f"Tuned{token}MemoryMb", term(CELLS, "memory_current_mb", cell=cell), 1, f"{what}: memory.current at the end, MiB"),
            macro(f"Tuned{token}SwapUsedGib", term(CELLS, "swap_used_mb", cell=cell), 1, f"{what}: swap in use at the end, GiB",
                  expr="x / 1024"),
            macro(f"Tuned{token}OomKills", term(CELLS, "oom_kills", cell=cell), 0, f"{what}: OOM kills"),
            macro(f"Tuned{token}RunSec", term(CELLS, "elapsed_s", cell=cell), 0, f"{what}: the run's time, s"),
            text_macro(f"Tuned{token}End", CELLS, "status", f"{what}: how the run ended, from the end of its status", TUNED_ENDS,
                       cell=cell),
        ]
    # --- each of CoPack's four freeze runs, for a table of them
    for cell, token, target in COPACK_RUNS:
        run, at_target = {"cell": cell}, {"cell": cell, "n_ok": target, "status": "ok"}
        ramp_rows = {"cell": cell, "n_ok": ("min", 128), "status": "ok"}
        live, disk = term(ROWS, "live_vms", **at_target), term(ROWS, "disk_delta_gb", **at_target)
        what = f"CoPack, {cell}"
        out += [
            macro(f"CopackRun{token}Target", term(CELLS, "max_vms", **run), 0, f"{what}: the target count of VMs"),
            macro(f"CopackRun{token}Created", term(CELLS, "n_ok", **run), 0, f"{what}: VMs created"),
            macro(f"CopackRun{token}OpenFiles", term(CELLS, "fd_limit", **run), 0, f"{what}: the limit on open files"),
            macro(f"CopackRun{token}OomKills", term(CELLS, "oom_kills", **run), 0, f"{what}: OOM kills"),
            macro(f"CopackRun{token}RunSec", term(CELLS, "elapsed_s", **run), 0, f"{what}: the run's time, s"),
            macro(f"CopackRun{token}LiveAtTarget", live, 0, f"{what}: live VMs in the harness's row at the target"),
            macro(f"CopackRun{token}FrozenAtTarget", live, 0, f"{what}: frozen VMs in that row", expr=f"{target} - x"),
            macro(f"CopackRun{token}LiveMin", term(ROWS, "live_vms", "min", **ramp_rows), 0,
                  f"{what}: live VMs in the rows from 128 VMs on, min"),
            macro(f"CopackRun{token}LiveMax", term(ROWS, "live_vms", "max", **ramp_rows), 0, "the same, max"),
            macro(f"CopackRun{token}RamPeakMb", term(ROWS, "ram_peak_mb", "max", **run), 0, f"{what}: peak of memory.current, MiB"),
            macro(f"CopackRun{token}SwapPeakMb", term(ROWS, "swap_peak_mb", "max", **run), 0, f"{what}: swap peak, MiB"),
            macro(f"CopackRun{token}DiskGibAtTarget", disk, 1, f"{what}: disk use in the row at the target, GiB"),
            macro(f"CopackRun{token}DiskMibPerVm", disk, 1, f"{what}: the same for each created VM, MiB", expr=f"x * 1024 / {target}"),
            macro(f"CopackRun{token}DiskMibPerFrozenVm", disk, 1, f"{what}: the same for each frozen VM, MiB",
                  expr=f"x * 1024 / ({target} - y)", y=live),
            macro(f"CopackRun{token}FrozenVmKernelMib", term(FIT, "kernel_mb_per_frozen_vm", **run), 4,
                  f"{what}: kernel memory for each frozen VM with the live count held fixed, MiB (the fit)"),
            macro(f"CopackRun{token}LiveVmKernelMib", term(FIT, "kernel_mb_per_live_vm", **run), 2,
                  f"{what}: kernel memory for each live VM from the same fit, MiB"),
            macro(f"CopackRun{token}FitRows", term(FIT, "rows_used", **run), 0, f"{what}: rows of the harness in the fit"),
        ]
    # --- the reload sweep: what a reload read from the drive, and the model
    for tier, t, ctx, c in RELOAD_CELLS:
        out.append(macro(f"Reload{t}{c}ReadMib", term(RELOAD, "nvme_read_mb", tier_gib=tier, ctx_tokens=ctx), 0,
                         f"tier {tier} GiB, {ctx} tokens: MiB that the reload read from the drive"))
    out.append(text_macro("ReloadModel", RELOAD, "model", "the reload sweep: the model's name, the same in every row"))
    out += prediction_macros(floor)
    return out


def prediction_macros(floor: dict[str, object]) -> list[PilotMacro]:
    """The prediction that was written before the runs, beside what the runs measured (the macros NumPilotPred...).

    A difference is the measured value less the predicted value, in the
    value's own unit. Its percent is 100 times that difference over the
    measured value. Where several runs measured the value, Min and Max are
    the smallest and the largest difference over those runs. The floor at
    1,048,576 open files is in the sample: its input is a slope of the same
    five runs that it is compared with.
    """
    def pred(key: str) -> Term:
        return term(PRED, "value", key=key)

    def against(name: str, measured: tuple[Term, Term], predicted: Term, decimals: int, what: str) -> list[PilotMacro]:
        """The difference and its percent, for the smallest and the largest measured value."""
        out = []
        for suffix, x, which in (("Min", measured[0], "the smallest measured value"), ("Max", measured[1], "the largest measured value")):
            out += [macro(f"{name}Diff{suffix}", x, decimals, f"{what}: {which} less the predicted value", expr="x - y", y=predicted),
                    macro(f"{name}DiffPct{suffix}", x, 1, f"{what}: that difference as a percent of the measured value",
                          expr="100 * (x - y) / x", y=predicted)]
        return out

    def both(file: str, column: str, **where: object) -> tuple[Term, Term]:
        return term(file, column, "min", **where), term(file, column, "max", **where)

    check_row = {"n_ok": 16, "status": "ok"}
    out = [
        # --- when it was written, and what it was fed with
        text_macro("PredWritten", PRED, "value", "the prediction: when it was written", key="written"),
        text_macro("PredCorrected", PRED, "value", "the prediction: when its correction note was added", key="corrected"),
        macro("PredInputChecks", term(CELLS, "cell", "count", cell=PRED_CHECK), 0,
              "setup checks of 16 VMs that had run when the prediction was written, and that gave its kernel memory for each VM"),
        macro("PredLaterChecks", term(CELLS, "cell", "count", cell=("in", LATER_CHECKS)), 0,
              "setup checks of 16 VMs that ran after the prediction was written, on the two other machines"),
        macro("PredInputCheckVms", pred("check_vms"), 0, "the prediction's input: started VMs of the setup check"),
        macro("PredInputCheckKernelMib", pred("check_kernel_mib"), 1,
              "the prediction's input: the group's kernel memory in that check, MiB"),
        macro("PredInputCheckKernelMibFromRow", term(ROWS, "kernel_mb", cell=PRED_CHECK, **check_row), 1,
              "the same from the harness's row of that check"),
        macro("PredInputKernelPerVm", pred("kernel_mib_per_vm"), 3, "the prediction's input: kernel memory for each live VM, MiB"),
        macro("PredLaterCheckKernelPerVmMin", term(ROWS, "kernel_mb", "min", per="n_ok", cell=("in", LATER_CHECKS), **check_row), 3,
              "the same value from the two later setup checks, MiB, the smaller"),
        macro("PredLaterCheckKernelPerVmMax", term(ROWS, "kernel_mb", "max", per="n_ok", cell=("in", LATER_CHECKS), **check_row), 3,
              "the same, the larger"),
        macro("PredInputSwappablePerVm", pred("swappable_mib_per_vm"), 2,
              "the prediction's input: memory for each VM that can go to swap, MiB"),
        macro("PredInputLimitMib", pred("memory_limit_mib"), 0, "the prediction's input: the memory limit of the group, MiB"),
        # --- the floor at 65,536 open files, and the swap in use there
        macro("PredFloorVms", pred("live_vms_floor"), 0, "predicted: live VMs at the kernel-memory floor, 65,536 open files"),
        *against("PredFloorVms", both(CELLS, "live_vms_at_stop", **floor), pred("live_vms_floor"), 0,
                 "the floor in live VMs, over the runs with 64 GiB of swap or more"),
        macro("PredFloorSwapGib", pred("swap_gib_at_floor"), 1, "predicted: swap in use at the floor, GiB"),
    ]
    floor_swap = (term(CELLS, "swap_used_mb", "min", **floor), term(CELLS, "swap_used_mb", "max", **floor))
    for suffix, x in (("Min", floor_swap[0]), ("Max", floor_swap[1])):
        out += [macro(f"PredFloorSwapGibDiff{suffix}", x, 1,
                      f"the swap in use at the floor, GiB: the {'smallest' if suffix == 'Min' else 'largest'} measured value "
                      "less the predicted value", expr="x / 1024 - y", y=pred("swap_gib_at_floor")),
                macro(f"PredFloorSwapGibDiffPct{suffix}", x, 1, "that difference as a percent of the measured value",
                      expr="100 * (x / 1024 - y) / (x / 1024)", y=pred("swap_gib_at_floor"))]
    # --- the stops with the swap full
    for size, token, key in PRED_SWAP_FULL:
        cell = {**PAPER, "swap_gib": size}
        what = f"{size} GiB of swap"
        out += [
            macro(f"PredSwap{token}Vms", pred(key), 0, f"predicted: live VMs at the stop with {what}, the swap full"),
            *against(f"PredSwap{token}Vms", both(CELLS, "live_vms_at_stop", **cell), pred(key), 0,
                     f"live VMs in the last sample before the first OOM kill, {what}"),
            macro(f"Swap{token}LiveAfterKillsMin", term(CELLS, "live_after_run", "min", **cell), 0,
                  f"{what}: live VMs in the harness's last row, after the kills, min over the runs"),
            macro(f"Swap{token}LiveAfterKillsMax", term(CELLS, "live_after_run", "max", **cell), 0, "the same, max"),
        ]
    out += [
        # No swap: the run is too short for the sampler, so the measured stop is the bracket of the NoSwapSixtyFiveK macros.
        macro("PredSwapZeroVms", pred("live_vms_swap_0"), 0, "predicted: live VMs at the stop with no swap"),
        # --- what was known when the prediction was written, and the kind of each row of the table
        macro("PredSwapEightKnownVms", pred("known_live_vms_swap_8"), 0,
              "known before the prediction: the earlier paper's live VMs at its stop with 8 GiB of swap"),
        macro("PredSwapThreeTwoKnownVms", pred("known_live_vms_swap_32"), 0, "the same with 32 GiB of swap"),
        *[text_macro(f"Pred{token}Kind", PRED, "value",
                     f"the kind of the prediction's row {key}: blind, outcome known before, or in the sample", key=key)
          for token, key in (("FloorVms", "kind_floor"), ("FloorSwapGib", "kind_swap_at_floor"), ("SwapFourEightVms", "kind_swap_48"),
                             ("SwapEightVms", "kind_swap_8"), ("SwapThreeTwoVms", "kind_swap_32"),
                             ("KernelPerVmFourK", "kind_kernel_at_4096"), ("InSampleFloorVms", "kind_floor_at_1048576"))],
        # --- the kernel memory for each VM at 4,096 open files
        macro("PredKernelPerVmFourK", pred("kernel_mib_per_vm_at_4096"), 2,
              "predicted: kernel memory for each live VM at 4,096 open files, MiB"),
        macro("PredKernelPerVmFourKMeasured", term(CELLS, "kernel_per_vm_mb", cell="noswap_nofile4k"), 2,
              "measured: the same in the run at 4,096 open files, MiB, to the prediction's two decimals"),
        macro("PredKernelPerVmFourKDiff", term(CELLS, "kernel_per_vm_mb", cell="noswap_nofile4k"), 2,
              "kernel memory for each live VM at 4,096 open files, MiB: the measured value less the predicted value",
              expr="x - y", y=pred("kernel_mib_per_vm_at_4096")),
        macro("PredKernelPerVmFourKDiffPct", term(CELLS, "kernel_per_vm_mb", cell="noswap_nofile4k"), 1,
              "that difference as a percent of the measured value", expr="100 * (x - y) / x", y=pred("kernel_mib_per_vm_at_4096")),
        # --- in the sample: the floor at 1,048,576 open files, from the slope of the five runs that it is compared with
        macro("PredInSampleKernelPerVm", term(MODEL, "value", key="kernel_mb_per_vm_at_limit_1048576"), 3,
              "in the sample: kernel memory for each live VM at 1,048,576 open files, MiB, from the five runs that it is compared with"),
        macro("PredInSampleFloorVms", term(MODEL, "value", key="floor_live_vms_predicted_at_1048576"), 0,
              "in the sample: the floor in live VMs at 1,048,576 open files, the limit over that value"),
        *against("PredInSampleFloorVms", both(CELLS, "live_vms_at_stop", cell=("in", MODEL_CELLS)),
                 term(MODEL, "value", key="floor_live_vms_predicted_at_1048576"), 0,
                 "in the sample: the floor in live VMs at 1,048,576 open files, over the five runs"),
        macro("PredInSampleRuns", term(CELLS, "cell", "count", cell=("in", MODEL_CELLS)), 0, "those five runs"),
        # --- what the model leaves out at the floor: it lets kernel memory alone fill the limit
        macro("FloorRestMibMin", term(CELLS, "kernel_mb", "max", **floor), 1,
              "the limit less the kernel memory of the live VMs at the stop, MiB: the smallest over the runs at the floor",
              expr=f"{LIMIT_MB} - x"),
        macro("FloorRestMibMax", term(CELLS, "kernel_mb", "min", **floor), 1, "the same, the largest", expr=f"{LIMIT_MB} - x"),
        macro("FloorRestPctMin", term(CELLS, "kernel_mb", "max", **floor), 1, "the same as a share of the limit, %, the smallest",
              expr=f"100 * ({LIMIT_MB} - x) / {LIMIT_MB}"),
        macro("FloorRestPctMax", term(CELLS, "kernel_mb", "min", **floor), 1, "the same, the largest",
              expr=f"100 * ({LIMIT_MB} - x) / {LIMIT_MB}"),
    ]
    # --- computed after the runs: what the early rows of each run at the floor give for that run's own stop
    lo, hi = EARLY_ROWS
    for limit, token in EARLY_LIMITS:
        runs = {"fd_limit": limit}
        what = f"runs at the floor with {limit:,} open files, computed after the runs"
        out += [
            macro(f"Early{token}Runs", term(EARLY, "cell", "count", **runs), 0, f"{what}: the runs"),
            macro(f"Early{token}KernelPerVmMin", term(EARLY, "kernel_per_vm_mb", "min", **runs), 3,
                  f"{what}: kernel memory for each VM as the slope between the harness's rows of {lo} and {hi} started VMs, MiB, min"),
            macro(f"Early{token}KernelPerVmMax", term(EARLY, "kernel_per_vm_mb", "max", **runs), 3, "the same, max"),
            macro(f"Early{token}FloorVmsMin", term(EARLY, "floor_vms", "min", **runs), 0,
                  f"{what}: the floor that this slope gives, the limit of {LIMIT_MB} MiB over it, in VMs, min"),
            macro(f"Early{token}FloorVmsMax", term(EARLY, "floor_vms", "max", **runs), 0, "the same, max"),
            macro(f"Early{token}StopShareMin", term(EARLY, "stop_over_floor", "min", **runs), 3,
                  f"{what}: the live VMs at a run's stop over the floor from its own early rows, min"),
            macro(f"Early{token}StopShareMax", term(EARLY, "stop_over_floor", "max", **runs), 3, "the same, max"),
        ]
        # Further on in the same ramps the slope is a little lower: part of why each stop is below the floor of the early slope.
        for name, token2 in (("mid", "Mid"), ("late", "Late")):
            out += [
                macro(f"Early{token}{token2}FromVms", term(EARLY, f"{name}_from", "max", **runs), 0,
                      f"{what}: the {name} stretch of the ramp starts at this count of started VMs"),
                macro(f"Early{token}{token2}ToVms", term(EARLY, f"{name}_to", "max", **runs), 0, "and ends at this count"),
                macro(f"Early{token}{token2}KernelPerVmMin", term(EARLY, f"{name}_kernel_per_vm_mb", "min", **runs), 3,
                      f"{what}: the slope of kernel memory over that stretch, MiB for each VM, min"),
                macro(f"Early{token}{token2}KernelPerVmMax", term(EARLY, f"{name}_kernel_per_vm_mb", "max", **runs), 3, "the same, max"),
            ]
        out.append(macro(f"Early{token}KernelStepMib", term(EARLY, "cell", "count", **runs), 4,
                         f"the step of a slope from {lo} to {hi} VMs: the harness's step of {KERNEL_STEP_MB} MiB over {hi - lo} VMs",
                         expr=f"{KERNEL_STEP_MB} / {hi - lo}"))
    out += [
        macro("EarlyRuns", term(EARLY, "cell", "count"), 0, "runs at the floor at both limits on open files"),
        macro("EarlyStopBelowFloorRuns", term(EARLY, "stop_below_floor", "sum"), 0,
              "of those, runs whose stop is below the floor from their own early rows"),
        macro("EarlyStopBelowFloorPctMin", term(EARLY, "stop_over_floor", "max"), 1,
              "by how much a run's stop is below the floor from its early rows, %, the smallest of those runs", expr="100 * (1 - x)"),
        macro("EarlyStopBelowFloorPctMax", term(EARLY, "stop_over_floor", "min"), 1, "the same, the largest", expr="100 * (1 - x)"),
        # --- why the prediction's input was high: a setup check holds a part that does not grow with the VM count
        macro("CheckRuns", term(CHECKS, "cell", "count"), 0, "setup checks of 16 VMs"),
        # The slope over 8 VMs moves in steps of 0.1 / 8 MiB, so the three checks give one value to that step and no spread.
        macro("CheckSlopeStepMib", term(CHECKS, "cell", "count"), 4,
              f"the step of a slope from 8 to 16 VMs: the harness's step of {KERNEL_STEP_MB} MiB over 8 VMs",
              expr=f"{KERNEL_STEP_MB} / 8"),
        macro("CheckSlopeStepsApart", term(CHECKS, "slope_mb", "max"), 0,
              "the largest slope of the three checks less the smallest, in those steps", expr=f"(x - y) / ({KERNEL_STEP_MB} / 8)",
              y=term(CHECKS, "slope_mb", "min")),
        macro("CheckFixedKernelStepMib", term(CHECKS, "cell", "count"), 2,
              "how far the rounding of the three rows can move the fixed part (2 x the row of 8 less the row of 16): "
              f"three halves of {KERNEL_STEP_MB} MiB, MiB", expr=f"3 * {KERNEL_STEP_MB} / 2"),
        macro("CheckRatioKernelPerVmMin", term(CHECKS, "ratio_mb", "min"), 3,
              "setup checks: the kernel memory at 16 VMs over 16, MiB, min (the prediction's input is this ratio of the first check)"),
        macro("CheckRatioKernelPerVmMax", term(CHECKS, "ratio_mb", "max"), 3, "the same, max"),
        macro("CheckFixedKernelMibMin", term(CHECKS, "fixed_mb", "min"), 2,
              "setup checks: the kernel memory at 16 VMs less 16 times the slope, MiB, min: the part that does not grow with the count"),
        macro("CheckFixedKernelMibMax", term(CHECKS, "fixed_mb", "max"), 2, "the same, max"),
        macro("CheckFixedKernelMibPredInput", term(CHECKS, "fixed_mb", cell=PRED_CHECK), 2,
              "the same in the setup check that gave the prediction its input, MiB"),
        macro("CheckSlopeKernelPerVmPredInput", term(CHECKS, "slope_mb", cell=PRED_CHECK), 3,
              "the slope from 8 to 16 VMs in that setup check, MiB"),
        macro("CheckSlopeFloorVmsPredInput", term(CHECKS, "slope_mb", cell=PRED_CHECK), 0,
              "the floor that the slope of that setup check gives: the limit over it, in VMs", expr=f"{LIMIT_MB} / x"),
    ]
    # --- the row with no swap: what was known before, and its kind. The run has NoSwapSixtyFiveKSamples samples of the
    # one-second sampler, so its measured stop is the harness's bracket (NoSwapSixtyFiveKStartedNoKill and ...StartedAtKill).
    out += [
        text_macro("PredSwapZeroVmsKind", PRED, "value",
                   "the kind of the prediction's row kind_swap_0: blind, outcome known before, or in the sample", key="kind_swap_0"),
        macro("PredSwapZeroKnownStartedVms", pred("known_started_vms_swap_0"), 0,
              "known before the prediction: started VMs at the earlier runs' stop with no swap"),
        macro("PredSwapZeroKnownLiveVms", pred("known_live_vms_swap_0"), 0, "the same stop: live VMs after the kills"),
    ]
    # --- an earlier estimate of the floor, from the earlier runs on another host type, that the record names
    earlier_vms, earlier_swap = pred("earlier_live_vms_floor"), pred("earlier_swap_gib_at_floor")
    out += [
        text_macro("PredEarlierWritten", PRED, "value",
                   "the earlier estimate of the floor: when it was written, by the time of our own working file", key="earlier_written"),
        text_macro("PredEarlierFloorVmsKind", PRED, "value",
                   "the kind of the earlier estimate of the floor: blind, outcome known before, or in the sample",
                   key="kind_earlier_floor"),
        macro("PredEarlierKernelPerVm", pred("earlier_kernel_mib_per_vm"), 2,
              "the earlier estimate's input: kernel memory for each live VM in the earlier runs, MiB"),
        macro("PredEarlierSwappablePerVm", pred("earlier_swappable_mib_per_vm"), 1,
              "the earlier estimate's input: memory for each VM that can go to swap, in the earlier runs, MiB"),
        macro("PredEarlierFloorVms", earlier_vms, 0, "the earlier estimate: live VMs at the kernel-memory floor"),
        *against("PredEarlierFloorVms", both(CELLS, "live_vms_at_stop", **floor), earlier_vms, 0,
                 "the earlier estimate of the floor in live VMs, over the runs with 64 GiB of swap or more"),
        macro("PredEarlierFloorSwapGib", earlier_swap, 1, "the earlier estimate: swap in use at the floor, GiB"),
    ]
    for suffix, x in (("Min", floor_swap[0]), ("Max", floor_swap[1])):
        out += [macro(f"PredEarlierFloorSwapGibDiff{suffix}", x, 1,
                      f"the earlier estimate of the swap in use at the floor, GiB: the {'smallest' if suffix == 'Min' else 'largest'} "
                      "measured value less the estimate", expr="x / 1024 - y", y=earlier_swap),
                macro(f"PredEarlierFloorSwapGibDiffPct{suffix}", x, 1, "that difference as a percent of the measured value",
                      expr="100 * (x / 1024 - y) / (x / 1024)", y=earlier_swap)]
    # --- the end check of each freeze run: a sample of the sandboxes, not every one (the status of the run's last row)
    for cell, token, target in COPACK_RUNS:
        run, what = {"cell": cell}, f"CoPack, {cell}, the end check"
        out += [
            macro(f"CopackRun{token}EndCheckSandboxes", term(END_CHECKS, "sample", **run), 0,
                  f"{what}: the sandboxes of its sample, each woken and asked for the guest's own check of its written pages"),
            macro(f"CopackRun{token}EndCheckPassed", term(END_CHECKS, "passed", **run), 0, f"{what}: sandboxes of the sample that passed"),
            macro(f"CopackRun{token}EndCheckSharePct", term(END_CHECKS, "sample", **run), 1,
                  f"{what}: its sample as a share of the {target:,} created sandboxes, %", expr="100 * x / y",
                  y=term(CELLS, "n_ok", **run)),
        ]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results", help="the results folder that holds aws-pilots/")
    ap.add_argument("--out", required=True, help="the folder for numbers_pilots.tex and numbers_pilots.csv")
    args = ap.parse_args(argv)
    try:
        result = build_pilots(read_tables(args.results))
    except PilotError as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    write(result, args.out)
    print(f"numbers_pilots.tex: {len(result.numbers)} macros from results/{PILOT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
