"""Earlier single runs, the part on coding agents as OS processes beside a live LLM server.

The functions here take ``(results, out)`` as ``density()`` of ``analysis.earlier`` does and
add to its ``Earlier`` object. ``add()`` calls the three of them:

- A32, ``ramp_load()``: beside the ramp's table (A3 of ``analysis.earlier``), for each mode
  and count of agents of ``real_agent_stress.csv``: the file's tokens per second, its means
  of GPU use and GPU power, and its nominal memory.
- A34, ``four_turn()``: the same agents for four turns on two versions of the whole stack,
  ``real_agent_stress_4turn_v22.csv`` and ``real_agent_stress_v24_true_concurrent.csv``.
  One column of the table for each row of a file.
- A35, ``context()``: files that no table prints. The eviction counts of the server
  (three ``stats_*.json`` files, which do not say which rows they cover) and the runs of
  ``archive/``.

``ramp_picture()`` returns the text of the paper's picture of the ramp,
``paper/figures/earlier-ramp.tikz``, with every point in it. The points are values that
the table of A32 prints.

Every value is one row's field. No function here takes a difference, a percent or a ratio
between two modes or two stacks. A file with a mode that it should not hold, two rows for
one cell, or a missing column stops with ``EarlierError``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from analysis.earlier import Earlier, EarlierError, _csv, fmt_int

RAMP_FILE = "real_agent_stress.csv"
# The ramp's two modes, each with its word in the table and in the picture.
RAMP_MODES = (("unscheduled", "None"), ("coloc_v22", "Freeze"))
RAMP_GPU_FROM = 48  # the rows of the freeze mode from this count of agents on give the range of its GPU use
# A32: a field of the ids, the file's column, and the digits after the point.
LOAD_FIELDS = (("tok_s", "gen_toks_per_s", 1), ("gpu_pct", "gpu_util_avg_pct", 1), ("gpu_w", "gpu_power_avg_w", 1))
# A34: the stack's letter in the table, its mode, its file, and the file's columns of kernel memory and of the KV hit rate.
FOUR_TURN = (("A", "coloc_v22", "real_agent_stress_4turn_v22.csv", "sb_kernel_mb", None),
             ("B", "coloc_v24", "real_agent_stress_v24_true_concurrent.csv", "sb_kernel_peak_mb", "vllm_total_kv_hit_pct"))
# A34: a row of the table: its label, the field of its ids, the file's column ("" for one of the two columns above),
# what the column is divided by, and the digits after the point (None for a count).
FOUR_TURN_ROWS = (("Turns done", "turns_done", "completed_turns", 1, None), ("Makespan (s)", "makespan_s", "makespan_s", 1, 1),
                  ("Tokens per second", "tok_s", "gen_toks_per_s", 1, 1), ("TTFT p50 (s)", "ttft_p50_s", "ttft_p50_ms", 1000, 2),
                  ("TTFT p95 (s)", "ttft_p95_s", "ttft_p95_ms", 1000, 1), ("GPU use (\\%)", "gpu_pct", "gpu_util_avg_pct", 1, 1),
                  ("SSD writes (GiB)", "write_gib", "nvme_write_gb", 1, 1), ("Frozen state (MiB)", "frozen_mib", "avg_freeze_mb", 1, 1),
                  ("KV hit rate (\\%)", "kv_hit_pct", "", 1, 1), ("Kernel memory (MiB)", "kernel_mib", "", 1, 1),
                  ("Agents done", "verified", "verified_agents", 1, None), ("OOM kills", "oom", "oom_kills", 1, None))
ARCHIVE_FILES = ("real_agent_stress_v23.csv", "real_agent_stress_v23_unbounded.csv", "real_agent_stress_v24_honest.csv")
STATS_FILES = ("stats_stress_v22.json", "stats_4turn_v22.json", "stats_v24_true_concurrent.json")
PICTURE = "earlier-ramp.tikz"  # no digit in the name: the source check counts a digit on the line that reads the picture


def _ramp_rows(results: Path) -> dict[str, list[tuple[int, int, dict[str, str]]]]:
    """The rows of the ramp's file by mode, each with its count of agents and its line, smallest count first."""
    per_mode: dict[str, list[tuple[int, int, dict[str, str]]]] = {mode: [] for mode, _ in RAMP_MODES}
    for line, r in enumerate(_csv(results, RAMP_FILE), start=2):
        if r["mode"] not in per_mode:
            raise EarlierError(f"results/{RAMP_FILE}, line {line}: the mode {r['mode']} is not one of "
                               + ", ".join(mode for mode, _ in RAMP_MODES))
        n = int(r["n_agents"])
        twice = [c[1] for c in per_mode[r["mode"]] if c[0] == n]
        if twice:
            raise EarlierError(f"results/{RAMP_FILE}: lines {twice[0]} and {line} are both {r['mode']} with {n} agents")
        per_mode[r["mode"]].append((n, line, r))
    for mode, rows in per_mode.items():
        if not rows:
            raise EarlierError(f"results/{RAMP_FILE} has no row of {mode}")
        rows.sort(key=lambda c: c[0])
    return per_mode


def ramp_load(results: Path, out: Earlier) -> None:
    """A32: tokens per second, GPU use, GPU power and nominal memory, for each mode and count of agents of the ramp."""
    per_mode, tex = _ramp_rows(results), []
    cells = {(mode, n): (line, r) for mode, rows in per_mode.items() for n, line, r in rows}
    for n in sorted({n for _, n in cells}):
        # The nominal memory belongs to the count of agents: the rows of one count must agree on it.
        nominal = {r["nominal_sb_gb"] for (_, m), (_, r) in cells.items() if m == n}
        if len(nominal) != 1:
            raise EarlierError(f"results/{RAMP_FILE}: the rows with {n} agents do not have one nominal_sb_gb")
        mode, (line, r) = next((mode, cells[(mode, n)]) for mode, _ in RAMP_MODES if (mode, n) in cells)
        out.note("A32", f"A32.{n}.n", fmt_int(n), RAMP_FILE, f"line {line} ({mode}, n_agents {n}) n_agents", n)
        out.note("A32", f"A32.{n}.nominal_gib", f"{float(r['nominal_sb_gb']):.2f}", RAMP_FILE,
                 f"line {line} ({mode}, n_agents {n}) nominal_sb_gb", r["nominal_sb_gb"])
        row = [fmt_int(n), f"{float(r['nominal_sb_gb']):.2f}"]
        for mode, _ in RAMP_MODES:
            if (mode, n) not in cells:
                row += ["---"] * len(LOAD_FIELDS)
                continue
            line, r = cells[(mode, n)]
            for fld, col, digits in LOAD_FIELDS:
                printed = f"{float(r[col]):.{digits}f}"
                out.note("A32", f"A32.{mode}.{n}.{fld}", printed, RAMP_FILE, f"line {line} ({mode}, n_agents {n}) {col}", r[col])
                row.append(printed)
        tex.append(" & ".join(row) + " \\\\")
    # The nominal memory is the count of agents times one size. The largest run gives the size, and every row must agree.
    n, line, r = max((c for rows in per_mode.values() for c in rows), key=lambda c: c[0])
    size = float(r["nominal_sb_gb"]) * 1024.0 / n
    for (mode, m), (mline, mr) in cells.items():
        if abs(m * size / 1024.0 - float(mr["nominal_sb_gb"])) > 0.0051:
            raise EarlierError(f"results/{RAMP_FILE}, line {mline}: nominal_sb_gb is {mr['nominal_sb_gb']}, which is not "
                               f"{m} agents times the {size:.1f} MiB of line {line}")
    out.context("A32.nominal_per_agent_mib", RAMP_FILE, f"line {line} nominal_sb_gb * 1024 / n_agents",
                f"{r['nominal_sb_gb']} * 1024 / {n} = {size:.4f}; every row agrees within 0.005 GiB")
    # The smallest and the largest mean GPU use of the freeze mode from RAMP_GPU_FROM agents on: two values of the table.
    freeze = RAMP_MODES[1][0]
    late = [(float(r["gpu_util_avg_pct"]), n, line) for n, line, r in per_mode[freeze] if n >= RAMP_GPU_FROM]
    if not late:
        raise EarlierError(f"results/{RAMP_FILE} has no row of {freeze} with {RAMP_GPU_FROM} agents or more")
    for end, (x, n, line) in (("min", min(late)), ("max", max(late))):
        out.note("A32", f"A32.{freeze}.gpu_pct_{end}", f"{x:.1f}", RAMP_FILE,
                 f"rows of {freeze} with n_agents >= {RAMP_GPU_FROM}: the {end} of gpu_util_avg_pct",
                 f"{x} at line {line} (n_agents {n}), over {len(late)} rows")
    out.rows["A32"] = tex


def four_turn(results: Path, out: Earlier) -> None:
    """A34: one column of the table for each stack and count of agents, from one row of the stack's file."""
    columns, shared, headers = [], {}, {}
    for letter, mode, file, kernel_col, hit_col in FOUR_TURN:
        rows, seen = _csv(results, file), {}
        if not rows:
            raise EarlierError(f"results/{file} has no row")
        headers[mode] = set(rows[0])
        for line, r in enumerate(rows, start=2):
            if r["mode"] != mode:
                raise EarlierError(f"results/{file}, line {line}: the mode is {r['mode']}, and the file is the one of {mode}")
            n = int(r["n_agents"])
            if n in seen:
                raise EarlierError(f"results/{file}: lines {seen[n]} and {line} are both {mode} with {n} agents")
            seen[n] = line
        for name, col in (("cap_mib", "sandbox_ram_cap_mb"), ("turns", "turns_per_agent")):
            values = {r[col] for r in rows}
            if len(values) != 1:
                raise EarlierError(f"results/{file}: the rows do not all have one {col}")
            value = values.pop()
            if shared.setdefault(name, value) != value:
                raise EarlierError(f"results/{file}: {col} is {value}, and the file of the other stack has {shared[name]}")
            out.note("A34", f"A34.{mode}.{name}", fmt_int(value), file, f"{col}, every row", "one value")
        columns += [(letter, mode, file, kernel_col, hit_col, int(r["n_agents"]), seen[int(r["n_agents"])], r)
                    for r in sorted(rows, key=lambda r: int(r["n_agents"]))]
    stacks = [(letter, sum(1 for c in columns if c[0] == letter)) for letter, *_ in FOUR_TURN]
    tex = [" & " + " & ".join(f"\\multicolumn{{{count}}}{{c}}{{Stack {letter}}}" for letter, count in stacks) + " \\\\"]
    cells = ["Agents"]
    for _, mode, file, _, _, n, line, _ in columns:
        out.note("A34", f"A34.{mode}.{n}.n", fmt_int(n), file, f"line {line} ({mode}, n_agents {n}) n_agents", n)
        cells.append(fmt_int(n))
    tex.append(" & ".join(cells) + " \\\\")
    for label, fld, column, over, digits in FOUR_TURN_ROWS:
        cells = [label]
        for _, mode, file, kernel_col, hit_col, n, line, r in columns:
            col = column or (hit_col if fld == "kv_hit_pct" else kernel_col)
            if col is None:  # the file of this stack has no such column
                cells.append("---")
                continue
            printed = fmt_int(r[col]) if digits is None else f"{float(r[col]) / over:.{digits}f}"
            out.note("A34", f"A34.{mode}.{n}.{fld}", printed, file,
                     f"line {line} ({mode}, n_agents {n}) {col}" + (f" / {over}" if over != 1 else ""), r[col])
            cells.append(printed)
        tex.append(" & ".join(cells) + " \\\\")
    more = ("wake_p50_ms", "wake_p95_ms", "io_gate_yields", "freezes", "restores", "errors", "peak_live_sandboxes",
            "sb_ram_peak_mb", "nvme_read_gb")
    for _, mode, file, _, _, n, line, r in columns:
        out.context(f"A34.{mode}.{n}.more", file, f"line {line} ({mode}, n_agents {n}) " + ", ".join(more),
                    ", ".join(r[c] for c in more))
    # The two files do not have the same columns: the harness changed between the two stacks.
    (_, mode_a, file_a, *_), (_, mode_b, file_b, *_) = FOUR_TURN
    out.context(f"A34.{mode_a}.columns_alone", file_a, f"the header's columns that results/{file_b} lacks",
                ", ".join(sorted(headers[mode_a] - headers[mode_b])) or "none")
    out.context(f"A34.{mode_b}.columns_alone", file_b, f"the header's columns that results/{file_a} lacks",
                ", ".join(sorted(headers[mode_b] - headers[mode_a])) or "none")
    out.rows["A34"] = tex


def context(results: Path, out: Earlier) -> None:
    """A35: files beside the two tables that no table prints: the server's eviction counts, and the folder archive/."""
    for file in STATS_FILES:
        path = results / file
        if not path.is_file():
            raise EarlierError(f"results/{file} is not there")
        counts = json.loads(path.read_text(encoding="utf-8"))
        out.context(f"A35.{file.rsplit('.', 1)[0]}", file, "evictions, phase_reloads; the file does not say which rows it covers",
                    f"{counts['evictions']}, {counts['phase_reloads']}")
    for name in ARCHIVE_FILES:
        sizes: dict[str, list[str]] = {}
        for r in _csv(results, f"archive/{name}"):
            sizes.setdefault(r["mode"], []).append(r["n_agents"])
        out.context(f"A35.archive.{name.rsplit('.', 1)[0]}", f"archive/{name}", "the modes, each with its n_agents",
                    "; ".join(f"{mode}: {', '.join(ns)}" for mode, ns in sizes.items()))
    # The rows of stack A are also in a file of archive/, beside rows of a version between the two stacks.
    _, mode, file, *_ = FOUR_TURN[0]
    own = _csv(results, file)
    kept = [r for r in _csv(results, f"archive/{ARCHIVE_FILES[0]}") if r["mode"] == mode]
    out.context(f"A35.{mode}.also_in_archive", f"archive/{ARCHIVE_FILES[0]}", f"the rows of {mode}, against results/{file}",
                f"{sum(1 for r in own if r in kept)} of {len(own)} rows are equal, column for column")


def add(results: Path, out: Earlier) -> None:
    """Everything of this part, in the order of the paper's text."""
    results = Path(results)
    try:
        ramp_load(results, out)
        four_turn(results, out)
        context(results, out)
    except (KeyError, TypeError, ZeroDivisionError) as e:  # a field or a column that a table needs is not in the file
        raise EarlierError(f"an old result file lacks a value that a table needs: {type(e).__name__}: {e}") from e


PICTURE_HEAD = r"""% The ramp of the earlier runs of coding agents as OS processes: the file's
% tokens per second and its mean GPU use against the count of agents, for
% the two modes of the ramp. Made by ramp_picture() of analysis/earlier_q3.py
% from results/real_agent_stress.csv. Do not edit: a test of the analysis
% holds this file byte for byte. Every point is a value of the table beside
% it. A TikZ picture for one column. The text reads it with \input inside the
% figure; the \input does not stand alone on its line there, so
% check_sources.py does not read the coordinates and tick labels below as
% numbers of the paper.
% x is the base-2 logarithm of the count of agents, in both panels. y is
% tokens per second in the upper panel and percent in the lower panel, each
% from zero. A ring marks a run in which the cgroup recorded an OOM kill.
\begin{tikzpicture}[font=\sffamily\scriptsize,
  mnone/.style={rectangle,draw,inner sep=0pt,line width=0.5pt,minimum size=4.8pt},
  mfreeze/.style={circle,fill,inner sep=0pt,minimum size=2.6pt},
  mkill/.style={circle,draw,inner sep=0pt,line width=0.4pt,minimum size=7.6pt}]
"""
PICTURE_UPPER = r"""% upper panel: tokens per second
\begin{scope}[shift={(-1.785cm,2.3cm)},x=1.05cm,y=0.06cm]
\draw[black!70] (1.7,0) -- (7.85,0);
\draw[black!70] (1.7,0) -- (1.7,52);
\foreach \y in {0,10,20,30,40,50}
  \draw[black!70] (1.7,\y) -- ++(-2pt,0) node[left,inner sep=2pt] {\y};
\foreach \x in {2,3,4,5,6,7,7.585}
  \draw[black!70] (\x,0) -- ++(0,-2pt);
\foreach \x in {4.585,5.585,6.585}
  \draw[black!70] (\x,0) -- ++(0,-1.2pt);
\node[rotate=90] at (0.75,26) {Tokens per second};
\node[mnone] at (5.0,17) {};
\node[anchor=west] at (5.15,17) {None};
\node[mfreeze] at (5.0,10.5) {};
\node[anchor=west] at (5.15,10.5) {Freeze};
\node[mkill] at (5.0,4) {};
\node[anchor=west] at (5.15,4) {run with an OOM kill};
"""
PICTURE_LOWER = r"""\end{scope}
% lower panel: mean GPU use
\begin{scope}[shift={(-1.785cm,0cm)},x=1.05cm,y=0.017cm]
\draw[black!70] (1.7,0) -- (7.85,0);
\draw[black!70] (1.7,0) -- (1.7,104);
\foreach \y in {0,50,100}
  \draw[black!70] (1.7,\y) -- ++(-2pt,0) node[left,inner sep=2pt] {\y};
\foreach \l/\x in {4/2,8/3,16/4,32/5,64/6,128/7,192/7.585}
  \draw[black!70] (\x,0) -- ++(0,-2pt) node[below,inner sep=2pt] {\l};
\foreach \x in {4.585,5.585,6.585}
  \draw[black!70] (\x,0) -- ++(0,-1.2pt);
\node[rotate=90] at (0.75,52) {GPU use (\%)};
\node at (4.775,-36) {Agents};
"""
PICTURE_TAIL = r"""\end{scope}
\end{tikzpicture}
"""


def ramp_picture(results: Path | str) -> str:
    """The text of the paper's picture of the ramp: the points are the tokens per second and the GPU use of A32."""
    per_mode = _ramp_rows(Path(results))
    text = PICTURE_HEAD
    for head, col in ((PICTURE_UPPER, "gen_toks_per_s"), (PICTURE_LOWER, "gpu_util_avg_pct")):
        text += head
        for mode, style in RAMP_MODES:
            points = [(f"({math.log2(n):.4f},{float(r[col]):.1f})", int(r["oom_kills"]) > 0) for n, _, r in per_mode[mode]]
            text += f"% {mode}, {col} at n_agents " + ", ".join(str(n) for n, _, _ in per_mode[mode]) + "\n"
            if mode == RAMP_MODES[1][0]:  # a thin line joins the runs of the freeze mode
                text += "\\draw[black!45,line width=0.4pt] " + " -- ".join(p for p, _ in points) + ";\n"
            for point, killed in points:
                text += f"\\node[m{style.lower()}] at {point} {{}};\n"
                if killed:
                    text += f"\\node[mkill] at {point} {{}};\n"
    return text + PICTURE_TAIL
