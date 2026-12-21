"""Recompute the earlier single runs of a live vLLM server on one GPU from the repository's old result files.

    python -m analysis.earlier_q2 --results results --out <folder>

This module is a part of the recompute of ``analysis/earlier.py``: its
functions take ``(results, out)`` as the functions there do, and they write
into the same ``Earlier`` object. The old files lie at the top of
``results/``. The appendix subsection ``paper/sections/earlier-q2.tex``
prints two tables and one sentence from ten of them, and a third table and
a plot from the file of A2 of ``analysis/earlier.py``:

- A21, the sweep of eviction orders against a live server:
  ``vllm_t4_14b.csv`` and ``vllm_t4_7b.csv``, one row for each run. Every
  column of a row is printed, and the row's scheduler, which is the file's
  field ``priority``.
- A22, the counters that the eviction policy of that time wrote in six runs
  of the sweep: ``stats_14b_auto.json``, ``stats_14b_hiq.json``,
  ``stats_14b_loq.json`` and the three of ``7b``.
- A23, the reload probe of the second model, ``vllm_stage0b.csv``: no row of
  it read from NVMe, and the text says only that.
- The plot of the reload probes of A2 (``vllm_stage0b_14b.csv``): the text
  of ``paper/figures/earlier-reload.tikz``, with every plotted value.

The command writes ``numbers_earlier_q2.csv`` (for each number: its id, the
printed value, the file, the row or field, and the raw value or the
arithmetic), ``earlier_q2_rows.tex`` (the rows of the tables, each table
with the ``% src:`` lines that name its file and its values) and
``earlier-reload.tikz``. Every printed value is one field of one row or
of one file. No value sets two runs against each other: there is no
difference, no percent and no ratio between two rows. Each of these runs is
one run: there is no interval, and none is made.

A file that is not there, a file with other columns, keys or rows than
these runs wrote, a row whose name and whose field ``priority`` name two
schedulers, counts by phase that do not add up to the file's count of
evictions, and a row of the second probe that read from NVMe stop the
command with exit code 2.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .earlier import NOT_PRINTED, NUMBERS_COLUMNS, Earlier, EarlierError, _csv, fmt_int

# A21: the model's token and its file; the columns of a file; the eviction names of its rows; the two schedulers.
SWEEP_FILES = (("14B", "vllm_t4_14b.csv"), ("7B", "vllm_t4_7b.csv"))
SWEEP_COLUMNS = ("model", "policy", "priority", "makespan_s", "ttft_p50_ms", "ttft_p95_ms", "short_p95_ms", "heavy_p95_ms",
                 "heavy_max_ms", "nvme_read_gb", "nvme_write_gb")
SWEEP_EVICTIONS = ("lru", "arc", "high_q", "low_q", "auto_belady_aged")
SCHEDULERS = {("fcfs", "False"): "arrival order", ("pri", "True"): "deadline key"}
# A22: a file's token and the mode that the file must name; the keys of a file; the phases and their row labels.
STATS_MODES = (("auto", "auto_belady"), ("hiq", "high_queue"), ("loq", "low_queue"))
STATS_KEYS = ("mode", "inserts", "touches", "evictions", "evicted_idle", "evicted_unknown", "evicted_thinking", "evicted_acting",
              "evicted_shared", "phase_reloads")
STATS_PHASES = (("thinking", "\\quad \\texttt{THINKING}"), ("acting", "\\quad \\texttt{ACTING}"), ("idle", "\\quad \\texttt{IDLE}"),
                ("shared", "\\quad shared"), ("unknown", "\\quad unknown"))
# A23: the columns of the second probe's file, and its count of rows, which the text gives as a word.
PROBE_COLUMNS = ("model", "cpu_buf", "ctx_tokens", "cold_ms", "gpu_hit_ms", "reload_ms", "speedup_vs_cold", "nvme_read_mb")
PROBE_ROWS = 4
BLOCKS = ("A21.14B", "A21.7B", "A22", "A23")  # the order of the blocks in earlier_q2_rows.tex
TIKZ_NAME = "earlier-reload.tikz"  # no digit in the name: the source check counts a digit on the line that reads the picture
# The picture of the reload probes. The line %%SERIES%% becomes one \reloadseries for each series of the file.
TIKZ = r"""% The earlier reload probes of the 14B model: the time of the cold prefill
% and of the reload of each probe, against the nominal context size, for
% the two sizes of the CPU buffer. One mark for each request.
% Made by `python -m analysis.earlier_q2` from results/vllm_stage0b_14b.csv.
% Do not edit: a test compares this file with what the command writes.
% Every plotted value stands in a \reloadseries line below,
%   \reloadseries{place in the legend}{buffer in GiB}{cold or reload}
%                {a or b: the first or the second buffer size of the file}
%                {context in thousands of tokens/time in s, ...}
% The marks of the two buffer sizes stand side by side at each context
% size, so that equal times do not hide each other. A line only joins the
% marks of one series.
% A TikZ picture for one column. The appendix reads it with \input inside
% the figure; the \input does not stand alone on its line there, so
% check_sources.py does not read the values and tick labels below as
% numbers of the paper. x is the context in thousands of tokens, y is a
% time in s.
\tikzset{probe cold/.style={densely dashed},probe reload/.style={solid},
  probefill cold/.style={fill=white},probefill reload/.style={fill=black},
  probeshift a/.style={xshift=-2pt},probeshift b/.style={xshift=2pt}}
\newcommand{\probemarka}[2]{\draw[probefill #1,line width=0.5pt] #2 circle (1.5pt);}
\newcommand{\probemarkb}[2]{\draw[probefill #1,line width=0.5pt] #2 ++(-1.4pt,-1.4pt) rectangle ++(2.8pt,2.8pt);}
\newcommand{\reloadseries}[5]{%
  \begin{scope}[probeshift #4]
  \foreach \x/\y [remember=\x as \px (initially 0),remember=\y as \py (initially 0),count=\i] in {#5} {
    \ifnum\i>1 \draw[probe #3,black!55,line width=0.5pt] (\px,\py) -- (\x,\y);\fi}
  \foreach \x/\y in {#5} {\csname probemark#4\endcsname{#3}{(\x,\y)}}
  \end{scope}
  \draw[probe #3,black!55,line width=0.5pt] (1.2,{20.6-1.9*#1}) -- ++(16pt,0);
  \csname probemark#4\endcsname{#3}{(1.2,{20.6-1.9*#1}) ++(8pt,0)}
  \node[anchor=west,inner sep=0pt,xshift=20pt] at (1.2,{20.6-1.9*#1}) {#3, #2\,GiB buffer};}
\begin{tikzpicture}[x=0.23cm,y=0.17cm,font=\sffamily\scriptsize]
\draw[black!70] (0,0) -- (27.5,0);
\draw[black!70] (0,0) -- (0,21.5);
\foreach \c/\l in {8.192/{8,192},16.384/{16,384},24.576/{24,576}}
  \draw[black!70] (\c,0) -- ++(0,-2pt) node[below,inner sep=2pt] {\l};
\foreach \s in {0,5,10,15,20}
  \draw[black!70] (0,\s) -- ++(-2pt,0) node[left,inner sep=2pt] {\s};
\node at (13.75,-3.7) {Context size (tokens, nominal)};
\node[rotate=90] at (-3.2,10.75) {Time of one request (s)};
%%SERIES%%
\end{tikzpicture}
"""


def _columns(file: str, rows: list[dict[str, str]], columns: tuple[str, ...]) -> None:
    if not rows or tuple(rows[0]) != columns:
        raise EarlierError(f"results/{file} does not have rows with the columns {', '.join(columns)}")


def policy_sweep(results: Path, out: Earlier) -> None:
    """A21: every row of the two files of the sweep, with the scheduler that the row ran."""
    for model, file in SWEEP_FILES:
        rows, tex, seen = _csv(results, file), [], []
        _columns(file, rows, SWEEP_COLUMNS)
        for line, r in enumerate(rows, start=2):
            policy = r["policy"]
            eviction, _, suffix = policy.rpartition("_")
            tag, where = f"A21.{model}.{policy}", f"line {line} ({policy})"
            if f"-{model}-" not in r["model"]:
                raise EarlierError(f"results/{file}, {where}: the model {r['model']} is not the {model} model")
            if (suffix, r["priority"]) not in SCHEDULERS:
                raise EarlierError(f"results/{file}, {where}: the row's name and its field priority ({r['priority']}) do not "
                                   "name one scheduler")
            if eviction not in SWEEP_EVICTIONS or eviction in seen:
                raise EarlierError(f"results/{file}, {where}: the sweep has one row for each of {', '.join(SWEEP_EVICTIONS)}")
            seen.append(eviction)
            scheduler = SCHEDULERS[(suffix, r["priority"])]
            out.context(f"{tag}.scheduler", file, f"{where} priority", f"{r['priority']}: {scheduler}")
            out.context(f"{tag}.model", file, f"{where} model", r["model"])
            cells = []
            for name in SWEEP_COLUMNS[3:]:
                if name.endswith("_ms"):  # a time to first token, printed in seconds
                    ident, printed, how = name[:-3] + "_s", f"{float(r[name]) / 1000.0:.2f}", f"{name} / 1000"
                else:
                    ident, printed, how = name, f"{float(r[name]):.2f}", name  # the file's own two decimals
                out.note(f"A21.{model}", f"{tag}.{ident}", printed, file, f"{where} {how}", r[name])
                cells.append(printed)
            tex.append(f"\\texttt{{{policy.replace('_', chr(92) + '_')}}} & {scheduler} & " + " & ".join(cells) + " \\\\")
        if len(seen) != len(SWEEP_EVICTIONS):
            raise EarlierError(f"results/{file} has rows for {', '.join(seen)} only, and the sweep has one row for each of "
                               f"{', '.join(SWEEP_EVICTIONS)}")
        out.rows[f"A21.{model}"] = tex


def eviction_counters(results: Path, out: Earlier) -> None:
    """A22: the counters that the eviction policy wrote in six runs of the sweep, one file for each run."""
    files = []
    for model, _ in SWEEP_FILES:
        for token, mode in STATS_MODES:
            file = f"stats_{model.lower()}_{token}.json"
            if not (results / file).is_file():
                raise EarlierError(f"results/{file} is not there")
            e = json.loads((results / file).read_text(encoding="utf-8"))
            if not isinstance(e, dict) or tuple(e) != STATS_KEYS:
                raise EarlierError(f"results/{file} does not have the keys {', '.join(STATS_KEYS)}")
            if e["mode"] != mode:
                raise EarlierError(f"results/{file}: the mode is {e['mode']}, and the file's name stands for {mode}")
            total, by = e["evictions"], {phase: e[f"evicted_{phase}"] for phase, _ in STATS_PHASES}
            if total <= 0 or sum(by.values()) != total:
                raise EarlierError(f"results/{file}: the counts by phase add up to {sum(by.values())}, and evictions is {total}")
            tag, cells = f"A22.{model}.{token}", {"evictions": fmt_int(total), "table_reads": fmt_int(e["phase_reloads"])}
            out.note("A22", f"{tag}.evictions", cells["evictions"], file, "evictions", total)
            for phase, _ in STATS_PHASES:
                cells[phase] = fmt_int(by[phase])
                out.note("A22", f"{tag}.{phase}", cells[phase], file, f"evicted_{phase}", by[phase])
                # A phase's share of the file's own evictions, for a reader of the numbers file. No table prints it.
                out.context(f"{tag}.{phase}_pct", file, f"100 * evicted_{phase} / evictions",
                            f"100 * {by[phase]} / {total} = {100.0 * by[phase] / total:.4f}")
            out.note("A22", f"{tag}.table_reads", cells["table_reads"], file, "phase_reloads", e["phase_reloads"])
            out.context(f"{tag}.mode", file, "mode", e["mode"])
            out.context(f"{tag}.inserts_touches", file, "inserts, touches", f"{e['inserts']}, {e['touches']}")
            files.append(cells)
    labels = [("evictions", "Evictions"), *STATS_PHASES, ("table_reads", "Reads of the phase table")]
    out.rows["A22"] = [label + " & " + " & ".join(cells[key] for cells in files) + " \\\\" for key, label in labels]


def second_probe(results: Path, out: Earlier) -> None:
    """A23: the reload probe of the 7B model. No row of it read from NVMe, and that is all the text prints of it."""
    file = "vllm_stage0b.csv"
    rows = _csv(results, file)
    _columns(file, rows, PROBE_COLUMNS)
    if len(rows) != PROBE_ROWS:
        raise EarlierError(f"results/{file} has {len(rows)} rows, and the text speaks of {PROBE_ROWS}")
    for line, r in enumerate(rows, start=2):
        tag, where = f"A23.{r['cpu_buf']}.{int(r['ctx_tokens'])}", f"line {line} ({r['cpu_buf']}, ctx_tokens {r['ctx_tokens']})"
        if "-7B-" not in r["model"]:
            raise EarlierError(f"results/{file}, {where}: the model {r['model']} is not the 7B model")
        if float(r["nvme_read_mb"]) != 0.0:
            raise EarlierError(f"results/{file}, {where}: nvme_read_mb is {r['nvme_read_mb']}, and the text says that no row "
                               "read from NVMe")
        out.context(f"{tag}.times_ms", file, f"{where} cold_ms, gpu_hit_ms, reload_ms",
                    f"{r['cold_ms']}, {r['gpu_hit_ms']}, {r['reload_ms']}")
        out.context(f"{tag}.model", file, f"{where} model", r["model"])
    reads = [float(r["nvme_read_mb"]) for r in rows]
    out.note("A23", "A23.read_mib", fmt_int(max(reads)), file, "nvme_read_mb, every row", f"{max(reads)} in {len(rows)} rows")
    out.rows["A23"] = []


def reload_tikz(results: Path | str) -> str:
    """The text of the picture of the reload probes of the 14B model, with the cold and the reload time of each probe."""
    file = "vllm_stage0b_14b.csv"
    by: dict[str, list[tuple[int, float, float]]] = {}
    try:
        for r in _csv(Path(results), file):
            by.setdefault(r["cpu_buf"].split("G")[0], []).append((int(r["ctx_tokens"]), float(r["cold_ms"]) / 1000.0,
                                                                   float(r["reload_ms"]) / 1000.0))
    except KeyError as e:
        raise EarlierError(f"results/{file} lacks the column {e} that the plot needs") from e
    if len(by) != 2 or len({tuple(ctx for ctx, _, _ in probes) for probes in by.values()}) != 1:
        raise EarlierError(f"results/{file}: the plot needs two buffer sizes with the same prompt lengths")
    calls: list[str] = []
    for kind, pick in (("cold", 1), ("reload", 2)):
        for mark, (size, probes) in zip("ab", by.items()):
            points = ",".join(f"{p[0] / 1000.0:.3f}/{p[pick]:.4f}" for p in probes)  # thousands of tokens / seconds
            calls.append(f"\\reloadseries{{{len(calls)}}}{{{size}}}{{{kind}}}{{{mark}}}{{{points}}}")
    return TIKZ.replace("%%SERIES%%", "\n".join(calls))


def recompute(results_dir: Path | str, out: Earlier | None = None) -> Earlier:
    """The three parts of this module, into ``out`` or into a new object."""
    out, results = out if out is not None else Earlier(), Path(results_dir)
    try:
        policy_sweep(results, out)
        eviction_counters(results, out)
        second_probe(results, out)
    except (KeyError, TypeError, ZeroDivisionError) as e:  # a field or a column that a table needs is not in the file
        raise EarlierError(f"an old result file lacks a value that a table needs: {type(e).__name__}: {e}") from e
    return out


def src_lines(out: Earlier, block: str) -> list[str]:
    """The ``% src:`` lines of a block, as the text holds them under its table or paragraph."""
    return [f"% src: results/{file} :: " + "; ".join(values) for file, values in out.sources.get(block, {}).items()]


def render_tex(out: Earlier) -> str:
    lines = ["% Rows of the tables of the earlier single runs of a live vLLM server. Made by `python -m analysis.earlier_q2`",
             "% from results/. Do not edit: the values are the old files' own."]
    for block in BLOCKS:
        lines += [f"%% ---- {block} rows ----", *out.rows[block], *src_lines(out, block), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results", help="the results folder with the old files at its top")
    ap.add_argument("--out", required=True, help="the folder for numbers_earlier_q2.csv, earlier_q2_rows.tex and the picture")
    args = ap.parse_args(argv)
    try:
        out, picture = recompute(args.results), reload_tikz(args.results)
    except (EarlierError, json.JSONDecodeError) as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "earlier_q2_rows.tex").write_text(render_tex(out), encoding="utf-8")
    (out_dir / TIKZ_NAME).write_text(picture, encoding="utf-8")
    with (out_dir / "numbers_earlier_q2.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(NUMBERS_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(out.numbers)
    printed = sum(1 for n in out.numbers if n["printed"] != NOT_PRINTED)
    print(f"numbers_earlier_q2.csv: {printed} printed numbers and {len(out.numbers) - printed} for context, from results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
