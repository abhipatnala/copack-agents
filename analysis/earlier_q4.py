"""Recompute the earlier single runs of a mixed fleet from the repository's old result files.

Two old files at the top of ``results/`` hold these runs:

- ``messy_real_world_stress.csv``: one row for each mode and fleet size, five rows.
- ``stats_messy_v24.json``: the eviction counts that the policy of one server wrote.

The functions take ``(results, out)`` as ``density()`` of ``analysis.earlier`` does, and
``out`` is that module's ``Earlier``:

- ``fleet()``: the table of the five runs (block A41, its rows in ``out.rows["A41"]``)
  and the seed, the mix and the sum of the memory targets (block A42, no rows).
- ``evictions()``: the eviction counts by phase (block A43, rows in ``out.rows["A43"]``).

``graph()`` returns the text of the paper's picture ``paper/figures/earlier-fleet.tikz``,
with the values that it draws, and ``src_lines()`` returns the ``% src:`` lines of
``paper/sections/earlier-q4.tex``. A test compares both tracked files with them.

Every value is one field of one row, or plain arithmetic inside one file. No value sets one
mode against another. A row that the table does not expect, a row that it lacks, two rows
for one column, rows of one fleet size with two mixes, and counts by phase that do not add
up to the file's total stop with ``EarlierError``.
"""
from __future__ import annotations

import json
from pathlib import Path

from analysis.earlier import Earlier, EarlierError, _csv, fmt_int

FLEET_FILE, STATS_FILE = "messy_real_world_stress.csv", "stats_messy_v24.json"
# The five runs of the fleet file, in the order of the table's columns.
RUNS = (("unscheduled", 48), ("delta_lru_fcfs", 48), ("coloc_v24", 48), ("delta_lru_fcfs", 96), ("coloc_v24", 96))
CLASSES = ("simple", "medium", "complex", "sleeper")
# A row of the table: its label, the file's column, what divides the column's value, the decimals, and whether a
# rule stands above the row. The file gives times to first token in ms; the table gives every time in seconds.
ROWS = (("Turns done", "completed_turns", 1, 0, False), ("Agents done", "verified_agents", 1, 0, False),
        ("OOM kills", "oom_kills", 1, 0, False), ("Errors", "errors", 1, 0, False),
        ("Makespan (s)", "makespan_s", 1, 1, False), ("Tokens/s", "gen_toks_per_s", 1, 1, False),
        ("TTFT p50 (s)", "ttft_p50_ms", 1000, 1, True), ("TTFT p95 (s)", "ttft_p95_ms", 1000, 1, False),
        ("Simple, done (s)", "simple_avg_done_s", 1, 1, False), ("Complex, done (s)", "complex_avg_done_s", 1, 1, False),
        ("Complex, first (s)", "complex_cold_t0_p50_ms", 1000, 1, False),
        ("Complex, later (s)", "complex_warm_p50_ms", 1000, 1, False),
        ("KV hit, total (\\%)", "vllm_total_kv_hit_pct", 1, 1, True), ("KV hit, GPU (\\%)", "vllm_gpu_kv_hit_pct", 1, 1, False),
        ("Reused (M tokens)", "vllm_kv_tokens_reused_m", 1, 2, False), ("SSD read (GiB)", "nvme_read_gb", 1, 1, False),
        ("SSD in use (\\%)", "nvme_used_pct", 1, 1, False), ("KV files deleted", "kv_gc_files_deleted", 1, 0, False),
        ("Gate yields", "io_gate_yields", 1, 0, False),
        ("Peak RAM (MiB)", "sb_ram_peak_mb", 1, 0, True), ("Peak kernel (MiB)", "sb_kernel_peak_mb", 1, 1, False))
# The harness wrote 0.0 into these two columns when no complex agent, or no later turn of one, came to an end.
ZERO_IS_NONE = ("complex_avg_done_s", "complex_warm_p50_ms")
PHASES = ("thinking", "idle", "closed", "unknown", "acting")  # the columns of the table of evictions
# The picture: the two modes that finished every turn, and for each fleet size three times in seconds.
GRAPH_MODES = ("delta_lru_fcfs", "coloc_v24")
GRAPH_ROWS = (("Simple", "simple_avg_done_s"), ("Complex", "complex_avg_done_s"), ("Makespan", "makespan_s"))
GRAPH_TOP = {48: 0.0, 96: -1.46}  # y of the first row of a fleet size, in cm
GRAPH_STEP = 0.42  # from a row to the next
GRAPH_END = 1500  # the end of the time axis, in seconds
# What the paragraphs of the paper's text print, by id, in the order of their "% src:" lines.
TEXT_RAN = ("A42.48.mix_simple", "A42.48.mix_medium", "A42.48.mix_complex", "A42.48.mix_sleeper", "A41.unscheduled.48.n",
            "A42.96.mix_simple", "A42.96.mix_medium", "A42.96.mix_complex", "A42.96.mix_sleeper", "A41.coloc_v24.96.n", "A42.seed")
TEXT_SHOWS = ("A41.unscheduled.48.oom_kills", "A41.unscheduled.48.verified_agents", "A41.unscheduled.48.n",
              "A41.unscheduled.48.completed_turns", "A41.delta_lru_fcfs.48.completed_turns", "A41.coloc_v24.96.n",
              "A41.coloc_v24.96.completed_turns", "A42.ssd_in_use_max_pct", "A41.coloc_v24.96.kv_gc_files_deleted",
              "A41.coloc_v24.48.vllm_total_kv_hit_pct", "A41.coloc_v24.96.vllm_total_kv_hit_pct",
              "A41.delta_lru_fcfs.48.vllm_total_kv_hit_pct", "A41.delta_lru_fcfs.96.vllm_total_kv_hit_pct",
              "A42.kernel_peak_max_mib")
TEXT_LIMITS = ("A41.unscheduled.48.n", "A41.coloc_v24.96.n", "A42.48.nominal_gib", "A42.96.nominal_gib")
TEXT_EVICTIONS = ("A43.all", "A43.reloads", "A43.thinking_pct")
FIGURE = ("A41.unscheduled.48.n", "A41.coloc_v24.96.n")
# A line that names a file of the repository and not a result: the third fleet size that the run script asks of
# the server whose policy wrote the counts.
SCRIPT_SRC = "% src: code:scripts/run_messy_real_world_gpu.sh :: 160"


def _runs(results: Path) -> dict[tuple[str, int], tuple[int, dict[str, str]]]:
    """The rows of the fleet file by mode and fleet size, each with its line: the five runs, no more and no fewer."""
    file = FLEET_FILE
    by: dict[tuple[str, int], tuple[int, dict[str, str]]] = {}
    for line, r in enumerate(_csv(results, file), start=2):
        key = (r["mode"], int(r["n_agents"]))
        if key in by:
            raise EarlierError(f"results/{file}: lines {by[key][0]} and {line} are both {key[0]} with {key[1]} agents")
        if key not in RUNS:
            raise EarlierError(f"results/{file}, line {line}: {key[0]} with {key[1]} agents is not a run of the table")
        by[key] = (line, r)
    lacks = [f"{mode} with {n} agents" for mode, n in RUNS if (mode, n) not in by]
    if lacks:
        raise EarlierError(f"results/{file} has no row of " + ", ".join(lacks))
    return by


def fleet(results: Path, out: Earlier) -> None:
    """A41: one column of the table for each run of the fleet file. A42: the seed, the mix, the memory targets."""
    file, by = FLEET_FILE, _runs(Path(results))
    seeds = {r["seed"] for _, r in by.values()}
    if len(seeds) != 1:
        raise EarlierError(f"results/{file}: the rows do not all have one seed")
    out.note("A42", "A42.seed", seeds.pop(), file, "seed, every row", "one value")
    for n in sorted({n for _, n in RUNS}):  # the mix and the sum of the memory targets belong to a fleet size
        runs = [by[key][1] for key in RUNS if key[1] == n]
        for column in [f"mix_{c}" for c in CLASSES] + ["nominal_sb_gb"]:
            if len({r[column] for r in runs}) != 1:
                raise EarlierError(f"results/{file}: the rows with {n} agents do not all have one {column}")
        if sum(int(runs[0][f"mix_{c}"]) for c in CLASSES) != n:
            raise EarlierError(f"results/{file}: the mix of the rows with {n} agents does not add up to {n}")
        for c in CLASSES:
            out.note("A42", f"A42.{n}.mix_{c}", runs[0][f"mix_{c}"], file, f"mix_{c}, every row with n_agents {n}", "one value")
        out.note("A42", f"A42.{n}.nominal_gib", runs[0]["nominal_sb_gb"], file, f"nominal_sb_gb, every row with n_agents {n}",
                 "one value")
    for name, column, decimals in (("ssd_in_use_max_pct", "nvme_used_pct", 1), ("kernel_peak_max_mib", "sb_kernel_peak_mb", 1)):
        line, r = max(by.values(), key=lambda lr: float(lr[1][column]))  # the largest value of a column over the five rows
        out.note("A42", f"A42.{name}", f"{float(r[column]):,.{decimals}f}", file, f"max {column} over the rows",
                 f"{r[column]} in line {line}")
    cells: dict[str, list[str]] = {column: [] for _, column, *_ in ROWS}
    for mode, n in RUNS:
        line, r = by[(mode, n)]
        tag, where = f"A41.{mode}.{n}", f"line {line} ({mode}, n_agents {n})"
        out.note("A41", f"{tag}.n", fmt_int(n), file, f"{where} n_agents", n)
        for _, column, over, decimals, _ in ROWS:
            x = float(r[column])
            if column in ZERO_IS_NONE and x == 0:
                out.context(f"{tag}.{column}", file, f"{where} {column}", f"{r[column]}: none came to an end")
                cells[column].append("---")
                continue
            printed = f"{x / over:,.{decimals}f}"
            out.note("A41", f"{tag}.{column}", printed, file, f"{where} {column}" + (f" / {over}" if over != 1 else ""), r[column])
            cells[column].append(printed)
        out.context(f"{tag}.first_error", file, f"{where} first_error", r["first_error"] or "(empty)")
        out.context(f"{tag}.freezes", file, f"{where} freezes, restores, peak_live_sandboxes",
                    f"{r['freezes']}, {r['restores']}, {r['peak_live_sandboxes']}")
    tex = ["Agents & " + " & ".join(fmt_int(n) for _, n in RUNS) + " \\\\", "\\midrule"]  # the second line of the table's head
    for label, column, _, _, rule in ROWS:
        tex += (["\\midrule"] if rule else []) + [f"{label} & " + " & ".join(cells[column]) + " \\\\"]
    out.rows["A41"] = tex


def evictions(results: Path, out: Earlier) -> None:
    """A43: the eviction counts of the one server whose policy wrote them, by the phase of the block's agent."""
    file, path = STATS_FILE, Path(results) / STATS_FILE
    if not path.is_file():
        raise EarlierError(f"results/{file} is not there")
    e = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(e, dict):
        raise EarlierError(f"results/{file} is not one object of counts")
    total, parts = e["evictions"], {name[len("evicted_"):]: v for name, v in e.items() if name.startswith("evicted_")}
    lacks = [p for p in PHASES if p not in parts]
    if lacks:
        raise EarlierError(f"results/{file} has no count for " + ", ".join(lacks))
    if not total or sum(parts.values()) != total:
        raise EarlierError(f"results/{file}: the counts by phase add up to {sum(parts.values())}, and evictions is {total}")
    counts, shares = [], []
    for phase in PHASES:
        share = 100.0 * parts[phase] / total
        out.note("A43", f"A43.{phase}", fmt_int(parts[phase]), file, f"evicted_{phase}", parts[phase])
        out.note("A43", f"A43.{phase}_pct", f"{share:.1f}", file, f"100 x evicted_{phase} / evictions",
                 f"100 x {parts[phase]} / {total} = {share:.4f}")
        counts.append(fmt_int(parts[phase]))
        shares.append(f"{share:.1f}")
    out.note("A43", "A43.all", fmt_int(total), file, "evictions", total)
    out.note("A43", "A43.reloads", fmt_int(e["phase_reloads"]), file, "phase_reloads", e["phase_reloads"])
    for name in sorted(set(parts) - set(PHASES)):  # a count that the table has no column for
        out.context(f"A43.{name}", file, f"evicted_{name}", parts[name])
    out.context("A43.mode", file, "mode", e["mode"])
    out.rows["A43"] = ["Evictions & " + " & ".join(counts + [fmt_int(total)]) + " \\\\",
                       "Share (\\%) & " + " & ".join(shares) + " & \\\\"]


def graph(results: Path | str) -> str:
    """The text of paper/figures/earlier-fleet.tikz: for each fleet size and mode, three times of the fleet file."""
    by = _runs(Path(results))
    bars = []
    for n in sorted(GRAPH_TOP):
        for i, (_, column) in enumerate(GRAPH_ROWS):
            y = GRAPH_TOP[n] - i * GRAPH_STEP
            for mode in GRAPH_MODES:
                value = by[(mode, n)][1][column]
                if not 0 < float(value) <= GRAPH_END:
                    raise EarlierError(f"results/{FLEET_FILE}: {column} of {mode} with {n} agents is {value}, "
                                       f"and the picture draws from 0 to {GRAPH_END}")
                if mode == GRAPH_MODES[0]:
                    bars.append(f"\\fill[black!60] (0,{y + 0.02:.2f}) rectangle ({value},{y + 0.15:.2f});")
                else:
                    bars.append(f"\\draw[fill=white,line width=0.4pt] (0,{y - 0.15:.2f}) rectangle ({value},{y - 0.02:.2f});")
    labels = []
    for n in sorted(GRAPH_TOP):
        labels.append(f"\\node[anchor=east,inner sep=1pt] at ({GRAPH_END - 20},{GRAPH_TOP[n]:.2f}) {{{n} agents}};")
        for i, (label, _) in enumerate(GRAPH_ROWS):
            labels.append(f"\\node[anchor=east,inner sep=1pt] at (-30,{GRAPH_TOP[n] - i * GRAPH_STEP:.2f}) {{{label}}};")
    return "\n".join([
        "% The earlier runs of a mixed fleet: three times of the two modes that finished",
        "% every turn, for the two fleet sizes. A TikZ picture for one column.",
        "% Made by analysis/earlier_q4.py from results/messy_real_world_stress.csv: the",
        "% right end of each bar is a value of that file, in seconds, as the file has it.",
        "% A filled bar is the mode delta_lru_fcfs and an open bar is the mode coloc_v24.",
        "% Do not edit: a test compares this file with what the analysis writes.",
        "% The appendix reads the file from a line that holds more than the read, so",
        "% check_sources.py does not take these coordinates for numbers of the paper.",
        "% x is a time in seconds, y is a place on the page in cm.",
        "\\begin{tikzpicture}[x=0.004cm,y=1cm,font=\\sffamily\\scriptsize]",
        "\\foreach \\t in {500,1000,1500}",
        "  \\draw[black!25] (\\t,-2.52) -- (\\t,0.24);",
        "% the legend",
        "\\fill[black!60] (0,0.42) rectangle (100,0.55);",
        "\\node[anchor=west,inner sep=2pt] at (100,0.485) {LRU};",
        "\\draw[fill=white,line width=0.4pt] (375,0.42) rectangle (475,0.55);",
        "\\node[anchor=west,inner sep=2pt] at (475,0.485) {All};",
        "% the fleet sizes and the rows",
        *labels,
        "% the values",
        *bars,
        "% the axes",
        "\\draw[black!70] (0,0.24) -- (0,-2.52) -- (1500,-2.52);",
        "\\foreach \\t/\\l in {0/0,500/500,1000/{1,000},1500/{1,500}}",
        "  \\draw[black!70] (\\t,-2.52) -- ++(0,-2pt) node[below,inner sep=2pt] {\\l};",
        "\\node at (750,-3.02) {Time (s)};",
        "\\end{tikzpicture}",
        ""])


def src_lines(out: Earlier) -> list[str]:
    """The "% src:" lines of paper/sections/earlier-q4.tex, in the file's order, after fleet() and evictions()."""
    by_id = {n["id"]: n for n in out.numbers}

    def line(file: str, ids: tuple[str, ...]) -> str:
        values: list[str] = []
        for ident in ids:
            v = by_id[ident]["printed"].replace(",", "")
            if by_id[ident]["file"] != f"results/{file}":
                raise EarlierError(f"{ident} is not a number of results/{file}")
            if v not in values:
                values.append(v)
        return f"% src: results/{file} :: " + "; ".join(values)

    return [line(FLEET_FILE, TEXT_RAN),
            f"% src: results/{FLEET_FILE} :: " + "; ".join(out.sources["A41"][FLEET_FILE]),
            line(FLEET_FILE, FIGURE),
            line(FLEET_FILE, TEXT_SHOWS),
            line(FLEET_FILE, TEXT_LIMITS),
            line(STATS_FILE, tuple(f"A43.{p}{s}" for s in ("", "_pct") for p in PHASES) + ("A43.all",)),
            line(STATS_FILE, TEXT_EVICTIONS), SCRIPT_SRC]
