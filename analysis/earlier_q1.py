"""Earlier single runs, part 1: idle microVMs on nested KVM, from the repository's old result files.

The functions of this module add to what ``analysis.earlier.density`` gives
(ids ``A1.*``, six rows of one table). Each takes ``(results, out)`` as
``density`` does, and ``density`` runs before them. ``q1`` calls them in
the order of the text, ``paper/sections/earlier-q1.tex``:

- A11, ``density_more``: the rows of the density files that the first table
  lacks. They are the two rows that boot each VM by itself, the Python row
  with no swap, and the two runs with clustered reads of each guest: one in
  the file of the other modes (``density_c_1024.summary.json``,
  ``density_py.summary.json``) and one in a file of its own
  (``density_*_v22_smart.summary.json``).
- A12, ``density_times``: the other columns of every row: the peak of
  memory, the disk use, the wake times in seconds, the run time, what the
  wake timer of the row's mode spans and how the row's status says the run
  ended.
- A13, ``density_rows`` and ``kernel_graph``: kernel memory against the live
  VMs in every row of ``density_c_1024.csv``, ``density_py.csv`` and the two
  ``*_v22_smart.csv`` files. ``kernel_graph`` returns the text of the
  tracked picture ``paper/figures/earlier-kernel.tikz``, with every
  coordinate in it.
- A14, ``traces``: the one value that the text gives of the two ``e2e_*``
  traces.
- A17, ``cycles``: the freeze and wake cycles on three memory backends,
  ``fc_micro_v2.json``.

Every value is one row's or one field's, or plain arithmetic on one row:
a time in milliseconds over 1,000, kernel memory over the live VMs of the
same row. No value is a difference or a ratio of two modes or two runs.
A number that the first table or its paragraph prints keeps its ``A1.*``
id and its ``% src:`` line: ``KEPT_SRC`` holds those lines, and
``density_more`` stops if a value of them is not one of ``density``'s.

A file that is not there, a density file of another guest, a file with a
mode that the text does not name, a run whose status is not of a known
form, a run file whose last row is not its summary, and a file of cycles
with another set of backends stop with ``EarlierError``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from analysis.earlier import Earlier, EarlierError, NOT_PRINTED, _csv, _summary, fmt_half_up, fmt_int

SMART = "V2_smart_uffd_noswap"  # the earlier code's mode with clustered reads
WORKLOADS = {"C": "calib_c", "Py": "py314"}  # the guest's name in the density files
# Every row of the two tables, in the order of the text: the guest's token, the file's stem, the mode, the row's
# label, and for a row of the first table of analysis.earlier its place in that table's rows.
CASES = (("C", "density_c_1024", "S0_noswap_unique", "no swap, fresh boot", None),
         ("C", "density_c_1024", "S0_noswap_golden", "no swap", 0),
         ("C", "density_c_1024", "S1_swap_8g_golden", "8 GiB swap", 1),
         ("C", "density_c_1024", "S2_swap_32g_golden", "32 GiB swap", 2),
         ("C", "density_c_1024", "V2_uffd_noswap", "freeze and exit", 3),
         ("C", "density_c_1024", SMART, "clustered reads, A", None),
         ("C", "density_c_1024_v22_smart", SMART, "clustered reads, B", None),
         ("Py", "density_py", "S0_noswap_unique", "no swap, fresh boot", None),
         ("Py", "density_py", "S0_noswap_golden", "no swap", None),
         ("Py", "density_py", "S1_swap_8g_golden", "8 GiB swap", 4),
         ("Py", "density_py", "V2_uffd_noswap", "freeze and exit", 5),
         ("Py", "density_py", SMART, "clustered reads, A", None),
         ("Py", "density_py_v22_smart", SMART, "clustered reads, B", None))
# What the wake timer of a mode spans, as the harness of that time measured it.
TIMERS = {"unique": "boot and first setup call",
          "golden": "snapshot load; later a check call",
          "freeze": "request to answer, with waits"}
# The `% src:` lines of the first table and of its paragraph as the appendix has them: kept byte for byte.
KEPT_SRC = {
    "A1": ("% src: results/density_c_1024.summary.json :: 5120; 128; 122; 0.0; 391; 3.20; 6; 320; 315; 8.0; 8; 1009; 5; 904; 897; "
           "32.0; 32; 2873; 7; 1024; 76; 256; 3.37; 0",
           "% src: results/density_py.summary.json :: 312; 305; 8.0; 8; 527; 1.73; 7; 512; 84; 0.0; 155; 1.85; 0"),
    "A1.text": ("% src: results/density_c_1024.summary.json :: 8.0; 32.0; 42.3; 42.2; 3.20; 1024; 105; 948; 40.6; 100",
                "% src: results/density_py.summary.json :: 8.0; 43.2; 1.73; 512; 84; 428; 24.7; 64"),
}
# The blocks of the text in its order: a table or a paragraph, each with its `% src:` lines.
BLOCKS = ("A1", "A11", "A1.text", "A11.text", "A13.text", "A12", "A12.text", "A17", "A17.text", "A14.text")
TABLES = ("A11", "A12", "A17")
# A17: the backend and the mode of fc_micro_v2.json, the key of the ids, the row's label.
CYCLE_CASES = ((("file", False), "file", "File backend"), (("uffd", False), "pager", "Pager"),
               (("uffd", True), "pager_clustered", "Pager, clustered reads"))
# The picture: the mode, the TikZ style of its marks, its name in the legend.
MARKS = (("S0_noswap_unique", "qbox", "no swap, fresh boot"), ("S0_noswap_golden", "qboxf", "no swap"),
         ("S1_swap_8g_golden", "qring", "8 GiB swap"), ("S2_swap_32g_golden", "qdot", "32 GiB swap"),
         ("V2_uffd_noswap", "qplus", "freeze and exit"), (SMART, "qcross", "clustered reads, A and B"))
MARK_TEXT = {"qplus": "$+$", "qcross": "$\\times$"}  # the marks that are a sign and not a shape
GRAPH_FILES = (("C", "density_c_1024"), ("C", "density_c_1024_v22_smart"), ("Py", "density_py"), ("Py", "density_py_v22_smart"))


def _tag(wl: str, stem: str, mode: str) -> str:
    return f"{wl}.B" if stem.endswith("_v22_smart") else f"{wl}.{mode}"


def _entry(results: Path, wl: str, stem: str, mode: str) -> tuple[str, dict]:
    file = f"{stem}.summary.json"
    modes = _summary(results, file)
    if mode not in modes:
        raise EarlierError(f"results/{file} has no mode {mode}")
    if stem.endswith("_v22_smart") and len(json.loads((results / file).read_text(encoding="utf-8"))) != 1:
        raise EarlierError(f"results/{file} holds more than the one run of {mode}")
    if modes[mode]["workload"] != WORKLOADS[wl]:
        raise EarlierError(f"results/{file}: mode {mode} is of the guest {modes[mode]['workload']}, not {WORKLOADS[wl]}")
    return file, modes[mode]


def _ended(file: str, mode: str, status: str) -> str:
    """How the row's status says that the run ended: the file's own words for a failure."""
    if re.fullmatch(r"DONE:OOM \(\d+ kills\) at N=\d+", status):
        return "OOM kill"
    if re.fullmatch(r"CAP_OK:\d+/\d+", status):
        return "final sample"
    failed = re.fullmatch(r"DONE:.*?((?:[A-Z0-9]+ failed)|Connection refused)[: ]*", status)
    if not failed:
        raise EarlierError(f"results/{file}: the status of {mode} is of no known form: {status}")
    return f"\\texttt{{{failed.group(1)}}}"


def _again(out: Earlier, block: str, *idents: str) -> None:
    """Numbers that another block has noted and that this block prints again: they keep their ids."""
    by_id = {n["id"]: n for n in out.numbers}
    for ident in idents:
        if ident not in by_id or by_id[ident]["printed"] == NOT_PRINTED:
            raise EarlierError(f"{ident} is not a printed number yet: density() of analysis.earlier runs first")
        n = by_id[ident]
        values = out.sources.setdefault(block, {}).setdefault(n["file"].removeprefix("results/"), [])
        if n["printed"].replace(",", "") not in values:
            values.append(n["printed"].replace(",", ""))


def density_more(results: Path, out: Earlier) -> None:
    """A11: the rows of the density files that the first table lacks, and the whole table in the order of the text."""
    if len(out.rows.get("A1", [])) != 6:
        raise EarlierError("the six rows of density() of analysis.earlier are not there: it runs first")
    for block, lines in KEPT_SRC.items():  # the kept lines name values that density() still gives
        for line in lines:
            file, values = line.removeprefix("% src: results/").split(" :: ")
            lacks = [v for v in values.split("; ") if v not in out.printed(file)]
            if lacks:
                raise EarlierError(f"the kept line of {block} for results/{file} names values that density() does not give: {lacks}")
    tex = []
    for wl, stem, mode, label, old in CASES:
        if old is not None:
            tex.append(out.rows["A1"][old])
            continue
        file, e = _entry(results, wl, stem, mode)
        tag, where = f"A11.{_tag(wl, stem, mode)}", f"[{mode}]"
        live, kernel = e["live_vms"], e["kernel_mb"]
        if not live:
            raise EarlierError(f"results/{file}: mode {mode} has no live VM, so no value for each live VM")
        swap_gib, per_live = e["swap_peak_mb"] / 1024.0, kernel / live
        out.note("A11", f"{tag}.n_ok", fmt_int(e["n_ok"]), file, f"{where} n_ok", e["n_ok"])
        out.note("A11", f"{tag}.live", fmt_int(live), file, f"{where} live_vms", live)
        out.note("A11", f"{tag}.swap_gib", f"{swap_gib:.1f}", file, f"{where} swap_peak_mb / 1024", e["swap_peak_mb"])
        out.note("A11", f"{tag}.kernel", fmt_int(kernel), file, f"{where} kernel_mb", kernel)
        out.note("A11", f"{tag}.kernel_per_live", f"{per_live:.2f}", file, f"{where} kernel_mb / live_vms",
                 f"{kernel} / {live} = {per_live:.4f}")
        out.note("A11", f"{tag}.oom", fmt_int(e["oom_kills"]), file, f"{where} oom_kills", e["oom_kills"])
        out.context(f"{tag}.status", file, f"{where} status", e["status"])
        if mode == SMART:
            cs = e["coordinator_summary"]
            out.note("A11.text", f"{tag}.peak_live", fmt_int(cs["peak_live_vms"]), file, f"{where} coordinator_summary.peak_live_vms",
                     cs["peak_live_vms"])
            out.note("A11.text", f"{tag}.frozen", fmt_int(cs["frozen_vms"]), file, f"{where} coordinator_summary.frozen_vms",
                     cs["frozen_vms"])
            checked = re.fullmatch(r"CAP_OK:(\d+)/(\d+)", str(e["status"]))
            if checked:  # a run that reached its target: the last sample
                out.note("A11.text", f"{tag}.sample_ok", checked.group(1), file, f"{where} status", e["status"])
                out.note("A11.text", f"{tag}.sample_n", checked.group(2), file, f"{where} status", e["status"])
            out.context(f"{tag}.freezes", file, f"{where} coordinator_summary.freezes, restores, forks",
                        f"{cs['freezes']}, {cs['restores']}, {cs['forks']}")
        tex.append(f"{wl}, {label} & {fmt_int(e['n_ok'])} & {fmt_int(live)} & {swap_gib:.1f} & {fmt_int(kernel)} & "
                   f"{per_live:.2f} & {fmt_int(e['oom_kills'])} \\\\")
    # The numbers of the new rows that the paragraph under the table prints again.
    _again(out, "A11.text", "A11.C.S0_noswap_unique.oom", "A11.C.S0_noswap_unique.n_ok", "A11.Py.S0_noswap_golden.oom",
           f"A11.C.{SMART}.n_ok", f"A11.C.{SMART}.live")
    out.rows["A11"] = tex


def density_times(results: Path, out: Earlier) -> None:
    """A12: for every row of the first table its peak of memory, its disk use, its times, and what the times span."""
    groups: dict[str, list[str]] = {kind: [] for kind in TIMERS}
    for wl, stem, mode, label, old in CASES:
        file, e = _entry(results, wl, stem, mode)
        tag, where = f"A12.{_tag(wl, stem, mode)}", f"[{mode}]"
        kind = "unique" if mode.endswith("_unique") else "freeze" if mode.startswith("V2_") else "golden"
        p50, p95 = e["wake_p50_ms"] / 1000.0, e["wake_p95_ms"] / 1000.0
        if (wl, mode) == ("C", "S2_swap_32g_golden"):  # the memory limit of the first caption is this field: it keeps its id
            _again(out, "A12", "A1.cap_mib")
        else:
            out.note("A12", f"{tag}.ram_peak", fmt_int(e["ram_peak_mb"]), file, f"{where} ram_peak_mb", e["ram_peak_mb"])
        if old is not None and mode == "V2_uffd_noswap":  # a number of the first paragraph: it keeps its id
            _again(out, "A12", f"A1.{wl}.{mode}.disk_gib")
        else:
            out.note("A12", f"{tag}.disk_gib", fmt_half_up(e["disk_delta_gb"], 1), file, f"{where} disk_delta_gb", e["disk_delta_gb"])
        if re.search(r"swap_\d+g", mode):  # the size of the swap device in the row's label, a number of the first table
            _again(out, "A12", f"A1.{wl}.{mode}.swap_size_gib")
        out.note("A12", f"{tag}.wake_p50_s", f"{p50:.4f}", file, f"{where} wake_p50_ms / 1000", e["wake_p50_ms"])
        out.note("A12", f"{tag}.wake_p95_s", f"{p95:.4f}", file, f"{where} wake_p95_ms / 1000", e["wake_p95_ms"])
        out.note("A12", f"{tag}.elapsed_s", f"{e['elapsed_s']:,.2f}", file, f"{where} elapsed_s", e["elapsed_s"])
        out.context(f"{tag}.ended", file, f"{where} status", e["status"])
        groups[kind].append(f"{wl}, {label} & {fmt_int(e['ram_peak_mb'])} & {fmt_half_up(e['disk_delta_gb'], 1)} & {p50:.4f} & {p95:.4f} & "
                            f"{TIMERS[kind]} & {e['elapsed_s']:,.2f} & {_ended(file, mode, str(e['status']))} \\\\")
        if mode.startswith("V2_") and wl == "C" and (mode != SMART or stem.endswith("_v22_smart")):
            cs = e["coordinator_summary"]  # the two C runs that the text sets side by side
            out.note("A12.text", f"{tag}.watermark", f"{cs['effective_wm_frac']:g}", file,
                     f"{where} coordinator_summary.effective_wm_frac", cs["effective_wm_frac"])
            if mode == SMART:
                out.note("A12.text", f"{tag}.prefetch_pages", fmt_int(cs["uffd_prefetch_pages"]), file,
                         f"{where} coordinator_summary.uffd_prefetch_pages", cs["uffd_prefetch_pages"])
    # The rows stand in three groups, one for each timer, so that no column sets a swap row beside a freeze row.
    out.rows["A12"] = [row for i, kind in enumerate(TIMERS) for row in (["\\midrule"] if i else []) + groups[kind]]


def _series(results: Path) -> list[tuple[str, str, str, list[tuple[int, float]]]]:
    """For each run file and each of its modes: (live VMs, kernel memory) of every row, in the file's order."""
    series = []
    for wl, stem in GRAPH_FILES:
        file, rows = f"{stem}.csv", _csv(results, f"{stem}.csv")
        modes = list(dict.fromkeys(r["mode"] for r in rows))
        known = [m for _, s, m, _, _ in CASES if s == stem]
        if modes != known or {r["workload"] for r in rows} != {WORKLOADS[wl]}:
            raise EarlierError(f"results/{file}: its modes are {modes}, not {known}, or a row is of another guest")
        entries = _summary(results, f"{stem}.summary.json")
        for mode in modes:
            of_mode = [r for r in rows if r["mode"] == mode]
            last, e = of_mode[-1], entries[mode]
            if (int(last["n_ok"]), int(last["live_vms"]), float(last["kernel_mb"])) != (e["n_ok"], e["live_vms"], e["kernel_mb"]):
                raise EarlierError(f"results/{file}: the last row of {mode} is not the entry of results/{stem}.summary.json")
            series.append((wl, stem, mode, [(int(r["live_vms"]), float(r["kernel_mb"])) for r in of_mode]))
    return series


def density_rows(results: Path, out: Earlier) -> None:
    """A13: kernel memory for each live VM over all rows of the runs, by guest and by the kind of the mode."""
    ranges: dict[tuple[str, str], list[tuple[str, float]]] = {}
    for wl, stem, mode, points in _series(results):
        key = "A" if mode == SMART and not stem.endswith("_v22_smart") else "B" if mode == SMART else mode
        out.context(f"A13.plot.{wl}.{key}", f"{stem}.csv", f"rows of {mode}: (live_vms, kernel_mb)",
                    " ".join(f"({n},{k:.1f})" for n, k in points))
        kind = "boot" if mode.endswith("_unique") else "freeze" if mode.startswith("V2_") else "baseline"
        ranges.setdefault((wl, kind), []).extend((f"{stem}.csv", k / n) for n, k in points)
    for (wl, kind), ratios in ranges.items():
        files = list(dict.fromkeys(f for f, _ in ratios))
        for name, pick in (("min", min), ("max", max)):
            file, x = pick(ratios, key=lambda fx: fx[1])
            if kind == "boot":
                out.context(f"A13.{wl}.{kind}.per_live_{name}", file, f"rows of the fresh-boot mode: {name} kernel_mb / live_vms", f"{x:.4f}")
                continue
            out.note("A13.text", f"A13.{wl}.{kind}.per_live_{name}", f"{x:.2f}", file,
                     f"every row of the {kind} modes in {', '.join(files)}: {name} kernel_mb / live_vms",
                     f"{x:.4f} over {len(ratios)} rows")
    # The most VMs that a row of a freeze mode has live, for each guest.
    for wl in WORKLOADS:
        file, n = max(((f"{stem}.csv", n) for w, stem, mode, points in _series(results) if w == wl and mode.startswith("V2_")
                       for n, _ in points), key=lambda fn: fn[1])
        out.note("A13.text", f"A13.{wl}.freeze.live_max", fmt_int(n), file, "every row of the freeze modes: max live_vms", n)


def kernel_graph(results: Path) -> str:
    """The text of paper/figures/earlier-kernel.tikz: every row of the run files as one mark."""
    styles = {mode: style for mode, style, _ in MARKS}
    lines = [
        "% Kernel memory of the cgroup against the live VMs: one mark for each row of the",
        "% earlier density runs. Made by `python -m analysis.earlier_q1 --graph` from the",
        "% run files results/density_c_1024.csv, density_c_1024_v22_smart.csv, density_py.csv",
        "% and density_py_v22_smart.csv. Do not edit: a test compares this file with the",
        "% command's text. A TikZ picture for one column; it reads no other file. The",
        "% appendix reads it with \\input inside the figure; the \\input does not stand alone",
        "% on its line there, so check_sources.py does not read the coordinates as numbers",
        "% of the paper. Each list below holds the rows of one mode as live VMs/kernel",
        "% memory in MiB, as the run file has them. Both axes are logarithmic: the picture",
        "% itself takes the logarithm, so that x and y are in decades. Black marks are the",
        "% C guest, grey marks the Python guest.",
        "\\begin{tikzpicture}[x=2.7cm,y=1.7cm,font=\\sffamily\\scriptsize,",
        "  qbox/.style={draw,rectangle,inner sep=0pt,minimum size=2.8pt,line width=0.4pt},",
        "  qboxf/.style={qbox,fill},",
        "  qring/.style={draw,circle,inner sep=0pt,minimum size=3.8pt,line width=0.4pt},",
        "  qdot/.style={fill,circle,inner sep=0pt,minimum size=2pt},",
        "  qplus/.style={inner sep=0pt,font=\\sffamily\\scriptsize},",
        "  qcross/.style={inner sep=0pt,font=\\sffamily\\scriptsize}]",
        "\\draw[black!70] (0.4,0.55) -- (3.05,0.55);",
        "\\draw[black!70] (0.4,0.55) -- (0.4,3.6);",
        "\\foreach \\t/\\l in {3/3,10/10,30/30,100/100,300/300,1000/{1,000}}",
        "  \\draw[black!70] ({log10(\\t)},0.55) -- ++(0,-2pt) node[below,inner sep=2pt] {\\l};",
        "\\foreach \\t/\\l in {10/10,30/30,100/100,300/300,1000/{1,000},3000/{3,000}}",
        "  \\draw[black!70] (0.4,{log10(\\t)}) -- ++(-2pt,0) node[left,inner sep=2pt] {\\l};",
        "\\node at (1.72,0.18) {Live VMs in the row};",
        "\\node[rotate=90] at (-0.02,2.15) {Kernel memory (MiB)};",
    ]
    for wl, stem, mode, points in _series(results):
        colour = "black" if wl == "C" else "black!45"
        lines.append(f"% results/{stem}.csv, {mode}")
        lines.append(f"\\foreach \\n/\\k in {{{','.join(f'{n}/{k:.1f}' for n, k in points)}}}")
        lines.append(f"  \\node[{styles[mode]},{colour}] at ({{log10(\\n)}},{{log10(\\k)}}) {{{MARK_TEXT.get(styles[mode], '')}}};")
    lines.append("% the legend")
    for i, (_, style, name) in enumerate(MARKS):
        y = f"{1.90 - 0.17 * i:.2f}"
        lines.append(f"\\node[{style}] at (1.88,{y}) {{{MARK_TEXT.get(style, '')}}};")
        lines.append(f"\\node[anchor=west,inner sep=1pt] at (1.95,{y}) {{{name}}};")
    lines.append("\\node[anchor=west,inner sep=1pt] at (1.84,0.88) {black: C guest};")
    lines.append("\\node[anchor=west,inner sep=1pt,black!45] at (1.84,0.72) {grey: Python guest};")
    lines.append("\\end{tikzpicture}")
    return "\n".join(lines) + "\n"


def cycles(results: Path, out: Earlier) -> None:
    """A17: the freeze and wake cycles on three memory backends."""
    file, tex = "fc_micro_v2.json", []
    if not (results / file).is_file():
        raise EarlierError(f"results/{file} is not there")
    data = json.loads((results / file).read_text(encoding="utf-8"))
    by = {(e["backend"], e["smart_mode"]): e for e in data["integrity"]}
    if len(by) != len(data["integrity"]) or set(by) != {case for case, _, _ in CYCLE_CASES}:
        raise EarlierError(f"results/{file}: the backends are not the three of the table, each once")
    if len({e["cycles"] for e in by.values()}) != 1 or not all(e["passed"] is True for e in by.values()):
        raise EarlierError(f"results/{file}: the backends do not all have one count of cycles and a pass")
    for case, key, label in CYCLE_CASES:
        e, tag, where = by[case], f"A17.{key}", f"integrity[backend {case[0]}, smart_mode {str(case[1]).lower()}]"
        p50, top, touch = e["wake_p50_ms"] / 1000.0, e["wake_max_ms"] / 1000.0, e["touch_p50_ms"] / 1000.0
        out.note("A17", f"{tag}.cycles", fmt_int(e["cycles"]), file, f"{where} cycles", e["cycles"])
        out.note("A17", f"{tag}.wake_p50_s", f"{p50:.5f}", file, f"{where} wake_p50_ms / 1000", e["wake_p50_ms"])
        out.note("A17", f"{tag}.wake_max_s", f"{top:.5f}", file, f"{where} wake_max_ms / 1000", e["wake_max_ms"])
        out.note("A17", f"{tag}.touch_p50_s", f"{touch:.5f}", file, f"{where} touch_p50_ms / 1000", e["touch_p50_ms"])
        out.note("A17", f"{tag}.diff_mib", f"{e['avg_diff_mb']:,.2f}", file, f"{where} avg_diff_mb", e["avg_diff_mb"])
        out.context(f"{tag}.passed", file, f"{where} passed, final_verify", f"{e['passed']}, {e['final_verify']}")
        out.context(f"{tag}.prefetch_pages", file, f"{where} uffd_prefetch_pages", e["uffd_prefetch_pages"])
        tex.append(f"{label} & {fmt_int(e['cycles'])} & {p50:.5f} & {top:.5f} & {touch:.5f} & {e['avg_diff_mb']:,.2f} \\\\")
    # The check of random bytes: one entry for each backend that it ran on, each with a pass.
    rng = [(r["backend"], r["rng_unique"]) for r in data["rng"]]
    if not rng or not all(unique is True for _, unique in rng) or not {b for b, _ in rng} <= {b for b, _ in by}:
        raise EarlierError(f"results/{file}: the check of random bytes is not a pass on backends of the table")
    out.note("A17.text", "A17.backends", fmt_int(len(by)), file, "integrity: the count of entries", len(by))
    out.note("A17.text", "A17.rng_backends", fmt_int(len(rng)), file, "rng: the count of entries, each with rng_unique true",
             "; ".join(f"{b} {u}" for b, u in rng))
    _again(out, "A17.text", "A17.file.cycles", "A17.file.diff_mib", "A17.pager.diff_mib", "A17.pager_clustered.diff_mib")
    out.rows["A17"] = tex


def traces(results: Path, out: Earlier) -> None:
    """A14: the read volume of the swap baseline in the first of the two traces beside a simulated KV server."""
    file = "e2e_t3_100.csv"
    rows = [r for r in _csv(results, file) if r["mode"] == "B0_swap_golden"]
    if len(rows) != 1:
        raise EarlierError(f"results/{file} has not one row of B0_swap_golden")
    out.note("A14.text", "A14.t3.swap.sb_read_mib", fmt_int(rows[0]["sb_read_mb"]), file, "line 2 (B0_swap_golden) sb_read_mb",
             rows[0]["sb_read_mb"])
    for other in _csv(results, "e2e_t5.csv"):
        out.context(f"A14.t5.{other['mode']}.errors", "e2e_t5.csv", f"({other['mode']}) errors, makespan_s",
                    f"{other['errors']}, {other['makespan_s']}")


def q1(results: Path | str, out: Earlier) -> None:
    """Every function of this part, in the order of the text. density() of analysis.earlier has run on `out`."""
    results = Path(results)
    try:
        density_more(results, out)
        density_rows(results, out)
        density_times(results, out)
        cycles(results, out)
        traces(results, out)
    except (KeyError, TypeError, ZeroDivisionError) as e:  # a field or a column that a table needs is not in the file
        raise EarlierError(f"an old result file lacks a value that a table needs: {type(e).__name__}: {e}") from e


def src_lines(out: Earlier, block: str) -> list[str]:
    """The `% src:` lines of a table or a paragraph: the kept lines, or one line for each file with the block's values."""
    if block in KEPT_SRC:
        return list(KEPT_SRC[block])
    return [f"% src: results/{file} :: " + "; ".join(values) for file, values in out.sources.get(block, {}).items()]


def section_src(out: Earlier) -> list[str]:
    """Every `% src:` line of the text, in its order."""
    return [line for block in BLOCKS for line in src_lines(out, block)]


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    from analysis.earlier import density

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results", help="the results folder with the old files at its top")
    ap.add_argument("--graph", action="store_true", help="print the text of the picture and nothing else")
    args = ap.parse_args(argv)
    try:
        if args.graph:
            sys.stdout.write(kernel_graph(Path(args.results)))
            return 0
        out = Earlier()
        density(Path(args.results), out)
        q1(args.results, out)
    except (EarlierError, json.JSONDecodeError) as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    for block in BLOCKS:
        print(f"%% ---- {block} ----")
        print("\n".join([*(out.rows[block] if block in TABLES else []), *src_lines(out, block)]))
    mine = [n for n in out.numbers if not n["id"].startswith("A1.")]
    printed = sum(1 for n in mine if n["printed"] != NOT_PRINTED)
    print(f"%% ids A11 to A19: {printed} printed numbers and {len(mine) - printed} for context, from results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
