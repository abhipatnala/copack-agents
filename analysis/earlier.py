"""Recompute the numbers of the earlier single runs from the repository's old result files.

    python -m analysis.earlier --results results --out <folder>

The old files lie at the top of ``results/``. One commit added them, before
any kit ran, and no command of this package changes them. The appendix of
earlier runs of the paper prints its tables and its pictures from them, in
four subsections. This module holds the first table of three of them:

- A1, the density runs on nested KVM: ``density_c_1024.summary.json`` and
  ``density_py.summary.json`` (one object for each mode: the harness's last
  row), with ``density_c_1024.csv`` for the range over a run's rows.
- A2, the reload of offloaded KV against a prefill: ``vllm_stage0b_14b.csv``.
- A3, the ramp of real agents: ``real_agent_stress.csv``.

``recompute()`` then calls the module of each subsection, which adds its
numbers to the same object: ``earlier_q1`` (idle microVMs, ids ``A11`` to
``A17``), ``earlier_q2`` (a live vLLM server, ``A21`` to ``A23``),
``earlier_q3`` (agents as OS processes, ``A32`` to ``A35``) and
``earlier_q4`` (a mixed fleet, ``A41`` to ``A43``). The head of each module
names its files.

The command writes ``numbers_earlier.csv`` (for each number: its id, the
printed value, the file, the row or field, and the raw value or the
arithmetic), ``earlier_rows.tex`` (the rows of the tables, each table with
the ``% src:`` lines that name its file and its values) and the text of the
four pictures that ``paper/figures/`` tracks (``earlier-*.tikz``). Every
value is one row's or one field's, or plain arithmetic on them. Each of
these runs is one run: there is no interval, and none is made.

A file that is not there, a mode or a column that a table needs and the
file lacks, two rows for one cell of a table, and a ratio that is not the
file's own ratio column stop the command with exit code 2.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

NUMBERS_COLUMNS = ("id", "printed", "file", "where", "raw")
NOT_PRINTED = "(not printed)"
# A1: the workload's token, the file's stem, the mode, the row's label.
DENSITY_CASES = (("C", "density_c_1024", "S0_noswap_golden", "no swap"), ("C", "density_c_1024", "S1_swap_8g_golden", "8 GiB swap"),
                 ("C", "density_c_1024", "S2_swap_32g_golden", "32 GiB swap"), ("C", "density_c_1024", "V2_uffd_noswap", "freeze and exit"),
                 ("Py", "density_py", "S1_swap_8g_golden", "8 GiB swap"), ("Py", "density_py", "V2_uffd_noswap", "freeze and exit"))
SWAP_MODES = ("S1_swap_8g_golden", "S2_swap_32g_golden")
RAMP_MODES = ("unscheduled", "coloc_v22")
MIN_LIVE = 96  # the rows of a swap run from this count of live VMs on give the range of kernel memory for each VM


class EarlierError(ValueError):
    """An old result file does not give a table its value."""


@dataclass
class Earlier:
    numbers: list[dict[str, str]] = field(default_factory=list)
    rows: dict[str, list[str]] = field(default_factory=dict)  # block -> the TeX rows of its table
    sources: dict[str, dict[str, list[str]]] = field(default_factory=dict)  # block -> file -> printed values

    def note(self, block: str, ident: str, printed: str, file: str, where: str, raw: object) -> None:
        """A printed number, with where it comes from."""
        self.numbers.append({"id": ident, "printed": printed, "file": f"results/{file}", "where": where, "raw": str(raw)})
        values = self.sources.setdefault(block, {}).setdefault(file, [])
        if printed.replace(",", "") not in values:
            values.append(printed.replace(",", ""))

    def context(self, ident: str, file: str, where: str, raw: object) -> None:
        """A value that no table prints, kept beside the numbers for a reader."""
        self.numbers.append({"id": ident, "printed": NOT_PRINTED, "file": f"results/{file}", "where": where, "raw": str(raw)})

    def printed(self, file: str) -> set[str]:
        return {v for per in self.sources.values() for v in per.get(file, [])}


def fmt_int(x: float) -> str:
    return f"{int(round(float(x))):,}"


def fmt_half_up(x: float, places: int) -> str:
    """A value with `places` decimals, rounded from its decimal text with a tie going up.

    Python's own format rounds the binary form of the number, so the file's 24.65 would print as 24.6
    and its 153.65 as 153.7. The decimal text of a field of a JSON file is the file's own text.
    shortcut: only the disk use of the density files is printed through this function, the one field
    with a tie that the binary form rounds down in today's files; use it at every format call of the
    five modules when a file with another such tie is added.
    """
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def _summary(results: Path, file: str) -> dict[str, dict]:
    path = results / file
    if not path.is_file():
        raise EarlierError(f"results/{file} is not there")
    return {e["mode"]: e for e in json.loads(path.read_text(encoding="utf-8"))}


def _csv(results: Path, file: str) -> list[dict[str, str]]:
    path = results / file
    if not path.is_file():
        raise EarlierError(f"results/{file} is not there")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def density(results: Path, out: Earlier) -> None:
    """A1: the last row of each mode of the two density runs."""
    tex = []
    for wl, stem, mode, label in DENSITY_CASES:
        file = f"{stem}.summary.json"
        modes = _summary(results, file)
        if mode not in modes:
            raise EarlierError(f"results/{file} has no mode {mode}")
        e, tag = modes[mode], f"A1.{wl}.{mode}"
        live, kernel = e["live_vms"], e["kernel_mb"]
        if not live:
            raise EarlierError(f"results/{file}: mode {mode} has no live VM, so no value for each live VM")
        swap_gib, per_live = e["swap_peak_mb"] / 1024.0, kernel / live
        out.note("A1", f"{tag}.n_ok", fmt_int(e["n_ok"]), file, f"[{mode}] n_ok", e["n_ok"])
        out.note("A1", f"{tag}.live", fmt_int(live), file, f"[{mode}] live_vms", live)
        out.note("A1", f"{tag}.swap_gib", f"{swap_gib:.1f}", file, f"[{mode}] swap_peak_mb / 1024", e["swap_peak_mb"])
        out.note("A1", f"{tag}.kernel", fmt_int(kernel), file, f"[{mode}] kernel_mb", kernel)
        out.note("A1", f"{tag}.kernel_per_live", f"{per_live:.2f}", file, f"[{mode}] kernel_mb / live_vms",
                 f"{kernel} / {live} = {per_live:.4f}")
        out.note("A1", f"{tag}.oom", fmt_int(e["oom_kills"]), file, f"[{mode}] oom_kills", e["oom_kills"])
        out.context(f"{tag}.status", file, f"[{mode}] status", e["status"])
        size = re.search(r"swap_(\d+)g", mode)
        if size:  # the size of the swap device is in the mode's name, and it is the row's label
            out.note("A1", f"{tag}.swap_size_gib", size.group(1), file, f"[{mode}] the mode's name", mode)
        if mode.startswith("V2_"):
            cs = e["coordinator_summary"]
            out.note("A1", f"{tag}.peak_live", fmt_int(cs["peak_live_vms"]), file, f"[{mode}] coordinator_summary.peak_live_vms",
                     cs["peak_live_vms"])
            out.note("A1", f"{tag}.frozen", fmt_int(cs["frozen_vms"]), file, f"[{mode}] coordinator_summary.frozen_vms", cs["frozen_vms"])
            out.note("A1", f"{tag}.disk_gib", fmt_half_up(e["disk_delta_gb"], 1), file, f"[{mode}] disk_delta_gb", e["disk_delta_gb"])
            checked = re.fullmatch(r"CAP_OK:(\d+)/(\d+)", str(e["status"]))
            if not checked:
                raise EarlierError(f"results/{file}: the status of {mode} is not CAP_OK:<checked>/<sample>")
            out.note("A1", f"{tag}.sample_ok", checked.group(1), file, f"[{mode}] status", e["status"])
            out.note("A1", f"{tag}.sample_n", checked.group(2), file, f"[{mode}] status", e["status"])
            out.context(f"{tag}.restores", file, f"[{mode}] coordinator_summary.restores", cs["restores"])
            out.context(f"{tag}.freezes", file, f"[{mode}] coordinator_summary.freezes", cs["freezes"])
        elif e["swap_peak_mb"] > 0:
            # RAM in the last row plus the swap peak, for each VM that is live in the last row.
            total = (e["ram_cur_mb"] + e["swap_peak_mb"]) / live
            out.note("A1", f"{tag}.total_per_live", f"{total:.1f}", file, f"[{mode}] (ram_cur_mb + swap_peak_mb) / live_vms",
                     f"({e['ram_cur_mb']} + {e['swap_peak_mb']}) / {live} = {total:.4f}")
        tex.append(f"{wl}, {label} & {fmt_int(e['n_ok'])} & {fmt_int(live)} & {swap_gib:.1f} & {fmt_int(kernel)} & "
                   f"{per_live:.2f} & {fmt_int(e['oom_kills'])} \\\\")
    # The memory limit, as the file has it: the peak of a run that reached it.
    e = _summary(results, "density_c_1024.summary.json")["S2_swap_32g_golden"]
    out.note("A1", "A1.cap_mib", fmt_int(e["ram_peak_mb"]), "density_c_1024.summary.json", "[S2_swap_32g_golden] ram_peak_mb",
             e["ram_peak_mb"])
    # Kernel memory for each live VM in every row of the two swap runs of C, from MIN_LIVE live VMs on.
    rows = _csv(results, "density_c_1024.csv")
    for mode in SWAP_MODES:
        ratios = [float(r["kernel_mb"]) / int(r["live_vms"]) for r in rows if r["mode"] == mode and int(r["live_vms"]) >= MIN_LIVE]
        if not ratios:
            raise EarlierError(f"results/density_c_1024.csv has no row of {mode} with {MIN_LIVE} live VMs or more")
        out.context(f"A1.C.{mode}.kernel_per_live_range", "density_c_1024.csv",
                    f"rows of {mode} with live_vms >= {MIN_LIVE}: kernel_mb / live_vms",
                    f"n={len(ratios)} min={min(ratios):.3f} max={max(ratios):.3f}")
    ratios = [float(r["kernel_mb"]) / int(r["live_vms"]) for r in rows if r["mode"] in SWAP_MODES and int(r["live_vms"]) >= MIN_LIVE]
    for name, x in (("min", min(ratios)), ("max", max(ratios))):
        out.note("A1", f"A1.C.kernel_per_live_{name}", f"{x:.2f}", "density_c_1024.csv",
                 f"swap rows with live_vms >= {MIN_LIVE}: {name} kernel_mb / live_vms", f"{x:.4f} over {len(ratios)} rows")
    for stem in ("density_c_1024", "density_py"):  # no swap and no kill in any row of the freeze mode
        v2 = [r for r in _csv(results, f"{stem}.csv") if r["mode"] == "V2_uffd_noswap"]
        if not v2:
            raise EarlierError(f"results/{stem}.csv has no row of V2_uffd_noswap")
        out.context(f"A1.{stem}.V2.max_swap_oom", f"{stem}.csv",
                    "rows of V2_uffd_noswap: max swap_peak_mb, max oom_kills, max kernel_mb, max live_vms",
                    f"rows={len(v2)} swap={max(float(r['swap_peak_mb']) for r in v2)} oom={max(int(r['oom_kills']) for r in v2)} "
                    f"kernel={max(float(r['kernel_mb']) for r in v2)} live={max(int(r['live_vms']) for r in v2)}")
    out.rows["A1"] = tex


def reload_sweep(results: Path, out: Earlier) -> None:
    """A2: one row of the file for each tier size and prompt length."""
    file, tex = "vllm_stage0b_14b.csv", []
    for line, r in enumerate(_csv(results, file), start=2):
        tier, ctx = r["cpu_buf"].split("G")[0], int(r["ctx_tokens"])
        cold, again = float(r["cold_ms"]), float(r["reload_ms"])
        ratio = cold / again
        tag, where = f"A2.{tier}G.{ctx}", f"line {line} ({r['cpu_buf']}, ctx_tokens {ctx})"
        if f"{ratio:.2f}" != f"{float(r['speedup_vs_cold']):.2f}":
            raise EarlierError(f"results/{file}, {where}: cold_ms over reload_ms is {ratio:.2f}, and the file's own "
                               f"speedup_vs_cold is {r['speedup_vs_cold']}")
        out.note("A2", f"{tag}.buf", tier, file, f"{where} cpu_buf", r["cpu_buf"])
        out.note("A2", f"{tag}.ctx", fmt_int(ctx), file, f"{where} ctx_tokens", ctx)
        out.note("A2", f"{tag}.cold_s", f"{cold / 1000.0:.2f}", file, f"{where} cold_ms / 1000", r["cold_ms"])
        out.note("A2", f"{tag}.reload_s", f"{again / 1000.0:.2f}", file, f"{where} reload_ms / 1000", r["reload_ms"])
        out.note("A2", f"{tag}.ratio", f"{ratio:.2f}", file, f"{where} cold_ms / reload_ms",
                 f"{ratio:.4f}; the file's speedup_vs_cold is {r['speedup_vs_cold']}")
        out.note("A2", f"{tag}.read_mib", fmt_int(r["nvme_read_mb"]), file, f"{where} nvme_read_mb", r["nvme_read_mb"])
        out.context(f"{tag}.model", file, f"{where} model", r["model"])
        tex.append(f"{tier} & {fmt_int(ctx)} & {cold / 1000.0:.2f} & {again / 1000.0:.2f} & {ratio:.2f} & {fmt_int(r['nvme_read_mb'])} \\\\")
    out.rows["A2"] = tex


def ramp(results: Path, out: Earlier) -> None:
    """A3: one row of the file for each mode and count of agents."""
    file, tex = "real_agent_stress.csv", []
    rows = _csv(results, file)
    by: dict[tuple[str, int], tuple[int, dict[str, str]]] = {}
    for line, r in enumerate(rows, start=2):
        key = (r["mode"], int(r["n_agents"]))
        if key in by:
            raise EarlierError(f"results/{file}: lines {by[key][0]} and {line} are both {key[0]} with {key[1]} agents")
        by[key] = (line, r)
    caps, turns = {r["sandbox_ram_cap_mb"] for r in rows}, {r["turns_per_agent"] for r in rows}
    if len(caps) != 1 or len(turns) != 1:
        raise EarlierError(f"results/{file}: the rows do not all have one sandbox_ram_cap_mb and one turns_per_agent")
    out.note("A3", "A3.cap_mib", fmt_int(caps.pop()), file, "sandbox_ram_cap_mb, every row", "one value")
    out.note("A3", "A3.turns", turns.pop(), file, "turns_per_agent, every row", "one value")
    for n in sorted({n for _, n in by}):
        cells = [fmt_int(n)]
        for mode in RAMP_MODES:
            if (mode, n) not in by:
                cells += ["---"] * (2 if mode == "unscheduled" else 4)
                continue
            line, r = by[(mode, n)]
            tag, where = f"A3.{mode}.{n}", f"line {line} ({mode}, n_agents {n})"
            out.note("A3", f"{tag}.n", fmt_int(n), file, f"{where} n_agents", n)
            out.note("A3", f"{tag}.oom", r["oom_kills"], file, f"{where} oom_kills", r["oom_kills"])
            out.note("A3", f"{tag}.verified", r["verified_agents"], file, f"{where} verified_agents", r["verified_agents"])
            cells += [r["verified_agents"], r["oom_kills"]]
            if mode == "coloc_v22":
                out.note("A3", f"{tag}.peak_live", r["peak_live_sandboxes"], file, f"{where} peak_live_sandboxes", r["peak_live_sandboxes"])
                out.note("A3", f"{tag}.peak_mib", fmt_int(r["sb_ram_peak_mb"]), file, f"{where} sb_ram_peak_mb", r["sb_ram_peak_mb"])
                cells += [r["peak_live_sandboxes"], fmt_int(r["sb_ram_peak_mb"])]
            else:
                out.context(f"{tag}.peak_mib", file, f"{where} sb_ram_peak_mb", r["sb_ram_peak_mb"])
            out.context(f"{tag}.errors", file, f"{where} errors, freezes, restores", f"{r['errors']}, {r['freezes']}, {r['restores']}")
        tex.append(" & ".join(cells) + " \\\\")
    out.rows["A3"] = tex


def recompute(results_dir: Path | str) -> Earlier:
    # The four modules import from this one, so this one imports them here and not at its head.
    from analysis import earlier_q1, earlier_q2, earlier_q3, earlier_q4

    out, results = Earlier(), Path(results_dir)
    try:
        density(results, out)
        earlier_q1.q1(results, out)
        reload_sweep(results, out)
        earlier_q2.recompute(results, out)
        ramp(results, out)
        earlier_q3.add(results, out)
        earlier_q4.fleet(results, out)
        earlier_q4.evictions(results, out)
    except (KeyError, TypeError, ZeroDivisionError) as e:  # a field or a column that a table needs is not in the file
        raise EarlierError(f"an old result file lacks a value that a table needs: {type(e).__name__}: {e}") from e
    return out


def render_tex(out: Earlier) -> str:
    from analysis import earlier_q1, earlier_q2

    lines = ["% Rows of the tables of the earlier single runs. Made by `python -m analysis.earlier` from results/.",
             "% Do not edit: the values are the old files' own. A block with no row is a paragraph of the text,",
             "% or a table whose rows stand in a later block (the rows of A1 are among those of A11)."]
    # The first subsection's blocks: a table or a paragraph. Its first table holds the rows of A1 with its own.
    for block in earlier_q1.BLOCKS:
        lines += [f"%% ---- {block} rows ----", *(out.rows[block] if block in earlier_q1.TABLES else []),
                  *earlier_q1.src_lines(out, block), ""]
    for block in ("A2", *earlier_q2.BLOCKS, "A3", "A32", "A34", "A41", "A43"):
        lines += [f"%% ---- {block} rows ----", *out.rows[block]]
        lines += [f"% src: results/{file} :: " + "; ".join(values) for file, values in out.sources.get(block, {}).items()]
        lines.append("")
    return "\n".join(lines)


def pictures(results_dir: Path | str) -> dict[str, str]:
    """The text of each tracked picture of the appendix, by its file name in paper/figures/."""
    from analysis import earlier_q1, earlier_q2, earlier_q3, earlier_q4

    results = Path(results_dir)
    return {"earlier-kernel.tikz": earlier_q1.kernel_graph(results), earlier_q2.TIKZ_NAME: earlier_q2.reload_tikz(results),
            earlier_q3.PICTURE: earlier_q3.ramp_picture(results), "earlier-fleet.tikz": earlier_q4.graph(results)}


def write(out: Earlier, out_dir: Path | str, drawn: dict[str, str] | None = None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in (drawn or {}).items():
        (out_dir / name).write_text(text, encoding="utf-8")
    (out_dir / "earlier_rows.tex").write_text(render_tex(out), encoding="utf-8")
    with (out_dir / "numbers_earlier.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(NUMBERS_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(out.numbers)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results", help="the results folder with the old files at its top")
    ap.add_argument("--out", required=True, help="the folder for numbers_earlier.csv, earlier_rows.tex and the four pictures")
    args = ap.parse_args(argv)
    try:
        out, drawn = recompute(args.results), pictures(args.results)
    except (EarlierError, json.JSONDecodeError) as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    write(out, args.out, drawn)
    printed = sum(1 for n in out.numbers if n["printed"] != NOT_PRINTED)
    print(f"numbers_earlier.csv: {printed} printed numbers and {len(out.numbers) - printed} for context, from results/")
    return 0


if __name__ == "__main__":
    # The four modules import analysis.earlier. Run that module's main(), so that an error they raise is the class
    # that main() catches, and not a second copy of it under the name __main__.
    from analysis.earlier import main as _main

    raise SystemExit(_main())
