"""One entry point: build every number and figure from a results folder into an output folder.

    python3 -m analysis --results results --out analysis/out [--config analysis/contrasts.json]

Writes, all from the rows and with no date or host value in them:

- ``numbers.tex``: the OLD macros from the files of df43d56 and the NEW
  macros from ``results/runs/`` (contract 5);
- ``stop_rule.csv``: one row per contrast and metric, with the decision of
  the plan's stop rule;
- ``figures/*.pdf``: the paper's five figures from the old results, and the
  NEW contrasts with their intervals when there are any;
- ``numbers_new.csv``, when there is a NEW macro: each NEW macro with its
  value before rounding, its source rows and its replicate count;
- ``build_report.txt``: what was read, what was dropped, every experiment
  that stopped, every planned cell with no row, and every note.

A missing old file, or a config that breaks its rules, stops the build
before anything is written. From the command line, a row that breaks contract
2, two rows with the same key, a failed run and every other stop inside one
experiment stop that experiment only: the files are written without its
numbers, each stop is printed as a ``STOPPED`` line, and the exit code is 2.
``build()`` called without ``keep_going`` stops at the first of them.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

from . import figures, loaders, macros, new_numbers, old_numbers, pdfcheck, stats

STOP_RULE_COLUMNS = new_numbers.STOP_RULE_COLUMNS
NUMBERS_FILE = "numbers_new.csv"  # written when the build has a NEW macro


DEFAULT_PUBLISHED = Path(__file__).resolve().parent / "published_names.txt"


def build(results: Path, out: Path, *, config: Path | None = None, old: bool = True, figs: bool = True,
          svg: bool = False, seed: int = 1, resamples: int = stats.DEFAULT_RESAMPLES,
          strict_columns: bool = False, experiment_ids: Path | None = None,
          published: Path | None = DEFAULT_PUBLISHED, keep_going: bool = False,
          fleet_demand: Path | None = None, stop_on_missing_cells: bool = False) -> dict[str, object]:
    """Build everything. Returns a summary for the caller and the report.

    ``keep_going`` (the command line sets it): an experiment that stops does
    not stop the others. None of its numbers is built, and the report and
    the summary's ``stopped`` say which experiment stopped and why. Without
    it the first stop is raised and nothing is written.

    ``experiment_ids``: the plan's id table (``plan/experiment-ids.csv``). With
    it, a row whose id the table does not hold is refused, and the plan's name
    is printed beside each id. ``published``: the tracked list of published
    macro names. A listed name that the build does not define stops the build.
    """
    cfg = new_numbers.load_config(config)
    plan_names = loaders.read_experiment_ids(experiment_ids) if experiment_ids else None
    old_res = loaders.load_old(results) if old else None
    new_rows = loaders.load_new(results, strict_columns=strict_columns, experiment_ids=plan_names,
                                keep_twins=True, keep_going=keep_going)
    olds = old_numbers.build_old(old_res) if old_res else []
    # fleet_demand: the JSON output of the workload line's demand command on the fleet files.
    # An entry that prints a property of its fleet files reads it from there.
    demand = loaders.read_fleet_demand(fleet_demand) if fleet_demand else None
    # stop_on_missing_cells (the command line sets it): an experiment that has rows and lacks a
    # planned cell stops, unless the config lists that cell as not run.
    new = new_numbers.build_new(new_rows, cfg, results, seed=seed, resamples=resamples, keep_going=keep_going,
                                fleet_demand=demand, stop_on_missing_cells=stop_on_missing_cells)
    all_macros = [x.macro() for x in olds] + new.macros
    text = macros.render(all_macros)  # checks the whole set before anything is written
    macros.check_published(macros.read_published(published), all_macros)
    plan_names = plan_names or {}
    for row in new.stop_rule:
        row["plan_name"] = plan_names.get(row["experiment"], "")

    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.tex").write_bytes(text.encode("utf-8"))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=STOP_RULE_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(new.stop_rule)
    (out / "stop_rule.csv").write_bytes(buf.getvalue().encode("utf-8"))
    if new.numbers:
        # Every NEW macro with its value before rounding, its source rows and its replicate count.
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=new_numbers.NUMBERS_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(new.numbers)
        (out / NUMBERS_FILE).write_bytes(buf.getvalue().encode("utf-8"))

    written: list[Path] = []
    not_drawn: dict[str, str] = {}  # figure file -> why it was not drawn
    if figs:
        fig_dir = out / "figures"
        if old_res:
            written += figures.build_old_figures(old_res, fig_dir, svg=svg)
        for single, suffix in ((False, "double"), (True, "single")):
            drawn = [(f"fig_contrasts_{suffix}.pdf",
                      lambda: figures.fig_contrasts(new.contrasts, single=single, plan_names=plan_names))]
            drawn += [(f"fig_cells_{exp}_{suffix}.pdf",
                       lambda exp=exp: figures.fig_cells(exp, new.cells, single=single))
                      for exp in sorted({s.experiment for s in new.cells})]  # the entries that have a number
            for name, draw in drawn:
                try:
                    canvas = draw()
                except ValueError as e:
                    # With keep_going a figure that cannot be drawn does not take the numbers with it.
                    if not keep_going:
                        raise
                    not_drawn[name] = str(e)
                    continue
                if canvas is not None:
                    canvas.save(fig_dir / name, svg=svg)
                    written.append(fig_dir / name)
        bad = [p.name for p in written if not pdfcheck.all_embedded(p)]
        if bad:
            raise RuntimeError(f"figures with a font that is not embedded: {', '.join(bad)}")

    report = [
        "Build report (analysis). No date or host value is written here.",
        f"OLD macros: {len(olds)}",
        f"NEW macros: {len(new.macros)}",
        "NEW experiments: " + (", ".join(e + (f" ({plan_names[e]})" if e in plan_names else "")
                                         for e in new_rows.experiments()) or "none"),
        f"NEW cells: {len(new_rows.cells)}",
        f"Rows dropped: {', '.join(f'{k} {v}' for k, v in sorted(new_rows.dropped.items())) or 'none'}",
        f"Contrasts in the stop-rule table: {len(new.stop_rule)}",
        f"Cells flagged for a far run (see the FAR RUN notes): {sum(1 for s in new.cells if s.far)}",
        f"Figures: {', '.join(p.name for p in written) or 'none'}",
    ]
    # These two parts are printed only when they hold something, so a build of the old results
    # alone writes the report it always wrote.
    if new.stopped:
        report += ["STOPPED experiments (no number of them is built, and the others are):"]
        report += [f"- {exp}: {why}" for exp, why in sorted(new.stopped.items())]
    if not_drawn:
        report += ["Figures NOT drawn:"] + [f"- {name}: {why}" for name, why in sorted(not_drawn.items())]
    if new.missing_cells:
        report += ["Planned cells with no row:"] + [f"- {text}" for text in new.missing_cells]
    report += ["Notes:"] + [f"- {n}" for n in new.notes] + ([] if new.notes else ["- none"])
    (out / "build_report.txt").write_bytes(("\n".join(report) + "\n").encode("utf-8"))
    return {"old": len(olds), "new": len(new.macros), "stop_rule": len(new.stop_rule), "figures": written,
            "notes": new.notes, "stopped": new.stopped, "missing_cells": new.missing_cells,
            "not_drawn": not_drawn}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m analysis", description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=Path("results"), help="results folder (default: results)")
    ap.add_argument("--out", type=Path, default=Path("analysis/out"), help="output folder (default: analysis/out)")
    ap.add_argument("--config", type=Path, default=None, help="contrasts config (JSON); none means no contrasts")
    ap.add_argument("--no-old", action="store_true", help="skip the result files of df43d56")
    ap.add_argument("--no-figures", action="store_true", help="numbers only")
    ap.add_argument("--svg", action="store_true", help="also write each figure as SVG, for a look in a browser")
    ap.add_argument("--seed", type=int, default=1, help="seed of the bootstrap (default: 1)")
    ap.add_argument("--resamples", type=int, default=stats.DEFAULT_RESAMPLES)
    ap.add_argument("--strict-columns", action="store_true", help="refuse metric columns a harness did not write")
    ap.add_argument("--experiment-ids", type=Path, default=None,
                    help="the plan's id table (plan/experiment-ids.csv): print the plan's names, refuse other ids")
    ap.add_argument("--published", type=Path, default=DEFAULT_PUBLISHED,
                    help="the tracked list of published macro names (default: analysis/published_names.txt)")
    ap.add_argument("--fleet-demand", type=Path, default=None,
                    help="the JSON output of 'python3 -m benchmarks.trace_replay.demand --json' on the fleet files: "
                         "an entry that prints a property of its fleet files reads it from there")
    a = ap.parse_args(argv)
    summary = build(a.results, a.out, config=a.config, old=not a.no_old, figs=not a.no_figures, svg=a.svg,
                    seed=a.seed, resamples=a.resamples, strict_columns=a.strict_columns,
                    experiment_ids=a.experiment_ids, published=a.published, keep_going=True,
                    fleet_demand=a.fleet_demand, stop_on_missing_cells=True)
    print(f"numbers.tex: {summary['old']} OLD and {summary['new']} NEW macros; "
          f"stop_rule.csv: {summary['stop_rule']} rows; figures: {len(summary['figures'])}")  # type: ignore[arg-type]
    for text in summary["missing_cells"]:  # type: ignore[union-attr]
        print(f"PLANNED CELL WITH NO ROW {text}", file=sys.stderr)
    for exp, why in sorted(summary["stopped"].items()):  # type: ignore[union-attr]
        print(f"STOPPED {exp}: {why}", file=sys.stderr)
    for name, why in sorted(summary["not_drawn"].items()):  # type: ignore[union-attr]
        print(f"FIGURE NOT DRAWN {name}: {why}", file=sys.stderr)
    # 2: the files are written, and at least one experiment or figure is not among them.
    return 2 if summary["stopped"] or summary["not_drawn"] else 0


if __name__ == "__main__":
    sys.exit(main())
