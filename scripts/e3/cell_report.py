#!/usr/bin/env python3
"""What each cell's load did to the freezes, read on the freeze's own side.

    python3 scripts/e3/cell_report.py --out-dir <the folder of the cell runs> [--json <file>]

Each run folder of scripts/e3/run_cell.py holds cell.json and, below it, the
density run's file of freeze entries (one line for each freeze, written from
`FCCoordinator.freeze_entries()`). Only a folder whose name is exactly
<cell>-run<N>, with the cell and the run of its cell.json, is a run (C0-run01
is not run 1); any other folder with a cell.json is listed as ignored. For each run this script gives the median,
the 95th percentile and the maximum of:

  exit_window_ms    from the end of the VM's processes to the durable commit
  loss_window_ms    the same from the kill of the VM
  scan_ms           the helper's scan of the diff, with its waits at the gate
  prepare_sync_ms   the helper's syncs before the commit
  commit_ms         the commit itself
  io_gate_yields    the helper's waits at the gate, 2.5 ms each

and the count and the share of the freezes that did not commit (rollbacks).
The values are those of the freezes that committed, and the two windows are
taken from entries with exact stamps only. A median is the nearest rank: of
1, 2, 3 and 100 it is 3.

The effect of a load is not read from the load's own latency. It is read
here: the median of a run against the medians of the C0 runs. The margin is
the spread of the C0 medians, their highest less their lowest. A run is
"above" when its median is over the highest C0 median by more than the
margin, "below" when it is under the lowest by more than the margin, and
"within" else. The margin is the spread of three runs on an idle drive and
has no error rate: with six keys for each run, some "above" by chance is to
be expected.

No answer is given:
  - with fewer than two C0 runs (no spread);
  - for a run whose cell does not count (its load was not there);
  - for a run in which fewer than 95% of the freezes committed. The medians
    are then those of the freezes that survived, and the share that did not
    commit is the run's answer. That is the question of the cells with a
    gate that never opens;
  - for any run when a freeze of a run with no load did not commit: in any
    C0 run and in the one-piece run C0-dense, also in one that does not
    count. A rollback on an idle drive is not a result of a load. The
    report prints STOP and ends with code 4.

A C0 run is in the spread only when it counts, its command ended with code 0,
it was not cut at a time limit, and its budget is that of C0 in the plan
(--plan, by default scripts/e3/cells.json). When a run's command was ended by the
runner (cell.json has the stamp of that stop), the freezes that had not
ended before the stop are left out: an entry with a stamp after the stop,
and the last entry if it did not commit, because the stop and not the gate
may have ended its merge.

A run with the helper as coded (`merge_gate_budget_ms` 0 in its cell.json) is
kept apart from the runs with a budget: it is in the list `runs_as_coded`,
the others are in `runs`. Each run is compared with C0 by itself, so no
number here is made from runs of both kinds.

Exit code: 0; 4 on STOP; 2 when a freeze file cannot be read (the message
names the file and the line).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from benchmarks.e3_kv_reader import checked  # noqa: E402
from benchmarks.mem_harness import percentile  # noqa: E402
from copack_agents import leak_check  # noqa: E402

SCHEMA = "copack-e3-report/1"
# The file and the schema of the freeze entries (benchmarks/mode_copack_loss.py).
FREEZES_FILE = "density-freezes.jsonl"
FREEZES_SCHEMA = "copack-density-freezes/1"
KEYS = ("exit_window_ms", "loss_window_ms", "scan_ms", "prepare_sync_ms", "commit_ms", "io_gate_yields")
STAMPS = ("kill_mono_ms", "exit_mono_ms", "helper_start_mono_ms", "durable_mono_ms")
MIN_COMMITTED_SHARE = 0.95  # of a run's freezes, for a window answer
PLAN_FILE = REPO / "scripts" / "e3" / "cells.json"


class EntryError(ValueError):
    """A line of a freeze file that cannot be used. The text names the file and the line."""


def _number(entry: dict[str, Any], key: str, where: str) -> float | None:
    value = entry.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EntryError(f"{where}: {key} is {value!r}, not a number")
    return float(value)


def read_entries(run_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """The freeze entries of a run, and the count of lines of another schema."""
    entries: list[dict[str, Any]] = []
    other = 0
    for path in sorted(run_dir.rglob(FREEZES_FILE)):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            where = f"{path.relative_to(run_dir.parent)}:{number}"
            try:
                entry = json.loads(line)
            except ValueError:
                raise EntryError(f"{where}: not a JSON line") from None
            if not isinstance(entry, dict) or entry.get("schema") != FREEZES_SCHEMA:
                other += 1
                continue
            for key in (*KEYS, *STAMPS, "extents", "seq"):
                _number(entry, key, where)
            entries.append(entry)
    return entries, other


def before_stop(entries: list[dict[str, Any]], stop_ms: float) -> tuple[list[dict[str, Any]], int]:
    """The entries of the freezes that had ended before the runner's stop of the command."""
    if not stop_ms or not entries:
        return entries, 0
    last = max(entries, key=lambda e: e.get("seq") or 0)
    kept = [e for e in entries
            if not any((e.get(key) or 0) > stop_ms for key in STAMPS)
            and not (e is last and not e.get("committed"))]
    return kept, len(entries) - len(kept)


def _values(entries: list[dict[str, Any]], key: str) -> list[float]:
    """The values of one key, from the committed entries whose stamps make it exact."""
    out = []
    for e in entries:
        if e.get(key) is None or not e.get("committed"):
            continue
        if key in ("exit_window_ms", "loss_window_ms") and not e.get("durable_exact"):
            continue
        if key == "exit_window_ms" and not e.get("exit_exact"):
            continue
        out.append(float(e[key]))
    return out


def run_stats(entries: list[dict[str, Any]]) -> dict[str, Any]:
    not_committed = sum(1 for e in entries if not e.get("committed"))
    stats: dict[str, Any] = {
        "freezes": len(entries),
        "not_committed": not_committed,
        "not_committed_share": round(not_committed / len(entries), 4) if entries else None,
        "helper_ran_twice": sum(1 for e in entries if int(e.get("helper_runs") or 0) > 1),
    }
    extents = [float(e["extents"]) for e in entries if e.get("extents") is not None and e.get("committed")]
    stats["extents_p50"] = percentile(extents, 50) if extents else None
    for key in KEYS:
        vals = _values(entries, key)
        stats[key] = ({"n": len(vals), "p50": round(percentile(vals, 50), 3),
                       "p95": round(percentile(vals, 95), 3), "max": round(max(vals), 3)}
                      if vals else {"n": 0, "p50": None, "p95": None, "max": None})
    return stats


def c0_spread(c0_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """For each key: the medians of the C0 runs, their lowest, highest and spread."""
    spread: dict[str, Any] = {}
    for key in KEYS:
        medians = [r["stats"][key]["p50"] for r in c0_runs if r["stats"][key]["p50"] is not None]
        if len(medians) >= 2:
            spread[key] = {"medians": medians, "lo": min(medians), "hi": max(medians),
                           "margin": round(max(medians) - min(medians), 3)}
        else:
            spread[key] = {"medians": medians, "lo": None, "hi": None, "margin": None}
    return spread


def against_c0(stats: dict[str, Any], spread: dict[str, Any]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for key in KEYS:
        median, base = stats[key]["p50"], spread[key]
        if median is None or base["margin"] is None:
            out[key] = None
        elif median > base["hi"] + base["margin"]:
            out[key] = "above"
        elif median < base["lo"] - base["margin"]:
            out[key] = "below"
        else:
            out[key] = "within"
    return out


def build(out_dir: Path, plan: dict[str, Any] | None = None) -> dict[str, Any]:
    """The report of the runs below `out_dir`. `plan` is the cell plan (cells.json):
    it names the cells with no load and the budget of the C0 runs."""
    if plan is None:
        plan = json.loads(PLAN_FILE.read_text(encoding="utf-8"))
    plan_cells = plan.get("cells", {})
    c0_budget = float(plan_cells.get("C0", {}).get("merge_gate_budget_ms", 0))
    runs: list[dict[str, Any]] = []
    ignored: list[str] = []
    for cell_file in sorted(out_dir.glob("*/cell.json")):
        cell = json.loads(cell_file.read_text(encoding="utf-8"))
        # The folder's name is exactly <cell>-run<N>: C0-run01 is not run 1 of C0.
        if cell_file.parent.name != f"{cell.get('cell')}-run{cell.get('run')}":
            ignored.append(cell_file.parent.name)  # a kept copy, or another folder with a cell.json
            continue
        entries, other = read_entries(cell_file.parent)
        entries, left_out = before_stop(entries, float(cell.get("command_stop_mono_ms") or 0))
        runs.append({
            "cell": cell["cell"], "run": cell["run"], "folder": cell_file.parent.name,
            "merge_gate_budget_ms": float(cell.get("merge_gate_budget_ms", 0)),
            "counts": bool(cell.get("counts")), "counts_why": cell.get("counts_why", ""),
            "command_rc": cell.get("command_rc"), "timed_out": bool(cell.get("timed_out")),
            "other_schema_lines": other, "left_out_at_stop": left_out,
            # A cell with no load: by the plan, or by the run's own file for a cell that the plan does not have.
            "idle": (plan_cells[cell["cell"]].get("load") == "none" if cell["cell"] in plan_cells
                     else (cell.get("load") or {}).get("kind") == "none"),
            "stats": run_stats(entries),
        })
    c0_all = [r for r in runs if r["cell"] == "C0"]
    # The spread is of whole idle runs of the plan's own system: a C0 run with
    # another budget than the plan's (a run of another plan file) is not in it.
    c0 = [r for r in c0_all if r["counts"] and r["command_rc"] == 0 and not r["timed_out"]
          and r["merge_gate_budget_ms"] == c0_budget]
    spread = c0_spread(c0)
    # A freeze that did not commit on an idle drive, in any run with no load (C0 and
    # its one-piece run), also in a run that does not count.
    stop_cells = sorted({r["cell"] for r in runs if r["idle"] and r["stats"]["not_committed"]})
    idle_rollbacks = sum(r["stats"]["not_committed"] for r in runs if r["idle"])
    for r in runs:
        share = r["stats"]["not_committed_share"]
        r["answer"] = "windows"
        if idle_rollbacks:
            r["answer"] = f"none: a freeze of {' and '.join(stop_cells)} did not commit"
        elif not r["counts"]:
            r["answer"] = "none: the cell does not count"
        elif r["cell"] == "C0":
            r["answer"] = ("none: a C0 run is the base" if r in c0
                           else "none: a C0 run that is not in the spread")
        elif share is not None and (r["stats"]["freezes"] - r["stats"]["not_committed"]
                                    < MIN_COMMITTED_SHARE * r["stats"]["freezes"]):
            r["answer"] = "the share of freezes that did not commit"
        r["against_c0"] = against_c0(r["stats"], spread) if r["answer"] == "windows" else None
    return {
        "schema": SCHEMA,
        "stop": bool(idle_rollbacks),
        "stop_cells": stop_cells,
        "idle_rollbacks": idle_rollbacks,
        "c0_runs": len(c0),
        "c0_budget_ms": c0_budget,
        "c0_rollbacks": sum(r["stats"]["not_committed"] for r in c0_all),
        "c0": spread,
        "ignored_folders": ignored,
        # A run with the helper as coded (a budget of 0) is another system than a
        # run with a budget: the two are in two lists and never in one number.
        "runs": [r for r in runs if r["merge_gate_budget_ms"] != 0],
        "runs_as_coded": [r for r in runs if r["merge_gate_budget_ms"] == 0],
    }


def run_line(r: dict[str, Any]) -> str:
    s = r["stats"]
    share = f"{100 * s['not_committed_share']:.1f}%" if s["not_committed_share"] is not None else "no freeze"
    head = (f"{r['cell']} run {r['run']} (budget {r['merge_gate_budget_ms']:g} ms, command code {r['command_rc']}"
            f"{', cut at the time limit' if r['timed_out'] else ''}): "
            f"{s['freezes']} freezes, {s['not_committed']} not committed ({share})")
    if r["other_schema_lines"]:
        head += f", {r['other_schema_lines']} line(s) of another schema not read"
    if r["left_out_at_stop"]:
        head += f", {r['left_out_at_stop']} freeze(s) left out that had not ended before the stop"
    if not r["counts"]:
        return f"{head}; does not count: {r['counts_why']}"
    if r["answer"] == "none: a C0 run that is not in the spread":
        head += "; not in the C0 spread (its command failed or was cut, or its budget is not the plan's)"
    if r["answer"] == "the share of freezes that did not commit":
        return (f"{head}; no window answer: fewer than {100 * MIN_COMMITTED_SHARE:g}% of the freezes committed, "
                f"and the share that did not is the answer")
    parts = [f"{key} p50 {s[key]['p50']}" + (f" ({r['against_c0'][key]})" if r["against_c0"] else "")
             for key in KEYS]
    return f"{head}; " + ", ".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="What each cell's load did to the freezes, against the C0 runs.")
    ap.add_argument("--out-dir", required=True, help="the --out-dir of scripts/e3/run_cell.py")
    ap.add_argument("--json", default="", help="write the report to this file too")
    ap.add_argument("--plan", default=str(PLAN_FILE), help="the cell plan that the runs were made with")
    args = ap.parse_args(argv)
    try:
        report = build(Path(args.out_dir), json.loads(Path(args.plan).read_text(encoding="utf-8")))
    except EntryError as exc:
        print(f"ERROR: {exc}", flush=True)
        return 2
    if args.json:
        # The report's file passes the repository's leak rule before it is written, as the files of a run do.
        report = checked(report, leak_check.load_leak_patterns(), "the report")
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, sort_keys=True, indent=1)
            f.write("\n")
    for key in KEYS:
        base = report["c0"][key]
        print(f"C0 {key}: medians {base['medians']}, margin {base['margin']}")
    print("The margin is the spread of the idle runs and has no error rate: "
          "some 'above' by chance is to be expected.")
    for folder in report["ignored_folders"]:
        print(f"IGNORED: {folder} is not a run folder (<cell>-run<N> with the cell.json of that run)")
    if report["stop"]:
        print(f"STOP: {report['idle_rollbacks']} freeze(s) of {' and '.join(report['stop_cells'])} did not commit. "
              f"No run gets an answer.")
    for name in ("runs", "runs_as_coded"):
        if name == "runs_as_coded" and report[name]:
            print("Runs with the helper as coded (no budget of gate waits for a merge):")
        for r in report[name]:
            print(run_line(r))
    return 4 if report["stop"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
