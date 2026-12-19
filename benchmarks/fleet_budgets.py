"""The memory budgets of a cell, from the row of its all-in-DRAM reference.

A cell of the map runs one fleet file under a budget: a share of the peak that
the same fleet reached with every VM live in DRAM (sandbox_mode `dram`). The
run script takes the budgets from that launch's own reference row:

  python3 -m benchmarks.fleet_budgets --results rows.csv --workload-sha <sha>

prints one JSON line with `budgets_mb`, the values for --sandbox-ram-mb, and
ends with code 0. A row that is no valid reference gives one line on stderr
and code 2, so a run script cannot take a budget from it.

A valid reference: sandbox_mode `dram`, end_cause `target_reached`, no error,
no OOM kill, no wake that its cap held (admit_waits 0), at least one answered
turn, and a peak above 0 and
below its cap when the row names the cap. A reference that its own cap held
back did not reach the fleet's peak.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

# Shares of the reference's peak.
BUDGET_PERCENTS = (50, 20)


def _number(row: dict[str, Any], name: str) -> float:
    try:
        return float(row[name])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"the reference row has no number in {name}") from None


def budgets_from_reference(
    row: dict[str, Any], percents: Sequence[int] = BUDGET_PERCENTS
) -> dict[str, Any]:
    """Check that `row` is a valid reference. Returns its peak and the budgets in MiB."""
    if row.get("sandbox_mode") != "dram":
        raise ValueError(f"not a reference row: sandbox_mode is {row.get('sandbox_mode')!r}, not 'dram'")
    if row.get("end_cause") != "target_reached":
        raise ValueError(f"the reference did not hold its fleet: end_cause is {row.get('end_cause')!r}")
    for name in ("errors", "oom_kills", "admit_waits"):
        if _number(row, name) != 0:
            raise ValueError(f"the reference is not clean: {name} is {row[name]}")
    if not _number(row, "completed_turns") > 0:
        raise ValueError("the reference answered no turn: completed_turns is not above 0")
    peak_mb = _number(row, "sb_ram_peak_mb")
    if not (math.isfinite(peak_mb) and peak_mb > 0):
        raise ValueError("the reference measured no memory: sb_ram_peak_mb is not above 0")
    extra = dict(kv.split("=", 1) for kv in str(row.get("cell_extra", "")).split(";") if "=" in kv)
    if "sandbox_ram_mb" in extra and peak_mb >= float(extra["sandbox_ram_mb"]):
        raise ValueError(
            f"the reference reached its cap: peak {peak_mb} MiB, cap {extra['sandbox_ram_mb']} MiB"
        )
    budgets = {str(p): int(peak_mb * p / 100.0) for p in percents}
    if min(budgets.values()) < 1:
        raise ValueError(f"a budget of the peak {peak_mb} MiB is below 1 MiB")
    return {
        "reference_peak_mb": peak_mb,
        "budgets_mb": budgets,
        "workload_sha": row.get("workload_sha", ""),
        "fleet_n": row.get("fleet_n", row.get("n_agents", "")),
    }


def reference_row(path: str | Path, workload_sha: str, run_id: str = "") -> dict[str, Any]:
    """The one `dram` row of the results file for this fleet file (and run id, if given)."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = [
            r for r in csv.DictReader(f)
            if r.get("sandbox_mode") == "dram" and r.get("workload_sha") == workload_sha
            and (not run_id or r.get("run_id") == run_id)
        ]
    if len(rows) != 1:
        raise ValueError(
            f"{len(rows)} reference rows (sandbox_mode dram) for workload_sha {workload_sha}"
            + (f" and run_id {run_id}" if run_id else "") + "; a cell needs exactly one"
        )
    return rows[0]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Budgets of a cell from its reference row")
    ap.add_argument("--results", required=True, help="The results CSV that holds the reference row")
    ap.add_argument("--workload-sha", required=True, help="workload_sha of the cell's fleet file")
    ap.add_argument("--run-id", default="", help="run_id of the reference row, if the file holds several")
    args = ap.parse_args(argv)
    try:
        out = budgets_from_reference(reference_row(args.results, args.workload_sha, args.run_id))
    except (OSError, ValueError) as exc:
        print(f"fleet_budgets: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
