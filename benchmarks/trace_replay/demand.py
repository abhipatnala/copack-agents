"""What a fleet file asks of a model server, from the file alone.

    python3 -m benchmarks.trace_replay.demand FLEET.json [FLEET.json ...] [--json]

A replay sends each call with `max_tokens` = the call's `output_tokens` and
waits for the answer. So a run against a real server lasts as long as the
server needs for the file's output tokens. This command prints, for each
file:

- `calls`, and the sums `output_tokens` and `uncached_prompt_tokens`
  (prompt tokens minus cached tokens: what the server must prefill);
- `llm_s`: the sum of the calls' `llm_ms` in seconds, the time that the
  trace's own servers took (`-` if a call has no `llm_ms`);
- `calls_min`, `calls_median` and `calls_max`: calls of the agent with
  the fewest calls, of the median agent, and of the agent with the most;
- `under3`: agents with fewer than three calls. Such an agent comes back
  to its cached prompt at most once;
- `active_max` and `active_mean`: agents in an LLM call or a tool at one
  time, as `active.py` counts them (`-` if a call has no `llm_ms`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

from .active import active_curve
from .fleet_check import check_fleet, FleetError
from .trace_io import CLI_ERRORS, cli_error_text

COLUMNS = ("workload_id", "sha16", "agents", "calls", "output_tokens", "uncached_prompt_tokens", "llm_s",
           "calls_min", "calls_median", "calls_max", "under3", "active_max", "active_mean")


def file_demand(fleet: dict, sha16: str = "") -> dict:
    """The numbers of one checked fleet file."""
    per_agent = [len(a["calls"]) for a in fleet["agents"]]
    calls = [c for a in fleet["agents"] for c in a["calls"]]
    timed = all("llm_ms" in c for c in calls)
    curve = active_curve(fleet) if timed else None
    median = statistics.median(per_agent)
    return {
        "workload_id": fleet["workload_id"],
        "sha16": sha16,
        "agents": len(per_agent),
        "calls": len(calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        "uncached_prompt_tokens": sum(c["prompt_tokens"] - c["cached_tokens"] for c in calls),
        "llm_s": round(sum(c["llm_ms"] for c in calls) / 1000.0) if timed else "-",
        "calls_min": min(per_agent),
        "calls_median": int(median) if float(median).is_integer() else median,
        "calls_max": max(per_agent),
        "under3": sum(1 for n in per_agent if n < 3),
        "active_max": curve["max"] if curve else "-",
        "active_mean": f"{curve['mean']:.2f}" if curve else "-",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="What fleet files ask of a model server")
    ap.add_argument("fleet", nargs="+")
    ap.add_argument("--json", action="store_true", help="print a JSON list in place of the table")
    args = ap.parse_args(argv)
    rows = []
    try:
        for name in args.fleet:
            raw = Path(name).read_bytes()
            try:
                fleet = json.loads(raw.decode("utf-8"))
            except (ValueError, RecursionError) as exc:
                raise FleetError(f"{Path(name).name} is not a JSON file") from exc
            check_fleet(fleet)
            rows.append(file_demand(fleet, hashlib.sha256(raw).hexdigest()[:16]))
    except CLI_ERRORS as exc:
        ap.error(cli_error_text(exc))
    if args.json:
        print(json.dumps(rows, indent=1, allow_nan=False))
    else:
        print(" ".join(COLUMNS))
        for row in rows:
            print(" ".join(str(row[key]) for key in COLUMNS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
