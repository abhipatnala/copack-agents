"""The active-count curve of a fleet file: how many agents are active at one time.

    python3 -m benchmarks.trace_replay.active FLEET.json [FLEET.json ...] [--levels 8,16,32,64]

An agent is active while it is in an LLM call or in a tool. It is idle in
`gap_ms`, in `gap_after_tool_ms`, before its arrival and after its last
step. The curve comes from the file alone, with no run:

- A tool is active for its `ms`. A tool with `ms` = null (the synthetic
  fleet's real operations) counts `--real-op-ms`, 0 by default.
- An LLM call is active for its `llm_ms`, the time that the trace recorded
  for the call. A file without `llm_ms` needs `--llm-ms`, one time for
  every call. A real server has other speeds, so a run has another curve.

Each agent's steps run one after the other from its `arrival_ms`. The
curve runs from 0 to the file's horizon. For a file with no horizon it
runs to the end of the last active step, and `--until-s` sets another
end. A step that is still active at the end is cut there and counted in
`steps_cut_at_the_end`: the trace has calls of hours.

The output is one JSON object for each file: the largest count, the mean
over the time of the curve, the count that the fleet is at or below for
50%, 90% and 99% of that time, and the share of that time with more
active agents than each level.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .fleet_check import load_fleet
from .trace_io import CLI_ERRORS, cli_error_text

DEFAULT_LEVELS = (8, 16, 32, 64, 128)


def agent_intervals(agent: dict, llm_ms: float | None, real_op_ms: float) -> list[tuple[float, float]]:
    """The active intervals of one agent on the run clock, in ms."""
    def tool_ms(tool: dict | None) -> float:
        if tool is None:
            return 0.0
        return real_op_ms if tool["ms"] is None else tool["ms"]

    out: list[tuple[float, float]] = []
    t = agent["arrival_ms"]
    for call in agent["calls"]:
        t += call["gap_ms"]
        start = t
        t += tool_ms(call["tool"])
        if t > start:
            out.append((start, t))
        t += call["gap_after_tool_ms"]
        think = call.get("llm_ms", llm_ms)
        if think is None:
            raise ValueError(f"{agent['agent_id']}: a call has no llm_ms; give --llm-ms")
        if think > 0:
            out.append((t, t + think))
        t += think
    end = tool_ms(agent["end"]["tool"])
    if end > 0:
        out.append((t, t + end))
    return out


def file_horizon_ms(fleet: dict) -> float | None:
    """The horizon that convert.py wrote into `source.name`, or None."""
    name = fleet["source"]["name"]
    if "horizon_s=" not in name:
        return None
    value = name.split("horizon_s=")[1].split(";")[0]
    try:
        return None if value == "none" else float(value) * 1000.0
    except ValueError:
        return None


def active_curve(fleet: dict, llm_ms: float | None = None, real_op_ms: float = 0.0,
                 levels: tuple[int, ...] = DEFAULT_LEVELS, until_ms: float | None = None) -> dict:
    """The numbers of the curve. Times are in seconds.

    The curve runs from 0 to `until_ms`. By default that is the file's
    horizon, if it was made with one, and the end of the last active step
    if not. A step that is still active at that time is cut there: the
    trace has calls of hours, and one of them would stretch the curve.
    """
    if until_ms is None:
        until_ms = file_horizon_ms(fleet)
    events: list[tuple[float, int]] = []
    past = 0
    for agent in fleet["agents"]:
        for start, end in agent_intervals(agent, llm_ms, real_op_ms):
            if until_ms is not None:
                past += start < until_ms < end  # still active at the end of the curve
                start, end = min(start, until_ms), min(end, until_ms)
            if end > start:
                events.append((start, 1))
                events.append((end, -1))
    events.sort()  # at one time, an end (-1) sorts before a start (+1)
    span = until_ms if until_ms is not None else (events[-1][0] if events else 0.0)
    time_at: dict[int, float] = {}  # count -> ms with exactly this many active agents
    count, last, peak = 0, 0.0, 0
    for when, step in events:
        if when > last:
            time_at[count] = time_at.get(count, 0.0) + (when - last)
            last = when
        count += step
        peak = max(peak, count)
    if span > last:  # the time after the last active step, with no active agent
        time_at[count] = time_at.get(count, 0.0) + (span - last)

    def at_share(q: float) -> int:
        """The smallest count that the fleet is at or below for the share q of the time."""
        seen = 0.0
        for c in sorted(time_at):
            seen += time_at[c]
            if seen >= q * span:
                return c
        return peak

    area = sum(c * ms for c, ms in time_at.items())
    return {
        "workload_id": fleet["workload_id"],
        "agents": len(fleet["agents"]),
        "span_s": round(span / 1000.0, 3),
        "steps_cut_at_the_end": past,  # calls or tools that are still active at span_s
        "max": peak,
        "mean": round(area / span, 3) if span else 0.0,
        "p50": at_share(0.50), "p90": at_share(0.90), "p95": at_share(0.95), "p99": at_share(0.99),
        "share_of_time_above": {
            str(level): round(sum(ms for c, ms in time_at.items() if c > level) / span, 4) if span else 0.0
            for level in levels
        },
        "calls_without_llm_ms": sum(1 for a in fleet["agents"] for c in a["calls"] if "llm_ms" not in c),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Active-count curve of fleet files, from the files alone")
    ap.add_argument("fleet", nargs="+")
    ap.add_argument("--levels", default=",".join(str(v) for v in DEFAULT_LEVELS), help="comma list of agent counts")
    ap.add_argument("--llm-ms", type=float, default=None, help="time of a call that has no llm_ms")
    ap.add_argument("--real-op-ms", type=float, default=0.0, help="time of a tool with ms = null")
    ap.add_argument("--until-s", type=float, default=None,
                    help="end of the curve (default: the file's horizon, or the end of the last active step)")
    args = ap.parse_args(argv)
    try:
        levels = tuple(int(v) for v in args.levels.split(","))
        for value in (args.llm_ms, args.real_op_ms, args.until_s):
            if value is not None and not 0 <= value < float("inf"):
                raise ValueError("--llm-ms, --real-op-ms and --until-s must be finite numbers, 0 or more")
        until = None if args.until_s is None else args.until_s * 1000.0
        out = [active_curve(load_fleet(Path(name)), args.llm_ms, args.real_op_ms, levels, until) for name in args.fleet]
    except CLI_ERRORS as exc:
        ap.error(cli_error_text(exc))
    print(json.dumps(out, indent=1, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
