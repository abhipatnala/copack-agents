"""Show that a fleet file's totals equal the totals of its source sessions.

    python3 -m benchmarks.trace_replay.totals --fleet FLEET.json \
        (--data DIR | --sessions FILE.jsonl) [--limit N]

For each agent, this reads the session named by `session_ref` again, adds
up tokens, tool time and idle time with code of its own (it does not call
the converter), applies the caps that the fleet file states, and prints
both sides. Exit code 1 if a pair differs. A fleet file made with a
horizon is refused, because a cut session has other totals by design.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .fleet_check import load_fleet
from .trace_io import (
    CLI_ERRORS, TraceError, cli_error_text, iter_file, iter_sessions, parse_ts_ms, unique_sessions,
)


def intervals(session: dict) -> list[dict]:
    """Calls and tool batches as intervals that end at `timestamp`, in start order."""
    out = []
    for turn_idx, turn in enumerate(session["turns"]):
        for call in turn["llm_calls"]:
            end = parse_ts_ms(call["timestamp"])
            tok = call.get("tokens") or {}
            out.append({
                "kind": "llm", "start": end - call["duration_ms"], "end": end, "turn": turn_idx,
                "user": call["initiator_type"] == "user", "prompt": tok.get("prompt") or 0,
                "cached": tok.get("cached") or 0, "completion": tok.get("completion") or 0,
            })
        for batch in turn["tool_batches"]:
            if batch["function_calls"]:
                end = parse_ts_ms(batch["timestamp"])
                out.append({
                    "kind": "tool", "start": end - batch["duration_ms"], "end": end, "turn": turn_idx,
                    "dur": batch["duration_ms"], "n": len(batch["function_calls"]),
                })
    out.sort(key=lambda e: (e["start"], e["end"]))
    return out


def source_totals(session: dict, max_ctx: int, max_out: int) -> dict:
    events = intervals(session)
    calls = [e for e in events if e["kind"] == "llm" and e["prompt"] > 0]
    batches = [e for e in events if e["kind"] == "tool"]
    inside = between = 0.0
    cursor, prev_turn = events[0]["end"], events[0]["turn"]
    for e in events[1:]:
        gap = max(0.0, e["start"] - cursor)
        if e["turn"] != prev_turn or (e["kind"] == "llm" and e["user"]):
            between += gap
        else:
            inside += gap
        cursor, prev_turn = max(cursor, e["end"]), e["turn"]
    out = [min(max(c["completion"], 1), max_out) for c in calls]
    prompt = [min(c["prompt"], max_ctx - o) for c, o in zip(calls, out)]
    cached = []
    for k, c in enumerate(calls):
        uncached = c["prompt"] - min(c["cached"], c["prompt"])
        cached.append(0 if k == 0 else min(prompt[k - 1], max(0, prompt[k] - uncached)))
    return {
        "calls": len(calls),
        "calls_no_tokens": sum(1 for e in events if e["kind"] == "llm") - len(calls),
        "completion_trace": sum(c["completion"] for c in calls),
        "output": sum(out),
        "prompt_trace": sum(c["prompt"] for c in calls),
        "prompt": sum(prompt),
        "prompt_capped_calls": sum(p != c["prompt"] for p, c in zip(prompt, calls)),
        "cached_trace": sum(min(c["cached"], c["prompt"]) for c in calls),
        "cached": sum(cached),
        "batches": len(batches),
        "tool_calls": sum(b["n"] for b in batches),
        "tool_ms": sum(b["dur"] for b in batches),
        "idle_inside_ms": inside,
        "idle_between_ms": between,
        "events": len(events),
    }


def fleet_totals(agent: dict) -> dict:
    tools = [c["tool"] for c in agent["calls"] if c["tool"]]
    if agent["end"]["tool"]:
        tools.append(agent["end"]["tool"])
    return {
        "calls": len(agent["calls"]),
        "output": sum(c["output_tokens"] for c in agent["calls"]),
        "prompt": sum(c["prompt_tokens"] for c in agent["calls"]),
        "cached": sum(c["cached_tokens"] for c in agent["calls"]),
        "tool_calls": sum(t["n_calls"] for t in tools),
        "tool_ms": sum(t["ms"] for t in tools),
        "idle_ms": sum(c["gap_ms"] + c["gap_after_tool_ms"] for c in agent["calls"]) + agent["end"]["gap_ms"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fleet file totals against the source sessions")
    ap.add_argument("--fleet", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data")
    src.add_argument("--sessions")
    ap.add_argument("--date", action="append")
    ap.add_argument("--limit", type=int, default=None, help="print the first N agents only (all are checked)")
    args = ap.parse_args(argv)
    try:
        return _run(args)
    except CLI_ERRORS as exc:  # a missing file, a broken line, an id that comes twice
        ap.error(cli_error_text(exc))
    except (KeyError, TypeError, IndexError) as exc:  # a record that lacks a field this tool reads
        ap.error(f"a record is not understood: {type(exc).__name__}")


def _run(args: argparse.Namespace) -> int:
    fleet = load_fleet(Path(args.fleet))
    name, sc = fleet["source"]["name"], fleet["scaling"]
    if "horizon_s=none" not in name or sc["prompt_rule"] != "cap" or "max_output_tokens=" not in name:
        print("totals: only for trace fleet files with prompt_rule=cap and no horizon", file=sys.stderr)
        return 2
    max_ctx, factor = sc["max_context_tokens"], sc["idle_compression"]
    max_out = int(name.split("max_output_tokens=")[1].split(";")[0])
    wanted = {a["session_ref"] for a in fleet["agents"]}
    sessions = {}
    source = iter_file(Path(args.sessions)) if args.sessions else iter_sessions(Path(args.data), args.date)
    for s in unique_sessions(source):  # an id that comes twice would make the result depend on the order
        if s["session_id"] in wanted:
            sessions[s["session_id"]] = s
    missing = sorted(wanted - set(sessions))
    if missing:
        raise TraceError(f"{len(missing)} session(s) of the fleet file are not in the input, for example {missing[0]}")

    print(f"fleet {fleet['workload_id']}: max_context_tokens={max_ctx}, max_output_tokens={max_out}, "
          f"idle_compression={factor:g}")
    bad = 0
    for idx, agent in enumerate(fleet["agents"]):
        s = source_totals(sessions[agent["session_ref"]], max_ctx, max_out)
        f = fleet_totals(agent)
        tol = 0.001 * (s["events"] + 1)  # each time in the file is rounded to 0.001 ms
        want_idle = s["idle_inside_ms"] + s["idle_between_ms"] / factor
        checks = [
            ("calls", s["calls"] == f["calls"]),
            ("output tokens", s["output"] == f["output"]),
            ("prompt tokens", s["prompt"] == f["prompt"]),
            ("cached tokens", s["cached"] == f["cached"]),
            ("tool calls", s["tool_calls"] == f["tool_calls"]),
            ("tool time", abs(s["tool_ms"] - f["tool_ms"]) <= tol),
            ("idle time", abs(want_idle - f["idle_ms"]) <= tol),
        ]
        failed = [label for label, ok in checks if not ok]
        bad += bool(failed)
        if args.limit is not None and idx >= args.limit and not failed:
            continue
        print(f"\nagent {agent['agent_id']}  session {agent['session_ref']}  {'MISMATCH: ' + ', '.join(failed) if failed else 'OK'}")
        print(f"  calls: trace {s['calls']} with a prompt token count ({s['calls_no_tokens']} without, not replayed) | file {f['calls']}")
        print(f"  output tokens: trace {s['completion_trace']:,}; each call at least 1 and at most {max_out:,} -> {s['output']:,} | file {f['output']:,}")
        print(f"  prompt tokens: trace {s['prompt_trace']:,}; each call at most {max_ctx:,} - output ({s['prompt_capped_calls']} calls capped) -> {s['prompt']:,} | file {f['prompt']:,}")
        print(f"  cached tokens: trace {s['cached_trace']:,}; call 0 set to 0, uncached count kept, held to the previous prompt -> {s['cached']:,} | file {f['cached']:,}")
        print(f"  tool calls: trace {s['tool_calls']:,} in {s['batches']:,} batches | file {f['tool_calls']:,}")
        print(f"  tool time: trace {s['tool_ms']:,.3f} ms | file {f['tool_ms']:,.3f} ms")
        print(f"  idle time: trace {s['idle_inside_ms']:,.3f} ms inside turns + {s['idle_between_ms']:,.3f} ms between turns / {factor:g} "
              f"= {want_idle:,.3f} ms | file {f['idle_ms']:,.3f} ms")
    print(f"\n{len(fleet['agents']) - bad} of {len(fleet['agents'])} agents match")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
