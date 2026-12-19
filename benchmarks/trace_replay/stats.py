"""Distributions of the public trace and of fleet files made from it.

    python3 -m benchmarks.trace_replay.stats --data DIR [--date D ...] \
        [--fleet FLEET.json ...] > stats.md

Prints Markdown tables. Every number is computed here from the shards and
the fleet files. Nothing depends on the clock or the host, so two runs on
the same input print the same text.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from array import array
from collections import Counter
from pathlib import Path

from .convert import ReplayParams, session_to_agent, tool_class
from .fleet_check import load_fleet
from .trace_io import (
    CLI_ERRORS, TraceError, cli_error_text, format_ts, iter_sessions, session_events, shard_paths, unique_sessions,
)

QS = (0.10, 0.25, 0.50, 0.75, 0.90, 0.99)
OVERLAP_SLACK_MS = 50.0  # overlaps below this are clock noise


def quantile(sorted_values, q: float) -> float:
    """Nearest-rank quantile of a sorted sequence."""
    if not sorted_values:
        return float("nan")
    k = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[k]


def ks_distance(a, b) -> float:
    """Two-sample Kolmogorov-Smirnov distance."""
    xs, ys = sorted(a), sorted(b)
    if not xs or not ys:
        return float("nan")
    i = j = 0
    d = 0.0
    while i < len(xs) and j < len(ys):
        v = min(xs[i], ys[j])
        while i < len(xs) and xs[i] <= v:
            i += 1
        while j < len(ys) and ys[j] <= v:
            j += 1
        d = max(d, abs(i / len(xs) - j / len(ys)))
    return d


def fmt(v: float) -> str:
    if isinstance(v, float) and math.isnan(v):
        return "-"
    if abs(v) >= 100 or float(v).is_integer():
        return f"{v:,.0f}"
    return f"{v:,.2f}"


def pct(part: float, whole: float) -> str:
    return "-" if not whole else f"{100.0 * part / whole:.2f}%"


class Dist:
    """Named samples, printed as one table row each."""

    def __init__(self) -> None:
        self.data: dict[str, array] = {}

    def add(self, name: str, value: float) -> None:
        self.data.setdefault(name, array("d")).append(value)

    def get(self, name: str) -> array:
        return self.data.get(name, array("d"))

    def table(self, names: list[str]) -> str:
        head = "| Quantity | n | mean | " + " | ".join(f"p{int(q * 100)}" for q in QS) + " | max |"
        lines = [head, "|---|" + "---:|" * (len(QS) + 3)]
        for name in names:
            v = sorted(self.get(name))
            if not v:
                lines.append(f"| {name} | 0 |" + " - |" * (len(QS) + 2))
                continue
            cells = [f"{len(v):,}", fmt(sum(v) / len(v))] + [fmt(quantile(v, q)) for q in QS] + [fmt(v[-1])]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        return "\n".join(lines)


def batch_class(names: tuple[str, ...]) -> str:
    classes = {tool_class(n) for n in names}
    return "exec" if "exec" in classes else "read" if "read" in classes else "other"


def trace_side(session: dict, dist: Dist, c: Counter) -> list[float]:
    """Add one session's trace-side samples. Returns its replayable call durations."""
    events = session_events(session)
    calls = [e for e in events if e.kind == "llm" and e.usable]
    batches = [e for e in events if e.kind == "tool"]
    c["sessions"] += 1
    c["turns"] += len(session.get("turns") or [])
    c["llm_calls"] += sum(1 for e in events if e.kind == "llm")
    c["llm_calls_not_replayable"] += sum(1 for e in events if e.kind == "llm" and not e.usable)
    c["tool_batches"] += len(batches)
    c["tool_calls"] += sum(len(b.names) for b in batches)
    c["sessions_one_call"] += len(calls) == 1
    c["sessions_no_tool"] += not batches
    dist.add("LLM calls per session", len(calls))
    dist.add("user turns per session", len(session.get("turns") or []))
    dist.add("tool calls per session", sum(len(b.names) for b in batches))
    if events:
        dist.add("session length, first event to last (s)", (max(e.end_ms for e in events) - events[0].start_ms) / 1000.0)
    for e in calls:
        dist.add("prompt tokens per call", e.prompt)
        dist.add("cached tokens per call", min(e.cached, e.prompt))
        dist.add("uncached prompt tokens per call", e.prompt - min(e.cached, e.prompt))
        dist.add("completion tokens per call", e.completion)
        dist.add("LLM call duration (ms)", e.duration_ms)
        c["calls_over_context"] += e.prompt + max(1, e.completion) > 28672
        c["calls_completion_over_4096"] += e.completion > 4096
    for b in batches:
        dist.add("tool batch duration (ms)", b.duration_ms)
        dist.add(f"tool batch duration, class {batch_class(b.names)} (ms)", b.duration_ms)
        for ms in b.call_ms:
            dist.add("single tool call duration (ms)", ms)
        c[f"batches_class_{batch_class(b.names)}"] += 1

    # Idle time and the batches in front of each replayed call (the converter's rules 2 and 3).
    cursor = None
    prev_turn = -1
    pending: list = []
    spans_turn = False
    for e in events:
        if cursor is not None:
            idle = max(0.0, e.start_ms - cursor)
            between = e.turn != prev_turn or (e.kind == "llm" and e.initiator == "user")
            if idle > 0.0:
                dist.add("idle gap between turns (s)" if between else "idle gap inside a turn (s)", idle / 1000.0)
            if e.kind == "tool" and pending and e.turn != pending[-1].turn:
                spans_turn = True
        if e.kind == "tool":
            pending.append(e)
        elif e.usable:
            k = len(pending)
            c[f"batches_before_call_{min(k, 3)}"] += 1
            if k >= 2:
                c["merged_groups"] += 1
                c["merged_groups_across_turns"] += spans_turn
                c["merged_batches"] += k
                c["merged_tool_ms"] += sum(b.duration_ms for b in pending)
                dist.add("idle between the batches of a merged tool (s)",
                         sum(max(0.0, y.start_ms - x.end_ms) for x, y in zip(pending, pending[1:])) / 1000.0)
            if k:
                dist.add("fleet tool duration, batches merged (ms)", sum(b.duration_ms for b in pending))
            pending = []
            spans_turn = False
        cursor = e.end_ms if cursor is None else max(cursor, e.end_ms)
        prev_turn = e.turn
    if pending:
        c["sessions_with_batches_after_last_call"] += 1
        dist.add("fleet tool duration, batches merged (ms)", sum(b.duration_ms for b in pending))
        if len(pending) >= 2:
            c["merged_groups"] += 1
            c["merged_batches"] += len(pending)
            c["merged_tool_ms"] += sum(b.duration_ms for b in pending)
    c["tool_ms"] += sum(b.duration_ms for b in batches)
    return [e.duration_ms for e in calls]


TOKEN_NAMES = ["prompt tokens per call", "cached tokens per call", "uncached prompt tokens per call", "completion tokens per call"]


def call_lists(session: dict) -> dict[str, list]:
    """The replayable calls of a session, in order: durations and token counts of the trace."""
    calls = [e for e in session_events(session) if e.kind == "llm" and e.usable]
    return {
        "ms": [e.duration_ms for e in calls],
        "prompt": [e.prompt for e in calls],
        "uncached": [e.prompt - min(e.cached, e.prompt) for e in calls],
        "completion": [e.completion for e in calls],
    }


def share(part: float, whole: float) -> str:
    return f"{fmt(part)} | {fmt(whole)} | {pct(part, whole)}"


def reading_evidence(session: dict, c: Counter) -> None:
    """Count overlaps under both readings of `timestamp`."""
    for reading in ("end", "start"):
        events = session_events(session, reading)
        by_turn: dict[int, list] = {}
        for e in events:
            by_turn.setdefault(e.turn, []).append(e)
        for evs in by_turn.values():
            calls = [e for e in evs if e.kind == "llm"]
            for x, y in zip(calls, calls[1:]):
                c[f"{reading}_call_pairs"] += 1
                c[f"{reading}_call_pairs_overlap"] += y.start_ms < x.end_ms - OVERLAP_SLACK_MS
            for b in (e for e in evs if e.kind == "tool"):
                c[f"{reading}_batches"] += 1
                c[f"{reading}_batches_overlap_call"] += any(
                    min(b.end_ms, x.end_ms) - max(b.start_ms, x.start_ms) > OVERLAP_SLACK_MS for x in calls
                )


def fleet_side(fleet: dict, dist: Dist) -> None:
    for a in fleet["agents"]:
        dist.add("LLM calls per session", len(a["calls"]))
        tools = [c["tool"] for c in a["calls"] if c["tool"]] + ([a["end"]["tool"]] if a["end"]["tool"] else [])
        dist.add("tool calls per session", sum(t["n_calls"] for t in tools))
        for t in tools:
            dist.add("fleet tool duration, batches merged (ms)", t["ms"])
        for k, call in enumerate(a["calls"]):
            dist.add("prompt tokens per call", call["prompt_tokens"])
            dist.add("cached tokens per call", call["cached_tokens"])
            dist.add("uncached prompt tokens per call", call["prompt_tokens"] - call["cached_tokens"])
            dist.add("completion tokens per call", call["output_tokens"])
            if k:
                idle = call["gap_ms"] + call["gap_after_tool_ms"]
                if idle > 0:
                    name = "idle before a user call (s)" if call["initiator"] == "user" else "idle before an agent call (s)"
                    dist.add(name, idle / 1000.0)


def report_day(args: argparse.Namespace, fleets: list[tuple[str, dict]]) -> None:
    c: Counter = Counter()
    dist = Dist()
    capped = Dist()
    per_fleet = {name: (Dist(), Counter()) for name, _ in fleets}
    wanted: dict[str, dict | None] = {a["session_ref"]: None for _, f in fleets for a in f["agents"]}
    by_fleet = {name: {a["session_ref"] for a in f["agents"]} for name, f in fleets}
    starts = Counter()
    ops = Counter()
    params = ReplayParams()
    scale_params = ReplayParams(prompt_rule="scale")
    scaled = Dist()
    for session in unique_sessions(iter_sessions(Path(args.data), args.date)):
        c["sessions_read"] += 1
        try:
            trace_side(session, dist, c)
        except TraceError:
            c["sessions_missing_timing"] += 1
            continue
        reading_evidence(session, c)
        events = session_events(session)
        if events:
            starts[format_ts(events[0].start_ms)[:13]] += 1
        try:
            body, info = session_to_agent(session, params)
        except TraceError:
            c["sessions_no_replayable_call"] += 1
            continue
        c["sessions_usable"] += 1
        c["calls_not_replayed_usable"] += info["calls_not_replayed"]
        c["sessions_with_not_replayed_call"] += info["calls_not_replayed"] > 0
        c["first_calls_cached"] += next(e for e in events if e.kind == "llm" and e.usable).cached > 0
        c["calls_replayed"] += info["calls"]
        c["capped_calls"] += info["capped_calls"]
        c["cached_clamped_calls"] += info["cached_clamped_calls"]
        c["sessions_with_capped_call"] += info["capped_calls"] > 0
        c["overlap_ms"] += info["overlap_ms"]
        c["sessions_with_overlap_over_1s"] += info["overlap_ms"] > 1000.0
        for call in body["calls"]:
            capped.add("prompt tokens per call", call["prompt_tokens"])
            capped.add("cached tokens per call", call["cached_tokens"])
            capped.add("uncached prompt tokens per call", call["prompt_tokens"] - call["cached_tokens"])
            capped.add("completion tokens per call", call["output_tokens"])
            c["calls_initiator_" + call["initiator"]] += 1
            if call["tool"]:
                ops[call["tool"]["op"]] += 1
                c["fleet_tools"] += 1
                c["fleet_tool_ms"] += call["tool"]["ms"]
                c["fleet_tool_ms_real_op"] += call["tool"]["ms"] if call["tool"]["op"] != "sleep" else 0.0
        scaled_body, scaled_info = session_to_agent(session, scale_params)
        c["scale_changed_calls"] += scaled_info["capped_calls"]
        for call in scaled_body["calls"]:
            scaled.add("prompt tokens per call", call["prompt_tokens"])
            scaled.add("cached tokens per call", call["cached_tokens"])
            scaled.add("uncached prompt tokens per call", call["prompt_tokens"] - call["cached_tokens"])
            scaled.add("completion tokens per call", call["output_tokens"])
        sid = session["session_id"]
        if sid in wanted:
            wanted[sid] = call_lists(session)
            for name, ids in by_fleet.items():
                if sid in ids:
                    trace_side(session, per_fleet[name][0], per_fleet[name][1])

    dates = sorted({p.parent.name[len("date="):] for p in shard_paths(Path(args.data), args.date)})
    # A fleet file can hold sessions that are filed under another date (a
    # session that starts in the window and ends on the next day). They are
    # read here for the fleet sections only. Sections B to H stay as they are.
    all_dates = sorted({p.parent.name[len("date="):] for p in shard_paths(Path(args.data))})
    other_dates = [d for d in all_dates if d not in dates]
    missing = {sid for sid, lists in wanted.items() if lists is None}
    if missing and other_dates:
        for session in iter_sessions(Path(args.data), other_dates):
            sid = session["session_id"]
            if sid in missing:
                missing.discard(sid)
                c["fleet_sessions_other_date"] += 1
                wanted[sid] = call_lists(session)
                for name, ids in by_fleet.items():
                    if sid in ids:
                        trace_side(session, per_fleet[name][0], per_fleet[name][1])
    if missing:
        raise TraceError(f"{len(missing)} session(s) of the fleet files are not in the data, for example {sorted(missing)[0]}")

    print("## A. Input\n")
    print(f"- Dates read: {', '.join(dates)}. Shards: {len(shard_paths(Path(args.data), args.date))}.")
    print(f"- Sessions read: {c['sessions_read']:,}. With usable timing: {c['sessions']:,}.")
    if fleets:
        print(f"- Sessions of the fleet files that are filed under another date"
              f"{' (' + ', '.join(other_dates) + ')' if other_dates else ''}: {c['fleet_sessions_other_date']:,} "
              f"of {len(wanted):,}. They are in the fleet sections only.")
    print("- `timestamp` is read as the end of the event, except in section C.\n")

    print("## B. Counts\n")
    print("| Count | Value | Share |\n|---|---:|---:|")
    rows = [
        ("Sessions", c["sessions"], None),
        ("Sessions with a negative or missing duration or timestamp (left out)", c["sessions_missing_timing"], c["sessions_read"]),
        ("Sessions with no call that can be replayed (left out)", c["sessions_no_replayable_call"], c["sessions"]),
        ("Sessions the converter can use", c["sessions_usable"], c["sessions"]),
        ("Sessions with one replayable call", c["sessions_one_call"], c["sessions"]),
        ("Sessions with no tool batch", c["sessions_no_tool"], c["sessions"]),
        ("Sessions with tool batches after the last call (`end.tool`)", c["sessions_with_batches_after_last_call"], c["sessions"]),
        ("User turns", c["turns"], None),
        ("LLM calls", c["llm_calls"], None),
        ("LLM calls with no prompt token count (not replayed)", c["llm_calls_not_replayable"], c["llm_calls"]),
        ("Of these, in sessions the converter can use (they drop out with their time)", c["calls_not_replayed_usable"], c["llm_calls"]),
        ("Usable sessions with a call that is not replayed", c["sessions_with_not_replayed_call"], c["sessions_usable"]),
        ("Calls marked `user` in the fleet file", c["calls_initiator_user"], c["calls_replayed"]),
        ("Calls marked `agent` in the fleet file", c["calls_initiator_agent"], c["calls_replayed"]),
        ("Tool batches with at least one tool call", c["tool_batches"], None),
        ("Tool calls", c["tool_calls"], None),
    ]
    for label, value, whole in rows:
        print(f"| {label} | {value:,} | {'' if whole is None else pct(value, whole)} |")

    print("\n## C. Is `timestamp` the start or the end of an event?\n")
    print("An overlap is counted when two events share more than 50 ms.\n")
    print("| Reading | Call pairs in one turn | Next call starts before the call ends | Tool batches | Batch overlaps an LLM call of its turn |")
    print("|---|---:|---:|---:|---:|")
    for r in ("end", "start"):
        print(
            f"| timestamp = {r} | {c[r + '_call_pairs']:,} | {c[r + '_call_pairs_overlap']:,} "
            f"({pct(c[r + '_call_pairs_overlap'], c[r + '_call_pairs'])}) | {c[r + '_batches']:,} | "
            f"{c[r + '_batches_overlap_call']:,} ({pct(c[r + '_batches_overlap_call'], c[r + '_batches'])}) |"
        )
    print(f"\nWith the end reading, overlapping time adds up to {c['overlap_ms'] / 1000.0:,.0f} s over all usable sessions. "
          f"{c['sessions_with_overlap_over_1s']:,} sessions ({pct(c['sessions_with_overlap_over_1s'], c['sessions_usable'])}) "
          "have more than 1 s of it. The converter keeps each tool's duration and sets the idle time to 0 there.")

    print("\n## D. Merge rule: tool batches in front of one replayed call\n")
    gaps = sum(c[f"batches_before_call_{k}"] for k in range(4))
    print("| Batches in front of the call | Calls | Share |\n|---|---:|---:|")
    for k, label in ((0, "0"), (1, "1"), (2, "2"), (3, "3 or more")):
        print(f"| {label} | {c[f'batches_before_call_{k}']:,} | {pct(c[f'batches_before_call_{k}'], gaps)} |")
    print(f"\n- Merged tools (2 or more batches): {c['merged_groups']:,}. They hold {c['merged_batches']:,} batches, "
          f"{pct(c['merged_batches'], c['tool_batches'])} of all batches, and {pct(c['merged_tool_ms'], c['tool_ms'])} of all tool time.")
    print(f"- Merged tools whose batches come from more than one user turn: {c['merged_groups_across_turns']:,}.")
    ks = ks_distance(dist.get("tool batch duration (ms)"), dist.get("fleet tool duration, batches merged (ms)"))
    print(f"- Kolmogorov-Smirnov distance between the batch durations of the trace and the tool durations of the fleet file: {ks:.5f}.\n")
    print(dist.table(["tool batch duration (ms)", "fleet tool duration, batches merged (ms)",
                      "idle between the batches of a merged tool (s)"]))

    print("\n## E. Distributions, all sessions with usable timing\n")
    print(dist.table([
        "LLM calls per session", "user turns per session", "tool calls per session",
        "session length, first event to last (s)",
        "prompt tokens per call", "cached tokens per call", "uncached prompt tokens per call",
        "completion tokens per call", "LLM call duration (ms)",
        "tool batch duration (ms)", "tool batch duration, class exec (ms)",
        "tool batch duration, class read (ms)", "tool batch duration, class other (ms)",
        "single tool call duration (ms)",
        "idle gap inside a turn (s)", "idle gap between turns (s)",
    ]))

    print("\n## F. Effect of the prompt cap (28,672 tokens, output at most 4,096)\n")
    print(f"- Replayed calls: {c['calls_replayed']:,}. Changed by the cap: {c['capped_calls']:,} ({pct(c['capped_calls'], c['calls_replayed'])}).")
    print(f"- Calls whose `cached_tokens` differs from the trace: {c['cached_clamped_calls']:,} ({pct(c['cached_clamped_calls'], c['calls_replayed'])}).")
    print(f"- Sessions with at least one capped call: {c['sessions_with_capped_call']:,} ({pct(c['sessions_with_capped_call'], c['sessions_usable'])}).")
    print(f"- Calls with completion above 4,096 tokens: {c['calls_completion_over_4096']:,}.")
    print(f"- First calls with `cached` above 0 in the trace: {c['first_calls_cached']:,} "
          f"({pct(c['first_calls_cached'], c['sessions_usable'])} of the usable sessions). The fleet file sets call 0 to "
          "`cached_tokens` = 0, so a cache that sessions share is not replayed.\n")
    print("Token counts in the fleet file, after the cap:\n")
    names = ["prompt tokens per call", "cached tokens per call", "uncached prompt tokens per call", "completion tokens per call"]
    print(capped.table(names))
    print(f"\nThe same with `prompt_rule` = `scale` (one factor per session). Calls changed: "
          f"{c['scale_changed_calls']:,} ({pct(c['scale_changed_calls'], c['calls_replayed'])}).\n")
    print(scaled.table(names))
    print("\nKolmogorov-Smirnov distance, trace against fleet file:\n")
    print("| Quantity | `cap` | `scale` |\n|---|---:|---:|")
    for name in names:
        print(f"| {name} | {ks_distance(dist.get(name), capped.get(name)):.4f} "
              f"| {ks_distance(dist.get(name), scaled.get(name)):.4f} |")
    print("\nToken sums over all replayed calls. The distance does not show a cut tail, and the sum does:\n")
    print("| Quantity | Trace | `cap` | Share of the trace | `scale` | Share of the trace |\n|---|---:|---:|---:|---:|---:|")
    for name in names:
        whole = sum(dist.get(name))
        print(f"| sum of {name.replace(' per call', '')} | {fmt(whole)} | {fmt(sum(capped.get(name)))} "
              f"| {pct(sum(capped.get(name)), whole)} | {fmt(sum(scaled.get(name)))} | {pct(sum(scaled.get(name)), whole)} |")

    print("\n## G. Tool classes and sandbox operations\n")
    print("| Class of the batch | Batches | Share |\n|---|---:|---:|")
    for k in ("exec", "read", "other"):
        print(f"| {k} | {c['batches_class_' + k]:,} | {pct(c['batches_class_' + k], c['tool_batches'])} |")
    print("\nOperation of the fleet tools with `tool_ops=class` and a floor of 2,000 ms:\n")
    print("| `op` | Tools | Share |\n|---|---:|---:|")
    for op in ("sleep", "analyze", "patch_and_test", "patch_and_test+analyze"):
        print(f"| {op} | {ops[op]:,} | {pct(ops[op], c['fleet_tools'])} |")
    print(f"\nTools that run a real sandbox operation hold {pct(c['fleet_tool_ms_real_op'], c['fleet_tool_ms'])} of the tool time.")

    print("\n## H. Session starts per hour (UTC)\n")
    print("A session is filed under one date, and its first event can be earlier.\n")
    print("| Hour | Sessions that start |\n|---|---:|")
    before = sum(n for hour, n in starts.items() if hour[:10] < dates[0])
    after = sum(n for hour, n in starts.items() if hour[:10] > dates[-1])
    print(f"| before {dates[0]} | {before:,} |")
    for hour in sorted(h for h in starts if dates[0] <= h[:10] <= dates[-1]):
        print(f"| {hour}:00 | {starts[hour]:,} |")
    print(f"| after {dates[-1]} | {after:,} |")

    for name, fleet in fleets:
        src, sc = per_fleet[name]
        out = Dist()
        fleet_side(fleet, out)
        f = fleet["scaling"]["idle_compression"]
        n_calls = sum(len(a["calls"]) for a in fleet["agents"])
        print(f"\n## Fleet file `{fleet['workload_id']}`\n")
        print(f"- Agents: {len(fleet['agents'])}. Calls: {n_calls:,}. Idle compression: {f:g}. "
              f"Capped calls: {fleet['scaling']['capped_calls']:,} ({pct(fleet['scaling']['capped_calls'], n_calls)}).")
        print(f"- Settings: {fleet['source']['name'].split('; ', 1)[1]}.")
        ends = []
        for a in fleet["agents"]:
            t = a["arrival_ms"] + a["end"]["gap_ms"] + (a["end"]["tool"]["ms"] if a["end"]["tool"] else 0.0)
            t += sum(x["gap_ms"] + x["gap_after_tool_ms"] + (x["tool"]["ms"] if x["tool"] else 0.0) for x in a["calls"])
            t += sum(wanted[a["session_ref"]]["ms"][: len(a["calls"])])
            ends.append(t / 1000.0)
        ends.sort()
        print(f"- Last arrival: {max(a['arrival_ms'] for a in fleet['agents']) / 1000.0:,.1f} s. "
              f"Run length if each call took the time it took in the trace: median agent ends at {quantile(ends, 0.5):,.0f} s, "
              f"p90 at {quantile(ends, 0.9):,.0f} s, the last at {ends[-1]:,.0f} s.\n")
        print("The sessions of this fleet in the trace (whole sessions, no cap, no compression):\n")
        print(src.table([
            "LLM calls per session", "tool calls per session",
            "prompt tokens per call", "cached tokens per call", "uncached prompt tokens per call",
            "completion tokens per call", "tool batch duration (ms)",
            "idle gap inside a turn (s)", "idle gap between turns (s)",
        ]))
        print("\nThe fleet file:\n")
        print(out.table([
            "LLM calls per session", "tool calls per session",
            "prompt tokens per call", "cached tokens per call", "uncached prompt tokens per call",
            "completion tokens per call", "fleet tool duration, batches merged (ms)",
            "idle before an agent call (s)", "idle before a user call (s)",
        ]))
        print("\nKolmogorov-Smirnov distance of this fleet's sessions (trace side) against all sessions of section E:\n")
        print("| Quantity | KS distance |\n|---|---:|")
        for q in ("LLM calls per session", "prompt tokens per call", "completion tokens per call",
                  "tool batch duration (ms)", "idle gap inside a turn (s)", "idle gap between turns (s)"):
            print(f"| {q} | {ks_distance(src.get(q), dist.get(q)):.4f} |")
        print("\nKolmogorov-Smirnov distance of the fleet file itself (after the cap and the horizon) against all sessions of section E:\n")
        print("| Quantity in the fleet file | Quantity in the trace | KS distance |\n|---|---|---:|")
        pairs = [(n, n) for n in TOKEN_NAMES] + [("fleet tool duration, batches merged (ms)", "tool batch duration (ms)")]
        for mine, theirs in pairs:
            print(f"| {mine} | {theirs} | {ks_distance(out.get(mine), dist.get(theirs)):.4f} |")
        print("\nToken sums of the fleet file. \"Same calls\" are the calls of the trace that the file replays. "
              "\"Whole sessions\" also count the calls that the horizon cuts:\n")
        print("| Quantity | Fleet file | Same calls in the trace | Share kept | Fleet file | Whole sessions in the trace | Share kept |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for label, key, mine in (("sum of prompt tokens", "prompt", "prompt tokens per call"),
                                 ("sum of uncached prompt tokens", "uncached", "uncached prompt tokens per call"),
                                 ("sum of completion tokens", "completion", "completion tokens per call")):
            got = sum(out.get(mine))
            same = sum(sum(wanted[a["session_ref"]][key][: len(a["calls"])]) for a in fleet["agents"])
            whole = sum(sum(wanted[a["session_ref"]][key]) for a in fleet["agents"])
            print(f"| {label} | {share(got, same)} | {share(got, whole)} |")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Statistics of the public agent trace and of fleet files")
    ap.add_argument("--data", required=True, help="folder with date=YYYY-MM-DD/shard-*.jsonl.gz")
    ap.add_argument("--date", action="append", help="only this date (repeatable)")
    ap.add_argument("--fleet", action="append", default=[], help="a fleet file made from the same data (repeatable)")
    args = ap.parse_args(argv)
    try:
        fleets = [(name, load_fleet(Path(name))) for name in args.fleet]
        for _, fleet in fleets:
            if fleet["source"]["kind"] != "trace" or "; " not in fleet["source"]["name"]:
                raise TraceError(f"fleet file {fleet['workload_id']} was not made from the trace by convert.py")
        report_day(args, fleets)
    except CLI_ERRORS as exc:  # a missing file, a broken shard line, a session id that comes twice
        ap.error(cli_error_text(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
