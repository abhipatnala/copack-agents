"""Turn sessions of the public trace into a fleet file (schema copack-fleet/1).

    python3 -m benchmarks.trace_replay.convert --data DIR \
        --window-start 2026-06-01T14:00:00Z --window-s 120 --n 48 --seed 42 \
        --idle-compression 60 --out fleet.json

One session becomes one agent. The rules, in the order they apply:

1. Events. `trace_io.session_events` gives the LLM calls and tool batches
   in start order (timestamps read as the end of the event). An LLM call
   with no prompt token count is not replayed. It still counts as busy
   time, so it does not turn into idle time.
2. Idle time is the time that no event covers. Idle time before an event
   of a new user turn, or before a call that the user started, is "idle
   between turns". Only that idle time is divided by `idle_compression`.
   Tool durations and idle time inside a turn are never changed. The
   first replayed call after such a point has `initiator` = `user`, and
   every other call has `agent`. So compressed idle time is only ever in
   front of a `user` call.
3. Tools. The tool batches between two replayed calls become the `tool` of
   the later call. More than one batch is merged: `ms` is the sum of the
   batch durations, `n_calls` the number of tool calls, `name` the tool
   names in first-seen order joined with `+`. Idle time between merged
   batches goes into `gap_ms`, in front of the merged tool. Batches after
   the last call become `end.tool`.
4. Tokens. `output_tokens` = completion tokens, at least 1 and at most
   `max_output_tokens`. Call 0 has `cached_tokens` = 0. Then one of:
   - `prompt_rule` = `cap` (default). `prompt_tokens` = prompt tokens, at
     most `max_context_tokens - output_tokens`. The number of uncached
     tokens (prompt - cached) of the trace is kept where it fits:
     `cached_tokens` = min(previous call's prompt_tokens,
     max(0, prompt_tokens - uncached)).
   - `prompt_rule` = `scale`. One factor per session, s = min(1,
     (max_context_tokens - largest output_tokens) / largest prompt), so
     the largest prompt just fits. `prompt_tokens` = floor(prompt x s),
     at least 1. `cached_tokens` = min(previous call's prompt_tokens,
     prompt_tokens, floor(cached x s)).
5. Horizon (optional). With `horizon_ms`, an event that would start at or
   after that time on the run clock is cut, and so is everything after
   it. A tool that is still running at the horizon ends there. The run
   clock is the agent's arrival plus the trace's own durations and the
   compressed idle time. An agent with no event at the horizon idles up
   to it.
6. Selection. Sessions that start inside the window and give at least one
   call are sorted by session id. `random.Random(f"{seed}:trace-select")`
   samples `n` of them. `arrival_ms` is the session's start time minus the
   window's start time. It is not compressed. Every day folder under
   `--data` is read, so a session that starts in the window and is filed
   under the next day is a candidate. A session id that comes twice in
   the input stops the run. A record that cannot be read is skipped, and a
   broken shard line stops the run with the shard's name and the line.
   With `--fit`, a session is a candidate only if no call of the whole
   session needs a cut (rule 4), so the file has 0 capped calls.
7. Call time. Each call has `llm_ms`, the call's `duration_ms` in the
   trace: the time from the submit of the call to the end of its answer.
   It is not divided by `idle_compression` and not cut by the horizon. A
   stand-in for the model server can answer after this time. The trace
   holds no time to the first token, so `llm_ttft_ms` is never written.
8. Id. `ghcp-n<N>-s<seed>-<MMDD>T<HHMM>w<window_s>f<factor>[h<horizon_s>]`,
   then `t<x>` if the token unit is not 4 characters a token (rule 17),
   then `c<limit>` if the context limit is not 28,672 (`c128k` for
   131,072), `-fit`, `-scale`, and `-x<6 hex>` if another option is not at
   its default (output limit, tool rule, floor, memory size, days read)
   or if the sessions are named with `--session-ids`. So two files made
   from one data folder that differ in content never share an id. An id
   given with `--workload-id` is the caller's own. The id holds the
   window's start to the second: `<HHMM>` becomes `<HHMMSS>` when the
   seconds are not 0, and the year stands in front when it is not 2026. A
   window start with a part of a second is refused, and so is a number
   that its id part cannot hold (more than 6 significant digits).
10. A short twin. With `--draw-horizon-s D` and a shorter `--horizon-s H`,
   the pool and the draw are those of the file with the horizon D, so the
   twin holds the same sessions as that file. The file is cut at H as in
   rule 5, with one difference: an agent keeps its first call, also when
   that call starts after H. An agent needs one call, and with a horizon
   inside the arrival window some agents have none before it. The id has
   `d<D>` after `h<H>`.
11. Twin M. With `--first-calls m`, every agent keeps its first m calls.
   The pool, the draw, the horizon and every other rule are those of the
   file without the option, so the twin holds the same sessions and
   arrivals. An agent with m calls or fewer is as in that file. An agent
   with more ends right after its m-th call: `end` has no tool and no gap.
   The id has `m<m>` after the horizon.
9. A call that is longer than its run. With `--mark-over-horizon` (and a
   horizon), each call whose `llm_ms` is above the horizon has
   `llm_over_horizon` = true, `scaling.horizon_ms` holds the horizon, and
   the id ends with `-mark`. Such a call cannot end inside the run in any
   mode. The file keeps the trace's time. A stand-in run cuts the call at
   the horizon and counts it. Without the option nothing is marked, so a
   file for a real model server keeps its bytes.
12. Fixed command times. With `--sched`, each call that has a tool, and
   `end` if it has one, gets two keys. `sched_ms` is the time of the tool
   command on the file's own clock: the agent's steps run one after the
   other from `arrival_ms`, a pause lasts its `gap_ms` or
   `gap_after_tool_ms`, a tool its `ms` and a call its `llm_ms`. The tool
   of `end` starts at the end of the last call plus the trace's pause in
   front of that tool; `end.gap_ms` is as without the option, the pauses
   before and after the tool together. With this option, the time of an
   LLM call that is not replayed (rule 1) is a pause in front of the next
   step, so every later `sched_ms` follows the trace's times: such a call
   adds its time to `gap_ms` or `gap_after_tool_ms`. `idle_before_ms` is the
   time from the end of the agent's tool before it, or from its arrival,
   to `sched_ms`. A tool command is "after idle" when `idle_before_ms` is
   30,000 or more. Such a tool runs the operation of its class, also when
   its time in the trace is below `real_op_floor_ms`. A tool after idle
   whose names have no class (rule 3) runs the read operation, `analyze`,
   and its tool object has `no_class` = true. Every other tool with no
   class stays a sleep. No time and no token count is changed.
13. Long sessions with packed starts. With `--min-session-s L`, a session
   is a candidate only if it lasts L seconds or more in the trace, from
   the start of its first event to the end of its last one. With
   `--pack-starts-s P`, `arrival_ms` is the session's start time minus the
   window's start time, times P and divided by the window. So the starts
   of the whole window lie in the first P seconds, in the trace's order.
   Nothing inside a session is scaled.
14. Bursts. With `--burst B` (and rules 12 and 13, and a horizon), B
   sessions return within 100 ms of one instant, at three instants: 1/4,
   1/2 and 3/4 of the time from P to the horizon. The file holds the
   sessions of the file without the option. `random.Random(f"{seed}:
   trace-burst")` puts them in an order, without the first 48 in arrival
   order: these keep their arrivals. A session that has a tool command
   after idle in the 100 ms of an instant with its own arrival counts for
   that instant and is not moved. For each instant in turn, the first
   sessions of the order that are not yet taken, and that have a tool
   command after idle which can lie at the instant, and at no other
   instant, with an arrival after the 48th session and inside the first P
   seconds, get that arrival, until the instant has B sessions: the
   command's `sched_ms` is the instant plus 5 to 95 ms. Only `arrival_ms`
   of these sessions changes, at most 3 x B, and with it their place in
   the file's order. A file with fewer such sessions, or with more than B
   at an instant by their own arrivals, stops the run. The first 48
   sessions count for an instant too, so each instant has exactly B
   sessions of the whole file. Against the file of the same seed without
   the option, a burst file differs in more than the arrivals: `agent_id`,
   `numeric_id` and `repo_idx` are an agent's place in the file's order,
   so most agents after the first 48 get other ones, and a moved agent
   that arrives later has fewer calls before the horizon. So the two files
   are compared as wholes, by `session_ref`, and never agent by agent.
   The id of a file with an option of rules 12 to 14 has `r<5 hex>` after
   the horizon parts: a hash of these options. `source.name` has them in
   clear.
15. A check file. With `--quiet-s Q` (and rule 12, and a horizon above Q),
   no tool command ends in the last Q seconds before the horizon, and no
   session ends before the horizon. A session keeps its calls up to the
   call whose tool is its last one that ends at or before the horizon
   minus Q, on the file's own clock (`sched_ms` plus the tool's `ms`; a
   tool that runs a guest operation counts as `real_op_floor_ms` long or
   longer). Every later call and tool is cut, and so is a tool of `end`,
   which has no call after it. A session with no such tool is not a
   candidate. The pause of `end` is not the trace's: `end.gap_ms` is the
   time from the end of that last tool (`sched_ms` plus `ms`) to the
   horizon. A model server can answer faster than the trace's `llm_ms`, so
   a pause counted from the last call's end on the file's clock could end
   before the horizon. With `--min-guest-commands K` (and rule 12), a
   session is a candidate only if K or more of its tools in the file run
   a guest operation (an `op` that is not `sleep`). No `op` and no time
   of a kept step is changed. Both options are in the id's `r<5 hex>`.
16. Draws apart and the short id. Only the manifest builder (`fleets.py`)
   sets these two. `apart` names the earlier lines of the file's group of
   draws (`<group>:<n>/<seed>,...`): the builder takes their sessions out
   of the pool before this draw, so the files of one group share no
   session. The text is in `source.name` and in the id's `r<5 hex>`.
   `short_id` gives the id `ghcp-n<N>-s<seed>-<MMDD>T<HHMM>[h<horizon_s>]
   [t<x>]q<5 hex>[-mark]`: the hex is a hash of the whole long form of
   the id, so two files that differ in content never share one. It is for
   a file whose long id is above 48 characters.
17. The token unit. `chars_per_token` is how many characters of filler
   text the replay sends for one token of the file. The server counts its
   own tokens: of the filler text (`tok` and six hex digits a word) it
   makes one token from about 1.56 characters. With 4 characters a token
   a prompt of the file's largest size would be about 2.56 times the
   context limit in the server's tokens, and the server would refuse it.
   A value other than 4 is in the id in clear, as `t<x>` after the
   horizon parts (`t1.52`), also in the short form. No count, token
   number or time of the file depends on it.

The file holds no clock time of its making and no value of the host, so
the same sessions, seed and parameters give the same bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

from .fleet_check import AFTER_IDLE_MS, NO_CLASS_KEY, WORKLOAD_RE, after_idle, check_fleet, sched_steps
from .trace_io import (
    CLI_ERRORS, Event, TraceError, cli_error_text, format_ts, iter_file, iter_sessions, parse_ts_ms,
    session_events, shard_paths, unique_sessions,
)

SOURCE_NAME = (
    "GitHub Copilot Coding Agent Traces 2026 "
    "(Azure/AzurePublicDataset, release ghcp-coding-agent-2026)"
)
SOURCE_LICENCE = "CC-BY-4.0"
TOOL_OP_MODES = ("class", "sleep")
PROMPT_RULES = ("cap", "scale")
# Rule 14: the instants of a burst file, and the time after an instant in
# which its commands lie.
BURST_INSTANTS = 3
BURST_SPREAD_MS = 100.0
# The first sessions of a file, in arrival order, keep their arrivals in a
# burst file, and no moved session arrives before them. A run can send the
# first agents of a file to another model server, so these stay as they are.
BURST_FIRST_KEPT = 48


@dataclass(frozen=True)
class ReplayParams:
    max_context_tokens: int = 28672  # --max-model-len of every run script
    chars_per_token: float = 4.0
    max_output_tokens: int = 4096
    prompt_rule: str = "cap"
    idle_compression: float = 1.0
    horizon_ms: float | None = None
    # "class": a tool of at least real_op_floor_ms runs the sandbox operation
    # of its class. Shorter tools, and every tool with "sleep", only hold the
    # sandbox for the trace's duration.
    tool_ops: str = "class"
    # 2000 ms is above the p95 of the real pytest operation in the two-turn
    # ramp of results/real_agent_stress.csv (1526.9 to 2063.2 ms), so a real
    # operation rarely runs longer than the trace's tool did.
    real_op_floor_ms: float = 2000.0
    # No memory data in the trace. 185 MiB is the baseline in the contract's
    # example file.
    target_rss_mb: float = 185.0
    reading: str = "end"
    # Selection only: take a session only if every call of the whole session
    # fits the context limit and the output limit, so that nothing is cut.
    fit: bool = False
    # The day folders that were read (sorted), or None for `--sessions` files.
    dates: tuple[str, ...] | None = None
    # Mark each call whose `llm_ms` is above the horizon with
    # `llm_over_horizon`, and write the horizon into `scaling.horizon_ms`.
    # For a run against a stand-in server, which waits `llm_ms`. Off by
    # default: a real model server does not use `llm_ms`.
    mark_over_horizon: bool = False
    # A short twin: the pool and the draw are those of the file with this
    # (longer) horizon, and the file is cut at `horizon_ms`. So the twin has
    # the sessions of the long file and differs from it only in the cut.
    draw_horizon_ms: float | None = None
    # Twin M: every agent keeps its first m calls (all of them if it has
    # fewer). The pool, the draw and the horizon are those of the file
    # without this option, so the twin holds the same sessions.
    first_calls: int | None = None
    # Rule 12: write `sched_ms` and `idle_before_ms` on each tool command,
    # and run the operation of its class for a tool command after idle.
    sched: bool = False
    # Rule 13. Selection only: a session lasts this long or longer in the trace.
    min_session_ms: float | None = None
    # Rule 13: the starts of the whole window lie in the first `pack_ms`.
    pack_ms: float | None = None
    # Rule 14: this many sessions return within BURST_SPREAD_MS of each instant.
    burst: int | None = None
    # Rule 15: no tool command ends in the last `quiet_ms` before the horizon,
    # and every session idles to the horizon.
    quiet_ms: float | None = None
    # Rule 15. Selection only: this many tools of a session, or more, run a
    # guest operation in the file.
    min_guest_commands: int | None = None
    # Rule 16, set by the manifest builder (fleets.py, the word `apart=`).
    # Selection only: the draws whose sessions this file's draw does not
    # take, as `<group>:<n>/<seed>,...` (the earlier lines of its group).
    apart: str | None = None
    # Rule 16: the short form of the id (fleets.py, the word `short`).
    short_id: bool = False

    def validate(self) -> None:
        if self.apart is not None and (not isinstance(self.apart, str) or not self.apart):
            raise ValueError("apart must be a text that names the earlier draws")
        for key in ("min_session_ms", "pack_ms", "quiet_ms"):
            value = getattr(self, key)
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError(f"{key} must be a finite number above 0")
        if self.quiet_ms is not None:
            if not self.sched or self.horizon_ms is None or not self.quiet_ms < self.horizon_ms:
                raise ValueError("a quiet time needs fixed command times and a horizon above it")
            if self.burst is not None or self.draw_horizon_ms is not None or self.first_calls is not None:
                raise ValueError("a quiet time does not go with a burst, a draw horizon or first_calls")
        if self.min_guest_commands is not None:
            k = self.min_guest_commands
            if isinstance(k, bool) or not isinstance(k, int) or k < 1:
                raise ValueError("min_guest_commands must be a whole number, 1 or more")
            if not self.sched:
                raise ValueError("min_guest_commands needs fixed command times")
        if self.burst is not None:
            if isinstance(self.burst, bool) or not isinstance(self.burst, int) or self.burst < 1:
                raise ValueError("burst must be a whole number, 1 or more")
            if not self.sched or self.pack_ms is None or self.horizon_ms is None or not self.pack_ms < self.horizon_ms:
                raise ValueError("a burst file needs fixed command times, packed starts and a horizon above them")
        if self.first_calls is not None and (isinstance(self.first_calls, bool) or not isinstance(self.first_calls, int)
                                             or self.first_calls < 1):
            raise ValueError("first_calls must be a whole number, 1 or more")
        if self.draw_horizon_ms is not None:
            if not (math.isfinite(self.draw_horizon_ms) and self.draw_horizon_ms > 0):
                raise ValueError("draw_horizon_ms must be a finite number above 0")
            if self.horizon_ms is None or not self.horizon_ms < self.draw_horizon_ms:
                raise ValueError("a twin's horizon must be below its draw horizon; "
                                 "with the same horizon it is the long file itself")
        if self.mark_over_horizon and self.horizon_ms is None:
            raise ValueError("mark_over_horizon needs a horizon: a call is marked when it is longer than the horizon")
        if not 1 <= self.max_output_tokens < self.max_context_tokens:
            raise ValueError("max_output_tokens must be 1 or more and below max_context_tokens")
        # Every number that goes into the file or into a rule must be finite.
        if not (math.isfinite(self.chars_per_token) and self.chars_per_token > 0):
            raise ValueError("chars_per_token must be a finite number above 0")
        if not (math.isfinite(self.target_rss_mb) and self.target_rss_mb > 0):
            raise ValueError("target_rss_mb must be a finite number above 0")
        if not (math.isfinite(self.real_op_floor_ms) and self.real_op_floor_ms >= 0):
            raise ValueError("real_op_floor_ms must be a finite number, 0 or more")
        if not math.isfinite(self.idle_compression) or self.idle_compression <= 0:
            raise ValueError("idle_compression must be a finite number above 0")
        if self.horizon_ms is not None and not (math.isfinite(self.horizon_ms) and self.horizon_ms > 0):
            raise ValueError("horizon_ms must be a finite number above 0")
        if self.tool_ops not in TOOL_OP_MODES:
            raise ValueError(f"tool_ops must be one of {TOOL_OP_MODES}")
        if self.prompt_rule not in PROMPT_RULES:
            raise ValueError(f"prompt_rule must be one of {PROMPT_RULES}")


def tool_class(name: str) -> str:
    """`exec` (runs a command), `read` (reads or searches) or `other`."""
    if name.startswith("run_"):
        return "exec"
    if name.startswith(("get_", "read_", "find_")) or name.endswith("_search"):
        return "read"
    return "other"


def class_op(names: Iterable[str]) -> str:
    """The sandbox operation of a tool's names: by their classes, or `sleep` when no name has one."""
    classes = {tool_class(n) for n in names}
    if "exec" in classes and "read" in classes:
        return "patch_and_test+analyze"
    if "exec" in classes:
        return "patch_and_test"
    if "read" in classes:
        return "analyze"
    return "sleep"


def merge_tool(batches: list[Event], params: ReplayParams) -> dict | None:
    """Rule 3: one `tool` object for the batches in front of one call."""
    if not batches:
        return None
    names: list[str] = []
    for b in batches:
        for name in b.names:
            if name not in names:
                names.append(name)
    ms = sum(b.duration_ms for b in batches)
    op = "sleep" if params.tool_ops == "sleep" or ms < params.real_op_floor_ms else class_op(names)
    return {
        "name": "+".join(names),
        "op": op,
        "ms": round(ms, 3),
        "n_calls": sum(len(b.names) for b in batches),
    }


def session_to_agent(session: dict, params: ReplayParams, arrival_ms: float = 0.0) -> tuple[dict, dict]:
    """Rules 1 to 5 for one session.

    Returns ({"calls": [...], "end": {...}}, info). `info` counts what the
    rules changed. Raises TraceError when no call can be replayed.
    """
    events = session_events(session, params.reading)
    factor = params.idle_compression
    horizon = params.horizon_ms
    keep_first_call = params.draw_horizon_ms is not None  # a short twin, rule 10
    scale = 1.0
    usable = [e for e in events if e.kind == "llm" and e.usable]
    if params.prompt_rule == "scale" and usable:
        max_output = max(min(max(e.completion, 1), params.max_output_tokens) for e in usable)
        scale = min(1.0, (params.max_context_tokens - max_output) / max(e.prompt for e in usable))
    info = {
        "calls": 0, "capped_calls": 0, "cached_clamped_calls": 0, "calls_not_replayed": 0,
        "merged_tools": 0, "merged_batches": 0, "truncated": 0, "cut_events": 0,
        "overlap_ms": 0.0, "idle_between_turns_trace_ms": 0.0, "idle_in_turn_ms": 0.0,
        "marked_calls": 0, "agents_cut_by_first_calls": 0,
    }
    calls: list[dict] = []
    class_ops: list[str] = []  # rule 12: the operation of the class of each call's tool
    cursor: float | None = None  # end of the latest event so far
    prev_turn = -1
    crossed = False  # a turn started since the last replayed call
    prev_prompt = 0
    pre = post = 0.0  # idle before the pending tool, and after it
    pending: list[Event] = []
    clock = 0.0  # session time on the run clock, without the arrival
    tail = 0.0  # idle up to the horizon after a cut

    for idx, ev in enumerate(events):
        if cursor is None:
            raw_idle, busy = 0.0, ev.duration_ms
        else:
            raw_idle = max(0.0, ev.start_ms - cursor)
            busy = max(0.0, ev.end_ms - max(ev.start_ms, cursor))
            info["overlap_ms"] += ev.duration_ms - busy
        between_turns = cursor is not None and (
            ev.turn != prev_turn or (ev.kind == "llm" and ev.initiator == "user")
        )
        idle = raw_idle / factor if between_turns else raw_idle
        crossed = crossed or between_turns
        start_clock = arrival_ms + clock + idle
        # Rule 10: in a short twin an agent keeps its first call, also when
        # that call starts after the horizon. So no cut is made before it.
        before_first_call = keep_first_call and not calls
        if horizon is not None and start_clock >= horizon and not before_first_call:
            info["truncated"] = 1
            info["cut_events"] = len(events) - idx
            tail = max(0.0, horizon - arrival_ms - clock)
            break
        info["idle_between_turns_trace_ms" if between_turns else "idle_in_turn_ms"] += raw_idle
        clock += idle + busy

        if ev.kind == "tool":
            pre += post + idle
            post = 0.0
            if horizon is not None and start_clock + busy > horizon and not before_first_call:
                # The tool is still running at the horizon: it ends there.
                pending.append(replace(ev, end_ms=ev.end_ms - (start_clock + busy - horizon)))
                info["truncated"] = 1
                info["cut_events"] = len(events) - idx - 1
                break
            pending.append(ev)
        else:
            if pending:
                post += idle
            else:
                pre += idle
            if ev.usable and params.first_calls is not None and len(calls) >= params.first_calls:
                # Rule 11: the agent keeps its first m calls. This call would be
                # one more, so the agent ends after its m-th call. The tools
                # and the idle time in front of this call go with it.
                info["truncated"] = 1
                info["cut_events"] = len(events) - idx
                info["agents_cut_by_first_calls"] = 1
                pending = []
                pre = post = 0.0
                break
            if ev.usable:
                output = min(max(ev.completion, 1), params.max_output_tokens)
                trace_cached = min(ev.cached, ev.prompt)
                if params.prompt_rule == "scale":
                    prompt = max(1, int(ev.prompt * scale))
                    cached = min(prev_prompt, prompt, int(trace_cached * scale)) if calls else 0
                else:
                    prompt = min(ev.prompt, params.max_context_tokens - output)
                    cached = min(prev_prompt, max(0, prompt - (ev.prompt - trace_cached))) if calls else 0
                class_ops.append(class_op(n for b in pending for n in b.names))
                calls.append({
                    "initiator": "user" if (crossed or not calls) else "agent",
                    "gap_ms": round(pre, 3),
                    "tool": merge_tool(pending, params),
                    "gap_after_tool_ms": round(post, 3),
                    "prompt_tokens": prompt,
                    "cached_tokens": cached,
                    "output_tokens": output,
                    # The trace's own time of this call, from its submit to the
                    # end of its answer. It is not scaled by any factor. The
                    # trace holds no time to the first token, so `llm_ttft_ms`
                    # is never written.
                    "llm_ms": round(ev.duration_ms, 6),
                })
                # Rule 9: a call that is longer than the whole run. The file
                # keeps the trace's time, and the call gets a mark.
                if params.mark_over_horizon and horizon is not None and calls[-1]["llm_ms"] > horizon:
                    calls[-1]["llm_over_horizon"] = True
                    info["marked_calls"] += 1
                info["capped_calls"] += prompt != ev.prompt or output < ev.completion
                info["cached_clamped_calls"] += cached != ev.cached
                if len(pending) > 1:
                    info["merged_tools"] += 1
                    info["merged_batches"] += len(pending)
                prev_prompt = prompt
                crossed = False
                pre = post = 0.0
                pending = []
            else:
                info["calls_not_replayed"] += 1
                if params.sched:
                    # Rule 12: the time of a call that is not replayed stays on
                    # the file's clock, as a pause in front of the next step.
                    if pending:
                        post += busy
                    else:
                        pre += busy
        cursor = ev.end_ms if cursor is None else max(cursor, ev.end_ms)
        prev_turn = ev.turn

    if not calls:
        raise TraceError("the session has no LLM call that can be replayed")
    if len(pending) > 1:
        info["merged_tools"] += 1
        info["merged_batches"] += len(pending)
    info["calls"] = len(calls)
    # The harness runs end.tool first and then sleeps end.gap_ms.
    end = {"tool": merge_tool(pending, params), "gap_ms": round(pre + post + tail, 3)}
    if params.sched:
        class_ops.append(class_op(n for b in pending for n in b.names))
        info["tools_made_real"] = _add_sched(calls, end, class_ops, arrival_ms, round(pre, 3), params)
    if params.quiet_ms is not None:
        return _quiet(session, params, arrival_ms, calls)
    return {"calls": calls, "end": end}, info


def guest_commands(body: dict) -> int:
    """The tools of an agent that run a guest operation: every tool whose `op` is not `sleep`."""
    return sum(1 for step in body["calls"] + [body["end"]] if step["tool"] is not None and step["tool"]["op"] != "sleep")


def _quiet(session: dict, params: ReplayParams, arrival_ms: float, calls: list[dict]) -> tuple[dict, dict]:
    """Rule 15: cut the agent after the call of its last tool that ends before the quiet time.

    `calls` are the agent's calls with the horizon's cut and their fixed
    times. The agent is made again with its first calls only, so `info`
    counts the kept calls. Raises TraceError when no tool ends in time.
    """
    line = params.horizon_ms - params.quiet_ms
    last = tool_end = None
    for k, call in enumerate(calls):
        tool = call["tool"]
        if tool is None:
            continue
        # A guest operation can take longer than a short tool of the trace did.
        if call["sched_ms"] + (tool["ms"] if tool["op"] == "sleep" else max(tool["ms"], params.real_op_floor_ms)) > line:
            break  # the tools of an agent run one after the other: the first one past the line cuts the agent
        last, tool_end = k, call["sched_ms"] + tool["ms"]
    if last is None:
        raise TraceError("the session has no tool command that ends before the quiet time")
    body, info = session_to_agent(session, replace(params, quiet_ms=None, first_calls=last + 1), arrival_ms)
    info["agents_cut_by_first_calls"] = 0  # the cut is this rule's, not rule 11's
    # The agent idles from its last tool's end to the horizon, whatever time its last call takes in a run.
    body["end"] = {"tool": None, "gap_ms": round(params.horizon_ms - tool_end, 3)}
    return body, info


def _add_sched(calls: list[dict], end: dict, class_ops: list[str], arrival_ms: float, end_pre_ms: float,
               params: ReplayParams) -> int:
    """Rule 12: `sched_ms` and `idle_before_ms` of each tool command, by the file's own times.

    `end_pre_ms` is the pause in front of the tool of `end`. `end.gap_ms`
    holds it together with the pause after that tool, so it comes from the
    caller.

    Returns the number of tools after idle that changed from a sleep to a
    real operation: that of their class, or `analyze` with the mark
    `no_class` for a tool whose names have no class.
    """
    made_real = 0
    clock = last_tool_end = round(arrival_ms, 3)  # the file's `arrival_ms`
    for step, op in zip(calls + [end], class_ops, strict=True):
        clock += end_pre_ms if step is end else step["gap_ms"]
        tool = step["tool"]
        if tool is not None:
            step["sched_ms"] = round(clock, 3)
            step["idle_before_ms"] = round(clock - last_tool_end, 3)
            after_idle = step["idle_before_ms"] >= AFTER_IDLE_MS
            if after_idle and params.tool_ops == "class" and tool["op"] == "sleep":
                tool["op"] = "analyze" if op == "sleep" else op
                if op == "sleep":
                    tool[NO_CLASS_KEY] = True
                made_real += 1
            clock += tool["ms"]
            last_tool_end = clock
        if step is not end:
            clock += step["gap_after_tool_ms"] + step["llm_ms"]
    return made_real


def session_start_ms(session: dict, reading: str = "end") -> float:
    events = session_events(session, reading)
    if not events:
        raise TraceError("the session has no event")
    return events[0].start_ms


def select_sessions(
    sessions: Iterable[dict],
    window_start_ms: float,
    window_ms: float,
    n: int,
    seed: int,
    params: ReplayParams,
) -> list[tuple[float, dict]]:
    """Rule 6. Returns (arrival_ms, session) in arrival order."""
    return sample_candidates(window_candidates(sessions, window_start_ms, window_ms, params), n, seed)


def window_candidates(
    sessions: Iterable[dict], window_start_ms: float, window_ms: float, params: ReplayParams,
    tally: dict[str, int] | None = None,
) -> dict[str, tuple[float, dict]]:
    """The pool of rule 6: session id -> (arrival_ms, session).

    A candidate starts inside the window and gives at least one call. With
    `params.fit`, no call of the whole session (also past the horizon) may
    need a cut, so a fleet of such sessions has 0 capped calls. Rule 13:
    with `params.min_session_ms` a candidate lasts that long, and with
    `params.pack_ms` its arrival is packed. `tally`, if given, counts the
    sessions of the window that give a call (`window_sessions`) and those
    of them that are long enough (`long_sessions`).
    """
    candidates: dict[str, tuple[float, dict]] = {}
    # The whole session, for `fit`: no horizon and no twin cut.
    whole = replace(params, horizon_ms=None, draw_horizon_ms=None, first_calls=None, quiet_ms=None)
    # A short twin (rule 10) takes its pool with the horizon of the file that
    # it is a twin of, so both files hold the same sessions.
    draw = params if params.draw_horizon_ms is None else replace(
        params, horizon_ms=params.draw_horizon_ms, draw_horizon_ms=None)
    for session in unique_sessions(sessions):  # an id that comes twice stops the run
        try:
            arrival = session_start_ms(session, params.reading) - window_start_ms
            if not 0.0 <= arrival < window_ms:
                continue
            if params.pack_ms is not None:
                arrival = arrival * params.pack_ms / window_ms
            if tally is not None or params.min_session_ms is not None:
                events = session_events(session, params.reading)
                if not any(e.kind == "llm" and e.usable for e in events):
                    continue  # no call can be replayed
                long_enough = (params.min_session_ms is None
                               or max(e.end_ms for e in events) - events[0].start_ms >= params.min_session_ms)
                if tally is not None:
                    tally["window_sessions"] = tally.get("window_sessions", 0) + 1
                    tally["long_sessions"] = tally.get("long_sessions", 0) + long_enough
                if not long_enough:
                    continue
            body, _ = session_to_agent(session, draw, arrival)
            if params.min_guest_commands is not None and guest_commands(body) < params.min_guest_commands:
                continue  # rule 15: too few tools of the agent run a guest operation
            if params.fit and session_to_agent(session, whole, arrival)[1]["capped_calls"] > 0:
                continue
        except TraceError:
            continue
        candidates[str(session["session_id"])] = (arrival, session)
    return candidates


def sample_candidates(candidates: dict[str, tuple[float, dict]], n: int, seed: int) -> list[tuple[float, dict]]:
    """Draw `n` sessions of the pool with the selection seed. Returns them in arrival order."""
    if len(candidates) < n:
        raise ValueError(f"the window holds {len(candidates)} usable sessions, fewer than n={n}")
    chosen = random.Random(f"{seed}:trace-select").sample(sorted(candidates), n)
    return sorted((candidates[sid] for sid in chosen), key=lambda c: (c[0], c[1]["session_id"]))


def burst_instants(params: ReplayParams) -> tuple[float, ...]:
    """Rule 14: the instants of a burst file in ms, at 1/4, 1/2 and 3/4 of the time from the packed starts' end to the horizon."""
    span = params.horizon_ms - params.pack_ms
    return tuple(params.pack_ms + span * k / (BURST_INSTANTS + 1) for k in range(1, BURST_INSTANTS + 1))


def _in_burst(step: dict, instant: float) -> bool:
    return step["idle_before_ms"] >= AFTER_IDLE_MS and instant <= step["sched_ms"] < instant + BURST_SPREAD_MS


def _burst_hits(session: dict, arrival_ms: float, params: ReplayParams) -> set[float]:
    """The instants at which this session, with this arrival, has a tool command after idle in the file."""
    try:  # the file's own cut at the horizon decides
        body, _ = session_to_agent(session, params, arrival_ms)
    except TraceError:
        return set()
    steps = [s for s in body["calls"] + [body["end"]] if "sched_ms" in s]
    return {t for t in burst_instants(params) if any(_in_burst(s, t) for s in steps)}


def _burst_arrival(session: dict, instant: float, offset_ms: float, after_ms: float, params: ReplayParams) -> float | None:
    """The arrival, above `after_ms`, with which this session returns at the instant and at no other, or None."""
    whole = replace(params, horizon_ms=None, draw_horizon_ms=None, first_calls=None, burst=None)
    body, _ = session_to_agent(session, whole, 0.0)  # with arrival 0, `sched_ms` is the time since the session's start
    for step in body["calls"] + [body["end"]]:
        if step.get("idle_before_ms", 0.0) < AFTER_IDLE_MS:
            continue
        arrival = round(instant + offset_ms - step["sched_ms"], 3)
        if after_ms < arrival < params.pack_ms and _burst_hits(session, arrival, params) == {instant}:
            return arrival
    return None


def place_bursts(selected: list[tuple[float, dict]], params: ReplayParams, seed: int) -> list[tuple[float, dict]]:
    """Rule 14: move the arrival of up to 3 x B of the selected sessions, so that B of them return at each instant."""
    if len(selected) <= BURST_FIRST_KEPT:
        raise ValueError(f"a burst file needs more than {BURST_FIRST_KEPT} sessions: the first {BURST_FIRST_KEPT} keep their arrivals")
    rng = random.Random(f"{seed}:trace-burst")
    order = list(range(BURST_FIRST_KEPT, len(selected)))
    rng.shuffle(order)
    after_ms = selected[BURST_FIRST_KEPT - 1][0]  # no moved session arrives before the last kept one
    # A session that returns at an instant with its own arrival counts for that
    # instant and is not moved. The first sessions count too: an instant with
    # more than B sessions stops the run.
    own = {idx: _burst_hits(selected[idx][1], selected[idx][0], params) for idx in range(len(selected))}
    moved: dict[int, float] = {}
    for instant in burst_instants(params):
        found = sum(1 for hits in own.values() if instant in hits)
        if found > params.burst:
            raise ValueError(f"{found} sessions return {instant / 1000.0:g} s after the start with their own "
                             f"arrivals, more than the burst of {params.burst}")
        for idx in order:
            if found >= params.burst:
                break
            if own[idx] or idx in moved:
                continue
            arrival = _burst_arrival(selected[idx][1], instant, rng.uniform(5.0, BURST_SPREAD_MS - 5.0), after_ms, params)
            if arrival is not None:
                moved[idx] = arrival
                found += 1
        if found != params.burst:
            raise ValueError(f"a burst of {params.burst} needs that many sessions with a tool command after idle that "
                             f"can lie {instant / 1000.0:g} s after the start; the file has {found}")
    out = [(moved.get(idx, arrival), session) for idx, (arrival, session) in enumerate(selected)]
    return sorted(out, key=lambda c: (c[0], c[1]["session_id"]))


def build_fleet(
    selected: list[tuple[float, dict]],
    params: ReplayParams,
    seed: int,
    workload_id: str,
    window_start_ms: float,
    window_ms: float | None,
) -> tuple[dict, dict]:
    """The fleet file as a dict, and the summed `info` of its agents."""
    params.validate()
    agents = []
    total: dict[str, float] = {}
    for idx, (arrival, session) in enumerate(selected):
        try:
            body, info = session_to_agent(session, params, arrival)
        except TraceError as exc:
            if params.draw_horizon_ms is None:
                raise
            # A twin keeps the sessions of its long file. A session with no
            # call before the short horizon cannot be an agent (an agent
            # needs one call), so this horizon is too short for the fleet.
            raise ValueError(
                f"session {session['session_id']} has no call before the horizon of "
                f"{params.horizon_ms / 1000.0:g} s; a twin keeps every session of its long file"
            ) from exc
        for key, value in info.items():
            total[key] = total.get(key, 0) + value
        agents.append({
            "agent_id": f"t{idx:04d}",
            "numeric_id": idx + 1,
            "tier": "trace",
            "session_ref": str(session["session_id"]),
            "prompt_content": "filler",
            "repo_idx": idx,
            "target_rss_mb": params.target_rss_mb,
            "arrival_ms": round(arrival, 3),
            "calls": body["calls"],
            "end": body["end"],
        })
    settings = [
        f"window_start={format_ts(window_start_ms)}",
        f"window_s={'none' if window_ms is None else format(window_ms / 1000.0, 'g')}",
        f"horizon_s={'none' if params.horizon_ms is None else format(params.horizon_ms / 1000.0, 'g')}",
        f"timestamps=event_{params.reading}",
        f"max_output_tokens={params.max_output_tokens}",
        f"tool_ops={params.tool_ops}",
        f"real_op_floor_ms={params.real_op_floor_ms:g}",
    ]
    if params.fit:
        settings.append("sessions=fit")
    if params.mark_over_horizon:
        settings.append("calls_over_horizon=marked")
    if params.draw_horizon_ms is not None:
        settings.append(f"draw_horizon_s={params.draw_horizon_ms / 1000.0:g}")
    if params.first_calls is not None:
        settings.append(f"first_calls={params.first_calls}")
    settings.extend(return_settings(params))  # rules 12 to 14
    # The days read are named when they are not the standard two days (the
    # day of the window's start and the day after it). The id's hash part
    # holds them too.
    settings.extend(s for s in other_settings(params, window_start_ms) if s.startswith("dates="))
    fleet = {
        "schema": "copack-fleet/1",
        "workload_id": workload_id,
        "seed": seed,
        "source": {
            "kind": "trace",
            "name": SOURCE_NAME + "; " + "; ".join(settings),
            "licence": SOURCE_LICENCE,
        },
        "scaling": {
            "max_context_tokens": params.max_context_tokens,
            "chars_per_token": params.chars_per_token,
            "prompt_rule": params.prompt_rule,
            "idle_compression": params.idle_compression,
            "capped_calls": int(total.get("capped_calls", 0)),
            "cached_clamped_calls": int(total.get("cached_clamped_calls", 0)),
        },
        "agents": agents,
    }
    if params.mark_over_horizon:
        # The horizon that the marks refer to, as a number that a program can read.
        fleet["scaling"]["horizon_ms"] = params.horizon_ms
    check_fleet(fleet)
    return fleet, total


def return_counts(fleet: dict, params: ReplayParams, tally: dict[str, int] | None = None) -> dict:
    """What a build prints for a file of rules 12 to 14. A file without them gives {}.

    `after_idle`: the tool commands after idle of the whole file, and
    `after_idle_real` those of them that run a real operation. `measured`
    and `measured_real`: the same for the commands whose `sched_ms` is at
    or after the end of the packed starts and before the horizon, and
    `measured_no_class` those of `measured_real` whose tool has the mark
    `no_class`. `at_instants`: for each instant of a burst file, the tool
    commands after idle in its BURST_SPREAD_MS.
    """
    out: dict = {}
    if params.sched:
        steps = sched_steps(fleet)
        start = params.pack_ms or 0.0
        end = math.inf if params.horizon_ms is None else params.horizon_ms
        out["sched_commands"] = len(steps)
        out["after_idle"], out["after_idle_real"], _ = after_idle(steps)
        out["measured"], out["measured_real"], out["measured_no_class"] = after_idle(steps, start, end)
        if params.burst is not None:
            out["at_instants"] = [after_idle(steps, t, t + BURST_SPREAD_MS)[0] for t in burst_instants(params)]
    if tally is not None and params.min_session_ms is not None:
        out["window_sessions"], out["long_sessions"] = tally.get("window_sessions", 0), tally.get("long_sessions", 0)
    return out


def fleet_bytes(fleet: dict) -> bytes:
    """The one way a fleet file is written, so equal fleets give equal bytes."""
    # allow_nan=False: the file is strict JSON, so NaN or Infinity stop the run here.
    return (json.dumps(fleet, indent=1, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def longest_tool_ms(fleet: dict) -> float:
    """The longest tool `ms` of a fleet file, 0.0 if it has no timed tool."""
    tools = [c["tool"] for a in fleet["agents"] for c in a["calls"]] + [a["end"]["tool"] for a in fleet["agents"]]
    return max((t["ms"] for t in tools if t and t["ms"] is not None), default=0.0)


def workload_sha(data: bytes) -> str:
    """The `workload_sha` column of a results row for this file."""
    return hashlib.sha256(data).hexdigest()[:16]


def default_workload_id(n: int, seed: int, window_start_ms: float, window_ms: float | None, params: ReplayParams,
                        session_ids: list[str] | None = None) -> str:
    def num(x: float, what: str) -> str:  # 1000000, not 1e+06: `+` is not in the contract's pattern
        text = str(int(x)) if float(x).is_integer() else f"{x:g}"
        # The id part must read back as the number, or two numbers would share one id.
        if not math.isclose(float(text), x, rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(f"the id cannot hold the {what} {x!r}: give a number with at most 6 significant digits")
        return text

    # The window's start to the second. A whole minute of 2026 keeps the short
    # form `<MMDD>T<HHMM>`. Seconds are written when they are not 0, and the
    # year when it is not 2026.
    stamp = format_ts(window_start_ms)  # 2026-06-01T14:00:00Z
    if window_ms is not None and window_start_ms != math.floor(window_start_ms / 1000.0) * 1000.0:
        raise ValueError("window_start must be a whole second: the id holds the window to the second")
    variant = f"{'' if stamp[0:4] == '2026' else stamp[0:4]}{stamp[5:7]}{stamp[8:10]}T{stamp[11:13]}{stamp[14:16]}"
    if stamp[17:19] != "00":
        variant += stamp[17:19]
    clear = variant  # rule 16: the short form keeps the window's start in clear
    if window_ms is not None:
        variant += f"w{num(window_ms / 1000.0, 'window in seconds')}"
    variant += f"f{num(params.idle_compression, 'idle factor')}"
    if params.horizon_ms is not None:
        variant += f"h{num(params.horizon_ms / 1000.0, 'horizon in seconds')}"
    if params.draw_horizon_ms is not None:  # a short twin: `d` and the horizon of its long file
        variant += f"d{num(params.draw_horizon_ms / 1000.0, 'draw horizon in seconds')}"
    if params.first_calls is not None:  # twin M: `m` and the number of calls that each agent keeps
        variant += f"m{params.first_calls}"
    if return_settings(params):
        # Rules 12 to 14: one short hash for these options. The id has 48
        # characters at most, and `source.name` states the options in clear.
        variant += "r" + hashlib.sha256(";".join(return_settings(params)).encode("utf-8")).hexdigest()[:5]
    # Every option that changes the content is in the id, so two files that
    # differ in content never share one. The experiment's factors are in
    # clear: the token unit (if it is not 4 characters a token), the context
    # limit (if it is not 28,672), `-fit` and `-scale`.
    unit = ""
    if params.chars_per_token != DEFAULT_CHARS_PER_TOKEN:
        unit = f"t{num(params.chars_per_token, 'chars per token')}"
        variant += unit
    if params.max_context_tokens != DEFAULT_CONTEXT_TOKENS:
        ctx = params.max_context_tokens
        variant += f"c{ctx // 1024}k" if ctx % 1024 == 0 else f"c{ctx}"
    if params.fit:
        variant += "-fit"
    if params.prompt_rule != "cap":
        variant += f"-{params.prompt_rule}"
    if params.mark_over_horizon:
        variant += "-mark"
    # The other options are rare. Each one that is not at its default goes
    # into one short hash, and the file's `source.name` states them in clear.
    other = other_settings(params, window_start_ms)
    if session_ids is not None:
        # No window names the sessions, so their ids are part of the content.
        # Their start can be a part of a second, so the hash holds it in full.
        other.append("sessions=" + ",".join(sorted(session_ids)))
        other.append(f"window_start_ms={window_start_ms!r}")
    if other:
        variant += "-x" + hashlib.sha256(";".join(other).encode("utf-8")).hexdigest()[:6]
    if params.short_id:
        # Rule 16: the window's start, the horizon and the token unit in
        # clear, then `q` and one hash of the whole long form, and `-mark`.
        if params.horizon_ms is not None:
            clear += f"h{num(params.horizon_ms / 1000.0, 'horizon in seconds')}"
        clear += unit + "q" + hashlib.sha256(variant.encode("utf-8")).hexdigest()[:5]
        variant = clear + ("-mark" if params.mark_over_horizon else "")
    # `-n<N>-s<seed>` stays first: the analysis removes exactly these two parts to name a cell.
    return f"ghcp-n{n}-s{seed}-{variant}"


DEFAULT_CONTEXT_TOKENS = 28672
DEFAULT_CHARS_PER_TOKEN = 4.0  # the value with no option; a file with it has no `t<x>` in its id


def return_settings(params: ReplayParams) -> list[str]:
    """The options of rules 12 to 14 that are set, as `key=value`. A file without them has none."""
    out = []
    if params.sched:
        out.append(f"sched_ms=file_clock; after_idle_ms={AFTER_IDLE_MS!r}")
    if params.min_session_ms is not None:
        out.append(f"min_session_ms={params.min_session_ms!r}")
    if params.pack_ms is not None:
        out.append(f"pack_starts_ms={params.pack_ms!r}")
    if params.burst is not None:
        at = "+".join(repr(t) for t in burst_instants(params))
        out.append(f"burst={params.burst}; burst_at_ms={at}; burst_spread_ms={BURST_SPREAD_MS!r}")
    if params.quiet_ms is not None:
        out.append(f"quiet_ms={params.quiet_ms!r}")
    if params.min_guest_commands is not None:
        out.append(f"min_guest_commands={params.min_guest_commands}")
    if params.apart is not None:  # rule 16
        out.append(f"apart={params.apart}")
    return out


def other_settings(params: ReplayParams, window_start_ms: float) -> list[str]:
    """The options outside the id's clear part that are not at their default, as `key=value`."""
    default = ReplayParams()
    out = []
    # chars_per_token is not here: it has its own part of the id, `t<x>`.
    for key in ("max_output_tokens", "tool_ops", "real_op_floor_ms", "target_rss_mb", "reading"):
        if getattr(params, key) != getattr(default, key):
            out.append(f"{key}={getattr(params, key)!r}")
    # The standard days are the day of the window's start and the day after
    # it, which holds the sessions that end after midnight.
    standard = (format_ts(window_start_ms)[:10], format_ts(window_start_ms + 86_400_000.0)[:10])
    if params.dates is not None and tuple(params.dates) != standard:
        out.append("dates=" + "+".join(params.dates))
    return out


def _load(args: argparse.Namespace) -> Iterable[dict]:
    if args.sessions:
        for path in args.sessions:
            yield from iter_file(Path(path))
    else:
        yield from iter_sessions(Path(args.data), args.date)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Public agent trace -> fleet file (copack-fleet/1)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="folder with date=YYYY-MM-DD/shard-*.jsonl.gz")
    src.add_argument("--sessions", action="append", help="a .jsonl or .jsonl.gz file of sessions (repeatable)")
    ap.add_argument("--date", action="append", help="with --data: only this date (repeatable)")
    ap.add_argument("--window-start", help="UTC, as 2026-06-01T14:00:00Z")
    ap.add_argument("--window-s", type=float, help="sessions that start in this many seconds")
    ap.add_argument("--n", type=int, help="number of agents to sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--session-ids", help="comma list: take these sessions, no sampling")
    ap.add_argument("--idle-compression", type=float, default=1.0)
    ap.add_argument("--horizon-s", type=float, default=None)
    ap.add_argument("--max-context-tokens", type=int, default=DEFAULT_CONTEXT_TOKENS)
    ap.add_argument("--fit", action="store_true",
                    help="take only sessions whose calls all fit the context and output limits (0 capped calls)")
    ap.add_argument("--draw-horizon-s", type=float, default=None,
                    help="a short twin: draw the sessions as the file with this horizon does, then cut at --horizon-s")
    ap.add_argument("--first-calls", type=int, default=None,
                    help="twin M: every agent keeps its first m calls (all of them if it has fewer)")
    ap.add_argument("--mark-over-horizon", action="store_true",
                    help="mark each call whose llm_ms is above --horizon-s (for a run against a stand-in server)")
    ap.add_argument("--sched", action="store_true",
                    help="write sched_ms and idle_before_ms on each tool command; a tool after idle runs its class's operation")
    ap.add_argument("--min-session-s", type=float, default=None,
                    help="take only sessions that last this many seconds or more in the trace")
    ap.add_argument("--pack-starts-s", type=float, default=None,
                    help="pack the starts of the whole window into this many seconds")
    ap.add_argument("--burst", type=int, default=None,
                    help="this many sessions return within 100 ms of each of three instants "
                         "(needs --sched, --pack-starts-s and --horizon-s)")
    ap.add_argument("--quiet-s", type=float, default=None,
                    help="a check file: no tool command ends in the last seconds before the horizon, and every "
                         "session idles to the horizon (needs --sched and --horizon-s)")
    ap.add_argument("--min-guest-commands", type=int, default=None,
                    help="take only sessions with this many tools or more that run a guest operation (needs --sched)")
    ap.add_argument("--max-output-tokens", type=int, default=4096)
    ap.add_argument("--prompt-rule", choices=PROMPT_RULES, default="cap")
    ap.add_argument("--tool-ops", choices=TOOL_OP_MODES, default="class")
    ap.add_argument("--real-op-floor-ms", type=float, default=2000.0)
    ap.add_argument("--target-rss-mb", type=float, default=185.0)
    ap.add_argument("--workload-id", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    params = ReplayParams(
        max_context_tokens=args.max_context_tokens,
        max_output_tokens=args.max_output_tokens,
        prompt_rule=args.prompt_rule,
        idle_compression=args.idle_compression,
        horizon_ms=None if args.horizon_s is None else args.horizon_s * 1000.0,
        tool_ops=args.tool_ops,
        real_op_floor_ms=args.real_op_floor_ms,
        target_rss_mb=args.target_rss_mb,
        fit=args.fit,
        mark_over_horizon=args.mark_over_horizon,
        draw_horizon_ms=None if args.draw_horizon_s is None else args.draw_horizon_s * 1000.0,
        first_calls=args.first_calls,
        sched=args.sched,
        min_session_ms=None if args.min_session_s is None else args.min_session_s * 1000.0,
        pack_ms=None if args.pack_starts_s is None else args.pack_starts_s * 1000.0,
        burst=args.burst,
        quiet_ms=None if args.quiet_s is None else args.quiet_s * 1000.0,
        min_guest_commands=args.min_guest_commands,
        # The names of the day folders, from the folder listing. No data is read here.
        dates=tuple(sorted({p.parent.name[len("date="):] for p in shard_paths(Path(args.data), args.date)}))
        if args.data else None,
    )
    try:
        params.validate()
        return _run(ap, args, params)
    except CLI_ERRORS as exc:
        # A bad option, a missing folder, a broken shard line, a session id
        # that comes twice, a number out of range: one line on stderr with
        # no path of the host, exit code 2, and no file.
        ap.error(cli_error_text(exc))


def check_out_path(ap: argparse.ArgumentParser, out: str) -> None:
    """Stop now if `--out` cannot be written, before a pass over the data that takes minutes."""
    path = Path(out)
    parent = path.parent
    if not parent.is_dir():
        ap.error(f"--out: the folder '{parent.name}' does not exist")
    if path.is_dir():
        ap.error(f"--out: '{path.name}' is a folder")
    if not os.access(parent, os.W_OK):
        ap.error(f"--out: the folder '{parent.name}' cannot be written")


def _check_workload_id(ap: argparse.ArgumentParser, workload_id: str) -> None:
    if not WORKLOAD_RE.fullmatch(workload_id):
        ap.error(
            f"workload_id {workload_id!r} does not match the contract's pattern "
            "[A-Za-z0-9_.-]{1,48}; give a shorter one with --workload-id"
        )


def _run(ap: argparse.ArgumentParser, args: argparse.Namespace, params: ReplayParams) -> int:
    # Options, the output path and the id are checked before any data is
    # read: a pass over the data takes minutes.
    if args.seed < 0:
        ap.error("--seed must be 0 or more")  # the id's `-s<seed>` part holds digits only
    if args.n is not None and args.n < 1:
        ap.error("--n must be 1 or more")
    if args.window_s is not None and not (math.isfinite(args.window_s) and args.window_s > 0):
        ap.error("--window-s must be a finite number above 0")
    if args.session_ids and (params.min_session_ms or params.pack_ms or params.burst):
        ap.error("--min-session-s, --pack-starts-s and --burst select and place sessions of a window; "
                 "they do not go with --session-ids")
    if args.session_ids and params.min_guest_commands is not None:
        ap.error("--min-guest-commands selects sessions of a window; it does not go with --session-ids")
    if params.pack_ms is not None and args.window_s is not None and params.pack_ms > args.window_s * 1000.0:
        ap.error("--pack-starts-s must not be above --window-s")
    check_out_path(ap, args.out)
    if args.workload_id:
        _check_workload_id(ap, args.workload_id)
    elif not args.session_ids and args.window_start and args.window_s and args.n:
        _check_workload_id(ap, default_workload_id(
            args.n, args.seed, parse_ts_ms(args.window_start), args.window_s * 1000.0, params))

    tally: dict[str, int] | None = None
    if args.session_ids:
        wanted = [s for s in args.session_ids.split(",") if s]
        found: dict[str, dict] = {}
        for session in unique_sessions(_load(args)):
            if session["session_id"] in wanted:
                found[session["session_id"]] = session
        missing = [s for s in wanted if s not in found]
        if missing:
            ap.error(f"sessions not found: {', '.join(missing)}")
        starts = {sid: session_start_ms(found[sid]) for sid in found}
        window_start = parse_ts_ms(args.window_start) if args.window_start else min(starts.values())
        window_ms = None
        selected = sorted(((starts[sid] - window_start, found[sid]) for sid in found), key=lambda c: (c[0], c[1]["session_id"]))
        if selected[0][0] < 0:
            ap.error("--window-start is after the start of a named session")
        if params.fit:
            whole = replace(params, horizon_ms=None, draw_horizon_ms=None, first_calls=None, quiet_ms=None)
            cut = [s["session_id"] for a, s in selected if session_to_agent(s, whole, a)[1]["capped_calls"] > 0]
            if cut:
                ap.error(f"--fit: {len(cut)} named session(s) do not fit the limits, for example {cut[0]}")
    else:
        if not (args.window_start and args.window_s and args.n):
            ap.error("give --window-start, --window-s and --n, or --session-ids")
        window_start = parse_ts_ms(args.window_start)
        window_ms = args.window_s * 1000.0
        if params.min_session_ms is not None:
            tally = {}
        selected = sample_candidates(
            window_candidates(_load(args), window_start, window_ms, params, tally), args.n, args.seed)
        if params.burst is not None:
            selected = place_bursts(selected, params, args.seed)

    workload_id = args.workload_id or default_workload_id(
        len(selected), args.seed, window_start, window_ms, params,
        session_ids=[s["session_id"] for _, s in selected] if args.session_ids else None)
    _check_workload_id(ap, workload_id)
    fleet, total = build_fleet(selected, params, args.seed, workload_id, window_start, window_ms)
    data = fleet_bytes(fleet)
    summary = {
        "workload_id": workload_id,
        "workload_sha": workload_sha(data),
        "bytes": len(data),
        "agents": len(fleet["agents"]),
        "session_ids": [a["session_ref"] for a in fleet["agents"]],
        # The longest time one tool holds a sandbox. Without a horizon it can be days.
        "longest_tool_ms": longest_tool_ms(fleet),
    }
    summary.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in sorted(total.items())})
    # Rules 12 to 14: the offered tool commands after idle, and the share of long sessions.
    summary.update(return_counts(fleet, params, tally))
    # The summary is strict JSON too. A total that is not finite stops the
    # run before the file is written, so no file stays without its summary.
    text = json.dumps(summary, indent=1, allow_nan=False)
    Path(args.out).write_bytes(data)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
