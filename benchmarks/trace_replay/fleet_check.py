"""Check a fleet file against the fleet-file contract (schema copack-fleet/1).

    python3 -m benchmarks.trace_replay.fleet_check FLEET.json [FLEET.json ...]

Prints one OK line per file. Stops with exit code 1 on the first broken rule.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

SCHEMA = "copack-fleet/1"
MAX_AGENTS = 4095  # size of the phase table
WORKLOAD_RE = re.compile(r"^[A-Za-z0-9_.-]{1,48}$")
AGENT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")
SESSION_REF_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")  # the same form as trace_io.SESSION_ID_RE
SOURCE_KINDS = ("trace", "synthetic", "mixed")
PROMPT_RULES = ("cap", "scale", "none")
TIERS = ("simple", "medium", "complex", "sleeper", "trace")
TOOL_OPS = ("analyze", "patch_and_test", "patch_and_test+analyze", "sleep")
TOP_KEYS = ("schema", "workload_id", "seed", "source", "scaling", "agents")
SCALING_KEYS = (
    "max_context_tokens", "chars_per_token", "prompt_rule",
    "idle_compression", "capped_calls", "cached_clamped_calls",
)
AGENT_KEYS = (
    "agent_id", "numeric_id", "tier", "session_ref", "prompt_content",
    "repo_idx", "target_rss_mb", "arrival_ms", "calls", "end",
)
CALL_KEYS = (
    "initiator", "gap_ms", "tool", "gap_after_tool_ms",
    "prompt_tokens", "cached_tokens", "output_tokens",
)
TOOL_KEYS = ("name", "op", "ms", "n_calls")
# Optional keys of a call. `llm_ms`: the trace's time from the submit of the
# call to the end of its answer. `llm_ttft_ms`: from the submit to the first
# token. A file without them is valid for a run against a real server.
CALL_TIME_KEYS = ("llm_ms", "llm_ttft_ms")
# Optional, and only together. `scaling.horizon_ms`: the run's horizon in
# milliseconds. `llm_over_horizon` = true on a call: its `llm_ms` is above
# that horizon, so its answer cannot arrive inside the run in any mode.
HORIZON_KEY = "horizon_ms"
MARK_KEY = "llm_over_horizon"
# Optional keys of a call that has a tool, and of `end` if it has one. A file
# may give them on some tool commands only. `sched_ms`: the fixed time of the
# tool command, in ms on the clock of `arrival_ms`. `idle_before_ms`: how long
# the agent's sandbox had no command before it, by the file's own times.
SCHED_KEYS = ("sched_ms", "idle_before_ms")
# A tool command is "after idle" when its `idle_before_ms` is this or more.
AFTER_IDLE_MS = 30000.0
# Optional key of a tool object, true or absent. The tool's names have no
# class of their own, and the tool runs `analyze` because it is after idle.
# So a reader can tell it from a tool of the read class.
NO_CLASS_KEY = "no_class"


class FleetError(ValueError):
    """The fleet file breaks a rule of the contract."""


def _is_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: object) -> bool:
    """A finite number. NaN and infinity are not strict JSON, and a replay cannot use them."""
    if isinstance(v, bool):
        return False
    return isinstance(v, int) or (isinstance(v, float) and math.isfinite(v))


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise FleetError(msg)


def _has_keys(obj: object, keys: tuple[str, ...]) -> bool:
    """Exactly the contract's keys, in any order."""
    return isinstance(obj, dict) and set(obj) == set(keys)


def _check_tool(tool: object, where: str) -> None:
    if tool is None:
        return
    _need(isinstance(tool, dict) and set(TOOL_KEYS) <= set(tool) <= {*TOOL_KEYS, NO_CLASS_KEY}, f"{where}: tool keys")
    if NO_CLASS_KEY in tool:
        _need(tool[NO_CLASS_KEY] is True and tool["op"] == "analyze",
              f"{where}: {NO_CLASS_KEY} is true or absent, and only on a tool with the op analyze")
    _need(isinstance(tool["name"], str) and tool["name"] != "", f"{where}: tool name")
    _need(tool["op"] in TOOL_OPS, f"{where}: tool op {tool['op']!r}")
    _need(tool["ms"] is None or (_is_num(tool["ms"]) and tool["ms"] >= 0), f"{where}: tool ms")
    _need(not (tool["op"] == "sleep" and tool["ms"] is None), f"{where}: a sleep tool needs ms")
    _need(_is_int(tool["n_calls"]) and tool["n_calls"] >= 1, f"{where}: tool n_calls")


def _check_sched(step: dict, where: str, prev_sched: float, arrival_ms: float) -> float:
    """The two optional keys of a tool command. Returns the latest `sched_ms` of the agent so far."""
    for key in SCHED_KEYS:
        if key in step:
            _need(step["tool"] is not None, f"{where}: {key} needs a tool")
            _need(_is_num(step[key]) and step[key] >= 0, f"{where}: {key} must be a finite number, 0 or more")
    if step["tool"] is not None and NO_CLASS_KEY in step["tool"]:
        _need(step.get("idle_before_ms", 0.0) >= AFTER_IDLE_MS,
              f"{where}: {NO_CLASS_KEY} is only on a tool after idle (idle_before_ms of {AFTER_IDLE_MS:g} or more)")
    if "sched_ms" in step:
        # No command of an agent is before the agent: both are on the fleet clock.
        _need(step["sched_ms"] >= arrival_ms, f"{where}: sched_ms is below the agent's arrival_ms")
        _need(step["sched_ms"] >= prev_sched, f"{where}: sched_ms is below the sched_ms of an earlier call of the agent")
        return step["sched_ms"]
    return prev_sched


def check_fleet(fleet: dict) -> tuple[int, int]:
    """Raise FleetError on the first broken rule. Return (agents, calls)."""
    _need(_has_keys(fleet, TOP_KEYS), "top-level keys")
    _need(fleet["schema"] == SCHEMA, "schema")
    _need(isinstance(fleet["workload_id"], str) and bool(WORKLOAD_RE.fullmatch(fleet["workload_id"])), "workload_id")
    _need(_is_int(fleet["seed"]), "seed")
    src = fleet["source"]
    _need(_has_keys(src, ("kind", "name", "licence")), "source keys")
    _need(src["kind"] in SOURCE_KINDS, "source.kind")
    _need(isinstance(src["name"], str) and isinstance(src["licence"], str), "source.name or licence")
    sc = fleet["scaling"]
    _need(isinstance(sc, dict) and set(SCALING_KEYS) <= set(sc) <= set(SCALING_KEYS + (HORIZON_KEY,)), "scaling keys")
    # Optional: the run's horizon, in a file whose calls over the horizon are marked.
    horizon = sc.get(HORIZON_KEY)
    if HORIZON_KEY in sc:
        _need(_is_num(horizon) and horizon > 0, "scaling.horizon_ms must be a finite number above 0")
    max_ctx = sc["max_context_tokens"]
    _need(_is_int(max_ctx) and max_ctx >= 2, "scaling.max_context_tokens")
    _need(_is_num(sc["chars_per_token"]) and sc["chars_per_token"] > 0, "scaling.chars_per_token")
    _need(sc["prompt_rule"] in PROMPT_RULES, "scaling.prompt_rule")
    _need(_is_num(sc["idle_compression"]) and sc["idle_compression"] > 0, "scaling.idle_compression")
    for key in ("capped_calls", "cached_clamped_calls"):
        _need(_is_int(sc[key]) and sc[key] >= 0, f"scaling.{key}")

    agents = fleet["agents"]
    _need(isinstance(agents, list) and 1 <= len(agents) <= MAX_AGENTS, "fleet size")
    ids, nums = set(), set()
    n_calls = 0
    for a in agents:
        _need(_has_keys(a, AGENT_KEYS), "agent keys")
        aid = a["agent_id"]
        _need(isinstance(aid, str) and bool(AGENT_ID_RE.fullmatch(aid)), f"agent_id {aid!r}")
        _need(aid not in ids, f"agent_id {aid} is not unique")
        ids.add(aid)
        _need(_is_int(a["numeric_id"]) and a["numeric_id"] >= 1, f"{aid}: numeric_id")
        _need(a["numeric_id"] not in nums, f"{aid}: numeric_id is not unique")
        nums.add(a["numeric_id"])
        _need(a["tier"] in TIERS, f"{aid}: tier")
        # Stricter than the contract, which asks for a string only: "" or a safe id.
        ref = a["session_ref"]
        _need(isinstance(ref, str) and (ref == "" or bool(SESSION_REF_RE.fullmatch(ref))),
              f"{aid}: session_ref is not empty or 1 to 64 characters of letters, digits, _ . -")
        _need(a["prompt_content"] in ("filler", "repo"), f"{aid}: prompt_content")
        _need(_is_int(a["repo_idx"]) and a["repo_idx"] >= 0, f"{aid}: repo_idx")
        _need(_is_num(a["target_rss_mb"]) and a["target_rss_mb"] > 0, f"{aid}: target_rss_mb")
        _need(_is_num(a["arrival_ms"]) and a["arrival_ms"] >= 0, f"{aid}: arrival_ms")
        calls = a["calls"]
        _need(isinstance(calls, list) and len(calls) >= 1, f"{aid}: needs at least one call")
        prev_prompt = 0
        prev_sched = 0.0
        for k, c in enumerate(calls):
            where = f"{aid}[{k}]"
            _need(isinstance(c, dict)
                  and set(CALL_KEYS) <= set(c) <= set(CALL_KEYS + CALL_TIME_KEYS + (MARK_KEY,) + SCHED_KEYS),
                  f"{where}: call keys")
            # The mark of a call that is longer than its run. In a file with
            # `scaling.horizon_ms`, a call has the mark if and only if its
            # `llm_ms` is above the horizon. So the count of marks is exact.
            if MARK_KEY in c:
                _need(c[MARK_KEY] is True, f"{where}: {MARK_KEY} is true or absent")
                _need(horizon is not None, f"{where}: {MARK_KEY} needs scaling.horizon_ms")
            if horizon is not None:
                _need("llm_ms" in c, f"{where}: a file with scaling.horizon_ms needs llm_ms in every call")
                over = _is_num(c["llm_ms"]) and c["llm_ms"] > horizon
                _need(over == (MARK_KEY in c), f"{where}: {MARK_KEY} must be there if and only if llm_ms is above scaling.horizon_ms")
            # The two optional times of the call, as the trace recorded them.
            for key in CALL_TIME_KEYS:
                if key in c:
                    six_places = _is_num(c[key]) and (isinstance(c[key], int) or round(c[key], 6) == c[key])
                    _need(six_places and c[key] >= 0,
                          f"{where}: {key} must be a finite number of milliseconds, 0 or more, with at most 6 decimal places")
            if "llm_ttft_ms" in c:
                _need("llm_ms" in c and c["llm_ttft_ms"] <= c["llm_ms"], f"{where}: llm_ttft_ms needs llm_ms and is never above it")
            _need(c["initiator"] in ("user", "agent"), f"{where}: initiator")
            for key in ("gap_ms", "gap_after_tool_ms"):
                _need(_is_num(c[key]) and c[key] >= 0, f"{where}: {key}")
            _check_tool(c["tool"], where)
            prev_sched = _check_sched(c, where, prev_sched, a["arrival_ms"])
            for key in ("prompt_tokens", "cached_tokens", "output_tokens"):
                _need(_is_int(c[key]), f"{where}: {key} must be an integer")
            _need(c["prompt_tokens"] >= 0, f"{where}: prompt_tokens")
            _need(
                0 <= c["cached_tokens"] <= min(prev_prompt, c["prompt_tokens"]),
                f"{where}: cached_tokens",
            )
            _need(c["output_tokens"] >= 1, f"{where}: output_tokens")
            _need(c["prompt_tokens"] + c["output_tokens"] <= max_ctx, f"{where}: over max_context_tokens")
            prev_prompt = c["prompt_tokens"]
        n_calls += len(calls)
        end = a["end"]
        _need(isinstance(end, dict) and {"tool", "gap_ms"} <= set(end) <= {"tool", "gap_ms", *SCHED_KEYS},
              f"{aid}: end keys")
        _check_tool(end["tool"], f"{aid}.end")
        _check_sched(end, f"{aid}.end", prev_sched, a["arrival_ms"])
        _need(_is_num(end["gap_ms"]) and end["gap_ms"] >= 0, f"{aid}: end.gap_ms")
    return len(agents), n_calls


def sched_steps(fleet: dict) -> list[dict]:
    """The calls and ends of a checked fleet file that have `sched_ms`: one for each tool command with a fixed time."""
    return [s for a in fleet["agents"] for s in a["calls"] + [a["end"]] if "sched_ms" in s]


def after_idle(steps: list[dict], start_ms: float = 0.0, end_ms: float = math.inf) -> tuple[int, int, int]:
    """Of these tool commands, those after idle with `sched_ms` from `start_ms` to before `end_ms`.

    Returns (offered commands, those of them that run a real operation: not
    a sleep, those of the real ones whose tool has the mark `no_class`).
    """
    got = [s for s in steps if s.get("idle_before_ms", 0.0) >= AFTER_IDLE_MS and start_ms <= s["sched_ms"] < end_ms]
    real = [s for s in got if s["tool"]["op"] != "sleep"]
    return len(got), len(real), sum(1 for s in real if NO_CLASS_KEY in s["tool"])


def marked_calls(fleet: dict) -> int:
    """The number of calls with the mark `llm_over_horizon` in a checked fleet file."""
    return sum(1 for a in fleet["agents"] for c in a["calls"] if MARK_KEY in c)


def load_fleet(path: Path) -> dict:
    """Read a fleet file and check it. A file that is not JSON raises FleetError."""
    try:
        fleet = json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:  # not UTF-8, not JSON, or nested too deep
        raise FleetError(f"not a JSON file: {type(exc).__name__}") from exc
    check_fleet(fleet)
    return fleet


def check_file(path: Path) -> tuple[int, int]:
    return check_fleet(load_fleet(path))


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    for name in argv:
        try:
            fleet = load_fleet(Path(name))
            agents, calls = len(fleet["agents"]), sum(len(a["calls"]) for a in fleet["agents"])
        except OSError as exc:  # no such file, a folder: one line, the last part of the name only
            print(f"fleet_check: error: {exc.strerror}: '{Path(name).name}'", file=sys.stderr)
            return 2
        except FleetError as exc:
            print(f"FAIL {Path(name).name}: {exc}")
            return 1
        # A file with a horizon also gets the count of its marked calls.
        over = f", {marked_calls(fleet)} calls longer than the horizon" if HORIZON_KEY in fleet["scaling"] else ""
        # A file with fixed command times also gets their count, and the count of those after idle.
        steps = sched_steps(fleet)
        fixed = ""
        if steps:
            offered, real, no_class = after_idle(steps)
            fixed = (f", {len(steps)} tool commands with a fixed time, {offered} of them after idle "
                     f"({real} real operations, {no_class} of them with a tool of no class)")
        print(f"OK {Path(name).name}: {agents} agents, {calls} calls{over}{fixed}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
