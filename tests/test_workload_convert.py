"""Trace replay: real sessions of the public trace -> fleet files.

The sessions are real records of the dataset named in
benchmarks/trace_replay/ATTRIBUTION.md (CC BY 4.0), kept small in
tests/data/workload/sessions-sample.jsonl. Each test recomputes what it
expects from the raw records, with code of its own.
"""

from __future__ import annotations

import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from benchmarks.trace_replay import convert
from benchmarks.trace_replay.convert import ReplayParams, build_fleet, fleet_bytes, select_sessions, session_to_agent
from benchmarks.trace_replay.fleet_check import FleetError, check_fleet
from benchmarks.trace_replay.trace_io import TraceError, iter_file, parse_ts_ms, session_events

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "tests" / "data" / "workload"
SAMPLE = DATA / "sessions-sample.jsonl"
GOLDEN = DATA / "fleet-ghcp-sample-n8-s7.json"
GOLDEN_ARGS = [
    "--sessions", str(SAMPLE), "--window-start", "2026-06-01T00:00:00Z", "--window-s", "86400",
    "--n", "8", "--seed", "7", "--idle-compression", "60",
]
DAY_START = parse_ts_ms("2026-06-01T00:00:00Z")
DAY_MS = 86_400_000.0
MAX_CTX = 28672
MAX_OUT = 4096

# One real session per case.
ONE_CALL = "000b26bdc866ca29e68df09b838b6b7a"
NO_TOOL = "02d98c0bcc08cbf2da4b4c79f3f7fed1"
PLAIN = "0024adfda9d7eb4d8a511d559805c43a"
OVER_CAP = "0052de3b018b4e4fd973ab0aa121f43b"
MERGED = "0286f161f8121319da5242e480704acd"
END_TOOL = "0014bb9a86a225595a387c5f327d39e5"
UNUSABLE_CALL = "00384c5f18af252d18aa2bbb78039922"
BIG_OUTPUT = "01c58be92a0cb2cffbdb1fdedda60dca"
LONG_TOOLS = "01037ca891b3cd270a4e72c04979fc91"
TURN_WITHOUT_USER_CALL = "01fe4cf3b824f5e88825a6071f38f0e1"
USER_CALL_AFTER_TOOL = "00f5b47c1dffecb68763887d17930392"
NEGATIVE_DURATION = "2c3b939eb67b3e25ecc7540478aac143"
NO_REPLAYABLE_CALL = "0003cd190f21674c2087c247aa9ea40d"
USABLE = [
    ONE_CALL, NO_TOOL, PLAIN, OVER_CAP, MERGED, END_TOOL, UNUSABLE_CALL,
    BIG_OUTPUT, LONG_TOOLS, TURN_WITHOUT_USER_CALL, USER_CALL_AFTER_TOOL,
]


def load_sample() -> dict[str, dict]:
    return {s["session_id"]: s for s in iter_file(SAMPLE)}


def raw_events(session: dict) -> list[dict]:
    """The test's own reading of a session: intervals in start order."""
    out = []
    for turn_idx, turn in enumerate(session["turns"]):
        for call in turn["llm_calls"]:
            end = parse_ts_ms(call["timestamp"])
            tok = call.get("tokens") or {}
            out.append({
                "kind": "llm", "start": end - call["duration_ms"], "end": end, "turn": turn_idx,
                "user": call["initiator_type"] == "user",
                "prompt": tok.get("prompt") or 0, "cached": tok.get("cached") or 0,
                "completion": tok.get("completion") or 0,
            })
        for batch in turn["tool_batches"]:
            if not batch["function_calls"]:
                continue
            end = parse_ts_ms(batch["timestamp"])
            out.append({
                "kind": "tool", "start": end - batch["duration_ms"], "end": end, "turn": turn_idx,
                "dur": batch["duration_ms"], "n": len(batch["function_calls"]),
                "names": [f["name"] for f in batch["function_calls"]],
            })
    out.sort(key=lambda e: (e["start"], e["end"]))
    return out


def idle_split(events: list[dict]) -> tuple[float, float]:
    """(idle inside turns, idle between turns), from the gaps no event covers."""
    inside = between = 0.0
    cursor = events[0]["end"]
    prev_turn = events[0]["turn"]
    for e in events[1:]:
        gap = max(0.0, e["start"] - cursor)
        if e["turn"] != prev_turn or (e["kind"] == "llm" and e["user"]):
            between += gap
        else:
            inside += gap
        cursor = max(cursor, e["end"])
        prev_turn = e["turn"]
    return inside, between


def union_length(events: list[dict]) -> float:
    total = 0.0
    lo, hi = events[0]["start"], events[0]["end"]
    for e in events[1:]:
        if e["start"] > hi:
            total += hi - lo
            lo, hi = e["start"], e["end"]
        else:
            hi = max(hi, e["end"])
    return total + hi - lo


def fleet_idle(agent: dict) -> float:
    return sum(c["gap_ms"] + c["gap_after_tool_ms"] for c in agent["calls"]) + agent["end"]["gap_ms"]


def fleet_tools(agent: dict) -> list[dict]:
    tools = [c["tool"] for c in agent["calls"] if c["tool"]]
    return tools + ([agent["end"]["tool"]] if agent["end"]["tool"] else [])


def run_cli(args: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = convert.main(args)
    return code, buf.getvalue()


class TestDeterminism(unittest.TestCase):
    def test_two_runs_give_identical_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.json", Path(tmp) / "b.json"
            self.assertEqual(run_cli(GOLDEN_ARGS + ["--out", str(a)])[0], 0)
            self.assertEqual(run_cli(GOLDEN_ARGS + ["--out", str(b)])[0], 0)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(a.read_bytes(), GOLDEN.read_bytes())

    def test_other_processes_and_hash_seeds_give_identical_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for hash_seed in ("0", "1", "random"):
                out = Path(tmp) / f"h{hash_seed}.json"
                env = dict(os.environ, PYTHONHASHSEED=hash_seed)
                subprocess.run(
                    [sys.executable, "-m", "benchmarks.trace_replay.convert", *GOLDEN_ARGS, "--out", str(out)],
                    cwd=REPO, env=env, check=True, capture_output=True, timeout=120,
                )
                self.assertEqual(out.read_bytes(), GOLDEN.read_bytes(), f"PYTHONHASHSEED={hash_seed}")

    def test_session_id_list_gives_the_same_agents_in_any_order(self) -> None:
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        ids = [a["session_ref"] for a in golden["agents"]]
        with tempfile.TemporaryDirectory() as tmp:
            outs = []
            for k, order in enumerate((ids, list(reversed(ids)))):
                out = Path(tmp) / f"{k}.json"
                args = ["--sessions", str(SAMPLE), "--session-ids", ",".join(order),
                        "--window-start", "2026-06-01T00:00:00Z", "--seed", "7",
                        "--idle-compression", "60", "--workload-id", "by-id", "--out", str(out)]
                self.assertEqual(run_cli(args)[0], 0)
                outs.append(out.read_bytes())
            self.assertEqual(outs[0], outs[1])
            self.assertEqual(json.loads(outs[0])["agents"], golden["agents"])

    def test_another_seed_selects_other_sessions(self) -> None:
        sessions = list(load_sample().values())
        params = ReplayParams()
        picks = {
            seed: tuple(s["session_id"] for _, s in select_sessions(sessions, DAY_START, DAY_MS, 8, seed, params))
            for seed in (7, 8, 9)
        }
        self.assertEqual(len(set(picks.values())), 3)
        again = tuple(s["session_id"] for _, s in select_sessions(reversed(sessions), DAY_START, DAY_MS, 8, 7, params))
        self.assertEqual(again, picks[7], "the order of the input must not matter")

    def test_no_host_value_in_the_file(self) -> None:
        text = GOLDEN.read_text(encoding="utf-8")
        for needle in (str(Path.home()), os.sep + "tmp" + os.sep, os.uname().nodename, os.uname().release):
            self.assertNotIn(needle, text)


class TestContractRules(unittest.TestCase):
    def test_golden_file_passes(self) -> None:
        agents, calls = check_fleet(json.loads(GOLDEN.read_text(encoding="utf-8")))
        self.assertEqual((agents, calls), (8, 59))

    def test_every_variant_passes(self) -> None:
        sample = load_sample()
        selected = [(0.0, sample[sid]) for sid in USABLE]
        for params in (
            ReplayParams(),
            ReplayParams(idle_compression=60.0),
            ReplayParams(prompt_rule="scale"),
            ReplayParams(tool_ops="sleep"),
            ReplayParams(horizon_ms=60_000.0),
            ReplayParams(max_context_tokens=8192, max_output_tokens=512),
        ):
            fleet, _ = build_fleet(selected, params, 1, "variant", DAY_START, None)
            self.assertEqual(check_fleet(json.loads(fleet_bytes(fleet)))[0], len(USABLE))

    def test_checker_refuses_broken_files(self) -> None:
        good = json.loads(GOLDEN.read_text(encoding="utf-8"))

        def broken(change) -> dict:
            fleet = copy.deepcopy(good)
            change(fleet)
            return fleet

        cases = {
            "first call with cached tokens": lambda f: f["agents"][0]["calls"][0].update(cached_tokens=1),
            "cached above previous prompt": lambda f: f["agents"][0]["calls"][1].update(cached_tokens=4352),
            "over the context": lambda f: f["agents"][0]["calls"][0].update(prompt_tokens=MAX_CTX),
            "zero output": lambda f: f["agents"][0]["calls"][0].update(output_tokens=0),
            "negative gap": lambda f: f["agents"][0]["calls"][1].update(gap_ms=-1.0),
            "sleep without ms": lambda f: f["agents"][0]["calls"][1]["tool"].update(ms=None),
            "unknown op": lambda f: f["agents"][0]["calls"][1]["tool"].update(op="pytest"),
            "duplicate agent id": lambda f: f["agents"][1].update(agent_id=f["agents"][0]["agent_id"]),
            "no calls": lambda f: f["agents"][0].update(calls=[]),
            "long workload id": lambda f: f.update(workload_id="x" * 49),
            "missing key": lambda f: f["agents"][0].pop("end"),
            "unknown key": lambda f: f["scaling"].update(arrival_compression=2.0),
        }
        for name, change in cases.items():
            with self.assertRaises(FleetError, msg=name):
                check_fleet(broken(change))


class TestTotalsMatchTheSource(unittest.TestCase):
    """Token and time totals of the fleet file against the raw session."""

    def check_session(self, sid: str, factor: float) -> None:
        session = load_sample()[sid]
        events = raw_events(session)
        body, info = session_to_agent(session, ReplayParams(idle_compression=factor))
        agent = {"calls": body["calls"], "end": body["end"]}
        calls = [e for e in events if e["kind"] == "llm" and e["prompt"] > 0]
        batches = [e for e in events if e["kind"] == "tool"]
        tol = 0.001 * (len(events) + 1)  # each value is rounded to 0.001 ms

        # Calls: one per LLM call with a prompt token count, in order.
        self.assertEqual(len(agent["calls"]), len(calls))
        # Tool time and tool calls: the trace's batches, unchanged.
        tools = fleet_tools(agent)
        self.assertAlmostEqual(sum(t["ms"] for t in tools), sum(b["dur"] for b in batches), delta=tol)
        self.assertEqual(sum(t["n_calls"] for t in tools), sum(b["n"] for b in batches))
        # Idle time: what no event covers. Only the part between turns is divided.
        inside, between = idle_split(events)
        span = max(e["end"] for e in events) - events[0]["start"]
        self.assertAlmostEqual(inside + between, span - union_length(events), delta=1e-6)
        self.assertAlmostEqual(fleet_idle(agent), inside + between / factor, delta=tol)
        self.assertAlmostEqual(info["idle_in_turn_ms"], inside, delta=1e-6)
        self.assertAlmostEqual(info["idle_between_turns_trace_ms"], between, delta=1e-6)
        # Tokens: the trace's counts after the stated caps.
        want_out = [min(max(c["completion"], 1), MAX_OUT) for c in calls]
        want_prompt = [min(c["prompt"], MAX_CTX - o) for c, o in zip(calls, want_out)]
        self.assertEqual([c["output_tokens"] for c in agent["calls"]], want_out)
        self.assertEqual([c["prompt_tokens"] for c in agent["calls"]], want_prompt)
        prev = 0
        for k, (src, got) in enumerate(zip(calls, agent["calls"])):
            uncached = src["prompt"] - min(src["cached"], src["prompt"])
            want_cached = 0 if k == 0 else min(prev, max(0, got["prompt_tokens"] - uncached))
            self.assertEqual(got["cached_tokens"], want_cached, f"call {k}")
            prev = got["prompt_tokens"]

    def test_every_usable_sample_session_without_compression(self) -> None:
        for sid in USABLE:
            with self.subTest(session=sid):
                self.check_session(sid, 1.0)

    def test_every_usable_sample_session_with_compression(self) -> None:
        for sid in USABLE:
            with self.subTest(session=sid):
                self.check_session(sid, 60.0)

    def test_plain_session_by_hand(self) -> None:
        # 11 calls, 3 user turns, 8 tool batches, no cap, no overlap.
        body, info = session_to_agent(load_sample()[PLAIN], ReplayParams(idle_compression=60.0))
        calls = body["calls"]
        self.assertEqual(len(calls), 11)
        self.assertEqual([c["initiator"] for c in calls], ["user"] + ["agent"] * 3 + ["user"] + ["agent"] * 5 + ["user"])
        # 15001 + 15476 + 17366 + 18567 + 18945 + 20005 + 19785 + 21172 + 20914 + 21288 + 21407
        self.assertEqual(sum(c["prompt_tokens"] for c in calls), 209926)
        # 142 + 34 + 128 + 921 + 1274 + 23 + 60 + 107 + 24 + 216 + 147
        self.assertEqual(sum(c["output_tokens"] for c in calls), 3076)
        self.assertEqual(info["capped_calls"], 0)
        # Cached tokens in the trace: 3547, 15341, 15504, 15419, 15342, ... Call 0
        # gets 0 by the contract. Calls 1, 2 and 9 are held to the prompt before
        # them (15001, 15476 and 20914).
        self.assertEqual([c["cached_tokens"] for c in calls],
                         [0, 15001, 15476, 15419, 15342, 18753, 19081, 19641, 20231, 20914, 18680])
        self.assertEqual(info["cached_clamped_calls"], 4)
        # The two idle times between turns, divided by 60. Trace values in ms:
        # 147040.8 - 31176.1 and 521413.7 - 232511.1.
        self.assertAlmostEqual(calls[4]["gap_ms"], (147040.8 - 31176.1) / 60.0, delta=0.01)
        self.assertAlmostEqual(calls[10]["gap_ms"], (521413.7 - 232511.1) / 60.0, delta=0.01)
        # A tool keeps its duration: the first run_build took 201945.1 - 172643.2 ms.
        tool = calls[6]["tool"]
        self.assertEqual((tool["name"], tool["op"], tool["n_calls"]), ("run_build", "patch_and_test", 1))
        self.assertAlmostEqual(tool["ms"], 201945.1 - 172643.2, delta=0.1)

    def test_compression_changes_only_idle_between_turns(self) -> None:
        sample = load_sample()
        for sid in USABLE:
            one, _ = session_to_agent(sample[sid], ReplayParams(idle_compression=1.0))
            sixty, _ = session_to_agent(sample[sid], ReplayParams(idle_compression=60.0))
            for a, b in zip(one["calls"], sixty["calls"]):
                for key in ("initiator", "tool", "prompt_tokens", "cached_tokens", "output_tokens"):
                    self.assertEqual(a[key], b[key])
                if a["initiator"] == "agent":
                    self.assertEqual((a["gap_ms"], a["gap_after_tool_ms"]), (b["gap_ms"], b["gap_after_tool_ms"]))
                else:
                    self.assertLessEqual(b["gap_ms"] + b["gap_after_tool_ms"], a["gap_ms"] + a["gap_after_tool_ms"])
            self.assertEqual(one["end"]["tool"], sixty["end"]["tool"])


class TestMergeRule(unittest.TestCase):
    def test_three_batches_in_front_of_one_call(self) -> None:
        session = load_sample()[MERGED]
        events = raw_events(session)
        # Find the place in the raw record: three batches with no call between.
        idx = next(i for i in range(len(events) - 3)
                   if [e["kind"] for e in events[i:i + 4]] == ["tool", "tool", "tool", "llm"])
        prev_call, (b1, b2, b3), call = events[idx - 1], events[idx:idx + 3], events[idx + 3]
        self.assertEqual(prev_call["kind"], "llm")
        body, info = session_to_agent(session, ReplayParams())
        k = sum(1 for e in events[:idx + 3] if e["kind"] == "llm")  # index of `call` among the calls
        got = body["calls"][k]
        self.assertEqual(got["prompt_tokens"], call["prompt"])
        self.assertEqual(got["tool"]["name"], "run_command_in_terminal")
        self.assertEqual(got["tool"]["n_calls"], 3)
        # Tool time: the sum of the three batches, not the time from first to last.
        self.assertAlmostEqual(got["tool"]["ms"], b1["dur"] + b2["dur"] + b3["dur"], delta=0.002)
        self.assertLess(got["tool"]["ms"], 100.0)
        self.assertGreater(b3["end"] - b1["start"], 22_000.0)
        # Idle in front of the first batch and between the batches goes before the tool.
        want_gap = (b1["start"] - prev_call["end"]) + (b2["start"] - b1["end"]) + (b3["start"] - b2["end"])
        self.assertAlmostEqual(got["gap_ms"], want_gap, delta=0.002)
        self.assertAlmostEqual(got["gap_after_tool_ms"], call["start"] - b3["end"], delta=0.002)
        self.assertEqual((info["merged_tools"], info["merged_batches"]), (1, 3))
        # Nothing is lost from the totals: every batch and tool call is in the file.
        batches = [e for e in events if e["kind"] == "tool"]
        tools = fleet_tools(body)
        self.assertEqual(len(tools), len(batches) - 2)
        self.assertEqual(sum(t["n_calls"] for t in tools), sum(b["n"] for b in batches))

    def test_names_are_joined_once_each_in_first_seen_order(self) -> None:
        body, _ = session_to_agent(load_sample()[MERGED], ReplayParams())
        names = [c["tool"]["name"] for c in body["calls"] if c["tool"]]
        self.assertIn("get_file+run_command_in_terminal", names)
        self.assertIn("get_files_in_project", names)  # two calls of one tool: one name
        counts = [c["tool"]["n_calls"] for c in body["calls"] if c["tool"] and c["tool"]["name"] == "get_files_in_project"]
        self.assertEqual(counts, [2])

    def test_batches_after_the_last_call_become_the_end_tool(self) -> None:
        body, _ = session_to_agent(load_sample()[END_TOOL], ReplayParams())
        self.assertEqual(len(body["calls"]), 3)
        self.assertEqual(body["end"]["tool"]["name"], "file_search")
        self.assertEqual(body["end"]["tool"]["op"], "sleep")
        self.assertAlmostEqual(body["end"]["tool"]["ms"], 16.0, delta=0.1)
        self.assertAlmostEqual(body["end"]["gap_ms"], 6843.7 - 6835.7, delta=0.1)

    def test_tool_in_front_of_a_user_call_keeps_the_order_of_the_trace(self) -> None:
        # Tool at the end of turn 0, then the user's next turn: the tool runs
        # first, the idle between the turns follows it and is divided.
        body, _ = session_to_agent(load_sample()[USER_CALL_AFTER_TOOL], ReplayParams(idle_compression=60.0))
        call = body["calls"][1]
        self.assertEqual(call["initiator"], "user")
        self.assertEqual(call["tool"]["name"], "edit_file")
        self.assertAlmostEqual(call["gap_ms"], 28390.4 - 27159.7, delta=0.1)
        self.assertAlmostEqual(call["tool"]["ms"], 35990.7 - 28390.4, delta=0.1)
        self.assertAlmostEqual(
            call["gap_after_tool_ms"], (37324.8 - 35990.7) + (78978.8 - 38754.7) / 60.0, delta=0.1
        )


class TestNearbyInputs(unittest.TestCase):
    def test_session_with_one_call(self) -> None:
        body, info = session_to_agent(load_sample()[ONE_CALL], ReplayParams())
        # Trace: prompt 119,954, cached 91,596, completion 6,214, marked `agent`.
        self.assertEqual(body["calls"], [{
            "initiator": "user", "gap_ms": 0.0, "tool": None, "gap_after_tool_ms": 0.0,
            "prompt_tokens": MAX_CTX - MAX_OUT, "cached_tokens": 0, "output_tokens": MAX_OUT,
            "llm_ms": 44329.0895,  # the call's `duration_ms` in the trace
        }])
        self.assertEqual(body["end"], {"tool": None, "gap_ms": 0.0})
        self.assertEqual((info["capped_calls"], info["cached_clamped_calls"]), (1, 1))

    def test_session_with_no_tool_call(self) -> None:
        body, _ = session_to_agent(load_sample()[NO_TOOL], ReplayParams(idle_compression=60.0))
        self.assertEqual(len(body["calls"]), 5)
        self.assertTrue(all(c["tool"] is None and c["gap_after_tool_ms"] == 0.0 for c in body["calls"]))
        self.assertEqual([c["initiator"] for c in body["calls"]], ["user"] * 5)
        self.assertAlmostEqual(body["calls"][1]["gap_ms"], (1751078.5 - 53693.0) / 60.0, delta=0.01)
        # Trace: cached 0, 10027, 11720, 13810, 14666. Call 3 is held to the
        # prompt before it (13330).
        self.assertEqual([c["cached_tokens"] for c in body["calls"]], [0, 10027, 11720, 13330, 14666])

    def test_calls_over_the_prompt_cap(self) -> None:
        body, info = session_to_agent(load_sample()[OVER_CAP], ReplayParams())
        calls = body["calls"]
        outs = [177, 53, 629, 50, 14, 210]
        self.assertEqual([c["output_tokens"] for c in calls], outs)
        self.assertEqual([c["prompt_tokens"] for c in calls], [MAX_CTX - o for o in outs])
        # Uncached tokens of the trace: 135246, 8, 0, 1768, 941, 0. They are kept
        # where the previous prompt is long enough.
        self.assertEqual([c["prompt_tokens"] - c["cached_tokens"] for c in calls],
                         [28495, 124, 0, 1768, 941, 0])
        self.assertEqual(info["capped_calls"], 6)

    def test_scale_rule_keeps_the_shape(self) -> None:
        session = load_sample()[OVER_CAP]
        body, info = session_to_agent(session, ReplayParams(prompt_rule="scale"))
        src = [e for e in raw_events(session) if e["kind"] == "llm"]
        s = (MAX_CTX - 629) / 138691  # largest output and largest prompt of the session
        self.assertEqual([c["prompt_tokens"] for c in body["calls"]], [int(e["prompt"] * s) for e in src])
        self.assertIn(max(c["prompt_tokens"] for c in body["calls"]), (MAX_CTX - 629, MAX_CTX - 630))
        self.assertEqual(info["capped_calls"], 6)
        small, small_info = session_to_agent(load_sample()[PLAIN], ReplayParams(prompt_rule="scale"))
        plain, _ = session_to_agent(load_sample()[PLAIN], ReplayParams())
        self.assertEqual(small, plain, "a session that fits is not scaled")
        self.assertEqual(small_info["capped_calls"], 0)

    def test_output_above_the_output_cap(self) -> None:
        body, _ = session_to_agent(load_sample()[BIG_OUTPUT], ReplayParams())
        outs = [c["output_tokens"] for c in body["calls"]]
        self.assertEqual(outs[5:7], [MAX_OUT, MAX_OUT])  # 6,617 and 4,181 in the trace
        self.assertEqual(outs[4], 1117)

    def test_call_without_token_counts_is_busy_time_not_idle(self) -> None:
        session = load_sample()[UNUSABLE_CALL]
        body, info = session_to_agent(session, ReplayParams())
        self.assertEqual(len(body["calls"]), 3)
        self.assertEqual(info["calls_not_replayed"], 1)
        # The call with no token count runs inside the edit_file tool (overlap).
        self.assertGreater(info["overlap_ms"], 14_000.0)
        second = body["calls"][1]
        self.assertEqual(second["tool"]["name"], "edit_file")
        self.assertAlmostEqual(second["gap_ms"], 21654.2 - 15100.6, delta=0.1)
        self.assertAlmostEqual(second["gap_after_tool_ms"], 108836.9 - 72907.6, delta=0.1)

    def test_session_with_no_replayable_call_is_refused_and_not_selected(self) -> None:
        sample = load_sample()
        with self.assertRaises(TraceError):
            session_to_agent(sample[NO_REPLAYABLE_CALL], ReplayParams())
        picked = select_sessions(sample.values(), DAY_START, DAY_MS, len(USABLE), 1, ReplayParams())
        self.assertEqual(sorted(s["session_id"] for _, s in picked), sorted(USABLE))
        with self.assertRaises(ValueError):
            select_sessions(sample.values(), DAY_START, DAY_MS, len(USABLE) + 1, 1, ReplayParams())

    def test_session_with_bad_or_missing_timing_is_refused(self) -> None:
        sample = load_sample()
        # Real record: the first call has a negative duration.
        with self.assertRaisesRegex(TraceError, "negative duration"):
            session_events(sample[NEGATIVE_DURATION])
        # No record of 2026-06-01 lacks a timestamp or a duration, so these two
        # inputs are made here from a real record.
        for field in ("timestamp", "duration_ms"):
            for where in ("llm_calls", "tool_batches"):
                broken = copy.deepcopy(sample[PLAIN])
                del broken["turns"][0][where][1][field]
                with self.assertRaisesRegex(TraceError, "no timestamp or no duration"):
                    session_to_agent(broken, ReplayParams())
                picked = select_sessions([broken, sample[NO_TOOL]], DAY_START, DAY_MS, 1, 1, ReplayParams())
                self.assertEqual(picked[0][1]["session_id"], NO_TOOL)

    def test_first_call_of_a_turn_is_a_user_call(self) -> None:
        # Turn 1 starts with a call that the trace marks `agent`. The user's own
        # calls of turns 0 and 1 have no token count, so the call after each
        # one is the first replayed call of that turn.
        session = load_sample()[TURN_WITHOUT_USER_CALL]
        body, _ = session_to_agent(session, ReplayParams())
        self.assertEqual([c["prompt_tokens"] for c in body["calls"]][:4], [7229, 806, 7320, 14330])
        self.assertEqual([c["initiator"] for c in body["calls"]],
                         ["user", "user", "user", "user", "agent", "agent", "agent"])

    def test_tool_classes_choose_the_sandbox_operation(self) -> None:
        session = load_sample()[LONG_TOOLS]
        body, _ = session_to_agent(session, ReplayParams())
        ops = [(c["tool"]["name"], c["tool"]["op"]) for c in body["calls"] if c["tool"]]
        self.assertIn(("run_build", "patch_and_test"), ops)  # 64.8 s and 5.0 s
        self.assertIn(("get_output_window_logs", "analyze"), ops)  # 64.3 s
        self.assertIn(("replace_string_in_file", "sleep"), ops)  # an edit: no operation
        self.assertIn(("get_file", "sleep"), ops)  # a read below the 2,000 ms floor
        asleep, _ = session_to_agent(session, ReplayParams(tool_ops="sleep"))
        self.assertEqual({c["tool"]["op"] for c in asleep["calls"] if c["tool"]}, {"sleep"})
        self.assertEqual([c["tool"] and c["tool"]["ms"] for c in asleep["calls"]],
                         [c["tool"] and c["tool"]["ms"] for c in body["calls"]])

    def test_horizon_cuts_the_session_and_a_running_tool(self) -> None:
        session = load_sample()[PLAIN]
        # At 100 s the session is idle between turn 0 and turn 1.
        body, info = session_to_agent(session, ReplayParams(horizon_ms=100_000.0))
        self.assertEqual(len(body["calls"]), 4)
        self.assertEqual(info["truncated"], 1)
        self.assertAlmostEqual(body["end"]["gap_ms"], 100_000.0 - 31176.1, delta=0.1)
        # At 180 s the first run_build (172,643 to 201,945 ms) is running.
        body, info = session_to_agent(session, ReplayParams(horizon_ms=180_000.0))
        self.assertEqual(len(body["calls"]), 6)
        self.assertEqual(body["end"]["tool"]["name"], "run_build")
        self.assertAlmostEqual(body["end"]["tool"]["ms"], 180_000.0 - 172643.2, delta=0.1)
        # An arrival of 30 s moves the cut 30 s earlier in the session.
        late, _ = session_to_agent(session, ReplayParams(horizon_ms=130_000.0), arrival_ms=30_000.0)
        early, _ = session_to_agent(session, ReplayParams(horizon_ms=100_000.0))
        self.assertEqual(late, early)
        # A horizon after the end changes nothing.
        full, _ = session_to_agent(session, ReplayParams())
        far, info = session_to_agent(session, ReplayParams(horizon_ms=1e9))
        self.assertEqual((far, info["truncated"]), (full, 0))

    def test_cli_refuses_an_unknown_session_id(self) -> None:
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.json"
            with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()), redirect_stderr(err):
                convert.main(["--sessions", str(SAMPLE), "--session-ids", "feedfeed", "--out", str(out)])
            self.assertFalse(out.exists())
        self.assertIn("sessions not found: feedfeed", err.getvalue())


if __name__ == "__main__":
    unittest.main()
