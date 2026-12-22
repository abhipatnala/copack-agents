"""Trace replay: fleet files of returning agents (convert.py, rules 12 to 15).

Fixed command times (`sched_ms`, `idle_before_ms`), the least session
length, packed starts, bursts, the check file (a quiet time before the
horizon, the least guest commands), and the counts that the build prints. No
test here makes a network call. The sessions are the real records of
tests/data/workload/sessions-sample.jsonl (see NOTICE.md beside it), and
made-up sessions for the bursts.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from benchmarks import messy_real_world_stress as messy
from benchmarks.trace_replay import convert
from benchmarks.trace_replay.convert import (
    ReplayParams, build_fleet, class_op, default_workload_id, place_bursts, return_counts, sample_candidates,
    session_to_agent, window_candidates,
)
from benchmarks.trace_replay.fleet_check import AFTER_IDLE_MS, FleetError, check_fleet
from benchmarks.trace_replay.fleets import RETURN_COLUMNS, parse_manifest
from benchmarks.trace_replay.trace_io import TraceError, format_ts, iter_file, parse_ts_ms

from test_workload_short import BUILT, MANIFEST, TWO_DAYS, built_rows, load_sample, sample_data, tool

DAY = parse_ts_ms("2026-06-01T00:00:00Z")
SCHED = ReplayParams(sched=True)
NO_CLASS_SESSION = "0024adfda9d7eb4d8a511d559805c43a"
# A line of returning agents on the sample: sessions of 400 s or more of the
# whole day, their starts packed into 300 s, a horizon of 2 hours.
E1_LINE = "T-E1 4 1 2026-06-01T00:00:00Z 86400 7200 28672 no 7 mark sched least=400 pack=300"
RETURNS = BUILT.with_name("fleets.returns")


def steps(body: dict) -> list[dict]:
    return body["calls"] + [body["end"]]


def file_clock(agent: dict) -> list[tuple[dict, float, float]]:
    """(step, start of its tool, end of the tool before) on the file's own clock, for each step with a tool.

    The tool of `end` starts at its `sched_ms`: the pause in front of it is a
    part of `end.gap_ms`, so the other keys bound it and do not give it.
    """
    out = []
    t = last_end = agent["arrival_ms"]
    for step in steps(agent):
        if step is not agent["end"]:
            t += step["gap_ms"]
        elif "sched_ms" in step:
            assert t - 0.0011 <= step["sched_ms"] <= t + step["gap_ms"] + 0.0011, (t, step)
            t = step["sched_ms"]
        if step["tool"] is not None:
            out.append((step, t, last_end))
            t += step["tool"]["ms"]
            last_end = t
        if step is not agent["end"]:
            t += step["gap_after_tool_ms"] + step["llm_ms"]
    return out


class TestFixedTimes(unittest.TestCase):
    """Rule 12 on every usable session of the sample."""

    def agents(self) -> list[tuple[dict, dict, dict]]:
        out = []
        for sid, session in load_sample().items():
            try:
                plain, _ = session_to_agent(session, ReplayParams(), 1234.5)
            except TraceError:
                continue
            sched, info = session_to_agent(session, SCHED, 1234.5)
            out.append((plain, sched, info))
        self.assertEqual(len(out), 11)
        return out

    def test_sched_ms_and_idle_before_ms_follow_the_files_own_times(self) -> None:
        commands = after = 0
        for _, body, _ in self.agents():
            agent = dict(body, arrival_ms=1234.5)
            for step, start, last_end in file_clock(agent):
                commands += 1
                # The file holds ms to 3 places, so a value can differ from the sum by one rounding.
                self.assertLessEqual(abs(step["sched_ms"] - start), 0.0011)
                self.assertLessEqual(abs(step["idle_before_ms"] - (start - last_end)), 0.0011)
                after += step["idle_before_ms"] >= AFTER_IDLE_MS
            # Only a step with a tool has the keys.
            for step in steps(body):
                self.assertEqual("sched_ms" in step, step["tool"] is not None)
                self.assertEqual("idle_before_ms" in step, step["tool"] is not None)
        self.assertEqual((commands, after), (52, 11))

    def test_only_tools_after_idle_change_and_no_token_or_time_changes(self) -> None:
        made_real = no_class = 0
        longer = 0.0  # ms that the pauses of the sample grow by
        for plain, sched, info in self.agents():
            for a, b in zip(steps(plain), steps(sched), strict=True):
                # Every key of the plain file keeps its value, the tool's op aside. A pause
                # can be longer: by the time of a call that is not replayed.
                for key, value in a.items():
                    if key in ("gap_ms", "gap_after_tool_ms"):
                        self.assertGreaterEqual(b[key], value)
                        longer += b[key] - value
                    elif key != "tool":
                        self.assertEqual(b[key], value)
                if a["tool"] is None:
                    self.assertIsNone(b["tool"])
                    continue
                self.assertEqual({k: v for k, v in b["tool"].items() if k not in ("op", "no_class")},
                                 {k: v for k, v in a["tool"].items() if k != "op"})
                if b["idle_before_ms"] < AFTER_IDLE_MS:
                    self.assertEqual(b["tool"], a["tool"])  # not after idle: as before, a sleep stays a sleep
                    continue
                self.assertNotEqual(b["tool"]["op"], "sleep")  # after idle: always a real operation
                own = class_op(b["tool"]["name"].split("+"))
                if a["tool"]["op"] == "sleep":
                    made_real += 1
                if "no_class" in b["tool"]:
                    no_class += 1
                    self.assertEqual((b["tool"]["no_class"], b["tool"]["op"], own, a["tool"]["op"]),
                                     (True, "analyze", "sleep", "sleep"))
                else:
                    self.assertEqual(b["tool"]["op"], a["tool"]["op"] if a["tool"]["op"] != "sleep" else own)
            self.assertEqual(info["tools_made_real"], sum(
                1 for x, y in zip(steps(plain), steps(sched)) if x["tool"] and x["tool"]["op"] != y["tool"]["op"]))
        self.assertEqual((made_real, no_class), (10, 1))
        self.assertGreater(longer, 0.0)  # the sample has calls that are not replayed

    def test_the_tool_of_no_class_of_the_sample(self) -> None:
        body, _ = session_to_agent(load_sample()[NO_CLASS_SESSION], SCHED)
        marked = [s for s in steps(body) if s["tool"] and "no_class" in s["tool"]]
        self.assertEqual(len(marked), 1)
        self.assertGreaterEqual(marked[0]["idle_before_ms"], AFTER_IDLE_MS)
        self.assertEqual(class_op(marked[0]["tool"]["name"].split("+")), "sleep")

    def test_with_tool_ops_sleep_nothing_runs(self) -> None:
        for session in load_sample().values():
            try:
                body, info = session_to_agent(session, ReplayParams(sched=True, tool_ops="sleep"))
            except TraceError:
                continue
            self.assertEqual(info["tools_made_real"], 0)
            self.assertTrue(all(s["tool"]["op"] == "sleep" for s in steps(body) if s["tool"]))

    def test_the_file_checks_and_the_harness_loads_it(self) -> None:
        sample = load_sample()
        pool = window_candidates(sample.values(), DAY, 86_400_000.0, SCHED)
        params = SCHED
        fleet, _ = build_fleet(sample_candidates(pool, 8, 7), params, 7,
                               default_workload_id(8, 7, DAY, 86_400_000.0, params), DAY, 86_400_000.0)
        check_fleet(fleet)
        self.assertRegex(fleet["workload_id"], r"^ghcp-n8-s7-0601T0000w86400f1r[0-9a-f]{5}$")
        self.assertIn("; sched_ms=file_clock; after_idle_ms=30000.0", fleet["source"]["name"])
        # The harness reads the file: the two keys and the mark are optional to it.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f.json"
            path.write_bytes(convert.fleet_bytes(fleet))
            loaded, sha = messy.load_fleet_file(path)
        self.assertEqual((len(loaded["agents"]), len(sha)), (8, 16))


class TestCheckerRefuses(unittest.TestCase):
    """fleet_check refuses a file that breaks the rules of the two keys."""

    @classmethod
    def setUpClass(cls) -> None:
        sample = load_sample()
        pool = window_candidates(sample.values(), DAY, 86_400_000.0, SCHED)
        cls.fleet, _ = build_fleet(sample_candidates(pool, 11, 7), SCHED, 7, "t-e1", DAY, 86_400_000.0)

    def broken(self, change) -> dict:
        fleet = copy.deepcopy(self.fleet)
        change(fleet)
        return fleet

    def first(self, fleet: dict, *, tool: bool, after: bool | None = None) -> dict:
        for a in fleet["agents"]:
            for s in steps(a):
                if (s["tool"] is not None) == tool and (after is None or (s.get("idle_before_ms", 0) >= AFTER_IDLE_MS) == after):
                    return s
        raise AssertionError("no such step")

    def test_refusals(self) -> None:
        check_fleet(self.fleet)
        no_tool = lambda f: self.first(f, tool=False)  # noqa: E731
        with_tool = lambda f: self.first(f, tool=True)  # noqa: E731
        not_after = lambda f: self.first(f, tool=True, after=False)  # noqa: E731

        def lower_than_before(f: dict) -> None:
            agent = next(a for a in f["agents"] if sum("sched_ms" in s for s in steps(a)) >= 2)
            timed = [s for s in steps(agent) if "sched_ms" in s]
            timed[0]["sched_ms"] = timed[1]["sched_ms"] + 1.0  # the earlier call is now after the later one

        def before_arrival(f: dict) -> None:
            agent = next(a for a in f["agents"] if a["arrival_ms"] >= 1.0 and any("sched_ms" in s for s in steps(a)))
            next(s for s in steps(agent) if "sched_ms" in s)["sched_ms"] = agent["arrival_ms"] - 0.001

        cases = {
            "sched_ms on a call with no tool": (lambda f: no_tool(f).update(sched_ms=5.0), "sched_ms needs a tool"),
            "idle_before_ms on a call with no tool": (lambda f: no_tool(f).update(idle_before_ms=5.0), "idle_before_ms needs a tool"),
            "a negative sched_ms": (lambda f: with_tool(f).update(sched_ms=-1.0), "sched_ms must be a finite number"),
            "a negative idle_before_ms": (lambda f: with_tool(f).update(idle_before_ms=-0.5), "idle_before_ms must be a finite number"),
            "NaN": (lambda f: with_tool(f).update(sched_ms=math.nan), "sched_ms must be a finite number"),
            "infinity": (lambda f: with_tool(f).update(idle_before_ms=math.inf), "idle_before_ms must be a finite number"),
            "text": (lambda f: with_tool(f).update(sched_ms="5"), "sched_ms must be a finite number"),
            "true": (lambda f: with_tool(f).update(idle_before_ms=True), "idle_before_ms must be a finite number"),
            "below an earlier call": (lower_than_before, "below the sched_ms of an earlier call"),
            "below the agent's arrival": (before_arrival, "sched_ms is below the agent's arrival_ms"),
            "no_class not after idle": (lambda f: not_after(f)["tool"].update(op="analyze", no_class=True), "only on a tool after idle"),
            "no_class false": (lambda f: self.first(f, tool=True, after=True)["tool"].update(no_class=False), "true or absent"),
            "no_class on another op": (lambda f: self.first(f, tool=True, after=True)["tool"].update(op="sleep", no_class=True),
                                       "only on a tool with the op analyze"),
            "another key on end": (lambda f: f["agents"][0]["end"].update(llm_ms=1.0), "end keys"),
        }
        for name, (change, needle) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(FleetError, needle):
                check_fleet(self.broken(change))

    def test_the_keys_are_optional_on_any_tool(self) -> None:
        fleet = self.broken(lambda f: [s.pop("sched_ms") for s in steps(f["agents"][0]) if "sched_ms" in s])
        self.assertEqual(check_fleet(fleet), check_fleet(self.fleet))
        # The end of an agent with no tool takes neither key.
        end = next(a["end"] for a in self.fleet["agents"] if a["end"]["tool"] is None)
        self.assertEqual(set(end), {"tool", "gap_ms"})


class TestLongSessionsAndPackedStarts(unittest.TestCase):
    """Rule 13: the least length selects, and the starts are packed; nothing inside a session changes."""

    def test_least_length_and_the_tally(self) -> None:
        sample = load_sample()
        tally: dict[str, int] = {}
        pool = window_candidates(sample.values(), DAY, 86_400_000.0, ReplayParams(min_session_ms=500_000.0), tally)
        self.assertEqual(sorted(pool), sorted([
            "02d98c0bcc08cbf2da4b4c79f3f7fed1", "0024adfda9d7eb4d8a511d559805c43a",
            "01c58be92a0cb2cffbdb1fdedda60dca", "01037ca891b3cd270a4e72c04979fc91"]))
        self.assertEqual(tally, {"window_sessions": 11, "long_sessions": 4})
        # The length is that of the whole session (about 522, 526, 4,182 and 7,559 s for these four).
        for least, n in ((500_000.0, 4), (530_000.0, 2), (5_000_000.0, 1), (8_000_000.0, 0)):
            with self.subTest(least=least):
                self.assertEqual(len(window_candidates(sample.values(), DAY, 86_400_000.0,
                                                       ReplayParams(min_session_ms=least))), n)

    def test_packed_starts_keep_the_order_and_change_nothing_inside(self) -> None:
        sample = load_sample()
        plain = window_candidates(sample.values(), DAY, 86_400_000.0, ReplayParams())
        packed = window_candidates(sample.values(), DAY, 86_400_000.0, ReplayParams(pack_ms=300_000.0))
        self.assertEqual(sorted(plain), sorted(packed))
        for sid, (arrival, session) in packed.items():
            self.assertAlmostEqual(arrival, plain[sid][0] * 300_000.0 / 86_400_000.0, places=6)
            self.assertTrue(0.0 <= arrival < 300_000.0)
            a, _ = session_to_agent(session, ReplayParams(), arrival)
            b, _ = session_to_agent(session, ReplayParams(), plain[sid][0])
            self.assertEqual(a, b)  # no horizon: the agent's steps do not depend on its arrival
        order = lambda pool: [sid for sid, _ in sorted(pool.items(), key=lambda kv: (kv[1][0], kv[0]))]  # noqa: E731
        self.assertEqual(order(packed), order(plain))

    def test_options_are_checked(self) -> None:
        for kwargs, needle in (
            ({"min_session_ms": 0.0}, "min_session_ms must be a finite number above 0"),
            ({"pack_ms": math.nan}, "pack_ms must be a finite number above 0"),
            ({"burst": 0, "sched": True, "pack_ms": 1.0, "horizon_ms": 2.0}, "burst must be a whole number"),
            ({"burst": 2}, "a burst file needs fixed command times"),
            ({"burst": 2, "sched": True, "pack_ms": 5.0, "horizon_ms": 5.0}, "a burst file needs"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, needle):
                ReplayParams(**kwargs).validate()

    def test_id_holds_the_options_and_old_ids_stay(self) -> None:
        base = dict(idle_compression=1.0, horizon_ms=1_200_000.0, mark_over_horizon=True)
        old = default_workload_id(48, 42, parse_ts_ms("2026-06-01T14:00:00Z"), 10_800_000.0, ReplayParams(**base))
        self.assertEqual(old, "ghcp-n48-s42-0601T1400w10800f1h1200-mark")
        ids = {default_workload_id(1792, 44, parse_ts_ms("2026-06-01T14:00:00Z"), 10_800_000.0,
                                   ReplayParams(**base, **kw))
               for kw in ({"sched": True}, {"sched": True, "min_session_ms": 1_200_000.0},
                          {"sched": True, "min_session_ms": 1_200_000.0, "pack_ms": 300_000.0},
                          {"sched": True, "min_session_ms": 1_200_000.0, "pack_ms": 300_000.0, "burst": 32},
                          {"sched": True, "min_session_ms": 1_200_000.0, "pack_ms": 300_000.0, "burst": 8})}
        self.assertEqual(len(ids), 5)
        self.assertTrue(all(len(i) <= 48 for i in ids), ids)


def small_session(calls: list[tuple[int, int, int]], batches: list[tuple[int, int]]) -> dict:
    """A made-up session of one turn. A call is (start s, end s, prompt tokens), a batch of `read_file` is (start s, end s)."""
    def record(start_s: int, end_s: int) -> dict:
        return {"timestamp": format_ts(DAY + end_s * 1000.0), "duration_ms": (end_s - start_s) * 1000.0}

    return {"session_id": "small", "turns": [{
        "llm_calls": [dict(record(a, b), initiator_type="agent", tokens={"prompt": p, "completion": 10, "cached": 0})
                      for a, b, p in calls],
        "tool_batches": [dict(record(a, b), function_calls=[{"name": "read_file", "duration_ms": (b - a) * 1000.0}])
                         for a, b in batches],
    }]}


class TestTheClockFollowsTheTrace(unittest.TestCase):
    """Rule 12: two times of the trace that the plain file's keys do not hold in front of a tool."""

    def test_the_time_of_a_call_that_is_not_replayed_stays_on_the_clock(self) -> None:
        # Call [0,1], tool A [1,2], call [2,3], a call with no prompt count [3,63], tool B [63,64], call [64,65].
        # In the trace B starts 63 s after the session's start, 61 s after A ended: it is after idle.
        made_up = small_session([(0, 1, 100), (2, 3, 100), (3, 63, 0), (64, 65, 100)], [(1, 2), (63, 64)])
        plain, info = session_to_agent(made_up, ReplayParams(), 500.0)
        self.assertEqual((len(plain["calls"]), info["calls_not_replayed"]), (3, 1))
        # Without the option the file is as before: the call's time is in no key.
        self.assertEqual([(c["gap_ms"], c["gap_after_tool_ms"]) for c in plain["calls"]], [(0.0, 0.0)] * 3)
        body, _ = session_to_agent(made_up, SCHED, 500.0)
        a, b = body["calls"][1], body["calls"][2]
        self.assertEqual((a["sched_ms"], a["idle_before_ms"], a["tool"]["op"]), (1500.0, 1000.0, "sleep"))
        self.assertEqual((b["gap_ms"], b["sched_ms"], b["idle_before_ms"]), (60000.0, 63500.0, 61000.0))
        self.assertEqual(b["tool"], {"name": "read_file", "op": "analyze", "ms": 1000.0, "n_calls": 1})
        # Nothing else differs from the plain file.
        b_plain = dict(plain["calls"][2], gap_ms=60000.0, sched_ms=63500.0, idle_before_ms=61000.0,
                       tool=dict(plain["calls"][2]["tool"], op="analyze"))
        self.assertEqual(b, b_plain)
        # After a tool the call's time is the pause after that tool: call [0,1], tool A [1,2], a call with
        # no prompt count [2,42], call [42,43], tool B [43,44], call [44,45].
        made_up = small_session([(0, 1, 100), (2, 42, 0), (42, 43, 100), (44, 45, 100)], [(1, 2), (43, 44)])
        body, _ = session_to_agent(made_up, SCHED)
        self.assertEqual((body["calls"][1]["gap_after_tool_ms"], body["calls"][2]["sched_ms"],
                          body["calls"][2]["idle_before_ms"]), (40000.0, 43000.0, 41000.0))

    def test_the_tool_of_end_keeps_the_pause_in_front_of_it(self) -> None:
        # Call [0,1], tool A [1,2], call [2,3], nothing for 60 s, tool B [63,64], and the session ends.
        made_up = small_session([(0, 1, 100), (2, 3, 100)], [(1, 2), (63, 64)])
        plain, _ = session_to_agent(made_up, ReplayParams(), 500.0)
        self.assertEqual(plain["end"], {"tool": {"name": "read_file", "op": "sleep", "ms": 1000.0, "n_calls": 1},
                                        "gap_ms": 60000.0})
        body, _ = session_to_agent(made_up, SCHED, 500.0)
        self.assertEqual(body["end"], {"tool": {"name": "read_file", "op": "analyze", "ms": 1000.0, "n_calls": 1},
                                       "gap_ms": 60000.0, "sched_ms": 63500.0, "idle_before_ms": 61000.0})
        self.assertEqual(body["calls"], [dict(c, **({"sched_ms": 1500.0, "idle_before_ms": 1000.0} if c["tool"] else {}))
                                         for c in plain["calls"]])
        # With no pause in front of it, the tool of end starts at the end of the last call: tool B [3,4].
        made_up = small_session([(0, 1, 100), (2, 3, 100)], [(1, 2), (3, 4)])
        body, _ = session_to_agent(made_up, SCHED)
        self.assertEqual((body["end"]["sched_ms"], body["end"]["idle_before_ms"]), (3000.0, 1000.0))


class TestCheckFile(unittest.TestCase):
    """Rule 15: no tool command ends in the quiet time, every session idles to the horizon, and the least guest commands."""

    PLAIN = ReplayParams(sched=True, horizon_ms=300_000.0)
    QUIET = ReplayParams(sched=True, horizon_ms=300_000.0, quiet_ms=60_000.0)
    # Call [0,1], read A [1,4], call [4,5], read B [100,103] after 96 s of idle, call [103,104],
    # read C [238,241], call [241,242], read D [250,251], call [251,252]. C ends 1 s after the line of 240 s.
    LONG = small_session([(0, 1, 100), (4, 5, 100), (103, 104, 100), (241, 242, 100), (251, 252, 100)],
                         [(1, 4), (100, 103), (238, 241), (250, 251)])
    # Call [0,1], read A [1,4], call [4,5], read B [10,13], and the session ends after 13 s: B is the tool of `end`.
    SHORT = small_session([(0, 1, 100), (4, 5, 100)], [(1, 4), (10, 13)])
    ONE_TOOL = small_session([(0, 1, 100), (4, 5, 100)], [(1, 4)])
    LATE_TOOL = small_session([(0, 1, 100), (253, 254, 100)], [(250, 253)])

    def last_tool_end(self, body: dict) -> float:
        return max(c["sched_ms"] + c["tool"]["ms"] for c in body["calls"] if c["tool"] is not None)

    def test_a_tool_past_the_line_cuts_the_agent_and_the_agent_idles_to_the_horizon(self) -> None:
        for arrival in (0.0, 500.0):
            with self.subTest(arrival=arrival):
                plain, _ = session_to_agent(self.LONG, self.PLAIN, arrival)
                body, info = session_to_agent(self.LONG, self.QUIET, arrival)
                self.assertEqual(len(plain["calls"]), 5)
                # The kept steps are those of the file without the option: no op and no time changes.
                self.assertEqual(body["calls"], plain["calls"][:3])
                self.assertEqual([c["tool"]["op"] for c in body["calls"][1:]], ["analyze", "analyze"])
                self.assertEqual(self.last_tool_end(body), 103_000.0 + arrival)
                # The pause of `end` runs from the last tool's end to the horizon, and `end` has no tool.
                self.assertEqual(body["end"], {"tool": None, "gap_ms": 197_000.0 - arrival})
                self.assertEqual((info["calls"], info["agents_cut_by_first_calls"], convert.guest_commands(body)), (3, 0, 2))
        # With an arrival of 138 s, B ends at 241 s and is cut too: A is the last tool, and it ends at 142 s.
        body, _ = session_to_agent(self.LONG, self.QUIET, 138_000.0)
        self.assertEqual((len(body["calls"]), body["end"]["gap_ms"]), (2, 300_000.0 - 142_000.0))

    def test_a_guest_operation_counts_as_two_seconds_and_a_sleep_as_its_own_time(self) -> None:
        # Read B of 1 s after idle runs `analyze`. It starts at 238 s: 238 + 2 is the line, so it stays.
        at_line = small_session([(0, 1, 100), (4, 5, 100), (239, 240, 100)], [(1, 4), (238, 239)])
        body, _ = session_to_agent(at_line, self.QUIET)
        self.assertEqual((len(body["calls"]), body["calls"][2]["tool"]["op"], body["end"]["gap_ms"]), (3, "analyze", 61_000.0))
        # The same read one second later ends at 240 s in the trace, on the line, and 239 + 2 is past it: cut.
        past = small_session([(0, 1, 100), (4, 5, 100), (240, 241, 100)], [(1, 4), (239, 240)])
        body, _ = session_to_agent(past, self.QUIET)
        self.assertEqual((len(body["calls"]), body["end"]["gap_ms"]), (2, 296_000.0))
        # A sleep of 1 s at the same time (2 s after the tool before it) counts as 1 s and stays.
        sleep = small_session([(0, 1, 100), (4, 5, 100), (237, 238, 100), (240, 241, 100)],
                              [(1, 4), (236, 237), (239, 240)])
        body, _ = session_to_agent(sleep, self.QUIET)
        self.assertEqual([c["tool"]["op"] for c in body["calls"][1:]], ["analyze", "analyze", "sleep"])
        self.assertEqual(body["end"], {"tool": None, "gap_ms": 60_000.0})

    def test_the_tool_of_end_goes_and_a_short_session_idles_to_the_horizon(self) -> None:
        plain, _ = session_to_agent(self.SHORT, self.PLAIN)
        self.assertEqual((plain["end"]["tool"]["name"], plain["end"]["sched_ms"]), ("read_file", 10_000.0))
        body, _ = session_to_agent(self.SHORT, self.QUIET)
        self.assertEqual(body["calls"], plain["calls"])
        self.assertEqual(body["end"], {"tool": None, "gap_ms": 296_000.0})  # 13 s of trace, live for 300 s

    def test_a_session_with_no_tool_in_time_is_no_agent(self) -> None:
        with self.assertRaisesRegex(TraceError, "no tool command that ends before the quiet time"):
            session_to_agent(self.LATE_TOOL, self.QUIET)
        session_to_agent(self.LATE_TOOL, self.PLAIN)  # without the option it is an agent

    def test_the_least_guest_commands_select(self) -> None:
        sessions = [dict(s, session_id=sid) for sid, s in (("long", self.LONG), ("short", self.SHORT),
                                                         ("one", self.ONE_TOOL), ("late", self.LATE_TOOL))]

        def pool(**kw) -> list[str]:
            return sorted(window_candidates(sessions, DAY, 60_000.0, replace(self.QUIET, **kw)))

        self.assertEqual(pool(), ["long", "one", "short"])  # `late` has no tool in time
        self.assertEqual(pool(min_guest_commands=1), ["long", "one", "short"])
        self.assertEqual(pool(min_guest_commands=2), ["long"])  # one tool only is too few
        self.assertEqual(pool(min_guest_commands=3), [])
        self.assertEqual(pool(min_guest_commands=1, min_session_ms=200_000.0), ["long"])  # 13 s and 5 s are too short
        # Without the quiet time the tools after the line count: `long` has 3 (D is a sleep), `late` has 1.
        self.assertEqual(sorted(window_candidates(sessions, DAY, 60_000.0, replace(self.PLAIN, min_guest_commands=3))),
                         ["long"])
        params = replace(self.QUIET, min_guest_commands=1, mark_over_horizon=True)
        chosen = sample_candidates(window_candidates(sessions, DAY, 60_000.0, params), 3, 42)
        fleet, _ = build_fleet(chosen, params, 42, "t-check", DAY, 60_000.0)
        self.assertIn("; quiet_ms=60000.0; min_guest_commands=1", fleet["source"]["name"])
        for agent in fleet["agents"]:
            # From the file's keys: every command ends 60 s or more before the horizon, and the agent's own
            # end is at the horizon or later, also when its last call is answered at once.
            self.assertEqual(agent["end"]["tool"], None)
            self.assertLessEqual(self.last_tool_end(agent), 240_000.0)
            self.assertEqual(self.last_tool_end(agent) + agent["end"]["gap_ms"], 300_000.0)
            self.assertGreaterEqual(convert.guest_commands(agent), 1)

    def test_the_sample_and_the_id(self) -> None:
        plain_params = ReplayParams(sched=True, horizon_ms=600_000.0)
        params = replace(plain_params, quiet_ms=60_000.0)
        kept = 0
        for session in load_sample().values():
            try:
                plain, _ = session_to_agent(session, plain_params, 1234.5)
            except TraceError:
                continue
            try:
                body, _ = session_to_agent(session, params, 1234.5)
            except TraceError:
                continue
            kept += 1
            self.assertEqual(body["calls"], plain["calls"][:len(body["calls"])])
            self.assertIsNotNone(body["calls"][-1]["tool"])
            self.assertLessEqual(self.last_tool_end(body), 540_000.0)
            self.assertEqual(body["end"], {"tool": None, "gap_ms": round(600_000.0 - self.last_tool_end(body), 3)})
        self.assertEqual(kept, 9)  # of the 11 usable sessions of the sample
        base = dict(idle_compression=1.0, horizon_ms=300_000.0, mark_over_horizon=True, sched=True,
                    min_session_ms=300_000.0, pack_ms=30_000.0)
        start = parse_ts_ms("2026-06-01T14:00:00Z")
        ids = [default_workload_id(16, 42, start, 10_800_000.0, ReplayParams(**base, **kw))
               for kw in ({}, {"quiet_ms": 60_000.0}, {"quiet_ms": 60_000.0, "min_guest_commands": 3},
                          {"quiet_ms": 30_000.0, "min_guest_commands": 3})]
        self.assertEqual(ids[0], "ghcp-n16-s42-0601T1400w10800f1h300rc2fdf-mark")  # the id without the options stays
        self.assertEqual(ids[2], "ghcp-n16-s42-0601T1400w10800f1h300ra3cff-mark")  # the 16-VM check's file
        self.assertEqual(len(set(ids)), 4)

    def test_the_converter_gives_the_bytes_of_the_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = sample_data(root / "data")
            out = root / "out"
            out.mkdir()
            manifest = root / "m.manifest"
            manifest.write_text("T-CHK 3 1 2026-06-01T00:00:00Z 86400 600 28672 no 7 mark sched pack=300 quiet=60 guest=1\n",
                                encoding="utf-8")
            r = tool("fleets", "--manifest", str(manifest), "--data", str(data), "--out-dir", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            wid = built_rows(out / "fleets.built")[0][9]
            one = root / "one.json"
            r = tool("convert", "--data", str(data), "--window-start", "2026-06-01T00:00:00Z", "--window-s", "86400",
                     "--n", "3", "--seed", "7", "--horizon-s", "600", "--mark-over-horizon", "--sched",
                     "--pack-starts-s", "300", "--quiet-s", "60", "--min-guest-commands", "1", "--out", str(one))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(one.read_bytes(), (out / f"{wid}.json").read_bytes())
            self.assertEqual(json.loads(r.stdout)["workload_id"], wid)
            fleet = json.loads(one.read_text(encoding="utf-8"))
            for agent in fleet["agents"]:
                self.assertEqual(agent["end"], {"tool": None, "gap_ms": round(600_000.0 - self.last_tool_end(agent), 3)})
                self.assertLessEqual(self.last_tool_end(agent), 540_000.0)
                self.assertGreaterEqual(convert.guest_commands(agent), 1)
            # The options do not go with named sessions or without fixed times.
            r = tool("convert", "--data", str(data), "--session-ids", "x", "--sched", "--min-guest-commands", "1",
                     "--out", str(one))
            self.assertEqual(r.returncode, 2)
            self.assertIn("--min-guest-commands selects sessions of a window", r.stderr)
            r = tool("convert", "--data", str(data), "--window-start", "2026-06-01T00:00:00Z", "--window-s", "86400",
                     "--n", "3", "--horizon-s", "600", "--quiet-s", "60", "--out", str(one))
            self.assertEqual(r.returncode, 2)
            self.assertIn("a quiet time needs fixed command times and a horizon above it", r.stderr)


def session(sid: str, start_s: int) -> dict:
    """A made-up session: a call and a tool, then three returns after 95 s of idle, each a call and a read."""
    def at(s: float) -> str:
        return format_ts(DAY + (start_s + s) * 1000.0)

    def call(end_s: float, who: str) -> dict:
        return {"timestamp": at(end_s), "duration_ms": 1000.0, "initiator_type": who,
                "tokens": {"prompt": 100, "completion": 10, "cached": 0}}

    def batch(end_s: float, name: str) -> dict:
        return {"timestamp": at(end_s), "duration_ms": 1000.0, "function_calls": [{"name": name, "duration_ms": 1000.0}]}

    turns = [{"llm_calls": [call(1, "user")], "tool_batches": [batch(2, "run_in_terminal")]}]
    for j in (1, 2, 3):  # a call at 97 j s, and a read at 97 j + 1 s: 96 s after the tool before
        turns.append({"llm_calls": [call(97 * j + 1, "user")], "tool_batches": [batch(97 * j + 2, "read_file")]})
    turns.append({"llm_calls": [call(389, "user")], "tool_batches": []})
    return {"session_id": sid, "turns": turns}


class TestBursts(unittest.TestCase):
    """Rule 14 on 12 made-up sessions, with the first 2 kept in place of 48."""

    WINDOW = parse_ts_ms("2026-06-01T01:00:00Z")
    PARAMS = ReplayParams(sched=True, pack_ms=30_000.0, horizon_ms=400_000.0, burst=3)

    def selected(self) -> list[tuple[float, dict]]:
        sessions = [session(f"s{k:02d}", 3600 + k) for k in range(12)]
        pool = window_candidates(sessions, self.WINDOW, 60_000.0, self.PARAMS)
        return sample_candidates(pool, 12, 5)

    def test_the_instants(self) -> None:
        self.assertEqual(convert.burst_instants(self.PARAMS), (122_500.0, 215_000.0, 307_500.0))

    def test_b_sessions_return_within_100_ms_of_each_instant(self) -> None:
        before = self.selected()
        with mock.patch.object(convert, "BURST_FIRST_KEPT", 2):
            after = place_bursts(before, self.PARAMS, 5)
            again = place_bursts(before, self.PARAMS, 5)
        self.assertEqual(after, again)  # the same seed gives the same file
        old = {s["session_id"]: a for a, s in before}
        new = {s["session_id"]: a for a, s in after}
        self.assertEqual(set(old), set(new))  # the same sessions
        moved = {sid for sid in old if old[sid] != new[sid]}
        self.assertEqual(len(moved), 9)  # 3 x B: no session returns at an instant with its own arrival
        kept = [s["session_id"] for _, s in before[:2]]
        self.assertTrue(set(kept).isdisjoint(moved))
        self.assertTrue(all(before[1][0] < new[sid] < 30_000.0 for sid in moved))
        fleet, _ = build_fleet(after, self.PARAMS, 5, "t-burst", self.WINDOW, 60_000.0)
        counts = return_counts(fleet, self.PARAMS)
        self.assertEqual(counts["at_instants"], [3, 3, 3])
        for instant in convert.burst_instants(self.PARAMS):
            near = [s for a in fleet["agents"] for s in steps(a)
                    if "sched_ms" in s and s["idle_before_ms"] >= AFTER_IDLE_MS and instant <= s["sched_ms"] < instant + 100.0]
            self.assertEqual(len(near), 3)
            self.assertTrue(all(5.0 <= s["sched_ms"] - instant <= 95.0 for s in near))
            self.assertTrue(all(s["tool"]["op"] == "analyze" for s in near))
        # Inside each session nothing changes but the arrival.
        plain, _ = build_fleet(before, self.PARAMS, 5, "t-plain", self.WINDOW, 60_000.0)
        by_ref = {a["session_ref"]: a for a in plain["agents"]}
        for a in fleet["agents"]:
            b = by_ref[a["session_ref"]]
            self.assertEqual([c["prompt_tokens"] for c in a["calls"]], [c["prompt_tokens"] for c in b["calls"][: len(a["calls"])]])
            self.assertEqual([c["llm_ms"] for c in a["calls"]], [c["llm_ms"] for c in b["calls"][: len(a["calls"])]])

    def test_a_kept_session_at_an_instant_counts_and_one_too_many_stops_the_run(self) -> None:
        before = self.selected()
        # A session returns 98 s after its start. With an arrival of 24.55 s the first session of the
        # file, which is kept, returns 50 ms after the first instant.
        at_instant = [(24_550.0, before[0][1])] + before[1:]
        with mock.patch.object(convert, "BURST_FIRST_KEPT", 2):
            after = place_bursts(at_instant, self.PARAMS, 5)
            fleet, _ = build_fleet(after, self.PARAMS, 5, "t-burst", self.WINDOW, 60_000.0)
            self.assertEqual(return_counts(fleet, self.PARAMS)["at_instants"], [3, 3, 3])
            old = {s["session_id"]: a for a, s in at_instant}
            self.assertEqual(sum(1 for a, s in after if old[s["session_id"]] != a), 8)  # 2 + 3 + 3: one was there
            # Two kept sessions at one instant are more than a burst of 1.
            both = [(24_550.0, before[0][1]), (24_560.0, before[1][1])] + before[2:]
            with self.assertRaisesRegex(ValueError, "2 sessions return 122.5 s after the start with their own "
                                                    "arrivals, more than the burst of 1"):
                place_bursts(both, ReplayParams(sched=True, pack_ms=30_000.0, horizon_ms=400_000.0, burst=1), 5)

    def test_too_few_sessions_stop_the_run(self) -> None:
        with mock.patch.object(convert, "BURST_FIRST_KEPT", 2), self.assertRaisesRegex(ValueError, "the file has"):
            place_bursts(self.selected(), ReplayParams(sched=True, pack_ms=30_000.0, horizon_ms=400_000.0, burst=4), 5)
        with self.assertRaisesRegex(ValueError, "needs more than 48 sessions"):
            place_bursts(self.selected(), self.PARAMS, 5)


class TestBuildPrintsTheCounts(unittest.TestCase):
    """The build of a line of returning agents prints its counts and writes fleets.returns."""

    def test_counts_of_the_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = sample_data(root / "data")
            out = root / "out"
            out.mkdir()
            manifest = root / "m.manifest"
            manifest.write_text(E1_LINE + "\n" + "T-OLD 8 60 2026-06-01T00:00:00Z 86400 86400 28672 no 7\n", encoding="utf-8")
            r = tool("fleets", "--manifest", str(manifest), "--data", str(data), "--out-dir", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            rows = built_rows(out / "fleets.built")
            self.assertEqual([len(row) for row in rows], [19, 19])
            wid = rows[0][9]
            self.assertRegex(wid, r"^ghcp-n4-s7-0601T0000w86400f1h7200r[0-9a-f]{5}-mark$")
            fleet = json.loads((out / f"{wid}.json").read_text(encoding="utf-8"))
            # The counts, from the file alone.
            offered = real = no_class = ramp = no_class_all = 0
            for agent in fleet["agents"]:
                self.assertLess(agent["arrival_ms"], 300_000.0)
                for step, start, _ in file_clock(agent):
                    if step["idle_before_ms"] < AFTER_IDLE_MS:
                        continue
                    no_class_all += "no_class" in step["tool"]
                    if start < 300_000.0:
                        ramp += 1
                    elif start < 7_200_000.0:
                        offered += 1
                        real += step["tool"]["op"] != "sleep"
                        no_class += "no_class" in step["tool"]
            self.assertGreater(offered, 0)
            self.assertEqual(real, offered)
            line = [ln for ln in r.stdout.splitlines() if ln.startswith(wid)]
            self.assertEqual(line, [
                f"{wid}: 4 sessions; offered first commands after idle from 300 s to 7200 s: {offered} "
                f"({real} real operations, {no_class} of them with a tool of no class); in the whole file: "
                f"{offered + ramp} ({offered + ramp} real operations); sessions of 400 s or more: 5 of 11 in "
                f"the window (45.5%)"])
            returns = [ln.split() for ln in (out / "fleets.returns").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(returns[0][1:], ["experiments", "n", "idle_factor", "window_start", "window_s", "horizon_s",
                                              "context", "fit", "seed", "workload_id", *RETURN_COLUMNS.split()])
            self.assertEqual(len(returns), 2)  # the old line has no row here
            self.assertEqual(returns[1][:10], rows[0][:10])
            self.assertEqual(returns[1][10:], ["yes", "400", "300", "-", "11", "5", str(len(file_clock_all(fleet))),
                                               str(offered + ramp), str(offered + ramp), str(offered), str(real),
                                               str(no_class), "-"])
            # The converter with the same options gives the same bytes and the same counts.
            one = root / "one.json"
            r = tool("convert", "--data", str(data), "--window-start", "2026-06-01T00:00:00Z", "--window-s", "86400",
                     "--n", "4", "--seed", "7", "--horizon-s", "7200", "--mark-over-horizon", "--sched",
                     "--min-session-s", "400", "--pack-starts-s", "300", "--out", str(one))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(one.read_bytes(), (out / f"{wid}.json").read_bytes())
            summary = json.loads(r.stdout)
            self.assertEqual((summary["measured"], summary["measured_no_class"], summary["window_sessions"],
                              summary["long_sessions"]), (offered, no_class, 11, 5))
            # fleet_check prints the count of the file.
            r = tool("fleet_check", str(one))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn(f"{offered + ramp} of them after idle ({offered + ramp} real operations, {no_class_all} of them "
                          "with a tool of no class)", r.stdout)

    def test_manifest_words(self) -> None:
        line = parse_manifest(E1_LINE + " burst=8\n", TWO_DAYS)[0]
        self.assertEqual((line.sched, line.least_ms, line.pack_ms, line.burst, line.returns()),
                         (True, 400_000.0, 300_000.0, 8, True))
        plain = "T-A 4 1 2026-06-01T00:00:00Z 86400 7200 28672 no 1"
        self.assertFalse(parse_manifest(plain + "\n", TWO_DAYS)[0].returns())
        self.assertTrue(parse_manifest(plain + " least=10\n", TWO_DAYS)[0].returns())
        for words, needle in ((" pack=90000", "pack must not be above window_s"),
                              (" sched burst=0 pack=10", "burst must be a whole number"),
                              (" burst=2", "a burst file needs fixed command times"),
                              (" least=0", "min_session_ms must be a finite number above 0"),
                              (" least=x", "least session length 'x' is not a number"),
                              (" sched sched", "needs 9 fields"),
                              (" sched mark calls=2 least=1 pack=1 burst=1 draw=9000 quiet=1 guest=1 x", "needs 9 fields"),
                              # The two words of a check file (rule 15).
                              (" quiet=60", "a quiet time needs fixed command times and a horizon above it"),
                              (" sched quiet=7200", "a quiet time needs fixed command times and a horizon above it"),
                              (" sched quiet=0", "quiet_ms must be a finite number above 0"),
                              (" sched pack=10 quiet=60 burst=2", "a quiet time does not go with a burst"),
                              (" sched quiet=60 calls=2", "a quiet time does not go with a burst"),
                              (" guest=2", "min_guest_commands needs fixed command times"),
                              (" sched guest=0", "min_guest_commands must be a whole number, 1 or more"),
                              (" sched guest=1.5", "guest commands '1.5' is not an integer"),
                              (" sched quiet=60 quiet=60", "needs 9 fields")):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, needle):
                parse_manifest(plain + words + "\n", TWO_DAYS)
        check = parse_manifest(plain + " sched quiet=60 guest=3\n", TWO_DAYS)[0]
        self.assertEqual((check.quiet_ms, check.guest, check.returns()), (60_000.0, 3, True))
        self.assertNotEqual(check.pool_key(), parse_manifest(plain + " sched quiet=60 guest=2\n", TWO_DAYS)[0].pool_key())


def file_clock_all(fleet: dict) -> list:
    return [x for a in fleet["agents"] for x in file_clock(a)]


class TestTrackedReturns(unittest.TestCase):
    """The tracked manifest, fleets.built and fleets.returns of E1."""

    def test_the_first_rows_have_their_checksum_and_each_e1_line_has_its_counts(self) -> None:
        rows = built_rows(BUILT)
        # SHA-256 of the 99 rows of fleets.built that are not of returning agents, in their order. Runs
        # were made on these files, so a build gives the same ids and checksums: they keep 4 characters a token.
        old = hashlib.sha256("".join(" ".join(row) + "\n" for row in rows[:99]).encode("utf-8")).hexdigest()
        self.assertEqual(old, "a9cdc3fab247e823fd23a8e2cdf9232081ee23696c34380e0d7f2769376da008")
        self.assertTrue(all(len(row) == 19 for row in rows))
        lines = parse_manifest(MANIFEST.read_text(encoding="utf-8"), TWO_DAYS)
        every = [(line, row) for line, row in zip(lines, rows) if line.returns()]
        # 24 files of the repeats, 9 of the packing levels, 4 of the packing run, 5 of the smoke launch,
        # 1 of the 16-VM check
        self.assertEqual(len(every), 43)
        self.assertTrue(all(line.experiments.startswith("E1") for line, _ in every))
        self.assertFalse(any(line.returns() for line in lines[:99]))
        returns = [ln.split() for ln in RETURNS.read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
        self.assertEqual([r[:10] for r in returns], [row[:10] for _, row in every])
        # The smoke launch: five files of seed 42, by their names, sizes, horizons and counts.
        smoke = [(line.experiments, line.n, line.seed, line.horizon_ms, line.least_ms, line.pack_ms, line.burst, ret[19], ret[22])
                 for (line, _), ret in zip(every[37:42], returns[37:42])]
        self.assertEqual(smoke, [
            ("E1-T4", 48, 42, 600_000.0, 1_200_000.0, 300_000.0, None, "33", "-"),
            ("E1-T4", 24, 42, 600_000.0, 1_200_000.0, 300_000.0, None, "20", "-"),
            ("E1-LADDER", 32, 42, 480_000.0, 300_000.0, 30_000.0, None, "46", "-"),  # 13 sessions return twice
            ("E1-RAMP", 1472, 42, 300_000.0, 1_200_000.0, 300_000.0, None, "0", "-"),  # it ends with the packed starts
            ("E1-C0", 672, 42, 600_000.0, 1_200_000.0, 300_000.0, 32, "457", "32,32,32"),
        ])
        # The 16-VM check's file: a check file (rule 15), the last row of both tables, by its id and SHA-256.
        (line, row), ret = every[42], returns[42]
        self.assertEqual((line.experiments, line.n, line.seed, line.horizon_ms, line.least_ms, line.pack_ms, line.burst,
                          line.quiet_ms, line.guest), ("E1-VM16", 16, 42, 300_000.0, 300_000.0, 30_000.0, None, 60_000.0, 3))
        self.assertEqual(row[9:11], ["ghcp-n16-s42-0601T1400h300t1.52qb2481-mark",
                                     "7cfde71abe547d63fc843474112f44c5fffb8a24230e41abd00376b88b5547bc"])
        self.assertEqual((row[13], ret[16], ret[19], ret[22]), ("1025", "274", "13", "-"))  # pool, tool commands, measured
        self.assertFalse(any(ln.quiet_ms is not None or ln.guest is not None for ln, _ in every[:42]))
        self.assertTrue(all(ret[17] == ret[18] and ret[19] == ret[20] for ret in returns))  # every command after idle is real
        e1 = every[:37]
        for (line, _), ret in zip(e1, returns):
            with self.subTest(line=line.text):
                # Every first command after idle is a real operation; the 48-session files have 1,800 s.
                self.assertEqual((ret[10:14], ret[17] == ret[18], ret[19] == ret[20]),
                                 (["yes", "1200", "300", "-" if line.burst is None else str(line.burst)], True, True))
                self.assertEqual(line.horizon_ms, 1_800_000.0 if line.n == 48 else 1_200_000.0)
                self.assertGreaterEqual(int(ret[19]), 80)
                if line.burst is not None:
                    self.assertEqual(ret[22], ",".join([str(line.burst)] * 3))
        self.assertEqual(sorted({line.seed for line, _ in e1}), [42, 43, 44])
        self.assertEqual(sorted({line.n for line, _ in e1}),
                         [48, 128, 160, 256, 320, 384, 512, 672, 992, 1472, 1792, 2048, 2496])
        # The packing run's four counts: seed 42 only.
        self.assertEqual([(line.n, line.seed) for line, _ in e1 if line.n in (128, 256, 384, 512)],
                         [(128, 42), (256, 42), (384, 42), (512, 42)])


if __name__ == "__main__":
    unittest.main()
