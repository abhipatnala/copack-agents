"""E1, returning agents: each rule at its edges on rows written by hand, the decision rule's branches, and the figure."""
from __future__ import annotations

import copy
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock
from pathlib import Path

from analysis import e1_returns as e1
from analysis import new_numbers

REPO = Path(e1.__file__).resolve().parent.parent
CFG = e1.load_config()
T0 = 5_000_000_000  # CLOCK_MONOTONIC of a run's start, in ns
HALF = ("3", "0.50")
SESSIONS = {"real": 48, "0.12": 160, "0.25": 320, "0.50": 672, "0.75": 992, "1.10": 1472}
COLUMNS = ("schema", "run_id", "agent_id", "turn", "step", "op", "arrival_s", "start_s", "end_s", "wake_ms", "cmd_ms",
           "since_arrival_ms", "ok", "error", "sched_s", "idle_before_ms", "lease_wait_ms", "wake_kind", "restored_kb",
           "submit_late_ms", "server", "lost_cause")
REQUEST_COLUMNS = ("schema", "run_id", "agent_id", "call", "server", "submit_s", "ttft_ms", "end_s", "prompt_tokens",
                   "new_tokens", "gen_tokens", "ok", "error")


def cmd(agent: str, ms: float = 100.0, *, turn: int = 1, sched: float = 400.0, ok: int = 1, idle: object = 60000,
        op: str = "ANALYZE", server: str = "standin", step: int = 0, cause: str = "", error: str = "", run: object = 40.0) -> dict:
    """One row of commands.csv: a command that ends ``ms`` after its fixed time."""
    row = {"schema": e1.COMMANDS_SCHEMA, "run_id": "r", "agent_id": agent, "turn": turn, "step": step, "op": op,
           "arrival_s": sched, "start_s": sched, "end_s": round(sched + ms / 1000.0, 4), "wake_ms": 0, "cmd_ms": run,
           "since_arrival_ms": ms, "ok": ok, "error": error, "sched_s": sched, "idle_before_ms": idle, "lease_wait_ms": 0,
           "wake_kind": "thaw", "restored_kb": "", "submit_late_ms": 0, "server": server, "lost_cause": cause}
    return {k: str(v) for k, v in row.items()}


def cmds(n: int, ms: float = 100.0, *, bad: int = 0, prefix: str = "a", **more: object) -> list[dict]:
    """``n`` first commands after idle of ``n`` agents. The last ``bad`` of them failed."""
    return [cmd(f"{prefix}{i}", ms, **more) if i < n - bad else cmd(f"{prefix}{i}", ms, ok=0, error="command_failed", **more)
            for i in range(n)]


def result_row(failed_commands: int | None = None, **lost: int) -> dict:
    """The E1 counters of the harness's result row. ``lost``: sessions lost by cause."""
    by = {c: lost.get(c, 0) for c in e1.CAUSES}
    return {"lost_sessions": str(sum(by.values())), "failed_commands": str(sum(by.values()) if failed_commands is None else failed_commands),
            "wake_timeouts": str(by["wake_timeout"]), "command_timeouts": str(by["command_timeout"]),
            "lost_by_cause": " ".join(f"{c}={n}" for c, n in by.items())}


def req(agent: str, submit: float, ttft: object = 500.0, server: str = "real") -> dict:
    row = {"schema": e1.REQUESTS_SCHEMA, "run_id": "r", "agent_id": agent, "call": 0, "server": server, "submit_s": submit,
           "ttft_ms": ttft, "end_s": submit + 1, "prompt_tokens": 1000, "new_tokens": 100, "gen_tokens": 10, "ok": 1, "error": ""}
    return {k: str(v) for k, v in row.items()}


def cell(setup: str = "3", level: str = "0.50", repeat: int = 42, *, kind: str = "main", cfg: dict = CFG, name: str = "",
         commands: object = (), requests: object = (), **more: object) -> e1.Cell:
    rows = {k: more.pop(k) for k in ("freezes", "snapshots", "samples", "stand_ins", "sessions_of_file", "row") if k in more}
    meta = {"schema": e1.TAKEN["cell_schema"], "setup": setup, "kind": kind, "level": level, "repeat": repeat,
            "sessions": SESSIONS[level], **more}
    return e1.make_cell(name or f"{kind}-s{setup}-l{level}-r{repeat}", meta, cfg, commands=list(commands), requests=list(requests),
                        **rows)


def point(cells: list[e1.Cell], cfg: dict = CFG, key: tuple[str, str] = HALF) -> e1.Point:
    return e1.analyse(cells, cfg).points[key]


def three(counts: tuple[int, ...] = (100, 100, 100), bad: tuple[int, ...] = (0, 0, 0), ms: float = 100.0, **more: object) -> list[e1.Cell]:
    """Set-up 3 at the level 0.50 in the entry's three repeats."""
    return [cell("3", "0.50", r, commands=cmds(n, ms, bad=b), **more) for r, n, b in zip(CFG["repeats"], counts, bad)]


def freeze(start_s: float, end_s: float, **more: object) -> dict:
    rec = {"schema": e1.FREEZES_SCHEMA, "run_id": "r", "agent_id": "a", "kill_mono_ns": T0 + int(start_s * 1e9),
           "helper_start_mono_ns": T0 + int(start_s * 1e9), "durable_mono_ns": T0 + int(end_s * 1e9), "apply_ms": 0.0,
           "committed": True, "extents": 10, "merged_mb": 40.0, "slot_wait_ms": 2.0, "loss_window_ms": (end_s - start_s) * 1000,
           "io_gate_yields": 0, "helper_runs": 1}
    rec.update(more)
    return rec


def samples(seconds: int, kv_until: float, swap: tuple[tuple[float, float], ...] = ()) -> list[dict]:
    """One sample every 100 ms. The server reads KV until ``kv_until`` s, and the kernel swaps out in the ``swap`` spans."""
    rows, kv, out = [], 0, 0
    for i in range(seconds * 10 + 1):
        kv += 4096 if 0 < i <= round(kv_until * 10) else 0
        out += 1 if any(round(a * 10) < i <= round(b * 10) for a, b in swap) else 0
        rows.append({"sample_mono_ms": str((T0 + i * 100_000_000) / 1e6), "pswpout": str(out), "server_read_kb": str(kv // 1024),
                     "server_pids": "101 102"})
    return rows


def pre_cell(kv_s: float = 40.0, write_s: float = 8.0, hit_ms: float = 1300.0, clear_ms: float = 1000.0, tag: str = "C0",
             setup: str = "3", hits: int = 30, clears: int = 30, **more: object) -> e1.Cell:
    """A precondition cell: KV reads for ``kv_s`` s, one freeze write over the first ``write_s`` s of them."""
    requests = [req(f"h{i}", 0.1 + i * 0.01, hit_ms) for i in range(hits)]
    requests += [req(f"c{i}", write_s + 1 + i * 0.01, clear_ms) for i in range(clears)]
    more.setdefault("freezes", [freeze(0.0, write_s)])
    return cell(setup, "0.50", 42, kind="precondition", tag=tag, name=f"pre-{tag}", run_start_mono_ms=T0 / 1e6, window_start_s=0.0,
                window_end_s=60.0, requests=requests, samples=samples(60, kv_s), **more)


TTFT = {"3": (1000, 1000, 1000), "3A": (1040, 1040, 1040), "4": (800, 800, 800), "4G": (850, 850, 850),
        "4E": (1000, 1000, 1000), "4C": (5000, 5000, 5000)}


REQUESTS = 59  # real requests in each cell of the deciding level: the least from which condition 1 reads a p95


def level_cells(ttft: dict = TTFT, cmd_ms: dict | None = None, bad: dict | None = None, n_cmd: dict | None = None) -> list[e1.Cell]:
    """The cells of the deciding level: for each set-up the p95 time to first token of each repeat, and its commands."""
    out = []
    for setup, per in ttft.items():
        for repeat, value in zip(CFG["repeats"], per):
            n = (n_cmd or {}).get(setup, 300)
            out.append(cell(setup, "0.50", repeat, commands=cmds(n, (cmd_ms or {}).get(setup, 100.0), bad=(bad or {}).get(setup, 0)),
                            requests=[req(f"q{i}", 400 + i, value) for i in range(REQUESTS)]))
    return out


def decide(*cells: e1.Cell) -> e1.Decision:
    return e1.analyse(list(cells), CFG).decision


class TestPanelA(unittest.TestCase):
    def test_the_value_is_end_less_fixed_time_of_a_first_command_after_idle(self) -> None:
        rows = [cmd("a", 250.0), cmd("b", 250.0, idle=30000), cmd("c", 9000.0, idle=29999), cmd("d", 9000.0, step=1),
                cmd("e", 9000.0, idle=""), cmd("f", 9000.0, sched=299.9), cmd("g", 9000.0, sched=1200.0), cmd("h", 250.0, sched=300.0)]
        rows[4]["sched_s"] = ""
        got = e1.firsts(cell(commands=rows, window_start_s=300.0, window_end_s=1200.0), CFG)
        # The window holds its start (300 s) and not its end (1,200 s).
        self.assertEqual([(f.agent, f.ms, f.bad) for f in got], [("a", 250.0, False), ("b", 250.0, False), ("h", 250.0, False)])

    def test_a_failed_and_a_timed_out_command_count_as_the_limit(self) -> None:
        rows = [cmd("ok", 60000.0), cmd("late", 60000.1), cmd("failed", 5.0, ok=0, error="wake_timeout"),
                cmd("lost", 5.0, ok=0, error="session_lost")]
        got = {f.agent: (f.ms, f.bad) for f in e1.firsts(cell(commands=rows), CFG)}
        self.assertEqual(got, {"ok": (60000.0, False), "late": (60000.0, True), "failed": (60000.0, True), "lost": (60000.0, True)})

    def test_a_second_first_command_of_one_step_stops(self) -> None:
        with self.assertRaisesRegex(e1.E1Error, "a second first command"):
            e1.firsts(cell(commands=[cmd("a"), cmd("a")]), CFG)

    def test_a_p95_prints_with_100_in_each_repeat(self) -> None:
        p = point(three((100, 100, 100)))
        self.assertTrue(p.prints)
        self.assertEqual((p.offered, p.value, p.mark), (300, 100.0, "solid"))
        p = point(three((101, 100, 99)))
        self.assertEqual((p.offered, p.prints, p.value, p.mark), (300, False, None, "few"))
        self.assertIn("99 in the smallest repeat (rule 100)", p.why_not)

    def test_a_p95_prints_with_300_pooled_and_not_with_299(self) -> None:
        cfg = copy.deepcopy(CFG)
        cfg["repeats"] = [42, 43]  # two repeats: 100 in each does not give 300
        for counts, prints in (((150, 149), False), ((150, 150), True)):
            p = point([cell("3", "0.50", r, cfg=cfg, commands=cmds(n)) for r, n in zip(cfg["repeats"], counts)], cfg)
            self.assertEqual((p.offered, p.least_in_a_repeat >= 100, p.prints), (sum(counts), True, prints))
        self.assertIn("299 pooled (rule 300)", p_why := point(
            [cell("3", "0.50", r, cfg=cfg, commands=cmds(n)) for r, n in zip(cfg["repeats"], (150, 149))], cfg).why_not)
        self.assertNotIn("missing", p_why)

    def test_a_missing_repeat_prints_no_value_and_is_named(self) -> None:
        p = point(three((200, 200), (0, 0)))
        self.assertEqual((p.offered, p.prints, p.mark, p.why_not), (400, False, "few", "repeat 44 missing"))
        made = {n["macro"]: n["printed"] for n in e1.numbers(e1.analyse(three((200, 200), (0, 0)), CFG))}
        self.assertEqual((made["NumRetCopackOffHalfMark"], made["NumRetCopackOffHalfRepeats"]), ("0", "2"))
        self.assertNotIn("NumRetCopackOffHalfCmdMs", made)

    def test_a_point_is_hollow_above_1_percent_and_not_at_1_percent(self) -> None:
        self.assertEqual(point(three(bad=(1, 1, 1))).mark, "solid")  # 3 of 300
        self.assertEqual(point(three(bad=(2, 1, 1))).mark, "hollow")  # 4 of 300
        self.assertEqual(float(point(three(bad=(1, 1, 1))).bad_share), 1.0)

    def test_a_line_ends_with_a_cross_at_5_percent_and_not_below(self) -> None:
        self.assertEqual(point(three(bad=(5, 5, 4))).mark, "hollow")  # 14 of 300
        p = point(three(bad=(5, 5, 5)))  # 15 of 300
        self.assertEqual((p.mark, p.ends, float(p.bad_share)), ("cross", True, 5.0))

    def test_no_point_of_a_line_is_drawn_after_its_first_end(self) -> None:
        cells = [cell("3", lv, r, commands=cmds(100, bad=b)) for r in CFG["repeats"]
                 for lv, b in (("0.12", 0), ("0.25", 5), ("0.50", 0), ("0.75", 6))]
        res = e1.analyse(cells, CFG)
        self.assertEqual([res.points[("3", lv)].mark for lv in ("0.12", "0.25", "0.50", "0.75")], ["solid", "cross", "past", "past"])
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual([made[f"NumRetCopackOff{t}Mark"] for t in ("Eighth", "Quarter", "Half", "ThreeQuarters")], ["1", "3", "0", "0"])
        self.assertEqual(made["NumRetCopackOffHalfFailedPct"], "0.00")  # panel C keeps the level

    def test_a_failed_command_moves_the_p95_by_its_60_seconds(self) -> None:
        # The nearest rank: of 300, the p95 is the 285th value. 15 failures leave it a time, 16 make it 60,000 ms.
        self.assertEqual(point(three(bad=(5, 5, 5))).value, 100.0)
        self.assertEqual(point(three(bad=(6, 5, 5))).value, 60000.0)
        self.assertEqual(point(three(bad=(10, 10, 10))).value, 60000.0)

    def test_every_percentile_is_the_nearest_rank_a_value_that_a_command_had(self) -> None:
        self.assertEqual([e1.quantile([1, 2, 3, 4], q) for q in (0.25, 0.26, 0.5, 0.75, 0.76, 1.0)], [1, 2, 2, 3, 4, 4])
        self.assertEqual(e1.quantile(list(range(1, 301)), 0.95), 285)  # 0.95 x 300 is 285 exactly, not 286
        # The share is read as a decimal: 0.07 x 100 is 7, while the binary product is 7.000000000000001 (rank 8).
        self.assertEqual(e1.quantile(list(range(1, 101)), 0.07), 7)
        self.assertEqual(e1.quantile(list(range(1, 36)), 0.9), 32)  # ceil(31.5)
        self.assertEqual(e1.quantile([7.0], 0.95), 7.0)
        with self.assertRaises(ValueError):
            e1.quantile([], 0.95)
        values = [100.0] * 294 + [60000.0] * 16
        self.assertIn(e1.quantile(values, 0.95), values)  # 60,000 ms, not an interpolated 33,045 ms

    def test_a_setup_with_no_rows_has_no_value_and_the_report_says_so(self) -> None:
        res = e1.analyse(three(), CFG)
        p = res.points[("2", "0.50")]
        self.assertEqual((p.offered, p.mark, p.why_not, p.value), (0, "none", "no rows", None))
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetStockSnapHalfMark"], made["NumRetStockSnapHalfOffered"]), ("0", "0"))
        self.assertFalse([m for m in made if m.startswith("NumRetStockSnapHalf") and m[19:] not in ("Mark", "Offered")])
        self.assertRegex(e1.report(res), r"set-up 2 +level 0\.50 +sessions +none: no rows")

    def test_a_sleep_is_left_out_and_counted(self) -> None:
        cells = three()
        cells[0].commands.extend(cmds(7, 9000.0, prefix="s", op="SLEEP"))
        res = e1.analyse(cells, CFG)
        self.assertEqual((res.points[HALF].offered, res.points[HALF].value, res.sleeps[HALF]), (300, 100.0, 7))

    def test_each_repeat_has_its_own_value(self) -> None:
        cells = [cell("3", "0.50", r, commands=cmds(100, ms)) for r, ms in zip(CFG["repeats"], (100.0, 200.0, 300.0))]
        p = point(cells)
        self.assertEqual([p.repeat_value(r) for r in CFG["repeats"]], [100.0, 200.0, 300.0])
        made = {n["macro"]: n["printed"] for n in e1.numbers(e1.analyse(cells, CFG))}
        self.assertEqual([made[f"NumRetCopackOffHalfCmdMsRep{o}"] for o in ("One", "Two", "Three")], ["100", "200", "300"])

    def test_repeats_with_different_counts_of_sessions_are_pooled_and_placed_at_their_median(self) -> None:
        def made(counts: dict[int, int], cells: list[e1.Cell] | None = None) -> tuple[e1.Result, dict, str]:
            cells = cells or [cell("3", "0.50", r, commands=cmds(100), sessions=n) for r, n in counts.items()]
            res = e1.analyse(cells, CFG)
            return res, {n["macro"][len("NumRetCopackOffHalf"):]: n["printed"] for n in e1.numbers(res)
                         if n["macro"].startswith("NumRetCopackOffHalfSessions")}, e1.report(res)

        for counts, place in (({42: 704, 43: 640, 44: 672}, 672), ({42: 640, 43: 640, 44: 672}, 640), ({42: 704, 44: 640}, 640),
                              ({43: 672}, 672), ({42: 672, 43: 672, 44: 672}, 672)):
            res, macros, report = made(counts)
            self.assertEqual(res.sessions(HALF), place, counts)
            ordinal = {r: e1.ORDINALS[i] for i, r in enumerate(CFG["repeats"])}
            self.assertEqual(macros, {"Sessions": f"{place:,}", "SessionsLow": f"{min(counts.values()):,}",
                                      "SessionsHigh": f"{max(counts.values()):,}",
                                      "SessionsShared": "yes" if len(set(counts.values())) == 1 else "no",
                                      **{f"SessionsRep{ordinal[r]}": f"{n:,}" for r, n in counts.items()}}, counts)
            self.assertEqual(res.points[HALF].offered, 100 * len(counts))  # pooled over the repeats by the level
            differs = ("      the repeats offer different counts of sessions: " + ", ".join(f"repeat {r} {n}" for r, n in counts.items())
                       + f"; the point's place is their median by the nearest rank, {place}")
            self.assertEqual(differs in report, len(set(counts.values())) > 1, counts)
            self.assertIn(f"set-up 3   level 0.50  sessions {place:>6}: offered {100 * len(counts)}", report)
        self.assertIn("Each launch set its levels from its own 16-VM check, so the repeats' counts of sessions at one level can "
                      "differ.", report)
        # Counts that differ at one level and agree at another: each level has its own place and its own line.
        cells = ([cell("3", "0.50", r, commands=cmds(100), sessions=n) for r, n in zip(CFG["repeats"], (640, 672, 704))]
                 + [cell("3", "0.75", r, commands=cmds(100), sessions=992) for r in CFG["repeats"]])
        res = e1.analyse(cells, CFG)
        made_ = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made_["NumRetCopackOffHalfSessionsShared"], made_["NumRetCopackOffThreeQuartersSessionsShared"]), ("no", "yes"))
        # For the caption: the points that differ, with their lowest and highest counts, in words.
        self.assertEqual((made_["NumRetHostSessionsShared"], made_["NumRetHostSessionsSpans"]),
                         ("no", "the level 0.50, 640 to 704 sessions"))
        two = cells + [cell("4", "0.75", r, commands=cmds(100), sessions=n) for r, n in zip(CFG["repeats"], (960, 992, 1024))]
        self.assertEqual({n["macro"]: n["printed"] for n in e1.numbers(e1.analyse(two, CFG))}["NumRetHostSessionsSpans"],
                         "the level 0.50, 640 to 704 sessions; the level 0.75, 992 sessions (but set-up 4 960 to 1,024 sessions)")
        # The span of most set-ups leads, also when the first set-up is the one that differs.
        first = ([cell("1", "0.50", r, commands=cmds(100), sessions=n) for r, n in zip(CFG["repeats"], (640, 672, 704))]
                 + [cell(sid, "0.50", r, commands=cmds(100), sessions=672) for sid in ("2", "3") for r in CFG["repeats"]])
        self.assertEqual({n["macro"]: n["printed"] for n in e1.numbers(e1.analyse(first, CFG))}["NumRetHostSessionsSpans"],
                         "the level 0.50, 672 sessions (but set-up 1 640 to 704 sessions)")
        # Two launches that set other levels: every set-up of a level shares the span, so one item for each level.
        launches = [cell(sid, lv, r, commands=cmds(100), sessions=n + (32 if r == 42 else 0))
                    for sid in ("1", "2", "3", "4", "5") for lv, n in (("0.25", 320), ("0.50", 672), ("1.10", 1472))
                    for r in CFG["repeats"]] + [cell("1", "0.75", r, commands=cmds(100), sessions=992) for r in CFG["repeats"]]
        text = {n["macro"]: n["printed"] for n in e1.numbers(e1.analyse(launches, CFG))}["NumRetHostSessionsSpans"]
        self.assertEqual(text, "the level 0.25, 320 to 352 sessions; the level 0.50, 672 to 704 sessions; the level 1.10, "
                               "1,472 to 1,504 sessions")
        same = {n["macro"]: n["printed"] for n in e1.numbers(e1.analyse([c for c in cells if c.level == "0.75"], CFG))}
        self.assertEqual((same["NumRetHostSessionsShared"], "NumRetHostSessionsSpans" in same), ("yes", False))
        self.assertEqual(e1.report(res).count("the repeats offer different counts of sessions"), 1)
        # 300 pooled with 99 in one repeat: the counts differ, and the point still does not print by the rule of each repeat.
        cells = [cell("3", "0.50", r, commands=cmds(n), sessions=s) for r, n, s in zip(CFG["repeats"], (102, 99, 102), (640, 672, 704))]
        point = e1.analyse(cells, CFG).points[HALF]
        self.assertEqual((point.offered, point.prints, point.value), (303, False, None))

    def test_two_cells_for_one_place_stop(self) -> None:
        with self.assertRaisesRegex(e1.E1Error, "are both set-up 3, main, repeat 42"):
            e1.analyse([cell(name="one"), cell(name="two")], CFG)


class TestTheSecondHalfOfTheWindow(unittest.TestCase):
    def test_the_second_half_has_its_own_value_by_the_same_rule(self) -> None:
        # The window is 300 to 1,200 s: the second half starts at 750 s.
        cells = [cell("3", "0.50", r, window_start_s=300.0, window_end_s=1200.0,
                      commands=cmds(150, 100.0, sched=400.0) + cmds(99, 900.0, prefix="b", sched=749.9) + cmds(100, 500.0, prefix="c", sched=750.0))
                 for r in CFG["repeats"]]
        res = e1.analyse(cells, CFG)
        half = res.second[HALF]
        self.assertEqual((res.points[HALF].offered, half.offered, half.value), (1047, 300, 500.0))
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetCopackOffHalfCmdMsSecondHalf"], made["NumRetCopackOffHalfSecondHalfOffered"]), ("500", "300"))
        self.assertIn("the window's second half: offered 300, p95 500.0 ms", e1.report(res))
        cells[2].commands = cells[2].commands[:-1]  # 99 in one repeat: no value
        res = e1.analyse(cells, CFG)
        self.assertIsNone(res.second[HALF].value)
        self.assertNotIn("NumRetCopackOffHalfCmdMsSecondHalf", {n["macro"] for n in e1.numbers(res)})

    def test_the_48_level_halves_its_own_window(self) -> None:
        cells = [cell("3", "real", r, window_start_s=300.0, window_end_s=1800.0,
                      commands=cmds(10, 100.0, server="real", sched=1049.0) + cmds(10, 700.0, prefix="b", server="real", sched=1050.0))
                 for r in CFG["repeats"]]
        half = e1.analyse(cells, CFG).second[("3", "real")]
        self.assertEqual((half.offered, half.rule["quantile"], half.value), (30, 0.9, 700.0))

    def test_a_cell_with_no_window_gives_no_second_half(self) -> None:
        res = e1.analyse(three(), CFG)
        self.assertIsNone(res.second[HALF])
        self.assertIn("the window's second half: not read, a cell file gives no window", e1.report(res))


class TestTheRealSessions(unittest.TestCase):
    def test_the_headline_of_a_level_with_two_kinds_is_the_stand_in_sessions(self) -> None:
        cells = [cell("3", "0.50", r, commands=cmds(100, 100.0) + cmds(12, 900.0, prefix="r", server="real")) for r in CFG["repeats"]]
        res = e1.analyse(cells, CFG)
        real = res.real_points[HALF]
        self.assertEqual((res.points[HALF].offered, res.points[HALF].value), (300, 100.0))
        self.assertEqual((real.offered, real.rule["quantile"], real.value, real.mark), (36, 0.9, 900.0, "solid"))
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetCopackOffHalfRealCmdMs"], made["NumRetCopackOffHalfRealMark"]), ("900", "1"))

    def test_the_real_sessions_print_a_p90_with_30_pooled_and_10_in_each_repeat(self) -> None:
        for counts, prints in (((10, 10, 10), True), ((10, 10, 9), False), ((11, 10, 9), False)):
            cells = [cell("3", "0.50", r, commands=cmds(n, server="real")) for r, n in zip(CFG["repeats"], counts)]
            self.assertEqual(e1.analyse(cells, CFG).real_points[HALF].prints, prints, counts)

    def test_the_level_where_every_session_is_real_prints_a_pooled_p90(self) -> None:
        cells = [cell("3", "real", r, commands=cmds(10, 100.0, server="real") + [cmd(f"slow{r}", 5000.0, server="real")])
                 for r in CFG["repeats"]]
        res = e1.analyse(cells, CFG)
        p = res.points[("3", "real")]
        self.assertEqual((p.offered, p.rule["quantile"], p.prints), (33, 0.9, True))
        self.assertEqual(p.value, e1.quantile([100.0] * 30 + [5000.0] * 3, 0.9))
        self.assertEqual(res.real_points[("3", "real")].offered, 0)  # no second group at that level
        made = {n["macro"]: n for n in e1.numbers(res)}
        self.assertIn("p90", made["NumRetCopackOffRealCmdMs"]["formula"])
        self.assertEqual(made["NumRetCopackOffRealSessions"]["printed"], "48")


class TestStandInOperations(unittest.TestCase):
    FLEET = {"agents": [{"agent_id": "a0", "calls": [{"tool": None}, {"tool": {"op": "analyze", "no_class": True}}],
                         "end": {"tool": {"op": "analyze", "no_class": True}}},
                        {"agent_id": "a1", "calls": [{"tool": None}, {"tool": {"op": "analyze"}}], "end": {"tool": None}}]}

    def test_the_mark_is_read_by_agent_and_call_and_the_end_follows_the_last_call(self) -> None:
        self.assertEqual(e1.stand_in_tools(self.FLEET), {("a0", 1), ("a0", 2)})
        with self.assertRaisesRegex(e1.E1Error, "does not have agents"):
            e1.stand_in_tools({"agents": [{"agent_id": "a"}]})

    def test_the_second_value_leaves_the_marked_commands_out(self) -> None:
        marked = frozenset((f"m{i}", 1) for i in range(40))
        cells = [cell("3", "0.50", r, commands=cmds(100, 100.0) + cmds(40, 3000.0, prefix="m"), stand_ins=marked) for r in CFG["repeats"]]
        res = e1.analyse(cells, CFG)
        self.assertEqual((res.points[HALF].offered, res.points[HALF].value), (420, 3000.0))
        self.assertEqual((res.plain[HALF].offered, res.plain[HALF].value, res.stand_ins[HALF]), (300, 100.0, 120))
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetCopackOffHalfCmdMsNoStandIn"], made["NumRetCopackOffHalfStandInPct"]), ("100", "28.6"))
        self.assertIn("without the stand-in operations (120 of 420 offered = 28.6%): offered 300, p95 100.0 ms", e1.report(res))

    def test_the_second_value_follows_the_same_print_rule(self) -> None:
        marked = frozenset((f"a{i}", 1) for i in range(2))
        res = e1.analyse([cell("3", "0.50", r, commands=cmds(100), stand_ins=marked) for r in CFG["repeats"]], CFG)
        self.assertEqual((res.points[HALF].prints, res.plain[HALF].offered, res.plain[HALF].prints), (True, 294, False))
        self.assertNotIn("NumRetCopackOffHalfCmdMsNoStandIn", {n["macro"] for n in e1.numbers(res)})

    def test_a_cell_with_no_fleet_file_gives_no_second_value(self) -> None:
        cells = three()
        cells[0].stand_ins = frozenset()
        res = e1.analyse(cells, CFG)
        self.assertIsNone(res.plain[HALF])
        self.assertFalse([n for n in e1.numbers(res) if "StandIn" in n["macro"]])
        self.assertIn("without the stand-in operations: not read, a cell names no fleet file", e1.report(res))


class TestPanelsBAndCAndTheStrips(unittest.TestCase):
    def test_a_request_with_no_token_counts_as_120_seconds(self) -> None:
        requests = [req("a", 400, 800.0), req("b", 401, ""), req("c", 402, 120000.0), req("d", 403, 120000.1),
                    req("e", 404, 5.0, server="standin"), req("f", 100, 5.0)]
        got = e1.ttft_values(cell(requests=requests, window_start_s=300.0, window_end_s=1200.0), CFG)
        self.assertEqual(got, ([800.0, 120000.0, 120000.0, 120000.0], 2))

    def test_the_p95_of_first_token_times_needs_59_requests(self) -> None:
        for n, printed in ((58, None), (59, "700")):
            cells = [cell("3", "0.50", r, requests=[req(f"q{i}", 400 + i, 700.0) for i in range(n // 3 + (i < n % 3))])
                     for i, r in enumerate(CFG["repeats"])]
            made = {m["macro"]: m["printed"] for m in e1.numbers(e1.analyse(cells, CFG))}
            self.assertEqual((made["NumRetCopackOffHalfTtftRequests"], made.get("NumRetCopackOffHalfTtftMs")), (str(n), printed))
        # Panel B needs every planned repeat: 59 requests of one repeat give no value.
        cells = [cell("3", "0.50", 42, requests=[req(f"q{i}", 400 + i, 700.0) for i in range(59)])]
        self.assertNotIn("NumRetCopackOffHalfTtftMs", {m["macro"] for m in e1.numbers(e1.analyse(cells, CFG))})

    def test_the_share_of_failed_commands_and_the_lost_sessions_by_cause(self) -> None:
        cells = three()
        for c in cells:
            c.row = result_row()
        cells[0].row = result_row(wake_timeout=1, command_timeout=1, command_failed=1, failed_commands=5)
        cells[0].commands += [cmd("x", 0.0, ok=0, error="wake_timeout", cause="wake_timeout", op="WAKE"),
                              cmd("x", 0.0, turn=2, ok=0, error="session_lost", cause="wake_timeout"),
                              cmd("y", ok=0, error="command_failed", cause="command_failed"),
                              cmd("z", idle=10, ok=0, error="command_timeout", cause="command_timeout")]
        res = e1.analyse(cells, CFG)
        self.assertEqual((res.points[HALF].offered, res.points[HALF].bad), (303, 3))
        self.assertEqual(res.lost[HALF], {"wake_timeout": 1, "wake_failed": 0, "command_timeout": 1, "command_failed": 1})
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual(made["NumRetCopackOffHalfFailedPct"], "0.99")
        self.assertEqual(made["NumRetCopackOffHalfLostPct"], "0.15")  # 3 of 3 x 672 sessions
        self.assertEqual(made["NumRetCopackOffHalfLostWakeTimeoutPct"], "0.05")
        self.assertIn("lost sessions 3 of 2016 (wake_timeout 1, command_timeout 1, command_failed 1); result rows: failed_commands 5, "
                      "wake_timeouts 1, command_timeouts 1", e1.report(res))

    def test_a_row_with_ok_0_is_a_failure_and_never_a_time(self) -> None:
        # A row that did not run has end_s equal to sched_s, so end minus fixed time is 0 ms: it counts as the limit.
        rows = [cmd("lost", 0.0, ok=0, error="session_lost", cause="command_failed"),
                cmd("wake", 0.0, ok=0, error="wake_timeout", cause="wake_timeout", op="WAKE"), cmd("fine", 0.0)]
        self.assertEqual(rows[0]["end_s"], rows[0]["sched_s"])
        got = {f.agent: (f.op, f.ms, f.bad) for f in e1.firsts(cell(commands=rows), CFG)}
        self.assertEqual(got, {"lost": ("ANALYZE", 60000.0, True), "wake": ("WAKE", 60000.0, True), "fine": ("ANALYZE", 0.0, False)})

    def test_lost_sessions_come_from_the_row_counters_and_not_from_wake_rows(self) -> None:
        # A wake that failed in the warm-up: three session_lost rows and no WAKE row. A second session was lost with no
        # later tool step, so it has no command row at all. The row's counters say 2.
        rows = cmds(100) + [cmd("w", 0.0, turn=t, ok=0, error="session_lost", cause="wake_timeout") for t in (1, 2, 3)]
        c = cell(commands=rows, row=result_row(wake_timeout=1, command_failed=1, failed_commands=3))
        self.assertFalse([r for r in c.commands if r["op"] == "WAKE"])
        self.assertEqual(e1.lost_sessions(c), {"wake_timeout": 1, "wake_failed": 0, "command_timeout": 0, "command_failed": 1})
        self.assertEqual(e1.row_counters(c), {"failed_commands": 3, "wake_timeouts": 1, "command_timeouts": 0})
        self.assertEqual([f.bad for f in e1.firsts(c, CFG) if f.agent == "w"], [True, True, True])

    def test_a_cell_with_no_result_row_gives_no_lost_share(self) -> None:
        cells = three()
        for c in cells[1:]:
            c.row = result_row()
        res = e1.analyse(cells, CFG)
        made = {n["macro"] for n in e1.numbers(res)}
        self.assertNotIn("NumRetCopackOffHalfLostPct", made)
        self.assertIn("NumRetCopackOffHalfFailedPct", made)
        self.assertIn("lost sessions not read: no result row in main-s3-l0.50-r42", e1.report(res))

    def test_counters_that_do_not_add_up_stop(self) -> None:
        bad = result_row(wake_timeout=1)
        bad["lost_sessions"] = "2"
        with self.assertRaisesRegex(e1.E1Error, "adds up to 1, and lost_sessions is 2"):
            e1.lost_sessions(cell(row=bad))
        bad = result_row()
        bad["lost_by_cause"] = "wake_timeout=0 other=0"
        with self.assertRaisesRegex(e1.E1Error, "lost_by_cause names"):
            e1.lost_sessions(cell(row=bad))

    def test_the_run_time_of_a_command_prints_by_operation(self) -> None:
        commands = cmds(60, run=40.0) + cmds(60, prefix="p", op="PATCH_AND_TEST", run=900.0) + cmds(2, prefix="f", bad=2, run=5.0)
        res = e1.analyse([cell(commands=commands)], CFG)
        self.assertEqual({op: (len(v), max(v)) for op, v in res.run_ms[HALF].items()}, {"ANALYZE": (60, 40.0), "PATCH_AND_TEST": (60, 900.0)})
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetCopackOffHalfRunPatchAndTestPFiveZeroMs"], made["NumRetCopackOffHalfRunPatchAndTestPNineFiveMs"],
                          made["NumRetCopackOffHalfRunAnalyzeCommands"]), ("900", "900", "60"))

    def test_the_p95_prints_by_bins_of_the_idle_time(self) -> None:
        commands = (cmds(60, 100.0, idle=30000) + cmds(60, 200.0, prefix="b", idle=59999) + cmds(59, 300.0, prefix="c", idle=60000)
                    + cmds(10, 400.0, prefix="d", idle=899999) + cmds(70, 500.0, prefix="e", idle=900000))
        res = e1.analyse([cell(commands=commands)], CFG)
        self.assertEqual([len(v) for v in res.idle[HALF]], [120, 59, 10, 70])
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetCopackOffHalfIdleSixZeroMs"], made["NumRetCopackOffHalfIdleNineZeroZeroMs"],
                          made["NumRetCopackOffHalfIdleThreeZeroZeroCommands"]), ("300", "500", "10"))
        self.assertNotIn("NumRetCopackOffHalfIdleThreeZeroZeroMs", made)  # 10 values give no p95

    def test_the_bytes_of_freezes_and_snapshots_zswap_and_ksm_print_where_the_rows_hold_them(self) -> None:
        copack = cell("3", freezes=[freeze(1, 2), freeze(3, 4, merged_mb=88.0), freeze(5, 0, durable_mono_ns=0, helper_runs=2)],
                      zswap_ratio=3.0, ksm_pages_sharing=500, ksm_pages_shared=100, drive_written_mb=12.5)
        stock = cell("2", snapshots=[{"create_mono_ns": T0, "synced_mono_ns": T0 + 10, "snapshot_bytes": 672 * 2 ** 20}] * 2)
        plain = cell("1")
        res = e1.analyse([copack, stock, plain], CFG)
        got = res.extras[copack.name]
        self.assertEqual((got["freezes"], got["freezes_not_committed"], got["freezes_tried_again"], got["freeze_bytes"]),
                         (2, 1, 1, 128 * 2 ** 20))
        self.assertEqual((got["zswap_ratio"], got["ksm_sharing"], got["drive_written_mb"]), (3.0, 5.0, 12.5))
        self.assertEqual(res.extras[stock.name], {"snapshots": 2, "snapshot_bytes": 1344 * 2 ** 20})
        self.assertEqual(res.extras[plain.name], {})
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetCopackOffHalfFreezeGib"], made["NumRetStockSnapHalfSnapshotGib"], made["NumRetCopackOffHalfZswapRatio"],
                          made["NumRetCopackOffHalfKsmSharing"]), ("0.13", "1.31", "3.00", "5.00"))
        self.assertFalse([m for m in made if m.startswith("NumRetSwapTunedHalf") and m.endswith(("Gib", "Ratio", "Sharing"))])


class TestBursts(unittest.TestCase):
    def test_the_table_has_the_p95_and_the_worst_time_of_the_commands_at_the_instants(self) -> None:
        cells = [cell("3", "0.50", r, kind="burst", burst=32, burst_instants_s=[400.0, 600.0, 800.0],
                      commands=cmds(30, 100.0, sched=400.05) + [cmd("w", 7000.0, sched=600.1), cmd("early", 9.0, sched=399.9),
                                                                cmd("late", 9.0, sched=600.2), cmd("at", 8000.0, sched=800.0)])
                 for r in CFG["repeats"]]
        res = e1.analyse(cells, CFG)
        b = res.bursts[("3", 32)]
        # A command at the instant itself (800 s) and one 100 ms after an instant (600.1 s) are of the burst.
        self.assertEqual((len(b.values), max(b.values), sorted(b.values)[-4], b.bad, b.all_commands), (96, 8000.0, 7000.0, 0, False))
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetCopackOffBurstThreeTwoCommands"], made["NumRetCopackOffBurstThreeTwoWorstMs"]), ("96", "8,000"))
        self.assertEqual(made["NumRetCopackOffBurstThreeTwoPNineFiveMs"], e1._ms(e1.quantile(b.values, 0.95)))
        self.assertEqual(made["NumRetCopackOffBurstEightCommands"], "0")
        self.assertEqual(res.points[HALF].offered, 0)  # a burst cell is no point of the panels

    def test_a_burst_cell_with_no_instants_counts_every_command_and_says_so(self) -> None:
        res = e1.analyse([cell("1", "0.50", 42, kind="burst", burst=8, commands=cmds(24, bad=1))], CFG)
        self.assertEqual((len(res.bursts[("1", 8)].values), res.bursts[("1", 8)].bad, res.bursts[("1", 8)].all_commands), (24, 1, True))
        self.assertIn("no instants in the cell file", e1.report(res))
        self.assertNotIn("NumRetSwapTunedBurstEightPNineFiveMs", {n["macro"] for n in e1.numbers(res)})  # 24 values


class TestOverlap(unittest.TestCase):
    def cell(self, **more: object) -> e1.Cell:
        more.setdefault("run_start_mono_ms", T0 / 1e6)
        return cell(samples=more.pop("samples", samples(40, 20.0)), **more)

    def test_the_share_of_kv_read_time_with_a_freeze_a_snapshot_or_a_swap_out_in_flight(self) -> None:
        ov = e1.overlap(self.cell(freezes=[freeze(15, 25)]), CFG)
        self.assertEqual((ov.kv_read_s, ov.both_ns, ov.share_pct, ov.writes), (20.0, 5_000_000_000, 25.0, 1))
        snap = {"create_mono_ns": T0 + 5_000_000_000, "synced_mono_ns": T0 + 6_000_000_000, "snapshot_bytes": 1}
        ov = e1.overlap(self.cell(freezes=[freeze(15, 25)], snapshots=[snap], samples=samples(40, 20.0, swap=((2.0, 3.0),))), CFG)
        self.assertEqual((ov.share_pct, ov.writes), (35.0, 2))

    def test_a_freeze_writes_from_its_helpers_start_through_the_apply_step(self) -> None:
        f = freeze(15, 16, kill_mono_ns=T0, apply_ms=2000.0)  # the kill is long before the helper's start
        self.assertEqual(e1.overlap(self.cell(freezes=[f]), CFG).both_ns, 3_000_000_000)
        f = freeze(15, 16, helper_start_mono_ns=0, kill_mono_ns=T0 + 14_000_000_000)  # no helper stamp: from the kill
        self.assertEqual(e1.overlap(self.cell(freezes=[f]), CFG).both_ns, 2_000_000_000)
        ov = e1.overlap(self.cell(freezes=[freeze(15, 0, durable_mono_ns=0)]), CFG)  # no commit: no end stamp
        self.assertEqual((ov.both_ns, ov.writes, ov.uncommitted), (0, 0, 1))

    def test_only_the_window_counts(self) -> None:
        ov = e1.overlap(self.cell(freezes=[freeze(0, 40)], window_start_s=10.0, window_end_s=15.0), CFG)
        self.assertEqual((ov.kv_read_s, ov.share_pct), (5.0, 100.0))

    def test_a_request_overlaps_only_by_its_first_500_ms(self) -> None:
        requests = [req("long", 9.4, 20000.0), req("near", 9.6, 700.0), req("inside", 10.5, 800.0), req("after", 11.2, 900.0),
                    req("standin", 10.5, 1.0, server="standin"), req("none", 10.6, "")]
        ov = e1.overlap(self.cell(freezes=[freeze(10.0, 11.0)], requests=requests), CFG)
        # "long" waited 20 s, right across the write, and is not an overlap: its first 500 ms end before the write.
        self.assertEqual((ov.hit, ov.clear, ov.request_share_pct), ([700.0, 800.0, 120000.0], [20000.0, 900.0], 60.0))
        # The window's end: a submit 500 ms before the write's start overlaps it, and one 501 ms before does not.
        ov = e1.overlap(self.cell(freezes=[freeze(10.0, 11.0)], requests=[req("edge", 9.5, 1.0), req("before", 9.499, 2.0)]), CFG)
        self.assertEqual((ov.hit, ov.clear), ([1.0], [2.0]))

    def test_a_cell_with_no_clock_or_no_samples_says_why(self) -> None:
        self.assertEqual(e1.overlap(cell(samples=samples(1, 1.0)), CFG).why, "the cell file has no run_start_mono_ms")
        self.assertEqual(e1.overlap(cell(run_start_mono_ms=T0 / 1e6), CFG).why, "the cell has no samplers file")
        res = e1.analyse([cell()], CFG)
        self.assertIn("no overlap, the cell file has no run_start_mono_ms", e1.report(res))
        self.assertNotIn("NumRetCopackOffHalfKvReadSec", {n["macro"] for n in e1.numbers(res)})

    def test_the_cells_of_a_point_are_pooled(self) -> None:
        cells = [self.cell(repeat=r, freezes=[freeze(15, 15 + w)], requests=[req("q", 15.1, 600.0), req("p", 30.0, 500.0)])
                 for r, w in zip(CFG["repeats"], (1, 2, 6))]
        made = {n["macro"]: n["printed"] for n in e1.numbers(e1.analyse(cells, CFG))}
        # 1 + 2 + 5 s of writes in 60 s of KV reads: the third freeze runs past the reads' end at 20 s.
        self.assertEqual((made["NumRetCopackOffHalfKvReadSec"], made["NumRetCopackOffHalfOverlapPct"],
                          made["NumRetCopackOffHalfRequestOverlapPct"]), ("60.0", "13.3", "50.0"))


class TestWaitBudget(unittest.TestCase):
    def pre(self, chunks: object, **more: object) -> e1.Cell:
        requests = [req(f"q{i}", 10.0 * i, 5000.0) for i in range(6)] + [req("s", 0.0, 60000.0, server="standin")]
        c = pre_cell(freezes=[freeze(i, i + 0.5, **({} if chunks is None else {"chunks": chunks}), **more) for i in range(30)])
        c.requests = requests
        return c

    def test_the_wait_is_chunks_times_100_ms_times_the_share_of_time_with_a_waiting_request(self) -> None:
        self.assertEqual(e1.wait_share(self.pre(1), CFG), 0.5)  # 6 requests wait 5 s each in a window of 60 s
        on, off = e1.wait_budget(self.pre(800), CFG), e1.wait_budget(self.pre(600), CFG)
        self.assertEqual((on.merges, on.p95_s, on.on, on.by_extents), (30, 40.0, True, 0))
        self.assertEqual((off.p95_s, off.on), (30.0, False))  # the budget is on above 30 s, not at 30 s

    def test_extents_stand_in_for_a_record_with_no_chunk_count_and_the_report_says_so(self) -> None:
        got = e1.wait_budget(self.pre(None, extents=700), CFG)
        self.assertEqual((got.p95_s, got.on, got.by_extents), (35.0, True, 30))
        text = e1.report(e1.analyse([self.pre(None, extents=700)], CFG))
        self.assertIn("p95 over the 30 merges of chunks x 100 ms x that share = 35.0 s, against 30 s: the budget of 250 ms is on", text)
        self.assertIn("30 merges have no chunk count", text)

    def test_a_merge_with_neither_count_is_left_out_and_counted(self) -> None:
        c = self.pre(800)
        c.freezes += [freeze(30, 31, extents=None), freeze(32, 33, extents=None)]
        got = e1.wait_budget(c, CFG)
        self.assertEqual((got.merges, got.left_out, got.p95_s), (30, 2, 40.0))
        self.assertIn("2 merges have neither and are left out", e1.report(e1.analyse([c], CFG)))
        # The floor of 30 merges: 29 give no p95, and the report says why.
        c.freezes = c.freezes[1:30]
        got = e1.wait_budget(c, CFG)
        self.assertEqual((got.merges, got.p95_s, got.on), (29, None, False))
        self.assertIn("no p95: 29 merges, and the rule needs 30 or more", e1.report(e1.analyse([c], CFG)))
        c.freezes = [freeze(30, 31, extents=None)]
        self.assertIsNone(e1.wait_budget(c, CFG))

    def test_no_precondition_cell_gives_no_rule(self) -> None:
        res = e1.analyse(three(), CFG)
        self.assertIsNone(res.budget)
        self.assertIn("no precondition cell with merges and real requests", e1.report(res))


class TestDecisionRule(unittest.TestCase):
    def test_the_rule_is_not_read_without_a_precondition_cell_and_never_from_the_repeats(self) -> None:
        d = decide(*level_cells())
        self.assertEqual(d.outcome, e1.UNDECIDED)
        self.assertIn("Precondition: no cell C0 has rows. The rule is not read.", "\n".join(d.lines))
        self.assertNotIn("L2", e1.report(e1.analyse(level_cells(), CFG)))

    def test_the_precondition_is_read_from_set_up_3(self) -> None:
        d = decide(pre_cell(setup="4"), *level_cells())
        self.assertEqual(d.outcome, e1.UNDECIDED)
        self.assertIn("is set-up 4", "\n".join(d.lines))

    def test_the_precondition_is_read_from_the_cell_c0_alone(self) -> None:
        d = decide(pre_cell(tag="C0"), *level_cells())
        self.assertEqual(d.outcome, e1.KEEPS)
        self.assertIn("from the cell pre-C0 (C0), never from the repeats", "\n".join(d.lines))
        self.assertEqual((CFG["decision"]["precondition_cells"], sorted(e1.EXPERIMENT_IDS)),
                         (["C0"], [("burst", ""), ("main", ""), ("precondition", "C0"), ("screen", "")]))
        self.assertEqual(sorted(x for ids in e1.EXPERIMENT_IDS.values() for x in ids), ["E61", "E61", "E61s", "E61t"])
        # No launch writes a precondition cell with another tag: one stops, also beside a C0 cell with rows.
        for cells in ((pre_cell(tag="L2"),), (pre_cell(tag="C0"), pre_cell(kv_s=5.0, tag="L2")), (pre_cell(tag=""),)):
            with self.assertRaisesRegex(e1.E1Error, "a precondition cell has the tag '(L2)?', and the precondition is read from C0 only"):
                e1.analyse([*cells, *level_cells()], CFG)
        for text in (e1.__doc__, CFG["about"], json.dumps(CFG["decision"])):
            self.assertNotRegex(text, r"L2|E61r")

    def test_too_little_kv_read_time_is_not_testable(self) -> None:
        d = decide(pre_cell(kv_s=29.9, write_s=20.0), *level_cells())
        self.assertEqual(d.outcome, e1.NOT_TESTABLE)
        self.assertIn("for 29.9 s of the window; the rule asks for 30 s or more: FAILS", "\n".join(d.lines))
        self.assertEqual(decide(pre_cell(kv_s=30.0, write_s=20.0), *level_cells()).outcome, e1.KEEPS)

    def test_too_little_overlap_is_not_testable(self) -> None:
        d = decide(pre_cell(kv_s=40.0, write_s=3.9), *level_cells())
        self.assertEqual(d.outcome, e1.NOT_TESTABLE)
        self.assertIn("= 9.8%; the rule asks for 10% or more: FAILS", "\n".join(d.lines))
        d = decide(pre_cell(kv_s=40.0, write_s=4.0), *level_cells())
        self.assertEqual((d.outcome, d.numbers["PreOverlapPct"]), (e1.KEEPS, 10.0))

    def test_no_visible_cost_with_the_gate_off_is_not_testable(self) -> None:
        d = decide(pre_cell(hit_ms=1190.0), *level_cells())
        self.assertEqual(d.outcome, e1.NOT_TESTABLE)
        self.assertIn("ratio 1.19; the rule asks for 1.2 or more: FAILS", "\n".join(d.lines))
        self.assertEqual(decide(pre_cell(hit_ms=1200.0), *level_cells()).outcome, e1.KEEPS)
        # Version 3: each group needs 30 requests or more, else the rule is not read and prints both counts.
        for hits, clears in ((0, 30), (29, 30), (30, 29)):
            d = decide(pre_cell(hits=hits, clears=clears), *level_cells())
            self.assertEqual(d.outcome, e1.UNDECIDED, (hits, clears))
            self.assertIn(f"{hits} requests overlapped a write and {clears} did not; the check needs 30 or more in each group. "
                          "The rule is not read.", "\n".join(d.lines))
        self.assertEqual(decide(pre_cell(hits=30, clears=30), *level_cells()).outcome, e1.KEEPS)

    def test_set_up_4_keeps_the_promise_and_every_step_prints_its_numbers(self) -> None:
        d = decide(pre_cell(), *level_cells())
        text = "\n".join(d.lines)
        self.assertEqual((d.outcome, d.acts), (e1.KEEPS, "the gate"))
        for part in ("Decision rule, version 6: the level 0.50 decides", "Every percentile is the nearest rank", "wait budget of 250 ms",
                     "for 40.0 s of the window", "in 8.0 s of those 40.0 s = 20.0%",
                     "of the 30 requests with a write in flight in their first 500 ms is 1,300.0 ms, of the 30 others 1,000.0 ms, ratio 1.30",
                     "repeat 42: set-up 3 1,000.0 ms and again 1,040.0 ms (A/A difference 40.0 ms), set-up 4 800.0 ms, gain 220.0 ms: larger",
                     "condition 1 holds", "set-up 4 100.0 ms over 900 commands, set-up 3 100.0 ms over 1800 commands (both cells), 0.0% above",
                     "set-up 4 0 of 900 = 0.00%, set-up 3 0 of 1800 = 0.00%, 0.00 points above; the rule allows 0.5 points: holds",
                     "Outcome: set-up 4 keeps the promise.",
                     "mean gain of set-up 4 220.0 ms, of the gate-only arm 170.0 ms, of the order-only arm 20.0 ms",
                     "set-up 4 as coded (no wait budget), p95 time to first token by repeat: repeat 42 5,000.0 ms"):
            self.assertIn(part, text)
        made = {n["macro"]: n["printed"] for n in e1.numbers(e1.analyse([pre_cell(), *level_cells()], CFG))}
        self.assertEqual((made["NumRetRuleOutcome"], made["NumRetRuleActs"], made["NumRetRuleGainMsRepOne"], made["NumRetRuleAaMsRepOne"],
                          made["NumRetRulePreTtftRatio"], made["NumRetRulePreOverlapPct"], made["NumRetRulePreKvReadSec"]),
                         (e1.KEEPS, "the gate", "220.0", "40.0", "1.30", "20.0", "40.0"))

    def test_condition_1_fails_if_one_repeat_gains_no_more_than_its_a_a_difference(self) -> None:
        # Repeat 44: set-up 3 is 1,000 and 1,300 ms (A/A difference 300), set-up 4 is 850: the gain is 300, not larger.
        ttft = {**TTFT, "3A": (1040, 1040, 1300), "4": (800, 800, 850)}
        d = decide(pre_cell(), *level_cells(ttft))
        self.assertEqual(d.outcome, e1.FAILS)
        self.assertIn("gain 300.0 ms: NOT larger than the A/A difference", "\n".join(d.lines))
        self.assertIn("condition 1 FAILS", "\n".join(d.lines))
        self.assertEqual(decide(pre_cell(), *level_cells({**ttft, "4": (800, 800, 849)})).outcome, e1.KEEPS)
        # Every repeat counts, not only the last: here the first repeat alone gains no more than its A/A difference.
        first = {**TTFT, "3A": (1300, 1040, 1040), "4": (850, 800, 800)}
        d = decide(pre_cell(), *level_cells(first))
        self.assertEqual(d.outcome, e1.FAILS)
        self.assertIn("repeat 42: set-up 3 1,000.0 ms and again 1,300.0 ms (A/A difference 300.0 ms), set-up 4 850.0 ms, gain 300.0 ms: NOT",
                      "\n".join(d.lines))

    def test_condition_2_allows_a_first_command_10_percent_slower_and_no_more(self) -> None:
        self.assertEqual(decide(pre_cell(), *level_cells(cmd_ms={"4": 110.0})).outcome, e1.KEEPS)
        d = decide(pre_cell(), *level_cells(cmd_ms={"4": 111.0}))
        self.assertEqual(d.outcome, e1.FAILS)
        self.assertIn("11.0% above; the rule allows 10%: FAILS", "\n".join(d.lines))

    def test_condition_3_allows_half_a_point_more_failed_commands_and_no_more(self) -> None:
        # Set-up 4 has 400 commands in each repeat: 2 failed in each are 6 of 1,200 = 0.50%; set-up 3 has none.
        self.assertEqual(decide(pre_cell(), *level_cells(n_cmd={"4": 400}, bad={"4": 2})).outcome, e1.KEEPS)
        d = decide(pre_cell(), *level_cells(n_cmd={"4": 350}, bad={"4": 2}))  # 6 of 1,050 = 0.57%
        self.assertEqual(d.outcome, e1.FAILS)
        self.assertIn("0.57 points above; the rule allows 0.5 points: FAILS", "\n".join(d.lines))
        # A margin over set-up 3's own share: 1 failed in each cell of set-up 3 are 6 of 1,800 = 0.33%.
        self.assertEqual(decide(pre_cell(), *level_cells(n_cmd={"4": 350}, bad={"4": 2, "3": 1, "3A": 1})).outcome, e1.KEEPS)

    def test_which_part_acts(self) -> None:
        for gate, order, acts in ((850, 1000, "the gate"), (1000, 850, "the eviction order"), (850, 850, "both, not separated"),
                                  (1000, 1000, "both, not separated"), (910, 911, "the gate")):  # half of the gain of 220 is 110
            d = decide(pre_cell(), *level_cells({**TTFT, "4G": (gate,) * 3, "4E": (order,) * 3}))
            self.assertEqual((d.outcome, d.acts), (e1.KEEPS, acts), (gate, order))
        # Version 3: "which part acts" is read only when set-up 4 keeps the promise.
        for four in (1100, 1020, 900):  # no gain, a gain of exactly 0, and a gain of 120 with condition 3 failing below
            cells = level_cells({**TTFT, "4": (four,) * 3}, n_cmd={"4": 300}, bad={"4": 6 if four == 900 else 0})
            d = decide(pre_cell(), *cells)
            self.assertEqual((d.outcome, d.acts), (e1.FAILS, ""), four)
            self.assertIn('Which part acts: not read, because the outcome is not "set-up 4 keeps the promise".', "\n".join(d.lines))
            self.assertNotIn("GateArmGainMs", d.numbers)
        d = decide(pre_cell(), *level_cells({k: v for k, v in TTFT.items() if k != "4E"}))
        self.assertEqual((d.outcome, d.acts), (e1.KEEPS, "not read: an arm lacks a repeat"))
        # An arm with two of its three repeats is not read either.
        d = decide(pre_cell(), *[c for c in level_cells() if not (c.setup == "4E" and c.repeat == 43)])
        self.assertEqual((d.outcome, d.acts), (e1.KEEPS, "not read: an arm lacks a repeat"))

    def test_a_missing_cell_of_the_level_leaves_the_rule_unread(self) -> None:
        cells = [c for c in level_cells() if not (c.setup == "3A" and c.repeat == 43)]
        d = decide(pre_cell(), *cells)
        self.assertEqual(d.outcome, e1.UNDECIDED)
        self.assertIn("Too few: set-up 3A, repeat 43 (no cell)", "\n".join(d.lines))

    def test_too_few_commands_for_condition_2_leave_the_rule_unread(self) -> None:
        d = decide(pre_cell(), *level_cells(n_cmd={"4": 99}))
        self.assertEqual(d.outcome, e1.UNDECIDED)
        self.assertIn("Set-up 4: too few: 297 pooled", "\n".join(d.lines))

    def test_the_burst_cells_and_the_other_levels_are_not_part_of_the_rule(self) -> None:
        slow = [cell("4", "0.75", r, requests=[req(f"q{i}", 400 + i, 90000.0) for i in range(20)]) for r in CFG["repeats"]]
        slow += [cell("4", "0.50", r, kind="burst", burst=32, commands=cmds(96, bad=96)) for r in CFG["repeats"]]
        self.assertEqual(decide(pre_cell(), *level_cells(), *slow).outcome, e1.KEEPS)


class TestTheEntryOfTheConfig(unittest.TestCase):
    def test_the_entry_has_the_rules_of_the_plan(self) -> None:
        self.assertEqual((CFG["after_idle_ms"], CFG["command_timeout_ms"], CFG["ttft_timeout_ms"]), (30000, 60000, 120000))
        self.assertEqual(CFG["print_rule"], {"quantile": 0.95, "pooled": 300, "each_repeat": 100})
        self.assertEqual((CFG["hollow_above_pct"], CFG["line_ends_at_pct"], CFG["overlap_window_ms"]), (1, 5, 500))
        self.assertEqual([s["id"] for s in CFG["setups"] if s.get("line")], ["1", "2", "3", "4", "5"])
        d = CFG["decision"]
        self.assertEqual((d["version"], d["level"], d["min_kv_read_s"], d["min_overlap_pct"], d["min_ttft_ratio"],
                          d["command_p95_margin_pct"], d["failed_margin_points"], d["arm_share"], d["min_group_requests"]),
                         (6, "0.50", 30, 10, 1.2, 10, 0.5, 0.5, 30))
        self.assertEqual(CFG["wait_budget"], {"budget_ms": 250, "chunk_wait_ms": 100, "limit_s": 30, "min_merges": 30})
        self.assertEqual(CFG["percentile_rule"], "nearest rank")

    def test_the_main_build_loads_the_config_and_skips_the_entry(self) -> None:
        cfg = new_numbers.load_config(REPO / "analysis" / "contrasts.json")
        self.assertNotIn("returns", cfg.experiments)
        self.assertFalse([e for e in cfg.experiments if not re.fullmatch(r"E\d\d[a-z]?", e)])

    def test_a_wrong_entry_stops(self) -> None:
        for change, words in ((lambda c: c.update(extra=1), "takes exactly the keys"),
                              (lambda c: c["decision"].pop("level"), "decision takes exactly"),
                              (lambda c: c["setups"][0].update(token="CopackOff"), "used once"),
                              (lambda c: c["setups"][0].update(levels=["0.99"]), "names a level"),
                              (lambda c: c["setups"][0].update(colour="red"), "a set-up takes the keys"),
                              (lambda c: c.update(idle_bins_ms=[60000, 30000]), "rises from after_idle_ms"),
                              (lambda c: c["decision"].update(treatment="3"), "one set-up twice")):
            cfg = copy.deepcopy(CFG)
            change(cfg)
            with self.assertRaisesRegex(e1.E1Error, words):
                e1.check_config(cfg)

    def test_the_experiment_id_of_a_cell_matches_its_kind(self) -> None:
        for kind, tag, exp in (("main", "", "E61"), ("burst", "", "E61"), ("precondition", "C0", "E61s"),
                               ("screen", "", "E61t")):
            cell("3", "0.50", 42, kind=kind, tag=tag, experiment_id=exp)
        for kind, tag, exp in (("main", "", "E61s"), ("precondition", "C0", "E61r"), ("screen", "", "E61"), ("main", "", "E1"),
                               ("precondition", "L2", "E61r"), ("precondition", "L2", "E61s")):
            with self.assertRaisesRegex(e1.E1Error, f"experiment_id {exp} is not an id of a {kind} cell"):
                cell("3", "0.50", 42, kind=kind, tag=tag, experiment_id=exp)
        cell("3", "0.50", 42)  # a cell file with no id is not checked

    def test_a_cell_of_an_unknown_set_up_level_or_repeat_stops(self) -> None:
        for more, words in (({"setup": "9"}, "the set-up 9"), ({"repeat": 7}, "the repeat 7 is not one"), ({"kind": "extra"}, "the kind extra")):
            meta = {"setup": "3", "kind": "main", "level": "0.50", "repeat": 42, "sessions": 672, **more}
            with self.assertRaisesRegex(e1.E1Error, words):
                e1.make_cell("c", meta, CFG)
        with self.assertRaisesRegex(e1.E1Error, "needs setup, kind, level, repeat and sessions"):
            e1.make_cell("c", {"setup": "3"}, CFG)


def screen_cell(name: str, ms: float, bad: int = 0, kernel: object = 1, n: int = 200, **more: object) -> e1.Cell:
    meta = {"tuned_setting": name, **({} if kernel is None else {"kernel_values": kernel}), **more}
    return cell("1", "0.50", 42, kind="screen", name=f"screen-{name}", commands=cmds(n, ms, bad=bad), **meta)


class TestTheRunsOfALevel(unittest.TestCase):
    def test_the_separate_sessions_of_a_levels_files_print_and_the_runs_are_not_called_fleets(self) -> None:
        files = {42: frozenset("abcd"), 43: frozenset("abce"), 44: frozenset("abfg")}
        cells = [cell(s, "0.50", r, sessions_of_file=f) for s in ("3", "4") for r, f in files.items()]
        res = e1.analyse(cells, CFG)
        self.assertEqual(res.level_sessions("0.50"), ([4, 4, 4], 7))
        self.assertIsNone(res.level_sessions("0.75"))
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetLevelHalfRuns"], made["NumRetLevelHalfDistinctSessions"]), ("3", "7"))
        text = e1.report(res)
        self.assertIn("level 0.50 : 3 runs, sessions in each run's file 4, 4, 4, separate sessions in all of them 7", text)
        self.assertIn("the runs of a level share sessions and are not separate fleets", text)
        self.assertIn("level 0.75 : no fleet file named", text)

    def test_two_set_ups_of_one_run_on_other_files_stop(self) -> None:
        cells = [cell("3", "0.50", 42, sessions_of_file=frozenset("ab")), cell("4", "0.50", 42, sessions_of_file=frozenset("ac"))]
        with self.assertRaisesRegex(e1.E1Error, "name fleet files of other sessions"):
            e1.report(e1.analyse(cells, CFG))

    def test_a_fleet_file_gives_its_sessions_by_session_ref(self) -> None:
        fleet = {"agents": [{"agent_id": "t0", "session_ref": "x", "calls": [], "end": {}},
                            {"agent_id": "t1", "session_ref": "y", "calls": [], "end": {}}, {"agent_id": "t2", "calls": [], "end": {}}]}
        self.assertEqual(e1.file_sessions(fleet), {"x", "y", "t2"})


class TestTheHeadlineOfACell(unittest.TestCase):
    def test_cell_headline_gives_the_offered_count_the_failed_share_and_the_p95(self) -> None:
        rows = ([cmd(f"a{i}", 10.0 * (i + 1)) for i in range(95)] + cmds(5, prefix="f", bad=5) + cmds(4, 9.0, prefix="s", op="SLEEP")
                + cmds(7, 9.0, prefix="r", server="real"))
        h = e1.cell_headline(cell(commands=rows), CFG)
        # 100 offered (sleeps and the real sessions out), 5 failed at 60,000 ms, the 95th value 950 ms.
        self.assertEqual(h, e1.Headline(100, 5, 0.05, 950.0))
        self.assertEqual(e1.cell_headline(cell(commands=[]), CFG), e1.Headline(0, 0, None, None))
        allreal = e1.cell_headline(cell("3", "real", 42, commands=cmds(10, server="real") + cmds(3, prefix="x")), CFG)
        self.assertEqual(allreal.offered, 10)  # the all-real level's headline is its real sessions

    def test_the_screen_and_the_panel_read_the_same_rule(self) -> None:
        rows = [cmd(f"a{i}", 10.0 * (i + 1)) for i in range(98)] + cmds(2, prefix="f", bad=2)
        c = screen_cell("all8", 0.0, kernel=9, n=0)
        c.commands = rows
        res = e1.analyse([screen_cell("untuned", 1000.0, kernel=0), c], CFG)
        got = next(r for r in res.screen.rows if r["name"] == "all8")
        h = e1.cell_headline(c, CFG)
        self.assertEqual((got["offered"], got["bad"], got["failed_share"], got["p95_ms"]), (h.offered, h.failed, h.failed_share, h.p95_ms))
        self.assertEqual((h.offered, h.failed, h.p95_ms), (100, 2, 950.0))
        # The same rows as a main cell: the panel's pooled values over one repeat agree.
        p = e1.analyse([cell("3", "0.50", 42, commands=rows)], CFG).points[HALF]
        self.assertEqual((p.offered, p.bad, e1.quantile(p.by_repeat[42], 0.95)), (h.offered, h.failed, h.p95_ms))


class TestTheTunedScreen(unittest.TestCase):
    def test_each_candidate_and_the_choice_with_its_reasons(self) -> None:
        cells = [screen_cell("untuned", 1000.0, kernel=0), screen_cell("zswap_cap", 905.0, kernel=2),
                 screen_cell("all8", 900.0, kernel=9), screen_cell("ksm", 500.0, bad=2, kernel=3),
                 screen_cell("swapdrive", 100.0, kernel=1)]
        res = e1.analyse(cells, CFG)
        rows = {r["name"]: (r["offered"], r["bad"], r["failed_share"], r["p95_ms"], r["kernel_values"]) for r in res.screen.rows}
        self.assertEqual(rows["ksm"], (200, 2, 0.01, 500.0, 3))
        self.assertEqual(res.screen.choice.winner, "zswap_cap")
        text = e1.report(res)
        self.assertIn("ksm: offered 200, failed or timed out 2 = 1.00%, p95 500.0 ms, kernel values 3 (screen-ksm)", text)
        self.assertIn("tuned line: zswap_cap: p95 905 ms is within 10% of the best (900 ms, all8)", text)
        self.assertIn("lost: ksm: why: did not hold its sessions: 1.00%", text)
        self.assertIn("lost: swapdrive: why: cannot win", text)
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetScreenWinner"], made["NumRetScreenAllEightKernelValues"], made["NumRetScreenKsmFailedPct"],
                          made["NumRetScreenZswapCapCmdMs"]), ("zswap\\_cap", "9", "1.00", "905"))
        self.assertEqual(res.points[("1", "0.50")].offered, 0)  # a screen cell is no point of the panels

    def test_no_valid_candidate_gives_untuned_swap(self) -> None:
        res = e1.analyse([screen_cell("untuned", 1000.0, bad=4, kernel=0), screen_cell("all8", 900.0, bad=9, kernel=9)], CFG)
        self.assertEqual((res.screen.choice.winner, res.screen.choice.any_held), ("untuned", False))
        self.assertIn("untuned swap itself had 2.00% failed or timed out", e1.report(res))

    def test_the_recorded_lines_are_compared(self) -> None:
        cells = [screen_cell("untuned", 1000.0, kernel=0), screen_cell("all8", 500.0, kernel=9)]
        want = e1.analyse(cells, CFG).screen.choice.lines()
        for c in cells:
            c.meta["screen_choice_lines"] = want
        self.assertIn("the run script's recorded lines: the same", e1.report(e1.analyse(cells, CFG)))
        for c in cells:
            c.meta["screen_choice_lines"] = ["tuned line: untuned: other"]
        self.assertIn("recorded lines: DIFFERENT from the lines above:\n    tuned line: untuned: other", e1.report(e1.analyse(cells, CFG)))
        cells[0].meta["screen_choice_lines"] = want
        with self.assertRaisesRegex(e1.E1Error, "record two different choices"):
            e1.analyse(cells, CFG)

    def test_a_candidate_with_no_kernel_count_or_no_commands_gives_no_choice(self) -> None:
        res = e1.analyse([screen_cell("untuned", 1000.0, kernel=0), screen_cell("all8", 900.0, kernel=None),
                          screen_cell("ksm", 900.0, n=0)], CFG)
        self.assertIsNone(res.screen.choice)
        self.assertIn("no choice: fewer than 59 offered commands for ksm (0)", e1.report(res))
        self.assertNotIn("NumRetScreenWinner", {n["macro"] for n in e1.numbers(res)})
        res = e1.analyse([screen_cell("untuned", 1000.0, kernel=0), screen_cell("all8", 900.0, kernel=None)], CFG)
        self.assertIn("no choice: no kernel_values for all8", e1.report(res))
        # A candidate needs 59 commands: 58 gives no choice, 59 gives one.
        for n, chosen in ((58, False), (59, True)):
            res = e1.analyse([screen_cell("untuned", 1000.0, kernel=0, n=n), screen_cell("all8", 900.0, kernel=9)], CFG)
            self.assertEqual(res.screen.choice is not None, chosen, n)

    def test_bad_screen_cells_stop(self) -> None:
        with self.assertRaisesRegex(e1.E1Error, "names no tuned_setting"):
            e1.analyse([cell("1", "0.50", 42, kind="screen", commands=cmds(3))], CFG)
        with self.assertRaisesRegex(e1.E1Error, "the screen's rows: untuned: changes no kernel value"):
            e1.analyse([screen_cell("untuned", 1000.0, kernel=2)], CFG)
        with self.assertRaisesRegex(e1.E1Error, "two rows in the screen"):
            e1.analyse([screen_cell("ksm", 1.0, name_="a"), cell("1", "0.50", 42, kind="screen", name="other", commands=cmds(100),
                                                                    tuned_setting="ksm", kernel_values=3)], CFG)
        self.assertIsNone(e1.analyse(three(), CFG).screen)
        self.assertIn("The tuned screen: no screen cell.", e1.report(e1.analyse(three(), CFG)))

    def test_the_screen_follows_the_rule_of_choice_on_names_counts_and_the_untuned_row(self) -> None:
        untuned = screen_cell("untuned", 1000.0, kernel=0)
        for other, words in ((screen_cell("tuned_all8", 900.0, kernel=9), "the name 'tuned_all8', which is not one of: untuned, zswap"),
                             (screen_cell("all8", 900.0, kernel=9.0), "all8: kernel_values 9.0 is not a whole number"),
                             (screen_cell("all8", 900.0, kernel="9"), "all8: kernel_values '9' is not a whole number"),
                             (screen_cell("all8", 900.0, kernel=True), "all8: kernel_values True is not a whole number")):
            with self.assertRaisesRegex(e1.E1Error, "the screen's rows: .*" + words):
                e1.analyse([untuned, other], CFG)
        with self.assertRaisesRegex(e1.E1Error, "the screen has rows but none of untuned"):
            e1.analyse([screen_cell("all8", 900.0, kernel=9), screen_cell("ksm", 800.0, kernel=3)], CFG)
        from analysis import tuned_screen
        cells = [screen_cell(name, 1000.0 + i, kernel=0 if name == "untuned" else 1) for i, name in enumerate(tuned_screen.SCREEN)]
        self.assertEqual(e1.analyse(cells, CFG).screen.choice.winner, "untuned")  # all eleven names are taken


def text(d: e1.Decision) -> str:
    return "\n".join(d.lines)


class TestDecisionRuleVersionThree(unittest.TestCase):
    """Version 3 of the rule: its entrance, the VERIFY rule, and shapes that pin each quantile and edge."""

    def test_a_precondition_cell_that_lacks_an_input_leaves_the_rule_unread_and_names_it(self) -> None:
        for change, words in (
                (lambda c: setattr(c, "freezes", []), "no committed write record"),
                (lambda c: setattr(c, "freezes", [freeze(0.0, 0, durable_mono_ns=0)]), "no committed write record"),
                (lambda c: setattr(c, "requests", [r for r in c.requests if False]), "no request to the real server in its window"),
                (lambda c: setattr(c, "requests", [{**r, "server": "standin"} for r in c.requests]), "no request to the real server"),
                (lambda c: setattr(c, "t0_ns", T0 + 10 ** 15), "no sampler row inside its window on the run clock")):
            pre = pre_cell()
            change(pre)
            d = decide(pre, *level_cells())
            self.assertEqual(d.outcome, e1.UNDECIDED, words)
            self.assertIn(words, text(d))
            self.assertIn("The rule is not read.", text(d))
            self.assertNotIn(e1.NOT_TESTABLE, text(d))

    def test_two_precondition_cells_with_one_tag_stop(self) -> None:
        one, two = pre_cell(tag="C0"), pre_cell(tag="C0", kv_s=5.0)
        two.name = "pre-C0-again"
        for cells in ((one, two), (two, one)):
            with self.assertRaisesRegex(e1.E1Error, "are both precondition cells with the tag 'C0'"):
                e1.analyse([*cells, *level_cells()], CFG)

    def test_a_precondition_cell_at_another_level_is_not_read(self) -> None:
        for level in ("1.10", "real"):
            pre = pre_cell()
            pre.level = level
            d = decide(pre, *level_cells())
            self.assertEqual(d.outcome, e1.UNDECIDED)
            self.assertIn(f"is at the level {level}. The precondition is read at the level 0.50", text(d))

    def test_condition_1_reads_a_p95_only_from_59_requests_in_a_cell(self) -> None:
        cells = level_cells()
        short = next(c for c in cells if c.setup == "4" and c.repeat == 43)
        short.requests = short.requests[:58]
        d = decide(pre_cell(), *cells)
        self.assertEqual(d.outcome, e1.UNDECIDED)
        self.assertIn(f"Too few: set-up 4, repeat 43 ({short.name}: 58 requests). The rule is not read.", text(d))
        self.assertNotIn("GainMsRepOne", d.numbers)

    def test_condition_2_needs_offered_commands_in_both_cells_of_set_up_3_in_every_repeat(self) -> None:
        cells = level_cells()
        next(c for c in cells if c.setup == "3A" and c.repeat == 44).commands = []
        d = decide(pre_cell(), *cells)
        self.assertEqual(d.outcome, e1.UNDECIDED)
        self.assertIn("each needs offered commands in every repeat. None in: set-up 3A, repeat 44. The rule is not read.", text(d))

    def test_condition_2_with_too_few_commands_of_set_up_3(self) -> None:
        d = decide(pre_cell(), *level_cells(n_cmd={"3": 49, "3A": 49}))
        self.assertEqual(d.outcome, e1.UNDECIDED)
        self.assertIn("Set-up 3 (both cells): too few: 294 pooled (rule 300), 98 in the smallest repeat", text(d))

    def test_a_verify_that_failed_in_a_cell_of_the_rule_leaves_it_unread(self) -> None:
        cells = level_cells()
        bad = next(c for c in cells if c.setup == "3A" and c.repeat == 42)
        bad.commands.append(cmd("v", 5.0, turn=9, step=3, op="VERIFY", ok=0, error="command_failed", cause="command_failed", sched=500.0))
        d = decide(pre_cell(), *cells)
        self.assertEqual(d.outcome, e1.UNDECIDED)
        self.assertIn(f"A VERIFY answered not ok in {bad.name}: that cell lost sandbox state. The rule is not read.", text(d))
        swap = cell("1", "0.50", 42, commands=cmds(100) + [cmd("v", 5.0, turn=9, step=3, op="VERIFY", ok=0)])
        self.assertEqual(decide(pre_cell(), *level_cells(), swap).outcome, e1.KEEPS)  # set-up 1 is not a cell of the rule

    def test_the_p95_of_condition_1_is_the_nearest_rank_of_a_spread(self) -> None:
        spread = [10.0 * k for k in range(1, 60)]  # 10 to 590 ms: p50 300, p95 570, max 590
        cells = level_cells()
        for c in cells:
            if c.setup in ("3", "3A"):
                c.requests = [req(f"q{i}", 400 + i, 2 * x) for i, x in enumerate(spread)]
            elif c.setup == "4":
                c.requests = [req(f"q{i}", 400 + i, x) for i, x in enumerate(spread)]
        d = decide(pre_cell(), *cells)
        self.assertIn("repeat 42: set-up 3 1,140.0 ms and again 1,140.0 ms (A/A difference 0.0 ms), set-up 4 570.0 ms, gain 570.0 ms",
                      text(d))

    def test_the_mean_gain_is_the_mean_of_the_repeats(self) -> None:
        d = decide(pre_cell(), *level_cells({**TTFT, "4": (800, 700, 600)}))
        self.assertEqual((d.outcome, d.numbers["GainMs"]), (e1.KEEPS, 320.0))  # (220 + 320 + 420) / 3

    def test_the_precondition_groups_use_the_nearest_rank_p95(self) -> None:
        pre = pre_cell()
        pre.requests = ([req(f"h{i}", 0.1 + i * 0.01, 100.0 * (i + 1)) for i in range(30)]
                        + [req(f"c{i}", 9.0 + i * 0.01, 50.0 * (i + 1)) for i in range(30)])
        pre.requests[0]["ttft_ms"] = "130000"  # a late token counts as 120,000 ms in its group
        ov = e1.overlap(pre, CFG)
        # Of 30, the p95 is the 29th value: 3,000 ms among 200 to 3,000 and 120,000; 1,450 ms among 50 to 1,500.
        self.assertEqual((max(ov.hit), e1.quantile(ov.hit, 0.95), e1.quantile(ov.clear, 0.95)), (120000.0, 3000.0, 1450.0))
        self.assertIn("is 3,000.0 ms, of the 30 others 1,450.0 ms, ratio 2.07", text(decide(pre, *level_cells())))

    def test_a_p95_of_0_for_the_requests_with_no_write_leaves_the_rule_unread(self) -> None:
        d = decide(pre_cell(clear_ms=0.0), *level_cells())
        self.assertEqual(d.outcome, e1.UNDECIDED)
        self.assertIn("is 0.0 ms, so no ratio exists. The rule is not read.", text(d))

    def test_a_precondition_cell_with_no_rows_and_a_main_cell_with_a_tag_are_not_read(self) -> None:
        empty = cell("3", "0.50", 42, kind="precondition", tag="C0", name="pre-C0-empty")
        tagged = cell("3", "0.50", 42, kind="main", tag="C0", name="main-tagged", requests=[req("x", 400, 1.0)])
        rest = [c for c in level_cells() if not (c.setup == "3" and c.repeat == 42)]
        cells = [pre_cell(tag="C0"), *rest, tagged]
        self.assertEqual(e1.precondition_cell(cells, CFG).name, "pre-C0")
        self.assertIn("from the cell pre-C0 (C0)", text(e1.analyse(cells, CFG).decision))
        self.assertIsNone(e1.precondition_cell([empty, *rest, tagged], CFG))
        self.assertIn("Precondition: no cell C0 has rows. The rule is not read.", text(e1.analyse([empty, *rest, tagged], CFG).decision))


class TestTheOfferedSetOfTheFleetFile(unittest.TestCase):
    """The offered set is the fleet file's: a late set-up cannot drop its latest commands."""

    def tools(self, *items: tuple[str, int, float, str]) -> dict:
        return {(a, k): e1.FleetTool(sched_ms, 60000.0, op, False) for a, k, sched_ms, op in items}

    def cell(self, rows: list[dict], **more: object) -> e1.Cell:
        # The fleet's zero lies at 10 s on the run clock; the window is 310 s to 1,210 s; the file's horizon is 1,200 s.
        c = cell("3", "0.50", 42, commands=rows, window_start_s=310.0, window_end_s=1210.0,
                 row={**result_row(), "run_start_mono_ms": "1000.0", "t0_mono_ms": "11000.0"}, **more)
        c.fleet_tools = self.tools(("a", 1, 300000.0, "analyze"), ("b", 1, 500000.0, "analyze"), ("c", 1, 1139999.0, "analyze"),
                                   ("d", 1, 1140000.0, "analyze"), ("e", 1, 600000.0, "sleep"), ("f", 1, 700000.0, "patch_and_test"),
                                   ("g", 1, 299999.0, "analyze"))
        c.horizon_ms = 1200000.0
        return c

    def test_a_command_with_no_row_or_no_end_failed_and_the_last_60_s_are_left_out(self) -> None:
        rows = [cmd("a", 100.0, sched=310.0), cmd("e", 5.0, sched=610.0, ok=0, op="WAKE", error="wake_timeout"),
                cmd("f", 100.0, sched=710.0), cmd("d", 100.0, sched=1150.0)]
        rows[2]["end_s"] = ""
        got = {f.agent: (f.ms, f.bad, f.missing, f.op) for f in e1.firsts(self.cell(rows), CFG)}
        self.assertEqual(got, {"a": (100.0, False, False, "ANALYZE"), "b": (60000.0, True, True, "ANALYZE"),
                               "c": (60000.0, True, True, "ANALYZE"), "e": (60000.0, True, False, "SLEEP"),
                               "f": (60000.0, True, False, "ANALYZE")})  # the row's op, with no end: failed
        # d lies in the last 60 s before the horizon and g before the window: neither is offered, also with a row.
        res = e1.analyse([self.cell(rows)], CFG)
        self.assertEqual((res.points[HALF].offered, res.points[HALF].bad, res.never_offered[HALF], res.sleeps[HALF]), (4, 3, 2, 1))
        self.assertEqual({n["macro"]: n["printed"] for n in e1.numbers(res)}["NumRetCopackOffHalfNeverOffered"], "2")
        self.assertIn("never offered 2", e1.report(res))

    def test_the_fleet_zero_comes_from_the_rows_when_the_row_has_none(self) -> None:
        rows = [cmd("a", 100.0, sched=310.0), cmd("b", 100.0, sched=510.0)]
        c = self.cell(rows)
        c.row = result_row()
        self.assertEqual(e1.fleet_zero_s(c, e1._first_rows(c)), 10.0)
        rows[1]["sched_s"] = "511.0"
        with self.assertRaisesRegex(e1.E1Error, "put the fleet file's zero at 10.000 s and at 11.000 s"):
            e1.firsts(c, CFG)
        c.commands = []
        with self.assertRaisesRegex(e1.E1Error, "cannot be put on the run clock"):
            e1.firsts(c, CFG)

    def test_an_ok_row_that_ends_before_its_fixed_time_stops(self) -> None:
        rows = [cmd("a", -1.0, sched=310.0)]
        with self.assertRaisesRegex(e1.E1Error, "a command with ok 1 ends 1 ms before its fixed time"):
            e1.firsts(self.cell(rows), CFG)
        with self.assertRaisesRegex(e1.E1Error, "ends 1 ms before"):
            e1.firsts(cell(commands=rows), CFG)

    def test_a_command_that_ended_ok_after_the_limit_failed_at_the_limit(self) -> None:
        rows = [cmd("in", 60000.0), cmd("over", 60000.1), cmd("far", 95000.0)]
        got = {f.agent: (f.ms, f.bad) for f in e1.firsts(cell(commands=rows), CFG)}
        self.assertEqual(got, {"in": (60000.0, False), "over": (60000.0, True), "far": (60000.0, True)})
        self.assertTrue(all(r["ok"] == "1" for r in rows))  # each ended ok

    def test_steps_offered_over_1_s_late_are_counted_for_each_cell_and_stay_in_the_headline(self) -> None:
        rows = cmds(100, 10.0) + [cmd("late", 10.0), cmd("edge", 10.0), cmd("sleepy", 10.0, op="SLEEP")]
        rows[100]["submit_late_ms"], rows[101]["submit_late_ms"], rows[102]["submit_late_ms"] = "1000.1", "1000", "5000"
        c = cell(commands=rows)
        res = e1.analyse([c], CFG)
        self.assertEqual((res.points[HALF].offered, res.late[HALF], res.late_by_cell[c.name]), (102, 1, 1))
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual(made["NumRetCopackOffHalfLateOffered"], "1")
        self.assertIn(f"offered over 1000 ms late 1 (by cell: {c.name} 1)", e1.report(res))

    def test_with_no_fleet_file_the_last_60_s_of_the_window_are_left_out_too(self) -> None:
        rows = [cmd("a", 100.0, sched=1139.9), cmd("b", 100.0, sched=1140.0)]
        got = [f.agent for f in e1.firsts(cell(commands=rows, window_start_s=300.0, window_end_s=1200.0), CFG)]
        self.assertEqual(got, ["a"])

    def test_a_horizon_before_the_windows_end_cuts_the_offered_set(self) -> None:
        c = self.cell([cmd("a", 100.0, sched=310.0)])
        c.fleet_tools = self.tools(("a", 1, 300000.0, "analyze"), ("h", 1, 839999.0, "analyze"), ("i", 1, 840000.0, "analyze"),
                                   ("c", 1, 1139999.0, "analyze"))
        c.horizon_ms = 900000.0  # 910 s on the run clock, before the window's end at 1,210 s: the set ends 60 s earlier
        self.assertEqual([f.agent for f in e1.firsts(c, CFG)], ["a", "h"])

    def test_an_idle_time_of_exactly_30_s_is_after_idle_in_the_fleet_file_too(self) -> None:
        c = self.cell([])
        c.fleet_tools = {("at", 1): e1.FleetTool(300000.0, 30000.0, "analyze", False),
                         ("under", 1): e1.FleetTool(300000.0, 29999.0, "analyze", False)}
        self.assertEqual([f.agent for f in e1.firsts(c, CFG)], ["at"])

    def test_the_server_of_a_command_with_no_row_or_an_empty_one(self) -> None:
        # A row with an empty server: the agent's other rows name it, or else the level's headline group does.
        rows = [cmd("a", 100.0, sched=310.0, server=""), cmd("b", 100.0, sched=510.0, server=""),
                cmd("b", 100.0, turn=2, sched=520.0, step=1, server="real")]
        got = {f.agent: f.server for f in e1.firsts(self.cell(rows), CFG)}
        self.assertEqual((got["a"], got["b"], got["c"]), ("standin", "real", "standin"))  # c has no row at all
        self.assertEqual(e1.cell_headline(self.cell(rows), CFG).offered, 3)  # a, c and f: the stand-in ones
        # At the level where every session is real, an agent with no row is a real session.
        real = self.cell([])
        real.level = "real"
        self.assertEqual({f.server for f in e1.firsts(real, CFG)}, {"real"})
        self.assertEqual(e1.cell_headline(real, CFG), e1.Headline(4, 4, 1.0, 60000.0))

    def test_the_rows_fleet_zero_agrees_with_the_command_rows_to_1_ms_or_the_run_stops(self) -> None:
        rows = [cmd("a", 100.0, sched=310.0)]
        c = self.cell(rows)
        c.row["t0_mono_ms"] = "1000.0"  # the row puts the zero at 0 s, and the command row at 10 s
        with self.assertRaisesRegex(e1.E1Error, "the row puts the fleet file's zero at 0.000 s, and the command rows put it at 10.000 s"):
            e1.firsts(c, CFG)
        c.row["t0_mono_ms"] = "11001.0"  # 1 ms apart: read, with the row's zero
        self.assertEqual(e1.fleet_zero_s(c, e1._first_rows(c)), 10.001)
        c.row["t0_mono_ms"] = "11001.5"
        with self.assertRaisesRegex(e1.E1Error, "at 10.002 s, and the command rows put it at 10.000 s"):
            e1.firsts(c, CFG)
        c.row["t0_mono_ms"] = "10998.5"
        with self.assertRaisesRegex(e1.E1Error, "the row puts the fleet file's zero"):
            e1.firsts(c, CFG)
        # Every command row is held to the row's zero: one that agrees does not hide one that is later or earlier.
        for sched, words in ((511.0, "at 10.000 s, and the command rows put it at 10.000 s to 11.000 s"),
                             (509.0, "at 10.000 s, and the command rows put it at 9.000 s to 10.000 s")):
            with self.assertRaisesRegex(e1.E1Error, words):
                e1.firsts(self.cell(rows + [cmd("b", 100.0, sched=sched)]), CFG)
        # With no command row that joins the file, the row's zero is the only one, and it is used.
        alone = self.cell([])
        self.assertEqual(sorted(f.agent for f in e1.firsts(alone, CFG)), ["a", "b", "c", "e", "f"])


class TestDecisionRuleVersionFour(unittest.TestCase):
    """Version 4 of the rule: write stamps on another clock, and a failed VERIFY in each cell that a reading uses."""

    def unread(self, pre: e1.Cell, words: str) -> None:
        d = decide(pre, *level_cells())
        self.assertEqual(d.outcome, e1.UNDECIDED, words)
        self.assertIn(f"Precondition, from the cell pre-C0 (C0): {words}. The rule is not read.", text(d))
        self.assertNotIn(e1.NOT_TESTABLE, text(d))
        self.assertNotIn("PreKvReadSec", d.numbers)

    def test_write_stamps_on_another_clock_leave_the_rule_unread_and_are_never_not_testable(self) -> None:
        words = "no committed write span meets its window on the run clock"
        # The stamps of the one freeze record in ns under keys that end in _mono_ms, read by the reader's rule.
        in_ns = e1.ns_stamps({(k[:-3] + "_ms" if k.endswith("_mono_ns") else k): v for k, v in freeze(0.0, 8.0).items()}, "x")
        self.assertEqual(in_ns["durable_mono_ns"], (T0 + 8_000_000_000) * 1_000_000)
        self.unread(pre_cell(freezes=[in_ns]), words)
        # The one write 500 s before the run's start, and one after the window's end.
        self.unread(pre_cell(freezes=[freeze(-500.0, -492.0)]), words)
        self.unread(pre_cell(freezes=[freeze(60.001, 68.0)]), words)
        self.unread(pre_cell(freezes=[freeze(-500.0, -492.0), freeze(8.0, 8.0)]), words)  # a span of no length is no span
        # An uncommitted freeze inside the window is no committed span, and neither is a swap-out of the samplers.
        self.unread(pre_cell(freezes=[freeze(-500.0, -492.0), freeze(1.0, 0, durable_mono_ns=0)]), words)
        swapped = pre_cell(freezes=[freeze(-500.0, -492.0)])
        swapped.samples = samples(60, 40.0, swap=((0.0, 9.0),))
        self.assertGreater(e1.overlap(swapped, CFG).share_pct, 10.0)
        self.unread(swapped, words)

    def test_a_write_that_shares_time_with_the_window_is_read_and_too_little_overlap_is_still_not_testable(self) -> None:
        # 1 ns inside the window at either end, and a second of it: read, and 2.5% or less of the KV-read time.
        for spans in ([freeze(-4.0, 0.000000001)], [freeze(59.999999999, 68.0)], [freeze(-500.0, -492.0), freeze(59.0, 70.0)],
                      [freeze(3.0, 4.0)]):
            d = decide(pre_cell(freezes=spans), *level_cells())
            self.assertEqual(d.outcome, e1.NOT_TESTABLE, spans)
            self.assertNotIn("no committed write span", text(d))
        self.assertEqual(decide(pre_cell(), *level_cells()).outcome, e1.KEEPS)

    def test_a_span_that_only_touches_an_end_of_the_window_does_not_meet_it(self) -> None:
        words = "no committed write span meets its window on the run clock"
        self.unread(pre_cell(freezes=[freeze(-4.0, 0.0)]), words)  # it ends on the window's start
        self.unread(pre_cell(freezes=[freeze(60.0, 68.0)]), words)  # it starts on the window's end
        self.unread(pre_cell(freezes=[freeze(-4.0, 0.0), freeze(60.0, 68.0)]), words)
        # A window of no length shares time with no span, also one that lies over it.
        point = pre_cell(freezes=[freeze(0.0, 8.0)])
        point.window = (5.0, 5.0)
        d = decide(point, *level_cells())
        self.assertEqual(d.outcome, e1.UNDECIDED)
        self.assertIn(words, text(d))
        self.assertNotIn(e1.NOT_TESTABLE, text(d))

    def test_a_precondition_cell_with_no_window_leaves_the_rule_unread_and_names_that_cause(self) -> None:
        late = e1.ns_stamps({(k[:-3] + "_ms" if k.endswith("_mono_ns") else k): v for k, v in freeze(0.0, 8.0).items()}, "x")
        for freezes in ([freeze(-500.0, -492.0)], [late], [freeze(0.0, 8.0)]):  # on another clock twice, and on the run clock
            pre = pre_cell(freezes=freezes)
            pre.window = None
            d = decide(pre, *level_cells())
            self.assertEqual(d.outcome, e1.UNDECIDED, freezes)
            self.assertIn("Precondition, from the cell pre-C0 (C0): the cell file gives no window. The rule is not read.", text(d))
            self.assertNotIn(e1.NOT_TESTABLE, text(d))
            self.assertNotIn("PreKvReadSec", d.numbers)
        # Through the cell file: a null window, as a fleet file whose source line names no packed starts gives it.
        whole = pre_cell()
        made = e1.make_cell(whole.name, {**whole.meta, "window_start_s": None, "window_end_s": None}, CFG, commands=[],
                            requests=whole.requests, samples=whole.samples, freezes=whole.freezes)
        self.assertIsNone(made.window)
        self.assertIn("the cell file gives no window", text(decide(made, *level_cells())))

    def test_a_failed_verify_in_set_up_3_3a_or_4_at_the_level_leaves_the_rule_unread(self) -> None:
        verify = cmd("v", 5.0, turn=9, step=3, op="VERIFY", ok=0, error="command_failed", cause="command_failed", sched=500.0)
        for setup in ("3", "3A", "4"):
            cells = level_cells()
            bad = next(c for c in cells if c.setup == setup and c.repeat == 43)
            bad.commands.append(verify)
            d = decide(pre_cell(), *cells)
            self.assertEqual((d.outcome, d.acts), (e1.UNDECIDED, ""), setup)
            self.assertIn(f"A VERIFY answered not ok in {bad.name}: that cell lost sandbox state. The rule is not read.", text(d))
        # The same set-up at another level, and set-up 4 as coded at the level, are no cells of a reading.
        for setup, level in (("3", "0.75"), ("4", "0.25"), ("4C", "0.50")):
            other = cell(setup, level, 42, name="other", commands=cmds(100) + [verify],
                         requests=[req(f"q{i}", 400 + i, 5000) for i in range(REQUESTS)])
            cells = [c for c in level_cells() if (c.setup, c.repeat) != (setup, 42) or level != "0.50"]
            d = decide(pre_cell(), *cells, other)
            self.assertEqual((d.outcome, d.acts), (e1.KEEPS, "the gate"), (setup, level))

    def test_a_failed_verify_in_the_precondition_cell_leaves_the_rule_unread(self) -> None:
        pre = pre_cell()
        pre.commands.append(cmd("v", 5.0, turn=9, step=3, op="VERIFY", ok=0, sched=5.0))
        d = decide(pre, *level_cells())
        self.assertEqual(d.outcome, e1.UNDECIDED)
        self.assertIn("A VERIFY answered not ok in pre-C0: that cell lost sandbox state. The rule is not read.", text(d))
        self.assertNotIn("Precondition, from the cell", text(d))

    def test_a_failed_verify_in_a_cell_of_an_arm_leaves_which_part_acts_unread(self) -> None:
        verify = cmd("v", 5.0, turn=9, step=3, op="VERIFY", ok=0, sched=500.0)
        for setup in ("4G", "4E"):
            cells = level_cells()
            bad = next(c for c in cells if c.setup == setup and c.repeat == 44)
            bad.commands.append(verify)
            res = e1.analyse([pre_cell(), *cells], CFG)
            d = res.decision
            self.assertEqual((d.outcome, d.acts), (e1.KEEPS, "not read: an arm lost sandbox state"), setup)
            self.assertIn(f"Which part acts: not read. A VERIFY answered not ok in {bad.name}: that cell of an arm lost sandbox "
                          "state, so the parts are not separated.", text(d))
            self.assertNotIn("GateArmGainMs", d.numbers)
            self.assertIn("NumRetRuleOutcome", {n["macro"] for n in e1.numbers(res)})
        # An arm's cell at another level does not count, and with an outcome that is not kept the parts are not read at all.
        away = cell("4G", "0.25", 42, name="away", commands=cmds(100) + [verify])
        self.assertEqual(decide(pre_cell(), *level_cells(), away).acts, "the gate")
        cells = level_cells({**TTFT, "4": (1100, 1100, 1100)})
        next(c for c in cells if c.setup == "4G").commands.append(verify)
        d = decide(pre_cell(), *cells)
        self.assertEqual((d.outcome, d.acts), (e1.FAILS, ""))


class TestAFailedVerifyFromEitherSource(unittest.TestCase):
    VERIFY = cmd("v", 5.0, turn=9, step=3, op="VERIFY", ok=0, sched=500.0)

    def cells(self, setup: str, counter: object, rows: int) -> tuple[list[e1.Cell], e1.Cell]:
        cells = level_cells()
        bad = next(c for c in cells if c.setup == setup and c.repeat == 42)
        bad.commands += [dict(self.VERIFY, agent_id=f"v{i}") for i in range(rows)]
        bad.row = result_row(failed_commands=rows) if counter is None else {**result_row(failed_commands=rows), "verify_failed": str(counter)}
        return cells, bad

    def test_a_row_counter_of_0_does_not_hide_a_failed_verify_row_and_the_report_names_the_cell(self) -> None:
        for counter, rows, count, differs in ((0, 1, 1, True), (2, 0, 2, True), (1, 3, 3, True), (1, 1, 1, False), (None, 1, 1, False)):
            cells, bad = self.cells("4", counter, rows)
            self.assertEqual((e1.verify_failures(bad), e1.verify_sources(bad)), (count, (counter, rows)))
            res = e1.analyse([pre_cell(), *cells], CFG)
            self.assertEqual((res.decision.outcome, res.verify[("4", "0.50")]), (e1.UNDECIDED, count), (counter, rows))
            self.assertIn(f"A VERIFY answered not ok in {bad.name}: that cell lost sandbox state. The rule is not read.", text(res.decision))
            line = (f"The two sources of failed VERIFY checks disagree, and the larger count is taken, in: {bad.name} (the row's "
                    f"verify_failed is {counter}, and {rows} VERIFY rows have ok 0).")
            self.assertEqual(line in e1.report(res), differs, (counter, rows))
            self.assertEqual("disagree" in e1.report(res), differs)
        cells, good = self.cells("4", 0, 0)  # a counter of 0 and no failed VERIFY row: nothing lost
        res = e1.analyse([pre_cell(), *cells], CFG)
        self.assertEqual((res.decision.outcome, res.verify_differs, e1.verify_failures(good)), (e1.KEEPS, [], 0))

    def test_the_two_sources_count_for_an_arm_and_for_the_precondition_cell(self) -> None:
        cells, bad = self.cells("4G", 0, 1)
        self.assertEqual(decide(pre_cell(), *cells).acts, "not read: an arm lost sandbox state")
        pre = pre_cell(row={**result_row(), "verify_failed": "0"})
        pre.commands.append(self.VERIFY)
        res = e1.analyse([pre, *level_cells()], CFG)
        self.assertIn("A VERIFY answered not ok in pre-C0: that cell lost sandbox state. The rule is not read.", text(res.decision))
        self.assertIn("pre-C0 (the row's verify_failed is 0, and 1 VERIFY rows have ok 0)", e1.report(res))

    def test_the_line_of_set_up_4_as_coded_names_its_cell_with_a_failed_verify(self) -> None:
        for counter, rows in ((None, 1), (1, 0), (0, 1)):
            cells, bad = self.cells("4C", counter, rows)
            d = decide(pre_cell(), *cells)
            self.assertEqual((d.outcome, d.acts), (e1.KEEPS, "the gate"))
            self.assertIn("Beside the rule, set-up 4 as coded (no wait budget), p95 time to first token by repeat: repeat 42 5,000.0 ms, "
                          "repeat 43 5,000.0 ms, repeat 44 5,000.0 ms. A VERIFY answered not ok in "
                          f"{bad.name}: that cell lost sandbox state.", text(d))
        d = decide(pre_cell(), *level_cells())
        self.assertIn("repeat 44 5,000.0 ms.", d.lines[-1])
        self.assertNotIn("VERIFY", d.lines[-1])


def check_object(**more: object) -> dict:
    """The object of the 16-VM check's file, with the keys of the run script: 3.5 MiB for each VM at t0 and 4.0 after
    the guest commands, so a floor of 1,280 sessions."""
    got = {"vms": 16, "limit_mb": 131072, "kernel_reading": "after_tools", "kernel_mb": 64.0, "kernel_mib_per_vm": 4.0,
           "reading_at_t0": {"mono_ms": 1000.0, "kernel_mb": 56.0, "kernel_mib_per_vm": 3.5, "pswpout": 0},
           "reading_after_tools": {"mono_ms": 245000.0, "kernel_mb": 64.0, "kernel_mib_per_vm": 4.0, "pswpout": 0},
           "second_reading_why_not": "", "last_command_end_mono_ms": 238900.0, "t0_mono_ms": 1000.0, "fleet_horizon_ms": 300000.0,
           "after_tools_s": 5.0, "kernel_mib_per_vm_at_t0": 3.5, "kernel_mib_per_vm_upper_bound": 5.902344,
           "upper_bound_extra_mib": 1.902344, "fleet_file": "ghcp-n16-check-mark", "failed_because": [],
           "levels_from_this_value": {"all 48 sessions on the real server": 48, "0.12 of the floor": 160, "0.25 of the floor": 320,
                                      "0.50 of the floor": 640, "0.75 of the floor": 960, "1.10 of the floor": 1408}}
    got.update(more)
    return got


class TestTheSixteenVmCheck(unittest.TestCase):
    NAME = "one_host_e1_smoke_vm_check_x.json"
    NONE = {"NumRetHostCheckSmokeFiles": "0", "NumRetHostCheckSmokeState": "not read", "NumRetHostCheckRepeatsFiles": "0",
            "NumRetHostCheckRepeatsState": "not read", "NumRetHostCheckScreenFiles": "0", "NumRetHostCheckScreenState": "not read"}

    def made(self, *checks: e1.Check, cells: list[e1.Cell] | None = None) -> tuple[dict, str]:
        res = e1.analyse(three() if cells is None else cells, CFG, list(checks))
        return {n["macro"]: n["printed"] for n in e1.numbers(res) if n["macro"].startswith("NumRetHostCheck")}, e1.report(res)

    def test_both_readings_the_floor_and_the_sessions_of_each_level_print(self) -> None:
        ck = e1.make_check(self.NAME, check_object(run_tag="oh_x_e1_vm_check"), CFG)
        self.assertEqual((ck.why, ck.at_start, ck.after_tools, ck.upper, ck.floor, ck.vms), ("", 3.5, 4.0, 5.902344, 1280.0, 16))
        self.assertEqual((ck.last_end_s, ck.after_s, ck.horizon_s, ck.plan, ck.tag_stem), (237.9, 6.1, 300.0, "e1_smoke", "oh_x_"))
        self.assertEqual(ck.levels, {"real": 48, "0.12": 160, "0.25": 320, "0.50": 640, "0.75": 960, "1.10": 1408})
        cells = three(run_tag="oh_x_s42_e1_1_1_main_n672") + [cell("3", "0.75", 42, run_tag="oh_y_s42_e1_1_1_main_n992")]
        made, report = self.made(ck, cells=cells)
        token = {lv["name"]: lv["token"] for lv in CFG["levels"]}
        one = "NumRetHostCheckSmokeOne"
        want = {**self.NONE, "NumRetHostCheckSmokeFiles": "1", one + "State": "read", one + "Vms": "16",
                one + "Reading": "after the guest commands", one + "KernelMibAtStart": "3.500", one + "KernelMibAfterTools": "4.000",
                one + "KernelMibUpperBound": "5.902", one + "UpperBoundExtraMib": "1.902", one + "FloorSessions": "1,280",
                one + "FloorSessionsAtUpperBound": "867", one + "AfterToolsSec": "6.1", one + "AnswersFrom": "not written",
                **{f"{one}Level{token[k]}Sessions": f"{n:,}" for k, n in ck.levels.items()}}
        del want["NumRetHostCheckSmokeState"]  # a plan with a file has no "not read"
        self.assertEqual(made, want)
        for line in (
                f"The 16-VM check of the first launch ({self.NAME}), kernel memory of the group of sandboxes with 16 VMs: the reading "
                "at t0 3.500 MiB for each VM, the reading after the sessions' guest commands 4.000 MiB for each VM.",
                "  the second reading set the levels of this launch. The floor: 5120 MiB divided by 4.000 MiB = 1,280.0 sessions.",
                "  sessions of each level: real 48, 0.12 160, 0.25 320, 0.50 640, 0.75 960, 1.10 1408.",
                "  cells of this launch under the folder of runs: 3, of the repeats 42, 43, 44.",
                "  cells of this launch at the level 0.50 offer 672 sessions, and its check gives 640.",
                "The 16-VM check of a launch of the repeats: not read. No file one_host_e1_vm_check_*.json is under the folder of runs.",
                "The 16-VM check of the screen's launch: not read. No file one_host_e1_screen_vm_check_*.json is under the folder of "
                "runs.",
                "  limit 1, what the 16 VMs ran before the reading: the sessions of the fleet file ghcp-n16-check-mark, whose last "
                "command ended 237.9 s after t0, with the reading 6.1 s after that end and a horizon of 300.0 s. It is not the mix "
                "of commands of a main cell.",
                "  limit 2: the reading is a lower bound for a VM that ran tests for longer than the check's sessions did.",
                "  limit 3, the plan's upper bound beside it: 5.902 MiB for each VM (1.902 MiB more, the page tables of the whole "
                "guest), a floor of 867.5 sessions."):  # 5120 / 5.902344 = 867.4520
            self.assertIn(line, report)
        same = e1.make_check(self.NAME, check_object(run_tag="oh_x_e1_vm_check", levels_from_this_value={
            **check_object()["levels_from_this_value"], "0.50 of the floor": 672}), CFG)
        self.assertNotIn("cells of this launch at the level", self.made(same, cells=cells)[1])
        # A check that names no run tag of the form, and cells with no run tag: no cell is set beside it.
        for check, some in ((e1.make_check(self.NAME, check_object(), CFG), cells), (ck, three()),
                            (e1.make_check(self.NAME, check_object(run_tag="e1_vm_check"), CFG), cells)):
            self.assertNotIn("cells of this launch", self.made(check, cells=some)[1])

    def test_each_launch_has_its_own_levels_and_the_report_says_where_the_repeats_differ(self) -> None:
        levels = check_object()["levels_from_this_value"]
        first = e1.make_check(self.NAME, check_object(), CFG)
        a = e1.make_check("one_host_e1_vm_check_a.json", check_object(), CFG)
        b = e1.make_check("one_host_e1_vm_check_b.json", check_object(levels_from_this_value={**levels, "0.50 of the floor": 672}), CFG)
        void = e1.make_check("one_host_e1_vm_check_c.json", check_object(failed_because=["the row has freezes 2"]), CFG)
        screen = e1.make_check("one_host_e1_screen_vm_check_x.json", check_object(), CFG)
        with tempfile.TemporaryDirectory() as d:  # the order of the folders does not set the order of the launches
            for i, (name, ck) in enumerate((("b", b), ("c", void), ("x", screen), ("a", a), ("s", first))):
                (Path(d) / name).mkdir()
                (Path(d) / name / ck.name).write_text(json.dumps(
                    check_object(**({"levels_from_this_value": {**levels, "0.50 of the floor": 672}} if ck is b else
                                    {"failed_because": ["the row has freezes 2"]} if ck is void else {}))), encoding="utf-8")
            read = e1.read_checks(d, CFG)
        self.assertEqual([c.name for c in read], [first.name, a.name, b.name, void.name, screen.name])
        made, report = self.made(*read)
        self.assertEqual({k: v for k, v in made.items() if k.endswith(("Files", "State", "LevelHalfSessions"))}, {
            "NumRetHostCheckSmokeFiles": "1", "NumRetHostCheckSmokeOneState": "read", "NumRetHostCheckSmokeOneLevelHalfSessions": "640",
            "NumRetHostCheckRepeatsFiles": "3", "NumRetHostCheckRepeatsOneState": "read",
            "NumRetHostCheckRepeatsOneLevelHalfSessions": "640", "NumRetHostCheckRepeatsTwoState": "read",
            "NumRetHostCheckRepeatsTwoLevelHalfSessions": "672", "NumRetHostCheckRepeatsThreeState": "void",
            "NumRetHostCheckScreenFiles": "1", "NumRetHostCheckScreenOneState": "read", "NumRetHostCheckScreenOneLevelHalfSessions": "640"})
        self.assertEqual(report.count("The level "), 1)  # the one level that differs, with each count
        self.assertIn("The level 0.50: the checks of the repeats' launches give different counts of sessions: 640 "
                      "(one_host_e1_vm_check_a.json), 672 (one_host_e1_vm_check_b.json). No one count stands for the repeats.", report)
        self.assertIn("The 16-VM check of a launch of the repeats (one_host_e1_vm_check_c.json): void. the row has freezes 2.", report)
        self.assertIn("The 16-VM check of the screen's launch (one_host_e1_screen_vm_check_x.json), kernel memory", report)
        self.assertEqual(report.count("the second reading set the levels of this launch."), 4)
        # Repeats' launches that agree, and a first launch that differs from them: no line, each launch has its own levels.
        other = e1.make_check(self.NAME, check_object(levels_from_this_value={**levels, "0.50 of the floor": 704}), CFG)
        again = e1.make_check("one_host_e1_vm_check_b.json", check_object(), CFG)
        self.assertNotIn("different counts", self.made(other, a, again, void)[1])
        # A file whose levels the run script refused, beside a good launch: void, and the rest of the run is read.
        refused = e1.make_check("one_host_e1_vm_check_d.json", check_object(levels_from_this_value={}), CFG)
        made, report = self.made(first, a, refused)
        self.assertEqual((made["NumRetHostCheckRepeatsTwoState"], made["NumRetHostCheckRepeatsOneLevelHalfSessions"]), ("void", "640"))
        self.assertIn("The 16-VM check of a launch of the repeats (one_host_e1_vm_check_d.json): void. the run script set no levels "
                      "from this value.", report)

    def test_limit_1_says_when_the_last_command_ended_before_t0(self) -> None:
        early = e1.make_check(self.NAME, check_object(last_command_end_mono_ms=-3700.0), CFG)
        self.assertEqual(early.last_end_s, -4.7)
        self.assertIn("whose last command ended 4.7 s before t0, which a real check does not do (a fault of the file), with the "
                      "reading 248.7 s after that end", self.made(early)[1])
        self.assertIn("whose last command ended 237.9 s after t0, with", self.made(e1.make_check(self.NAME, check_object(), CFG))[1])
        self.assertIn("whose last command ended 0.0 s after t0, with",
                      self.made(e1.make_check(self.NAME, check_object(last_command_end_mono_ms=1000.0), CFG))[1])

    def test_a_void_check_prints_as_void_with_its_reason_and_no_level(self) -> None:
        grew = "pswpout grew by 3 between the two readings: a guest page was swapped out"
        for more, why in (
                ({"failed_because": [grew], "kernel_mib_per_vm": None, "levels_from_this_value": {}}, grew),  # a void second reading
                ({"failed_because": [grew]}, grew),  # the file still holds a value and levels: none of them prints
                ({"reading_after_tools": None, "kernel_mib_per_vm": None, "second_reading_why_not": "no sample in the window",
                  "failed_because": ["no second reading after the sessions' guest commands: no sample in the window"]},
                 "no second reading after the sessions' guest commands: no sample in the window"),  # one reading
                ({"reading_after_tools": None, "second_reading_why_not": "no sample in the window"},
                 "no second reading after the sessions' guest commands: no sample in the window"),  # one reading, no reason listed
                ({"reading_at_t0": None}, "no reading at the fleet's t0"),
                ({"kernel_reading": "peak_of_window"}, "the file's kernel_reading is 'peak_of_window' and its kernel_mib_per_vm is 4.0: "
                                                       "no reading set the levels"),
                ({"kernel_mib_per_vm": None}, "the file's kernel_reading is 'after_tools' and its kernel_mib_per_vm is None: no "
                                              "reading set the levels"),
                # The run script's level rule refused the value (20 MiB for each VM: the lowest level at or below 48): no
                # reason and no levels, and the launch ended with exit code 4.
                ({"kernel_mib_per_vm": 20.0, "kernel_mib_per_vm_upper_bound": 21.902344, "levels_from_this_value": {},
                  "reading_after_tools": {**check_object()["reading_after_tools"], "kernel_mib_per_vm": 20.0}},
                 "the run script set no levels from this value")):
            ck = e1.make_check(self.NAME, check_object(**more), CFG)
            self.assertEqual((ck.why, ck.levels, ck.floor), (why, {}, None), more)
            made, report = self.made(ck)
            want = {**self.NONE, "NumRetHostCheckSmokeFiles": "1", "NumRetHostCheckSmokeOneState": "void"}
            del want["NumRetHostCheckSmokeState"]
            self.assertEqual(made, want, more)
            self.assertIn(f"The 16-VM check of the first launch ({self.NAME}): void. {why}.", report)
            self.assertIn("No level and no floor is printed from a void check.", report)
            self.assertNotIn("sessions of each level", report)
            self.assertNotIn("The floor:", report)

    def test_a_missing_check_file_prints_not_read(self) -> None:
        made, report = self.made()
        self.assertEqual(made, self.NONE)
        for plan, words in (("e1_smoke", "the first launch"), ("e1", "a launch of the repeats"), ("e1_screen", "the screen's launch")):
            self.assertIn(f"The 16-VM check of {words}: not read. No file one_host_{plan}_vm_check_*.json is under the folder of "
                          "runs. No level or floor is printed from it.", report)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "one_host_ecolo_vm_check_x.json").write_text(json.dumps(check_object()), encoding="utf-8")  # no file of E1
            self.assertEqual(e1.read_checks(d, CFG), [])
            (Path(d) / "one_host_e1_vm_check_x.json").write_text(json.dumps(check_object()), encoding="utf-8")  # a repeat's own
            self.assertEqual([(c.plan, c.name) for c in e1.read_checks(d, CFG)], [("e1", "one_host_e1_vm_check_x.json")])

    def test_a_check_file_that_contradicts_itself_stops(self) -> None:
        levels = check_object()["levels_from_this_value"]
        for more, words in (
                ({"levels_from_this_value": {**levels, "0.50 of the floor": 0}}, "gives 0 sessions for the level 0.50"),
                ({"levels_from_this_value": {**levels, "0.50 of the floor": True}}, "gives True sessions for the level 0.50"),
                ({"levels_from_this_value": {**levels, "0.50 of the floor": 640.5}}, "gives 640.5 sessions for the level 0.50"),
                ({"levels_from_this_value": {k: v for k, v in levels.items() if k != "1.10 of the floor"}},
                 "gives no sessions for the level 1.10"),
                ({"levels_from_this_value": {**levels, "0.60 of the floor": 768}}, "names '0.60 of the floor', which is not one level"),
                ({"levels_from_this_value": {"0.50 of the floor": 640}}, "gives no sessions for the level real, 0.12, 0.25, 0.75, 1.10"),
                ({"levels_from_this_value": None}, "levels_from_this_value is not an object"),
                ({"kernel_mib_per_vm": 4.5}, "kernel_mib_per_vm is 4.5, and the reading after the tools is 4 MiB for each VM"),
                ({"kernel_mib_per_vm_upper_bound": 6.0}, "the upper bound 6 is not kernel_mib_per_vm 4 plus 1.90234"),
                ({"reading_at_t0": {"kernel_mib_per_vm": "nan"}}, "reading_at_t0: kernel_mib_per_vm is not a finite number"),
                ({"failed_because": "none"}, "is not an object with a list failed_because")):
            with self.assertRaisesRegex(e1.E1Error, re.escape(words)):
                e1.make_check(self.NAME, check_object(**more), CFG)
        for name in ("one_host_e1_other_vm_check_x.json", "one_host_e1_smokey_vm_check_x.json", "e1_vm_check_x.json"):
            with self.assertRaisesRegex(e1.E1Error, "not a check file of a plan of E1"):
                e1.make_check(name, check_object(), CFG)

    def test_the_command_reads_the_file_of_every_launch_under_the_folder_of_runs(self) -> None:
        def run(root: Path) -> tuple[int, str, str]:
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = e1.main(["--runs", str(root), "--out", str(root.parent / "out")])
            return code, out.getvalue(), err.getvalue()

        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "results"
            save(root / "E61s" / "cells", pre_cell())
            for c in three():
                save(root / "E61" / "cells", c)
            code, out, err = run(root)
            self.assertEqual((code, err), (0, ""))
            self.assertEqual(out.count(": not read. No file one_host_"), 3)
            self.assertIn("Precondition, from the cell pre-C0 (C0), never from the repeats:", out)  # C0 and the repeats are both read
            (root / "E61s" / self.NAME).write_text(json.dumps(check_object()), encoding="utf-8")
            (root / "E61" / "one_host_e1_vm_check_y.json").write_text(json.dumps(check_object(kernel_mib_per_vm=None, failed_because=[
                "the row has lost_sessions 1, and the second reading needs 0"])), encoding="utf-8")
            code, out, err = run(root)
            self.assertEqual((code, err), (0, ""))
            self.assertIn("  the second reading set the levels of this launch. The floor: 5120 MiB divided by 4.000 MiB = 1,280.0 sessions.", out)
            self.assertIn("The 16-VM check of a launch of the repeats (one_host_e1_vm_check_y.json): void. the row has lost_sessions 1, "
                          "and the second reading needs 0.", out)
            numbers = (Path(d) / "out" / "numbers_e1.tex").read_text(encoding="utf-8")
            self.assertIn("\\newcommand{\\NumRetHostCheckSmokeOneKernelMibAfterTools}{4.000}", numbers)
            self.assertIn("\\newcommand{\\NumRetHostCheckRepeatsOneState}{void}", numbers)
            self.assertNotIn("NumRetHostCheckRepeatsOneKernel", numbers)
            (root / "E61" / "again").mkdir()
            (root / "E61" / "again" / self.NAME).write_text(json.dumps(check_object()), encoding="utf-8")
            code, out, err = run(root)
            self.assertEqual((code, out), (2, ""))
            self.assertIn(f"STOPPED: two files of a 16-VM check under the folder of runs have one name: ['{self.NAME}']", err)
            (root / "E61" / "again" / self.NAME).rename(root / "E61" / "again" / "z.txt")
            (root / "E61s" / self.NAME).write_text("{", encoding="utf-8")
            code, out, err = run(root)
            self.assertEqual((code, out), (2, ""))
            self.assertIn(f"STOPPED: {self.NAME}: the 16-VM check's file is not JSON", err)
            self.assertNotIn("Traceback", err)


def rows_file(path: Path, rows: list[dict]) -> None:
    """An E1 rows file of the run script, with the columns that the analysis reads among others."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["experiment_id", "cell", "run_tag", "answers_from", "void"], lineterminator="\n")
        w.writeheader()
        w.writerows({"experiment_id": "E61", "cell": "x", "void": "0", **r} for r in rows)


class TestWhereTheAnswersCameFrom(unittest.TestCase):
    NAME = "one_host_e1_smoke_vm_check_x.json"

    def test_the_check_files_keys_give_a_fourth_limit_line_and_a_note(self) -> None:
        new = {"answers_from": "standin", "real_agents": 0, "standin_exit_code": 3,
               "reading_at_t0": {**check_object()["reading_at_t0"], "pgscan": 56, "pgsteal": 30},
               "reading_after_tools": {**check_object()["reading_after_tools"], "pgscan": 64, "pgsteal": 30}}
        ck = e1.make_check(self.NAME, check_object(**new), CFG)
        self.assertEqual((ck.answers, ck.real_agents, ck.standin_exit_code), ("standin", 0, 3))
        self.assertEqual(ck.reclaim, {"pgscan reading_at_t0": 56, "pgsteal reading_at_t0": 30, "pgscan reading_after_tools": 64,
                                      "pgsteal reading_after_tools": 30})
        res = e1.analyse(three(), CFG, [ck])
        report = e1.report(res)
        for line in ("  limit 4, where the check's LLM answers came from: the stand-in, with 0 real sessions (answers_from standin). "
                     "The real server's speed did not move the check's commands.",
                     "  note: the stand-in ended with exit code 3 (an answer left late); the run script does not void the check for it.",
                     "  reclaim counts of the group of sandboxes, read by no rule: pgscan at t0 56, pgsteal at t0 30, pgscan after "
                     "the tools 64, pgsteal after the tools 30."):
            self.assertIn(line, report)
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual([made["NumRetHostCheckSmokeOne" + k] for k in ("AnswersFrom", "RealAgents", "StandinExitCode")],
                         ["standin", "0", "3"])
        zero = e1.report(e1.analyse(three(), CFG, [e1.make_check(self.NAME, check_object(**{**new, "standin_exit_code": 0}), CFG)]))
        self.assertIn("  note: the stand-in ended with exit code 0.", zero)
        # The run script writes the exit code as text and the reclaim counts as null or not at all.
        text = e1.make_check(self.NAME, check_object(**{**new, "standin_exit_code": "3", "reading_at_t0": {
            **check_object()["reading_at_t0"], "pgscan": None, "pgsteal": None}}), CFG)
        self.assertEqual((text.standin_exit_code, text.reclaim), (3, {"pgscan reading_after_tools": 64, "pgsteal reading_after_tools": 30}))
        for code in ("x", "3.5x"):
            with self.assertRaisesRegex(e1.E1Error, "no number in standin_exit_code"):
                e1.make_check(self.NAME, check_object(standin_exit_code=code), CFG)
        # A file of an older head: answers_from real with 16 real sessions, or no key at all.
        older = e1.report(e1.analyse(three(), CFG, [e1.make_check(self.NAME, check_object(answers_from="real", real_agents=16), CFG)]))
        self.assertIn("limit 4, where the check's LLM answers came from: the real server, with 16 real sessions (answers_from real, "
                      "a file of an older head). A slow real server can make the check's commands late.", older)
        none = e1.report(e1.analyse(three(), CFG, [e1.make_check(self.NAME, check_object(), CFG)]))
        self.assertIn("limit 4, where the check's LLM answers came from: not written (answers_from is not in the file, a file of "
                      "an older head).", none)
        self.assertNotIn("note: the stand-in", none)
        self.assertNotIn("reclaim counts", none)
        for value in ("stand-in", "Real", "both", 0):
            with self.assertRaisesRegex(e1.E1Error, f"answers_from is {value!r}, and the run script writes standin, real_and_standin, real"):
                e1.make_check(self.NAME, check_object(answers_from=value), CFG)
        with self.assertRaisesRegex(e1.E1Error, "answers_from is 'x'"):  # also in a void check
            e1.make_check(self.NAME, check_object(answers_from="x", failed_because=["void"]), CFG)

    def test_each_point_says_where_its_cells_answers_came_from(self) -> None:
        cells = three(run_tag="t")
        for c in cells:
            c.meta["run_tag"] = f"oh_1_s{c.repeat}_e1_3_n672"
        answers = {cells[0].meta["run_tag"]: "real_and_standin", cells[1].meta["run_tag"]: "real_and_standin"}
        res = e1.analyse(cells, CFG, [], answers)
        self.assertIn("      the answers came from: real_and_standin in 2 of 3 cells, not written (no E1 row with answers_from) in "
                      "1 of 3 cells", e1.report(res))
        self.assertNotIn("NumRetCopackOffHalfAnswersFrom", {n["macro"] for n in e1.numbers(res)})
        answers[cells[2].meta["run_tag"]] = "real_and_standin"
        res = e1.analyse(cells, CFG, [], answers)
        self.assertIn("      the answers came from: real_and_standin in 3 of 3 cells", e1.report(res))
        self.assertEqual({n["macro"]: n["printed"] for n in e1.numbers(res)}["NumRetCopackOffHalfAnswersFrom"], "real_and_standin")
        answers[cells[2].meta["run_tag"]] = "real"
        self.assertIn("real in 1 of 3 cells, real_and_standin in 2 of 3 cells", e1.report(e1.analyse(cells, CFG, [], answers)))
        self.assertIn("      the answers came from: not written (no E1 row with answers_from) in 3 of 3 cells", e1.report(e1.analyse(cells, CFG)))

    def test_the_rows_files_give_the_answers_by_run_tag_and_a_word_of_no_server_stops(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            rows_file(Path(d) / "E61" / "one_host_e1_rows_1.csv", [
                {"run_tag": "a", "answers_from": "real_and_standin"}, {"run_tag": "b", "answers_from": "real"},
                {"run_tag": "check", "answers_from": "standin"}, {"run_tag": "old", "answers_from": ""}, {"run_tag": "", "answers_from": "real"}])
            rows_file(Path(d) / "E61s" / "one_host_e1_smoke_rows_1.csv", [{"run_tag": "c0", "answers_from": "real_and_standin"}])
            rows_file(Path(d) / "E61t" / "one_host_e1_screen_rows_1.csv", [{"run_tag": "s1", "answers_from": "real_and_standin"}])
            # Rows files of other names, also ones that start with e1, are not E1's: none is read, whatever they hold.
            for other in ("one_host_ecolo_rows_1.csv", "one_host_e13_rows_1.csv", "one_host_e1x_rows_1.csv", "one_host_rows_1.csv",
                          "one_host_e1_rows.csv", "one_host_e1_smoke_rows_1.txt"):
                (Path(d) / "E61" / other).write_text("run_tag,answers_from\nz,nonsense\n", encoding="utf-8")
            self.assertEqual(e1.ROWS_GLOBS, ("one_host_e1_rows_*.csv", "one_host_e1_smoke_rows_*.csv", "one_host_e1_screen_rows_*.csv"))
            self.assertEqual(e1.read_answers(d)["s1"], "real_and_standin")
            del_screen = Path(d) / "E61t" / "one_host_e1_screen_rows_1.csv"
            del_screen.rename(Path(d) / "E61t" / "kept_screen_rows.txt")
            self.assertEqual(e1.read_answers(d), {"a": "real_and_standin", "b": "real", "check": "standin", "c0": "real_and_standin"})
            # A rows file of an older head: no column answers_from.
            (Path(d) / "E61" / "one_host_e1_rows_0.csv").write_text("experiment_id,run_tag\nE61,older\n", encoding="utf-8")
            self.assertNotIn("older", e1.read_answers(d))
            rows_file(Path(d) / "E61" / "one_host_e1_rows_2.csv", [{"run_tag": "a", "answers_from": "real"}])
            with self.assertRaisesRegex(e1.E1Error, "one_host_e1_rows_2.csv, line 2: the run tag a has answers_from real_and_standin and real"):
                e1.read_answers(d)
            (Path(d) / "E61" / "one_host_e1_rows_2.csv").unlink()
            rows_file(Path(d) / "E61" / "one_host_e1_rows_3.csv", [{"run_tag": "q", "answers_from": "stand_in"}])
            with tempfile.TemporaryDirectory() as o:
                save(Path(d) / "E61" / "cells", pre_cell())
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = e1.main(["--runs", d, "--out", str(Path(o) / "out")])
                self.assertEqual((code, out.getvalue()), (2, ""))
                self.assertIn("STOPPED: one_host_e1_rows_3.csv, line 2: answers_from is 'stand_in', and the run script writes standin, "
                              "real_and_standin, real", err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())
                self.assertFalse((Path(o) / "out").exists())

    def test_the_cell_files_fleet_zero_agrees_with_the_rows_to_1_ms(self) -> None:
        offered = TestTheOfferedSetOfTheFleetFile()
        rows = [cmd("a", 100.0, sched=310.0)]
        for given in (10.0, 10.001, 9.999, None):
            c = offered.cell(rows)
            c.meta["fleet_zero_s"] = given
            self.assertEqual([f.agent for f in e1.firsts(c, CFG)][:1], ["a"], given)
        for given in (10.0015, 9.998, 0.0):
            c = offered.cell(rows)
            c.meta["fleet_zero_s"] = given
            with self.assertRaisesRegex(e1.E1Error, f"the cell file's fleet_zero_s is {given:.3f} s, and the rows put the fleet "
                                                    "file's zero at 10.000 s"):
                e1.firsts(c, CFG)
        c = offered.cell(rows)
        c.meta["fleet_zero_s"] = "abc"
        with self.assertRaisesRegex(e1.E1Error, "no number in fleet_zero_s"):
            e1.firsts(c, CFG)

    def test_the_leak_rule_refuses_nothing_that_a_check_file_brings_into_the_written_files(self) -> None:
        from copack_agents import leak_check
        pats = leak_check.load_leak_patterns()
        # A file name and a reason with a path, a run of exactly 12 digits and an account-like id: none reaches the files.
        twelve = "".join(str(i % 10) for i in range(1, 13))  # built here: a run of 12 digits is not written into this file
        bad_name = f"one_host_e1_vm_check_{twelve}.json"
        reason = f"the lane wrote nothing to /home/someone/results/raw for {twelve} (acct-{twelve})"
        for probe in ({"value": twelve}, {"value": "/home/someone/results/raw"}):
            with self.assertRaises(leak_check.LeakRuleError):
                leak_check.check_tree(probe, pats, "probe")
        checks = [e1.make_check(bad_name, check_object(failed_because=[reason]), CFG),
                  e1.make_check(self.NAME, check_object(fleet_file=f"ghcp-n16-{twelve}-mark", answers_from="standin"), CFG)]
        res = e1.analyse(made_up_run(), CFG, checks)
        with tempfile.TemporaryDirectory() as d:
            e1.write(res, d)
            for name in ("numbers_e1.tex", "numbers_e1.csv", "e1_report.txt"):
                text = (Path(d) / name).read_text(encoding="utf-8")
                self.assertNotIn(twelve, text, name)
                self.assertNotIn("/home/", text, name)
                leak_check.check_tree(text.splitlines(), pats, name)
            report = (Path(d) / "e1_report.txt").read_text(encoding="utf-8")
        self.assertIn("The 16-VM check of a launch of the repeats (a file name that the leak rule refuses): void. "
                      "(a reason that the leak rule refuses).", report)
        self.assertIn("the sessions of the fleet file (a name that the leak rule refuses)", report)


TWELVE = "".join(str(i % 10) for i in range(1, 13))  # built here: a run of 12 digits is not written into this file


def run_main(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = e1.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TestNoRowOrFileLeavesTheReportWithoutAWord(unittest.TestCase):
    NAMES = ("untuned", "all8", "zswap", "swapdrive")

    def screen_run(self, root: Path, recorded: bool) -> Path:
        """A screen launch with one cell folder for each candidate and its rows file, as the run script writes them."""
        exp, cells = root / "e1-runs" / "l1" / "E61t", []
        for i, (name, p95, kv) in enumerate(zip(self.NAMES, (1000.0, 800.0, 900.0, 500.0), (0, 9, 2, 1))):
            c = screen_cell(name, p95, kernel=kv)
            c.name = c.meta["run_tag"] = f"oh_20261221T164222Z_s42_e1_{i + 1:02d}_1_screen_n672_{name}"
            cells.append(c)
        if recorded:
            lines = e1.analyse(cells, CFG).screen.choice.lines()
            for c in cells:
                c.meta["screen_choice_lines"] = lines
        for c in cells:
            save(exp / "cells", c)
        rows = [{"run_tag": c.name, "answers_from": "real_and_standin", "screen_name": c.meta["tuned_setting"], "void": "0",
                 "cell_dir": f"cells/{c.name}"} for c in cells]
        rows.append({"run_tag": "oh_20261221T164222Z_s42_e1_05_1_screen_n672_ksm", "answers_from": "real_and_standin",
                     "screen_name": "ksm", "void": "1", "cell_dir": "cells/x"})  # a void cell: no folder to look for
        with (exp / "one_host_e1_screen_rows_20261221T164222Z.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["run_tag", "answers_from", "screen_name", "void", "cell_dir"], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        return root / "e1-runs"

    def test_a_row_whose_cell_folder_is_not_under_the_folder_of_runs_is_named(self) -> None:
        for recorded in (False, True):  # with no recorded lines, and with the recorded lines
            with tempfile.TemporaryDirectory() as d:
                runs = self.screen_run(Path(d), recorded)
                code, out, _ = run_main("--runs", str(runs), "--out", str(Path(d) / "out0"))
                self.assertEqual(code, 0)
                self.assertNotIn("no cell folder", out)  # the whole screen
                gone = next(p for p in (runs / "l1" / "E61t" / "cells").iterdir() if p.name.endswith("swapdrive"))
                gone.rename(Path(d) / gone.name)
                code, out, err = run_main("--runs", str(runs), "--out", str(Path(d) / "out"))
                self.assertEqual((code, err), (0, ""))
                tag = "oh_20261221T164222Z_s42_e1_04_1_screen_n672_swapdrive"
                self.assertIn(f"E1 rows with no cell folder under the folder of runs: {tag} (screen candidate swapdrive). "
                              "Their values are not read.", out)
                self.assertIn(f"  screen candidates with an E1 row and no cell folder under the folder of runs: {tag} (screen "
                              "candidate swapdrive). Their values are not read.", out)
                self.assertEqual("of the recorded candidates, these have an E1 row and no cell folder here: swapdrive." in out, recorded)
                self.assertNotIn("_ksm", out)  # the void row
        # A main cell's row is named too, and a row with no cell_dir is not.
        with tempfile.TemporaryDirectory() as d:
            c = pre_cell()
            c.meta["run_tag"] = "oh_20261221T164222Z_s42_e1_02_3_c0_n672"
            save(Path(d) / "E61s" / "cells", c)
            rows_file(Path(d) / "E61" / "one_host_e1_rows_1.csv", [{"run_tag": "oh_20261221T164222Z_s43_e1_07_4_main_n672"}])
            with (Path(d) / "E61" / "one_host_e1_rows_1.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["run_tag", "answers_from", "void", "cell_dir"], lineterminator="\n")
                w.writeheader()
                w.writerows([{"run_tag": "oh_20261221T164222Z_s43_e1_07_4_main_n672", "answers_from": "real", "void": "0",
                              "cell_dir": "cells/oh_20261221T164222Z_s43_e1_07_4_main_n672"},
                             {"run_tag": "oh_20261221T164222Z_s43_e1_08_4_burst8_n672", "answers_from": "real", "void": "0", "cell_dir": ""},
                             {"run_tag": c.meta["run_tag"], "answers_from": "real", "void": "0", "cell_dir": f"cells/{c.meta['run_tag']}"}])
            code, out, _ = run_main("--runs", d, "--out", str(Path(d) / "out"))
            self.assertEqual(code, 0)
            self.assertIn("E1 rows with no cell folder under the folder of runs: oh_20261221T164222Z_s43_e1_07_4_main_n672. Their "
                          "values are not read.", out)
            self.assertNotIn("burst8", out)
            self.assertEqual(out.count("no cell folder"), 1)
            # A run tag that the leak rule refuses is named as such, and the files are written.
            with (Path(d) / "E61" / "one_host_e1_rows_2.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["run_tag", "answers_from", "void", "cell_dir"], lineterminator="\n")
                w.writeheader()
                w.writerow({"run_tag": f"oh_{TWELVE}_s43_e1_09_4_main_n672", "answers_from": "real", "void": "0", "cell_dir": "cells/x"})
            code, out, _ = run_main("--runs", d, "--out", str(Path(d) / "out2"))
            self.assertEqual(code, 0)
            self.assertNotIn(TWELVE, out)
            self.assertIn("E1 rows with no cell folder under the folder of runs: oh_20261221T164222Z_s43_e1_07_4_main_n672, (a run tag "
                          "that the leak rule refuses). Their values are not read.", out)
            self.assertTrue((Path(d) / "out2" / "e1_report.txt").exists())

    def test_a_cell_that_the_launch_kit_left_out_is_named_as_left_out(self) -> None:
        tag = "oh_20261221T164222Z_s42_e1_04_1_screen_n672_swapdrive"
        for recorded in (False, True):
            with tempfile.TemporaryDirectory() as d:
                runs = self.screen_run(Path(d), recorded)
                gone = runs / "l1" / "E61t" / "cells" / tag
                left = Path(d) / "e1-runs-left-out" / "l1" / "E61t" / "cells"
                left.mkdir(parents=True)
                gone.rename(left / tag)
                (left / tag / "cell.json").unlink()
                (left / tag / "cell_left_out.json").write_text("{ nothing of this file is read", encoding="utf-8")
                # The path given holds both trees: the row is named as left out, and the cell is not read.
                code, out, err = run_main("--runs", d, "--out", str(Path(d) / "out"))
                self.assertEqual((code, err), (0, ""))
                self.assertIn("3 cells read.", out)
                self.assertIn(f"E1 rows whose cell was left out by the launch kit: {tag} (screen candidate swapdrive). Their values "
                              "are not read.", out)
                self.assertIn(f"  screen candidates left out by the launch kit: {tag} (screen candidate swapdrive). Their values are "
                              "not read.", out)
                self.assertNotIn("no cell folder", out)
                self.assertEqual("of the recorded candidates, these were left out by the launch kit: swapdrive." in out, recorded)
                # The path given holds the runs alone: the same row has no cell folder, and nothing says "left out".
                code, out, _ = run_main("--runs", str(runs), "--out", str(Path(d) / "out2"))
                self.assertEqual(code, 0)
                self.assertIn(f"E1 rows with no cell folder under the folder of runs: {tag} (screen candidate swapdrive).", out)
                self.assertNotIn("left out by the launch kit", out)

    def test_a_void_cell_has_its_line_and_is_named_at_its_point(self) -> None:
        def void(root: Path, tag: str, **meta: object) -> None:
            (root / tag).mkdir(parents=True)
            (root / tag / "cell_void.json").write_text(json.dumps({
                "schema": e1.TAKEN["cell_schema"], "setup": "3", "kind": "main", "level": "0.50", "repeat": 43, "run_tag": tag, "void": 1,
                **meta}), encoding="utf-8")

        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "E61" / "cells"
            for c in three():
                if c.repeat != 43:
                    save(root, c)
            tag = "oh_20261221T164222Z_s43_e1_03_3_main_n672"
            void(root, tag, void_because="the harness ended with exit code 3")
            void(root, "oh_20261221T164222Z_s43_e1_04_3_burst8_n672", kind="burst", void_because=f"see the folder for {TWELVE}")
            void(root, "oh_20261221T164222Z_s44_e1_09_4_main_n672", setup="4", repeat=44)
            code, out, err = run_main("--runs", d, "--out", str(Path(d) / "out"))
            self.assertEqual((code, err), (0, ""))
            self.assertIn(f"void cells, not read: {tag}: the harness ended with exit code 3\n", out)
            self.assertIn("void cells, not read: oh_20261221T164222Z_s43_e1_04_3_burst8_n672: (a reason that the leak rule refuses)\n", out)
            self.assertIn("void cells, not read: oh_20261221T164222Z_s44_e1_09_4_main_n672: no reason given\n", out)
            self.assertEqual(out.count("void cells, not read: "), 3)
            self.assertNotIn(TWELVE, out)
            # Where the point says that a repeat is missing, it names the void cell; a void burst cell is no cell of a point.
            self.assertIn(f"p95 no value (repeat 43 missing; void and not read: repeat 43 ({tag})), mark", out)
            self.assertIn("set-up 4   level 0.50  sessions   none: no rows; void and not read: repeat 44 "
                          "(oh_20261221T164222Z_s44_e1_09_4_main_n672)\n", out)
            self.assertEqual(out.count("; void and not read: "), 2)
            self.assertIn("2 cells read.", out)
            # A void cell's file that cannot be read stops with its cause.
            (root / "oh_bad").mkdir()
            (root / "oh_bad" / "cell_void.json").write_text("[1]", encoding="utf-8")
            code, _, err = run_main("--runs", d, "--out", str(Path(d) / "out2"))
            self.assertEqual((code, err), (2, "STOPPED: oh_bad/cell_void.json is not one object\n"))
        with tempfile.TemporaryDirectory() as d:  # no void cell: no line
            save(Path(d) / "cells", pre_cell())
            self.assertNotIn("void", run_main("--runs", d, "--out", str(Path(d) / "out"))[1].replace("avoid", ""))

    def test_a_stop_for_a_file_that_cannot_be_read_keeps_its_cause(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "runs"
            save(root, pre_cell())
            # A config path that is not there: the system's reason, and no path of the host.
            code, out, err = run_main("--config", str(Path(d) / "nope.json"), "--runs", str(root), "--out", str(Path(d) / "out"))
            self.assertEqual((code, out, err), (2, "", "STOPPED: the config nope.json cannot be read: No such file or directory\n"))
            (Path(d) / "bad.json").write_text("{", encoding="utf-8")
            code, _, err = run_main("--config", str(Path(d) / "bad.json"), "--runs", str(root), "--out", str(Path(d) / "out"))
            self.assertEqual(code, 2)
            self.assertTrue(err.startswith("STOPPED: the config bad.json cannot be read: Expecting property name"), err)
            # A cell file that is a folder, and one that the user may not read.
            (root / "oh_x" / "cell.json").mkdir(parents=True)
            code, _, err = run_main("--runs", str(root), "--out", str(Path(d) / "out"))
            self.assertEqual((code, err), (2, "STOPPED: oh_x/cell.json cannot be read: Is a directory\n"))
            (root / "oh_x" / "cell.json").rmdir()
            (root / "oh_x" / "cell.json").write_text("{}", encoding="utf-8")
            os.chmod(root / "oh_x" / "cell.json", 0)
            if os.geteuid() != 0:  # the superuser may read every file
                code, _, err = run_main("--runs", str(root), "--out", str(Path(d) / "out"))
                self.assertEqual((code, err), (2, "STOPPED: oh_x/cell.json cannot be read: Permission denied\n"))
            (root / "oh_x" / "cell.json").unlink()
            (root / "oh_x" / "cell_void.json").mkdir()
            code, _, err = run_main("--runs", str(root), "--out", str(Path(d) / "out"))
            self.assertEqual((code, err), (2, "STOPPED: oh_x/cell_void.json cannot be read: Is a directory\n"))
            self.assertFalse((Path(d) / "out").exists())

    @unittest.skipIf(os.geteuid() == 0, "the superuser may read every file")
    def test_every_file_that_cannot_be_read_or_written_stops_with_its_name_and_cause(self) -> None:
        def run(change) -> tuple[int, str, str, Path]:
            d = Path(tempfile.mkdtemp(dir=self.scratch))
            root = d / "runs" / "E61s"
            save(root, pre_cell())
            for name in ("parks.jsonl", "snapshots.jsonl"):
                (root / "pre-C0" / name).write_text("", encoding="utf-8")
            rows_file(root / "one_host_e1_smoke_rows_20261221T164222Z.csv", [{"run_tag": "x", "answers_from": "real"}])
            out = change(d, root) or d / "out"
            code, stdout, err = run_main("--runs", str(d / "runs"), "--out", str(out))
            return code, stdout, err, d

        def locked(path: Path) -> None:
            if not path.exists():  # the tests' C0 has no commands: a file is there, and it cannot be read
                path.write_text("", encoding="utf-8")
            os.chmod(path, 0)
            self.addCleanup(os.chmod, path, 0o700)

        # Each stop names the file with its folder, as the other stops name a cell's file.
        cases = [(f"{name} of mode 0", lambda d, r, n=name: locked(r / "pre-C0" / n),
                  f"pre-C0/{name} cannot be read or written: Permission denied")
                 for name in ("commands.csv", "requests.csv", "samples.csv", "messy_real_world_stress.csv", "parks.jsonl",
                              "density-freezes.jsonl", "snapshots.jsonl")]
        rows = "one_host_e1_smoke_rows_20261221T164222Z.csv"

        def rows_folder(d: Path, r: Path) -> None:
            (r / rows).unlink()
            (r / rows).mkdir()

        def out_file(d: Path, r: Path) -> Path:
            (d / "out-file").write_text("", encoding="utf-8")
            return d / "out-file"

        def out_locked(d: Path, r: Path) -> Path:
            (d / "locked").mkdir()
            locked(d / "locked")
            return d / "locked" / "out"

        def out_holds_a_folder(d: Path, r: Path) -> Path:
            (d / "out3" / "numbers_e1.tex").mkdir(parents=True)
            return d / "out3"

        cases += [("the rows file of mode 0", lambda d, r: locked(r / rows), f"E61s/{rows} cannot be read or written: Permission denied"),
                  ("the rows file as a folder", rows_folder, f"E61s/{rows} cannot be read or written: Is a directory"),
                  ("--out names a file", out_file, "TMP/out-file cannot be read or written: File exists"),
                  ("--out under a locked folder", out_locked, "locked/out cannot be read or written: Permission denied"),
                  ("--out holds a folder numbers_e1.tex", out_holds_a_folder,
                   "out3/numbers_e1.tex cannot be read or written: Is a directory")]
        for label, change, words in cases:
            code, stdout, err, d = run(change)
            self.assertEqual((code, stdout, err), (2, "", f"STOPPED: {words.replace('TMP', d.name)}\n"), label)
            self.assertNotIn(str(d), err)
            self.assertFalse((d / "out").exists(), label)
        # An error that names no file or a descriptor, one with a name in bytes, and one whose name the leak rule refuses.
        for error, words in ((OSError(5, "Input/output error"), "a file cannot be read or written: Input/output error"),
                             (OSError(9, "Bad file descriptor", 7), "a file cannot be read or written: Bad file descriptor"),
                             (OSError(13, "Permission denied", b"pre-C0/commands.csv"),
                              "pre-C0/commands.csv cannot be read or written: Permission denied"),
                             (OSError(13, "Permission denied", "commands.csv"), "commands.csv cannot be read or written: Permission denied"),
                             (OSError(13, "Permission denied", f"oh_{TWELVE}.csv"),
                              "a file of the run cannot be read or written, and its name is one that the leak rule refuses")):
            with mock.patch.object(e1, "read_rows", side_effect=error):
                code, _, err = run_main("--runs", tempfile.mkdtemp(dir=self.scratch), "--out", str(Path(self.scratch) / "o"))
            self.assertEqual((code, err), (2, f"STOPPED: {words}\n"))

    def test_a_damaged_csv_file_stops_with_its_folder_its_name_and_the_cause(self) -> None:
        rows = "one_host_e1_smoke_rows_20261221T164222Z.csv"

        def run(folder: str, name: str, damage: bytes) -> tuple[int, str, str, Path]:
            d = Path(tempfile.mkdtemp(dir=self.scratch))
            root = d / "runs" / "E61s"
            c = pre_cell(commands=cmds(3), row=result_row())
            save(root, c)
            rows_file(root / rows, [{"run_tag": "x", "answers_from": "real"}])
            path = root / folder / name if folder else root / name
            path.write_bytes(path.read_bytes() + damage)
            return (*run_main("--runs", str(d / "runs"), "--out", str(d / "out")), d)

        bad = b"\xff\n"
        for folder, name in (("pre-C0", "commands.csv"), ("pre-C0", "requests.csv"), ("pre-C0", "samples.csv"),
                             ("pre-C0", "messy_real_world_stress.csv"), ("", rows)):
            code, out, err, d = run(folder, name, bad)
            where = f"{folder or 'E61s'}/{name}"
            self.assertEqual((code, out), (2, ""), where)
            self.assertTrue(err.startswith(f"STOPPED: {where} cannot be read as CSV: 'utf-8' codec can't decode byte 0xff in position "),
                            err)
            self.assertEqual(err.count("\n"), 1, where)
            self.assertNotIn("Traceback", err)
            self.assertNotIn(str(d), err)
            self.assertFalse((d / "out").exists())
        code, out, err, d = run("pre-C0", "commands.csv", b'"' + b"x" * 200_000 + b'"\n')
        self.assertEqual((code, out, err), (2, "", "STOPPED: pre-C0/commands.csv cannot be read as CSV: field larger than field limit "
                                                   "(131072)\n"))
        # The real command line: one stop line, exit code 2, no trace and no path of this tree.
        d = Path(tempfile.mkdtemp(dir=self.scratch))
        save(d / "runs", pre_cell(commands=cmds(3)))
        with (d / "runs" / "pre-C0" / "commands.csv").open("ab") as fh:
            fh.write(bad)
        done = subprocess.run([sys.executable, "-B", "-m", "analysis.e1_returns", "--runs", str(d / "runs"), "--out", str(d / "out")],
                              cwd=REPO, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout), (2, ""))
        self.assertTrue(done.stderr.startswith("STOPPED: pre-C0/commands.csv cannot be read as CSV: "), done.stderr)
        self.assertEqual((done.stderr.count("\n"), "Traceback" in done.stderr, str(REPO) in done.stderr), (1, False, False))

    def test_any_other_error_ends_in_one_stop_line_with_no_trace(self) -> None:
        secret = "/".join(("", "home", "someone", TWELVE))  # built here: a path of a host and a run of 12 digits
        stop = ("STOPPED: an error that the analysis does not handle (RuntimeError). This is a fault of the analysis, not of the "
                "run's files. Set E1_TRACE=1 to print the trace\n")
        d = Path(tempfile.mkdtemp(dir=self.scratch))
        save(d / "runs", pre_cell())
        argv = ("--runs", str(d / "runs"), "--out", str(d / "out"))
        self.assertEqual((e1.TRACE_SWITCH, e1.UNHANDLED_EXIT), ("E1_TRACE", 3))
        for planted in ("analyse", "read_runs", "read_rows", "read_checks", "write", "report"):
            with mock.patch.object(e1, planted, side_effect=RuntimeError(f"planted at {secret}")), \
                    mock.patch.dict(os.environ, {"E1_TRACE": ""}):
                code, out, err = run_main(*argv)
            self.assertEqual((code, out, err), (3, "", stop), planted)
        self.assertFalse((d / "out").exists())
        # The switch prints the trace after the stop line, for a person who asks for it. Any other value does not.
        with mock.patch.object(e1, "analyse", side_effect=RuntimeError("planted")), mock.patch.dict(os.environ, {"E1_TRACE": "1"}):
            code, _, err = run_main(*argv)
        self.assertEqual(code, 3)
        self.assertTrue(err.startswith(stop + "Traceback (most recent call last):\n"), err)
        self.assertIn("RuntimeError: planted", err)
        with mock.patch.object(e1, "analyse", side_effect=RuntimeError("planted")), mock.patch.dict(os.environ, {"E1_TRACE": "yes"}):
            self.assertEqual(run_main(*argv)[2], stop)
        # A class whose name the leak rule refuses is not printed. An interrupt has its own line and code.
        refused = type(f"Error_{TWELVE}", (Exception,), {})
        with mock.patch.object(e1, "analyse", side_effect=refused("x")), mock.patch.dict(os.environ, {"E1_TRACE": ""}):
            code, _, err = run_main(*argv)
        self.assertEqual((code, err), (3, "STOPPED: an error that the analysis does not handle. Set E1_TRACE=1 to print the trace\n"))
        with mock.patch.object(e1, "analyse", side_effect=KeyboardInterrupt()):
            code, _, err = run_main(*argv)
        self.assertEqual((code, err), (130, "STOPPED: interrupted; an output folder may hold some of its files\n"))
        # The stops of the run's files and of the command keep their code 2, and a usage error is argparse's own.
        self.assertEqual(run_main("--runs", str(d / "none"), "--out", str(d / "out"))[0], 2)
        with self.assertRaises(SystemExit) as usage, redirect_stderr(io.StringIO()):
            e1.main(["--runs", str(d / "runs")])
        self.assertEqual(usage.exception.code, 2)

    @unittest.skipIf(os.geteuid() == 0, "the superuser may read every file")
    def test_a_check_file_that_cannot_be_read_gives_its_cause(self) -> None:
        d = Path(tempfile.mkdtemp(dir=self.scratch))
        save(d / "E61s", pre_cell())
        check = d / "E61s" / "one_host_e1_smoke_vm_check_x.json"
        check.write_text(json.dumps(check_object()), encoding="utf-8")
        os.chmod(check, 0)
        self.addCleanup(os.chmod, check, 0o600)
        code, _, err = run_main("--runs", str(d), "--out", str(d / "out"))
        self.assertEqual((code, err), (2, "STOPPED: one_host_e1_smoke_vm_check_x.json: the 16-VM check's file cannot be read: "
                                          "Permission denied\n"))
        os.chmod(check, 0o600)
        check.unlink()
        check.mkdir()
        code, _, err = run_main("--runs", str(d), "--out", str(d / "out"))
        self.assertEqual(err, "STOPPED: one_host_e1_smoke_vm_check_x.json: the 16-VM check's file cannot be read: Is a directory\n")
        check.rmdir()
        check.write_text("{", encoding="utf-8")
        code, _, err = run_main("--runs", str(d), "--out", str(d / "out"))
        self.assertEqual(err, "STOPPED: one_host_e1_smoke_vm_check_x.json: the 16-VM check's file is not JSON\n")

    def test_a_void_screen_candidate_is_named_in_the_screens_part(self) -> None:
        d = Path(tempfile.mkdtemp(dir=self.scratch))
        root = d / "E61t" / "cells"
        for name, p95, kv in (("untuned", 1000.0, 0), ("all8", 800.0, 9), ("zswap", 900.0, 2)):
            c = screen_cell(name, p95, kernel=kv)
            c.name = f"screen-{name}"
            save(root, c)
        for name, meta in (("ksm", {"tuned_setting": "ksm", "void_because": "KSM merged nothing"}),
                           ("x", {"void_because": "the cell file broke the leak rule"}),
                           ("memhigh", {"tuned_setting": "memhigh", "run_tag": f"oh_{TWELVE}_memhigh"}),
                           ("y", {"tuned_setting": f"zswap_{TWELVE}", "void_because": "a renamed candidate"}),
                           ("main", {"kind": "main", "setup": "3", "void_because": "a main cell, no candidate"})):
            (root / f"screen-{name}").mkdir()
            (root / f"screen-{name}" / "cell_void.json").write_text(json.dumps(
                {"schema": e1.TAKEN["cell_schema"], "setup": "1", "kind": "screen", "level": "0.50", "repeat": 42, "void": 1,
                 "run_tag": f"screen-{name}", **meta}), encoding="utf-8")
        code, out, err = run_main("--runs", str(d), "--out", str(d / "out"))
        self.assertEqual((code, err), (0, ""))
        screen = out.split("The tuned screen")[1]
        # A void main cell is no screen candidate, and a candidate's name that the leak rule refuses is named as such.
        self.assertIn("  void screen candidates, not read: ksm (screen-ksm): KSM merged nothing; memhigh ((a run tag that the leak rule "
                      "refuses)): no reason given; a candidate the file does not name (screen-x): the cell file broke the leak "
                      "rule; (a name that the leak rule refuses) (screen-y): a renamed candidate.\n", screen)
        self.assertEqual(out.count("void cells, not read: "), 5)
        # The void cell's run tag that the leak rule refuses is named as such, and the files are written.
        self.assertIn("void cells, not read: (a run tag that the leak rule refuses): no reason given\n", out)
        self.assertNotIn(TWELVE, out)
        self.assertTrue((d / "out" / "e1_report.txt").exists())
        # With no other screen cell the screen's part still names the void ones.
        for c in ("untuned", "all8", "zswap"):
            (root / f"screen-{c}" / "cell.json").rename(root / f"screen-{c}" / "kept.json")
        save(d / "E61s", pre_cell())
        code, out, _ = run_main("--runs", str(d), "--out", str(d / "out2"))
        self.assertEqual(code, 0)
        self.assertIn("The tuned screen: no screen cell.\n  void screen candidates, not read: ksm (screen-ksm)", out)

    def test_a_report_line_whose_words_pass_alone_and_fail_together_is_not_shown(self) -> None:
        spaced = " ".join(TWELVE[i:i + 4] for i in (0, 4, 8))  # each part alone passes the leak rule, the three together do not
        res = e1.analyse([pre_cell()], CFG)
        with mock.patch.object(e1, "numbers", return_value=[]), mock.patch.object(e1, "render_tex", return_value="% clean\n"), \
                mock.patch.object(e1, "report", return_value=f"a first line\nthe cells {spaced} here\n"):
            with self.assertRaises(e1.E1Error) as stop:
                e1.write(res, Path(self.scratch) / "o")
        self.assertTrue(str(stop.exception).startswith("the leak rule refuses line 2 of e1_report.txt, so no file is written."),
                        str(stop.exception))
        self.assertNotIn(TWELVE[:4], str(stop.exception))

    def setUp(self) -> None:
        self.scratch = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.scratch, True)

    def test_a_stop_line_that_the_leak_rule_refuses_is_not_printed(self) -> None:
        for label in ("L10", "L11"):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d) / "runs"
                if label == "L10":  # a broken cell file in a folder with 12 digits
                    (root / f"oh_{TWELVE}_s42_e1_02_3_c0_n672").mkdir(parents=True)
                    (root / f"oh_{TWELVE}_s42_e1_02_3_c0_n672" / "cell.json").write_text("{", encoding="utf-8")
                else:  # a check file that is not JSON, named with 12 digits
                    save(root / "E61s", pre_cell())
                    (root / "E61s" / f"one_host_e1_smoke_vm_check_{TWELVE}.json").write_text("{", encoding="utf-8")
                code, out, err = run_main("--runs", str(root), "--out", str(Path(d) / "out"))
                self.assertEqual((code, out), (2, ""), label)
                self.assertEqual(err, "STOPPED: a stop whose words the leak rule refuses (they name a file or folder of the run); "
                                      "nothing was written\n", label)
                self.assertNotIn(TWELVE, err)
                self.assertFalse((Path(d) / "out").exists())
        # A stop line that the rule takes is printed whole.
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "runs" / "oh_x").mkdir(parents=True)
            (Path(d) / "runs" / "oh_x" / "cell.json").write_text("{", encoding="utf-8")
            code, _, err = run_main("--runs", str(Path(d) / "runs"), "--out", str(Path(d) / "out"))
            self.assertEqual(code, 2)
            self.assertTrue(err.startswith("STOPPED: oh_x"), err)

    def test_each_e1_rows_file_that_the_exact_names_leave_out_has_a_line(self) -> None:
        names = ("one_host_e1_rows_A.csv", "one_host_e1_smoke_rows_B.csv", "one_host_e1_screen_rows_C.csv", "one_host_rows_D.csv",
                 "one_host_e13_rows_E.csv", "one_host_e1_packing_rows_F.csv", "one_host_e1_rows.csv", "one_host_E1_rows_G.csv",
                 "x_one_host_e1_rows_H.csv", "one_host_e1_rows_I.csv.bak")  # ten names near the run script's own
        with tempfile.TemporaryDirectory() as d:
            for n in names:
                rows_file(Path(d) / "E61" / n, [{"run_tag": n, "answers_from": "real_and_standin"}])
            got = e1.read_rows(d)
            self.assertEqual(sorted(got.answers), ["one_host_e1_rows_A.csv", "one_host_e1_screen_rows_C.csv", "one_host_e1_smoke_rows_B.csv"])
            self.assertEqual(got.skipped, ["one_host_e13_rows_E.csv", "one_host_e1_packing_rows_F.csv"])
            save(Path(d) / "E61s" / "cells", pre_cell())
            code, out, _ = run_main("--runs", d, "--out", str(Path(d) / "out"))
            self.assertEqual(code, 0)
            for n in ("one_host_e13_rows_E.csv", "one_host_e1_packing_rows_F.csv"):
                self.assertIn("An E1 rows file not read, as its name is not one of the run script's (one_host_e1_rows_, "
                              f"one_host_e1_smoke_rows_, one_host_e1_screen_rows_): {n}. Where its cells' answers came from is "
                              "not read.", out)
            self.assertEqual(out.count("An E1 rows file not read"), 2)
            # A refused name is not printed.
            rows_file(Path(d) / "E61" / f"one_host_e1_{TWELVE}_rows_1.csv", [{"run_tag": "z", "answers_from": "real"}])
            code, out, _ = run_main("--runs", d, "--out", str(Path(d) / "out2"))
            self.assertEqual(code, 0)
            self.assertNotIn(TWELVE, out)
            self.assertIn("(a file name that the leak rule refuses)", out)


class TestTheLateCount(unittest.TestCase):
    def cells(self) -> list[e1.Cell]:
        """Three repeats: 100 stand-in commands with one 1,000.1 ms late, a failed stand-in command 2,000 ms late, and 10
        commands of real sessions with one 5,000 ms late."""
        out = []
        for r in CFG["repeats"]:
            rows = cmds(100, 10.0) + [cmd("lost", 10.0, ok=0, error="command_failed")] + cmds(10, 10.0, prefix="r", server="real")
            rows[0]["submit_late_ms"], rows[100]["submit_late_ms"], rows[101]["submit_late_ms"] = "1000.1", "2000", "5000"
            out.append(cell("3", "0.50", r, commands=rows))
        return out

    def test_the_points_late_count_is_over_its_own_commands_and_the_real_sessions_have_theirs(self) -> None:
        cells = self.cells()
        res = e1.analyse(cells, CFG)
        self.assertEqual((res.points[HALF].offered, res.late[HALF]), (303, 6))  # a failed row can be late: 2 in each cell
        self.assertEqual((res.real_points[HALF].offered, res.late_real[HALF]), (30, 3))
        self.assertEqual([res.late_by_cell[c.name] for c in cells], [2, 2, 2])
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual([made["NumRetCopackOffHalf" + k] for k in ("Offered", "LateOffered", "RealOffered", "RealLateOffered")],
                         ["303", "6", "30", "3"])
        report = e1.report(res)
        self.assertIn("offered over 1000 ms late 6 (by cell: " + ", ".join(f"{c.name} 2" for c in cells) + ")", report)
        self.assertIn("the sessions on the real server: offered 30, failed or timed out 0, offered over 1000 ms late 3, p90", report)

    def test_the_level_where_every_session_is_real_counts_its_real_sessions(self) -> None:
        rows = cmds(40, 10.0, server="real") + cmds(5, 10.0, prefix="x")
        rows[0]["submit_late_ms"], rows[40]["submit_late_ms"] = "1500", "1500"
        res = e1.analyse([cell("3", "real", 42, commands=rows)], CFG)
        self.assertEqual((res.points[("3", "real")].offered, res.late[("3", "real")], res.late_real.get(("3", "real"))), (40, 1, None))


class TestTheHeadlineAtEveryLevel(unittest.TestCase):
    def test_cell_headline_gives_the_p95_where_the_panel_prints_its_own_p90(self) -> None:
        rows = [cmd(f"a{i}", 10.0 * (i + 1), server="real") for i in range(100)]
        c = cell("3", "real", 42, commands=rows)
        p = e1.analyse([c], CFG).points[("3", "real")]
        self.assertEqual((p.rule["quantile"], e1.quantile(p.by_repeat[42], p.rule["quantile"])), (0.9, 900.0))
        self.assertEqual(e1.cell_headline(c, CFG), e1.Headline(100, 0, 0.0, 950.0))
        self.assertIn("p95 at every level", " ".join(e1.cell_headline.__doc__.split()))

    def test_the_numbers_file_holds_a_value_with_6_decimal_places(self) -> None:
        res = e1.analyse([cell(commands=cmds(3, bad=1))], CFG)
        made = {n["macro"]: (n["value"], n["printed"]) for n in e1.numbers(res)}
        self.assertEqual(made["NumRetCopackOffHalfFailedPct"], ("33.333333", "33.33"))


class TestLinesCountsAndEmptyInputs(unittest.TestCase):
    """Lines, counts, unplanned cells, failures, stamps and empty inputs."""

    def test_a_level_with_too_few_commands_does_not_end_the_line_and_is_named(self) -> None:
        cells = [cell("3", "0.12", 42, commands=cmds(10, bad=1))]
        cells += [cell("3", lv, r, commands=cmds(100)) for lv in ("0.25", "0.50") for r in CFG["repeats"]]
        res = e1.analyse(cells, CFG)
        self.assertEqual([res.points[("3", lv)].mark for lv in ("0.12", "0.25", "0.50")], ["few", "solid", "solid"])
        self.assertIn("mark few", e1.report(res))
        self.assertIn("too few to end the line", e1.report(res))

    def test_no_value_or_real_mark_of_a_line_after_its_end(self) -> None:
        cells = [cell("3", lv, r, commands=cmds(100, bad=b) + cmds(12, 900.0, prefix="r", server="real"))
                 for r in CFG["repeats"] for lv, b in (("0.12", 5), ("0.25", 0))]
        res = e1.analyse(cells, CFG)
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetCopackOffEighthMark"], made["NumRetCopackOffQuarterMark"]), ("3", "0"))
        for gone in ("CmdMs", "CmdMsRepOne", "RealMark", "RealCmdMs", "CmdMsSecondHalf", "CmdMsNoStandIn"):
            self.assertNotIn("NumRetCopackOffQuarter" + gone, made)
        self.assertIn("NumRetCopackOffEighthRealMark", made)
        self.assertEqual(made["NumRetCopackOffQuarterFailedPct"], "0.00")  # panel C keeps the level
        self.assertTrue(res.real_points[("3", "0.25")].past)

    def test_cells_that_the_entry_does_not_plan_are_named_and_not_read(self) -> None:
        cells = three() + [cell("5", "real", 42, name="unplanned-main", commands=cmds(5)),
                           cell("3", "0.50", 42, kind="burst", burst=16, name="unplanned-size", commands=cmds(5)),
                           cell("3", "0.75", 42, kind="burst", burst=32, name="other-level", commands=cmds(50))]
        res = e1.analyse(cells, CFG)
        text_ = e1.report(res)
        for name in ("unplanned-main (set-up 5, main, level real)", "unplanned-size (set-up 3, burst, level 0.50, 16 at once)",
                     "other-level (set-up 3, burst, level 0.75, 32 at once)"):
            self.assertIn(name, text_)
        self.assertEqual(res.bursts[("3", 32)].values, [])  # a burst cell of another level is not pooled

    def test_counters_that_cannot_be_true_stop_or_are_named(self) -> None:
        many = result_row(command_failed=673)
        with self.assertRaisesRegex(e1.E1Error, "lost_sessions is 673, and the cell has 672 sessions"):
            e1.lost_sessions(cell(row=many))
        c = cell(commands=cmds(10, bad=2), row=result_row(failed_commands=3))
        self.assertIn("the row's failed_commands is 3, and 2 command rows have ok 0", e1.report(e1.analyse([c], CFG)))

    def test_a_failed_verify_is_printed_apart_and_is_no_failed_command_or_lost_session(self) -> None:
        rows = cmds(100) + [cmd("v", 5.0, turn=9, step=3, op="VERIFY", ok=0, error="command_failed", cause="command_failed")]
        c = cell(commands=rows, row=result_row(command_failed=1, failed_commands=1))
        res = e1.analyse([c], CFG)
        self.assertEqual((res.points[HALF].bad, res.verify[HALF]), (0, 1))
        self.assertEqual(res.lost[HALF]["command_failed"], 0)  # the harness counted it as command_failed: it goes apart
        made = {n["macro"]: n["printed"] for n in e1.numbers(res)}
        self.assertEqual((made["NumRetCopackOffHalfVerifyFailed"], made["NumRetCopackOffHalfLostPct"]), ("1", "0.00"))
        self.assertIn("A VERIFY answered not ok (a loss of sandbox state, printed apart): main-s3-l0.50-r42", e1.report(res))
        # With the harness's own word: the row's column, and the cause apart from the four of a lost session.
        row = {**result_row(), "lost_sessions": "1", "lost_by_cause": "wake_timeout=0 wake_failed=0 command_timeout=0 "
               "command_failed=0 verify_failed=1", "verify_failed": "1"}
        c = cell(commands=cmds(100), row=row)
        self.assertEqual((e1.verify_failures(c), e1.lost_sessions(c)["command_failed"], sum(e1.lost_sessions(c).values())), (1, 0, 0))

    def test_an_empty_server_is_a_stand_in_and_sleeps_are_not_in_the_real_mark(self) -> None:
        rows = cmds(100) + [cmd("x", 5000.0)] + cmds(12, 900.0, prefix="r", server="real") + cmds(5, 9000.0, prefix="s", server="real",
                                                                                               op="SLEEP")
        rows[100]["server"] = ""
        res = e1.analyse([cell("3", "0.50", r, commands=rows) for r in CFG["repeats"]], CFG)
        self.assertEqual((res.points[HALF].offered, res.real_points[HALF].offered, res.real_points[HALF].value), (303, 36, 900.0))

    def test_a_nan_or_a_wrong_sampler_column_is_a_stopped_line(self) -> None:
        for name, body, words in (
                ("requests.csv", None, "ttft_ms is not a finite number"),
                ("samples.csv", "mono_ns,kv_read_bytes,pswpout\n1,1,0\n", "the samplers file has the columns sample_mono_ms")):
            c = pre_cell()
            if body is None:
                c.requests[0]["ttft_ms"] = "nan"
            with tempfile.TemporaryDirectory() as d:
                save(Path(d) / "runs", c)
                if body is not None:
                    (Path(d) / "runs" / c.name / name).write_text(body, encoding="utf-8")
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    code = e1.main(["--runs", str(Path(d) / "runs"), "--out", str(Path(d) / "out")])
                self.assertEqual((code, out.getvalue()), (2, ""), name)
                self.assertIn("STOPPED: ", err.getvalue())
                self.assertIn(words, err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())
                self.assertFalse((Path(d) / "out").exists())

    def test_an_empty_folder_of_runs_is_a_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "runs").mkdir()
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                code = e1.main(["--runs", str(Path(d) / "runs"), "--out", str(Path(d) / "out")])
            self.assertEqual(code, 2)
            self.assertIn("holds no cell.json", err.getvalue())
            self.assertFalse((Path(d) / "out").exists())

    def test_the_count_of_the_label_comes_from_the_cells(self) -> None:
        def cells(n_real: int) -> list[e1.Cell]:
            return [cell("3", lv, 42, requests=[req(f"r{i}", 400 + i, 1.0) for i in range(n_real)]) for lv in ("0.50", "0.75")]
        made = {m["macro"]: m["printed"] for m in e1.numbers(e1.analyse(cells(24), CFG))}
        self.assertEqual(made["NumRetHostRealSessions"], "24")
        mixed = cells(24)
        mixed[1].requests = mixed[1].requests[:20]
        self.assertNotIn("NumRetHostRealSessions", {m["macro"] for m in e1.numbers(e1.analyse(mixed, CFG))})

    def test_the_wait_budget_reads_the_p95_of_unequal_merges_and_only_committed_ones(self) -> None:
        pre = pre_cell(freezes=[freeze(i, i + 0.5, chunks=10 * (i + 1)) for i in range(30)] + [freeze(40, 0, durable_mono_ns=0, chunks=10 ** 6)])
        pre.requests = [req("q", 0.0, ""), req("p", 30.0, 1.0)]  # no token: a wait of 120 s, the whole window of 60 s
        got = e1.wait_budget(pre, CFG)
        self.assertEqual((got.merges, got.share), (30, 1.0))
        self.assertEqual(got.p95_s, e1.quantile([10 * (i + 1) * 0.1 for i in range(30)], 0.95))  # 290 x 100 ms = 29.0 s
        self.assertEqual((got.p95_s, got.on), (29.0, False))

    def test_a_write_that_ends_at_the_submit_overlaps_it(self) -> None:
        c = cell(samples=samples(40, 20.0), run_start_mono_ms=T0 / 1e6, freezes=[freeze(9.0, 10.0)],
                 requests=[req("at", 10.0, 1.0), req("after", 10.001, 2.0)])
        ov = e1.overlap(c, CFG)
        self.assertEqual((ov.hit, ov.clear), ([1.0], [2.0]))


def made_up_run() -> list[e1.Cell]:
    """Every planned cell with rows: set-up 1 ends at the level 0.75, and set-up 2 is hollow from the level 0.50."""
    cells = [pre_cell(), screen_cell("untuned", 1000.0, kernel=0), screen_cell("all8", 800.0, kernel=9)]
    marked = frozenset((f"a{i}", 1) for i in range(30))
    for n, s in enumerate(CFG["setups"]):
        for k, level in enumerate(s["levels"]):
            real = level == "real"
            bad = 7 if (s["id"], level) == ("1", "0.75") else 3 if s["id"] == "2" and level in ("0.50", "0.75", "1.10") else 0
            for r in CFG["repeats"]:
                ms = 40.0 * (n + 1) * (k + 1) + r
                commands = (cmds(40, ms, server="real") if real else
                            cmds(110, ms, bad=bad) + cmds(15, 2 * ms, prefix="r", server="real") + cmds(5, 9.0, prefix="s", op="SLEEP"))
                # One point whose repeats offer different counts: each launch set its levels from its own check.
                more = {"sessions": SESSIONS[level] + 32 * (r - 43)} if (s["id"], level) == ("2", "0.50") else {}
                cells.append(cell(s["id"], level, r, commands=commands, stand_ins=marked, floor_sessions=1332, no_room_sessions=1500, **more,
                                  row=result_row(command_failed=bad), sessions_of_file=frozenset(f"{level}-{r + i % 2}-{i}" for i in range(10)),
                                  requests=[req(f"q{i}", 400 + i, 300.0 * (k + 1) + r) for i in range(30)]))
        for size in s.get("bursts", []):
            cells += [cell(s["id"], "0.50", r, kind="burst", burst=size, commands=cmds(3 * size, 500.0 * (n + 1))) for r in CFG["repeats"]]
    return cells


def save(root: Path, c: e1.Cell) -> None:
    """Write a cell as the files that the analysis reads."""
    folder = root / c.name
    folder.mkdir(parents=True)
    (folder / "cell.json").write_text(json.dumps(c.meta), encoding="utf-8")
    for name, columns, rows in (("commands.csv", COLUMNS, c.commands), ("requests.csv", REQUEST_COLUMNS, c.requests),
                                ("samples.csv", ("sample_mono_ms", "pswpout", "server_read_kb", "server_pids"), c.samples)):
        if rows:
            with (folder / name).open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(columns), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
    if c.row is not None:
        with (folder / "messy_real_world_stress.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["schema", "run_id", *c.row], lineterminator="\n")
            w.writeheader()
            w.writerow({"schema": "copack-messy/1", "run_id": "r", **c.row})
    if c.freezes:
        (folder / "density-freezes.jsonl").write_text("".join(json.dumps(on_disk(f)) + "\n" for f in c.freezes), encoding="utf-8")


def swap_rows(path: Path, rows: list[dict]) -> None:
    """An E1 rows file with the columns of the swap-out line: the set-up, the exit code and pswpout_delta."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["experiment_id", "cell", "run_tag", "answers_from", "void", "e1_setup", "exit_code", "pswpout_delta"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows({"experiment_id": "E61", "cell": "x", "void": "0", "exit_code": "0", **r} for r in rows)


class TestASwapOutOutsideTheSwapSetUpsIsNamed(unittest.TestCase):
    """The kit's swap file is on in every cell: the report names each row of a set-up other than 1 and 5, and of a
    16-VM check, whose pswpout_delta is above 0. A print only: no number and no rule reads it."""

    HEAD = ("Swap-out outside the swap set-ups (E1 rows of a set-up other than 1 and 5, and of every 16-VM check, with "
            "pswpout_delta above 0): ")
    QUIET = [{"run_tag": "t-3", "e1_setup": "3", "pswpout_delta": "0"}, {"run_tag": "t-2", "e1_setup": "2", "pswpout_delta": "0"},
             {"run_tag": "t-vm", "e1_setup": "VM16", "pswpout_delta": "0"},
             # The swap set-ups swap by design: their counts are not named.
             {"run_tag": "t-1", "e1_setup": "1", "pswpout_delta": "50000"}, {"run_tag": "t-5", "e1_setup": "5", "pswpout_delta": "7"}]

    def test_none_when_no_such_row_has_a_count_above_0(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            swap_rows(Path(d) / "E61" / "one_host_e1_rows_a.csv", self.QUIET)
            rows = e1.read_rows(d)
            self.assertEqual((rows.swap_outs, rows.swap_counted, rows.swap_no_count), ([], 3, 0))
            self.assertEqual(e1.swap_out_line(rows), self.HEAD + "none.")
        # The line reads rows: with no rows file it says none too, and the two counts say that nothing was read.
        self.assertEqual(e1.swap_out_line(e1.RowsRead()), self.HEAD + "none.")
        self.assertEqual(e1.rows_lines(e1.analyse(three(), CFG))[-1], self.HEAD + "none.")

    def test_each_row_with_a_count_above_0_is_named_with_its_value(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            swap_rows(Path(d) / "E61" / "one_host_e1_rows_a.csv", [
                *self.QUIET, {"run_tag": "t-4", "e1_setup": "4", "pswpout_delta": "120"},
                {"run_tag": "t-2b", "e1_setup": "2", "pswpout_delta": "1.0"}, {"run_tag": "t-T4", "e1_setup": "T4", "pswpout_delta": "9"},
                # No count: an empty cell and a word. Not a call of the lane: no run tag, or no exit code.
                {"run_tag": "t-3b", "e1_setup": "3", "pswpout_delta": ""}, {"run_tag": "t-3c", "e1_setup": "3", "pswpout_delta": "nan"},
                {"run_tag": "", "e1_setup": "3", "pswpout_delta": "5"}, {"run_tag": "t-3d", "e1_setup": "3", "exit_code": "", "pswpout_delta": ""}])
            swap_rows(Path(d) / "E61s" / "one_host_e1_smoke_rows_b.csv", [{"run_tag": "s-vm", "e1_setup": "VM16", "pswpout_delta": "4"}])
            rows = e1.read_rows(d)
            self.assertEqual(rows.swap_outs, [("t-4", "4", 120), ("t-2b", "2", 1), ("t-T4", "T4", 9), ("s-vm", "VM16", 4)])
            self.assertEqual((rows.swap_counted, rows.swap_no_count), (7, 2))
            self.assertEqual(e1.swap_out_line(rows), self.HEAD + "t-4 (set-up 4) pswpout_delta 120; t-2b (set-up 2) pswpout_delta 1; "
                             "t-T4 (set-up T4) pswpout_delta 9; s-vm (the 16-VM check) pswpout_delta 4. Such rows with no "
                             "pswpout_delta, of which nothing is known: 2.")

    def test_a_rows_file_with_no_such_column_gives_rows_with_no_count(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            rows_file(Path(d) / "E61" / "one_host_e1_rows_a.csv", [{"run_tag": "t-3", "answers_from": "real_and_standin"}])
            self.assertEqual(e1.swap_out_line(e1.read_rows(d)), self.HEAD + "none. Such rows with no pswpout_delta, of which "
                             "nothing is known: 1.")

    def test_the_build_prints_the_line_and_an_event_changes_no_number(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            got = {}
            for name, delta in (("quiet", "0"), ("event", "33")):
                root = Path(d) / name / "runs"
                for c in made_up_run():
                    if c.kind == "burst":
                        c.name = f"{c.name}-b{c.burst}"
                    save(root, c)
                swap_rows(root / "one_host_e1_rows_a.csv", [{"run_tag": "t-3", "e1_setup": "3", "pswpout_delta": delta}])
                code, out, err = run_main("--runs", str(root), "--out", str(Path(d) / name / "out"))
                self.assertEqual(code, 0, err)
                got[name] = (out, {p.name: p.read_text(encoding="utf-8") for p in sorted((Path(d) / name / "out").iterdir())})
            quiet, event = self.HEAD + "none.", self.HEAD + "t-3 (set-up 3) pswpout_delta 33."
            for name, line in (("quiet", quiet), ("event", event)):
                self.assertEqual(got[name][0].count(self.HEAD), 1)
                self.assertIn(line + "\n", got[name][0])
                self.assertIn(line + "\n", got[name][1]["e1_report.txt"])
            # The event changes that one line of the report and of stdout, and no byte of the numbers files.
            for f in ("numbers_e1.csv", "numbers_e1.tex"):
                self.assertEqual(got["event"][1][f], got["quiet"][1][f])
            self.assertEqual(got["event"][1]["e1_report.txt"].replace(event, quiet), got["quiet"][1]["e1_report.txt"])
            self.assertEqual(got["event"][0].replace(event, quiet), got["quiet"][0])


class TestAFullDriveIsAVoidCell(unittest.TestCase):
    """Version 6 of the rule: a cell whose result row ends on disk_full is void. Nothing else of the rule changed."""

    def full(self, c: e1.Cell) -> e1.Cell:
        c.row = {**(c.row or result_row()), "end_cause": "disk_full"}
        return c

    def test_the_rule_reads_the_cells_as_if_the_full_one_were_not_there(self) -> None:
        for setup, repeat in (("4", 42), ("3", 43), ("3A", 44)):
            with self.subTest(setup=setup, repeat=repeat):
                cells = level_cells()
                gone = next(c for c in cells if (c.setup, c.repeat) == (setup, repeat))
                with_full = [*(c for c in cells if c is not gone), self.full(gone)]
                got, want = decide(pre_cell(), *with_full), decide(pre_cell(), *(c for c in cells if c is not gone))
                self.assertEqual((got.outcome, got.lines), (want.outcome, want.lines))
                res = e1.analyse([pre_cell(), *with_full], CFG)
                self.assertNotIn(gone, res.cells)
                self.assertEqual([v.tag for v in res.rows.void], [gone.name])
                self.assertIn("disk_full", res.rows.void[0].reason)
        # The same cells with no full drive decide as before the version: the rule's outcome is unchanged.
        self.assertEqual(decide(pre_cell(), *level_cells()).outcome, e1.analyse([pre_cell(), *level_cells()], CFG).decision.outcome)

    def test_a_full_burst_cell_and_a_full_precondition_cell_are_void(self) -> None:
        bursts = [cell("3", "0.50", r, kind="burst", burst=8, commands=cmds(24, 500.0)) for r in CFG["repeats"]]
        res = e1.analyse([*bursts[:2], self.full(bursts[2])], CFG)
        self.assertEqual([v.kind for v in res.rows.void], ["burst"])
        self.assertEqual(sorted(c.repeat for c in res.cells), [42, 43])
        full_pre = e1.analyse([self.full(pre_cell()), *level_cells()], CFG)
        self.assertEqual([v.kind for v in full_pre.rows.void], ["precondition"])
        self.assertEqual(full_pre.decision.outcome, e1.analyse(level_cells(), CFG).decision.outcome)

    def test_other_end_causes_are_still_read(self) -> None:
        for cause in ("target_reached", "oom_kill", "admission_timeout", "harness_error", ""):
            with self.subTest(cause=cause):
                c = cell("3", "0.50", 42, commands=cmds(10), row={**result_row(), "end_cause": cause})
                self.assertFalse(e1.is_disk_full(c))
                self.assertEqual(e1.analyse([c], CFG).rows.void, [])
        self.assertFalse(e1.is_disk_full(cell("3", "0.50", 42, commands=cmds(10))))  # no result row

    def test_the_build_names_the_cell_and_its_numbers_are_those_without_it(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            run = made_up_run()
            gone = next(c for c in run if (c.setup, c.level, c.repeat, c.kind) == ("3", "0.50", 43, "main"))
            for name, cells in (("without", [c for c in run if c is not gone]), ("full", run)):
                root = Path(d) / name / "runs"
                for c in cells:
                    if c.kind == "burst":
                        c.name = c.name if c.name.endswith(f"-b{c.burst}") else f"{c.name}-b{c.burst}"
                    save(root, self.full(copy.deepcopy(c)) if c is gone else c)
                code, out, err = run_main("--runs", str(root), "--out", str(Path(d) / name / "out"))
                self.assertEqual(code, 0, err)
            self.assertIn(f"void cells, not read: {gone.name}: the result row has the end cause disk_full", out)
            self.assertEqual((Path(d) / "full" / "out" / "numbers_e1.csv").read_bytes(),
                             (Path(d) / "without" / "out" / "numbers_e1.csv").read_bytes())


def on_disk(record: dict) -> dict:
    """A record as files hold it: every ``*_mono_ns`` stamp in ms under ``*_mono_ms``, by the harness's rule."""
    return {(k[:-8] + "_mono_ms" if k.endswith("_mono_ns") else k): (round(v / 1_000_000, 6) if k.endswith("_mono_ns") and v else v)
            for k, v in record.items()}


class TestTheCommand(unittest.TestCase):
    def run_main(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = e1.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_a_build_from_files_gives_the_numbers_of_the_rows_in_memory(self) -> None:
        cells = [pre_cell(), *level_cells()]
        fleet = {"agents": [{"agent_id": f"a{i}", "calls": [{"tool": None}, {"tool": {"op": "analyze", **({"no_class": True} if i < 30 else {})}}],
                             "end": {"tool": None}} for i in range(300)]}
        for c in cells[1:]:
            c.meta["fleet_file"] = "../fleet.json"
            c.stand_ins, c.sessions_of_file, c.row = e1.stand_in_tools(fleet), e1.file_sessions(fleet), result_row()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "runs").mkdir()
            (root / "runs" / "fleet.json").write_text(json.dumps(fleet), encoding="utf-8")
            for c in cells:
                save(root / "runs", c)
            code, out, err = self.run_main("--runs", str(root / "runs"), "--out", str(root / "out"))
            self.assertEqual((code, err), (0, ""))
            want = e1.numbers(e1.analyse(cells, CFG))
            self.assertEqual((root / "out" / "numbers_e1.tex").read_text(encoding="utf-8"), e1.render_tex(want))
            self.assertEqual((root / "out" / "e1_report.txt").read_text(encoding="utf-8") + f"numbers_e1.tex: {len(want)} macros from "
                             f"{len(cells)} cells\n", out)
            with (root / "out" / "numbers_e1.csv").open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([r["macro"] for r in rows], sorted(n["macro"] for n in want))
            self.assertIn("Outcome: set-up 4 keeps the promise.", out)
            self.assertIn("NumRetCopackOffHalfCmdMsNoStandIn", {r["macro"] for r in rows})
            again = self.run_main("--runs", str(root / "runs"), "--out", str(root / "again"))
            self.assertEqual(again[1], out)
            self.assertEqual((root / "again" / "numbers_e1.tex").read_bytes(), (root / "out" / "numbers_e1.tex").read_bytes())

    def test_the_leak_rule_passes_over_every_file_that_the_module_writes(self) -> None:
        from copack_agents import leak_check

        pats = leak_check.load_leak_patterns()
        res = e1.analyse(made_up_run(), CFG)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            e1.write(res, out)
            (Path(d) / "paper" / "figures").mkdir(parents=True)
            e1.write_paper(Path(d) / "paper", CFG)
            written = sorted(p for p in Path(d).rglob("*") if p.is_file())
            self.assertEqual([p.name for p in written], ["e1_report.txt", "numbers_e1.csv", "numbers_e1.tex", "e1-slots.tex", "returns.tikz"])
            for path in written:
                if path.suffix == ".csv":
                    with path.open(newline="", encoding="utf-8") as fh:
                        rows = list(csv.DictReader(fh))
                    self.assertGreater(len(rows), 500)
                    leak_check.check_tree(rows, pats, path.name)
                    self.assertFalse([r["macro"] for r in rows if " / " in r["formula"] or " / " in r["what"]])
                else:
                    leak_check.check_tree(path.read_text(encoding="utf-8").splitlines(), pats, path.name)
        # The rule is real: a division with a slash after a space is refused.
        for probe in ({"formula": "100 * failed / offered"}, {"value": "0.3333333"}):
            with self.assertRaises(leak_check.LeakRuleError):
                leak_check.check_tree(probe, pats, "probe")
        self.assertEqual([r["value"] for r in e1.numbers(res) if r["macro"] == "NumRetCopackOffHalfFailedPct"],
                         [format(round(float(next(n["value"] for n in e1.numbers(res) if n["macro"] == "NumRetCopackOffHalfFailedPct")), 6),
                                 ".15g")])

    def test_every_macro_line_has_one_form_and_a_name_of_letters(self) -> None:
        text = e1.render_tex(e1.numbers(e1.analyse(made_up_run(), CFG)))
        lines = [ln for ln in text.splitlines() if not ln.startswith("%")]
        self.assertGreater(len(lines), 500)
        for ln in lines:
            self.assertRegex(ln, r"^\\newcommand\{\\NumRet[A-Za-z]+\}\{[^{}%]+\}% src=\S")
        self.assertEqual(lines, sorted(lines, key=lambda ln: ln.split("}")[0]))

    def test_a_cell_folder_name_that_the_leak_rule_refuses_stops_and_nothing_is_written(self) -> None:
        twelve = "".join(str(i % 10) for i in range(1, 13))  # built here: a run of 12 digits is not written into this file
        with tempfile.TemporaryDirectory() as d:
            c = pre_cell()
            c.name = f"oh_{twelve}_s42_e1_02_3_c0_n672"  # a renamed folder: the run script's own tags hold at most 8 digits
            save(Path(d) / "runs", c)
            code, out, err = self.run_main("--runs", str(Path(d) / "runs"), "--out", str(Path(d) / "out"))
            self.assertEqual((code, out), (2, ""))
            # The stop names the macro of the first refused line (letters only), not a line of a file that is not written,
            # and never the rule's own words.
            res = e1.analyse([c], CFG)
            first = sorted(n["macro"] for n in e1.numbers(res) if twelve in n["cells"])[0]
            advice = ("The refused words are most often the name of a cell's folder: name the folder as the run script does, and "
                      "build again")
            self.assertEqual(err, f"STOPPED: the leak rule refuses the line of the macro {first} in numbers_e1.tex, so no file is "
                                  f"written. {advice}\n")
            self.assertTrue(first.isalpha())
            self.assertNotIn("pattern", err)
            self.assertFalse((Path(d) / "out").exists())
            # The same check runs on each of the three texts, also when only the report holds the name.
            with mock.patch.object(e1, "render_tex", return_value="% clean\n"):
                with self.assertRaises(e1.E1Error) as stop:
                    e1.write(res, Path(d) / "out2")
                self.assertEqual(str(stop.exception), f"the leak rule refuses the line of the macro {first} in numbers_e1.csv, so no "
                                                      f"file is written. {advice}")
                with mock.patch.object(e1, "numbers", return_value=[]):
                    with self.assertRaises(e1.E1Error) as stop:
                        e1.write(res, Path(d) / "out2")
                # The report's line is shown with the refused word taken out.
                self.assertRegex(str(stop.exception), r"^the leak rule refuses line \d+ of e1_report\.txt, which reads: .*\(refused\).*, "
                                                      r"so no file is written\. The refused words are most often")
                self.assertNotIn(twelve, str(stop.exception))
            self.assertFalse((Path(d) / "out2").exists())
            # The same cell under a name of the run script's form is written.
            c.name = "oh_20261221T164222Z_s42_e1_02_3_c0_n672"
            self.assertTrue(e1.write(e1.analyse([c], CFG), Path(d) / "out3"))
            self.assertEqual(sorted(p.name for p in (Path(d) / "out3").iterdir()), ["e1_report.txt", "numbers_e1.csv", "numbers_e1.tex"])

    def test_a_samplers_row_with_no_stamp_or_with_a_word_stops_with_exit_code_2(self) -> None:
        for column, value, words in (("sample_mono_ms", "", "line 5: no number in sample_mono_ms"),
                                     ("sample_mono_ms", "nan", "line 5: sample_mono_ms is not a finite number"),
                                     ("server_read_kb", "abc", "line 5: no number in server_read_kb"),
                                     ("pswpout", "inf", "line 5: pswpout is not a finite number")):
            c = pre_cell()
            c.samples[3][column] = value  # the fourth row: line 5 of the file
            with tempfile.TemporaryDirectory() as d:
                save(Path(d) / "runs", c)
                code, out, err = self.run_main("--runs", str(Path(d) / "runs"), "--out", str(Path(d) / "out"))
                self.assertEqual((code, out), (2, ""), (column, value))
                self.assertIn("STOPPED: pre-C0: the samplers file, " + words, err)
                self.assertNotIn("Traceback", err)
                self.assertFalse((Path(d) / "out").exists())

    def test_rows_of_another_schema_stop_with_exit_code_2(self) -> None:
        c = cell(commands=cmds(3))
        for row in c.commands:
            row["schema"] = "copack-commands/1"
        with tempfile.TemporaryDirectory() as d:
            save(Path(d) / "runs", c)
            code, out, err = self.run_main("--runs", str(Path(d) / "runs"), "--out", str(Path(d) / "out"))
            self.assertEqual((code, out), (2, ""))
            self.assertIn("STOPPED: main-s3-l0.50-r42/commands.csv, line 2: the schema is 'copack-commands/1'", err)
            self.assertFalse((Path(d) / "out").exists())
            self.assertEqual(self.run_main("--runs", str(Path(d) / "none"), "--out", str(Path(d) / "out"))[0], 2)

    def test_stamps_on_disk_are_ms_and_the_rows_run_start_puts_them_on_the_run_clock(self) -> None:
        # The harness's parks.jsonl in ms, a sampler in ms, and the row's run_start_mono_ms; the cell file names another start.
        c = cell("3", run_start_mono_ms=1.0, window_start_s=0.0, window_end_s=40.0, samples=samples(40, 20.0),
                 row={**result_row(), "run_start_mono_ms": str(T0 / 1e6)}, requests=[req("q", 15.2, 700.0), req("p", 30.0, 600.0)])
        park = {**on_disk(freeze(15, 25)), "schema": "copack-parks/1"}
        with tempfile.TemporaryDirectory() as d:
            save(Path(d), c)
            (Path(d) / c.name / "parks.jsonl").write_text(json.dumps(park) + "\n", encoding="utf-8")
            got = e1.read_runs(d, CFG)[0]
            self.assertEqual((got.t0_ns, got.freezes[0]["durable_mono_ns"], got.freezes[0]["kill_mono_ns"]),
                             (T0, T0 + 25_000_000_000, T0 + 15_000_000_000))
            self.assertNotIn("durable_mono_ms", got.freezes[0])
            ov = e1.overlap(got, CFG)
            self.assertEqual((ov.share_pct, ov.hit, ov.clear), (25.0, [700.0], [600.0]))
            (Path(d) / c.name / "parks.jsonl").write_text(json.dumps(freeze(15, 25) | {"schema": "copack-parks/1"}) + "\n",
                                                          encoding="utf-8")
            with self.assertRaisesRegex(e1.E1Error, "is in ns; files hold stamps in ms"):
                e1.read_runs(d, CFG)
            (Path(d) / c.name / "parks.jsonl").write_text(json.dumps(park | {"schema": "copack-density-freezes/1"}) + "\n",
                                                          encoding="utf-8")
            with self.assertRaisesRegex(e1.E1Error, "parks.jsonl: a line's schema is not copack-parks/1"):
                e1.read_runs(d, CFG)
        self.assertEqual((e1.ms_to_ns(5000.000001), e1.ms_to_ns(0)), (5_000_000_001, 0))

    def test_a_cell_is_read_through_the_files_map_of_its_cell_file(self) -> None:
        c = cell("3", window_start_s=0.0, window_end_s=40.0, samples=samples(40, 20.0), commands=cmds(5),
                 row={**result_row(), "run_start_mono_ms": str(T0 / 1e6)}, requests=[req("q", 15.2, 700.0)], freezes=[freeze(15, 25)],
                 fleet_file="fleet.json")
        names = {"row": "raw/row.csv", "commands": "raw/c.csv", "requests": "raw/r.csv", "parks": "raw/parks.jsonl",
                 "freezes": "raw/fr.jsonl", "samplers": "raw/samplers_c_n672.csv"}
        default = {"row": "messy_real_world_stress.csv", "commands": "commands.csv", "requests": "requests.csv",
                   "freezes": "density-freezes.jsonl", "samplers": "samples.csv"}
        with tempfile.TemporaryDirectory() as d:
            save(Path(d), c)
            folder = Path(d) / c.name
            # A fleet file with no fixed time: no offered set of its own, so the rows are read (it is no E1 file).
            (folder / "fleet.json").write_text(json.dumps({"agents": [{"agent_id": "a0", "calls": [], "end": {}}]}), encoding="utf-8")
            (folder / "raw").mkdir()
            for key, name in default.items():
                (folder / name).rename(folder / names[key])
            # Files under the default names are not read once the cell file has the map.
            (folder / "commands.csv").write_text("schema\nother/1\n", encoding="utf-8")
            (folder / "density-freezes.jsonl").write_text("not json\n", encoding="utf-8")

            def write(files: object) -> None:
                (folder / "cell.json").write_text(json.dumps({**c.meta, "files": files}), encoding="utf-8")

            write(names)  # parks names a file that is not there: a run with no park writes none
            got = e1.read_runs(d, CFG)[0]
            self.assertEqual((len(got.commands), len(got.requests), len(got.freezes), len(got.samples), got.t0_ns, got.row["lost_sessions"]),
                             (5, 1, 1, 401, T0, "0"))
            self.assertEqual(e1.overlap(got, CFG).share_pct, 25.0)
            write({**names, "parks": None, "freezes": None, "samplers": None})
            got = e1.read_runs(d, CFG)[0]
            self.assertEqual((len(got.commands), got.freezes, got.samples), (5, [], []))
            for files, words in (({**names, "commands": "raw/none.csv"}, "files.commands names raw/none.csv, which is not there"),
                                 ({**names, "row": "/tmp/row.csv"}, "files.row is a path from the cell's folder, or null"),
                                 ({**names, "snapshots": "s.jsonl"}, "files is an object with the keys row, commands"),
                                 ("raw", "files is an object with the keys")):
                write(files)
                with self.assertRaisesRegex(e1.E1Error, words):
                    e1.read_runs(d, CFG)

    def test_a_cell_of_the_run_scripts_form_with_no_fleet_file_stops(self) -> None:
        c = cell(commands=cmds(5))
        files = {"row": None, "commands": "commands.csv", "requests": None, "parks": None, "freezes": None, "samplers": None}
        with tempfile.TemporaryDirectory() as d:
            save(Path(d), c)
            folder = Path(d) / c.name
            for meta, words in (({**c.meta, "files": files}, "the cell file names no fleet file"),
                                ({**c.meta, "files": files, "fleet_file": None}, "the cell file names no fleet file"),
                                ({**c.meta, "files": files, "fleet_file": "fleet.json"}, "the fleet file fleet.json cannot be read")):
                (folder / "cell.json").write_text(json.dumps(meta), encoding="utf-8")
                with self.assertRaisesRegex(e1.E1Error, f"^{c.name}: {words}"):
                    e1.read_runs(d, CFG)
            # A link whose target is gone (a copy of the results folder without the fleet folder) stops the same way.
            (folder / "fleet.json").symlink_to(Path(d) / "gone" / "fleet.json")
            with self.assertRaisesRegex(e1.E1Error, f"^{c.name}: the fleet file fleet.json cannot be read: No such file"):
                e1.read_runs(d, CFG)
            # A cell file with no files map is read from its rows, as before.
            (folder / "cell.json").write_text(json.dumps(c.meta), encoding="utf-8")
            self.assertIsNone(e1.read_runs(d, CFG)[0].fleet_tools)

    def test_the_samplers_file_has_the_run_scripts_columns(self) -> None:
        c = cell("3", samples=[{"mono_ms": "1.0", "kv_read_bytes": "1", "pswpout": "0"}])
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / c.name
            folder.mkdir()
            (folder / "cell.json").write_text(json.dumps(c.meta), encoding="utf-8")
            (folder / "samples.csv").write_text("mono_ms,kv_read_bytes,pswpout\n1.0,1,0\n", encoding="utf-8")
            with self.assertRaisesRegex(e1.E1Error, "the samplers file has the columns sample_mono_ms, pswpout and server_read_kb"):
                e1.read_runs(d, CFG)

    def test_a_full_snapshot_in_the_park_records_is_a_snapshot_and_not_a_freeze(self) -> None:
        full = {**freeze(1, 2), "snapshot_type": "Full", "create_mono_ns": T0 + 10, "synced_mono_ns": T0 + 2_000_000_000,
                "snapshot_bytes": 672 * 2 ** 20}
        c = cell("2", freezes=[freeze(3, 4), full])
        with tempfile.TemporaryDirectory() as d:
            save(Path(d), c)
            got = e1.read_runs(d, CFG)[0]
            self.assertEqual((len(got.freezes), len(got.snapshots), got.snapshots[0]["snapshot_bytes"]), (1, 1, 672 * 2 ** 20))
            self.assertEqual(e1.cell_extras(got)["snapshot_bytes"], 672 * 2 ** 20)
            broken = {**full, "snapshot_bytes": None}
            (Path(d) / c.name / "density-freezes.jsonl").write_text(json.dumps(on_disk(broken)) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(e1.E1Error, "a snapshot record lacks one of"):
                e1.read_runs(d, CFG)

    def test_a_named_fleet_file_that_is_not_there_stops(self) -> None:
        c = cell(commands=cmds(3), fleet_file="fleet.json")
        with tempfile.TemporaryDirectory() as d:
            save(Path(d), c)
            with self.assertRaisesRegex(e1.E1Error, "the fleet file fleet.json cannot be read"):
                e1.read_runs(d, CFG)


def tex_command(folder: Path) -> list[str] | None:
    """How this host runs pdflatex in a folder: its own TeX, or the paper's image. None: neither is there."""
    run = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "figure.tex"]
    if shutil.which("pdflatex"):
        return run
    image = os.environ.get("PAPER_TEX_IMAGE", "copack-paper-tex")
    if shutil.which("docker") and subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0:
        return ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{folder}:/w", "-w", "/w", image, *run]
    return None


class TestTheFigureAndTheSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.made = e1.numbers(e1.analyse(made_up_run(), CFG))
        cls.names = {n["macro"] for n in cls.made}
        cls.slots = (REPO / "paper" / "e1-slots.tex").read_text(encoding="utf-8")
        cls.figure = (REPO / "paper" / "figures" / "returns.tikz").read_text(encoding="utf-8")
        cls.alias = dict(re.findall(r"^\\kalias\{(\w+)\}\{(\w+)\}$", cls.slots, flags=re.M))
        cls.suffix = dict(re.findall(r"^\\newcommand\{\\ksufRet(\w+)\}\{(\w+)\}$", cls.slots, flags=re.M))

    def test_the_two_tracked_files_are_what_the_command_writes(self) -> None:
        self.assertEqual(self.figure, e1.figure_text(CFG))
        self.assertEqual(self.slots, e1.slots_text(CFG))
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "figures").mkdir()
            with redirect_stdout(io.StringIO()):
                self.assertEqual(e1.main(["--paper", d]), 0)
            self.assertEqual((Path(d) / "figures" / "returns.tikz").read_text(encoding="utf-8"), self.figure)
            self.assertEqual((Path(d) / "e1-slots.tex").read_text(encoding="utf-8"), self.slots)

    def test_the_two_files_hold_names_and_no_value_of_a_run(self) -> None:
        self.assertNotIn("NumRet", self.figure)  # the figure names slots only
        for line in self.slots.splitlines():
            self.assertRegex(line, r"^(%.*|\\kalias\{Ret\w+\}\{NumRet\w+\}|\\newcommand\{\\ksufRet\w+\}\{[A-Za-z]+\}|)$")

    def test_every_macro_of_the_analysis_is_reached_through_a_slot(self) -> None:
        stems = sorted(self.alias.values(), key=len, reverse=True)
        self.assertFalse([n for n in self.names if not any(n.startswith(s) for s in stems)])

    def test_every_slot_and_suffix_that_the_figure_reads_exists_for_rows(self) -> None:
        code = "\n".join(ln for ln in self.figure.splitlines() if not ln.startswith("%"))
        read = set(re.findall(r"\\ret(?:join|link|point|bar|dot)\{(\w+)\}(?:\{(\w+)\}\{(?:solid|d|l))?", code))
        slots = {s for pair in read for s in pair if s}
        self.assertEqual(len(slots), 6 * 4 + 5 + 2 * 2)  # five lines over their levels, and two arms at two levels
        for slot in slots:
            self.assertIn("Ret" + slot, self.alias)
        for name in set(re.findall(r"\\ksufRet(\w+?)(?: Rep\w+)?\}", self.figure)):
            self.assertIn(name, self.suffix)
        for slot, name in (("CopackOffHalf", "CmdMs"), ("CopackOffHalf", "CmdMsRepThree"), ("CopackOffHalf", "TtftMs"),
                           ("CopackOffHalf", "FailedPct"), ("CopackOffHalf", "LostPct"), ("CopackOffHalf", "RealCmdMs"),
                           ("CopackOffHalf", "RealMark"), ("CopackOffHalf", "Sessions"), ("GateOnlyHalf", "Mark"),
                           ("CopackOffReal", "CmdMs"), ("Host", "FloorSessions"), ("Host", "NoRoomSessions")):
            self.assertIn(self.alias["Ret" + slot] + name, self.names)

    def test_the_made_up_run_has_every_kind_of_mark(self) -> None:
        printed = {n["macro"]: n["printed"] for n in self.made}
        self.assertEqual([printed[f"NumRetSwapTuned{t}Mark"] for t in ("Half", "ThreeQuarters", "Above")], ["1", "3", "0"])
        self.assertEqual(printed["NumRetStockSnapHalfMark"], "2")
        # The made-up run has one point whose repeats differ, so the TeX build draws the line under the label.
        self.assertEqual(printed["NumRetHostSessionsSpans"], "the level 0.50, 672 sessions (but set-up 2 640 to 704 sessions)")
        # The line grows down from its top, under the label, so a longer text never covers a panel.
        self.assertIn("\\node[anchor=north,text width=7.2cm,align=center,font=\\scriptsize] at (3.1,-6.8)", self.figure)
        self.assertIn("\\ifcsname\\kname{RetHost}{SessionsSpans}\\endcsname", self.figure)
        self.assertIn("{The repeats ran different counts: \\csname\\kname{RetHost}{SessionsSpans}\\endcsname.}", self.figure)

    def test_the_figure_is_whole_tex(self) -> None:
        code = "\n".join(ln.split("%")[0] if not ln.startswith("%") else "" for ln in self.figure.replace("\\%", "").splitlines())
        self.assertEqual(code.count("{"), code.count("}"))
        self.assertEqual((code.count("\\begin{tikzpicture}"), code.count("\\end{tikzpicture}")), (1, 1))
        self.assertEqual(len(re.findall(r"\\if(?:csname|num|case|x)\b", code)), code.count("\\fi") - code.count("\\fill"))
        # No count is typed into the label: it comes from the cells through a macro.
        self.assertIn("Retained sandboxes\\ifcsname\\kname{RetHost}{RealSessions}\\endcsname; "
                      "\\csname\\kname{RetHost}{RealSessions}\\endcsname\\ of them use the local server\\fi", code)
        self.assertNotIn("48", code.split("% the label")[-1].split("\n")[1])

    def test_the_figure_builds_with_the_numbers_and_without_them(self) -> None:
        main = (REPO / "paper" / "main.tex").read_text(encoding="utf-8")
        helpers = [ln for ln in main.splitlines() if ln.startswith(("\\newcommand{\\kalias}", "\\newcommand{\\kname}"))]
        self.assertEqual(len(helpers), 2)
        with tempfile.TemporaryDirectory(dir=os.environ.get("E1_TEX_TMP") or None) as d:
            folder = Path(d)
            command = tex_command(folder)
            if command is None:
                self.skipTest("no pdflatex and no TeX image on this host")
            os.chmod(folder, 0o755)
            (folder / "returns.tikz").write_text(self.figure, encoding="utf-8")
            (folder / "e1-slots.tex").write_text(self.slots, encoding="utf-8")
            for numbers in (e1.render_tex(self.made), "% no run\n"):
                (folder / "numbers_e1.tex").write_text(numbers, encoding="utf-8")
                (folder / "figure.tex").write_text("\n".join([
                    "\\documentclass{article}", "\\usepackage{tikz}", "\\usetikzlibrary{arrows.meta}", *helpers,
                    "\\input{numbers_e1.tex}", "\\input{e1-slots.tex}", "\\begin{document}",
                    "\\begin{figure}\\centering\\input{returns.tikz}\\end{figure}", "\\end{document}", ""]), encoding="utf-8")
                done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stdout[-3000:])
                self.assertGreater((folder / "figure.pdf").stat().st_size, 1000)
                (folder / "figure.pdf").unlink()


if __name__ == "__main__":
    unittest.main()
