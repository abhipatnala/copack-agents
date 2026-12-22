"""Test C's analysis (analysis/c8_order.py) on made-up cell folders.

The helpers at the top write a cell folder with the files that the run script and the harness write into it: the
cell file, calls.csv, servers.csv, metrics.csv, host.csv, the probe's rows, the fleet file and each server's stats
file. tests/test_analysis_c8_smoke.py uses them too.
"""
from __future__ import annotations

import csv
import io
import itertools
import json
import math
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from pathlib import Path
from unittest import mock

from analysis import c8_order as co

CFG = co.load_config()
SQUARE_CELLS = 8


GIB = 2 ** 30


def spec(i: int, cond: int | None, corrected: str = "think_as_acting", *, large: int = 16 * GIB, sessions: int = 48,
         **extra) -> dict:
    """One server of a cell file. The made-up launch has ``sessions`` for each server and a large tier of ``large``
    bytes; the config's conditions give the rule, the file tier and, for the small tier, the size."""
    t = dict(co.condition_table(CFG, corrected)[cond]) if cond is not None else {"rule": "phase_eta_v1",
                                                                                  "tier_bytes": co.LARGE, "file_tier": 0}
    if t["tier_bytes"] == co.LARGE:
        t["tier_bytes"] = large
    return {"server": i, "gpu": i, "port": 8000 + i, "condition": cond, **t, "sessions": sessions, **extra}


def ran(s: dict) -> dict:
    """The stats file of a server that ran the rule of its cell file."""
    return {"mode": s["rule"], **({"hold_reload_s_per_block": CFG["hold_reload_s_per_block"]} if s["rule"] == "ttl_hold"
                                  else {})}


def call(agent: str, k: int, server: int, state: str = "answered", prefix: int = 2000, prompt: int = 4000,
         usage: object = 1000, cached: object = 0, ttft: float = 50.0) -> dict:
    done = state == "answered"
    return {"schema": co.CALLS_SCHEMA, "agent_id": agent, "call": k, "server": server, "condition": "",
            "submit_s": "1.0000", "end_s": "2.0000", "ttft_ms": ttft if state in ("answered", "open_token") else "",
            "state": state, "prefix_chars": prefix, "prompt_chars": prompt, "usage_prompt_tokens": usage if done else "",
            "cached_tokens": cached if done else "", "gen_tokens": 10, "error": ""}


def _csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    cols = columns or (list(rows[0]) if rows else ["schema"])
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_cell(root: Path, seed: int, c: int | None, servers: list[dict], calls: list[dict], *, plan: str = "c8",
               kind: str = "cell", corrected: str = "think_as_acting", counters: dict | None = None,
               lost: dict | None = None, meta: dict | None = None, host: list[dict] | None = None,
               stats: dict | None = None, end_cause: str = "horizon", metrics: list[dict] | None = None,
               commands: list[dict] | None = None, fleet: dict | None = None, probe: list[dict] | None = None,
               name: str | None = None, harness: bool = True, row: dict | None = None) -> Path:
    """One cell folder. The servers.csv rows are summed from ``calls``, as the reader checks; a counter's growth is taken from
    ``counters[server][name]`` or, by default, from the calls: hits = their cached tokens, queries = their usage.
    Every server gets a stats file that shows its own rule; ``stats[server]`` adds keys to it or replaces them, and
    ``stats[server] = None`` writes no file for that server."""
    run_id = f"run-{seed}-{c}-{kind}"
    folder = root / "E64" / "cells" / (name or f"oh_x_s{seed}_c8_{0 if c is None else c:02d}_{kind}")
    folder.mkdir(parents=True)
    for r in calls:
        r["run_id"] = run_id
    rows = []
    for s in servers:
        i = s["server"]
        mine = [r for r in calls if r["server"] == i]
        sums = co.sum_calls([{k: str(v) for k, v in r.items()} for r in mine], "made up")
        grow = {"prefix_queries": sums["usage_prompt_tokens"], "prefix_hits": sums["cached_tokens"], "ext_queries": 0,
                "ext_hits": 0, "queue_time_sum": 10.0, "queue_time_count": 5, "preemptions": 0,
                "tier_chunk_hits": 7, "tier_read_mb": 2.5}
        grow.update((counters or {}).get(i, {}))
        line = {"schema": co.SERVERS_SCHEMA, "run_id": run_id, **{k: s[k] for k in ("server", "condition", "rule",
                                                                                   "tier_bytes", "file_tier", "sessions")},
                "lost_sessions": (lost or {}).get(i, 0), **sums, "unstarted_calls": 0, "metrics_start_s": "0.00",
                "metrics_end_s": "1200.00"}
        if line["condition"] is None:
            line["condition"] = ""
        for n in co.metric_names(CFG):
            g = grow[n]
            line[f"m_{n}_start"] = "" if g is None else 0
            line[f"m_{n}_end"] = "" if g is None else g
        rows.append(line)
    files = {"row": "messy_real_world_stress.csv", "commands": "commands.csv" if commands is not None else None,
             "parks": None, "calls": "calls.csv" if harness else None, "servers": "servers.csv" if harness else None,
             "metrics": "metrics.csv" if metrics is not None else None, "host": "host.csv" if host is not None else None,
             "probe": "probe.csv" if probe is not None else None}
    if harness:
        _csv(folder / "calls.csv", calls, list(call("a", 0, 0)) + ["run_id"])
        _csv(folder / "servers.csv", rows)
    # The harness's result row. Its two clock stamps in ms: the run's start, and the fleet's start 2.5 s after it.
    # Its horizon in ms is the fleet file's.
    _csv(folder / "messy_real_world_stress.csv", [{"run_id": run_id, "end_cause": end_cause, "lost_sessions": 0,
                                                   "run_start_mono_ms": 50000.0, "t0_mono_ms": 52500.0,
                                                   "horizon_ms": 1200000.0, **(row or {})}])
    if metrics is not None:
        _csv(folder / "metrics.csv", [dict(m, run_id=run_id) for m in metrics],
             ["schema", "run_id", "server", "sample_s", "requests_waiting", "requests_running", "kv_usage"])
    if host is not None:
        _csv(folder / "host.csv", host)
    if commands is not None:
        _csv(folder / "commands.csv", commands)
    if probe is not None:
        _csv(folder / "probe.csv", probe)
    (folder / "fleet.json").write_text(json.dumps(fleet or {"agents": []}), encoding="utf-8")
    for s in servers:
        more = (stats or {}).get(s["server"], {})
        if more is not None:
            (folder / co.STATS_FILE.format(s["server"])).write_text(json.dumps({**ran(s), **more}), encoding="utf-8")
    m = {"schema": co.CELL_SCHEMA, "plan": plan, "kind": kind, "experiment_id": "E64" if plan == "c8" else "E64s",
         "seed": seed, "cell": c, "order": 0 if c is None else (c * 3) % 8, "corrected_order": corrected,
         "sessions": sum(s["sessions"] for s in servers), "horizon_s": 1200, "fleet_file": "fleet.json", "workload_id": "w", "workload_sha256": "ab",
         "run_id": run_id, "run_tag": folder.name, "void": 0, "void_because": "",
         "servers": servers, "start_s": 150.0, "ready_s": [150.0] * len(servers), "stop_s": 20.0, "empty_s": 30.0,
         "pswpout_delta": 0, "oom_kill_delta": 0, "hold_reload_s_per_block": 0.0225, "kv_gc_asked": 0, "kv_gc_on": 0,
         "kv_gc_files_deleted": 0, "disk_free_low_pct": 60.0, "swap_total_mb": 0, "cut_24": None,
         "smoke_calls": list(SMOKE_CALLS), "files": files}
    m.update(meta or {})
    for key in [k for k, v in m.items() if v is ABSENT]:
        del m[key]
    (folder / co.CELL_FILE).write_text(json.dumps(m), encoding="utf-8")
    return folder


ABSENT = object()  # in ``meta``: the cell file is written without this key
SMOKE_CALLS = ("full", "restart", "probe_alonea", "probe_aloneb", "probe_busy")  # a whole run of the smoke


def write_void(root: Path, seed: int, c: int | None, *, plan: str = "c8", kind: str = "cell",
               name: str | None = None, **more) -> Path:
    """A void call's folder, with the void file's keys that say which call it is. ``more``: other keys of the file."""
    folder = root / "E64" / "cells" / (name or f"oh_x_s{seed}_c8_{0 if c is None else c:02d}_void")
    folder.mkdir(parents=True)
    meta = {"schema": co.CELL_SCHEMA, "plan": plan, "kind": kind, "seed": seed, "cell": c, "void": 1,
            "void_because": "made up", "smoke_calls": list(SMOKE_CALLS), **more}
    (folder / co.VOID_FILE).write_text(json.dumps({k: v for k, v in meta.items() if v is not ABSENT}), encoding="utf-8")
    return folder


def square(g: int, c: int) -> int:
    """The made-up square: in cell c, server g runs condition (g + c) mod 8."""
    return (g + c) % 8


def cell_of(g: int, cond: int) -> int:
    return (cond - g) % 8


def answered(agent: str, server: int, got: list[int], prefix: int = 2000) -> list[dict]:
    """One session's answered calls, the k-th with cached tokens got[k]. Could of each is 496 (2000 x 0.25, cut)."""
    return [call(agent, k, server, prefix=prefix, cached=x) for k, x in enumerate(got)]


def write_launch(root: Path, seed: int, got_of, corrected: str = "think_as_acting", skip: tuple[int, ...] = (),
                 large: int = 16 * GIB, sessions: int = 48, **kw) -> None:
    """Eight cells. got_of(g, cond) gives the cached tokens of the 10 calls of group g's one session."""
    for c in range(SQUARE_CELLS):
        if c in skip:
            continue
        servers = [spec(g, square(g, c), corrected, large=large, sessions=sessions) for g in range(8)]
        calls = [x for g in range(8) for x in answered(f"g{g}", g, got_of(g, square(g, c)))]
        write_cell(root, seed, c, servers, calls, corrected=corrected, **kw)


def share(could: int, got: int, pad: int = 256) -> float:
    return (could - got + pad) / (could + pad)


def hand_p(diffs: list[float]) -> Fraction:
    """The exact p by brute force over every sign vector, with mid-ranks: the hand count of the tests."""
    d = [x for x in diffs if x != 0]
    a = sorted(abs(x) for x in d)
    rank = {v: Fraction(sum(i + 1 for i, w in enumerate(a) if w == v), a.count(v)) for v in set(a)}
    ranks = [rank[abs(x)] for x in d]
    total = sum(ranks)
    seen = sum(r for r, x in zip(ranks, d) if x > 0)
    hits = sum(1 for signs in itertools.product((0, 1), repeat=len(d))
               if abs(2 * sum(r for r, s in zip(ranks, signs) if s) - total) >= abs(2 * seen - total))
    return Fraction(hits, 2 ** len(d))


class TestCommonCallsAndReadings(unittest.TestCase):
    """One pair of C-1 (condition 2 against 3) for group 0, by hand."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def pair(self, calls_a: list[dict], calls_b: list[dict], first: dict | None = None,
             second: dict | None = None) -> co.Pair:
        # group 0 runs condition 2 in cell 2 and condition 3 in cell 3; the other servers have no calls.
        for c, calls, kw in ((2, calls_a, first), (3, calls_b, second)):
            write_cell(self.root, 2001, c, [spec(g, square(g, c)) for g in range(8)], calls, **(kw or {}))
        cells, _ = co.read_runs(self.root, CFG, "c8")
        return next(p for p in co.all_pairs(cells, CFG, "think_as_acting")["C-1"] if p.group == 0 and p.seed == 2001)

    def test_common_calls_one_could_for_both_sides(self) -> None:
        a = [call("s", 0, 0, prefix=0, cached=0), call("s", 1, 0, prefix=1000, usage=500, prompt=2000, cached=240),
             call("s", 2, 0, prefix=1000, usage=500, prompt=2000, cached=100),
             call("s", 3, 0, prefix=4000, usage=1000, prompt=4000, cached=992)]
        b = [call("s", 0, 0, prefix=0, cached=0), call("s", 1, 0, prefix=1000, usage=520, prompt=2000, cached=0),
             call("s", 2, 0, prefix=1000, usage=500, prompt=2000, cached=200),
             call("s", 3, 0, state="open_token", prefix=4000, prompt=4000)]
        p = self.pair(a, b)
        # Calls 0 to 2 are common. Call 1: the mean of 500 and 520 tokens, 1000 x 510 / 2000 = 255, cut to 240.
        # Call 2: 250, cut to 240. Call 0: 0. Could 480 on both sides.
        self.assertEqual((p.common.could_a, p.common.could_b), (480, 480))
        self.assertEqual((p.common.got_a, p.common.got_b), (340, 200))
        self.assertEqual(p.differ, [("s", 1)])
        self.assertAlmostEqual(p.ratio, share(480, 340) / share(480, 200))
        # The second reading: the pair's r is (2000 + 1020 + 0) tokens over (8000 + 8000 + 4000 ... ) characters:
        r = Fraction(1000 + 500 + 500 + 1000 + 1000 + 520 + 500, 4000 + 2000 + 2000 + 4000 + 4000 + 2000 + 2000)
        could = [sum(int(x * r) // 16 * 16 for x in prefixes) for prefixes in ([0, 1000, 1000, 4000], [0, 1000, 1000, 4000])]
        self.assertEqual((p.every.could_a, p.every.could_b), tuple(could))
        self.assertEqual((p.every.got_a, p.every.got_b), (1332, 200))  # the counters: hits = cached tokens
        self.assertAlmostEqual(p.second_ratio, share(could[0], 1332) / share(could[1], 200))
        self.assertTrue(p.flag)  # 4 against 3 answered calls: 25% apart

    def test_could_of_a_common_call_reads_the_mean_of_the_two_usages(self) -> None:
        # One common call with a prefix of 3,000 of 5,000 characters, and usages of 3,300 and 3,340 tokens. The first
        # side's usage alone gives 1,980 tokens, cut to 1,968. The second's alone gives 2,004, cut to 2,000. The mean,
        # 3,320, gives 1,992, cut to 1,984. The three fall into three blocks, so could tells which usage was read.
        p = self.pair([call("s", 0, 0, prefix=3000, prompt=5000, usage=3300, cached=1600)],
                      [call("s", 0, 0, prefix=3000, prompt=5000, usage=3340, cached=800)])
        self.assertEqual((p.common.could_a, p.common.could_b), (1984, 1984))
        self.assertEqual(p.differ, [("s", 0)])
        self.assertAlmostEqual(p.ratio, share(1984, 1600) / share(1984, 800))

    def test_an_answered_call_with_no_usage_stops_the_build(self) -> None:
        a = [call("s", 0, 0, prefix=1000, usage=500, prompt=2000, cached=0),
             call("s", 1, 0, prefix=3000, usage="", prompt=4000, cached=0)]
        b = [call("s", 0, 0, prefix=1000, usage=700, prompt=2000, cached=0),
             call("s", 1, 0, prefix=3000, usage=900, prompt=4000, cached=0)]
        with self.assertRaisesRegex(co.C8Error, "s0: the answered call 1 of session s has no usage_prompt_tokens$"):
            self.pair(a, b)
        # The smoke's read of the same folder names the server and the column, and no call.
        with self.assertRaisesRegex(co.C8Error, "s0: usage_prompt_tokens of calls.csv is empty in an answered call$"):
            co.read_runs(self.root, CFG, "c8", extra=True)
        o, e = io.StringIO(), io.StringIO()
        with redirect_stdout(o), redirect_stderr(e):
            code = co.main(["--runs", str(self.root), "--out", str(self.root / "out")])
        self.assertEqual((code, o.getvalue()), (2, ""))
        self.assertRegex(e.getvalue(), r"^STOPPED: cell \S+ s0: the answered call 1 of session s has no usage_prompt_tokens\n$")
        self.assertFalse((self.root / "out").exists())

    def test_an_open_call_needs_no_usage(self) -> None:
        a = [call("s", 0, 0, cached=160), call("s", 1, 0, state="open_token"), call("s", 2, 0, state="failed")]
        p = self.pair(a, [call("s", 0, 0, cached=320)])
        self.assertEqual((p.void, p.common.could_a), ("", 496))

    def test_got_equal_to_could_does_not_void_the_pair(self) -> None:
        p = self.pair([call("s", 0, 0, cached=496)], [call("s", 0, 0, cached=0)])  # could is 496 on both sides
        self.assertEqual((p.void, p.got_above), ("", 0))
        self.assertEqual(p.exact, Fraction(256, 752))
        self.assertIsInstance(p.exact, Fraction)
        self.assertEqual(p.ratio, 256 / 752)

    def test_the_cut_to_blocks_is_made_for_each_call_before_the_sum(self) -> None:
        a = [call("s", k, 0, prefix=30, usage=1, prompt=1, cached=0) for k in range(4)]  # 30 tokens each, cut to 16
        p = self.pair(a, [dict(x) for x in a])
        self.assertEqual(p.common.could_a, 64)  # not (120 cut to 112)
        self.assertEqual(p.every.could_a, 64)

    def test_got_above_could_voids_the_pair(self) -> None:
        p = self.pair([call("s", 0, 0, cached=500)], [call("s", 0, 0, cached=0)])
        self.assertIn("got is above its could", p.void)

    def test_a_could_of_zero_voids_the_pair(self) -> None:
        p = self.pair([call("s", 0, 0, prefix=0)], [call("s", 0, 0, prefix=0)])
        self.assertIn("could is 0", p.void)

    def test_a_lost_session_voids_the_pair(self) -> None:
        p = self.pair([call("s", 0, 0)], [call("s", 0, 0)], second={"lost": {0: 1}})
        self.assertEqual(p.void, "the second side lost a session")

    def test_a_cell_void_by_the_disk_rule_voids_the_pair(self) -> None:
        for kw, why in (({"meta": {"kv_gc_on": 1}}, "collector"), ({"meta": {"kv_gc_files_deleted": 3}}, "deleted"),
                        ({"end_cause": "disk_full"}, "full drive"), ({"meta": {"void": 1, "void_because": "cut"}}, "cut")):
            with self.subTest(why=why):
                self.tearDown()
                self.setUp()
                p = self.pair([call("s", 0, 0)], [call("s", 0, 0)], first=kw)
                self.assertIn("first side's cell is void", p.void)
                self.assertIn(why, p.void)

    def test_a_void_cell_file_voids_every_pair_with_a_server_cell_in_it(self) -> None:
        write_launch(self.root, 2001, lambda g, cond: [100] * 10, skip=(4,))
        write_void(self.root, 2001, 4)
        cells, voids = co.read_runs(self.root, CFG, "c8")
        self.assertEqual([(v.name, v.seed, v.cell) for v in voids], [("oh_x_s2001_c8_04_void", 2001, 4)])
        pairs = co.all_pairs(cells, CFG, "think_as_acting")
        for cid, ps in pairs.items():
            con = next(x for x in CFG["contrasts"] if x["id"] == cid)
            void = sorted(p.group for p in ps if p.void)
            # Cell 4 holds group g under condition (g + 4) mod 8: two pairs of each contrast, one on each side.
            want = sorted({g for g in range(8) if square(g, 4) in (con["first"], con["second"])})
            self.assertEqual(void, want, cid)
            self.assertEqual(len(want), 2)
            for p in ps:
                if p.void:
                    self.assertIn("missing", p.void)

    def test_an_answered_call_with_no_cached_tokens_is_not_a_common_call(self) -> None:
        # 200 answered calls a side; call 7 has no count on the first side: 0.5% of its answered calls.
        a = [call("s", k, 0, cached="" if k == 7 else 160) for k in range(200)]
        b = [call("s", k, 0, cached=320) for k in range(200)]
        p = self.pair(a, b)
        self.assertEqual(p.void, "")
        # 199 common calls of 496 tokens each; call 7 adds nothing to could or to either side's got.
        self.assertEqual((p.common.could_a, p.common.could_b), (199 * 496, 199 * 496))
        self.assertEqual((p.common.got_a, p.common.got_b), (199 * 160, 199 * 320))
        self.assertAlmostEqual(p.ratio, share(199 * 496, 199 * 160) / share(199 * 496, 199 * 320))
        first = p.sides[0][1]
        self.assertEqual((first.no_cached, first.lacks_cached(CFG)), (1, False))

    def test_the_absent_count_is_never_a_count_of_zero(self) -> None:
        a = [call("s", k, 0, cached="" if k == 0 else 160) for k in range(200)]
        zero = [call("s", k, 0, cached=0 if k == 0 else 160) for k in range(200)]
        b = [call("s", k, 0, cached=320) for k in range(200)]
        absent = self.pair(a, b)
        self.tearDown()
        self.setUp()
        counted = self.pair(zero, b)
        self.assertEqual(counted.common.could_a, 200 * 496)  # a count of 0 is a count: the call is a common call
        self.assertEqual(absent.common.could_a, 199 * 496)
        self.assertNotEqual(absent.ratio, counted.ratio)

    def test_more_than_one_percent_with_no_cached_tokens_voids_the_pair(self) -> None:
        for missing, void in ((2, False), (3, True)):  # of 200 answered calls: 1% is not more than 1%, 1.5% is
            with self.subTest(missing=missing):
                self.tearDown()
                self.setUp()
                b = [call("s", k, 0, cached="" if k < missing else 320) for k in range(200)]
                p = self.pair([call("s", k, 0, cached=160) for k in range(200)], b)
                self.assertEqual(p.void, "the second side has no count of cached tokens in more than 1% of its "
                                         "answered calls" if void else "")
                self.assertEqual(p.sides[1][1].no_cached, missing)

    def test_the_build_goes_on_and_the_report_counts_the_calls_with_no_cached_tokens(self) -> None:
        a = [call("s", k, 0, cached="" if k < 5 else 160) for k in range(200)]
        for c, calls in ((2, a), (3, [call("s", k, 0, cached=320) for k in range(200)])):
            write_cell(self.root, 2001, c, [spec(g, square(g, c)) for g in range(8)], calls)
        cells, voids = co.read_runs(self.root, CFG, "c8")
        text = co.report(co.analyse(cells, voids, CFG), CFG)
        self.assertIn("answered calls with no count of cached tokens: 5 (more than 1% of its answered calls)", text)
        self.assertIn("answered calls with no count of cached tokens: 0;", text)
        self.assertIn("launch 2001, group 0: void: the first side has no count of cached tokens in more than 1% of "
                      "its answered calls", text)

    def test_with_all_calls_as_the_tested_reading_an_absent_count_voids_no_pair(self) -> None:
        cfg = dict(CFG, tested_reading="all_calls")
        a = [call("s", k, 0, cached="") for k in range(20)]
        for c in (2, 3):
            write_cell(self.root, 2001, c, [spec(g, square(g, c)) for g in range(8)], [dict(x) for x in a],
                       counters={0: {"prefix_hits": 1000 * c}})
        cells, _ = co.read_runs(self.root, cfg, "c8")
        p = next(p for p in co.all_pairs(cells, cfg, "think_as_acting")["C-1"] if p.group == 0)
        self.assertEqual(p.void, "")  # this reading takes its hits from the counters
        self.assertIsNone(p.common)
        self.assertAlmostEqual(p.ratio, share(20 * 496, 2000) / share(20 * 496, 3000))


def made_verdicts(ratios: list[Fraction], cid: str = "C-1") -> dict[str, co.Verdict]:
    """The verdicts when one contrast has valid pairs with these exact ratios, eight to a launch, and the others none."""
    pairs = {c["id"]: [] for c in co.contrasts_for(CFG, "think_as_acting")}
    pairs[cid] = [co.Pair(cid, 2001 + i // 8, i % 8, exact=r, ratio=float(r)) for i, r in enumerate(ratios)]
    return {v.contrast["id"]: v for v in co.verdicts(pairs, CFG, "think_as_acting", 48, 16 * GIB)}


class TestVerdictsOnExactRatios(unittest.TestCase):
    def test_a_ratio_and_its_inverse_are_equal_sizes(self) -> None:
        # Sizes 1.1, 1.2, 1.3, then 3/4 below 1 and 4/3 above 1, then 1.5 to 1.9: the two of size 4/3 tie, so both get
        # the rank 4.5 and the sum of positive ranks is 4.5.
        ratios = [Fraction(10, 11), Fraction(10, 12), Fraction(10, 13), Fraction(3, 4), Fraction(4, 3)] + \
            [Fraction(10, 15 + i) for i in range(5)]
        got = co.signed_rank_ratios(ratios)
        self.assertEqual((got.n, got.w_plus), (10, Fraction(9, 2)))
        self.assertEqual(got.p, hand_p([-1, -2, -3, -4, 4, -5, -6, -7, -8, -9]))
        # The log of a float splits this tie: log(4/3) and -log(3/4) differ in their last bit. The ranks would then
        # be 4 and 5, and the sum of positive ranks 4 or 5.
        self.assertNotEqual(math.log(4 / 3), -math.log(3 / 4))
        # Two equal ratios from other counts: 3/6 and 5/10.
        self.assertEqual(co.mid_ranks([Fraction(6, 3), Fraction(10, 5), Fraction(3, 1)]), [Fraction(3, 2), Fraction(3, 2), 3])
        self.assertEqual(co.signed_rank_ratios([Fraction(1), Fraction(1)]).n, 0)  # a ratio of 1 is dropped

    def test_ten_valid_pairs_with_one_ratio_of_1_are_nine_in_the_test_and_not_tested(self) -> None:
        nine = [Fraction(10, 11 + i) for i in range(9)]
        v = made_verdicts(nine + [Fraction(1)])["C-1"]
        self.assertEqual((len(v.valid), v.test.n, v.verdict), (10, 9, "not tested"))
        self.assertEqual(v.prediction, "not scored: the contrast is not tested")
        # It prints no p: with too few pairs a p would read as a result. Its exact p is still 2 / 2^9.
        self.assertEqual(v.test.p, Fraction(2, 512))
        self.assertIn("exact two-sided p none; Holm step 0.002333; verdict: not tested", "\n".join(co.verdict_lines(v, CFG)))
        res = co.Result([], [], "think_as_acting", {}, [v], 48, 16 * GIB)
        self.assertEqual({n["macro"]: n["printed"] for n in co.numbers(res)}["NumOrdCOneP"], "none")
        ten = made_verdicts(nine + [Fraction(10, 21)])["C-1"]
        self.assertEqual((ten.test.n, ten.verdict), (10, "Effect"))
        self.assertIn("exact two-sided p 0.001953; Holm step 0.002333; verdict: Effect", "\n".join(co.verdict_lines(ten, CFG)))

    def test_the_edges_of_the_band_are_inside_it(self) -> None:
        for ratio, verdict, prediction in (
                (Fraction(9, 10), "Effect, too small to matter", "fails: Effect, too small to matter"),
                (Fraction(11, 10), "Effect, too small to matter", "fails: Effect, too small to matter"),
                (Fraction(899, 1000), "Effect", "holds"),
                (Fraction(1101, 1000), "Effect", "fails: Effect with a median above 1.1")):
            with self.subTest(ratio=ratio):
                v = made_verdicts([ratio] * 16)["C-1"]
                self.assertEqual(v.test.p, Fraction(2, 2 ** 16))
                self.assertEqual((v.verdict, v.prediction), (verdict, prediction))

    def test_the_median_of_an_even_count_is_the_geometric_mean_of_the_two_middle_ratios(self) -> None:
        v = made_verdicts([Fraction(1, 2)] * 8 + [Fraction(2)] * 8)["C-1"]
        self.assertEqual((v.median2, v.median), (1, 1.0))  # the mean of 0.5 and 2 would be 1.25
        self.assertIn("median ratio 1.000 (the middle on the log scale: of an even count, the geometric mean of the "
                      "two middle ratios)", "\n".join(co.verdict_lines(v, CFG)))
        # The band's test reads the exact square: 4/5 times 81/80 is 81/100, a median of exactly 0.9, inside the band.
        v = made_verdicts([Fraction(4, 5)] * 8 + [Fraction(81, 80)] * 8)["C-1"]
        self.assertEqual(v.median2, Fraction(81, 100))
        self.assertEqual(co.median_square([Fraction(3), Fraction(1, 2), Fraction(2)]), 4)  # an odd count: the middle
        self.assertIsNone(co.median_square([]))


class TestFoldersAndLaunches(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "runs"
        self.out = Path(self.tmp.name) / "out"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_main(self, *extra: str) -> tuple[int, str, str]:
        o, e = io.StringIO(), io.StringIO()
        with redirect_stdout(o), redirect_stderr(e):
            code = co.main(["--runs", str(self.root), "--out", str(self.out), *extra])
        return code, o.getvalue(), e.getvalue()

    def cell(self, seed: int, c: int, **kw) -> Path:
        calls = [x for g in range(8) for x in answered(f"g{g}", g, [100 + g] * 10)]
        return write_cell(self.root, seed, c, [spec(g, square(g, c)) for g in range(8)], calls, **kw)

    def test_a_folder_with_a_void_file_and_a_cell_file_is_void(self) -> None:
        folder = self.cell(2001, 0)
        (folder / co.VOID_FILE).write_text(json.dumps({"plan": "c8", "kind": "cell", "seed": 2001, "cell": 0}),
                                           encoding="utf-8")
        self.cell(2001, 1)
        cells, voids = co.read_runs(self.root, CFG, "c8")
        self.assertEqual([c.meta["cell"] for c in cells], [1])
        self.assertEqual([(v.name, v.cell) for v in voids], [(folder.name, 0)])

    def test_a_void_file_that_does_not_say_its_call_stops_the_build(self) -> None:
        folder = self.root / "E64" / "cells" / "oh_void"
        folder.mkdir(parents=True)
        (folder / co.VOID_FILE).write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(co.C8Error, "the void file has no key plan or no key seed"):
            co.read_runs(self.root, CFG, "c8")

    def test_a_cell_that_is_in_the_folder_twice_stops_the_build(self) -> None:
        self.cell(2001, 0)
        self.cell(2001, 0, name="oh_again", meta={"order": 5})
        with self.assertRaisesRegex(co.C8Error, "launch 2001, cell 0 is in the folder twice: oh_again and oh_x_s2001"):
            co.read_runs(self.root, CFG, "c8")
        code, out, err = self.run_main()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("STOPPED: launch 2001, cell 0 is in the folder twice", err)

    def test_a_void_file_and_a_cell_file_of_one_cell_in_two_folders_stop_the_build(self) -> None:
        self.cell(2001, 3)
        write_void(self.root, 2001, 3)
        with self.assertRaisesRegex(co.C8Error, "launch 2001, cell 3 is in the folder twice"):
            co.read_runs(self.root, CFG, "c8")

    def test_calls_csv_with_no_cached_tokens_column_stops_with_exit_2(self) -> None:
        folder = self.cell(2001, 0)
        with (folder / "calls.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        _csv(folder / "calls.csv", [{k: v for k, v in r.items() if k != "cached_tokens"} for r in rows])
        code, out, err = self.run_main()
        self.assertEqual((code, out), (2, ""))
        self.assertRegex(err, r"^STOPPED: cell \S+ calls.csv has no column cached_tokens\n$")
        self.assertFalse(self.out.exists())

    def test_an_error_that_is_not_handled_ends_in_one_line_with_no_trace(self) -> None:
        self.cell(2001, 0)
        real = co.analyse
        co.analyse = lambda *a, **k: [][0]  # an IndexError inside the build
        try:
            code, out, err = self.run_main()
        finally:
            co.analyse = real
        self.assertEqual((code, out), (3, ""))
        self.assertEqual(err, "STOPPED: an error that the analysis does not handle (IndexError); nothing was written\n")

    def test_an_absent_key_of_the_cell_file_stops_the_build(self) -> None:
        for n, (key, value, why) in enumerate((
                ("kv_gc_on", ABSENT, "the cell file has no key kv_gc_on$"),
                ("pswpout_delta", ABSENT, "the cell file has no key pswpout_delta$"),
                ("kv_gc_on", None, "the cell file's kv_gc_on is not a whole number"),
                ("kv_gc_files_deleted", None, "the cell file's kv_gc_files_deleted is not a whole number"),
                ("void", None, "the cell file's void is not a whole number"))):
            self.root = Path(self.tmp.name) / f"runs{n}"
            self.cell(2001, 0, meta={key: value})
            with self.subTest(key=key, value=value is None), self.assertRaisesRegex(co.C8Error, why):
                co.read_runs(self.root, CFG, "c8")
        self.root = Path(self.tmp.name) / "server"
        folder = self.cell(2001, 0)
        meta = json.loads((folder / co.CELL_FILE).read_text(encoding="utf-8"))
        del meta["servers"][2]["sessions"]
        (folder / co.CELL_FILE).write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaisesRegex(co.C8Error, "each server of the cell file has the keys"):
            co.read_runs(self.root, CFG, "c8")

    def test_more_than_two_launches_stop_the_build_unless_the_replaced_one_is_named(self) -> None:
        for seed in (2001, 2002, 2003):
            for c in range(SQUARE_CELLS):
                self.cell(seed, c)
        code, out, err = self.run_main()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("STOPPED: the folder holds 3 launches (2001, 2002, 2003), and the test has two. A launch that was "
                      "replaced is named with --replaced-seed: its cells are then not read", err)
        self.assertFalse(self.out.exists())
        code, out, err = self.run_main("--replaced-seed", "2001")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Cells read: 16; void cell files: 0.\nLaunches:\n  launch 2002: 8 cells read, 0 void files\n"
                      "  launch 2003: 8 cells read, 0 void files\nLeft out: launch 2001, named as the replaced launch. Its "
                      "8 cell files and 0 void files are not read, and none of its cells is in any pair.\n", out)
        self.assertIn("valid pairs 16 of 16", out)
        self.assertNotIn("launch 2001, group", out)
        # The named launch is not read at all: a cell file of it that cannot be read stops nothing.
        (self.root / "E64" / "cells" / "oh_x_s2001_c8_00_cell" / "calls.csv").write_text("x", encoding="utf-8")
        cells, _ = co.read_runs(self.root, CFG, "c8", replaced=2001)
        self.assertEqual(sorted({c.meta["seed"] for c in cells}), [2002, 2003])
        with self.assertRaisesRegex(co.C8Error, "the folder holds no cell of launch 2004, which was named"):
            co.read_runs(self.root, CFG, "c8", replaced=2004)

    def test_a_third_launch_of_void_files_alone_counts_as_a_launch(self) -> None:
        self.cell(2001, 0)
        self.cell(2002, 0)
        write_void(self.root, 2003, 0)
        with self.assertRaisesRegex(co.C8Error, r"the folder holds 3 launches \(2001, 2002, 2003\)"):
            co.read_runs(self.root, CFG, "c8")

    def test_a_launch_whose_cells_are_all_void_files_has_its_line_and_its_void_pairs(self) -> None:
        for c in range(SQUARE_CELLS):
            self.cell(2001, c)
            write_void(self.root, 2002, c)
        code, out, err = self.run_main()
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Launches:\n  launch 2001: 8 cells read, 0 void files\n  launch 2002: 0 cells read, 8 void files: "
                      "every cell of this launch is void, so each of its pairs is void\n", out)
        self.assertIn("valid pairs 8 of 16", out)
        self.assertIn("  launch 2002, the eight ratios: void, void, void, void, void, void, void, void", out)
        self.assertIn("  launch 2002: not read", out)  # its token unit

    def test_got_above_could_voids_no_pair_of_the_file_tier_reading(self) -> None:
        # Group 0 runs condition 6 in cell 6 and condition 7 in cell 7, and condition 2 in cell 2 and 3 in cell 3.
        for c in (2, 3, 6, 7):
            calls = [call("s", 0, 0, cached=512 if c in (2, 6) else 0)]  # could is 496: one block above it
            write_cell(self.root, 2001, c, [spec(g, square(g, c)) for g in range(8)], calls)
        cells, voids = co.read_runs(self.root, CFG, "c8")
        res = co.analyse(cells, voids, CFG)
        d2 = next(p for p in res.pairs["D-2"] if p.group == 0)
        c1 = next(p for p in res.pairs["C-1"] if p.group == 0)
        self.assertEqual((d2.void, d2.got_above, d2.exact), ("", 1, 1))  # both sides read 2.5 MiB
        self.assertEqual(c1.void, "the first side's got is above its could")
        text = co.report(res, CFG)
        self.assertIn("  server-cells with got above could: 1. That is no void rule here: this reading does not use got", text)
        self.assertEqual(text.count("server-cells with got above could"), 1)  # the one contrast of that reading

    def test_with_no_corrected_order_the_fifth_description_reads_the_file_tier_too(self) -> None:
        # With no corrected order, condition 5 is ttl_hold with a file tier. Group 0 runs condition 6 in cell 6 and
        # condition 5 in cell 5. Its got is one block above could in cell 6, and it read 5 MiB there against 2.5 MiB.
        for c in (5, 6):
            write_cell(self.root, 2001, c, [spec(g, square(g, c), "none") for g in range(8)],
                       [call("s", 0, 0, cached=512 if c == 6 else 0)], corrected="none",
                       counters={0: {"tier_read_mb": 5.0}} if c == 6 else None)
        cells, voids = co.read_runs(self.root, CFG, "c8")
        res = co.analyse(cells, voids, CFG)
        d5 = next(p for p in res.pairs["D-5"] if p.group == 0)
        self.assertEqual((d5.void, d5.got_above, d5.exact), ("", 1, 2))  # the reads' ratio, 5 over 2.5
        self.assertAlmostEqual(d5.reads[0], 5.0 * 1000 / 496)
        # The miss share of the same pair would be (496 - 512 + 256) over (496 + 256), a ratio of 240 over 752.
        self.assertNotEqual(d5.exact, Fraction(240, 752))
        text = co.report(res, CFG)
        self.assertIn("D-5, committed order against ttl_hold, the large tier, with a file tier (when the corrected order "
                      "does not join): the file tier's reads for each token of could: a description, no p-value", text)
        self.assertIn("  launch 2001, group 0: ratio 2.000 (read MiB for each 1,000 tokens of could 10.0806 and 5.0403; "
                      "chunk hits 7 and 7)", text)
        self.assertEqual(text.count("server-cells with got above could"), 2)  # D-2 and D-5
        con = {c["id"]: c for c in CFG["contrasts"]}
        self.assertEqual((con["D-5"].get("reading"), con["D-2"].get("reading")), ("file_tier_reads", "file_tier_reads"))

    def test_the_file_tiers_reads_of_each_side_are_divided_by_that_sides_own_could(self) -> None:
        # Group 0 runs condition 6 in cell 6 and condition 7 in cell 7. Its session has one call in cell 6 and two in
        # cell 7, each with a prefix of 2,000 of 4,000 characters and a usage of 1,000 tokens. Cell 6 read 5 MiB and
        # cell 7 read 2.5 MiB.
        for c, n in ((6, 1), (7, 2)):
            write_cell(self.root, 2001, c, [spec(g, square(g, c)) for g in range(8)],
                       [call("s", k, 0) for k in range(n)], counters={0: {"tier_read_mb": 5.0}} if c == 6 else None)
        cells, voids = co.read_runs(self.root, CFG, "c8")
        # The common calls: one call, so one could of 496 tokens for both sides. The ratio is that of the counters.
        d2 = next(p for p in co.analyse(cells, voids, CFG).pairs["D-2"] if p.group == 0)
        self.assertEqual((d2.common.could_a, d2.common.could_b, d2.exact), (496, 496, 2))
        self.assertEqual(d2.reads, (5.0 * 1000 / 496, 2.5 * 1000 / 496))
        # The second reading: r is 3,000 tokens for 12,000 characters, so could is 496 tokens for the first side and
        # 992 for the second. The first side read 5 MiB for 496 tokens and the second 2.5 MiB for 992: a ratio of 4.
        cfg = json.loads(json.dumps(CFG))
        cfg["tested_reading"] = "all_calls"
        res = co.analyse(cells, voids, cfg)
        d2 = next(p for p in res.pairs["D-2"] if p.group == 0)
        self.assertEqual((d2.void, d2.every.could_a, d2.every.could_b), ("", 496, 992))
        self.assertEqual(d2.reads, (5.0 * 1000 / 496, 2.5 * 1000 / 992))
        self.assertEqual(d2.exact, Fraction(4))  # exact, and the quotient of the two values that print
        self.assertEqual(d2.exact, Fraction(5 * 992, 496) / Fraction(5, 2))
        self.assertIn("  launch 2001, group 0: ratio 4.000 (read MiB for each 1,000 tokens of could 10.0806 and 2.5202; "
                      "chunk hits 7 and 7)", co.report(res, cfg))


class TestReadingStops(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_servers_csv_that_differs_from_the_calls_stops_with_server_and_column(self) -> None:
        f = write_cell(self.root, 2001, 0, [spec(g, square(g, 0)) for g in range(8)], [call("s", 0, 3)])
        text = (f / "servers.csv").read_text(encoding="utf-8").splitlines()
        rows = list(csv.DictReader(io.StringIO("\n".join(text))))
        rows[3]["answered_prefix_chars"] = "7"
        _csv(f / "servers.csv", rows)
        with self.assertRaisesRegex(co.C8Error, "s3: answered_prefix_chars of servers.csv is 7"):
            co.read_runs(self.root, CFG, "c8")

    def test_a_cell_file_whose_condition_differs_from_the_config_stops(self) -> None:
        for n, (key, value) in enumerate((("rule", "lru_logged"), ("file_tier", 1))):  # server 2 runs condition 2
            servers = [spec(g, square(g, 0)) for g in range(8)]
            servers[2][key] = value
            write_cell(self.root / str(n), 2001, 0, servers, [])
            with self.subTest(key=key), self.assertRaisesRegex(co.C8Error, "s2: condition 2 .* differs from the config"):
                co.read_runs(self.root / str(n), CFG, "c8")
        servers = [spec(g, square(g, 0)) for g in range(8)]
        servers[0]["tier_bytes"] = 4 * GIB  # condition 0 runs the small tier, whose size the config holds
        write_cell(self.root / "small", 2001, 0, servers, [])
        with self.assertRaisesRegex(co.C8Error, "s0: condition 0 .* differs from the config"):
            co.read_runs(self.root / "small", CFG, "c8")

    def test_the_large_tier_has_one_size_in_a_cell_above_the_small_tier(self) -> None:
        for n, (sizes, ok) in enumerate((({}, True), ({2: 8 * GIB}, False), ({g: 3 * GIB for g in range(8)}, False),
                                         ({g: 24 * GIB for g in range(8)}, True))):
            servers = [spec(g, square(g, 0)) for g in range(8)]
            for g, size in sizes.items():
                if servers[g]["tier_bytes"] != 3 * GIB:  # the two servers of the small tier keep its size
                    servers[g]["tier_bytes"] = size
            write_cell(self.root / str(n), 2001, 0, servers, [])
            with self.subTest(sizes=sizes):
                if ok:
                    cells, _ = co.read_runs(self.root / str(n), CFG, "c8")
                    self.assertEqual(cells[0].large_bytes, sizes.get(2, 16 * GIB))
                else:
                    with self.assertRaisesRegex(co.C8Error, "the servers of the large tier have one size, above the small"):
                        co.read_runs(self.root / str(n), CFG, "c8")

    def test_a_cell_of_the_test_has_one_count_of_sessions(self) -> None:
        servers = [spec(g, square(g, 0), sessions=24 if g == 3 else 48) for g in range(8)]
        write_cell(self.root, 2001, 0, servers, [])
        with self.assertRaisesRegex(co.C8Error, r"same count of sessions, 1 or more; the cell file names \[24, 48\]"):
            co.read_runs(self.root, CFG, "c8")

    def test_a_tested_contrast_needs_predictions_and_a_description_has_none(self) -> None:
        for change in ({"tested": True}, {"predictions": {}}, {"predictions": {"48": {"verdict": "more"}}},
                       {"predictions": {"many": {"verdict": None}}}):
            cfg = json.loads(json.dumps(CFG))
            target = next(c for c in cfg["contrasts"] if c["id"] == ("D-1" if "tested" in change else "C-1"))
            target.update(change)
            with self.subTest(change=change), self.assertRaises(co.C8Error):
                co.check_config(cfg)
        cfg = json.loads(json.dumps(CFG))
        cfg["contrasts"][0]["predictions"]["24"] = {"verdict": None, "large_tier_bytes": 8 * GIB}
        co.check_config(cfg)  # a second prediction, for 24 sessions, is taken

    def test_a_prediction_names_its_large_tier_in_bytes(self) -> None:
        for c in CFG["contrasts"]:
            if c["tested"]:
                self.assertEqual({n: p["large_tier_bytes"] for n, p in c["predictions"].items()}, {"48": 16 * GIB})
        # No tier, a tier in another unit, a tier at the small tier's size, and one that is no whole number.
        for tier in (ABSENT, "16 GiB", 3 * GIB, 16.5 * GIB, True):
            cfg = json.loads(json.dumps(CFG))
            pred = cfg["contrasts"][0]["predictions"]["48"]
            if tier is ABSENT:
                del pred["large_tier_bytes"]
            else:
                pred["large_tier_bytes"] = tier
            with self.subTest(tier=str(tier)), self.assertRaisesRegex(
                    co.C8Error, "contrast C-1, the prediction for 48 sessions: large_tier_bytes is the large tier"):
                co.check_config(cfg)

    def test_condition_5_follows_the_corrected_order(self) -> None:
        write_cell(self.root, 2001, 0, [spec(g, square(g, 0), "none") for g in range(8)], [], corrected="none")
        cells, _ = co.read_runs(self.root, CFG, "c8")
        five = next(s for s in cells[0].servers if s.condition == 5)
        self.assertEqual((five.rule, five.file_tier), ("ttl_hold", 1))
        self.assertEqual([c["id"] for c in co.contrasts_for(CFG, "none")], ["C-1", "C-2", "D-1", "D-2", "D-4", "D-5"])

    def test_cells_of_other_plans_and_schemas_are_not_read(self) -> None:
        write_cell(self.root, 2000, None, [spec(g, g) for g in range(8)], [], plan="c8-smoke", kind="smoke_full")
        e1 = self.root / "E61" / "cells" / "oh_e1"
        e1.mkdir(parents=True)
        (e1 / "cell.json").write_text(json.dumps({"schema": "another/1"}), encoding="utf-8")
        (e1 / co.CELL_FILE).write_text(json.dumps({"schema": "another/1", "plan": "c8"}), encoding="utf-8")
        self.assertEqual(co.read_runs(self.root, CFG, "c8")[0], [])


class TestAServerThatRanAnotherRule(unittest.TestCase):
    """In a cell of the test each server's stats file must show the rule of the cell file, else the cell is void."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def launch(self, stats: dict) -> co.Result:
        """One launch whose cell 4 gets ``stats``; every other server of the launch ran its rule."""
        for c in range(SQUARE_CELLS):
            servers = [spec(g, square(g, c)) for g in range(8)]
            calls = [x for g in range(8) for x in answered(f"g{g}", g, [100] * 10)]
            write_cell(self.root, 2001, c, servers, calls, stats=stats if c == 4 else None)
        cells, voids = co.read_runs(self.root, CFG, "c8")
        return co.analyse(cells, voids, CFG)

    def test_every_server_ran_its_rule(self) -> None:
        res = self.launch({})
        self.assertEqual([c.void for c in res.cells], [""] * 8)
        self.assertIn("Cells that are void: 0.", co.report(res, CFG))

    def test_another_rule_no_stats_file_and_another_constant_void_the_cell(self) -> None:
        # In cell 4, server 0 runs condition 4 (ttl_hold), server 6 condition 2 and server 7 condition 3.
        for n, (stats, why) in enumerate((
                ({7: {"mode": "lru"}}, "s7 ran lru, and the cell file names lru_logged"),
                ({6: None}, "s6 has no stats file, and the cell file names phase_eta_v1"),
                ({0: {"hold_reload_s_per_block": 1.44}}, "s0 ran ttl_hold with the constant 1.44, not 0.0225"),
                ({7: {"mode": "lru"}, 6: None}, "s6 has no stats file, and the cell file names phase_eta_v1; s7 ran lru, "
                                                "and the cell file names lru_logged"))):
            with self.subTest(stats=stats):
                self.tearDown()
                self.setUp()
                res = self.launch(stats)
                void = [c for c in res.cells if c.void]
                self.assertEqual([c.meta["cell"] for c in void], [4])
                self.assertEqual(void[0].void, "a server did not run its rule: " + why)
                text = co.report(res, CFG)
                self.assertIn("Cells that are void: 1:\n  launch 2001, cell 4: a server did not run its rule: " + why, text)
                # The whole cell is void: two pairs of each contrast, one on each side, whatever server failed.
                for cid, ps in res.pairs.items():
                    self.assertEqual(len([p for p in ps if p.void]), 2, cid)
                self.assertIn("void: the first side's cell is void: a server did not run its rule", text)

    def test_the_run_scripts_own_void_reason_is_kept(self) -> None:
        servers = [spec(g, square(g, 0)) for g in range(8)]
        write_cell(self.root, 2001, 0, servers, [], stats={1: {"mode": "lru"}}, meta={"void": 1, "void_because": "a cut"})
        cells, _ = co.read_runs(self.root, CFG, "c8")
        self.assertEqual(cells[0].void, "void by the run script: a cut")


class TestSessionsAndTheLargeTierComeFromTheCellFiles(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def cfg_with_24(self) -> dict:
        cfg = json.loads(json.dumps(CFG))
        for c in cfg["contrasts"]:
            if c["tested"]:
                c["predictions"]["24"] = {"verdict": None if c["id"] == "C-1" else "effect_below",
                                          "model_interval": [0.5, 0.7], "large_tier_bytes": 8 * GIB}
        co.check_config(cfg)
        return cfg

    def test_a_launch_of_24_sessions_and_an_8_gib_tier_is_read_and_scored_by_its_own_prediction(self) -> None:
        hits = {2: 400, 3: 100}
        for seed in (2001, 2002):
            write_launch(self.root, seed, lambda g, cond: [hits.get(cond, 200)] * 10, large=8 * GIB, sessions=24)
        cells, voids = co.read_runs(self.root, CFG, "c8")
        self.assertEqual({(c.sessions_each, c.large_bytes) for c in cells}, {(24, 8 * GIB)})
        # The entry holds a prediction for 48 sessions only: no verdict is made for a launch of 24.
        with self.assertRaisesRegex(co.C8Error, "contrast C-1: the launches ran 24 sessions for each server, and the entry "
                                                "order has a prediction only for 48"):
            co.analyse(cells, voids, CFG)
        cfg = self.cfg_with_24()
        res = co.analyse(cells, voids, cfg)
        self.assertEqual((res.sessions, res.large_bytes), (24, 8 * GIB))
        v = {x.contrast["id"]: x for x in res.verdicts}
        # C-1 is an Effect. For 24 sessions nothing is predicted for it, so nothing is scored; for 48 it would hold.
        self.assertEqual((v["C-1"].verdict, v["C-1"].prediction), ("Effect", ""))
        self.assertEqual(v["C-1"].pred, {"verdict": None, "model_interval": [0.5, 0.7], "large_tier_bytes": 8 * GIB})
        # C-3 (think_as_acting hits 200, LRU 100) is scored by the prediction for 24.
        self.assertEqual(v["C-3"].prediction, "holds")
        text = co.report(res, cfg)
        self.assertIn("Every launch: 24 sessions for each server; the large tier is 8 GiB and the small tier 3 GiB", text)
        self.assertIn("  the prediction for 48 sessions for each server is on record, not scored: Effect, median below "
                      "0.9; the simulator's interval 0.374 to 0.784", text)
        self.assertIn("the simulator's interval, 0.5 to 0.7. A description", text)  # the interval of the count that ran
        self.assertNotIn("the prediction for 24 sessions", text)

    def test_a_launch_whose_large_tier_is_not_its_predictions_stops_the_build(self) -> None:
        # 48 sessions for each server with a large tier of 8 GiB: the prediction for 48 sessions was made for 16 GiB.
        write_launch(self.root / "a", 2001, lambda g, cond: [200] * 10, large=8 * GIB)
        cells, voids = co.read_runs(self.root / "a", CFG, "c8")
        with self.assertRaisesRegex(co.C8Error, "contrast C-1: the launches ran a large tier of 8 GiB, and the prediction "
                                                "for 48 sessions was made for 16 GiB. No verdict is made against a "
                                                "prediction for another tier"):
            co.analyse(cells, voids, CFG)
        # 24 sessions with 16 GiB, against a prediction for 24 sessions that was made for 8 GiB.
        write_launch(self.root / "b", 2001, lambda g, cond: [200] * 10, sessions=24)
        cfg = self.cfg_with_24()
        cells, voids = co.read_runs(self.root / "b", cfg, "c8")
        with self.assertRaisesRegex(co.C8Error, "the launches ran a large tier of 16 GiB, and the prediction for 24 "
                                                "sessions was made for 8 GiB"):
            co.analyse(cells, voids, cfg)
        # The command stops too, and writes nothing.
        out = self.root / "out"
        e = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(e):
            code = co.main(["--runs", str(self.root / "a"), "--out", str(out)])
        self.assertEqual(code, 2)
        self.assertIn("No verdict is made against a prediction for another tier", e.getvalue())
        self.assertFalse(out.exists())

    def test_a_launch_of_48_prints_the_prediction_for_24_as_on_record(self) -> None:
        write_launch(self.root, 2001, lambda g, cond: [200] * 10)
        cfg = self.cfg_with_24()
        cells, voids = co.read_runs(self.root, cfg, "c8")
        text = co.report(co.analyse(cells, voids, cfg), cfg)
        self.assertIn("  the prediction for 24 sessions for each server is on record, not scored: nothing predicted; the "
                      "simulator's interval 0.5 to 0.7", text)
        self.assertIn("  the prediction for 24 sessions for each server is on record, not scored: Effect, median below "
                      "0.9; the simulator's interval 0.5 to 0.7", text)
        self.assertNotIn("the prediction for 48 sessions", text)

    def test_the_cells_of_a_launch_and_the_launches_agree_or_the_build_stops(self) -> None:
        def one(folder: str, seed: int, c: int, **kw) -> None:
            write_cell(self.root / folder, seed, c, [spec(g, square(g, c), **kw) for g in range(8)], [])
        one("a", 2001, 0)
        one("a", 2001, 1, sessions=24)
        one("b", 2001, 0)
        one("b", 2001, 1, large=8 * GIB)
        one("c", 2001, 0)
        one("c", 2002, 0, sessions=24)
        one("d", 2001, 0)
        one("d", 2002, 0, large=24 * GIB)
        for folder, why in (("a", "launch 2001: its cells do not all have the same sessions for each server and the same "
                                  "size of the large tier; the cell files name 24 sessions with 16 GiB and 48 sessions "
                                  "with 16 GiB"),
                            ("b", "launch 2001: .* 48 sessions with 16 GiB and 48 sessions with 8 GiB"),
                            ("c", "the launches do not all have the same sessions .* 24 sessions with 16 GiB and 48 "
                                  "sessions with 16 GiB"),
                            ("d", "the launches do not all have .* 48 sessions with 16 GiB and 48 sessions with 24 GiB")):
            cells, voids = co.read_runs(self.root / folder, CFG, "c8")
            with self.subTest(folder=folder), self.assertRaisesRegex(co.C8Error, why):
                co.analyse(cells, voids, CFG)

    def test_the_command_stops_with_exit_2_and_writes_nothing(self) -> None:
        write_launch(self.root / "runs", 2001, lambda g, cond: [200] * 10, sessions=24)
        o, e = io.StringIO(), io.StringIO()
        with redirect_stdout(o), redirect_stderr(e):
            code = co.main(["--runs", str(self.root / "runs"), "--out", str(self.root / "out")])
        self.assertEqual((code, o.getvalue()), (2, ""))
        self.assertIn("STOPPED: contrast C-1: the launches ran 24 sessions for each server", e.getvalue())
        self.assertFalse((self.root / "out").exists())


class TestTheMainBuildSkipsCsFiles(unittest.TestCase):
    def test_calls_servers_and_metrics_are_side_files(self) -> None:
        from analysis import loaders

        for name in ("calls.csv", "servers.csv", "metrics.csv", "commands.csv"):
            self.assertTrue(loaders.is_side_file(name), name)
        self.assertFalse(loaders.is_side_file("messy_real_world_stress.csv"))
        with tempfile.TemporaryDirectory() as d:
            write_cell(Path(d) / "runs", 2001, 0, [spec(g, square(g, 0)) for g in range(8)], [call("s", 0, 0)])
            rows = loaders.load_new(Path(d), keep_going=True)
            self.assertFalse(any(name in str(stop) for stop in rows.stopped.values()
                                 for name in ("calls.csv", "servers.csv", "metrics.csv")))

    def test_the_scripts_rows_files_of_test_c_are_side_files(self) -> None:
        from analysis import loaders

        for name in ("one_host_c8_rows_20261222.csv", "one_host_c8_smoke_rows_20261222.csv"):
            self.assertTrue(loaders.is_side_file(name), name)
        # These keep their answer: another experiment's rows file, another suffix, and plain names that a results
        # file may have anywhere.
        for name in ("one_host_e1_rows_20261222.csv", "one_host_c8_rows_20261222.json", "one_host_host.csv",
                     "host.csv", "probe.csv", "messy_real_world_stress.csv", "parks.jsonl"):
            self.assertFalse(loaders.is_side_file(name), name)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "runs" / "E64").mkdir(parents=True)
            for name in ("one_host_c8_rows_20261222.csv", "one_host_c8_smoke_rows_20261222.csv"):
                _csv(Path(d) / "runs" / "E64" / name, [{"seed": 2001, "c8_plan": "c8", "c8_kind": "cell", "void": 0}])
            rows = loaders.load_new(Path(d))
            self.assertEqual((rows.stopped, rows.cells, rows.notes), ({}, {}, []))

    def test_no_file_of_a_cell_folder_of_test_c_is_read_as_a_results_file(self) -> None:
        from analysis import loaders, synth

        with tempfile.TemporaryDirectory() as d:
            runs = Path(d) / "runs" / "E64"
            # The harness's own file of the call, in the experiment's folder: one contract row.
            row = synth.make_row({"makespan_s": 500.0, "errors": 0, "first_error": ""}, experiment_id="E64", seed=2001)
            synth.write_csv(runs / "fleet_fc_lane_x.csv", [row])
            # The call's folder: the host's samples, the probe's rows, a parks file and a whole copy of the harness's
            # file, beside the cell file.
            folder = write_cell(Path(d) / "runs", 2001, 0, [spec(g, square(g, 0)) for g in range(8)], [call("s", 0, 0)],
                                host=[{"schema": co.HOST_SCHEMA, "sample_mono_ms": 0.0, "mem_available_mb": 30000.0}],
                                probe=[{"schema": co.PROBE_SCHEMA, "step": 0, "case": "miss", "ttft_ms": 100.0}])
            shutil.copyfile(runs / "fleet_fc_lane_x.csv", folder / "messy_real_world_stress.csv")
            (folder / "parks.jsonl").write_text(json.dumps({"run_id": row["run_id"]}) + "\n", encoding="utf-8")
            self.assertEqual(folder.parent.parent, runs)
            self.assertTrue(all((folder / n).is_file() for n in ("host.csv", "probe.csv", co.CELL_FILE)))
            for keep_going in (True, False):
                rows = loaders.load_new(Path(d), keep_going=keep_going)
                self.assertEqual(rows.stopped, {})
                # The run is read once, from the experiment's folder.
                self.assertEqual([r["_file"] for c in rows.cells.values() for r in c.runs.values()],
                                 ["results/runs/E64/fleet_fc_lane_x.csv"])
                # The build's report names a file that is not read. It names no .csv or .jsonl file of the cell folder.
                self.assertFalse([n for n in rows.notes if n.split(":")[0].endswith((".csv", ".jsonl"))], rows.notes)
            # A void call's folder holds the void file: the same.
            (folder / co.CELL_FILE).rename(folder / co.VOID_FILE)
            self.assertEqual(loaders.load_new(Path(d)).stopped, {})
            # A folder with neither file is no cell folder of test C: its files are read, and the copy stops the build.
            (folder / co.VOID_FILE).rename(folder / "cell.json")
            with self.assertRaisesRegex(Exception, "host.csv: the 30 common columns must come first"):
                loaders.load_new(Path(d))
            for name in ("host.csv", "probe.csv", "parks.jsonl"):
                (folder / name).unlink()
            with self.assertRaisesRegex(Exception, f"run_id {row['run_id']} is also in"):
                loaders.load_new(Path(d))


class TestTheConfigIsAFileOfItsOwn(unittest.TestCase):
    """Test C's entry is in a file of its own, so that the main build's config is no input of test C."""
    MAIN = Path(co.__file__).with_name("contrasts.json")
    OWN = Path(co.__file__).with_name("contrasts_c8.json")

    def test_the_main_builds_config_holds_no_entry_of_test_c(self) -> None:
        from analysis import config

        self.assertNotIn("order", json.loads(self.MAIN.read_text(encoding="utf-8")))
        self.assertNotIn("order", config.TOP_LEVEL_KEYS)
        # So the main build does not take test C's file as its config.
        with self.assertRaisesRegex(config.ConfigError, r"unknown top-level key\(s\) \['order'\]"):
            config.load_config(self.OWN)

    def test_the_readers_default_is_the_file_of_test_c(self) -> None:
        from analysis import c8_smoke as sm

        self.assertEqual(co.CONFIG_FILE, self.OWN)
        doc = json.loads(self.OWN.read_text(encoding="utf-8"))
        self.assertEqual(list(doc), ["order"])
        self.assertEqual(co.load_config(), doc["order"])
        self.assertEqual(CFG, doc["order"])
        # Both commands read that default: with the main build's config in its place, each stops.
        with tempfile.TemporaryDirectory() as d:
            write_cell(Path(d) / "runs", 2001, 0, [spec(g, square(g, 0)) for g in range(8)], [call("s", 0, 0)])
            for main in (co.main, sm.main):
                e = io.StringIO()
                with self.subTest(main=main.__module__), mock.patch.object(co, "CONFIG_FILE", self.MAIN), \
                        redirect_stdout(io.StringIO()), redirect_stderr(e):
                    self.assertEqual(main(["--runs", str(Path(d) / "runs"), "--out", str(Path(d) / "out")]), 2)
                self.assertIn("the entry order of the config takes exactly the keys", e.getvalue())
                self.assertFalse((Path(d) / "out").exists())

    def test_the_option_config_names_another_file(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            write_launch(Path(d) / "runs", 2001, lambda g, cond: [200] * 10)
            # A copy of the file with another band: the report prints that band.
            doc = json.loads(self.OWN.read_text(encoding="utf-8"))
            doc["order"]["band"] = [0.8, 1.25]
            other = Path(d) / "other.json"
            other.write_text(json.dumps(doc), encoding="utf-8")
            texts = []
            for extra in ([], ["--config", str(other)]):
                o = io.StringIO()
                with redirect_stdout(o), redirect_stderr(io.StringIO()):
                    code = co.main(["--runs", str(Path(d) / "runs"), "--out", str(Path(d) / f"out{len(extra)}"), *extra])
                self.assertEqual(code, 0)
                texts.append(o.getvalue())
            self.assertIn("median below 0.9)", texts[0])
            self.assertIn("median below 0.8)", texts[1])
            self.assertNotIn("median below 0.9)", texts[1])


class TestExactTest(unittest.TestCase):
    """The exact signed-rank p against hand counts (brute force over every sign vector)."""

    @staticmethod
    def with_rank_sum(n: int, t: int) -> list[float]:
        """n log ratios with distinct sizes 1 to n whose negative ranks sum to t (the smaller sum)."""
        neg, left = set(), t
        for r in range(n, 0, -1):
            if r <= left:
                neg.add(r)
                left -= r
        assert left == 0
        return [(-r if r in neg else r) / 100 for r in range(1, n + 1)]

    def test_the_rank_sums_of_each_holm_step_for_16_15_14_and_10_pairs(self) -> None:
        # The rank sums at which the exact test rejects at Holm's three steps of 0.007, with their p, and the first
        # rank sum above the last step (18 of 16 pairs).
        for n, t, p in ((16, 12, 0.00214), (16, 14, 0.00336), (16, 17, 0.00629), (16, 18, 0.00763), (15, 9, 0.00201),
                        (15, 11, 0.00336), (15, 14, 0.00671), (14, 7, 0.00232), (14, 8, 0.00305), (14, 11, 0.00671),
                        (10, 0, 0.00195), (10, 2, 0.00586)):
            with self.subTest(n=n, t=t):
                d = self.with_rank_sum(n, t)
                got = co.signed_rank(d)
                self.assertEqual(got.n, n)
                self.assertEqual(got.p, hand_p(d))
                self.assertAlmostEqual(float(got.p), p, places=5)

    def test_9_pairs_smallest_p(self) -> None:
        got = co.signed_rank([x / 10 for x in range(1, 10)])
        self.assertEqual(got.p, Fraction(2, 2 ** 9))  # 0.00391: with 9 pairs only the last Holm step can reject

    def test_ties_get_mid_ranks_and_the_exact_count(self) -> None:
        self.assertEqual(co.mid_ranks([3.0, 1.0, 3.0, 2.0]), [Fraction(7, 2), 1, Fraction(7, 2), 2])
        # By hand: sizes 1, 1, 2 have ranks 1.5, 1.5, 3; all positive, so the sum is 6 of 6, as far from 3 as can be:
        # the sign vectors with a sum of 0 or 6, 2 of 8.
        self.assertEqual(co.signed_rank([0.1, -0.1 * -1, 0.2]).p, Fraction(2, 8))
        for n in (16, 15, 14, 10, 9):
            with self.subTest(n=n):
                d = [((-1) ** (i % 3 == 0)) * (1 + i // 3) / 10 for i in range(n)]  # sizes in runs of three: ties
                self.assertEqual(co.signed_rank(d).p, hand_p(d))

    def test_a_log_ratio_of_zero_is_dropped(self) -> None:
        d = self.with_rank_sum(10, 0)
        got = co.signed_rank(d + [0.0, 0.0])
        self.assertEqual((got.n, got.p), (10, Fraction(2, 1024)))


class TestHolm(unittest.TestCase):
    def test_order_by_exact_p(self) -> None:
        a = 0.007
        out = co.holm({"C-1": Fraction(3, 1000), "C-2": Fraction(1, 10000), "C-3": Fraction(6, 1000)}, a)
        self.assertEqual(out["C-2"], (Fraction(7, 3000), True))  # first step: 0.007 / 3
        self.assertEqual(out["C-1"], (Fraction(7, 2000), True))  # 0.0035
        self.assertEqual(out["C-3"], (Fraction(7, 1000), True))

    def test_a_failed_step_stops_the_later_ones(self) -> None:
        out = co.holm({"C-1": Fraction(24, 10000), "C-2": Fraction(1, 10000000), "C-3": Fraction(1, 1000)}, 0.007)
        self.assertTrue(out["C-2"][1])
        self.assertTrue(out["C-3"][1])  # 0.001 at 0.0035
        self.assertTrue(out["C-1"][1])  # 0.0024 at 0.007
        out = co.holm({"C-1": Fraction(24, 10000), "C-2": Fraction(1, 10000), "C-3": Fraction(5, 1000)}, 0.007)
        self.assertEqual([out[k][1] for k in ("C-2", "C-1", "C-3")], [True, True, True])
        out = co.holm({"C-1": Fraction(3, 1000), "C-2": Fraction(4, 1000), "C-3": Fraction(1, 10000)}, 0.007)
        self.assertEqual((out["C-3"][1], out["C-1"][1], out["C-2"][1]), (True, True, True))
        out = co.holm({"C-1": Fraction(36, 10000), "C-2": Fraction(4, 1000), "C-3": Fraction(1, 10000)}, 0.007)
        self.assertEqual((out["C-3"][1], out["C-1"][1], out["C-2"][1]), (True, False, False))  # 0.0036 > 0.0035

    def test_a_contrast_that_is_not_tested_keeps_its_step(self) -> None:
        out = co.holm({"C-1": Fraction(22, 10000), "C-2": None, "C-3": Fraction(30, 10000)}, 0.007)
        self.assertEqual(out["C-1"], (Fraction(7, 3000), True))  # still 0.007 / 3, not / 2
        self.assertEqual(out["C-3"], (Fraction(7, 2000), True))
        self.assertEqual(out["C-2"], (Fraction(7, 1000), False))

    def test_two_contrasts_when_the_corrected_order_does_not_join(self) -> None:
        out = co.holm({"C-1": Fraction(3, 1000), "C-2": Fraction(5, 1000)}, 0.007)
        self.assertEqual(out["C-1"], (Fraction(7, 2000), True))


class TestWholeRun(unittest.TestCase):
    """Two launches, 16 pairs, end to end through the command."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "runs"
        self.out = Path(self.tmp.name) / "out"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def run_main(self, *extra: str) -> tuple[int, str, str]:
        o, e = io.StringIO(), io.StringIO()
        with redirect_stdout(o), redirect_stderr(e):
            code = co.main(["--runs", str(self.root), "--out", str(self.out), *extra])
        return code, o.getvalue(), e.getvalue()

    def test_two_launches_give_the_verdicts(self) -> None:
        # Could of each server-cell is 10 x 496 = 4960. The committed order (2) and think_as_acting (5) hit 4000
        # tokens in every group; LRU (3) hits 1000 + 10 g; ttl_hold (4) hits 3990. Others hit 2000.
        hits = {2: lambda g: 400, 5: lambda g: 400, 3: lambda g: 100 + g, 4: lambda g: 399}
        # The fleet file gives each call 1,020 tokens (launch 2001) or 1,100 (launch 2002); the servers count 1,000.
        for seed, file_tokens in ((2001, 1020), (2002, 1100)):
            fleet = {"agents": [{"agent_id": f"g{g}", "calls": [{"prompt_tokens": file_tokens}] * 10} for g in range(8)]}
            write_launch(self.root, seed, lambda g, cond, s=seed: [hits.get(cond, lambda g: 200)(g + (s - 2001))] * 10,
                         fleet=fleet)
        code, out, err = self.run_main()
        self.assertEqual((code, err), (0, ""))
        rep = (self.out / "c8_report.txt").read_text(encoding="utf-8")
        self.assertEqual(out, rep)
        self.assertIn("The verdicts stand inside the band 0.95 to 1.05:\n  launch 2001: 0.9804, inside the band\n"
                      "  launch 2002: 0.9091, OUTSIDE the band\n", rep)
        # C-1's median is near 0.29 and C-2's is 0.992, against the simulator's medians and their quartiles.
        self.assertIn("  The median lies below the simulator's interval, 0.374 to 0.784, and below the span of its "
                      "quartiles, 0.326 to 0.904. A description in another measure", rep)
        self.assertIn("  The median lies above the simulator's interval, 0.571 to 0.99, and inside the span of its "
                      "quartiles, 0.554 to 1.04. A description in another measure", rep)
        self.assertIn("C-1, committed order divided by LRU", rep)
        cells, _ = co.read_runs(self.root, CFG, "c8")
        res = co.analyse(cells, [], CFG)
        v = {x.contrast["id"]: x for x in res.verdicts}
        self.assertEqual(len(v["C-1"].valid), 16)
        # Every C-1 ratio is below 1: the smallest p of 16 pairs, an Effect, and the prediction holds.
        self.assertEqual(v["C-1"].test.p, Fraction(2, 2 ** 16))
        self.assertEqual((v["C-1"].verdict, v["C-1"].prediction), ("Effect", "holds"))
        self.assertEqual(v["C-3"].verdict, "Effect")
        # C-2: the committed order hits 4000, ttl_hold 3990: ratio 1216 / 1226 = 0.992, inside the band.
        self.assertAlmostEqual(v["C-2"].median, share(4960, 4000) / share(4960, 3990))
        self.assertEqual(v["C-2"].verdict, "Effect, too small to matter")
        self.assertIn("All 16 ratios inside [0.9, 1.1]", "\n".join(co.verdict_lines(v["C-2"], CFG)))
        self.assertIsNone(v["D-1"].test.p)  # a description has no p-value
        self.assertIn("D-1, committed order divided by LRU, the small tier, no file tier: a description, no p-value", rep)
        self.assertIn("Every launch: 48 sessions for each server; the large tier is 16 GiB and the small tier 3 GiB, "
                      "from the cell files.\nCells that are void: 0.\n", rep)
        self.assertNotIn("on record", rep)  # the entry holds one prediction, for 48 sessions
        tex = (self.out / "numbers_c8.tex").read_text(encoding="utf-8")
        self.assertIn("\\newcommand{\\NumOrdCOneVerdict}{Effect}", tex)
        self.assertIn("\\newcommand{\\NumOrdCOnePairs}{16}", tex)
        table = list(csv.DictReader((self.out / "numbers_c8.csv").open(encoding="utf-8")))
        self.assertEqual(list(table[0]), list(co.NUMBERS_COLUMNS))

    def test_nine_pairs_are_not_tested(self) -> None:
        hits = {2: 400, 3: 100}
        write_launch(self.root, 2001, lambda g, cond: [hits.get(cond, 200)] * 10)
        # The second launch: group 0 only reaches 9 C-1 pairs when 7 of its pairs are void by a lost session.
        write_launch(self.root, 2002, lambda g, cond: [hits.get(cond, 200)] * 10)
        cells, _ = co.read_runs(self.root, CFG, "c8")
        for c in cells:
            if c.meta["seed"] == 2002:
                for s in c.servers:
                    if s.condition == 3 and s.index > 0:
                        s.row["lost_sessions"] = "1"
        res = co.analyse(cells, [], CFG)
        v = {x.contrast["id"]: x for x in res.verdicts}
        self.assertEqual((len(v["C-1"].valid), v["C-1"].test.n), (9, 9))
        self.assertEqual((v["C-1"].verdict, v["C-1"].prediction), ("not tested", "not scored: the contrast is not tested"))
        # C-3 reads the same LRU servers, so it has 9 pairs too. Both keep a step after C-2, the one tested contrast,
        # which keeps the first step of three.
        self.assertEqual(v["C-3"].verdict, "not tested")
        self.assertEqual((v["C-2"].test.n, v["C-2"].rate, v["C-2"].verdict), (16, Fraction(7, 3000), "Effect"))
        self.assertEqual((v["C-1"].rate, v["C-3"].rate), (Fraction(7, 2000), Fraction(7, 1000)))

    def test_the_report_flags_low_memory_and_prints_the_eviction_time_and_d2(self) -> None:
        host = [{"schema": co.HOST_SCHEMA, "mem_available_mb": m, "guest_rss_max_mb": g}
                for m, g in ((20000.0, 512.0), (16383.0, 498.0))]
        # Of 50 evictions, 15 under an unknown phase, 5 of them under a stale table. Server 0's file has 0 evictions,
        # and server 1's has no count of those under a stale table.
        stats = {g: {"evictions": 50, "evicted_stale_table": 5, "evicted_unknown": 15, "evict_calls": 40,
                     "evict_ns_total": 8000000, "evict_ns_max": 900000} for g in range(8)}
        stats[0] = dict(stats[0], evictions=0, evicted_stale_table=0, evicted_unknown=0)
        stats[1] = {k: v for k, v in stats[1].items() if k != "evicted_stale_table"}
        write_launch(self.root, 2001, lambda g, cond: [200] * 10, host=host, stats=stats)
        code, out, _ = self.run_main()
        self.assertEqual(code, 0)
        self.assertIn("lowest MemAvailable 16,383 MiB FLAGGED: below 16,384 MiB; largest guest RSS 512 MiB; swap-out 0 "
                      "pages; OOM kills 0; mean wait", out)
        self.assertIn("Cells with no reading of the kernel's swap-out count: 0 of 8; with no reading of its count of OOM "
                      "kills: 0 of 8.", out)
        self.assertIn("prompts that the server refused (HTTP 400): 0; preemptions: 0", out)
        self.assertIn("launch 2001: not read", out)  # the made-up fleet file names no call: no token unit
        self.assertIn("the plugin's eviction calls: 40, 8.0 ms in all, mean 200.0 us, longest 900.0 us", out)
        self.assertIn("    evictions under a stale table: 10.00% (evicted_stale_table divided by evictions); under an unknown "
                      "phase that is not stale: 20.00% (evicted_unknown less evicted_stale_table, divided by evictions). "
                      "In both the rule orders like LRU\n", out)
        self.assertIn("    evictions under a stale table, and under an unknown phase that is not stale: 0 in the file (the "
                      "plugin writes its counts at each 25th eviction call, so the last counts lag)\n", out)
        self.assertNotIn("no eviction", out)
        self.assertIn("    evictions under a stale table, and under an unknown phase that is not stale: not read: the stats "
                      "file has no count evicted_stale_table\n", out)
        # A server of the rule that does not read the table has no such line: 5 of the 8 servers of a cell have one.
        self.assertEqual(out.count("evictions under a stale table"), 8 * 5)
        # D-2: the pair's could is 10 x 496 = 4960 tokens; each side read 2.5 MiB, 0.504 for each 1,000 tokens.
        self.assertIn("read MiB for each 1,000 tokens of could 0.5040 and 0.5040; chunk hits 7 and 7", out)
        # Server 6 runs condition 6 in cell 0 and condition 7 in cell 1: let cell 0's read 4.96 MiB.
        cells, _ = co.read_runs(self.root, CFG, "c8")
        next(c for c in cells if c.meta["cell"] == 0).servers[6].row["m_tier_read_mb_end"] = "4.96"
        d2 = {p.group: p for p in co.all_pairs(cells, CFG, "think_as_acting")["D-2"]}[6]
        self.assertAlmostEqual(d2.reads[0], 1.0)
        self.assertAlmostEqual(d2.ratio, 4.96 / 2.5)
        self.assertEqual(d2.hits, (7, 7))

    def test_the_report_counts_the_cells_with_no_reading_of_the_kernels_counts(self) -> None:
        # Launch 2001: neither growth was read (a null). Launch 2002: the cell file has no key for the OOM kills.
        write_launch(self.root, 2001, lambda g, cond: [200] * 10, meta={"pswpout_delta": None, "oom_kill_delta": None})
        write_launch(self.root, 2002, lambda g, cond: [200] * 10, meta={"oom_kill_delta": ABSENT})
        code, out, _ = self.run_main()
        self.assertEqual(code, 0)
        self.assertIn("Cells with no reading of the kernel's swap-out count: 8 of 16; with no reading of its count of OOM "
                      "kills: 16 of 16. No cell is void by a reading that was not made: the run script alone marks a cell "
                      "void on these counts.\n", out)
        self.assertEqual(out.count("; swap-out not read; OOM kills not read; mean wait"), 8)
        self.assertEqual(out.count("; swap-out 0 pages; OOM kills not read; mean wait"), 8)
        self.assertNotIn("None pages", out)
        # No cell is void by it, and every pair is valid.
        self.assertIn("Cells that are void: 0.\n", out)
        self.assertIn("C-1, committed order divided by LRU, the large tier, no file tier: tested\n  valid pairs 16 of 16;", out)
        # A count that is no number is no reading either.
        self.assertEqual([co.kernel_growth({"x": v}, "x") for v in (0, 3, 2.0, None, "", "0", True)],
                         [0, 3, 2.0, None, None, None, None])
        self.assertIsNone(co.kernel_growth({}, "x"))

    def test_an_empty_folder_stops_with_exit_2(self) -> None:
        self.root.mkdir()
        code, _, err = self.run_main()
        self.assertEqual(code, 2)
        self.assertIn("no cell file of plan c8", err)
        self.assertFalse(self.out.exists())

    def test_every_written_line_passes_the_leak_rule_and_a_refused_name_writes_nothing(self) -> None:
        write_launch(self.root, 2001, lambda g, cond: [200] * 10)
        write_void(self.root, 2001, None, name="oh_" + "1" * 12 + "_void")
        code, out, _ = self.run_main()
        self.assertEqual(code, 0)
        self.assertIn("(refused)", out)  # the void folder's name holds 12 digits in a row
        self.assertNotIn("1" * 12, out)


if __name__ == "__main__":
    unittest.main()
