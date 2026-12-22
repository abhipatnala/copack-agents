"""Test C's smoke report (analysis/c8_smoke.py) on made-up cell folders: every line holding and failing, and no
value of one server that the report must not print (its could, got, miss share, wait, time to first token, count of
answered calls, token unit)."""
from __future__ import annotations

import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis import c8_order as co  # noqa: E402
from analysis import c8_smoke as sm  # noqa: E402
from test_analysis_c8_order import ABSENT, CFG, SMOKE_CALLS, call, spec, write_cell, write_void  # noqa: E402

N = 13  # answered calls of each server, a count that the report must never print for a server
CACHED, TTFT = 400, 777.7


def server_calls(i: int, n: int = N) -> list[dict]:
    calls = [call(f"a{i}", k, i, cached=CACHED, ttft=TTFT) for k in range(n)]
    calls.append(call(f"a{i}", n, i, state="open_token"))
    calls.append(call(f"a{i}", n + 1, i, state="open_no_token"))
    return calls


def counters(i: int, n: int = N) -> dict:
    # Queries: every admitted call's 1,000 tokens, the open ones too. Hits: the cached tokens plus the open call's
    # admitted hits (496, its could). Each server waits its own mean (10 + i) / 5 s.
    return {"prefix_queries": (n + 2) * 1000, "prefix_hits": n * CACHED + 496, "queue_time_sum": 10.0 + i,
            "queue_time_count": 5}


def stats(i: int, rule: str) -> dict:
    # Of 100 evictions, 3 under an unknown phase, 1 of them under a stale table: shares of 1% and 2%.
    out = {"mode": rule, "evictions": 100, "evicted_stale_table": 1, "evicted_unknown": 3, "evict_calls": 40,
           "evict_ns_total": 4000000, "evict_ns_max": 300000}
    if rule == "ttl_hold":
        out["hold_reload_s_per_block"] = 0.0225
    return out


def host(servers: list[dict]) -> list[dict]:
    rows = []
    for t, (kv, avail) in enumerate(((0.0, 30000.0), (100.0, 20000.0), (200.0, 25000.0))):
        r = {"schema": co.HOST_SCHEMA, "sample_mono_ms": 1000.0 * t, "mem_available_mb": avail, "shm_size_mb": 200000.0,
             "shm_used_mb": 100000.0 + t, "guest_rss_max_mb": 500.0 + t, "guests": 384, "pswpout": 0,
             "array_total_mb": 1700000.0, "array_used_mb": 1000.0}
        for s in servers:
            r[f"server_mem_mb_s{s['server']}"] = 3000.0 + s["server"] + t
            r[f"kv_dir_mb_s{s['server']}"] = kv if s["file_tier"] else 0.0
        rows.append(r)
    return rows


def fleet(servers: list[dict], n: int = 300) -> dict:
    """A fleet file that gives every call 1,000 tokens, with more calls for each session than any test sends."""
    return {"agents": [{"agent_id": f"a{s['server']}", "calls": [{"prompt_tokens": 1000}] * n} for s in servers]}


def metrics(servers: list[dict]) -> list[dict]:
    return [{"schema": co.METRICS_SCHEMA, "server": s["server"], "sample_s": "5.00", "requests_waiting": 1,
             "requests_running": 2, "kv_usage": 0.5} for s in servers]


def probe_rows(cpu_ms: float = 100.0, gpu_cached: int = 992, small: bool = False) -> list[dict]:
    """The probe's rows on its server: with the large tier a miss, a GPU hit, a fill and a CPU-tier hit; with the
    small tier a miss, a fill and the first prompt again, a miss of the small tier."""
    cases = (("miss", 400.0, 0), ("fill", 300.0, 0), ("miss_small_tier", 410.0, 0)) if small else \
        (("miss", 400.0, 0), ("gpu_hit", 50.0, gpu_cached), ("fill", 300.0, 0), ("cpu_hit", cpu_ms, 992))
    rows = []
    for k, (case, ms, cached) in enumerate(cases):
        rows.append({"schema": co.PROBE_SCHEMA, "step": k, "server": 0, "case": case, "prompt_chars": 4000,
                     "ttft_ms": ms, "total_ms": ms + 10, "usage_prompt_tokens": 1000, "cached_tokens": cached,
                     "ok": 1, "error": ""})
    return rows


class Smoke(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "runs"
        self.out = Path(self.tmp.name) / "out"
        self.leave_out: tuple[str, ...] = ()  # the calls of the run's list that make() writes no file for
        self.named: tuple[str, ...] = SMOKE_CALLS  # the run's list of calls (smoke_calls) in every file it writes

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def make(self, *, full: dict | None = None, calls_fn=server_calls, counters_fn=counters,
             stats_fn=stats, host_fn=host, alone: dict | None = None, busy_ms: float = 105.0,
             corrected: str = "think_as_acting", **layout) -> None:
        """One run of the smoke: a cell file for each call of ``self.named`` but those of ``self.leave_out``.
        ``layout``: ``sessions`` for each server and ``large``, the bytes of the large tier, when not 48 and 16 GiB."""
        servers = [spec(g, g, corrected, **layout) for g in range(8)]
        calls = [c for s in servers for c in calls_fn(s["server"])]
        run = {"smoke_calls": list(self.named)}
        kw = dict(plan="c8-smoke", kind="smoke_full", corrected=corrected,
                  counters={s["server"]: counters_fn(s["server"]) for s in servers},
                  stats={s["server"]: stats_fn(s["server"], s["rule"]) for s in servers}, host=host_fn(servers),
                  metrics=metrics(servers), fleet=fleet(servers), meta={"cut_24": False, "order": 0, **run})
        for k, v in (full or {}).items():
            kw[k] = dict(kw[k], **v) if isinstance(v, dict) and isinstance(kw.get(k), dict) else v
        write = [c for c in self.named if c not in self.leave_out]
        if "full" in write:
            write_cell(self.root, 2000, None, servers, calls, **kw)
        steps = dict(plan="c8-smoke", harness=False, corrected=corrected)
        if "restart" in write:
            write_cell(self.root, 2000, None, servers, [], kind="smoke_restart",
                       meta={"order": 1, "start_s": 160.0, **run}, **steps)
        one = [spec(0, None, sessions=0)]
        if "probe_alonea" in write:
            write_cell(self.root, 2000, None, one, [], kind="smoke_probe_alone", probe=probe_rows(**(alone or {})),
                       meta={"order": 2, **run}, **steps)
        if "probe_aloneb" in write:
            write_cell(self.root, 2000, None, [dict(one[0], tier_bytes=3 * 2 ** 30)], [], kind="smoke_probe_alone",
                       probe=probe_rows(small=True), meta={"order": 3, **run},
                       name="oh_x_s2000_c8_00_smoke_probe_alone_small", **steps)
        if "probe_busy" in write:
            write_cell(self.root, 2000, None, one, [], kind="smoke_probe_busy", probe=probe_rows(cpu_ms=busy_ms),
                       meta={"order": 4, **run}, **steps)

    def run_smoke(self, *extra: str) -> tuple[int, str, str]:
        o, e = io.StringIO(), io.StringIO()
        with redirect_stdout(o), redirect_stderr(e):
            code = sm.main(["--runs", str(self.root), "--out", str(self.out), *extra])
        return code, o.getvalue(), e.getvalue()

    def lines(self, text: str, key: str) -> list[str]:
        return [x for x in text.splitlines() if x.startswith(key + " ")]

    def assertLine(self, text: str, want: str) -> None:
        self.assertIn(want, text.splitlines())


class TestEveryLineHolds(Smoke):
    def test_the_whole_report_holds(self) -> None:
        self.make()
        code, out, err = self.run_smoke()
        self.assertEqual((code, err), (0, ""), out)
        self.assertEqual(out, (self.out / sm.REPORT_FILE).read_text(encoding="utf-8"))
        self.assertLine(out, "policy s0: phase_eta_v1 phase_eta_v1: holds")
        self.assertLine(out, "policy s4: ttl_hold ttl_hold 0.0225: holds")
        # The corrected order's server has its own line, and the policy line reads the seven others.
        self.assertEqual([x.split(":")[0] for x in self.lines(out, "policy")], [f"policy s{i}" for i in (0, 1, 2, 3, 4, 6, 7)])
        self.assertEqual(self.lines(out, "corrected_order"), ["corrected_order s5: loads"])
        for key in ("got_le_could", "r", "measure_sum", "measure_gap", "counters_grew", "metrics_present",
                    "lost_sessions", "token_unit"):
            for i in range(8):
                self.assertLine(out, f"{key} s{i}: holds")
        self.assertEqual(self.lines(out, "stale_share"), [f"stale_share s{i}: holds" for i in (0, 2, 4, 5, 6)])
        self.assertEqual(self.lines(out, "unknown_share"), [f"unknown_share s{i}: holds" for i in (0, 2, 4, 5, 6)])
        # Every server of the full cell has the line, and no server of the restart or of a probe has one.
        self.assertEqual(self.lines(out, "evicted"), [f"evicted s{i}: holds" for i in range(8)])
        self.assertEqual(self.lines(out, "empty_folders"), [f"empty_folders s{i}: holds" for i in range(6)])
        self.assertLine(out, "tested_reading cell: common_calls")
        self.assertLine(out, "cached_field cell: 0 answered calls with no count")
        self.assertLine(out, "r_between_servers cell: 0.00%")
        self.assertLine(out, "mean_wait cell: 2.70 s")  # (80 + 28) / 40
        self.assertLine(out, "token_unit cell: 1.0000")
        self.assertEqual(self.lines(out, "refused_prompts"), ["refused_prompts cell: 0: holds"] * 4)
        self.assertEqual(self.lines(out, "failed_calls"), ["failed_calls cell: 0: holds"])  # the full cell only
        self.assertEqual(self.lines(out, "late_end"), ["late_end cell: 0.0 s"])
        self.assertLine(out, "start cell: start_s 150.0, ready_s 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, "
                             "150.0, stop_s 20.0, empty_s 30.0: holds")
        self.assertLine(out, "start cell: start_s 160.0, ready_s 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, "
                             "150.0, stop_s 20.0, empty_s 30.0: holds")
        self.assertLine(out, "memory cell: largest guest 502.0 MiB, lowest available 20,000.0 MiB, shm peak 100,002.0 "
                             "of 200,000.0 MiB, largest server peak 3,009.0 MiB, pswpout_delta 0, oom_kill_delta 0: holds")
        # Two file-tier servers (6 and 7) grew 200 MiB each: 400 x 3 / 2 = 600 MiB.
        self.assertLine(out, "disk cell: scaled 600.0 MiB: holds")
        self.assertLine(out, "t4_cut cell: no cut")
        self.assertLine(out, "probe step0: miss 400.0 ms, agrees yes: holds")
        self.assertLine(out, "probe step1: gpu_hit 50.0 ms, agrees yes: holds")
        self.assertLine(out, "gpu_block step1: holds")
        self.assertLine(out, "probe step2: fill 300.0 ms")
        self.assertLine(out, "probe_ratio cell: 4.00: holds")
        self.assertLine(out, "probe_busy cell: alone 100.0 ms, busy 105.0 ms, difference 5.0%")
        self.assertEqual(len(self.lines(out, "swap")), 5)
        self.assertLine(out, "calls cell: full, restart, probe_alonea, probe_aloneb, probe_busy read and none void: holds")
        self.assertLine(out, "smoke cell: 0 stop lines fail: holds")
        self.assertEqual(self.lines(out, "step"), ["step cell: smoke_full", "step cell: smoke_restart",
                                                   "step cell: smoke_probe_alone, large tier",
                                                   "step cell: smoke_probe_alone, small tier",
                                                   "step cell: smoke_probe_busy"])
        # The probe with the small tier: a miss, a fill and a miss of the small tier, and no ratio of its own.
        self.assertLine(out, "probe step2: miss_small_tier 410.0 ms, agrees yes: holds")
        self.assertEqual(len(self.lines(out, "probe_ratio")), 1)

    def test_every_key_has_its_scope_and_the_form_of_its_values(self) -> None:
        """Each line of a report matches the one form of its key: its scope, and what its values may be. A line of a
        new key, a key at another scope (a wait for each server, say) or a value in another place fails here."""
        reports = []
        self.make()
        reports.append(self.run_smoke()[1])
        self.tearDown(); self.setUp()
        # A report in which the lines of the servers fail: no stats file, a late start, a folder that grew, a lost
        # session, counters that did not grow, a metric that is absent, and no fleet file's call.
        def bad_host(servers: list[dict]) -> list[dict]:
            rows = host(servers)
            rows[1]["kv_dir_mb_s2"] = 3.0
            rows[2]["kv_dir_mb_s6"] = 2000000.0
            return rows
        self.make(host_fn=bad_host, stats_fn=lambda i, r: dict(stats(i, r), evicted_stale_table=50, mode="other"),
                  counters_fn=lambda i: dict(counters(i), prefix_hits=0, prefix_queries=10 ** 6, tier_read_mb=None),
                  full={"lost": {3: 2}, "fleet": {"agents": []}, "meta": {"start_s": 900.0, "cut_24": True,
                                                                         "pswpout_delta": 4, "swap_total_mb": None}})
        reports.append(self.run_smoke()[1])
        for out in reports:
            self.assertTrue(out)
            for x in out.splitlines():
                key = x.split(" ")[0]
                self.assertIn(key, LINE_FORMS, x)
                self.assertRegex(x, "^" + key + " " + LINE_FORMS[key] + "$")
        self.assertIn("r s0: ", reports[1])  # the failing report does hold a failing r line with its two values


S, NUM, END = r"s[0-7]", r"-?[0-9][0-9,]*(\.[0-9]+)?", r"(holds|fails)"
WORD = r"[a-z_0-9]+"
CALL = r"(full|restart|probe_alonea|probe_aloneb|probe_busy|probe_alone)"
LINE_FORMS = {
    "step": r"cell: (smoke_full|smoke_restart|smoke_probe_alone, large tier|smoke_probe_alone, small tier|smoke_probe_busy)",
    "policy": rf"{S}: {WORD} ({WORD}|no stats file)( [0-9.]+| no constant)?: {END}",
    "corrected_order": rf"({S}: (loads|does not load)|cell: not planned)",
    "got_le_could": rf"{S}: {END}",
    "r": rf"{S}: ({NUM} {NUM}: fails|none {NUM}: fails|{NUM} none: fails|holds)",
    "measure_sum": rf"{S}: (field absent: )?{END}",
    "measure_gap": rf"{S}: (field absent: )?{END}",
    "counters_grew": rf"{S}: (holds|hits (yes|no), queries (yes|no): fails)",
    "metrics_present": rf"{S}: (holds|{WORD}(, {WORD})*: fails)",
    "stale_share": rf"{S}: {END}",
    "unknown_share": rf"{S}: {END}",
    "evicted": rf"{S}: {END}",
    "lost_sessions": rf"{S}: (holds|[0-9]+: fails|None: fails)",
    "token_unit": rf"({S}: {END}|cell: ({NUM}|none))",
    "empty_folders": rf"{S}: {END}",
    "tested_reading": r"cell: (common_calls|all_calls)",
    "cached_field": r"cell: [0-9]+ answered calls with no count",
    "r_between_servers": rf"cell: ({NUM}|none)%",
    "mean_wait": rf"cell: ({NUM}|none) s",
    "failed_calls": rf"cell: [0-9]+: {END}",
    "late_end": rf"cell: ({NUM} s|not read)",
    "start": rf"cell: start_s \S+, ready_s .*, stop_s \S+, empty_s \S+: {END}",
    "memory": rf"cell: largest guest \S+ MiB, lowest available \S+ MiB, shm peak \S+ of \S+ MiB, largest server peak "
              rf"\S+ MiB, pswpout_delta ([0-9.]+|not read), oom_kill_delta ([0-9.]+|not read): {END}",
    "disk": rf"cell: scaled ({NUM}|none) MiB: {END}",
    "t4_cut": r"cell: (cut|no cut|not in the cell file)",
    "refused_prompts": rf"cell: [0-9]+: {END}",
    "swap": rf"cell: ({NUM}|absent): {END}",
    "probe": rf"step[0-9]+: {WORD} ({NUM}|none) ms(, agrees (yes|no): {END})?",
    "gpu_block": rf"step[0-9]+: {END}",
    "probe_ratio": rf"cell: ({NUM}|none): {END}",
    "probe_busy": rf"cell: alone \S+ ms, busy \S+ ms, difference \S+%(, differs by [0-9]+% or more)?",
    "calls": rf"cell: ({CALL}(, {CALL})* read and none void|(absent: {CALL}(, {CALL})*)?(; )?(void: {CALL}(, {CALL})*)?): "
             rf"{END}",
    "smoke": rf"cell: [0-9]+ stop lines fail( \(.*\))?: {END}",
}


class TestTheGate(Smoke):
    """The line calls holds only when each call of the run's list has a cell file that is not void."""

    LISTS = (SMOKE_CALLS, ("full", "probe_busy"), ("full",))

    def test_each_list_holds_when_each_of_its_calls_was_read(self) -> None:
        for named in self.LISTS:
            with self.subTest(named=named):
                self.named = named
                self.make()
                code, out, err = self.run_smoke()
                self.assertEqual((code, err), (0, ""), out)
                self.assertLine(out, f"calls cell: {', '.join(named)} read and none void: holds")
                self.assertEqual(len(self.lines(out, "step")), len(named))
                self.tearDown(); self.setUp()

    def test_an_absent_call_fails_the_report_and_is_named(self) -> None:
        for named, left, want in ((SMOKE_CALLS, ("probe_aloneb",), "absent: probe_aloneb"),
                                  (SMOKE_CALLS, ("restart", "probe_alonea", "probe_aloneb", "probe_busy"),
                                   "absent: restart, probe_alonea, probe_aloneb, probe_busy"),
                                  (("full", "probe_busy"), ("probe_busy",), "absent: probe_busy"),
                                  (("full", "probe_busy"), ("full",), "absent: full"),
                                  (("full",), ("full",), None)):
            with self.subTest(named=named, left=left):
                self.named, self.leave_out = named, left
                self.make()
                if want is None:  # no file of the run at all: the folder holds no run of the smoke
                    self.root.mkdir(parents=True)
                    code, out, err = self.run_smoke()
                    self.assertEqual((code, out), (2, ""))
                    self.assertIn("STOPPED: the folder of runs holds no cell file of plan c8-smoke", err)
                else:
                    code, out, err = self.run_smoke()
                    self.assertEqual((code, err), (1, ""), out)
                    self.assertLine(out, f"calls cell: {want}: fails")
                    self.assertLine(out, "smoke cell: 1 stop lines fail (calls cell): fails")
                self.tearDown(); self.setUp()

    def test_a_void_call_fails_the_report_and_is_named(self) -> None:
        for named in self.LISTS:
            with self.subTest(named=named):
                self.named, self.leave_out = named, ("full",)
                self.make()
                write_void(self.root, 2000, None, plan="c8-smoke", kind="smoke_full", name="oh_full_void",
                           smoke_calls=list(named))
                write_void(self.root, 2001, 0, name="oh_a_cell_of_the_test")  # of another plan: not the smoke's
                code, out, err = self.run_smoke()
                self.assertEqual((code, err), (1, ""))
                self.assertLine(out, "calls cell: void: full: fails")
                self.assertNotIn("oh_full_void", out)  # the call is named, not its folder
                self.tearDown(); self.setUp()

    def test_a_cell_file_that_is_marked_void_fails_the_report(self) -> None:
        self.make(full={"meta": {"void": 1, "void_because": "the swap was on"}})
        code, out, _ = self.run_smoke()
        self.assertEqual(code, 1)
        self.assertLine(out, "calls cell: void: full: fails")

    def test_a_void_probe_alone_of_each_tier_is_named_by_its_tier(self) -> None:
        self.leave_out = ("probe_alonea", "probe_aloneb")
        self.make()
        small = [spec(0, None, sessions=0)]
        small[0]["tier_bytes"] = 3 * 2 ** 30
        write_void(self.root, 2000, None, plan="c8-smoke", kind="smoke_probe_alone", name="oh_pa_void",
                   servers=[spec(0, None, sessions=0)])
        write_void(self.root, 2000, None, plan="c8-smoke", kind="smoke_probe_alone", name="oh_pb_void", servers=small)
        code, out, _ = self.run_smoke()
        self.assertEqual(code, 1)
        self.assertLine(out, "calls cell: void: probe_alonea, probe_aloneb: fails")

    def test_void_files_alone_give_a_report_that_fails(self) -> None:
        write_void(self.root, 2000, None, plan="c8-smoke", kind="smoke_full", name="oh_only_void",
                   smoke_calls=["full", "probe_busy"])
        code, out, err = self.run_smoke()
        self.assertEqual((code, err), (1, ""))
        self.assertLine(out, "calls cell: absent: probe_busy; void: full: fails")

    def test_a_file_with_no_list_or_two_lists_stop_the_report(self) -> None:
        self.make(full={"meta": {"smoke_calls": ABSENT}})
        code, out, err = self.run_smoke()
        self.assertEqual((code, out), (2, ""))
        self.assertRegex(err, r"^STOPPED: cell \S+ the cell file has no key smoke_calls\n$")
        self.tearDown(); self.setUp()
        self.make()
        write_void(self.root, 2000, None, plan="c8-smoke", kind="smoke_full", name="oh_void_no_list", smoke_calls=ABSENT)
        code, out, err = self.run_smoke()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("STOPPED: cell oh_void_no_list: the file has no key smoke_calls", err)
        self.tearDown(); self.setUp()
        self.make(full={"meta": {"smoke_calls": ["full", "probe_busy"]}})
        code, out, err = self.run_smoke()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("STOPPED: the files of the run hold two lists of calls: full, probe_busy in oh_x_s2000_c8_00_smoke_full, "
                      "and full, restart, probe_alonea, probe_aloneb, probe_busy in", err)

    def test_a_list_that_names_another_call_or_one_call_twice_stops_the_report(self) -> None:
        for bad in (["full", "probe_alone"], ["full", "full"], [], "full"):
            with self.subTest(bad=bad):
                self.named = ("full",)
                self.make(full={"meta": {"smoke_calls": bad}})
                code, out, err = self.run_smoke()
                self.assertEqual((code, out), (2, ""))
                self.assertIn("smoke_calls is a list of calls out of full, restart, probe_alonea, probe_aloneb, "
                              "probe_busy, each once", err)
                self.tearDown(); self.setUp()

    def test_a_cell_of_a_call_that_the_list_does_not_name_stops_the_report(self) -> None:
        self.named = ("full", "probe_busy")
        self.make()
        write_cell(self.root, 2000, None, [spec(0, None, sessions=0)], [], plan="c8-smoke", kind="smoke_restart",
                   harness=False, name="oh_restart", meta={"smoke_calls": ["full", "probe_busy"]})
        code, out, err = self.run_smoke()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("STOPPED: cell oh_restart: its call restart is not in the run's list of calls (full, probe_busy)", err)

    def test_a_call_that_is_in_the_folder_twice_stops_the_report(self) -> None:
        self.make()
        write_cell(self.root, 2000, None, [spec(0, None, sessions=0)], [], plan="c8-smoke", kind="smoke_probe_busy",
                   harness=False, probe=probe_rows(), name="oh_busy_again", meta={"smoke_calls": list(SMOKE_CALLS)})
        code, out, err = self.run_smoke()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("STOPPED: the call probe_busy is in the folder twice", err)

    def test_after_a_cut_the_second_pass_is_its_own_run_and_its_own_report(self) -> None:
        # The first run cuts the servers: its report says "cut" and passes on its calls. The second pass runs full and
        # probe_busy at 24 sessions for each server, into a folder of its own, and has its own report.
        self.make(full={"meta": {"cut_24": True}})
        code, out, _ = self.run_smoke()
        self.assertEqual(code, 0, out)
        self.assertLine(out, "t4_cut cell: cut")
        self.root, self.out = Path(self.tmp.name) / "second", Path(self.tmp.name) / "out2"
        self.named = ("full", "probe_busy")
        self.make(sessions=24)
        code, out, err = self.run_smoke()
        self.assertEqual((code, err), (0, ""), out)
        self.assertLine(out, "calls cell: full, probe_busy read and none void: holds")
        self.assertLine(out, "probe_busy cell: alone none ms, busy 105.0 ms, difference none%")  # no probe alone in it


class TestAStopNamesNoValue(Smoke):
    def test_a_sum_that_differs_names_the_server_and_the_column_only(self) -> None:
        self.make()
        folder = self.root / "E64" / "cells" / "oh_x_s2000_c8_00_smoke_full"
        for column, value in (("cached_tokens", "2913"), ("answered_calls", "99")):
            with (folder / "servers.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            rows[3][column] = value
            with (folder / "servers.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            code, out, err = self.run_smoke()
            self.assertEqual((code, out), (2, ""))
            self.assertRegex(err, rf"^STOPPED: cell \S+ s3: {column} of servers.csv differs from the sum of its rows of "
                                  r"calls.csv\n$")
            for digits in (value, str(N), str(N * CACHED)):
                self.assertNotIn(digits, err.replace("s2000", ""))

    def test_an_answered_call_with_no_usage_names_the_server_and_the_column_only(self) -> None:
        def no_usage(i: int) -> list[dict]:
            calls = server_calls(i)
            if i == 6:
                calls[4]["usage_prompt_tokens"] = ""
            return calls
        self.make(calls_fn=no_usage)
        code, out, err = self.run_smoke()
        self.assertEqual((code, out), (2, ""))
        self.assertRegex(err, r"^STOPPED: cell \S+ s6: usage_prompt_tokens of calls.csv is empty in an answered call\n$")

    def test_an_error_that_is_not_handled_prints_its_kind_and_no_trace(self) -> None:
        self.make()
        real = sm.build
        sm.build = lambda *a, **k: int("2913.5")  # a ValueError whose text holds the value
        try:
            code, out, err = self.run_smoke()
        finally:
            sm.build = real
        self.assertEqual((code, out), (3, ""))  # 3, as the test's reader gives: 2 is a stop on the run's files
        self.assertEqual(err, "STOPPED: an error that the report does not handle (ValueError); no report was written\n")
        self.assertFalse(self.out.exists())


class TestNoResultOfOneServerPrints(Smoke):
    def test_no_could_got_share_wait_ttft_or_answered_count_of_a_server(self) -> None:
        self.make()
        _, out, _ = self.run_smoke()
        could = (N + 1) * 496  # answered and open with a token
        numbers = [str(N), str(N + 1), str(N * CACHED), str(N * CACHED + 496), str(could), "777.7", "0.25", "0.2500",
                   "1000", "1,000", "5,200", "5,696", "6,944"]
        words = out.replace(":", " ").replace(", ", " ").split()
        for f in numbers:
            self.assertNotIn(f, words, f)
        for i in range(8):  # each server's own mean wait, (10 + i) / 5 s; the cell's is 2.70 s
            self.assertNotIn(f"{(10 + i) / 5:.2f} s", out)
        # A miss share of any server: (could - got + 256) divided by (could + 256), in its printed forms.
        share = (could - N * CACHED + 256) / (could + 256)
        for d in (2, 3, 4):
            self.assertNotIn(f"{share:.{d}f}", out)

    def test_a_failing_r_line_prints_its_two_values_and_nothing_else(self) -> None:
        self.make(counters_fn=lambda i: dict(counters(i), prefix_queries=(N + 2) * 1000 * 1.2))
        code, out, _ = self.run_smoke()
        self.assertEqual(code, 1)
        r_c = (N + 2) * 1000 * 1.2 / ((N + 1) * 4000)
        self.assertLine(out, f"r s0: {r_c:.4f} 0.2500: fails")

    def test_the_command_has_no_option_beyond_runs_and_out(self) -> None:
        self.make()
        for opt in ("--show", "--config", "--verbose", "--values"):
            with self.subTest(opt=opt), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                sm.main(["--runs", str(self.root), "--out", str(self.out), opt])


class TestEachLineFails(Smoke):
    def check(self, want: str, code: int = 1, **make) -> str:
        self.make(**make)
        got, out, err = self.run_smoke()
        self.assertEqual((got, err), (code, ""), out)
        self.assertLine(out, want)
        return out

    def test_policy(self) -> None:
        self.check("policy s3: lru_logged lru: fails", stats_fn=lambda i, r: dict(stats(i, r), mode="lru" if i == 3 else r))
        self.tearDown(); self.setUp()
        self.check("policy s4: ttl_hold ttl_hold 1.44: fails",
                   stats_fn=lambda i, r: dict(stats(i, r), **({"hold_reload_s_per_block": 1.44} if i == 4 else {})))
        self.tearDown(); self.setUp()
        self.make(stats_fn=lambda i, r: stats(i, r))
        (self.root / "E64" / "cells" / "oh_x_s2000_c8_00_smoke_full" / co.STATS_FILE.format(1)).unlink()
        _, out, _ = self.run_smoke()
        self.assertLine(out, "policy s1: lru_logged no stats file: fails")

    def test_a_corrected_order_that_does_not_load_is_no_stop_line(self) -> None:
        # Server 5 runs think_as_acting. Another mode, and no stats file: the line says so, and the exit code stays 0.
        out = self.check("corrected_order s5: does not load", code=0,
                         stats_fn=lambda i, r: dict(stats(i, r), mode="phase_eta_v1" if i == 5 else r))
        self.assertLine(out, "smoke cell: 0 stop lines fail: holds")
        self.assertEqual(self.lines(out, "policy s5"), [])
        self.tearDown(); self.setUp()
        self.make()
        (self.root / "E64" / "cells" / "oh_x_s2000_c8_00_smoke_full" / co.STATS_FILE.format(5)).unlink()
        code, out, _ = self.run_smoke()
        self.assertEqual(code, 0)
        self.assertLine(out, "corrected_order s5: does not load")
        self.assertEqual(self.lines(out, "stale_share s5"), [])  # no share to read, and no line for this server
        self.assertEqual(self.lines(out, "unknown_share s5"), [])
        self.assertLine(out, "smoke cell: 0 stop lines fail: holds")

    def test_a_corrected_order_that_ran_another_rule_has_no_share_lines(self) -> None:
        # Server 5 runs the corrected order, and its stats file shows another rule. Half of that file's evictions were
        # under a stale table, or the file lacks a count: neither moves the exit code, and the server has no share line.
        for more in ({"evicted_stale_table": 50}, {"evicted_unknown": 60}, {"evicted_unknown": ABSENT}):
            with self.subTest(more=str(more)):
                self.make(stats_fn=lambda i, r, more=more: {k: v for k, v in dict(
                    stats(i, r), **(dict(more, mode="phase_eta_v1") if i == 5 else {})).items() if v is not ABSENT})
                code, out, _ = self.run_smoke()
                self.assertEqual(code, 0, out)
                self.assertLine(out, "corrected_order s5: does not load")
                for key in ("stale_share", "unknown_share"):
                    self.assertEqual(self.lines(out, key), [f"{key} s{i}: holds" for i in (0, 2, 4, 6)])
                self.assertEqual(self.lines(out, "evicted"), [f"evicted s{i}: holds" for i in (0, 1, 2, 3, 4, 6, 7)])
                self.assertLine(out, "smoke cell: 0 stop lines fail: holds")
                self.tearDown(); self.setUp()
        # A corrected order that loaded keeps both lines, and a share above the bound fails.
        out = self.check("stale_share s5: fails",
                         stats_fn=lambda i, r: dict(stats(i, r), **({"evicted_stale_table": 50} if i == 5 else {})))
        self.assertLine(out, "corrected_order s5: loads")
        self.assertLine(out, "smoke cell: 1 stop lines fail (stale_share s5): fails")
        # Another server whose stats file shows another rule keeps its share lines: its policy line fails.
        self.tearDown(); self.setUp()
        out = self.check("policy s2: phase_eta_v1 lru: fails", stats_fn=lambda i, r: dict(
            stats(i, r), **({"mode": "lru", "evicted_stale_table": 50} if i == 2 else {})))
        self.assertLine(out, "stale_share s2: fails")

    def test_a_cell_with_no_corrected_order_says_not_planned(self) -> None:
        # Condition 5 then runs ttl_hold with a file tier: eight policy lines, and three file-tier folders.
        self.make(corrected="none")
        code, out, err = self.run_smoke()
        self.assertEqual((code, err), (0, ""), out)
        self.assertEqual(self.lines(out, "corrected_order"), ["corrected_order cell: not planned"])
        self.assertEqual(len(self.lines(out, "policy")), 8)
        self.assertLine(out, "policy s5: ttl_hold ttl_hold 0.0225: holds")
        self.assertLine(out, "disk cell: scaled 600.0 MiB: holds")  # 3 x 200 MiB x 3 / 3

    def test_24_sessions_and_another_large_tier_come_from_the_cell_file(self) -> None:
        self.make(sessions=24, large=8 * 2 ** 30)
        code, out, err = self.run_smoke()
        self.assertEqual((code, err), (0, ""), out)
        self.assertLine(out, "smoke cell: 0 stop lines fail: holds")

    def test_got_le_could(self) -> None:
        self.check("got_le_could s2: fails", counters_fn=lambda i: dict(counters(i), prefix_hits=10 ** 6 if i == 2
                                                                         else counters(i)["prefix_hits"]))

    def test_r_below_the_usage(self) -> None:
        out = self.check("r s5: 0.2353 0.2500: fails",
                         counters_fn=lambda i: dict(counters(i), prefix_queries=(N + 1) * 4000 * 0.2353 if i == 5
                                                    else counters(i)["prefix_queries"]))
        self.assertLine(out, "r s4: holds")

    def test_measure_lines_fail_and_pick_all_calls_with_exit_0(self) -> None:
        # The counters' hits grow well past the answered calls' cached tokens: the gap is above the open calls'
        # could plus 2%.
        out = self.check("measure_gap s1: fails", code=0,
                         counters_fn=lambda i: dict(counters(i), prefix_hits=N * CACHED + 1700 if i == 1
                                                    else counters(i)["prefix_hits"]))
        self.assertLine(out, "measure_sum s1: holds")
        self.assertLine(out, "tested_reading cell: all_calls")
        self.assertLine(out, "smoke cell: 0 stop lines fail: holds")

    def test_measure_sum_and_the_absent_field(self) -> None:
        self.check("measure_sum s0: fails", code=0,
                   counters_fn=lambda i: dict(counters(i), prefix_hits=N * CACHED - 1 if i == 0 else counters(i)["prefix_hits"]))
        self.tearDown(); self.setUp()

        def no_field(i: int) -> list[dict]:
            calls = server_calls(i)
            if i == 7:
                calls[0]["cached_tokens"] = ""
            return calls
        out = self.check("measure_sum s7: field absent: fails", code=0, calls_fn=no_field)
        self.assertLine(out, "measure_gap s7: field absent: fails")
        self.assertLine(out, "tested_reading cell: all_calls")

    def test_counters_grew(self) -> None:
        self.check("counters_grew s6: hits no, queries yes: fails",
                   counters_fn=lambda i: dict(counters(i), **({"prefix_hits": 0} if i == 6 else {})))

    def test_metrics_present(self) -> None:
        out = self.check("metrics_present s6: tier_read_mb: fails",
                         counters_fn=lambda i: dict(counters(i), **({"tier_read_mb": None} if i in (6, 0) else {})))
        self.assertLine(out, "metrics_present s0: holds")  # a server with no file tier needs no tier_ line

    def test_stale_share(self) -> None:
        # 6 of 100 evictions under a stale table: above 5%. The share itself does not print. 8 under an unknown
        # phase, so 2 of them not stale: that line holds.
        out = self.check("stale_share s2: fails", stats_fn=lambda i, r: dict(
            stats(i, r), **({"evicted_stale_table": 6, "evicted_unknown": 8} if i == 2 else {})))
        self.assertLine(out, "unknown_share s2: holds")

    def test_unknown_share(self) -> None:
        # Server 2: 7 of 100 evictions under an unknown phase, 1 of them stale, so 6% not stale: above 5%.
        # Server 4: 6 unknown, 1 of them stale: exactly 5%, which holds.
        out = self.check("unknown_share s2: fails", stats_fn=lambda i, r: dict(
            stats(i, r), **({"evicted_unknown": 7} if i == 2 else {"evicted_unknown": 6} if i == 4 else {})))
        self.assertLine(out, "stale_share s2: holds")
        self.assertLine(out, "unknown_share s4: holds")
        self.assertLine(out, "smoke cell: 1 stop lines fail (unknown_share s2): fails")
        self.tearDown(); self.setUp()
        # A server with no phase table: every eviction is under an unknown phase, and none under a stale table.
        self.check("unknown_share s6: fails", stats_fn=lambda i, r: dict(
            stats(i, r), **({"evicted_stale_table": 0, "evicted_unknown": 100} if i == 6 else {})))

    def test_a_stats_file_with_no_count_fails_both_share_lines(self) -> None:
        for key in ("evicted_stale_table", "evicted_unknown", "evictions"):
            with self.subTest(key=key):
                out = self.check("stale_share s0: fails",
                                 stats_fn=lambda i, r, key=key: {k: v for k, v in stats(i, r).items() if i != 0 or k != key})
                self.assertLine(out, "unknown_share s0: fails")
                self.assertLine(out, "stale_share s2: holds")
                # A file with no count of evictions has no eviction on record either.
                more = "evicted s0, " if key == "evictions" else ""
                self.assertLine(out, f"smoke cell: {3 if more else 2} stop lines fail ({more}stale_share s0, "
                                     "unknown_share s0): fails")
                self.tearDown(); self.setUp()

    def test_no_evictions_in_the_file_hold_both_share_lines(self) -> None:
        self.make(stats_fn=lambda i, r: dict(stats(i, r), evictions=0, evicted_stale_table=0, evicted_unknown=0))
        code, out, _ = self.run_smoke()
        self.assertEqual(code, 1, out)  # by the line evicted alone
        self.assertEqual(self.lines(out, "unknown_share"), [f"unknown_share s{i}: holds" for i in (0, 2, 4, 5, 6)])
        self.assertEqual(self.lines(out, "stale_share"), [f"stale_share s{i}: holds" for i in (0, 2, 4, 5, 6)])
        self.assertEqual(self.lines(out, "evicted"), [f"evicted s{i}: fails" for i in range(8)])
        self.assertLine(out, f"smoke cell: 8 stop lines fail ({', '.join(f'evicted s{i}' for i in range(8))}): fails")

    def test_evicted(self) -> None:
        # Server 3 runs lru_logged, which reads no table, and server 2 the committed order: 0 evictions on record.
        out = self.check("evicted s3: fails", stats_fn=lambda i, r: dict(
            stats(i, r), **({"evictions": 0, "evicted_stale_table": 0, "evicted_unknown": 0} if i in (2, 3) else {})))
        self.assertEqual(self.lines(out, "evicted"),
                         [f"evicted s{i}: {'fails' if i in (2, 3) else 'holds'}" for i in range(8)])
        self.assertLine(out, "stale_share s2: holds")  # the share lines keep their rule for 0 evictions
        self.assertLine(out, "unknown_share s2: holds")
        self.assertLine(out, "smoke cell: 2 stop lines fail (evicted s2, evicted s3): fails")
        self.tearDown(); self.setUp()
        # One eviction on record holds. A file with no count of evictions has none on record.
        out = self.check("evicted s1: fails", stats_fn=lambda i, r: {
            k: v for k, v in dict(stats(i, r), **({"evictions": 1} if i == 7 else {})).items() if i != 1 or k != "evictions"})
        self.assertLine(out, "evicted s7: holds")
        self.assertLine(out, "smoke cell: 1 stop lines fail (evicted s1): fails")

    def test_a_corrected_order_that_did_not_load_has_no_evicted_line(self) -> None:
        # Server 5 runs the corrected order. With another mode in its stats file and 0 evictions it has no line, and
        # the exit code stays 0. With no stats file the same.
        zero = {"evictions": 0, "evicted_stale_table": 0, "evicted_unknown": 0}
        out = self.check("corrected_order s5: does not load", code=0, stats_fn=lambda i, r: dict(
            stats(i, r), **(dict(zero, mode="phase_eta_v1") if i == 5 else {})))
        self.assertEqual(self.lines(out, "evicted"), [f"evicted s{i}: holds" for i in (0, 1, 2, 3, 4, 6, 7)])
        self.tearDown(); self.setUp()
        self.make()
        (self.root / "E64" / "cells" / "oh_x_s2000_c8_00_smoke_full" / co.STATS_FILE.format(5)).unlink()
        code, out, _ = self.run_smoke()
        self.assertEqual(code, 0)
        self.assertEqual(self.lines(out, "evicted"), [f"evicted s{i}: holds" for i in (0, 1, 2, 3, 4, 6, 7)])
        self.tearDown(); self.setUp()
        # A corrected order that loaded and has 0 evictions on record fails, like any other server.
        self.check("evicted s5: fails", stats_fn=lambda i, r: dict(stats(i, r), **(zero if i == 5 else {})))

    def test_lost_sessions(self) -> None:
        self.check("lost_sessions s3: 2: fails", full={"lost": {3: 2}})

    def test_token_unit(self) -> None:
        def big(i: int) -> list[dict]:
            return [dict(c, usage_prompt_tokens=1100) if c["state"] == "answered" and i == 1 else c for c in server_calls(i)]
        out = self.check("token_unit s1: fails", calls_fn=big,
                         counters_fn=lambda i: dict(counters(i), prefix_queries=(N * 1100 + 2000) if i == 1
                                                    else counters(i)["prefix_queries"]))
        # The failing server's own ratio, 1.1, prints nowhere. One value prints, over all eight servers:
        # (13 x 1,100 + 7 x 13 x 1,000) divided by (8 x 13 x 1,000).
        self.assertNotIn("1.1000", out)
        self.assertLine(out, "token_unit cell: 1.0125")
        self.assertEqual(self.lines(out, "token_unit")[0], "token_unit s0: holds")
        self.assertLine(out, "r_between_servers cell: 10.00%")  # r from the usage: 0.275 against 0.25, no server named

    def test_token_unit_with_no_fleet_file_call(self) -> None:
        self.make(full={"fleet": {"agents": []}})
        code, out, _ = self.run_smoke()
        self.assertEqual(code, 1)
        self.assertLine(out, "token_unit s0: fails")
        self.assertLine(out, "token_unit cell: none")

    def test_refused_prompts(self) -> None:
        def refused(i: int) -> list[dict]:
            calls = server_calls(i)
            if i == 2:
                calls.append(dict(call(f"a{i}", N + 2, i, state="failed"), error="HTTPError: HTTP Error 400: Bad Request"))
                calls.append(dict(call(f"a{i}", N + 3, i, state="failed"), error="URLError: timed out"))
            return calls
        out = self.check("refused_prompts cell: 1: fails", calls_fn=refused)
        self.assertEqual(self.lines(out, "refused_prompts")[1:], ["refused_prompts cell: 0: holds"] * 3)
        self.assertEqual(co.refused_prompts([{"error": "HTTPError: HTTP Error 400: Bad Request"}, {"error": ""},
                                             {"error": "HTTPError: HTTP Error 500: Internal Server Error"}, {}]), 1)

    def test_failed_calls_counts_every_failed_call_whatever_its_error(self) -> None:
        def failed(i: int) -> list[dict]:
            calls = server_calls(i)
            if i == 3:  # an error inside the stream of an answer: a failed call, and the session goes on
                calls.append(dict(call(f"a{i}", N + 2, i, state="failed"), error="no_usage"))
            if i == 6:
                calls.append(dict(call(f"a{i}", N + 2, i, state="failed"), error=""))
            return calls
        out = self.check("failed_calls cell: 2: fails", calls_fn=failed)
        self.assertLine(out, "refused_prompts cell: 0: holds")  # neither is a refused prompt
        self.assertLine(out, "smoke cell: 1 stop lines fail (failed_calls cell): fails")

    def test_late_end_is_the_largest_end_past_the_horizon_and_has_no_rule(self) -> None:
        def late(i: int) -> list[dict]:
            calls = server_calls(i)
            # The fleet starts 2.5 s after the run (the row's two stamps), and the horizon is 1,200 s after the fleet's
            # start. So an end_s of 1,215 s is 12.5 s past the horizon, and one of 1,205.5 s is 3 s past it.
            if i in (1, 4):
                calls[-1]["end_s"] = "1215.0000" if i == 1 else "1205.5000"
            return calls
        out = self.check("late_end cell: 12.5 s", code=0, calls_fn=late)
        self.assertEqual(self.lines(out, "late_end"), ["late_end cell: 12.5 s"])  # one line, no server named
        self.assertLine(out, "smoke cell: 0 stop lines fail: holds")
        self.tearDown(); self.setUp()
        # With no gap between the two starts the same ends are 2.5 s later against the horizon.
        self.check("late_end cell: 15.0 s", code=0, calls_fn=late, full={"row": {"t0_mono_ms": 50000.0}})
        self.tearDown(); self.setUp()
        # An end inside the gap is not late: 1,202 s on the run's clock is 0.5 s before the horizon.
        self.check("late_end cell: 0.0 s", code=0,
                   calls_fn=lambda i: [dict(c, end_s="1202.0000") for c in server_calls(i)])
        # A horizon or a stamp that is absent, and a stamp of 0, which the harness writes when it has none.
        for missing in ({"row": {"horizon_ms": ""}}, {"row": {"t0_mono_ms": ""}}, {"row": {"run_start_mono_ms": ""}},
                        {"row": {"t0_mono_ms": 0.0}}, {"row": {"run_start_mono_ms": 0.0}},
                        {"row": {"t0_mono_ms": 0.0, "run_start_mono_ms": 0.0}}):
            self.tearDown(); self.setUp()
            self.check("late_end cell: not read", code=0, calls_fn=late, full=missing)

    def test_late_end_takes_the_horizon_from_the_result_row(self) -> None:
        def late(i: int) -> list[dict]:
            calls = server_calls(i)
            if i == 1:
                calls[-1]["end_s"] = "1215.0000"
            return calls
        # The row's horizon is 1,210 s and the cell file's 1,200 s: 1,215 s, less the gap of 2.5 s, is 2.5 s past the
        # row's horizon, and would be 12.5 s past the cell file's.
        self.check("late_end cell: 2.5 s", code=0, calls_fn=late, full={"row": {"horizon_ms": 1210000.0}})
        self.tearDown(); self.setUp()
        # The cell file's horizon is not read: with none there the line is the same.
        self.check("late_end cell: 12.5 s", code=0, calls_fn=late, full={"meta": {"horizon_s": None}})

    def test_a_refused_probe_step(self) -> None:
        self.make()
        rows = probe_rows()
        rows[0].update(ok=0, error="HTTPError: HTTP Error 400: Bad Request")
        folder = self.root / "E64" / "cells" / "oh_x_s2000_c8_00_smoke_probe_alone"
        with (folder / "probe.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        code, out, _ = self.run_smoke()
        self.assertEqual(code, 1)
        self.assertEqual(self.lines(out, "refused_prompts"), ["refused_prompts cell: 0: holds",
                                                               "refused_prompts cell: 1: fails",
                                                               "refused_prompts cell: 0: holds",
                                                               "refused_prompts cell: 0: holds"])

    def test_one_call_in_200_with_no_cached_tokens_keeps_the_common_calls(self) -> None:
        def calls(i: int) -> list[dict]:
            out = server_calls(i, 200 if i == 7 else N)
            if i == 7:
                out[5]["cached_tokens"] = ""
            return out
        self.make(calls_fn=calls, counters_fn=lambda i: counters(i, 200 if i == 7 else N))
        code, out, _ = self.run_smoke()
        self.assertEqual(code, 0, out)
        self.assertLine(out, "measure_sum s7: holds")
        self.assertLine(out, "measure_gap s7: holds")
        self.assertLine(out, "tested_reading cell: common_calls")
        self.assertLine(out, "cached_field cell: 1 answered calls with no count")

    def test_empty_folders(self) -> None:
        def h(servers: list[dict]) -> list[dict]:
            rows = host(servers)
            rows[1]["kv_dir_mb_s2"] = 3.0
            return rows
        out = self.check("empty_folders s2: fails", host_fn=h)  # the folder's peak, 3.0 MiB, does not print
        self.assertNotIn("3.0 MiB", out)

    def test_start(self) -> None:
        self.check("start cell: start_s 900.0, ready_s 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, "
                   "stop_s 20.0, empty_s 30.0: fails", full={"meta": {"start_s": 900.0}})

    def test_memory(self) -> None:
        for field_, value in (("guest_rss_max_mb", 612.0), ("mem_available_mb", 16383.0)):
            with self.subTest(field=field_):
                def h(servers: list[dict], f=field_, v=value) -> list[dict]:
                    rows = host(servers)
                    rows[2][f] = v
                    return rows
                self.make(host_fn=h)
                code, out, _ = self.run_smoke()
                self.assertEqual(code, 1)
                self.assertTrue(self.lines(out, "memory")[0].endswith(": fails"))
                self.tearDown(); self.setUp()

    def test_memory_fails_on_a_swap_out(self) -> None:
        for delta, shown in ((1, "1"), (None, "not read")):  # a growth above 0, and a growth that was not read
            with self.subTest(delta=delta):
                self.check("memory cell: largest guest 502.0 MiB, lowest available 20,000.0 MiB, shm peak 100,002.0 of "
                           f"200,000.0 MiB, largest server peak 3,009.0 MiB, pswpout_delta {shown}, oom_kill_delta 0: fails",
                           full={"meta": {"pswpout_delta": delta}})
                self.tearDown(); self.setUp()

    def test_memory_fails_when_the_growth_of_the_oom_kills_was_not_read(self) -> None:
        head = ("memory cell: largest guest 502.0 MiB, lowest available 20,000.0 MiB, shm peak 100,002.0 of "
                "200,000.0 MiB, largest server peak 3,009.0 MiB, pswpout_delta 0, oom_kill_delta ")
        # The cell file holds a null, has no such key, or holds a text: the line says which reading is missing.
        for delta in (None, ABSENT, ""):
            with self.subTest(delta=str(delta)):
                out = self.check(head + "not read: fails", full={"meta": {"oom_kill_delta": delta}})
                self.assertLine(out, "smoke cell: 1 stop lines fail (memory cell): fails")
                self.tearDown(); self.setUp()
        # Both readings missing: the line names both.
        self.check(head.replace("pswpout_delta 0", "pswpout_delta not read") + "not read: fails",
                   full={"meta": {"pswpout_delta": None, "oom_kill_delta": None}})
        self.tearDown(); self.setUp()
        # A growth of 0 holds the line.
        self.check(head + "0: holds", code=0)

    def test_memory_fails_on_an_oom_kill(self) -> None:
        head = ("memory cell: largest guest 502.0 MiB, lowest available 20,000.0 MiB, shm peak 100,002.0 of "
                "200,000.0 MiB, largest server peak 3,009.0 MiB, pswpout_delta 0, oom_kill_delta ")
        # A growth above 0 fails the line, as for the swap-out: the line never says "holds" beside a kill.
        for delta in (1, 3):
            with self.subTest(delta=delta):
                out = self.check(f"{head}{delta}: fails", full={"meta": {"oom_kill_delta": delta}})
                self.assertLine(out, "smoke cell: 1 stop lines fail (memory cell): fails")
                self.tearDown(); self.setUp()
        out = self.check(head + "0: holds", code=0, full={"meta": {"oom_kill_delta": 0}})
        self.assertLine(out, "smoke cell: 0 stop lines fail: holds")

    def test_disk(self) -> None:
        def h(servers: list[dict]) -> list[dict]:
            rows = host(servers)
            rows[2]["kv_dir_mb_s6"] = 1143 * 1024 * 2 / 3 + 1.0  # with s7's 200: scaled above 1,143 GiB
            return rows
        self.make(host_fn=h)
        code, out, _ = self.run_smoke()
        self.assertEqual(code, 1)
        # One sum over the file-tier folders and no folder's own size: (780,289 + 200) x 3 / 2.
        self.assertEqual(self.lines(out, "disk"), ["disk cell: scaled 1,170,733.5 MiB: fails"])
        self.assertNotIn("780,289", out)
        for meta in ({"kv_gc_on": 1}, {"kv_gc_files_deleted": 2}):  # the collector ran: the line fails on that alone
            self.tearDown(); self.setUp()
            self.check("disk cell: scaled 600.0 MiB: fails", full={"meta": meta})

    def test_t4_cut_is_read_from_the_cell_file(self) -> None:
        self.check("t4_cut cell: cut", code=0, full={"meta": {"cut_24": True}})  # a print, no rule
        self.tearDown(); self.setUp()
        self.check("t4_cut cell: not in the cell file", code=0, full={"meta": {"cut_24": None}})

    def test_swap(self) -> None:
        self.check("swap cell: 4096: fails", full={"meta": {"swap_total_mb": 4096}})
        self.tearDown(); self.setUp()
        self.check("swap cell: absent: fails", full={"meta": {"swap_total_mb": None}})

    def test_probe_and_gpu_block(self) -> None:
        out = self.check("probe step1: gpu_hit 50.0 ms, agrees no: fails", alone={"gpu_cached": 700})
        self.assertLine(out, "gpu_block step1: fails")  # 700 is not a multiple of 16
        self.tearDown(); self.setUp()
        out = self.check("gpu_block step1: fails", alone={"gpu_cached": 1000})  # the whole prompt, but not in blocks
        self.assertLine(out, "probe step1: gpu_hit 50.0 ms, agrees yes: holds")

    def test_probe_ratio_and_busy(self) -> None:
        self.check("probe_ratio cell: 1.90: fails", alone={"cpu_ms": 400.0 / 1.9})
        self.tearDown(); self.setUp()
        self.check("probe_busy cell: alone 100.0 ms, busy 112.0 ms, difference 12.0%, differs by 10% or more", code=0,
                   busy_ms=112.0)

    def test_a_file_that_cannot_be_read_gives_exit_2(self) -> None:
        self.make()
        (self.root / "E64" / "cells" / "oh_x_s2000_c8_00_smoke_full" / "servers.csv").write_text("x", encoding="utf-8")
        code, out, err = self.run_smoke()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("STOPPED", err)


if __name__ == "__main__":
    unittest.main()
