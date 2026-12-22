"""Test C in the fleet harness: one replay with eight stand-in servers, end to end, and its refusals.

A run of test C gives each session of the fleet file to one of up to eight servers, writes one
phase table for each server, and writes calls.csv, servers.csv and metrics.csv beside its row.
Each stand-in is a child process on its own
loopback port and serves only its own sessions (a fleet file of its sessions), so a session sent
to another server is refused there. The sandbox side is the tests' stub coordinator; the clock,
the HTTP client and the phase tables are real.
"""

from __future__ import annotations

import copy
import json
import statistics
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import harness_fleet_stubs as stubs
from copack_agents.phase_shm import PhaseMapSHM
from fleet_llm_standin_support import REAL_NAMES, Server, fresh_harness, make_fleet, write_fleet
from harness_fleet_stubs import read_csv_rows

C8_ARGS = ["--mode", "delta", "--evict", "per_server", "--sched", "fcfs", "--no-io-gate", "--admit-order", "fifo",
           "--kv-gc", "off"]
# Sessions of each server, in the file's order: 2 each for servers 0 to 5, 4 for server 6, none for server 7.
SESSIONS = (2, 2, 2, 2, 2, 2, 4, 0)
RULES = ("phase_eta_v1", "lru_logged", "phase_eta_v1", "lru_logged", "ttl_hold", "ttl_hold", "phase_eta_v1",
         "lru_logged")
# The condition of each server. None is its server's index, as in a cell whose conditions are drawn.
CONDITIONS = (5, 0, 3, 6, 1, 4, 7, 2)
HORIZON_MS = 4000.0
FAILED_AGENT, OPEN_TOKEN_AGENT, OPEN_NO_TOKEN_AGENT = "s0002", "s0012", "s0013"
# A session of server 2 whose call 1 ends with an error after its usage chunk arrived, and a session of
# server 3 whose first sandbox command fails, so the session is lost before its call 1.
USAGE_ERROR_AGENT, LOST_AGENT = "s0004", "s0007"
METRICS_READ_S = 0.1   # each read of /metrics at the run's start and end is made this slow
SLOW_SAMPLE_S = 0.3    # each sample read of server 6 is made this slow: longer than the period
SAMPLE_PERIOD_S = 0.2


def c8_fleet() -> dict[str, Any]:
    """16 sessions of 3 calls; the last call of two sessions of server 6 is still open at the horizon.

    The file gives those two calls a time of 0.2 s, far under the horizon. Their servers answer
    much later (server_fleets), as a busy server does.
    """
    fleet = make_fleet(16, calls=3, seed=64)
    fleet["scaling"]["horizon_ms"] = HORIZON_MS
    by_id = {a["agent_id"]: a for a in fleet["agents"]}
    for aid in (OPEN_TOKEN_AGENT, OPEN_NO_TOKEN_AGENT):
        last = by_id[aid]["calls"][-1]
        last["llm_ms"] = 200.0
        last.pop("llm_ttft_ms", None)
    return fleet


def server_fleets(fleet: dict[str, Any]) -> list[dict[str, Any]]:
    """One fleet file for each stand-in: its own sessions only. Server 1 differs in one call, so that call is refused."""
    out, pos = [], 0
    for i, n in enumerate(SESSIONS):
        mine = copy.deepcopy(fleet)
        mine["agents"] = mine["agents"][pos: pos + n]
        pos += n
        if not mine["agents"]:  # a stand-in needs one agent; nobody calls this one
            mine["agents"] = [dict(copy.deepcopy(fleet["agents"][0]), agent_id=f"idle{i}")]
        for a in mine["agents"]:
            if a["agent_id"] == FAILED_AGENT:
                a["calls"][1]["output_tokens"] += 1  # the harness asks for the file's count: 409 call_mismatch
            if a["agent_id"] == OPEN_TOKEN_AGENT:
                a["calls"][-1].update(llm_ms=30000.0, llm_ttft_ms=60.0)  # a first token, then nothing by the horizon
            if a["agent_id"] == OPEN_NO_TOKEN_AGENT:
                a["calls"][-1]["llm_ms"] = 30000.0                       # no token by the horizon
        out.append(mine)
    return out


def servers_doc(urls: list[str], tmp: Path) -> dict[str, Any]:
    servers = []
    for i, url in enumerate(urls):
        port = int(url.rsplit(":", 1)[1])
        servers.append({
            "server": i, "gpu": i, "port": port, "base_url": url, "condition": CONDITIONS[i], "rule": RULES[i],
            "tier_bytes": 3221225472 if i < 2 else 17179869184, "file_tier": int(i >= 6), "sessions": SESSIONS[i],
            "kv_dir": str(tmp / "kv" / f"s{i}"), "phase_shm": str(tmp / "shm" / f"t{i}.shm"),
            "server_log": str(tmp / "logs" / f"s{i}.log"), "stats_file": str(tmp / "logs" / f"st{i}.json"),
        })
    return {"schema": "copack-c8-servers/1", "servers": servers}


def run_c8(harness: Any, tmp: Path, argv: list[str], env: dict[str, str] | None = None,
           slow_sample_url: str = "") -> dict[str, Any]:
    """main() on the stub coordinator, with the real clock, HTTP client, scrapes and phase tables.

    Three things are added around the real parts. Each read of /metrics at the run's start and end
    takes METRICS_READ_S longer, so the run's start and the fleet's start are far apart. Each sample
    read of `slow_sample_url` takes SLOW_SAMPLE_S longer. The call 1 of USAGE_ERROR_AGENT raises after
    its whole answer arrived, and the first sandbox command of LOST_AGENT answers not ok.
    The result has `sent`: (agent, call) -> time.monotonic() just before the call was handed to the client.
    """
    real = {name: getattr(harness, name) for name in REAL_NAMES}
    sample_s, real_scrape = harness.C8_SAMPLE_S, harness.scrape_c8_metrics
    sent: dict[tuple[str, int], float] = {}
    lock = threading.Lock()

    def stream(**kwargs: Any) -> Any:
        with lock:
            key = (kwargs["agent_id"], sum(1 for a, _k in sent if a == kwargs["agent_id"]))
            sent[key] = time.monotonic()
        out = real["stream_completion_with_usage"](**kwargs)
        if key == (USAGE_ERROR_AGENT, 1):
            raise ConnectionResetError("the connection broke after the usage chunk")
        return out

    def scrape(base_url: str, wanted: Any) -> Any:
        if wanted is harness.C8_METRIC_LINES:
            time.sleep(METRICS_READ_S)
        elif base_url == slow_sample_url:
            time.sleep(SLOW_SAMPLE_S)
        return real_scrape(base_url, wanted)

    def setup(rec: Any) -> None:
        for name in REAL_NAMES:
            setattr(harness, name, real[name])
        harness.stream_completion_with_usage = stream
        harness.scrape_c8_metrics = scrape
        harness.PhaseMapSHM = PhaseMapSHM
        harness.C8_SAMPLE_S = SAMPLE_PERIOD_S
        fake_rpc = harness.unix_json_rpc

        def rpc(sock_path: Any, payload: dict[str, Any], timeout_s: float = 90.0) -> dict[str, Any]:
            if str(sock_path).endswith(LOST_AGENT):
                return {"ok": False, "error": "the sandbox command was made to fail"}
            return fake_rpc(sock_path, payload, timeout_s)

        harness.unix_json_rpc = rpc

    try:
        result = stubs.run_main(harness, tmp, argv, env, setup=setup)
    finally:
        harness.C8_SAMPLE_S, harness.scrape_c8_metrics = sample_s, real_scrape
        for name in REAL_NAMES:
            setattr(harness, name, real[name])
    result["sent"] = sent
    return result


def table_of(table_path: str) -> Any:
    """What one phase table holds: its agents and the averages of its header."""
    table = PhaseMapSHM(table_path, create=False)
    try:
        snap = table.read_if_changed(force=True)
    finally:
        table.close()
    assert snap is not None
    return snap


class TestOneReplayOnEightServers(unittest.TestCase):
    """One C replay, end to end. The checks share the one run (it takes about HORIZON_MS)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.td = tempfile.TemporaryDirectory(prefix="c8h_")
        tmp = Path(cls.td.name)
        cls.tmp = tmp
        cls.harness = fresh_harness()
        fleet = c8_fleet()
        cls.fleet = fleet
        fleet_p = write_fleet(tmp / "fleet.json", fleet)
        cls.standins: list[Server] = []
        for i, mine in enumerate(server_fleets(fleet)):
            # Servers 0 to 3 give cached_tokens. The odd servers count on /metrics; server 0 prints zeros.
            extra = (("--cached-tokens",) if i < 4 else ()) + (("--metrics-counters",) if i % 2 == 1 else ())
            cls.standins.append(Server(write_fleet(tmp / f"fleet_s{i}.json", mine), tmp / f"standin_s{i}.jsonl",
                                       extra=extra))
        cls.doc = servers_doc([s.url for s in cls.standins], tmp)
        servers_p = tmp / "c8_servers.json"
        servers_p.write_text(json.dumps(cls.doc), encoding="utf-8")
        cls.result = run_c8(cls.harness, tmp, C8_ARGS + [
            "--fleet-file", str(fleet_p), "--c8-servers", str(servers_p), "--wake-limit-s", "30",
            "--base-url", cls.standins[0].url,
        ], slow_sample_url=cls.standins[6].url)
        out = cls.result["out_csv"].parent
        cls.calls = read_csv_rows(out / "calls.csv") if (out / "calls.csv").exists() else []
        cls.server_rows = read_csv_rows(out / "servers.csv") if (out / "servers.csv").exists() else []
        cls.samples = read_csv_rows(out / "metrics.csv") if (out / "metrics.csv").exists() else []
        cls.rows = read_csv_rows(cls.result["out_csv"]) if cls.result["out_csv"].exists() else []
        cls.metrics_after = [s.get("/metrics")[2].decode() for s in cls.standins]
        cls.stats = [s.stats() for s in cls.standins]
        for s in cls.standins:
            s.stop()

    @classmethod
    def tearDownClass(cls) -> None:
        for s in cls.standins:
            s.stop()
        cls.td.cleanup()

    def expected_server(self) -> dict[str, int]:
        ids = [a["agent_id"] for a in self.fleet["agents"]]
        out, pos = {}, 0
        for i, n in enumerate(SESSIONS):
            for aid in ids[pos: pos + n]:
                out[aid] = i
            pos += n
        return out

    def test_the_run_wrote_its_row_and_the_three_files(self) -> None:
        # Two calls end with an error and fail their sessions' threads, so the row says harness_error
        # and the exit code is 1. The lost session is a counted loss, not an error.
        self.assertEqual(self.result["rc"], 1, self.result["stderr"][-800:])
        self.assertIsNone(self.result["error"])
        self.assertEqual(len(self.rows), 1)
        row = self.rows[0]
        self.assertEqual((row["evict"], row["sched"], row["end_cause"]), ("per_server", "fcfs", "harness_error"))
        self.assertEqual(row["session_errors_real"], "2")
        self.assertEqual(row["session_errors_standin"], "0")
        self.assertEqual(row["lost_sessions"], "1")
        self.assertEqual(row["server"], "llm_standin")
        # The row has the header of an E1 run, and no column of its own.
        cols = self.harness.result_columns(
            self.harness.coordinator_column_names(stubs.FakeCoordinator), e1=True)
        self.assertEqual(list(self.rows[0]), list(cols))
        # One table of eight holds no agent (server 7 has no session).
        self.assertEqual(row["phase_table_published"], "0")
        self.assertFalse((self.result["out_csv"].parent / "requests.csv").exists())

    def test_each_session_goes_to_its_server(self) -> None:
        want = self.expected_server()
        self.assertEqual({r["agent_id"]: int(r["server"]) for r in self.calls}, want)
        # Each stand-in knows only its own sessions: the one refusal is the planned one, on server 1.
        refused = [sum(st["errors"].values()) for st in self.stats]
        self.assertEqual(refused, [0, 1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(self.stats[1]["errors"], {"call_mismatch": 1})
        served = [st["calls_served"] for st in self.stats]
        answered = [sum(1 for r in self.calls if int(r["server"]) == i and r["state"] == "answered") for i in range(8)]
        answered[2] += 1  # server 2 served the call that broke after its usage chunk
        self.assertEqual(served, answered)

    def test_a_calls_condition_is_its_servers_condition_not_its_index(self) -> None:
        self.assertTrue(all(c != i for i, c in enumerate(CONDITIONS)))
        self.assertTrue(self.calls)
        for r in self.calls:
            self.assertEqual(r["condition"], str(CONDITIONS[int(r["server"])]), r["agent_id"])

    def test_each_server_has_its_own_phase_table(self) -> None:
        want = self.expected_server()
        for s in self.doc["servers"]:
            mine = {aid for aid, i in want.items() if i == s["server"]}
            self.assertEqual(set(table_of(s["phase_shm"]).agents), mine, s["server"])
        self.assertFalse((self.tmp / "phases.shm").exists(), "a C run writes no table of its own")

    def test_each_table_holds_its_own_servers_averages(self) -> None:
        for s in self.doc["servers"]:
            i = s["server"]
            snap = table_of(s["phase_shm"])
            self.assertEqual(snap.active_set_cap, SESSIONS[i], i)
            if SESSIONS[i]:
                # Its sessions' first-token times moved the server's queue-wait average off its start value.
                self.assertLess(snap.queue_wait_ewma_s, 1.0, i)
            else:
                # No session, so no first-token time: the start value, not another server's average.
                self.assertEqual(snap.queue_wait_ewma_s, 1.0, i)

    def test_a_call_open_at_the_horizon_is_open_whatever_time_the_file_gives_it(self) -> None:
        # The file gives the two open calls 0.2 s. In a run of test C no answer is due by the file's
        # time, so the two calls are open turns and no session error.
        by_id = {a["agent_id"]: a for a in self.fleet["agents"]}
        for aid in (OPEN_TOKEN_AGENT, OPEN_NO_TOKEN_AGENT):
            self.assertLess(by_id[aid]["calls"][-1]["llm_ms"], HORIZON_MS / 4)
        row = self.rows[0]
        self.assertEqual(row["open_turns"], "2")
        self.assertEqual((row["end_cause"], row["session_errors_real"]), ("harness_error", "2"))
        state = {(r["agent_id"], int(r["call"])): r["state"] for r in self.calls}
        self.assertEqual((state[(OPEN_TOKEN_AGENT, 2)], state[(OPEN_NO_TOKEN_AGENT, 2)]), ("open_token", "open_no_token"))

    def test_a_lost_session_is_counted_for_its_server(self) -> None:
        lost_server = self.expected_server()[LOST_AGENT]
        self.assertEqual(lost_server, 3)
        self.assertEqual([int(r["lost_sessions"]) for r in self.server_rows], [int(i == lost_server) for i in range(8)])
        # The lost session sent its first call only; its two other calls were not sent.
        self.assertEqual([int(r["call"]) for r in self.calls if r["agent_id"] == LOST_AGENT], [0])
        self.assertEqual(int(self.server_rows[lost_server]["unstarted_calls"]), 2)

    def test_the_times_count_from_the_runs_start_stamp(self) -> None:
        # The row's run_start_mono_ms is the zero of submit_s: stamp + submit_s is the moment the call was sent.
        # The eight slow first reads put the fleet's start 0.8 s after the run's start, so another zero shows.
        zero_s = float(self.rows[0]["run_start_mono_ms"]) / 1000.0
        self.assertGreaterEqual(len(self.calls), 40)
        for r in self.calls:
            sent_at = self.result["sent"][(r["agent_id"], int(r["call"]))]
            self.assertAlmostEqual(zero_s + float(r["submit_s"]), sent_at, delta=0.3, msg=r["agent_id"])
        starts = [float(r["metrics_start_s"]) for r in self.server_rows]
        self.assertLess(starts[0], 0.3)
        for a, b in zip(starts, starts[1:]):
            self.assertGreaterEqual(b - a, METRICS_READ_S - 0.02)
        # The horizon counts from the fleet's start, and end_s from the run's start. The row holds both
        # stamps, so the time of a cut call's end past the horizon is end_s less their gap less the horizon.
        gap_s = (float(self.rows[0]["t0_mono_ms"]) - float(self.rows[0]["run_start_mono_ms"])) / 1000.0
        self.assertGreaterEqual(gap_s, 8 * METRICS_READ_S - 0.02)
        cut = [r for r in self.calls if r["state"] in ("open_token", "open_no_token")]
        self.assertEqual(len(cut), 2)
        for r in cut:
            late_s = float(r["end_s"]) - gap_s - HORIZON_MS / 1000.0
            self.assertGreaterEqual(late_s, -0.01)
            self.assertLess(late_s, 1.0)
        for r in self.calls:
            self.assertGreaterEqual(float(r["submit_s"]), gap_s - 0.01)

    def test_the_rows_kv_counters_are_the_sum_over_the_servers(self) -> None:
        # Server 0 prints zeros, and the odd servers count each served call's prompt and cached tokens.
        calls = {(a["agent_id"], k): c for a in self.fleet["agents"] for k, c in enumerate(a["calls"])}
        served = [calls[(r["agent_id"], int(r["call"]))] for r in self.calls
                  if int(r["server"]) % 2 == 1 and r["state"] == "answered"]
        queries, hits = sum(c["prompt_tokens"] for c in served), sum(c["cached_tokens"] for c in served)
        self.assertGreater(hits, 0)
        self.assertEqual(float(self.rows[0]["vllm_gpu_kv_hit_pct"]), round(100.0 * hits / queries, 1))

    def test_the_four_states(self) -> None:
        state = {(r["agent_id"], int(r["call"])): r for r in self.calls}
        self.assertEqual(state[(FAILED_AGENT, 1)]["state"], "failed")
        self.assertIn("HTTPError", state[(FAILED_AGENT, 1)]["error"])
        self.assertNotIn((FAILED_AGENT, 2), state, "the failed session sends no later call")
        tok, notok = state[(OPEN_TOKEN_AGENT, 2)], state[(OPEN_NO_TOKEN_AGENT, 2)]
        self.assertEqual((tok["state"], tok["error"]), ("open_token", ""))
        self.assertNotEqual(tok["ttft_ms"], "")
        self.assertEqual((notok["state"], notok["error"], notok["ttft_ms"], notok["gen_tokens"]),
                         ("open_no_token", "", "", "0"))
        for r in (tok, notok, state[(FAILED_AGENT, 1)]):
            self.assertEqual((r["usage_prompt_tokens"], r["cached_tokens"]), ("", ""))
        special = ((FAILED_AGENT, 1), (OPEN_TOKEN_AGENT, 2), (OPEN_NO_TOKEN_AGENT, 2), (USAGE_ERROR_AGENT, 1))
        others = [r for k, r in state.items() if k not in special]
        # 48 calls in the file, less one after each of the two failed calls and the lost session's two.
        self.assertEqual(len(others), 16 * 3 - 4 - len(special))
        self.assertEqual({r["state"] for r in others}, {"answered"})
        # The cut calls end at the horizon, after it.
        self.assertGreaterEqual(float(notok["end_s"]) - float(notok["submit_s"]), 0.0)

    def test_a_call_that_is_not_answered_has_no_counts(self) -> None:
        # The whole answer of this call arrived, usage chunk and all, and then the call ended with an
        # error. It is failed, and a failed call's row holds no count of the server.
        r = {(c["agent_id"], int(c["call"])): c for c in self.calls}[(USAGE_ERROR_AGENT, 1)]
        want = {a["agent_id"]: a for a in self.fleet["agents"]}[USAGE_ERROR_AGENT]["calls"][1]
        self.assertEqual(r["state"], "failed")
        self.assertIn("ConnectionResetError", r["error"])
        self.assertEqual(int(r["gen_tokens"]), want["output_tokens"], "the tokens that came are counted")
        self.assertNotEqual(r["ttft_ms"], "")
        self.assertEqual((r["usage_prompt_tokens"], r["cached_tokens"]), ("", ""))
        self.assertNotIn((USAGE_ERROR_AGENT, 2), {(c["agent_id"], int(c["call"])) for c in self.calls})

    def test_usage_as_the_server_gave_it_and_an_absent_field_is_empty(self) -> None:
        calls = {(a["agent_id"], k): c for a in self.fleet["agents"] for k, c in enumerate(a["calls"])}
        for r in self.calls:
            if r["state"] != "answered":
                continue
            c = calls[(r["agent_id"], int(r["call"]))]
            self.assertEqual(int(r["usage_prompt_tokens"]), c["prompt_tokens"])
            if int(r["server"]) < 4:  # these stand-ins give cached_tokens
                self.assertEqual(int(r["cached_tokens"]), c["cached_tokens"])
            else:
                self.assertEqual(r["cached_tokens"], "", "an absent field is not 0")
            self.assertEqual(int(r["gen_tokens"]), c["output_tokens"])
            self.assertEqual(int(r["prefix_chars"]), int(c["cached_tokens"] * 4.0))
            self.assertEqual(int(r["prompt_chars"]), int(c["prompt_tokens"] * 4.0))

    def test_every_column_of_the_three_files(self) -> None:
        h = self.harness
        out = self.result["out_csv"].parent
        for name, cols in (("calls.csv", h.C8_CALL_COLUMNS), ("servers.csv", h.C8_SERVER_COLUMNS),
                           ("metrics.csv", h.C8_METRICS_COLUMNS)):
            with (out / name).open(encoding="utf-8") as f:
                self.assertEqual(f.readline().strip().split(","), list(cols), name)
        self.assertIn("open_no_token_prompt_chars", h.C8_SERVER_COLUMNS)  # of the calls cut before a token
        run_id = self.rows[0]["run_id"]
        for rows, schema in ((self.calls, "copack-c8-calls/1"), (self.server_rows, "copack-c8-server-rows/1"),
                             (self.samples, "copack-c8-metrics/1")):
            self.assertTrue(rows)
            self.assertEqual({(r["schema"], r["run_id"]) for r in rows}, {(schema, run_id)})

    def test_the_servers_rows_add_up_to_the_calls(self) -> None:
        self.assertEqual([int(r["server"]) for r in self.server_rows], list(range(8)))
        for r in self.server_rows:
            i = int(r["server"])
            mine = [c for c in self.calls if int(c["server"]) == i]

            def of(state: str) -> list[dict[str, str]]:
                return [c for c in mine if c["state"] == state]

            def total(rows: list[dict[str, str]], col: str) -> int:
                return sum(int(c[col]) for c in rows if c[col] != "")

            ans = of("answered")
            want = {
                "sessions": SESSIONS[i], "lost_sessions": int(i == 3), "sent_calls": len(mine),
                "unstarted_calls": 3 * SESSIONS[i] - len(mine),
                "answered_calls": len(ans), "answered_prefix_chars": total(ans, "prefix_chars"),
                "answered_prompt_chars": total(ans, "prompt_chars"),
                "usage_calls": sum(1 for c in ans if c["usage_prompt_tokens"] != ""),
                "usage_prompt_tokens": total(ans, "usage_prompt_tokens"),
                "cached_calls": sum(1 for c in ans if c["cached_tokens"] != ""),
                "cached_tokens": total(ans, "cached_tokens"),
                "open_token_calls": len(of("open_token")),
                "open_token_prefix_chars": total(of("open_token"), "prefix_chars"),
                "open_token_prompt_chars": total(of("open_token"), "prompt_chars"),
                "open_no_token_calls": len(of("open_no_token")),
                "open_no_token_prefix_chars": total(of("open_no_token"), "prefix_chars"),
                "open_no_token_prompt_chars": total(of("open_no_token"), "prompt_chars"),
                "failed_calls": len(of("failed")),
            }
            self.assertEqual({k: int(r[k]) for k in want}, want, i)
            s = self.doc["servers"][i]
            self.assertEqual((r["condition"], r["rule"], r["tier_bytes"], r["file_tier"]),
                             (str(s["condition"]), s["rule"], str(s["tier_bytes"]), str(s["file_tier"])))
        by = {int(r["server"]): r for r in self.server_rows}
        self.assertEqual([int(by[i]["unstarted_calls"]) for i in range(8)], [0, 1, 1, 2, 0, 0, 0, 0])
        self.assertEqual(int(by[7]["sent_calls"]), 0)
        self.assertEqual(int(by[6]["open_token_calls"]) + int(by[6]["open_no_token_calls"]), 2)

    def test_the_two_reads_of_metrics(self) -> None:
        h = self.harness
        for r in self.server_rows:
            i = int(r["server"])
            self.assertLessEqual(float(r["metrics_start_s"]), float(r["metrics_end_s"]))
            after = h.parse_metrics_lines(self.metrics_after[i], h.C8_METRIC_LINES)
            for name, _line, _label in h.C8_METRIC_LINES:
                self.assertEqual(r[f"m_{name}_end"], str(after[name]), (i, name))
            if i % 2 == 1:  # counters: they start at 0 and grow with the served calls
                self.assertEqual(r["m_prefix_queries_start"], "0")
                served = [c for c in self.calls if int(c["server"]) == i and c["state"] == "answered"]
                self.assertEqual(int(r["m_prefix_queries_end"]), sum(int(c["usage_prompt_tokens"]) for c in served))
                self.assertNotEqual(r["m_tier_chunk_hits_end"], "")
                self.assertNotEqual(r["m_preemptions_end"], "")
            else:  # a stand-in with no such lines: empty, never 0
                for name in ("queue_time_sum", "queue_time_count", "preemptions", "tier_chunk_hits", "tier_read_mb"):
                    self.assertEqual((r[f"m_{name}_start"], r[f"m_{name}_end"]), ("", ""), (i, name))
                self.assertEqual(r["m_prefix_queries_end"], "0")

    def test_the_samples(self) -> None:
        for i in range(8):
            mine = [s for s in self.samples if int(s["server"]) == i]
            self.assertGreaterEqual(len(mine), 2, i)
            for s in mine:
                for col in ("requests_waiting", "requests_running", "kv_usage"):
                    self.assertNotEqual(s[col], "", (i, col))
            times = [float(s["sample_s"]) for s in mine]
            self.assertEqual(times, sorted(times))

    def test_each_sample_has_its_own_time_and_the_passes_are_on_a_grid(self) -> None:
        by = {i: [float(s["sample_s"]) for s in self.samples if int(s["server"]) == i] for i in range(8)}
        passes = min(len(v) for v in by.values())
        self.assertGreaterEqual(passes, 5)
        for n in range(passes):
            # Server 6's read is slow. Its own sample has the time before the read, and server 7's the time after.
            self.assertLess(by[6][n] - by[0][n], 0.2, n)
            self.assertGreaterEqual(by[7][n] - by[6][n], SLOW_SAMPLE_S - 0.02, n)
        # A pass takes longer than one period, and the next one starts on the grid: the time from pass
        # to pass is a whole number of periods (0.4 s here), not the pass's time plus one period (0.5 s).
        steps = [b - a for a, b in zip(by[0][1:], by[0][2:])]
        off_grid = [abs(d - round(d / SAMPLE_PERIOD_S) * SAMPLE_PERIOD_S) for d in steps]
        self.assertLessEqual(statistics.median(off_grid), 0.04, steps)
        on_grid = [abs(t - round(t / SAMPLE_PERIOD_S) * SAMPLE_PERIOD_S) for t in by[0][1:]]
        self.assertLessEqual(statistics.median(on_grid), 0.04, by[0])


class TestRefusals(unittest.TestCase):
    """A C run's inputs that cannot work together stop main() before anything starts (exit 2)."""

    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory(prefix="c8r_")
        self.tmp = Path(self.td.name)
        self.harness = fresh_harness()
        self.fleet = c8_fleet()
        self.fleet_p = write_fleet(self.tmp / "fleet.json", self.fleet)
        self.doc = servers_doc([f"http://127.0.0.1:{9100 + i}" for i in range(8)], self.tmp)

    def tearDown(self) -> None:
        self.td.cleanup()

    def run_with(self, doc: Any, argv: list[str], fleet: bool = True) -> dict[str, Any]:
        p = self.tmp / "servers.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        args = argv + (["--fleet-file", str(self.fleet_p)] if fleet else []) + ["--c8-servers", str(p), "--dry-run"]
        return stubs.run_main(self.harness, self.tmp, args)

    def assertRefused(self, r: dict[str, Any], text: str) -> None:
        self.assertEqual(r["rc"], 2, r["stderr"][-400:])
        self.assertIn(text, r["stderr"])

    def test_a_good_servers_file_passes_the_dry_run(self) -> None:
        r = self.run_with(self.doc, C8_ARGS)
        self.assertEqual(r["rc"], 0, r["stderr"][-400:])
        dry = json.loads(r["stdout"].strip().splitlines()[-1])
        self.assertEqual([s["sessions"] for s in dry["c8_servers"]], list(SESSIONS))
        self.assertEqual(dry["cell"]["evict"], "per_server")

    def test_the_options_of_a_c_run(self) -> None:
        self.assertRefused(self.run_with(self.doc, C8_ARGS, fleet=False), "--c8-servers needs --fleet-file")
        vft = [x if x != "fcfs" else "vft" for x in C8_ARGS]
        self.assertRefused(self.run_with(self.doc, vft), "needs --evict per_server and --sched fcfs")
        other = [x if x != "per_server" else "phase_eta_v1" for x in C8_ARGS]
        self.assertRefused(self.run_with(self.doc, other), "needs --evict per_server and --sched fcfs")
        self.assertRefused(self.run_with(self.doc, C8_ARGS + ["--request-log"]), "--c8-servers takes no")
        self.assertRefused(self.run_with(self.doc, C8_ARGS + ["--standin-url", "http://127.0.0.1:9", "--real-agents", "0"]),
                           "--c8-servers takes no")
        r = stubs.run_main(self.harness, self.tmp, C8_ARGS + ["--fleet-file", str(self.fleet_p), "--dry-run"])
        self.assertRefused(r, "--evict per_server needs --c8-servers")

    def test_the_rules_of_the_servers_file(self) -> None:
        def changed(i: int, **kv: Any) -> dict[str, Any]:
            doc = copy.deepcopy(self.doc)
            doc["servers"][i].update(kv)
            return doc

        extra = copy.deepcopy(self.doc)
        extra["servers"][0]["more"] = 1
        missing = copy.deepcopy(self.doc)
        del missing["servers"][3]["stats_file"]
        cases = [
            (dict(self.doc, schema="copack-c8-servers/2"), "must be"),
            (extra, "exactly the keys"),
            (missing, "exactly the keys"),
            (changed(2, server=3), "must have server 2 and gpu 2"),
            (changed(2, gpu=5), "must have server 2 and gpu 2"),
            (changed(1, base_url="http://127.0.0.1:1"), "base_url"),
            (changed(1, port=9100, base_url="http://127.0.0.1:9100"), "two servers have the port"),
            (changed(4, phase_shm=self.doc["servers"][0]["phase_shm"]), "two servers have the phase_shm"),
            (changed(5, kv_dir=self.doc["servers"][2]["kv_dir"]), "two servers have the kv_dir"),
            (changed(6, server_log=self.doc["servers"][1]["server_log"]), "two servers have the server_log"),
            (changed(7, stats_file=self.doc["servers"][3]["stats_file"]), "two servers have the stats_file"),
            (changed(0, rule="lru"), "rule must be one of"),
            (changed(0, condition=8), "condition must be 0 to 7"),
            (changed(0, file_tier=2), "file_tier 0 or 1"),
            (changed(0, sessions=-1), "sessions must be"),
            (changed(0, sessions=3), "add up to 17"),
            ({"schema": "copack-c8-servers/1", "servers": self.doc["servers"] * 2}, "1 to 8 entries"),
        ]
        for doc, text in cases:
            with self.subTest(text=text):
                self.assertRefused(self.run_with(doc, C8_ARGS), text)

    def test_a_server_with_no_session_and_no_condition_passes(self) -> None:
        # The probe's own server in the busy probe has no session.
        h = self.harness
        doc = changed_doc = copy.deepcopy(self.doc)
        changed_doc["servers"][7]["condition"] = None
        self.assertEqual(len(h.check_c8_servers(doc, 16)), 8)


class TestParts(unittest.TestCase):
    """The pure parts of a C run."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.h = fresh_harness()

    def test_the_state_of_a_call(self) -> None:
        state = self.h.c8_call_state
        err = RuntimeError("x")
        self.assertEqual(state({"usage_t": 1.0, "first_token_t": 0.5}, None, 2.0, 10.0), "answered")
        self.assertEqual(state({"usage_t": 1.0}, None, 2.0, None), "answered")
        # A whole answer with no usage chunk is failed, with the error no_usage.
        self.assertEqual(state({"first_token_t": 0.5, "tokens": 3}, None, 2.0, 10.0), "failed")
        self.assertEqual(state({"usage_t": 1.0}, err, 2.0, 10.0), "failed", "an error is never answered")
        self.assertEqual(state({}, err, 2.0, None), "failed")
        self.assertEqual(state({"first_token_t": 0.5}, TimeoutError(), 10.0, 10.0), "open_token")
        self.assertEqual(state({}, TimeoutError(), 10.5, 10.0), "open_no_token")
        # The usage chunk came before the horizon, and the cut came at [DONE]: answered.
        self.assertEqual(state({"first_token_t": 0.5, "usage_t": 9.9}, TimeoutError(), 10.0, 10.0), "answered")

    def test_the_lines_of_metrics(self) -> None:
        text = "\n".join([
            "# HELP vllm:prefix_cache_queries_total x",
            'vllm:prefix_cache_queries_total{engine="0",model_name="m"} 1200.0',
            'vllm:prefix_cache_queries_created{engine="0",model_name="m"} 1.7e9',
            'vllm:request_queue_time_seconds_sum{engine="0",model_name="m"} 0.30000000000000004',
            'vllm:kv_offload_tiering_chunk_hits_total{engine="0",model_name="m",tier="0:primary"} 50.0',
            'vllm:kv_offload_tiering_chunk_hits_total{engine="0",model_name="m",tier="1:fs"} 7.0',
            'vllm:kv_offload_tiering_read_bytes_total{engine="0",model_name="m",tier="1:fs"} 3145728.0',
        ])
        got = self.h.parse_metrics_lines(text, self.h.C8_METRIC_LINES)
        self.assertEqual(got["prefix_queries"], 1200)
        self.assertEqual(got["queue_time_sum"], 0.3)
        self.assertEqual(got["tier_chunk_hits"], 7)
        self.assertEqual(got["tier_read_mb"], 3.0)
        for name in ("prefix_hits", "ext_queries", "ext_hits", "queue_time_count", "preemptions"):
            self.assertEqual(got[name], "", name)
        self.assertEqual(self.h.scrape_c8_metrics("http://127.0.0.1:9", self.h.C8_SAMPLE_LINES),
                         {"requests_waiting": "", "requests_running": "", "kv_usage": ""})

    def test_a_value_of_metrics_that_is_no_number_is_empty(self) -> None:
        text = "\n".join([
            'vllm:num_requests_waiting{engine="0"} NaN',
            'vllm:num_requests_running{engine="0"} 3.0',
            'vllm:num_requests_running{engine="1"} NaN',
            'vllm:kv_cache_usage_perc{engine="0"} +Inf',
            'vllm:prefix_cache_queries_total{engine="0"} NaN',
            'vllm:kv_offload_tiering_read_bytes_total{engine="0",tier="1:fs"} NaN',
            'vllm:prefix_cache_hits_total{engine="0"} 0.0',
        ])
        self.assertEqual(self.h.parse_metrics_lines(text, self.h.C8_SAMPLE_LINES),
                         {"requests_waiting": "", "requests_running": "", "kv_usage": ""})
        got = self.h.parse_metrics_lines(text, self.h.C8_METRIC_LINES)
        self.assertEqual((got["prefix_queries"], got["tier_read_mb"]), ("", ""))
        self.assertEqual(got["prefix_hits"], 0, "a 0 that the server printed stays 0")

    def test_the_grid_of_the_sample_passes(self) -> None:
        nxt = self.h.c8_next_pass
        self.assertEqual([nxt(t, 5.0) for t in (0.0, 0.01, 4.99, 5.0, 7.3, 12.1)], [5.0, 5.0, 5.0, 10.0, 10.0, 15.0])
        self.assertAlmostEqual(nxt(0.31, 0.2), 0.4)

    def test_the_sessions_by_server(self) -> None:
        servers = [{"server": 0, "sessions": 2}, {"server": 1, "sessions": 0}, {"server": 2, "sessions": 1}]
        self.assertEqual(self.h.c8_server_of(servers, ["a", "b", "c"]), {"a": 0, "b": 0, "c": 2})

    def test_each_helper_gets_only_its_servers_sessions(self) -> None:
        helpers = [self.h.PrioritySchedulerHelper(priority_enabled=False) for _ in range(2)]
        both = self.h.C8Helpers(helpers, {"a": 0, "b": 1})
        both.observe_ttft("b", 9.0)
        self.assertEqual(helpers[0]._queue_wait_ewma_s, 1.0)
        self.assertGreater(helpers[1]._queue_wait_ewma_s, 1.0)
        both.set_agent_phase("a", "THINKING")
        self.assertEqual((list(helpers[0]._phases), list(helpers[1]._phases)), (["a"], []))
        self.assertEqual(both.sched_row(), {"sched": "fcfs", "sched_stamps": 0, "sched_service_reports": 0})


if __name__ == "__main__":
    unittest.main()
