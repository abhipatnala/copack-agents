"""Tests of the LLM stand-in (benchmarks/fleet_llm_standin.py).

The stand-in runs as a child process on a free loopback port. Requests go to
it over a socket: from the harness's own client functions, from the harness's
whole run loop with stand-in sandboxes, and from plain HTTP calls.

Times here are real. A lower bound (an answer never comes before the file's
time) is exact. An upper bound needs room for a busy host; each test names
its room, and the runs print what they measured.
"""

from __future__ import annotations

import contextlib
import copy
import http.client
import io
import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

from benchmarks import fleet_llm_standin as standin
from fleet_llm_standin_support import (
    DELTA,
    Server,
    completion_payload,
    fresh_harness,
    make_fleet,
    post,
    run_harness,
    write_fleet,
)
from harness_fleet_stubs import read_csv_rows

EXAMPLE = Path(__file__).resolve().parent / "data" / "fleet-example.json"
# Room above the file's time for one answer, as a client on a busy test host sees it.
ROOM_MS = 400.0


def one_agent_fleet(calls: list[dict], agent: str = "a0") -> dict:
    """A fleet of one agent whose calls are given as (output_tokens, llm_ms[, llm_ttft_ms]) dicts."""
    fleet = make_fleet(1, calls=len(calls))
    fleet["agents"][0]["agent_id"] = agent
    for call, spec in zip(fleet["agents"][0]["calls"], calls):
        call.pop("llm_ttft_ms", None)
        call.update(spec)
    return fleet


def events(body: bytes) -> list[dict | str]:
    """The `data:` events of a stream body, in order."""
    out: list[dict | str] = []
    for line in body.decode("utf-8").splitlines():
        if line.startswith("data: "):
            out.append("[DONE]" if line[6:] == "[DONE]" else json.loads(line[6:]))
    return out


class TempCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="llm_standin_")
        self.tmp = Path(self._tmp.name)
        self.servers: list[Server] = []

    def tearDown(self) -> None:
        for server in self.servers:
            server.stop()
        self._tmp.cleanup()

    def serve(self, fleet: dict, name: str = "fleet.json", **kwargs) -> Server:
        path = write_fleet(self.tmp / name, fleet)
        server = Server(path, kwargs.pop("log_file", self.tmp / "raw" / f"{name}.log.jsonl"), **kwargs)
        self.servers.append(server)
        return server


class TestFleetFileCheck(unittest.TestCase):
    """Time comes from the fleet file, and a file that cannot give it is refused."""

    def refuse(self, fleet: dict, text: str) -> None:
        with self.assertRaises(standin.FleetError) as ctx:
            standin.parse_fleet(json.dumps(fleet).encode("utf-8"))
        self.assertIn(text, str(ctx.exception))
        self.assertNotIn("\n", str(ctx.exception))

    def test_call_without_llm_ms_is_refused(self) -> None:
        with self.assertRaises(standin.FleetError) as ctx:
            standin.load_fleet_file(EXAMPLE)  # the contract's example has no llm_ms
        self.assertIn("a000 call 0 has no llm_ms", str(ctx.exception))
        self.assertIn("never derives one", str(ctx.exception))
        fleet = make_fleet(3)
        del fleet["agents"][2]["calls"][1]["llm_ms"]
        self.refuse(fleet, "s0002 call 1 has no llm_ms")

    def test_bad_times_are_refused(self) -> None:
        for value in (-1, "12", True, None, [1], 10 ** 400):  # the last: an integer that no float can hold
            fleet = make_fleet(1)
            fleet["agents"][0]["calls"][0]["llm_ms"] = value
            self.refuse(fleet, "s0000 call 0 llm_ms must be a finite number")
        for token in ("NaN", "Infinity", "-Infinity"):
            raw = json.dumps(make_fleet(1)).replace('"llm_ms": ', '"llm_ms": ' + token + ', "x": ', 1).encode()
            with self.assertRaises(standin.FleetError):
                standin.parse_fleet(raw)
        fleet = make_fleet(1)
        fleet["agents"][0]["calls"][0].update(llm_ms=10.0, llm_ttft_ms=10.001)
        self.refuse(fleet, "llm_ttft_ms is above its llm_ms")
        fleet["agents"][0]["calls"][0].update(llm_ms=10.0000001, llm_ttft_ms=1.0)
        self.refuse(fleet, "llm_ms has more than 6 decimal places")
        fleet["agents"][0]["calls"][0].update(llm_ms=10.000001, llm_ttft_ms=0)
        standin.parse_fleet(json.dumps(fleet).encode())

    def test_call_with_no_output_tokens_is_refused(self) -> None:
        for value in (0, -3, 1.5, None):
            fleet = make_fleet(1)
            fleet["agents"][0]["calls"][0]["output_tokens"] = value
            self.refuse(fleet, "s0000 call 0 output_tokens must be an integer of 1 or more")

    def test_agent_named_twice_is_refused(self) -> None:
        fleet = make_fleet(3)
        fleet["agents"][2]["agent_id"] = "s0000"
        self.refuse(fleet, "it names the agent s0000 twice")

    def test_other_bad_files_are_refused(self) -> None:
        fleet = make_fleet(1)
        self.refuse({**fleet, "schema": "copack-fleet/2"}, "schema must be copack-fleet/1")
        self.refuse({**fleet, "agents": []}, "agents must hold 1 to 4095")
        self.refuse({**fleet, "agents": [{**fleet["agents"][0], "calls": []}]}, "needs at least one call")
        self.refuse({**fleet, "agents": [{**fleet["agents"][0], "agent_id": "a\n"}]}, "agent_id must match")
        with self.assertRaises(standin.FleetError):
            standin.parse_fleet(b"{not json")
        with self.assertRaises(standin.FleetError):
            standin.load_fleet_file("no-such-fleet.json")

    def test_fleet_of_768_passes_the_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm_standin_") as d:
            path = write_fleet(Path(d) / "f768.json", make_fleet(768))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = standin.main(["--fleet-file", str(path), "--check"])
            line = json.loads(out.getvalue())
            self.assertEqual((rc, line["ok"], line["agents"], line["calls"]), (0, True, 768, 2304))
            self.assertEqual(list(Path(d).iterdir()), [path], "a check writes nothing")
            calls_of, info = standin.load_fleet_file(path)
        self.assertEqual((len(calls_of), info["workload_id"]), (768, "standin-n768-s1"))
        calls_of, _ = standin.parse_fleet(json.dumps(make_fleet(4095, calls=1)).encode())
        self.assertEqual(len(calls_of), 4095)

    def test_same_file_gives_the_same_plan(self) -> None:
        a = json.dumps(make_fleet(16)).encode()
        b = json.dumps(make_fleet(16)).encode()
        self.assertEqual(a, b)
        self.assertEqual(standin.parse_fleet(a)[1], standin.parse_fleet(b)[1])


class TestStartRules(unittest.TestCase):
    """Loopback only, and the log is a raw file."""

    def test_only_a_loopback_address_is_bound(self) -> None:
        for host in ("127.0.0.1", "127.0.0.5", "::1", "localhost"):
            standin.check_loopback(host)
        for host in ("0.0.0.0", "::", "10.0.0.5", "192.168.1.9", "example.org", "", "*"):
            with self.subTest(host=host):
                with self.assertRaises(ValueError):
                    standin.check_loopback(host)
        with tempfile.TemporaryDirectory(prefix="llm_standin_") as d:
            path = write_fleet(Path(d) / "f.json", make_fleet(1))
            for host in ("0.0.0.0", "::"):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    standin.main(["--fleet-file", str(path), "--host", host, "--port", "0",
                                  "--log-file", str(Path(d) / "raw" / "x.jsonl")])
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn("must be a loopback address", err.getvalue())
            self.assertFalse((Path(d) / "raw").exists(), "refused before anything was made")

    def test_log_under_a_results_folder_is_refused(self) -> None:
        for bad in ("results/x.jsonl", "results/runs/DRY/llm.jsonl", "a/results/b/x.jsonl", "/x.jsonl"):
            with self.subTest(path=bad):
                with self.assertRaises(ValueError):
                    standin.check_log_path(Path(bad))
        standin.check_log_path(Path("raw/runs/DRY/llm.jsonl"))

    def test_open_file_limit_below_the_fleet_is_refused(self) -> None:
        standin.check_open_files(768, soft=1024)
        with self.assertRaises(ValueError) as ctx:
            standin.check_open_files(1000, soft=1024)
        self.assertIn("the open-file limit is 1024; a fleet of 1000 agents needs 1064", str(ctx.exception))

    def test_header_text_names_the_limits(self) -> None:
        text = " ".join(standin.__doc__.split())
        for words in ("a core of its own, outside the cgroup", "No feedback from the sandbox to the LLM",
                      "Without `llm_ttft_ms` in the file", "Token counts are exact", "No check of the context window",
                      "above the client's time limit (600 s", "is the client's time", "`priority` and `cache_salt`",
                      "the older flat form", "What a row must copy", "--late-limit-ms", "Exit code 3"):
            self.assertIn(words, text)

    def test_default_log_is_in_the_raw_folder(self) -> None:
        import os
        saved = dict(os.environ)
        try:
            os.environ.pop("COPACK_RAW_DIR", None)
            os.environ.pop("COPACK_EXPERIMENT_ID", None)
            self.assertEqual(standin.default_log_path().parent, Path("raw/runs/DRY"))
            os.environ.update(COPACK_RAW_DIR="elsewhere", COPACK_EXPERIMENT_ID="E09")
            self.assertEqual(standin.default_log_path().parent, Path("elsewhere/runs/E09"))
            os.environ["COPACK_EXPERIMENT_ID"] = "../x"
            with self.assertRaises(ValueError):
                standin.default_log_path()
        finally:
            os.environ.clear()
            os.environ.update(saved)


class TestWireShape(TempCase):
    """What the harness's client uses is served, in the shape it reads."""

    def setUp(self) -> None:
        super().setUp()
        self.harness = fresh_harness()
        self.fleet = one_agent_fleet([
            {"prompt_tokens": 120, "output_tokens": 5, "llm_ms": 60.0},
            {"prompt_tokens": 150, "output_tokens": 1, "llm_ms": 80.0, "llm_ttft_ms": 20.0},
            {"prompt_tokens": 180, "output_tokens": 7, "llm_ms": 40.0},
            {"prompt_tokens": 200, "output_tokens": 3, "llm_ms": 30.0},
        ])
        self.server = self.serve(self.fleet)

    def test_health_version_metrics(self) -> None:
        status, _, body = self.server.get("/health")
        self.assertEqual((status, body), (200, b""))
        status, headers, body = self.server.get("/version")
        self.assertEqual((status, json.loads(body)), (200, {"version": "llm-standin-1", "server": "llm_standin"}))
        self.assertIn("application/json", headers["content-type"])
        # The harness's own readers, on the real socket.
        self.assertEqual(self.harness.fetch_server_version(self.server.url), "llm-standin-1")
        kv = self.harness.scrape_vllm_kv_metrics(self.server.url)
        self.assertEqual(set(kv.values()), {0.0})
        snapshot = self.harness.scrape_vllm_metrics(self.server.url)
        self.assertEqual(snapshot.kv_usage_perc, 0.0)
        text = self.server.get("/metrics")[2].decode()
        for name in ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
                     "vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total",
                     "vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting{",
                     "vllm:num_requests_waiting_by_reason{", "vllm:num_requests_kv_fetch_by_stage{"):
            lines = [x for x in text.splitlines() if x.startswith(name)]
            self.assertEqual(len(lines), 1, name)
            float(lines[0].rsplit(" ", 1)[1])

    def test_harness_clients_get_the_files_counts(self) -> None:
        h = self.harness
        ttft, total, tokens, usage = h.stream_completion_with_usage(
            base_url=self.server.url, model="m", prompt="x" * 480, max_tokens=5, priority=7,
            cache_salt="salt", agent_id="a0")
        self.assertEqual((tokens, usage), (5, {"prompt_tokens": 120, "completion_tokens": 5}))
        self.assertGreaterEqual(total, 60.0)
        self.assertLess(total, 60.0 + ROOM_MS)
        self.assertGreaterEqual(ttft, 60.0, "no llm_ttft_ms: the whole answer comes at llm_ms")
        ttft, total, tokens, usage = h.stream_completion_with_usage(
            base_url=self.server.url, model="m", prompt="x", max_tokens=1, agent_id="a0")
        self.assertEqual((tokens, usage), (1, {"prompt_tokens": 150, "completion_tokens": 1}))
        self.assertGreaterEqual(ttft, 20.0)
        self.assertLess(ttft, 80.0, "with llm_ttft_ms the first token comes before the end")
        self.assertGreaterEqual(total, 80.0)
        # The older client of the generated loop sends no stream_options and counts the chunks.
        ttft, total, tokens = h.stream_vllm_completion(
            base_url=self.server.url, model="m", prompt="x", max_tokens=7, agent_id="a0")
        self.assertEqual(tokens, 7)
        self.assertGreaterEqual(total, 40.0)
        self.assertEqual(self.server.stats()["calls_served"], 3)

    def test_stream_shape(self) -> None:
        status, headers, body, _ = post(self.server.url, completion_payload("a0", 5))
        self.assertEqual(status, 200)
        self.assertTrue(headers["content-type"].startswith("text/event-stream"))
        self.assertEqual(headers["transfer-encoding"], "chunked")
        ev = events(body)
        self.assertEqual(ev[-1], "[DONE]")
        tokens, usage = ev[:-2], ev[-2]
        self.assertEqual(len(tokens), 5)
        for i, chunk in enumerate(tokens):
            self.assertEqual((chunk["object"], chunk["model"], chunk["id"]), ("text_completion", "stub/model", tokens[0]["id"]))
            self.assertEqual(len(chunk["choices"]), 1)
            self.assertIsInstance(chunk["choices"][0]["text"], str)
            self.assertEqual(chunk["choices"][0]["finish_reason"], "length" if i == 4 else None)
        self.assertEqual(usage["choices"], [])
        self.assertEqual(usage["usage"], {"prompt_tokens": 120, "total_tokens": 125, "completion_tokens": 5})
        # Without stream_options there is no usage event.
        _, _, body, _ = post(self.server.url, completion_payload("a0", 1, usage=False))
        self.assertEqual([e if e == "[DONE]" else len(e["choices"]) for e in events(body)], [1, "[DONE]"])

    def test_answer_in_one_body(self) -> None:
        status, headers, body, took = post(self.server.url, completion_payload("a0", 5, stream=False))
        answer = json.loads(body)
        self.assertEqual((status, headers["content-type"]), (200, "application/json"))
        self.assertEqual(answer["usage"], {"prompt_tokens": 120, "total_tokens": 125, "completion_tokens": 5})
        self.assertEqual((answer["object"], answer["choices"][0]["finish_reason"]), ("text_completion", "length"))
        self.assertGreaterEqual(took, 60.0)

    def test_same_file_gives_the_same_answers(self) -> None:
        other = self.serve(self.fleet, "again.json")
        for max_tokens in (5, 1, 7, 3):
            a = post(self.server.url, completion_payload("a0", max_tokens))
            b = post(other.url, completion_payload("a0", max_tokens))
            self.assertEqual((a[0], a[2]), (b[0], b[2]), "byte for byte")
        a = post(self.server.url, completion_payload("a0", 3))
        b = post(other.url, completion_payload("a0", 3))
        self.assertEqual((a[0], a[2]), (404, b[2]), "and the same error past the last call")

    def test_two_requests_on_one_connection(self) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=10)
        try:
            for path in ("/health", "/version", "/v1/models"):
                conn.request("GET", path)
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 200)
            conn.request("POST", "/v1/completions", body=json.dumps(completion_payload("a0", 5)),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(len(events(resp.read())), 7)
            conn.request("GET", "/health")
            self.assertEqual(conn.getresponse().status, 200)
        finally:
            conn.close()
        self.assertEqual(self.server.stats()["connections_total"], 2, "one for the five requests, one for the stats")


class TestCallsTheFileDoesNotHold(TempCase):
    """A call that the file does not hold is an error in one line and is counted."""

    def setUp(self) -> None:
        super().setUp()
        fleet = make_fleet(2, calls=2)
        fleet["agents"][0]["calls"][0].update(output_tokens=4, llm_ms=30.0)
        fleet["agents"][0]["calls"][1].update(output_tokens=6, llm_ms=30.0, llm_ttft_ms=1.0)
        self.server = self.serve(fleet)

    def refused(self, payload, status: int, kind: str, text: str) -> None:
        got, _, body, _ = post(self.server.url, payload)
        answer = json.loads(body)
        self.assertEqual((got, answer["type"], answer["code"], answer["object"]), (status, kind, status, "error"))
        self.assertIn(text, answer["message"])
        self.assertNotIn("\n", answer["message"])

    def test_each_kind_is_refused_and_counted(self) -> None:
        self.refused(completion_payload("nobody", 4), 404, "unknown_agent", "the fleet file has no agent nobody")
        self.refused(completion_payload("bad id\nx", 4), 404, "unknown_agent", "(not an agent id)")
        self.refused({"model": "m", "prompt": "p", "max_tokens": 4, "stream": True}, 400, "unknown_agent", "names no agent")
        self.refused(b"{not json", 400, "bad_request", "not a JSON object")
        self.refused(completion_payload("s0000", 5), 409, "call_mismatch", "call 0 of agent s0000 has output_tokens 4")
        self.refused(completion_payload("s0000", 0), 409, "call_mismatch", "the request has max_tokens 0")
        self.refused(completion_payload("s0000", True), 409, "call_mismatch", "max_tokens True")
        # None of these used up a call: the file's call 0 is still the next one.
        self.assertEqual(post(self.server.url, completion_payload("s0000", 4))[0], 200)
        # The same call again is not in the file: after call 0 comes call 1, with other counts.
        self.refused(completion_payload("s0000", 4), 409, "call_mismatch", "call 1 of agent s0000 has output_tokens 6")
        self.assertEqual(post(self.server.url, completion_payload("s0000", 6))[0], 200)
        self.refused(completion_payload("s0000", 6), 404, "unknown_call", "agent s0000 has 2 calls in the fleet file; this would be call 2")
        with self.assertRaises(Exception):
            self.server.get("/v1/chat/completions")
        stats = self.server.stats()
        self.assertEqual(stats["errors"], {"bad_request": 1, "call_mismatch": 4, "unknown_agent": 3,
                                           "unknown_call": 1, "unknown_path": 1})
        self.assertEqual((stats["errors_total"], stats["calls_served"]), (10, 2))
        self.assertEqual(self.server.stop(), 1, "a refused request gives the exit code 1")
        errors = [line for line in self.server.log_lines() if line["ev"] == "error"]
        self.assertEqual(len(errors), 10, "one log line for each")

    def test_same_call_twice_at_one_instant(self) -> None:
        fleet = one_agent_fleet([{"output_tokens": 4, "llm_ms": 400.0}, {"output_tokens": 4, "llm_ms": 10.0}])
        server = self.serve(fleet, "twice.json")
        results: list[int] = []
        first = threading.Thread(target=lambda: results.append(post(server.url, completion_payload("a0", 4))[0]))
        first.start()
        deadline = time.monotonic() + 5
        while server.stats()["calls_in_flight"] != 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        status, _, body, took = post(server.url, completion_payload("a0", 4))
        first.join()
        self.assertEqual((status, json.loads(body)["type"]), (409, "call_in_flight"))
        self.assertLess(took, 300.0, "refused at once, not after the first call")
        self.assertEqual(results, [200])
        self.assertEqual(server.stats()["errors"], {"call_in_flight": 1})

    def test_other_model_is_refused_when_a_model_is_set(self) -> None:
        server = self.serve(one_agent_fleet([{"output_tokens": 4, "llm_ms": 5.0}]), "model.json",
                            extra=("--model", "org/model-a"))
        got, _, body, _ = post(server.url, completion_payload("a0", 4, model="org/model-b"))
        self.assertEqual((got, json.loads(body)["type"]), (404, "unknown_model"))
        self.assertEqual(post(server.url, completion_payload("a0", 4, model="org/model-a"))[0], 200)

    def test_clean_run_exits_with_0(self) -> None:
        self.assertEqual(post(self.server.url, completion_payload("s0001", self._tokens(1, 0)))[0], 200)
        self.assertEqual(self.server.stop(), 0)
        kinds = [line["ev"] for line in self.server.log_lines()]
        self.assertEqual(kinds, ["start", "call", "end"])

    def _tokens(self, agent: int, call: int) -> int:
        return make_fleet(2, calls=2)["agents"][agent]["calls"][call]["output_tokens"]


class TestClientsThatLeave(TempCase):
    def raw_request(self, server: Server, payload: dict) -> socket.socket:
        body = json.dumps(payload).encode()
        sock = socket.create_connection(("127.0.0.1", server.port), timeout=10)
        sock.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     b"Content-Length: %d\r\n\r\n" % len(body) + body)
        return sock

    def wait_for(self, server: Server, key: str, value: int) -> dict:
        deadline = time.monotonic() + 10
        stats = server.stats()
        while stats[key] != value and time.monotonic() < deadline:
            time.sleep(0.02)
            stats = server.stats()
        self.assertEqual(stats[key], value)
        return stats

    def test_stream_that_the_client_cancels(self) -> None:
        fleet = one_agent_fleet([{"output_tokens": 5, "llm_ms": 5000.0, "llm_ttft_ms": 10.0},
                                 {"output_tokens": 2, "llm_ms": 10.0}])
        server = self.serve(fleet)
        sock = self.raw_request(server, completion_payload("a0", 5))
        data = b""
        while b"data: " not in data:
            data += sock.recv(4096)  # the headers and the first token
        self.assertIn(b"text/event-stream", data)
        sock.close()  # the client cancels in the middle of the stream
        stats = self.wait_for(server, "client_gone", 1)
        self.assertEqual((stats["calls_in_flight"], stats["calls_served"], stats["errors_total"]), (0, 0, 0))
        # The cancelled call is used up: the agent's next request is its next call.
        self.assertEqual(post(server.url, completion_payload("a0", 2))[0], 200)
        # An answer was lost, so the run is not clean: no exit code 0.
        self.assertEqual(server.stop(), 3)
        lines = server.log_lines()
        self.assertIn({"agent": "a0", "call": 0}, [{k: line[k] for k in ("agent", "call")}
                                                    for line in lines if line["ev"] == "gone"])
        self.assertEqual((lines[-1]["ev"], lines[-1]["clean"], lines[-1]["unclean"], lines[-1]["client_gone"]),
                         ("end", False, ["client_gone"], 1))

    def test_client_that_goes_away(self) -> None:
        server = self.serve(one_agent_fleet([{"output_tokens": 5, "llm_ms": 3000.0}]))
        self.raw_request(server, completion_payload("a0", 5)).close()  # before any answer
        self.wait_for(server, "client_gone", 1)
        half = socket.create_connection(("127.0.0.1", server.port), timeout=10)
        half.sendall(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 500\r\n\r\n{")  # a request that never ends
        half.close()
        silent = socket.create_connection(("127.0.0.1", server.port), timeout=10)
        silent.close()  # a connection with no request
        stats = self.wait_for(server, "connections_open", 1)  # only the one that asks for the stats
        self.assertEqual((stats["client_gone"], stats["errors_total"], stats["calls_in_flight"]), (1, 0, 0))
        self.assertEqual(server.get("/health")[0], 200)

    def test_very_long_duration(self) -> None:
        day = 86_400_000.0
        server = self.serve(one_agent_fleet([{"output_tokens": 5, "llm_ms": day, "llm_ttft_ms": day},
                                             {"output_tokens": 5, "llm_ms": 5.0}]))
        t0 = time.monotonic()
        with self.assertRaises(OSError):  # the client's own time limit, as the harness's 600 s
            post(server.url, completion_payload("a0", 5), timeout=0.3)
        self.assertLess(time.monotonic() - t0, 5.0)
        stats = self.wait_for(server, "client_gone", 1)
        self.assertEqual((stats["calls_served"], stats["calls_in_flight"]), (0, 0))
        self.assertEqual(server.get("/health")[0], 200, "the server did not wait for the day to end")
        self.assertEqual(post(server.url, completion_payload("a0", 5))[0], 200)

    def test_two_sessions_at_one_instant(self) -> None:
        fleet = make_fleet(2, calls=1)
        fleet["agents"][0]["calls"][0].update(output_tokens=3, llm_ms=150.0)
        fleet["agents"][1]["calls"][0].update(output_tokens=4, llm_ms=150.0)
        fleet["agents"][1]["calls"][0].pop("llm_ttft_ms", None)
        server = self.serve(fleet)
        gate = threading.Barrier(2)
        out: dict[str, tuple] = {}

        def session(agent: str, tokens: int) -> None:
            gate.wait()
            out[agent] = post(server.url, completion_payload(agent, tokens))

        threads = [threading.Thread(target=session, args=a) for a in (("s0000", 3), ("s0001", 4))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual({a: r[0] for a, r in out.items()}, {"s0000": 200, "s0001": 200})
        for agent, n in (("s0000", 3), ("s0001", 4)):
            self.assertEqual(len(events(out[agent][2])) - 2, n, "each session gets its own call's tokens")
            self.assertGreaterEqual(out[agent][3], 150.0)
            self.assertLess(out[agent][3], 150.0 + ROOM_MS)
        stats = server.stats()
        self.assertEqual((stats["calls_served"], stats["threads"]), (2, 1), "one thread, also with two calls in flight")
        # Neither call waited for the other: both took their own 150 ms, not 300.
        self.assertLess(max(r[3] for r in out.values()), 300.0)


class TestCleanRunRules(TempCase):
    """A run is clean only when no answer was lost and none left too late; a row can say "stand-in"."""

    def raw_request(self, server: Server, payload: dict) -> socket.socket:
        body = json.dumps(payload).encode()
        sock = socket.create_connection(("127.0.0.1", server.port), timeout=10)
        sock.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     b"Connection: close\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        return sock

    def test_late_answer_is_written_and_the_run_is_not_clean(self) -> None:
        fleet = one_agent_fleet([{"output_tokens": 2, "llm_ms": 50.0}])
        payload = json.dumps(completion_payload("a0", 2)).encode()
        head = (b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                b"Content-Length: %d\r\n\r\n" % len(payload))
        codes = {}
        for name, limit in (("own-limit", None), ("roomy-limit", 2000.0)):
            server = self.serve(fleet, f"{name}.json", late_limit_ms=limit)
            # The client needs 400 ms to send its request: longer than the call's 50 ms.
            sock = socket.create_connection(("127.0.0.1", server.port), timeout=10)
            sock.sendall(head)
            time.sleep(0.4)
            sock.sendall(payload)
            data = b""
            while b"[DONE]" not in data:
                data += sock.recv(65536)
            sock.close()
            stats = server.stats()
            codes[name] = server.stop()
            lines = server.log_lines()
            call = [x for x in lines if x["ev"] == "call"][0]
            self.assertGreater(call["late_ms"], 300.0, "the lateness of the answer is in the call's own line")
            self.assertGreater(call["read_ms"], 350.0)
            late = name == "own-limit"
            self.assertEqual(stats["late_limit_ms"], 100.0 if late else 2000.0)
            self.assertEqual((stats["late_calls"], stats["clean"], stats["unclean"]),
                             (1, False, ["late"]) if late else (0, True, []))
            self.assertEqual((lines[-1]["ev"], lines[-1]["late_calls"], lines[-1]["clean"]), ("end", int(late), not late))
        self.assertEqual(codes, {"own-limit": 3, "roomy-limit": 0}, "a run above the limit does not pass as clean")

    def test_time_the_server_got_no_cpu_does_not_start_the_clock_late(self) -> None:
        import os
        import signal
        fleet = one_agent_fleet([{"output_tokens": 2, "llm_ms": 700.0}])
        server = self.serve(fleet)
        os.kill(server.proc.pid, signal.SIGSTOP)  # the test's own child gets no CPU
        t0 = t_sent = time.monotonic()
        try:
            sock = self.raw_request(server, completion_payload("a0", 2))  # the kernel takes it; the server cannot
            t_sent = time.monotonic()
            time.sleep(0.45)
        finally:
            stopped_ms = (time.monotonic() - t_sent) * 1000.0
            os.kill(server.proc.pid, signal.SIGCONT)
        data = b""
        while b"[DONE]" not in data:
            data += sock.recv(65536)
        took = (time.monotonic() - t0) * 1000.0
        sock.close()
        server.stop()
        call = [x for x in server.log_lines() if x["ev"] == "call"][0]
        print(f"server without CPU for {stopped_ms:.1f} ms after the request: wait_ms {call['wait_ms']}, "
              f"the client got its 700 ms answer after {took:.1f} ms, late_ms {call['late_ms']}")
        self.assertGreaterEqual(took, 700.0, "never before the file's time")
        # At 816d476 the clock started when the server woke, and the log had no wait.
        # Now the kernel's count of the wait is in the call's line and is taken off.
        self.assertGreater(call["wait_ms"], stopped_ms - 50.0)
        self.assertGreaterEqual(call["served_ms"], 700.0)
        self.assertLess(call["late_ms"], stopped_ms - 100.0, "the stop did not make the answer late by its length")

    def test_sigterm_ends_the_server_and_counts_the_cut_calls(self) -> None:
        fleet = make_fleet(6, calls=1)
        for agent in fleet["agents"]:
            agent["calls"][0].update(output_tokens=5, llm_ms=30_000.0, llm_ttft_ms=10.0)
        server = self.serve(fleet)
        socks = [self.raw_request(server, completion_payload(f"s{i:04d}", 5)) for i in range(5)]
        for sock in socks:
            data = b""
            while b"data: " not in data:
                data += sock.recv(4096)  # the first token of a stream that has 30 s to go
        idle = socket.create_connection(("127.0.0.1", server.port), timeout=10)  # an open connection with no request
        t0 = time.monotonic()
        code = server.stop()  # SIGTERM
        self.assertLess(time.monotonic() - t0, 5.0, "SIGTERM ends the server also with calls in flight")
        for sock in socks + [idle]:
            sock.close()
        self.assertEqual(code, 3, "five answers were lost: no exit code 0")
        lines = server.log_lines()
        end = lines[-1]
        self.assertEqual((end["ev"], end["calls_cut"], end["calls_served"], end["clean"], end["unclean"]),
                         ("end", 5, 0, False, ["cut_by_stop"]))
        self.assertEqual(end["calls_unserved"], 1, "the sixth agent never called")
        self.assertEqual(sorted(x["agent"] for x in lines if x["ev"] == "cut"), [f"s{i:04d}" for i in range(5)])

    def test_call_sent_again_with_its_index_is_refused(self) -> None:
        fleet = one_agent_fleet([{"output_tokens": 4, "llm_ms": 5.0}, {"output_tokens": 4, "llm_ms": 5.0}])
        server = self.serve(fleet)

        def call(index: str) -> tuple[int, bytes]:
            status, _, body, _ = post(server.url, completion_payload("a0", 4), headers={"X-Copack-Call-Index": index})
            return status, body

        self.assertEqual(call("0")[0], 200)
        status, body = call("0")  # the same call again; its token count equals that of call 1
        self.assertEqual((status, json.loads(body)["type"]), (409, "call_mismatch"))
        self.assertIn("says it is call 0 of agent a0; the next call of that agent in the fleet file is call 1",
                      json.loads(body)["message"])
        self.assertEqual(call("x\ty")[0], 409)
        self.assertEqual(call("1")[0], 200, "the refused requests used up no call")
        stats = server.stats()
        self.assertEqual((stats["errors"], stats["calls_served"]), ({"call_mismatch": 2}, 2))
        self.assertEqual(server.stop(), 1)

    def test_every_answer_names_the_stand_in(self) -> None:
        fleet = one_agent_fleet([{"output_tokens": 2, "llm_ms": 5.0}, {"output_tokens": 2, "llm_ms": 5.0}])
        server = self.serve(fleet)
        self.assertIn(" version=llm-standin-1 server=llm_standin", server.ready_line)
        # What a row writer must copy: `server` and `version` of GET /version.
        self.assertEqual(json.loads(server.get("/version")[2]), {"version": "llm-standin-1", "server": "llm_standin"})
        answers = [server.get(path)[1] for path in ("/health", "/version", "/metrics", "/v1/models", "/standin/stats")]
        answers.append(post(server.url, completion_payload("a0", 2))[1])                 # a stream
        answers.append(post(server.url, completion_payload("a0", 2, stream=False))[1])   # one body
        answers.append(post(server.url, completion_payload("a0", 2))[1])                 # an error
        self.assertEqual([h.get("server") for h in answers], ["llm_standin"] * 8)
        self.assertEqual(server.stats()["server"], "llm_standin")


class TestWritesOnlyTheRawLog(unittest.TestCase):
    def test_nothing_under_results_and_the_log_in_the_raw_folder(self) -> None:
        with tempfile.TemporaryDirectory(prefix="llm_standin_") as d:
            work = Path(d) / "work"
            work.mkdir()
            fleet = write_fleet(Path(d) / "fleet.json", one_agent_fleet([{"output_tokens": 2, "llm_ms": 5.0}]))
            with Server(fleet, None, cwd=work, env={"COPACK_EXPERIMENT_ID": "E09"}) as server:
                self.assertEqual(post(server.url, completion_payload("a0", 2))[0], 200)
                self.assertEqual(server.stop(), 0)
            files = sorted(str(p.relative_to(work)) for p in work.rglob("*") if p.is_file())
            self.assertEqual(len(files), 1)
            self.assertRegex(files[0], r"^raw/runs/E09/llm_standin_\d+\.jsonl$")
            self.assertFalse((work / "results").exists())
            lines = [json.loads(x) for x in (work / files[0]).read_text(encoding="utf-8").splitlines()]
            self.assertEqual([x["ev"] for x in lines], ["start", "call", "end"])
            self.assertEqual((lines[0]["schema"], lines[0]["version"]), ("copack-llm-standin-log/1", "llm-standin-1"))
            self.assertEqual({k: lines[1][k] for k in ("agent", "call", "llm_ms", "prompt_tokens", "output_tokens")},
                             {"agent": "a0", "call": 0, "llm_ms": 5.0, "prompt_tokens": lines[1]["prompt_tokens"],
                              "output_tokens": 2})
            self.assertGreaterEqual(lines[1]["served_ms"], 5.0)
            # A log path under results/ stops the start.
            with self.assertRaises(RuntimeError) as ctx:
                Server(fleet, Path("results") / "llm.jsonl", cwd=work)
            self.assertIn("must not be under a results folder", str(ctx.exception))
            self.assertFalse((work / "results").exists())


class TestHarnessAgainstTheStandIn(TempCase):
    """The harness's whole run loop, with stand-in sandboxes, against the stand-in over sockets."""

    def setUp(self) -> None:
        super().setUp()
        self.harness = fresh_harness()

    def run_fleet(self, fleet: dict, name: str, **kwargs) -> tuple[dict, Server, dict]:
        server = self.serve(fleet, f"{name}.json", late_limit_ms=None)  # the stand-in's own limit
        out = self.tmp / name / "res" / "m.csv"
        run = run_harness(self.harness, self.tmp / name, server.url,
                          DELTA + ["--fleet-file", str(self.tmp / f"{name}.json"), "--out-csv", str(out)], **kwargs)
        self.assertIsNone(run["error"], run["error"])
        first_error = read_csv_rows(out)[0]["first_error"] if out.exists() else ""
        self.assertEqual(run["rc"], 0, run["stderr"][-600:] + first_error + json.dumps(server.stats()["errors"]))
        code = server.stop()
        end = server.log_lines()[-1]  # the stand-in's own record of the whole run
        self.assertEqual(end["ev"], "end")
        return run, server, {**end, "exit_code": code}

    def check_lateness(self, server: Server, end: dict) -> bool:
        """Each answer's lateness is in the record and under the limit, or the run does not pass as clean.

        A busy host can make a client send late or take the CPU from the
        stand-in. That is not a failure of this test. The failure is a late
        call that the record does not have, or a late run that ends as clean.
        Returns True for a clean run.
        """
        calls = [x for x in server.log_lines() if x["ev"] == "call"]
        late = [x for x in calls if x["late_ms"] > end["late_limit_ms"]]
        self.assertEqual(end["late_limit_ms"], 100.0, "the stand-in's own limit")
        self.assertEqual(end["late_calls"], len(late))
        self.assertEqual((end["clean"], end["unclean"], end["exit_code"]),
                         (False, ["late"], 3) if late else (True, [], 0))
        if late:
            worst = max(late, key=lambda x: x["late_ms"])
            print(f"busy host: {len(late)} of {len(calls)} answers left more than 100 ms after the file's time "
                  f"(worst {worst['late_ms']:.1f} ms, its request took {worst['read_ms']:.1f} ms to arrive); "
                  "the stand-in ended with exit code 3, not as a clean run")
        return not late

    def check_run(self, fleet: dict, run: dict, stats: dict) -> dict:
        calls = [(a["agent_id"], k, c) for a in fleet["agents"] for k, c in enumerate(a["calls"])]
        row = read_csv_rows(run["out_csv"])[0]
        self.assertEqual((int(row["n_agents"]), int(row["completed_turns"]), int(row["errors"]), row["end_cause"]),
                         (len(fleet["agents"]), len(calls), 0, "target_reached"))
        # The row says by itself what answered: the harness copies GET /version.
        self.assertEqual(row["server_version"], "llm-standin-1")
        # And the server's name, so a stand-in row is never taken for a real server's.
        self.assertEqual(row["server"], "llm_standin")
        self.assertEqual(int(row["usage_calls"]), len(calls))
        self.assertEqual(int(row["usage_prompt_tokens"]), sum(c["prompt_tokens"] for _, _, c in calls))
        self.assertEqual(int(row["usage_completion_tokens"]), sum(c["output_tokens"] for _, _, c in calls))
        self.assertEqual((stats["calls_served"], stats["calls_in_file"], stats["errors_total"], stats["client_gone"]),
                         (len(calls), len(calls), 0, 0))
        self.assertEqual(stats["threads"], 1, "no thread for a request")
        # Every sandbox command has a row.
        commands = read_csv_rows(run["out_csv"].parent / "commands.csv")
        sent = [e for e in run["rec"].events if e["kind"].startswith("rpc_") and not e["kind"].endswith("_done")]
        sleeps = sum(1 for _, _, c in calls if c["tool"] and c["tool"]["op"] == "sleep")
        self.assertEqual(len(commands), len(sent) + sleeps)
        with_tool = {(a, str(k)) for a, k, c in calls if c["tool"]}
        self.assertEqual({(c["agent_id"], c["turn"]) for c in commands}, with_tool)
        self.assertEqual({c["ok"] for c in commands}, {"1"})
        # Every call was answered at the file's time, never before it.
        over = []
        for agent, k, call in calls:
            seen = run["llm"][(agent, k)]
            self.assertEqual((seen["tokens"], seen["usage"]["prompt_tokens"]), (call["output_tokens"], call["prompt_tokens"]))
            self.assertGreaterEqual(seen["total_ms"], call["llm_ms"])
            self.assertGreaterEqual(seen["ttft_ms"], call.get("llm_ttft_ms", call["llm_ms"]))
            over.append(seen["total_ms"] - call["llm_ms"])
        return {"calls": len(calls), "commands": len(commands), "client_over_ms_max": max(over),
                "client_over_ms_p50": sorted(over)[len(over) // 2]}

    def test_256_agents_two_sandbox_modes_see_equal_llm_times(self) -> None:
        fleet = make_fleet(256)
        run_a, server_a, stats_a = self.run_fleet(fleet, "mode-a")
        run_b, server_b, stats_b = self.run_fleet(fleet, "mode-b", sandbox_cmd_s=0.02)  # a slower sandbox mode
        info_a = self.check_run(fleet, run_a, stats_a)
        info_b = self.check_run(fleet, run_b, stats_b)
        served = []
        for server in (server_a, server_b):
            served.append({(x["agent"], x["call"]): x for x in server.log_lines() if x["ev"] == "call"})
        self.assertEqual(set(served[0]), set(served[1]))
        self.assertEqual(len(served[0]), info_a["calls"])
        server_diff = max(abs(served[0][key]["served_ms"] - served[1][key]["served_ms"]) for key in served[0])
        client_diff = max(abs(run_a["llm"][key]["total_ms"] - run_b["llm"][key]["total_ms"]) for key in served[0])
        late = max(stats_a["late_ms_max"], stats_b["late_ms_max"])
        # The second mode's sandboxes were slower: each command took 20 ms more. Its LLM times did not change.
        cmd_ms = []
        for run in (run_a, run_b):
            rows = read_csv_rows(run["out_csv"].parent / "commands.csv")
            cmd_ms.append([float(r["cmd_ms"]) for r in rows if r["op"] != "SLEEP"])
        self.assertEqual(len(cmd_ms[0]), len(cmd_ms[1]))
        self.assertGreaterEqual(min(cmd_ms[1]), 19.9)
        self.assertGreater(sum(cmd_ms[1]), sum(cmd_ms[0]) + 10.0 * len(cmd_ms[0]))
        print(f"256 agents, {info_a['calls']} calls, {info_a['commands']} command rows in each of 2 modes: "
              f"the stand-in sent each answer at most {late:.1f} ms after the file's time; "
              f"between the modes a call's time differs by at most {server_diff:.1f} ms at the server "
              f"and {client_diff:.1f} ms at the client "
              f"(client over the file's time: p50 {info_a['client_over_ms_p50']:.1f} ms, "
              f"max {max(info_a['client_over_ms_max'], info_b['client_over_ms_max']):.1f} ms)")
        # The stand-in's own part of the lateness, without the time a client took to send its request.
        own = max(stats_a["own_late_ms_max"], stats_b["own_late_ms_max"])
        print(f"256 agents: the stand-in's own delay is at most {own:.1f} ms")
        # The file's part is equal, exactly, on any host.
        for line_a, line_b in ((served[0][key], served[1][key]) for key in served[0]):
            self.assertEqual((line_a["llm_ms"], line_a["output_tokens"]), (line_b["llm_ms"], line_b["output_tokens"]))
        # The rest is held by the limit: a late call is in the record and its run is not clean.
        clean_a = self.check_lateness(server_a, stats_a)
        clean_b = self.check_lateness(server_b, stats_b)
        if clean_a and clean_b:
            # Two clean runs sent each answer within the limit of the same time.
            self.assertLessEqual(late, 100.0)
            self.assertLessEqual(server_diff, 100.0)

    def test_768_agents(self) -> None:
        # About 600 calls a second at the peak, which is above what 768 agents with calls of seconds make.
        fleet = make_fleet(768, calls=2, llm_ms=(150.0, 400.0), arrival_span_ms=2000.0)
        path = write_fleet(self.tmp / "check.json", fleet)
        # The harness takes a file of 768 agents: its limit is above the floor cell of the map.
        self.assertEqual(len(self.harness.load_fleet_file(path)[0]["agents"]), 768)
        run, server, stats = self.run_fleet(fleet, "n768")
        info = self.check_run(fleet, run, stats)
        self.assertLessEqual(stats["connections_open_max"], 768 + 2)
        if self.check_lateness(server, stats):
            self.assertLessEqual(stats["late_ms_max"], 100.0)
        print(f"768 agents: the stand-in's own delay is at most {stats['own_late_ms_max']:.1f} ms "
              f"(p99 {stats['own_late_ms_p99']:.1f} ms)")
        print(f"768 agents, {info['calls']} calls: stand-in CPU {stats['cpu_user_s'] + stats['cpu_system_s']:.2f} s "
              f"in {stats['uptime_s']:.1f} s, max RSS {stats['max_rss_mb']:.1f} MiB, 1 thread, "
              f"{stats['connections_open_max']} connections open at most of {stats['connections_total']}, "
              f"late at most {stats['late_ms_max']:.1f} ms (p99 {stats['late_ms_p99']:.1f} ms)")


if __name__ == "__main__":
    unittest.main()
