"""Test C's probe (benchmarks/c8_probe.py) against a stand-in, and the stand-in's two options for test C.

The stand-in serves one agent for each server, `c8probe-s<i>`, whose calls are the probe's steps.
Without the two options the stand-in answers as it does for an E1 cell.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Iterator

from fleet_llm_standin_support import Server, completion_payload, post, write_fleet  # puts the repo on sys.path
from harness_fleet_stubs import read_csv_rows

from benchmarks import c8_probe  # noqa: E402
from benchmarks import fleet_llm_standin as standin  # noqa: E402

STEPS = [
    {"step": 0, "server": 0, "case": "miss", "seed": 5, "prompt_chars": 400, "max_tokens": 4},
    {"step": 1, "server": 0, "case": "gpu_hit", "seed": 5, "prompt_chars": 400, "max_tokens": 4},
    {"step": 2, "server": 1, "case": "fill", "seed": 9, "prompt_chars": 800, "max_tokens": 2},
    {"step": 3, "server": 0, "case": "cpu_hit", "seed": 5, "prompt_chars": 400, "max_tokens": 4},
    # The seed and size of step 0, on the other server: the same text must go there.
    {"step": 4, "server": 1, "case": "miss_small_tier", "seed": 5, "prompt_chars": 400, "max_tokens": 4},
]


def probe_fleet(server: int, steps: list[dict[str, Any]], cached: list[int]) -> dict[str, Any]:
    """The stand-in's fleet file: the probe agent of `server`, one call for each of its steps."""
    calls = []
    for st, c in zip([s for s in steps if s["server"] == server], cached):
        calls.append({"initiator": "user", "gap_ms": 0.0, "tool": None, "gap_after_tool_ms": 0.0,
                      "prompt_tokens": st["prompt_chars"] // 4, "cached_tokens": c,
                      "output_tokens": st["max_tokens"], "llm_ms": 40.0, "llm_ttft_ms": 10.0})
    return {"schema": "copack-fleet/1", "workload_id": "probe", "seed": 1,
            "scaling": {"max_context_tokens": 131072, "chars_per_token": 4.0},
            "agents": [{"agent_id": f"c8probe-s{server}", "numeric_id": 1, "tier": "trace", "prompt_content": "filler",
                        "repo_idx": 0, "target_rss_mb": 100.0, "arrival_ms": 0.0, "calls": calls,
                        "end": {"tool": None, "gap_ms": 0.0}}]}


def servers_doc(urls: list[str], tmp: Path) -> dict[str, Any]:
    return {"schema": "copack-c8-servers/1", "servers": [
        {"server": i, "gpu": i, "port": int(u.rsplit(":", 1)[1]), "base_url": u, "condition": None,
         "rule": "lru_logged", "tier_bytes": 3221225472, "file_tier": 0, "sessions": 0,
         "kv_dir": str(tmp / f"kv{i}"), "phase_shm": str(tmp / f"t{i}.shm"), "server_log": str(tmp / f"s{i}.log"),
         "stats_file": str(tmp / f"st{i}.json")} for i, u in enumerate(urls)]}


@contextlib.contextmanager
def recorded_calls() -> Iterator[list[dict[str, Any]]]:
    """The keyword arguments of each call that the probe hands to the harness's client, in order."""
    real = c8_probe.stream_completion_with_usage
    sent: list[dict[str, Any]] = []

    def recording(**kwargs: Any) -> Any:
        sent.append(dict(kwargs))
        return real(**kwargs)

    c8_probe.stream_completion_with_usage = recording
    try:
        yield sent
    finally:
        c8_probe.stream_completion_with_usage = real


def run_probe(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = c8_probe.main(argv)
    return rc, out.getvalue(), err.getvalue()


class TestProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory(prefix="c8p_")
        self.tmp = Path(self.td.name)

    def tearDown(self) -> None:
        self.td.cleanup()

    def files(self, steps: list[dict[str, Any]], urls: list[str], start: float = 0.0) -> list[str]:
        sp = self.tmp / "servers.json"
        sp.write_text(json.dumps(servers_doc(urls, self.tmp)), encoding="utf-8")
        pp = self.tmp / "prompts.json"
        pp.write_text(json.dumps({"schema": "copack-c8-probe/1", "start_after_s": start, "steps": steps}),
                      encoding="utf-8")
        return ["--servers", str(sp), "--prompts", str(pp), "--out", str(self.tmp / "raw" / "c8_probe_t_n0.csv")]

    def test_the_probe_writes_one_row_for_each_step(self) -> None:
        f0 = write_fleet(self.tmp / "f0.json", probe_fleet(0, STEPS, [0, 100, 100]))
        f1 = write_fleet(self.tmp / "f1.json", probe_fleet(1, STEPS, [0, 0]))
        with Server(f0, self.tmp / "l0.jsonl", extra=("--cached-tokens",)) as s0, \
                Server(f1, self.tmp / "l1.jsonl") as s1, recorded_calls() as sent:
            rc, out, err = run_probe(self.files(STEPS, [s0.url, s1.url], start=0.05))
            stats = [s0.stats(), s1.stats()]
        self.assertEqual(rc, 0, err)
        # What each call sent: its server's address and agent, no salt and no priority, and one text
        # for one seed and size, on whichever server.
        self.assertEqual([c["base_url"] for c in sent], [(s0.url, s1.url)[s["server"]] for s in STEPS])
        self.assertEqual([c["agent_id"] for c in sent], [f"c8probe-s{s['server']}" for s in STEPS])
        for c in sent:
            self.assertIsNone(c.get("cache_salt"))
            self.assertIsNone(c.get("priority"))
        prompts = [c["prompt"] for c in sent]
        self.assertEqual([len(p) for p in prompts], [s["prompt_chars"] for s in STEPS])
        self.assertEqual(prompts[0], prompts[4], "the same seed and size is the same text on another server")
        self.assertEqual((prompts[1], prompts[3]), (prompts[0], prompts[0]))
        self.assertNotEqual(prompts[2][:400], prompts[0])
        rows = read_csv_rows(self.tmp / "raw" / "c8_probe_t_n0.csv")
        with (self.tmp / "raw" / "c8_probe_t_n0.csv").open(encoding="utf-8") as f:
            self.assertEqual(f.readline().strip().split(","), list(c8_probe.PROBE_COLUMNS))
        self.assertEqual([(r["step"], r["server"], r["case"]) for r in rows],
                         [(str(s["step"]), str(s["server"]), s["case"]) for s in STEPS])
        self.assertEqual({r["schema"] for r in rows}, {"copack-c8-probe-rows/1"})
        self.assertEqual({r["ok"] for r in rows}, {"1"})
        self.assertEqual([r["cached_tokens"] for r in rows], ["0", "100", "", "100", ""],
                         "server 1 gives no cached_tokens: empty, never 0")
        self.assertEqual([r["usage_prompt_tokens"] for r in rows], ["100", "100", "200", "100", "100"])
        for r in rows:
            self.assertGreaterEqual(float(r["ttft_ms"]), 10.0)
            self.assertGreaterEqual(float(r["total_ms"]), 40.0)
            self.assertEqual(r["prompt_chars"], str(STEPS[int(r["step"])]["prompt_chars"]))
        self.assertEqual([st["calls_served"] for st in stats], [3, 2])
        self.assertEqual(len(out.strip().splitlines()), 5)

    def test_the_text_is_built_before_the_steps_clock_starts(self) -> None:
        # The build of the text is made 0.5 s slow. The server answers after 40 ms, so a step's two
        # times stay far under 0.5 s when the clock starts after the build.
        f0 = write_fleet(self.tmp / "f0.json", probe_fleet(0, STEPS[:2], [0, 100]))
        real = c8_probe.probe_prompt

        def slow_prompt(seed: int, chars: int) -> str:
            time.sleep(0.5)
            return real(seed, chars)

        c8_probe.probe_prompt = slow_prompt
        try:
            with Server(f0, self.tmp / "l0.jsonl") as s0:
                rc, _out, err = run_probe(self.files(STEPS[:2], [s0.url]))
        finally:
            c8_probe.probe_prompt = real
        self.assertEqual(rc, 0, err)
        rows = read_csv_rows(self.tmp / "raw" / "c8_probe_t_n0.csv")
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertGreaterEqual(float(r["total_ms"]), 40.0)
            self.assertLess(float(r["total_ms"]), 400.0)
            self.assertLess(float(r["ttft_ms"]), 400.0)

    def test_a_probe_that_is_stopped_keeps_the_rows_of_the_steps_it_made(self) -> None:
        f0 = write_fleet(self.tmp / "f0.json", probe_fleet(0, STEPS, [0, 100, 100]))
        steps = [s for s in STEPS if s["server"] == 0]
        real = c8_probe.stream_completion_with_usage
        calls = []

        def stopped_at_the_third(**kwargs: Any) -> Any:
            calls.append(kwargs["agent_id"])
            if len(calls) == 3:
                raise KeyboardInterrupt
            return real(**kwargs)

        c8_probe.stream_completion_with_usage = stopped_at_the_third
        try:
            with Server(f0, self.tmp / "l0.jsonl") as s0, self.assertRaises(KeyboardInterrupt):
                run_probe(self.files(steps, [s0.url]))
        finally:
            c8_probe.stream_completion_with_usage = real
        rows = read_csv_rows(self.tmp / "raw" / "c8_probe_t_n0.csv")
        self.assertEqual([(r["step"], r["ok"]) for r in rows], [("0", "1"), ("1", "1")])

    def test_a_step_with_the_seed_of_an_earlier_step_sends_its_prompt_again(self) -> None:
        self.assertEqual(c8_probe.probe_prompt(5, 400), c8_probe.probe_prompt(5, 400))
        self.assertEqual(len(c8_probe.probe_prompt(5, 400)), 400)
        self.assertTrue(c8_probe.probe_prompt(5, 800).startswith(c8_probe.probe_prompt(5, 400)))
        self.assertNotEqual(c8_probe.probe_prompt(5, 400), c8_probe.probe_prompt(6, 400))

    def test_a_step_that_fails_has_its_row_and_exit_code_1(self) -> None:
        steps = [dict(STEPS[0]), dict(STEPS[1], max_tokens=7)]  # the second asks for another count: 409
        f0 = write_fleet(self.tmp / "f0.json", probe_fleet(0, STEPS[:2], [0, 100]))
        with Server(f0, self.tmp / "l0.jsonl") as s0:
            rc, _out, err = run_probe(self.files(steps, [s0.url]))
        self.assertEqual(rc, 1, err)
        rows = read_csv_rows(self.tmp / "raw" / "c8_probe_t_n0.csv")
        self.assertEqual([r["ok"] for r in rows], ["1", "0"])
        self.assertIn("HTTPError", rows[1]["error"])
        self.assertEqual((rows[1]["ttft_ms"], rows[1]["usage_prompt_tokens"], rows[1]["cached_tokens"]), ("", "", ""))

    def test_bad_inputs_send_nothing(self) -> None:
        url = "http://127.0.0.1:9"
        cases = [
            ([dict(STEPS[0], server=1)], "names server 1"),
            ([dict(STEPS[0], case="hit")], "case must be one of"),
            ([STEPS[0], STEPS[0]], "two steps have the number 0"),
            ([dict(STEPS[0], prompt_chars=0)], "prompt_chars of 1"),
            ([{k: v for k, v in STEPS[0].items() if k != "seed"}], "exactly the keys"),
            ([], "at least one step"),
        ]
        for steps, text in cases:
            with self.subTest(text=text):
                rc, _out, err = run_probe(self.files(steps, [url]))
                self.assertEqual(rc, 2)
                self.assertIn(text, err)
                self.assertFalse((self.tmp / "raw" / "c8_probe_t_n0.csv").exists())


class TestStandInOptions(unittest.TestCase):
    """--cached-tokens and --metrics-counters are test C's. Without them the stand-in is as for E1."""

    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory(prefix="c8s_")
        self.tmp = Path(self.td.name)
        self.fleet = write_fleet(self.tmp / "f.json", probe_fleet(0, STEPS, [0, 100, 100]))

    def tearDown(self) -> None:
        self.td.cleanup()

    def usage_of(self, body: bytes) -> dict[str, Any]:
        chunks = [json.loads(x[6:]) for x in body.decode().split("\n") if x.startswith("data: {")]
        return [c for c in chunks if not c["choices"]][0]["usage"]

    def test_without_the_options_the_answer_and_metrics_are_those_of_an_e1_cell(self) -> None:
        with Server(self.fleet, self.tmp / "l0.jsonl") as s:
            _st, _h, body, _ms = post(s.url, completion_payload("c8probe-s0", 4))
            metrics = s.get("/metrics")[2].decode()
        self.assertEqual(self.usage_of(body), {"prompt_tokens": 100, "total_tokens": 104, "completion_tokens": 4})
        plain = standin.StandIn({}, {"workload_id": "", "workload_sha": "", "agents": 1, "calls": 0})
        self.assertEqual(metrics, plain.metrics_text())
        self.assertNotIn("tiering", metrics)

    def test_with_the_options(self) -> None:
        with Server(self.fleet, self.tmp / "l1.jsonl", extra=("--cached-tokens", "--metrics-counters")) as s:
            post(s.url, completion_payload("c8probe-s0", 4))
            _st, _h, body, _ms = post(s.url, completion_payload("c8probe-s0", 4))
            metrics = s.get("/metrics")[2].decode()
        self.assertEqual(self.usage_of(body)["prompt_tokens_details"], {"cached_tokens": 100})
        from benchmarks import messy_real_world_stress as messy

        got = messy.parse_metrics_lines(metrics, messy.C8_METRIC_LINES)
        self.assertEqual((got["prefix_queries"], got["prefix_hits"], got["ext_queries"]), (200, 100, 100))
        self.assertEqual((got["queue_time_count"], got["preemptions"]), (2, 0))
        # The file tier's line, not the CPU tier's: 100 // 32 = 3 chunks; 100 // 16 = 6 on "0:primary".
        self.assertEqual(got["tier_chunk_hits"], 3)
        self.assertEqual(got["tier_read_mb"], 6.0)
        samples = messy.parse_metrics_lines(metrics, messy.C8_SAMPLE_LINES)
        self.assertEqual(samples, {"requests_waiting": 0, "requests_running": 0, "kv_usage": 0})


if __name__ == "__main__":
    unittest.main()
