"""The scheduler keys in the fleet harness (E-KV-1d).

`--sched` names the key by its row token: vft is the helper's default key
(deadline); srpf, aging, attained and vtc are the other keys; fcfs stamps
nothing. The helper stamps each request once, the harness reports each
finished request to it, and the row takes the helper's own words.

The default key stamps as before: the harness calls the helper with the
arguments of the base commit, and the integer goes to the server unchanged.
"""

from __future__ import annotations

import copy
import json
import shlex
import tempfile
import unittest
from pathlib import Path

from benchmarks import e_kv_1b_commands as kv1b
from benchmarks import messy_real_world_stress as messy
from copack_agents.priority_proxy import PrioritySchedulerHelper
from harness_fleet_stubs import (
    BASE_COMMIT, load_messy_at, parse_dry, read_csv_rows, run_batch_on, run_main, run_script_on_stubs, script_text_at,
)

FLEET_PATH = Path(__file__).resolve().parent / "data" / "fleet-example.json"
DELTA = ["--mode", "delta", "--evict", "phase_eta_v1", "--io-gate", "--admit-order", "warm"]


class Stamps:
    """Record every call of the helper's compute_priority, for the time of a `with` block."""

    def __init__(self, epoch: float | None = None) -> None:
        # The helper takes its start from the real clock when it is made. A test that
        # gives the helper the test's clock also gives it the start of that clock.
        self.epoch = epoch

    def __enter__(self) -> "Stamps":
        self.calls: list[dict] = []
        self.real = PrioritySchedulerHelper.compute_priority
        outer = self

        def recording(helper, *args, **kwargs):
            outer.helper = helper
            if outer.epoch is not None:
                helper._epoch_ts = outer.epoch
            out = outer.real(helper, *args, **kwargs)
            outer.calls.append({"agent": args[0], "args": args[1:], "kwargs": dict(kwargs),
                                "key": helper.sched_key, "stamp": out})
            return out

        PrioritySchedulerHelper.compute_priority = recording
        return self

    def __exit__(self, *exc) -> None:
        PrioritySchedulerHelper.compute_priority = self.real

    def by_agent(self, field: str) -> dict[str, list]:
        out: dict[str, list] = {}
        for c in self.calls:
            out.setdefault(c["agent"], []).append(c[field])
        return out


def priorities(rec) -> dict[str, list]:
    out: dict[str, list] = {}
    for e in rec.events:
        if e["kind"] == "llm_call":
            out.setdefault(e["agent"], []).append(e["priority"])
    return out


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_keys_")
        self.tmp = Path(self._tmp.name)
        self.runs = 0

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_cell(self, *argv: str) -> tuple[dict, dict, Stamps]:
        self.runs += 1
        with Stamps() as stamps:
            r = run_main(messy, self.tmp / f"run{self.runs}", DELTA + list(argv))
        self.assertIsNone(r["error"], r["error"])
        self.assertEqual(r["rc"], 0, r["stderr"][-400:])
        rows = read_csv_rows(r["out_csv"])
        self.assertEqual(len(rows), 1)
        return rows[0], r, stamps


class TestDefaultKeyStampsAsBefore(Case):
    def test_same_helper_calls_as_the_base_commit(self) -> None:
        base = load_messy_at(BASE_COMMIT)
        runs = []
        for module, name in ((base, "base"), (messy, "head")):
            with Stamps() as stamps:
                rec, row = run_batch_on(module, 6, 42, self.tmp / name, "coloc_v24", use_priority=True)
            self.assertEqual(row["errors"], 0)
            runs.append((stamps, rec, row))
        (b, _, _), (h, rec, row) = runs
        self.assertGreater(len(h.calls), 6)
        self.assertEqual({c["key"] for c in h.calls}, {"deadline"})
        # The same arguments for every request of every agent: the new-token count and the warm flag.
        self.assertEqual(h.by_agent("args"), b.by_agent("args"))
        self.assertEqual(h.by_agent("kwargs"), b.by_agent("kwargs"))
        self.assertEqual({tuple(c["kwargs"]) for c in h.calls}, {("warm_in_cpu_kv",)})
        # The integer goes to the server as the helper gave it.
        self.assertEqual(priorities(rec), h.by_agent("stamp"))
        self.assertEqual((row["sched"], row["sched_stamps"]), ("vft", row["completed_turns"]))

    def test_vft_cell_and_the_replay(self) -> None:
        for argv in (["--n-list", "3"], ["--fleet-file", str(FLEET_PATH)]):
            row, r, stamps = self.run_cell("--sched", "vft", *argv)
            self.assertEqual({c["key"] for c in stamps.calls}, {"deadline"})
            self.assertEqual(priorities(r["rec"]), stamps.by_agent("stamp"))
            self.assertEqual((row["sched"], row["sched_stamps"], row["sched_service_reports"]),
                             ("vft", row["completed_turns"], row["completed_turns"]), argv)


class TestEachKey(Case):
    def test_each_key_stamps_every_request_once(self) -> None:
        self.assertEqual(sorted(messy.SCHED_CHOICES), sorted(["fcfs", "srpf", "vft", "aging", "attained", "vtc"]))
        for token in ("srpf", "aging", "attained", "vtc"):
            for argv in (["--n-list", "3"], ["--fleet-file", str(FLEET_PATH)]):
                row, r, stamps = self.run_cell("--sched", token, *argv)
                self.assertEqual({c["key"] for c in stamps.calls}, {token})
                self.assertEqual(priorities(r["rec"]), stamps.by_agent("stamp"))
                self.assertGreater(int(row["completed_turns"]), 0)
                # The two void rules of E-KV-1d can be read from the row alone.
                self.assertEqual((row["sched"], row["sched_stamps"], row["sched_service_reports"]),
                                 (token, row["completed_turns"], row["completed_turns"]), (token, argv))
                self.assertEqual(row["end_cause"], "target_reached")

    def test_srpf_is_the_new_token_count_as_before(self) -> None:
        _, r, stamps = self.run_cell("--sched", "srpf", "--n-list", "3")
        for call in stamps.calls:
            self.assertEqual(call["stamp"], call["args"][0])

    def test_attained_counts_the_service_that_the_harness_reports(self) -> None:
        # The stub stream gives the first token at 20 ms and the last at 50 ms: 30 ms of service a call.
        _, r, stamps = self.run_cell("--sched", "attained", "--n-list", "3")
        for agent, values in stamps.by_agent("stamp").items():
            self.assertEqual(values, [30 * k for k in range(len(values))], agent)

    def test_fcfs_stamps_nothing(self) -> None:
        row, r, stamps = self.run_cell("--sched", "fcfs", "--n-list", "3")
        self.assertEqual(stamps.calls, [])
        self.assertEqual({p for v in priorities(r["rec"]).values() for p in v}, {None})
        self.assertEqual((row["sched"], row["sched_stamps"]), ("fcfs", "0"))

    def test_unknown_key_is_refused_before_anything_starts(self) -> None:
        for name in ("fair", "deadline", "VTC", ""):
            self.runs += 1
            r = run_main(messy, self.tmp / f"run{self.runs}", DELTA + ["--sched", name, "--n-list", "2"])
            self.assertEqual(r["rc"], 2, name)
            self.assertEqual(r["rec"].events, [])


# A made-up arrival list: (arrival in ms, new prompt tokens of the first call).
# Arrival order is m0 m1 m2 m3. Shortest prompt first is m3 m2 m1 m0.
# The aging key (arrival ms + 2 ms for each new token) gives 8000, 7000, 6000, 9400: m2 m1 m0 m3.
ARRIVALS = ((0, 4000), (1000, 3000), (5000, 500), (9000, 200))


def made_up_fleet(arrivals=ARRIVALS) -> dict:
    """Each agent: a first call of its size, then, 100 ms after the answer, a second call with 400 new tokens."""
    fleet = copy.deepcopy(json.loads(FLEET_PATH.read_text(encoding="utf-8")))
    model = fleet["agents"][0]
    agents = []
    for i, (arrival, toks) in enumerate(arrivals):
        agent = copy.deepcopy(model)
        agent.update(agent_id=f"m{i}", numeric_id=i + 1, arrival_ms=float(arrival), session_ref=f"made-up-{i}")
        first = dict(model["calls"][0], prompt_tokens=toks, cached_tokens=0, output_tokens=10,
                     gap_ms=0.0, tool=None, gap_after_tool_ms=0.0)
        second = dict(model["calls"][1], prompt_tokens=toks + 400, cached_tokens=toks, output_tokens=10,
                      gap_ms=100.0, tool=None, gap_after_tool_ms=0.0)
        agent["calls"] = [first, second]
        agents.append(agent)
    fleet["agents"] = agents
    return fleet


class TestKeysThroughTheHarness(Case):
    """The made-up list goes through the harness's replay loop; the helper's clock is the test's clock."""

    def run_fleet(self, token: str, fleet: dict, fail_agent: str = "") -> tuple[dict, Stamps]:
        import copack_agents.priority_proxy as proxy

        path = self.tmp / f"fleet{self.runs}.json"
        path.write_text(json.dumps(fleet), encoding="utf-8")
        real_time = proxy.time

        def setup(rec) -> None:
            proxy.time = rec.clock  # the helper reads the same clock as the agent that calls it
            if fail_agent:
                real_stream = messy.stream_completion_with_usage

                def stream(**kwargs):
                    if kwargs["agent_id"] == fail_agent:
                        raise TimeoutError("timed out")
                    return real_stream(**kwargs)

                messy.stream_completion_with_usage = stream

        self.runs += 1
        try:
            with Stamps(epoch=0.0) as stamps:
                r = run_main(messy, self.tmp / f"run{self.runs}",
                             DELTA + ["--sched", token, "--fleet-file", str(path)], setup=setup)
        finally:
            proxy.time = real_time
        self.assertIsNone(r["error"], r["error"])
        self.assertEqual(r["rc"], 0, r["stderr"][-400:])
        self.assertEqual(priorities(r["rec"]), {a: v for a, v in stamps.by_agent("stamp").items()
                                                if a != fail_agent} if fail_agent else stamps.by_agent("stamp"))
        return read_csv_rows(r["out_csv"])[0], stamps

    def test_aging_gives_the_order_of_its_rule(self) -> None:
        row, stamps = self.run_fleet("aging", made_up_fleet())
        got = stamps.by_agent("stamp")
        first = {a: v[0] for a, v in got.items()}
        # Arrival in ms plus 2 ms for each new token, on one clock for all agents.
        want = {f"m{i}": arrival + 2 * toks for i, (arrival, toks) in enumerate(ARRIVALS)}
        zero = first["m0"] - want["m0"]
        self.assertEqual({a: v - zero for a, v in first.items()}, want)
        self.assertEqual(sorted(first, key=first.get), ["m2", "m1", "m0", "m3"])
        # The second call: 50 ms of answer and 100 ms of gap later, with 400 new tokens.
        self.assertEqual({a: v[1] - v[0] for a, v in got.items()},
                         {f"m{i}": 150 + 2 * 400 - 2 * toks for i, (_, toks) in enumerate(ARRIVALS)})
        self.assertEqual((row["sched"], row["sched_stamps"], row["completed_turns"]), ("aging", "8", "8"))

    def test_attained_gives_the_order_of_its_rule(self) -> None:
        # Each answer of the stub is 30 ms from the first token to the last.
        row, stamps = self.run_fleet("attained", made_up_fleet())
        self.assertEqual(stamps.by_agent("stamp"), {f"m{i}": [0, 30] for i in range(4)})
        self.assertEqual((row["sched"], row["sched_stamps"], row["sched_service_reports"]), ("attained", "8", "8"))

    def test_vtc_counts_new_input_once_and_output_twice(self) -> None:
        # One agent, so no lift: 4000 new tokens in, 10 tokens out, then 400 new tokens in.
        row, stamps = self.run_fleet("vtc", made_up_fleet(ARRIVALS[:1]))
        self.assertEqual(stamps.by_agent("stamp"), {"m0": [0, 4000 + 2 * 10]})
        self.assertEqual((row["sched"], row["sched_stamps"], row["sched_service_reports"]), ("vtc", "2", "2"))

    def test_a_request_that_ends_in_a_time_limit_is_reported_too(self) -> None:
        for token in ("vtc", "attained"):
            row, stamps = self.run_fleet(token, made_up_fleet(), fail_agent="m1")
            # m1 was stamped once and its request ran out of time; the other three made two calls each.
            self.assertEqual((row["end_cause"], row["errors"], row["completed_turns"]), ("ttft_limit", "1", "6"))
            self.assertEqual((row["sched_stamps"], row["sched_service_reports"]), ("7", "7"), token)
            # No agent is left as waiting, so the vtc key's lift still works.
            self.assertEqual(stamps.helper._vtc_outstanding, {}, token)

    def test_a_turn_with_no_answer_is_reported_too(self) -> None:
        def no_token(rec) -> None:
            messy.stream_vllm_completion = lambda **kwargs: (50.0, 50.0, 0)

        self.runs += 1
        with Stamps() as stamps:
            r = run_main(messy, self.tmp / f"run{self.runs}", DELTA + ["--sched", "vtc", "--n-list", "3"], setup=no_token)
        row = read_csv_rows(r["out_csv"])[0]
        self.assertEqual((row["end_cause"], row["sched_stamps"], row["sched_service_reports"]), ("harness_error", "3", "3"))
        self.assertEqual(stamps.helper._vtc_outstanding, {})


class TestScriptAndCommandLines(Case):
    def test_script_takes_a_key_cell_and_refuses_an_unknown_one(self) -> None:
        cells = "phase_eta_v1.aging.gate.warm,phase_eta_v1.attained.gate.warm,phase_eta_v1.vtc.gate.warm"
        out = run_script_on_stubs(script_text_at(), self.tmp / "a", args=("--dry-run", "--cells", cells, "--n-list", "48"))
        self.assertEqual(out["rc"], 0, out["stderr"][-400:])
        dry = parse_dry(out["stdout"])
        self.assertEqual(len(dry), 3)
        for label, entry in dry.items():
            token = label.split(".")[1]
            argv = entry["harness_argv"]
            self.assertEqual(argv[argv.index("--sched") + 1], token)
            server = entry["server_argv"]
            self.assertEqual(server[server.index("--scheduling-policy") + 1], "priority")
            self.assertEqual(entry["harness-check"], "ok")
        bad = run_script_on_stubs(script_text_at(), self.tmp / "b",
                                  args=("--dry-run", "--cells", "phase_eta_v1.fair.gate.warm", "--n-list", "48"))
        self.assertEqual(bad["rc"], 2)
        self.assertIn("bad cell 'phase_eta_v1.fair.gate.warm'", bad["stderr"])
        self.assertNotIn("server-argv", bad["stdout"])

    def test_command_lines_of_e_kv_1d(self) -> None:
        main = kv1b.command_lines("fleets", "raw/access", files="long")
        keys = kv1b.command_lines("fleets", "raw/access", experiment="E-KV-1d", files="long")
        self.assertEqual((len(main), len(keys)), (10, 10))
        self.assertEqual(kv1b.cells("E-KV-1d"), [f"phase_eta_v1.{k}.gate.warm" for k in ("srpf", "aging", "attained", "vtc")])
        for a, b in zip(main, keys):
            wa, wb = shlex.split(a), shlex.split(b)
            self.assertEqual((wa[0], wb[0]), ("COPACK_EXPERIMENT_ID=E11b", "COPACK_EXPERIMENT_ID=E11d"))
            oa, ob = dict(zip(wa[3::2], wa[4::2])), dict(zip(wb[3::2], wb[4::2]))
            self.assertEqual(ob.pop("--cells").split(","), kv1b.cells("E-KV-1d"))
            oa.pop("--cells")
            # The same seed, the same fleet file and the same expected hash as the E-KV-1b call.
            self.assertEqual(oa, ob)
        with self.assertRaises(ValueError):
            kv1b.command_lines("fleets", "raw/access", experiment="E-KV-9")


if __name__ == "__main__":
    unittest.main()
