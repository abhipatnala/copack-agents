"""Scheduler keys of the client helper (experiment E-KV-1d).

Each test stamps a made-up arrival list once per request and compares the
integers, and the order they give, with numbers worked out by hand from the
key's rule. The order of a waiting queue is vLLM's: smaller integer first,
equal integers in arrival order.
"""

from __future__ import annotations

import random
import subprocess
import sys
import unittest
from pathlib import Path

import copack_agents.priority_proxy as pp
from copack_agents.priority_proxy import PrioritySchedulerHelper
from copack_agents.vllm_phase_policy import PHASE_THINKING

REPO = Path(__file__).resolve().parents[1]
EPOCH = 500.0
# The names are read from the module in each test, so that at a commit without
# the keys every test fails by itself and not the whole file on import.
ALL_KEYS = ("deadline", "srpf", "aging", "attained", "vtc")


def helper(key: str | None = None, **kw) -> PrioritySchedulerHelper:
    h = PrioritySchedulerHelper(**kw) if key is None else PrioritySchedulerHelper(sched_key=key, **kw)
    h._epoch_ts = EPOCH
    return h


def queue_order(names: list[str], pris: list[int]) -> list[str]:
    """Order in which vLLM serves requests that all wait: (priority, arrival)."""
    return [names[i] for i in sorted(range(len(pris)), key=lambda i: (pris[i], i))]


def deadline_rule(elapsed_ms: float, toks: int, warm: bool, wait_s: float, deferrals: int) -> int:
    """The deadline rule that the helper had before it took other keys, written
    again here with its default constants."""
    score = elapsed_ms + min(20000.0, (max(0, toks) / 1000.0) * 2000.0)
    if warm:
        score -= 5000.0
    score -= min(25000.0, max(0.0, wait_s) * 1000.0 + deferrals * 2000.0)
    return int(round(score))


class TestKeyNames(unittest.TestCase):
    def test_the_names_a_run_script_passes(self) -> None:
        self.assertEqual(pp.SCHED_KEYS, ALL_KEYS)
        self.assertEqual(pp.DEFAULT_SCHED_KEY, "deadline")

    def test_check_gives_the_row_token(self) -> None:
        self.assertEqual(
            [pp.check_sched_key(k) for k in ALL_KEYS], ["vft", "srpf", "aging", "attained", "vtc"]
        )

    def test_unknown_name_is_refused_by_the_check(self) -> None:
        for bad in ("fifo", "VTC", "Deadline", "", " vtc", "vft", "priority", None, 3, ["vtc"]):
            with self.assertRaises(ValueError, msg=repr(bad)) as ctx:
                pp.check_sched_key(bad)
            for k in ALL_KEYS:
                self.assertIn(k, str(ctx.exception))

    def test_unknown_name_is_refused_when_the_helper_is_made(self) -> None:
        for bad in ("fifo", "VTC", "", "vft"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                PrioritySchedulerHelper(sched_key=bad)

    def test_a_run_script_can_refuse_a_name_before_it_starts_a_server(self) -> None:
        def run(name: str) -> subprocess.CompletedProcess:
            return subprocess.run(
                [sys.executable, "-B", "-m", "copack_agents.priority_proxy", "--check-key", name],
                cwd=REPO, capture_output=True, text=True, timeout=60,
            )

        bad = run("plas")
        self.assertEqual(bad.returncode, 2)
        self.assertEqual(bad.stdout, "")
        self.assertIn("unknown scheduler key 'plas'", bad.stderr)
        self.assertNotIn("Traceback", bad.stderr)
        for key, token in (("deadline", "vft"), ("vtc", "vtc")):
            good = run(key)
            self.assertEqual((good.returncode, good.stdout.strip(), good.stderr), (0, token, ""))


class TestDefaultKey(unittest.TestCase):
    def test_default_is_the_deadline_key(self) -> None:
        self.assertEqual(PrioritySchedulerHelper().sched_key, "deadline")
        self.assertEqual(PrioritySchedulerHelper().sched_row()["sched"], "vft")

    def _hand_numbers(self, h: PrioritySchedulerHelper) -> None:
        # 10 s after the start, 2,000 new tokens: 10,000 + 4,000.
        self.assertEqual(h.compute_priority("a", 2000, now_ts=510.0), 14000)
        # Warm: 5,000 less.
        self.assertEqual(h.compute_priority("a", 2000, warm_in_cpu_kv=True, now_ts=510.0), 9000)
        # 15,000 new tokens would be 30,000; the cap makes it 20,000.
        self.assertEqual(h.compute_priority("b", 15000, now_ts=530.0), 50000)
        # 3 s of client wait: 3,000 less.
        self.assertEqual(h.compute_priority("c", 500, wait_elapsed_s=3.0, now_ts=501.0), -1000)

    def _random_list(self, h: PrioritySchedulerHelper) -> None:
        rng = random.Random(7)
        deferrals = {f"ag{i}": 0 for i in range(6)}
        now = EPOCH
        stamps = 0
        for _ in range(600):
            aid = f"ag{rng.randrange(6)}"
            if rng.random() < 0.2:
                ttft = rng.choice((0.1, 1.0, 2.5, 9.0, 40.0))
                h.observe_ttft(aid, ttft)
                if ttft > max(2.0, h._queue_wait_ewma_s * 1.35):
                    deferrals[aid] += 1
                else:
                    deferrals[aid] = max(0, deferrals[aid] - 1)
                continue
            now += rng.choice((0.0, 0.004, 0.25, 3.0, 61.0))
            toks = rng.choice((0, 1, 256, 999, 4000, 10000, 10001, 32768))
            warm = rng.random() < 0.5
            wait = rng.choice((0.0, 0.0, 0.7, 12.0, 90.0))
            want = deadline_rule((now - EPOCH) * 1000.0, toks, warm, wait, deferrals[aid])
            got = h.compute_priority(aid, toks, warm_in_cpu_kv=warm, wait_elapsed_s=wait, now_ts=now)
            self.assertEqual(got, want)
            stamps += 1
        self.assertGreater(stamps, 400)
        self.assertGreater(max(deferrals.values()), 0)

    # These two pass on the helper before it took other keys too: they show that
    # the rule written in this file is that helper's rule, and that the default
    # helper still gives it.
    def test_default_helper_gives_the_hand_numbers_of_the_deadline_rule(self) -> None:
        self._hand_numbers(helper())

    def test_default_helper_gives_the_integers_of_the_deadline_rule_on_a_random_list(self) -> None:
        self._random_list(helper())

    def test_the_key_named_deadline_gives_the_same_hand_numbers(self) -> None:
        self._hand_numbers(helper("deadline"))

    def test_the_key_named_deadline_gives_the_same_integers_on_a_random_list(self) -> None:
        self._random_list(helper("deadline"))

    def test_a_finish_report_changes_no_deadline(self) -> None:
        h, ref = helper(), helper()
        h.observe_service("a", 99.0, output_tokens=100000)
        h.observe_service("b", 0.5)
        for aid, toks, t in (("a", 2000, 510.0), ("b", 300, 511.0), ("c", 9000, 512.0)):
            self.assertEqual(h.compute_priority(aid, toks, now_ts=t), ref.compute_priority(aid, toks, now_ts=t))

    def test_the_phase_payload_has_no_new_key(self) -> None:
        h = helper()
        h.set_agent_phase("a", PHASE_THINKING, est_prefill_toks=2000)
        h.compute_priority("a", 2000, now_ts=510.0)
        payload = h.snapshot_phase_payload()
        self.assertEqual(sorted(payload), ["_meta", "agents"])
        self.assertEqual(
            sorted(payload["_meta"]), ["inflight", "priority_enabled", "queue_wait_ewma_s", "tool_dur_ewma_s"]
        )
        self.assertEqual(
            sorted(payload["agents"]["a"]),
            ["est_prefill_toks", "eta_is_deadline", "eta_s", "expected_tool_s", "phase", "ts"],
        )


class TestShortestPromptFirst(unittest.TestCase):
    """srpf: the integer is the number of new prompt tokens. Nothing else counts."""

    ARRIVALS = [("a", 501.0, 9000), ("b", 502.0, 300), ("c", 503.0, 4000), ("d", 504.0, 300), ("e", 505.0, 0)]

    def test_order_by_hand(self) -> None:
        h = helper("srpf")
        pris = [h.compute_priority(a, toks, now_ts=t) for a, t, toks in self.ARRIVALS]
        self.assertEqual(pris, [9000, 300, 4000, 300, 0])
        # e has the shortest prompt. b and d tie, and b came first.
        self.assertEqual(queue_order([a for a, _, _ in self.ARRIVALS], pris), ["e", "b", "d", "c", "a"])

    def test_arrival_time_warmth_and_wait_do_not_count(self) -> None:
        h = helper("srpf")
        self.assertEqual(h.compute_priority("a", 700, now_ts=501.0), 700)
        self.assertEqual(h.compute_priority("a", 700, warm_in_cpu_kv=True, wait_elapsed_s=30.0, now_ts=9000.0), 700)

    def test_equal_prompts_keep_arrival_order(self) -> None:
        h = helper("srpf")
        names = ["a", "b", "c", "d"]
        pris = [h.compute_priority(n, 1024, now_ts=501.0 + i) for i, n in enumerate(names)]
        self.assertEqual(pris, [1024] * 4)
        self.assertEqual(queue_order(names, pris), names)

    def test_a_negative_token_count_is_zero(self) -> None:
        self.assertEqual(helper("srpf").compute_priority("a", -5, now_ts=501.0), 0)


class TestAgingKey(unittest.TestCase):
    """aging: arrival time in ms plus 2 ms for each new prompt token. No cap, no bonus."""

    ARRIVALS = [
        ("a", 501.0, 9000),   # 1,000 + 18,000
        ("b", 502.0, 300),    # 2,000 + 600
        ("c", 503.0, 4000),   # 3,000 + 8,000
        ("d", 504.0, 300),    # 4,000 + 600
        ("f", 506.0, 6500),   # 6,000 + 13,000, the same as a
        ("e", 530.0, 15000),  # 30,000 + 30,000 (the deadline key caps the size term at 20,000)
    ]

    def test_order_by_hand(self) -> None:
        h = helper("aging")
        pris = [h.compute_priority(a, toks, now_ts=t) for a, t, toks in self.ARRIVALS]
        self.assertEqual(pris, [19000, 2600, 11000, 4600, 19000, 60000])
        self.assertEqual(queue_order([a for a, _, _ in self.ARRIVALS], pris), ["b", "d", "c", "a", "f", "e"])

    def test_no_cap_no_warm_bonus_no_wait_credit(self) -> None:
        h = helper("aging")
        # The deadline key gives 50,000 here (cap), 45,000 warm and 20,000 after a 25 s wait.
        self.assertEqual(h.compute_priority("e", 15000, now_ts=530.0), 60000)
        self.assertEqual(h.compute_priority("e", 15000, warm_in_cpu_kv=True, now_ts=530.0), 60000)
        self.assertEqual(h.compute_priority("e", 15000, wait_elapsed_s=25.0, now_ts=530.0), 60000)
        for _ in range(5):
            h.observe_ttft("e", 60.0)  # deferrals of the deadline key
        self.assertEqual(h.compute_priority("e", 15000, now_ts=530.0), 60000)

    def test_the_weight_is_the_helpers_size_weight(self) -> None:
        h = helper("aging", srpf_ms_per_1k_toks=500.0)
        self.assertEqual(h.compute_priority("a", 9000, now_ts=501.0), 1000 + 4500)

    def test_equal_arrival_and_size_keep_arrival_order(self) -> None:
        h = helper("aging")
        names = ["a", "b", "c"]
        pris = [h.compute_priority(n, 512, now_ts=501.0) for n in names]
        self.assertEqual(pris, [2024] * 3)
        self.assertEqual(queue_order(names, pris), names)


class TestAttainedServiceKey(unittest.TestCase):
    """attained: the integer is the agent's reported service so far, in ms."""

    def test_order_by_hand(self) -> None:
        h = helper("attained")
        pris = []
        pris.append(h.compute_priority("a", 5000, now_ts=501.0))   # a has no service yet: 0
        pris.append(h.compute_priority("b", 100, now_ts=502.0))    # b has none: 0
        h.observe_service("a", 12.5)
        h.observe_service("b", 0.4)
        pris.append(h.compute_priority("a", 200, now_ts=520.0))    # 12,500
        pris.append(h.compute_priority("b", 8000, now_ts=521.0))   # 400
        pris.append(h.compute_priority("c", 100, now_ts=522.0))    # c is new: 0
        h.observe_service("b", 3.0)
        pris.append(h.compute_priority("b", 50, now_ts=530.0))     # 400 + 3,000
        self.assertEqual(pris, [0, 0, 12500, 400, 0, 3400])
        # The last four wait together. c has no service, then b's two requests, then a.
        # b's 8,000-token prompt goes before a's 200-token prompt: size does not count.
        self.assertEqual(queue_order(["a2", "b2", "c1", "b3"], pris[2:]), ["c1", "b2", "b3", "a2"])

    def test_agents_without_service_keep_arrival_order(self) -> None:
        h = helper("attained")
        names = ["a", "b", "c"]
        pris = [h.compute_priority(n, 1000 * (3 - i), now_ts=501.0 + i) for i, n in enumerate(names)]
        self.assertEqual(pris, [0, 0, 0])
        self.assertEqual(queue_order(names, pris), names)

    def test_one_agent_alone_is_served_in_arrival_order(self) -> None:
        h = helper("attained")
        pris = []
        for i, service in enumerate((2.0, 0.0, 7.25)):
            pris.append(h.compute_priority("solo", 4000 - 1000 * i, now_ts=501.0 + i))
            h.observe_service("solo", service)
        self.assertEqual(pris, [0, 2000, 2000])
        self.assertEqual(queue_order(["r1", "r2", "r3"], pris), ["r1", "r2", "r3"])

    def test_a_negative_service_time_counts_as_zero(self) -> None:
        h = helper("attained")
        h.observe_service("a", -3.0)
        self.assertEqual(h.compute_priority("a", 100, now_ts=501.0), 0)


class TestTokenCounterKey(unittest.TestCase):
    """vtc: the integer is the agent's token counter (input x 1 at the stamp,
    output x 2 at the finish report). An agent that comes back with no request
    outstanding is lifted to the smallest counter of the agents that have one,
    or, if no agent has one, to the counter of the agent that finished last."""

    def test_order_by_hand(self) -> None:
        h = helper("vtc")
        # 1. a, 300 tokens. Nobody is outstanding and nobody finished: no lift. Key 0, a = 300.
        self.assertEqual(h.compute_priority("a", 300, now_ts=501.0), 0)
        # 2. b, 1,000 tokens. a is outstanding with 300: b is lifted to 300. Key 300, b = 1,300.
        self.assertEqual(h.compute_priority("b", 1000, now_ts=502.0), 300)
        # 3. a finishes with 100 output tokens: a = 300 + 200 = 500.
        h.observe_service("a", 1.0, output_tokens=100)
        # 4. a, 200 tokens. Only b is outstanding (1,300): a is lifted from 500. Key 1,300, a = 1,500.
        self.assertEqual(h.compute_priority("a", 200, now_ts=503.0), 1300)
        # 5. c is new, 50 tokens. Outstanding: a = 1,500, b = 1,300. Key 1,300, c = 1,350.
        self.assertEqual(h.compute_priority("c", 50, now_ts=504.0), 1300)
        # 6. b finishes with 400 output tokens: b = 2,100. a with 10: 1,520. c with 0: 1,350.
        h.observe_service("b", 1.0, output_tokens=400)
        h.observe_service("a", 1.0, output_tokens=10)
        h.observe_service("c", 1.0, output_tokens=0)
        # 7. Four requests arrive and wait together.
        pris = []
        # d is new, 70 tokens. Nobody is outstanding; c finished last with 1,350. Key 1,350, d = 1,420.
        pris.append(h.compute_priority("d", 70, now_ts=510.0))
        # b, 100 tokens. Outstanding: d = 1,420. b keeps 2,100. Key 2,100, b = 2,200.
        pris.append(h.compute_priority("b", 100, now_ts=511.0))
        # a, 5,000 tokens. Outstanding: d = 1,420, b = 2,200. a keeps 1,520. Key 1,520, a = 6,520.
        pris.append(h.compute_priority("a", 5000, now_ts=512.0))
        # c, 10 tokens. Smallest outstanding counter is d's 1,420: c is lifted from 1,350. Key 1,420.
        pris.append(h.compute_priority("c", 10, now_ts=513.0))
        self.assertEqual(pris, [1350, 2100, 1520, 1420])
        self.assertEqual(queue_order(["d", "b", "a", "c"], pris), ["d", "c", "a", "b"])

    def test_an_agent_with_a_request_outstanding_is_not_lifted(self) -> None:
        h = helper("vtc")
        self.assertEqual(h.compute_priority("a", 100, now_ts=501.0), 0)      # a = 100
        self.assertEqual(h.compute_priority("b", 900, now_ts=502.0), 100)    # lifted to 100, b = 1,000
        # a stamps again before its first request finished: key is its own counter, 100, not b's.
        self.assertEqual(h.compute_priority("a", 100, now_ts=503.0), 100)    # a = 200

    def test_idle_time_banks_no_credit(self) -> None:
        h = helper("vtc")
        for i in range(10):                                                  # b works alone
            h.compute_priority("b", 1000, now_ts=501.0 + i)
            h.observe_service("b", 1.0, output_tokens=500)
        self.assertEqual(h.compute_priority("b", 1000, now_ts=520.0), 20000)
        # a was idle the whole time. It starts at b's counter of now, 21,000, not at 0.
        self.assertEqual(h.compute_priority("a", 10, now_ts=521.0), 21000)

    def test_weights(self) -> None:
        h = helper("vtc", vtc_input_weight=2.0, vtc_output_weight=0.5)
        h.compute_priority("a", 100, now_ts=501.0)                           # a = 200
        h.observe_service("a", 1.0, output_tokens=30)                        # a = 215
        self.assertEqual(h.compute_priority("a", 1, now_ts=502.0), 215)

    def test_equal_counters_keep_arrival_order(self) -> None:
        h = helper("vtc")
        names = ["a", "b", "c"]
        pris = [h.compute_priority(n, 0, now_ts=501.0 + i) for i, n in enumerate(names)]
        self.assertEqual(pris, [0, 0, 0])
        self.assertEqual(queue_order(names, pris), names)

    def test_one_agent_alone_is_served_in_arrival_order(self) -> None:
        h = helper("vtc")
        pris = []
        for i in range(4):
            pris.append(h.compute_priority("solo", 100, now_ts=501.0 + i))
            h.observe_service("solo", 0.1, output_tokens=7)
        self.assertEqual(pris, [0, 114, 228, 342])
        self.assertEqual(queue_order(["r1", "r2", "r3", "r4"], pris), ["r1", "r2", "r3", "r4"])

    def test_a_finish_report_for_an_unknown_agent_is_harmless(self) -> None:
        h = helper("vtc")
        h.observe_service("ghost", 1.0, output_tokens=50)                    # ghost = 100, finished last
        # Nobody is outstanding; ghost finished last with 100.
        self.assertEqual(h.compute_priority("a", 10, now_ts=501.0), 100)


class TestEveryKey(unittest.TestCase):
    def test_an_empty_queue_and_one_request(self) -> None:
        for key in ALL_KEYS:
            h = helper(key)
            self.assertEqual(h.sched_row()["sched_stamps"], 0, key)
            self.assertEqual(queue_order([], []), [])
            pri = h.compute_priority("only", 1000, now_ts=501.0)
            self.assertIsInstance(pri, int, key)
            self.assertEqual(queue_order(["only"], [pri]), ["only"])
            self.assertEqual(h.sched_row()["sched_stamps"], 1, key)

    def test_the_first_request_of_each_key_by_hand(self) -> None:
        want = {"deadline": 3000, "srpf": 1000, "aging": 3000, "attained": 0, "vtc": 0}
        for key in ALL_KEYS:
            self.assertEqual(helper(key).compute_priority("only", 1000, now_ts=501.0), want[key], key)

    def test_the_row_names_the_key_that_ran(self) -> None:
        tokens = {"deadline": "vft", "srpf": "srpf", "aging": "aging", "attained": "attained", "vtc": "vtc"}
        for key in ALL_KEYS:
            h = helper(key)
            h.compute_priority("a", 100, now_ts=501.0)
            h.compute_priority("b", 100, now_ts=502.0)
            h.observe_service("a", 1.0, output_tokens=5)
            self.assertEqual(
                h.sched_row(), {"sched": tokens[key], "sched_stamps": 2, "sched_service_reports": 1}, key
            )

    def test_the_row_says_fcfs_when_the_helper_stamps_nothing(self) -> None:
        for key in ALL_KEYS:
            row = helper(key, priority_enabled=False).sched_row()
            self.assertEqual(row, {"sched": "fcfs", "sched_stamps": 0, "sched_service_reports": 0}, key)

    def test_a_second_stamp_of_one_request_shows_in_the_row(self) -> None:
        for key in ALL_KEYS:
            h = helper(key)
            h.compute_priority("a", 100, now_ts=501.0)
            h.compute_priority("a", 100, now_ts=501.0)
            self.assertEqual(h.sched_row()["sched_stamps"], 2, key)

    def test_only_the_deadline_key_publishes_a_deadline(self) -> None:
        for key in ALL_KEYS:
            h = helper(key)
            h.set_agent_phase("a", PHASE_THINKING, est_prefill_toks=2000)
            h.compute_priority("a", 2000, now_ts=510.0, publish_deadline=True)
            rec = h.snapshot_phase_payload()["agents"]["a"]
            if key == "deadline":
                self.assertTrue(rec["eta_is_deadline"])
                self.assertIsNotNone(rec["eta_s"])
            else:
                self.assertFalse(rec["eta_is_deadline"], key)
                self.assertIsNone(rec["eta_s"], key)

    def test_the_text_makes_no_fairness_or_starvation_claim(self) -> None:
        import inspect

        import copack_agents.priority_proxy as mod

        src = inspect.getsource(mod)
        self.assertIn("stamp-time form", src)
        for phrase in ("starvation-free", "Virtual Finish Time"):
            self.assertNotIn(phrase, src)


if __name__ == "__main__":
    unittest.main()
