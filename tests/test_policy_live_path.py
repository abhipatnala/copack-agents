"""The rebuilt rules on the live path, and the logged LRU level.

On a server the phase table is a shared file that the plugin must read
itself. These tests drive the plugin through the calls that vLLM 0.35.0
makes (against the stand-in base; vLLM is not run) with no eviction at
all, and check that the rules still learn each agent's gaps. They also
check that the hold's time-to-live uses the agent's blocks at the
eviction call, and that `lru_logged` evicts as the stock LRU class does.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks.vllm_standin import StandInChunk, StandInLRUCachePolicy, StandInReq, load_plugin_module
from copack_agents.access_log import ACCESS_LOG_ENV
from copack_agents.phase_shm import PhaseMapSHM
from copack_agents.vllm_phase_policy import PhaseAwareCachePolicy, RuleParams

from test_policy_lib import read_jsonl


def _plugin(td: str, mode: str, shm: Path | None = None, log: Path | None = None, capacity: int = 64) -> Any:
    mod = load_plugin_module()
    env = {"COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json"), "COPACK_POLICY_MODE": mode}
    if shm is not None:
        env["COPACK_PHASE_SHM_PATH"] = str(shm)
    if log is not None:
        env[ACCESS_LOG_ENV] = str(log)
        env["COPACK_KV_CHUNK_BYTES"] = "4096"
    with mock.patch.dict(os.environ, env):
        if log is None:
            os.environ.pop(ACCESS_LOG_ENV, None)
        if shm is None:
            os.environ.pop("COPACK_PHASE_SHM_PATH", None)
            os.environ.pop("COLOC_PHASE_SHM_PATH", None)
        return mod.VLLMPhaseAwareCachePolicy(cache_capacity=capacity)


class TestGapsWithNoEviction(unittest.TestCase):
    def _three_cycles(self, mode: str, publish_acting: bool) -> tuple[Any, list[float]]:
        """One agent, three requests with a gap of at least 30 ms after
        each, then a fourth request. No eviction call."""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "phases.shm"
            shm = PhaseMapSHM(path, create=True)
            try:
                pol = _plugin(td, mode, shm=path)
                req = StandInReq("a0", "r")
                for i in range(3):
                    key = b"k%d" % i
                    shm.set_agent("a0", "THINKING", time.monotonic())
                    pol.on_request_access([key], req)
                    pol.insert(key, StandInChunk(i), req)
                    time.sleep(0.01)
                    pol.on_request_finished([[key]], set(), set(), req)
                    if publish_acting:
                        shm.set_agent("a0", "ACTING", time.monotonic())
                    time.sleep(0.03)
                shm.set_agent("a0", "THINKING", time.monotonic())
                pol.on_request_access([b"k9"], req)
                self.assertEqual(pol._core.stats["evictions"], 0)
                self.assertEqual(pol._core.timing["evict_calls"], 0)
                st = pol._core._cyc["a0"]
                return pol._core._idle_share("a0", time.monotonic()), list(st.gaps)
            finally:
                shm.close()

    def test_the_rules_learn_gaps_from_the_request_calls(self) -> None:
        for mode in ("ttl_hold", "idle_share"):
            for publish_acting in (True, False):
                share, gaps = self._three_cycles(mode, publish_acting)
                self.assertEqual(len(gaps), 3, f"{mode} acting={publish_acting}")
                for gap in gaps:
                    self.assertGreaterEqual(gap, 0.03)
                    self.assertLess(gap, 1.0)
                # Requests of about 10 ms, gaps of about 30 ms.
                self.assertGreater(share, 0.5, f"{mode} acting={publish_acting}")

    def test_the_other_levels_read_the_table_at_an_eviction_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "phases.shm"
            shm = PhaseMapSHM(path, create=True)
            try:
                pol = _plugin(td, "phase_eta_v1", shm=path)
                shm.set_agent("a0", "THINKING", time.monotonic())
                pol.on_request_access([b"k"], StandInReq("a0", "r"))
                pol.on_request_finished([[b"k"]], set(), set(), StandInReq("a0", "r"))
                self.assertEqual(pol._core.stats["phase_reloads"], 0)
            finally:
                shm.close()

    def test_a_table_read_logs_the_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path, log = Path(td) / "phases.shm", Path(td) / "v.jsonl"
            shm = PhaseMapSHM(path, create=True)
            try:
                pol = _plugin(td, "idle_share", shm=path, log=log)
                shm.set_agent("a0", "THINKING", time.monotonic())
                pol.on_request_access([b"k"], StandInReq("a0", "r"))
                pol._alog.close()
                aux = read_jsonl(str(log) + ".aux.jsonl")
                self.assertEqual([e["ev"] for e in aux], ["start", "phase"])
                self.assertEqual(aux[1]["agents"]["a0"]["phase"], "THINKING")
            finally:
                shm.close()


class TestRequestEndInTheCore(unittest.TestCase):
    def _policy(self) -> PhaseAwareCachePolicy:
        pol = PhaseAwareCachePolicy(mode="idle_share", use_index=False)
        pol.set_phases_direct({"a": {"phase": "THINKING", "ts": 100.0}}, now=100.0)
        return pol

    def test_the_gap_runs_from_the_reported_end_to_the_next_request(self) -> None:
        pol = self._policy()
        pol.note_request_end("a", 101.0)
        # The table still shows the request that ended: the gap goes on.
        pol.set_phases_direct({"a": {"phase": "THINKING", "ts": 100.0}}, now=101.2)
        self.assertEqual(list(pol._cyc["a"].gaps), [])
        # The publisher's ACTING, a little late, does not move the start.
        pol.set_phases_direct({"a": {"phase": "ACTING", "ts": 101.3}}, now=101.3)
        self.assertEqual(pol._cyc["a"].gap_start, 101.0)
        pol.set_phases_direct({"a": {"phase": "THINKING", "ts": 104.0}}, now=104.0)
        self.assertEqual(list(pol._cyc["a"].gaps), [3.0])
        # Request 1 s, gap 3 s; then 1 s of the next request: 3 / 5.
        self.assertAlmostEqual(pol._idle_share("a", 105.0), 0.6)

    def test_a_second_report_or_an_unknown_agent_changes_nothing(self) -> None:
        pol = self._policy()
        pol.note_request_end("a", 101.0)
        pol.note_request_end("a", 102.0)
        self.assertEqual(pol._cyc["a"].gap_start, 101.0)
        pol.note_request_end("nobody", 101.0)
        pol.note_request_end(None, 101.0)
        self.assertEqual(sorted(pol._cyc), ["a"])
        other = PhaseAwareCachePolicy(mode="phase_eta_v1")
        other.set_phases_direct({"a": {"phase": "THINKING", "ts": 100.0}}, now=100.0)
        other.note_request_end("a", 101.0)
        self.assertEqual(other._cyc, {})


class TestHoldCountsBlocksAtTheEvictionCall(unittest.TestCase):
    """1 s to bring back a block, queue wait 0.5 s. Agent a ends its request
    at 101 with no block in the tier (its KV is in GPU memory). Three of its
    blocks come into the tier at 101.1. x is in a request.

    At the end of the request the benefit is 0.5 s, below 1, so a hold set
    then lasts 0 s. At an eviction call the benefit is 0.5 + 3 = 3.5 s, so
    the hold lasts ln 3.5 = 1.2528 s, to 102.2528."""

    def _policy(self, use_index: bool) -> PhaseAwareCachePolicy:
        pol = PhaseAwareCachePolicy(mode="ttl_hold", use_index=use_index,
                                    rule_params=RuleParams(hold_reload_s_per_block=1.0))
        table = {"a": {"phase": "THINKING", "ts": 100.0}, "x": {"phase": "THINKING", "ts": 100.0}}
        pol.set_phases_direct(table, queue_wait_ewma_s=0.5, now=100.0)
        table["a"] = {"phase": "ACTING", "ts": 101.0}
        pol.set_phases_direct(table, queue_wait_ewma_s=0.5, now=101.0)
        for key in ("a1", "a2", "a3"):
            pol.put(key, agent_id="a")
        pol.put("x1", agent_id="x")
        return pol

    def test_the_hold_by_hand(self) -> None:
        pol = self._policy(False)
        self.assertAlmostEqual(pol._hold_until("a", pol._cyc["a"]), 101.0 + math.log(3.5))
        for use_index in (False, True):
            self.assertEqual(self._policy(use_index).select_victims(4, now=101.5), ["x1", "a1", "a2", "a3"])
            # After 102.2528 nothing is held: LRU order.
            self.assertEqual(self._policy(use_index).select_victims(4, now=102.5), ["a1", "a2", "a3", "x1"])

    def test_the_hold_follows_the_count(self) -> None:
        pol = self._policy(False)
        # Two victims at 101.5: x1 (not held), then a1. a now has 2 blocks:
        # ln 2.5 = 0.9163 s, to 101.9163.
        self.assertEqual(pol.select_victims(2, now=101.5), ["x1", "a1"])
        self.assertAlmostEqual(pol._hold_until("a", pol._cyc["a"]), 101.0 + math.log(2.5))


class _Stream:
    """The same made-up stream of calls for two policies."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.n = 0

    def step(self, pols: list[Any]) -> list[Any]:
        rng = self.rng
        r = rng.random()
        agent = f"a{rng.randrange(5)}"
        req = StandInReq(agent, f"r{self.n}")
        live = sorted(pols[0].chunks)
        out: list[Any] = []
        if r < 0.40 or not live:
            self.n += 1
            key = b"k%d" % self.n
            for pol in pols:
                pol.insert(key, StandInChunk(self.n), req)
        elif r < 0.65:
            keys = rng.sample(live, min(len(live), rng.randint(1, 4)))
            for pol in pols:
                pol.on_request_access(list(keys), req)
                pol.on_request_finished([list(keys)], set(), set(keys), req)
        elif r < 0.72:
            key = rng.choice(live)
            for pol in pols:
                pol.remove(key)
        elif r < 0.80:
            key = rng.choice(live)
            for pol in pols:
                pol.chunks[key].lease_cnt = 1 - pol.chunks[key].lease_cnt
                pol.on_retention_changed(key, pol.chunks[key].lease_cnt > 0)
        else:
            n = rng.choice([1, 1, 2, 3, 50])
            protected = set(rng.sample(live, min(len(live), rng.randint(0, 2))))
            for pol in pols:
                got = pol.evict(n, set(protected))
                out.append(None if got is None else [k for k, _ in got])
        return out


class TestLoggedLru(unittest.TestCase):
    def test_it_evicts_in_exactly_the_order_of_the_stock_class(self) -> None:
        evictions = 0
        for seed in range(20):
            with tempfile.TemporaryDirectory() as td:
                log = Path(td) / "v.jsonl"
                plugin = _plugin(td, "lru_logged", log=log, capacity=64)
                # A table that every other level would act on.
                plugin._core.set_phases_direct(
                    {"a0": "CLOSED", "a1": "IDLE", "a2": {"phase": "ACTING", "ts": 0.0, "expected_tool_s": 900.0},
                     "a3": "THINKING"})
                stock = StandInLRUCachePolicy(cache_capacity=64)
                stream = _Stream(seed)
                victims: list[Any] = []
                for step in range(300):
                    out = stream.step([plugin, stock])
                    if out:
                        self.assertEqual(out[0], out[1], f"seed {seed} step {step}")
                        victims.extend(out[0] or [])
                    self.assertEqual(list(plugin.chunks), list(stock.chunks), f"seed {seed} step {step}")
                    self.assertEqual([k for _, k in plugin._iter_evictable()],
                                     [k for _, k in stock._iter_evictable()], f"seed {seed} step {step}")
                plugin._alog.close()
                lines = read_jsonl(log)
                aux = read_jsonl(str(log) + ".aux.jsonl")
            evictions += len(victims)
            # The log names the level and has one evict line for each victim, in order.
            self.assertEqual(aux[0]["policy"], "lru_logged")
            self.assertEqual(len([e for e in lines if e["ev"] == "evict"]), len(victims))
            self.assertEqual(plugin._core.stats["evictions"], len(victims))
        self.assertGreater(evictions, 500)

    def test_the_core_gives_lru_order_with_any_table(self) -> None:
        for use_index in (True, False):
            pol = PhaseAwareCachePolicy(mode="lru_logged", use_index=use_index)
            for key, aid in (("k1", "live"), ("k2", "gone"), ("k3", "idle"), ("k4", None)):
                pol.put(key, agent_id=aid)
            pol.touch("k1")
            pol.set_phases_direct({"live": "THINKING", "gone": "CLOSED", "idle": "IDLE"}, now=1000.0)
            self.assertEqual(pol.select_victims(4, now=1000.0), ["k2", "k3", "k4", "k1"])

    def test_the_name_is_not_the_stock_policys(self) -> None:
        mod = load_plugin_module()
        self.assertEqual(mod.LOGGED_LRU_MODE, "lru_logged")
        self.assertIn("lru_logged", mod.VALID_MODES)
        self.assertNotIn("lru", mod.VALID_MODES)


if __name__ == "__main__":
    unittest.main()
