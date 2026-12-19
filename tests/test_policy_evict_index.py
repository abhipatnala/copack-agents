"""The time of evict() in the stats, and a cheaper call with the same order.

The core picks victims through an index (one score per owner set, a merge
of the groups) and the vLLM plugin through one pass without a sort. Both
must give the victims of the df43d56 rule (score every block, sort) in the
same order, on any state.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from copack_agents.vllm_phase_policy import VALID_MODES, PhaseAwareCachePolicy

from test_policy_access_log import _Req, load_plugin_with_fake_vllm

PHASES = ("THINKING", "ACTING", "IDLE", "CLOSED", "UNKNOWN")
STATS_KEYS = ["inserts", "touches", "evictions", "evicted_closed", "evicted_idle", "evicted_unknown",
              "evicted_thinking", "evicted_acting", "evicted_shared", "phase_reloads"]


def _table(rng: random.Random, n_agents: int, now: float) -> dict:
    out = {}
    for i in range(n_agents):
        if rng.random() < 0.1:
            continue  # this agent is not in the table
        ent = {"phase": rng.choice(PHASES), "ts": now - rng.choice([0.0, 0.5, 3.0, 40.0]),
               "expected_tool_s": rng.choice([0.5, 3.0, 20.0]), "est_prefill_toks": rng.choice([256, 4096, 9000])}
        if rng.random() < 0.3:
            ent["eta_s"] = rng.choice([0.2, 2.0, 7.0, 30.0])
            ent["eta_is_deadline"] = rng.random() < 0.5
        out[f"a{i}"] = ent
    return out


def _random_walk(mode: str, seed: int, steps: int = 220) -> None:
    """Drive two cores with the same random operations and compare every eviction."""
    rng = random.Random(f"{mode}:{seed}")
    a = PhaseAwareCachePolicy(mode=mode, use_index=True)
    b = PhaseAwareCachePolicy(mode=mode, use_index=False)
    n_agents = rng.randint(1, 9)
    n_keys = rng.randint(1, 40)
    now = 1000.0
    for step in range(steps):
        now += rng.choice([0.0, 0.0, 0.01, 0.4, 5.0])
        r = rng.random()
        key = f"k{rng.randrange(n_keys)}"
        aid = None if rng.random() < 0.1 else f"a{rng.randrange(n_agents)}"
        if r < 0.30:
            a.put(key, agent_id=aid); b.put(key, agent_id=aid)
        elif r < 0.45:
            a.touch(key, agent_id=aid); b.touch(key, agent_id=aid)
        elif r < 0.55:
            a.tag_chunk(key, aid); b.tag_chunk(key, aid)
        elif r < 0.62:
            a.remove(key); b.remove(key)
        elif r < 0.68:
            a.acquire_lease(key); b.acquire_lease(key)
        elif r < 0.74:
            a.release_lease(key); b.release_lease(key)
        elif r < 0.84:
            tbl = _table(rng, n_agents, now)
            pri = rng.random() < 0.5
            a.set_phases_direct(tbl, queue_wait_ewma_s=1.5, priority_enabled=pri, now=now)
            b.set_phases_direct(tbl, queue_wait_ewma_s=1.5, priority_enabled=pri, now=now)
        else:
            count = rng.choice([1, 1, 1, 2, 5, 100])
            va = a.select_victims(count=count, now=now)
            vb = b.select_victims(count=count, now=now)
            assert va == vb, f"{mode} seed {seed} step {step}: index {va} != sort {vb}"
        assert list(a._lru) == list(b._lru), f"{mode} seed {seed} step {step}: LRU order differs"
    va = a.select_victims(count=10**6, now=now)
    vb = b.select_victims(count=10**6, now=now)
    assert va == vb, f"{mode} seed {seed} final drain"
    assert a.stats == b.stats, f"{mode} seed {seed}: stats differ"
    live = sum(a._grp_live.values())
    assert live == len(a._lru) == len(a._seq_of), f"{mode} seed {seed}: index holds {live} of {len(a._lru)}"


class TestIndexGivesTheSameOrder(unittest.TestCase):
    def test_random_states_every_mode(self) -> None:
        for mode in VALID_MODES:
            for seed in range(40):
                _random_walk(mode, seed)

    def test_index_does_not_grow_with_touches(self) -> None:
        pol = PhaseAwareCachePolicy(mode="auto_belady")
        pol.set_phases_direct({"a": "ACTING"}, now=1.0)
        for k in range(10):
            pol.put(f"k{k}", agent_id="a")
        for _ in range(5000):
            pol.touch("k3", agent_id="a")
        self.assertLessEqual(sum(len(h) for h in pol._grp_heap.values()), 4 * 10 + 64)

    def test_candidates_argument_keeps_the_old_path(self) -> None:
        pol = PhaseAwareCachePolicy(mode="high_queue")
        pol.set_phases_direct({"a": "IDLE", "b": "ACTING"}, now=1.0)
        pol.put("x", agent_id="b")
        pol.put("y", agent_id="a")
        self.assertEqual(pol.select_victims(count=1, candidates=["x"], now=1.0), ["x"])
        self.assertEqual(pol.select_victims(count=5, now=1.0), ["y"])


class TestEvictTime(unittest.TestCase):
    def test_core_records_each_call(self) -> None:
        pol = PhaseAwareCachePolicy(mode="phase_eta_v1")
        self.assertEqual(list(pol.stats), STATS_KEYS)  # the summary's keys do not change
        pol.set_phases_direct({"a": "IDLE"}, now=1.0)
        for k in range(5):
            pol.put(k, agent_id="a")
        pol.evict(1, now=2.0)
        pol.evict(2, now=2.0)
        t = pol.timing
        self.assertEqual(t["evict_calls"], 2)
        self.assertGreater(t["evict_ns_total"], 0)
        self.assertGreaterEqual(t["evict_ns_max"], t["evict_ns_last"])
        self.assertGreaterEqual(t["evict_ns_total"], t["evict_ns_max"])
        self.assertEqual(list(pol.stats), STATS_KEYS)

    def test_plugin_records_each_call_and_writes_it_out(self) -> None:
        mod, Chunk = load_plugin_with_fake_vllm()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats.json"
            env = {"COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json"), "COPACK_POLICY_STATS_OUT": str(out)}
            with mock.patch.dict(os.environ, env):
                os.environ.pop("COPACK_ACCESS_LOG", None)
                pol = mod.VLLMPhaseAwareCachePolicy(100)
            for k in range(30):
                pol.insert(("k", k), Chunk(), _Req("a000", "r"))
            for _ in range(25):
                self.assertEqual(len(pol.evict(1, set())), 1)
            self.assertIsNone(pol.evict(99, set()))  # a call that cannot evict is timed too
            self.assertEqual(pol._core.timing["evict_calls"], 26)
            written = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(written["evict_calls"], 25)
            self.assertGreater(written["evict_ns_total"], 0)
            self.assertIn("evict_ns_max", written)
            self.assertEqual(written["evictions"], 25)


class TestPluginPassGivesTheSameOrder(unittest.TestCase):
    def test_random_states(self) -> None:
        mod, Chunk = load_plugin_with_fake_vllm()
        for mode in ("auto_belady", "phase_eta_v1", "closed_only", "high_queue", "eta_s"):
            for seed in range(25):
                rng = random.Random(f"plugin:{mode}:{seed}")
                with tempfile.TemporaryDirectory() as td:
                    env = {"COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json"), "COPACK_POLICY_MODE": mode}
                    with mock.patch.dict(os.environ, env):
                        os.environ.pop("COPACK_ACCESS_LOG", None)
                        pol = mod.VLLMPhaseAwareCachePolicy(1000)
                    n_agents = rng.randint(1, 8)
                    now = 500.0
                    for k in range(rng.randint(1, 60)):
                        ch = Chunk()
                        ch.retained = rng.random() < 0.2
                        req = _Req(f"a{rng.randrange(n_agents)}", "r") if rng.random() < 0.9 else None
                        pol.insert(("k", k), ch, req)
                        if rng.random() < 0.3:
                            pol.on_request_access([("k", rng.randrange(k + 1))], _Req(f"a{rng.randrange(n_agents)}", "r"))
                    pol._core.set_phases_direct(_table(rng, n_agents, now), priority_enabled=rng.random() < 0.5, now=now)
                    protected = {("k", rng.randrange(60)) for _ in range(rng.randint(0, 4))}
                    for n in (1, 2, 7, 10**6):
                        want = pol._victim_keys_reference(n, protected, now)
                        got = pol._victim_keys(n, protected, now)
                        self.assertEqual(got, want, f"{mode} seed {seed} n {n}")
                    with mock.patch("time.monotonic", return_value=now):
                        want = pol._victim_keys_reference(3, protected, now)
                        got = pol.evict(3, protected)
                    self.assertEqual(None if got is None else [k for k, _ in got], want, f"{mode} seed {seed} evict")


if __name__ == "__main__":
    unittest.main()
