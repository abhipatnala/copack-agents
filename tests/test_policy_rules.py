"""The two rebuilt published rules, the stale-table fall-back and the block size.

Each level is checked on a made-up trace whose victims are worked out by
hand in the comments. Nothing here runs a model, a GPU or vLLM.

    ttl_hold    a time-to-live hold in the CPU tier, after Continuum
                (arXiv 2511.02230v7), without its GPU pin, its per-tool
                records and its queue priority
    idle_share  a ranking by recent idle share in the CPU tier, after MORI
                (arXiv 2606.00866v2), without its GPU tier, its admission
                control and its control loop
"""

from __future__ import annotations

import math
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks.kv_replay import Op, load_log, replay_online
from benchmarks.vllm_standin import StandInChunk, StandInReq, load_plugin_module
from copack_agents.access_log import ACCESS_LOG_ENV, AUX_SUFFIX
from copack_agents.phase_shm import PhaseMapSHM
from copack_agents.vllm_phase_policy import (
    RULE_MODES,
    VALID_MODES,
    ARCCachePolicy,
    PhaseAwareCachePolicy,
    RuleParams,
)

from test_policy_lib import read_jsonl
from test_policy_replay import _seg


def _order(pol: PhaseAwareCachePolicy, now: float) -> list[Any]:
    """The whole eviction order at `now`, without evicting."""
    return [k for k, _ in pol._order_sorted(10**6, now)]


def _put(pol: PhaseAwareCachePolicy, blocks: list[tuple[str, tuple[str, ...]]]) -> None:
    for key, owners in blocks:
        pol.put(key, agent_id=owners[0] if owners else None)
        for extra in owners[1:]:
            pol.tag_chunk(key, extra)


def _push(pol: PhaseAwareCachePolicy, now: float, **phases: tuple[str, float]) -> None:
    pol.set_phases_direct({a: {"phase": p, "ts": ts} for a, (p, ts) in phases.items()},
                          queue_wait_ewma_s=2.0, now=now)


class TestTtlHold(unittest.TestCase):
    """K = 2 records, 1 s to bring back a block, queue wait 2 s, eta 1.

    Blocks in LRU order: a1 (a), b1 (b), a2 (a), u1 (no owner), c1 (c),
    s1 (a and b). So a owns 3 blocks and b owns 2.
    Benefit B = queue wait + blocks: 5 s for a, 4 s for b.
    """

    BLOCKS = [("a1", ("a",)), ("b1", ("b",)), ("a2", ("a",)), ("u1", ()), ("c1", ("c",)), ("s1", ("a", "b"))]

    def _policy(self, use_index: bool = False) -> PhaseAwareCachePolicy:
        pol = PhaseAwareCachePolicy(
            mode="ttl_hold", use_index=use_index,
            rule_params=RuleParams(hold_min_records=2, hold_reload_s_per_block=1.0))
        _put(pol, self.BLOCKS)
        T, A = "THINKING", "ACTING"
        _push(pol, 100.0, a=(T, 100.0), b=(T, 100.0), c=(T, 100.0))
        _push(pol, 101.0, a=(A, 101.0), b=(T, 100.0), c=(T, 100.0))
        # No record yet: the fixed value for gaps ~ Exp(1), ln(B) = ln 5.
        self.assertAlmostEqual(pol._hold_until("a", pol._cyc["a"]), 101.0 + math.log(5.0))
        _push(pol, 102.0, a=(T, 102.0), b=(T, 100.0), c=(T, 100.0))  # a's gap: 1 s
        _push(pol, 103.0, a=(A, 103.0), b=(T, 100.0), c=(T, 100.0))
        _push(pol, 104.0, a=(T, 104.0), b=(T, 100.0), c=(T, 100.0))  # 1 s
        _push(pol, 105.0, a=(A, 105.0), b=(T, 100.0), c=(T, 100.0))
        _push(pol, 109.0, a=(T, 109.0), b=(T, 100.0), c=(T, 100.0))  # 4 s
        # Records of a: 1, 1, 4 (more than K). tau = 1: 5 x 2/3 - 1 = 2.33.
        # tau = 4: 5 x 1 - 4 = 1. tau = 0: 0. So tau* = 1, held until 111.
        _push(pol, 110.0, a=(A, 110.0), b=(T, 100.0), c=(T, 100.0))
        self.assertAlmostEqual(pol._hold_until("a", pol._cyc["a"]), 111.0)
        # b has no record of its own, so all agents' records: 1, 1, 4.
        # tau = 1: 4 x 2/3 - 1 = 1.67. tau = 4: 0. So tau* = 1, held until 111.5.
        _push(pol, 110.5, a=(A, 110.0), b=(A, 110.5), c=("CLOSED", 110.5))
        self.assertAlmostEqual(pol._hold_until("b", pol._cyc["b"]), 111.5)
        return pol

    def test_the_order_by_hand(self) -> None:
        pol = self._policy()
        # 110.7: a and b hold. CLOSED first, then what is not held (u1),
        # then the held blocks in LRU order.
        self.assertEqual(_order(pol, 110.7), ["c1", "u1", "a1", "b1", "a2", "s1"])
        # 111.2: a's hold ran out. b still holds b1, and s1 with it.
        self.assertEqual(_order(pol, 111.2), ["c1", "a1", "a2", "u1", "b1", "s1"])
        # 112: nothing is held. CLOSED first, then LRU.
        self.assertEqual(_order(pol, 112.0), ["c1", "a1", "b1", "a2", "u1", "s1"])

    def test_a_request_that_waits_keeps_its_hold(self) -> None:
        pol = self._policy()
        # a's next request comes at 110.9, before 111: its blocks stay held
        # while it waits (Continuum, Section 5.2). b's hold runs out at 111.5.
        _push(pol, 110.9, a=("THINKING", 110.9), b=("ACTING", 110.5), c=("CLOSED", 110.5))
        self.assertEqual(_order(pol, 113.0), ["c1", "b1", "u1", "a1", "a2", "s1"])
        late = self._policy()
        # The request comes at 111.5, after the hold ran out: no hold.
        _push(late, 111.5, a=("THINKING", 111.5), b=("ACTING", 110.5), c=("CLOSED", 110.5))
        self.assertEqual(_order(late, 113.0), ["c1", "a1", "b1", "a2", "u1", "s1"])

    def test_the_index_gives_the_same_victims(self) -> None:
        for now in (110.7, 111.2, 112.0):
            self.assertEqual(self._policy(use_index=True).select_victims(6, now=now), _order(self._policy(), now))


class TestIdleShare(unittest.TestCase):
    """k = 5 (the paper's value). Blocks in LRU order: b1 (b), a1 (a),
    d1 (d), e1 (e), u1 (no owner), s1 (a and b), c1 (c)."""

    BLOCKS = [("b1", ("b",)), ("a1", ("a",)), ("d1", ("d",)), ("e1", ("e",)), ("u1", ()),
              ("s1", ("a", "b")), ("c1", ("c",))]

    def _policy(self, use_index: bool = False, window: int = 5) -> PhaseAwareCachePolicy:
        pol = PhaseAwareCachePolicy(mode="idle_share", use_index=use_index,
                                    rule_params=RuleParams(idle_window=window))
        _put(pol, self.BLOCKS)
        T, A = "THINKING", "ACTING"
        _push(pol, 100.0, a=(T, 100.0), b=(T, 100.0), e=(T, 100.0), c=(T, 100.0))
        _push(pol, 101.0, a=(A, 101.0), b=(T, 100.0), e=(A, 101.0), c=(T, 100.0))
        _push(pol, 103.0, a=(A, 101.0), b=(A, 103.0), e=(A, 101.0), c=(T, 100.0))
        _push(pol, 104.0, a=(T, 104.0), b=(T, 104.0), e=(A, 101.0), c=(T, 100.0))
        _push(pol, 105.0, a=(A, 105.0), b=(T, 104.0), e=(A, 101.0), c=(T, 100.0))
        _push(pol, 106.0, a=(A, 105.0), b=(A, 106.0), e=(A, 101.0), c=("CLOSED", 106.0), d=(T, 106.0))
        _push(pol, 106.5, a=(A, 105.0), b=(A, 106.0), e=(T, 106.5), c=("CLOSED", 106.0), d=(T, 106.0))
        return pol

    def test_the_idle_share_by_hand(self) -> None:
        pol = self._policy()
        # At 107. a: request 1 s, gap 3 s; then request 1 s, gap 2 s so far.
        self.assertAlmostEqual(pol._idle_share("a", 107.0), 5.0 / 7.0)
        # b: request 3 s, gap 1 s; then request 2 s, gap 1 s so far.
        self.assertAlmostEqual(pol._idle_share("b", 107.0), 2.0 / 7.0)
        # e: request 1 s, gap 5.5 s; then 0.5 s of its next request.
        self.assertAlmostEqual(pol._idle_share("e", 107.0), 5.5 / 7.0)
        # d: first seen in a request.
        self.assertEqual(pol._idle_share("d", 107.0), 0.0)
        # A window of 1 is the cycle in progress alone (the paper's Eq. 2).
        one = self._policy(window=1)
        self.assertAlmostEqual(one._idle_share("a", 107.0), 2.0 / 3.0)
        self.assertAlmostEqual(one._idle_share("b", 107.0), 1.0 / 3.0)

    def test_the_order_by_hand(self) -> None:
        # CLOSED first (c1). Then agents in a tool call, most idle first:
        # a (5/7), b (2/7), and the block with no owner (0). Then agents in
        # a request, most idle first: e (5.5/7), d (0). The shared block last.
        self.assertEqual(_order(self._policy(), 107.0), ["c1", "a1", "b1", "u1", "e1", "d1", "s1"])
        self.assertEqual(self._policy(use_index=True).select_victims(7, now=107.0),
                         ["c1", "a1", "b1", "u1", "e1", "d1", "s1"])


class TestEveryOtherLevelByHand(unittest.TestCase):
    """At 1000: x is CLOSED, i is IDLE since 999, g is ACTING since 999 with
    a 3 s tool estimate, t is THINKING since 999.5. LRU order: t1, g1, i1, x1."""

    def _policy(self, mode: str, oracle: bool = False) -> PhaseAwareCachePolicy:
        pol = PhaseAwareCachePolicy(mode=mode, use_index=False)
        _put(pol, [("t1", ("t",)), ("g1", ("g",)), ("i1", ("i",)), ("x1", ("x",))])
        table: dict[str, dict[str, Any]] = {
            "x": {"phase": "CLOSED", "ts": 990.0},
            "i": {"phase": "IDLE", "ts": 999.0},
            "g": {"phase": "ACTING", "ts": 999.0, "expected_tool_s": 3.0},
            "t": {"phase": "THINKING", "ts": 999.5},
        }
        if oracle:
            table["i"]["eta_s"] = 1.0   # i's next request comes 1 s after 999
            table["g"]["eta_s"] = 30.0  # g's comes 30 s after 999
        pol.set_phases_direct(table, queue_wait_ewma_s=1.0, priority_enabled=False, now=1000.0)
        return pol

    def test_closed_sessions_first(self) -> None:
        self.assertEqual(_order(self._policy("closed_only"), 1000.0), ["x1", "t1", "g1", "i1"])

    def test_the_papers_order(self) -> None:
        # phase_eta_v1 with its priors (idle 20 s, service 0.5 s). One agent
        # is THINKING, so a return waits 1 x 0.5 s. i: 20 - 1 + 0.5 = 19.5 s.
        # g: 3 - 1 + 0.5 = 2.5 s. t: first in the queue, 0 s. Furthest first.
        self.assertEqual(_order(self._policy("phase_eta_v1"), 1000.0), ["x1", "i1", "g1", "t1"])

    def test_the_oracle(self) -> None:
        # True times: g 30 - 1 + 0.5 = 29.5 s, i 1 - 1 + 0.5 = 0.5 s, t 0 s.
        self.assertEqual(_order(self._policy("phase_eta_v1_oracle", oracle=True), 1000.0), ["x1", "g1", "i1", "t1"])

    def test_lru(self) -> None:
        # A, B stored; A used; C stored into a tier of 2: B is the oldest.
        ops = [Op("store", "A"), Op("store", "B"), Op("demand", "A"), Op("store", "C")]
        self.assertEqual(replay_online(_seg(ops, 2), "lru").evictions, ["B"])

    def test_arc(self) -> None:
        # A used twice (so ARC counts it as frequent), then B, then C into a
        # tier of 2. LRU would drop A. ARC drops B, the one seen once.
        arc = ARCCachePolicy(2)
        self.assertEqual([arc.access(k) for k in ("A", "A", "B")], [(False, None), (True, None), (False, None)])
        self.assertEqual(arc.access("C"), (False, "B"))
        ops = [Op("store", "A"), Op("demand", "A"), Op("store", "B"), Op("store", "C")]
        self.assertEqual(replay_online(_seg(ops, 2), "lru").evictions, ["A"])


def _mixed_policy(mode: str, use_index: bool, **kw: Any) -> PhaseAwareCachePolicy:
    pol = PhaseAwareCachePolicy(mode=mode, use_index=use_index, **kw)
    _put(pol, [("k1", ("live",)), ("k2", ("gone",)), ("k3", ("idle",)), ("k4", ()), ("k5", ("live", "idle")),
               ("k6", ("gone",)), ("k7", ("tool",))])
    pol.touch("k2")
    return pol


LRU_ORDER = ["k1", "k3", "k4", "k5", "k6", "k7", "k2"]
TABLE = {
    "live": {"phase": "THINKING", "ts": 995.0},
    "gone": {"phase": "CLOSED", "ts": 990.0},
    "idle": {"phase": "IDLE", "ts": 980.0},
    "tool": {"phase": "ACTING", "ts": 999.0, "expected_tool_s": 20.0},
}


class TestStaleTable(unittest.TestCase):
    def test_an_old_time_stamp_gives_lru_order_block_for_block(self) -> None:
        for mode in VALID_MODES:
            for use_index in (True, False):
                pol = _mixed_policy(mode, use_index)
                pol.set_phases_direct(TABLE, now=1000.0, table_ts=1000.0 - 30.5)
                self.assertTrue(pol.table_is_stale(1000.0))
                self.assertEqual(pol.select_victims(count=7, now=1000.0), LRU_ORDER, f"{mode} index={use_index}")

    def test_a_fresh_or_missing_time_stamp_keeps_the_rule(self) -> None:
        for mode in VALID_MODES:
            for stamp in (1000.0 - 29.5, None):
                pol = _mixed_policy(mode, True)
                pol.set_phases_direct(TABLE, now=1000.0, table_ts=stamp)
                self.assertFalse(pol.table_is_stale(1000.0))
                got = pol.select_victims(count=7, now=1000.0)
                if mode == "lru_logged":
                    self.assertEqual(got, LRU_ORDER)  # this level is LRU with any table
                    continue
                # Every other level puts the CLOSED agent's blocks first; LRU does not.
                self.assertEqual(got[:2], ["k6", "k2"], f"{mode} stamp={stamp}")

    def test_the_rule_comes_back_with_a_new_table(self) -> None:
        pol = _mixed_policy("closed_only", True)
        pol.set_phases_direct(TABLE, now=1000.0, table_ts=900.0)
        self.assertEqual(_order(pol, 1000.0), LRU_ORDER)
        pol.set_phases_direct(TABLE, now=1000.0, table_ts=999.0)
        self.assertEqual(_order(pol, 1000.0)[:2], ["k6", "k2"])

    def test_the_shared_tables_own_stamp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "phases.shm"
            shm = PhaseMapSHM(path, create=True)
            try:
                for aid, ent in TABLE.items():
                    shm.set_agent(aid, ent["phase"], time.monotonic())
                pol = _mixed_policy("closed_only", True, phase_shm_path=path)
                self.assertTrue(pol.maybe_reload_phases())
                now = time.monotonic()
                age = pol._table_age_s(now)
                self.assertIsNotNone(age)
                self.assertLess(abs(age), 5.0)
                self.assertEqual(_order(pol, now)[:2], ["k6", "k2"])
                self.assertEqual(_order(pol, now + 31.0), LRU_ORDER)
            finally:
                shm.close()

    def test_the_plugin_falls_back_to_the_engines_own_order(self) -> None:
        mod = load_plugin_module()
        with tempfile.TemporaryDirectory() as td:
            env = {"COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json"), "COPACK_POLICY_MODE": "phase_eta_v1"}
            with mock.patch.dict(os.environ, env):
                os.environ.pop(ACCESS_LOG_ENV, None)
                pol = mod.VLLMPhaseAwareCachePolicy(cache_capacity=8)
            keys = [b"k1", b"k2", b"k3", b"k4"]
            for i, (k, aid) in enumerate(zip(keys, ("live", "gone", "idle", "tool"))):
                pol.insert(k, StandInChunk(i), StandInReq(aid, f"r{i}"))
            now = time.monotonic()
            table = {a: {**e, "ts": now - 1.0} for a, e in TABLE.items()}
            pol._core.set_phases_direct(table, now=now, table_ts=now - 0.5)
            self.assertEqual(pol._victim_keys(4, set(), now)[0], b"k2")  # the CLOSED agent's block
            pol._core.set_phases_direct(table, now=now, table_ts=now - 31.0)
            self.assertEqual([k for k, _ in pol.evict(4, set())], keys)


class TestChunkBytes(unittest.TestCase):
    def _plugin(self, td: str, value: str | None) -> Any:
        mod = load_plugin_module()
        env = {"COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json"), "COPACK_POLICY_MODE": "closed_only",
               ACCESS_LOG_ENV: str(Path(td) / "v.jsonl")}
        if value is not None:
            env[mod.CHUNK_BYTES_ENV] = value
        with mock.patch.dict(os.environ, env):
            if value is None:
                os.environ.pop(mod.CHUNK_BYTES_ENV, None)
            return mod.VLLMPhaseAwareCachePolicy(cache_capacity=4)

    def test_the_size_goes_once_into_the_first_line(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pol = self._plugin(td, "14680064")
            pol.insert(b"\x01", StandInChunk(0), StandInReq("a0", "r1"))
            pol.on_request_access([b"\x01"], StandInReq("a0", "r2"))
            pol.evict(1, set())
            pol._alog.close()
            log = Path(td) / "v.jsonl"
            lines = read_jsonl(log)
            self.assertEqual(lines[0]["block_bytes"], 14680064)
            self.assertEqual([(e["ev"], e["bytes"]) for e in lines[1:]],
                             [("insert", 14680064), ("hit", 14680064), ("evict", 14680064)])
            self.assertEqual(read_jsonl(str(log) + AUX_SUFFIX)[0]["bytes"], "fixed")
            (seg,) = load_log(log)
            self.assertEqual((seg.sizes, seg.block_bytes), ("uniform", 14680064))

    def test_a_bad_size_stops_the_start(self) -> None:
        for bad in ("14MiB", "0", "-5", "1.5"):
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError):
                    self._plugin(td, bad)

    def test_the_names_are_in_the_list_of_levels(self) -> None:
        self.assertEqual(RULE_MODES, ("ttl_hold", "idle_share"))
        for mode in RULE_MODES:
            self.assertIn(mode, VALID_MODES)


if __name__ == "__main__":
    unittest.main()
