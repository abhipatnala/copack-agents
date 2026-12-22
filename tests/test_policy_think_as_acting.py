"""The level think_as_acting: the committed order with THINKING read as ACTING.

The level is the port of a rule that was first built in a KV simulator, in a
study of corrected orders on trace sessions. That simulator is not in this
repository, so this module cannot import it. Two things stand in:

- A recorded stream, `tests/data/c8_plugin/think_as_acting_stream.jsonl` with
  its sidecar, and the victims that the simulator's rule gave on it,
  `think_as_acting_victims.json`. Both were written by the simulator's own
  classes (see `tests/data/README.md`).
- The rule's definition, run here: the committed order `phase_eta_v1` on the
  same stream with every THINKING label of its phase lines changed to ACTING.

The stream test replays the stream through the plugin's core at the level
`think_as_acting` and gets the same victims as both. The other tests work a
small case out by hand, check the names, and start the plugin with the level
(against the stand-in base; vLLM is not run).
"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks.kv_replay import Segment, load_log, replay_online
from benchmarks.vllm_standin import StandInChunk, StandInReq, load_plugin_module
from copack_agents.phase_shm import PhaseMapSHM
from copack_agents.vllm_phase_policy import (
    RULE_MODES,
    THINK_AS_ACTING_MODE,
    V1_MODES,
    VALID_MODES,
    PhaseAwareCachePolicy,
)

from test_policy_hold_env import start_plugin

DATA = Path(__file__).resolve().parent / "data" / "c8_plugin"
STREAM = DATA / "think_as_acting_stream.jsonl"
VICTIMS = DATA / "think_as_acting_victims.json"

# The small case. At 100.0: a is in a request since 90.0; b is in a tool call
# since 99.0 that is expected to take 3 s; c is idle since 95.0.
TABLE = {
    "a": {"phase": "THINKING", "ts": 90.0, "expected_tool_s": 3.0},
    "b": {"phase": "ACTING", "ts": 99.0, "expected_tool_s": 3.0},
    "c": {"phase": "IDLE", "ts": 95.0},
}


def _core(mode: str, use_index: bool = True) -> PhaseAwareCachePolicy:
    pol = PhaseAwareCachePolicy(mode=mode, use_index=use_index)
    for key, aid in (("a1", "a"), ("b1", "b"), ("c1", "c")):
        pol.put(key, agent_id=aid)
    pol.set_phases_direct({k: dict(v) for k, v in TABLE.items()}, priority_enabled=False, now=100.0)
    return pol


class TestTheNames(unittest.TestCase):
    def test_the_level_is_a_mode_and_the_old_lists_keep_their_names(self) -> None:
        self.assertEqual(THINK_AS_ACTING_MODE, "think_as_acting")
        self.assertIn("think_as_acting", VALID_MODES)
        self.assertEqual(V1_MODES, ("phase_eta_v1", "phase_eta_v1_oracle"))
        self.assertEqual(RULE_MODES, ("ttl_hold", "idle_share"))
        self.assertEqual(len(VALID_MODES), len(set(VALID_MODES)))
        with self.assertRaises(ValueError):
            PhaseAwareCachePolicy(mode="think_as_idle")


class TestTheSmallCaseByHand(unittest.TestCase):
    """No phase end was seen, so the service interval is its prior, 0.5 s,
    and the idle time is its prior, 20 s.

    The committed order: one agent is THINKING, so a return waits 1 x 0.5 s.
      a: first in the queue, 0 s.  b: 3 - 1 + 0.5 = 2.5 s.  c: 20 - 5 + 0.5 = 15.5 s.
      Furthest first: c1, b1, a1.
    think_as_acting: a is read as in a tool call since 90.0. No agent is
    THINKING, so a return waits 0 s.
      a: 10 s into a tool of 3 s, so 1.0 x (10 - 3) = 7 s.  b: 3 - 1 = 2 s.  c: 20 - 5 = 15 s.
      Furthest first: c1, a1, b1.
    """

    def test_the_estimates(self) -> None:
        old, new = _core("phase_eta_v1"), _core("think_as_acting")
        old._v1_prepare(100.0)
        new._v1_prepare(100.0)
        self.assertEqual(old._v1_ctx[1], {"a": 0.0, "b": 2.5, "c": 15.5})
        self.assertEqual(new._v1_ctx[1], {"a": 7.0, "b": 2.0, "c": 15.0})

    def test_the_victims(self) -> None:
        for use_index in (True, False):
            self.assertEqual(_core("phase_eta_v1", use_index).select_victims(3, now=100.0), ["c1", "b1", "a1"])
            self.assertEqual(_core("think_as_acting", use_index).select_victims(3, now=100.0), ["c1", "a1", "b1"])

    def test_the_counts_by_phase_use_the_label_as_read(self) -> None:
        pol = _core("think_as_acting")
        pol.select_victims(3, now=100.0)
        self.assertEqual((pol.stats["evicted_idle"], pol.stats["evicted_acting"], pol.stats["evicted_thinking"]),
                         (1, 2, 0))

    def test_the_table_for_the_log_is_the_table_as_published(self) -> None:
        new = _core("think_as_acting")
        self.assertEqual(new._agent_phases["a"].phase, "ACTING")
        self.assertTrue(new._agent_phases["a"].read_as_acting)
        self.assertFalse(new._agent_phases["b"].read_as_acting)
        self.assertEqual({k: v["phase"] for k, v in new.phase_table_dict().items()},
                         {"a": "THINKING", "b": "ACTING", "c": "IDLE"})
        old = _core("phase_eta_v1")
        self.assertEqual(old._agent_phases["a"].phase, "THINKING")
        self.assertEqual(old.phase_table_dict()["a"]["phase"], "THINKING")
        # The other fields of the entry are as the table gave them.
        for key in ("ts", "expected_tool_s", "est_prefill_toks", "eta_s", "queue_wait_s", "eta_is_deadline"):
            self.assertEqual(new.phase_table_dict()["a"][key], old.phase_table_dict()["a"][key], key)

    def test_a_label_in_small_letters_and_a_plain_string_are_read_the_same(self) -> None:
        pol = PhaseAwareCachePolicy(mode="think_as_acting")
        pol.set_phases_direct({"x": "thinking", "y": {"phase": "Thinking", "ts": 5.0}, "z": "IDLE"}, now=7.0)
        self.assertEqual({k: (e.phase, e.read_as_acting) for k, e in pol._agent_phases.items()},
                         {"x": ("ACTING", True), "y": ("ACTING", True), "z": ("IDLE", False)})

    def test_a_stale_table_gives_lru_order_as_in_every_level(self) -> None:
        pol = _core("think_as_acting")
        pol.set_phases_direct({k: dict(v) for k, v in TABLE.items()}, now=100.0, table_ts=100.0)
        self.assertEqual(pol.select_victims(3, now=131.0), ["a1", "b1", "c1"])
        self.assertEqual(pol.table_stats["evicted_stale_table"], 3)


def _relabelled(seg: Segment) -> Segment:
    """The stream with every THINKING label of its phase lines changed to
    ACTING: the simulator's rule is the committed order on this stream."""
    ops = []
    for op in seg.ops:
        if op.kind == "phase":
            agents = {aid: ({**ent, "phase": "ACTING"} if ent and str(ent.get("phase", "")).upper() == "THINKING" else ent)
                      for aid, ent in (op.agents or {}).items()}
            op = replace(op, agents=agents)
        ops.append(op)
    return replace(seg, ops=ops)


def _victims(seg: Segment, level: str, **policy_kwargs: Any) -> tuple[list[str], int]:
    """The victims, in order, and the misses of `level` replayed on the
    stream. The stream is of an inclusive tier, so a hit refreshes recency."""
    res = replay_online(seg, level, touch_on_hit=True, policy_kwargs=policy_kwargs or None)
    return [str(v) for v in res.evictions], res.misses


class TestTheRecordedStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        (cls.seg,) = load_log(STREAM)
        cls.gold = json.loads(VICTIMS.read_text(encoding="utf-8"))

    def test_the_files_are_the_ones_the_simulator_wrote(self) -> None:
        gold = self.gold
        self.assertEqual(gold["simulator_rule"], "benchmarks.kv_sim_fix.FixedOrderPolicy('think_as_acting')")
        self.assertEqual((gold["capacity_blocks"], gold["ops"]), (self.seg.capacity, len(self.seg.ops)))
        self.assertEqual(self.seg.stream, "kv_sim:lru")
        # A stream that can tell the levels apart: requests overlap, and blocks are pushed out.
        thinking = sum(1 for op in self.seg.ops if op.kind == "phase"
                       for ent in (op.agents or {}).values() if ent and ent.get("phase") == "THINKING")
        self.assertEqual(thinking, 20)
        self.assertEqual(len(gold["levels"]["think_as_acting"]["victims"]), 117)

    def test_the_core_gives_the_victims_of_the_simulators_rule(self) -> None:
        want = self.gold["levels"]["think_as_acting"]
        for use_index in (True, False):
            victims, misses = _victims(self.seg, "think_as_acting", use_index=use_index)
            self.assertEqual(victims, want["victims"], f"use_index={use_index}")
            self.assertEqual(misses, want["misses"])

    def test_the_rule_run_here_gives_the_same_victims(self) -> None:
        by_definition = _victims(_relabelled(self.seg), "phase_eta_v1")
        self.assertEqual(_victims(self.seg, "think_as_acting"), by_definition)
        self.assertEqual(by_definition[0], self.gold["levels"]["think_as_acting"]["victims"])

    def test_the_level_is_not_another_level_on_this_stream(self) -> None:
        mine, _ = _victims(self.seg, "think_as_acting")
        for level in ("lru_logged", "closed_only", "phase_eta_v1", "ttl_hold", "idle_share"):
            other, _ = _victims(self.seg, level)
            self.assertNotEqual(mine, other, level)
            # Not a near copy either: most victims differ in place.
            same = sum(a == b for a, b in zip(mine, other))
            self.assertLess(same, len(mine) // 2, level)

    def test_the_old_levels_give_the_victims_they_gave_before(self) -> None:
        """The victims file holds what `lru`, `closed_only`, `phase_eta_v1`
        and `ttl_hold` (block cost 1.44 s) gave in the simulator, whose replay
        and policy file give these four as this repository's do."""
        for level in ("lru", "closed_only", "phase_eta_v1", "ttl_hold"):
            want = self.gold["levels"][level]
            victims, misses = _victims(self.seg, level)
            self.assertEqual(victims, want["victims"], level)
            self.assertEqual(misses, want["misses"], level)
        # The plugin's logged LRU level gives LRU's victims in the core too.
        self.assertEqual(_victims(self.seg, "lru_logged")[0], self.gold["levels"]["lru"]["victims"])


class TestThePluginWithTheLevel(unittest.TestCase):
    def _victims(self, mode: str, td: str) -> tuple[Any, list[bytes]]:
        """The small case through the plugin and a shared table. The clock is
        fixed at the eviction call, so the estimates are those worked out above."""
        mod = load_plugin_module()
        path = Path(td) / f"phases-{mode}.shm"
        shm = PhaseMapSHM(path, create=True)
        try:
            pol = start_plugin(td, mode, COPACK_PHASE_SHM_PATH=str(path))
            t = time.monotonic()
            shm.set_agent("a", "THINKING", t - 10.0, expected_tool_s=3.0)
            shm.set_agent("b", "ACTING", t - 1.0, expected_tool_s=3.0)
            shm.set_agent("c", "IDLE", t - 5.0)
            for i, aid in enumerate(("a", "b", "c")):
                pol.insert(b"%s1" % aid.encode(), StandInChunk(i), StandInReq(aid, f"r{i}"))
            with mock.patch.object(mod.time, "monotonic", return_value=t):
                got = pol.evict(3, set())
            return pol, [k for k, _ in got]
        finally:
            shm.close()

    def test_the_plugin_starts_with_the_level_and_orders_by_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pol, victims = self._victims("think_as_acting", td)
            self.assertEqual(pol._core.mode, "think_as_acting")
            self.assertEqual(victims, [b"c1", b"a1", b"b1"])
            self.assertEqual(pol._core.stats["phase_reloads"], 1)
            self.assertEqual(pol._core.table_stats["evicted_stale_table"], 0)
            # The level reads the table at an eviction call only, as the committed order does.
            self.assertNotIn(pol._core.mode, RULE_MODES)

    def test_the_committed_order_keeps_its_order_in_the_plugin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pol, victims = self._victims("phase_eta_v1", td)
            self.assertEqual(victims, [b"c1", b"b1", b"a1"])
            self.assertEqual(pol._core._agent_phases["a"].phase, "THINKING")

    def test_the_reference_sort_of_the_plugin_agrees(self) -> None:
        mod = load_plugin_module()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "phases.shm"
            shm = PhaseMapSHM(path, create=True)
            try:
                pol = start_plugin(td, "think_as_acting", COPACK_PHASE_SHM_PATH=str(path))
                t = time.monotonic()
                shm.set_agent("a", "THINKING", t - 10.0, expected_tool_s=3.0)
                shm.set_agent("b", "ACTING", t - 1.0, expected_tool_s=3.0)
                shm.set_agent("c", "IDLE", t - 5.0)
                for i, aid in enumerate(("a", "b", "c")):
                    pol.insert(b"%s1" % aid.encode(), StandInChunk(i), StandInReq(aid, f"r{i}"))
                with mock.patch.object(mod.time, "monotonic", return_value=t):
                    now = pol._sync_phases()
                    self.assertEqual(pol._victim_keys(3, set(), now), [b"c1", b"a1", b"b1"])
                    self.assertEqual(pol._victim_keys_reference(3, set(), now), [b"c1", b"a1", b"b1"])
            finally:
                shm.close()


if __name__ == "__main__":
    unittest.main()
