"""A block evicted in a stale call is counted under `evicted_unknown`, and
under no other phase.

A reader of the stats file takes the evictions under an unknown phase that
were not stale as `evicted_unknown - evicted_stale_table`. That holds only
if every block of a stale call is in both counts. The tier here holds blocks
of a CLOSED, an IDLE, a THINKING and an ACTING agent, blocks with two owners
and a block with none, so a count under another phase would show.
"""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from benchmarks.vllm_standin import StandInChunk, StandInReq
from copack_agents.phase_shm import PhaseMapSHM
from copack_agents.vllm_phase_policy import LOGGED_LRU_MODE, VALID_MODES, PhaseAwareCachePolicy

from test_policy_hold_env import start_plugin

TABLE = {"gone": "CLOSED", "idle": "IDLE", "busy": {"phase": "THINKING", "ts": 990.0},
         "tool": {"phase": "ACTING", "ts": 995.0, "expected_tool_s": 60.0}}
OTHER_PHASES = ("evicted_closed", "evicted_idle", "evicted_thinking", "evicted_acting", "evicted_shared")
USES_THE_TABLE = tuple(m for m in VALID_MODES if m != LOGGED_LRU_MODE)
BLOCKS = (("k1", ("busy",)), ("k2", ("gone",)), ("k3", ("idle",)), ("k4", ("busy", "idle")), ("k5", ("tool",)),
          ("k6", ()), ("k7", ("gone", "tool")), ("k8", ("idle",)), ("k9", ("tool", "busy")))


class TestAStaleVictimIsCountedUnderUnknown(unittest.TestCase):
    def _check(self, core: PhaseAwareCachePolicy, before: dict[str, int], n: int, what: str) -> None:
        self.assertEqual(core.table_stats["evicted_stale_table"], n, what)
        self.assertEqual(core.stats["evictions"] - before["evictions"], n, what)
        self.assertEqual(core.stats["evicted_unknown"] - before["evicted_unknown"], n, what)
        for key in OTHER_PHASES:
            self.assertEqual(core.stats[key], before[key], f"{what} {key}")
        self.assertLessEqual(core.table_stats["evicted_stale_table"], core.stats["evicted_unknown"], what)

    def test_the_core(self) -> None:
        for mode in USES_THE_TABLE:
            for use_index in (True, False):
                pol = PhaseAwareCachePolicy(mode=mode, use_index=use_index)
                for key, owners in BLOCKS:
                    pol.put(key, agent_id=owners[0] if owners else None)
                    for aid in owners[1:]:
                        pol.tag_chunk(key, aid)
                pol.set_phases_direct(dict(TABLE), now=1000.0, table_ts=1000.0)
                self.assertEqual(len(pol.select_victims(3, now=1001.0)), 3)  # fresh: the level's own order
                self.assertEqual(pol.table_stats["evicted_stale_table"], 0)
                before = dict(pol.stats)
                self.assertEqual(len(pol.select_victims(6, now=1031.0)), 6)  # stale
                self._check(pol, before, 6, f"{mode} index={use_index}")

    def test_a_call_has_one_answer_also_when_the_stamp_moves_in_it(self) -> None:
        """The table's writer can stamp it again between the pick and the
        count. The call keeps the answer of its first look: here the table is
        31 s old at the first look and new at every later one."""
        for use_index in (True, False):
            pol = PhaseAwareCachePolicy(mode="phase_eta_v1", use_index=use_index)
            for key, owners in BLOCKS:
                pol.put(key, agent_id=owners[0] if owners else None)
            pol.set_phases_direct(dict(TABLE), now=1000.0, table_ts=1000.0)
            ages = iter([31.0])
            pol._table_age_s = lambda now: next(ages, 0.0)  # type: ignore[method-assign]
            before = dict(pol.stats)
            self.assertEqual(pol.select_victims(4, now=1031.0), ["k1", "k2", "k3", "k4"])  # LRU's order
            self._check(pol, before, 4, f"index={use_index}")

    def test_the_plugin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for mode in USES_THE_TABLE:
                path = Path(td) / f"phases-{mode}.shm"
                shm = PhaseMapSHM(path, create=True)
                try:
                    pol = start_plugin(td, mode, COPACK_PHASE_SHM_PATH=str(path))
                    now = time.monotonic()
                    for aid, phase in (("gone", "CLOSED"), ("idle", "IDLE"), ("busy", "THINKING"), ("tool", "ACTING")):
                        shm.set_agent(aid, phase, now, expected_tool_s=60.0)
                    for i, (key, owners) in enumerate(BLOCKS):
                        if owners:
                            pol.insert(key.encode(), StandInChunk(i), StandInReq(owners[0], f"r{i}"))
                            for aid in owners[1:]:  # a second request uses the block: two owners
                                pol.on_request_access([key.encode()], StandInReq(aid, f"s{i}"))
                        else:
                            pol.insert(key.encode(), StandInChunk(i), StandInReq(None, f"r{i}"))
                    pol._core.stale_after_s = 1.0e9  # the table counts as fresh
                    self.assertEqual(len(pol.evict(3, set())), 3)
                    self.assertEqual(pol._core.table_stats["evicted_stale_table"], 0)
                    before = dict(pol._core.stats)
                    pol._core.stale_after_s = -1.0  # any stamped table counts as stale
                    self.assertEqual(len(pol.evict(6, set())), 6)
                    self._check(pol._core, before, 6, mode)
                finally:
                    shm.close()


if __name__ == "__main__":
    unittest.main()
