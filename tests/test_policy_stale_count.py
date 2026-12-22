"""The count of evictions made under a stale phase table.

While the phase table's stamp is older than `stale_after_s`, every level
gives LRU's order. The key `evicted_stale_table` (in the core's `table_stats`
and in the stats file) counts the blocks evicted in such calls, so a run can
say what share of its evictions was not the level's own order. These tests check the count in the core, with a table
stamp on a fixed clock, and in the plugin (against the stand-in base; vLLM is
not run), with the shared table's own stamp. No test waits for real time: the
plugin's tests move the limit `stale_after_s`, not the clock.
"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from benchmarks.vllm_standin import StandInChunk, StandInReq
from copack_agents.phase_shm import PhaseMapSHM
from copack_agents.vllm_phase_policy import LOGGED_LRU_MODE, VALID_MODES, PhaseAwareCachePolicy

from test_policy_hold_env import start_plugin

TABLE = {"gone": "CLOSED", "idle": "IDLE", "busy": {"phase": "THINKING", "ts": 990.0}}
READS_THE_TABLE = tuple(m for m in VALID_MODES if m != LOGGED_LRU_MODE)


def _core(mode: str, use_index: bool, table_ts: float | None) -> PhaseAwareCachePolicy:
    pol = PhaseAwareCachePolicy(mode=mode, use_index=use_index)
    for key, aid in (("k1", "busy"), ("k2", "gone"), ("k3", "idle"), ("k4", "busy"), ("k5", "gone"), ("k6", None)):
        pol.put(key, agent_id=aid)
    pol.set_phases_direct(dict(TABLE), now=1000.0, table_ts=table_ts)
    return pol


class TestTheCoreCounts(unittest.TestCase):
    def test_the_key_starts_at_zero(self) -> None:
        pol = PhaseAwareCachePolicy(mode="phase_eta_v1")
        self.assertEqual(pol.table_stats, {"evicted_stale_table": 0})
        # `stats` keeps its keys: the simulator's rows compare them exactly.
        self.assertNotIn("evicted_stale_table", pol.stats)

    def test_a_fresh_table_counts_nothing(self) -> None:
        for mode in VALID_MODES:
            for use_index in (True, False):
                pol = _core(mode, use_index, table_ts=1000.0)
                self.assertFalse(pol.evicts_under_stale_table(1030.0), mode)  # 30 s old: at the limit, not past it
                self.assertEqual(len(pol.select_victims(4, now=1030.0)), 4)
                self.assertEqual(pol.stats["evictions"], 4, mode)
                self.assertEqual(pol.table_stats["evicted_stale_table"], 0, mode)

    def test_a_stale_table_counts_every_block_of_the_call(self) -> None:
        for mode in READS_THE_TABLE:
            for use_index in (True, False):
                pol = _core(mode, use_index, table_ts=1000.0)
                # Two blocks while the table is fresh, then three while it is 31 s old.
                self.assertEqual(len(pol.select_victims(2, now=1001.0)), 2)
                left = list(pol._lru)
                self.assertTrue(pol.evicts_under_stale_table(1031.0), mode)
                self.assertEqual(pol.select_victims(3, now=1031.0), left[:3], mode)  # LRU's order
                self.assertEqual(pol.stats["evictions"], 5, mode)
                self.assertEqual(pol.table_stats["evicted_stale_table"], 3, mode)
                # A stale eviction keeps its old place in the counts by phase.
                self.assertGreaterEqual(pol.stats["evicted_unknown"], 3, mode)
                # A new table ends it.
                pol.set_phases_direct(dict(TABLE), now=1040.0, table_ts=1040.0)
                self.assertEqual(len(pol.select_victims(1, now=1041.0)), 1)
                self.assertEqual(pol.table_stats["evicted_stale_table"], 3, mode)

    def test_a_table_with_no_stamp_is_never_stale(self) -> None:
        for mode in READS_THE_TABLE:
            pol = _core(mode, True, table_ts=None)
            pol.select_victims(6, now=99999.0)
            self.assertEqual(pol.table_stats["evicted_stale_table"], 0, mode)

    def test_logged_lru_does_not_read_the_table_and_counts_nothing(self) -> None:
        for use_index in (True, False):
            pol = _core(LOGGED_LRU_MODE, use_index, table_ts=1000.0)
            self.assertTrue(pol.table_is_stale(1031.0))
            self.assertFalse(pol.evicts_under_stale_table(1031.0))
            self.assertEqual(pol.select_victims(6, now=1031.0), ["k1", "k2", "k3", "k4", "k5", "k6"])
            self.assertEqual(pol.stats["evictions"], 6)
            self.assertEqual(pol.table_stats["evicted_stale_table"], 0)

    def test_the_index_and_the_full_sort_count_the_same(self) -> None:
        for mode in VALID_MODES:
            a, b = _core(mode, True, 1000.0), _core(mode, False, 1000.0)
            for now, n in ((1001.0, 1), (1031.0, 2), (1100.0, 3)):
                self.assertEqual(a.select_victims(n, now=now), b.select_victims(n, now=now), mode)
            self.assertEqual(a.stats, b.stats, mode)
            self.assertEqual(a.table_stats, b.table_stats, mode)
            self.assertEqual(a.table_stats["evicted_stale_table"], 0 if mode == LOGGED_LRU_MODE else 5, mode)


class TestThePluginCounts(unittest.TestCase):
    def _run(self, mode: str, td: str, stats_out: Path | None = None) -> tuple[object, list[list[bytes]]]:
        """Seven blocks of three agents and a shared table that was stamped
        once. Three blocks go while the table counts as fresh, four while it
        counts as stale. Returns the plugin and the victims of both calls."""
        path = Path(td) / f"phases-{mode}.shm"
        shm = PhaseMapSHM(path, create=True)
        try:
            env = {"COPACK_PHASE_SHM_PATH": str(path)}
            if stats_out is not None:
                env["COPACK_POLICY_STATS_OUT"] = str(stats_out)
            pol = start_plugin(td, mode, **env)
            now = time.monotonic()
            shm.set_agent("gone", "CLOSED", now)
            shm.set_agent("idle", "IDLE", now)
            shm.set_agent("busy", "THINKING", now)
            for i, aid in enumerate(("busy", "gone", "idle", "busy", "gone", "idle", "busy")):
                pol.insert(b"k%d" % i, StandInChunk(i), StandInReq(aid, f"r{i}"))
            pol._core.stale_after_s = 1.0e9  # the table counts as fresh
            first = [k for k, _ in pol.evict(3, set())]
            pol._core.stale_after_s = -1.0  # any stamped table counts as stale
            second = [k for k, _ in pol.evict(4, set())]
            return pol, [first, second]
        finally:
            shm.close()

    def test_the_plugin_counts_the_blocks_of_a_stale_call(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for mode in ("phase_eta_v1", "ttl_hold", "closed_only"):
                pol, (first, second) = self._run(mode, td)
                stats = pol._core.stats
                self.assertEqual(stats["phase_reloads"], 1, mode)  # the table was read
                self.assertEqual(stats["evictions"], 7, mode)
                self.assertEqual(pol._core.table_stats["evicted_stale_table"], 4, mode)
                # While fresh the level acts: the CLOSED agent's two blocks go first.
                self.assertEqual(first[:2], [b"k1", b"k4"], mode)
                # While stale the order is the base class's: oldest first.
                self.assertEqual(second, sorted(second), mode)

    def test_logged_lru_counts_nothing_in_the_plugin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pol, (first, second) = self._run(LOGGED_LRU_MODE, td)
            self.assertEqual(first + second, [b"k%d" % i for i in range(7)])
            self.assertEqual(pol._core.stats["evictions"], 7)
            self.assertEqual(pol._core.table_stats["evicted_stale_table"], 0)

    def test_a_server_with_no_table_has_no_stamp_and_counts_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pol = start_plugin(td, "phase_eta_v1")  # no shared table, and the JSON map does not exist
            pol._core.stale_after_s = -1.0
            pol.insert(b"k0", StandInChunk(0), StandInReq("a0", "r"))
            self.assertEqual(len(pol.evict(1, set())), 1)
            self.assertEqual(pol._core.stats["evictions"], 1)
            self.assertEqual(pol._core.table_stats["evicted_stale_table"], 0)

    def test_the_stats_file_holds_the_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats.json"
            pol, _ = self._run("phase_eta_v1", td, stats_out=out)
            req = StandInReq("busy", "r")
            for i in range(23):  # 2 calls so far; the file is written at the 25th
                pol.insert(b"n%d" % i, StandInChunk(100 + i), req)
                self.assertEqual(len(pol.evict(1, set())), 1)
            stats = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(stats["evictions"], 30)
            self.assertEqual(stats["evicted_stale_table"], 27)  # 4 + 23, all after the limit moved
            self.assertEqual(stats["evicted_stale_table"], pol._core.table_stats["evicted_stale_table"])


if __name__ == "__main__":
    unittest.main()
