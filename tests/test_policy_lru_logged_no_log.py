"""The level lru_logged with the access log off.

Test C runs its LRU servers through the plugin, at the level `lru_logged`,
and does not set COPACK_ACCESS_LOG. `tests/test_policy_live_path.py` shows
that the level evicts in the stock class's order with the log on. This
module shows the same with the log off: the plugin (against the stand-in
base; vLLM is not run) and the stock class get the same made-up calls, and
give the same victims in the same order at every eviction call, whatever the
phase table says. No log file is written, and no chunk size is needed.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks.vllm_standin import StandInChunk, StandInLRUCachePolicy, StandInReq

from test_policy_hold_env import start_plugin
from test_policy_live_path import _Stream

# A table that every other level would act on.
TABLE = {"a0": "CLOSED", "a1": "IDLE", "a2": {"phase": "ACTING", "ts": 0.0, "expected_tool_s": 900.0},
         "a3": "THINKING", "a4": "THINKING"}


class TestLoggedLruWithTheLogOff(unittest.TestCase):
    def _compare(self, mode: str, seed: int, steps: int = 300) -> tuple[Any, list[Any], bool]:
        """Returns the plugin, its victims, and whether every eviction call
        and the evictable order agreed with the stock class at every step."""
        with tempfile.TemporaryDirectory() as td:
            plugin = start_plugin(td, mode, capacity=64)  # COPACK_ACCESS_LOG and the chunk size are not set
            plugin._core.set_phases_direct(dict(TABLE))
            stock = StandInLRUCachePolicy(cache_capacity=64)
            stream = _Stream(seed)
            victims: list[Any] = []
            same = True
            for _ in range(steps):
                out = stream.step([plugin, stock])
                if out:
                    same = same and out[0] == out[1]
                    victims.extend(out[0] or [])
                if list(plugin.chunks) != list(stock.chunks):
                    # The two tiers hold other blocks: the same calls no longer mean the same.
                    return plugin, victims, False
                same = same and [k for _, k in plugin._iter_evictable()] == [k for _, k in stock._iter_evictable()]
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), [])  # no log, no other file
            return plugin, victims, same

    def test_it_evicts_in_exactly_the_order_of_the_stock_class(self) -> None:
        evictions = 0
        for seed in range(20):
            plugin, victims, same = self._compare("lru_logged", seed)
            self.assertIsNone(plugin._alog, f"seed {seed}")
            self.assertTrue(same, f"seed {seed}")
            # The books still count: one eviction for each victim, none under a stale table.
            self.assertEqual(plugin._core.stats["evictions"], len(victims), f"seed {seed}")
            self.assertEqual(plugin._core.table_stats["evicted_stale_table"], 0)
            evictions += len(victims)
        self.assertGreater(evictions, 500)

    def test_the_comparison_can_fail(self) -> None:
        """The same calls through a level that acts on the table do not give
        the stock class's victims, so the test above can tell the two apart."""
        differ = sum(1 for seed in range(20) if not self._compare("closed_only", seed)[2])
        self.assertGreater(differ, 10)


class TestLoggedLruHandsTheCallToTheStockClass(unittest.TestCase):
    """The plugin's own pass over the tier (`_victim_keys`) gives LRU's
    victims too when no level acts, but it reads every evictable chunk. A
    test of the victims cannot tell the two paths apart, so these tests make
    that pass raise."""

    def _evict(self, mode: str, n_chunks: int, n: int) -> list[Any]:
        with tempfile.TemporaryDirectory() as td:
            plugin = start_plugin(td, mode, capacity=8)
            req = StandInReq("a0", "r")
            for i in range(n_chunks):
                plugin.insert(b"k%d" % i, StandInChunk(i), req)
            ran = AssertionError("the plugin's own pass ran")
            with mock.patch.object(type(plugin), "_victim_keys", side_effect=ran):
                return [key for key, _ in plugin.evict(n, set())]

    def test_the_plugins_own_pass_does_not_run(self) -> None:
        self.assertEqual(self._evict("lru_logged", 4, 2), [b"k0", b"k1"])

    def test_a_level_that_orders_by_the_table_does_run_it(self) -> None:
        with self.assertRaises(AssertionError):
            self._evict("phase_eta_v1", 1, 1)


if __name__ == "__main__":
    unittest.main()
