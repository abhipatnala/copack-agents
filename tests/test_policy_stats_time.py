"""The count and the summed time of the plugin's eviction calls in its stats file.

The analysis of test C prints, for each server, how much time its eviction
calls took. The stats file of COPACK_POLICY_STATS_OUT holds that in two keys:
`evict_calls` (the count of calls) and `evict_ns_total` (their summed time in
nanoseconds, measured inside the plugin's `evict`). This module pins both keys and what they count,
so that a later change cannot drop them without a test failing. The plugin
runs against the stand-in base; vLLM is not run.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.vllm_standin import StandInChunk, StandInReq

from test_policy_hold_env import start_plugin


class TestEvictTimeInTheStatsFile(unittest.TestCase):
    def test_the_two_keys_count_every_call_and_its_time(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for mode in ("phase_eta_v1", "lru_logged", "think_as_acting", "ttl_hold"):
                out = Path(td) / f"stats-{mode}.json"
                pol = start_plugin(td, mode, COPACK_POLICY_STATS_OUT=str(out))
                req = StandInReq("a0", "r")
                # One call that cannot be met (nothing to evict) and one with n = 0 first.
                self.assertIsNone(pol.evict(1, set()))
                self.assertEqual(pol.evict(0, set()), [])
                for i in range(25):
                    pol.insert(b"k%d" % i, StandInChunk(i), req)
                    self.assertEqual(len(pol.evict(1, set())), 1)
                stats = json.loads(out.read_text(encoding="utf-8"))
                # 26 calls with n > 0: the one that returned None counts, the call with n = 0 does not.
                self.assertEqual(stats["evict_calls"], 26, mode)
                self.assertEqual(stats["evictions"], 25, mode)
                self.assertIsInstance(stats["evict_ns_total"], int)
                self.assertGreater(stats["evict_ns_total"], 0, mode)
                self.assertGreaterEqual(stats["evict_ns_total"], stats["evict_ns_max"], mode)
                self.assertGreaterEqual(stats["evict_ns_max"], stats["evict_ns_last"], mode)
                # The file holds what the core holds.
                self.assertEqual((stats["evict_calls"], stats["evict_ns_total"]),
                                 (pol._core.timing["evict_calls"], pol._core.timing["evict_ns_total"]), mode)

    def test_the_file_at_the_start_has_both_keys_at_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats.json"
            start_plugin(td, "phase_eta_v1", COPACK_POLICY_STATS_OUT=str(out))
            stats = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual((stats["evict_calls"], stats["evict_ns_total"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
