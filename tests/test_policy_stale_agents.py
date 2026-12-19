"""v1 drops an agent that left the phase table, after a bounded time or count."""

from __future__ import annotations

import unittest

from copack_agents.vllm_phase_policy import PhaseAwareCachePolicy, V1Params


def _v1(**kw) -> PhaseAwareCachePolicy:
    return PhaseAwareCachePolicy(mode="phase_eta_v1", v1_params=V1Params(**kw) if kw else None)


class TestStaleAgents(unittest.TestCase):
    def _two_agents(self, pol: PhaseAwareCachePolicy) -> None:
        pol.set_phases_direct(
            {"gone": {"phase": "THINKING", "ts": 100.0},
             "live": {"phase": "ACTING", "ts": 100.0, "expected_tool_s": 2.0}}, now=100.0)
        pol.put("gone:0", agent_id="gone")
        pol.put("live:0", agent_id="live")

    def test_eviction_order_after_the_bound(self) -> None:
        """An agent was THINKING and left the table. One hour later its block
        goes first, before the block of a live agent 1 s into a 2 s tool."""
        pol = _v1()
        self._two_agents(pol)
        pol.set_phases_direct({"live": {"phase": "ACTING", "ts": 3700.0, "expected_tool_s": 2.0}}, now=3700.0)
        self.assertNotIn("gone", pol._agent_phases)
        self.assertEqual(pol.evict(1, now=3701.0), ["gone:0"])

    def test_eviction_order_within_the_bound(self) -> None:
        """Fix (d) still holds for a short gap: one failed slot read does not
        turn a waiting agent's block into the first victim."""
        pol = _v1()
        self._two_agents(pol)
        pol.set_phases_direct({"live": {"phase": "ACTING", "ts": 100.5, "expected_tool_s": 2.0}}, now=100.5)
        self.assertEqual(pol._agent_phases["gone"].phase, "THINKING")
        self.assertEqual(pol.evict(1, now=101.0), ["live:0"])

    def test_time_bound(self) -> None:
        pol = _v1(missing_keep_s=5.0)
        pol.set_phases_direct({"a": {"phase": "IDLE", "ts": 0.0}, "b": {"phase": "IDLE", "ts": 0.0}}, now=0.0)
        pol.set_phases_direct({"b": {"phase": "IDLE", "ts": 0.0}}, now=1.0)
        pol.set_phases_direct({"b": {"phase": "IDLE", "ts": 0.0}}, now=5.0)
        self.assertIn("a", pol._agent_phases)  # last seen at 0.0, 5.0 s ago: still kept
        pol.set_phases_direct({"b": {"phase": "IDLE", "ts": 0.0}}, now=5.5)
        self.assertNotIn("a", pol._agent_phases)
        self.assertNotIn("a", pol._seen_at)

    def test_snapshot_bound(self) -> None:
        pol = _v1(missing_keep_snapshots=3, missing_keep_s=1e9)
        pol.set_phases_direct({"a": "IDLE", "b": "IDLE"}, now=0.0)
        for i in range(3):
            pol.set_phases_direct({"b": "IDLE"}, now=0.0)
            self.assertIn("a", pol._agent_phases, i)
        pol.set_phases_direct({"b": "IDLE"}, now=0.0)
        self.assertNotIn("a", pol._agent_phases)

    def test_count_bound_drops_the_longest_missing_first(self) -> None:
        pol = _v1(missing_keep_max=2, missing_keep_s=1e9, missing_keep_snapshots=10**9)
        pol.set_phases_direct({"a": "IDLE", "b": "IDLE", "c": "IDLE", "z": "IDLE"}, now=0.0)
        pol.set_phases_direct({"b": "IDLE", "c": "IDLE", "z": "IDLE"}, now=1.0)  # a missing
        pol.set_phases_direct({"z": "IDLE"}, now=2.0)  # b and c missing too
        self.assertEqual(sorted(pol._agent_phases), ["b", "c", "z"])

    def test_an_agent_that_returns_is_not_missing(self) -> None:
        pol = _v1(missing_keep_s=5.0)
        pol.set_phases_direct({"a": "IDLE", "b": "IDLE"}, now=0.0)
        pol.set_phases_direct({"b": "IDLE"}, now=1.0)
        pol.set_phases_direct({"a": "IDLE", "b": "IDLE"}, now=2.0)
        self.assertEqual(pol._missing, {})
        pol.set_phases_direct({"b": "IDLE"}, now=6.5)  # missing again: the clock starts again
        self.assertIn("a", pol._agent_phases)

    def test_size_of_what_v1_keeps(self) -> None:
        """10,000 agents come and leave one at a time, one per second. With
        the default 30 s bound v1 keeps the agents of the last 30 s, not all."""
        pol = _v1()
        for i in range(10000):
            pol.set_phases_direct({f"a{i}": {"phase": "IDLE", "ts": float(i)}}, now=float(i))
            pol.set_phases_direct({f"a{i}": {"phase": "THINKING", "ts": float(i) + 0.5}}, now=float(i) + 0.5)
        sizes = {
            "table": len(pol._agent_phases),
            "last_seen": len(pol._obs_last),
            "idle_averages": len(pol._idle_ewma_agent),
            "missing": len(pol._missing),
            "thinking": sum(1 for e in pol._agent_phases.values() if e.phase == "THINKING"),
        }
        for name, n in sizes.items():
            self.assertLessEqual(n, 32, f"{name}: {sizes}")
        self.assertGreaterEqual(sizes["table"], 30, sizes)

    def test_v0_is_unchanged(self) -> None:
        v0 = PhaseAwareCachePolicy(mode="auto_belady")
        v0.set_phases_direct({"a": "IDLE", "b": "IDLE"}, now=0.0)
        v0.set_phases_direct({"b": "IDLE"}, now=0.1)
        self.assertEqual(sorted(v0._agent_phases), ["b"])
        self.assertEqual(v0._missing, {})


if __name__ == "__main__":
    unittest.main()
