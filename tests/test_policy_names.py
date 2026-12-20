"""The docstrings say what the code does (no optimality or fair-queueing claim)."""

from __future__ import annotations

import inspect
import unittest

import benchmarks.kv_sim_server as kv_sim_server
import copack_agents.priority_proxy as priority_proxy
import copack_agents.vllm_phase_policy as vllm_phase_policy

BANNED = ("Belady-MIN", "Belady's MIN next", "Virtual Finish Time", "starvation-free",
          "mathematically", "fair-queueing deadline", "matched within 0.07%")


class TestNames(unittest.TestCase):
    def test_no_overclaiming_text(self) -> None:
        for mod in (vllm_phase_policy, priority_proxy, kv_sim_server):
            src = inspect.getsource(mod)
            for phrase in BANNED:
                self.assertNotIn(phrase, src, f"{mod.__name__}: {phrase!r}")

    def test_identifiers_stay(self) -> None:
        self.assertIn("auto_belady", vllm_phase_policy.VALID_MODES)
        self.assertTrue(hasattr(priority_proxy, "PrioritySchedulerHelper"))
        doc = vllm_phase_policy.__doc__ or ""
        self.assertIn("heuristic", doc)
        self.assertIn("deadline", priority_proxy.PrioritySchedulerHelper.__doc__ or "")


if __name__ == "__main__":
    unittest.main()
