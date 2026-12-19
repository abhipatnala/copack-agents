"""The evict() cost script: what each row times, and that every way picks the same victims."""

from __future__ import annotations

import contextlib
import io
import json
import unittest
from unittest import mock

import benchmarks.kv_evict_cost as cost
from benchmarks.kv_evict_cost import WAYS, WHAT, main, make_plugin, make_policy, time_mode


class TestEvictCost(unittest.TestCase):
    def test_tier_size_stays_fixed(self) -> None:
        pol, _ = make_policy("phase_eta_v1", 50, 8)
        self.assertEqual(len(pol), 50)
        xs = time_mode("phase_eta_v1", 50, 8, 30)
        self.assertEqual(len(xs), 30)
        self.assertTrue(all(x >= 0 for x in xs))

    def test_cli_prints_one_line_per_mode_way_and_size(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main(["--sizes", "20,40", "--agents", "4", "--modes", "auto_belady,phase_eta_v1"]), 0)
        rows = [json.loads(x) for x in buf.getvalue().splitlines()]
        self.assertEqual(len(rows), 22)  # per size: the floor, and 2 modes x 5 ways
        self.assertEqual({r["blocks"] for r in rows}, {20, 40})
        self.assertEqual({r["way"] for r in rows}, {"floor", "sorted", "index", "rank", "plugin", "plugin_old"})
        for r in rows:
            self.assertEqual(r["times"], WHAT[r["way"]])

    def test_the_row_called_plugin_times_the_whole_evict_call(self) -> None:
        """The plugin's own evict() runs once per timed call, and the tier
        keeps its size. At 7a2bba2 the row called "pass (plugin)" timed only
        the ranking of a key list that was built before the clock started."""
        made = []
        real = cost.make_plugin

        def spy(*a, **kw):
            made.append(real(*a, **kw))
            return made[-1]

        with mock.patch.object(cost, "make_plugin", spy):
            xs = time_mode("phase_eta_v1", 50, 8, 12, way="plugin")
        (pol, _, _), = made
        self.assertEqual(len(xs), 12)
        self.assertEqual(pol._core.timing["evict_calls"], 12)
        self.assertEqual(pol._core.stats["evictions"], 12)
        self.assertEqual(len(pol.chunks), 50)
        self.assertIn("whole evict() call", WHAT["plugin"])

    def test_the_row_that_times_the_ranking_alone_says_so(self) -> None:
        self.assertIn("rank", WAYS)
        self.assertNotIn("pass", WAYS)
        self.assertIn("ranking only", WHAT["rank"])
        self.assertIn("not the plugin's call", WHAT["rank"])
        with self.assertRaises(ValueError):
            time_mode("phase_eta_v1", 20, 4, 2, way="pass")
        # The ranking alone never calls the plugin.
        with mock.patch.object(cost, "make_plugin", side_effect=AssertionError("plugin built")):
            self.assertEqual(len(time_mode("phase_eta_v1", 20, 4, 3, way="rank")), 3)

    def test_the_old_rule_row_uses_the_same_harness(self) -> None:
        xs = time_mode("auto_belady", 40, 6, 5, way="plugin_old")
        self.assertEqual(len(xs), 5)

    def test_every_way_picks_the_same_victims(self) -> None:
        for mode in ("auto_belady", "phase_eta_v1", "closed_only"):
            a, now = make_policy(mode, 200, 12, use_index=False)
            b, _ = make_policy(mode, 200, 12, use_index=True)
            c, _ = make_policy(mode, 200, 12, use_index=True)
            d, _, _ = make_plugin(mode, 200, 12)
            for i in range(60):
                t = now + i * 0.5
                (va,) = a.select_victims(count=1, now=t)
                (vb,) = b.select_victims(count=1, now=t)
                (vc,), seen = c.rank_keys(((k, 0) for k in list(c._lru)), 1, t)
                c.remove(vc)
                (ve,) = d._victim_keys_reference(1, set(), t)
                with mock.patch("time.monotonic", return_value=t):
                    ((vd, _),) = d.evict(1, set())
                self.assertEqual((va, va, va, va, seen), (vb, vc, vd, ve, 200 - i), f"{mode} call {i}")


if __name__ == "__main__":
    unittest.main()
