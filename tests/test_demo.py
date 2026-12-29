"""Headless unit tests for `copack-agents demo --fast` (real mmap/munmap slabs, no GPU)."""

from __future__ import annotations

import contextlib
import io
import unittest

from copack_agents import cli, demo


class TestDemo(unittest.TestCase):
    def test_demo_fast_headless_conserves_ram_and_shifts_both_ways(self) -> None:
        buf = io.StringIO()
        res = demo.run_demo(fast=True, color=False, out=buf, live=False, tick_s=0.0)
        text = buf.getvalue()

        self.assertEqual(res.conservation_violations, 0, msg=res.violation_msgs)
        self.assertGreaterEqual(res.shifts_to_kv, 1)
        self.assertGreaterEqual(res.shifts_to_sb, 1)
        self.assertEqual(len(res.ticks), demo.N_TICKS)
        # Real munmap happened (reaping and/or budget shrink) and CLOSED agents were reaped.
        self.assertGreaterEqual(res.slab_releases, 1)
        self.assertGreaterEqual(res.closed_reaped_chunks, 1)
        # The fixed shared pool is always exactly split between sandboxes and KV.
        for t in res.ticks:
            self.assertEqual(t.sb_cap_mb + t.kv_budget_mb, demo.SHARED_MB)
            self.assertLessEqual(t.kv_alloc_mb, t.kv_budget_mb)
        # Burst: sandbox cap grows during wave 2 and KV regrows in wave 3.
        w1_end = [t for t in res.ticks if t.wave == 0][-1]
        w2_max = max(t.sb_cap_mb for t in res.ticks if t.wave == 1)
        w2_min_kv = min(t.kv_budget_mb for t in res.ticks if t.wave == 1)
        w3_end = res.ticks[-1]
        self.assertGreater(w2_max, w1_end.sb_cap_mb)
        self.assertGreater(w3_end.kv_budget_mb, w2_min_kv)
        self.assertIn(demo.LABEL, text)
        self.assertIn("conservation violations: 0", text)
        self.assertNotIn("\x1b[", text)  # --no-color / headless output has no ANSI codes

    def test_demo_live_color_bar_chart_renders_cleanly(self) -> None:
        buf = io.StringIO()
        res = demo.run_demo(fast=True, color=True, out=buf, live=True, tick_s=0.0)
        text = buf.getvalue()
        self.assertEqual(res.conservation_violations, 0)
        self.assertIn("\x1b[", text)
        self.assertIn("shared pool", text)
        self.assertIn("process RSS", text)

    def test_demo_cli_subcommand_runs_fast_headless(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["demo", "--fast", "--no-color", "--no-live"])
        text = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn(demo.LABEL, text)
        self.assertIn("conservation violations: 0", text)
        self.assertNotIn("\x1b[", text)


if __name__ == "__main__":
    unittest.main()
