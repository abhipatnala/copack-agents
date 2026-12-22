"""A budget for a whole merge's waits at the I/O gate (merge_gate_budget_ms).

One run of merge_diff waits before each chunk of its diff while the gate is held: up to 40
waits of 2.5 ms. With `--gate-budget-ms N` the run waits for at most N ms over all of its
chunks, counted as 2.5 ms for each wait. When the budget is spent the run waits no more.
Each run of the helper has its own budget, so the second try of a merge starts a new one.
The coordinator passes the flag only when CoordinatorConfig.merge_gate_budget_ms is above 0.

The coordinator's own freeze runs against tests/fake_firecracker.py and the real merge_diff,
under a gate that a live holder keeps (its stamp is fresh).
Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
A missing binary is a failure, not a skip.
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import (  # noqa: E402
    SCRATCH,
    LimitedTest,
    lay_out_fork,
    require_binaries,
    run_merge,
    short_link,
    write_gate,
)
from test_freeze_crash_safe import freeze, new_snapshot  # noqa: E402
from test_freeze_entries import helper_that_dies  # noqa: E402
from test_freeze_time_stamps import freeze_by_reaper  # noqa: E402
from test_resume_vm_keyword import N, Fixture  # noqa: E402

from copack_agents.config import CoordinatorConfig  # noqa: E402
from copack_agents.fc_coordinator import VMState  # noqa: E402

WAITS_PER_CHUNK = 40    # the most waits before one chunk (merge_diff.c, maybe_yield_io_gate)
WAIT_MS = 2.5           # one wait
SCATTERED = "3:" + ",".join(str(i) for i in range(0, N, 2))  # 32 pages that do not touch: 32 chunks
# The keys of the helper's report line, in their order.
REPORT_KEYS = ["merged_bytes", "merged_mb", "skipped_clean_mb", "extents", "io_gate_yields", "direct", "elapsed_ms",
               "gen", "inplace_mb", "journal_mb", "skipped_clean_bytes", "journal_bytes", "scan_ms",
               "prepare_sync_ms", "commit_ms", "apply_ms", "commit_mono_ns", "commit_synced", "slot_bytes_at_commit",
               "start_mono_ns", "chunks"]


def tearDownModule() -> None:
    SCRATCH.finish()


class GateBudget(LimitedTest):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def freeze_under_gate(self, name: str, dirty: str, budget: int, free_after_s: float | None = None,
                          kills: int = 0) -> tuple[bool, dict[str, Any], list[str], Any]:
        """One freeze by the reaper of a live fake VM under a held gate. Returns (it worked,
        the freeze's record, the helper's command line, the coordinator's stats)."""
        with SCRATCH.case(name) as d, short_link(d) as short:
            fx = Fixture(d, short, dirty=dirty)
            coord, rec = fx.coord, fx.rec
            try:
                coord.cfg.merge_gate_budget_ms = budget
                coord._restore_frozen(rec)
                rec.state = VMState.HOT
                gate = d / "gate.held"
                write_gate(gate, 1, time.monotonic_ns())  # a live holder: the stamp is fresh
                merge_cmd = coord._merge_cmd
                cmds: list[list[str]] = []

                def with_gate(*a: Any) -> list[str]:
                    cmd = merge_cmd(*a) + ["--io-gate", str(gate)]
                    cmds.append(cmd)
                    return cmd

                coord._merge_cmd = with_gate
                if kills:
                    coord.merge_bin, _count = helper_that_dies(d, coord.merge_bin, kills)
                timer = None
                if free_after_s is not None:
                    timer = threading.Timer(free_after_s, write_gate, (gate, 0, time.monotonic_ns()))
                    timer.start()
                try:
                    ok, _before, _after = freeze_by_reaper(fx)
                finally:
                    if timer is not None:
                        timer.join(timeout=10.0)
                (e,) = coord.freeze_entries()
                return ok, e, cmds[0], coord.stats
            finally:
                fx.close()

    def report(self, label: str, e: dict[str, Any]) -> None:
        print(f"RESULT {label}: budget {e['gate_budget_ms']} ms, spent={e['gate_budget_spent']}, "
              f"{e['io_gate_yields']} wait(s) in {e['chunks']} chunk(s), scan {e['scan_ms']} ms, "
              f"window from the exit {e['exit_window_ms']:.3f} ms, tries {e['helper_runs']}", file=sys.stderr)

    def test_250_ms_with_one_chunk_is_not_spent(self) -> None:
        ok, e, cmd, _stats = self.freeze_under_gate("budget_one", "3:6,7", 250)
        self.report("one chunk", e)
        self.assertTrue(ok and e["committed"])
        self.assertEqual(cmd[cmd.index("--gate-budget-ms") + 1], "250")
        self.assertEqual((e["chunks"], e["io_gate_yields"]), (1, WAITS_PER_CHUNK), "40 waits fit in 250 ms")
        self.assertEqual((e["gate_budget_ms"], e["gate_budget_spent"]), (250, False))

    def test_250_ms_with_many_chunks_is_spent_at_100_waits(self) -> None:
        ok, e, _cmd, _stats = self.freeze_under_gate("budget_many", SCATTERED, 250)
        self.report("32 chunks", e)
        self.assertTrue(ok and e["committed"])
        self.assertEqual(e["chunks"], 32)
        self.assertEqual(e["io_gate_yields"], 100, "250 ms of waits of 2.5 ms")
        self.assertIs(e["gate_budget_spent"], True)
        # With no budget the 32 chunks would wait 32 x 100 ms. After the 100th wait no chunk waits.
        self.assertGreaterEqual(e["scan_ms"], 100 * WAIT_MS)
        self.assertLess(e["scan_ms"], 1000.0, "the chunks after the budget do not wait")
        self.assertLess(e["exit_window_ms"], 0.05 * 60_000, "far below the merge's timeout of 60 s")

    def test_a_gate_that_frees_in_the_middle(self) -> None:
        ok, e, _cmd, _stats = self.freeze_under_gate("budget_free", SCATTERED, 250, free_after_s=0.06)
        self.report("gate freed after 60 ms", e)
        self.assertTrue(ok and e["committed"])
        # Some waits before the holder left, then none: the budget was not spent.
        self.assertGreater(e["io_gate_yields"], 0)
        self.assertLess(e["io_gate_yields"], 100)
        self.assertIs(e["gate_budget_spent"], False)

    def test_0_is_todays_behaviour(self) -> None:
        ok, e, cmd, stats = self.freeze_under_gate("budget_off", "3:2,4,9", 0)
        self.report("budget off", e)
        self.assertTrue(ok and e["committed"])
        self.assertNotIn("--gate-budget-ms", cmd, "the command line as it always was")
        self.assertEqual((e["extents"], e["chunks"], e["io_gate_yields"]), (3, 3, 3 * WAITS_PER_CHUNK))
        self.assertEqual(stats.merge_io_gate_yields, 120)
        self.assertEqual((e["gate_budget_ms"], e["gate_budget_spent"]), (0, False))
        # The two keys come after the older ones, and each later key after them.
        self.assertEqual(list(e)[-3:], ["gate_budget_ms", "gate_budget_spent", "destroyed"])
        self.assertIs(e["destroyed"], False)

    def test_the_retry_of_a_killed_helper_starts_a_new_budget(self) -> None:
        ok, e, _cmd, stats = self.freeze_under_gate("budget_retry", SCATTERED, 250, kills=1)
        self.report("retry after a killed helper", e)
        # The first run waited 40 times before its first write and was killed there. The
        # second run, the one that committed, had the whole budget again: 100 waits.
        self.assertTrue(ok and e["committed"])
        self.assertEqual((e["helper_runs"], stats.merge_retries), (2, 1))
        self.assertEqual(e["io_gate_yields"], 100)
        self.assertIs(e["gate_budget_spent"], True)

    def test_nearby_budgets(self) -> None:
        # (budget in ms, diff, waits expected, spent): below one wait, exactly on the edge
        # of two waits, between two edges, and exactly the waits of one chunk. The very
        # large one is the next test.
        cases = [
            (1, "3:6,7", 0, True),          # below one wait of 2.5 ms: no wait at all
            (2, "3:6,7", 0, True),          # still below one wait
            (5, "3:6,7", 2, True),          # exactly two waits
            (6, "3:6,7", 2, True),          # between two and three: rounds down
            (100, "3:6,7", 40, False),      # exactly the 40 waits of one chunk: not spent
        ]
        for budget, dirty, waits, spent in cases:
            with self.subTest(budget=budget):
                ok, e, _cmd, _stats = self.freeze_under_gate(f"budget_{budget}", dirty, budget)
                self.report(f"budget {budget} ms", e)
                self.assertTrue(ok and e["committed"])
                self.assertEqual((e["io_gate_yields"], e["gate_budget_spent"]), (waits, spent))

    def test_a_bad_value_set_after_the_start_refuses_the_freeze_and_loses_nothing(self) -> None:
        # validate() runs at the start only. A freeze checks the value
        # again before it pauses the VM, so the VM goes on and no state is lost.
        with SCRATCH.case("budget_after_start") as d, short_link(d) as short:
            fx = Fixture(d, short, dirty="3:6,7")
            coord, rec = fx.coord, fx.rec
            try:
                coord._restore_frozen(rec)
                rec.state = VMState.HOT
                vm = rec.fc_proc
                for bad in (2.5, -1, "250", True, 2147483648):
                    with self.subTest(value=bad):
                        coord.cfg.merge_gate_budget_ms = bad  # type: ignore[assignment]
                        ok, _before, _after = freeze_by_reaper(fx)
                        self.assertFalse(ok, "the freeze is refused")
                        self.assertEqual(rec.state, VMState.HOT)
                        self.assertIs(rec.fc_proc, vm)
                        self.assertIsNone(vm.poll(), "the VM was not ended")
                        self.assertEqual((coord.stats.freeze_rollbacks, coord.freeze_entries()), (0, []))
                self.assertEqual(coord.stats.freeze_errors, 5)
                coord.cfg.merge_gate_budget_ms = 250
                ok, _before, _after = freeze_by_reaper(fx)
                (e,) = coord.freeze_entries()
                print(f"RESULT bad budgets after the start: 5 freezes refused before the pause, then 250 "
                      f"freezes: ok={ok}, committed={e['committed']}, seq={e['seq']}", file=sys.stderr)
                self.assertTrue(ok and e["committed"])
                self.assertEqual((e["seq"], e["gate_budget_ms"]), (1, 250))
            finally:
                fx.close()

    def test_a_very_large_budget_is_never_spent(self) -> None:
        ok, e, _cmd, _stats = self.freeze_under_gate("budget_large", "3:2,4,9", 2147483647)
        self.report("budget 2147483647 ms", e)
        self.assertTrue(ok and e["committed"])
        self.assertEqual((e["io_gate_yields"], e["gate_budget_spent"]), (3 * WAITS_PER_CHUNK, False))


class BudgetSetting(LimitedTest):
    def test_the_configuration_refuses_what_is_not_a_whole_number_of_0_or_more(self) -> None:
        self.assertEqual(CoordinatorConfig().merge_gate_budget_ms, 0, "off by default")
        for good in (0, 1, 250, 2147483647):
            CoordinatorConfig(merge_gate_budget_ms=good).validate()
        for bad in (-1, 2.5, 250.0, "250", True, None, 2147483648):
            with self.subTest(value=bad), self.assertRaises(ValueError) as cm:
                CoordinatorConfig(merge_gate_budget_ms=bad).validate()  # type: ignore[arg-type]
            self.assertIn("merge_gate_budget_ms", str(cm.exception))

    def test_the_coordinator_refuses_a_bad_value_at_its_start(self) -> None:
        from copack_agents.fc_coordinator import FCCoordinator
        # The check comes before any folder or cgroup is made.
        with self.assertRaises(ValueError) as cm:
            FCCoordinator(CoordinatorConfig(merge_gate_budget_ms=-1), mock_runtime=True)
        self.assertIn("merge_gate_budget_ms", str(cm.exception))

    def test_the_overlay_of_a_run_sets_it(self) -> None:
        from benchmarks import fc_sandbox_runtime as rt
        kw = dict(mock=True, cgroup_name="t_budget", sandbox_ram_mb=1024, work_dir=Path("/nonexistent-e3"),
                  io_gate_path="", high_wm_frac=0.65, admit_cap_frac=0.82)
        self.assertEqual(rt.build_fc_config(overlay={}, **kw).merge_gate_budget_ms, 0)
        self.assertEqual(rt.build_fc_config(overlay={"merge_gate_budget_ms": 250}, **kw).merge_gate_budget_ms, 250)
        for bad in (2.5, "250", True):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                rt.build_fc_config(overlay={"merge_gate_budget_ms": bad}, **kw)

    def test_the_helper_refuses_a_bad_value_before_any_work(self) -> None:
        require_binaries("merge_diff")
        with SCRATCH.case("budget_cli") as d:
            for bad in ("0", "-1", "2.5", "abc", "", "250ms", "2147483648"):
                with self.subTest(value=bad):
                    rc, info, err = run_merge(["--gate-budget-ms", bad, "--diff", str(d / "none.diff"),
                                               "--target", str(d / "none.target")])
                    self.assertEqual((rc, info), (2, {}))
                    self.assertIn("--gate-budget-ms needs a whole number", err)
            self.assertEqual(list(d.iterdir()), [], "nothing was made")

    def test_the_report_line_is_as_before_with_the_budget_off(self) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")
        for budget, extra in ((0, []), (250, ["gate_budget_ms", "gate_budget_spent"])):
            with self.subTest(budget=budget), SCRATCH.case(f"budget_line_{budget}") as d:
                coord, rec, golden, vm0 = new_snapshot(d, 64)
                coord.cfg.merge_gate_budget_ms = budget
                lay_out_fork(coord, rec, vm0, golden)
                info = freeze(coord, rec, d, 64, 2, [5, 6])
                self.assertEqual(list(info), REPORT_KEYS + extra)
                if budget:
                    self.assertEqual((info["gate_budget_ms"], info["gate_budget_spent"]), (250, False))


if __name__ == "__main__":
    unittest.main()
