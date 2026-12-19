"""How a density run ends and what its row says: the stall rule, the density,
the re-wake columns, and swap_full with every OOM kill."""

from __future__ import annotations

import signal
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from benchmarks import density_stress
from benchmarks import mem_harness as mh
from benchmarks import mem_modes
from copack_agents.cgroup import CgroupSnapshot
from tests.test_mem_harness_common import MockRun
from tests.test_mem_harness_review import run_with_launch

MIB = 1024 * 1024
NEW_COLUMNS = ["density", "stall_s", "stall_limit", "rewake_n", "rewake_win_n",
               "rewake_win_p50_ms", "rewake_win_p95_ms", "rewake_win_max_ms"]


def stuck_from(first: int, usage_mb: float, hold_s: float = 1.5):  # type: ignore[no-untyped-def]
    """A launch hook: from VM `first` on, the stand-in cgroup sits at `usage_mb`
    and the launch gets no answer for `hold_s`, then gives up."""
    def hook(self: mem_modes.MockBaselineRunner, idx: int) -> None:
        if idx >= first:
            self.cgroup.set_mock_usage(int(usage_mb * MIB))
            self.cgroup.set_mock_usage = lambda *_a, **_k: None  # type: ignore[method-assign]
            time.sleep(hold_s)
            raise TimeoutError("the launch got no answer")
    return hook


class StallTest(unittest.TestCase):
    def test_a_ramp_that_stalls_at_memory_max_says_so(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 512 MiB cap. The stand-in cgroup sits at 510 MiB (99.6%) from VM 16 on.
            run = run_with_launch(td, stuck_from(16, 510.0), "--stall-s", "0.4", max_vms=64)
            last = run.csv_rows()[-1]
            self.assertEqual((last["end_cause"], last["stall_limit"]), ("step_timeout", "memory.max"))
            self.assertEqual(last["status"], "DONE:stall: no new VM for 0.4 s at memory.max")
            self.assertEqual((last["n_ok"], last["density"], last["stall_s"]), ("16", "16", "0.4"))
            self.assertEqual({r["stall_limit"] for r in run.csv_rows()[:-1]}, {""})
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["end_cause"], row["stall_limit"], row["stall_s"], row["density"]),
                             ("step_timeout", "memory.max", 0.4, 16))
            self.assertEqual(run.rc, 0)  # a stall is a valid end of a density run

    def test_a_stall_at_memory_high_names_that_limit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # memory.high is 50% of 512 MiB = 256 MiB; the cgroup sits at 300 MiB (58.6%).
            run = run_with_launch(td, stuck_from(0, 300.0), "--stall-s", "0.4",
                                  "--memory-high-pct", "50", max_vms=16)
            last = run.csv_rows()[-1]
            self.assertEqual((last["end_cause"], last["stall_limit"], last["density"]),
                             ("step_timeout", "memory.high", "0"))
            self.assertEqual(last["status"], "DONE:stall: no new VM for 0.4 s at memory.high")

    def test_a_slow_launch_below_the_limits_is_no_stall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 300 MiB of 512 MiB (58.6%) and no memory.high: the launches hang, at no limit.
            run = run_with_launch(td, stuck_from(16, 300.0, hold_s=1.0), "--stall-s", "0.4", max_vms=64)
            last = run.csv_rows()[-1]
            # The launch's own timeout ends the run. It is a step_timeout with no limit named.
            self.assertEqual((last["end_cause"], last["stall_limit"]), ("step_timeout", ""))
            self.assertTrue(last["status"].startswith("DONE:N="), last["status"])

    def test_a_ramp_at_its_limit_that_still_grows_is_no_stall(self) -> None:
        def slow(self: mem_modes.MockBaselineRunner, idx: int) -> None:
            self.cgroup.set_mock_usage(int(511 * MIB))  # at the limit all the time
            time.sleep(0.15)                            # each wave takes less than the window

        with tempfile.TemporaryDirectory() as td:
            run = run_with_launch(td, slow, "--stall-s", "0.4", max_vms=32)
            last = run.csv_rows()[-1]
            self.assertEqual((last["end_cause"], last["stall_limit"], last["density"]),
                             ("target_reached", "", "32"))

    def test_the_limit_rule(self) -> None:
        self.assertEqual(mh.memory_limit_hit(5069.0, 5120, 0), "memory.max")   # 99% is 5,068.8
        self.assertEqual(mh.memory_limit_hit(5068.0, 5120, 0), "")
        self.assertEqual(mh.memory_limit_hit(4864.0, 5120, 4864), "memory.high")
        self.assertEqual(mh.memory_limit_hit(4863.9, 5120, 4864), "")
        self.assertEqual(mh.memory_limit_hit(5120.0, 5120, 4864), "memory.max")  # both: the hard one
        self.assertEqual(mh.memory_limit_hit(0.0, 0, 0), "")

    def test_the_window_starts_again_when_memory_leaves_the_limit(self) -> None:
        usage = [(511.0, 512.0, 0.0)]
        stalled = threading.Event()
        watch = mh.StallWatch(0.3, lambda: 5, lambda: usage[0], stalled.set, interval_s=0.02)
        watch.start()
        try:
            time.sleep(0.2)
            usage[0] = (100.0, 512.0, 0.0)   # below the limit: the window starts again
            time.sleep(0.1)
            usage[0] = (511.0, 512.0, 0.0)
            self.assertFalse(stalled.wait(0.2))  # 0.5 s after the start, and no stall yet
            self.assertTrue(stalled.wait(2.0))
            self.assertEqual(watch.limit, "memory.max")
        finally:
            watch.stop()

    def test_a_sample_that_cannot_be_read_is_no_stall(self) -> None:
        def broken() -> tuple[float, float, float]:
            raise OSError("no such cgroup")

        stalled = threading.Event()
        watch = mh.StallWatch(0.1, lambda: 5, broken, stalled.set, interval_s=0.02)
        watch.start()
        try:
            self.assertFalse(stalled.wait(0.4))
        finally:
            watch.stop()

    def test_stall_s_has_a_range(self) -> None:
        for value in ("0", "-1", "nan", "inf", "3601"):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError) as caught:
                    MockRun(td, f"--stall-s={value}").run()
                self.assertIn("--stall-s must be above 0", str(caught.exception))
                self.assertEqual(list(Path(td).iterdir()), [])
        self.assertEqual(density_stress.build_arg_parser().get_default("stall_s"), 120.0)


class OomKillTest(unittest.TestCase):
    """Every row that ends on an OOM kill says whether swap was full."""

    def kill_at_19(self, swap_peak_mb: float):  # type: ignore[no-untyped-def]
        def hook(self: mem_modes.MockBaselineRunner, idx: int) -> None:
            if idx == 19:
                self.cgroup.snapshot = lambda: CgroupSnapshot(  # type: ignore[method-assign]
                    oom_kill_events=2, swap_peak_bytes=int(swap_peak_mb * MIB))
                raise RuntimeError("Connection refused")
        return hook

    def test_every_oom_kill_carries_swap_full(self) -> None:
        cases = (("S0_noswap_golden", 0.0, 0), ("S1_swap_8g_golden", 8192.0, 1),
                 ("S1_swap_8g_golden", 8160.0, 1), ("S1_swap_8g_golden", 100.0, 0))
        for mode, peak_mb, full in cases:
            with self.subTest(mode=mode, peak_mb=peak_mb), tempfile.TemporaryDirectory() as td:
                run = run_with_launch(td, self.kill_at_19(peak_mb), modes=(mode,))
                last = run.csv_rows()[-1]
                self.assertEqual((last["end_cause"], last["swap_full"]), ("oom_kill", str(full)))
                row = run.jsonl("density.jsonl")[0]
                self.assertEqual((row["end_cause"], row["swap_full"]), ("oom_kill", full))

    def test_a_kill_does_not_count_its_wave_in_the_density(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = run_with_launch(td, self.kill_at_19(0.0))
            last = run.csv_rows()[-1]
            # VM 19 is in the wave of VMs 16 to 23. Some of them answered, and a kill was
            # found: n_ok counts them, the density does not.
            self.assertEqual((last["end_cause"], last["density"]), ("oom_kill", "16"))
            self.assertTrue(16 <= int(last["n_ok"]) <= 23, last["n_ok"])


class LateKillTest(unittest.TestCase):
    """A kill that the cgroup counts after a wave's own check."""

    def test_a_kill_during_a_waves_re_wake_does_not_count_that_wave(self) -> None:
        real = mem_modes.MockBaselineRunner.rewake_and_verify

        def rewake(self: mem_modes.MockBaselineRunner, idx: int, mutate: bool = True) -> float:
            # The first re-wake of the ramp, at 16 VMs, after that wave's check for a kill.
            # The woken VM answers; the kill took another process of the cgroup.
            self.cgroup.snapshot = lambda: CgroupSnapshot(oom_kill_events=1)  # type: ignore[method-assign]
            return real(self, idx, mutate)

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mem_modes.MockBaselineRunner, "rewake_and_verify", rewake):
            run = MockRun(td, modes=("S0_noswap_golden",), max_vms=64).run()
            rows = run.csv_rows()
            last = rows[-1]
            # The kill came while the fleet was 16, so 8 is the count that held. The ramp
            # stops there: no wave is launched on top of a kill.
            self.assertEqual((last["end_cause"], last["n_ok"], last["density"]), ("oom_kill", "16", "8"))
            self.assertEqual(last["status"], "DONE:OOM (1 kills) at N=16")
            self.assertEqual([r["n_ok"] for r in rows], ["8", "16"])  # no "ok" row at 16
            self.assertEqual(run.jsonl("density.jsonl")[0]["density"], 8)

    def test_a_kill_at_the_target_that_no_wave_saw_gives_the_wave_before(self) -> None:
        def kill(_coord: object, base: mem_modes.MockBaselineRunner) -> None:
            base.cgroup.snapshot = lambda: CgroupSnapshot(oom_kill_events=1)  # type: ignore[method-assign]

        for extra in ((), ("--verify-sweep", "full")):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as td, \
                    mock.patch.object(density_stress, "_SWEEP_HOOK", kill):
                last = MockRun(td, *extra, modes=("S0_noswap_golden",), max_vms=32).run().csv_rows()[-1]
                # Every checked VM answers, but a kill came while the fleet was 32.
                self.assertEqual((last["end_cause"], last["n_ok"], last["density"]), ("oom_kill", "32", "24"))

    def test_a_late_kill_after_a_wave_that_was_not_counted_is_not_taken_off_twice(self) -> None:
        def hook(self: mem_modes.MockBaselineRunner, idx: int) -> None:
            if idx == 19:
                calls = [0]

                def snapshot() -> CgroupSnapshot:
                    calls[0] += 1  # the wave's own check sees no kill; the end of the cell does
                    return CgroupSnapshot(oom_kill_events=0 if calls[0] == 1 else 1)

                self.cgroup.snapshot = snapshot  # type: ignore[method-assign]
                raise RuntimeError("Connection refused")

        with tempfile.TemporaryDirectory() as td:
            last = run_with_launch(td, hook).csv_rows()[-1]
            # The wave of VMs 16 to 23 failed and was never counted, so 16 stands.
            self.assertEqual((last["end_cause"], last["density"]), ("oom_kill", "16"))

    def test_a_kill_at_the_target_and_then_a_stop_signal_gives_the_wave_before(self) -> None:
        def kill_then_stop(_coord: object, base: mem_modes.MockBaselineRunner) -> None:
            base.cgroup.snapshot = lambda: CgroupSnapshot(oom_kill_events=1)  # type: ignore[method-assign]
            density_stress._on_stop_signal(signal.SIGTERM, None)

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(density_stress, "_SWEEP_HOOK", kill_then_stop):
            run = MockRun(td, modes=("S0_noswap_golden",), max_vms=32).run()
            last = run.csv_rows()[-1]
            # The stop names the end. The kill came while the fleet was 32, so 24 held.
            self.assertEqual(run.rc, 128 + signal.SIGTERM)
            self.assertEqual((last["end_cause"], last["status"]), ("harness_error", "DONE:stopped by SIGTERM"))
            self.assertEqual((last["n_ok"], last["oom_kills"], last["density"]), ("32", "1", "24"))
            self.assertEqual(run.jsonl("density.jsonl")[0]["density"], 24)

    def test_the_end_is_named_and_the_last_row_is_written_from_one_read(self) -> None:
        reads = [0]

        def kill_after_one_read(_coord: object, base: mem_modes.MockBaselineRunner) -> None:
            def snapshot() -> CgroupSnapshot:
                reads[0] += 1  # the read that names the end sees no kill; any later one would
                return CgroupSnapshot(oom_kill_events=0 if reads[0] == 1 else 1)

            base.cgroup.snapshot = snapshot  # type: ignore[method-assign]

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(density_stress, "_SWEEP_HOOK", kill_after_one_read):
            run = MockRun(td, modes=("S0_noswap_golden",), max_vms=32).run()
            last = run.csv_rows()[-1]
            # The row agrees with itself: the end it names and the kills it counts are
            # from one read of the cgroup, so no row says target_reached with a kill.
            self.assertEqual((last["end_cause"], last["oom_kills"], last["density"]), ("target_reached", "0", "32"))
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["end_cause"], row["oom_kills"], row["density"]), ("target_reached", 0, 32))
            self.assertEqual(run.rc, 0)


class DensityTest(unittest.TestCase):
    def test_a_run_that_reaches_its_target_holds_it(self) -> None:
        for mode in ("S0_noswap_golden", "V2_uffd_noswap"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as td:
                run = MockRun(td, "--verify-sweep", "full", modes=(mode,), max_vms=32).run()
                rows = run.csv_rows()
                self.assertEqual([(r["n_ok"], r["density"]) for r in rows],
                                 [("8", "8"), ("16", "16"), ("24", "24"), ("32", "32"), ("32", "32")])
                self.assertEqual(rows[-1]["end_cause"], "target_reached")
                self.assertEqual(run.jsonl("density.jsonl")[0]["density"], 32)

    def test_a_failed_launch_keeps_the_count_of_the_wave_before(self) -> None:
        def hook(self: mem_modes.MockBaselineRunner, idx: int) -> None:
            if idx == 19:
                raise RuntimeError("boom")

        with tempfile.TemporaryDirectory() as td:
            last = run_with_launch(td, hook).csv_rows()[-1]
            # n_ok also counts the VMs of the failed wave that answered (up to 7 of 8).
            self.assertEqual((last["end_cause"], last["density"]), ("harness_error", "16"))
            self.assertTrue(16 <= int(last["n_ok"]) <= 23, last["n_ok"])

    def test_a_failed_re_wake_does_not_hold_its_count(self) -> None:
        def no_answer(self: mem_modes.MockBaselineRunner, idx: int, mutate: bool = True) -> float:
            raise RuntimeError(f"VERIFY failed for a{idx:04d}: ERR")

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mem_modes.MockBaselineRunner, "rewake_and_verify", no_answer):
            last = MockRun(td, modes=("S0_noswap_golden",), max_vms=32).run().csv_rows()[-1]
            # 16 VMs answered at their launch, and the re-wake at 16 failed: 8 is the count that held.
            self.assertEqual((last["end_cause"], last["n_ok"], last["density"]), ("sweep_failed", "16", "8"))

    def test_a_failed_check_at_the_target_gives_the_wave_before_it(self) -> None:
        def kill_one(_coord: object, base: mem_modes.MockBaselineRunner) -> None:
            base.kill(3)

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(density_stress, "_SWEEP_HOOK", kill_one):
            for extra in (("--verify-sweep", "full"), ()):
                with self.subTest(extra=extra):
                    last = MockRun(td, *extra, modes=("S0_noswap_golden",), max_vms=24).run().csv_rows()[-1]
                    self.assertNotEqual(last["end_cause"], "target_reached")
                    self.assertEqual((last["n_ok"], last["density"]), ("24", "16"))

    def test_the_new_columns_are_the_last_ones(self) -> None:
        # They follow the two counters of the admission reserve, which follow
        # cache_drop_failures. Later columns come after them.
        at = mh.DENSITY_NEW_COLUMNS.index("margin_overruns") + 1
        self.assertEqual(mh.DENSITY_NEW_COLUMNS[at:at + len(NEW_COLUMNS)], NEW_COLUMNS)
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td).run()
            self.assertEqual(run.csv_header()[:23], density_stress.FIELDNAMES)
            self.assertEqual(run.csv_header()[23 + at:23 + at + len(NEW_COLUMNS)], NEW_COLUMNS)


class RewakeColumnsTest(unittest.TestCase):
    """The re-wake columns hold re-wake times only."""

    SLOW_MS = 60.0

    def check_rows(self, run: MockRun, rewakes: int) -> None:
        rows = run.csv_rows()
        self.assertEqual(run.rc, 0, run.stdout[-1500:])
        # The old mixed columns show the slow launches.
        self.assertGreaterEqual(float(rows[-1]["wake_max_ms"]), self.SLOW_MS)
        self.assertGreaterEqual(float(rows[0]["wake_p50_ms"]), self.SLOW_MS)  # 8 launches, no re-wake yet
        for r in rows:
            if r["rewake_win_n"] == "0":
                # No re-wake in this window: the cells are empty, and never a 0 that
                # would read as a fast re-wake.
                self.assertEqual((r["rewake_win_p50_ms"], r["rewake_win_p95_ms"], r["rewake_win_max_ms"]),
                                 ("", "", ""))
            else:
                self.assertLess(float(r["rewake_win_max_ms"]), self.SLOW_MS, r["n_ok"])
                self.assertLessEqual(float(r["rewake_win_p50_ms"]), float(r["rewake_win_p95_ms"]))
                self.assertLessEqual(float(r["rewake_win_p95_ms"]), float(r["rewake_win_max_ms"]))
            self.assertLess(float(r["rewake_verify_p95_ms"]), self.SLOW_MS)
        self.assertEqual([r["rewake_win_n"] for r in rows], ["0", "1", "0", "1", "32"])
        self.assertEqual([r["rewake_n"] for r in rows], ["0", "1", "1", "2", str(rewakes)])
        self.assertEqual(sum(int(r["rewake_win_n"]) for r in rows), rewakes)

    def test_a_slow_launch_of_a_live_baseline_cannot_enter_them(self) -> None:
        real = mem_modes.MockBaselineRunner.launch_and_init
        slow_ms = self.SLOW_MS

        def launch(self: mem_modes.MockBaselineRunner, idx: int) -> float:
            t0 = time.monotonic()
            time.sleep(slow_ms / 1000.0)  # the launch takes 60 ms; a re-wake of the mock takes far less
            real(self, idx)
            return (time.monotonic() - t0) * 1000.0

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mem_modes.MockBaselineRunner, "launch_and_init", launch):
            run = MockRun(td, "--verify-sweep", "full", modes=("S0_noswap_golden",), max_vms=32).run()
            self.check_rows(run, 34)

    def test_a_slow_launch_of_a_scheduled_mode_cannot_enter_them(self) -> None:
        real = mem_modes.HarnessCoordinator._fork_from_golden
        slow_s = self.SLOW_MS / 1000.0

        def fork(self: mem_modes.HarnessCoordinator, rec: object) -> None:
            time.sleep(slow_s)
            real(self, rec)

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mem_modes.HarnessCoordinator, "_fork_from_golden", fork):
            # 5,120 MiB hold 32 mock VMs, so no VM is parked and a re-wake is no fork.
            run = MockRun(td, "--verify-sweep", "full", max_vms=32, memory_max_mb=5120).run()
            self.check_rows(run, 34)

    def test_only_a_re_wake_adds_to_the_window(self) -> None:
        times = mh.StepTimes()
        for name in ("fork", "thaw", "admit_wait"):
            times.add(name, 9_000_000.0)
        times.add_freeze(9_000_000.0, 4096)
        self.assertEqual(times.rewake_window_columns(),
                         {"rewake_n": 0, "rewake_win_n": 0, "rewake_win_p50_ms": "",
                          "rewake_win_p95_ms": "", "rewake_win_max_ms": ""})
        for ms in (5.0, 7.0, 30.0):
            times.add("rewake_verify", ms)
        self.assertEqual(times.rewake_window_columns(),
                         {"rewake_n": 3, "rewake_win_n": 3, "rewake_win_p50_ms": 7.0,
                          "rewake_win_p95_ms": round(mh.percentile([5.0, 7.0, 30.0], 95), 1),
                          "rewake_win_max_ms": 30.0})
        times.add("fork", 9_000_000.0)
        times.add("rewake_verify", 11.0)
        cols = times.rewake_window_columns()  # a new window: only the re-wake since the last call
        self.assertEqual((cols["rewake_n"], cols["rewake_win_n"], cols["rewake_win_max_ms"]), (4, 1, 11.0))
        self.assertEqual(times.rewake_window_columns()["rewake_win_n"], 0)
        self.assertEqual(times.columns()["rewake_verify_p95_ms"], round(mh.percentile([5.0, 7.0, 30.0, 11.0], 95), 1))


if __name__ == "__main__":
    unittest.main()
