"""A small fleet against a stub LLM endpoint: the mock runtime against the process runtime.

Two harnesses run here. The real-agent harness (run_step_n) passes
sandbox_runtime itself. The fleet harness (run_messy_batch) does not pass the
keyword at df43d56, so the test gives it a coordinator class that forces the
runtime. Its loop and its calls on the coordinator are the fleet harness's own.
"""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmarks.messy_real_world_stress as messy
import benchmarks.real_agent_stress as ras

from test_harness_fc_support import (
    DF43D56_METRIC_COLUMNS,
    TMP_BASE_MAX_LEN,
    CallLog,
    StubLLM,
    env,
    fake_host_env,
    fake_pytest,
    make_repos,
    patched,
    process_cgroup_root,
    recording_coordinator,
    recording_rpc,
    short_tmpdir,
)


SMALL_CAP_MB = 384  # room for two sandboxes of 140 MiB below the admission cap


def run_real_agent(td: Path, runtime: str, n: int, turns: int, mode: str = "coloc_v24"):
    """One step of the real-agent harness. Returns (row, call log, LLM requests)."""
    run = td / runtime
    repos = make_repos(run / "repos")
    log = CallLog()
    with StubLLM() as llm, env(**fake_host_env()), process_cgroup_root(run / "cg"), patched(
        ras,
        CoLocatedSandboxCoordinator=recording_coordinator(log),
        unix_json_rpc=recording_rpc(log),
    ):
        row = ras.run_step_n(
            n_agents=n,
            turns_per_agent=turns,
            mode=mode,
            base_url=llm.base_url,
            model="stub-model",
            sandbox_ram_mb=SMALL_CAP_MB,
            repos=repos,
            work_dir=run / "work",
            phase_map_path=str(run / "phases.json"),
            phase_shm_path=str(run / "phases.shm"),
            io_gate_path=str(run / "gate.shm"),
            nvme_mount=str(run),
            use_priority=True,
            salt_scope="agent",
            target_rss_mb=140.0,
            idle_between_turns_s=0.4,
            sandbox_runtime=runtime,
            pytest_bin=fake_pytest(run),
        )
        return row, log, list(llm.requests)


def run_messy(td: Path, runtime: str, n: int, seed: int, mode: str = "coloc_v24"):
    """One batch of the fleet harness with short pauses. Returns (row, call log, profiles)."""
    run = td / f"messy_{runtime}_{seed}"
    repos = make_repos(run / "repos")
    log = CallLog()
    sample = messy.sample_messy_fleet

    def quick_fleet(*args, **kwargs):
        # The fleet of the seed, with its pauses cut so the test takes seconds.
        return [
            dataclasses.replace(p, idle_pause_s=0.02, arrival_delay_s=0.03 * i)
            for i, p in enumerate(sample(*args, **kwargs))
        ]

    forced = None if runtime == "process" else runtime
    with StubLLM() as llm, env(**fake_host_env()), process_cgroup_root(run / "cg"), patched(
        messy,
        CoLocatedSandboxCoordinator=recording_coordinator(log, forced, fake_pytest(run)),
        unix_json_rpc=recording_rpc(log),
        sample_messy_fleet=quick_fleet,
    ):
        row = messy.run_messy_batch(
            total_n=n,
            mode=mode,
            base_url=llm.base_url,
            model="stub-model",
            # Room for two sandboxes: with six agents the runtime must freeze and wake.
            sandbox_ram_mb=SMALL_CAP_MB,
            repos=repos,
            work_dir=run / "work",
            phase_map_path=str(run / "phases.json"),
            phase_shm_path=str(run / "phases.shm"),
            io_gate_path=str(run / "gate.shm"),
            nvme_mount=str(run),
            use_priority=True,
            seed=seed,
        )
    return row, log, quick_fleet(total_n=n, num_repos=len(repos), seed=seed)


class TestRealAgentHarness(unittest.TestCase):
    def test_mock_fleet_finishes_and_matches_the_process_runtime(self) -> None:
        n, turns = 5, 3
        with short_tmpdir() as td:
            row_m, log_m, llm_m = run_real_agent(td, "mock", n, turns)
            row_p, log_p, llm_p = run_real_agent(td, "process", n, turns)

        for row in (row_m, row_p):
            self.assertEqual(row["errors"], 0, row["first_error"])
            self.assertEqual(row["completed_turns"], n * turns)
            self.assertEqual(row["verified_agents"], n)
            self.assertEqual(row["oom_kills"], 0)
            # The metric columns are those of df43d56, with the same names and order.
            # The parent cgroup and runtime columns follow, with the same names in every run.
            self.assertEqual(tuple(row)[: len(DF43D56_METRIC_COLUMNS)], DF43D56_METRIC_COLUMNS)
            self.assertEqual(
                tuple(row)[len(DF43D56_METRIC_COLUMNS):],
                (*ras.PARENT_CGROUP_COLUMNS, *ras.RUNTIME_COLUMNS),
            )
        self.assertEqual(len(llm_m), n * turns)
        self.assertEqual(len(llm_p), n * turns)

        # The coordinator sees the same calls, per agent and in the same order.
        self.assertEqual(sorted(log_m.calls), [f"dev_{i:03d}" for i in range(n)])
        self.assertEqual(log_m.calls, log_p.calls)
        one = log_m.calls["dev_000"]
        self.assertEqual(one[0][0], "register")
        self.assertEqual(one[1], ("acquire_hot", ras.WAKE_LIMIT_S))
        self.assertEqual(one[2][:3], ("rpc", "ANALYZE", ""))
        self.assertEqual(one[-1], ("destroy_agent",))
        self.assertEqual(sum(1 for c in one if c[0] == "lease+"), turns - 1)
        self.assertTrue(all(c[-1] for c in one if c[0] == "rpc"))

        # The cap has no room for the whole fleet, so the mock runtime had to
        # freeze and wake sandboxes, and every agent still verified its state.
        self.assertGreater(row_m["freezes"], 0)
        self.assertGreater(row_m["restores"], 0)
        self.assertLess(row_m["peak_live_sandboxes"], n)

    def test_unscheduled_mode_with_mock(self) -> None:
        with short_tmpdir() as td:
            row, log, _ = run_real_agent(td, "mock", 2, 2, mode="unscheduled")
        self.assertEqual(row["errors"], 0, row["first_error"])
        self.assertEqual(row["freezes"], 0)
        # Outside the delta modes the harness keeps the sandboxes: no destroy.
        self.assertFalse(any(c[0] == "destroy_agent" for c in log.calls["dev_000"]))


class TestFleetHarness(unittest.TestCase):
    def test_messy_fleet_mock_matches_process_for_the_same_seed(self) -> None:
        n, seed = 6, 42
        with short_tmpdir() as td:
            row_m, log_m, profiles = run_messy(td, "mock", n, seed)
            row_p, log_p, _ = run_messy(td, "process", n, seed)
            row_m2, log_m2, _ = run_messy(td, "mock", n, seed + 1)

        planned = sum(p.turns for p in profiles)
        for row in (row_m, row_p):
            self.assertEqual(row["errors"], 0, row["first_error"])
            self.assertEqual(row["completed_turns"], planned)
            self.assertEqual(row["verified_agents"], n)
        self.assertEqual(sorted(log_m.calls), sorted(p.agent_id for p in profiles))
        self.assertEqual(log_m.calls, log_p.calls)
        # Another seed gives another fleet, so the comparison above is not empty.
        self.assertNotEqual(log_m.calls, log_m2.calls)
        self.assertEqual(row_m2["errors"], 0, row_m2["first_error"])
        self.assertGreater(row_m["freezes"], 0)
        self.assertGreater(row_m["restores"], 0)


class TestShortTmpdir(unittest.TestCase):
    def test_a_long_tmpdir_does_not_reach_the_socket_paths(self) -> None:
        # The fleet tests bind sockets about 75 bytes below this directory.
        with short_tmpdir() as outer:
            long_base = outer / ("d" * 60)
            long_base.mkdir()
            with mock.patch.object(tempfile, "tempdir", str(long_base)):
                with short_tmpdir() as td:
                    self.assertLessEqual(len(str(td)), TMP_BASE_MAX_LEN + 12)
                    self.assertNotIn(str(long_base), str(td))


if __name__ == "__main__":
    unittest.main()
