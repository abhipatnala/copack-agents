"""The seams between the real-agent harness and the coordinator's admission reserve.

All in mock: no microVM, no LLM server, no cgroup file.
"""

from __future__ import annotations

import re
import unittest

import benchmarks.real_agent_stress as ras

from test_harness_fc_fleet import run_real_agent
from test_harness_fc_last import block, run_bash, script_code, script_text
from test_harness_fc_runtime import make_coord
from test_harness_fc_support import env, fake_host_env, make_repos, short_tmpdir

MIB = 1024 * 1024
V24 = "scripts/run_v24_true_concurrent_gpu.sh"
PATHFINDER = "scripts/run_fc_colo_pathfinder.sh"
MODES = ("unscheduled", "coloc_v22", "coloc_v23", "coloc_v24")


class TestFreshVmSize(unittest.TestCase):
    def test_the_declared_size_of_a_sandbox_is_the_size_of_a_fresh_vm(self) -> None:
        with short_tmpdir() as td, env(**fake_host_env()):
            repo = make_repos(td / "repos")[0]
            coord = make_coord(td)
            try:
                slot = coord.register("a00", repo, 140.0)
                self.assertEqual(slot.fc_rec.fresh_bytes, 140 * MIB)
                # A larger size on the coordinator (the config overlay can set it) stays.
                coord._fc.fc.fresh_vm_mb = 200.0
                slot = coord.register("a01", repo, 140.0)
                self.assertEqual(slot.fc_rec.fresh_bytes, 200 * MIB)
            finally:
                coord.stop()


class TestReserveCounters(unittest.TestCase):
    def test_a_row_copies_the_two_counters_next_to_the_peak_and_the_oom_kills(self) -> None:
        with short_tmpdir() as td:
            row_m, _, _ = run_real_agent(td, "mock", 2, 1)
            row_p, _, _ = run_real_agent(td, "process", 2, 1)
        for name in ("admission_escapes", "margin_overruns"):
            self.assertIn(name, ras.row_columns())
            self.assertIsInstance(row_m[name], int)
            self.assertGreaterEqual(row_m[name], 0)
            self.assertEqual(row_p[name], "")  # the process runtime has no such counter
        for row in (row_m, row_p):
            self.assertIsInstance(row["sb_ram_peak_mb"], float)
            self.assertEqual(row["oom_kills"], 0)

    def test_the_counters_are_the_coordinator_s_own(self) -> None:
        with short_tmpdir() as td, env(**fake_host_env()):
            coord = make_coord(td)
            try:
                coord._fc.fc.stats.admission_escapes = 3
                coord._fc.fc.stats.margin_overruns = 5
                cols = coord.runtime_columns()
                self.assertEqual((cols["admission_escapes"], cols["margin_overruns"]), (3, 5))
            finally:
                coord.stop()


class TestWakeLimit(unittest.TestCase):
    def test_every_mode_gives_the_wake_limit(self) -> None:
        self.assertEqual(ras.WAKE_LIMIT_S, 240.0)
        for mode in MODES:
            with self.subTest(mode=mode), short_tmpdir() as td:
                row, log, _ = run_real_agent(td, "mock", 2, 1, mode)
                self.assertEqual(row["errors"], 0, row["first_error"])
                wakes = [call for calls in log.calls.values() for call in calls if call[0] == "acquire_hot"]
                self.assertEqual(wakes, [("acquire_hot", ras.WAKE_LIMIT_S)] * 2)


# What a run script has set when it reaches its dry-run part. Made-up values, relative names.
DRY_HEAD = """
RUNTIME=mock; N_LIST=8,32; MODEL=Org/Model; SEED=42; EAGER_FLAG=--enforce-eager; STAMP=S
KV_DIR=kv; OUT_DIR=results/runs/DRY; RAW_DIR=raw/runs/DRY; WORK_DIR=work
PHASE_MAP=shm/phases.json; PHASE_SHM=shm/phases.shm; IO_GATE=shm/gate.shm
OUT_CSV=$OUT_DIR/rows.csv; STATS_OUT=$RAW_DIR/stats.json; SERVER_LOG=$RAW_DIR/server.log
VM_PROCS=$RAW_DIR/procs.txt; RUN_RECORD=$RAW_DIR/record.txt
COPACK_PARENT_CGROUP=copack_colo; CG=cg/copack_colo
GUARD=(sudo python3 -m benchmarks.fc_host_guard)
HARNESS=(sudo python3 -u -m benchmarks.real_agent_stress --mode coloc_v24)
"""
REAL_RUN = "the real run starts here"
# The commands that each script makes after its checks, as the dry run prints their start.
DRY_COMMANDS = {
    V24: [
        "DRY: mkdir -p kv results/runs/DRY raw/runs/DRY", "DRY: pkill -9 -f vllm\\ serve",
        "DRY: pkill -9 -f VLLM::EngineCore", "DRY: sudo rm -f ", "DRY: rm -rf kv/",
        "DRY: sudo rm -f shm/phases.json shm/phases.shm shm/gate.shm raw/runs/DRY/stats.json",
        "DRY: env COLOC_PHASE_MAP_PATH=shm/phases.json", "DRY: curl -sf ",
        "DRY: sudo python3 -u -m benchmarks.real_agent_stress --mode coloc_v24\n",
        "DRY: cat raw/runs/DRY/stats.json",
    ],
    PATHFINDER: [
        "DRY: mkdir -p kv results/runs/DRY raw/runs/DRY",
        "DRY: sudo rm -f shm/phases.json shm/phases.shm shm/gate.shm\n", "DRY: rm -rf kv/",
        "DRY: sudo mkdir cg/copack_colo\n", "DRY: sudo mkdir cg/copack_colo/llm\n",
        "DRY: env COLOC_PHASE_MAP_PATH=shm/phases.json", "DRY: curl -sf ",
        "DRY: sudo python3 -m benchmarks.fc_host_guard server-check --pid ",
        "DRY: sudo python3 -u -m benchmarks.real_agent_stress --mode coloc_v24 --n-list 8\n",
        "DRY: sudo python3 -u -m benchmarks.real_agent_stress --mode coloc_v24 --n-list 32\n",
        "DRY: sudo python3 -m benchmarks.fc_host_guard cleanup --record raw/runs/DRY/record.txt "
        "--parent copack_colo --work-root work\n",
        "DRY: python3 -m benchmarks.fc_pathfinder_check results/runs/DRY/rows.csv --runtime mock\n",
    ],
}


class TestScriptDryRun(unittest.TestCase):
    """COPACK_DRY_RUN=1: a run script makes its checks, prints every command after them and makes none."""

    def dry_part(self, rel: str, value: str):
        part = block(script_text(rel), "CPU_KV_BYTES=", "# --- end of the dry run ---")
        return run_bash(DRY_HEAD + part + f"echo '{REAL_RUN}'\n", COPACK_DRY_RUN=value)

    def test_the_dry_part_stands_between_the_last_check_and_the_first_command_that_makes_something(self) -> None:
        for rel in DRY_COMMANDS:
            text = script_text(rel)
            start = text.index("# --- dry run ---")
            self.assertLess(text.rindex("--preflight"), start, rel)
            self.assertLess(text.index("# --- end of the dry run ---"),
                            text.index('\nmkdir -p "$KV_DIR" "$OUT_DIR" "$RAW_DIR"'), rel)

    def test_a_dry_run_prints_every_command_and_ends_before_the_first_one(self) -> None:
        for rel, commands in DRY_COMMANDS.items():
            with self.subTest(script=rel):
                res = self.dry_part(rel, "1")
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertNotIn(REAL_RUN, res.stdout)
                self.assertTrue(res.stdout.rstrip().endswith(
                    "=== DRY RUN COMPLETE: every check passed; nothing was started, stopped, made or deleted ==="))
                at = 0
                for command in commands:  # each command, in the order of the run
                    found = res.stdout.find(command, at)
                    self.assertGreaterEqual(found, 0, f"{command!r} is not printed after position {at}")
                    at = found
                # The printed server command holds every option of the server command of the real run.
                code = script_code(rel)
                real = code[code.rindex('vllm serve "$MODEL" \\\n'):].split(">", 1)[0]
                printed = next(line for line in res.stdout.splitlines() if " vllm serve Org/Model " in line)
                options = re.findall(r"--[a-z-]+", real)
                self.assertGreaterEqual(len(options), 7, real)
                for option in options:
                    self.assertIn(f" {option} ", printed + " ")
                self.assertTrue(printed.endswith(" --enforce-eager"), printed)

    def test_without_the_switch_the_run_goes_on_and_another_value_stops_it(self) -> None:
        for rel in DRY_COMMANDS:
            with self.subTest(script=rel):
                res = self.dry_part(rel, "0")
                self.assertEqual((res.returncode, res.stdout.strip()), (0, REAL_RUN), res.stderr)
                res = self.dry_part(rel, "yes")
                self.assertEqual(res.returncode, 2)
                self.assertIn("COPACK_DRY_RUN must be 0 or 1", res.stderr)
                self.assertNotIn(REAL_RUN, res.stdout)


if __name__ == "__main__":
    unittest.main()
