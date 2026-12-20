"""The one-host script with the tree's own files.

The working-set tool is analysis/kv_working_set.py. A full launch line
runs as a dry run with the made-up rows of tests/data. No test starts a VM
or a server.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

from test_harness_fc_support import short_tmpdir
from test_w2_colo import GIB, L4_KV, REPO, Host, oh, tree
from test_w2_colo_replay import lane_dry, make_fleets, replay, runs_env

MIB = 1024 ** 2
MADE_UP = REPO / "tests" / "data" / "one_host_made_up_rows.csv"
TREE_TABLE = "benchmarks/trace_replay/fleets.built"  # the plan's token FTABLE
FLEETS_ENV = "COPACK_BUILT_FLEETS"  # the folder of the built fleet files, as in test_fleet_vm_real_files.py
# The arguments of a launch line of the one-host run, with its tokens in braces.
PLAN_LINE = ("--harness replay --fleet-dir fleets --fleets-table {FTABLE} {FIDOPT} {F48} --fleet-horizon-s {FHORIZON} "
             "{CFIRST} --instance-type g7.metal --seeds {SEED} --experiment-id E21 --ladder-id DRY "
             "--phase-level phase_eta_v1 --slot-limit-factor 6 --aswap-probe-log /var/tmp/swap_agent_probe.txt "
             "--after-cell-cmd {COPYCMD} --end-by {ENDBY}")


class TestWorkingSetTool(unittest.TestCase):
    """The script takes J's working set from analysis/kv_working_set.py, and gives it the CPU tier of J's server."""

    def access_log(self, td: Path, blocks: int, capacity_blocks: int) -> Path:
        start = {"t": 0.0, "req": "", "agent": "", "block": "", "tier": "none", "ev": "start", "bytes": 0,
                 "schema": "copack-access-log/1", "start_utc": "2026-12-19T10:00:00Z", "source": "vllm",
                 "tier_logged": "cpu", "capacity_blocks": capacity_blocks, "block_bytes": MIB}
        lines = [start] + [{"t": 1.0, "req": "r", "agent": "a000", "block": f"b{i}", "tier": "none", "ev": "insert",
                            "bytes": MIB} for i in range(blocks)]
        lines.append({"t": 2.0, "req": "r", "agent": "a000", "block": "b0", "tier": "cpu", "ev": "hit", "bytes": MIB})
        path = td / "access.jsonl"
        path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        return path

    def test_the_script_runs_with_the_trees_tool_and_gives_it_the_tier_of_j(self) -> None:
        args = argparse.Namespace(working_set_tool=REPO / "analysis" / "kv_working_set.py")
        with short_tmpdir() as td:
            # The log names blocks of 1 MiB. The server made 12,288 chunks in J's tier of 24 GiB: 2 MiB each.
            log = self.access_log(td, 2048, oh.J_TIER_BYTES // (2 * MIB))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                ws = oh.working_set_of(args, log, GIB, oh.J_TIER_BYTES)
            self.assertEqual(ws, 4 * GIB)  # 2,048 blocks of the server's 2 MiB, and not of the log's 1 MiB
            self.assertIn("one chunk of the server is 2097152 bytes, 2.00 times the size that the access log names",
                          out.getvalue())
            # The tier of the script and of the tool are one rule: no error, and the row's tier follows.
            self.assertEqual(oh.seed_values(9000.0, ws, GIB)["tier"], oh.cpu_tier(ws, GIB)[0])
            # A server whose chunk is the log's block: the same count, and no line about the chunk.
            log = self.access_log(td, 2048, oh.J_TIER_BYTES // MIB)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(oh.working_set_of(args, log, GIB, oh.J_TIER_BYTES), 2 * GIB)
            self.assertEqual(out.getvalue(), "")
            # An older tool, whose summary takes no tier, is refused with a reason.
            old = td / "old_tool.py"
            old.write_text("def summary(lines, gpu_bytes=0, tier_sizes=()):\n    return {}\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "is not a version whose summary takes kv_tier_bytes"):
                oh.working_set_of(argparse.Namespace(working_set_tool=old), log, GIB, oh.J_TIER_BYTES)


class TestKitTree(unittest.TestCase):
    """A kit's tree has no .git. Its manifest gives the commit in COPACK_COMMIT, and sudo drops the environment."""

    def test_the_lane_gives_the_kits_commit_to_each_call_of_the_harness(self) -> None:
        sha, patch = "0123456789abcdef0123456789abcdef01234567", "0123456789abcdef"
        with short_tmpdir() as td:
            res = lane_dry(td, "mock", "48", COPACK_HARNESS="replay", COPACK_COMMIT=sha, COPACK_PATCH_SHA=patch)
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = [x for x in res.stdout.splitlines() if "-m benchmarks.messy_real_world_stress" in x]
            self.assertEqual(len(calls), 2, res.stdout)  # the checks of part 1, and the fleet
            for call in calls:
                self.assertIn(f" COPACK_COMMIT={sha} ", call)
                self.assertIn(f" COPACK_PATCH_SHA={patch} ", call)
            res = lane_dry(td, "mock", "2", COPACK_COMMIT=sha)  # the real-agent harness, and a clean tree
            calls = [x for x in res.stdout.splitlines() if "-m benchmarks.real_agent_stress" in x]
            self.assertEqual(len(calls), 2, res.stdout)
            for call in calls:
                self.assertIn(f" COPACK_COMMIT={sha} ", call)


class TestServerFacts(unittest.TestCase):
    """The lane gives the fleet harness the server's log, so the harness's row says what the server had."""

    # A made-up server log, with the lines that the fleet harness reads: the start mark, the KV
    # connector's policy, the GPU KV memory and the memory of the CUDA graphs.
    SERVER_LOG = ("INFO non-default args: {'model': 'Org/Model'}\n"
                  "INFO kv_connector_extra_config={'spec_name': 'TieringOffloadingSpec', 'eviction_policy': '%s'}\n"
                  "INFO Available KV cache memory: 4.01 GiB\n"
                  "INFO Model loading took 15.2 GiB memory and 0.0 GiB for CUDAGraph memory\n")

    def fleet_call(self, td: Path, **env: str) -> dict:
        """The options of the lane's call of the fleet harness for the fleet, as the lane prints it."""
        import shlex

        res = lane_dry(td, "mock", "48", COPACK_HARNESS="replay", COPACK_KV_CACHE_MEMORY=str(L4_KV), **env)
        self.assertEqual(res.returncode, 0, res.stderr)
        calls = [x for x in res.stdout.splitlines()
                 if "-m benchmarks.messy_real_world_stress" in x and "--preflight" not in x]
        self.assertEqual(len(calls), 1, res.stdout)
        words = shlex.split(calls[0])
        options = {w: words[i + 1] for i, w in enumerate(words[:-1]) if w.startswith("--")}
        said = [x.split("goes to ", 1)[1] for x in res.stdout.splitlines() if "the server's output goes to" in x]
        return {"options": options, "server_log": said[0], "stdout": res.stdout}

    def row_of(self, td: Path, options: dict, env: dict | None = None) -> dict:
        """The row that the harness itself writes with the lane's options, in the mock runtime, on stubs."""
        import benchmarks.messy_real_world_stress as messy
        from harness_fleet_stubs import read_csv_rows, run_main

        argv = ["--mode", "delta", "--sandbox-runtime", "mock", "--io-gate", "--admit-order", "none", "--n-list", "2"]
        for name in ("--evict", "--sched", "--seed", "--server-log", "--server-started-utc", "--kv-cache-memory"):
            argv += [name, options[name]]
        run = td / f"run{len(list(td.glob('run*')))}"
        run.mkdir()
        r = run_main(messy, run, argv, env=env)
        return {"rc": r["rc"], "stderr": r["stderr"],
                "row": read_csv_rows(r["out_csv"])[0] if r["out_csv"].exists() else {}}

    def test_the_lane_gives_the_servers_log_and_the_row_holds_the_servers_facts(self) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - 2))
        with short_tmpdir() as td:
            # A cell of the server's own LRU (cells A and I): the level is in the server's log.
            call = self.fleet_call(td, COPACK_EVICT="lru")
            options = call["options"]
            self.assertEqual(options["--server-log"], call["server_log"])  # the log that this run's server writes
            self.assertEqual(options["--kv-cache-memory"], str(L4_KV))
            self.assertIn("--server-started-utc", options)
            log = Path(options["--server-log"])
            log.parent.mkdir(parents=True)
            log.write_text(self.SERVER_LOG % "lru", encoding="utf-8")
            got = self.row_of(td, dict(options, **{"--server-started-utc": now}))
            self.assertEqual(got["rc"], 0, got["stderr"])
            row = got["row"]
            self.assertEqual((row["evict"], row["evict_source"]), ("lru", "server"))
            self.assertEqual((row["kv_memory_asked_bytes"], row["kv_memory_log_gib"], row["kv_memory_ok"]),
                             (str(L4_KV), "4.01", "1"))
            self.assertEqual(row["cuda_graphs"], "0")
            # Without what the lane now gives, the row says only what was asked for. That was the row before.
            got = self.row_of(td, dict(options, **{"--server-log": "", "--server-started-utc": now}))
            self.assertEqual((got["row"]["evict_source"], got["row"]["kv_memory_log_gib"], got["row"]["cuda_graphs"]),
                             ("launched", "", ""))
            # A server with another level than the cell's: the harness stops before the fleet, with no row.
            log.write_text(self.SERVER_LOG % "arc", encoding="utf-8")
            got = self.row_of(td, dict(options, **{"--server-started-utc": now}))
            self.assertNotEqual(got["rc"], 0)
            self.assertIn("the server's log says eviction_policy arc; the fleet was not started", str(got["rc"]))
            self.assertEqual(got["row"], {})
        with short_tmpdir() as td:
            # A cell of the plugin (cells J, C, D and C tight): the plugin writes its own level into the
            # side file of the access log, so the cell has an access log, and the server gets the chunk size.
            access = td / "access.jsonl"
            call = self.fleet_call(td, COPACK_EVICT="phase_eta_v1", COPACK_ACCESS_LOG=str(access))
            options = call["options"]
            self.assertIn(f"COPACK_KV_CHUNK_BYTES=14680064 COPACK_ACCESS_LOG={access}", call["stdout"])
            log = Path(options["--server-log"])
            log.parent.mkdir(parents=True)
            log.write_text(self.SERVER_LOG % "VLLMPhaseAwareCachePolicy", encoding="utf-8")
            access.write_text("", encoding="utf-8")
            Path(f"{access}.aux.jsonl").write_text(
                json.dumps({"ev": "start", "policy": "phase_eta_v1", "start_utc": now}) + "\n", encoding="utf-8")
            got = self.row_of(td, dict(options, **{"--server-started-utc": now}), env={"COPACK_ACCESS_LOG": str(access)})
            self.assertEqual(got["rc"], 0, got["stderr"])
            self.assertEqual((got["row"]["evict"], got["row"]["evict_source"], got["row"]["access_log_bytes"]),
                             ("phase_eta_v1", "server", "0"))
            # The plugin in the server runs another level than the cell's: no fleet, no row.
            Path(f"{access}.aux.jsonl").write_text(
                json.dumps({"ev": "start", "policy": "auto_belady", "start_utc": now}) + "\n", encoding="utf-8")
            got = self.row_of(td, dict(options, **{"--server-started-utc": now}), env={"COPACK_ACCESS_LOG": str(access)})
            self.assertNotEqual(got["rc"], 0)
            self.assertIn("the plugin in the server says that it runs auto_belady", str(got["rc"]))

    def test_every_cell_of_the_replay_has_its_own_access_log(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            code, text = replay(host, td, "--seeds", "42", "--no-ladder")
            self.assertEqual(code, 0, text)
            env = runs_env(host)
            self.assertEqual(len(env), 6)
            for tag, e in env.items():
                self.assertTrue(e["COPACK_ACCESS_LOG"].endswith(f"_{tag}.jsonl"), tag)
            self.assertEqual(len({e["COPACK_ACCESS_LOG"] for e in env.values()}), 6)


class TestPlanLine(unittest.TestCase):
    """The dry run of the plan's line with the made-up rows of the tree walks the ladder and the six cells."""

    def test_the_made_up_rows_have_todays_row_form(self) -> None:
        with MADE_UP.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        self.assertEqual(tuple(reader.fieldnames), oh.ROW_COLUMNS)
        self.assertEqual([r["cell"] for r in rows[:4]], ["L1", "L2", "L3", "L5"])
        for seed in ("42", "43", "44", "45"):
            self.assertEqual(sorted(r["cell"] for r in rows if r["seed"] == seed),
                             sorted(["J", "A", "C", "D", "I", "C_tight"]))

    def plan_dry_run(self, td: Path, seed: int, table: str = "fleets.built") -> subprocess.CompletedProcess:
        """The dry run of the plan's line for one seed, in a folder that has the tree's folders as the kit has them.

        The tokens are those of plan/k2/choice/tokens.tsv: seeds 43 and 45 run cell C before cell A.
        """
        for name in ("scripts", "analysis", "benchmarks", "copack_agents"):
            (td / name).symlink_to(REPO / name)
        line = PLAN_LINE.format(FTABLE=table, FIDOPT="--workload-id", FHORIZON="600",
                                CFIRST="--c-before-a" if seed in (43, 45) else "",
                                F48=f"ghcp-n48-s{seed}-0601T1400w120f60h600m9", SEED=seed, COPYCMD="true",
                                ENDBY="2099-12-31T23:00:00")
        return subprocess.run([sys.executable, "scripts/run_one_host.py", "--dry-run", "--made-up-rows", str(MADE_UP),
                               *line.split()], cwd=td, capture_output=True, text=True, check=False,
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})

    def walks(self, res: subprocess.CompletedProcess, seed: int) -> None:
        """The dry run walked the ladder and the six cells of the seed, and printed the call of each."""
        text = res.stdout
        self.assertEqual(res.returncode, 0, res.stderr + text[-2000:])
        self.assertNotIn("THE DRY RUN STOPS HERE", text)
        self.assertNotIn("THE LANE REFUSES", text)
        self.assertNotIn("did NOT hold", text)
        self.assertNotIn("LADDER: stopped", text)
        # The ladder: each step of the replay prints its call and holds on its made-up row.
        for step in ("L1", "L2", "L3", "L5"):
            self.assertIn(f"CHECK {step} on the made-up row: held its fleet", text)
        # The six cells, in the order of the seed, each with the call of the fleet harness on the M twin.
        cells = ["J", "C", "A", "D", "I", "C_tight"] if seed in (43, 45) else ["J", "A", "C", "D", "I", "C_tight"]
        heads = [f"SEED {seed}: cell J first"] + [f"SEED {seed} CELL {c}" for c in cells[1:]]
        parts = {part.split(" ===", 1)[0]: part for part in text.split("\n=== ")}
        self.assertEqual([h for h in parts if h in heads], heads)
        for cell, head in zip(cells, heads):
            part = parts[head]
            self.assertNotIn("NOT RUN", part, cell)
            self.assertIn("-m benchmarks.messy_real_world_stress", part, cell)
            self.assertIn(f"--fleet-file fleets/ghcp-n48-s{seed}-0601T1400w120f60h600m9.json", part, cell)
            self.assertIn("--evict lru" if cell in ("A", "I") else "--evict phase_eta_v1", part, cell)
            self.assertIn("--n-list 48", part, cell)
            self.assertIn("DRY RUN END of the pathfinder", part, cell)
        self.assertIn(f"COMPUTED seed {seed}: J's peak", text)
        self.assertTrue(text.rstrip().endswith("DRY RUN END of the one-host script: nothing was made, started, "
                                               "stopped or removed."))

    def test_the_dry_run_of_the_plans_line_walks_the_ladder_and_the_six_cells(self) -> None:
        for seed in (42, 43):  # with small fleet files and their table, made here
            with self.subTest(seed=seed), short_tmpdir() as td:
                make_fleets(td, first_calls=(9,))
                res = self.plan_dry_run(td, seed)
                self.walks(res, seed)
                self.assertNotIn("CHECK THAT A REAL RUN WOULD FAIL", res.stdout)
                # Nothing was made beside the test's own fleet files and links.
                self.assertEqual([p for p in tree(td) if not p.startswith("fleets")],
                                 ["analysis", "benchmarks", "copack_agents", "scripts"])

    def test_the_trees_own_table_has_the_m_twin_of_each_seed(self) -> None:
        # The plan's line names the tree's table. It has each M twin once, so the dry run does not stop there.
        table = oh.read_fleets_table(REPO / TREE_TABLE)
        for seed in (42, 43, 44, 45):
            line = oh.fleet_by_id(table, [f"ghcp-n48-s{seed}-0601T1400w120f60h600m9"], seed, 48)
            self.assertEqual((line["horizon_s"], "E-COLO-1" in line["experiments"]), (600.0, True))
        # The built files are not tracked. Without them the one check that a real run would fail is the file's.
        with short_tmpdir() as td:
            res = self.plan_dry_run(td, 42, TREE_TABLE)
            self.walks(res, 42)
            checks = [x for x in res.stdout.splitlines() if x.startswith("CHECK THAT A REAL RUN WOULD FAIL")]
            self.assertEqual(len(checks), 1, checks)
            self.assertIn("the fleet file of seed 42: [Errno 2]", checks[0])

    @unittest.skipUnless(os.environ.get(FLEETS_ENV), f"{FLEETS_ENV} is not set: it names the folder of the built "
                         "fleet files (benchmarks/trace_replay/fleets.py)")
    def test_the_plans_line_passes_on_the_trees_table_and_the_built_files(self) -> None:
        for seed in (42, 43, 44, 45):
            with self.subTest(seed=seed), short_tmpdir() as td:
                (td / "fleets").symlink_to(Path(os.environ[FLEETS_ENV]).resolve())
                res = self.plan_dry_run(td, seed, TREE_TABLE)
                self.walks(res, seed)
                self.assertNotIn("CHECK THAT A REAL RUN WOULD FAIL", res.stdout)


if __name__ == "__main__":
    unittest.main()
