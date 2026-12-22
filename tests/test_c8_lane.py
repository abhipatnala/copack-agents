"""The lane's cell of test C (scripts/run_fc_colo_pathfinder.sh with COPACK_C=1).

The real lane runs here with COPACK_PRINT_ONLY=1, which prints every command and starts nothing, or with a
switch that it refuses, which ends it with exit code 2 before any step. The real lines of the swap check, the
start and ready wait of the servers, the stop and the clean-up run cut from the script's text in a small bash
frame, with stand-ins for sudo and for the servers. No GPU, no vLLM, no cgroup and no VM is used.
"""
from __future__ import annotations

import http.server
import json
import os
import re
import shlex
import socket
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "run_fc_colo_pathfinder.sh"
TEXT = SCRIPT.read_text(encoding="utf-8")
CODE = "\n".join(ln for ln in TEXT.splitlines() if not ln.lstrip().startswith("#"))
DATA = REPO / "tests" / "data" / "c8_lane"
TAG = "oh_T_s2001_c8_03_n384"
MODEL = "Org/Model"
G3, G16 = 3221225472, 17179869184
# The eight conditions of test C: the rule, the CPU tier in bytes and the file tier (0 or 1) of a server, with
# think_as_acting as the corrected order. ORDER gives each server its condition, as one made-up cell of the square.
CONDITIONS = [("phase_eta_v1", G3, 0), ("lru_logged", G3, 0), ("phase_eta_v1", G16, 0), ("lru_logged", G16, 0),
              ("ttl_hold", G16, 0), ("think_as_acting", G16, 0), ("phase_eta_v1", G16, 1), ("lru_logged", G16, 1)]
ORDER = [3, 0, 7, 5, 1, 6, 2, 4]
SERVERS_FILE = "x/raw/runs/E64/c8_servers_oh_T.json"


def c_env(k: int = 8, conditions: list | None = None) -> dict:
    """The switches of a C cell with k servers: each list has one entry for each server, and the other
    switches have the one value that a C cell allows."""
    conds = conditions if conditions is not None else [CONDITIONS[c] for c in ORDER[:k]]
    return {
        "COPACK_C": "1", "COPACK_E1": "1", "COPACK_HARNESS": "replay", "COPACK_SCHED": "fcfs", "COPACK_MODE": "delta",
        "COPACK_IO_GATE": "0", "COPACK_KV_GC": "off", "COPACK_EVICT": "per_server", "COPACK_VERDICT": "0",
        "COPACK_KV_CACHE_MEMORY": "4305704714", "COPACK_REAL_AGENTS": "384", "COPACK_FLEET_FILE": "x/fleet.json",
        "COPACK_SB_CAP_MB": "393216", "COPACK_SERVER_MAX_MB": "max", "COPACK_RUN_TAG": TAG, "COPACK_EXPERIMENT_ID": "E64",
        "COPACK_C_GPUS": ",".join(str(i) for i in range(k)),
        "COPACK_C_PORTS": ",".join(str(8000 + i) for i in range(k)),
        "COPACK_C_RULES": ",".join(c[0] for c in conds),
        "COPACK_C_TIER_BYTES": ",".join(str(c[1]) for c in conds),
        "COPACK_C_FILE_TIER": ",".join(str(c[2]) for c in conds),
        "COPACK_C_KV_DIRS": ",".join(f"/mnt/nvme/coloc/kvcache/s{i}" for i in range(k)),
        "COPACK_C_PHASE_SHMS": ",".join(f"/dev/shm/coloc_phase_table_s{i}.shm" for i in range(k)),
        "COPACK_HOLD_RELOAD_S_PER_BLOCK": "0.0225", "COPACK_C_OOM_SCORE_ADJ": "-900",
        "COPACK_C_SERVERS_FILE": SERVERS_FILE,
    }


def lane(env: dict, cwd: Path, n: str = "384", print_only: str = "1"):
    base = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "COPACK_PRINT_ONLY": print_only}
    full = {key: v for key, v in {**base, **env}.items() if v is not None}
    return subprocess.run(["bash", str(SCRIPT), "mock", n, MODEL], cwd=cwd, env=full, capture_output=True,
                          text=True, timeout=60)


def tree(root: Path) -> list:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def printed(stdout: str) -> list:
    """Each printed command, split into its words."""
    out = []
    for ln in stdout.splitlines():
        if ln.startswith("DRY command: "):
            try:
                out.append(shlex.split(ln[len("DRY command: "):]))
            except ValueError:
                pass  # a line with a remark in words after the command, as "(this run's own offload files)"
    return out


def server_commands(stdout: str) -> list:
    return [c for c in printed(stdout) if "vllm" in c and "serve" in c]


def harness_commands(stdout: str) -> list:
    return [c for c in printed(stdout) if "benchmarks.messy_real_world_stress" in c]


def opt(argv: list, name: str) -> str:
    return argv[argv.index(name) + 1]


def cut(first: str, last: str) -> str:
    """The script's lines from the line that holds `first` to the next line that holds `last`."""
    start = TEXT.rindex("\n", 0, TEXT.index(first)) + 1
    end = TEXT.index("\n", TEXT.index(last, start) + len(last) - 1) + 1
    return TEXT[start:end]


def bash(script: str, td: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", "set -euo pipefail\n" + script], cwd=td, capture_output=True, text=True,
                          timeout=60, env={"PATH": "/usr/bin:/bin", "TD": str(td)})


# The functions of the C block: from the first to the line before the block's own steps.
FUNCS = TEXT[TEXT.index("c8_secs() {"):TEXT.index('if [[ "$C8" == "1" ]]; then\n  N="$N_LIST"')]


class TestFullCell(unittest.TestCase):
    """A full cell: the eight printed servers hold exactly the switches' values. Each has its GPU, port, rule,
    CPU tier, file tier, KV folder, phase table, group and oom_score_adj, and the harness gets the servers file."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.td = Path(tempfile.mkdtemp(prefix="c8lane_"))
        cls.res = lane(c_env(), cls.td)
        cls.raw = f"{cls.td.resolve()}/raw/runs/E64"  # the lane's $(pwd) has no link in it

    @classmethod
    def tearDownClass(cls) -> None:
        os.rmdir(cls.td)  # the print made nothing in it; rmdir fails if it did

    def test_the_print_ends_with_exit_0_and_makes_nothing(self) -> None:
        self.assertEqual(self.res.returncode, 0, self.res.stderr)
        self.assertEqual(self.res.stderr, "")
        self.assertEqual(tree(self.td), [])
        self.assertTrue(self.res.stdout.rstrip().endswith("DRY RUN END of the pathfinder: nothing was made, started or stopped."))
        self.assertNotIn("PATHFINDER", self.res.stdout)
        self.assertNotIn("fc_pathfinder_check", self.res.stdout)

    def test_eight_servers_each_with_its_gpu_port_rule_tier_folder_and_file_tier(self) -> None:
        cmds = server_commands(self.res.stdout)
        self.assertEqual(len(cmds), 8)
        for i, cmd in enumerate(cmds):
            rule, tier, file_tier = CONDITIONS[ORDER[i]]
            with self.subTest(server=i):
                serve = cmd.index("vllm")
                self.assertEqual(cmd[0], "env")
                unset = [cmd[j + 1] for j in range(serve) if cmd[j] == "-u"]
                self.assertEqual(unset, ["COPACK_ACCESS_LOG", "COLOC_PHASE_MAP_PATH", "COLOC_PHASE_SHM_PATH",
                                         "COLOC_POLICY_MODE", "COLOC_POLICY_STATS_OUT"])
                env = dict(w.split("=", 1) for w in cmd[1:serve] if "=" in w)
                self.assertEqual(env, {
                    "CUDA_VISIBLE_DEVICES": str(i), "COPACK_POLICY_MODE": rule,
                    "COPACK_PHASE_SHM_PATH": f"/dev/shm/coloc_phase_table_s{i}.shm",
                    "COPACK_PHASE_MAP_PATH": f"/dev/shm/coloc_agent_phases_s{i}.json",
                    "COPACK_POLICY_STATS_OUT": f"{self.raw}/stats_fc_pathfinder_mock_{TAG}_s{i}.json",
                    "COPACK_KV_CHUNK_BYTES": "14680064", "COPACK_HOLD_RELOAD_S_PER_BLOCK": "0.0225"})
                cfg = opt(cmd, "--kv-transfer-config")
                self.assertEqual(cmd[serve:], [
                    "vllm", "serve", MODEL, "--host", "127.0.0.1", "--port", str(8000 + i), "--max-model-len", "28672",
                    "--kv-cache-memory=4305704714", "--scheduling-policy", "fcfs", "--enable-prefix-caching",
                    "--enable-prompt-tokens-details", "--kv-transfer-config", cfg, "--enforce-eager"])
                extra = json.loads(cfg)["kv_connector_extra_config"]
                tiers = [{"type": "fs", "root_dir": f"/mnt/nvme/coloc/kvcache/s{i}", "n_read_threads": 16,
                          "n_write_threads": 16}] if file_tier else []
                self.assertEqual(json.loads(cfg), {
                    "kv_connector": "OffloadingConnector", "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "spec_name": "TieringOffloadingSpec", "cpu_bytes_to_use": tier, "block_size": 256,
                        "eviction_policy": "VLLMPhaseAwareCachePolicy",
                        "cache_policy_module_path": "copack_agents.vllm_phase_policy", "secondary_tiers": tiers}})
                self.assertEqual(extra["cpu_bytes_to_use"], tier)
                self.assertIn(f"DRY   the server's output goes to {self.raw}/vllm_fc_pathfinder_{TAG}_n384_s{i}.log",
                              self.res.stdout)

    def test_the_groups_the_oom_score_and_the_server_group_limit(self) -> None:
        out, cg = self.res.stdout, "/sys/fs/cgroup/copack_colo"
        for i in range(8):
            self.assertIn(f"DRY command: sudo mkdir {cg}/server/s{i}\n", out)
            self.assertIn(f"DRY cgroup write: <pid of the shell of server s{i}> > {cg}/server/s{i}/cgroup.procs\n", out)
            self.assertIn(f"DRY write: -900 > /proc/<pid of the shell of server s{i}>/oom_score_adj\n", out)
        for line in (f"DRY cgroup write: max > {cg}/server/memory.max", f"DRY cgroup write: max > {cg}/sandboxes/memory.max",
                     f"DRY cgroup write: +memory > {cg}/server/cgroup.subtree_control"):
            self.assertIn(line + "\n", out)
        # The group of every server is made before the first server starts.
        self.assertLess(out.index(f"sudo mkdir {cg}/server/s7"), out.index("--- server s0:"))
        with tempfile.TemporaryDirectory() as d:
            res = lane({**c_env(), "COPACK_SERVER_MAX_MB": "200000", "COPACK_C_OOM_SCORE_ADJ": "-17"}, Path(d))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(f"DRY cgroup write: {200000 * 1048576} > {cg}/server/memory.max\n", res.stdout)
        self.assertEqual(res.stdout.count("DRY write: -17 > /proc/"), 8)

    def test_the_harness_gets_the_servers_file_and_no_server_log(self) -> None:
        cmds = harness_commands(self.res.stdout)
        self.assertEqual(len(cmds), 2)  # the check before the servers, and the run
        pre, run = cmds
        self.assertEqual(pre[-1], "--preflight")
        for cmd in cmds:
            self.assertEqual(opt(cmd, "--c8-servers"), SERVERS_FILE)
            self.assertEqual((opt(cmd, "--evict"), opt(cmd, "--kv-gc"), opt(cmd, "--sched")), ("per_server", "off", "fcfs"))
            self.assertEqual(opt(cmd, "--sandbox-ram-mb"), "393216")
            self.assertEqual(opt(cmd, "--fleet-file"), "x/fleet.json")
            self.assertIn("--no-io-gate", cmd)
            for word in ("--server-log", "--standin-url", "--real-agents", "--request-log"):
                self.assertNotIn(word, cmd)
        self.assertEqual(opt(run, "--server-started-utc"), "<UTC time of the first server's start>")
        self.assertEqual(opt(run, "--kv-cache-memory"), "4305704714")
        self.assertEqual(run[-2:], ["--n-list", "384"])
        self.assertIn("prlimit", run)
        self.assertNotIn("fleet_llm_standin", self.res.stdout)
        self.assertNotIn("this run's stand-in", self.res.stdout)
        self.assertNotIn("c8_probe", self.res.stdout)

    def test_the_files_of_each_server_and_of_the_cell(self) -> None:
        out = self.res.stdout
        for i in range(8):
            for name in (f"kv_memory_{TAG}_n384_s{i}.txt", f"server_pid_{TAG}_n384_s{i}.txt",
                         f"server_memory_{TAG}_n384_s{i}.txt"):
                self.assertIn(f"{self.raw}/{name}", out)
        checks = [c[c.index("server-check") + 1:] for c in printed(out) if "server-check" in c]
        self.assertEqual(checks, [["--pid", f"<pid of server s{i}>", "--cgroup", f"copack_colo/server/s{i}"]
                                  for i in range(8)])
        self.assertEqual(out.count(f"{self.raw}/c8_times_{TAG}_n384.json"), 2)

    def test_without_the_eager_flag_the_servers_have_none(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            res = lane({**c_env(), "COPACK_ENFORCE_EAGER": "0"}, Path(d))
        self.assertEqual(res.returncode, 0, res.stderr)
        cmds = server_commands(res.stdout)
        self.assertEqual(len(cmds), 8)
        for cmd in cmds:
            self.assertNotIn("--enforce-eager", cmd)
            self.assertEqual(cmd[-2], "--kv-transfer-config")


class TestProbeStep(unittest.TestCase):
    """A probe step: fewer servers, and the scripted probe after every server is ready, alone or beside the harness."""

    def test_one_server_and_the_probe_alone(self) -> None:
        env = {**c_env(1, [CONDITIONS[2]]), "COPACK_C_PROBE": "x/probe.json", "COPACK_C_PROBE_ONLY": "1",
               "COPACK_FLEET_FILE": None, "COPACK_REAL_AGENTS": None}
        with tempfile.TemporaryDirectory() as d:
            res = lane(env, Path(d), n="1")
            raw = f"{Path(d).resolve()}/raw/runs/E64"
            self.assertEqual(tree(Path(d)), [])
        self.assertEqual(res.returncode, 0, res.stderr)
        cmds = server_commands(res.stdout)
        self.assertEqual(len(cmds), 1)
        self.assertEqual(opt(cmds[0], "--port"), "8000")
        self.assertIn("COPACK_POLICY_MODE=phase_eta_v1", cmds[0])
        self.assertEqual(harness_commands(res.stdout), [])  # no check of the harness and no harness
        probe = [c for c in printed(res.stdout) if "benchmarks.c8_probe" in c]
        self.assertEqual(len(probe), 1)
        at = probe[0].index("-m")
        self.assertEqual(probe[0][:3], ["prlimit", "--nofile=65536:65536", "--"])
        self.assertEqual(probe[0][at:], ["-m", "benchmarks.c8_probe", "--servers", SERVERS_FILE, "--prompts",
                                         "x/probe.json", "--out", f"{raw}/c8_probe_{TAG}_n1.csv"])
        self.assertIn("DRY the probe runs in the group /sys/fs/cgroup/copack_colo/driver", res.stdout)
        self.assertEqual(res.stdout.count("sudo mkdir /sys/fs/cgroup/copack_colo/server/s"), 1)

    def test_three_servers_with_the_probe_beside_the_harness(self) -> None:
        env = {**c_env(3), "COPACK_C_PROBE": "x/probe.json", "COPACK_REAL_AGENTS": "336"}
        with tempfile.TemporaryDirectory() as d:
            res = lane(env, Path(d), n="336")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(len(server_commands(res.stdout)), 3)
        self.assertEqual([opt(c, "--port") for c in server_commands(res.stdout)], ["8000", "8001", "8002"])
        run = harness_commands(res.stdout)[-1]
        self.assertEqual(run[-2:], ["--n-list", "336"])
        out = res.stdout
        self.assertLess(out.index(" -m benchmarks.messy_real_world_stress ", out.index("DRY the harness runs")),
                        out.index("-m benchmarks.c8_probe"))
        self.assertLess(out.index("-m benchmarks.c8_probe"), out.index("DRY stop: kill -TERM"))


# Each refusal: the switches to change (None removes one) and a part of the message.
REFUSALS = [
    ({"COPACK_C": "2"}, "COPACK_C must be 0 or 1, got '2'"),
    ({"COPACK_C": "yes"}, "COPACK_C must be 0 or 1"),
    ({"COPACK_E1": None}, "COPACK_C=1 needs COPACK_E1=1"),
    ({"COPACK_MODE": "coloc_v24"}, "COPACK_C=1 needs COPACK_MODE=delta, got 'coloc_v24'"),
    ({"COPACK_IO_GATE": "1"}, "COPACK_C=1 needs COPACK_IO_GATE=0"),
    ({"COPACK_KV_GC": None}, "COPACK_C=1 needs COPACK_KV_GC=off, got 'unset'"),
    ({"COPACK_KV_GC": "on"}, "COPACK_C=1 needs COPACK_KV_GC=off, got 'on'"),
    ({"COPACK_EVICT": "phase"}, "COPACK_C=1 needs COPACK_EVICT=per_server"),
    ({"COPACK_VERDICT": None}, "COPACK_C=1 needs COPACK_VERDICT=0, got '1'"),
    ({"COPACK_KV_CACHE_MEMORY": None}, "COPACK_C=1 needs COPACK_KV_CACHE_MEMORY"),
    ({"COPACK_ACCESS_LOG": "x/access.jsonl"}, "COPACK_ACCESS_LOG must be unset"),
    ({"COPACK_FLEET_FILE": None}, "COPACK_C=1 with the harness needs COPACK_FLEET_FILE"),
    ({"COPACK_REAL_AGENTS": "48"}, "A C cell starts no stand-in"),
    ({"COPACK_C_PROBE_ONLY": "1"}, "COPACK_C_PROBE_ONLY=1 needs COPACK_C_PROBE"),
    ({"COPACK_C_PROBE_ONLY": "yes", "COPACK_C_PROBE": "x/p.json"}, "COPACK_C_PROBE_ONLY must be 0 or 1"),
    ({"COPACK_C_PROBE": "x/p q.json"}, "COPACK_C_PROBE must be a path"),
    ({"COPACK_C_GPUS": None}, "COPACK_C=1 needs COPACK_C_GPUS"),
    ({"COPACK_C_GPUS": "0,1,2,3,4,5,6,"}, "COPACK_C_GPUS must be a list"),
    ({"COPACK_C_GPUS": "0,1,2,3,4,5,6,07"}, "COPACK_C_GPUS must be a list"),
    ({"COPACK_C_GPUS": "0,1,2,3,4,5,6,6"}, "Servers s6 and s7 have the same GPU or the same port"),
    ({"COPACK_C_GPUS": "0,1,2,3,4,5,6"}, "has 8 entries and COPACK_C_GPUS has 7"),
    ({"COPACK_C_PORTS": "8000,8001,8002,8003,8004,8005,8006,8000"}, "Servers s0 and s7 have the same GPU or the same port"),
    ({"COPACK_C_PORTS": "8000,8001,8002,8003,8004,8005,8006,70000"}, "is above 65535"),
    ({"COPACK_C_PORTS": "8000,8001,8002,8003,8004,8005,8006,8007,8008"}, "COPACK_C_PORTS has 9 entries"),
    ({"COPACK_C_RULES": "lru,lru_logged,phase_eta_v1,lru_logged,ttl_hold,think_as_acting,phase_eta_v1,lru_logged"},
     "Server s0 has the rule lru: every server of a C cell loads the plugin"),
    ({"COPACK_C_RULES": "Phase,lru_logged,phase_eta_v1,lru_logged,ttl_hold,think_as_acting,phase_eta_v1,lru_logged"},
     "COPACK_C_RULES must be a list"),
    ({"COPACK_C_TIER_BYTES": "0," + ",".join([str(G16)] * 7)}, "COPACK_C_TIER_BYTES must be a list"),
    ({"COPACK_C_FILE_TIER": "0,0,0,0,0,0,1,2"}, "COPACK_C_FILE_TIER must be a list"),
    ({"COPACK_C_KV_DIRS": ",".join(f"/mnt/nvme/coloc/kvcache/s{i}" for i in (0, 1, 2, 3, 4, 5, 7, 6))},
     "The KV folder of server s6 must be /mnt/nvme/coloc/kvcache/s6"),
    ({"COPACK_C_KV_DIRS": ",".join(["/"] * 8)}, "The KV folder of server s0 must be"),
    ({"COPACK_C_KV_DIRS": ",".join(["/mnt/nvme/x y"] * 8)}, "COPACK_C_KV_DIRS must be a list"),
    ({"COPACK_C_PHASE_SHMS": ",".join(f"/dev/shm/coloc_phase_table_s{i}.shm" for i in range(7)) + ",/dev/shm/x"},
     "The phase table of server s7 must be /dev/shm/coloc_phase_table_s7.shm"),
    ({"COPACK_HOLD_RELOAD_S_PER_BLOCK": None}, "COPACK_C=1 needs COPACK_HOLD_RELOAD_S_PER_BLOCK"),
    ({"COPACK_HOLD_RELOAD_S_PER_BLOCK": "1e-2"}, "COPACK_C=1 needs COPACK_HOLD_RELOAD_S_PER_BLOCK"),
    ({"COPACK_C_OOM_SCORE_ADJ": None}, "COPACK_C=1 needs COPACK_C_OOM_SCORE_ADJ"),
    ({"COPACK_C_OOM_SCORE_ADJ": "-1001"}, "COPACK_C=1 needs COPACK_C_OOM_SCORE_ADJ"),
    ({"COPACK_C_OOM_SCORE_ADJ": "-0900"}, "COPACK_C=1 needs COPACK_C_OOM_SCORE_ADJ"),
    ({"COPACK_C_SERVERS_FILE": None}, "COPACK_C_SERVERS_FILE must be a path"),
    ({"COPACK_C_SERVERS_FILE": "-x.json"}, "COPACK_C_SERVERS_FILE must be a path"),
]


class TestRefusals(unittest.TestCase):
    """Each bad switch of a C cell ends the lane with exit code 2 before any step, also in a real run."""

    def test_each_bad_switch_ends_with_exit_2_and_no_output(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for change, message in REFUSALS:
                for print_only in ("1", "0"):
                    with self.subTest(change=change, print_only=print_only):
                        res = lane({**c_env(), **change}, Path(d), print_only=print_only)
                        self.assertEqual(res.returncode, 2, res.stderr + res.stdout)
                        self.assertIn(message, res.stderr)
                        self.assertEqual(res.stdout, "")
            self.assertEqual(tree(Path(d)), [])
        # A cell with two fleet sizes.
        with tempfile.TemporaryDirectory() as d:
            res = lane(c_env(), Path(d), n="8,384")
        self.assertEqual(res.returncode, 2)
        self.assertIn("COPACK_C=1 runs one fleet size, got '8,384'", res.stderr)

    def test_the_switch_checks_stand_before_the_first_step(self) -> None:
        first_step = CODE.index('[[ "$PRINT" == "1" ]] || source /mnt/nvme/venv/bin/activate')
        for word in ('C8="${COPACK_C:-0}"', "A C cell starts no stand-in", '"COPACK_C_SERVERS_FILE $C8_SERVERS_FILE"'):
            self.assertLess(CODE.index(word), first_step, word)

    def test_swap_on_the_host_ends_the_cell_with_exit_2_before_any_other_check(self) -> None:
        part1 = CODE.index('if [[ "$PRINT" != "1" ]]; then\nif [[ "$C8" == "1" ]]; then')
        swap = CODE.index("C8_SWAP=")
        for later in ("nvidia-smi", '"${GUARD[@]}" host-check', "compgen -G", '--n-list "$N_LIST" --preflight',
                      'sudo mkdir "${CG}"', "c8_server_cmd \"$i\"\n    C8_LAUNCH"):
            self.assertLess(swap, CODE.index(later), later)
        self.assertLess(part1, swap)
        check = cut("# A C cell: first the swap", '      exit 1\n    fi\n  done\nfi')
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            meminfo = td / "meminfo"

            def run(text: str, port: int = 9) -> subprocess.CompletedProcess:
                meminfo.write_text(text, encoding="utf-8")
                head = f'C8=1\nC8_MEMINFO="{meminfo}"\nC8_PORTS=({port})\n'
                return bash(head + check + "echo passed\n", td)

            res = run("MemTotal: 10 kB\nSwapTotal:             0 kB\nSwapFree: 0 kB\n")
            self.assertEqual((res.returncode, res.stdout), (0, "passed\n"), res.stderr)
            res = run("SwapTotal:       8388604 kB\n")
            self.assertEqual(res.returncode, 2)
            self.assertIn("SwapTotal is 8388604 kB", res.stderr)
            self.assertNotIn("passed", res.stdout)
            res = run("MemTotal: 10 kB\n")
            self.assertEqual(res.returncode, 2)
            self.assertIn("The line SwapTotal of", res.stderr)
            # A server that answers at a port of the cell is a leftover: exit 1, as the lane's other leftovers.
            with Health() as port:
                res = run("SwapTotal: 0 kB\n", port)
            self.assertEqual(res.returncode, 1)
            self.assertIn(f"A server already answers at http://127.0.0.1:{port}/health, a port of this C cell", res.stderr)


class Health:
    """A server that answers 200 at /health on a free port of 127.0.0.1."""

    def __enter__(self) -> int:
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                self.send_response(200 if self.path == "/health" else 404)
                self.end_headers()

            def log_message(self, *args) -> None:
                pass

        self.srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return self.srv.server_address[1]

    def __exit__(self, *exc) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def free_ports(k: int) -> list:
    socks = [socket.socket() for _ in range(k)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


# A stand-in server: it waits $2 seconds and then answers 200 at /health on port $1. A negative wait ends it with 3.
STANDIN_SERVER = r'''
import http.server, sys, time
port, wait = int(sys.argv[1]), float(sys.argv[2])
if wait < 0:
    print("stand-in server: it ends at once", flush=True)
    sys.exit(3)
time.sleep(wait)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


class TestStartAndCleanUp(unittest.TestCase):
    """The real lines of the start, the stop and the clean-up, with stand-ins for sudo and for the servers."""

    def start_frame(self, td: Path, waits: list) -> subprocess.CompletedProcess:
        (td / "server.py").write_text(STANDIN_SERVER, encoding="utf-8")
        ports = free_ports(len(waits))
        start = cut("  C8_PIDS=()", '  c8_alive "after the ready lines"')
        head = (
            'sudo() { if [[ "$1" == tee ]]; then f="$2"; cat > "$TD/tee${f//\\//_}"; else "$@"; fi; }\n'
            'join_group() { echo "$BASHPID $1" >> "$TD/joined"; }\n'
            f'C8_K={len(waits)}\nC8_OOM=-900\nRAW_DIR="$TD"\nSTAMP=t\nN=4\n'
            f'C8_PORTS=({" ".join(map(str, ports))})\nWAITS=({" ".join(map(str, waits))})\n'
            'C8_LOGS=(); for ((i = 0; i < C8_K; i++)); do C8_LOGS[$i]="$TD/server_s$i.log"; done\n'
            'C8_TIMES="$TD/times.json"\n'
            + FUNCS
            + 'c8_server_cmd() { C8_CMD=(python3 "$TD/server.py" "${C8_PORTS[$1]}" "${WAITS[$1]}"); }\n'
            'trap \'for p in "${C8_PIDS[@]}"; do kill "$p" 2>/dev/null || true; done\' EXIT\n'
        )
        return bash(head + start + "c8_write_times\necho STARTED\n", td)

    def test_every_server_starts_in_its_group_with_its_oom_score_and_the_times_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            res = self.start_frame(td, [0.2, 1.5, 0.6])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("STARTED", res.stdout)
            for i in range(3):
                self.assertIn(f"Server s{i} is ready (", res.stdout)
            joined = sorted(ln.split()[1] for ln in (td / "joined").read_text().splitlines())
            self.assertEqual(joined, ["server/s0", "server/s1", "server/s2"])
            # Each shell wrote -900 into its own oom_score_adj and then became the server, with the same id.
            pids_of_shells = sorted(ln.split()[0] for ln in (td / "joined").read_text().splitlines())
            oom = sorted(p.name for p in td.glob("tee_proc_*_oom_score_adj"))
            self.assertEqual(oom, sorted(f"tee_proc_{p}_oom_score_adj" for p in pids_of_shells))
            for p in td.glob("tee_proc_*_oom_score_adj"):
                self.assertEqual(p.read_text(), "-900\n")
            times = json.loads((td / "times.json").read_text())
            self.assertEqual(list(times), ["start_s", "ready_s", "stop_s", "empty_s"])
            self.assertEqual(len(times["ready_s"]), 3)
            self.assertGreaterEqual(times["ready_s"][1], 1.5)
            self.assertGreaterEqual(times["start_s"], times["ready_s"][1])
            self.assertEqual((times["stop_s"], times["empty_s"]), (None, None))
            self.assertRegex((td / "times.json").read_text(), r'^\{"start_s": \d+\.\d, "ready_s": \[\d+\.\d, ')

    def test_a_server_that_ends_before_its_ready_line_ends_the_cell_with_exit_1(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            res = self.start_frame(Path(d), [0.2, -1])
            self.assertEqual(res.returncode, 1, res.stdout)
            self.assertIn("Server s1 ended. Last lines of its log:", res.stderr)
            self.assertIn("stand-in server: it ends at once", res.stderr)
            self.assertNotIn("STARTED", res.stdout)

    def test_the_times_file_has_one_decimal_place(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            script = (FUNCS + 'C8_K=2\nC8_TIMES="$TD/t.json"\nC8_LAUNCH=(100.0 100.5)\nC8_READY=(110.26 130.0)\n'
                      'C8_STOP_S=12.3\nC8_EMPTY_S=4.0\nc8_write_times\n')
            res = bash(script, td)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual((td / "t.json").read_text(),
                             '{"start_s": 30.0, "ready_s": [10.3, 29.5], "stop_s": 12.3, "empty_s": 4.0}\n')

    def stop_frame(self, td: Path, procs: str, fast: bool = False) -> subprocess.CompletedProcess:
        funcs = FUNCS.replace("SECONDS + 120", "SECONDS + 1").replace("until + 30", "until + 1") if fast else FUNCS
        cg = td / "cg"
        for i in range(2):
            (cg / "server" / f"s{i}").mkdir(parents=True)
            (cg / "server" / f"s{i}" / "cgroup.procs").write_text(procs, encoding="utf-8")
        head = ('sudo() { if [[ "$1" == tee ]]; then cat > "$2"; else "$@"; fi; }\n'
                f'CG="{cg}"\nC8_K=2\nsleep 30 & a=$!\nsleep 30 & b=$!\nC8_PIDS=($a $b)\n')
        tail = 'c8_stop_servers\necho "stop_s=$C8_STOP_S"\nif kill -0 $a 2>/dev/null || kill -0 $b 2>/dev/null; then echo alive; fi\n'
        empty_later = (f'( sleep 1; : > "{cg}/server/s0/cgroup.procs"; : > "{cg}/server/s1/cgroup.procs" ) &\n'
                       if procs and not fast else "")
        return bash(head + funcs + empty_later + tail, td)

    def test_the_stop_sends_term_and_waits_until_every_server_group_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            res = self.stop_frame(Path(d), "")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertRegex(res.stdout, r"^stop_s=0\.\d\n$")  # both TERMed, both groups empty: no wait
        with tempfile.TemporaryDirectory() as d:
            res = self.stop_frame(Path(d), "12345\n")
            self.assertEqual(res.returncode, 0, res.stderr)
            stop_s = float(re.search(r"stop_s=(\d+\.\d)", res.stdout).group(1))
            self.assertGreaterEqual(stop_s, 0.9)
            self.assertNotIn("alive", res.stdout)
            self.assertFalse((Path(d) / "cg" / "server" / "cgroup.kill").exists())

    def test_a_server_that_does_not_end_gets_the_group_kill_and_then_the_cell_stops(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            res = self.stop_frame(Path(d), "12345\n", fast=True)
            self.assertEqual(res.returncode, 1, res.stdout)
            self.assertIn("ends by cgroup.kill", res.stderr)
            self.assertIn("is still running 30 s after the cgroup.kill", res.stderr)
            self.assertEqual((Path(d) / "cg" / "server" / "cgroup.kill").read_text(), "1\n")

    def test_the_clean_up_removes_each_servers_phase_files_and_kv_folder_and_nothing_else(self) -> None:
        body = TEXT[TEXT.index("remove_this_size() {"):TEXT.index("cleanup() {")]
        for c8 in ("1", ""):
            with self.subTest(c8=c8), tempfile.TemporaryDirectory() as d:
                td = Path(d)
                shm, kv = td / "shm", td / "kv"
                shm.mkdir()
                names = ["coloc_phase_table_s0.shm", "coloc_agent_phases_s0.json", "coloc_phase_table_s1.shm",
                         "coloc_agent_phases_s1.json", "coloc_phase_table_s2.shm", "coloc_phase_table.shm",
                         "vllm_offload_1.mmap.0"]
                for name in names:
                    (shm / name).write_text("x", encoding="utf-8")
                for i in range(2):
                    (kv / f"s{i}" / "blocks").mkdir(parents=True)
                    (kv / f"s{i}" / "blocks" / "b1.bin").write_text("x", encoding="utf-8")
                head = ('sudo() { "$@"; }\nPARENT_MADE=0\n' f'KV_DIR="{kv}"\n'
                        + (f'C8=1\nC8_K=2\nC8_SHMS=("{shm}/coloc_phase_table_s0.shm" "{shm}/coloc_phase_table_s1.shm")\n'
                           if c8 else ""))
                res = bash(head + body.replace("/dev/shm/", f"{shm}/") + "remove_this_size\n", td)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(tree(kv), [])
                left = sorted(p.name for p in shm.iterdir())
                want = ["coloc_phase_table.shm", "coloc_phase_table_s2.shm"] if c8 else sorted(names[:-1])
                self.assertEqual(left, want)

    def test_the_clean_start_and_the_end_in_the_order_of_a_cell(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            out = lane(c_env(), Path(d)).stdout
        steps = ["rm -f /dev/shm/coloc_phase_table_s0.shm", "mkdir -p /mnt/nvme/coloc/kvcache/s0",
                 "sudo mkdir /sys/fs/cgroup/copack_colo\n", "--- server s0:", "--- server s7:", "DRY wait: up to 900 s",
                 "benchmarks.fc_host_guard server-check", "DRY the harness runs", "touch ", "DRY check: each server",
                 "DRY stop: kill -TERM", "rm -rf /mnt/nvme/coloc/kvcache/s0/*", "rm -rf /mnt/nvme/coloc/kvcache/s7/*",
                 "benchmarks.fc_host_guard cleanup", "remove_parent", "sudo rm -f /dev/shm/vllm_offload_",
                 "rm -rf /mnt/nvme/coloc/kvcache/*", "rm -f /dev/shm/coloc_phase_table_s0.shm", "sudo fstrim /mnt/nvme",
                 "stop_s and empty_s go to"]
        at, pos = 0, []
        for step in steps:
            at = out.index(step, at)
            pos.append(at)
        self.assertEqual(pos, sorted(pos))
        # The part before the C block empties the KV folder and the old phase files, and part 1 checks for leftovers.
        code_c = CODE.index('if [[ "$C8" == "1" ]]; then\n  N="$N_LIST"')
        for word in ('rm -rf "${KV_DIR:?}"/* 2>/dev/null || true\nfi', "compgen -G '/dev/shm/vllm_offload_*.mmap*'",
                     'find "$KV_DIR" -mindepth 1 -type f', 'if [[ -d "$CG" ]]; then', '"${GUARD[@]}" host-check',
                     "trap cleanup EXIT"):
            self.assertLess(CODE.index(word), code_c, word)
        real = CODE[code_c:]
        steps = ['sudo rm -f "${C8_PHASE_FILES[@]}"\n  mkdir -p "${C8_KV_DIRS[@]}"', '\n  sudo mkdir "${CG}"',
                 'join_group "server/s$i"', "c8_alive \"after the ready lines\"", "e1_drop_cache\n  c8_write_times",
                 'run_in_driver "${HARNESS[@]}" --n-list "$N_LIST" &', 'c8_alive "after the fleet"', "c8_stop_servers",
                 'rm -rf "${C8_KV_DIRS[$i]:?}"/*', "remove_this_size ||", "if ! e1_discard; then",
                 'c8_write_times\n  echo "=== Rows',
                 'exit "$HARNESS_RC"']
        at = [real.index(s) for s in steps]
        self.assertEqual(at, sorted(at), steps)


# Calls of the lane with no C cell: the name of the stored print, the switches and the fleet sizes. The first two
# are the pathfinder's own cell, the others are cells of E1.
E1_SWITCHES = {"COPACK_E1": "1", "COPACK_HARNESS": "replay", "COPACK_SCHED": "fcfs", "COPACK_MODE": "delta",
               "COPACK_IO_GATE": "0", "COPACK_KV_GC": "off", "COPACK_EVICT": "lru", "COPACK_VERDICT": "0",
               "COPACK_KV_CACHE_MEMORY": "4305704714", "COPACK_REAL_AGENTS": "48", "COPACK_FLEET_FILE": "x/f.json",
               "COPACK_SB_CAP_MB": "5120", "COPACK_SERVER_MAX_MB": "9096", "COPACK_RUN_TAG": "t1"}
NO_C_CASES = [
    ("pathfinder_two_sizes", {"COPACK_RUN_TAG": "fixed"}, "8,32"),
    ("pathfinder_one_size", {"COPACK_RUN_TAG": "t"}, "2"),
    ("e1_lru", E1_SWITCHES, "672"),
    ("e1_phase", {**E1_SWITCHES, "COPACK_EVICT": "phase"}, "64"),
    ("e1_no_real_session", {**E1_SWITCHES, "COPACK_REAL_AGENTS": "0"}, "16"),
    ("e1_checks_only", {**E1_SWITCHES, "COPACK_CHECKS_ONLY": "1"}, "128"),
]
CWD_MARK = "FOLDER_OF_THE_CALL"


def no_c_variants() -> list:
    """What a call with no C cell can still carry: nothing, COPACK_C=0, the other C switches, or both."""
    c_only = {k: v for k, v in c_env().items() if k.startswith("COPACK_C_") or k == "COPACK_HOLD_RELOAD_S_PER_BLOCK"}
    return [{}, {"COPACK_C": "0"}, c_only, {**c_only, "COPACK_C": "0"}]


def print_of(env: dict, n: str) -> tuple:
    """One print of the lane in a new empty folder: the exit code, stdout with the folder's path as CWD_MARK, stderr."""
    with tempfile.TemporaryDirectory() as d:
        res = lane(env, Path(d), n=n)
        return res.returncode, res.stdout.replace(str(Path(d).resolve()), CWD_MARK), res.stderr


class TestE1Unchanged(unittest.TestCase):
    """Without COPACK_C, or with 0, the lane prints what a lane with no C cell prints, whatever the other C switches say.

    tests/data/c8_lane/print_<case>.txt holds the print of a lane with no C cell for each case.
    """

    def test_a_call_with_no_c_cell_prints_the_stored_print(self) -> None:
        for name, env, n in NO_C_CASES:
            want = (DATA / f"print_{name}.txt").read_text(encoding="utf-8")
            self.assertIn("DRY RUN of the pathfinder", want)
            for more in no_c_variants():
                with self.subTest(case=name, more=sorted(more)):
                    code, out, err = print_of({**env, **more}, n)
                    self.assertEqual((code, err), (0, ""))
                    self.assertEqual(out, want)


if __name__ == "__main__":
    unittest.main()
