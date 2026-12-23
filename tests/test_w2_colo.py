"""The gate's numbers, the one-host run script on one lane, and its choices on the host.

No test starts a VM, a server or a cgroup write. The lane script runs in its
dry run only, or single blocks of it run on files of the test. The one-host
script runs with a stand-in lane that writes the files of a real lane.
"""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from copack_agents.io_gate import COLOC_IO_GATE_MAGIC, GateReader, GateShareSampler, NVMeIOGate

from test_harness_fc_support import short_tmpdir

REPO = Path(__file__).resolve().parents[1]
PATHFINDER = REPO / "scripts" / "run_fc_colo_pathfinder.sh"
ONE_HOST = REPO / "scripts" / "run_one_host.py"
GIB = 1024 ** 3
L4_KV = 4305704714
# The L4's own log line (bench/gpuq/raw/l4/warm7_server.log) and the line of the larger GPU at 0.86.
L4_LINE = "(EngineCore pid=5800) INFO 12-19 02:38:32 [gpu_worker.py:866] Available KV cache memory: 4.01 GiB\n"
BIG_LINE = "(EngineCore pid=4846) INFO 12-19 03:40:06 [gpu_worker.py:866] Available KV cache memory: 11.98 GiB\n"


def load_one_host():
    spec = importlib.util.spec_from_file_location("run_one_host", ONE_HOST)
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_one_host"] = module
    spec.loader.exec_module(module)
    return module


oh = load_one_host()


def code_of(path: Path) -> str:
    """A script without its comment lines."""
    return "\n".join(line for line in path.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#"))


def block(text: str, first: str, last: str) -> str:
    start = text.rindex("\n", 0, text.index(first)) + 1
    end = text.index("\n", text.index(last, start) + len(last) - 1) + 1
    return text[start:end]


def run_bash(script: str, **variables: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", "set -euo pipefail\n" + script], capture_output=True, text=True,
                          check=False, env={**os.environ, **variables})


def tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


# The stand-in lane: it takes the arguments and the switches of the pathfinder, logs each call,
# and writes the files that a real lane leaves. A scenario file changes the row of the calls it names.
LANE_PY = r'''
import csv, json, os, sys
root = os.environ["STANDIN_ROOT"]
env = {k: v for k, v in os.environ.items() if k.startswith("COPACK_")}
with open(os.path.join(root, "calls.jsonl"), "a") as f:
    f.write(json.dumps({"args": sys.argv[1:], "env": env}) + "\n")
if env.get("COPACK_CHECKS_ONLY") == "1":
    if os.path.exists(os.path.join(root, "leftover")):
        print("The parent cgroup copack_colo exists already. Stopping.")
        sys.exit(1)
    bad = os.environ.get("STANDIN_BAD", "")
    if bad and bad in env.get("COPACK_HARNESS_EXTRA", "") + " " + env.get("COPACK_FLEET_FILE", ""):
        print(f"The harness's checks refuse {bad}. Stopping.")
        sys.exit(1)
    sys.exit(0)
if env.get("COPACK_PRINT_ONLY") == "1":
    print("DRY stand-in lane")
    sys.exit(0)
runtime, n = sys.argv[1], int(sys.argv[2])
tag, exp = env["COPACK_RUN_TAG"], env["COPACK_EXPERIMENT_ID"]
row = {"n_agents": n, "turns_per_agent": 3, "completed_turns": 3 * n, "verified_agents": n, "errors": 0,
       "oom_kills": 0, "freeze_rollbacks": 0, "makespan_s": 100.0, "ttft_p50_ms": 300.0, "ttft_p95_ms": 900.0,
       "sb_ram_peak_mb": 9000.0, "end_cause": "target_reached"}
prefix = "real_agent_fc_pathfinder"
if env.get("COPACK_HARNESS") == "replay":
    # A row of the fleet harness: no turns_per_agent, and every planned call of the fleet file answered.
    prefix = "fleet_fc_lane"
    del row["turns_per_agent"]
    row.update({"admit_waits": 0, "open_turns": "", "unstarted_turns": "", "sandbox_mode": "",
                "cell_extra": '{"a": 1, "b": 2}'})
    if env.get("COPACK_FC_CONFIG"):
        row["sandbox_mode"] = json.load(open(env["COPACK_FC_CONFIG"])).get("sandbox_mode", "")
    if env.get("COPACK_FLEET_FILE"):
        # As the fleet harness: every call answered, and a sandbox verified for each agent that has a tool.
        import hashlib
        row["workload_sha"] = hashlib.sha256(open(env["COPACK_FLEET_FILE"], "rb").read()).hexdigest()[:16]
        fleet_agents = json.load(open(env["COPACK_FLEET_FILE"]))["agents"]
        row["completed_turns"] = sum(len(a["calls"]) for a in fleet_agents)
        row["verified_agents"] = sum(1 for a in fleet_agents if any(c.get("tool") for c in a["calls"]))
code, write_row = 0, True
scenario = {}
if os.path.exists(os.path.join(root, "scenario.json")):
    scenario = json.load(open(os.path.join(root, "scenario.json")))
nap = 0.0
for key, change in scenario.items():
    if tag.endswith(key):
        change = dict(change)
        code = change.pop("exit", 0)
        write_row = change.pop("row", True)
        nap = change.pop("sleep", 0.0)
        rates = change.pop("rates", None)
        if rates is not None:
            # The fleet has started, and the server's log has its rate lines, as vLLM writes them.
            raw_now = os.path.join(env["COPACK_RAW_DIR"], "runs", exp)
            os.makedirs(raw_now, exist_ok=True)
            with open(os.path.join(raw_now, f"vllm_fc_pathfinder_{tag}_n{n}.log"), "w") as f:
                for rate in rates:
                    f.write(f"(APIServer pid=1) INFO [loggers.py:347] Engine 000: Avg prompt throughput: 5000.0 "
                            f"tokens/s, Avg generation throughput: {rate} tokens/s, Running: 9 reqs, Waiting: 5 reqs\n")
            open(os.path.join(raw_now, f"fleet_{tag}_n{n}.start"), "w").close()
        row.update(change)
if nap:
    # A fleet that takes time. On TERM the lane does its clean-up, says so in a file, and ends with 143.
    import signal, time
    def on_term(*_):
        time.sleep(0.3)
        open(os.path.join(root, f"cleaned_{tag}"), "w").close()
        sys.exit(143)
    signal.signal(signal.SIGTERM, on_term)
    open(os.path.join(root, f"started_{tag}"), "w").close()
    time.sleep(nap)
raw = os.path.join(env["COPACK_RAW_DIR"], "runs", exp)
out = os.path.join(os.environ["STANDIN_RESULTS"], exp)
os.makedirs(raw, exist_ok=True)
os.makedirs(out, exist_ok=True)
if write_row:
    with open(os.path.join(out, f"{prefix}_{runtime}_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    for name in ("start", "stop"):
        open(os.path.join(raw, f"fleet_{tag}_n{n}.{name}"), "w").close()
    with open(os.path.join(raw, f"kv_memory_{tag}_n{n}.txt"), "w") as f:
        f.write("4.01\n")
    gate = os.environ.get("STANDIN_GATE_JSON")
    if gate:
        with open(os.path.join(raw, f"gate_{tag}_n{n}.json"), "w") as f:
            f.write(open(gate).read())
    if env.get("COPACK_ACCESS_LOG"):
        open(env["COPACK_ACCESS_LOG"], "w").close()
sys.exit(code)
'''

# The stand-in of analysis/kv_working_set.py: a working set of 10 GiB, and the tier by the plan's rule.
# The script loads the file and calls `summary`, as with the real tool.
TOOL_PY = r'''
def summary(lines, gpu_bytes=0, tier_sizes=(), kv_tier_bytes=0):
    ws = 10 * 1024 ** 3
    rest = max(0, ws - gpu_bytes)
    tier = min(12 * 1024 ** 3, max(3 * 1024 ** 3 // 2, rest // 2)) + TIER_OFFSET
    return {"working_set_bytes": ws, "gpu_bytes": gpu_bytes, "cpu_tier_bytes": tier, "cpu_tier_binds": tier < rest}
'''


class Host:
    """A folder with a stand-in lane and a stand-in working-set tool, and the arguments that point at them."""

    def __init__(self, td: Path, tier_offset: int = 0) -> None:
        self.td = td
        self.lane = td / "kit" / "lane.sh"
        self.lane.parent.mkdir()
        (td / "kit" / "lane.py").write_text(LANE_PY, encoding="utf-8")
        self.lane.write_text(f'exec "{sys.executable}" "{td / "kit" / "lane.py"}" "$@"\n', encoding="utf-8")
        self.tool = td / "kit" / "kv_working_set.py"
        self.tool.write_text(TOOL_PY.replace("TIER_OFFSET", str(tier_offset)), encoding="utf-8")
        self.results, self.raw = td / "results", td / "raw"
        self.env = {"STANDIN_ROOT": str(td / "kit"), "STANDIN_RESULTS": str(self.results)}

    def argv(self, *more: str) -> list[str]:
        return ["--harness", "real", "--pathfinder", str(self.lane), "--working-set-tool", str(self.tool), "--results-dir",
                str(self.results), "--raw-dir", str(self.raw), "--instance-type", "g7.metal",
                "--drive-mount", str(self.td / "no-such-mount"), *more]

    def main(self, *more: str, **env: str) -> tuple[int, str]:
        out = io.StringIO()
        with mock.patch.dict(os.environ, {**self.env, **env}), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            code = oh.main(self.argv(*more))
        return code, out.getvalue()

    def calls(self) -> list[dict]:
        path = self.td / "kit" / "calls.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def runs(self) -> list[str]:
        """The run tags of the calls that were no check, without the time stamp."""
        return [c["env"]["COPACK_RUN_TAG"].split("_", 2)[2] for c in self.calls()
                if c["env"].get("COPACK_CHECKS_ONLY") != "1"]

    def scenario(self, **changes: dict) -> None:
        (self.td / "kit" / "scenario.json").write_text(json.dumps(changes), encoding="utf-8")

    def rows(self, experiment_id: str, kind: str, left_out: bool = False) -> list[dict]:
        """The rows of the runs. With `left_out`: the rows of what did not run, each with its reason."""
        files = sorted((self.results / experiment_id).glob(f"one_host_{kind}_*.csv"))
        if not files:
            return []
        with files[0].open(newline="", encoding="utf-8") as f:
            return [r for r in csv.DictReader(f) if bool(r["not_run_because"]) == left_out]


class FakeGate:
    """A stand-in gate with a clock: the test says when it is closed."""

    def __init__(self) -> None:
        self.now = 1_000_000_000
        self.active = 0
        self.magic_ok = 1
        self.last_kv_ns = 0

    def close_for(self, sampler: GateShareSampler, closed_ms: int, open_ms: int, step_ms: int = 1) -> None:
        for active, span in ((1, closed_ms), (0, open_ms)):
            self.active = active
            if active:
                self.last_kv_ns = self.now
            for _ in range(span // step_ms):
                sampler.sample()
                self.now += step_ms * 1_000_000

    def stats(self) -> dict:
        return {"magic_ok": self.magic_ok, "version": 2, "active_kv_reads": self.active, "total_kv_reads": 7,
                "total_yields": 3, "last_kv_ns": self.last_kv_ns}


class TestGateNumbers(unittest.TestCase):
    """A stand-in gate that closes for a known share gives that share in the row."""

    def test_a_gate_closed_for_a_known_share_gives_that_share(self) -> None:
        for closed, opened, step, want in ((30, 70, 1, 30.0), (30, 70, 5, 30.0), (0, 100, 1, 0.0), (100, 0, 1, 100.0),
                                           (1, 3, 1, 25.0)):
            gate = FakeGate()
            sampler = GateShareSampler(gate.stats, clock_ns=lambda: gate.now)
            for _ in range(10):
                gate.close_for(sampler, closed, opened, step)
            gate.active = 0
            sampler.sample()  # the last state counts up to this sample
            got = sampler.numbers()
            self.assertEqual(got["gate_closed_share_pct"], want, (closed, opened, step))
            self.assertEqual(got["gate_longest_closed_ms"], float(closed if opened else 10 * closed))
            self.assertEqual((got["gate_kv_reads"], got["gate_yields"]), (7, 3))
        # An uneven sample period does not move the share: the state counts for the time to the next sample.
        gate = FakeGate()
        sampler = GateShareSampler(gate.stats, clock_ns=lambda: gate.now)
        for active, span_ms in ((1, 7), (0, 2), (1, 23), (0, 68)):
            gate.active, gate.last_kv_ns = active, gate.now
            sampler.sample()
            gate.now += span_ms * 1_000_000
        sampler.sample()
        self.assertEqual(sampler.numbers()["gate_closed_share_pct"], 30.0)

    def test_no_time_no_number_and_a_stale_or_foreign_counter_is_not_closed(self) -> None:
        gate = FakeGate()
        sampler = GateShareSampler(gate.stats, clock_ns=lambda: gate.now)
        self.assertEqual(sampler.numbers()["gate_closed_share_pct"], "")  # no number is not 0%
        sampler.sample()
        self.assertEqual(sampler.numbers()["gate_closed_share_pct"], "")
        # A counter that a killed holder left: above 0, and its last read is older than the stale limit.
        gate.active, gate.last_kv_ns = 1, gate.now
        gate.now += 121 * 1_000_000_000
        self.assertFalse(sampler.sample())
        gate.last_kv_ns = gate.now
        self.assertTrue(sampler.sample())
        gate.magic_ok = 0  # not a gate file
        self.assertFalse(sampler.sample())

    def test_the_reader_writes_nothing_and_makes_nothing(self) -> None:
        with short_tmpdir() as td:
            with self.assertRaises(OSError):
                GateReader(td / "none.shm")
            self.assertEqual(tree(td), [])
            (td / "short.shm").write_bytes(b"x" * 8)
            with self.assertRaises(ValueError):
                GateReader(td / "short.shm")
            with NVMeIOGate(td / "g.shm") as gate:
                gate.enter_kv_read()
                before = (td / "g.shm").read_bytes()
                reader = GateReader(td / "g.shm")
                self.assertEqual(reader.stats(), gate.stats())
                self.assertEqual(reader.stats()["active_kv_reads"], 1)
                with self.assertRaises(TypeError):
                    reader._mm[0:1] = b"\x00"  # the map is read-only
                reader.close()
                self.assertEqual((td / "g.shm").read_bytes(), before)
            self.assertIsNone(reader._mm)
            self.assertEqual(COLOC_IO_GATE_MAGIC, 0x434F4C4F43494F32)

    def test_the_share_of_a_real_gate_file_reaches_the_row_of_the_cell(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            gate_json, stop = td / "gate.json", td / "stop"
            ended = threading.Event()
            with NVMeIOGate(td / "g.shm") as gate:
                def holder() -> None:  # closed for 60 ms of each 200 ms: 30%
                    while not ended.is_set():
                        gate.enter_kv_read()
                        time.sleep(0.06)
                        gate.exit_kv_read()
                        time.sleep(0.14)

                thread = threading.Thread(target=holder)
                thread.start()
                try:
                    sampler = subprocess.Popen(
                        [sys.executable, "-m", "copack_agents.io_gate", "sample", "--path", str(td / "g.shm"),
                         "--out", str(gate_json), "--stop-file", str(stop)],
                        cwd=REPO, stdout=subprocess.PIPE, text=True)
                    time.sleep(2.4)
                    stop.write_text("", encoding="utf-8")
                    out, _ = sampler.communicate(timeout=30)
                finally:
                    ended.set()
                    thread.join()
                self.assertEqual(sampler.returncode, 0, out)
                self.assertEqual(gate.stats()["total_yields"], 0)  # the sampler is no yielder
            numbers = json.loads(gate_json.read_text(encoding="utf-8"))
            self.assertGreater(numbers["gate_samples"], 200)
            self.assertAlmostEqual(numbers["gate_closed_share_pct"], 30.0, delta=8.0)
            # One closed time is 60 ms. On a busy machine the holder's sleep runs long, so only the lower side is fixed.
            self.assertGreater(numbers["gate_longest_closed_ms"], 30.0)
            self.assertLess(numbers["gate_longest_closed_ms"], 2400.0)
            # The lane leaves that file beside the row, and the one-host row of the cell copies it.
            code, text = host.main("--seeds", "42", "--no-ladder", "--skip-cells",
                                   "A,D,I,C_tight,C_tight_reserve_off", STANDIN_GATE_JSON=str(gate_json))
            self.assertEqual(code, 0, text)
            rows = host.rows("E21", "rows")
            self.assertEqual([r["cell"] for r in rows], ["J", "C"])
            for row in rows:
                self.assertEqual(float(row["gate_closed_share_pct"]), numbers["gate_closed_share_pct"])
                self.assertEqual(int(row["gate_samples"]), numbers["gate_samples"])


class TestDryRun(unittest.TestCase):
    """The dry run prints every cgroup write, command and computed value, and starts nothing."""

    MADE_UP = (
        "seed,cell,sb_ram_peak_mb,kv_working_set_bytes,ttft_p95_ms,drive_util_mean_pct,end_cause,n_agents,"
        "turns_per_agent,completed_turns,verified_agents,oom_kills,freeze_rollbacks\n"
        "42,L1,,,,,target_reached,2,3,6,2,0,0\n"
        "42,J,9000,10737418240,,,target_reached,48,3,144,48,0,0\n"
        "43,J,4000,6442450944,,,target_reached,48,3,144,48,0,0\n"
        "44,J,7000,5368709120,,,target_reached,48,3,144,48,0,0\n"
        + "".join(f"{s},C,,,900,12.0,target_reached,48,3,144,48,0,0\n{s},D,,,{d},{u},target_reached,48,3,144,48,0,0\n"
                  for s, d, u in ((42, 950, 20.0), (43, 990, 21.0), (44, 880, 22.0), (45, 910, 23.0), (46, 905, 24.0)))
    )

    def dry(self, td: Path, made_up: str, *more: str) -> subprocess.CompletedProcess:
        """The dry run as its own process, with stand-ins on the path that say when a step starts."""
        bin_dir = td / "bin"
        bin_dir.mkdir(exist_ok=True)
        for name in ("sudo", "vllm", "curl", "nvidia-smi", "pgrep", "firecracker", "mkdir", "touch", "tee", "rm"):
            stub = bin_dir / name
            stub.write_text(f'#!/bin/sh\necho {name} >> "{td}/started.txt"\n', encoding="utf-8")
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
        (td / "made-up.csv").write_text(made_up, encoding="utf-8")
        path = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
        for name in ("sudo", "vllm", "mkdir", "rm"):  # the stand-ins are the programs that a step would find
            self.assertEqual(shutil.which(name, path=path), str(bin_dir / name))
        return subprocess.run(
            [sys.executable, str(ONE_HOST), "--dry-run", "--made-up-rows", str(td / "made-up.csv"),
             *(() if "--harness" in more else ("--harness", "real")), "--pathfinder", str(PATHFINDER), "--results-dir", str(td / "results"), "--raw-dir", str(td / "raw"),
             "--instance-type", "g7.metal", *more],
            cwd=td, capture_output=True, text=True, check=False, env={**os.environ, "PATH": path})

    def test_dry_run_prints_every_write_command_and_value_and_starts_nothing(self) -> None:
        with short_tmpdir() as td:
            res = self.dry(td, self.MADE_UP, "--seeds", "42-46", "--cell-args", "D=--gate-off")
            text = res.stdout
            self.assertEqual(res.returncode, 0, res.stderr + text[-2000:])
            # It started nothing and made nothing: no stand-in ran, and the folder holds the test's files only.
            self.assertFalse((td / "started.txt").exists())
            self.assertEqual([p for p in tree(td) if not p.startswith("bin")], ["made-up.csv"])
            self.assertIn("DRY RUN END of the one-host script: nothing was made, started, stopped or removed.", text)

            # The budgets from cell J: 3 GiB or half of the peak, and 20% of the peak.
            self.assertIn("COMPUTED seed 42: J's peak 9000 MiB -> sandbox budget 3072 MiB (3 GiB (J's peak is 6 GiB "
                          "or more)), tight budget 1800 MiB (20% of J's peak)", text)
            self.assertIn("COMPUTED seed 43: J's peak 4000 MiB -> sandbox budget 2000 MiB (half of J's peak (the peak "
                          "is below 6 GiB)), tight budget 800 MiB", text)
            # The CPU tier from J's working set: half of what the GPU does not hold, between 1.5 and 12 GiB.
            self.assertIn(f"COMPUTED seed 42: J's working set 10737418240 bytes, the GPU holds {L4_KV} bytes -> CPU "
                          "tier 3215856763 bytes", text)
            self.assertIn("COMPUTED seed 43: J's working set 6442450944 bytes", text)
            self.assertIn("-> CPU tier 1610612736 bytes (1.50 GiB)", text)
            self.assertIn("COMPUTED seed 44: THE TIER DOES NOT BIND.", text)
            self.assertEqual(text.count("THE TIER DOES NOT BIND"), 1)
            self.assertIn("no made-up row of cell J for seed 45", text)
            # The trigger of E-COLO-2, and the ladder's checks.
            self.assertIn("COMPUTED trigger of E-COLO-2: FIRES (drive above 50% in cell D of seeds []; p95 time to "
                          "first token of D above C's in seeds [42, 43, 45, 46], needed 4; 5 of 5 seeds have both "
                          "cells)", text)
            self.assertIn("LADDER: a ramp. A step holds its fleet when its row has end_cause target_reached, every "
                          "turn answered, every agent verified, 0 OOM kills, 0 rollbacks", text)
            self.assertIn("CHECK L1 on the made-up row: held its fleet", text)
            for name, agents, reserve in oh.LADDER:
                self.assertIn(f"=== LADDER {name}: {agents} agents, admission reserve {'on' if reserve else 'off'} ===",
                              text)
            self.assertEqual([(n, a, r) for n, a, r in oh.LADDER],
                             [("L1", 2, 1), ("L2", 8, 1), ("L3", 8, 1), ("L4", 8, 0), ("L5", 32, 1), ("L6", 32, 0)])

            # Every call of the lane with its switches, and under it the lane's own cgroup writes and commands.
            calls = text.count("  command:  bash ")
            self.assertEqual(calls, 6 + 3 * 7 + 2)  # ladder; J and 6 cells for 3 seeds (K2 has no probe line); J alone
            self.assertEqual(text.count("DRY cgroup write: +memory > /sys/fs/cgroup/cgroup.subtree_control"), calls)
            self.assertEqual(text.count("DRY cgroup write: +memory > /sys/fs/cgroup/copack_colo/cgroup.subtree_control"),
                             calls)
            self.assertEqual(text.count("DRY cgroup write: <pid of the server's shell> > "
                                        "/sys/fs/cgroup/copack_colo/llm/cgroup.procs"), calls)
            self.assertEqual(text.count("DRY command: sudo mkdir /sys/fs/cgroup/copack_colo\n"), calls)
            self.assertEqual(text.count("DRY command: vllm serve "), calls)
            self.assertEqual(text.count(f"--max-model-len 28672 --kv-cache-memory={L4_KV} --scheduling-policy"), calls)
            self.assertNotIn("--gpu-memory-utilization", text)
            self.assertEqual(text.count("-m benchmarks.real_agent_stress"), 2 * calls)  # its checks and its fleet
            self.assertEqual(text.count("-m copack_agents.io_gate sample"), calls)
            self.assertNotIn("THE LANE REFUSES", text)
            # The computed values reach the switches of the cells.
            j, c, tight = (self.call(text, f"=== SEED 42 CELL {n}" if n != "J" else "=== SEED 42: cell J first")
                           for n in ("J", "C", "C_tight"))
            self.assertIn(f"COPACK_SB_CAP_MB={oh.J_CAP_MB} ", j)
            self.assertIn(f"COPACK_CPU_KV_BYTES={24 * GIB} ", j)
            self.assertIn("COPACK_ACCESS_LOG=", j)
            self.assertIn("overlay_all_in_dram.json", j)
            self.assertIn("COPACK_SB_CAP_MB=3072 ", c)
            self.assertIn("COPACK_CPU_KV_BYTES=3215856763 ", c)
            self.assertIn("COPACK_EVICT=phase_eta_v1 ", c)
            self.assertNotIn("COPACK_ACCESS_LOG", c)
            self.assertIn("COPACK_SB_CAP_MB=1800 ", tight)
            self.assertIn("--sandbox-ram-mb 1800 ", tight)
            self.assertIn("COPACK_EVICT=lru ", self.call(text, "=== SEED 42 CELL I"))
            self.assertIn("overlay_reserve_off.json", self.call(text, "=== SEED 42 CELL C_tight_reserve_off"))
            self.assertIn("COPACK_HARNESS_EXTRA=--gate-off ", self.call(text, "=== SEED 42 CELL D"))
            self.assertIn("NOT RUN: the probe's line", self.call(text, "=== SEED 42 CELL K2"))
            # A check that a real run would fail is said, not hidden: the analysis tool is not in the test's folder.
            self.assertIn("CHECK THAT A REAL RUN WOULD FAIL: the working-set tool analysis/kv_working_set.py is "
                          "missing", text)

    @staticmethod
    def call(text: str, heading: str) -> str:
        start = text.index(heading)
        end = text.find("\n===", start + 1)
        return text[start: end if end > 0 else len(text)]

    def test_dry_run_says_which_cells_cannot_run_and_where_the_ladder_stops(self) -> None:
        with short_tmpdir() as td:
            res = self.dry(td, self.MADE_UP, "--seeds", "42")
            self.assertIn("NOT RUNNABLE YET: the cell needs a harness option that turns the gate off", res.stdout)
            self.assertIn("CHECK THAT A REAL RUN WOULD FAIL: cell D needs", res.stdout)
            # A made-up row of a ladder step that did not hold its fleet stops the dry run's ladder there.
            bad = self.MADE_UP.replace("42,L1,,,,,target_reached,2,3,6,2,0,0", "42,L1,,,,,target_reached,2,3,5,2,0,0")
            res = self.dry(td, bad, "--seeds", "42")
            self.assertIn("CHECK L1 on the made-up row: did NOT hold its fleet: 5 turns answered of 2 x 3", res.stdout)
            self.assertIn("LADDER: stopped at L1. No later step and no measured cell runs.", res.stdout)
            self.assertNotIn("=== LADDER L2", res.stdout)
            self.assertNotIn("=== SEED", res.stdout)
            self.assertFalse((td / "started.txt").exists())

    def test_dry_run_prints_no_ladder_step_with_no_ladder(self) -> None:
        with short_tmpdir() as td:
            res = self.dry(td, self.MADE_UP, "--seeds", "42")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("=== LADDER L1:", res.stdout)
            res = self.dry(td, self.MADE_UP, "--seeds", "42", "--no-ladder")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertNotIn("=== LADDER", res.stdout)
            self.assertIn("=== SEED 42: cell J first ===", res.stdout)
            self.assertFalse((td / "started.txt").exists())

    def test_the_dry_block_of_the_lane_has_every_cgroup_write_of_the_real_lines(self) -> None:
        code = code_of(PATHFINDER)
        loop = code[code.index('for N in "${SIZES[@]}"; do'):]
        dry, real = loop[:loop.index("    continue\n")], loop[loop.index("    continue\n"):]
        self.assertEqual(real.count("| sudo tee "), 3)
        self.assertEqual(dry.count('echo "DRY cgroup write: '), 3)
        self.assertEqual(real.count('sudo mkdir "$CG'), dry.count('show sudo mkdir "$CG'))
        for word in ('server-check --pid', '"${HARNESS[@]}" --n-list "$N"', '"${GATE_SAMPLER[@]}" --out "$GATE_OUT"',
                     'touch "$FLEET_START"', 'touch "$FLEET_STOP"', 'cleanup --record "$RUN_RECORD"',
                     '"${SERVER_ARGS[@]}"'):
            self.assertIn(word, dry, word)
            self.assertIn(word, real + code[code.index("remove_this_size() {"):], word)
        # A dry run of the lane alone: it makes nothing, and it refuses a switch of the wrong form before any step.
        with short_tmpdir() as td:
            res = subprocess.run(["bash", str(PATHFINDER), "mock", "2,6"], cwd=td, capture_output=True, text=True,
                                 check=False, env={**os.environ, "COPACK_PRINT_ONLY": "1"})
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--gpu-memory-utilization 0.86 ", res.stdout)  # the default is as before
            self.assertIn("--evict auto_belady ", res.stdout)
            self.assertIn("fc_pathfinder_check", res.stdout)
            self.assertEqual(tree(td), [])
            for name, value in (("COPACK_SB_CAP_MB", "3g"), ("COPACK_CPU_KV_BYTES", "0"), ("COPACK_KV_CACHE_MEMORY", "4.01"),
                                ("COPACK_SCHED", "vft"), ("COPACK_RUN_TAG", "a/b"), ("COPACK_PRINT_ONLY", "yes"),
                                ("COPACK_EVICT", "lru;x"),
                                # The dry run with the checks prints the pathfinder's own cell: not with a cell's switch.
                                ("COPACK_DRY_RUN", "1")):
                res = subprocess.run(["bash", str(PATHFINDER), "mock", "2"], cwd=td, capture_output=True, text=True,
                                     check=False, env={**os.environ, "COPACK_PRINT_ONLY": "1", name: value})
                self.assertEqual(res.returncode, 2, f"{name}={value}: {res.stdout}")
                self.assertIn("COPACK_", res.stderr)


class TestLadder(unittest.TestCase):
    """The ladder is a ramp by the density rule."""

    GOOD = {"end_cause": "target_reached", "n_agents": "8", "turns_per_agent": "3", "completed_turns": "24",
            "verified_agents": "8", "oom_kills": "0", "freeze_rollbacks": "0"}

    def test_a_fleet_holds_only_with_every_turn_every_agent_and_no_kill(self) -> None:
        self.assertEqual(oh.held_fleet(self.GOOD, 8), (True, ""))
        for change, word in (
            ({"end_cause": "oom_kill"}, "end_cause oom_kill"), ({"end_cause": "step_timeout"}, "end_cause step_timeout"),
            ({"end_cause": ""}, "end_cause empty"), ({"completed_turns": "23"}, "23 turns answered of 8 x 3"),
            ({"verified_agents": "7"}, "7 agents verified of 8"), ({"oom_kills": "1"}, "1 OOM kills"),
            ({"freeze_rollbacks": "2"}, "2 rollbacks"), ({"n_agents": "6", "completed_turns": "18",
                                                         "verified_agents": "6"}, "the row has 6 agents, asked 8"),
            ({"oom_kills": ""}, "OOM kills"),
        ):
            held, why = oh.held_fleet({**self.GOOD, **change}, 8)
            self.assertFalse(held, change)
            self.assertIn(word, why)
        self.assertEqual(oh.held_fleet(self.GOOD, 8, exit_code=1), (False, "exit code 1"))
        self.assertEqual(oh.held_fleet(None, 8, exit_code=1), (False, "no row; exit code 1"))

    def test_the_ramp_stops_at_the_first_step_that_did_not_hold(self) -> None:
        ran = []

        def step(s):
            ran.append(s)
            return (s != "c", "" if s != "c" else "end_cause oom_kill")

        results, stopped = oh.ramp("abcde", step)
        self.assertEqual((ran, stopped), (["a", "b", "c"], "c"))
        self.assertEqual(results[-1], ("c", False, "end_cause oom_kill"))
        self.assertEqual(oh.ramp("ab", lambda s: (True, ""))[1], None)

    def test_the_ladder_of_a_run_stops_at_the_first_end_that_is_not_target_reached(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            host.scenario(L4={"end_cause": "oom_kill", "oom_kills": 1, "exit": 3})
            code, text = host.main("--seeds", "42", "--skip-cells", "D")
            self.assertEqual(code, 3, text)
            self.assertEqual(host.runs(), ["L1", "L2", "L3", "L4"])  # no later step, and no measured cell
            self.assertIn("LADDER L4: did NOT hold its fleet: exit code 3; end_cause oom_kill; 1 OOM kills", text)
            self.assertIn("LADDER: stopped at L4. No later step and no measured cell runs.", text)
            rows = host.rows("DRY", "ladder")
            self.assertEqual([(r["cell"], r["held_fleet"], r["reserve_asked"]) for r in rows],
                             [("L1", "1", "1"), ("L2", "1", "1"), ("L3", "1", "1"), ("L4", "0", "0")])
            self.assertEqual(host.rows("E21", "rows"), [])
        with short_tmpdir() as td:  # a step that says target_reached with one turn not answered stops it too
            host = Host(td)
            host.scenario(L2={"completed_turns": 23})
            code, text = host.main("--seeds", "42", "--skip-cells", "D")
            self.assertEqual((code, host.runs()), (3, ["L1", "L2"]), text)
        with short_tmpdir() as td:  # every step holds: six runs, then the cells, cell J first
            host = Host(td)
            code, text = host.main("--seeds", "47", "--ladder-id", "DRY")
            self.assertEqual(code, 0, text)
            self.assertEqual(host.runs(), ["L1", "L2", "L3", "L4", "L5", "L6", "s47_J_a1", "s47_C_a1", "s47_I_a1"])
            ladder = [c for c in host.calls() if c["env"].get("COPACK_CHECKS_ONLY") != "1"][:6]
            self.assertEqual([c["args"][1] for c in ladder], ["2", "8", "8", "8", "32", "32"])
            self.assertEqual([("COPACK_FC_CONFIG" in c["env"]) for c in ladder], [False, False, False, True, False, True])
            self.assertTrue(all(c["env"]["COPACK_VERDICT"] == "1" for c in ladder))


class TestChecksFirst(unittest.TestCase):
    """Nothing before every check has passed, and a leftover of another run stops the script."""

    def test_a_leftover_of_another_run_stops_the_script_and_nothing_is_touched(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            (td / "kit" / "leftover").write_text("another run", encoding="utf-8")
            before = tree(td)
            code, text = host.main("--seeds", "42", "--skip-cells", "D")
            self.assertEqual(code, 1, text)
            self.assertIn("CHECK FAILED: the lane's checks refuse the ladder, reserve on (exit code 1): The parent "
                          "cgroup copack_colo exists already. Stopping.", text)
            self.assertIn("Nothing was made, started, stopped or removed.", text)
            # Every call was a check, the leftover is still there, and no folder or file was made.
            self.assertTrue(host.calls())
            self.assertTrue(all(c["env"].get("COPACK_CHECKS_ONLY") == "1" for c in host.calls()))
            self.assertEqual(tree(td), sorted(before + ["kit/calls.jsonl"]))
            self.assertEqual((td / "kit" / "leftover").read_text(encoding="utf-8"), "another run")

    def test_rows_of_another_one_host_run_stop_the_script_before_any_call(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            old = host.results / "E21" / "one_host_rows_20261218T000000Z.csv"
            old.parent.mkdir(parents=True)
            old.write_text("seed\n42\n", encoding="utf-8")
            before = tree(td)
            code, text = host.main("--seeds", "42", "--skip-cells", "D")
            self.assertEqual(code, 1, text)
            self.assertIn("another one-host run wrote here", text)
            self.assertEqual((host.calls(), tree(td)), ([], before))
            self.assertEqual(old.read_text(encoding="utf-8"), "seed\n42\n")

    def test_each_own_check_refuses_before_any_call(self) -> None:
        cases = (
            (["--seeds", "42"], "cell D needs a harness option that turns the gate off"),
            (["--seeds", "42", "--skip-cells", "D", "--instance-type", "g6.8xlarge"], "is not a bare-metal GPU type"),
            (["--seeds", "42", "--skip-cells", "D", "--instance-type", "g4dn.metal"],
             "one GPU of g4dn.metal has 16 GiB, and the model needs 19.00 GiB"),
            (["--seeds", "42", "--skip-cells", "D", "--model", "other/model"], "has no GPU KV memory"),
            (["--seeds", "42", "--skip-cells", "D", "--working-set-tool", "none.py"], "the working-set tool none.py is missing"),
            (["--seeds", "42", "--skip-cells", "D", "--end-by", "2020-01-01T00:00:00"], "is not after now"),
        )
        for more, word in cases:
            with short_tmpdir() as td:
                host = Host(td)
                before = tree(td)
                code, text = host.main(*more)
                self.assertEqual(code, 1, text)
                self.assertIn(word, text)
                self.assertEqual((host.calls(), tree(td)), ([], before), more)
        with short_tmpdir() as td:  # the checks cover every kind of cell of the plan, and the mock runtime needs no KVM type
            host = Host(td)
            code, text = host.main("--seeds", "42", "--skip-cells", "D", "--runtime", "mock", "--instance-type",
                                   "g6.8xlarge")
            self.assertEqual(code, 0, text)
            checks = [c for c in host.calls() if c["env"].get("COPACK_CHECKS_ONLY") == "1"]
            self.assertEqual(len(checks), 2 + len(oh.FULL_CELLS) - 3)  # two ladder kinds; no D, K2, K2_tight
            self.assertEqual(host.calls()[:len(checks)], checks)  # every check comes before the first run
            self.assertEqual(len(host.calls()) - len(checks), 6 + len(oh.FULL_CELLS) - 3)
        for more, kinds in ((["--ladder-only"], 2), (["--no-ladder", "--skip-cells", "D"], len(oh.FULL_CELLS) - 3)):
            with short_tmpdir() as td:  # a part that does not run is not checked, and needs no cell options
                host = Host(td)
                code, text = host.main("--seeds", "42", *more)
                self.assertEqual(code, 0, text)
                self.assertEqual(sum(c["env"].get("COPACK_CHECKS_ONLY") == "1" for c in host.calls()), kinds)

    def test_the_script_holds_no_step_that_installs_stops_or_removes(self) -> None:
        code = code_of(ONE_HOST)
        for word in ("pkill", "kill(", "rmtree", "unlink", "os.remove", "rmdir", "pip install", "cgroup.procs",
                     "sudo"):
            self.assertNotIn(word, code.replace("--skip-cells", ""), word)
        main = code[code.index("def main("):]
        self.assertLess(main.index("own_checks("), main.index("lane_checks("))
        self.assertLess(main.index("lane_checks("), main.index('print("CHECKS OK'))
        for word in (".mkdir(", "ramp(LADDER, run.ladder_step)", "run.seed(seed)"):
            self.assertLess(main.index('print("CHECKS OK'), main.index(word), word)
        # Five places make a folder: main, c8_main, c8_write_servers, and run_call and write_c8_cell of C8Run.
        self.assertEqual(code.count(".mkdir("), 5)
        # The lane: its checks-only switch ends before the first folder, and before any server.
        lane = code_of(PATHFINDER)
        only = lane.index('if [[ "$CHECKS_ONLY" == "1" ]]; then')
        self.assertLess(lane.rindex("--preflight"), only)
        for word in ('mkdir -p "$KV_DIR"', "trap cleanup EXIT", "sudo rm -f", "exec vllm serve ", 'sudo mkdir "$CG"'):
            self.assertLess(only, lane.index(word), word)


class TestKvMemory(unittest.TestCase):
    """The GPU's KV memory is set with the server's flag and checked against the server's log line."""

    def test_the_flag_takes_the_place_of_the_memory_share(self) -> None:
        text = PATHFINDER.read_text(encoding="utf-8")
        flag = block(text, 'GPU_MEM_ARGS="--gpu-memory-utilization 0.86"', "\nfi")
        for value, want in (("", "--gpu-memory-utilization 0.86"), (str(L4_KV), f"--kv-cache-memory={L4_KV}")):
            res = run_bash(flag + 'printf "%s" "$GPU_MEM_ARGS"\n', KV_MEM=value)
            self.assertEqual((res.returncode, res.stdout), (0, want), res.stderr)
        code = code_of(PATHFINDER)
        self.assertIn("SERVER_ARGS=(--host 127.0.0.1 --port 8000 --max-model-len 28672 $GPU_MEM_ARGS", code)
        # With the KV memory the server starts from SERVER_ARGS, which then has no memory share.
        with_kv = code.index('if [[ -n "$KV_MEM" ]]; then\n      exec vllm serve "$MODEL" "${SERVER_ARGS[@]}"')
        # Without it the command is written out, as the test of the dry run (TestScriptDryRun) reads it.
        written = code.index('exec vllm serve "$MODEL" \\\n')
        self.assertLess(with_kv, written)
        self.assertNotIn("--kv-cache-memory", code[written:])
        # The memory share: the default of GPU_MEM_ARGS, the dry run with the checks, the written-out command.
        self.assertEqual(code.count("--gpu-memory-utilization"), 3)

    def test_the_log_line_of_the_server_is_checked_within_one_percent(self) -> None:
        text = PATHFINDER.read_text(encoding="utf-8")
        code = code_of(PATHFINDER)
        check = block(text, "# The GPU KV memory: the server's own log line against the flag.",
                      "# End of the KV memory check.")
        # After the server is ready, and before the fleet starts.
        self.assertLess(code.index('server_alive "after the ready line"'), code.index("KV_GIB="))
        self.assertLess(code.index("KV_GIB="), code.index('"${HARNESS[@]}" --n-list "$N" &'))
        with short_tmpdir() as td:
            log, out = td / "server.log", td / "kv.txt"

            def run(lines: str, flag: str = str(L4_KV)) -> subprocess.CompletedProcess:
                log.write_text("INFO start\n" + lines + "INFO ready\n", encoding="utf-8")
                if out.exists():
                    out.unlink()
                return run_bash(check + "echo passed\n", KV_MEM=flag, SERVER_LOG=str(log), KV_MEM_OUT=str(out))

            res = run(L4_LINE)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"KV memory of the server: 4.01 GiB in its log line, {L4_KV} bytes asked for: within 1%.",
                          res.stdout)
            self.assertEqual(out.read_text(encoding="utf-8"), "4.01\n")
            for line, ok in (("x Available KV cache memory: 4.05 GiB\n", True),
                             ("x Available KV cache memory: 3.97 GiB\n", True),
                             ("x Available KV cache memory: 4.06 GiB\n", False),
                             ("x Available KV cache memory: 3.96 GiB\n", False),
                             (BIG_LINE, False), ("", False),
                             (BIG_LINE + L4_LINE, True)):  # the last line of a log counts
                res = run(line)
                self.assertEqual(res.returncode == 0, ok, line + res.stderr)
                self.assertEqual(out.exists(), ok, line)
                if not ok:
                    self.assertIn(f"the flag asked for {L4_KV} bytes. That is not within 1%. Stopping.", res.stderr)
                    self.assertNotIn("passed", res.stdout)
            self.assertIn("<no such line>", run("").stderr)
            self.assertIn("11.98 GiB", run(BIG_LINE).stderr)
            # Without the flag there is no check.
            res = run(BIG_LINE, flag="")
            self.assertEqual((res.returncode, res.stdout, out.exists()), (0, "passed\n", False))

    def test_every_call_of_the_run_sets_the_flag_and_a_refusal_stops_the_launch(self) -> None:
        self.assertEqual(oh.MODELS["Qwen/Qwen2.5-Coder-7B-Instruct"]["kv_cache_memory"], L4_KV)
        self.assertAlmostEqual(L4_KV / GIB, 4.01, places=6)
        with short_tmpdir() as td:
            host = Host(td)
            code, text = host.main("--seeds", "47")
            self.assertEqual(code, 0, text)
            self.assertTrue(all(c["env"]["COPACK_KV_CACHE_MEMORY"] == str(L4_KV) for c in host.calls()))
            for row in host.rows("DRY", "ladder") + host.rows("E21", "rows"):
                self.assertEqual((row["kv_cache_memory_flag"], row["kv_memory_log_gib"]), (str(L4_KV), "4.01"))
        with short_tmpdir() as td:  # the lane refuses the server's log line: exit code 1 and no row
            host = Host(td)
            host.scenario(L1={"exit": 1, "row": False})
            code, text = host.main("--seeds", "47")
            self.assertEqual((code, host.runs()), (3, ["L1"]), text)
            self.assertIn("LADDER L1: did NOT hold its fleet: no row; exit code 1", text)


class TestSeed(unittest.TestCase):
    """The choices on the host: budgets, tier, the second run of a failed cell, the trigger."""

    def test_budgets_and_tier(self) -> None:
        self.assertEqual(oh.budgets(9000), {"main": 3072, "tight": 1800, "rule": "3 GiB (J's peak is 6 GiB or more)"})
        self.assertEqual(oh.budgets(6144)["main"], 3072)
        self.assertEqual((oh.budgets(6143)["main"], oh.budgets(6143)["tight"]), (3071, 1228))
        self.assertEqual((oh.budgets(4000)["main"], oh.budgets(4000)["tight"]), (2000, 800))
        with self.assertRaises(ValueError):
            oh.budgets(0)
        for ws, gpu, tier, binds in ((10.0, 4.0, 3.0, True), (5.0, 4.0, 1.5, False), (7.0, 4.0, 1.5, True),
                                     (5.5, 4.0, 1.5, False),
                                     (7.5, 4.0, 1.75, True), (40.0, 4.0, 12.0, True), (2.0, 4.0, 1.5, False),
                                     (0.0, 0.0, 1.5, False)):
            self.assertEqual(oh.cpu_tier(int(ws * GIB), int(gpu * GIB)), (int(tier * GIB), binds), (ws, gpu))
        # The same rule as the analysis tool, when that file is in the tree.
        tool = REPO / "analysis" / "kv_working_set.py"
        if tool.exists():
            spec = importlib.util.spec_from_file_location("kv_working_set_for_test", tool)
            ws_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ws_mod)
            for ws in range(0, 30 * GIB, GIB // 3):
                self.assertEqual(oh.cpu_tier(ws, L4_KV), ws_mod.cpu_tier_bytes(ws, L4_KV))

    def test_a_seed_runs_j_first_and_its_values_reach_the_other_cells(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            probe = td / "probe.log"
            probe.write_text(f"x\n{oh.PROBE_LINE}\n", encoding="utf-8")
            host.scenario(s42_I_a1={"end_cause": "rpc_timeout", "exit": 4})
            code, text = host.main("--seeds", "42", "--no-ladder", "--aswap-probe-log", str(probe), "--cell-args",
                                   "D=--gate-off", "--cell-args", "K2=--aswap 1", "--cell-args", "K2_tight=--aswap 1",
                                   "--after-cell-cmd", f"{sys.executable} -c pass")
            self.assertEqual(code, 0, text)
            self.assertEqual(host.runs(), ["s42_J_a1", "s42_A_a1", "s42_C_a1", "s42_D_a1", "s42_I_a1", "s42_I_a2",
                                           "s42_K2_a1", "s42_C_tight_a1", "s42_K2_tight_a1",
                                           "s42_C_tight_reserve_off_a1"])
            by_tag = {c["env"]["COPACK_RUN_TAG"].split("_", 2)[2]: c["env"] for c in host.calls()
                      if c["env"].get("COPACK_CHECKS_ONLY") != "1"}
            j = by_tag["s42_J_a1"]
            self.assertEqual((j["COPACK_SB_CAP_MB"], j["COPACK_CPU_KV_BYTES"]), (str(oh.J_CAP_MB), str(24 * GIB)))
            self.assertTrue(j["COPACK_ACCESS_LOG"].endswith(".jsonl") and j["COPACK_FC_CONFIG"].endswith("overlay_all_in_dram.json"))
            for tag, cap in (("s42_C_a1", "3072"), ("s42_A_a1", "3072"), ("s42_C_tight_a1", "1800"),
                             ("s42_C_tight_reserve_off_a1", "1800")):
                self.assertEqual((by_tag[tag]["COPACK_SB_CAP_MB"], by_tag[tag]["COPACK_CPU_KV_BYTES"]),
                                 (cap, "3215856763"), tag)
                self.assertNotIn("COPACK_ACCESS_LOG", by_tag[tag])
            a, i, d = by_tag["s42_A_a1"], by_tag["s42_I_a1"], by_tag["s42_D_a1"]
            self.assertEqual((a["COPACK_MODE"], a["COPACK_EVICT"], a["COPACK_SCHED"]), ("unscheduled", "lru", "fcfs"))
            self.assertTrue(a["COPACK_FC_CONFIG"].endswith("overlay_live_swap.json"))
            self.assertEqual((i["COPACK_MODE"], i["COPACK_EVICT"]), ("coloc_v24", "lru"))
            self.assertEqual((d["COPACK_EVICT"], d["COPACK_HARNESS_EXTRA"], d["COPACK_VERDICT"]),
                             ("phase_eta_v1", "--gate-off", "0"))
            self.assertEqual(by_tag["s42_K2_a1"]["COPACK_HARNESS_EXTRA"], "--aswap 1")
            self.assertNotIn("COPACK_HARNESS_EXTRA", by_tag["s42_C_a1"])
            rows = host.rows("E21", "rows")
            self.assertEqual(len(rows), 10)
            c = next(r for r in rows if r["cell"] == "C")
            self.assertEqual((c["j_peak_mb"], c["sandbox_budget_mb"], c["kv_working_set_bytes"], c["gpu_kv_bytes"],
                              c["cpu_tier_bytes"], c["cpu_tier_binds"], c["kv_working_set_over_tier"], c["held_fleet"]),
                             ("9000.0", "3072", str(10 * GIB), str(L4_KV), "3215856763", "1", "3.339", "1"))
            # The failed run and its second run with the same seed are both rows.
            self.assertEqual([(r["attempt"], r["held_fleet"], r["end_cause"]) for r in rows if r["cell"] == "I"],
                             [("1", "0", "rpc_timeout"), ("2", "1", "target_reached")])
            # One seed of the five: the trigger is computed at the end, and it says how many seeds it rests on.
            self.assertIn("COMPUTED trigger of E-COLO-2: does not fire", text)
            self.assertIn("1 of 5 seeds have both cells", text)
        with short_tmpdir() as td:  # no probe line: the K2 cells do not run, and the output says why
            host = Host(td)
            code, text = host.main("--seeds", "47", "--no-ladder", "--all-cells-args", "--fleet s{seed}.json",
                                   "--cell-args", "I=--more 1")
            self.assertEqual((code, host.runs()), (0, ["s47_J_a1", "s47_C_a1", "s47_I_a1"]), text)
            self.assertIn("NOT RUN: cell K2: the probe's line", text)
            # The options of every cell carry the seed, as for the fleet file of the seed.
            extra = [c["env"]["COPACK_HARNESS_EXTRA"] for c in host.calls() if c["env"].get("COPACK_CHECKS_ONLY") != "1"]
            self.assertEqual(extra, ["--fleet s47.json", "--fleet s47.json", "--fleet s47.json --more 1"])
        with short_tmpdir() as td:  # the analysis tool and this script must give one tier
            host = Host(td, tier_offset=4096)
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertEqual((code, host.runs()), (4, ["s47_J_a1"]), text)
            self.assertIn("the two rules differ, so no tier is chosen", text)
        with short_tmpdir() as td:  # a budget below the coordinator's lowest cap: the cell does not run
            host = Host(td)
            host.scenario(s42_J_a1={"sb_ram_peak_mb": 1000.0})
            code, text = host.main("--seeds", "42", "--no-ladder", "--skip-cells", "A,D,I")
            self.assertEqual((code, host.runs()), (0, ["s42_J_a1", "s42_C_a1"]), text)
            self.assertIn("NOT RUN: seed 42 cell C_tight: its sandbox budget of 200 MiB is below 256 MiB", text)
            self.assertIn("NOT RUN: seed 42 cell C_tight_reserve_off: its sandbox budget of 200 MiB", text)
            self.assertEqual(oh.budget_too_small("C", {"main": 256, "tight": 255}), "")
            self.assertEqual(oh.budget_too_small("J", {"main": 1, "tight": 1}), "")
        with short_tmpdir() as td:  # cell J fails twice: the seed has no budgets, and its other cells do not run
            host = Host(td)
            host.scenario(s47_J_a1={"oom_kills": 2, "end_cause": "oom_kill"}, s47_J_a2={"verified_agents": 40})
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertEqual((code, host.runs()), (4, ["s47_J_a1", "s47_J_a2"]), text)
            self.assertIn("cell J did not hold its fleet in two runs", text)

    def test_the_trigger_of_e_colo_2(self) -> None:
        def rows(d_ttft, d_util, c_ttft=900.0):
            out = []
            for seed, ttft, util in zip(oh.FULL_SEEDS, d_ttft, d_util):
                out.append({"seed": seed, "cell": "C", "held_fleet": 1, "ttft_p95_ms": c_ttft, "drive_util_mean_pct": 5})
                out.append({"seed": seed, "cell": "D", "held_fleet": 1, "ttft_p95_ms": ttft, "drive_util_mean_pct": util})
            return out

        quiet = [10.0] * 5
        got = oh.e_colo_2_trigger(rows([950, 950, 950, 950, 800], quiet))
        self.assertEqual((got["fires"], got["by_ttft"], got["by_drive"], got["seeds_d_slower_than_c"]),
                         (True, True, False, [42, 43, 44, 45]))
        got = oh.e_colo_2_trigger(rows([950, 950, 950, 800, 800], quiet))  # three of five
        self.assertEqual((got["fires"], got["by_ttft"]), (False, False))
        self.assertFalse(oh.e_colo_2_trigger(rows([900, 900, 900, 900, 900], quiet))["fires"])  # equal is not above
        got = oh.e_colo_2_trigger(rows([800] * 5, [10.0, 50.0, 50.1, 10.0, 10.0]))
        self.assertEqual((got["fires"], got["by_drive"], got["seeds_drive_above_50"]), (True, True, [44]))
        # A run that did not hold its fleet does not count, and the answer says how many seeds it rests on.
        some = rows([950] * 5, quiet)
        some[1]["held_fleet"] = 0
        some[3]["held_fleet"] = 0
        got = oh.e_colo_2_trigger(some)
        self.assertEqual((got["fires"], got["seeds_with_both"], got["seeds_d_slower_than_c"]), (False, 3, [44, 45, 46]))

    def test_the_trigger_is_written_after_cell_d_of_the_fifth_seed(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            host.scenario(**{f"s{s}_D_a1": {"ttft_p95_ms": 1200.0} for s in (42, 43, 44, 46)})
            code, text = host.main("--seeds", "42-46", "--no-ladder", "--cell-args", "D=--gate-off", "--skip-cells",
                                   "A,I,C_tight,C_tight_reserve_off")
            self.assertEqual(code, 0, text)
            self.assertIn("COMPUTED trigger of E-COLO-2: FIRES (drive above 50% in cell D of seeds []; p95 time to "
                          "first token of D above C's in seeds [42, 43, 44, 46], needed 4; 5 of 5 seeds have both cells)",
                          text)
            self.assertEqual(text.count("COMPUTED trigger"), 1)
            files = sorted((host.results / "E21").glob("one_host_e_colo_2_trigger_*.json"))
            self.assertEqual(len(files), 1)
            self.assertTrue(json.loads(files[0].read_text(encoding="utf-8"))["fires"])

    def test_drive_numbers_and_the_hard_end_time(self) -> None:
        # 1 s apart: 250 ms busy of the first second, 1000 ms of the next, and a queue of 0.5 and 2.
        got = oh.drive_numbers([(0.0, 100.0, 1000.0), (1000.0, 350.0, 1500.0), (2000.0, 1350.0, 3500.0)])
        self.assertEqual(got, {"drive_util_mean_pct": 62.5, "drive_util_max_pct": 100.0, "drive_queue_mean": 1.25,
                               "drive_samples": 2})
        self.assertEqual(oh.drive_numbers([(0.0, 1.0, 1.0)])["drive_util_mean_pct"], "")
        with short_tmpdir() as td:  # each folder of the lane has its own peak, between the fleet's two files
            kv, start, stop = td / "kv", td / "start", td / "stop"
            (kv / "sub").mkdir(parents=True)
            (kv / "sub" / "a.bin").write_bytes(os.urandom(1024 * 1024))
            start.write_text("", encoding="utf-8")
            calls = []

            def read():
                calls.append(1)
                if len(calls) == 2:
                    (kv / "b.bin").write_bytes(os.urandom(2 * 1024 * 1024))
                if len(calls) == 3:
                    (kv / "b.bin").unlink()
                if len(calls) == 4:
                    stop.write_text("", encoding="utf-8")
                return 10.0 * len(calls), 0.0

            out: dict = {}
            oh.watch_drive(start, stop, read, threading.Event(), out, period_s=0.01, folder_every=1,
                           folders={"kv_dir_peak_mb": kv, "work_dir_peak_mb": td / "none"})
            self.assertEqual(len(calls), 4)
            self.assertAlmostEqual(out["kv_dir_peak_mb"], 3.0, delta=0.1)  # the peak, not the last size
            self.assertEqual((out["work_dir_peak_mb"], out["drive_samples"]), ("", 3))
            self.assertIsNone(oh.folder_bytes(td / "none"))
            self.assertAlmostEqual(oh.folder_bytes(kv) / 2 ** 20, 1.0, delta=0.1)
            self.assertIn("kv_dir_peak_mb", oh.ROW_COLUMNS)
        with short_tmpdir() as td:
            stats = td / "diskstats"
            dev = os.stat(td).st_dev
            stats.write_text(f" 1 0 other 1 2 3 4 5 6 7 8 9 10 11\n {os.major(dev)} {os.minor(dev)} drive 1 2 3 4 5 6 7 8 9 "
                             "4242 5353 0 0\n", encoding="utf-8")
            self.assertEqual(oh.diskstats_reader(str(td), str(stats))(), (4242.0, 5353.0))
            self.assertIsNone(oh.diskstats_reader(str(td / "none"), str(stats)))
            host = Host(td)
            soon = (oh.dt.datetime.now(oh.dt.timezone.utc) + oh.dt.timedelta(seconds=300)).strftime("%Y-%m-%dT%H:%M:%S")
            code, text = host.main("--seeds", "47", "--no-ladder", "--end-by", soon)
            self.assertEqual((code, host.runs()), (5, []), text)  # a slot is 642 s: no cell starts
            self.assertIn("STOPPED: the hard end time", text)


if __name__ == "__main__":
    unittest.main()
