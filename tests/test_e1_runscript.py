"""E1's cells in the one-host run script and the lane (--plan e1 and --plan e1-smoke).

No test starts a VM, a server or a cgroup write. The lane runs in its print
mode, or a stand-in lane writes what a real lane leaves: the rows, the fleet's
start and stop files, and the memory files of a stand-in cgroup folder and a
stand-in /proc folder.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from copack_agents.config import CoordinatorConfig
from copack_agents.leak_check import ACCOUNT_RULE, DECIMAL_RULE

from test_harness_fc_support import short_tmpdir

REPO = Path(__file__).resolve().parents[1]
PATHFINDER = REPO / "scripts" / "run_fc_colo_pathfinder.sh"
ONE_HOST = REPO / "scripts" / "run_one_host.py"
MIB = 1024 ** 2
GIB = 1024 ** 3


def load_one_host():
    spec = importlib.util.spec_from_file_location("run_one_host_e1", ONE_HOST)
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_one_host_e1"] = module
    spec.loader.exec_module(module)
    return module


oh = load_one_host()
PREDICTED = oh.e1_levels(oh.E1_PREDICTED_KERNEL_MIB)


def code_of(path: Path) -> str:
    return "\n".join(line for line in path.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("#"))


def build_fleets(td: Path, levels: dict, seeds=(42,), horizon_s: float = 1200.0, smoke_levels: dict | None = None) -> Path:
    """A fleet folder and a table with one small fleet file for every kind and level of the plans."""
    fleets = td / "fleets"
    fleets.mkdir(exist_ok=True)
    wanted = set()
    for seed in seeds:
        for cell in oh.e1_plan(seed, levels):
            wanted.add((oh.E1_KIND_EXPERIMENT[cell["kind"]], cell["level"], seed))
        for cell in oh.e1_smoke_plan(seed, smoke_levels or levels, oh.E1_SMOKE_LIMIT_MB):
            wanted.add((oh.E1_KIND_EXPERIMENT[cell["kind"]], cell["level"], seed))
        wanted.add(("E1-T4", oh.E1_T4_FALLBACK, seed))
    wanted.add(("E1-VM16", oh.E1_CHECK_VMS, oh.E1_CHECK_SEED))  # the file of the 16-VM check
    lines = []
    for exp, n, seed in sorted(wanted):
        wid = f"{exp.lower()}-n{n}-s{seed}"
        agents = [{"agent_id": f"a{i}", "calls": [{"tool": "t", "llm_ms": 1, "output_tokens": 1}]} for i in range(2)]
        # As a built file says them: the end of the packed starts, the horizon, and the instants of a burst file.
        source = "a test; pack_starts_ms=5000.0" + ("; burst=8; burst_at_ms=525000.0+750000.0+975000.0"
                                                    if "burst" in exp or exp == "E1-C0" else "")
        data = json.dumps({"schema": "copack-fleet/1", "id": wid, "agents": agents, "source": {"name": source},
                           "scaling": {"horizon_ms": horizon_s * 1000}}).encode()
        (fleets / f"{wid}.json").write_bytes(data)
        lines.append(f"{exp} {n} x x x {horizon_s:g} x x {seed} {wid} {hashlib.sha256(data).hexdigest()}")
    table = td / "fleets.built"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


# The stand-in lane: it logs each call and writes what a real lane leaves. The stand-in cgroup
# folder and /proc folder get the memory of the scenario, before and during the fleet.
LANE_PY = r'''
import csv, hashlib, json, os, sys, time
from pathlib import Path
root = Path(os.environ["STANDIN_ROOT"])
env = {k: v for k, v in os.environ.items() if k.startswith("COPACK_")}
with open(root / "calls.jsonl", "a") as f:
    f.write(json.dumps({"args": sys.argv[1:], "env": env}) + "\n")
if env.get("COPACK_CHECKS_ONLY") == "1" or env.get("COPACK_PRINT_ONLY") == "1":
    sys.exit(0)
n, tag, exp = int(sys.argv[2]), env["COPACK_RUN_TAG"], env["COPACK_EXPERIMENT_ID"]
scenario = json.loads((root / "scenario.json").read_text()) if (root / "scenario.json").exists() else {}
change = next((v for k, v in scenario.items() if k in tag), {})
raw = Path(env["COPACK_RAW_DIR"]) / "runs" / exp
out = Path(os.environ["STANDIN_RESULTS"]) / exp
raw.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
cg = Path(os.environ["STANDIN_CGROUP"]) / env.get("COPACK_PARENT_CGROUP", "copack_colo")
proc = Path(os.environ["STANDIN_PROC"])
for child in ("sandboxes", "server", "driver"):
    (cg / child).mkdir(parents=True, exist_ok=True)
MIB = 1024 ** 2
def host(used_mb, pswpout, cached_mb=2000, swap_kb=None):
    """The host: memory in use, of which page cache, and the size of the swap area."""
    swap_kb = change.get("swap_kb", 0) if swap_kb is None else swap_kb
    (proc / "meminfo").write_text(f"MemTotal: {400 * 1024 * 1024} kB\nMemFree: {400 * 1024 * 1024 - used_mb * 1024} kB\n"
                                  f"Buffers: 0 kB\nCached: {cached_mb * 1024} kB\nSwapTotal: {swap_kb} kB\n")
    (proc / "vmstat").write_text(f"pswpin 0\npswpout {pswpout}\n")
def sandboxes(kernel_mb):
    # The parts of `kernel` that the 16-VM check records: page tables a fourth, slab a half, stacks the rest.
    k = int(kernel_mb * MIB)
    (cg / "sandboxes" / "memory.stat").write_text(f"anon {200 * MIB * 16}\nfile {10 * MIB * 16}\n"
                                                   f"kernel {k}\npagetables {k // 4}\nslab_unreclaimable {k // 4}\n"
                                                   f"slab_reclaimable {k // 4}\nkernel_stack {k - 3 * (k // 4)}\n"
                                                   f"zswap {MIB}\nzswapped {3 * MIB}\n"
                                                   + ("" if change.get("no_pg") else f"pgscan {int(kernel_mb)}\npgsteal 30\n"))
(cg / "memory.current").write_text(str(2048 * MIB))
(cg / "memory.stat").write_text(f"anon {1024 * MIB}\nfile {512 * MIB}\n")
sandboxes(change.get("kernel_mb", 56.0))
(proc / "4242").mkdir(parents=True, exist_ok=True)
(proc / "4242" / "stat").write_text("4242 (vllm) S 1 0 0\n")
(proc / "4242" / "io").write_text("rchar: 0\nread_bytes: 1000\n")
host(10000, 5)
if not change.get("no_server_memory"):
    (raw / f"server_memory_{tag}_n{n}.txt").write_text(f"{8 * 1024 * 1024} {3 * 1024 * 1024}\n")  # in KiB
(raw / f"server_pid_{tag}_n{n}.txt").write_text("4242\n")
(raw / f"open_files_{tag}_n{n}.txt").write_text("asked=65536 harness=65536 standin=65536\n")
if env.get("COPACK_E1_BUILD_GUEST") == "1" and not change.get("no_build"):
    (raw / f"guest_image_{tag}.txt").write_text("built=0 runtime=mock commit=abc daemon_sha256=d0 image=none packages=0\n"
                                                 "alpine 3.21.0\napk python3 3.12.9-r0\n")
(raw / f"fleet_{tag}_n{n}.start").touch()
time.sleep(0.3)
# The middle of the fleet: the scenario's growth outside the parent. spike_mb is there only now.
grow, cache = change.get("grow_mb", 0), change.get("cache_mb", 0)
host(10000 + grow + cache + change.get("spike_mb", 0), 5 + change.get("pswpout", 0),
     cached_mb=2000 + cache - change.get("hidden_mb", 0), swap_kb=change.get("swap_kb_late"))
sandboxes(change.get("kernel_mb", 56.0) + change.get("kernel_busy_mb", 0))
t0_mono_ms = round(time.monotonic_ns() / 1000000, 6)  # the stand-in's "t0": the second state is the idle one
(proc / "4242" / "io").write_text("rchar: 0\nread_bytes: 5096\n")
time.sleep(0.3)
last_end_ms = None
if "vm_check" in tag:
    # The 16-VM check: after every session's guest commands. The last command ended 5 s and 1 ms before this
    # state, so the second reading is its first sample. after_mb is the kernel memory then, swap_after the
    # pswpout that grew between the two readings.
    host(10000 + grow + cache, 5 + change.get("pswpout", 0) + change.get("swap_after", 0),
         cached_mb=2000 + cache - change.get("hidden_mb", 0), swap_kb=change.get("swap_kb_late"))
    sandboxes(change.get("after_mb", change.get("kernel_mb", 56.0) + change.get("kernel_busy_mb", 0)))
    if change.get("no_pswpout"):  # /proc/vmstat with no pswpout line: the count cannot be read
        (proc / "vmstat").write_text("pswpin 0\n")
    # A slow real server (real_slow_ms) makes the sessions that it answers late by that much: their last command
    # ends later. A session that the stand-in answers gets each answer at the file's time, so it is not late.
    slow = change.get("real_slow_ms", 0) if int(env.get("COPACK_REAL_AGENTS", "48")) > 0 else 0
    last_end_ms = round(time.monotonic_ns() / 1000000 - 5001.0 - change.get("end_late_ms", 0) + slow, 6)
    time.sleep(0.3)
if change.get("spike_mb") or change.get("kernel_peak_mb"):
    host(10000 + grow + cache, 5 + change.get("pswpout", 0) + change.get("swap_after", 0),
         cached_mb=2000 + cache - change.get("hidden_mb", 0), swap_kb=change.get("swap_kb_late"))
    sandboxes(change.get("kernel_peak_mb", change.get("kernel_mb", 56.0)))
    time.sleep(0.3)
n_cmds, cmd_s = change.get("n_cmds", 60), change.get("cmd_s", 0.5)
max_end_s = max([10.4] + [100.0 + t + cmd_s + t / 1000 for t in range(n_cmds)])
overlay = json.load(open(env["COPACK_FC_CONFIG"])) if env.get("COPACK_FC_CONFIG") else {}
check = "vm_check" in tag
row = {"n_agents": n, "completed_turns": 2, "verified_agents": change.get("verified", n if check else 2), "errors": 0,
       "oom_kills": change.get("oom_kills", 0), "freeze_rollbacks": 0,
       "end_cause": change.get("end_cause", "target_reached"), "peak_live_sandboxes": change.get("live", n), "run_id": tag,
       "kv_gc_on": change.get("kv_gc_on", 0), "kv_gc_files_deleted": 0, "nvme_used_pct": 12.5,
       "session_errors_standin": change.get("standin_errors", 0), "session_errors_real": change.get("real_errors", 0),
       "send_late_p99_ms": change.get("send_late", 5.0), "freezes": change.get("freezes", 0 if check else 3),
       "admit_waits": 0,
       "sandbox_mode": change.get("mode", overlay.get("sandbox_mode", "")), "nofile_soft": 65536, "nofile_hard": 65536,
       "lost_sessions": 0, "failed_commands": change.get("bad", 0), "wake_timeouts": 0, "command_timeouts": 0,
       "tuned_setting": overlay.get("tuned_setting", ""),
       "tuned_applied": change.get("applied", 1) if overlay.get("tuned_setting") else "",
       "tuned_memory_high": change.get("high", "1530000000") if "memhigh" in overlay.get("tuned_setting", "") else "",
       "settle_s": 2.5, "settle_capped": 0, "settle_parks_left": 0}
if not change.get("no_t0"):  # the harness's t0, after its warm-up and settle
    row["t0_mono_ms"] = change.get("t0", t0_mono_ms)
# The run's start on the same clock. The check: run_start + 1,000 x the largest end_s is the last command's
# end. A cell: the fleet clock's zero (t0) is 2 s after the run's start, so its window is 2 s later on the run clock.
row["run_start_mono_ms"] = round(last_end_ms - 1000.0 * max_end_s if last_end_ms is not None
                                 else t0_mono_ms - 1000.0 * change.get("zero_s", 2.0), 6)
if change.get("no_run_start"):
    row.pop("run_start_mono_ms")
if change.get("no_lost"):
    row.pop("lost_sessions")
if "lost" in change:
    row["lost_sessions"] = change["lost"]
if env.get("COPACK_FLEET_FILE"):
    row["workload_sha"] = change.get("sha", hashlib.sha256(open(env["COPACK_FLEET_FILE"], "rb").read()).hexdigest()[:16])
if n > int(env.get("COPACK_REAL_AGENTS", "48")) and env.get("COPACK_FLEET_FILE"):  # the cell had a stand-in
    (raw / f"llm_standin_{tag}_n{n}.rc").write_text(f"{change.get('standin_rc', 0)}\n")
if change.get("row", True):
    with open(out / f"fleet_fc_lane_{sys.argv[1]}_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    commands = out / "commands.csv"
    new = not commands.exists()
    with open(commands, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["schema", "run_id", "agent_id", "turn", "step", "arrival_s", "start_s", "end_s", "sched_s",
                        "wake_kind", "restored_kb", "op", "ok", "idle_before_ms", "server", "cmd_ms", "lost_cause"])
        for turn in range(change.get("thaws", 2)):
            w.writerow(["copack-commands/2", tag, "a0", turn, 0, 10.0 + change.get("late_s", 0.1), 10.2, 10.4, 10.0,
                        "thaw", 64, "READ", 1, 1000, "standin", 200.0, ""])
        # The first commands after idle of the stand-in sessions: n_cmds that took cmd_s each (and 1 ms more for
        # each later one), `bad` of them failed.
        for turn in range(n_cmds):
            ok = 0 if turn < change.get("bad", 0) else 1
            w.writerow(["copack-commands/2", tag, "a1", turn, 0, 100.0 + turn, 100.0 + turn,
                        100.0 + turn + cmd_s + turn / 1000, 100.0 + turn, "live", 0, "READ", ok,
                        45000, "standin", 200.0, ""])
    requests = out / "requests.csv"
    new = not requests.exists()
    with open(requests, "a", newline="") as f:
        if new:
            f.write(os.environ.get("STANDIN_REQUEST_COLUMNS", "schema,run_id,agent_id,server,submit_s,ttft_ms,end_s") + "\n")
        if "STANDIN_REQUEST_COLUMNS" not in os.environ:
            f.write(f"copack-requests/1,{tag},a0,real,10.0,50.0,10.5\n")
(raw / f"fleet_{tag}_n{n}.stop").touch()
sys.exit(change.get("exit", 0))
'''


class Host:
    """A folder with a stand-in lane, a stand-in cgroup folder and /proc folder, and the fleet files."""

    def __init__(self, td: Path, levels: dict = PREDICTED, horizon_s: float = 1200.0) -> None:
        self.td = td
        kit = td / "kit"
        kit.mkdir()
        (kit / "lane.py").write_text(LANE_PY, encoding="utf-8")
        self.lane = kit / "lane.sh"
        self.lane.write_text(f'exec "{sys.executable}" "{kit / "lane.py"}" "$@"\n', encoding="utf-8")
        self.results, self.raw = td / "results", td / "raw"
        self.cgroup, self.proc = td / "cg", td / "proc"
        self.proc.mkdir()
        self.table = build_fleets(td, levels, horizon_s=horizon_s)
        self.env = {"STANDIN_ROOT": str(kit), "STANDIN_RESULTS": str(self.results), "STANDIN_CGROUP": str(self.cgroup),
                    "STANDIN_PROC": str(self.proc)}
        # The stand-in drive array, for the disk rule: (size, free space) in bytes for every read, None for a
        # read that fails, or a function of the read's number (1 is the read before the first call). The
        # default is an array that every cell fits with room: a run with no disk event.
        self.disk = (1024 * 1024 * GIB, 1024 * 1024 * GIB)
        self.disk_reads = 0

    def disk_space(self, mount: str):
        self.disk_reads += 1
        return self.disk(self.disk_reads) if callable(self.disk) else self.disk

    def argv(self, *more: str) -> list[str]:
        return ["--harness", "replay", "--runtime", "mock", "--pathfinder", str(self.lane), "--results-dir",
                str(self.results), "--raw-dir", str(self.raw), "--fleets-table", str(self.table), "--fleet-dir",
                str(self.td / "fleets"), "--cgroup-root", str(self.cgroup), "--proc-root", str(self.proc),
                "--ksm-dir", str(self.td / "no-ksm"), "--drive-mount", str(self.td / "no-such-mount"),
                "--memory-sample-s", "0.05", "--tuned-screen-tool", str(REPO / "analysis" / "tuned_screen.py"),
                *(() if "--tuned-screen" in more or "--tuned-setting" in more
                  else ("--tuned-setting", "all8", "--tuned-reason", "a test: no screen ran")
                  if "e1-screen" not in more else ()),
                *more]

    def main(self, *more: str) -> tuple[int, str]:
        out = io.StringIO()
        with mock.patch.dict(os.environ, self.env), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), \
                mock.patch.object(oh, "disk_space", self.disk_space):
            code = oh.main(self.argv(*more))
        return code, out.getvalue()

    def scenario(self, **changes: dict) -> None:
        (self.td / "kit" / "scenario.json").write_text(json.dumps(changes), encoding="utf-8")

    def calls(self, checks: bool = False) -> list[dict]:
        path = self.td / "kit" / "calls.jsonl"
        got = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
        return [c for c in got if checks or c["env"].get("COPACK_CHECKS_ONLY") != "1"]

    def rows(self, experiment: str, kind: str = "e1") -> list[dict]:
        files = sorted((self.results / experiment).glob(f"one_host_{kind}_rows_*.csv"))
        with files[0].open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))


# Every set-up but 3 and 4, and every level but 0.50: the cells that run are few.
FEW = ("--skip-setups", "1,2,5,4C,3A,3U,4G,4E", "--skip-levels", "0.12,0.25,0.75,1.10")


class TestPlan(unittest.TestCase):
    """The levels, the cells of a repeat and their order."""

    def test_the_levels_follow_the_rule_and_the_cap(self) -> None:
        self.assertEqual(PREDICTED, {0.0: 48, 0.12: 160, 0.25: 320, 0.50: 672, 0.75: 992, 1.10: 1472})
        # 3.22 MiB (the paper's guest): the top level is 1,760, below the cap.
        self.assertEqual(oh.e1_levels(3.22)[1.10], 1760)
        # 2.9 MiB: 1.10 of the floor is 1,952 sessions, and the cap holds it at 1,792.
        self.assertEqual(oh.e1_levels(2.9)[1.10], 1792)
        self.assertEqual(oh.e1_levels(2.9)[0.75], 1312)
        for bad in (0.0, -1.0, 40.0):
            with self.assertRaises(ValueError):
                oh.e1_levels(bad)

    def test_a_repeat_has_every_cell_once_in_the_groups_order(self) -> None:
        cells = oh.e1_plan(42, PREDICTED)
        keys = [(c["setup"], c["share"], c["kind"]) for c in cells]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(cells), 8 + 5 + 5 + 5 + 4 + 5 + 10 + 6)
        groups = []
        for c in cells:
            if not groups or groups[-1] != c["group"]:
                groups.append(c["group"])
        self.assertEqual(groups, ["level 0.50", "level 0.25", "level 0.75", "level 0.12", "bursts", "level 1.10",
                                  "all real", "arms"])
        half = {c["setup"] for c in cells if c["group"] == "level 0.50"}
        self.assertEqual(half, {"1", "2", "3", "4", "5", "4C", "3A", "3U"})
        self.assertEqual({(c["setup"], c["level"]) for c in cells if c["group"] == "all real"},
                         {("1", 48), ("2", 48), ("3", 48), ("4", 48)})
        self.assertEqual([c["order"] for c in cells], list(range(1, len(cells) + 1)))

    def test_the_same_seed_gives_the_same_order_and_another_seed_another(self) -> None:
        a, b = oh.e1_plan(42, PREDICTED), oh.e1_plan(42, PREDICTED)
        self.assertEqual(oh.e1_order_text(a), oh.e1_order_text(b))
        self.assertNotEqual(oh.e1_order_text(a), oh.e1_order_text(oh.e1_plan(43, PREDICTED)))
        # Inside each group the order is a shuffle of the group's cells, nothing more.
        for group, items in oh.e1_groups():
            got = sorted((c["setup"], c["share"], c["kind"]) for c in a if c["group"] == group)
            self.assertEqual(got, sorted(items))

    def test_the_budget_the_aa_cell_and_the_padding_cell(self) -> None:
        budget = json.loads((REPO / "scripts" / "one_host" / "overlay_e1_copack_budget.json").read_text())
        self.assertEqual(budget[oh.E1_MERGE_BUDGET_KEY], 250)
        self.assertEqual(oh.E1_MERGE_BUDGET_MS, 250)
        self.assertEqual(oh.E1_SETUPS["4"]["overlay"], "e1_copack_budget")
        self.assertEqual(oh.E1_SETUPS["4G"]["overlay"], "e1_copack_budget")
        self.assertEqual(oh.E1_SETUPS["4C"]["overlay"], "e1_copack")
        for name in ("3A", "3U"):
            self.assertEqual({k: oh.E1_SETUPS[name][k] for k in ("overlay", "evict", "gate")},
                             {k: oh.E1_SETUPS["3"][k] for k in ("overlay", "evict", "gate")})
        self.assertEqual(oh.E1_MERGE_BUDGET_KEY, "merge_gate_budget_ms")
        self.assertNotIn(oh.E1_MERGE_BUDGET_KEY, json.loads(
            (REPO / "scripts" / "one_host" / "overlay_e1_copack.json").read_text()))  # 4C: the default, off
        self.assertEqual(oh.E1_SETUPS["3U"]["env"], {"COPACK_E1_GUEST_PAD": "unique"})
        self.assertEqual([n for n, s in oh.E1_SETUPS.items() if s.get("env")], ["3U"])
        one_host = REPO / "scripts" / "one_host"
        for name, setup in oh.E1_SETUPS.items():
            path = one_host / (setup.get("overlay_file") or f"overlay_{setup['overlay'].format(tuned='all8')}.json")
            self.assertTrue(path.is_file(), path)
        # Set-up 2 reads the sandbox runtime's own file; every swap line maps the golden file (File backend).
        self.assertEqual(oh.E1_SETUPS["2"]["overlay_file"], "snap_full.json")
        self.assertEqual(json.loads((one_host / "snap_full.json").read_text())["sandbox_mode"], "snap_full")
        swaps = [one_host / f"overlay_e1_swap_tuned_{t}.json" for t in oh.E1_TUNED if t != "no_winner"]
        for path in swaps + [one_host / "overlay_e1_swap_agent.json", one_host / "overlay_e1_vm16.json"]:
            data = json.loads(path.read_text())
            self.assertIs(data.get("swap_file_backend"), True, path)
            self.assertTrue(data["sandbox_mode"].startswith("swap_"), path)
            self.assertEqual(data["swap_max_mb"], 307200, path)
        self.assertEqual(json.loads((one_host / "overlay_e1_vm16.json").read_text())["sandbox_mode"], "swap_plain")
        self.assertEqual(json.loads((one_host / "overlay_e1_t4.json").read_text()), {"sandbox_mode": "dram"})
        self.assertFalse((one_host / "overlay_e1_snap_full.json").exists())

    def test_the_model_of_e1_passes_the_host_check_of_a_t4_machine(self) -> None:
        def problems(model: str) -> list[str]:
            args = oh.parse_args(["--plan", "e1", "--harness", "replay", "--instance-type", "g4dn.metal",
                                  "--model", model, "--pathfinder", str(PATHFINDER)])
            return oh.host_checks(args)

        self.assertEqual(problems("Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"), [])
        self.assertIn("the server cannot hold it", " ".join(problems("Qwen/Qwen2.5-Coder-7B-Instruct")))

    def test_the_budget_overlay_passes_the_coordinators_check_and_the_as_coded_cells_have_no_key(self) -> None:
        from benchmarks.fc_sandbox_runtime import build_fc_config

        def config(name: str) -> CoordinatorConfig:
            overlay = json.loads((REPO / "scripts" / "one_host" / name).read_text())
            cfg = build_fc_config(mock=True, cgroup_name="t", sandbox_ram_mb=5120, work_dir=Path("w"), io_gate_path="",
                                  high_wm_frac=0.72, admit_cap_frac=0.88, overlay=overlay)
            cfg.validate()
            return cfg

        budget = config("overlay_e1_copack_budget.json")
        self.assertIs(type(budget.merge_gate_budget_ms), int)  # a whole number: 250.0 is refused
        self.assertEqual(budget.merge_gate_budget_ms, 250)
        self.assertTrue(budget.merge_in_cgroup)
        # Set-ups 3, 3A, 3U, 4C and 4E: no key in the file, so the field has its default, off.
        text = (REPO / "scripts" / "one_host" / "overlay_e1_copack.json").read_text()
        self.assertNotIn("budget", text)
        self.assertEqual(config("overlay_e1_copack.json").merge_gate_budget_ms, 0)
        self.assertEqual({n for n, s in oh.E1_SETUPS.items() if s.get("overlay") == "e1_copack_budget"}, {"4", "4G"})
        self.assertEqual({n for n, s in oh.E1_SETUPS.items() if s.get("overlay") == "e1_copack"},
                         {"3", "3A", "3U", "4C", "4E"})
        with self.assertRaises(ValueError):
            CoordinatorConfig(merge_gate_budget_ms=250.0).validate()

    def test_the_server_rule(self) -> None:
        self.assertEqual(oh.server_max_mb(5120.0), 5120 + 3072 + 1024)
        self.assertEqual(oh.server_max_mb(5120.4), 5120 + 3072 + 1024 + 1)


class TestDryRun(unittest.TestCase):
    """The dry run prints every cell with its set-up, level, seed and order, and the same order again."""

    def dry(self, td: Path, *more: str) -> subprocess.CompletedProcess:
        table = td / "fleets.built"
        if not table.exists():
            build_fleets(td, PREDICTED)
        return subprocess.run(
            [sys.executable, str(ONE_HOST), "--dry-run", "--harness", "replay", "--runtime", "mock",
             "--pathfinder", str(PATHFINDER), "--results-dir", str(td / "results"), "--raw-dir", str(td / "raw"),
             "--fleets-table", str(table), "--fleet-dir", str(td / "fleets"), "--tuned-setting", "all8", *more],
            cwd=REPO, capture_output=True, text=True, check=False)

    def test_every_cell_is_printed_and_the_same_seed_gives_the_same_order(self) -> None:
        with short_tmpdir() as td:
            first = self.dry(td, "--plan", "e1", "--seeds", "42", "--aswap-probe-log", str(td / "probe.log"))
            self.assertEqual(first.returncode, 0, first.stderr + first.stdout[-3000:])
            second = self.dry(td, "--plan", "e1", "--seeds", "42")
            text = first.stdout
            cells = [line for line in text.splitlines() if line.startswith("E1 CELL ")]
            plan = oh.e1_plan(42, PREDICTED)
            self.assertEqual(len(cells), len(plan))
            for line, cell in zip(cells, plan):
                self.assertTrue(line.startswith(f"E1 CELL {cell['order']:02d}/{len(plan)} seed 42 "), line)
                self.assertIn(f" set-up {cell['setup']} (", line)
                self.assertIn(f" level {cell['level']} (", line)
                self.assertIn(f" kind {cell['kind']} ", line)
                self.assertNotIn("NOT IN THE TABLE", line)
            order = [line for line in text.splitlines() if line.startswith("E1 ORDER")]
            self.assertEqual(order, [line for line in second.stdout.splitlines() if line.startswith("E1 ORDER")])
            self.assertEqual(order[0], f"E1 ORDER seed 42: {oh.e1_order_text(plan)}")
            other = self.dry(td, "--plan", "e1", "--seeds", "43")
            self.assertNotIn(order[0][len("E1 ORDER seed 42"):],
                             [line[len("E1 ORDER seed 43"):] for line in other.stdout.splitlines()])
            # Set-up 5 runs only with the probe's line; the folder holds no such file, so it is left out.
            self.assertEqual(sum(1 for line in cells if " set-up 5 (" in line and "NOT RUN: the probe's line" in line),
                             sum(1 for c in plan if c["setup"] == "5"))
            self.assertNotIn("THE LANE REFUSES", text)
            self.assertIn("DRY RUN END of the one-host script, plan E1: nothing was made", text)
            self.assertEqual(sorted(p.name for p in td.iterdir()), ["fleets", "fleets.built"])

    def test_the_switches_of_the_cells_reach_the_lane(self) -> None:
        with short_tmpdir() as td:
            res = self.dry(td, "--plan", "e1", "--seeds", "42")
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = [line for line in res.stdout.splitlines() if line.startswith("  switches: ")]
            self.assertEqual(len(calls), 1 + sum(1 for c in oh.e1_plan(42, PREDICTED) if c["setup"] != "5"))
            for line in calls:
                # The 16-VM check runs under the T4 check's limit; every cell under 5,120 MiB.
                cap = f"COPACK_SB_CAP_MB={oh.J_CAP_MB} " if "_e1_vm_check" in line else "COPACK_SB_CAP_MB=5120 "
                for word in ("COPACK_E1=1 ", "COPACK_SCHED=fcfs ", cap,
                             f"COPACK_CPU_KV_BYTES={3 * GIB} ", "COPACK_SERVER_MAX_MB=max ",
                             "--wake-limit-s 120 --command-limit-s 90 --request-log"):
                    self.assertIn(word, line)
            text = res.stdout
            # The lane prints the three groups, the cache drop, the discard and the driver.
            for word in ("DRY command: sudo mkdir /sys/fs/cgroup/copack_colo/sandboxes",
                         f"DRY cgroup write: {5120 * MIB} > /sys/fs/cgroup/copack_colo/sandboxes/memory.max",
                         "DRY command: sudo mkdir /sys/fs/cgroup/copack_colo/driver",
                         "DRY cgroup write: max > /sys/fs/cgroup/copack_colo/server/memory.max",
                         "--scheduling-policy fcfs", "DRY the harness runs in the group /sys/fs/cgroup/copack_colo/driver",
                         "COPACK_PARENT_CGROUP=copack_colo/sandboxes", "--parent copack_colo/sandboxes",
                         "-m benchmarks.fleet_llm_standin", "--standin-url http://127.0.0.1:8001 --real-agents 48"):
                self.assertIn(word, text)
            self.assertNotIn("--scheduling-policy priority", text)
            budget = [line for line in calls if "_e1_" in line and "_4_main_" in line]
            self.assertTrue(budget and all("overlay_e1_copack_budget.json" in line for line in budget))
            coded = [line for line in calls if "_4C_main_" in line]
            self.assertEqual(len(coded), 1)
            self.assertIn("overlay_e1_copack.json", coded[0])
            self.assertIn("COPACK_EVICT=phase_eta_v1 ", coded[0])
            # The padding of 3U: one variable for that cell's harness, in no other call.
            self.assertEqual([("_3U_main_" in line) for line in calls if "COPACK_E1_GUEST_PAD=unique " in line], [True])
            self.assertIn("COPACK_E1_GUEST_PAD=unique /", text)  # the lane hands it to the harness under sudo
            # At the level with every session real, no stand-in and no second server.
            real = [line for line in calls if "_main_n48 " in line]
            self.assertEqual(len(real), 4)
            for line in real:
                self.assertIn("COPACK_REAL_AGENTS=48 ", line)

    def test_the_smoke_dry_run_prints_its_cells_and_rules(self) -> None:
        with short_tmpdir() as td:
            res = self.dry(td, "--plan", "e1-smoke")
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout[-2000:])
            cells = [line for line in res.stdout.splitlines() if line.startswith("E1 CELL ")]
            self.assertEqual(len(cells), 1 + len(oh.E1_SMOKE_LADDER) + 1 + 3)
            self.assertIn("group 'T4 check' set-up T4", cells[0])
            # The one tuned cell under a soft limit: set-up 1 with memory.high, on the ladder's file and limit,
            # whatever --tuned-setting names for the ladder's own cell of set-up 1 (all8 here).
            soft = [line for line in cells if "group 'tuned, soft limit'" in line]
            self.assertEqual(len(soft), 1)
            self.assertIn("set-up 1 (tuned swap (memhigh), stock server) level 32 (no level) kind ladder limit 1536 "
                          "MiB fleet e1-ladder-n32-s42", soft[0])
            self.assertIn("overlay_e1_swap_tuned_memhigh.json", res.stdout)
            self.assertIn("overlay_e1_swap_tuned_all8.json", res.stdout)
            self.assertIn("fleet e1-vm16-n16-s42", res.stdout)  # the 16-VM check's own file
            ladder = [line for line in cells if "group 'ladder'" in line]
            self.assertTrue(all(" limit 1536 MiB " in line and " level 32 " in line for line in ladder))
            self.assertIn("group 'ramp only' set-up 3", res.stdout)
            self.assertIn(f"level {PREDICTED[1.10]} (1.10 of the floor) kind ramp", res.stdout)
            self.assertIn("group 'C0' set-up 3", res.stdout)
            self.assertIn("group 'gate under load' set-up 4", res.stdout)
            self.assertIn("L0 STOP RULES:", res.stdout)
            self.assertIn("L0 HARD END: 240 minutes", res.stdout)
            self.assertIn("HARD END: 20", res.stdout)  # a time, not "none given"


class TestRun(unittest.TestCase):
    """A run on the stand-in lane: the check, the levels, each cell once, the void rule and the hard end."""

    def test_the_check_fixes_the_levels_and_the_server_limit_and_each_cell_runs_once(self) -> None:
        with short_tmpdir() as td:
            measured = oh.e1_levels(3.5)
            h = Host(td, levels=measured)
            code, text = h.main("--plan", "e1", *FEW)
            self.assertEqual(code, 0, text)
            check = json.loads(next((h.results / "E61").glob("one_host_e1_vm_check_*.json")).read_text())
            self.assertAlmostEqual(check["kernel_mib_per_vm"], 3.5)
            self.assertEqual(check["anon_mb_per_session"], 200.0)
            self.assertEqual(check["file_mb_per_session"], 10.0)
            self.assertEqual(check["server_own_mb_at_start"], 5120.0)
            self.assertIn("COMPUTED E1 levels: 3.500 MiB", text)
            calls = h.calls()
            tags = [c["env"]["COPACK_RUN_TAG"] for c in calls]
            self.assertEqual(len(tags), len(set(tags)))  # no cell runs twice
            self.assertEqual(calls[0]["env"]["COPACK_SERVER_MAX_MB"], "max")
            self.assertTrue(all(c["env"]["COPACK_SERVER_MAX_MB"] == str(5120 + 3072 + 1024) for c in calls[1:]))
            want = [c for c in oh.e1_plan(42, measured) if not oh.e1_cut(c, oh.e1_skips(oh.parse_args(
                h.argv("--plan", "e1", *FEW))), {0.12, 0.25, 0.75, 1.10})]
            self.assertEqual([int(c["args"][1]) for c in calls[1:]], [c["level"] for c in want])
            rows = h.rows("E61")
            ran = [r for r in rows if not r["not_run_because"]]
            self.assertEqual(len(ran), 1 + len(want))
            for r in ran[1:]:
                self.assertEqual(r["void"], "0", r["void_because"])
                self.assertEqual(r["outside_growth_mb"], "0.0")
                self.assertEqual(r["server_read_kb_delta"], "4")
                self.assertEqual(r["zswap_ratio"], "3.0")
                self.assertEqual(r["open_files"], "asked=65536 harness=65536 standin=65536")
                self.assertTrue(r["between_s"])
                self.assertTrue((h.raw / "runs" / "E61" / r["fast_file"]).is_file())
            skipped = [r for r in rows if r["not_run_because"]]
            self.assertEqual(len(skipped), len(oh.e1_plan(42, measured)) - len(want))

    def test_the_padding_cell_sets_its_variable_and_its_row_says_so(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            code, text = h.main("--plan", "e1", "--vm-kernel-mib", str(oh.E1_PREDICTED_KERNEL_MIB),
                                "--server-start-mb", "5000", "--skip-setups", "1,2,4,5,4C,3A,4G,4E",
                                "--skip-levels", "0.12,0.25,0.75,1.10")
            self.assertEqual(code, 0, text)
            pads = {c["env"]["COPACK_RUN_TAG"].split("_e1_")[1]: c["env"].get("COPACK_E1_GUEST_PAD", "")
                    for c in h.calls()}
            self.assertEqual({k for k, v in pads.items() if v}, {k for k in pads if "_3U_" in f"_{k}"})
            self.assertTrue(any(v == "unique" for v in pads.values()))
            self.assertTrue(any(not v for v in pads.values()))  # set-up 3 and the bursts leave it unset
            rows = [r for r in h.rows("E61") if not r["not_run_because"]]
            self.assertEqual({(r["e1_setup"], r["e1_guest_pad"]) for r in rows if r["e1_setup"] in ("3", "3U")},
                             {("3", ""), ("3U", "unique")})
            # No cell builds a guest image: the first call of the run does, once, and every row copies its record.
            self.assertEqual([c["env"].get("COPACK_E1_BUILD_GUEST", "") for c in h.calls()],
                             ["1"] + [""] * (len(h.calls()) - 1))
            self.assertGreater(len(rows), 2)
            self.assertEqual({r["guest_image"] for r in rows},
                             {"built=0 runtime=mock commit=abc daemon_sha256=d0 image=none packages=0"})

    def test_a_first_call_that_built_no_image_leaves_the_build_to_the_next_call(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            h.scenario(**{"_01_": {"no_build": True, "exit": 1}})
            code, text = h.main("--plan", "e1", "--vm-kernel-mib", str(oh.E1_PREDICTED_KERNEL_MIB),
                                "--server-start-mb", "5000", *FEW)
            self.assertEqual(code, 4, text)
            self.assertEqual([c["env"].get("COPACK_E1_BUILD_GUEST", "") for c in h.calls()][:3], ["1", "1", ""])
            rows = [r for r in h.rows("E61") if not r["not_run_because"]]
            self.assertEqual([bool(r["guest_image"]) for r in rows][:3], [False, True, True])

    def test_three_void_cells_in_a_row_end_the_machine(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            h.scenario(**{"_e1_": {"exit": 1}})
            code, text = h.main("--plan", "e1", "--vm-kernel-mib", str(oh.E1_PREDICTED_KERNEL_MIB),
                                "--server-start-mb", "5000", *FEW)
            self.assertEqual(code, 4, text)
            self.assertIn("3 void cells in a row", text)
            self.assertEqual(len(h.calls()), 3)
            self.assertNotIn("VM16", "".join(c["env"]["COPACK_RUN_TAG"] for c in h.calls()))

    def test_memory_outside_the_groups_makes_a_cell_void_and_swap_bookkeeping_does_not(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            h.scenario(**{"_01_": {"grow_mb": 300}, "_e1_": {"swap_kb": 300 * 1024 * 1024}})
            code, text = h.main("--plan", "e1", "--vm-kernel-mib", str(oh.E1_PREDICTED_KERNEL_MIB),
                                "--server-start-mb", "5000", *FEW)
            self.assertEqual(code, 4, text)
            rows = [r for r in h.rows("E61") if not r["not_run_because"]]
            first = next(r for r in rows if r["e1_order"] == "1")
            self.assertEqual(first["void"], "1")
            self.assertIn("grew by 300.0 MiB", first["void_because"])
            for r in rows:
                if r is not first:
                    self.assertEqual(r["void"], "0", r["void_because"])
                    self.assertEqual(r["swap_bookkeeping_mb"], "225.0")

    def test_a_cell_starts_only_if_it_fits_before_the_hard_end(self) -> None:
        with short_tmpdir() as td:
            h = Host(td, horizon_s=7200.0)
            end = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() + 3600))
            code, text = h.main("--plan", "e1", "--vm-kernel-mib", str(oh.E1_PREDICTED_KERNEL_MIB),
                                "--server-start-mb", "5000", "--end-by", end, *FEW)
            self.assertEqual(code, 5, text)
            self.assertEqual(h.calls(), [])
            rows = h.rows("E61")
            self.assertEqual(len(rows), len(oh.e1_plan(42, PREDICTED)))
            self.assertTrue(all(r["not_run_because"] for r in rows))

    def test_checks_refuse_before_any_call(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            for more, want in ((("--tuned-setting", "nope"), "is no candidate"),
                               (("--vm-kernel-mib", "3.8"), "give --server-start-mb"),
                               (("--skip-setups", "9"), "'9' is no set-up")):
                code, text = h.main("--plan", "e1", *more)
                self.assertEqual(code, 1, text)
                self.assertIn(want, text)
            # A value that names no level ends the script before its checks, with exit code 2.
            code, text = h.main("--plan", "e1", "--skip-levels", "0.3")
            self.assertEqual(code, 2, text)
            self.assertIn("0.3 is no level", text)
            self.assertEqual(h.calls(checks=True), [])

    def test_the_smoke_runs_its_cells_and_judges_its_rules(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)  # the files of the draft levels only: L0's cells run at them, whatever the check gives
            # The T4 check with 48 sessions is late; with 24 it is not. The ramp is too late. Set-up 1 swaps.
            h.scenario(**{"_T4_t4_n48": {"late_s": 5.0, "n_cmds": 20}, "_ramp_": {"send_late": 400.0},
                          "_1_ladder_": {"pswpout": 50}})
            code, text = h.main("--plan", "e1-smoke")
            self.assertEqual(code, 3, text)
            self.assertIn("L0 RULE T4 serves 48 sessions: FAIL", text)
            self.assertIn("L0 RULE T4 serves 24 sessions: PASS", text)
            self.assertIn("L0 T4: 24 sessions on the real server", text)
            self.assertIn("L0 RULE ladder, set-up 3, 32 sessions: PASS: the most wakes from the drive of one "
                          "session: 2", text)
            self.assertIn("L0 RULE ladder, set-up 1, 32 sessions: PASS: pswpout grew by 50", text)
            self.assertIn("L0 RULE ramp only, set-up 3, ", text)
            self.assertIn("send lateness p99 400.0 ms", text)
            self.assertIn("L0 RULE gate under load, set-up 4", text)
            ladder = [c for c in h.calls() if "_ladder_" in c["env"]["COPACK_RUN_TAG"]]
            self.assertTrue(ladder and all(c["env"]["COPACK_SB_CAP_MB"] == "1536" for c in ladder))
            c0 = [r for r in h.rows("E61s", "e1_smoke") if r["e1_group"] == "C0"]
            self.assertEqual([r["e1_precondition_cell"] for r in c0], ["1"])
            # The check measured 3.5 MiB: its levels are printed and kept for the repeats, and L0's own
            # cells ran at the draft levels (1,472 for the ramp, 672 for C0).
            self.assertIn("COMPUTED E1 levels: 3.500 MiB of kernel memory for each live idle VM (measured by the "
                          "16-VM check; the levels of the repeats)", text)
            check = json.loads(next((h.results / "E61s").glob("one_host_e1_smoke_vm_check_*.json")).read_text())
            self.assertEqual(check["levels_from_this_value"]["1.10 of the floor"], oh.e1_levels(3.5)[1.10])
            sizes = {c["env"]["COPACK_RUN_TAG"].split("_e1_")[1].split("_", 1)[1]: int(c["args"][1])
                     for c in h.calls() if "_e1_" in c["env"]["COPACK_RUN_TAG"] and "vm_check" not in
                     c["env"]["COPACK_RUN_TAG"]}
            self.assertEqual(sizes[f"3_ramp_n{PREDICTED[1.10]}"], 1472)
            self.assertEqual(sizes[f"3_c0_n{PREDICTED[0.50]}"], 672)
            # The tuned cell under a soft limit: set-up 1 with memory.high on the ladder's file and limit. It
            # ran, its row says who chose its setting, and both of its rules passed.
            soft = [c for c in h.calls() if c["env"]["COPACK_FC_CONFIG"].endswith("overlay_e1_swap_tuned_memhigh.json")]
            self.assertEqual([(c["args"][1], c["env"]["COPACK_SB_CAP_MB"]) for c in soft], [("32", "1536")])
            self.assertIn("L0 RULE tuned, soft limit, set-up 1, 32 sessions: the soft limit: PASS: tuned_applied 1, "
                          "memory.high 1530000000; counted, and none of them ended the cell: 0 failed commands", text)
            row = [r for r in h.rows("E61s", "e1_smoke") if r["e1_group"] == "tuned, soft limit"]
            self.assertEqual([(r["tuned_chosen_by"], r["screen_name"], r["tuned_memory_high"]) for r in row],
                             [("plan", "memhigh", "1530000000")])
            # Of L0's cells only C0 is a cell of the analysis: it alone has a folder with a cell file.
            cells = sorted((h.results / "E61s" / "cells").iterdir())
            self.assertEqual(len(cells), 1)
            meta = json.loads((cells[0] / "cell.json").read_text())
            self.assertEqual((meta["kind"], meta["tag"], meta["setup"], meta["level"], meta["experiment_id"]),
                             ("precondition", "C0", "3", "0.50", "E61s"))

    def test_a_soft_limit_that_was_not_set_fails_the_tuned_cell(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            h.scenario(**{"_1_ladder_": {"pswpout": 50, "high": "max"}})
            code, text = h.main("--plan", "e1-smoke", "--skip-setups", "2,3,4,5,4C,3A,3U,4G,4E")
            self.assertEqual(code, 3, text)
            self.assertIn("the soft limit: FAIL: tuned_applied 1, memory.high max", text)


ONLY_SETUP_1 = ("--vm-kernel-mib", str(oh.E1_PREDICTED_KERNEL_MIB), "--server-start-mb", "5000",
                "--skip-setups", "2,3,4,5,4C,3A,3U,4G,4E", "--skip-levels", "0.12,0.25,0.75,1.10")
SCREEN_HEAD = "name,failed_share,p95_ms,kernel_values,was_zswap_enabled,tuned_zswap_enabled,tuned_zswap_max,tuned_ksm_merge\n"


def with_offered(text: str, offered: str = "70") -> str:
    """A screen's rows with one more column, the count of offered commands, the same in each row."""
    head, *rows = text.splitlines()
    return "\n".join([head + ",offered"] + [r + "," + offered for r in rows]) + "\n"


class TestTunedScreen(unittest.TestCase):
    """Set-up 1 runs the winner of choose() on the screen's rows, or untuned swap, and the record says why."""

    def test_the_names_are_the_screens_own(self) -> None:
        tool = oh.load_tool(REPO / "analysis" / "tuned_screen.py", "tuned_screen_for_names")
        may_win = [n for n in tool.SCREEN if n not in tool.CANNOT_WIN]
        # Every candidate that may win is a value of --tuned-setting with its overlay file, and the name
        # that the overlay gives a row is the screen's spelling of it.
        self.assertEqual(sorted(may_win), sorted(n for n in oh.E1_TUNED if n != "no_winner"))
        for name in may_win:
            overlay = json.loads((REPO / "scripts" / "one_host" / f"overlay_e1_swap_tuned_{name}.json").read_text())
            self.assertEqual(oh.screen_name_of(overlay), name)
            self.assertIn(oh.screen_name_of(overlay), tool.SCREEN)
        for other in ("overlay_e1_copack.json", "snap_full.json", "overlay_e1_swap_agent.json"):
            self.assertEqual(oh.screen_name_of(json.loads((REPO / "scripts" / "one_host" / other).read_text())), "")
        # The screen's call with those names: rows as this script reads them, one for each candidate.
        rows = [{"name": n, "failed_share": 0.0, "p95_ms": 1000.0 + i, "kernel_values": 0 if n == "untuned" else 1}
                for i, n in enumerate(tool.SCREEN)]
        choice = tool.choose(rows)
        print(f"RESULT the screen's call with the names {', '.join(tool.SCREEN)}: " + " | ".join(choice.lines()[:1]))
        self.assertEqual(choice.winner, "untuned")
        for bad in ("tuned_all8", "swap_tuned", "overlay_e1_swap_tuned_all8", "S1_swap_96g_golden"):
            with self.assertRaises(ValueError):
                tool.choose(rows + [{"name": bad, "failed_share": 0.0, "p95_ms": 1.0, "kernel_values": 1}])

    def test_the_count_of_kernel_values_follows_the_rule(self) -> None:
        self.assertEqual(oh.screen_kernel_values({"name": "untuned", "tuned_zswap_enabled": "Y"}), 0)
        # zswap_cap: zswap on (N -> Y) and the pool's cap (max -> 1 GiB).
        self.assertEqual(oh.screen_kernel_values({"name": "zswap_cap", "was_zswap_enabled": "N",
                                                  "tuned_zswap_enabled": "Y", "tuned_zswap_max": "1073741824"}), 2)
        # zswap writes max to a fresh cgroup's memory.zswap.max: no change. A host value already on: no change.
        self.assertEqual(oh.screen_kernel_values({"name": "zswap", "was_zswap_enabled": "Y",
                                                  "tuned_zswap_enabled": "Y", "tuned_zswap_max": "max"}), 0)
        # KSM: its host value, and 1 for the process flag.
        self.assertEqual(oh.screen_kernel_values({"name": "ksm", "was_ksm_run": "0", "tuned_ksm_run": "1",
                                                  "tuned_ksm_merge": "1"}), 2)

    def screen(self, td: Path, text: str) -> Path:
        path = td / "screen.csv"
        # Each row with its count of offered commands (70): a row with no count is refused.
        path.write_text(with_offered(SCREEN_HEAD + text), encoding="utf-8")
        return path

    def test_the_winner_runs_and_its_lines_are_in_the_record(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            # all8 is fastest; memhigh is within 10% with one kernel value; zswap_cap's count comes from its columns.
            path = self.screen(td, "untuned,0.0,2000,0,,,,\nall8,0.0,1000,9,,,,\nmemhigh,0.0,1090,1,,,,\n"
                                   "zswap_cap,0.002,1050,,N,Y,1073741824,\nswapdrive,0.0,500,1,,,,\n")
            # Five of the eleven names, with no run tags: a repeat takes them only with a reason.
            code, text = h.main("--plan", "e1", "--tuned-screen", str(path), *ONLY_SETUP_1)
            self.assertEqual(code, 1, text)
            self.assertIn("6 of the screen's 11 candidates have no row: zswap, zswap_memhigh, noreadahead, "
                          "swappiness100, ksm, nomglru", text)
            self.assertEqual(h.calls(checks=True), [])
            code, text = h.main("--plan", "e1", "--tuned-screen", str(path), "--tuned-reason", "a test: a part of a "
                                "screen", *ONLY_SETUP_1)
            self.assertEqual(code, 0, text)
            self.assertIn("TUNED SCREEN: tuned line: memhigh: p95 1090 ms is within 10% of the best", text)
            calls = [c for c in h.calls() if "_1_" in c["env"]["COPACK_RUN_TAG"]]
            self.assertTrue(calls)
            self.assertTrue(all(c["env"]["COPACK_FC_CONFIG"].endswith("overlay_e1_swap_tuned_memhigh.json")
                                for c in calls))
            record = json.loads(next((h.results / "E61").glob("one_host_e1_tuned_choice_*.json")).read_text())
            self.assertEqual((record["winner"], record["setting_of_set_up_1"], record["any_held"]),
                             ("memhigh", "memhigh", True))
            self.assertEqual((record["missing_names"], record["tuned_reason"], len(record["foreign_rows"])),
                             (["zswap", "zswap_memhigh", "noreadahead", "swappiness100", "ksm", "nomglru"],
                              "a test: a part of a screen", 5))
            self.assertEqual([(r["name"], r["run_tag"], r["void"]) for r in record["rows"]][0], ("untuned", "", ""))
            # The record says who chose, and with which tool: the tree's own rule, by its path and checksum.
            self.assertEqual((record["chosen_by"], record["tool"]), ("screen", "analysis/tuned_screen.py"))
            self.assertEqual(record["tool_sha256"],
                             hashlib.sha256((REPO / "analysis" / "tuned_screen.py").read_bytes()).hexdigest())
            self.assertEqual({r["tuned_chosen_by"] for r in h.rows("E61") if r["e1_setup"] == "1"
                              and not r["not_run_because"]}, {"screen"})
            self.assertEqual({r["tuned_chosen_by"] for r in h.rows("E61") if r["e1_setup"] != "1"}, {""})
            self.assertEqual(record["lines"][0][:len("tuned line: memhigh")], "tuned line: memhigh")
            self.assertTrue(any(line.startswith("lost: zswap_cap: why: within 10% of the best, but it changes 2")
                                for line in record["lines"]))
            self.assertTrue(any(line.startswith("lost: swapdrive: why: cannot win") for line in record["lines"]))
            self.assertEqual({r["e1_label"] for r in h.rows("E61") if r["e1_setup"] == "1"},
                             {"tuned swap (memhigh), stock server"})
            # Each row of set-up 1 carries the setting's name as the screen spells it.
            self.assertEqual({r["screen_name"] for r in h.rows("E61") if r["e1_setup"] == "1"
                              and not r["not_run_because"]}, {"memhigh"})

    def test_with_no_valid_winner_the_line_is_untuned_swap_and_named_so(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            path = self.screen(td, "untuned,0.05,2000,0,,,,\nall8,0.02,1000,9,,,,\n")
            code, text = h.main("--plan", "e1", "--tuned-screen", str(path), "--tuned-reason", "a test", *ONLY_SETUP_1)
            self.assertEqual(code, 0, text)
            self.assertIn("TUNED SCREEN: tuned line: untuned: untuned swap, because no candidate that may win held "
                          "its sessions", text)
            calls = [c for c in h.calls() if "_1_" in c["env"]["COPACK_RUN_TAG"]]
            self.assertTrue(calls and all(c["env"]["COPACK_FC_CONFIG"].endswith("overlay_e1_swap_tuned_untuned.json")
                                          for c in calls))
            self.assertEqual({r["e1_label"] for r in h.rows("E61") if r["e1_setup"] == "1"},
                             {"untuned swap, stock server: the screen gave no valid winner"})
            record = json.loads(next((h.results / "E61").glob("one_host_e1_tuned_choice_*.json")).read_text())
            self.assertEqual((record["setting_of_set_up_1"], record["any_held"]), ("no_winner", False))

    def test_a_screen_and_a_name_together_or_a_bad_screen_are_refused(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            path = self.screen(td, "untuned,0.0,2000,0,,,,\n")
            code, text = h.main("--plan", "e1", "--tuned-screen", str(path), "--tuned-setting", "all8", *ONLY_SETUP_1)
            self.assertEqual(code, 1, text)
            self.assertIn("give --tuned-setting or --tuned-screen, not both", text)
            bad = self.screen(td, "untuned,1.5,2000,0,,,,\n")
            code, text = h.main("--plan", "e1", "--tuned-screen", str(bad), *ONLY_SETUP_1)
            self.assertEqual(code, 1, text)
            self.assertIn("give no choice", text)
            self.assertEqual(h.calls(checks=True), [])


class TestRowsAndFolders(unittest.TestCase):
    """A counted loss is no gap in the sum; an E1 run has a results folder of its own; the fleet build."""

    def test_a_counted_loss_does_not_make_the_turn_sum_short(self) -> None:
        row = {"end_cause": "target_reached", "n_agents": "2", "errors": "0", "completed_turns": "4",
               "unstarted_turns": "1", "open_turns": "0", "horizon_ms": "1200000", "verified_agents": "1",
               "oom_kills": "0", "freeze_rollbacks": "0"}
        held, why = oh.held_fleet_replay(row, 2, 0, planned=8, tool_agents=2)
        self.assertFalse(held)
        self.assertIn("4 turns answered and 1 cut at the horizon, of 8 planned", why)  # the text of before
        held, why = oh.held_fleet_replay(dict(row, lost_turns="3", lost_sessions="1"), 2, 0, planned=8, tool_agents=2)
        self.assertTrue(held, why)
        held, why = oh.held_fleet_replay(dict(row, lost_turns="2", lost_sessions="1"), 2, 0, planned=8, tool_agents=2)
        self.assertIn("4 turns answered and 1 cut at the horizon, 2 of lost sessions, of 8 planned", why)

    def test_an_e1_run_needs_a_results_folder_of_its_own(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            (h.results / "E61").mkdir(parents=True)
            (h.results / "E61" / "messy.csv").write_text("x\n")
            code, text = h.main("--plan", "e1", *ONLY_SETUP_1)
            self.assertEqual(code, 1, text)
            self.assertIn("holds messy.csv: an E1 run writes into a folder of its own", text)
            self.assertEqual(h.calls(checks=True), [])

    def build(self, td: Path, h: "Host", fail: bool) -> tuple[int, str]:
        built = td / "built"
        code = "import sys; sys.exit(1)" if fail else \
            "import shutil, sys; shutil.copytree(sys.argv[1], sys.argv[2], dirs_exist_ok=True)"
        command = [sys.executable, "-c", code, str(td / "fleets"), str(built)]
        (td / "slim").mkdir(exist_ok=True)
        (td / "slim" / "sessions.index.tsv").write_text("x\n")
        with mock.patch.object(oh.E1Run, "fleets_build_command", lambda self: command):
            return h.main("--plan", "e1", "--build-fleets", str(td / "slim"), "--fleet-dir", str(built),
                          *ONLY_SETUP_1)

    def test_the_fleet_files_are_built_and_checked_before_the_first_cell(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            code, text = self.build(td, h, fail=False)
            self.assertEqual(code, 0, text)
            self.assertIn("E1 FLEETS: ", text)
            self.assertTrue(all(c["env"]["COPACK_FLEET_FILE"].startswith(str(td / "built")) for c in h.calls()))

    def test_a_build_that_fails_stops_the_run_before_any_cell(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            code, text = self.build(td, h, fail=True)
            self.assertEqual(code, 1, text)
            self.assertIn("the build of the fleet files ended with exit code 1", text)
            self.assertEqual(h.calls(checks=True), [])


KNOWN = ("--vm-kernel-mib", str(oh.E1_PREDICTED_KERNEL_MIB), "--server-start-mb", "5000")


class TestIdsSwitchesAndRamRule(unittest.TestCase):
    """The run script's ids, switches of the shell, the choice by name, the RAM rule's parts."""

    def test_each_default_id_is_one_that_the_harness_takes(self) -> None:
        from copack_agents import provenance

        # One id for each plan. No one-cell launch exists, so no id is kept for one.
        self.assertEqual(oh.E1_EXPERIMENT_IDS, {"e1": "E61", "e1-smoke": "E61s", "e1-screen": "E61t", "e1-packing": "E61p"})
        self.assertNotIn("L2)", code_of(ONE_HOST)[code_of(ONE_HOST).index("E1_EXPERIMENT_IDS = "):])
        self.assertNotIn("one-cell", code_of(ONE_HOST))
        for plan in oh.E1_PLANS:
            args = oh.parse_args(["--plan", plan, "--harness", "replay"])
            self.assertEqual(args.experiment_id, oh.E1_EXPERIMENT_IDS[plan])
        for exp in oh.E1_EXPERIMENT_IDS.values():
            with mock.patch.dict(os.environ, {"COPACK_EXPERIMENT_ID": exp}):
                self.assertEqual(provenance.experiment_id(), exp)
            self.assertIsNotNone(re.fullmatch(oh.EXPERIMENT_ID_FORM, exp))
        # The form of the script is the harness's own, and an id of another form is refused before any call.
        self.assertEqual(oh.EXPERIMENT_ID_FORM, provenance._EXPERIMENT_ID.pattern)
        with short_tmpdir() as td:
            h = Host(td)
            for bad in ("E1", "E1-L0", "E611", "e61", "E6"):
                with mock.patch.dict(os.environ, {"COPACK_EXPERIMENT_ID": bad}):
                    with self.assertRaises(provenance.ProvenanceError):
                        provenance.experiment_id()
                code, text = h.main("--plan", "e1", "--experiment-id", bad, *KNOWN, *FEW)
                self.assertEqual(code, 1, text)
                self.assertIn(f"--experiment-id '{bad}' is no id that the harness takes", text)
            self.assertEqual(h.calls(checks=True), [])
            # The lane gets the default as COPACK_EXPERIMENT_ID.
            code, text = h.main("--plan", "e1", *KNOWN, *FEW)
            self.assertEqual(code, 0, text)
            self.assertEqual({c["env"]["COPACK_EXPERIMENT_ID"] for c in h.calls()}, {"E61"})

    def test_a_switch_of_the_shell_does_not_change_the_cells(self) -> None:
        shell = {"COPACK_DISCARD": "0", "COPACK_DROP_CACHE_FILES": "", "COPACK_STANDIN_PORT": "9999",
                 "COPACK_E1_BUILD_GUEST": "0", "COPACK_E1_GUEST_PAD": "unique", "COPACK_REAL_AGENTS": "7"}
        for name in shell:
            self.assertIn(name, oh.E1_LANE_SWITCHES)
        with short_tmpdir() as td:
            h = Host(td)
            with mock.patch.dict(os.environ, shell):
                code, text = h.main("--plan", "e1", *KNOWN, *FEW)
            self.assertEqual(code, 0, text)
            for call in h.calls(checks=True):
                env = call["env"]
                for name in ("COPACK_DISCARD", "COPACK_DROP_CACHE_FILES", "COPACK_STANDIN_PORT"):
                    self.assertNotIn(name, env, name)
                self.assertEqual(env["COPACK_REAL_AGENTS"], "48")
                self.assertNotIn("COPACK_E1_GUEST_PAD", env)  # FEW runs no cell with unique padding

    def test_the_parent_group_of_the_option_reaches_the_lane_and_the_rule(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            code, text = h.main("--plan", "e1", "--parent-cgroup", "zzz", *KNOWN, *FEW)
            self.assertEqual(code, 0, text)  # the rule read the group that the lane made: no cell is void
            self.assertEqual({c["env"]["COPACK_PARENT_CGROUP"] for c in h.calls(checks=True)}, {"zzz"})
            self.assertTrue((h.cgroup / "zzz" / "sandboxes").is_dir())
            self.assertFalse((h.cgroup / "copack_colo").exists())

    def test_nothing_but_the_screen_picks_set_up_1_without_a_reason(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            code, text = h.main("--plan", "e1", "--tuned-setting", "ksm", *ONLY_SETUP_1)
            self.assertEqual(code, 1, text)
            self.assertIn("a real run takes that only with --tuned-reason", text)
            self.assertEqual(h.calls(checks=True), [])
            # With a reason it runs, and the record and each row of set-up 1 say that a name chose.
            code, text = h.main("--plan", "e1", "--tuned-setting", "ksm", "--tuned-reason", "the screen is not in",
                                *ONLY_SETUP_1)
            self.assertEqual(code, 0, text)
            record = json.loads(next((h.results / "E61").glob("one_host_e1_tuned_choice_*.json")).read_text())
            self.assertEqual(record, {"chosen_by": "name", "reason": "the screen is not in",
                                      "setting_of_set_up_1": "ksm", "overlay": "overlay_e1_swap_tuned_ksm.json"})
            self.assertEqual({r["tuned_chosen_by"] for r in h.rows("E61") if r["e1_setup"] == "1"
                              and not r["not_run_because"]}, {"name"})
            # A plan without set-up 1 needs neither, and writes no record.
            (td / "second").mkdir()
            h2 = Host(td / "second")
            code, text = h2.main("--plan", "e1", *KNOWN, *FEW)
            self.assertEqual(code, 0, text)
            self.assertEqual(list((h2.results / "E61").glob("one_host_e1_tuned_choice_*.json")), [])

    def test_a_real_run_chooses_with_the_trees_rule_and_no_other_file(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            other = td / "other_rule.py"
            other.write_text("class C:\n    winner = 'ksm'\n    any_held = True\n    reason = 'mine'\n"
                             "    def lines(self):\n        return ['mine']\n\ndef choose(rows):\n    return C()\n")
            screen = td / "screen.csv"
            screen.write_text(SCREEN_HEAD + "untuned,0.0,2000,0,,,,\n", encoding="utf-8")
            code, text = h.main("--plan", "e1", "--tuned-screen", str(screen), "--tuned-screen-tool", str(other),
                                *ONLY_SETUP_1)
            self.assertEqual(code, 1, text)
            self.assertIn("is not the tree's own", text)
            self.assertEqual(h.calls(checks=True), [])

    def test_the_parts_of_the_growth_outside_the_parent(self) -> None:
        cases = (
            # (the scenario of cell 01, void, the three growths in MiB: total, page cache, the rest)
            ({"grow_mb": 300}, True, ("300.0", "0.0", "300.0")),
            ({"cache_mb": 300}, True, ("300.0", "300.0", "0.0")),  # the total counts page cache, on purpose
            ({"cache_mb": 200, "grow_mb": 50}, False, ("250.0", "200.0", "50.0")),
            # Page cache that the kernel drops hides a growth of the rest in the total: the rest has its own limit.
            ({"hidden_mb": 300}, True, ("0.0", "0.0", "300.0")),
            # A growth that is there in the middle of the cell only: the growth is the peak less the first sample.
            ({"spike_mb": 300}, True, ("300.0", "0.0", "300.0")),
            # A swap area that is switched on in the cell: its bookkeeping (225 MiB for 300 GiB) is not a growth.
            ({"grow_mb": 325, "swap_kb_late": 300 * 1024 * 1024}, False, ("100.0", "0.0", "100.0")),
        )
        for i, (change, void, growths) in enumerate(cases):
            with self.subTest(change=change), short_tmpdir() as td:
                h = Host(td)
                h.scenario(**{"_01_": change})
                code, text = h.main("--plan", "e1", *KNOWN, *FEW)
                self.assertEqual(code, 4 if void else 0, text)
                first = next(r for r in h.rows("E61") if r["e1_order"] == "1")
                self.assertEqual(first["void"], str(int(void)), first["void_because"])
                self.assertEqual((first["outside_growth_mb"], first["outside_cache_growth_mb"],
                                  first["outside_rest_growth_mb"]), growths)
                if change.get("hidden_mb"):
                    self.assertIn("that is not page cache grew by 300.0 MiB", first["void_because"])
                if change.get("swap_kb_late"):
                    self.assertEqual(first["swap_bookkeeping_mb"], "225.0")

    def test_a_row_of_another_mode_or_another_fleet_file_is_void(self) -> None:
        for change, want in (({"mode": "dram"}, "the row's sandbox_mode is dram, the overlay's copack"),
                             ({"sha": "0" * 16}, "the row's workload_sha is 0000000000000000, the table's ")):
            with self.subTest(change=change), short_tmpdir() as td:
                h = Host(td)
                h.scenario(**{"_01_": change})
                code, text = h.main("--plan", "e1", *KNOWN, *FEW)
                self.assertEqual(code, 4, text)
                rows = [r for r in h.rows("E61") if not r["not_run_because"]]
                self.assertEqual([r["void"] for r in rows], ["1"] + ["0"] * (len(rows) - 1))
                self.assertIn(want, rows[0]["void_because"])

    def test_a_measured_level_with_no_fleet_file_stops_the_run_before_the_first_repeat(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)  # the files of the draft levels; the check's 3.5 MiB gives other levels
            code, text = h.main("--plan", "e1", *FEW)
            self.assertEqual(code, 1, text)
            self.assertIn("a check of the cells at the measured levels failed. No repeat starts", text)
            self.assertIn(f"main at {oh.e1_levels(3.5)[0.50]} sessions", text)
            self.assertEqual(len(h.calls()), 1)  # the 16-VM check, and no cell
            self.assertIn("vm_check", h.calls()[0]["env"]["COPACK_RUN_TAG"])

    def test_the_16_vm_check_reads_at_t0_when_the_row_gives_it(self) -> None:
        # The stand-in's group has 56 MiB of kernel memory at t0, 64 MiB 5 s after the last command's end, and
        # 80 MiB at its peak. The levels follow from the second reading: 4.0 MiB for each VM.
        with short_tmpdir() as td:
            measured = oh.e1_levels(4.0)
            h = Host(td, levels=measured)
            h.scenario(**{"vm_check": {"after_mb": 64.0, "kernel_peak_mb": 80.0}})
            code, text = h.main("--plan", "e1", *FEW)
            self.assertEqual(code, 0, text)
            check = json.loads(next((h.results / "E61").glob("one_host_e1_vm_check_*.json")).read_text())
            self.assertEqual((check["kernel_reading"], check["kernel_mb"], check["kernel_peak_of_window_mb"],
                              check["kernel_mib_per_vm"], check["kernel_mib_per_vm_at_t0"],
                              check["kernel_mib_per_vm_peak_of_window"]),
                             ("after_tools", 64.0, 80.0, 4.0, 3.5, 5.0))
            self.assertIn("COMPUTED E1 levels: 4.000 MiB", text)
            self.assertIn("Beside it: 3.500 MiB for each VM at t0", text)
            # The plan's upper bound: the page tables of the whole guest, 1.902 MiB more.
            self.assertAlmostEqual(check["upper_bound_extra_mib"], 2 * (672 - 185) * 256 * 8 / MIB, places=6)
            self.assertAlmostEqual(check["kernel_mib_per_vm_upper_bound"], 4.0 + check["upper_bound_extra_mib"], places=5)
            # Both readings with their times and the parts of memory.stat in KiB; the second after the first.
            first, second = check["reading_at_t0"], check["reading_after_tools"]
            self.assertEqual((first["kernel_mb"], second["kernel_mb"]), (56.0, 64.0))
            self.assertEqual((first["pagetables_kb"], second["pagetables_kb"]), (56 * 1024 // 4, 64 * 1024 // 4))
            self.assertEqual(set(first), {"mono_ms", "kernel_mb", "kernel_mib_per_vm", "pswpout", "pagetables_kb",
                                          "slab_unreclaimable_kb", "slab_reclaimable_kb", "kernel_stack_kb",
                                          "pgscan", "pgsteal"})
            # The group's reclaim counts at both readings, as memory.stat has them: recorded, and read by no rule.
            self.assertEqual((first["pgscan"], second["pgscan"], first["pgsteal"], second["pgsteal"]), (56, 64, 30, 30))
            self.assertIn("reclaim counts of `sandboxes` in memory.stat, recorded only", text)
            self.assertGreater(second["mono_ms"], first["mono_ms"])
            self.assertGreaterEqual(second["mono_ms"], check["last_command_end_mono_ms"] + 5000.0)
            self.assertLess(second["mono_ms"], float(check["t0_mono_ms"]) + check["fleet_horizon_ms"])
            self.assertEqual(check["limit_mb"], oh.J_CAP_MB)  # under the T4 check's limit
            # The check ran its own fleet file of 16 sessions with the harness's settle option, all on the real
            # server, and the record keeps the harness's account of the settle step.
            call = h.calls()[0]
            # 16 sessions, 0 of them real: the stand-in answers every one.
            self.assertEqual((call["args"][1], call["env"]["COPACK_REAL_AGENTS"], call["env"]["COPACK_SEED"]),
                             ("16", "0", "42"))
            self.assertEqual((check["answers_from"], check["real_agents"], check["standin_exit_code"]),
                             ("standin", 0, "0"))
            self.assertIn("E1 16-VM CHECK: the answers came from the standin (0 real sessions). The stand-in's exit "
                          "code: 0.", text)
            row = next(r for r in h.rows("E61") if r["e1_setup"] == "VM16")
            self.assertEqual((row["answers_from"], row["e1_real_agents"], row["standin_exit_code"]), ("standin", "0", "0"))
            # The main cells keep their 48 real sessions, and the level with every session real has no stand-in.
            cells = [r for r in h.rows("E61") if r["e1_setup"] != "VM16" and not r["not_run_because"]]
            self.assertEqual({(r["e1_real_agents"], r["answers_from"]) for r in cells},
                             {("48", "real_and_standin"), ("48", "real")})
            self.assertEqual({c["env"]["COPACK_REAL_AGENTS"] for c in h.calls()[1:]}, {"48"})
            self.assertTrue(call["env"]["COPACK_FLEET_FILE"].endswith("e1-vm16-n16-s42.json"))
            self.assertIn(f"--settle-cap-s {oh.E1_CHECK_SETTLE_CAP_S}", call["env"]["COPACK_HARNESS_EXTRA"])
            self.assertFalse(any("--settle-cap-s" in c["env"]["COPACK_HARNESS_EXTRA"] for c in h.calls()[1:]))
            self.assertEqual((check["fleet_file"], check["settle_capped"], check["settle_s"]),
                             ("e1-vm16-n16-s42", "0", "2.5"))
            self.assertEqual(float(check["t0_mono_ms"]), round(float(check["t0_mono_ms"]), 6))  # ms, 6 places at most

    def test_no_plan_sets_levels_from_a_peak_reading(self) -> None:
        # A row with no t0 leaves only the peak over the window. Each plan with a 16-VM check records it,
        # names it, sets no level from it, and runs no cell.
        for plan, kind, exp in (("e1", "e1", "E61"), ("e1-smoke", "e1_smoke", "E61s"), ("e1-screen", "e1_screen", "E61t")):
            with self.subTest(plan=plan), short_tmpdir() as td:
                h = Host(td, levels=oh.e1_levels(5.0) if plan != "e1-smoke" else PREDICTED)
                h.scenario(**{"vm_check": {"no_t0": True, "kernel_peak_mb": 80.0}})
                code, text = h.main("--plan", plan, *(FEW if plan == "e1" else ()))
                self.assertIn("which is not an idle reading. No level is set from a peak", text)
                self.assertIn("so the levels are not known and no repeat starts", text)
                if plan == "e1-smoke":
                    # L0's own cells run at the draft levels: a void check is a failed stop rule, and L0 runs on
                    # and ends with exit code 3, so that no repeat starts without a value.
                    self.assertEqual(code, 3, text[-800:])
                    self.assertIn("L0 RULE the 16-VM check: FAIL", text)
                    self.assertGreater(len(h.calls()), 1)
                    self.assertIn("L0: a stop rule failed (the 16-VM check", text)
                else:
                    self.assertEqual(code, 4, text)
                    self.assertEqual(len(h.calls()), 1)  # the check, and no cell
                check = json.loads(next((h.results / exp).glob(f"one_host_{kind}_vm_check_*.json")).read_text())
                self.assertEqual((check["kernel_reading"], check["kernel_mb"], check["kernel_mib_per_vm"],
                                  check["kernel_mib_per_vm_peak_of_window"], check["levels_from_this_value"]),
                                 ("peak_of_window", None, None, 5.0, {}))
                self.assertNotIn("measured by the 16-VM check", text)  # no level from the check

    def test_the_two_readings_and_a_t0_before_the_first_sample(self) -> None:
        series = [(1_000_000_000 * (i + 1), 10 * (i + 1), {"pagetables": 4096 * (i + 1)}, 7) for i in range(8)]  # 1 s .. 8 s

        def read(t0, last_end_ms=None, horizon_ms=None):
            got = oh.kernel_reading(series, {"t0_mono_ms": t0}, last_end_ms, horizon_ms)
            return (got["key"], got["first"] and got["first"]["bytes"], got["second"] and got["second"]["bytes"])

        self.assertEqual(read("3000.0"), ("at_t0", 30, None))
        self.assertEqual(read("2999.999999"), ("at_t0", 30, None))
        self.assertEqual(read("8000.000001"), ("peak_of_window", None, None))  # after the last sample
        for bad in ("", "x", "nan", "inf", None):
            self.assertEqual(read(bad), ("peak_of_window", None, None), bad)
        # A t0 before the first sample (0, a negative stamp, a stamp of another clock) is refused.
        for t0 in ("0", "-5.0", "999.0", "999.999999"):
            self.assertEqual(read(t0), ("t0_before_window", None, None), t0)
        self.assertEqual(read("1000.0"), ("at_t0", 10, None))
        # The second: the first sample at least 5 s after the last command's end, before t0 + the horizon.
        self.assertEqual(read("2000.0", 1000.0, 100_000.0), ("at_t0", 20, 60))       # 1 + 5 = 6 s
        self.assertEqual(read("2000.0", 1000.000001, 100_000.0), ("at_t0", 20, 70))  # just past 6 s
        self.assertEqual(read("2000.0", 1000.0, 4000.0), ("at_t0", 20, None))        # t0 + horizon = 6 s: not before it
        self.assertEqual(read("2000.0", 1000.0, 4000.000001), ("at_t0", 20, 60))
        self.assertEqual(read("2000.0", 3500.0, 100_000.0), ("at_t0", 20, None))     # 8.5 s: after the last sample
        got = oh.kernel_reading(series, {"t0_mono_ms": "2000.0"}, 1000.0, 100_000.0)
        self.assertEqual((got["second"]["parts"], got["second"]["pswpout"], got["second"]["ns"]),
                         ({"pagetables": 4096 * 6}, 7, 6_000_000_000))
        # The last command's end: run_start_mono_ms + 1,000 x the largest end_s; rows with no end are left out.
        rows = [{"end_s": "10.5"}, {"end_s": ""}, {"end_s": "12.25"}]
        self.assertEqual(oh.last_command_end_ms(rows, {"run_start_mono_ms": "100.0"}), 12350.0)
        self.assertIsNone(oh.last_command_end_ms([{"end_s": ""}], {"run_start_mono_ms": "100.0"}))
        self.assertIsNone(oh.last_command_end_ms(rows, {}))

    def test_a_slow_real_server_cannot_make_the_16_vm_check_void(self) -> None:
        # The stand-in lane's model: a real server that is slow makes each session that it answers late, here by
        # 2,000 s, far past the horizon. The check sends 0 sessions to the real server, so no session is late, the
        # second reading is taken, and the levels are set. (With 16 real sessions the check was void.)
        for plan, exp, kind, more, want in (("e1", "E61", "e1", FEW, 0), ("e1-screen", "E61t", "e1_screen", (), 0),
                                            ("e1-smoke", "E61s", "e1_smoke", (), 0)):
            with self.subTest(plan=plan), short_tmpdir() as td:
                h = Host(td, levels=PREDICTED if plan == "e1-smoke" else oh.e1_levels(3.5))
                kernel_files(td / "sys", h.proc)
                h.scenario(**{"vm_check": {"real_slow_ms": 2_000_000}, "_1_ladder_": {"pswpout": 50}})
                code, text = h.main("--plan", plan, "--sys-root", str(td / "sys"), *more)
                check = json.loads(next((h.results / exp).glob(f"one_host_{kind}_vm_check_*.json")).read_text())
                self.assertNotIn("no second reading", text)  # a slow real server must not void the check here
                self.assertEqual((check["kernel_reading"], check["kernel_mib_per_vm"], check["failed_because"]),
                                 ("after_tools", 3.5, []), text[-600:])
                self.assertEqual(check.get("answers_from"), "standin")
                self.assertEqual(code, want, text[-800:])
                self.assertGreater(len(h.calls()), 1)
        # The model itself: the same slow server with real sessions leaves no second reading.
        self.assertEqual(oh.E1_CHECK_REAL_AGENTS, 0)
        self.assertEqual([oh.answers_from(16, x) for x in (0, "0", 16, 48, 8, "", None, "x")],
                         ["standin", "standin", "real", "real", "real_and_standin", "", "", ""])
        self.assertEqual([oh.answers_from(n, 48) for n in (24, 48, 49, 672)],
                         ["real", "real", "real_and_standin", "real_and_standin"])

    def test_a_count_of_0_real_sessions_does_not_read_as_48(self) -> None:
        # The rule on the stand-in's end reads the row's count of real sessions. A row with 0 has a stand-in for
        # every session; it must not read as "not written" (48), which would skip the rule for a cell of 32.
        with short_tmpdir() as td:
            run = oh.E1Run(oh.parse_args(["--plan", "e1-smoke", "--harness", "replay", "--results-dir", str(td)]), [42], {})
            cell = {"group": "ladder", "setup": "3", "level": 32, "kind": "other", "share": None}
            for real, code, want in (("0", "3", [False]), ("0", "0", [True]), ("", "3", []), ("48", "3", []),
                                     ("16", "3", [False])):
                run.verdicts.clear()
                with contextlib.redirect_stdout(io.StringIO()):
                    run.judge_smoke_cell(cell, {"void": 0, "void_because": "", "e1_real_agents": real,
                                                "standin_exit_code": code})
                got = [ok for name, ok, _ in run.verdicts if name.endswith("the stand-in's end")]
                self.assertEqual(got, want, (real, code))

    def test_the_second_reading_counts_only_for_16_whole_idle_sessions(self) -> None:
        # Each of these voids the check: the run ends with exit code 4 after the check and sets no level.
        for change, word in (({"verified": 15}, "verified_agents 15"), ({"lost": 1}, "lost_sessions 1"),
                             ({"freezes": 2}, "freezes 2"), ({"live": 15}, "15 live VMs at its peak"),
                             ({"swap_after": 3}, "pswpout grew by 3 between the two readings"),
                             # The last command ended long after the sampler stopped: no sample 5 s after it.
                             ({"end_late_ms": -2_000_000}, "no second reading after the sessions' guest commands")):
            with self.subTest(change=change), short_tmpdir() as td:
                h = Host(td, levels=oh.e1_levels(3.5))
                h.scenario(**{"vm_check": change})
                code, text = h.main("--plan", "e1", *FEW)
                self.assertEqual(code, 4, text[-800:])
                self.assertIn(word, text)
                self.assertEqual(len(h.calls()), 1)
                check = json.loads(next((h.results / "E61").glob("one_host_e1_vm_check_*.json")).read_text())
                self.assertEqual((check["kernel_mib_per_vm"], check["levels_from_this_value"]), (None, {}))
                self.assertNotIn("COMPUTED E1 levels", text)
        # The stand-in's exit code 3 (an answer left late) is recorded and printed, and the check is not void.
        with short_tmpdir() as td:
            h = Host(td, levels=oh.e1_levels(3.5))
            h.scenario(**{"vm_check": {"standin_rc": 3}})
            code, text = h.main("--plan", "e1", *FEW)
            self.assertEqual(code, 0, text[-800:])
            self.assertIn("The stand-in's exit code: 3: not a clean end (3: an answer left late). It is recorded, and "
                          "it does not make the check void", text)
            check = json.loads(next((h.results / "E61").glob("one_host_e1_vm_check_*.json")).read_text())
            self.assertEqual((check["standin_exit_code"], check["kernel_mib_per_vm"], check["failed_because"]),
                             ("3", 3.5, []))
        # In L0 a check with no second reading (the last command ended too late) is a failed stop rule: the
        # cells run on at the draft levels, and L0 ends with exit code 3.
        with short_tmpdir() as td:
            h = Host(td)
            h.scenario(**{"vm_check": {"end_late_ms": -2_000_000}})
            code, text = h.main("--plan", "e1-smoke")
            self.assertEqual(code, 3, text[-800:])
            self.assertIn("L0 RULE the 16-VM check: FAIL: the 16-VM check gave no kernel memory of one VM", text)
            self.assertIn("no second reading after the sessions' guest commands: no sample from 5 s after the last "
                          "command's end", text)
            self.assertEqual(len([c for c in h.calls() if "vm_check" not in c["env"]["COPACK_RUN_TAG"]]),
                             len([c for c in oh.e1_smoke_plan(42, PREDICTED, oh.E1_SMOKE_LIMIT_MB)
                                  if c["setup"] != "5"]))  # set-up 5 needs the probe's line
        # A t0 before the first sample voids it too.
        with short_tmpdir() as td:
            h = Host(td, levels=oh.e1_levels(3.5))
            h.scenario(**{"vm_check": {"t0": 0.0}})
            code, text = h.main("--plan", "e1", *FEW)
            self.assertEqual(code, 4, text[-800:])
            self.assertIn("a t0 before the first sample", text)

    def test_the_smoke_reads_the_stand_ins_end_and_the_clock_columns(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            h.scenario(**{"_c0_": {"standin_rc": 3}})
            with mock.patch.dict(os.environ, {"STANDIN_REQUEST_COLUMNS": "schema,run_id,submit_s,end_s"}):
                code, text = h.main("--plan", "e1-smoke")
            self.assertEqual(code, 3, text)
            self.assertIn("L0 RULE C0, set-up 3, 672 sessions: the stand-in's end: FAIL: exit code 3: its end line is "
                          "not clean", text)
            self.assertIn(f"L0 RULE ramp only, set-up 3, {PREDICTED[1.10]} sessions: the stand-in's end: PASS", text)
            self.assertIn("clock columns: FAIL: missing: ttft_ms of requests.csv", text)
            # A cell whose sessions all use the real server has no stand-in, and no rule on one.
            self.assertNotIn("ladder, set-up 3, 32 sessions: the stand-in's end", text)
            rows = [r for r in h.rows("E61s", "e1_smoke") if not r["not_run_because"]]
            self.assertEqual({(r["nofile_soft"], r["nofile_hard"], r["open_files"]) for r in rows},
                             {("65536", "65536", "asked=65536 harness=65536 standin=65536")})


LANE_STEPS = r'''
set -euo pipefail
sudo() { echo "$*" >> "$TD/sudo.log"; "$@"; }
fstrim() { echo "fstrim $*"; }
show() { echo "SHOW $*"; }
PY=python3; PRINT=0; E1=1; RUNTIME=mock; N=64; STAMP=t; RAW_DIR="$TD/raw"; CG="$TD/cg"
COPACK_ENV=("A=b"); COPACK_PARENT_CGROUP=copack_colo; SB_PARENT=copack_colo/sandboxes; SERVER_CHILD=server
SERVER_MAX_BYTES=9663676416; SB_CAP_MB=5120; DISCARD=1; DROP_FILES="$TD/golden:$TD/kernel"
RUN_RECORD="$TD/record.txt"; WORK_DIR="$TD/work"; KV_DIR="$TD/kv"; E1_NOFILE=65536; NOFILE_WRAP=()
mkdir -p "$RAW_DIR" "$CG/server" "$KV_DIR"
: > "$TD/golden"; : > "$TD/kernel"
E1_BLOCK
CLEAN_BLOCK
GUARD=(true); GUARD_E1=(true)
e1_groups
echo "sandboxes_max=$(cat "$CG/sandboxes/memory.max") server_max=$(cat "$CG/server/memory.max")"
echo "subtree=$(cat "$CG/sandboxes/cgroup.subtree_control") driver=$([[ -d "$CG/driver" ]] && echo yes)"
( join_group server; echo "server_caller=$BASHPID" )
echo "server_written=$(cat "$CG/server/cgroup.procs")"
run_in_driver bash -c 'echo "driver_ran=$$"' &
wait $!
echo "driver_written=$(cat "$CG/driver/cgroup.procs")"
e1_drop_cache
SAMPLER_PID=""; GATE_PID=""; FLEET_STOP=""; STANDIN_PID=""; PARENT_MADE=1; DISCARD_DUE=1
cleanup
echo "discard_due=$DISCARD_DUE discard_file=$(cat "$RAW_DIR/discard_t_n64.txt")"
DISCARD_DUE=0; PARENT_MADE=0
: > "$TD/sudo.log"
cleanup
echo "second_cleanup_fstrim=$(grep -c fstrim "$TD/sudo.log" || true)"
'''


class TestLaneSteps(unittest.TestCase):
    """The real bodies of the lane's E1 functions and of its clean-up, with a stand-in for sudo."""

    def test_the_real_lines_put_each_process_into_its_group_and_discard_at_every_end(self) -> None:
        text = PATHFINDER.read_text(encoding="utf-8")
        e1_block = text[text.index("# --- The steps of an E1 cell (COPACK_E1=1)."):
                        text.index("# The gate's numbers: read-only samples")]
        clean = text[text.index("remove_this_size() {"):text.index("on_signal() {")]
        with short_tmpdir() as td:
            shm = td / "shm"
            shm.mkdir()
            script = LANE_STEPS.replace("E1_BLOCK", e1_block).replace(
                "CLEAN_BLOCK", clean.replace("/dev/shm/", f"{shm}/"))
            res = subprocess.run(["bash", "-c", script], cwd=REPO, capture_output=True, text=True, check=False,
                                 env={**os.environ, "TD": str(td)})
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            got = dict(pair.split("=", 1) for line in res.stdout.splitlines() for pair in line.split() if "=" in pair)
            # The limits of the groups, as the real lines write them.
            self.assertEqual((got["sandboxes_max"], got["server_max"]), (str(5120 * MIB), "9663676416"))
            self.assertEqual((got["subtree"], got["driver"]), ("+memory", "yes"))
            # The id that is written into a group is the id of the process that goes on: the server's
            # shell, and the harness or the stand-in. (It was the id of the pipeline's echo.)
            self.assertEqual(got["server_written"], got["server_caller"])
            self.assertEqual(got["driver_written"], got["driver_ran"])
            sudo = (td / "sudo.log").read_text(encoding="utf-8") if (td / "sudo.log").exists() else ""
            # The cache drop ran for each file, and the clean-up discarded the drive, once.
            self.assertEqual(got["discard_due"], "0")
            self.assertEqual(got["discard_file"], "fstrim")
            self.assertEqual(got["second_cleanup_fstrim"], "0")
            # fstrim with no -v: the file holds no count of bytes, only its output and its exit code.
            self.assertIn("discard_file=fstrim /mnt/nvme\nfstrim exit code 0\n", res.stdout)
            self.assertEqual(sudo.count("fstrim"), 0)  # the log was emptied before the second clean-up
        code = code_of(PATHFINDER)
        # The clean-up's functions stand before its trap.
        for name in ("e1_stop_standin() {", "e1_discard() {", "remove_this_size() {", "cleanup() {"):
            self.assertLess(code.index(name), code.index("trap cleanup EXIT"), name)
        # The real lines of the loop call each step, in the order of a cell.
        loop = code[code.index('for N in "${SIZES[@]}"; do'):]
        real = loop[loop.index("    continue\n"):]
        order = ['sudo mkdir "$CG/$SERVER_CHILD"', "    e1_groups\n", 'join_group "$SERVER_CHILD"', "server-check --pid",
                 "    e1_server_memory\n", "    e1_drop_cache\n", "      e1_start_standin\n", 'touch "$FLEET_START"',
                 'run_in_driver "${HARNESS[@]}" --n-list "$N" &', "  e1_stop_standin\n", "if ! remove_this_size; then",
                 "! e1_discard; then"]
        at = [real.index(word) for word in order]
        self.assertEqual(at, sorted(at), order)

    def test_without_copack_e1_the_lane_does_not_look_at_the_e1_switches(self) -> None:
        with short_tmpdir() as td:
            plain = subprocess.run(["bash", str(PATHFINDER), "mock", "2"], cwd=td, capture_output=True, text=True,
                                   check=False, env={**os.environ, "COPACK_PRINT_ONLY": "1"})
            self.assertEqual(plain.returncode, 0, plain.stderr)
            # The print has the run's stamp in its file names: a call one second later has another one.
            plain_out = re.sub(r"[0-9]{8}T[0-9]{6}Z", "STAMP", plain.stdout)
            for name, value in (("COPACK_DISCARD", "2"), ("COPACK_STANDIN_PORT", "x"), ("COPACK_REAL_AGENTS", "-1"),
                                ("COPACK_SERVER_MAX_MB", "1g"), ("COPACK_E1_GUEST_PAD", "unique"),
                                ("COPACK_E1_BUILD_GUEST", "1"), ("COPACK_DROP_CACHE_FILES", "/nowhere")):
                res = subprocess.run(["bash", str(PATHFINDER), "mock", "2"], cwd=td, capture_output=True, text=True,
                                     check=False, env={**os.environ, "COPACK_PRINT_ONLY": "1", name: value})
                self.assertEqual((res.returncode, re.sub(r"[0-9]{8}T[0-9]{6}Z", "STAMP", res.stdout)), (0, plain_out),
                                 f"{name}={value}: {res.stderr}")

    def test_a_discard_that_fails_stops_the_cell_in_the_loop_and_in_the_clean_up(self) -> None:
        text = PATHFINDER.read_text(encoding="utf-8")
        e1_block = text[text.index("# --- The steps of an E1 cell (COPACK_E1=1)."):
                        text.index("# The gate's numbers: read-only samples")]
        clean = text[text.index("remove_this_size() {"):text.index("on_signal() {")]
        loop = text[text.index('for N in "${SIZES[@]}"; do'):]
        # The loop's own lines after the parent's removal: the discard, and the stop when it fails.
        step = loop[loop.index('  if [[ "$E1" == "1" ]] && ! e1_discard; then'):loop.index("  # One rule for the ramp:")]
        head = ('set -euo pipefail\nsudo() { "$@"; }\nfstrim() { echo "fstrim: /mnt/nvme: the discard operation is not '
                'supported" >&2; return 1; }\nshow() { :; }\n'
                'PY=python3; PRINT=0; E1=1; RUNTIME=mock; N=64; STAMP=t; RAW_DIR="$TD/raw"; CG="$TD/cg"\n'
                'COPACK_ENV=("A=b"); COPACK_PARENT_CGROUP=copack_colo; SB_PARENT=copack_colo/sandboxes; SERVER_CHILD=server\n'
                'SERVER_MAX_BYTES=9663676416; SB_CAP_MB=5120; DISCARD=1; DROP_FILES=""; E1_NOFILE=65536; NOFILE_WRAP=()\n'
                'RUN_RECORD="$TD/record.txt"; WORK_DIR="$TD/work"; KV_DIR="$TD/kv"\n'
                'mkdir -p "$RAW_DIR"\n')
        with short_tmpdir() as td:
            env = {**os.environ, "TD": str(td)}
            res = subprocess.run(["bash", "-c", head + e1_block + "\n" + step + 'echo "the next fleet starts"\n'],
                                 cwd=REPO, capture_output=True, text=True, check=False, env=env)
            self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
            self.assertIn("The discard of the drive's free space failed", res.stderr)
            self.assertNotIn("the next fleet starts", res.stdout)
            self.assertIn("fstrim exit code 1", (td / "raw" / "discard_t_n64.txt").read_text())
            # A cell that ends through the clean-up with a discard due: the same stop, with exit code 1.
            stub = ('remove_this_size() { return 0; }\nSAMPLER_PID=""; GATE_PID=""; FLEET_STOP=""; STANDIN_PID=""\n'
                    'DISCARD_DUE=1\ntrap cleanup EXIT\necho "the cell ended"\n')
            clean_only = clean[clean.index("cleanup() {"):]
            res = subprocess.run(["bash", "-c", head + e1_block + "\n" + clean_only + "\n" + stub], cwd=REPO,
                                 capture_output=True, text=True, check=False, env=env)
            self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
            self.assertIn("failed in the clean-up", res.stderr)
        # The run script makes a cell void whose lane ended with an exit code other than 0.
        self.assertIn("exit code 1", "; ".join(oh.e1_void({"run_id": "r"}, 1, False, "", "", "")))

    def test_an_image_that_cannot_be_read_gives_no_package(self) -> None:
        text = PATHFINDER.read_text(encoding="utf-8")
        body = text[text.index("guest_packages() {"):text.index("e1_build_guest() {")]
        with short_tmpdir() as td:
            script = ('set -euo pipefail\nsudo() { "$@"; }\ndebugfs() { return 127; }\n' + body
                      + 'packages="$(guest_packages img)"\necho "packages=$(printf \'%s\' "$packages" | grep -c . || true)"\n')
            res = subprocess.run(["bash", "-c", script], cwd=td, capture_output=True, text=True, check=False)
            self.assertEqual((res.returncode, res.stdout), (0, "packages=0\n"), res.stderr)


class TestSamplers(unittest.TestCase):
    """The two samplers at 100 ms and the RAM rule's numbers, on stand-in folders."""

    def test_the_fast_sampler_follows_the_servers_tree(self) -> None:
        with short_tmpdir() as td:
            proc = td / "proc"
            for pid, ppid, rb in ((10, 1, 102400), (11, 10, 51200), (12, 99, 7168)):
                (proc / str(pid)).mkdir(parents=True)
                (proc / str(pid) / "stat").write_text(f"{pid} (a b) S {ppid} 0\n")
                (proc / str(pid) / "io").write_text(f"read_bytes: {rb}\n")
            (proc / "vmstat").write_text("pswpout 7\n")
            self.assertEqual(sorted(oh.process_tree(proc, 10)), [10, 11])
            (td / "pid").write_text("10\n")
            start, stop, out, done = td / "start", td / "stop", {}, threading.Event()
            start.touch()
            t = threading.Thread(target=oh.watch_fast, args=(start, stop, proc, td / "pid", done, td / "s.csv", out),
                                 kwargs={"period_s": 0.02})
            t.start()
            time.sleep(0.15)
            (proc / "11" / "io").write_text("read_bytes: 153600\n")
            (proc / "vmstat").write_text("pswpout 19\n")
            time.sleep(0.15)
            stop.touch()
            t.join(5)
            self.assertEqual(out["pswpout_delta"], 12)
            self.assertEqual(out["server_read_kb_delta"], 100)  # in KiB; process 12 is not the server's
            self.assertGreater(out["fast_samples"], 5)
            with (td / "s.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), out["fast_samples"])
            self.assertEqual(tuple(rows[0]), ("sample_mono_ms", "pswpout", "server_read_kb", "server_pids"))
            stamps = [float(r["sample_mono_ms"]) for r in rows]
            self.assertEqual(stamps, sorted(stamps))
            self.assertEqual((rows[0]["server_read_kb"], rows[-1]["server_read_kb"]), ("150", "250"))

    def test_stamps_of_12_digits_are_written_in_ms_and_give_the_same_ns_back(self) -> None:
        # A host that is up 100 to 1,000 s has a CLOCK_MONOTONIC stamp of exactly 12 digits in ns, and the
        # leak rule reads a number of exactly 12 digits as an account number.
        first = (100_000_000_000, 123_456_789_012, 999_999_999_999)
        fed = [first[0], first[0], first[1], first[1], first[2], first[2]]  # the stamp, then the wait's clock read
        with short_tmpdir() as td:
            proc = td / "proc"
            (proc / "10").mkdir(parents=True)
            (proc / "10" / "stat").write_text("10 (a) S 1 0\n")
            (proc / "10" / "io").write_text(f"read_bytes: {123_456_789_012}\n")  # 12 digits of bytes too
            (proc / "vmstat").write_text("pswpout 7\n")
            (td / "pid").write_text("10\n")
            start, stop, out, done = td / "start", td / "stop", {}, threading.Event()
            start.touch()
            clock = iter(fed)

            def monotonic_ns() -> int:
                value = next(clock, None)
                if value is None or value == first[2]:
                    stop.touch()  # the third sample is the last
                return first[2] if value is None else value

            with mock.patch.object(oh.time, "monotonic_ns", monotonic_ns):
                oh.watch_fast(start, stop, proc, td / "pid", done, td / "s.csv", out, period_s=0.0)
            text = (td / "s.csv").read_text(encoding="utf-8")
            self.assertIsNone(re.search(ACCOUNT_RULE, text), text)
            self.assertIsNone(re.search(DECIMAL_RULE, text), text)
            with (td / "s.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["sample_mono_ms"] for r in rows], ["100000.0", "123456.789012", "999999.999999"])
            self.assertEqual([round(float(r["sample_mono_ms"]) * 1000000) for r in rows], list(first))
            self.assertEqual({r["server_read_kb"] for r in rows}, {str(123_456_789_012 // 1024)})
            for ns in (*first, 5, 999_999, 86_400_000_000_123, 1_728_000_123_456_789):  # up to 20 days of uptime
                self.assertEqual(round(oh.mono_ms(ns) * 1000000), ns)
                self.assertIsNone(re.search(ACCOUNT_RULE, repr(oh.mono_ms(ns))), ns)
                self.assertIsNone(re.search(DECIMAL_RULE, repr(oh.mono_ms(ns))), ns)

    def test_sizes_of_12_digits_are_written_in_kib(self) -> None:
        big = 161_061_273_600  # 150 GiB in bytes: 12 digits
        memstat = {"first": {"root": {"current": None, "stat": {"file": big, "pgfault": 123_456_789_012}},
                             "server": {"current": big, "stat": {"anon": big, "shmem": 4096, "pgfault": 9}}}}
        disk = oh.memstat_for_disk(memstat)
        text = json.dumps(disk)
        self.assertIsNone(re.search(ACCOUNT_RULE, text), text)
        self.assertEqual(disk["first"]["server"], {"current_kb": big // 1024, "sizes_kb": {"anon": big // 1024,
                                                                                           "shmem": 4},
                                                   "counts": {"pgfault": 9}})
        # The root's counts run since the boot and are not written; its sizes are.
        self.assertEqual(disk["first"]["root"], {"current_kb": None, "sizes_kb": {"file": big // 1024}})

    def test_the_ram_rule(self) -> None:
        self.assertIn("needs 2 or more", oh.ram_void({"memory_samples": 1, "outside_growth_mb": 0}))
        self.assertEqual(oh.ram_void({"memory_samples": 5, "outside_growth_mb": 256.0}), "")
        self.assertIn("more than 256 MiB", oh.ram_void({"memory_samples": 5, "outside_growth_mb": 256.1}))
        self.assertEqual(oh.swap_bookkeeping_bytes({"SwapTotal": 300 * GIB}), 300 * GIB // 4096 * 3)
        self.assertEqual(oh.stat_kernel({"kernel_stack": 1, "pagetables": 2, "slab": 3}), 6)
        self.assertEqual(oh.stat_kernel({"kernel": 9, "slab": 3}), 9)

    def test_the_commands_rules_of_the_smoke(self) -> None:
        rows = [{"agent_id": "a", "step": "0", "wake_kind": "thaw", "restored_kb": "4", "arrival_s": "2.5",
                 "sched_s": "2.0"},
                {"agent_id": "a", "step": "0", "wake_kind": "thaw", "restored_kb": "0", "arrival_s": "3", "sched_s": ""},
                {"agent_id": "b", "step": "1", "wake_kind": "thaw", "restored_kb": "8", "arrival_s": "9", "sched_s": "1"}]
        self.assertEqual(oh.session_cycles(rows), (2, 1))
        self.assertEqual(oh.offer_lateness_ms(rows), [500.0])
        self.assertEqual(oh.nearest_rank([float(x) for x in range(1, 101)], 0.95), 95.0)
        self.assertIsNone(oh.nearest_rank([], 0.95))


class TestLane(unittest.TestCase):
    """The lane's E1 switches: refused in the wrong form, and the print mirrors the real steps."""

    def lane(self, td: Path, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(PATHFINDER), "mock", "64"], cwd=td, capture_output=True, text=True,
                              check=False, env={**os.environ, "COPACK_PRINT_ONLY": "1", **env})

    def test_an_e1_cell_needs_the_replay_and_arrival_order(self) -> None:
        with short_tmpdir() as td:
            base = {"COPACK_E1": "1", "COPACK_HARNESS": "replay", "COPACK_SCHED": "fcfs"}
            self.assertEqual(self.lane(td, **base).returncode, 0)
            for name, value in (("COPACK_SCHED", "priority"), ("COPACK_HARNESS", "real"), ("COPACK_E1", "yes"),
                                ("COPACK_SERVER_MAX_MB", "1g"),
                                # 0 real sessions is taken (below); these are still refused.
                                ("COPACK_REAL_AGENTS", "-1"), ("COPACK_REAL_AGENTS", "x"), ("COPACK_REAL_AGENTS", "1.5"),
                                ("COPACK_REAL_AGENTS", "00"), ("COPACK_REAL_AGENTS", "0x10"), ("COPACK_REAL_AGENTS", " 0"),
                                ("COPACK_STANDIN_PORT", "0"), ("COPACK_STANDIN_PORT", "x"),
                                ("COPACK_DISCARD", "2"), ("COPACK_E1_GUEST_PAD", "shared")):
                res = self.lane(td, **{**base, name: value})
                self.assertEqual(res.returncode, 2, f"{name}={value}: {res.stdout}")
            self.assertIn("COPACK_REAL_AGENTS must be a whole number of 0 or more, got '-1'",
                          self.lane(td, **{**base, "COPACK_REAL_AGENTS": "-1"}).stderr)
            self.assertEqual(sorted(p.name for p in td.iterdir()), [])

    def test_with_0_real_sessions_the_stand_in_answers_every_session(self) -> None:
        with short_tmpdir() as td:
            fleet = td / "f.json"
            fleet.write_text("{}")
            base = {"COPACK_E1": "1", "COPACK_HARNESS": "replay", "COPACK_SCHED": "fcfs", "COPACK_FLEET_FILE": str(fleet)}
            # The 16-VM check's call: 16 sessions, 0 of them real. The stand-in starts, the harness gets its URL
            # and --real-agents 0, and the real server still starts, with its memory read at its start.
            res = subprocess.run(["bash", str(PATHFINDER), "mock", "16"], cwd=td, capture_output=True, text=True,
                                 check=False, env={**os.environ, "COPACK_PRINT_ONLY": "1", **base,
                                                   "COPACK_REAL_AGENTS": "0"})
            self.assertEqual(res.returncode, 0, res.stderr)
            for word in ("-m benchmarks.fleet_llm_standin --fleet-file", "--standin-url http://127.0.0.1:8001 "
                         "--real-agents 0", "kill -TERM <pid of this run's stand-in>", "server_memory_",
                         "<pid of the server's shell> > /sys/fs/cgroup/copack_colo/server/cgroup.procs"):
                self.assertIn(word, res.stdout)
            # The same call with 16 real sessions: no stand-in at all.
            old = subprocess.run(["bash", str(PATHFINDER), "mock", "16"], cwd=td, capture_output=True, text=True,
                                 check=False, env={**os.environ, "COPACK_PRINT_ONLY": "1", **base,
                                                   "COPACK_REAL_AGENTS": "16"})
            self.assertEqual(old.returncode, 0, old.stderr)
            self.assertNotIn("fleet_llm_standin", old.stdout)
            self.assertNotIn("--real-agents", old.stdout)
            # A file with fewer sessions than real ones: every session is real, and no stand-in starts.
            few = subprocess.run(["bash", str(PATHFINDER), "mock", "16"], cwd=td, capture_output=True, text=True,
                                 check=False, env={**os.environ, "COPACK_PRINT_ONLY": "1", **base})
            self.assertEqual(few.returncode, 0, few.stderr)
            self.assertNotIn("fleet_llm_standin", few.stdout)
            # 0 real sessions with no fleet file: no stand-in (it answers from a fleet file), as before.
            none = subprocess.run(["bash", str(PATHFINDER), "mock", "16"], cwd=td, capture_output=True, text=True,
                                  check=False, env={**os.environ, "COPACK_PRINT_ONLY": "1", "COPACK_E1": "1",
                                                    "COPACK_HARNESS": "replay", "COPACK_SCHED": "fcfs",
                                                    "COPACK_REAL_AGENTS": "0"})
            self.assertEqual(none.returncode, 0, none.stderr)
            self.assertNotIn("fleet_llm_standin", none.stdout)

    def test_with_a_fleet_file_the_stand_in_runs_and_without_e1_nothing_changes(self) -> None:
        with short_tmpdir() as td:
            fleet = td / "f.json"
            fleet.write_text("{}")
            res = self.lane(td, COPACK_E1="1", COPACK_HARNESS="replay", COPACK_SCHED="fcfs",
                            COPACK_FLEET_FILE=str(fleet), COPACK_SERVER_MAX_MB="9216")
            self.assertEqual(res.returncode, 0, res.stderr)
            for word in ("-m benchmarks.fleet_llm_standin --fleet-file", "--real-agents 48",
                         f"DRY cgroup write: {9216 * MIB} > /sys/fs/cgroup/copack_colo/server/memory.max",
                         "<pid of the server's shell> > /sys/fs/cgroup/copack_colo/server/cgroup.procs",
                         "--cgroup copack_colo/server", "kill -TERM <pid of this run's stand-in>",
                         "DRY command: sudo fstrim /mnt/nvme", "server_pid_",
                         # The open-files limit of the harness and of the stand-in, and its record.
                         "prlimit --nofile=65536:65536 -- /mnt/nvme/venv/bin/python3 -u -m "
                         "benchmarks.messy_real_world_stress",
                         "prlimit --nofile=65536:65536 -- /mnt/nvme/venv/bin/python3 -m benchmarks.fleet_llm_standin",
                         "open_files_"):
                self.assertIn(word, res.stdout)
            self.assertNotIn("build_agent_rootfs.sh", res.stdout)
            # The cell with unique padding only hands the variable to the harness: it builds no image.
            pad = self.lane(td, COPACK_E1="1", COPACK_HARNESS="replay", COPACK_SCHED="fcfs",
                            COPACK_FLEET_FILE=str(fleet), COPACK_E1_GUEST_PAD="unique")
            self.assertEqual(pad.returncode, 0, pad.stderr)
            self.assertNotIn("build_agent_rootfs.sh", pad.stdout)
            self.assertIn("COPACK_E1_GUEST_PAD=unique /", pad.stdout)
            # The first call of a run builds the image, before the loop of the fleet sizes and any server.
            first = self.lane(td, COPACK_E1="1", COPACK_HARNESS="replay", COPACK_SCHED="fcfs",
                              COPACK_FLEET_FILE=str(fleet), COPACK_E1_BUILD_GUEST="1")
            self.assertEqual(first.returncode, 0, first.stderr)
            build = first.stdout.index("scripts/build_agent_rootfs.sh /mnt/nvme/repos "
                                       "/mnt/nvme/coloc/assets/rootfs_agent.ext4")
            self.assertLess(build, first.stdout.index("DRY === N="))
            self.assertEqual(first.stdout.count("build_agent_rootfs.sh"), 1)
            # Without COPACK_E1 the replay's print is the one of the earlier design.
            old = self.lane(td, COPACK_HARNESS="replay", COPACK_FLEET_FILE=str(fleet))
            self.assertEqual(old.returncode, 0, old.stderr)
            for word in ("sandboxes", "driver", "fleet_llm_standin", "fstrim", "/server/", "prlimit"):
                self.assertNotIn(word, old.stdout)
            self.assertIn("<pid of the server's shell> > /sys/fs/cgroup/copack_colo/llm/cgroup.procs", old.stdout)
            self.assertIn("--parent copack_colo --work-root", old.stdout)

    def test_the_print_of_the_e1_groups_has_every_write_of_the_real_lines(self) -> None:
        code = code_of(PATHFINDER)
        body = code[code.index("e1_groups() {"):code.index("join_group() {")]
        dry, real = body[:body.index("    return 0\n")], body[body.index("    return 0\n"):]
        self.assertEqual(real.count("| sudo tee "), dry.count('echo "DRY cgroup write: '))
        self.assertEqual(real.count("sudo mkdir "), dry.count("show sudo mkdir "))
        # The harness and the stand-in run in the driver's group; the server in its own.
        self.assertIn('run_in_driver "${HARNESS[@]}" --n-list "$N" &', code)
        self.assertIn('run_in_driver "${cmd[@]}" > "$out" 2>&1 &', code)
        self.assertIn('join_group "$SERVER_CHILD"', code)
        # Nothing of an E1 cell runs before the last check.
        last_check = code.rindex("--preflight")
        for word in ("e1_groups\n", "e1_drop_cache\n", "e1_start_standin\n", "e1_discard"):
            self.assertLess(last_check, code.index(word), word)

    def test_the_run_script_makes_its_folder_after_the_checks(self) -> None:
        code = code_of(ONE_HOST)
        e1 = code[code.index("def e1_main("):code.index("def parse_args(")]
        self.assertLess(e1.index("own_checks()"), e1.index("lane_checks("))
        self.assertLess(e1.index('print("CHECKS OK'), e1.index("os.makedirs("))
        # The other one is a cell's folder inside the run's own, made after the cell ran: write_cell is
        # called only from run_e1_cell, which runs after the checks.
        self.assertEqual(code.count("os.makedirs("), 2)
        write = code[code.index("    def write_cell("):code.index("    def finish_screen(")]
        self.assertEqual(write.count("os.makedirs("), 1)
        self.assertEqual(code.count("self.write_cell("), 1)
        cell = code[code.index("    def run_e1_cell("):code.index("    def screen_row(")]
        self.assertLess(cell.index("self.watched_call("), cell.index("self.write_cell("))


ARRAY = 1676 * GIB  # the kit's drive array
DISK_RUN = ("--plan", "e1", "--vm-kernel-mib", str(oh.E1_PREDICTED_KERNEL_MIB), "--server-start-mb", "5000",
            "--skip-setups", "1,4,5,4C,3A,3U,4G,4E", "--skip-levels", "0.12,0.25,0.75,1.10")


class TestDiskRule(unittest.TestCase):
    """The KV collector is off in every E1 call and recorded; the free-space rule before and during a cell; disk_full."""

    def adds(self, setup: str, sessions: int, real: int = 48, horizon_s: float = 1200.0) -> float:
        return sum(oh.e1_disk_adds(setup, sessions, real, horizon_s, snapshot_mib=oh.E1_DISK_SNAPSHOT_MIB,
                                   delta_mib=oh.E1_DISK_DELTA_MIB, kv_mib_s=oh.E1_DISK_KV_MIB_S))

    def test_the_defaults_are_the_upper_estimates(self) -> None:
        self.assertEqual((oh.E1_KV_GC, oh.E1_DISK_MIN_FREE_PCT), ("off", 5.0))
        self.assertEqual((oh.E1_DISK_SNAPSHOT_MIB, oh.E1_DISK_DELTA_MIB, oh.E1_DISK_KV_MIB_S), (672.0, 185.0, 4.54))
        # 48 real sessions for 1,200 s: 255 GiB of KV files, the upper estimate.
        self.assertAlmostEqual(oh.e1_disk_adds("1", 160, 48, 1200.0, snapshot_mib=672, delta_mib=185,
                                               kv_mib_s=4.54)[1] / 1024, 255.375)
        args = oh.parse_args(["--plan", "e1", "--harness", "replay"])
        self.assertEqual((args.disk_min_free_pct, args.disk_snapshot_mib, args.disk_delta_mib, args.disk_kv_mib_s),
                         (5.0, 672.0, 185.0, 4.54))

    def test_what_each_set_up_adds(self) -> None:
        for setup, each in (("1", 0), ("5", 0), ("2", 672), ("3", 185), ("4", 185), ("3O", 185), ("4G", 185),
                            ("VM16", 0), ("T4", 0)):
            with self.subTest(setup=setup):
                parked, kv = oh.e1_disk_adds(setup, 1472, 48, 1200.0, snapshot_mib=672, delta_mib=185, kv_mib_s=4.54)
                self.assertEqual((parked, kv), (1472 * each, 48 * 4.54 * 1200.0))
        self.assertEqual(oh.e1_disk_adds("VM16", 16, 0, 900.0, snapshot_mib=672, delta_mib=185, kv_mib_s=4.54), (0, 0))

    def test_set_up_2_at_the_top_level_with_and_without_the_swap_file(self) -> None:
        # The kit's array with its 301 GiB swap file and 30 GiB of fixed files, and the same without the swap file.
        # At 1,472: 966 GiB of snapshots and 255 GiB of KV files fit either way (7.4% free with the swap file).
        # At the cap of 1,792 (1,176 GiB of snapshots) the cell fits only without the swap file.
        for sessions, used_gib, fits in ((1472, 331, True), (1472, 30, True), (1792, 331, False), (1792, 30, True)):
            with self.subTest(sessions=sessions, used_gib=used_gib):
                after, why = oh.e1_disk_start((ARRAY, ARRAY - used_gib * GIB), self.adds("2", sessions), 5.0)
                self.assertEqual(not why, fits, (after, why))

    def test_a_cell_that_fits_by_under_1_gib_starts_and_one_that_misses_by_under_1_gib_does_not(self) -> None:
        adds = self.adds("3", 672)
        floor = ARRAY * 0.05
        for margin_mib, starts in ((512, True), (-512, False), (1, True), (-1, False)):
            with self.subTest(margin_mib=margin_mib):
                free = int(floor + adds * MIB + margin_mib * MIB)
                after, why = oh.e1_disk_start((ARRAY, free), adds, 5.0)
                self.assertEqual(not why, starts, (after, why))
                if not starts:
                    self.assertIn("did not start", why)
                    self.assertIn("5%", why)

    def test_a_free_space_read_that_fails_is_a_reason(self) -> None:
        after, why = oh.e1_disk_start(None, 1.0, 5.0)
        self.assertIsNone(after)
        self.assertIn("could not be read", why)
        with mock.patch.object(oh.shutil, "disk_usage", side_effect=OSError("no such mount")):
            self.assertIsNone(oh.disk_space("/nowhere"))

    def test_a_row_with_disk_full_is_void(self) -> None:
        why = oh.e1_void({"end_cause": "disk_full"}, 0, False, "", "", "")
        self.assertEqual(len(why), 1)
        self.assertIn("disk_full", why[0])
        self.assertEqual(oh.e1_void({"end_cause": "target_reached"}, 0, False, "", "", ""), [])
        self.assertEqual(oh.e1_void({"end_cause": "oom_kill"}, 0, False, "", "", ""), [])  # a result, as before

    def test_the_words_that_the_harness_reads_as_its_kv_gc_option(self) -> None:
        import benchmarks.messy_real_world_stress as messy
        for words, found in (("--kv-gc on", ["--kv-gc"]), ("--request-log --kv-gc=on", ["--kv-gc=on"]),
                             ("--kv-g on --seed 1", ["--kv-g"]), ("--kv-g=off", ["--kv-g=off"]), ("", []),
                             ("--kv-cache-memory 5 --trace-seed {seed}", []), ("--evict lru", [])):
            with self.subTest(words=words):
                self.assertEqual(oh.kv_gc_words(words), found)
        # The harness's own parser: the short form is its option too, and a shorter one names two options.
        parse = messy.build_parser().parse_args
        self.assertEqual(parse(["--mode", "delta", "--kv-gc", "off", "--kv-g", "on"]).kv_gc, "on")  # the last one wins
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parse(["--mode", "delta", "--kv-", "on"])

    def test_an_e1_plan_refuses_kv_gc_among_the_words_of_all_cells_args(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            for plan in (DISK_RUN, ("--plan", "e1-smoke"), ("--plan", "e1-screen")):
                for words in ("--kv-gc on", "--trace-seed 7 --kv-gc=off", "--kv-g on"):
                    with self.subTest(plan=plan[1], words=words):
                        code, text = h.main(*plan, "--all-cells-args", words)
                        self.assertEqual(code, 1, text)
                        self.assertIn(f"CHECK FAILED: --all-cells-args holds '{oh.kv_gc_words(words)[0]}', the harness's "
                                      "option --kv-gc", text)
                        self.assertIn("Nothing was started or stopped.", text)
                        dry = h.main(*plan, "--all-cells-args", words, "--dry-run")[1]
                        self.assertIn("CHECK THAT A REAL RUN WOULD FAIL: --all-cells-args holds", dry)
            # No cell ran, and no check of the lane: the only calls are the dry runs' prints.
            self.assertEqual([c for c in h.calls(checks=True) if c["env"].get("COPACK_PRINT_ONLY") != "1"], [])
            self.assertFalse(h.results.exists())
            # Other words pass, as before.
            code, text = h.main(*DISK_RUN, "--all-cells-args", "--trace-seed {seed}")
            self.assertEqual(code, 0, text)

    def test_a_row_that_says_the_collector_ran_is_void_when_the_call_asked_for_off(self) -> None:
        for value, void in (("1", True), (1, True), ("0", False), (0, False), ("", True), ("on", True)):
            with self.subTest(value=value):
                why = oh.e1_void({"end_cause": "target_reached", "kv_gc_on": value}, 0, False, "", "", "", kv_gc_asked="off")
                self.assertEqual(bool(why), void, why)
                if void:
                    self.assertIn("collector of KV files", why[0])
        self.assertIn("kv_gc_on 1: the collector ran", oh.e1_void({"kv_gc_on": "1"}, 0, False, "", "", "", kv_gc_asked="off")[0])
        self.assertIn("does not say", oh.e1_void({"end_cause": "target_reached"}, 0, False, "", "", "", kv_gc_asked="off")[0])
        # A call that did not ask for off (no E1 call does that) is not judged by the column, and no row is no second reason.
        self.assertEqual(oh.e1_void({"kv_gc_on": "1"}, 0, False, "", "", ""), [])
        self.assertEqual(oh.e1_void({"kv_gc_on": "1"}, 0, False, "", "", "", kv_gc_asked="on"), [])
        self.assertEqual(len(oh.e1_void(None, 1, False, "", "", "", kv_gc_asked="off")), 1)

    def test_a_stand_in_session_that_ended_with_an_error_makes_the_cell_void_whatever_the_end_cause(self) -> None:
        ok = {"end_cause": "target_reached", "kv_gc_on": "0", "session_errors_standin": "0", "session_errors_real": "0"}
        void = lambda row, **k: oh.e1_void(row, 0, False, "", "", "", kv_gc_asked="off", **k)  # noqa: E731
        # The hidden cases: an OOM kill, or a ttft_limit of a real session, comes first in the end cause.
        for cause in ("oom_kill", "ttft_limit", "harness_error", "target_reached"):
            with self.subTest(cause=cause):
                why = void({**ok, "end_cause": cause, "session_errors_standin": "1"}, standin_sessions=True)
                self.assertEqual(len(why), 1, why)
                self.assertIn("1 stand-in session(s) ended with an error that is not a counted loss", why[0])
                self.assertIn(f"end cause is {cause}", why[0])
        # Not void: lost sessions alone, a ttft_limit of a real session alone, an OOM kill alone, a real session's
        # error, and any count in a cell whose every session talks to the real server.
        for row in ({**ok, "lost_sessions": "4"}, {**ok, "end_cause": "ttft_limit", "session_errors_real": "1"},
                    {**ok, "end_cause": "oom_kill"}, {**ok, "session_errors_real": "3"}):
            with self.subTest(row=row):
                self.assertEqual(void(row, standin_sessions=True), [])
        self.assertEqual(void({**ok, "session_errors_standin": "2"}), [])  # an all-real cell: the count is the real one's
        # A row that does not say: void when the cell has stand-in sessions.
        self.assertIn("gives no session_errors_standin",
                      void({k: v for k, v in ok.items() if k != "session_errors_standin"}, standin_sessions=True)[0])

    def test_through_the_lane_the_hidden_cases_are_void_and_the_others_are_not(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            # Set-up 3 at 0.50 (stand-in sessions): an OOM kill with a stand-in thread error; its burst of 8: a
            # ttft_limit of a real session with a stand-in thread error. Set-up 2 at 0.50: lost sessions only. Set-up
            # 2's burst: a ttft_limit of a real session alone. The level of real sessions only: a count of 2 real.
            h.scenario(**{"_3_main_n672": {"end_cause": "oom_kill", "oom_kills": 1, "standin_errors": 1},
                          "_3_burst8_": {"end_cause": "ttft_limit", "standin_errors": 1, "real_errors": 1},
                          "_2_main_n672": {"lost": 5},
                          "_2_burst8_": {"end_cause": "ttft_limit", "real_errors": 1},
                          "_main_n48": {"end_cause": "ttft_limit", "real_errors": 2}})
            code, text = h.main(*DISK_RUN)
            self.assertEqual(code, 4, text)
            rows = {(r["e1_setup"], r["e1_kind"], r["e1_level"]): r for r in h.rows("E61") if not r["not_run_because"]}
            hidden = [rows[("3", "main", "672")], rows[("3", "burst8", "672")]]
            for r in hidden:
                self.assertEqual(r["void"], "1")
                self.assertIn("stand-in session(s) ended with an error that is not a counted loss", r["void_because"])
                self.assertEqual(r["session_errors_standin"], "1")
                self.assertTrue((h.results / "E61" / r["cell_dir"] / "cell_void.json").is_file())
            for r in rows.values():
                if r not in hidden:
                    self.assertEqual(r["void"], "0", (r["e1_setup"], r["e1_kind"], r["e1_level"], r["void_because"]))
            self.assertEqual(rows[("2", "main", "672")]["lost_sessions"], "5")
            self.assertEqual([r["session_errors_real"] for k, r in rows.items() if k[2] == "48"], ["2", "2"])

    def test_a_cell_in_which_the_collector_ran_is_void_and_gets_the_void_file(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            h.scenario(**{"_3_main_": {"kv_gc_on": 1}})
            code, text = h.main(*DISK_RUN)
            self.assertEqual(code, 4, text)
            rows = [r for r in h.rows("E61") if not r["not_run_because"]]
            ran = [r for r in rows if r["kv_gc_on"] == "1"]
            # Set-up 3's two main cells (the level 0.50 and the level of real sessions only).
            self.assertEqual({(r["e1_setup"], r["e1_kind"], r["kv_gc_asked"]) for r in ran}, {("3", "main", "off")})
            self.assertEqual(len(ran), 2)
            for r in rows:
                self.assertEqual(r["void"], "1" if r in ran else "0", r["void_because"])
            self.assertIn("collector of KV files was asked off (COPACK_KV_GC)", ran[0]["void_because"])
            self.assertIn("kv_gc_on 1: the collector ran in the cell", ran[0]["void_because"])
            folder = h.results / "E61" / ran[0]["cell_dir"]
            self.assertTrue((folder / "cell_void.json").is_file())
            self.assertFalse((folder / "cell.json").exists())
        with short_tmpdir() as td:  # the 16-VM check too: its row is void and the run stops
            h = Host(td)
            h.scenario(**{"vm_check": {"kv_gc_on": 1}})
            code, text = h.main("--plan", "e1", *FEW)
            self.assertEqual(code, 4, text)
            self.assertIn("the collector ran in the cell", text)
            self.assertEqual(len(h.calls()), 1)

    def test_every_call_has_the_collector_off_and_each_row_says_so(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            code, text = h.main(*DISK_RUN)
            self.assertEqual(code, 0, text)
            calls = h.calls(checks=True)
            self.assertTrue(calls)
            self.assertEqual({c["env"].get("COPACK_KV_GC") for c in calls}, {"off"})
            rows = [r for r in h.rows("E61") if not r["not_run_because"]]
            self.assertTrue(rows)
            for r in rows:
                self.assertEqual((r["kv_gc_asked"], r["kv_gc_on"], r["kv_gc_files_deleted"], r["nvme_used_pct"]),
                                 ("off", "0", "0", "12.5"))
                self.assertEqual(r["void"], "0", r["void_because"])
                self.assertEqual((r["disk_min_free_pct"], r["disk_snapshot_mib"], r["disk_delta_mib"],
                                  r["disk_kv_mib_s"]), ("5.0", "672.0", "185.0", "4.54"))
                self.assertTrue(float(r["disk_free_after_pct"]) > 5.0)
                self.assertGreater(int(r["disk_readings"]), 0)
                self.assertEqual(r["disk_read_failures"], "0")
            two = [r for r in rows if r["e1_setup"] == "2"]
            self.assertTrue(two)
            for r in rows:  # a stock snapshot for each session of set-up 2, a delta for each of set-up 3
                each = 672.0 if r["e1_setup"] == "2" else 185.0
                self.assertEqual(float(r["disk_adds_parked_mb"]), each * int(r["e1_level"]))
            self.assertIn("DISK RULE", h.main(*DISK_RUN, "--dry-run")[1])

    def test_a_cell_that_does_not_fit_is_void_and_does_not_start(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            # An array on which set-up 3 at 672 sessions fits (121 GiB of deltas and 255 GiB of KV files) and
            # set-up 2 at 672 does not (441 GiB of snapshots and the same KV files). Set-up 2 at 48 fits.
            h.disk = (ARRAY, int(ARRAY * 0.05) + 450 * GIB)
            code, text = h.main(*DISK_RUN)
            self.assertEqual(code, 4, text)
            rows = [r for r in h.rows("E61") if not r["not_run_because"]]
            two = [r for r in rows if r["e1_setup"] == "2" and r["e1_level"] == "672"]
            three = [r for r in rows if r not in two]
            self.assertTrue(two and three and any(r["e1_setup"] == "2" for r in three))
            for r in two:
                self.assertEqual(r["void"], "1")
                self.assertIn("did not start", r["void_because"])
                self.assertIn("drive array", r["void_because"])
                folder = h.results / "E61" / r["cell_dir"]
                self.assertTrue((folder / "cell_void.json").is_file())
                self.assertFalse((folder / "cell.json").exists())
            self.assertEqual({r["void"] for r in three}, {"0"})
            ran = {c["env"]["COPACK_RUN_TAG"] for c in h.calls()}
            self.assertEqual(ran & {r["run_tag"] for r in two}, set())
            self.assertTrue({r["run_tag"] for r in three} <= ran)
            self.assertNotIn("void cells in a row end", text)

    def test_a_read_that_fails_before_a_cell_or_the_16_vm_check(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            h.disk = None
            code, text = h.main(*DISK_RUN)
            self.assertEqual(code, 4, text)
            rows = [r for r in h.rows("E61") if not r["not_run_because"]]
            self.assertTrue(rows)
            self.assertTrue(all(r["void"] == "1" and "could not be read" in r["void_because"] for r in rows))
            self.assertEqual(h.calls(), [])
        with short_tmpdir() as td:
            h = Host(td)
            h.disk = None
            code, text = h.main("--plan", "e1", *FEW)  # with the 16-VM check
            self.assertEqual(code, 4, text)
            self.assertIn("the 16-VM check did not start", text)
            self.assertEqual(h.calls(), [])
            rows = h.rows("E61")
            self.assertEqual([(r["cell"], r["void"]) for r in rows if not r["not_run_because"]], [("E1_VM16", "1")])

    def test_a_reading_under_the_limit_during_a_cell_ends_it_and_the_cell_is_void(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            # Read 1 is the one before the first cell; every later read says 4% free.
            h.disk = lambda n: (ARRAY, ARRAY) if n == 1 else (ARRAY, int(ARRAY * 0.04))
            code, text = h.main(*DISK_RUN)
            self.assertEqual(code, 4, text)
            rows = [r for r in h.rows("E61") if not r["not_run_because"]]
            first = rows[0]
            self.assertEqual(first["void"], "1")
            self.assertIn("free during the cell", first["void_because"])
            self.assertEqual(first["disk_free_low_pct"], "4.0")
            self.assertIn("The lane gets TERM", text)

    def test_disk_full_in_a_main_a_burst_and_a_ladder_cell_is_void(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            h.scenario(**{"_main_": {"end_cause": "disk_full"}, "_burst8_": {"end_cause": "disk_full"}})
            code, text = h.main(*DISK_RUN)
            self.assertEqual(code, 4, text)
            rows = [r for r in h.rows("E61") if not r["not_run_because"]]
            kinds = {r["e1_kind"] for r in rows if r["void"] == "1"}
            self.assertTrue({"main", "burst8"} <= kinds, kinds)
            for r in rows:
                self.assertEqual(r["void"] == "1", r["end_cause"] == "disk_full", r)
                if r["void"] == "1":
                    self.assertIn("end cause disk_full", r["void_because"])
                    self.assertTrue((h.results / "E61" / r["cell_dir"] / "cell_void.json").is_file())
        with short_tmpdir() as td:
            h = Host(td)
            h.scenario(**{"_ladder_": {"end_cause": "disk_full"}})
            code, text = h.main("--plan", "e1-smoke")
            self.assertEqual(code, 4, text)  # three void ladder cells in a row end the machine, as other voids do
            self.assertIn("3 void cells in a row", text)
            ladder = [r for r in h.rows("E61s", "e1_smoke") if r["e1_kind"] == "ladder" and not r["not_run_because"]]
            self.assertTrue(ladder)
            self.assertTrue(all(r["void"] == "1" and "disk_full" in r["void_because"] for r in ladder))
            check = [r for r in h.rows("E61s", "e1_smoke") if r["cell"] == "E1_VM16"]
            self.assertEqual([(r["void"], r["kv_gc_asked"]) for r in check], [("0", "off")])


def kernel_files(sys_root: Path, proc_root: Path, **values: str) -> None:
    """A stand-in tree of the kernel files that the tuned settings write, as a host has them before a cell."""
    files = {"zswap_enabled": sys_root / "module/zswap/parameters/enabled", "page_cluster": proc_root / "sys/vm/page-cluster",
             "swappiness": proc_root / "sys/vm/swappiness", "ksm_run": sys_root / "kernel/mm/ksm/run",
             "ksm_advisor": sys_root / "kernel/mm/ksm/advisor_mode", "lru_gen": sys_root / "kernel/mm/lru_gen/enabled"}
    now = {"zswap_enabled": "N", "page_cluster": "3", "swappiness": "60", "ksm_run": "0",
           "ksm_advisor": "[none] scan-time", "lru_gen": "0x0007", **values}
    for knob, path in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(now[knob] + "\n", encoding="utf-8")


class TestScreenHeadlineAndCellFile(unittest.TestCase):
    """The screen plan, the headline measure, the cell file, and L0's hard end."""

    def test_the_screen_has_every_candidate_of_the_rule_once(self) -> None:
        tool = oh.load_tool(REPO / "analysis" / "tuned_screen.py", "tuned_screen_for_test")
        self.assertEqual(oh.E1_SCREEN, tuple(tool.SCREEN))
        levels = oh.e1_levels(3.5)
        cells = oh.e1_screen_plan(42, levels)
        self.assertEqual(sorted(c["tuned"] for c in cells), sorted(tool.SCREEN))
        self.assertEqual((cells[0]["tuned"], cells[-1]["tuned"]), ("untuned", "swapdrive"))
        self.assertEqual({(c["setup"], c["share"], c["level"], c["kind"]) for c in cells}, {("1", 0.50, levels[0.50], "screen")})
        self.assertEqual(cells, oh.e1_screen_plan(42, levels))
        self.assertNotEqual([c["tuned"] for c in cells], [c["tuned"] for c in oh.e1_screen_plan(43, levels)])
        # Each candidate has its one overlay file, and the row's name is the candidate's own.
        run = oh.E1Run(oh.parse_args(["--plan", "e1-screen", "--harness", "replay"]), [42], {})
        for name in oh.E1_SCREEN:
            overlay = json.loads(run.overlay_path(run.setup("1", name)).read_text())
            self.assertEqual(oh.screen_name_of(overlay), name)
            self.assertEqual(overlay["swap_max_mb"], 307200)
        # The repeats' order does not change: a cell with no setting of its own shows none.
        self.assertNotIn("[", oh.e1_order_text(oh.e1_plan(42, levels)))

    def test_the_headline_measure_follows_the_rule_written_from_the_analysis(self) -> None:
        """The rule of analysis/e1_returns.py, on rows (no fleet file) and on a fleet file."""
        def row(sched, end, turn=None, **more):
            row.n += 1
            return {"agent_id": "a1", "turn": str(row.n if turn is None else turn), "step": "0", "op": "READ", "ok": "1",
                    "server": "standin", "idle_before_ms": "45000", "sched_s": str(sched), "end_s": str(end), **more}
        row.n = 0
        rows = [row(400 + i, 400 + i + (i + 1) / 10) for i in range(20)]  # 100 ms to 2,000 ms
        rows += [row(500, 500.3, ok="0"),             # failed: counts as 60 s
                 row(501, 561.0),                      # an ok end 60,000 ms after its fixed time: holds
                 row(502, 562.0001),                   # an ok end later than 60,000 ms: failed at 60 s
                 row(503, ""),                         # no end: failed at 60 s
                 row(504, 504.1, op="SLEEP"),          # a tool that only sleeps: left out
                 row(505, 505.1, server="real"),       # a real session: not the headline of this level
                 row(506, 506.1, idle_before_ms="29999"), row(507, 507.1, step="1"),
                 row(100, 100.1), row(1140, 1140.1),   # before the window, and in its last minute
                 row(1139.9, 1140.0),                  # the last fixed time that counts
                 row("", 5.0), row(508, 508.1, idle_before_ms="")]  # no fixed time, no idle time
        offered, bad, p95 = oh.headline(rows, (300.0, 1200.0), "standin")
        self.assertEqual((offered, bad), (25, 3))
        values = sorted([100.0 * (i + 1) for i in range(20)] + [60000.0, 60000.0, 60000.0, 60000.0, 100.0])
        self.assertEqual(p95, values[math.ceil(0.95 * 25) - 1])  # the nearest rank: rank 24 of 25
        self.assertEqual(oh.headline(rows, (300.0, 1200.0), "real"), (1, 0, 100.0))
        self.assertEqual(oh.headline([], None, "standin"), (0, 0, None))
        self.assertEqual([oh.nearest_rank_q(list(map(float, range(1, n + 1))), 0.95) for n in (1, 20, 60, 300)],
                         [1.0, 19.0, 57.0, 285.0])
        # Two first commands of one step: refused, as the analysis stops on them.
        with self.assertRaises(ValueError):
            oh.headline([row(400, 400.1, turn=1), row(401, 401.1, turn=1)], (300.0, 1200.0), "standin")
        # With a fleet file: the file's tools are the offered set. One with no row failed at 60 s.
        fleet = {"agents": [{"agent_id": "a1", "calls": [
            {"sched_ms": 400_000.0, "idle_before_ms": 45000, "tool": {"op": "read"}},
            {"sched_ms": 410_000.0, "idle_before_ms": 45000, "tool": {"op": "read"}},     # no row
            {"sched_ms": 420_000.0, "idle_before_ms": 45000, "tool": {"op": "sleep"}},    # a sleep, also with a row
            {"sched_ms": 430_000.0, "idle_before_ms": 1000, "tool": {"op": "read"}}],     # no idle before it
            "end": {}}, {"agent_id": "a2", "calls": [
            {"sched_ms": 405_000.0, "idle_before_ms": 45000, "tool": {"op": "read"}}], "end": {}}],  # no row, no server
            "scaling": {"horizon_ms": 600_000.0}}
        cmds = [row(402.0, 402.5, turn=0), row(422.0, 422.1, turn=2, op="WAKE", ok="0")]
        harness = {"t0_mono_ms": "5000.0", "run_start_mono_ms": "3000.0"}  # the fleet's zero at 2 s on the run clock
        self.assertEqual(oh.fleet_zero_s(cmds, fleet, harness), 2.0)
        self.assertEqual(oh.fleet_zero_s(cmds, fleet, {}), 2.0)  # from the joined rows: 402 - 400
        self.assertEqual(oh.headline(cmds, (32.0, 602.0), "standin", fleet=fleet, harness_row=harness), (3, 2, 60000.0))
        # The horizon cuts the set at 60 s before it: here 2 + 440 - 60 = 382 s, before every tool.
        short = dict(fleet, scaling={"horizon_ms": 440_000.0})
        self.assertEqual(oh.headline(cmds, (32.0, 602.0), "standin", fleet=short, harness_row=harness), (0, 0, None))
        with self.assertRaises(ValueError):  # the joined rows disagree by more than 1 ms
            oh.fleet_zero_s([row(402.0, 402.5, turn=0), row(407.01, 407.1, turn=0, agent_id="a2")], fleet, {})

    def test_the_screen_rows_equal_the_analysis_own_function(self) -> None:
        """On the same rows, the run script's headline equals the analysis's cell_headline, and the screen's
        choice equals the analysis's screen(). Skipped, with a line that says so, when the module is not there."""
        try:
            er = importlib.import_module("analysis.e1_returns")
            er.cell_headline  # noqa: B018 - the one headline function of the analysis
        except (ImportError, AttributeError):
            print("\nSKIPPED: analysis/e1_returns.py with cell_headline() is not in this tree; the comparison with the "
                  "analysis's own function runs in a tree that has both")
            self.skipTest("analysis.e1_returns.cell_headline is not in this tree")
        cfg = er.load_config()
        rng = random.Random(7)
        tool = oh.load_tool(REPO / "analysis" / "tuned_screen.py", "tuned_screen_for_test")
        with short_tmpdir() as td:
            n = 0
            for case in range(300):
                folder, mine = self.random_cell(td, f"c{case:03d}", rng, with_fleet=case % 3 != 0)
                theirs = er.cell_headline(er.read_cell(folder, cfg), cfg)
                self.assertEqual(mine, (theirs.offered, theirs.failed, theirs.p95_ms), f"case {case}")
                n += mine[0]
            self.assertGreater(n, 1000)  # the cases offer commands, not only empty sets
            # A row whose zero is not the command rows' (by 50 ms, and both signs): the analysis
            # stops on the cell, and the run script refuses it, so the screen makes it void. At 0.9 ms both read it.
            refused = 0
            for case, off in enumerate((-50.0, 50.0, -1.5, 5.0, -50.0, 50.0)):
                folder, mine = self.random_cell(td, f"z{case}", rng, with_fleet=True, commands=60, fail=0.0, t0_off_ms=off)
                with self.assertRaises(er.E1Error, msg=f"the analysis reads a cell whose row zero is {off} ms off"):
                    er.cell_headline(er.read_cell(folder, cfg), cfg)
                self.assertEqual(mine, "refused", off)
                refused += 1
            for case, off in enumerate((-0.9, 0.9, 0.0)):
                folder, mine = self.random_cell(td, f"y{case}", rng, with_fleet=True, commands=60, fail=0.0, t0_off_ms=off)
                theirs = er.cell_headline(er.read_cell(folder, cfg), cfg)
                self.assertEqual(mine, (theirs.offered, theirs.failed, theirs.p95_ms), off)
            # The screen: 11 cells of one screen, random, as the run script's rows and as the analysis's cells.
            winners, seen = 0, []
            for trial in range(40):
                rows, cells = [], []
                for i, name in enumerate(oh.E1_SCREEN):
                    # Most trials give every candidate 59 or more offered commands; every fourth may not. A
                    # candidate fails none, a few, or many of its commands.
                    folder, (offered, bad, p95) = self.random_cell(
                        td, f"s{trial:02d}_{name}", rng, with_fleet=trial % 2 == 0, candidate=name,
                        commands=rng.choice([120, 500] if trial % 4 == 0 else [500, 700]),
                        fail=rng.choice([0.0, 0.0, 0.0, 0.004, 0.3]))
                    kv = 0 if name == "untuned" else rng.choice([1, 2, 3, 9])
                    meta = json.loads((folder / "cell.json").read_text())
                    meta["kernel_values"] = kv
                    (folder / "cell.json").write_text(json.dumps(meta))
                    cells.append(er.read_cell(folder, cfg))
                    rows.append({"name": name, "failed_share": round(bad / offered, 6) if offered else 1.0,
                                 "p95_ms": p95 if offered else 60000.0, "kernel_values": kv, "void": "0",
                                 "offered": str(offered), "run_tag": ""})
                got, ref = oh.screen_choice(rows, tool), er.screen(cells, cfg)
                if ref.choice is None:
                    self.assertIsNone(got["choice"], (trial, ref.why_not))
                else:
                    self.assertIsNotNone(got["choice"], (trial, got["why_not"]))
                    self.assertEqual((got["choice"].winner, got["choice"].any_held, sorted(got["choice"].lines())),
                                     (ref.choice.winner, ref.choice.any_held, sorted(ref.choice.lines())), trial)
                    winners += 1
                    seen.append(ref.choice.winner if ref.choice.any_held else "no winner")
            self.assertGreater(winners, 5)  # trials with a choice, not only trials with none
            print(f"\nCOMPARED with the analysis's cell_headline: 300 cells, {n} offered commands, all equal; {refused} "
                  "cells whose row zero is more than 1 ms off the rows', refused by both; screen() "
                  f"of 40 screens: {winners} with a choice and {40 - winners} with none, all equal "
                  f"(winners: {', '.join(sorted(set(seen)))})")

    @staticmethod
    def random_cell(td: Path, name: str, rng: random.Random, with_fleet: bool, candidate: str = "",
                    commands: int = 0, fail: float = 0.25, t0_off_ms: float = 0.0) -> tuple[Path, tuple]:
        """One cell folder of random rows, in the form that the run script writes, and the run script's headline."""
        zero, horizon_ms = 2.0, rng.choice([300_000.0, 600_000.0])
        agents, cmds, reqs = [], [], []
        want = commands or rng.randint(1, 40)
        a = 0
        while sum(len(x["calls"]) for x in agents) < want:
            aid, srv, t, calls = f"t{a:04d}", rng.choice(["standin", "standin", "real", ""]), rng.uniform(0, 40_000), []
            for k in range(rng.randint(1, 12)):
                t += rng.choice([1000.0, 20_000.0, 31_000.0, 45_000.0])
                op = rng.choice(["read", "read", "read", "sleep", "patch_and_test", "verify"])
                calls.append({"llm_ms": 1, "output_tokens": 1, "sched_ms": round(t, 3),
                              "idle_before_ms": rng.choice([0, 29_999, 30_000, 45_000, 45_000]), "tool": {"op": op}})
                x = rng.random()
                if x < 0.4 * fail:
                    continue  # never offered: no row
                sched = zero + round(t, 3) / 1000.0
                late = [0.1, 1.2345, 59.99, 60.0] + ([60.0002, 75.0] if fail else [])
                end = "" if x < 0.6 * fail else round(sched + rng.choice(late), 4)
                cmds.append({"schema": "copack-commands/2", "run_id": "r", "agent_id": aid, "turn": str(k), "step": "0",
                             "op": "WAKE" if rng.random() < 0.1 else op.upper(), "end_s": str(end), "cmd_ms": "5.0",
                             "ok": "0" if x < fail else "1", "sched_s": str(sched),
                             "idle_before_ms": str(calls[-1]["idle_before_ms"]), "server": srv, "lost_cause": ""})
                if rng.random() < 0.1:  # a later command of the step: not a first command
                    cmds.append(dict(cmds[-1], step="1"))
            agents.append({"agent_id": aid, "calls": calls, "end": {"gap_ms": 0}})
            if srv:
                reqs.append({"schema": "copack-requests/1", "run_id": "r", "agent_id": aid, "server": srv,
                             "submit_s": "1.0", "ttft_ms": "5.0"})
            a += 1
        fleet = {"schema": "copack-fleet/1", "agents": agents, "scaling": {"horizon_ms": horizon_ms},
                 "source": {"name": "a test; pack_starts_ms=30000.0"}}
        if not with_fleet:  # the rows alone: the file has no fixed times
            fleet = {**fleet, "agents": [{**ag, "calls": [{k: v for k, v in c.items() if k != "sched_ms"} for c in ag["calls"]]}
                                         for ag in agents]}
        folder = td / name
        folder.mkdir()
        (folder / "fleet.json").write_text(json.dumps(fleet))
        # The row's zero is the rows' own (2 s), or t0_off_ms away from it.
        harness = {"run_id": "r", "run_start_mono_ms": "3000.0", "t0_mono_ms": str(5000.0 + t0_off_ms)}
        rows = {"commands": cmds, "requests": reqs, "harness": harness, "fleet": fleet}
        window = oh.E1Run.run_clock_window({"path": folder / "fleet.json"}, rows)
        for fname, head, items in (("commands.csv", list(cmds[0]) if cmds else ["schema"], cmds),
                                   ("requests.csv", ["schema", "run_id", "agent_id", "server", "submit_s", "ttft_ms"], reqs),
                                   ("row.csv", list(harness), [harness])):
            with (folder / fname).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=head)
                w.writeheader()
                w.writerows(items)
        (folder / "cell.json").write_text(json.dumps({
            "schema": "copack-e1-cell/1", "setup": "1" if candidate else "3", "kind": "screen" if candidate else "main",
            "level": "0.50", "repeat": 42, "sessions": len(agents), "window_start_s": window["window_start_s"],
            "window_end_s": window["window_end_s"], "fleet_file": "fleet.json", "tuned_setting": candidate or None,
            "files": {"row": "row.csv", "commands": "commands.csv", "requests": "requests.csv", "parks": None,
                      "freezes": None, "samplers": None}}))
        try:
            mine = oh.headline(cmds, (window["window_start_s"], window["window_end_s"]), "standin", fleet=fleet,
                               harness_row=harness, requests=reqs)
        except ValueError:
            mine = "refused"  # the screen makes such a cell void
        return folder, mine

    def test_two_row_cases_give_the_analysis_line(self) -> None:
        """Two cases of rows (no fleet file): the run script's line is the analysis's."""
        tool = oh.load_tool(REPO / "analysis" / "tuned_screen.py", "tuned_screen_for_test")
        window = (300.0, 1200.0)

        def row(i, sched, ms, ok="1"):
            return {"agent_id": "a", "turn": str(i), "step": "0", "op": "READ", "ok": ok, "server": "standin",
                    "idle_before_ms": "45000", "sched_s": str(sched), "end_s": str(sched + ms / 1000.0)}

        def line(cands):
            rows = []
            for name, cmds, kv in cands:
                n, bad, p95 = oh.headline(cmds, window, "standin")
                rows.append({"name": name, "failed_share": round(bad / n, 6), "p95_ms": p95, "kernel_values": kv})
            return tool.choose(rows).lines()[0]

        a = [row(i, 300 + 4 * i, 1000.0) for i in range(200)] + [row(200 + i, 1150 + i, 0.0, ok="0") for i in range(3)]
        b = [row(i, 300 + 4 * i, 1400.0) for i in range(203)]
        self.assertTrue(line([("all8", a, 9), ("untuned", b, 0)]).startswith("tuned line: all8"))
        c = [row(i, 300 + 30 * i, 1000.0) for i in range(18)] + [row(18, 900, 1000.0), row(19, 930, 9000.0)]
        d = [row(i, 300 + 30 * i, 1300.0) for i in range(20)]
        self.assertTrue(line([("memhigh", c, 1), ("untuned", d, 0)]).startswith("tuned line: memhigh"))

    def test_a_repeat_refuses_a_cut_screen_or_another_screen_without_a_reason(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            plan = oh.e1_screen_plan(42, {0.50: 672})

            def body(names, tag=lambda c: f"oh_20261222T063000Z_s42_e1_{c['order']:02d}_1_screen_n672", void=()):
                out = "name,failed_share,p95_ms,kernel_values,offered,failed,void,run_tag\n"
                for c in plan:
                    if c["tuned"] in names:
                        kv = 0 if c["tuned"] == "untuned" else 1
                        p95 = 1000 + 10 * c["order"] if c["tuned"] != "all8" else 900
                        out += f"{c['tuned']},0.0,{p95}.0,{kv},70,0,{int(c['tuned'] in void)},{tag(c)}\n"
                return out

            def repeat(text, *more):
                sub = td / f"host{repeat.n}"  # a host of its own for each run: an E1 run needs an empty folder
                sub.mkdir()
                one, path = Host(sub), sub / "rows.csv"
                repeat.n += 1
                path.write_text(text)
                code, out = one.main("--plan", "e1", "--tuned-screen", str(path), *more, *ONLY_SETUP_1)
                rec = sorted((one.results / "E61").glob("one_host_e1_tuned_choice_*.json"))
                return code, out, json.loads(rec[-1].read_text()) if code == 0 and rec else {}
            repeat.n = 0
            # The whole screen: taken, and the record holds each row's tag and void.
            code, out, rec = repeat(body(oh.E1_SCREEN))
            self.assertEqual(code, 0, out[-600:])
            self.assertEqual((rec["setting_of_set_up_1"], rec["missing_names"], rec["void_names"], rec["foreign_rows"]),
                             ("all8", [], [], []))
            self.assertEqual({r["name"]: (r["run_tag"].split("_e1_")[1], r["void"]) for r in rec["rows"]}["all8"],
                             (f"{next(c['order'] for c in plan if c['tuned'] == 'all8'):02d}_1_screen_n672", "0"))
            # A screen cut after four cells: refused, then taken with a reason.
            cut = ("untuned", "zswap", "ksm", "all8")
            code, out, _ = repeat(body(cut))
            self.assertEqual(code, 1, out[-600:])
            self.assertIn("7 of the screen's 11 candidates have no row", out)
            code, out, rec = repeat(body(cut), "--tuned-reason", "the screen's machine ended after four cells")
            self.assertEqual(code, 0, out[-600:])
            self.assertEqual((rec["missing_names"], rec["tuned_reason"]),
                             ([n for n in oh.E1_SCREEN if n not in cut], "the screen's machine ended after four cells"))
            # The rows of another screen: seed 7, places 1 to 11 in the names' order.
            other = "name,failed_share,p95_ms,kernel_values,offered,failed,void,run_tag\n" + "".join(
                f"{name},0.0,{1000 + 10 * i}.0,{0 if name == 'untuned' else 1},70,0,0,"
                f"oh_20261201T000000Z_s7_e1_{i + 1:02d}_1_screen_n160\n" for i, name in enumerate(oh.E1_SCREEN))
            code, out, _ = repeat(other)
            self.assertEqual(code, 1, out[-600:])
            self.assertIn("the screen plan of seed 7 gives it place", out)
            code, out, rec = repeat(other, "--tuned-reason", "a test")
            self.assertEqual(code, 0, out[-600:])
            self.assertTrue(rec["foreign_rows"] and "n160" in json.dumps(rec["rows"]))
            # Rows of two launches (two stamps), and a row with no tag: refused.
            two = body(oh.E1_SCREEN, tag=lambda c: f"oh_2026122{c['order'] % 2}T063000Z_s42_e1_{c['order']:02d}_1_screen_n672")
            code, out, _ = repeat(two)
            self.assertEqual(code, 1, out[-600:])
            self.assertIn("2 values of the stamp", out)
            code, out, _ = repeat(body(oh.E1_SCREEN, tag=lambda c: ""))
            self.assertEqual(code, 1, out[-600:])
            self.assertIn("is no tag of a screen cell of this tree", out)
            # A void cell: refused without a reason; with one, the analysis's choice (the void row is no candidate).
            code, out, _ = repeat(body(oh.E1_SCREEN, void=("all8",)))
            self.assertEqual(code, 1, out[-600:])
            code, out, rec = repeat(body(oh.E1_SCREEN, void=("all8",)), "--tuned-reason", "all8's cell was void")
            self.assertEqual(code, 0, out[-600:])
            self.assertEqual((rec["void_names"], rec["setting_of_set_up_1"] != "all8"), (["all8"], True))
            # Fewer than 59 offered commands for a candidate: no choice, as the analysis makes none. Refused.
            few = body(oh.E1_SCREEN).replace(",70,0,0,", ",58,0,0,", 1)
            code, out, _ = repeat(few, "--tuned-reason", "a test")
            self.assertEqual(code, 1, out[-600:])
            self.assertIn("fewer than 59 offered commands", out)

    def test_each_plan_takes_its_own_id_only(self) -> None:
        with short_tmpdir() as td:
            h = Host(td, levels=oh.e1_levels(3.5))
            for plan, other in (("e1", "E61t"), ("e1-smoke", "E61"), ("e1-screen", "E61"), ("e1-screen", "E61s")):
                code, text = h.main("--plan", plan, "--experiment-id", other, *(FEW if plan == "e1" else ()))
                self.assertEqual(code, 1, text[-400:])
                self.assertIn(f"--experiment-id '{other}' is not the id of --plan {plan}", text)
            self.assertEqual(h.calls(checks=True), [])

    def test_the_tuned_cell_fails_when_its_setting_was_not_applied(self) -> None:
        # tuned_applied 0 or empty with memory.high set fails the soft limit's rule.
        for applied in (0, ""):
            with self.subTest(applied=applied), short_tmpdir() as td:
                h = Host(td)
                h.scenario(**{"_1_ladder_": {"pswpout": 50, "applied": applied}})
                code, text = h.main("--plan", "e1-smoke", "--skip-setups", "2,3,4,5,4C,3A,3U,4G,4E")
                self.assertEqual(code, 3, text[-600:])
                self.assertIn(f"the soft limit: FAIL: tuned_applied {applied if applied != '' else 'not written'}, "
                              "memory.high 1530000000", text)

    def test_a_screen_cell_with_no_offered_command_cannot_win(self) -> None:
        # A candidate that offered nothing has share 1 and 60,000 ms in the rows, and the
        # analysis's floor of 59 offered commands makes no choice from such rows.
        with short_tmpdir() as td:
            h = Host(td, levels=oh.e1_levels(3.5))
            kernel_files(td / "sys", h.proc)
            order = [c["tuned"] for c in oh.e1_screen_plan(42, oh.e1_levels(3.5))]
            fast = f"_{order.index('ksm') + 1:02d}_1_screen_"
            h.scenario(**{fast: {"n_cmds": 0}})
            code, text = h.main("--plan", "e1-screen", "--sys-root", str(td / "sys"))
            self.assertEqual(code, 0, text[-600:])
            rows = {r["name"]: r for r in csv.DictReader(next((h.results / "E61t").glob("tuned_screen_*.csv")).open())}
            self.assertEqual((rows["ksm"]["offered"], rows["ksm"]["failed_share"], rows["ksm"]["p95_ms"]),
                             ("0", "1.0", "60000.0"))
            self.assertIn("TUNED SCREEN: no choice: fewer than 59 offered commands, or no count of them, for ksm (0)", text)

    def test_the_checks_file_is_checked_before_the_first_call(self) -> None:
        # A check file that is not the table's stops the run before any call.
        with short_tmpdir() as td:
            h = Host(td, levels=oh.e1_levels(3.5))
            (td / "fleets" / "e1-vm16-n16-s42.json").write_text("{}")
            for plan in ("e1", "e1-screen"):
                code, text = h.main("--plan", plan, *(FEW if plan == "e1" else ()))
                self.assertEqual(code, 1, text[-400:])
                self.assertIn("e1-vm16-n16-s42.json has the checksum", text)
            self.assertEqual(h.calls(checks=True), [])

    def test_a_cell_file_that_breaks_the_leak_rule_is_not_written(self) -> None:
        # check_tree before the write. A pattern of the run-time file that the cell file holds (its level).
        with short_tmpdir() as td:
            pats = td / "pats.txt"
            pats.write_text("workload_sha256\n")
            h = Host(td, levels=oh.e1_levels(3.5))
            with mock.patch.dict(os.environ, {"COPACK_LEAK_PATTERNS_FILE": str(pats)}):
                code, text = h.main("--plan", "e1", *FEW)
            self.assertEqual(code, 4, text[-600:])
            self.assertIn("E1 CELL FILE REFUSED by the leak rule", text)
            self.assertFalse(list((h.results / "E61" / "cells").rglob("cell.json")))
            voids = list((h.results / "E61" / "cells").rglob("cell_void.json"))
            self.assertTrue(voids)
            self.assertNotIn("workload_sha256", voids[0].read_text())

    def test_the_count_of_kernel_values_is_read_from_the_host_before_the_cell(self) -> None:
        with short_tmpdir() as td:
            kernel_files(td / "sys", td / "proc")
            got = {name: oh.candidate_kernel_values(name, td / "sys", td / "proc") for name in oh.E1_SCREEN}
            # zswap writes `max` to memory.zswap.max, which a fresh cgroup holds: 1 value, not 2.
            self.assertEqual(got, {"untuned": 0, "zswap": 1, "zswap_cap": 2, "memhigh": 1, "zswap_memhigh": 3,
                                   "noreadahead": 1, "swappiness100": 1, "ksm": 3, "nomglru": 1, "all8": 9,
                                   "swapdrive": 0})
            self.assertTrue(all(isinstance(v, int) for v in got.values()))
            # A host that holds a value already: the setting does not change it.
            kernel_files(td / "sys", td / "proc", swappiness="100", lru_gen="0x0000", ksm_advisor="none [scan-time]")
            self.assertEqual([oh.candidate_kernel_values(n, td / "sys", td / "proc")
                              for n in ("swappiness100", "nomglru", "ksm", "all8")], [0, 0, 2, 6])
            # A file that cannot be read counts as changed.
            self.assertEqual(oh.candidate_kernel_values("noreadahead", td / "none", td / "none"), 1)

    def test_the_screen_runs_each_candidate_once_and_writes_the_rows_that_the_repeats_read(self) -> None:
        with short_tmpdir() as td:
            measured = oh.e1_levels(3.5)
            h = Host(td, levels=measured)
            kernel_files(td / "sys", h.proc)
            order = [c["tuned"] for c in oh.e1_screen_plan(42, measured)]
            tag = {name: f"_{i + 1:02d}_1_screen_" for i, name in enumerate(order)}
            # ksm is the fastest; noreadahead is within 10% of it; zswap fails a quarter of its commands;
            # nomglru's cell ends with exit code 3 and is void.
            h.scenario(**{tag["ksm"]: {"cmd_s": 0.2}, tag["noreadahead"]: {"cmd_s": 0.21}, tag["zswap"]: {"bad": 5},
                          tag["nomglru"]: {"exit": 3}})
            code, text = h.main("--plan", "e1-screen", "--sys-root", str(td / "sys"))
            self.assertEqual(code, 4, text)  # one void cell
            calls = h.calls()
            self.assertEqual(len(calls), 1 + len(oh.E1_SCREEN))  # the 16-VM check, then each candidate once
            self.assertIn("vm_check", calls[0]["env"]["COPACK_RUN_TAG"])
            self.assertEqual({c["env"]["COPACK_EXPERIMENT_ID"] for c in calls}, {"E61t"})
            self.assertEqual([oh.screen_name_of(json.load(open(c["env"]["COPACK_FC_CONFIG"]))) for c in calls[1:]], order)
            self.assertEqual({(c["args"][1], c["env"]["COPACK_MODE"], c["env"]["COPACK_SCHED"], c["env"]["COPACK_IO_GATE"])
                              for c in calls[1:]}, {(str(measured[0.50]), "delta", "fcfs", "0")})
            path = next((h.results / "E61t").glob("tuned_screen_*.csv"))
            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(list(rows[0])[:4], ["name", "failed_share", "p95_ms", "kernel_values"])
            self.assertEqual([r["name"] for r in rows], order)
            by = {r["name"]: r for r in rows}
            self.assertEqual((by["untuned"]["failed_share"], by["untuned"]["kernel_values"], by["untuned"]["offered"]),
                             ("0.0", "0", "60"))
            # The nearest rank: 0.95 of 60 is rank 57, the command of 556 ms (500 ms and 1 ms more for each later one).
            self.assertEqual((by["untuned"]["p95_ms"], by["ksm"]["p95_ms"], by["noreadahead"]["p95_ms"]),
                             ("556.0", "256.0", "266.0"))
            self.assertEqual((by["zswap"]["failed_share"], by["zswap"]["failed"]), ("0.083333", "5"))
            self.assertEqual((by["nomglru"]["failed_share"], by["nomglru"]["p95_ms"], by["nomglru"]["void"]),
                             ("1.0", "60000.0", "1"))
            self.assertEqual({r["name"]: r["kernel_values"] for r in rows},
                             {"untuned": "0", "zswap": "1", "zswap_cap": "2", "memhigh": "1", "zswap_memhigh": "3",
                              "noreadahead": "1", "swappiness100": "1", "ksm": "3", "nomglru": "1", "all8": "9",
                              "swapdrive": "0"})
            # The tree's rule reads the file as it is: noreadahead wins (within 10% of ksm, fewer kernel values).
            tool = oh.load_tool(REPO / "analysis" / "tuned_screen.py", "tuned_screen_for_test")
            got = oh.screen_choice(oh.screen_rows(path), tool)
            choice = got["choice"]
            self.assertEqual((choice.winner, choice.any_held, got["void"], got["missing"], got["foreign"]),
                             ("noreadahead", True, ["nomglru"], [], []))
            for line in choice.lines():
                self.assertIn(f"TUNED SCREEN: {line}", text)
            # A repeat takes the file with --tuned-screen; with a void cell in it, only with a reason. Then it runs
            # the setting and its record names the void cell and each row's tag.
            code, repeat = h.main("--plan", "e1", "--dry-run", "--tuned-screen", str(path), *KNOWN)
            self.assertEqual(code, 0, repeat)
            self.assertIn("CHECK THAT A REAL RUN WOULD FAIL: the screen's rows", repeat)
            self.assertIn("1 candidates have a void cell: nomglru", repeat)
            code, repeat = h.main("--plan", "e1", "--dry-run", "--tuned-screen", str(path), "--tuned-reason",
                                  "nomglru's cell was void; the rest is one screen", *KNOWN)
            self.assertEqual(code, 0, repeat)
            self.assertNotIn("CHECK THAT A REAL RUN WOULD FAIL: the screen's rows", repeat)
            self.assertIn("SET-UP 1: its setting noreadahead is chosen by the screen.", repeat)
            self.assertIn("TUNED SCREEN, taken with --tuned-reason 'nomglru's cell was void; the rest is one screen': "
                          "1 candidates have a void cell: nomglru", repeat)
            # Each cell that is not void has its cell file of kind screen with the candidate, the count and
            # the recorded lines of the choice; the void one has cell_void.json and no cell.json.
            folders = sorted((h.results / "E61t" / "cells").iterdir())
            self.assertEqual(len(folders), len(oh.E1_SCREEN))
            metas = [json.loads((f / "cell.json").read_text()) for f in folders if (f / "cell.json").exists()]
            self.assertEqual(len(metas), len(oh.E1_SCREEN) - 1)
            self.assertEqual({(m["kind"], m["setup"], m["level"], m["experiment_id"], m["repeat"]) for m in metas},
                             {("screen", "1", "0.50", "E61t", 42)})
            self.assertEqual({m["tuned_setting"]: m["kernel_values"] for m in metas}["all8"], 9)
            self.assertTrue(all(m["screen_choice_lines"] == choice.lines() for m in metas))
            void = [f for f in folders if (f / "cell_void.json").exists()]
            self.assertEqual([json.loads((f / "cell_void.json").read_text())["tuned_setting"] for f in void], ["nomglru"])
            # The rows of the run script say the same.
            ran = {r["screen_name"]: r for r in h.rows("E61t", "e1_screen") if r["e1_setup"] == "1"}
            self.assertEqual((ran["zswap"]["screen_failed_share"], ran["zswap"]["kernel_values"],
                              ran["zswap"]["tuned_chosen_by"]), ("0.083333", "1", "plan"))
            self.assertFalse(list((h.results / "E61t").glob("one_host_e1_tuned_choice_*.json")))  # no choice was given

    def test_the_screen_takes_no_setting_and_no_rows(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)  # the draft levels: the dry run uses the predicted value
            for more in (("--tuned-setting", "all8", "--tuned-reason", "x"), ("--tuned-screen", str(td / "rows.csv"))):
                code, text = h.main("--plan", "e1-screen", *more)
                self.assertEqual(code, 1, text)
                self.assertIn("give no --tuned-setting and no --tuned-screen", text)
            self.assertEqual(h.calls(checks=True), [])
            # The dry run prints the check, each candidate's cell, the order and the form of the rows.
            code, text = h.main("--plan", "e1-screen", "--dry-run")
            self.assertEqual(code, 0, text)
            cells = [line for line in text.splitlines() if line.startswith("E1 CELL ")]
            self.assertEqual(len(cells), len(oh.E1_SCREEN))
            self.assertIn("set-up 1 (untuned swap, stock server)", cells[0])
            self.assertIn("set-up 1 (tuned swap (swapdrive), stock server)", cells[-1])
            self.assertNotIn("NOT IN THE TABLE", text)
            self.assertIn("COPACK_EXPERIMENT_ID=E61t", text)
            self.assertIn("name, failed_share, p95_ms, kernel_values", text)
            self.assertIn("E1 ORDER seed 42: 01:1[untuned]@", text)

    def test_each_cell_of_a_repeat_has_its_folder_and_its_cell_file(self) -> None:
        with short_tmpdir() as td:
            measured = oh.e1_levels(3.5)
            h = Host(td, levels=measured)
            h.scenario(**{"_4_main_n48": {"exit": 3}})
            code, text = h.main("--plan", "e1", *FEW)
            self.assertEqual(code, 4, text)
            results = h.results / "E61"
            rows = [r for r in h.rows("E61") if not r["not_run_because"] and r["e1_setup"] != "VM16"]
            self.assertEqual(len(rows), 8)  # set-ups 3 and 4: at the level 0.50, in bursts of 8 and 32, all real
            for r in rows:
                folder = results / r["cell_dir"]
                self.assertEqual(r["cell_dir"], f"cells/{r['run_tag']}")
                void = r["void"] == "1"
                self.assertEqual(((folder / "cell.json").exists(), (folder / "cell_void.json").exists()), (not void, void))
                meta = json.loads((folder / ("cell_void.json" if void else "cell.json")).read_text())
                self.assertEqual(meta["schema"], "copack-e1-cell/1")
                burst = int(r["e1_kind"][5:]) if r["e1_kind"].startswith("burst") else 0
                self.assertEqual((meta["setup"], meta["kind"], meta["tag"], meta["repeat"], meta["sessions"], meta["burst"],
                                  meta["level"], meta["experiment_id"], meta["run_id"], meta["void"]),
                                 (r["e1_setup"], "burst" if burst else "main", "", 42, int(r["e1_level"]), burst,
                                  "real" if r["e1_level"] == "48" else "0.50", "E61", r["run_id"], int(void)))
                # The window and the instants are on the run clock: the file's (5 to 1,200 s; 525, 750 and 975 s)
                # plus the fleet's zero, which the row puts 2 s after the run's start. The cell file names the zero.
                if not void:
                    self.assertEqual((meta["fleet_zero_s"], meta["window_start_s"], meta["window_end_s"]),
                                     (2.0, 7.0, 1202.0))
                    self.assertEqual(meta["burst_instants_s"], [527.0, 752.0, 977.0] if burst else [])
                # The fleet file by its path from the folder, and the cell's files by theirs.
                fleet = (folder / meta["fleet_file"]).resolve()
                self.assertEqual(hashlib.sha256(fleet.read_bytes()).hexdigest(), meta["workload_sha256"])
                self.assertEqual(set(meta["files"]), {"row", "commands", "requests", "parks", "freezes", "samplers"})
                self.assertEqual((meta["files"]["parks"], meta["files"]["freezes"]), (None, None))
                for key in ("row", "commands", "requests", "samplers"):
                    self.assertTrue((folder / meta["files"][key]).is_file(), key)
                with (folder / meta["files"]["commands"]).open(newline="") as f:
                    commands = list(csv.DictReader(f))
                self.assertEqual((len(commands), {c["run_id"] for c in commands}), (62, {r["run_id"]}))
                with (folder / meta["files"]["row"]).open(newline="") as f:
                    self.assertEqual([x["run_id"] for x in csv.DictReader(f)], [r["run_id"]])
                with (folder / meta["files"]["samplers"]).open(newline="") as f:
                    self.assertEqual(next(csv.reader(f)), list(oh.FAST_COLUMNS))
                self.assertEqual(meta["gate_closed_share_pct"], None)  # the stand-in lane wrote no gate file
            # The 16-VM check is no cell of the analysis.
            self.assertEqual(len(list((results / "cells").iterdir())), 8)
            # Park records of one run are copied by their run id; a run with none has no file.
            (results / "parks.jsonl").write_text('{"schema": "copack-parks/1", "run_id": "a", "kill_mono_ms": 1.5}\n'
                                                 '{"schema": "copack-parks/1", "run_id": "b", "kill_mono_ms": 2.5}\n')
            self.assertEqual(oh.copy_lines(results / "parks.jsonl", td / "p.jsonl", "b"), 1)
            self.assertEqual(json.loads((td / "p.jsonl").read_text())["kill_mono_ms"], 2.5)
            self.assertIsNone(oh.copy_lines(results / "parks.jsonl", td / "q.jsonl", "c"))
            self.assertFalse((td / "q.jsonl").exists())

    def test_only_a_row_of_set_up_1_has_a_name_of_the_screen(self) -> None:
        with short_tmpdir() as td:
            h = Host(td, levels=oh.e1_levels(3.5))
            kernel_files(td / "sys", h.proc)
            code, text = h.main("--plan", "e1-screen", "--sys-root", str(td / "sys"))
            self.assertEqual(code, 0, text)
            rows = h.rows("E61t", "e1_screen")
            check = [r for r in rows if r["e1_setup"] == "VM16"]
            self.assertEqual([r["screen_name"] for r in check], [""])  # the check runs plain swap, and is no candidate
            names = [r["screen_name"] for r in rows if r["screen_name"]]
            self.assertEqual(sorted(names), sorted(oh.E1_SCREEN))  # one row for each name
            path = next((h.results / "E61t").glob("tuned_screen_*.csv"))
            tool = oh.load_tool(REPO / "analysis" / "tuned_screen.py", "tuned_screen_for_test")
            self.assertTrue(tool.choose(oh.screen_rows(path)).any_held)  # choose() takes the rows as written

    def test_every_line_of_a_rows_file_and_every_cell_file_passes_the_leak_rule(self) -> None:
        from copack_agents import leak_check

        pats = leak_check.load_leak_patterns()
        for plan, kind, exp, more in (("e1", "e1", "E61", FEW), ("e1-smoke", "e1_smoke", "E61s", ()),
                                      ("e1-screen", "e1_screen", "E61t", ())):
            with self.subTest(plan=plan), short_tmpdir() as td:
                h = Host(td, levels=PREDICTED if plan == "e1-smoke" else oh.e1_levels(3.5))
                kernel_files(td / "sys", h.proc)
                h.scenario(**{"_c0_": {"bad": 3}})
                self.last_rows, real_append = [], oh.append_e1_row

                def keep(path, row):
                    self.last_rows.append(dict(row))
                    real_append(path, row)

                with mock.patch.object(oh, "append_e1_row", keep):
                    code, text = h.main("--plan", plan, "--sys-root", str(td / "sys"), *more)
                self.assertIn(code, (0, 3), text)
                rows = h.rows(exp, kind)
                self.assertGreater(len(rows), 1)
                for n, row in enumerate(rows, start=2):
                    leak_check.check_row(row, pats)  # raises on a path, a 12-digit number or 7 decimal places
                # The row in memory (which the command after each row gets) names its access log by its name.
                logs = [r.get("access_log") for r in self.last_rows if r.get("access_log")]
                self.assertTrue(logs and all(x.startswith("access_oh_") and "/" not in x for x in logs), logs)
                for cell in (h.results / exp).rglob("cell*.json"):
                    leak_check.check_tree(json.loads(cell.read_text()), pats, cell.name)
                for screen in (h.results / exp).glob("tuned_screen_*.csv"):
                    with screen.open(newline="") as f:
                        for row in csv.DictReader(f):
                            leak_check.check_row(row, pats)

    # --- More edges of the screen, the cell file and the 16-VM check. ---

    def test_a_row_zero_that_the_command_rows_do_not_share_makes_the_screen_cell_void(self) -> None:
        # The analysis stops on a cell whose row puts the fleet's zero more than 1 ms from where its command
        # rows put it. The run script refuses the same cell, and the screen makes it void.
        fleet = {"agents": [{"agent_id": "a1", "calls": [
            {"sched_ms": 400_000.0 + 1000.0 * i, "idle_before_ms": 45000, "tool": {"op": "read"}} for i in range(70)],
            "end": {}}], "scaling": {"horizon_ms": 600_000.0}}
        cmds = [{"agent_id": "a1", "turn": str(i), "step": "0", "op": "READ", "ok": "1", "server": "standin",
                 "idle_before_ms": "45000", "sched_s": str(402.5 + i), "end_s": str(403.0 + i)} for i in range(70)]

        def row(zero_s):
            return {"run_start_mono_ms": "3000.0", "t0_mono_ms": str(3000.0 + 1000.0 * zero_s)}

        self.assertEqual(oh.fleet_zero_s(cmds, fleet, row(2.5)), 2.5)
        self.assertAlmostEqual(oh.fleet_zero_s(cmds, fleet, row(2.5009)), 2.5009, places=9)   # 0.9 ms: within the rule
        self.assertEqual(oh.headline(cmds, (302.5, 602.5), "standin", fleet=fleet, harness_row=row(2.5)), (70, 0, 500.0))
        for zero in (2.45, 2.55, 2.4985, 2.5015, 0.0, -5.0):  # 50 ms, both signs, and just past 1 ms
            with self.assertRaises(ValueError, msg=str(zero)) as raised:
                oh.fleet_zero_s(cmds, fleet, row(zero))
            self.assertIn("the row puts the fleet file's zero at", str(raised.exception))
            with self.assertRaises(ValueError):
                oh.headline(cmds, (302.5, 602.5), "standin", fleet=fleet, harness_row=row(zero))
        with self.assertRaises(ValueError):
            oh.fleet_zero_s(cmds, fleet, {"run_start_mono_ms": "3000.0", "t0_mono_ms": "nan"})
        # Through the screen's own steps: the cell is void, its row cannot win, and its reason says why.
        with short_tmpdir() as td:
            (td / "f.json").write_text(json.dumps(dict(fleet, source={"name": "a test; pack_starts_ms=300000.0"})))
            run = oh.E1Run(oh.parse_args(["--plan", "e1-screen", "--harness", "replay", "--results-dir", str(td)]), [42], {})
            cell = {"tuned": "ksm", "share": 0.50, "kind": "screen"}
            for zero, void in ((2.5, 0), (2.45, 1)):
                rows = {"commands": cmds, "requests": [], "harness": row(zero), "fleet": fleet}
                window = run.run_clock_window({"path": td / "f.json"}, rows)
                r = {"void": 0, "void_because": "", "kernel_values": 3}
                with contextlib.redirect_stdout(io.StringIO()):
                    run.screen_row(cell, r, window, rows)
                self.assertEqual(r["void"], void, zero)
                if void:
                    self.assertEqual((window["fleet_zero_s"], r["screen_failed_share"], r["screen_p95_ms"]),
                                     (None, 1.0, 60000.0))
                    self.assertIn("the row puts the fleet file's zero at 2.450 s, and the command rows put it at 2.500 s",
                                  r["void_because"] + window["no_zero_because"])
                else:
                    self.assertEqual((window["fleet_zero_s"], window["window_start_s"], r["screen_offered"],
                                      r["screen_p95_ms"]), (2.5, 302.5, 70, 500.0))

    def test_a_cell_with_a_window_and_no_zero_is_void(self) -> None:
        # A cell file never holds a window whose clock it does not name. A row with no run_start_mono_ms
        # (and a fleet file with no fixed time) gives no zero: the cell is void and has only cell_void.json.
        with short_tmpdir() as td:
            h = Host(td, levels=oh.e1_levels(3.5))
            h.scenario(**{"_3_main_n736": {"no_run_start": True}})
            code, text = h.main("--plan", "e1", *FEW)
            self.assertEqual(code, 4, text[-600:])
            rows = [r for r in h.rows("E61") if r["e1_setup"] == "3" and r["e1_kind"] == "main" and r["e1_level"] == "736"]
            self.assertEqual([r["void"] for r in rows], ["1"])
            self.assertIn("the fleet clock's zero on the run clock is not known", rows[0]["void_because"])
            folder = h.results / "E61" / rows[0]["cell_dir"]
            self.assertEqual(((folder / "cell.json").exists(), (folder / "cell_void.json").exists()), (False, True))
            # Every cell file of the run that is not void names its zero, and its window is that much later.
            metas = [json.loads(p.read_text()) for p in (h.results / "E61" / "cells").rglob("cell.json")]
            self.assertTrue(metas)
            self.assertEqual({(m["fleet_zero_s"], m["window_start_s"], m["window_end_s"]) for m in metas},
                             {(2.0, 7.0, 1202.0)})

    def test_the_screens_lines_go_through_the_leak_rule_before_they_go_into_a_cell_file(self) -> None:
        # finish_screen writes the choice's lines into each screen cell file. Lines that the rule refuses
        # (here by a run-time pattern that only the lines hold) are not written.
        with short_tmpdir() as td:
            pats = td / "pats.txt"
            pats.write_text("tuned line: \n")
            h = Host(td, levels=oh.e1_levels(3.5))
            kernel_files(td / "sys", h.proc)
            with mock.patch.dict(os.environ, {"COPACK_LEAK_PATTERNS_FILE": str(pats)}):
                code, text = h.main("--plan", "e1-screen", "--sys-root", str(td / "sys"))
            self.assertEqual(code, 0, text[-600:])
            self.assertIn("the choice's lines are not written into the screen's cell files: the leak rule refuses them", text)
            metas = [json.loads(p.read_text()) for p in (h.results / "E61t" / "cells").rglob("cell.json")]
            self.assertEqual(len(metas), len(oh.E1_SCREEN))
            self.assertFalse(any("screen_choice_lines" in m for m in metas))

    def test_a_rows_file_with_no_count_of_offered_commands_is_refused(self) -> None:
        # A whole screen whose rows have no `offered` value (a file of an older screen) gives no choice,
        # with a reason too, as a row with fewer than 59 does.
        plan = oh.e1_screen_plan(42, {0.50: 672})
        for head, offered in (("name,failed_share,p95_ms,kernel_values,offered,failed,void,run_tag\n", ""),
                              ("name,failed_share,p95_ms,kernel_values,failed,void,run_tag\n", None)):
            body = head + "".join(
                f"{c['tuned']},0.0,{1000 + 10 * c['order']}.0,{0 if c['tuned'] == 'untuned' else 1},"
                + ("" if offered is None else f"{offered},")
                + f"0,0,oh_20261222T063000Z_s42_e1_{c['order']:02d}_1_screen_n672\n" for c in plan)
            for more in ((), ("--tuned-reason", "an older screen")):
                with self.subTest(head=head, more=more), short_tmpdir() as td:
                    h = Host(td)
                    (td / "rows.csv").write_text(body)
                    code, text = h.main("--plan", "e1", "--tuned-screen", str(td / "rows.csv"), *more, *ONLY_SETUP_1)
                    self.assertEqual(code, 1, text[-600:])
                    self.assertIn("or no count of them, for untuned (no count)", text)
                    self.assertEqual(h.calls(checks=True), [])
        self.assertIsNone(oh.screen_choice([{"name": "untuned", "failed_share": 0.0, "p95_ms": 5.0, "kernel_values": 0,
                                             "void": "0", "offered": "", "run_tag": ""}], None)["choice"])

    def test_no_cell_of_l0_runs_with_an_unlimited_server_group(self) -> None:
        # The 16-VM check gave no memory of the server at its start. L0 runs no cell with memory.max of
        # `server` at max: each cell gets a row that says why, C0 leaves no cell file, and L0 ends with exit code 3.
        with short_tmpdir() as td:
            h = Host(td)
            h.scenario(**{"vm_check": {"no_server_memory": True}})
            code, text = h.main("--plan", "e1-smoke")
            self.assertEqual(code, 3, text[-800:])
            self.assertEqual(len(h.calls()), 1)  # the check, and no cell
            self.assertIn("L0 RULE the server's limit: FAIL: the server's own memory at its start is not known", text)
            rows = [r for r in h.rows("E61s", "e1_smoke") if r["e1_setup"] != "VM16"]
            self.assertEqual(len(rows), len(oh.e1_smoke_plan(42, PREDICTED, oh.E1_SMOKE_LIMIT_MB)))
            self.assertTrue(all("not known" in r["not_run_because"] or "probe" in r["not_run_because"] for r in rows))
            self.assertFalse((h.results / "E61s" / "cells").exists())
        # A void check that did measure the server's memory: the cells run, each with the limit by the rule.
        with short_tmpdir() as td:
            h = Host(td)
            h.scenario(**{"vm_check": {"verified": 15}})
            code, text = h.main("--plan", "e1-smoke")
            self.assertEqual(code, 3, text[-800:])
            cells = [c for c in h.calls() if "vm_check" not in c["env"]["COPACK_RUN_TAG"]]
            self.assertTrue(cells)
            self.assertEqual({c["env"]["COPACK_SERVER_MAX_MB"] for c in cells}, {str(5120 + 3072 + 1024)})

    def test_a_pswpout_that_cannot_be_read_voids_the_check(self) -> None:
        # No pswpout at the second reading is not "no growth".
        with short_tmpdir() as td:
            h = Host(td, levels=oh.e1_levels(3.5))
            h.scenario(**{"vm_check": {"no_pswpout": True}})
            code, text = h.main("--plan", "e1", *FEW)
            self.assertEqual(code, 4, text[-800:])
            self.assertIn("pswpout grew by an unknown count between the two readings", text)
            check = json.loads(next((h.results / "E61").glob("one_host_e1_vm_check_*.json")).read_text())
            self.assertEqual((check["reading_at_t0"]["pswpout"], check["reading_after_tools"]["pswpout"],
                              check["kernel_mib_per_vm"]), (5, None, None))

    def test_a_stand_in_that_did_not_end_with_0_or_3_voids_the_check(self) -> None:
        # The stand-in's exit code: 3 is printed and recorded; any other code but 0 voids the check.
        for rc, void in ((0, False), (3, False), (1, True), (2, True), (143, True)):
            with self.subTest(rc=rc), short_tmpdir() as td:
                h = Host(td, levels=oh.e1_levels(3.5))
                h.scenario(**{"vm_check": {"standin_rc": rc}})
                code, text = h.main("--plan", "e1", *FEW)
                check = json.loads(next((h.results / "E61").glob("one_host_e1_vm_check_*.json")).read_text())
                self.assertEqual((code, check["standin_exit_code"], check["kernel_mib_per_vm"] is None),
                                 (4 if void else 0, str(rc), void), text[-600:])
                if void:
                    self.assertIn(f"the stand-in, which gave every answer, ended with exit code {rc}", text)
                    self.assertEqual(len(h.calls()), 1)

    def test_the_check_records_reclaim_counts_only_when_memory_stat_has_them(self) -> None:
        # pgscan and pgsteal of `sandboxes` at both readings, a record that no rule reads. A kernel whose
        # memory.stat has none gives null, and the check is as before.
        with short_tmpdir() as td:
            h = Host(td, levels=oh.e1_levels(3.5))
            h.scenario(**{"vm_check": {"no_pg": True}})
            code, text = h.main("--plan", "e1", *FEW)
            self.assertEqual(code, 0, text[-600:])
            check = json.loads(next((h.results / "E61").glob("one_host_e1_vm_check_*.json")).read_text())
            self.assertEqual([check[k][p] for k in ("reading_at_t0", "reading_after_tools") for p in oh.E1_RECLAIM_COUNTS],
                             [None, None, None, None])
            self.assertEqual(check["kernel_mib_per_vm"], 3.5)

    def test_the_hard_end_of_l0_holds_its_longest_path(self) -> None:
        # From the tracked table: every slot of L0, one more T4 cell (the fallback), and the 16-VM check.
        table = oh.read_fleets_table(REPO / "benchmarks" / "trace_replay" / "fleets.built")

        def slot(kind: str, sessions: int) -> float:
            return oh.fleet_of_seed(table, 42, sessions, experiment=oh.E1_KIND_EXPERIMENT[kind])["horizon_s"] \
                + oh.E1_CELL_OVERHEAD_S

        cells = oh.e1_smoke_plan(42, PREDICTED, oh.E1_SMOKE_LIMIT_MB)
        self.assertEqual(len(cells), 14)  # 13, and set-up 3O's ladder cell
        minutes = (sum(slot(c["kind"], c["level"]) for c in cells) + slot("t4", oh.E1_T4_FALLBACK)
                   + oh.E1_CHECK_SLOT_S) / 60
        self.assertEqual(minutes, 192.5)  # the check's slot of 900 s: 15 minutes; 3O's ladder cell 11.5
        self.assertEqual(oh.E1_SMOKE_HARD_END_MIN, 240)
        self.assertEqual(oh.E1_SMOKE_HARD_END_MIN - oh.E1_SMOKE_BOOT_MIN - minutes, 12.5)  # room to spare
        # 3O's ladder cell is the last one, so it is the first that a slow L0 leaves out. L0's own cells
        # take 181 minutes: an overrun must pass 12.5 + 11.5 = 24 minutes before one of them (the ramp) is lost.
        self.assertEqual((cells[-1]["setup"], cells[-1]["kind"], cells[-2]["kind"]), ("3O", "ladder", "ramp"))
        last = slot(cells[-1]["kind"], cells[-1]["level"]) / 60
        self.assertEqual((last, minutes - last), (11.5, 181.0))
        self.assertEqual(oh.E1_SMOKE_HARD_END_MIN - oh.E1_SMOKE_BOOT_MIN - (minutes - last), 24.0)
        # The 16-VM check's file is in the table, with a horizon that its slot holds.
        check = oh.fleet_of_seed(table, oh.E1_CHECK_SEED, oh.E1_CHECK_VMS, experiment=oh.E1_KIND_EXPERIMENT["vm16"])
        self.assertLessEqual(check["horizon_s"] + oh.E1_CELL_OVERHEAD_S, oh.E1_CHECK_SLOT_S)


if __name__ == "__main__":
    unittest.main()
