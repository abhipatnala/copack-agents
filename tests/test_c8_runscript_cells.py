"""Test C's calls on a stand-in lane of this file's own: the cell folders and c8_cell.json, the servers file,
the void rules, the cut to 24 sessions and the host sampler.

The stand-in lane logs each call and writes what the lane leaves for a C call (each server's log, stats and
memory files, the times file, the probe's rows) and what the fleet harness writes (its result row, the command,
call, server and metrics rows). Nothing starts a VM, a server or a cgroup write.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_c8_runscript import SERVER_KEYS, build_c8_fleets, oh  # noqa: E402

MIB = 1024 ** 2
GIB = 1024 ** 3

LANE_PY = r'''
import csv, hashlib, json, os, sys, time
from pathlib import Path
root = Path(os.environ["STANDIN_ROOT"])
env = {k: v for k, v in os.environ.items() if k.startswith("COPACK_")}
with open(root / "calls.jsonl", "a") as f:
    f.write(json.dumps({"args": sys.argv[1:], "env": env}) + "\n")
if env.get("COPACK_CHECKS_ONLY") == "1" or env.get("COPACK_PRINT_ONLY") == "1":
    sys.exit(0)
runtime, n, tag, exp = sys.argv[1], int(sys.argv[2]), env["COPACK_RUN_TAG"], env["COPACK_EXPERIMENT_ID"]
scenario = json.loads((root / "scenario.json").read_text()) if (root / "scenario.json").exists() else {}
change = next((v for k, v in scenario.items() if k in tag), {})
raw = Path(env["COPACK_RAW_DIR"]) / "runs" / exp
out = Path(os.environ["STANDIN_RESULTS"]) / exp
raw.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
proc = Path(os.environ["STANDIN_PROC"])
servers = json.loads(Path(env["COPACK_C_SERVERS_FILE"]).read_text())["servers"]
cg = Path(os.environ["STANDIN_CGROUP"]) / env["COPACK_PARENT_CGROUP"] / "server"
for s in servers:
    i = s["server"]
    (cg / f"s{i}").mkdir(parents=True, exist_ok=True)
    (cg / f"s{i}" / "memory.current").write_text(str((8000 + i) * 1024 * 1024))
    (raw / f"server_memory_{tag}_n{n}_s{i}.txt").write_text(f"{8 * 1024 * 1024} {3 * 1024 * 1024}\n")
    if i not in change.get("no_stats", []):  # a server that wrote no stats file
        stats = {"mode": change.get("stats_mode", {}).get(str(i), s["rule"]), "evictions": 10, "evicted_stale_table": 0}
        # A ttl_hold server's file shows its constant, as its environment gave it. stats_hold names another
        # value for a server (null: the file shows none).
        if s["rule"] == "ttl_hold":
            stats["hold_reload_s_per_block"] = float(env["COPACK_HOLD_RELOAD_S_PER_BLOCK"])
        if str(i) in change.get("stats_hold", {}):
            stats["hold_reload_s_per_block"] = change["stats_hold"][str(i)]
            if stats["hold_reload_s_per_block"] is None:
                del stats["hold_reload_s_per_block"]
        # stats_text gives a server's file as its whole text, for a file that holds no object.
        (raw / f"stats_fc_pathfinder_{runtime}_{tag}_s{i}.json").write_text(
            change.get("stats_text", {}).get(str(i), json.dumps(stats)))
if env.get("COPACK_E1_BUILD_GUEST") == "1":
    (raw / f"guest_image_{tag}.txt").write_text("built=0 runtime=mock commit=abc image=none packages=0\n")
for pid, comm, rss in ((101, "firecracker", 409600), (102, "firecracker", 512000), (103, "python3", 999999)):
    (proc / str(pid)).mkdir(parents=True, exist_ok=True)
    (proc / str(pid) / "comm").write_text(comm + "\n")
    (proc / str(pid) / "status").write_text(f"Name: {comm}\nVmRSS:\t{rss} kB\n")
# The kernel's count of OOM kills runs since the boot: each call starts from the value that the last one left.
oom_base = next((int(ln.split()[1]) for ln in (proc / "vmstat").read_text().splitlines() if ln.startswith("oom_kill ")), 0)
oom_line = "" if change.get("no_oom_line") else f"oom_kill {oom_base + change.get('oom_kill', 0)}\n"
(proc / "vmstat").write_text(f"pswpin 0\npswpout 5\noom_kill {oom_base}\n")
(raw / f"fleet_{tag}_n{n}.start").touch()
time.sleep(0.25)
if change.get("slow_s"):
    # A call that runs long. On TERM it goes on to its end as a lane does through its clean-up: it writes its
    # rows and ends with exit code 0, so that only the run script's own reason makes the call void.
    import signal
    class Term(Exception):
        pass
    def on_term(*_):
        raise Term
    signal.signal(signal.SIGTERM, on_term)
    try:
        time.sleep(change["slow_s"])
    except Term:
        pass
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
(proc / "vmstat").write_text(f"pswpin 0\npswpout {5 + change.get('pswpout', 0)}\n{oom_line}")
if env.get("COPACK_C_PROBE") and not change.get("no_probe_rows"):
    steps = json.loads(Path(env["COPACK_C_PROBE"]).read_text())["steps"]
    with open(raw / f"c8_probe_{tag}_n{n}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["schema", "step", "server", "case", "prompt_chars", "ttft_ms", "total_ms", "usage_prompt_tokens",
                    "cached_tokens", "ok", "error"])
        for p in steps:
            w.writerow(["copack-c8-probe-rows/1", p["step"], p["server"], p["case"], p["prompt_chars"], 50.0, 60.0,
                        100, 0, 1, ""])
if env.get("COPACK_C_PROBE_ONLY") != "1" and change.get("row", True):
    fleet = json.loads(Path(env["COPACK_FLEET_FILE"]).read_text())
    sha = hashlib.sha256(Path(env["COPACK_FLEET_FILE"]).read_bytes()).hexdigest()[:16]
    overlay = json.loads(Path(env["COPACK_FC_CONFIG"]).read_text())
    row = {"run_id": tag, "n_agents": n, "end_cause": change.get("end_cause", "target_reached"),
           "kv_gc_on": change.get("kv_gc_on", 0), "kv_gc_files_deleted": change.get("kv_gc_files_deleted", 0),
           "nvme_used_pct": 12.5, "lost_sessions": 0, "sandbox_mode": change.get("mode", overlay["sandbox_mode"]),
           "workload_sha": change.get("sha", sha), "completed_turns": 1, "verified_agents": n, "errors": 0}
    with open(out / f"fleet_fc_lane_{runtime}_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    # The sessions of each server in the file's order, and one tool command each, late by the server's value.
    late = change.get("late_s_by_server", {})
    server_of, start = {}, 0
    for s in servers:
        for a in fleet["agents"][start:start + s["sessions"]]:
            server_of[a["agent_id"]] = s["server"]
        start += s["sessions"]
    for name, header, rows in (
            ("commands.csv", ["schema", "run_id", "agent_id", "turn", "step", "arrival_s", "start_s", "end_s",
                              "sched_s", "server"],
             [["copack-commands/2", tag, a, 0, 0, 10.0 + late.get(str(g), 0.1), 10.2, 10.4, 10.0, "real"]
              for a, g in server_of.items()]),
            ("calls.csv", ["schema", "run_id", "agent_id", "call", "server"],
             [["copack-c8-calls/1", tag, a, 0, g] for a, g in server_of.items()]),
            ("servers.csv", ["schema", "run_id", "server"], [["copack-c8-server-rows/1", tag, s["server"]] for s in servers]),
            ("metrics.csv", ["schema", "run_id", "server", "sample_s"],
             [["copack-c8-metrics/1", tag, s["server"], 5.0] for s in servers])):
        new = not (out / name).exists()
        with open(out / name, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(header)
            w.writerows(rows)
    with open(out / "parks.jsonl", "a") as f:
        f.write(json.dumps({"run_id": tag, "agent_id": "x"}) + "\n")
(raw / f"c8_times_{tag}_n{n}.json").write_text(json.dumps(
    {"start_s": 120.5, "ready_s": [100.0 + s["server"] for s in servers], "stop_s": 30.2, "empty_s": 12.0}))
time.sleep(0.25)
(raw / f"fleet_{tag}_n{n}.stop").touch()
sys.exit(change.get("exit", 0))
'''

CELL_KEYS = ["schema", "plan", "kind", "experiment_id", "seed", "cell", "order", "corrected_order", "group_sessions",
             "tier2_gib", "sessions",
             "horizon_s", "fleet_file", "workload_id", "workload_sha256", "run_id", "run_tag", "void", "void_because",
             "servers", "start_s", "ready_s", "stop_s", "empty_s", "pswpout_delta", "swap_total_mb",
             "hold_reload_s_per_block", "kv_gc_asked", "kv_gc_on", "kv_gc_files_deleted", "disk_free_low_pct",
             "cut_24", "files", "oom_kill_delta", "smoke_calls"]


class Host:
    """A folder with the stand-in lane, a stand-in cgroup folder and /proc folder, and C's fleet files."""

    def __init__(self, td: Path, swap_kb: int = 0, groups=(48,)) -> None:
        self.td = td
        kit = td / "kit"
        kit.mkdir()
        (kit / "lane.py").write_text(LANE_PY, encoding="utf-8")
        self.lane = kit / "lane.sh"
        self.lane.write_text(f'exec "{sys.executable}" "{kit / "lane.py"}" "$@"\n', encoding="utf-8")
        self.results, self.raw, self.cgroup, self.proc = td / "results", td / "raw", td / "cg", td / "proc"
        self.proc.mkdir()
        (self.proc / "meminfo").write_text(f"MemTotal: {400 * 1024 * 1024} kB\nMemAvailable: {300 * 1024 * 1024} kB\n"
                                           f"SwapTotal: {swap_kb} kB\n", encoding="utf-8")
        (self.proc / "vmstat").write_text("pswpin 0\npswpout 5\noom_kill 0\n", encoding="utf-8")
        (td / "shm").mkdir()
        self.table = build_c8_fleets(td, groups=groups)
        self.env = {"STANDIN_ROOT": str(kit), "STANDIN_RESULTS": str(self.results), "STANDIN_CGROUP": str(self.cgroup),
                    "STANDIN_PROC": str(self.proc)}
        # The stand-in drive array: (size, free space) in bytes for every read, or a function of the read's number
        # (1 is the read before the first call).
        self.disk = (1024 * 1024 * GIB, 1024 * 1024 * GIB)
        self.disk_reads = 0
        self.limits: list[int] = []  # the time limit of each real call of the lane, in whole seconds
        self.cut_after_s: float | None = None  # a test's own short limit, in place of the run script's

    def argv(self, *more: str) -> list[str]:
        return ["--harness", "replay", "--runtime", "mock", "--pathfinder", str(self.lane), "--results-dir",
                str(self.results), "--raw-dir", str(self.raw), "--fleets-table", str(self.table), "--fleet-dir",
                str(self.td / "fleets"), "--cgroup-root", str(self.cgroup), "--proc-root", str(self.proc),
                "--drive-mount", str(self.td / "no-such-mount"), "--shm-mount", str(self.td / "shm"),
                "--memory-sample-s", "0.05", *more]

    def main(self, *more: str) -> tuple[int, str]:
        out = io.StringIO()
        real_start = oh.C8Run.start_lane

        def start_lane(run, env: dict, agents: int, limit_s: float):
            self.limits.append(round(limit_s))
            return real_start(run, env, agents, limit_s if self.cut_after_s is None else self.cut_after_s)

        def disk_space(_mount: str):
            self.disk_reads += 1
            return self.disk(self.disk_reads) if callable(self.disk) else self.disk

        with mock.patch.dict(os.environ, self.env), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), \
                mock.patch.object(oh, "disk_space", disk_space), \
                mock.patch.object(oh.C8Run, "start_lane", start_lane):
            code = oh.main(self.argv(*more))
        return code, out.getvalue()

    def scenario(self, **changes: dict) -> None:
        (self.td / "kit" / "scenario.json").write_text(json.dumps(changes), encoding="utf-8")

    def calls(self, checks: bool = False) -> list[dict]:
        path = self.td / "kit" / "calls.jsonl"
        got = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
        return [c for c in got if checks or c["env"].get("COPACK_CHECKS_ONLY") != "1"]

    def rows(self, experiment: str, kind: str) -> list[dict]:
        files = sorted((self.results / experiment).glob(f"one_host_{kind}_rows_*.csv"))
        with files[0].open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def cells(self, experiment: str) -> dict[str, dict]:
        """Every cell file under the results, by '<folder>/<name>'."""
        return {f"{p.parent.name}/{p.name}": json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((self.results / experiment).rglob("*.json")) if "cell" in p.name}


C8_RUN = ("--plan", "c8", "--seeds", "2001")
SMOKE_RUN = ("--plan", "c8-smoke")


class TestLaunch(unittest.TestCase):
    def test_a_launch_writes_one_folder_and_one_c8_cell_file_for_each_cell(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            code, text = h.main(*C8_RUN, "--corrected-order", "think_as_acting")
            self.assertEqual(code, 0, text)
            perm, order = oh.c8_square(2001)
            cells = h.cells("E64")
            self.assertEqual(len(cells), 8)
            self.assertTrue(all(name.endswith("/c8_cell.json") for name in cells))
            # E1's reader reads every cell.json and cell_void.json: C writes neither name.
            self.assertEqual(sorted(h.results.rglob("cell.json")) + sorted(h.results.rglob("cell_void.json")), [])
            table = {line.split()[9]: line.split()[10] for line in h.table.read_text().splitlines()}
            for name, meta in cells.items():
                self.assertEqual(list(meta), CELL_KEYS)
                k = meta["order"]
                self.assertEqual(meta["cell"], order[k])  # order is the place k, and order[k] is this cell
                self.assertEqual(name.split("/")[0], meta["run_tag"])
                self.assertTrue(meta["run_tag"].endswith(f"_s2001_c8_{k:02d}_n384"))
                self.assertEqual((meta["schema"], meta["plan"], meta["kind"], meta["experiment_id"], meta["seed"]),
                                 ("copack-c8-cell/1", "c8", "cell", "E64", 2001))
                self.assertEqual((meta["corrected_order"], meta["sessions"], meta["horizon_s"], meta["void"],
                                  meta["void_because"]), ("think_as_acting", 384, 1200.0, 0, ""))
                self.assertEqual((meta["fleet_file"], meta["workload_id"]), ("fleet.json", "c8-n384-s2001"))
                self.assertEqual(meta["workload_sha256"], table["c8-n384-s2001"])
                self.assertEqual([list(s) for s in meta["servers"]],
                                 [[x for x in SERVER_KEYS if x not in oh.C8_SERVER_PATH_KEYS]] * 8)
                self.assertEqual([s["condition"] for s in meta["servers"]], [perm[(g + meta["cell"]) % 8] for g in range(8)])
                self.assertEqual((meta["start_s"], meta["ready_s"], meta["stop_s"], meta["empty_s"]),
                                 (120.5, [100.0 + g for g in range(8)], 30.2, 12.0))
                self.assertEqual((meta["pswpout_delta"], meta["swap_total_mb"], meta["hold_reload_s_per_block"]),
                                 (0, 0.0, 0.0225))
                self.assertEqual((meta["group_sessions"], meta["tier2_gib"]), (48, 16))
                self.assertEqual((meta["kv_gc_asked"], meta["kv_gc_on"], meta["kv_gc_files_deleted"], meta["cut_24"]),
                                 ("off", 0, 0, None))
                self.assertEqual((meta["oom_kill_delta"], meta["smoke_calls"]), (0, None))
                self.assertEqual(meta["files"], {**{k: v for k, v in oh.C8_CELL_FILES.items()}, "probe": None})
                folder = h.results / "E64" / "cells" / meta["run_tag"]
                for got in meta["files"].values():
                    if got:
                        self.assertTrue((folder / got).is_file(), got)
                self.assertTrue((folder / "fleet.json").is_file())
                self.assertEqual(sorted(p.name for p in folder.glob("policy_stats_s*.json")),
                                 [f"policy_stats_s{g}.json" for g in range(8)])
                with (folder / "commands.csv").open(newline="") as f:
                    self.assertEqual({r["run_id"] for r in csv.DictReader(f)}, {meta["run_tag"]})
                with (folder / "calls.csv").open(newline="") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 384)
                self.assertEqual(oh.leak_problem(meta), "")
            rows = h.rows("E64", "c8")
            self.assertEqual([r["c8_order"] for r in rows], [str(k) for k in range(8)])
            self.assertEqual([r["c8_cell"] for r in rows], [str(c) for c in order])
            self.assertEqual({r["void"] for r in rows}, {"0"})

    def test_each_call_gets_the_lists_of_its_servers_file_and_the_rules_of_a_c_cell(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            code, text = h.main(*C8_RUN, "--corrected-order", "none")
            self.assertEqual(code, 0, text)
            checks = [c for c in h.calls(checks=True) if c["env"].get("COPACK_CHECKS_ONLY") == "1"]
            self.assertEqual(len(checks), 1)
            calls = h.calls()
            self.assertEqual(len(calls), 8)
            plan = oh.c8_plan(2001, "none")
            for i, (call, want) in enumerate(zip(calls, plan)):
                env = call["env"]
                self.assertEqual(call["args"], ["mock", "384", "Qwen/Qwen2.5-Coder-7B-Instruct"])
                servers = json.loads(Path(env["COPACK_C_SERVERS_FILE"]).read_text())
                self.assertEqual(servers["schema"], "copack-c8-servers/1")
                self.assertEqual({k: env[k] for k in oh.c8_lane_lists(servers["servers"])},
                                 oh.c8_lane_lists(servers["servers"]))
                self.assertEqual([s["condition"] for s in servers["servers"]], [s["condition"] for s in want["servers"]])
                self.assertEqual(sum(s["sessions"] for s in servers["servers"]), 384)
                fixed = {"COPACK_C": "1", "COPACK_E1": "1", "COPACK_HARNESS": "replay", "COPACK_SCHED": "fcfs",
                         "COPACK_MODE": "delta", "COPACK_IO_GATE": "0", "COPACK_KV_GC": "off",
                         "COPACK_EVICT": "per_server", "COPACK_KV_CACHE_MEMORY": "4305704714",
                         "COPACK_REAL_AGENTS": "384", "COPACK_VERDICT": "0", "COPACK_SB_CAP_MB": "393216",
                         "COPACK_HOLD_RELOAD_S_PER_BLOCK": "0.0225", "COPACK_C_OOM_SCORE_ADJ": "-900",
                         "COPACK_HARNESS_EXTRA": "--wake-limit-s 120 --command-limit-s 90"}
                self.assertEqual({k: env.get(k) for k in fixed}, fixed)
                self.assertTrue(env["COPACK_FC_CONFIG"].endswith("scripts/one_host/overlay_c8.json"))
                self.assertTrue(env["COPACK_FLEET_FILE"].endswith("c8-n384-s2001.json"))
                for absent in ("COPACK_ACCESS_LOG", "COPACK_C_PROBE", "COPACK_C_PROBE_ONLY"):
                    self.assertNotIn(absent, env)
                self.assertEqual(env.get("COPACK_E1_BUILD_GUEST"), "1" if i == 0 else None)
                # memory.max of `server`: max until the first call's servers gave their own memory (5,120 MiB each).
                self.assertEqual(env["COPACK_SERVER_MAX_MB"], "max" if i == 0 else
                                 str(oh.c8_server_max_mb(5120.0, servers["servers"])))

    def test_the_host_file_of_a_cell_has_the_samplers_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.main(*C8_RUN, "--corrected-order", "none")
            folder = next((h.results / "E64" / "cells").iterdir())
            with (folder / "host.csv").open(newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            self.assertEqual(reader.fieldnames, list(oh.C8_HOST_COLUMNS))
            self.assertGreaterEqual(len(rows), 2)
            last = rows[-1]
            self.assertEqual((last["schema"], last["guest_rss_max_mb"], last["guests"], last["pswpout"]),
                             ("copack-c8-host/1", "500.0", "2", "5"))
            self.assertEqual(last["mem_available_mb"], str(300.0 * 1024))
            self.assertEqual([last[f"server_mem_mb_s{i}"] for i in range(8)], [f"{8000 + i}.0" for i in range(8)])
            self.assertEqual([last[f"kv_dir_mb_s{i}"] for i in range(8)], [""] * 8)  # no /mnt/nvme here
            self.assertEqual((last["array_total_mb"], last["array_used_mb"]), ("", ""))
            self.assertNotEqual(last["shm_size_mb"], "")


class TestVoidRules(unittest.TestCase):
    def test_each_void_rule_on_the_stand_in(self) -> None:
        cases = {"_c8_00_": {"exit": 1}, "_c8_02_": {"kv_gc_on": 1}, "_c8_04_": {"kv_gc_files_deleted": 2},
                 "_c8_06_": {"end_cause": "disk_full"}, "_c8_07_": {"mode": "copack"}}
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.scenario(**cases)
            code, text = h.main(*C8_RUN, "--corrected-order", "none")
            self.assertEqual(code, 4, text)
            cells = h.cells("E64")
            void = {meta["order"]: meta["void_because"] for name, meta in cells.items()
                    if name.endswith("/c8_cell_void.json")}
            self.assertEqual(sorted(void), [0, 2, 4, 6, 7])
            self.assertIn("exit code 1", void[0])
            self.assertIn("has kv_gc_on 1: the collector ran", void[2])
            self.assertIn("has kv_gc_files_deleted 2", void[4])
            self.assertIn("end cause disk_full", void[6])
            self.assertIn("sandbox_mode is copack, the overlay's dram", void[7])
            self.assertTrue(all(meta["void"] == 1 for name, meta in cells.items() if "void" in name))
            self.assertEqual(sum(1 for n in cells if n.endswith("/c8_cell.json")), 3)
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.scenario(_c8_00_={"row": False}, _c8_02_={"sha": "0" * 16})
            code, _ = h.main(*C8_RUN, "--corrected-order", "none")
            self.assertEqual(code, 4)
            void = {m["order"]: m["void_because"] for n, m in h.cells("E64").items() if "void" in n}
            self.assertEqual(sorted(void), [0, 2])
            self.assertIn("no row of the harness; exit code 0", void[0])
            self.assertIn("workload_sha is 0000000000000000, the planned fleet file's", void[2])

    def test_swap_at_the_start_voids_and_three_void_cells_in_a_row_end_the_machine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp), swap_kb=2048)
            code, text = h.main(*C8_RUN, "--corrected-order", "none")
            self.assertEqual(code, 4, text)
            self.assertIn("3 void calls in a row", text)
            cells = h.cells("E64")
            self.assertEqual(len(cells), 3)
            for meta in cells.values():
                self.assertEqual((meta["void"], meta["swap_total_mb"]), (1, 2.0))
                self.assertIn("SwapTotal was 2 MiB at the cell's start", meta["void_because"])
            self.assertEqual(len(h.calls()), 3)
            # Each call that did not run has its row, with the reason.
            rows = h.rows("E64", "c8")
            self.assertEqual([r["c8_order"] for r in rows], [str(k) for k in range(8)])
            self.assertEqual([r["void"] for r in rows], ["1"] * 3 + [""] * 5)
            self.assertEqual([r["not_run_because"] for r in rows[:3]], [""] * 3)
            for r in rows[3:]:
                self.assertEqual(r["not_run_because"], "3 void calls in a row (00, 01, 02) end the machine")
            self.assertEqual(text.count("NOT RUN: seed 2001 C8 "), 5)

    def test_a_cell_whose_server_shows_another_rule_or_no_stats_file_is_void(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.scenario(_c8_01_={"stats_mode": {"2": "auto_belady"}}, _c8_04_={"no_stats": [5, 6]})
            code, text = h.main(*C8_RUN, "--corrected-order", "none")
            self.assertEqual(code, 4, text)
            void = {m["order"]: m for n, m in h.cells("E64").items() if n.endswith("/c8_cell_void.json")}
            self.assertEqual(sorted(void), [1, 4])
            rule = void[1]["servers"][2]["rule"]
            self.assertEqual(void[1]["void_because"], "a server's stats file does not show the rule that the cell "
                             f"names: s2 shows auto_belady and the cell names {rule}")
            self.assertEqual(void[4]["void_because"], "a server's stats file does not show the rule that the cell "
                             "names: s5 has no stats file that can be read, s6 has no stats file that can be read")
            self.assertEqual([r["void"] for r in h.rows("E64", "c8")], ["0", "1", "0", "0", "1", "0", "0", "0"])
        with tempfile.TemporaryDirectory() as tmp:  # the smoke's full cell keeps its file: its report reads each server
            h = Host(Path(tmp))
            h.scenario(c8s_full={"stats_mode": {"5": "auto_belady"}})
            code, text = h.main(*SMOKE_RUN, "--corrected-order", "none", "--smoke-calls", "full")
            self.assertEqual(code, 0, text)
            self.assertEqual([n.split("/")[1] for n in h.cells("E64s")], ["c8_cell.json"])
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            servers = [{"server": i, "rule": "ttl_hold", "stats_file": str(Path("elsewhere") / f"stats_s{i}.json")} for i in range(4)]
            (raw / "stats_s0.json").write_text(json.dumps({"mode": "ttl_hold", "hold_reload_s_per_block": 0.0225}))
            (raw / "stats_s1.json").write_text(json.dumps({"mode": "lru_logged"}))
            (raw / "stats_s2.json").write_text(json.dumps({"evictions": 0}))
            (raw / "stats_s3.json").write_text("not json")
            self.assertEqual(oh.c8_other_rules(servers, raw), [
                "s1 shows lru_logged and the cell names ttl_hold", "s2 shows no rule and the cell names ttl_hold",
                "s3 has no stats file that can be read"])

    def test_a_cell_whose_ttl_hold_server_shows_another_constant_or_none_is_void(self) -> None:
        plan = oh.c8_plan(2001, "none")
        hold = {k: [s["server"] for s in plan[k]["servers"] if s["rule"] == "ttl_hold"] for k in range(8)}
        other = {k: [s["server"] for s in plan[k]["servers"] if s["rule"] != "ttl_hold"] for k in range(8)}
        self.assertEqual({len(v) for v in hold.values()}, {2})  # conditions 4 and 5 with no corrected order
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            # Place 2: one ttl_hold server shows the plugin's own default. Place 5: one shows no constant. Place 6:
            # a server of another rule shows another constant, which no rule reads.
            h.scenario(_c8_02_={"stats_hold": {str(hold[2][0]): 1.44}}, _c8_05_={"stats_hold": {str(hold[5][1]): None}},
                       _c8_06_={"stats_hold": {str(other[6][0]): 1.44}})
            code, text = h.main(*C8_RUN, "--corrected-order", "none")
            self.assertEqual(code, 4, text)
            void = {m["order"]: m["void_because"] for n, m in h.cells("E64").items() if n.endswith("/c8_cell_void.json")}
            self.assertEqual(void, {
                2: "a server's stats file does not show the rule that the cell names: "
                   f"s{hold[2][0]} ran ttl_hold with the constant 1.44 and the lane was given 0.0225",
                5: "a server's stats file does not show the rule that the cell names: "
                   f"s{hold[5][1]} ran ttl_hold with the constant none and the lane was given 0.0225"})
            self.assertEqual([r["void"] for r in h.rows("E64", "c8")], ["0", "0", "1", "0", "0", "1", "0", "0"])
        with tempfile.TemporaryDirectory() as tmp:  # the smoke's full cell is not read for it
            h = Host(Path(tmp))
            h.scenario(c8s_full={"stats_hold": {"4": 1.44}})
            code, text = h.main(*SMOKE_RUN, "--corrected-order", "none", "--smoke-calls", "full")
            self.assertEqual(code, 0, text)
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            servers = [{"server": i, "rule": "ttl_hold" if i < 5 else "lru_logged",
                        "stats_file": str(Path("elsewhere") / f"stats_s{i}.json")} for i in range(6)]
            for i, value in enumerate((0.0225, 1.44, None, "0.0225", 0.02250001)):
                stats = {"mode": "ttl_hold"} if value is None else {"mode": "ttl_hold", "hold_reload_s_per_block": value}
                (raw / f"stats_s{i}.json").write_text(json.dumps(stats))
            (raw / "stats_s5.json").write_text(json.dumps({"mode": "lru_logged"}))  # no constant: not a ttl_hold server
            self.assertEqual(oh.c8_other_rules(servers, raw, "0.0225"), [
                "s1 ran ttl_hold with the constant 1.44 and the lane was given 0.0225",
                "s2 ran ttl_hold with the constant none and the lane was given 0.0225",
                "s3 ran ttl_hold with the constant 0.0225 and the lane was given 0.0225",  # a text is not the number
                "s4 ran ttl_hold with the constant 0.02250001 and the lane was given 0.0225"])
            self.assertEqual(oh.c8_other_rules(servers[:1], raw, "1.44"),
                             ["s0 ran ttl_hold with the constant 0.0225 and the lane was given 1.44"])

    def test_a_stats_file_that_holds_no_object_makes_the_cell_void_and_ends_no_run(self) -> None:
        # What a stats file can hold in place of the plugin's one object, as the file's text. Each shows no rule.
        contents = {"a list": '[{"mode": "lru_logged"}]', "an empty list": "[]", "a text": '"lru_logged"',
                    "a number": "7", "zero": "0", "true": "true", "false": "false", "null": "null",
                    "an empty object": "{}", "half a file": '{"mode": "lru_lo', "an empty file": "", "no JSON": "mode"}
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp)
            names = sorted(contents)
            servers = [{"server": i, "rule": "lru_logged", "stats_file": str(Path("elsewhere") / f"stats_s{i}.json")}
                       for i in range(len(names) + 2)]
            for i, name in enumerate(names):
                (raw / f"stats_s{i}.json").write_text(contents[name], encoding="utf-8")
            (raw / f"stats_s{len(names)}.json").write_text(json.dumps({"mode": "lru_logged"}))  # the plugin's object
            # The last server has no file at all.
            self.assertEqual(oh.c8_other_rules(servers, raw),
                             [f"s{i} has no stats file that can be read" for i in range(len(names))]
                             + [f"s{len(names) + 1} has no stats file that can be read"])
            # An object whose values are no text and no number: another rule or another constant, and no error.
            (raw / "stats_s0.json").write_text(json.dumps({"mode": ["lru_logged"]}))
            (raw / "stats_s1.json").write_text(json.dumps({"mode": "ttl_hold", "hold_reload_s_per_block": [0.0225]}))
            odd = [dict(servers[0]), dict(servers[1], rule="ttl_hold")]
            self.assertEqual(oh.c8_other_rules(odd, raw), [
                "s0 shows ['lru_logged'] and the cell names lru_logged",
                "s1 ran ttl_hold with the constant [0.0225] and the lane was given 0.0225"])
        # A launch on the stand-in: a server whose file holds a list, and one whose file holds a number. Each cell
        # is void with its file and its row, the launch goes on, and it ends with the exit code of a void cell.
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.scenario(_c8_01_={"stats_text": {"3": '[{"mode": "lru_logged"}]'}}, _c8_04_={"stats_text": {"0": "7"}})
            code, text = h.main(*C8_RUN, "--corrected-order", "none")
            self.assertEqual(code, 4, text)
            self.assertNotIn("Traceback", text)
            void = {m["order"]: m["void_because"] for n, m in h.cells("E64").items() if n.endswith("/c8_cell_void.json")}
            self.assertEqual(void, {
                1: "a server's stats file does not show the rule that the cell names: s3 has no stats file that can "
                   "be read",
                4: "a server's stats file does not show the rule that the cell names: s0 has no stats file that can "
                   "be read"})
            self.assertEqual(len(h.cells("E64")), 8)
            self.assertEqual([r["void"] for r in h.rows("E64", "c8")], ["0", "1", "0", "0", "1", "0", "0", "0"])

    def test_a_cut_call_is_void(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.scenario(c8s_full={"slow_s": 60})
            h.cut_after_s = 3.0
            code, text = h.main(*SMOKE_RUN, "--corrected-order", "none", "--smoke-calls", "full")
            self.assertEqual(code, 4, text)
            self.assertIn("The lane gets TERM, because it ran longer than its time limit", text)
            (name, meta), = h.cells("E64s").items()
            self.assertTrue(name.endswith("/c8_cell_void.json"))
            self.assertIn("the call of the lane was cut", meta["void_because"])
            self.assertEqual(h.limits, [2115])  # the limit that the run script asked for

    def test_a_call_that_the_disk_rule_ended_is_void(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.scenario(_c8_00_={"slow_s": 60})
            # The read before the first call finds room. Every later read finds 1% of the array free.
            h.disk = lambda read: (1024 * 1024 * GIB, 1024 * 1024 * GIB) if read == 1 else (100 * GIB, GIB)
            code, text = h.main(*C8_RUN, "--corrected-order", "none")
            self.assertEqual(code, 4, text)
            self.assertEqual(len(h.calls()), 1)
            cells = {m["order"]: m for m in h.cells("E64").values()}
            self.assertEqual({m["void"] for m in cells.values()}, {1})
            self.assertIn("the drive array had 1.00% free during the cell (1.0 GiB of 100.0 GiB), under the disk rule's "
                          "5%; the cell was ended", cells[0]["void_because"])
            self.assertEqual(cells[0]["disk_free_low_pct"], 1.0)
            for k in range(1, 8):
                self.assertIn("the cell did not start", cells[k]["void_because"])

    def test_a_cell_that_swapped_out_is_void(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.scenario(_c8_03_={"pswpout": 4})
            code, text = h.main(*C8_RUN, "--corrected-order", "none")
            self.assertEqual(code, 4, text)
            void = {m["order"]: m for n, m in h.cells("E64").items() if n.endswith("/c8_cell_void.json")}
            self.assertEqual(sorted(void), [3])
            self.assertEqual(void[3]["pswpout_delta"], 4)
            self.assertEqual(void[3]["void_because"], "pswpout grew by 4 pages during the cell: a C cell swaps nothing out")
            self.assertEqual({m["pswpout_delta"] for n, m in h.cells("E64").items() if n.endswith("/c8_cell.json")}, {0})

    def test_a_call_with_an_oom_kill_is_void_and_no_reading_is_not(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.scenario(_c8_02_={"oom_kill": 2}, _c8_05_={"no_oom_line": True})
            code, text = h.main(*C8_RUN, "--corrected-order", "none")
            self.assertEqual(code, 4, text)
            cells = {m["order"]: (n.split("/")[1], m) for n, m in h.cells("E64").items()}
            self.assertEqual([k for k, (name, _) in sorted(cells.items()) if name == "c8_cell_void.json"], [2])
            self.assertEqual(cells[2][1]["oom_kill_delta"], 2)
            self.assertEqual(cells[2][1]["void_because"],
                             "oom_kill grew by 2 during the call: the kernel's OOM killer ended a process on the host")
            # The count runs since the boot: the next call starts from 2 and is not void. A call whose count
            # cannot be read at its end (place 5) or at its start (place 6) has no value, and is not void for it.
            self.assertEqual([cells[k][1]["oom_kill_delta"] for k in range(8)], [0, 0, 2, 0, 0, None, None, 0])
            self.assertEqual((cells[5][1]["void"], cells[6][1]["void"]), (0, 0))
            rows = h.rows("E64", "c8")
            self.assertEqual([r["oom_kill_delta"] for r in rows], ["0", "0", "2", "0", "0", "", "", "0"])
            self.assertEqual({r["smoke_calls"] for r in rows}, {""})

    def test_the_disk_rule_starts_no_cell_that_does_not_fit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.disk = (100 * GIB, 50 * GIB)  # two file-tier servers add 2 x 48 x 4.54 MiB/s x 1,200 s, about 511 GiB
            code, text = h.main(*C8_RUN, "--corrected-order", "think_as_acting")
            self.assertEqual(code, 4, text)
            self.assertEqual(h.calls(), [])
            cells = h.cells("E64")
            self.assertEqual(len(cells), 8)  # not started: no count of void cells in a row
            for meta in cells.values():
                self.assertEqual(meta["void"], 1)
                self.assertIn("the cell did not start", meta["void_because"])

    def test_c8_void_names_each_rule(self) -> None:
        good = {"end_cause": "target_reached", "kv_gc_on": "0", "kv_gc_files_deleted": "0", "workload_sha": "ab",
                "sandbox_mode": "dram"}
        self.assertEqual(oh.c8_void(good, 0, False, harness=True, expect_sha="ab"), [])
        self.assertEqual(oh.c8_void(None, 0, False, harness=False, expect_sha="", probe=True), [])
        for row, code, cut, more, words in (
                (good, 0, True, {}, "the call of the lane was cut"),
                (good, 2, False, {}, "exit code 2"),
                (None, 0, False, {"probe": True}, "no row of the harness"),
                (dict(good, kv_gc_on=""), 0, False, {}, "does not say that it was off"),
                (dict(good, kv_gc_files_deleted=""), 0, False, {}, "gives no kv_gc_files_deleted"),
                (dict(good, workload_sha="cd"), 0, False, {}, "the planned fleet file's ab"),
                (good, 0, False, {"swap_total_mb": 0.5}, "SwapTotal was 0.5 MiB"),
                (good, 0, False, {"disk": "the drive array had 1% free"}, "the drive array had 1% free"),
                (good, 0, False, {"probe": True, "probe_rows": False}, "the probe wrote no rows"),
                (good, 0, False, {"pswpout_delta": 1}, "pswpout grew by 1 pages"),
                (good, 0, False, {"oom_kill_delta": 1}, "oom_kill grew by 1 during the call"),
                (good, 0, False, {"other_rule": ["s2 shows lru_logged and the cell names ttl_hold"]},
                 "a server's stats file does not show the rule that the cell names: s2 shows lru_logged"),
                (good, 0, False, {"other_rule": ["s4 ran ttl_hold with the constant 1.44 and the lane was given 0.0225"]},
                 "a server's stats file does not show the rule that the cell names: s4 ran ttl_hold with the constant "
                 "1.44 and the lane was given 0.0225")):
            got = oh.c8_void(row, code, cut, harness=True, expect_sha="ab", **more)
            self.assertEqual(len(got), 1, got)
            self.assertIn(words, got[0])
        self.assertEqual(oh.c8_void(good, 0, False, harness=True, expect_sha="ab", swap_total_mb=0.0), [])
        for delta in (0, None):  # no growth, or no reading: not void for swap-out or for an OOM kill
            self.assertEqual(oh.c8_void(good, 0, False, harness=True, expect_sha="ab", pswpout_delta=delta), [])
            self.assertEqual(oh.c8_void(good, 0, False, harness=True, expect_sha="ab", oom_kill_delta=delta), [])
        self.assertEqual(oh.c8_void(None, 1, False, harness=False, expect_sha=""), ["exit code 1"])


class TestPartOfTheSmoke(unittest.TestCase):
    def test_the_second_pass_runs_the_full_cell_and_the_busy_probe_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.scenario(c8s_probe_busy={"exit": 1})
            code, text = h.main(*SMOKE_RUN, "--corrected-order", "none", "--smoke-calls", "full,probe_busy")
            self.assertEqual(code, 4, text)
            self.assertEqual([c["args"][1] for c in h.calls()], ["384", "336"])
            self.assertEqual(len(h.calls(checks=True)), 4)  # the lane's checks of the two calls, then the calls
            cells = sorted(h.cells("E64s").items(), key=lambda item: item[1]["order"])
            self.assertEqual([(n.split("/")[1], m["kind"], m["order"]) for n, m in cells],
                             [("c8_cell.json", "smoke_full", 0), ("c8_cell_void.json", "smoke_probe_busy", 1)])
            # The file of a void call names the run's steps too.
            self.assertEqual([m["smoke_calls"] for _, m in cells], [["full", "probe_busy"]] * 2)
            self.assertEqual([m["run_tag"].split("_c8s_")[1] for _, m in cells], ["full_n384", "probe_busy_n336"])
            rows = h.rows("E64s", "c8_smoke")
            self.assertEqual([(r["c8_step"], r["c8_order"], r["smoke_calls"]) for r in rows],
                             [("full", "0", "full,probe_busy"), ("probe_busy", "1", "full,probe_busy")])
            self.assertIn("C8 ORDER seed 2000: 0:full 1:probe_busy", text)

    def test_one_more_full_cell_needs_only_its_own_fleet_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            lines = [ln for ln in h.table.read_text().splitlines() if not ln.startswith("C8-probe ")]
            h.table.write_text("\n".join(lines) + "\n")
            code, text = h.main(*SMOKE_RUN, "--corrected-order", "none", "--smoke-calls", "full")
            self.assertEqual(code, 0, text)
            cells = list(h.cells("E64s").values())
            self.assertEqual([(m["kind"], m["order"], m["smoke_calls"], m["cut_24"]) for m in cells],
                             [("smoke_full", 0, ["full"], 0)])
            self.assertEqual(h.limits, [2115])
        with tempfile.TemporaryDirectory() as tmp:  # every step needs the busy probe's file
            h = Host(Path(tmp))
            lines = [ln for ln in h.table.read_text().splitlines() if not ln.startswith("C8-probe ")]
            h.table.write_text("\n".join(lines) + "\n")
            code, text = h.main(*SMOKE_RUN, "--corrected-order", "none")
            self.assertEqual(code, 1, text)
            self.assertIn("C8-probe with 336 sessions", text)
            self.assertEqual(h.calls(checks=True), [])


class TestVoidFilesOfTheSmoke(unittest.TestCase):
    """What a reader of the smoke needs from the file of a void call: the run's steps, and which call it is."""

    KINDS = {"full": "smoke_full", "restart": "smoke_restart", "probe_alonea": "smoke_probe_alone",
             "probe_aloneb": "smoke_probe_alone", "probe_busy": "smoke_probe_busy"}

    def test_the_void_file_of_each_call_names_the_runs_steps_and_its_own_call(self) -> None:
        for step, kind in self.KINDS.items():
            with tempfile.TemporaryDirectory() as tmp:
                h = Host(Path(tmp))
                h.scenario(**{f"c8s_{step}_n": {"exit": 1}})
                code, text = h.main(*SMOKE_RUN, "--corrected-order", "none", "--smoke-calls", step)
                self.assertEqual(code, 4, text)
                (name, meta), = h.cells("E64s").items()
                self.assertTrue(name.endswith("/c8_cell_void.json"), step)
                self.assertEqual(list(meta), CELL_KEYS, step)
                self.assertEqual((meta["smoke_calls"], meta["plan"], meta["kind"], meta["seed"], meta["cell"]),
                                 ([step], "c8-smoke", kind, 2000, None), step)
                tiers = [s["tier_bytes"] for s in meta["servers"]]
                self.assertEqual(len(tiers), 1 if "alone" in step else 8, step)
                if "alone" in step:  # the two probes alone differ in their server's tier only
                    self.assertEqual(tiers, [16 * GIB if step == "probe_alonea" else 3 * GIB])

    def test_a_file_that_the_leak_rule_refused_still_names_them(self) -> None:
        for step, kind in self.KINDS.items():
            with tempfile.TemporaryDirectory() as tmp:
                h = Host(Path(tmp))
                with mock.patch.object(oh, "leak_problem", lambda obj: "a made-up finding" if "files" in obj else ""):
                    code, text = h.main(*SMOKE_RUN, "--corrected-order", "none", "--smoke-calls", step)
                self.assertEqual(code, 4, text)
                (name, meta), = h.cells("E64s").items()
                self.assertTrue(name.endswith("/c8_cell_void.json"), step)
                self.assertEqual(list(meta), ["schema", "plan", "kind", "seed", "cell", "order", "run_tag", "servers",
                                              "smoke_calls", "void", "void_because"], step)
                self.assertEqual((meta["smoke_calls"], meta["plan"], meta["kind"], meta["seed"], meta["cell"],
                                  meta["void"]), ([step], "c8-smoke", kind, 2000, None, 1), step)
                if "alone" in step:
                    self.assertEqual([s["tier_bytes"] for s in meta["servers"]],
                                     [16 * GIB if step == "probe_alonea" else 3 * GIB])


class TestTimeLimit(unittest.TestCase):
    def test_a_call_with_no_fleet_file_gets_the_room_for_a_slow_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            code, text = h.main(*SMOKE_RUN, "--corrected-order", "none")
            self.assertEqual(code, 0, text)
            # The full cell and the busy probe: 1,410 s x 1.5. The three calls with no fleet file: 390 s + 705 s.
            self.assertEqual(h.limits, [2115, 1095, 1095, 1095, 2115])
            # A call's slot: its horizon of 1,200 s, or 180 s with no fleet file, plus 210 s.
            self.assertEqual([r["slot_s"] for r in h.rows("E64s", "c8_smoke")],
                             ["1410.0", "390.0", "390.0", "390.0", "1410.0"])
        with tempfile.TemporaryDirectory() as tmp:  # a factor that gives more than the room keeps its value
            h = Host(Path(tmp))
            code, _ = h.main(*SMOKE_RUN, "--corrected-order", "none", "--slot-limit-factor", "3")
            self.assertEqual(h.limits, [4230, 1170, 1170, 1170, 4230])
        with tempfile.TemporaryDirectory() as tmp:  # a cell of a launch has a fleet file
            h = Host(Path(tmp))
            h.main(*C8_RUN, "--corrected-order", "none")
            self.assertEqual(h.limits, [2115] * 8)
            self.assertEqual({r["slot_s"] for r in h.rows("E64", "c8")}, {"1410.0"})

    def test_the_limit_never_passes_the_hard_end_and_e1s_limit_is_not_touched(self) -> None:
        self.assertEqual((oh.C8_NO_FLEET_EXTRA_S, oh.C8_STEP_S + oh.E1_CELL_OVERHEAD_S), (705.0, 390.0))
        self.assertIs(oh.E1Run.limit, oh.Run.limit)
        self.assertIsNot(oh.C8Run.limit, oh.Run.limit)
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            end = (oh.dt.datetime.now(oh.dt.timezone.utc) + oh.dt.timedelta(seconds=600)).isoformat()
            run = oh.C8Run(oh.parse_args(h.argv(*SMOKE_RUN, "--corrected-order", "none", "--end-by", end)), [2000])
            calls = run.plan_of(2000)
            self.assertEqual([run.call_floor_s(c) for c in calls], [0.0, 1095.0, 1095.0, 1095.0, 0.0])
            run.limit_floor_s = run.call_floor_s(calls[1])
            self.assertTrue(590 < run.limit(run.call_slot(calls[1])) <= 600)
            run.args.end_by = None
            self.assertEqual(run.limit(run.call_slot(calls[1])), 1095.0)
            run.limit_floor_s = 0.0
            self.assertEqual(run.limit(run.call_slot(calls[1])), 585.0)


class TestSmoke(unittest.TestCase):
    def test_the_smoke_writes_its_five_calls_with_the_probe_files_and_the_cut(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            code, text = h.main(*SMOKE_RUN, "--corrected-order", "think_as_acting")
            self.assertEqual(code, 0, text)
            self.assertEqual({tuple(m["smoke_calls"]) for m in h.cells("E64s").values()}, {oh.C8_SMOKE_STEPS})
            self.assertEqual({m["oom_kill_delta"] for m in h.cells("E64s").values()}, {0})
            calls = h.calls()
            self.assertEqual([c["args"][1] for c in calls], ["384", "8", "1", "1", "336"])
            self.assertEqual([c["env"].get("COPACK_C_PROBE_ONLY") for c in calls], [None, "1", "1", "1", "0"])
            self.assertNotIn("COPACK_FLEET_FILE", calls[1]["env"])
            self.assertTrue(calls[4]["env"]["COPACK_FLEET_FILE"].endswith("c8-probe-n336-s2000.json"))
            busy = json.loads(Path(calls[4]["env"]["COPACK_C_SERVERS_FILE"]).read_text())["servers"]
            self.assertEqual([s["sessions"] for s in busy], [0] + [48] * 7)
            self.assertEqual([s["condition"] for s in busy], [None] * 8)
            prompts = json.loads(Path(calls[2]["env"]["COPACK_C_PROBE"]).read_text())
            self.assertEqual(list(prompts), ["schema", "start_after_s", "steps"])
            self.assertEqual(prompts["schema"], "copack-c8-probe/1")
            self.assertEqual(calls[3]["env"]["COPACK_C_TIER_BYTES"], str(3 * GIB))
            cells = sorted(h.cells("E64s").values(), key=lambda m: m["order"])
            self.assertEqual([(m["kind"], m["order"], m["cell"], m["sessions"]) for m in cells], [
                ("smoke_full", 0, None, 384), ("smoke_restart", 1, None, 0), ("smoke_probe_alone", 2, None, 0),
                ("smoke_probe_alone", 3, None, 0), ("smoke_probe_busy", 4, None, 336)])
            self.assertEqual([m["cut_24"] for m in cells], [0, None, None, None, None])
            self.assertEqual([m["files"]["probe"] for m in cells], [None] + ["probe.csv"] * 4)
            self.assertEqual([m["files"]["row"] for m in cells],
                             ["messy_real_world_stress.csv", None, None, None, "messy_real_world_stress.csv"])
            self.assertEqual([m["fleet_file"] for m in cells], ["fleet.json", None, None, None, "fleet.json"])
            self.assertEqual([m["run_tag"].split("_c8s_")[1] for m in cells],
                             ["full_n384", "restart_n8", "probe_alonea_n1", "probe_aloneb_n1", "probe_busy_n336"])
            self.assertEqual({m["void"] for m in cells}, {0})
            self.assertEqual(len(h.rows("E64s", "c8_smoke")), 5)

    def test_a_smoke_cut_to_24_sessions_with_an_8_gib_second_tier(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp), groups=(24,))
            code, text = h.main(*SMOKE_RUN, "--corrected-order", "none", "--group-sessions", "24", "--tier2-gib", "8")
            self.assertEqual(code, 0, text)
            calls = h.calls()
            self.assertEqual([c["args"][1] for c in calls], ["192", "8", "1", "1", "168"])
            self.assertEqual(calls[0]["env"]["COPACK_C_TIER_BYTES"].split(","),
                             [str(3 * GIB)] * 2 + [str(8 * GIB)] * 6)
            self.assertEqual(calls[2]["env"]["COPACK_C_TIER_BYTES"], str(16 * GIB))
            cells = sorted(h.cells("E64s").values(), key=lambda m: m["order"])
            self.assertEqual({(m["group_sessions"], m["tier2_gib"]) for m in cells}, {(24, 8)})
            self.assertEqual([m["sessions"] for m in cells], [192, 0, 0, 0, 168])
            self.assertEqual([s["sessions"] for s in cells[4]["servers"]], [0] + [24] * 7)
            self.assertEqual(cells[0]["cut_24"], 0)
            self.assertEqual([m["run_tag"].split("_c8s_")[1] for m in cells],
                             ["full_n192", "restart_n8", "probe_alonea_n1", "probe_aloneb_n1", "probe_busy_n168"])

    def test_the_cut_to_24_reads_the_full_cell_and_a_probe_without_rows_is_void(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp))
            h.scenario(c8s_full={"late_s_by_server": {"3": 1.5}}, c8s_probe_alonea={"no_probe_rows": True})
            code, text = h.main(*SMOKE_RUN, "--corrected-order", "none")
            self.assertEqual(code, 4, text)
            by_kind = {m["run_tag"].split("_c8s_")[1]: (n, m) for n, m in h.cells("E64s").items()}
            self.assertEqual(by_kind["full_n384"][1]["cut_24"], 1)
            name, meta = by_kind["probe_alonea_n1"]
            self.assertTrue(name.endswith("/c8_cell_void.json"))
            self.assertIn("the probe wrote no rows", meta["void_because"])
            self.assertNotIn("server 3", text)


class TestHostSampler(unittest.TestCase):
    def test_one_sample_reads_each_source_into_its_column(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            proc = td / "proc"
            (proc / "7").mkdir(parents=True)
            (proc / "meminfo").write_text("MemTotal: 1000 kB\nMemAvailable: 20480 kB\nSwapTotal: 0 kB\n")
            (proc / "vmstat").write_text("pswpout 42\n")
            (proc / "7" / "comm").write_text("firecracker\n")
            (proc / "7" / "status").write_text("VmRSS:\t 2048 kB\n")
            group = td / "cg" / "s1"
            group.mkdir(parents=True)
            (group / "memory.current").write_text(str(3 * MIB))
            kv = td / "kv1"
            kv.mkdir()
            (kv / "chunk").write_bytes(os.urandom(2 * MIB))
            row = oh.c8_host_sample(proc, td, td, {1: group, 2: td / "none"}, {1: kv, 2: td / "none"})
            self.assertEqual(list(row), list(oh.C8_HOST_COLUMNS))
            self.assertEqual((row["mem_available_mb"], row["guest_rss_max_mb"], row["guests"], row["pswpout"]),
                             (20.0, 2.0, 1, 42))
            self.assertEqual((row["server_mem_mb_s1"], row["server_mem_mb_s2"], row["server_mem_mb_s0"]), (3.0, "", ""))
            self.assertEqual((row["kv_dir_mb_s1"], row["kv_dir_mb_s2"], row["kv_dir_mb_s0"]), (2.0, "", ""))
            self.assertNotEqual(row["shm_size_mb"], "")
            self.assertNotEqual(row["array_total_mb"], "")
            self.assertEqual(round(row["sample_mono_ms"], 6), row["sample_mono_ms"])

    def test_the_sampler_writes_one_row_each_period_from_start_to_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            start, stop, out_file = td / "a.start", td / "a.stop", td / "host.csv"
            seen = iter(range(5, 1000))

            def sample() -> dict:
                return dict.fromkeys(oh.C8_HOST_COLUMNS, "") | {"schema": oh.C8_HOST_SCHEMA, "pswpout": next(seen),
                                                                 "mem_available_mb": 100.0, "guest_rss_max_mb": 3.0}

            done, out = threading.Event(), {}
            t = threading.Thread(target=oh.watch_host, args=(start, stop, done, out_file, out, sample, 0.02))
            t.start()
            start.touch()
            time.sleep(0.2)
            stop.touch()
            t.join(5)
            with out_file.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertGreaterEqual(len(rows), 3)
            self.assertEqual(out["host_samples"], len(rows))
            self.assertEqual(out["pswpout_delta"], int(rows[-1]["pswpout"]) - 5)
            self.assertEqual((out["mem_available_low_mb"], out["guest_rss_max_mb"], out["shm_used_peak_mb"]),
                             (100.0, 3.0, ""))
            self.assertEqual(out["host_file"], "host.csv")


if __name__ == "__main__":
    unittest.main()
