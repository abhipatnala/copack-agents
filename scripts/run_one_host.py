#!/usr/bin/env python3
"""The one-host run on one lane: the ladder, then the cells of E-COLO-1 seed by seed.

Usage, from the repository root on the GPU host:

    python3 scripts/run_one_host.py --harness real --instance-type g7.metal            # the real run
    python3 scripts/run_one_host.py --harness real --dry-run --made-up-rows ROWS.csv   # prints, starts nothing

One lane is one GPU, one server, one drive and one cell at a time. Every cell
is one call of scripts/run_fc_colo_pathfinder.sh with one fleet size, and this
script sets that script's switches. It imports the standard library only.

Order of a real run:
  1. Every check, and nothing else. The script's own checks, then part 1 of
     the pathfinder (COPACK_CHECKS_ONLY=1) for every kind of cell of the plan.
     A leftover of another run stops the script here. Until every check has
     passed, this script makes, starts, stops and removes nothing.
  2. The ladder: 2 agents, 8, then 8 and 32 with the admission reserve on and
     off. It is a ramp by the density rule: it stops at the first step that
     did not hold its fleet, and then no measured cell runs (exit code 3).
  3. Seed by seed, cell J first. From J's row and J's access log the script
     computes the sandbox budgets and the CPU tier of the seed's other cells.
     A cell that did not hold its fleet runs once more with the same seed.
  4. After cell D of seeds 42 to 46: the trigger of E-COLO-2, as a file.

What the script computes on the host:
  - sandbox budget: 3 GiB, or half of J's peak when that peak is below 6 GiB;
    the tight budget is 20% of J's peak;
  - CPU tier: half of J's reuse working set that the GPU does not hold,
    between 1.5 and 12 GiB (analysis/kv_working_set.py gives the working set);
  - GPU KV memory: the server's flag --kv-cache-memory, checked by the
    pathfinder against the server's log line within 1%;
  - whether a step or a cell held its fleet: end_cause target_reached, every
    turn answered, every agent verified, 0 OOM kills, 0 rollbacks;
  - the trigger of E-COLO-2: a mean drive utilisation above 50% in cell D of
    any seed, or a p95 time to first token in D above C's in 4 of the 5 seeds.

Rows: results/runs/<id>/one_host_rows_<stamp>.csv, one row for each run of a
cell, with the gate's numbers, the drive's numbers of the fleet's window, and
the peak of what the KV folder and the sandboxes' folder each hold on the drive.
gate_closed_share_pct is the share of time in which at least one LLM request
waited for its first token. A cell that does not run has a row with the reason.

Exit codes: 0 done; 1 a check failed; 2 a wrong argument; 3 the ladder
stopped; 4 a seed gave no budgets, no cell held its fleet, or a fault that
would repeat stopped the run; 5 the hard end time; 6 the lane did not end
after TERM; 7 the command of --after-cell-cmd failed for a rows file at the
end; 128 + n after signal n.
The harness's own row stays in the pathfinder's file, and this row names it.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2

# The GPU KV memory of the L4 for each model, in bytes, and what the model needs beside it
# (measured once on an L4, from the server's log: 14.46 GiB of weights and other memory,
# 0.53 GiB at the activation peak).
MODELS = {
    "Qwen/Qwen2.5-Coder-7B-Instruct": {"kv_cache_memory": 4305704714, "other_gib": 14.46 + 0.53},
}
# Bare-metal GPU host types: the memory of one GPU in GiB. The firecracker runtime needs one of them.
KVM_GPU_HOSTS = {"g7.metal": 32.0, "g4dn.metal": 16.0}

MAIN_BUDGET_MB = 3072
MIN_BUDGET_MB = 256  # copack_agents/config.py refuses a smaller memory_max_mb
J_CAP_MB = 131072  # "no sandbox cap": a cap that 48 agents cannot reach
J_TIER_BYTES = 24 * GIB
LADDER_TIER_BYTES = 3 * GIB
TIER_MIN_BYTES = 3 * GIB // 2
TIER_MAX_BYTES = 12 * GIB
SLOT_S = 642.0
FULL_SEEDS = (42, 43, 44, 45, 46)
TAIL_SEEDS = (47, 48, 49, 50, 51)
PROBE_LINE = "process_vm_readv_reads_back_private_file=yes"
OVERLAY_DIR = Path(__file__).resolve().parent / "one_host"

# One step of the ladder: name, agents, admission reserve.
LADDER = (("L1", 2, 1), ("L2", 8, 1), ("L3", 8, 1), ("L4", 8, 0), ("L5", 32, 1), ("L6", 32, 0))

# The cells. "phase" is the policy level of --phase-level. `needs` names what the real-agent
# harness cannot do: such a cell runs only with --cell-args CELL="<harness options>".
_COPACK = {"mode": "coloc_v24", "evict": "phase", "sched": "priority", "budget": "main", "overlay": "",
           "reserve": 1, "gate": 1, "slot": 1.17, "needs": ""}
CELLS = {
    "J": dict(_COPACK, budget="none", overlay="all_in_dram", slot=1.0),
    "A": dict(_COPACK, mode="unscheduled", evict="lru", sched="fcfs", overlay="live_swap", gate=0, slot=1.0),
    "C": dict(_COPACK),
    "D": dict(_COPACK, gate=0, needs="a harness option that turns the gate off"),
    "I": dict(_COPACK, evict="lru"),
    "K2": dict(_COPACK, slot=1.0, needs="the harness options of agent-aware swap"),
    "C_tight": dict(_COPACK, budget="tight", slot=1.7),
    "K2_tight": dict(_COPACK, budget="tight", slot=1.0, needs="the harness options of agent-aware swap"),
    "C_tight_reserve_off": dict(_COPACK, budget="tight", overlay="reserve_off", reserve=0, slot=1.7),
}
FULL_CELLS = ("J", "A", "C", "D", "I", "K2", "C_tight", "K2_tight", "C_tight_reserve_off")
TAIL_CELLS = ("J", "C", "K2", "I")

# --harness replay: the lane starts the fleet harness on the seed's fleet file. Every cell is
# mode delta, and the overlay names the sandbox mode of the fleet runtime.
REPLAY_OVERLAYS = {
    "J": "fleet_dram", "A": "fleet_swap_plain", "C": "fleet_copack", "D": "fleet_copack", "I": "fleet_copack",
    "K2": "fleet_swap_agent", "C_tight": "fleet_copack", "K2_tight": "fleet_swap_agent",
    "C_tight_reserve_off": "fleet_reserve_off",
}
# Cells that the replay leaves out by default, with the reason that the rows file gets.
# --replay-ready CELL takes a cell off this list.
REPLAY_LEFT_OUT = {
    "K2": "the replay leaves agent-aware swap in the fleet runtime out by default (--replay-ready runs it)",
    "K2_tight": "the replay leaves agent-aware swap in the fleet runtime out by default (--replay-ready runs it)",
    "C_tight_reserve_off": "the replay leaves the cell with the admission reserve off out by default "
                           "(--replay-ready runs it)",
}
# What one call of the lane takes beside the fleet: 81 s from the server's start to its last
# start line (measured once on one RTX PRO 4500), and the clean-up.
LANE_OVERHEAD_S = 90.0
# How long this script waits for the lane's clean-up after it sent TERM.
LANE_CLEANUP_S = 180.0


def cell_of(name: str, harness: str) -> dict:
    """The switches of a cell for the harness of the run."""
    cell = dict(CELLS[name])
    if harness == "replay":
        cell["mode"] = "delta"
        cell["overlay"] = REPLAY_OVERLAYS[name]
        cell["needs"] = ""  # the fleet harness has the gate switch and the fleet file
    return cell


def slot_seconds(cell: dict, harness: str, horizon_s: float | None) -> float:
    """The time of one slot. On the replay it rests on the fleet file's horizon."""
    if harness == "replay" and horizon_s:
        return horizon_s * cell["slot"] + LANE_OVERHEAD_S
    return SLOT_S * cell["slot"]


def cells_that_fit(seconds: float, slots: list[float]) -> int:
    """How many of the slots, in their order, end inside `seconds`."""
    used, count = 0.0, 0
    for slot in slots:
        if used + slot > seconds:
            break
        used += slot
        count += 1
    return count


def read_fleets_table(path: Path) -> list[dict]:
    """The lines of benchmarks/trace_replay/fleets.built: one built fleet file each."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p or p[0].startswith("#") or len(p) < 11:
            continue
        out.append({"experiments": p[0].split(","), "n": int(p[1]), "horizon_s": float(p[5]), "seed": int(p[8]),
                    "workload_id": p[9], "sha256": p[10]})
    return out


def fleet_of_seed(table: list[dict], seed: int, agents: int, experiment: str = "E-COLO-1",
                  horizon_s: float | None = None) -> dict:
    """The one line of the table for this experiment, fleet size, seed and horizon. Raises ValueError.

    The horizon is a part of the workload id (`h600`). A short twin of a file
    has the same experiment, size and seed, and another horizon.
    """
    got = [t for t in table if experiment in t["experiments"] and t["n"] == agents and t["seed"] == seed
           and (horizon_s is None or t["horizon_s"] == horizon_s)]
    if len(got) != 1:
        with_h = "" if horizon_s is None else f", a horizon of {horizon_s:g} s"
        raise ValueError(f"the fleets table has {len(got)} lines for {experiment} with {agents} agents{with_h} and "
                         f"seed {seed}, and the run needs one. --workload-id names one file by its full id")
    return got[0]


def fleet_by_id(table: list[dict], workload_ids: list[str], seed: int, agents: int) -> dict:
    """The table's line of the one named workload id that has this seed. Raises ValueError.

    A twin that keeps the first calls of each agent (`m9`) has the horizon of
    its long file, so the horizon does not tell the two apart: the id does.
    Each named id must be in the table exactly once, with the run's fleet size.
    """
    lines = []
    for wid in workload_ids:
        got = [t for t in table if t["workload_id"] == wid]
        if len(got) != 1:
            raise ValueError(f"the fleets table has {len(got)} lines with the workload id {wid}, and the run needs one")
        if got[0]["n"] != agents:
            raise ValueError(f"the workload id {wid} is a fleet of {got[0]['n']} agents, and the run has {agents}")
        lines.append(got[0])
    of_seed = [t for t in lines if t["seed"] == seed]
    if len(of_seed) != 1:
        raise ValueError(f"--workload-id names {len(of_seed)} fleet files of seed {seed}, and the run needs one")
    return of_seed[0]


def fleet_line(args, seed: int) -> dict:
    """The table's line of the fleet file of a seed: by the named workload id, or else by the horizon."""
    table = read_fleets_table(args.fleets_table)
    if args.workload_id:
        return fleet_by_id(table, args.workload_id.split(","), seed, args.agents)
    return fleet_of_seed(table, seed, args.agents, horizon_s=args.fleet_horizon_s)


def fleet_plan(fleet_file: Path) -> tuple[int, int]:
    """What a fleet file plans: (its LLM calls, its agents that have a tool).

    Every call must get its answer. An agent with no tool starts no sandbox,
    so the fleet harness verifies only the agents that have one.
    """
    fleet = json.loads(fleet_file.read_text(encoding="utf-8"))
    agents = fleet["agents"]
    with_tool = sum(1 for a in agents if any(c.get("tool") for c in a["calls"]) or (a.get("end") or {}).get("tool"))
    return sum(len(a["calls"]) for a in agents), with_tool

# Columns that a row copies from the harness's row when the harness has them.
COPIED = (
    "end_cause", "n_agents", "turns_per_agent", "completed_turns", "verified_agents", "errors", "oom_kills",
    "freeze_rollbacks", "makespan_s", "ttft_p50_ms", "ttft_p95_ms", "wake_p95_ms", "sb_ram_peak_mb",
    "sb_kernel_peak_mb", "parent_cg_ram_peak_mb", "peak_live_sandboxes", "io_gate_yields", "nvme_read_gb",
    "admission_reserve", "admission_burst_mb", "fresh_vm_mb", "admission_escapes", "margin_overruns",
    "reserve_waits", "peak_reserved_mb", "workload_sha",
    # The fleet harness and its runtime have these.
    "workload_id", "sandbox_mode", "admission_gated", "admit_waits", "freezes", "restores", "horizon_ms",
    "open_turns", "unstarted_turns", "send_late_p99_ms",
    # The failure counts that the verdict reads, beside errors and oom_kills.
    "parent_cg_oom_kills", "freeze_failures",
)
GATE_COLUMNS = ("gate_closed_share_pct", "gate_samples", "gate_observed_s", "gate_longest_closed_ms",
                "gate_kv_reads", "gate_yields")
DRIVE_COLUMNS = ("drive_util_mean_pct", "drive_util_max_pct", "drive_queue_mean", "drive_samples")
# The peak of what each folder of the lane holds on the drive, in MiB: the KV files and the sandboxes' files.
FOLDER_COLUMNS = ("kv_dir_peak_mb", "work_dir_peak_mb")
ROW_COLUMNS = (
    "experiment_id", "seed", "cell", "attempt", "asked_agents", "held_fleet", "not_held_because", "not_run_because",
    "exit_code", "harness", "fleet_file", "planned_turns", "planned_tool_agents", "slot_s", "c_before_a",
    "cell_order", "mode", "evict", "sched", "gate_asked", "reserve_asked", "sandbox_budget_mb", "budget_rule", "j_peak_mb",
    "kv_working_set_bytes", "gpu_kv_bytes", "cpu_tier_bytes", "cpu_tier_binds", "kv_working_set_over_tier",
    "kv_cache_memory_flag", "kv_memory_log_gib", *GATE_COLUMNS, *DRIVE_COLUMNS, *FOLDER_COLUMNS, *COPIED, "run_tag",
    "harness_rows",
)


# --- The values that the script computes. Each is a plain function of numbers. ---


def budgets(j_peak_mb: float) -> dict:
    """The sandbox budgets of a seed from the peak of its cell J, in whole MiB."""
    if j_peak_mb <= 0:
        raise ValueError("the peak of cell J must be above 0")
    if j_peak_mb < 2 * MAIN_BUDGET_MB:
        main, rule = int(j_peak_mb // 2), "half of J's peak (the peak is below 6 GiB)"
    else:
        main, rule = MAIN_BUDGET_MB, "3 GiB (J's peak is 6 GiB or more)"
    return {"main": main, "tight": int(j_peak_mb * 0.2), "rule": rule}


def cpu_tier(working_set: int, gpu_bytes: int) -> tuple[int, bool]:
    """The CPU tier of the cells after J: (bytes, whether it binds).

    The same rule as `cpu_tier_bytes` of analysis/kv_working_set.py: half of
    the working set that the GPU does not hold, between 1.5 and 12 GiB. It
    binds when it is smaller than what the GPU does not hold.
    """
    if working_set < 0 or gpu_bytes < 0:
        raise ValueError("sizes are 0 or more")
    rest = max(0, working_set - gpu_bytes)
    tier = min(TIER_MAX_BYTES, max(TIER_MIN_BYTES, rest // 2))
    return tier, tier < rest


def _int(row: dict, key: str) -> int | None:
    try:
        return int(float(row.get(key, "")))
    except (TypeError, ValueError):
        return None


def held_fleet(row: dict | None, asked_agents: int, exit_code: int = 0) -> tuple[bool, str]:
    """The density rule for one fleet: (held, the reasons when it did not hold)."""
    if row is None:
        return False, f"no row; exit code {exit_code}"
    why = []
    if exit_code != 0:
        why.append(f"exit code {exit_code}")
    if row.get("end_cause") != "target_reached":
        why.append(f"end_cause {row.get('end_cause') or 'empty'}")
    n, turns = _int(row, "n_agents"), _int(row, "turns_per_agent")
    if n != asked_agents:
        why.append(f"the row has {n} agents, asked {asked_agents}")
    if n is None or turns is None or _int(row, "completed_turns") != n * turns:
        why.append(f"{row.get('completed_turns')} turns answered of {n} x {turns}")
    if _int(row, "verified_agents") != n:
        why.append(f"{row.get('verified_agents')} agents verified of {n}")
    if _int(row, "oom_kills") != 0:
        why.append(f"{row.get('oom_kills')} OOM kills")
    if (_int(row, "freeze_rollbacks") or 0) != 0:
        why.append(f"{row.get('freeze_rollbacks')} rollbacks")
    why += failures(row)
    return not why, "; ".join(why)


# Columns that count failures. A fleet with one of them above 0 did not hold, whatever its end cause says.
# No harness has a column wake_failures: a wake that fails raises, and so it is in errors.
FAILURE_COLUMNS = ("errors", "parent_cg_oom_kills", "freeze_failures")


def failures(row: dict, columns: tuple[str, ...] = FAILURE_COLUMNS) -> list[str]:
    return [f"{c} is {row.get(c)}" for c in columns if (_int(row, c) or 0) > 0]


def held_fleet_replay(row: dict | None, asked_agents: int, exit_code: int = 0, planned: int | None = None,
                      reference: bool = False, tool_agents: int | None = None, expect_sha: str = "",
                      expect_mode: str = "") -> tuple[bool, str]:
    """The density rule for one fleet of the fleet harness: (held, the reasons when it did not hold).

    A fleet holds only when no agent failed, every planned turn has its answer
    (or was cut at the file's horizon, which the row counts apart), every agent
    was verified, and no VM was killed for memory. `planned` is the number of
    LLM calls of the fleet file. A fleet that the harness made itself has no
    such number in its row, and then the count of errors stands for it. In the
    all-in-DRAM reference the cap must hold no wake.
    """
    if row is None:
        return False, f"no row; exit code {exit_code}"
    why = []
    if exit_code != 0:
        why.append(f"exit code {exit_code}")
    if row.get("end_cause") != "target_reached":
        why.append(f"end_cause {row.get('end_cause') or 'empty'}")
    n = _int(row, "n_agents")
    if n != asked_agents:
        why.append(f"the row has {n} agents, asked {asked_agents}")
    if _int(row, "errors") != 0:
        why.append(f"{row.get('errors')} failed agents or turns" if "errors" in row
                   else "the row has no column errors, so its failed agents or turns are not known")
    # The row against the plan: the fleet file of the table, and the sandbox mode of the cell's overlay.
    if expect_sha and row.get("workload_sha") != expect_sha:
        why.append(f"the row's workload_sha is {row.get('workload_sha') or 'empty'}, and the fleet file of the "
                   f"table has {expect_sha}")
    if expect_mode and row.get("sandbox_mode") != expect_mode:
        why.append(f"the row's sandbox_mode is {row.get('sandbox_mode') or 'empty'}, and the cell's overlay names "
                   f"{expect_mode}")
    cut = (_int(row, "open_turns") or 0) + (_int(row, "unstarted_turns") or 0)
    # The harness cuts a call only at the horizon of a file that has one, and then the row names that horizon.
    if cut and not str(row.get("horizon_ms") or "").strip():
        why.append(f"{cut} turns are counted as cut, and the row names no horizon")
    if planned is not None:
        done = _int(row, "completed_turns")
        if done is None or done + cut != planned:
            why.append(f"{row.get('completed_turns')} turns answered and {cut} cut at the horizon, of {planned} planned")
    # The fleet harness verifies an agent's sandbox. An agent of a fleet file that has no tool has none.
    if tool_agents is not None and _int(row, "verified_agents") != tool_agents:
        why.append(f"{row.get('verified_agents')} agents verified of the {tool_agents} that have a tool")
    if tool_agents is None and _int(row, "verified_agents") != n:
        why.append(f"{row.get('verified_agents')} agents verified of {n}")
    if _int(row, "oom_kills") != 0:
        why.append(f"{row.get('oom_kills')} OOM kills")
    if (_int(row, "freeze_rollbacks") or 0) != 0:
        why.append(f"{row.get('freeze_rollbacks')} rollbacks")
    if reference and _int(row, "admit_waits") != 0:  # an empty cell is no proof that no wake waited
        why.append(f"{row.get('admit_waits') or 'an empty count of'} wakes waited in the reference, whose cap "
                   "must hold none")
    why += failures(row, FAILURE_COLUMNS[1:])  # errors is read above, and there an empty cell fails too
    return not why, "; ".join(why)


def ramp(steps, run_step):
    """Run the steps in order and stop at the first that did not hold its fleet.

    `run_step(step)` returns (held, why). Returns (results, the step that
    stopped the ramp or None). No step after the stop is run.
    """
    results = []
    for step in steps:
        held, why = run_step(step)
        results.append((step, held, why))
        if not held:
            return results, step
    return results, None


def e_colo_2_trigger(rows: list[dict], seeds=FULL_SEEDS) -> dict:
    """The trigger of E-COLO-2 from the rows of cells C and D of seeds 42 to 46.

    It fires when the mean drive utilisation of cell D is above 50% in any
    seed, or the p95 time to first token of D is above C's in at least four
    seeds. A seed counts with its last run that held its fleet. With fewer
    than five seeds the answer is still given, and `seeds_with_both` says how
    many it rests on.
    """
    def last(seed: int, cell: str) -> dict | None:
        got = [r for r in rows if str(r.get("seed")) == str(seed) and r.get("cell") == cell
               and str(r.get("held_fleet", "1")) == "1"]
        return got[-1] if got else None

    def num(row: dict | None, key: str) -> float | None:
        try:
            return float(row[key]) if row is not None else None
        except (KeyError, TypeError, ValueError):
            return None

    util = {s: num(last(s, "D"), "drive_util_mean_pct") for s in seeds}
    pairs = {s: (num(last(s, "D"), "ttft_p95_ms"), num(last(s, "C"), "ttft_p95_ms")) for s in seeds}
    both = [s for s, (d, c) in pairs.items() if d is not None and c is not None]
    slower = [s for s in both if pairs[s][0] > pairs[s][1]]
    busy = [s for s, u in util.items() if u is not None and u > 50.0]
    by_ttft = len(slower) >= 4
    return {
        "fires": bool(busy) or by_ttft,
        "by_drive": bool(busy), "seeds_drive_above_50": busy,
        "by_ttft": by_ttft, "seeds_d_slower_than_c": slower,
        "seeds_with_both": len(both), "seeds": list(seeds),
        "drive_util_mean_pct_of_d": util,
        "ttft_p95_ms_d_and_c": {s: list(p) for s, p in pairs.items()},
    }


def drive_numbers(samples: list[tuple[float, float, float]]) -> dict:
    """Utilisation and queue depth from samples of (ms on the clock, ms busy, weighted ms in queue)."""
    utils, queues = [], []
    for (t0, b0, q0), (t1, b1, q1) in zip(samples, samples[1:]):
        if t1 > t0:
            utils.append(100.0 * (b1 - b0) / (t1 - t0))
            queues.append((q1 - q0) / (t1 - t0))
    if not utils:
        return dict.fromkeys(DRIVE_COLUMNS, "") | {"drive_samples": 0}
    return {"drive_util_mean_pct": round(sum(utils) / len(utils), 2), "drive_util_max_pct": round(max(utils), 2),
            "drive_queue_mean": round(sum(queues) / len(queues), 3), "drive_samples": len(utils)}


def diskstats_reader(mount: str, diskstats: str = "/proc/diskstats"):
    """A function that reads (ms busy, weighted ms in queue) of the device under `mount`, or None."""
    try:
        dev = os.stat(mount).st_dev
    except OSError:
        return None
    want = (str(os.major(dev)), str(os.minor(dev)))

    def read() -> tuple[float, float] | None:
        try:
            with open(diskstats, encoding="utf-8") as f:
                for line in f:
                    p = line.split()
                    if len(p) >= 14 and (p[0], p[1]) == want:
                        return float(p[12]), float(p[13])
        except OSError:
            pass
        return None

    return read if read() is not None else None


def folder_bytes(path: Path) -> int | None:
    """The bytes that the files below a folder hold on the drive. None when the folder is not there.

    This is the measure for each folder: `df` gives one number for the whole
    drive, and that number counts the KV files with the sandboxes' files.
    """
    if not path.is_dir():
        return None
    total = 0
    for root, _, files in os.walk(path, onerror=lambda _exc: None):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_blocks * 512
            except OSError:
                pass  # a file that went away between the list and the read
    return total


def fleet_output_tokens(fleet_file: Path) -> int | None:
    """The output tokens that a fleet file asks the server for, over all its calls. None if it cannot be read."""
    try:
        fleet = json.loads(fleet_file.read_text(encoding="utf-8"))
        return sum(int(c.get("output_tokens") or 0) for a in fleet["agents"] for c in a["calls"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def generation_rates(server_log: Path) -> list[float]:
    """The server's own rate lines, one for each 10 s: `Avg generation throughput: 108.4 tokens/s`."""
    try:
        text = server_log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    rates = []
    for part in text.split("Avg generation throughput: ")[1:]:
        try:
            rates.append(float(part.split(" tokens/s", 1)[0]))
        except ValueError:
            pass
    return rates


def rate_line(label: str, after_s: float, rates: list[float], tokens: int | None, limit_s: float) -> str:
    """What the run prints a few minutes into a fleet: the server's rate, and the time of the cell at that rate."""
    if not rates:
        return f"RATE {label}, {after_s:g} s into the fleet: the server's log has no rate line yet."
    rate = sum(rates) / len(rates)
    line = (f"RATE {label}, {after_s:g} s into the fleet: {rate:.1f} output tokens a second, the mean of "
            f"{len(rates)} lines of the server's log.")
    if tokens and rate > 0:
        need = tokens / rate
        line += (f" The fleet file asks for {tokens} output tokens: {need:.0f} s at this rate. The time limit of "
                 f"this call is {limit_s:.0f} s.")
        if need > limit_s:
            line += " AT THIS RATE THE CALL IS CUT BEFORE ITS FLEET ENDS."
    return line


def watch_rate(start_file: Path, stop_file: Path, server_log: Path, done: threading.Event, after_s: float,
               label: str, tokens: int | None, limit_s: float) -> None:
    """Print the rate line once, `after_s` after the fleet's start file. Nothing if the fleet ends before."""
    while not done.is_set() and not start_file.exists():
        time.sleep(0.2)
    deadline = time.monotonic() + after_s
    while time.monotonic() < deadline:
        if done.is_set() or stop_file.exists():
            return
        time.sleep(0.2)
    print(rate_line(label, after_s, generation_rates(server_log), tokens, limit_s), flush=True)


def watch_drive(start_file: Path, stop_file: Path, read, done: threading.Event, out: dict, period_s: float = 1.0,
                folders: dict | None = None, folder_every: int = 5):
    """Between the fleet's start file and its stop file: the drive once a second, each folder every 5 s."""
    samples = []
    peaks: dict = {}
    while not done.is_set() and not start_file.exists():
        time.sleep(0.2)
    tick = 0
    while not done.is_set() and not stop_file.exists():
        got = read() if read is not None else None
        if got is not None:
            samples.append((time.monotonic() * 1000.0, *got))
        if tick % folder_every == 0:
            for column, path in (folders or {}).items():
                size = folder_bytes(path)
                if size is not None:
                    peaks[column] = max(peaks.get(column, 0), size)
        tick += 1
        done.wait(period_s)
    out.update(drive_numbers(samples))
    out.update({column: round(peaks[column] / MIB, 1) if column in peaks else "" for column in (folders or {})})


# --- The plan: which calls of the pathfinder, with which switches. ---


def parse_seeds(text: str) -> list[int]:
    seeds = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"the seeds '{text}' must be numbers or ranges with a comma between them, each once")
    return seeds


def cells_of_seed(seed: int) -> tuple[str, ...]:
    """Seeds 42 to 46 run every cell. Any other seed runs the tail contrasts: C, K2, I and J."""
    return FULL_CELLS if seed in FULL_SEEDS else TAIL_CELLS


def lane_env(args, *, seed: int, experiment_id: str, tag: str, cap_mb: int, tier_bytes: int, cell: dict,
             extra: str = "", verdict: int = 0, access_log: str = "", fleet_file: str = "") -> dict:
    """The switches of one call of the pathfinder."""
    env = {
        "COPACK_HARNESS": args.harness,
        "COPACK_EXPERIMENT_ID": experiment_id, "COPACK_SEED": str(seed), "COPACK_RUN_TAG": tag,
        "COPACK_SB_CAP_MB": str(cap_mb), "COPACK_CPU_KV_BYTES": str(tier_bytes),
        "COPACK_KV_CACHE_MEMORY": str(args.kv_cache_memory), "COPACK_MODE": cell["mode"],
        "COPACK_EVICT": args.phase_level if cell["evict"] == "phase" else cell["evict"],
        "COPACK_SCHED": cell["sched"], "COPACK_VERDICT": str(verdict), "COPACK_RAW_DIR": str(args.raw_dir),
        "COPACK_INSTANCE_TYPE": args.instance_type,
    }
    if extra:
        env["COPACK_HARNESS_EXTRA"] = extra
    if cell["overlay"]:
        env["COPACK_FC_CONFIG"] = str(OVERLAY_DIR / f"overlay_{cell['overlay']}.json")
    if access_log:
        env["COPACK_ACCESS_LOG"] = access_log
    if args.harness == "replay":
        env["COPACK_IO_GATE"] = str(cell["gate"])
        if fleet_file:
            env["COPACK_FLEET_FILE"] = fleet_file
    return env


def lane_command(args, agents: int) -> list[str]:
    return ["bash", str(args.pathfinder), args.runtime, str(agents), args.model]


def lane_environ(env: dict, *, dry: bool = False, checks_only: bool = False) -> dict:
    """The environment of one call of the lane. Its own switches and nothing of an earlier cell reach it."""
    full = {k: v for k, v in os.environ.items() if k not in ("COPACK_FC_CONFIG", "COPACK_ACCESS_LOG",
                                                              "COPACK_HARNESS_EXTRA", "COPACK_PRINT_ONLY",
                                                              "COPACK_DRY_RUN",
                                                              "COPACK_CHECKS_ONLY", "COPACK_FLEET_FILE",
                                                              "COPACK_IO_GATE", "COPACK_HARNESS")}
    full.update(env)
    if dry:
        full["COPACK_PRINT_ONLY"] = "1"
    if checks_only:
        full["COPACK_CHECKS_ONLY"] = "1"
    return full


def call_lane(args, env: dict, agents: int, *, dry: bool = False, checks_only: bool = False) -> subprocess.CompletedProcess:
    """One call of the lane that starts nothing: its dry run, or its checks."""
    return subprocess.run(lane_command(args, agents), env=lane_environ(env, dry=dry, checks_only=checks_only),
                          check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


class StopRun(Exception):
    """The run ends now, with this exit code. The rows that exist stay."""

    def __init__(self, code: int, why: str) -> None:
        super().__init__(why)
        self.code = code


def show_call(env: dict, command: list[str]) -> None:
    print("  switches: " + " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items())))
    print("  command:  " + " ".join(shlex.quote(c) for c in command))


# --- Files of a run. ---


def read_last_row(path: Path) -> dict | None:
    try:
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return None
    return rows[-1] if rows else None


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def append_row(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ROW_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in ROW_COLUMNS})


def working_set_of(args, access_log: Path, gpu_bytes: int, kv_tier_bytes: int) -> int:
    """J's reuse working set in bytes, from the analysis tool. The tool's tier must be this script's tier.

    `kv_tier_bytes` is the CPU KV tier that J's server had. With it the tool
    takes the size of a chunk from the server's own count of chunks. The size
    that the access log names is too small when the server puts more than one
    block into a chunk, and the working set would be too small with it.
    """
    try:
        spec = importlib.util.spec_from_file_location("kv_working_set_tool", args.working_set_tool)
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        with access_log.open(encoding="utf-8") as f:
            got = tool.summary(f, gpu_bytes, (), kv_tier_bytes=kv_tier_bytes)
    except (AttributeError, TypeError, SyntaxError) as exc:
        raise RuntimeError(f"the working-set tool {args.working_set_tool} is not a version whose "
                           f"summary takes kv_tier_bytes ({exc})") from None
    if got.get("chunk_differs"):
        print(f"WORKING SET: one chunk of the server is {got['chunk_bytes']} bytes, {got['chunk_ratio']:.2f} times "
              "the size that the access log names. The working set counts the server's size.")
    ws = int(got["working_set_bytes"])
    mine = cpu_tier(ws, int(got["gpu_bytes"]))
    if (int(got["cpu_tier_bytes"]), bool(got["cpu_tier_binds"])) != mine:
        raise RuntimeError(f"the working-set tool gives the tier {got['cpu_tier_bytes']} and this script {mine[0]}: "
                           "the two rules differ, so no tier is chosen")
    return ws


# --- The checks. They read, and they make nothing. ---


def own_checks(args, seeds: list[int], skipped: dict) -> list[str]:
    """Every problem that this script can see before a call. An empty list means go on."""
    bad = []
    model = MODELS.get(args.model)
    if model is None:
        bad.append(f"the model {args.model} has no GPU KV memory in this script (it knows: {', '.join(MODELS)})")
    if args.runtime == "firecracker":
        gpu_gib = KVM_GPU_HOSTS.get(args.instance_type)
        if gpu_gib is None:
            bad.append(f"the instance type '{args.instance_type}' is not a bare-metal GPU type that this script "
                       f"knows ({', '.join(KVM_GPU_HOSTS)}). Give --instance-type, or use --runtime mock")
        elif model is not None:
            need = model["other_gib"] + args.kv_cache_memory / GIB
            if need > gpu_gib:
                bad.append(f"one GPU of {args.instance_type} has {gpu_gib:g} GiB, and the model needs "
                           f"{need:.2f} GiB with the L4's KV memory: the server cannot hold it")
    if not args.pathfinder.is_file():
        bad.append(f"the lane script {args.pathfinder} is missing: run from the repository root")
    if not args.ladder_only and not args.working_set_tool.is_file():
        bad.append(f"the working-set tool {args.working_set_tool} is missing")
    overlays = {cell_of(c, args.harness)["overlay"] for s in seeds for c in cells_of_seed(s) if c not in skipped}
    for name in sorted(overlays | {"reserve_off", "fleet_copack"}):
        if name and not (OVERLAY_DIR / f"overlay_{name}.json").is_file():
            bad.append(f"the overlay file {OVERLAY_DIR / f'overlay_{name}.json'} is missing")
    for cell in sorted({c for s in seeds for c in cells_of_seed(s)}):
        if args.ladder_only:
            break
        needs = cell_of(cell, args.harness)["needs"]
        if needs and cell not in args.cell_args and cell not in skipped:
            bad.append(f"cell {cell} needs {needs}: give --cell-args {cell}=\"<options>\" "
                       f"or --skip-cells {cell}")
    if args.harness == "replay" and not args.ladder_only:
        # The fleet file of each seed: the table's line, the file, and the file's checksum.
        if args.fleet_dir is None:
            bad.append("--harness replay needs --fleet-dir, the folder of the built fleet files")
        else:
            for seed in seeds:
                try:
                    fleet = fleet_line(args, seed)
                    path = args.fleet_dir / f"{fleet['workload_id']}.json"
                    got = hashlib.sha256(path.read_bytes()).hexdigest()
                    if got != fleet["sha256"]:
                        bad.append(f"the fleet file {path} has the checksum {got[:16]}..., and the table "
                                   f"{args.fleets_table} has {fleet['sha256'][:16]}... for it")
                except (OSError, ValueError) as exc:
                    bad.append(f"the fleet file of seed {seed}: {exc}")
    for folder in (args.results_dir / args.experiment_id, args.results_dir / args.ladder_id):
        left = sorted(folder.glob("one_host_*")) if folder.is_dir() else []
        if left:
            bad.append(f"{left[0]} exists: another one-host run wrote here, or an earlier run was not moved away. "
                       "This run removes nothing. Move the file away or use another experiment id")
    if args.end_by is not None and args.end_by <= dt.datetime.now(dt.timezone.utc):
        bad.append(f"the hard end time {args.end_by.isoformat()} is not after now")
    if args.after_cell_cmd:
        try:
            program = shlex.split(args.after_cell_cmd)[0]
        except (ValueError, IndexError):
            program = ""
        if not program or shutil.which(program) is None:
            bad.append(f"the command after a row starts with '{program}', which is no program on the path "
                       "(--after-cell-cmd)")
    return bad


def lane_checks(args, kinds: list[tuple[str, dict, int]]) -> list[str]:
    """Part 1 of the pathfinder for every kind of cell. It makes, starts and stops nothing."""
    bad = []
    for label, env, agents in kinds:
        res = call_lane(args, env, agents, checks_only=True)
        if res.returncode != 0:
            tail = " | ".join((res.stdout or "").strip().splitlines()[-3:])
            bad.append(f"the lane's checks refuse {label} (exit code {res.returncode}): {tail}")
    return bad


# --- The run. ---


class Run:
    def __init__(self, args, seeds: list[int], skipped: dict) -> None:
        self.args, self.seeds, self.skipped = args, seeds, skipped
        self.stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.rows_file = args.results_dir / args.experiment_id / f"one_host_rows_{self.stamp}.csv"
        self.ladder_file = args.results_dir / args.ladder_id / f"one_host_ladder_{self.stamp}.csv"
        self.rows: list[dict] = []
        self.read_drive = None if args.dry_run else diskstats_reader(args.drive_mount)
        self._fleets: dict[int, dict] = {}
        self.signal: int | None = None  # INT or TERM on this script: the lane gets TERM, and the run ends
        self.cells_run = 0
        self.cells_held = 0
        self.cells_not_held: list[str] = []  # each cell whose last run did not hold its fleet
        self.seeds_without_budgets: list[int] = []
        self.cells_started: dict[int, list[str]] = {}  # each seed: its cells in the order of their first start
        self.copy_ok: dict[Path, bool] = {}  # each rows file: did its last copy end well

    def limit(self, slot_s: float) -> float:
        """The time limit of one call of the lane: its slot times the factor, and never past the hard end."""
        limit = slot_s * self.args.slot_limit_factor
        if self.args.end_by is not None:
            limit = min(limit, (self.args.end_by - dt.datetime.now(dt.timezone.utc)).total_seconds())
        return max(1.0, limit)

    def start_lane(self, env: dict, agents: int, limit_s: float) -> tuple[int, str]:
        """One real call of the lane. Returns (exit code, why the call was cut, or "").

        A call that runs past its time limit, and a call that runs when this
        script gets INT or TERM, gets one TERM. The lane then ends its harness
        and does its clean-up, and this script waits for that. The lane is in
        its own process group, so a Ctrl-C reaches it only as that one TERM.
        """
        command, environ = lane_command(self.args, agents), lane_environ(env)
        try:
            proc = subprocess.Popen(command, env=environ, process_group=0)
        except TypeError:  # a Python before 3.11
            proc = subprocess.Popen(command, env=environ, preexec_fn=os.setpgrp)
        deadline = time.monotonic() + limit_s
        cut = ""
        while True:
            try:
                return proc.wait(timeout=0.2), cut
            except subprocess.TimeoutExpired:
                if self.signal is not None:
                    cut = f"the run got signal {self.signal}"
                elif time.monotonic() >= deadline:
                    cut = f"it ran longer than its time limit of {limit_s:.0f} s"
                else:
                    continue
            print(f"The lane gets TERM, because {cut}. Waiting for its clean-up.", flush=True)
            proc.send_signal(signal.SIGTERM)
            try:
                return proc.wait(timeout=LANE_CLEANUP_S), cut
            except subprocess.TimeoutExpired:
                raise StopRun(6, f"the lane (pid {proc.pid}) did not end within {LANE_CLEANUP_S:g} s after TERM. "
                                 "This script ends no process by force. Do not start a run before it is gone") from None

    def raw(self, experiment_id: str) -> Path:
        return self.args.raw_dir / "runs" / experiment_id

    def fleet(self, seed: int) -> dict:
        """The fleet file of a seed on the replay: its path, its horizon and its planned turns. {} for real."""
        if self.args.harness != "replay":
            return {}
        if seed not in self._fleets:
            line = fleet_line(self.args, seed)
            path = (self.args.fleet_dir or Path("<fleet-dir>")) / f"{line['workload_id']}.json"
            try:
                planned, tool_agents = fleet_plan(path)
            except (OSError, ValueError, KeyError):
                planned, tool_agents = None, None  # a dry run on a host without the files
            self._fleets[seed] = {"path": path, "horizon_s": line["horizon_s"], "planned": planned,
                                  "tool_agents": tool_agents, "workload_id": line["workload_id"],
                                  # The harness's workload_sha: the first 16 hex of the file's SHA-256.
                                  "sha16": line["sha256"][:16]}
        return self._fleets[seed]

    def slot(self, seed: int, name: str) -> float:
        return slot_seconds(cell_of(name, self.args.harness), self.args.harness, self.fleet(seed).get("horizon_s"))

    def ladder_env(self, name: str, reserve: int) -> dict:
        cell = cell_of("C", self.args.harness) if reserve else dict(_COPACK, overlay="reserve_off")
        return lane_env(self.args, seed=42, experiment_id=self.args.ladder_id, tag=f"oh_{self.stamp}_{name}",
                        cap_mb=MAIN_BUDGET_MB, tier_bytes=LADDER_TIER_BYTES, cell=cell, verdict=1)

    def cell_env(self, seed: int, name: str, attempt: int, values: dict) -> dict:
        cell = cell_of(name, self.args.harness)
        tag = f"oh_{self.stamp}_s{seed}_{name}_a{attempt}"
        cap = {"none": J_CAP_MB, "main": values.get("main", 0), "tight": values.get("tight", 0)}[cell["budget"]]
        tier = J_TIER_BYTES if name == "J" else values.get("tier", 0)
        # Cell J needs its access log for the working set. On the replay every cell has one, as a
        # cell of a GPU launch has: the policy plugin writes its own level into the log's side
        # file, and the fleet harness reads the server's level back from there into its row.
        log = str(self.raw(self.args.experiment_id) / f"access_{tag}.jsonl") \
            if name == "J" or self.args.harness == "replay" else ""
        extra = " ".join(x for x in (self.args.all_cells_args.replace("{seed}", str(seed)),
                                     self.args.cell_args.get(name, "").replace("{seed}", str(seed))) if x)
        fleet = self.fleet(seed)
        return lane_env(self.args, seed=seed, experiment_id=self.args.experiment_id, tag=tag, cap_mb=cap,
                        tier_bytes=tier, cell=cell, extra=extra, access_log=log,
                        fleet_file=str(fleet["path"]) if fleet else "")

    def run_lane(self, env: dict, agents: int, row: dict, planned: int | None = None,
                 reference: bool = False, slot_s: float = SLOT_S,
                 tool_agents: int | None = None, expect_sha: str = "") -> tuple[dict | None, int]:
        """One real call. Fills the gate's and the drive's numbers of `row`. Returns (harness row, exit code)."""
        raw, tag = self.raw(env["COPACK_EXPERIMENT_ID"]), env["COPACK_RUN_TAG"]
        replay = self.args.harness == "replay"
        done, drive = threading.Event(), {}
        mount = Path(self.args.drive_mount)
        folders = {"kv_dir_peak_mb": mount / "coloc" / "kvcache",
                   "work_dir_peak_mb": mount / ("coloc_messy_stress" if replay else "coloc_real_stress")}
        watcher = threading.Thread(target=watch_drive, daemon=True, kwargs={"folders": folders}, args=(
            raw / f"fleet_{tag}_n{agents}.start", raw / f"fleet_{tag}_n{agents}.stop", self.read_drive, done, drive))
        watcher.start()
        limit_s = self.limit(slot_s)
        # A few minutes into the fleet: the server's rate, and what it means for the time of this call.
        fleet_file = env.get("COPACK_FLEET_FILE", "")
        threading.Thread(target=watch_rate, daemon=True, args=(
            raw / f"fleet_{tag}_n{agents}.start", raw / f"fleet_{tag}_n{agents}.stop",
            raw / f"vllm_fc_pathfinder_{tag}_n{agents}.log", done, self.args.rate_after_s, tag.split("_", 2)[2],
            fleet_output_tokens(Path(fleet_file)) if fleet_file else None, limit_s)).start()
        try:
            code, cut = self.start_lane(env, agents, limit_s)
        finally:
            done.set()
        watcher.join(30.0)
        out = (self.args.results_dir / env["COPACK_EXPERIMENT_ID"] /
               f"{'fleet_fc_lane' if replay else 'real_agent_fc_pathfinder'}_{self.args.runtime}_{tag}.csv")
        harness_row = read_last_row(out)
        gate = read_json(raw / f"gate_{tag}_n{agents}.json")
        row.update({k: gate.get(k, "") for k in GATE_COLUMNS})
        row.update({k: drive.get(k, "") for k in (*DRIVE_COLUMNS, *FOLDER_COLUMNS)})
        try:
            row["kv_memory_log_gib"] = (raw / f"kv_memory_{tag}_n{agents}.txt").read_text(encoding="utf-8").strip()
        except OSError:
            row["kv_memory_log_gib"] = ""
        row.update({k: (harness_row or {}).get(k, "") for k in COPIED})
        row.update({"exit_code": code, "run_tag": tag, "harness_rows": out.name, "asked_agents": agents,
                    "kv_cache_memory_flag": env["COPACK_KV_CACHE_MEMORY"], "mode": env["COPACK_MODE"],
                    "evict": env["COPACK_EVICT"], "sched": env["COPACK_SCHED"],
                    "sandbox_budget_mb": env["COPACK_SB_CAP_MB"], "cpu_tier_bytes": env["COPACK_CPU_KV_BYTES"],
                    "experiment_id": env["COPACK_EXPERIMENT_ID"], "seed": env["COPACK_SEED"],
                    "harness": self.args.harness, "fleet_file": Path(env.get("COPACK_FLEET_FILE", "")).name,
                    "planned_turns": "" if planned is None else planned,
                    "planned_tool_agents": "" if tool_agents is None else tool_agents})
        if replay:
            # What the row must name: the fleet file of the table, and the sandbox mode of the cell's overlay.
            overlay = read_json(Path(env["COPACK_FC_CONFIG"])) if env.get("COPACK_FC_CONFIG") else {}
            held, why = held_fleet_replay(harness_row, agents, code, planned, reference, tool_agents,
                                          expect_sha=expect_sha, expect_mode=str(overlay.get("sandbox_mode", "")))
        else:
            held, why = held_fleet(harness_row, agents, code)
        if cut:  # a call that was cut did not hold its fleet, whatever its row says
            held, why = False, "; ".join(x for x in (cut, why) if x)
        row["cut_for_time"] = cut.startswith("it ran longer")
        row.update({"held_fleet": int(held), "not_held_because": why})
        return harness_row, code

    def left_out(self, path: Path, seed: object, name: str, why: str) -> None:
        """A cell or a step that does not run gets a row that says why."""
        append_row(path, {"experiment_id": path.parent.name, "seed": seed, "cell": name, "not_run_because": why,
                          "harness": self.args.harness})
        print(f"NOT RUN: seed {seed} cell {name}: {why}")

    def after_row(self, path: Path) -> bool:
        """The copy of a rows file by --after-cell-cmd, with a time limit. A copy that fails does not stop the run."""
        if not self.args.after_cell_cmd:
            return True
        try:
            res = subprocess.run(shlex.split(self.args.after_cell_cmd) + [str(path)], check=False,
                                 timeout=self.args.after_cell_timeout)
            problem = "" if res.returncode == 0 else f"ended with exit code {res.returncode}"
        except subprocess.TimeoutExpired:
            problem = f"did not end within {self.args.after_cell_timeout:g} s"
        except OSError as exc:
            problem = f"did not start ({exc.strerror})"
        self.copy_ok[path] = not problem
        if problem:
            print(f"WARNING: the command after the row {problem}. The run goes on, and the copy of {path.name} is "
                  "tried again after the next row and at the end.")
        return not problem

    def last_copies(self) -> bool:
        """At the end: one more try for each rows file whose last copy failed. False if one is still not copied."""
        missing = [path for path, ok in self.copy_ok.items() if not ok and not self.after_row(path)]
        for path in missing:
            print(f"NOT COPIED: the command of --after-cell-cmd failed for {path}. The file is on this host.")
        return not missing

    def stop_if_signalled(self) -> None:
        if self.signal is not None:
            raise StopRun(128 + self.signal, f"signal {self.signal}: the lane ended through its clean-up, and the row "
                                             "of the call that was cut says so")

    def too_late(self, slot_s: float) -> bool:
        end = self.args.end_by
        return end is not None and dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=slot_s) > end

    # The ladder.
    def ladder_step(self, step) -> tuple[bool, str]:
        name, agents, reserve = step
        if self.args.harness == "replay" and not reserve:
            # No step of the ramp: it is left out, and the ladder's file says why.
            self.left_out(self.ladder_file, "", name, REPLAY_LEFT_OUT["C_tight_reserve_off"])
            return True, ""
        self.stop_if_signalled()
        if self.too_late(SLOT_S):
            raise TimeoutError(f"the hard end time {self.args.end_by.isoformat()} leaves no slot for ladder step {name}")
        print(f"=== LADDER {name}: {agents} agents, admission reserve {'on' if reserve else 'off'} ===", flush=True)
        row = {"cell": name, "attempt": 1, "reserve_asked": reserve, "gate_asked": 1, "budget_rule": "the ladder",
               "slot_s": SLOT_S}
        self.run_lane(self.ladder_env(name, reserve), agents, row)
        append_row(self.ladder_file, row)
        self.after_row(self.ladder_file)
        self.stop_if_signalled()
        held = bool(row["held_fleet"])
        print(f"LADDER {name}: {'held its fleet' if held else 'did NOT hold its fleet: ' + row['not_held_because']}")
        return held, row["not_held_because"]

    # One seed.
    def run_cell(self, seed: int, name: str, values: dict) -> dict:
        """A cell, and once more with the same seed when it did not hold its fleet. Returns the last row."""
        cell = cell_of(name, self.args.harness)
        row: dict = {}
        self.last_runs_gave_no_row = True
        for attempt in (1, 2):
            self.stop_if_signalled()
            if attempt == 2 and self.too_late(self.slot(seed, name)):
                raise TimeoutError(f"the hard end time {self.args.end_by.isoformat()} leaves no slot for the second "
                                   f"run of seed {seed} cell {name}")
            env = self.cell_env(seed, name, attempt, values)
            print(f"=== SEED {seed} CELL {name}, run {attempt} ===", flush=True)
            # The place of the cell among the cells of its seed that started, in the order of their
            # first start: 1 is cell J. A second run of a cell has the place of its first run.
            started = self.cells_started.setdefault(seed, [])
            if name not in started:
                started.append(name)
            row = {"cell": name, "attempt": attempt, "reserve_asked": cell["reserve"], "gate_asked": cell["gate"],
                   "slot_s": round(self.slot(seed, name), 1), "c_before_a": int(self.args.c_before_a),
                   "cell_order": started.index(name) + 1,
                   "budget_rule": values.get("rule", "no cap (cell J)") if cell["budget"] != "none" else "no cap (cell J)",
                   "j_peak_mb": values.get("j_peak_mb", ""), "kv_working_set_bytes": values.get("working_set", ""),
                   "gpu_kv_bytes": values.get("gpu_bytes", ""), "cpu_tier_binds": values.get("binds", ""),
                   "kv_working_set_over_tier": values.get("over_tier", "")}
            harness_row, _code = self.run_lane(env, self.args.agents, row, planned=self.fleet(seed).get("planned"),
                                               reference=name == "J", slot_s=self.slot(seed, name),
                                               tool_agents=self.fleet(seed).get("tool_agents"),
                                               expect_sha=self.fleet(seed).get("sha16", ""))
            row["access_log"] = env.get("COPACK_ACCESS_LOG", "")
            append_row(self.rows_file, row)
            self.rows.append(row)
            self.after_row(self.rows_file)
            self.cells_run += 1
            self.last_runs_gave_no_row = self.last_runs_gave_no_row and harness_row is None
            if row["held_fleet"]:
                self.cells_held += 1
                break
            print(f"SEED {seed} CELL {name}, run {attempt}: did NOT hold its fleet: {row['not_held_because']}")
            self.stop_if_signalled()
            if row["cut_for_time"]:
                # A second run has the same time limit and the same fleet: it would be cut again.
                print(f"SEED {seed} CELL {name}: it was cut for time, so it does not run again.")
                break
        if not row["held_fleet"]:
            self.cells_not_held.append(f"{name} of seed {seed}")
        return row

    def values_from_j(self, seed: int, j_row: dict) -> dict:
        """The budgets and the tier of a seed, from J's row and J's access log."""
        peak = float(j_row["sb_ram_peak_mb"])
        if peak >= J_CAP_MB:
            # The reference must not meet its cap: a peak at the cap is the cap, not the fleet's need.
            raise ValueError(f"J's peak of {peak:g} MiB is at or above its cap of {J_CAP_MB} MiB, so it is no "
                             "measure of the fleet")
        gpu_bytes = int(float(j_row["kv_memory_log_gib"]) * GIB) if j_row.get("kv_memory_log_gib") \
            else self.args.kv_cache_memory
        ws = working_set_of(self.args, Path(j_row["access_log"]), gpu_bytes, J_TIER_BYTES)
        return seed_values(peak, ws, gpu_bytes)

    def seed(self, seed: int) -> None:
        cells = ordered(cells_of_seed(seed), self.args.c_before_a)
        names = [c for c in cells if c not in self.skipped]
        for name in cells:
            if name in self.skipped:
                self.left_out(self.rows_file, seed, name, self.skipped[name])
        j_row = self.run_cell(seed, "J", {})
        if not j_row["held_fleet"]:
            self.seeds_without_budgets.append(seed)
            if j_row["cut_for_time"]:
                print(f"SEED {seed}: cell J was cut for time, so this seed has no budgets and no tier. Its other "
                      "cells do not run.")
                raise StopRun(4, f"cell J of seed {seed} was cut for time ({j_row['not_held_because']}). The same "
                                 "limit would cut cell J of every seed. The fault would repeat, so no later seed runs")
            print(f"SEED {seed}: cell J did not hold its fleet in two runs, so this seed has no budgets and no "
                  "tier. Its other cells do not run.")
            if self.last_runs_gave_no_row:
                # The lane ended before a fleet gave a row, twice: its server or its checks failed.
                # That fault is not the seed's, so the next seed would pay for the same two starts.
                raise StopRun(4, f"cell J of seed {seed} gave no row in two runs ({j_row['not_held_because']}). "
                                 "The fault is the lane's or the server's and would repeat, so no later seed runs")
            return
        try:
            values = self.values_from_j(seed, j_row)
        except (RuntimeError, ValueError, KeyError, OSError) as exc:
            self.seeds_without_budgets.append(seed)
            print(f"SEED {seed}: no budgets and no tier from cell J ({exc}). Its other cells do not run.")
            # The access log or the working-set tool failed. Neither is the seed's, so it would repeat.
            raise StopRun(4, f"cell J of seed {seed} held its fleet and gave no budgets and no tier. The fault "
                             "would repeat, so no later seed runs") from None
        print_values(seed, values)
        for name in names[1:]:
            why = budget_too_small(name, values)
            if why:
                self.left_out(self.rows_file, seed, name, why)
                continue
            if self.too_late(self.slot(seed, name)):
                raise TimeoutError(f"the hard end time {self.args.end_by.isoformat()} leaves no slot for seed {seed} "
                                   f"cell {name}")
            self.run_cell(seed, name, values)
            if name == "D" and all(any(r["cell"] == "D" and str(r["seed"]) == str(s) for r in self.rows)
                                   for s in FULL_SEEDS):
                self.write_trigger()

    def write_trigger(self) -> None:
        trigger = e_colo_2_trigger(self.rows)
        path = self.args.results_dir / self.args.experiment_id / f"one_host_e_colo_2_trigger_{self.stamp}.json"
        path.write_text(json.dumps(trigger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print_trigger(trigger)
        print(f"The trigger is in {path}")


def seed_values(j_peak_mb: float, working_set: int, gpu_bytes: int) -> dict:
    b = budgets(j_peak_mb)
    tier, binds = cpu_tier(working_set, gpu_bytes)
    return {"j_peak_mb": j_peak_mb, "main": b["main"], "tight": b["tight"], "rule": b["rule"],
            "working_set": working_set, "gpu_bytes": gpu_bytes, "tier": tier, "binds": int(binds),
            "over_tier": round(working_set / tier, 3)}


def budget_too_small(name: str, values: dict) -> str:
    """Why a cell cannot run with its computed budget, or "".

    The coordinator refuses a cap below 256 MiB. A tight budget at or above the
    main one is no tight budget: 20% of J's peak passes the 3 GiB when that
    peak is 15,360 MiB or more.
    """
    cap = values.get(CELLS[name]["budget"])
    if cap is not None and cap < MIN_BUDGET_MB:
        return (f"its sandbox budget of {cap} MiB is below {MIN_BUDGET_MB} MiB, the lowest cap that the "
                "coordinator takes")
    if CELLS[name]["budget"] == "tight" and values.get("main") is not None and cap is not None \
            and cap >= values["main"]:
        return f"its tight budget of {cap} MiB is at or above the main budget of {values['main']} MiB"
    return ""


def ordered(cells: tuple[str, ...], c_before_a: bool) -> tuple[str, ...]:
    """The cells of a seed in the order of the run. With `c_before_a`, C takes A's place and A takes C's."""
    if not c_before_a or "A" not in cells or "C" not in cells:
        return cells
    swap = {"A": "C", "C": "A"}
    return tuple(swap.get(c, c) for c in cells)


def print_values(seed: int, v: dict) -> None:
    print(f"COMPUTED seed {seed}: J's peak {v['j_peak_mb']:g} MiB -> sandbox budget {v['main']} MiB "
          f"({v['rule']}), tight budget {v['tight']} MiB (20% of J's peak)")
    print(f"COMPUTED seed {seed}: J's working set {v['working_set']} bytes, the GPU holds {v['gpu_bytes']} bytes "
          f"-> CPU tier {v['tier']} bytes ({v['tier'] / GIB:.2f} GiB), working set over tier {v['over_tier']}")
    if not v["binds"]:
        print(f"COMPUTED seed {seed}: THE TIER DOES NOT BIND. The lower limit of 1.5 GiB is at or above what the "
              "GPU does not hold. The rows of this seed say cpu_tier_binds=0, and the KV side of this seed is void.")


def print_trigger(t: dict) -> None:
    print(f"COMPUTED trigger of E-COLO-2: {'FIRES' if t['fires'] else 'does not fire'} "
          f"(drive above 50% in cell D of seeds {t['seeds_drive_above_50']}; p95 time to first token of D above "
          f"C's in seeds {t['seeds_d_slower_than_c']}, needed 4; {t['seeds_with_both']} of {len(t['seeds'])} seeds "
          "have both cells)")


def check_kinds(run: Run) -> list[tuple[str, dict, int]]:
    """One call of the lane's checks for each kind of step and cell of the plan."""
    kinds = []
    if not run.args.no_ladder:
        kinds.append(("the ladder, reserve on", run.ladder_env("L1", 1), 2))
        if run.args.harness != "replay":  # the replay leaves the reserve-off steps out
            kinds.append(("the ladder, reserve off", run.ladder_env("L4", 0), 8))
    if run.args.ladder_only:
        return kinds
    placeholder = {"main": MAIN_BUDGET_MB, "tight": MAIN_BUDGET_MB, "tier": TIER_MIN_BYTES}
    for name in sorted({c for s in run.seeds for c in cells_of_seed(s)} - set(run.skipped)):
        kinds.append((f"cell {name}", run.cell_env(run.seeds[0], name, 1, placeholder), run.args.agents))
    # What differs from seed to seed is checked for every seed, not only the first: the fleet file
    # of the replay, and options that hold the seed.
    by_seed = run.args.harness == "replay" or "{seed}" in run.args.all_cells_args \
        or any("{seed}" in v for v in run.args.cell_args.values())
    if by_seed:
        for seed in run.seeds[1:]:
            kinds.append((f"cell J of seed {seed}", run.cell_env(seed, "J", 1, placeholder), run.args.agents))
    return kinds


def dry_run(run: Run, made_up: list[dict]) -> int:
    """Print every check, every call with its switches, the lane's own dry run, and every computed value."""
    args = run.args

    def lane(env: dict, agents: int) -> None:
        show_call(env, lane_command(args, agents))
        res = call_lane(args, env, agents, dry=True)
        for line in (res.stdout or "").splitlines():
            print("    " + line)
        if res.returncode != 0:
            print(f"    THE LANE REFUSES THESE SWITCHES (exit code {res.returncode})")

    def rows_of(cell: str, seed: int | None = None) -> list[dict]:
        return [r for r in made_up if r.get("cell") == cell and (seed is None or str(r.get("seed")) == str(seed))]

    print("DRY RUN of the one-host script: it prints, and it makes, starts, stops and removes nothing.")
    print("CHECKS, in a real run before anything else: the script's own (model, host type, files, cell options,")
    print("  leftover rows, hard end time), then part 1 of the lane for each of these kinds:")
    for label, env, agents in check_kinds(run):
        print(f"  - {label}: COPACK_CHECKS_ONLY=1 " + " ".join(shlex.quote(c) for c in lane_command(args, agents)))
    print(f"GPU KV MEMORY: the server starts with --kv-cache-memory={args.kv_cache_memory} "
          f"({args.kv_cache_memory / GIB:.2f} GiB, the L4's value for {args.model}). The lane stops the launch when "
          "the server's log line 'Available KV cache memory' is not that value within 1%.")
    print("LADDER: a ramp. A step holds its fleet when its row has end_cause target_reached, every turn answered, "
          "every agent verified, 0 OOM kills, 0 rollbacks, and the lane ended with exit code 0. The ladder stops "
          "at the first step that did not, and then no measured cell runs.")

    replay = args.harness == "replay"
    print(f"HARD END: {args.end_by.isoformat() if args.end_by else 'none given (--end-by)'}. No ladder step, no cell "
          "and no second run of a cell starts when its slot would end after it. A call of the lane that runs "
          f"longer than its slot times {args.slot_limit_factor:g}, or past the hard end, gets TERM, and its row "
          "says that it did not hold.")
    print(f"SLOTS: a ladder step {SLOT_S:g} s" + ("." if replay else "; a cell " + ", ".join(
        f"{c} {slot_seconds(cell_of(c, 'real'), 'real', None):g} s" for c in FULL_CELLS) + "."))
    print("AFTER EACH ROW: " + (f"{args.after_cell_cmd} <rows file>, with a time limit of {args.after_cell_timeout:g} "
                                "s. A copy that failed is tried again after the next row and at the end."
                                if args.after_cell_cmd else "no command (--after-cell-cmd)."))
    if replay:
        print("CLEAN-UP ON THE REPLAY: the fleet harness writes the run record of each step. After a fleet run "
              "that was killed, the lane's clean-up removes the fleet's cgroup and work folder by that record.")
        print("HARNESS: the replay. Each cell is the fleet harness (benchmarks.messy_real_world_stress) on the "
              "seed's fleet file, in mode delta, with the cell's sandbox mode in its overlay. The ladder is the "
              "fleet harness on fleets that it makes itself.")
        for seed in run.seeds:
            fleet = run.fleet(seed)
            names = [c for c in ordered(cells_of_seed(seed), args.c_before_a) if c not in run.skipped]
            slots = [run.slot(seed, c) for c in names]
            print(f"COMPUTED seed {seed}: fleet file {fleet['path']}, horizon {fleet['horizon_s']:g} s. A slot is "
                  f"the horizon times the cell's factor plus {LANE_OVERHEAD_S:g} s: "
                  + ", ".join(f"{c} {s:g} s" for c, s in zip(names, slots))
                  + f". The {len(names)} cells of this seed take {sum(slots):g} s ({sum(slots) / 3600:.2f} h).")
        if args.launch_hours:
            every = [run.slot(s, c) for s in run.seeds for c in ordered(cells_of_seed(s), args.c_before_a)
                     if c not in run.skipped]
            fit = cells_that_fit(args.launch_hours * 3600.0, every)
            print(f"COMPUTED launch of {args.launch_hours:g} h ({args.launch_hours * 3600:g} s): it holds {fit} of "
                  f"the {len(every)} cells of seeds {args.seeds}, in their order, with no ladder.")

    def step(s) -> tuple[bool, str]:
        name, agents, reserve = s
        print(f"=== LADDER {name}: {agents} agents, admission reserve {'on' if reserve else 'off'} ===")
        if replay and not reserve:
            print(f"  NOT RUN: {REPLAY_LEFT_OUT['C_tight_reserve_off']}. The ladder's file gets a row that says so.")
            return True, ""
        lane(run.ladder_env(name, reserve), agents)
        got = rows_of(name)
        if not got:
            print(f"  CHECK {name}: no made-up row, so the dry run goes on as if the step held its fleet")
            return True, ""
        code = int(got[-1].get("exit_code") or 0)
        held, why = held_fleet_replay(got[-1], agents, code) if replay else held_fleet(got[-1], agents, code)
        print(f"  CHECK {name} on the made-up row: {'held its fleet' if held else 'did NOT hold its fleet: ' + why}")
        return held, why

    if not args.no_ladder:
        _, stopped = ramp(LADDER, step)
        if stopped is not None:
            print(f"LADDER: stopped at {stopped[0]}. No later step and no measured cell runs. "
                  "Exit code of a real run: 3.")
            return 0
    for seed in run.seeds:
        j = rows_of("J", seed)
        print(f"=== SEED {seed}: cell J first ===")
        lane(run.cell_env(seed, "J", 1, {}), args.agents)
        if not j:
            print(f"  no made-up row of cell J for seed {seed}: its budgets and its tier are not computed here")
            continue
        values = seed_values(float(j[-1]["sb_ram_peak_mb"]), int(float(j[-1]["kv_working_set_bytes"])),
                             int(float(j[-1].get("gpu_kv_bytes") or args.kv_cache_memory)))
        print_values(seed, values)
        for name in ordered(cells_of_seed(seed), args.c_before_a)[1:]:
            print(f"=== SEED {seed} CELL {name} ===")
            if name in run.skipped:
                print(f"  NOT RUN: {run.skipped[name]}. The rows file gets a row that says so.")
                if replay and name in REPLAY_LEFT_OUT and not budget_too_small(name, values):
                    print("  Its command, as --replay-ready runs it:")
                    lane(run.cell_env(seed, name, 1, values), args.agents)
                continue
            needs = cell_of(name, args.harness)["needs"]
            if needs and name not in args.cell_args:
                print(f"  NOT RUNNABLE YET: the cell needs {needs} (--cell-args {name}=\"...\"). "
                      "A real run stops in its checks.")
                continue
            if budget_too_small(name, values):
                print(f"  NOT RUN: {budget_too_small(name, values)}")
                continue
            lane(run.cell_env(seed, name, 1, values), args.agents)
    trigger_rows = [r for r in made_up if r.get("cell") in ("C", "D")]
    if any(r["cell"] == "D" for r in trigger_rows):
        print_trigger(e_colo_2_trigger(trigger_rows))
    else:
        print("COMPUTED trigger of E-COLO-2: no made-up row of cell D. A real run computes it after cell D of "
              "seeds 42 to 46: a mean drive utilisation above 50% in cell D of any seed, or a p95 time to first "
              "token of D above C's in at least 4 of the 5 seeds.")
    print("DRY RUN END of the one-host script: nothing was made, started, stopped or removed.")
    return 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="The one-host run on one lane: the ladder, then E-COLO-1 seed by seed.")
    ap.add_argument("--dry-run", action="store_true", help="print every check, call and computed value; start nothing")
    ap.add_argument("--made-up-rows", type=Path, help="with --dry-run: a CSV of made-up rows (seed, cell, and the "
                    "columns that a rule reads: sb_ram_peak_mb and kv_working_set_bytes for cell J)")
    ap.add_argument("--harness", choices=("real", "replay"), required=True, help="real: the real-agent harness. "
                    "replay: the fleet harness on the fleet file of each seed (E-COLO-1)")
    ap.add_argument("--fleet-dir", type=Path, help="with --harness replay: the folder of the built fleet files, "
                    "<workload id>.json each")
    ap.add_argument("--fleets-table", type=Path, default=Path("benchmarks/trace_replay/fleets.built"),
                    help="the table of the built fleet files: the id, the checksum and the horizon of each seed")
    ap.add_argument("--fleet-horizon-s", type=float, default=600.0, help="with --harness replay: the horizon in "
                    "the workload id of the fleet files (h600). A short twin of a file has another horizon, and "
                    "so another id. The slot of a cell rests on this horizon")
    ap.add_argument("--workload-id", default="", help="with --harness replay: the full workload id of the fleet "
                    "file, as the table has it (ghcp-n48-s42-0601T1400w120f60h600m9). One id for each seed of "
                    "--seeds, with commas between them. The table must have each id exactly once. With it "
                    "--fleet-horizon-s picks nothing: the horizon and the slot are from the id's line")
    ap.add_argument("--rate-after-s", type=float, default=180.0, help="so long after the start of each fleet the "
                    "run prints one RATE line: the server's generation rate, and the time of the cell at that rate")
    ap.add_argument("--c-before-a", action="store_true", help="run cell C before cell A after J, so that the order "
                    "of the two is not the same on every machine. The row says so")
    ap.add_argument("--replay-ready", default="", help="cells that the replay leaves out by default and that run "
                    "in this call, with a comma between them (K2, K2_tight, C_tight_reserve_off)")
    ap.add_argument("--launch-hours", type=float, default=0.0, help="with --dry-run and --harness replay: print "
                    "how many cells a launch of this length holds")
    ap.add_argument("--runtime", choices=("firecracker", "mock"), default="firecracker")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--agents", type=int, default=48)
    ap.add_argument("--seeds", default="42-51")
    ap.add_argument("--instance-type", default=os.environ.get("COPACK_INSTANCE_TYPE", "unknown"))
    ap.add_argument("--experiment-id", default="E21")
    ap.add_argument("--ladder-id", default="DRY", help="experiment id of the ladder's rows (the smoke step)")
    ap.add_argument("--no-ladder", action="store_true", help="the ladder ran in this launch already")
    ap.add_argument("--ladder-only", action="store_true")
    ap.add_argument("--phase-level", default="phase_eta_v1", help="the policy level of cells C, D, J and K2")
    ap.add_argument("--kv-cache-memory", type=int, default=0, help="GPU KV memory in bytes. Default: the L4's value "
                    "of the model")
    ap.add_argument("--cell-args", action="append", default=[], metavar="CELL=OPTIONS",
                    help="more harness options of one cell, as one string")
    ap.add_argument("--all-cells-args", default="", help="more harness options of every cell (not of the ladder), as "
                    "one string. {seed} becomes the seed, as for the fleet file of the seed")
    ap.add_argument("--skip-cells", default="", help="cells that do not run, with a comma between them")
    ap.add_argument("--aswap-probe-log", type=Path, help="output of benchmarks/swap_readback_probe.py on this host. "
                    "The K2 cells run only when it holds the line " + PROBE_LINE)
    ap.add_argument("--after-cell-cmd", default="", help="a command that runs after each row, with the rows file "
                    "as its last word (for example a copy of the file off the host)")
    ap.add_argument("--after-cell-timeout", type=float, default=120.0, help="time limit of that command in seconds")
    ap.add_argument("--end-by", default="", help="hard end time, as 2027-01-31T23:00:00. UTC when it has no "
                    "offset. No step and no cell starts whose slot would end after it, and a call that runs at "
                    "that time is ended")
    ap.add_argument("--slot-limit-factor", type=float, default=1.5, help="a call of the lane that runs longer than "
                    "its slot times this factor gets TERM, and its row says that it did not hold")
    ap.add_argument("--pathfinder", type=Path, default=Path("scripts/run_fc_colo_pathfinder.sh"))
    ap.add_argument("--working-set-tool", type=Path, default=Path("analysis/kv_working_set.py"))
    ap.add_argument("--results-dir", type=Path, default=Path("results/runs"))
    ap.add_argument("--raw-dir", type=Path, default=Path(os.environ.get("COPACK_RAW_DIR", "raw")).absolute())
    ap.add_argument("--drive-mount", default="/mnt/nvme", help="the lane's one drive, for the utilisation samples")
    args = ap.parse_args(argv)
    if args.kv_cache_memory <= 0:
        args.kv_cache_memory = MODELS.get(args.model, {}).get("kv_cache_memory", 0)
    pairs = {}
    for item in args.cell_args:
        cell, sep, options = item.partition("=")
        if not sep or cell not in CELLS:
            ap.error(f"--cell-args takes CELL=OPTIONS with a cell of {', '.join(CELLS)}; got '{item}'")
        pairs[cell] = options
    args.cell_args = pairs
    if args.end_by:
        try:
            end = dt.datetime.fromisoformat(args.end_by)
        except ValueError:
            ap.error(f"--end-by takes a time as 2027-01-31T23:00:00 or 2027-01-31T15:00:00-08:00; got '{args.end_by}'")
        # A time with no offset is UTC. A time with an offset is that moment, not its digits read as UTC.
        args.end_by = end.replace(tzinfo=dt.timezone.utc) if end.tzinfo is None else end.astimezone(dt.timezone.utc)
    else:
        args.end_by = None
    if args.slot_limit_factor < 1.0 or args.after_cell_timeout <= 0:
        ap.error("--slot-limit-factor is 1 or more, and --after-cell-timeout is above 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = parse_seeds(args.seeds)
    skipped = {c: "--skip-cells names it" for c in args.skip_cells.split(",") if c}
    for cell in skipped:
        if cell not in CELLS or cell == "J":
            print(f"--skip-cells: '{cell}' is no cell that can be left out ({', '.join(c for c in CELLS if c != 'J')})")
            return 2
    if args.harness == "replay":
        ready = [c for c in args.replay_ready.split(",") if c]
        for cell, why in REPLAY_LEFT_OUT.items():
            if cell not in ready:
                skipped.setdefault(cell, why)
    probe_yes = False
    if args.aswap_probe_log is not None:
        try:
            probe_yes = PROBE_LINE in args.aswap_probe_log.read_text(encoding="utf-8")
        except OSError:
            probe_yes = False
    if not probe_yes:
        for cell in ("K2", "K2_tight"):
            skipped.setdefault(cell, f"the probe's line {PROBE_LINE} was not shown on this host (--aswap-probe-log)")
    run = Run(args, seeds, skipped)
    made_up: list[dict] = []
    if args.made_up_rows is not None:
        if not args.dry_run:
            print("--made-up-rows is for a dry run only. A real run reads its own rows.")
            return 2
        with args.made_up_rows.open(newline="", encoding="utf-8") as f:
            made_up = list(csv.DictReader(f))

    # 1. Every check. Nothing is made, started, stopped or removed before the last one has passed.
    bad = own_checks(args, seeds, skipped)
    if args.dry_run:
        for line in bad:
            print(f"CHECK THAT A REAL RUN WOULD FAIL: {line}")
        if not args.ladder_only:
            try:  # the calls of a cell cannot be printed without the table's line of its fleet file
                for seed in seeds:
                    run.fleet(seed)
            except (OSError, ValueError) as exc:
                print(f"THE DRY RUN STOPS HERE: {exc}")
                return 1
        return dry_run(run, made_up)
    if not bad:
        bad = lane_checks(args, check_kinds(run))
    if bad:
        for line in bad:
            print(f"CHECK FAILED: {line}", file=sys.stderr)
        print("Nothing was made, started, stopped or removed.", file=sys.stderr)
        return 1
    for cell, why in sorted(skipped.items()):
        print(f"NOT RUN: cell {cell}: {why}")
    print("CHECKS OK: every check has passed.")
    for experiment_id in (args.experiment_id, args.ladder_id):
        (args.results_dir / experiment_id).mkdir(parents=True, exist_ok=True)

    # INT or TERM on this script: the lane gets one TERM, this script waits for the lane's
    # clean-up, the row of the call that was cut is written, and the run ends.
    def on_signal(signum, _frame) -> None:
        run.signal = signum

    old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        code = run_plan(run)
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
    # A rows file whose last copy failed gets one more try. Rows whose copy failed are no clean end.
    if not run.last_copies() and code == 0:
        code = 7
    return code


def run_plan(run: Run) -> int:
    """Parts 2 to 4 of a real run. Returns the exit code."""
    args = run.args
    try:
        # 2. The ladder.
        if not args.no_ladder:
            _, stopped = ramp(LADDER, run.ladder_step)
            if stopped is not None:
                print(f"LADDER: stopped at {stopped[0]}. No later step and no measured cell runs.")
                return 3
            print("LADDER: every step held its fleet.")
        if args.ladder_only:
            return 0
        # 3. Seed by seed, cell J first. 4. The trigger, after cell D of seeds 42 to 46.
        for seed in run.seeds:
            run.stop_if_signalled()
            if run.too_late(run.slot(seed, "J")):
                raise TimeoutError(f"the hard end time {args.end_by.isoformat()} leaves no slot for seed {seed}")
            run.seed(seed)
    except TimeoutError as exc:
        print(f"STOPPED: {exc}.")
        return 5
    except StopRun as exc:
        print(f"STOPPED: {exc}.")
        return exc.code
    if not any(p.name.startswith("one_host_e_colo_2_trigger") for p in run.rows_file.parent.iterdir()):
        if any(r["cell"] == "D" for r in run.rows):
            # Fewer than the five seeds: the answer rests on the seeds that ran, and it says how many.
            run.write_trigger()
        else:
            print("The trigger of E-COLO-2 was not computed: cell D did not run.")
    if run.seeds_without_budgets or not run.cells_held or run.cells_not_held:
        print(f"ONE HOST: ended with a fault. Seeds with no budgets: {run.seeds_without_budgets or 'none'}. "
              f"Runs of cells that held their fleet: {run.cells_held} of {run.cells_run}. Cells whose last run "
              f"did not hold: {', '.join(run.cells_not_held) or 'none'}. Rows: {run.rows_file}")
        return 4
    print(f"ONE HOST: done. Rows: {run.rows_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
