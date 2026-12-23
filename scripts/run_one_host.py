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

With --plan e1 the script runs the cells of E1 (returning agents) in place of
the ladder and E-COLO-1:
  1. Every check, as above.
  2. The 16-VM check: 16 live idle VMs in the group `sandboxes`. The kernel
     memory of one VM gives the floor (5,120 MiB over it), and the floor gives
     the five levels. --vm-kernel-mib gives a value measured earlier instead.
  3. Seed by seed, one repeat each: the cells of the repeat in its order, each
     once. The order of the groups is fixed; inside a group it is drawn from
     the seed. No cell runs a second time, three void cells in a row end the
     machine, and a cell starts only if it fits before the hard end.
  Every cell has the limit of 5,120 MiB, the CPU tier of 3 GiB and arrival
  order in the server's queue. The rows go to one_host_e1_rows_<stamp>.csv.
With --plan e1-smoke it runs L0, the smoke launch: the 16-VM check, the T4
check, a ladder of every set-up under a lowered limit, a ramp-only cell at the
top level, cell C0 and a cell with the gate on, each with its stop rule.
Exit code 3 of L0: a stop rule failed.
With --plan c8 it runs one launch of test C: the eight cells of one Latin square, each a call of the lane with
eight servers, one on each GPU, each with its own eviction rule, CPU tier and file-tier switch. The seed (2001,
2002, or 2003 for a replacement launch) draws the square and the run order. --plan c8-smoke runs the smoke: the
full layout once, a restart of it, and a scripted probe alone and beside seven busy servers (--smoke-calls runs
a part of these steps). A call is void when the kernel's count of OOM kills grew over it. Each call gets a
folder with c8_cell.json (c8_cell_void.json when it is void), and the rows go to one_host_c8_rows_<stamp>.csv.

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
import math
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2

# The GPU KV memory of the L4 for each model, in bytes, and what the model needs beside it
# (measured once on an L4, from the server's log: 14.46 GiB of weights and other memory,
# 0.53 GiB at the activation peak).
MODELS = {
    "Qwen/Qwen2.5-Coder-7B-Instruct": {"kv_cache_memory": 4305704714, "other_gib": 14.46 + 0.53},
    # E1's model on one T4, with the L4's KV memory. No run has loaded it, so what it needs beside
    # the KV memory is not known (None): the server's own start and its KV log line are the check.
    "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ": {"kv_cache_memory": 4305704714, "other_gib": None},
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
    # An E1 row counts a lost session's unsent calls (lost_turns) and the session (lost_sessions): a counted
    # loss is a result of the cell, not a gap in the sum. A row of the earlier design has neither column.
    lost_turns, lost_sessions = _int(row, "lost_turns") or 0, _int(row, "lost_sessions") or 0
    if planned is not None:
        done = _int(row, "completed_turns")
        if done is None or done + cut + lost_turns != planned:
            lost = f", {lost_turns} of lost sessions" if lost_turns else ""
            why.append(f"{row.get('completed_turns')} turns answered and {cut} cut at the horizon{lost}, of {planned} "
                       "planned")
    # The fleet harness verifies an agent's sandbox. An agent of a fleet file that has no tool has none.
    verified = _int(row, "verified_agents")
    if tool_agents is not None and (verified is None or verified + lost_sessions != tool_agents):
        why.append(f"{row.get('verified_agents')} agents verified of the {tool_agents} that have a tool"
                   + (f" ({lost_sessions} lost)" if lost_sessions else ""))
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
                                                              "COPACK_IO_GATE", "COPACK_HARNESS",
                                                              *E1_LANE_SWITCHES, *C8_LANE_SWITCHES)}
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
    bad = host_checks(args)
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
    return bad + run_checks(args)


def host_checks(args) -> list[str]:
    """The model, the host type and the lane script. Both plans make these checks first."""
    bad = []
    if args.packing and args.plan != "e1":  # also E-COLO-1, which would not read the option
        bad.append(f"--packing {args.packing} is an option of --plan e1 only: --plan e1-packing is plan C")
    model = MODELS.get(args.model)
    if model is None:
        bad.append(f"the model {args.model} has no GPU KV memory in this script (it knows: {', '.join(MODELS)})")
    if args.runtime == "firecracker":
        gpu_gib = KVM_GPU_HOSTS.get(args.instance_type)
        if gpu_gib is None:
            bad.append(f"the instance type '{args.instance_type}' is not a bare-metal GPU type that this script "
                       f"knows ({', '.join(KVM_GPU_HOSTS)}). Give --instance-type, or use --runtime mock")
        elif model is not None and model["other_gib"] is not None:
            need = model["other_gib"] + args.kv_cache_memory / GIB
            if need > gpu_gib:
                bad.append(f"one GPU of {args.instance_type} has {gpu_gib:g} GiB, and the model needs "
                           f"{need:.2f} GiB with the L4's KV memory: the server cannot hold it")
    if not args.pathfinder.is_file():
        bad.append(f"the lane script {args.pathfinder} is missing: run from the repository root")
    return bad


def run_checks(args) -> list[str]:
    """Rows of another run, the hard end time and the command after a row. Both plans make these checks last."""
    bad = []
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
        self.disk_stop = ""  # E1: why the lane's call must end for the drive array's free space, or ""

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
                elif self.disk_stop:
                    cut = self.disk_stop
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


# --- E1: returning agents. --plan e1 runs the cells of a repeat, --plan e1-smoke the smoke launch L0. ---
#
# The cells of E-COLO-1 above do not change. One repeat is one seed. Its cells: five lines at
# five levels and at a level where every session talks to the real server, the burst cells, the
# arms 4G and 4E, set-up 4 as coded, an A/A cell and a cell with padding that is unique for each
# agent. Every cell has the same sandbox limit, the same CPU tier and arrival order in the
# server's queue, and runs once. Before the first repeat the 16-VM check measures the kernel
# memory of one live idle VM, and the levels follow from it.

E1_LIMIT_MB = 5120  # memory.max of the group `sandboxes` in every cell of a repeat
E1_TIER_BYTES = 3 * GIB  # the server's CPU tier in every cell
E1_SERVER_SPARE_MB = 1024  # memory.max of `server`: its own memory at its start, plus the CPU tier, plus 1 GiB
E1_LEVEL_SHARES = (0.12, 0.25, 0.50, 0.75, 1.10)  # the levels, as shares of the floor
E1_ALL_REAL = 0.0  # the key of the level at which every session talks to the real server
E1_REAL_AGENTS = 48  # the sessions that talk to the real server; the stand-in answers all others
E1_CHECK_REAL_AGENTS = 0  # the 16-VM check: the stand-in answers every session


def answers_from(agents: int, real_agents) -> str:
    """Which server answered a call's sessions, for its row: `standin`, `real`, or `real_and_standin`.

    The first `real_agents` sessions of a fleet file talk to the real server and the stand-in answers the
    others. 0 real sessions is `standin`, and it is never read as "not written".
    """
    try:
        real = int(real_agents)
    except (TypeError, ValueError):
        return ""
    return "standin" if real <= 0 else "real" if agents <= real else "real_and_standin"
E1_LEVEL_STEP = 32  # a level is a multiple of 32 sessions
E1_LEVEL_CAP = 1792  # the top level never has more sessions
# The plan's prediction of the kernel memory of one live idle VM of E1's guest, in MiB: 3.22 MiB of
# the paper's guest, and the last-level page tables of 160 MiB more guest memory, two times. Only a
# dry run without --vm-kernel-mib uses it. A real run measures the value (the 16-VM check).
E1_PREDICTED_KERNEL_MIB = 3.22 + 2 * (160 * 1024 / 4) * 8 / MIB
E1_CHECK_VMS = 16
# The 16-VM check's slot (set, not measured): the guest image's build, the server's start, the warm-up and
# settle, the file, the clean-up and the discard all fall in it. The call may run 1.5 times as long.
E1_CHECK_SLOT_S = 900.0
# The second reading of the check: the first sample at least this long after the last command's end.
E1_AFTER_TOOLS_S = 5.0
# The parts of memory.stat of `sandboxes` that the check records at both readings, in KiB.
E1_KERNEL_PARTS = ("pagetables", "slab_unreclaimable", "slab_reclaimable", "kernel_stack")
# The reclaim counts of `sandboxes` that the check records at both readings when memory.stat has them
# (pages scanned and reclaimed since the group was made). A record only: no rule reads them. pswpout is the
# host's and does not see the reclaim of file pages; these two do, for the group alone.
E1_RECLAIM_COUNTS = ("pgscan", "pgsteal")
# The plan's upper bound of one VM's kernel memory: the last-level page tables of the whole
# guest that a session does not touch, (672 - 185) MiB of 4 KiB pages at 8 bytes, in the VM process and
# in KVM. Printed beside the measured value as its sensitivity; no level follows from it.
E1_GUEST_MB, E1_SESSION_MB = 672, 185
E1_UPPER_EXTRA_MIB = 2 * (E1_GUEST_MB - E1_SESSION_MB) * 256 * 8 / MIB
E1_CHECK_SEED = 42  # the check's fleet file is one file of seed 42, on every machine
# The check's harness sets the fleet's t0 when no park is under way, and waits at most so long for
# that. A set value, not a measured one.
E1_CHECK_SETTLE_CAP_S = 120
E1_OUTSIDE_GROWTH_MB = 256  # a cell in which memory outside the parent group grew by more is void
# The kernel's bookkeeping of a swap area, in bytes for each page of it. It is RAM of the swap lines
# outside every group, and it is kept out of the void check. shortcut: an estimate, not read from the
# kernel's source; read it from the host in the smoke launch (L0) and replace it then.
E1_SWAP_SLOT_BYTES = 3
E1_VOIDS_END_MACHINE = 3
E1_CELL_OVERHEAD_S = 210.0  # beside the horizon: 150 s for the server's start and the clean-up, 60 s to discard
E1_FAST_SAMPLE_S = 0.1  # the period of the two samplers
E1_BURST_SHARE = 0.50
E1_BURSTS = (8, 32)
E1_ARM_SHARES = (0.50, 0.75)
E1_ARM_BURST = 32
E1_WAKE_LIMIT_S = 120  # the harness's limit for one wake; a wake past it is a counted failure
E1_COMMAND_LIMIT_S = 90  # the harness's limit for one guest command; a command past it is a counted failure
# The longest wait of one merge at the gate over all of its chunks: a field of CoordinatorConfig
# (copack_agents/config.py), set in the overlay. 0, the default, is off: the merge waits at the gate
# before every chunk while a request waits for its first token.
E1_MERGE_BUDGET_KEY = "merge_gate_budget_ms"
E1_MERGE_BUDGET_MS = 250  # fixed before any run; not tuned on E1's rows
# The padding of the session's state that is unique for each agent: this variable, set to "unique" for
# the harness's process of that one cell and unset in every other cell. The sandbox runtime sends it
# to the guest, which pads its state with it.
E1_GUEST_PAD_ENV = "COPACK_E1_GUEST_PAD"
# L0, the smoke launch.
# L0's hard end, set and not measured. Its longest path is the one with the T4 check's fallback: the
# slots of the 16-VM check (15 min), both T4 cells (27), C0 (13.5), the gate cell (13.5), the ladder's
# nine cells and the tuned cell (10 x 11.5 = 115) and the ramp (8.5) are 192.5 min. With 35 min for the
# machine's start that is 227.5 min, and 240 leaves 12.5 min of room. Set-up 3O's ladder cell is L0's
# last cell (E1_SMOKE_LAST): an overrun past the 12.5 min loses that cell first, and a cell of L0's own
# (the ramp) only past 12.5 + 11.5 = 24 min.
E1_SMOKE_HARD_END_MIN = 240
E1_SMOKE_BOOT_MIN = 35
# Three values of E1 are set, not measured: this limit, the lateness of the T4 check below, and the
# 307,200 MiB of swap in the overlays of the swap lines (above 1,472 sessions of 185 MiB).
E1_SMOKE_LIMIT_MB = 1536  # the lowered limit of the ladder: 32 sessions of 185 MiB do not fit, so each set-up parks
E1_SMOKE_LADDER_SESSIONS = 32
E1_SMOKE_CYCLES = 2  # the ladder's stop rule: one session parked and woken at least this often
E1_SMOKE_SEND_LATE_P99_MS = 100.0  # the ramp-only cell's stop rule
E1_T4_LATE_P95_MS = 1000.0  # "one T4 serves 48 sessions": the p95 lateness of their tool commands
E1_T4_FALLBACK = 24
# The candidates of set-up 1's screen that can win it (swapdrive cannot). untuned is plain swap;
# no_winner is plain swap too, when the screen gave no valid winner, and the rows name it so.
E1_TUNED = ("untuned", "no_winner", "zswap", "zswap_cap", "memhigh", "zswap_memhigh", "noreadahead",
            "swappiness100", "ksm", "nomglru", "all8")
# The candidates of the screen (L1), spelled as analysis/tuned_screen.py spells them (SCREEN): untuned
# swap, the settings that can win, and swapdrive, which is in the screen for the record only.
E1_SCREEN = ("untuned", "zswap", "zswap_cap", "memhigh", "zswap_memhigh", "noreadahead", "swappiness100", "ksm",
             "nomglru", "all8", "swapdrive")
E1_SCREEN_SHARE = 0.50  # the screen's one level
E1_SMOKE_SOFT_LIMIT = "memhigh"  # the setting of L0's tuned cell: a soft limit (memory.high) and nothing else
# The headline measure, as analysis/e1_returns.py reads it (the entry `returns` of analysis/contrasts.json):
# a step's first command after an idle time of 30 s or more; a command that failed, or that had no exit
# status 60 s after its fixed time, counts as 60 s.
E1_AFTER_IDLE_MS = 30000.0
E1_COMMAND_COUNTS_AS_MS = 60000.0
# The kernel values of a cgroup that a tuned setting writes, with their value in a fresh cgroup. The
# values of the host come from the cell's journal (benchmarks/host_tuning.py), as was_<knob> columns.
E1_CGROUP_KNOB_DEFAULTS = {"memory_high": "max", "zswap_max": "max"}


def screen_kernel_values(row: dict) -> int:
    """How many kernel values a screen candidate changed on the host, for the screen's rule of choice.

    Each value after the set-up (the row's tuned_<knob> column) against its
    value before: the journal's for a value of the host (was_<knob>), a fresh
    cgroup's for a value of the cgroup. Plus 1 when the process flag for KSM
    was set (tuned_ksm_merge 1). Untuned swap changes none.
    """
    if row.get("name") == "untuned":
        return 0
    before = {k[len("was_"):]: str(v).strip() for k, v in row.items() if k.startswith("was_")}
    before = {**E1_CGROUP_KNOB_DEFAULTS, **before}
    count = 0
    for knob, was in before.items():
        after = str(row.get(f"tuned_{knob}") or "").strip()
        if after and after != was:
            count += 1
    return count + (1 if str(row.get("tuned_ksm_merge") or "").strip() == "1" else 0)


# The tree's own rule of choice for the tuned screen. A real run chooses with this file and no other.
TREE_SCREEN_TOOL = Path(__file__).resolve().parents[1] / "analysis" / "tuned_screen.py"


def screen_name_of(overlay: dict) -> str:
    """The name that a cell's row carries for the tuned screen, spelled as the screen's rule takes it.

    The setting's own name (benchmarks/host_tuning.py), never the mode's or
    the overlay file's: `untuned` for plain swap, the overlay's tuned_setting
    for tuned swap, and "" for a cell that is no candidate of the screen.
    """
    mode = overlay.get("sandbox_mode")
    if mode == "swap_plain":
        return "untuned"
    return str(overlay.get("tuned_setting") or "") if mode == "swap_tuned" else ""


def screen_rows(path: Path) -> list[dict]:
    """The screen's rows for choose(): name, failed_share, p95_ms and kernel_values.

    A row whose kernel_values is empty gets the count of screen_kernel_values.
    """
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        kv = str(r.get("kernel_values") or "").strip()
        out.append({"name": r["name"], "failed_share": r["failed_share"], "p95_ms": r["p95_ms"],
                    "kernel_values": int(kv) if kv else screen_kernel_values(r),
                    # What the four values rest on, as the screen wrote them ("" in a file that has no such column).
                    "run_tag": str(r.get("run_tag") or ""), "void": str(r.get("void") or "").strip(),
                    "offered": str(r.get("offered") or "").strip()})
    return out


# A candidate's p95 needs this many offered commands, as the analysis's screen needs (least_for_a_p95).
E1_SCREEN_LEAST = 59
# The run tag of a screen cell, as E1Run.tag() writes it: oh_<stamp>_s<seed>_e1_<order>_1_screen_n<level>.
SCREEN_TAG = re.compile(r"oh_([0-9]{8}T[0-9]{6}Z)_s([0-9]+)_e1_([0-9]{2})_1_screen_n([0-9]+)")


def screen_tag_problems(rows: list[dict]) -> list[str]:
    """Rows that this tree's screen plan did not write, each with why. [] when every row is the plan's.

    A row's run tag must have the form of a screen cell. The parts that differ from launch to launch (the
    stamp, and the level, which follows from the launch's own 16-VM check) must be one in all rows. The
    seed must be one, and each candidate's place in the order must be the one that e1_screen_plan gives
    it for that seed.
    """
    bad, parts = [], []
    for r in rows:
        m = SCREEN_TAG.fullmatch(r.get("run_tag") or "")
        if not m:
            bad.append(f"{r['name']}: the run tag '{r.get('run_tag') or ''}' is no tag of a screen cell of this tree")
            continue
        parts.append((r["name"], m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    for what, at in (("stamp", 1), ("seed", 2), ("level", 4)):
        seen = sorted({p[at] for p in parts}, key=str)
        if len(seen) > 1:
            bad.append(f"the rows name {len(seen)} values of the {what}: {', '.join(map(str, seen))}; one screen has one")
    for name, _stamp, seed, order, level in parts:
        plan = {c["tuned"]: c["order"] for c in e1_screen_plan(seed, {E1_SCREEN_SHARE: level})}
        if plan.get(name) != order:
            bad.append(f"{name}: the run tag has place {order:02d}; the screen plan of seed {seed} gives it place "
                       f"{plan.get(name, 0):02d}")
    return bad


def screen_choice(rows: list[dict], tool) -> dict:
    """The screen's choice from its rows, as the analysis would make it from the screen's cell files.

    The analysis reads no void cell (its file is cell_void.json), so a void row is not a candidate. It
    makes no choice when a candidate that it reads has fewer than 59 offered commands. The rule of choice
    is the tree's choose(). Returns the choice (or None with why_not), the screen's names that have no
    row, the void names, and the rows that this tree's screen plan did not write.
    """
    names = [r["name"] for r in rows]
    void = [r["name"] for r in rows if r.get("void") == "1"]
    valid = [r for r in rows if r.get("void") != "1"]
    out = {"choice": None, "why_not": "", "missing": [n for n in E1_SCREEN if n not in names], "void": void,
           "foreign": screen_tag_problems(rows)}
    # A row with no count of offered commands is refused as one with too few is: a rows file of an older
    # screen (another headline rule) has none, and the floor cannot be checked without it.
    few = [f"{r['name']} ({r.get('offered') or 'no count'})" for r in valid
           if not r.get("offered") or int(float(r["offered"])) < E1_SCREEN_LEAST]
    if few:
        out["why_not"] = (f"fewer than {E1_SCREEN_LEAST} offered commands, or no count of them, for {', '.join(few)}: "
                          "the analysis makes no choice")
        return out
    try:
        out["choice"] = tool.choose([{k: r[k] for k in ("name", "failed_share", "p95_ms", "kernel_values")} for r in valid])
    except ValueError as exc:
        out["why_not"] = str(exc)
    return out


def load_tool(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # a dataclass of the module looks its module up by name
    spec.loader.exec_module(module)
    return module


# The set-ups. Every one runs the fleet harness in mode delta with arrival order (fcfs) in the
# server's queue: the deadline key is off. "overlay" is the file scripts/one_host/overlay_<name>.json.
E1_SETUPS = {
    "1": {"label": "tuned swap, stock server", "overlay": "e1_swap_tuned_{tuned}", "evict": "lru", "gate": 0},
    # The stock snapshot's overlay is the sandbox runtime's own file, scripts/one_host/snap_full.json.
    "2": {"label": "stock snapshot, exit, restore", "overlay_file": "snap_full.json", "evict": "lru", "gate": 0},
    "3": {"label": "CoPack, coordination off", "overlay": "e1_copack", "evict": "lru", "gate": 0},
    "4": {"label": f"CoPack, coordination on, merge wait budget {E1_MERGE_BUDGET_MS} ms",
          "overlay": "e1_copack_budget", "evict": "phase", "gate": 1},
    "5": {"label": "swap that follows the phase", "overlay": "e1_swap_agent", "evict": "lru", "gate": 0},
    "4C": {"label": "set-up 4 as coded, no merge wait budget", "overlay": "e1_copack", "evict": "phase", "gate": 1},
    "3A": {"label": "A/A: set-up 3 a second time", "overlay": "e1_copack", "evict": "lru", "gate": 0},
    "3U": {"label": "set-up 3, padding unique for each agent", "overlay": "e1_copack", "evict": "lru", "gate": 0,
           "env": {E1_GUEST_PAD_ENV: "unique"}},
    "4G": {"label": f"arm 4G, the gate only, merge wait budget {E1_MERGE_BUDGET_MS} ms",
           "overlay": "e1_copack_budget", "evict": "lru", "gate": 1},
    "4E": {"label": "arm 4E, the eviction order only", "overlay": "e1_copack", "evict": "phase", "gate": 0},
    # Set-up 3 with the reaper's simple order: it parks the VM with the longest time since its last use.
    "3O": {"label": "set-up 3, the reaper parks the oldest idle VM", "overlay": "e1_copack_oldest", "evict": "lru",
           "gate": 0},
}
# The 16-VM check runs as the swap lines do: plain swap with the File backend (the key is refused
# under dram), and 16 sessions that fit the limit, so no VM is swapped or parked.
E1_CHECK_SETUP = {"label": "the 16-VM check: live idle VMs", "overlay": "e1_vm16", "evict": "lru", "gate": 0}
E1_T4_SETUP = {"label": "the T4 check: every session on the real server, no sandbox pressure",
               "overlay": "e1_t4", "evict": "lru", "gate": 0}
E1_LINES = ("1", "2", "3", "4", "5")
E1_ARMS = ("4G", "4E")
E1_FREEZE_SETUPS = ("2", "3", "4", "4C", "3A", "3U", "4G", "4E", "3O")  # the set-ups that park a VM on the drive
E1_SMOKE_LADDER = ("1", "2", "3", "4", "4C", "5", "4G", "4E", "3O")
# The ladder's cells that run after every other cell of L0, the ramp too: a slow L0 that meets its hard
# end loses them first. Set-up 3O is not one of L0's own stop rules.
E1_SMOKE_LAST = ("3O",)
# The packing cells. Each is a plan option, so that a choice among them changes no code:
#   --plan e1 alone: the repeat as before.
#   --plan e1 --packing b2: the lines with set-up 3O at the five levels and in the bursts, the fixed levels
#     below for set-ups 3, 4 and 3O, and no arms.
#   --plan e1-packing (C): one run of the set-ups E1_PACKING_C_SETUPS at the counts E1_PACKING_C_LEVELS.
# A fixed level is a count of sessions, not a share of the floor. Set-up 2 is not in them: at 672 MiB a
# snapshot, 1,792 sessions or more need more than the drive's 1,676 GiB.
# C's counts are set, not measured. They lie around the counts at which mock replays of set-up 3 began
# to lose sessions: between 160 and 320 with sessions of 185 MiB, between 320 and 672 with 45.8 MiB. The
# mock did not show that they straddle a real host's boundary. C has fleet files of seed 42 only: it is
# one run, and another seed is refused at the start.
E1_PACKING_LINES = (*E1_LINES, "3O")
E1_PACKING_SETUPS = ("3", "4", "3O")
E1_PACKING_LEVELS = (2048, 2496)
E1_PACKING_C_SETUPS = ("1", "3", "3O", "4")
E1_PACKING_C_LEVELS = (128, 256, 384, 512)
E1_PACKINGS = ("b2",)
E1_USD_AN_HOUR = 7.824  # the host's price, for the dry run's cost of the cells
# The experiment name of a cell's fleet file in the table of built files, by the kind of cell.
E1_KIND_EXPERIMENT = {"main": "E1", "burst8": "E1-burst8", "burst32": "E1-burst32", "t4": "E1-T4", "ladder": "E1-LADDER",
                      "ramp": "E1-RAMP", "c0": "E1-C0", "screen": "E1", "vm16": "E1-VM16"}
# The kind of a cell as the analysis names it (analysis/e1_returns.py, KINDS), with its tag. A cell of
# another kind (the checks, the ladder, the ramp) is no cell of the analysis and gets no cell file.
E1_ANALYSIS_KIND = {"main": ("main", ""), "burst8": ("burst", ""), "burst32": ("burst", ""),
                    "screen": ("screen", ""), "c0": ("precondition", "C0")}
E1_CELL_SCHEMA = "copack-e1-cell/1"
# The files of a cell's folder, by their key in the cell file's `files`. The harness's result row,
# its command and request rows, its park records, the coordinator's freeze records (the fleet harness
# writes none, so the key is null), and the two samplers.
# The names are those that analysis/e1_returns.py looks for (its TAKEN), so that its
# reader finds each file also before it reads `files`. The samplers' columns keep their own names.
E1_CELL_FILES = {"row": "messy_real_world_stress.csv", "commands": "commands.csv", "requests": "requests.csv",
                 "parks": "parks.jsonl", "freezes": "density-freezes.jsonl", "samplers": "samples.csv"}
# The per-cell values of the run script's row that the cell file copies (null for a value that the cell has not).
E1_CELL_VALUES = ("zswap_ratio", "ksm_pages_sharing", "ksm_pages_shared", "drive_written_mb",
                  "gate_closed_share_pct", "gate_longest_closed_ms", "gate_yields", "pager_yields")
# The screen's rows: the four columns that --tuned-screen reads, then what they rest on.
E1_SCREEN_COLUMNS = ("name", "failed_share", "p95_ms", "kernel_values", "offered", "failed", "void", "run_tag")
# Switches of the lane that only E1's cells set. No cell of E-COLO-1 inherits them from the shell.
# Every one is taken out of the shell's environment before a call of the lane, so that a value of
# the shell cannot change a cell: an E1 cell gets the script's own values, or the lane's defaults.
E1_LANE_SWITCHES = ("COPACK_E1", "COPACK_SERVER_MAX_MB", "COPACK_REAL_AGENTS", E1_GUEST_PAD_ENV, "COPACK_DISCARD",
                    "COPACK_DROP_CACHE_FILES", "COPACK_STANDIN_PORT", "COPACK_E1_BUILD_GUEST", "COPACK_KV_GC")
# The disk rule of E1. The harness's collector of KV files deletes the oldest KV files when the drive
# array is over 70% full, so it would act in some set-ups and not in others: it is off in every E1 cell
# (COPACK_KV_GC), and the row says what ran. In its place a cell starts only when the array keeps
# --disk-min-free-pct free after what the cell adds at most, and a reading below that during the cell
# ends it. Both are void cells, not results of the set-up.
E1_KV_GC = "off"
E1_DISK_MIN_FREE_PCT = 5.0
# What a cell adds at most. Upper estimates, each an option: a stock snapshot is one memory file of the
# whole guest for each session (set-up 2), a freeze delta is at most a session's memory, and the KV
# folder grows by at most this rate for each real session over the fleet file's horizon (5.32 GiB in
# 1,200 s). A swap set-up adds no file: its swap file exists before the cell.
E1_DISK_SNAPSHOT_MIB = float(E1_GUEST_MB)
E1_DISK_DELTA_MIB = float(E1_SESSION_MB)
E1_DISK_KV_MIB_S = 4.54
E1_SNAPSHOT_SETUPS = ("2",)
# The disk columns of an E1 row: what the run script asked of the collector, what the harness's row
# says of it and of the drive (copied), the reading before the cell and what the cell adds at most,
# the share that would stay free, the lowest reading during the cell, and the options' values.
E1_HARNESS_DISK = ("kv_gc_on", "kv_gc_files_deleted", "nvme_used_pct")
# The harness's counts of the sessions whose thread ended with an error that is not a counted loss (copied),
# by the session's server. Such a session's later commands have no row, and the analysis counts a command
# with no row as failed. So a cell with stand-in sessions is void when a stand-in session ended that way:
# the stand-in died, refused, broke a stream, sent no token or stalled, or the harness failed. The reason
# reads the count, not the row's end cause, which an OOM kill or a ttft_limit of any session comes before.
E1_SESSION_ERRORS = ("session_errors_standin", "session_errors_real")
E1_DISK_COLUMNS = ("kv_gc_asked", *E1_HARNESS_DISK, "disk_total_mb", "disk_free_before_mb", "disk_adds_parked_mb",
                   "disk_adds_kv_mb", "disk_free_after_pct", "disk_free_low_pct", "disk_readings",
                   "disk_read_failures", "disk_min_free_pct", "disk_snapshot_mib", "disk_delta_mib", "disk_kv_mib_s")
# The harness's own counts and readings that an E1 row copies: the counted failures, and the open-file
# limits that the harness process read for itself (the lane's reading from /proc is `open_files`).
E1_HARNESS_COUNTS = ("lost_sessions", "lost_turns", "failed_commands", "wake_timeouts", "command_timeouts",
                     "nofile_soft", "nofile_hard")
E1_HARNESS_TUNED = ("tuned_setting", "tuned_applied", "tuned_memory_high")
# The experiment ids of E1. The harness takes an id only in the form of copack_agents/provenance.py:
# DRY, OLD, or E, two digits and an optional small letter. Each plan has one id.
E1_EXPERIMENT_IDS = {"e1": "E61", "e1-smoke": "E61s", "e1-screen": "E61t", "e1-packing": "E61p"}
E1_PLANS = ("e1", "e1-smoke", "e1-screen", "e1-packing")
EXPERIMENT_ID_FORM = r"DRY|OLD|E[0-9][0-9][a-z]?"
# The clock columns that L0 needs in the harness's two files, beside each row's own stamps.
E1_CLOCK_COLUMNS = {"commands.csv": ("sched_s", "arrival_s", "start_s", "end_s"),
                    "requests.csv": ("submit_s", "ttft_ms", "end_s")}
# The soft limit of open files of the harness and the stand-in in every cell, the paper's setting. Each
# VM inherits it, and Firecracker sizes its descriptor table from it, so a higher limit raises the
# kernel memory of every VM: never more.
E1_OPEN_FILES = 65536
E1_COLUMNS = (
    "e1_order", "e1_group", "e1_setup", "e1_label", "e1_level_share", "e1_level", "e1_kind", "e1_limit_mb",
    "e1_real_agents", "e1_guest_pad", "screen_name", "e1_precondition_cell", "vm_kernel_mib", "floor_vms", "server_max_mb", "void",
    "void_because", "memory_samples", "outside_first_mb", "outside_peak_mb", "outside_growth_mb",
    "swap_bookkeeping_mb", "sb_stat_kernel_peak_mb", "sb_anon_peak_mb", "sb_file_peak_mb", "zswap_ratio",
    "zswapped_peak_mb", "ksm_pages_sharing", "ksm_pages_shared", "drive_written_mb", "between_s",
    "memstat_file", "fast_samples", "fast_gap_max_ms", "pswpout_delta", "server_read_kb_delta", "fast_file",
    "standin_exit_code", "guest_image", "open_files", "tuned_chosen_by", "outside_cache_growth_mb",
    "outside_rest_growth_mb", "kernel_reading", "run_id",
    # What the harness's row says of a tuned cell (copied), the screen's values of a screen cell, and
    # the cell's folder with its cell file for the analysis.
    *E1_HARNESS_TUNED, "screen_offered", "screen_failed_share", "screen_p95_ms", "kernel_values", "cell_dir",
    # Which server answered the call's sessions: standin, real, or real_and_standin.
    "answers_from",
    # The counted failures of the harness's row (copied): a loss is a result of the cell, never a void.
    *E1_HARNESS_COUNTS,
    # The disk rule: the collector's state, the drive's use, and the free space before and during the cell.
    *E1_DISK_COLUMNS,
    # The sessions whose thread ended with an error that is not a counted loss, by their server (copied).
    *E1_SESSION_ERRORS,
)
E1_ROW_COLUMNS = (*ROW_COLUMNS, *E1_COLUMNS)


def e1_levels(kernel_mib: float) -> dict[float, int]:
    """The levels from the kernel memory of one live idle VM, by the plan's rule.

    The floor is the limit over that memory (Section II). Each level is its
    share of the floor, to a multiple of 32, and at most 1,792 sessions. The
    level at which every session is real has 48. A level of the floor at or
    below 48 sessions, or two equal levels, is refused.
    """
    if not kernel_mib > 0:
        raise ValueError(f"the kernel memory of one VM must be above 0 MiB, got {kernel_mib}")
    floor = E1_LIMIT_MB / kernel_mib
    levels = {s: min(E1_LEVEL_CAP, int(round(s * floor / E1_LEVEL_STEP)) * E1_LEVEL_STEP) for s in E1_LEVEL_SHARES}
    got = list(levels.values())
    if got[0] <= E1_REAL_AGENTS or len(set(got)) != len(got):
        raise ValueError(f"{kernel_mib:g} MiB for each VM gives a floor of {floor:.0f} VMs and the levels {got}: "
                         f"the lowest must be above {E1_REAL_AGENTS} sessions, and no two equal")
    return {E1_ALL_REAL: E1_REAL_AGENTS, **levels}


def share_label(share: float | None) -> str:
    if share is None:
        return "no level"
    if share == E1_ALL_REAL:
        return f"all {E1_REAL_AGENTS} sessions on the real server"
    return f"{share:.2f} of the floor"


def e1_groups(packing: str | None = None) -> list[tuple[str, list[tuple]]]:
    """The groups of a repeat in the order of the run, each with its cells as (set-up, share, kind).

    Levels 0.50, 0.25, 0.75 and 0.12, then the burst cells, the level 1.10,
    the level with every session real, and the arms. A machine that is cut
    early loses the arms first and the all-real level second. The level 0.50
    also has set-up 4 as coded, the A/A cell and the cell with unique padding.

    With packing "b2" the lines have set-up 3O too, the fixed levels of
    E1_PACKING_LEVELS follow the level 1.10 for set-ups 3, 4 and 3O, and there
    are no arms. A cell of a fixed level is (set-up, None, kind, sessions).
    """
    lines = E1_PACKING_LINES if packing == "b2" else E1_LINES

    def main(share: float, setups=lines) -> list[tuple[str, float, str]]:
        return [(s, share, "main") for s in setups]

    groups = [
        ("level 0.50", main(0.50) + main(0.50, ("4C", "3A", "3U"))),
        ("level 0.25", main(0.25)), ("level 0.75", main(0.75)), ("level 0.12", main(0.12)),
        ("bursts", [(s, E1_BURST_SHARE, f"burst{b}") for b in E1_BURSTS for s in lines]),
        ("level 1.10", main(1.10)),
    ]
    if packing == "b2":
        groups += [(f"level n{n}", [(s, None, "main", n) for s in E1_PACKING_SETUPS]) for n in E1_PACKING_LEVELS]
    groups.append(("all real", main(E1_ALL_REAL, ("1", "2", "3", "4"))))
    if packing != "b2":
        groups.append(("arms", [(a, x, "main") for x in E1_ARM_SHARES for a in E1_ARMS]
                       + [(a, E1_BURST_SHARE, f"burst{E1_ARM_BURST}") for a in E1_ARMS]))
    return groups


def e1_packing_groups() -> list[tuple[str, list[tuple]]]:
    """Plan C (--plan e1-packing): one group for each count of E1_PACKING_C_LEVELS, lowest first."""
    return [(f"level n{n}", [(s, None, "main", n) for s in E1_PACKING_C_SETUPS]) for n in E1_PACKING_C_LEVELS]


def e1_plan(seed: int, levels: dict[float, int], packing: str | None = None,
            groups: list[tuple[str, list[tuple]]] | None = None) -> list[dict]:
    """Every cell of one repeat, in the order of the run.

    Inside each group the order is random, drawn from the repeat's seed: one
    random.Random(seed) shuffles the groups in turn. The same seed gives the
    same order. A cell that a cut leaves out keeps its place, so the order of
    the others does not depend on the cuts. A cell of a fixed level has the
    share None and its own count.
    """
    rng = random.Random(seed)
    cells = []
    for group, items in (e1_groups(packing) if groups is None else groups):
        items = list(items)
        rng.shuffle(items)
        for setup, share, kind, *fixed in items:
            cells.append({"order": len(cells) + 1, "group": group, "setup": setup, "share": share,
                          "level": fixed[0] if fixed else levels[share], "kind": kind, "seed": seed})
    return cells


def level_name(cell: dict) -> str:
    """The level of a cell as the cell file names it: real, the share as 0.50, or a fixed count as n2048."""
    if cell["share"] is None:
        return f"n{cell['level']}"
    return "real" if cell["share"] == E1_ALL_REAL else f"{cell['share']:.2f}"


def e1_smoke_plan(seed: int, levels: dict[float, int], ladder_limit_mb: int) -> list[dict]:
    """The cells of L0 after the 16-VM check, in their order.

    The T4 check (every session on the real server, no sandbox pressure), cell
    C0 (set-up 3 at the level 0.50 with bursts) and set-up 4 with the gate on,
    on C0's file, then the ladder of every set-up under a lowered limit, the
    tuned cell under a soft limit, and a ramp-only cell at the top level. The
    ladder cells of E1_SMOKE_LAST (set-up 3O) run after all of these.
    """
    top = levels[E1_LEVEL_SHARES[-1]]
    items = [("T4 check", "T4", E1_ALL_REAL, E1_REAL_AGENTS, "t4", {"limit_mb": J_CAP_MB})]
    # C0 and the gate cell right after the T4 check (its fallback, when it runs, comes right after it): a slow
    # L0 that meets its hard end loses the ladder's last cells and the ramp, not the cell that the decision
    # rule reads. The plan lists L0's parts and gives no order among them.
    items += [("C0", "3", E1_BURST_SHARE, levels[E1_BURST_SHARE], "c0", {"precondition": 1}),
              ("gate under load", "4", E1_BURST_SHARE, levels[E1_BURST_SHARE], "c0", {})]
    ladder = [("ladder", s, None, E1_SMOKE_LADDER_SESSIONS, "ladder", {"limit_mb": ladder_limit_mb})
              for s in E1_SMOKE_LADDER]
    items += [item for item in ladder if item[1] not in E1_SMOKE_LAST]
    # The one tuned cell under a soft limit: set-up 1 with memory.high, on the ladder's file and limit.
    items += [("tuned, soft limit", "1", None, E1_SMOKE_LADDER_SESSIONS, "ladder",
               {"limit_mb": ladder_limit_mb, "tuned": E1_SMOKE_SOFT_LIMIT})]
    items += [("ramp only", "3", E1_LEVEL_SHARES[-1], top, "ramp", {})]
    items += [item for item in ladder if item[1] in E1_SMOKE_LAST]
    return [dict({"order": i + 1, "group": g, "setup": s, "share": x, "level": n, "kind": k, "seed": seed}, **more)
            for i, (g, s, x, n, k, more) in enumerate(items)]


def e1_screen_plan(seed: int, levels: dict[float, int]) -> list[dict]:
    """The cells of L1, the screen of set-up 1: one cell for each candidate, at the level 0.50.

    Untuned swap runs first, so that the screen has its row whatever ends the
    machine early. Then the candidates that can win, in an order drawn from
    the seed. `swapdrive` runs last: it is in the screen for the record only.
    """
    middle = [name for name in E1_SCREEN[1:] if name != "swapdrive"]
    random.Random(seed).shuffle(middle)
    return [{"order": i + 1, "group": "screen", "setup": "1", "share": E1_SCREEN_SHARE,
             "level": levels[E1_SCREEN_SHARE], "kind": "screen", "seed": seed, "tuned": name}
            for i, name in enumerate([E1_SCREEN[0], *middle, "swapdrive"])]


def e1_order_text(cells: list[dict]) -> str:
    """One line of a repeat's order: place, set-up, level and the kind of a cell that is not a main cell.

    A cell that names its own setting of set-up 1 (the screen, L0's tuned cell) shows it in brackets.
    """
    return " ".join(f"{c['order']:02d}:{c['setup']}" + (f"[{c['tuned']}]" if c.get("tuned") else "") + f"@{c['level']}"
                    + ("" if c["kind"] == "main" else f"/{c['kind']}") for c in cells)


def e1_cut(cell: dict, skip_setups: dict, skip_shares: set) -> str:
    """Why a cell of the plan does not run on this machine, or ""."""
    if cell["setup"] in skip_setups:
        return skip_setups[cell["setup"]]
    if cell["share"] is None:  # a fixed count, by its name n<count>
        return f"--skip-levels names the fixed level {level_name(cell)}" if level_name(cell) in skip_shares else ""
    if cell["share"] in skip_shares:
        return f"--skip-levels names the level {cell['share']:.2f} of the floor"
    return ""


def e1_fixed_levels(args) -> tuple[int, ...]:
    """The fixed counts of the plan: C's, B2's, or none."""
    if args.plan == "e1-packing":
        return E1_PACKING_C_LEVELS
    return E1_PACKING_LEVELS if args.plan == "e1" and args.packing == "b2" else ()


def e1_skip_levels(args) -> tuple[set, list[str]]:
    """What --skip-levels names, and the values that name no level.

    A share of the floor as a number (0.50), or a fixed count of the plan as
    n<count> (n2048). The set holds a share as a float and a fixed count by
    its name.
    """
    fixed = [f"n{n}" for n in e1_fixed_levels(args)]
    names, bad = set(), []
    for text in (x.strip() for x in args.skip_levels.split(",")):
        if not text:
            continue
        if text in fixed:
            names.add(text)
            continue
        try:
            share = float(text)
        except ValueError:
            share = None
        if share in E1_LEVEL_SHARES:
            names.add(share)
        else:
            bad.append(f"--skip-levels: {text} is no level of E1 ({', '.join(f'{s:.2f}' for s in E1_LEVEL_SHARES)})"
                       + (f" and no fixed level of this plan ({', '.join(fixed)})" if fixed else
                          "; a fixed level, as n2048, is a level of --packing b2 and of --plan e1-packing only"))
    return names, bad


def server_max_mb(own_mb: float) -> int:
    """memory.max of the group `server`: its own memory at its start, plus the CPU tier, plus 1 GiB."""
    return int(own_mb + E1_TIER_BYTES / MIB + E1_SERVER_SPARE_MB + 0.999)


# The RAM rule. Three children of the parent group: `sandboxes`, `server` and `driver` (the harness
# and the stand-in). Each cell records memory.stat of the parent, of the children and of the root.
# A cell in which the memory outside the parent grew by more than 256 MiB is void. The kernel's
# bookkeeping of a swap area is recorded and kept out of that growth.


def read_cgroup_memory(path: Path) -> dict | None:
    """memory.current and memory.stat of one cgroup, in bytes. None when neither file can be read."""
    try:
        current = int(Path(path, "memory.current").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        current = None  # the root group has no memory.current
    try:
        stat = {}
        for line in Path(path, "memory.stat").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                stat[parts[0]] = int(parts[1])
    except OSError:
        stat = None
    if current is None and stat is None:
        return None
    return {"current": current, "stat": stat}


# What this script writes to a file follows the repository's rule for numbers (copack_agents/leak_check.py):
# a clock stamp is a number of ms with at most 6 decimal places under a name that ends in _mono_ms, a
# size is a whole number of KiB or a decimal of MiB, and a decimal has at most 6 places. A stamp in ns
# or a size in bytes can have exactly 12 digits, and the rule reads such a number as an account number.


def mono_ms(ns: int) -> float:
    """A CLOCK_MONOTONIC stamp in ns as ms with at most 6 decimal places.

    round(ms * 1000000) gives the ns back while the host is up less than 26
    days: above that a float of ms no longer holds every ns.
    """
    return round(ns / 1000000, 6)


# The lines of memory.stat that are sizes in bytes. Every other line is a count of events.
MEMSTAT_SIZES = (
    "anon", "file", "kernel", "kernel_stack", "pagetables", "sec_pagetables", "percpu", "sock", "vmalloc", "shmem",
    "zswap", "zswapped", "file_mapped", "file_dirty", "file_writeback", "swapcached", "anon_thp", "file_thp",
    "shmem_thp", "inactive_anon", "active_anon", "inactive_file", "active_file", "unevictable", "slab_reclaimable",
    "slab_unreclaimable", "slab",
)


def memstat_for_disk(memstat: dict) -> dict:
    """The first and the last memory.stat of each group, as the file holds them.

    Sizes are whole KiB. The counts of events stay counts. The parent and its
    children are new in each cell, so their counts start at 0. The root's
    counts run since the boot and are left out: /proc/vmstat has them.
    """
    out: dict = {}
    for when, groups in memstat.items():
        out[when] = {}
        for name, value in groups.items():
            stat = value.get("stat") or {}
            entry = {"current_kb": None if value.get("current") is None else value["current"] // 1024,
                     "sizes_kb": {k: v // 1024 for k, v in stat.items() if k in MEMSTAT_SIZES}}
            if name != "root":
                entry["counts"] = {k: v for k, v in stat.items() if k not in MEMSTAT_SIZES}
            out[when][name] = entry
    return out


# The parts of a group's kernel memory, for a kernel whose memory.stat has no line `kernel`.
KERNEL_STAT_PARTS = ("kernel_stack", "pagetables", "sec_pagetables", "percpu", "slab", "sock", "vmalloc")


def stat_kernel(stat: dict | None) -> int | None:
    if not stat:
        return None
    if "kernel" in stat:
        return stat["kernel"]
    parts = [stat[k] for k in KERNEL_STAT_PARTS if k in stat]
    return sum(parts) if parts else None


def host_meminfo(proc_root: Path) -> dict[str, int]:
    """/proc/meminfo in bytes. {} when it cannot be read."""
    info = {}
    try:
        for line in Path(proc_root, "meminfo").read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            words = rest.split()
            if words and words[0].isdigit():
                info[key.strip()] = int(words[0]) * (1024 if len(words) > 1 else 1)
    except OSError:
        return {}
    return info


def swap_bookkeeping_bytes(info: dict[str, int]) -> int:
    return info.get("SwapTotal", 0) // 4096 * E1_SWAP_SLOT_BYTES


def written_bytes_reader(mount: str, diskstats: str = "/proc/diskstats"):
    """A function that reads the bytes written to the device under `mount`, or None."""
    try:
        dev = os.stat(mount).st_dev
    except OSError:
        return None
    want = (str(os.major(dev)), str(os.minor(dev)))

    def read() -> int | None:
        try:
            with open(diskstats, encoding="utf-8") as f:
                for line in f:
                    p = line.split()
                    if len(p) >= 14 and (p[0], p[1]) == want:
                        return int(p[9]) * 512  # sectors written
        except (OSError, ValueError):
            pass
        return None

    return read if read() is not None else None


def read_ksm(ksm_dir: Path) -> dict:
    out = {}
    for name in ("pages_sharing", "pages_shared"):
        try:
            out[f"ksm_{name}"] = int(Path(ksm_dir, name).read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            out[f"ksm_{name}"] = ""
    return out


def e1_groups_of(cgroup_root: Path, parent: str) -> dict[str, Path]:
    root = Path(cgroup_root)
    return {"parent": root / parent, "sandboxes": root / parent / "sandboxes", "server": root / parent / "server",
            "driver": root / parent / "driver", "root": root}


def watch_memory(start_file: Path, stop_file: Path, groups: dict[str, Path], proc_root: Path,
                 done: threading.Event, out: dict, period_s: float = 1.0, written=None,
                 ksm_dir: Path | None = None) -> None:
    """Between the fleet's start file and its stop file: the groups and the host, every `period_s`.

    The memory outside the parent is the host's memory in use (MemTotal minus
    MemFree) minus memory.current of the parent, minus the bookkeeping of the
    swap area. `out` gets the first and the last memory.stat of each group,
    the numbers of the rule, the peaks of `sandboxes`, the zswap ratio, KSM's
    counts at the end and the bytes written to the drive.
    """
    first: dict = {}
    last: dict = {}
    outside: list[int] = []
    outside_cache: list[int] = []  # the page cache outside the parent
    outside_rest: list[int] = []  # the memory outside the parent that is not page cache
    peaks = {"kernel": [], "anon": [], "file": []}
    kernel_series: list[tuple[int, int]] = []  # (CLOCK_MONOTONIC in ns, kernel memory of `sandboxes`)
    zswap: list[tuple[int, int]] = []
    swap_book: list[int] = []
    drive: list[int] = []

    def sample() -> None:
        # The host is read right before and right after the parent, and the lower of the two readings
        # of the memory outside the parent counts. While the sessions ramp, the parent grows between
        # two reads, and one late read of the host would count that growth as memory outside it.
        before = host_meminfo(proc_root)
        parent = read_cgroup_memory(groups["parent"]) if "parent" in groups else None
        after = host_meminfo(proc_root)
        got = {name: parent if name == "parent" else read_cgroup_memory(path) for name, path in groups.items()}
        for name, value in got.items():
            if value is not None:
                first.setdefault(name, value)
                last[name] = value
        readings = []
        for info in (before, after):
            if "MemTotal" in info and "MemFree" in info and parent is not None and parent["current"] is not None:
                book = swap_bookkeeping_bytes(info)
                total = info["MemTotal"] - info["MemFree"] - parent["current"] - book
                # The page cache outside the parent: the host's, less the parent's own file pages.
                cache = info.get("Cached", 0) + info.get("Buffers", 0) - (parent["stat"] or {}).get("file", 0)
                readings.append((total, cache, book))
        if readings:
            total, cache, book = min(readings)
            outside.append(total)
            outside_cache.append(cache)
            outside_rest.append(total - cache)
            swap_book.append(book)
        stat = (got.get("sandboxes") or {}).get("stat")
        if stat:
            k = stat_kernel(stat)
            if k is not None:
                peaks["kernel"].append(k)
                # With the parts that the 16-VM check records, and the host's pswpout at the same sample.
                kernel_series.append((time.monotonic_ns(), k,
                                      {p: stat.get(p) for p in (*E1_KERNEL_PARTS, *E1_RECLAIM_COUNTS)},
                                      read_pswpout(proc_root)))
            for key in ("anon", "file"):
                if key in stat:
                    peaks[key].append(stat[key])
            if stat.get("zswap"):
                zswap.append((stat.get("zswapped", 0), stat["zswap"]))
        if written is not None:
            w = written()
            if w is not None:
                drive.append(w)

    while not done.is_set() and not start_file.exists():
        time.sleep(0.05)
    if start_file.exists():
        while True:
            sample()
            if done.is_set() or stop_file.exists():
                break
            done.wait(period_s)

    def mb(values: list[int], digits: int = 1):
        return round(max(values) / MIB, digits) if values else ""

    best = max(zswap) if zswap else None
    out.update({
        "memory_samples": len(outside),
        "outside_first_mb": round(outside[0] / MIB, 1) if outside else "",
        "outside_peak_mb": mb(outside),
        # Each growth is the peak less the first sample, not the last less the first.
        "outside_growth_mb": round((max(outside) - outside[0]) / MIB, 1) if outside else "",
        "outside_cache_growth_mb": round((max(outside_cache) - outside_cache[0]) / MIB, 1) if outside else "",
        "outside_rest_growth_mb": round((max(outside_rest) - outside_rest[0]) / MIB, 1) if outside else "",
        "kernel_series": kernel_series,
        "swap_bookkeeping_mb": round(swap_book[-1] / MIB, 1) if swap_book else "",
        "sb_stat_kernel_peak_mb": mb(peaks["kernel"], 3), "sb_anon_peak_mb": mb(peaks["anon"]),
        "sb_file_peak_mb": mb(peaks["file"]),
        "zswap_ratio": round(best[0] / best[1], 3) if best else "",
        "zswapped_peak_mb": round(best[0] / MIB, 1) if best else "",
        "drive_written_mb": round((drive[-1] - drive[0]) / MIB, 1) if len(drive) >= 2 else "",
        **(read_ksm(ksm_dir) if ksm_dir is not None else {}),
        "memstat": {"first": first, "last": last},
    })


# When the 16-VM check reads the kernel memory of the group `sandboxes`. The check wants 16 live idle
# VMs. With a row that gives the fleet's t0 on CLOCK_MONOTONIC (after the warm-up and the settle, when
# every session is live and idle), the reading is the first sample at or after t0. Without it, the
# reading is the peak over the fleet's window, in which the sessions run commands: not an idle reading.
# The check runs its own fleet file with the harness's settle option, and the harness's row gives t0
# in the column below (ms, at most 6 decimal places). The peak is only the named fallback: the check
# records it and sets no level from it.
E1_T0_COLUMN = "t0_mono_ms"
KERNEL_READINGS = {"at_t0": "the first sample at or after the fleet's t0: every session live and idle",
                   "peak_of_window": "the peak over the fleet's window: the sessions are not all idle then",
                   "t0_before_window": "a t0 before the first sample: no sample was taken at t0",
                   "": "no reading"}


def _sample(entry: tuple) -> dict:
    """One sample of the memory sampler's kernel series: (ns, kernel bytes[, parts of memory.stat, pswpout])."""
    return {"ns": entry[0], "bytes": entry[1], "parts": entry[2] if len(entry) > 2 else {},
            "pswpout": entry[3] if len(entry) > 3 else None}


def kernel_reading(series: list[tuple], harness_row: dict | None, last_end_ms: float | None = None,
                   horizon_ms: float | None = None) -> dict:
    """The 16-VM check's two readings of the kernel memory of `sandboxes`, each with its time.

    `first`: the first sample at or after the row's t0_mono_ms (key `at_t0`). A t0 that lies before the first
    sample is refused (key `t0_before_window`): no sample was taken at t0. With no t0, or none in the window,
    there is no first reading and the key is `peak_of_window`, the named fallback.
    `second`: the first sample at least 5 s after the last command's end (`last_end_ms`, on the same clock)
    and before t0 + the fleet file's horizon. None when it cannot be taken (`why_second` says why).
    `peak`: the largest sample, recorded only.
    """
    out = {"key": "", "first": None, "second": None, "peak": None, "why_second": ""}
    if not series:
        out["why_second"] = "the sampler has no kernel memory of `sandboxes`"
        return out
    samples = [_sample(e) for e in series]
    out["peak"] = max(s["bytes"] for s in samples)
    try:
        t0_ms = float((harness_row or {}).get(E1_T0_COLUMN, ""))
        t0_ms = t0_ms if math.isfinite(t0_ms) else None
    except (TypeError, ValueError):
        t0_ms = None
    if t0_ms is not None and t0_ms * 1e6 < samples[0]["ns"]:
        out["key"], out["why_second"] = "t0_before_window", "no reading at t0"
        return out
    after = [s for s in samples if t0_ms is not None and s["ns"] >= t0_ms * 1e6]
    if not after:
        out["key"], out["why_second"] = "peak_of_window", "no reading at t0"
        return out
    out["key"], out["first"] = "at_t0", after[0]
    if last_end_ms is None or horizon_ms is None:
        out["why_second"] = "no command of the check has an end" if last_end_ms is None else "the file gives no horizon"
        return out
    lo_ns, hi_ns = (last_end_ms + E1_AFTER_TOOLS_S * 1000.0) * 1e6, (t0_ms + horizon_ms) * 1e6
    later = [s for s in samples if lo_ns <= s["ns"] < hi_ns]
    if later:
        out["second"] = later[0]
    else:
        out["why_second"] = (f"no sample from {E1_AFTER_TOOLS_S:g} s after the last command's end to t0 + the horizon "
                             f"({len([s for s in samples if s['ns'] >= lo_ns])} samples after the first time, none before "
                             "the second)")
    return out


def last_command_end_ms(commands: list[dict], harness_row: dict | None) -> float | None:
    """The last command's end on CLOCK_MONOTONIC in ms: run_start_mono_ms + 1,000 x the largest end_s. None: none."""
    try:
        start = float((harness_row or {}).get("run_start_mono_ms", ""))
    except (TypeError, ValueError):
        return None
    ends = []
    for r in commands:
        try:
            ends.append(float(r.get("end_s") or ""))
        except ValueError:
            continue
    return start + 1000.0 * max(ends) if ends else None


def ram_void(numbers: dict) -> str:
    """Why the RAM rule makes a cell void, or ""."""
    n = numbers.get("memory_samples") or 0
    if n < 2:
        return (f"the RAM check has {n} sample(s) of the memory outside the parent group, and it needs 2 or more "
                "(the host's meminfo and memory.current of the parent group)")
    if float(numbers["outside_growth_mb"]) > E1_OUTSIDE_GROWTH_MB:
        return (f"memory outside the parent group grew by {numbers['outside_growth_mb']} MiB in the cell, more "
                f"than {E1_OUTSIDE_GROWTH_MB} MiB")
    # The total counts page cache on purpose: a file of the guests that is cached outside the group is
    # guest memory outside the limit. The part that is not page cache has the same limit of its own,
    # so that page cache which the kernel drops cannot hide a growth of the rest.
    rest = numbers.get("outside_rest_growth_mb")
    if rest not in ("", None) and float(rest) > E1_OUTSIDE_GROWTH_MB:
        return (f"memory outside the parent group that is not page cache grew by {rest} MiB in the cell, more "
                f"than {E1_OUTSIDE_GROWTH_MB} MiB")
    return ""


# The two samplers at 100 ms: pswpout of /proc/vmstat, and read_bytes of the server's processes.


def read_pswpout(proc_root: Path) -> int | None:
    try:
        for line in Path(proc_root, "vmstat").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(" ")
            if key == "pswpout":
                return int(value)
    except (OSError, ValueError):
        pass
    return None


def read_bytes_of(proc_root: Path, pid: int) -> int | None:
    """read_bytes of /proc/<pid>/io: the bytes that the process caused to be fetched from the drive."""
    try:
        for line in Path(proc_root, str(pid), "io").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key == "read_bytes":
                return int(value)
    except (OSError, ValueError):
        pass
    return None


def process_tree(proc_root: Path, root_pid: int) -> list[int]:
    """The process and every process below it, from the parent ids in /proc/<pid>/stat."""
    parents: dict[int, int] = {}
    try:
        entries = [e for e in os.listdir(proc_root) if e.isdigit()]
    except OSError:
        return []
    for entry in entries:
        try:
            stat = Path(proc_root, entry, "stat").read_text(encoding="utf-8")
            parents[int(entry)] = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            pass  # a process that ended between the list and the read
    tree = [root_pid] if root_pid in parents else []
    for pid in tree:
        tree.extend(child for child, parent in parents.items() if parent == pid and child not in tree)
    return tree


# The columns of the samplers' file: the sample's stamp on CLOCK_MONOTONIC in ms, the pages swapped
# out since the boot, the KiB that the server's processes fetched from the drive, and their count.
FAST_COLUMNS = ("sample_mono_ms", "pswpout", "server_read_kb", "server_pids")


def read_pid_file(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return None


def watch_fast(start_file: Path, stop_file: Path, proc_root: Path, server_pid_file: Path, done: threading.Event,
               csv_path: Path, out: dict, period_s: float = E1_FAST_SAMPLE_S, tree_every: int = 10) -> None:
    """Between the fleet's start file and its stop file, every 100 ms: pswpout and the server's read_bytes.

    The server's processes are the tree below the process id that the lane
    writes into `server_pid_file`; the tree is read again every 10 samples.
    Each sample has the time of CLOCK_MONOTONIC in ns, the clock of the
    harness's stamps. The server's bytes are the sum over its processes, each
    at the largest value that it showed, so a process that ends takes nothing
    away. The samples go to `csv_path`, in the lane's raw folder.
    """
    per_pid: dict[int, int] = {}
    samples: list[tuple[int, int | None, int, int]] = []
    pids: list[int] = []
    while not done.is_set() and not start_file.exists():
        time.sleep(0.02)
    if start_file.exists():
        tick = 0
        while True:
            t = time.monotonic_ns()
            swapped = read_pswpout(proc_root)
            if tick % tree_every == 0:
                root = read_pid_file(server_pid_file)
                pids = process_tree(proc_root, root) if root is not None else []
            tick += 1
            for pid in pids:
                got = read_bytes_of(proc_root, pid)
                if got is not None:
                    per_pid[pid] = max(per_pid.get(pid, 0), got)
            samples.append((t, swapped, sum(per_pid.values()), len(per_pid)))
            if done.is_set() or stop_file.exists():
                break
            done.wait(max(0.0, period_s - (time.monotonic_ns() - t) / 1e9))
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            # The stamp in ms, the bytes in whole KiB: neither can have the 12 digits of an account number.
            w.writerow(FAST_COLUMNS)
            w.writerows(("" if x is None else x for x in (mono_ms(t), swapped, read // 1024, pids_seen))
                        for t, swapped, read, pids_seen in samples)
        written = csv_path.name
    except OSError:
        written = ""
    swaps = [s for _, s, _, _ in samples if s is not None]
    gaps = [(b[0] - a[0]) / 1e6 for a, b in zip(samples, samples[1:])]
    out.update({"fast_samples": len(samples), "fast_gap_max_ms": round(max(gaps), 1) if gaps else "",
                "pswpout_delta": swaps[-1] - swaps[0] if swaps else "",
                "server_read_kb_delta": (samples[-1][2] - samples[0][2]) // 1024 if samples else "",
                "fast_file": written})


def kv_gc_words(options: str) -> list[str]:
    """The words of a string of harness options that the harness reads as its option --kv-gc.

    Its parser takes --kv-gc, --kv-gc=VALUE, and the short form --kv-g, the one prefix that names no
    other option of the harness.
    """
    return [w for w in options.split() if w.split("=", 1)[0] in ("--kv-gc", "--kv-g")]


def disk_space(mount: str) -> tuple[int, int] | None:
    """The drive array's size and its free space in bytes. None when the read fails."""
    try:
        usage = shutil.disk_usage(mount)
    except OSError:
        return None
    return (usage.total, usage.free) if usage.total > 0 else None


def e1_disk_adds(setup: str, sessions: int, real_agents: int, horizon_s: float, *, snapshot_mib: float,
                 delta_mib: float, kv_mib_s: float) -> tuple[float, float]:
    """What a cell adds to the drive array at most, in MiB: (the parked sessions' files, the KV files).

    Set-up 2 keeps one snapshot for each session, every other set-up that parks
    a VM on the drive one delta. A swap set-up and the two checks add no such
    file. The KV folder grows for each real session over the file's horizon.
    """
    each = snapshot_mib if setup in E1_SNAPSHOT_SETUPS else delta_mib if setup in E1_FREEZE_SETUPS else 0.0
    return sessions * each, real_agents * kv_mib_s * horizon_s


def e1_disk_start(space: tuple[int, int] | None, adds_mb: float, min_free_pct: float) -> tuple[float | None, str]:
    """(the share of the array that stays free after the cell's files in %, why the cell does not start or "")."""
    if space is None:
        return None, ("the drive array's free space could not be read, so the disk rule cannot be applied; the cell "
                      "did not start")
    total, free = space
    after = 100.0 * (free - adds_mb * MIB) / total
    if after < min_free_pct:
        return after, (f"the drive array has {free / GIB:.1f} GiB free of {total / GIB:.1f} GiB, and the cell adds at "
                       f"most {adds_mb / 1024:.1f} GiB: {after:.2f}% would stay free, under the disk rule's "
                       f"{min_free_pct:g}%; the cell did not start")
    return after, ""


def watch_disk(read, done: threading.Event, out: dict, min_free_pct: float, period_s: float, stop) -> None:
    """Until `done`: the drive array's free share, each period. The first reading under the limit calls `stop`.

    `out` gets the lowest share, the count of readings and of failed reads, and under "stopped" the reason.
    """
    low, readings, failed = None, 0, 0
    while True:
        space = read()
        if space is None:
            failed += 1
        else:
            readings += 1
            pct = 100.0 * space[1] / space[0]
            low = pct if low is None else min(low, pct)
            if pct < min_free_pct and "stopped" not in out:
                out["stopped"] = (f"the drive array had {pct:.2f}% free during the cell ({space[1] / GIB:.1f} GiB of "
                                  f"{space[0] / GIB:.1f} GiB), under the disk rule's {min_free_pct:g}%; the cell was ended")
                stop(out["stopped"])
        out.update({"disk_free_low_pct": "" if low is None else round(low, 2), "disk_readings": readings,
                    "disk_read_failures": failed})
        if done.wait(period_s):
            return


def e1_void(harness_row: dict | None, code: int, cut: bool, expect_sha: str, expect_mode: str, ram: str,
            disk: str = "", kv_gc_asked: str = "", standin_sessions: bool = False) -> list[str]:
    """Why a cell of E1 is void: it gave no measurement that the analysis may use.

    A set-up that does not hold its sessions is a result, not a void cell: its
    failed and timed-out commands are counted. Void is a cell with no row, an
    exit code other than 0, a cut, a row that is not the plan's, or a broken
    RAM rule. A cell that the drive array's free space ended (`disk`), and a
    row whose end cause is disk_full, are void too: a full drive is a limit of
    the host's array and the cell's files, not a result of the set-up. And the
    row is the truth of the collector: when the call asked for it off
    (`kv_gc_asked`), a row whose kv_gc_on is not 0 makes the cell void, because
    the collector deletes KV files in some set-ups and not in others. A cell
    with stand-in sessions (`standin_sessions`) is void when one of them ended
    with an error that is not a counted loss: the count is the harness's, and
    it does not depend on the row's one end cause. A session that the set-up
    lost is not in it, and a real session's error makes no cell void.
    """
    why = [disk] if disk else []
    if harness_row is not None and harness_row.get("end_cause") == "disk_full":
        why.append("the harness's row has the end cause disk_full: the drive array was full during the cell")
    if harness_row is not None and kv_gc_asked == "off":
        ran = str(harness_row.get("kv_gc_on", "")).strip()
        if ran != "0":
            why.append("the collector of KV files was asked off (COPACK_KV_GC), and the harness's row "
                       + (f"has kv_gc_on {ran}: the collector ran in the cell" if ran
                          else "does not say that it was off (no kv_gc_on)"))
    if harness_row is not None and standin_sessions:
        # A cell with stand-in sessions: they are its headline group. A lost session is not in this count.
        ended = _int(harness_row, E1_SESSION_ERRORS[0])
        if ended is None:
            why.append(f"the harness's row gives no {E1_SESSION_ERRORS[0]}, so it does not say whether a stand-in "
                       "session ended with an error that is not a counted loss")
        elif ended > 0:
            why.append(f"{ended} stand-in session(s) ended with an error that is not a counted loss "
                       f"({E1_SESSION_ERRORS[0]}; the row's end cause is {harness_row.get('end_cause') or 'empty'}): "
                       "the stand-in or the harness failed or stalled, and the later commands of such a session "
                       "have no row")
    if harness_row is None:
        why.append(f"no row of the harness; exit code {code}")
    elif code != 0:
        why.append(f"exit code {code}")
    if cut:
        why.append("the call of the lane was cut")
    if harness_row is not None:
        if expect_sha and harness_row.get("workload_sha") != expect_sha:
            why.append(f"the row's workload_sha is {harness_row.get('workload_sha') or 'empty'}, the table's {expect_sha}")
        if expect_mode and harness_row.get("sandbox_mode") != expect_mode:
            why.append(f"the row's sandbox_mode is {harness_row.get('sandbox_mode') or 'empty'}, the overlay's "
                       f"{expect_mode}")
    if ram:
        why.append(ram)
    return why


# The commands file of the harness (results/runs/<id>/commands.csv), for the rules of L0.


def read_commands(path: Path, run_id: str) -> list[dict]:
    try:
        with path.open(newline="", encoding="utf-8") as f:
            return [r for r in csv.DictReader(f) if r.get("run_id") == run_id]
    except OSError:
        return []


def csv_header(path: Path) -> list[str]:
    """The column names of a CSV file. [] when it cannot be read."""
    try:
        with path.open(newline="", encoding="utf-8") as f:
            return next(csv.reader(f), [])
    except OSError:
        return []


def session_cycles(rows: list[dict]) -> tuple[int, int]:
    """(the most thaws of one session, the most tool steps of one session that brought memory back).

    A thaw is a wake from a park on the drive. A step that brought memory back
    has restored_kb above 0: for a swap line, a swap-in. Only the first
    command of a step (step 0) counts.
    """
    thaws: dict[str, int] = {}
    restored: dict[str, int] = {}
    for r in rows:
        if str(r.get("step")) != "0":
            continue
        a = r.get("agent_id", "")
        if r.get("wake_kind") == "thaw":
            thaws[a] = thaws.get(a, 0) + 1
        try:
            if float(r.get("restored_kb") or 0) > 0:
                restored[a] = restored.get(a, 0) + 1
        except ValueError:
            pass
    return max(thaws.values(), default=0), max(restored.values(), default=0)


def offer_lateness_ms(rows: list[dict]) -> list[float]:
    """For each tool step with a fixed time: when the harness offered it, minus that time, in ms."""
    out = []
    for r in rows:
        if str(r.get("step")) != "0" or not r.get("sched_s"):
            continue
        try:
            out.append((float(r["arrival_s"]) - float(r["sched_s"])) * 1000.0)
        except (KeyError, ValueError):
            pass
    return out


def nearest_rank(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered_values = sorted(values)
    return ordered_values[max(0, min(len(ordered_values) - 1, int(-(-q * len(ordered_values) // 1)) - 1))]


# The headline measure, as analysis/e1_returns.py has it (firsts, _judge,
# quantile, screen). A test (tests/test_e1_runscript.py) compares the two on the same rows.
# A change of the analysis's rule is a change here too.


def nearest_rank_q(values: list[float], q: float) -> float | None:
    """The nearest rank, as the analysis's quantile(): the smallest value with at least the share q at or below
    it, the share read as a decimal (0.95 of 300 is rank 285). None for no values."""
    if not values:
        return None
    xs = sorted(values)
    return xs[max(math.ceil(Fraction(str(q)) * len(xs)), 1) - 1]


def fleet_tools_of(fleet: dict | None) -> tuple[dict, float | None]:
    """Every tool of a fleet file with a fixed time, by (agent, call): (sched_ms, idle_ms, op). And its horizon."""
    if not fleet:
        return {}, None
    out = {}
    for a in fleet.get("agents", []):
        for k, c in enumerate(list(a.get("calls", [])) + [a.get("end") or {}]):
            tool = c.get("tool")
            if tool and c.get("sched_ms") is not None:
                out[(a["agent_id"], k)] = (float(c["sched_ms"]), float(c.get("idle_before_ms") or 0.0), str(tool.get("op", "")))
    horizon = (fleet.get("scaling") or {}).get("horizon_ms")
    return out, None if horizon is None else float(horizon)


def first_rows(commands: list[dict]) -> dict[tuple[str, int], dict]:
    """The first command of each step with a fixed time, by (agent, call). A second one is refused."""
    out: dict[tuple[str, int], dict] = {}
    for r in commands:
        if str(r.get("step")) != "0" or (r.get("sched_s") or "") == "":
            continue
        key = (r["agent_id"], int(float(r["turn"])))
        if key in out:
            raise ValueError(f"a second first command of one step (agent {key[0]}, turn {key[1]})")
        out[key] = r
    return out


def fleet_zero_s(commands: list[dict], fleet: dict | None, harness_row: dict | None) -> float | None:
    """The fleet clock's zero on the run clock in s: the row's t0_mono_ms less its run_start_mono_ms, or else what
    the rows that join the fleet file give. The joined rows must agree to 1 ms, with each other and with the row's
    zero (the analysis's rule). None: no fleet file with fixed times."""
    tools, _ = fleet_tools_of(fleet)
    row = harness_row or {}
    has_row_zero = row.get(E1_T0_COLUMN) not in (None, "") and row.get("run_start_mono_ms") not in (None, "")
    if not tools and not has_row_zero:
        return None
    got = sorted(float(r["sched_s"]) - tools[k][0] / 1000.0 for k, r in first_rows(commands).items() if k in tools)
    if has_row_zero:
        zero = (float(row[E1_T0_COLUMN]) - float(row["run_start_mono_ms"])) / 1000.0
        if not math.isfinite(zero):
            raise ValueError(f"the row's {E1_T0_COLUMN} or run_start_mono_ms is not a finite number")
        if got and max(abs(got[0] - zero), abs(got[-1] - zero)) > 0.001:
            raise ValueError(f"the row puts the fleet file's zero at {zero:.3f} s, and the command rows put it at "
                             f"{got[0]:.3f} s" + (f" to {got[-1]:.3f} s" if got[-1] != got[0] else ""))
        return zero
    if not got:
        raise ValueError(f"the fleet file's fixed times cannot be put on the run clock: the row has no {E1_T0_COLUMN} "
                         "and no command row joins the fleet file")
    if got[-1] - got[0] > 0.001:
        raise ValueError(f"the command rows put the fleet file's zero at {got[0]:.3f} s and at {got[-1]:.3f} s")
    return got[0]


def _judged(r: dict, sched: float) -> tuple[bool, float]:
    """(failed, counted ms) of one offered command with its row: ok 0, no end, or an ok end more than 60,000 ms
    after its fixed time is a failure at 60,000 ms, never a time."""
    ok = r.get("ok") == "1" and (r.get("end_s") or "") != ""
    ms = round((float(r["end_s"]) - sched) * 1000.0, 1) if ok else E1_COMMAND_COUNTS_AS_MS
    if ok and ms < 0:
        raise ValueError(f"a command with ok 1 ends {-ms:g} ms before its fixed time")
    bad = not ok or ms > E1_COMMAND_COUNTS_AS_MS
    return bad, E1_COMMAND_COUNTS_AS_MS if bad else ms


def headline(commands: list[dict], window: tuple[float, float] | None, server: str, fleet: dict | None = None,
             harness_row: dict | None = None, requests: list[dict] = ()) -> tuple[int, int, float | None]:
    """(offered, failed, p95 in ms) of a cell's headline: the first commands after idle of the sessions on `server`.

    With a fleet file that has fixed times, the offered set is the file's: every first command after an idle of
    30 s or more whose fixed time (on the run clock, through fleet_zero_s) lies from the window's start to 60 s
    before the earlier of the window's end and the file's horizon. One with no row counts as failed. With no such
    file the rows are the set, with the same end of 60 s before the window's end. A tool that only sleeps is out.
    The p95 is the nearest rank. `window` is on the run clock. The `server` is the level's group, and an agent
    with no row of its own is taken to be on it. A failed VERIFY counts as the analysis counts it here: a failed
    first command of its step (the analysis prints VERIFY failures apart as well, from the row).
    """
    lo, hi = window or (-math.inf, math.inf)
    rows, items = first_rows(commands), []
    tools, horizon = fleet_tools_of(fleet)
    if tools:
        zero = fleet_zero_s(commands, fleet, harness_row)
        if horizon is not None:
            hi = min(hi, zero + horizon / 1000.0)
        hi -= E1_COMMAND_COUNTS_AS_MS / 1000.0
        servers: dict[str, str] = {}
        for r in list(commands) + list(requests):
            if r.get("server"):
                servers.setdefault(r["agent_id"], r["server"])
        for key, (sched_ms, idle, op) in sorted(tools.items(), key=lambda kv: (kv[1][0], kv[0])):
            sched = zero + sched_ms / 1000.0
            if idle < E1_AFTER_IDLE_MS or not lo <= sched < hi:
                continue
            r = rows.get(key)
            op = "SLEEP" if op == "sleep" else (r["op"] if r is not None and r.get("op") != "WAKE" else op.upper())
            srv = r["server"] if r is not None and r.get("server") else servers.get(key[0], server)
            items.append((op, srv, *((True, E1_COMMAND_COUNTS_AS_MS) if r is None else _judged(r, sched))))
    else:
        if window:
            hi -= E1_COMMAND_COUNTS_AS_MS / 1000.0
        for r in rows.values():
            if (r.get("idle_before_ms") or "") == "":
                continue
            idle, sched = float(r["idle_before_ms"]), float(r["sched_s"])
            if idle < E1_AFTER_IDLE_MS or not lo <= sched < hi:
                continue
            items.append((r.get("op", ""), r.get("server") or "standin", *_judged(r, sched)))
    head = [(bad, ms) for op, srv, bad, ms in items if op != "SLEEP" and srv == server]
    return len(head), sum(bad for bad, _ in head), nearest_rank_q([ms for _, ms in head], 0.95)


def fleet_window(fleet_file: Path) -> dict:
    """A fleet file's measured window in s on the fleet's clock, and its burst instants. {} when it names none.

    The window runs from the end of the packed starts to the horizon. The file
    says both, and the instants of a burst file, in the line of its source.
    """
    try:
        fleet = json.loads(fleet_file.read_text(encoding="utf-8"))
        name, horizon = str(fleet["source"]["name"]), float(fleet["scaling"]["horizon_ms"])
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    pack, bursts = re.search(r"pack_starts_ms=([0-9.]+)", name), re.search(r"burst_at_ms=([0-9.+]+)", name)
    if not pack:
        return {}
    return {"window_start_s": float(pack.group(1)) / 1000, "window_end_s": horizon / 1000,
            "burst_instants_s": [float(x) / 1000 for x in bursts.group(1).split("+")] if bursts else []}


def candidate_kernel_values(name: str, sys_root: Path, proc_root: Path) -> int:
    """How many kernel values a screen candidate changes on this host. Read before the candidate's cell.

    Each part of the setting (benchmarks/host_tuning.py, SETTINGS) that writes
    a kernel file counts when the file does not hold that value now. A file of
    the cell's cgroup starts at its default in every cell. The process flag
    for KSM counts 1. A check that writes nothing (swapdrive) counts 0. A file
    of the host that cannot be read counts as changed.
    """
    if name == "untuned":
        return 0
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    tuning = importlib.import_module("benchmarks.host_tuning")
    row = {"name": name}
    for knob, text in tuning.SETTINGS[name]:
        if knob == "ksm_merge":
            row["tuned_ksm_merge"] = text
        elif knob in tuning.KNOBS:
            row[f"tuned_{knob}"] = text
            if tuning.KNOBS[knob].root != "cgroup":
                try:
                    got = tuning._text((sys_root if tuning.KNOBS[knob].root == "sys" else proc_root)
                                       / tuning.KNOBS[knob].path)
                except OSError:
                    got = ""
                row[f"was_{knob}"] = text if got and tuning.same(text, got) else got or "not read"
    return screen_kernel_values(row)


def leak_problem(obj: dict) -> str:
    """Why the tree's leak rule (copack_agents/leak_check.py, check_tree) refuses a file's object, or ""."""
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    leak_check = importlib.import_module("copack_agents.leak_check")
    try:
        leak_check.check_tree(obj, leak_check.load_leak_patterns(), "cell file")
    except leak_check.LeakRuleError as exc:
        return str(exc)
    return ""


def copy_rows(source: Path, target: Path, run_id: str) -> int | None:
    """Write the rows of one run from a CSV file of many runs into `target`. None when there is no source."""
    try:
        with source.open(newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            head = next(reader, None)
            if head is None or "run_id" not in head:
                return None
            at = head.index("run_id")
            rows = [r for r in reader if len(r) > at and r[at] == run_id]
    except OSError:
        return None
    with target.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([head, *rows])
    return len(rows)


def copy_lines(source: Path, target: Path, run_id: str) -> int | None:
    """Write the JSON lines of one run into `target`. None when the source has no line of the run."""
    try:
        lines = [ln for ln in source.read_text(encoding="utf-8").splitlines()
                 if ln.strip() and json.loads(ln).get("run_id") == run_id]
    except (OSError, ValueError, AttributeError):
        return None
    if not lines:
        return None
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def e1_skips(args) -> dict[str, str]:
    """The set-ups that do not run on this machine, each with its reason."""
    skips = {s: "--skip-setups names it" for s in args.skip_setups.split(",") if s}
    probe_yes = False
    if args.aswap_probe_log is not None:
        try:
            probe_yes = PROBE_LINE in args.aswap_probe_log.read_text(encoding="utf-8")
        except OSError:
            probe_yes = False
    if not probe_yes:
        skips.setdefault("5", f"the probe's line {PROBE_LINE} was not shown on this host (--aswap-probe-log)")
    return skips


class E1Run(Run):
    """One machine of E1: the 16-VM check, the levels, then each repeat's cells once, in its order."""

    def __init__(self, args, seeds: list[int], skip_setups: dict[str, str]) -> None:
        super().__init__(args, seeds, {})
        self.smoke = args.plan == "e1-smoke"
        self.screen = args.plan == "e1-screen"
        self.skip_setups = skip_setups
        # The levels that do not run: a share as a float, a fixed count by its name (main refused any other value).
        self.skip_shares = e1_skip_levels(args)[0]
        kind = "e1_smoke" if self.smoke else "e1_screen" if self.screen else "e1"
        self.rows_file = args.results_dir / args.experiment_id / f"one_host_{kind}_rows_{self.stamp}.csv"
        self.check_file = args.results_dir / args.experiment_id / f"one_host_{kind}_vm_check_{self.stamp}.json"
        # The screen's rows in the form that --tuned-screen reads, and the folders of the screen's cells.
        self.screen_file = args.results_dir / args.experiment_id / f"tuned_screen_{self.stamp}.csv"
        self.screen_cells: list[Path] = []
        # L0 always makes the 16-VM check: it is the launch that measures it.
        self.kernel_mib: float | None = None if self.smoke else args.vm_kernel_mib
        self.server_start_mb: float | None = args.server_start_mb
        self.measured = False
        # L0's own cells run at the draft levels, the ones that the predicted value gives: their fleet
        # files are built before L0 measures anything. The repeats run at the levels of the measured value.
        self.levels: dict[float, int] = e1_levels(E1_PREDICTED_KERNEL_MIB) if self.smoke else {}
        self.voids_in_a_row = 0
        self.void_cells: list[str] = []
        self.verdicts: list[tuple[str, bool, str]] = []
        self._table: list[dict] | None = None
        self.last_end: float | None = None  # wall time at which the last call of the lane ended
        self.tuned_choice = None  # choose() of the screen's rows, with --tuned-screen
        self.tuned_rows: list[dict] = []  # those rows, with each one's run tag and void
        self.tuned_cut: tuple[dict, list[str]] = ({"missing": [], "void": [], "foreign": []}, [])
        # The record of the run's one guest image, as the lane's first call wrote it. None until then.
        self.guest_image: str | None = None
        # The disk rule's read of the drive array: (size, free space) in bytes, or None when it fails.
        self.read_disk = lambda: disk_space(str(args.drive_mount))

    # The disk rule: before a cell, and during it.
    def disk_gate(self, row: dict, setup: str, sessions: int, real_agents: int, horizon_s: float) -> str:
        """Read the array's free space and what the cell adds at most, into the row. Returns why the cell
        does not start, or ""."""
        a = self.args
        parked, kv = e1_disk_adds(setup, sessions, real_agents, horizon_s, snapshot_mib=a.disk_snapshot_mib,
                                  delta_mib=a.disk_delta_mib, kv_mib_s=a.disk_kv_mib_s)
        space = self.read_disk()
        after, why = e1_disk_start(space, parked + kv, a.disk_min_free_pct)
        row.update({"kv_gc_asked": E1_KV_GC,
                    "disk_total_mb": "" if space is None else round(space[0] / MIB, 1),
                    "disk_free_before_mb": "" if space is None else round(space[1] / MIB, 1),
                    "disk_adds_parked_mb": round(parked, 1), "disk_adds_kv_mb": round(kv, 1),
                    "disk_free_after_pct": "" if after is None else round(after, 2),
                    "disk_min_free_pct": a.disk_min_free_pct, "disk_snapshot_mib": a.disk_snapshot_mib,
                    "disk_delta_mib": a.disk_delta_mib, "disk_kv_mib_s": a.disk_kv_mib_s})
        print(f"E1 DISK RULE: set-up {setup}, {sessions} sessions ({real_agents} real, horizon {horizon_s:g} s): the "
              f"cell adds at most {parked / 1024:.1f} GiB of parked sessions' files and {kv / 1024:.1f} GiB of KV "
              "files; " + (why if why else f"{after:.2f}% of the drive array would stay free, the rule needs "
                           f"{a.disk_min_free_pct:g}%"), flush=True)
        return why

    def not_started(self, row: dict, env: dict, agents: int, why: str) -> None:
        """The row of a call that the disk rule did not start: void, with what the call would have had."""
        row.update({"void": 1, "void_because": why, "experiment_id": env["COPACK_EXPERIMENT_ID"],
                    "seed": env["COPACK_SEED"], "harness": self.args.harness, "asked_agents": agents,
                    "run_tag": env["COPACK_RUN_TAG"], "fleet_file": Path(env.get("COPACK_FLEET_FILE", "")).name,
                    "e1_limit_mb": env["COPACK_SB_CAP_MB"], "e1_real_agents": env.get("COPACK_REAL_AGENTS", ""),
                    "kv_gc_asked": env.get("COPACK_KV_GC", "")})

    # The switches of a cell.
    def setup(self, name: str, tuned: str | None = None) -> dict:
        """A set-up's switches. `tuned` is the setting of a cell of set-up 1 that names its own: the
        screen's cells and L0's tuned cell. Every other cell of set-up 1 runs --tuned-setting."""
        if name == "T4":
            return E1_T4_SETUP
        setup = dict(E1_SETUPS[name])
        tuned = (tuned or self.args.tuned_setting) if name == "1" else ""
        if tuned in ("untuned", "no_winner"):
            setup["label"] = ("untuned swap, stock server" if tuned == "untuned" else
                              "untuned swap, stock server: the screen gave no valid winner")
        elif tuned:
            setup["label"] = f"tuned swap ({tuned}), stock server"
        if tuned:
            setup["tuned"] = tuned
        return setup

    def setup_of(self, cell: dict) -> dict:
        return self.setup(cell["setup"], cell.get("tuned"))

    def overlay_of(self, setup: dict) -> str:
        tuned = setup.get("tuned") or self.args.tuned_setting or "none"
        return setup["overlay"].format(tuned="untuned" if tuned == "no_winner" else tuned)

    def overlay_path(self, setup: dict) -> Path:
        """The one overlay file that a cell of this set-up reads."""
        if setup.get("overlay_file"):
            return OVERLAY_DIR / setup["overlay_file"]
        return OVERLAY_DIR / f"overlay_{self.overlay_of(setup)}.json"

    def switches(self, setup: dict) -> dict:
        # The overlay goes in by its path (e1_env): a set-up may name a file of another owner.
        return {"mode": "delta", "evict": setup["evict"], "sched": "fcfs", "overlay": "", "gate": setup["gate"]}

    @property
    def server_max(self) -> str:
        """memory.max of `server` in MiB by the rule, or "max" until the server's own memory is measured."""
        return str(server_max_mb(self.server_start_mb)) if self.server_start_mb is not None else "max"

    def e1_env(self, seed: int, tag: str, setup: dict, fleet_file: str, *, limit_mb: int = E1_LIMIT_MB,
               real_agents: int = E1_REAL_AGENTS, more: str = "") -> dict:
        extra = " ".join(x for x in (
            self.args.all_cells_args.replace("{seed}", str(seed)),
            f"--wake-limit-s {E1_WAKE_LIMIT_S} --command-limit-s {E1_COMMAND_LIMIT_S} --request-log", more) if x)
        env = lane_env(self.args, seed=seed, experiment_id=self.args.experiment_id, tag=tag, cap_mb=limit_mb,
                       tier_bytes=E1_TIER_BYTES, cell=self.switches(setup), extra=extra,
                       access_log=str(self.raw(self.args.experiment_id) / f"access_{tag}.jsonl"),
                       fleet_file=fleet_file)
        env.update({"COPACK_E1": "1", "COPACK_SERVER_MAX_MB": self.server_max, "COPACK_KV_GC": E1_KV_GC,
                    "COPACK_REAL_AGENTS": str(real_agents), "COPACK_FC_CONFIG": str(self.overlay_path(setup)),
                    # The lane and the RAM rule read one parent group: the one that --parent-cgroup names.
                    "COPACK_PARENT_CGROUP": self.args.parent_cgroup})
        env.update(setup.get("env", {}))  # the padding of the cell 3U; no other cell sets it
        if self.guest_image is None:
            # The first call of the run builds the guest image, once. Every later call reads that image.
            env["COPACK_E1_BUILD_GUEST"] = "1"
        return env

    def tag(self, cell: dict) -> str:
        return f"oh_{self.stamp}_s{cell['seed']}_e1_{cell['order']:02d}_{cell['setup']}_{cell['kind']}_n{cell['level']}"

    # The fleet file of a cell.
    def table(self) -> list[dict]:
        if self._table is None:
            self._table = read_fleets_table(self.args.fleets_table)
        return self._table

    def fleet_of_cell(self, cell: dict) -> dict:
        """The table's line of the cell's fleet file, with its path. Raises ValueError or OSError."""
        line = fleet_of_seed(self.table(), cell["seed"], cell["level"], experiment=E1_KIND_EXPERIMENT[cell["kind"]])
        return dict(line, path=(self.args.fleet_dir or Path("<fleet-dir>")) / f"{line['workload_id']}.json")

    def e1_slot(self, cell: dict) -> float | None:
        """The fleet file's horizon plus the time beside it. None when the table has no line for the cell."""
        try:
            return self.fleet_of_cell(cell)["horizon_s"] + E1_CELL_OVERHEAD_S
        except (OSError, ValueError):
            return None

    def plan_of(self, seed: int) -> list[dict]:
        if self.smoke:
            return e1_smoke_plan(seed, self.levels, self.args.smoke_limit_mb)
        if self.screen:
            return e1_screen_plan(seed, self.levels)
        if self.args.plan == "e1-packing":
            return e1_plan(seed, self.levels, groups=e1_packing_groups())
        return e1_plan(seed, self.levels, self.args.packing)

    def fixed_cells(self, seed: int) -> list[dict]:
        """The plan's cells at a fixed count, which need no level: all of C's, and B2's fixed levels."""
        if self.args.plan == "e1-packing":
            return self.plan_of(seed)
        if self.args.plan == "e1" and self.args.packing == "b2":
            return e1_plan(seed, {}, groups=[(g, items) for g, items in e1_groups("b2") if items[0][1] is None])
        return []

    # The checks.
    def resolve_tuned(self) -> list[str]:
        """With --tuned-screen: choose() of the screen's rows names set-up 1's setting. It reads, and makes nothing."""
        args = self.args
        if self.screen:
            # The screen runs every candidate and makes the rows: nothing chooses a setting for it.
            return ["--plan e1-screen runs set-up 1 once with every candidate and writes the screen's rows: give "
                    "no --tuned-setting and no --tuned-screen"] if args.tuned_setting or args.tuned_screen else []
        if args.tuned_screen is None:
            # Set-up 1 by its name. A real run takes that only with a reason, which the record keeps:
            # else something other than the screen's rule would pick the tuned line, unseen.
            if args.tuned_setting and "1" not in self.skip_setups and not args.dry_run and not args.tuned_reason.strip():
                return ["set-up 1 is chosen by the screen's rule: give --tuned-screen with the screen's rows. "
                        "--tuned-setting alone picks it by name, and a real run takes that only with "
                        "--tuned-reason \"<why no screen chose>\", which the choice's record keeps"]
            return []
        if args.tuned_setting:
            return ["give --tuned-setting or --tuned-screen, not both"]
        if not args.dry_run and args.tuned_screen_tool.resolve() != TREE_SCREEN_TOOL.resolve():
            return [f"--tuned-screen-tool {args.tuned_screen_tool} is not the tree's own {TREE_SCREEN_TOOL}: a real "
                    "run chooses with the tree's rule and no other file"]
        try:
            tool = load_tool(args.tuned_screen_tool, "tuned_screen_tool")
            rows = screen_rows(args.tuned_screen)
            got = screen_choice(rows, tool)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError) as exc:
            return [f"the screen's rows {args.tuned_screen} give no choice with {args.tuned_screen_tool} ({exc})"]
        if got["choice"] is None:
            return [f"the screen's rows {args.tuned_screen} give no choice: {got['why_not']}"]
        # A cut screen (names with no row, or void cells) or rows of another screen: refused, unless a reason
        # is given, which the choice's record keeps beside the names and the tags.
        cut = ([f"{len(got['missing'])} of the screen's {len(E1_SCREEN)} candidates have no row: "
                + ", ".join(got["missing"])] if got["missing"] else []) + \
              ([f"{len(got['void'])} candidates have a void cell: " + ", ".join(got["void"])] if got["void"] else []) + \
              got["foreign"]
        if cut and not args.tuned_reason.strip():
            return [f"the screen's rows {args.tuned_screen} are not one whole screen of this tree's plan: "
                    + "; ".join(cut) + ". A repeat takes them only with --tuned-reason \"<why>\", which the choice's "
                    "record keeps with these lines"]
        self.tuned_choice, self.tuned_rows, self.tuned_cut = got["choice"], rows, (got, cut)
        choice = self.tuned_choice
        args.tuned_setting = choice.winner if choice.any_held else "no_winner"
        return []

    @property
    def tuned_chosen_by(self) -> str:
        """What picked set-up 1's setting: the screen's rule (`screen`) or its name on the command line (`name`)."""
        return "screen" if self.tuned_choice is not None else "name"

    def tuned_record(self) -> dict:
        """What the run's record holds of set-up 1's setting: who chose it, why, and with what."""
        args = self.args
        record = {"chosen_by": self.tuned_chosen_by, "setting_of_set_up_1": args.tuned_setting,
                  "overlay": self.overlay_path(E1_SETUPS["1"]).name}
        if self.tuned_choice is None:
            return dict(record, reason=args.tuned_reason.strip())
        choice, rows, tool = self.tuned_choice, args.tuned_screen, args.tuned_screen_tool.resolve()
        try:  # the tool's path in the tree; a file outside the tree (a dry run only) by its name
            tool_path = tool.relative_to(TREE_SCREEN_TOOL.resolve().parents[1]).as_posix()
        except ValueError:
            tool_path = tool.name
        # The rows by their name and checksum, not by their path: a path of the host does not go into a record.
        got, cut = self.tuned_cut
        return dict(record, reason=choice.reason, winner=choice.winner, any_held=choice.any_held,
                    lines=choice.lines(), tuned_screen=rows.name,
                    tuned_screen_sha256=hashlib.sha256(rows.read_bytes()).hexdigest(), tool=tool_path,
                    tool_sha256=hashlib.sha256(tool.read_bytes()).hexdigest(),
                    # Each row by its candidate, its cell's run tag and whether the cell was void.
                    rows=[{"name": r["name"], "run_tag": r["run_tag"], "void": r["void"]} for r in self.tuned_rows],
                    missing_names=got["missing"], void_names=got["void"], foreign_rows=got["foreign"],
                    not_whole_because=cut, tuned_reason=args.tuned_reason.strip())

    def own_checks(self) -> list[str]:
        args, bad = self.args, host_checks(self.args)
        bad += self.resolve_tuned()
        if not re.fullmatch(EXPERIMENT_ID_FORM, args.experiment_id):
            bad.append(f"--experiment-id '{args.experiment_id}' is no id that the harness takes: DRY, OLD, or E, two "
                       f"digits and an optional small letter (E1's ids: {', '.join(E1_EXPERIMENT_IDS.values())})")
        elif args.experiment_id != E1_EXPERIMENT_IDS[args.plan]:
            # The analysis takes a cell only under its plan's id (its EXPERIMENT_IDS), so each plan has one.
            bad.append(f"--experiment-id '{args.experiment_id}' is not the id of --plan {args.plan}, which writes "
                       f"under {E1_EXPERIMENT_IDS[args.plan]} only")
        if args.harness != "replay":
            bad.append(f"--plan {args.plan} needs --harness replay: E1's cells are fleet files of the fleet harness")
        # The lane puts these words after its own --kv-gc, and the harness takes the last one: a --kv-gc
        # among them would turn the collector on in a cell that the disk rule runs with it off.
        for word in kv_gc_words(args.all_cells_args):
            bad.append(f"--all-cells-args holds '{word}', the harness's option --kv-gc: an E1 plan runs every cell "
                       f"with the collector of KV files {E1_KV_GC} (COPACK_KV_GC), and no cell may change that")
        if args.fleet_dir is None:
            bad.append(f"--plan {args.plan} needs --fleet-dir, the folder of the built fleet files")
        for name in sorted(set(self.skip_setups) - set(E1_SETUPS)):
            bad.append(f"--skip-setups: '{name}' is no set-up of E1 ({', '.join(E1_SETUPS)})")
        if "1" not in self.skip_setups and not self.screen:
            if not args.tuned_setting:
                bad.append("set-up 1 needs --tuned-screen (the screen's rows, for its rule of choice), or "
                           "--tuned-setting (the winner by name; no_winner when the screen gave none), or "
                           "--skip-setups 1")
            elif args.tuned_setting not in E1_TUNED:
                bad.append(f"--tuned-setting '{args.tuned_setting}' is no candidate that can win the screen "
                           f"({', '.join(E1_TUNED)})")
        if self.kernel_mib is not None and self.server_start_mb is None:
            bad.append("--vm-kernel-mib skips the 16-VM check, which also measures the server's own memory: give "
                       "--server-start-mb, the value that L0 measured, for memory.max of the group `server`")
        if self.screen:  # one overlay for each candidate
            setups = [self.setup("1", name) for name in E1_SCREEN if "1" not in self.skip_setups]
        else:
            setups = [self.setup(s) for s in E1_SETUPS if s not in self.skip_setups]
        if self.smoke and "1" not in self.skip_setups:
            setups.append(self.setup("1", E1_SMOKE_SOFT_LIMIT))
        setups += [E1_CHECK_SETUP, E1_T4_SETUP] if self.smoke else [] if self.kernel_mib is not None \
            else [E1_CHECK_SETUP]
        for setup in setups:
            path = self.overlay_path(setup)
            if not path.is_file():
                bad.append(f"the overlay file {path} is missing")
        if self.kernel_mib is not None:
            try:
                self.levels = e1_levels(self.kernel_mib)
            except ValueError as exc:
                bad.append(f"--vm-kernel-mib: {exc}")
        if args.build_fleets is None:  # with the build, the files are checked after it
            bad += self.fleet_checks()
        # The harness refuses to write a plain row into a folder with E1 files, and the other way round:
        # an E1 run writes into a results folder of its own.
        folder = args.results_dir / args.experiment_id
        left = sorted(folder.iterdir()) if folder.is_dir() else []
        if left:
            bad.append(f"the results folder {folder} holds {left[0].name}: an E1 run writes into a folder of its own. "
                       "Give another --experiment-id")
        if args.build_fleets is not None:
            if not (args.build_fleets / "sessions.index.tsv").is_file():
                bad.append(f"--build-fleets {args.build_fleets} is no folder of the slim trace (no sessions.index.tsv)")
            if args.fleet_dir is not None and args.fleet_dir.exists() and any(args.fleet_dir.iterdir()):
                bad.append(f"--fleet-dir {args.fleet_dir} holds files, and the build writes a new folder")
        return bad + run_checks(args)

    def fleets_build_command(self) -> list[str]:
        args = self.args
        return [sys.executable, "-m", "benchmarks.trace_replay.fleets", "--manifest", str(args.fleets_manifest),
                "--data", str(args.build_fleets), "--out-dir", str(args.fleet_dir), "--verify", str(args.fleets_table)]

    def build_fleets(self) -> list[str]:
        """The fleet files from the trace by the manifest, checked against the table. Returns the problems."""
        command = self.fleets_build_command()
        print("E1 FLEETS: " + " ".join(shlex.quote(c) for c in command), flush=True)
        res = subprocess.run(command, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in (res.stdout or "").splitlines()[-5:]:
            print("  " + line)
        if res.returncode != 0:
            return [f"the build of the fleet files ended with exit code {res.returncode}: a file of the manifest "
                    f"is not the file of {self.args.fleets_table}, or the build failed. No cell runs"]
        return self.fleet_checks()

    def check_cell(self) -> dict:
        """The 16-VM check as a cell of the table of fleet files: one file of seed 42, whatever the repeat's seed."""
        return {"seed": E1_CHECK_SEED, "level": E1_CHECK_VMS, "kind": "vm16", "setup": "VM16", "share": None}

    def fleet_checks(self) -> list[str]:
        """Every cell that runs has its fleet file: its line in the table, the file, and the file's checksum.

        The 16-VM check too, when it runs. The files of the cells at a share of
        the floor wait for the levels. The files of the cells at a fixed count
        (plan C, B2's fixed levels) do not: they are checked at the start,
        before the 16-VM check is paid for.
        """
        bad, seen = [], set()
        cells = [self.check_cell()] if self.kernel_mib is None or self.measured else []
        for seed in self.seeds:
            if not self.levels:
                cells += self.fixed_cells(seed)
                continue
            plan = self.plan_of(seed)
            cells += plan + ([dict(plan[0], level=E1_T4_FALLBACK)] if self.smoke else [])  # the T4 check's fallback
        for cell in cells:
            key = (cell["seed"], cell["level"], cell["kind"])
            if e1_cut(cell, self.skip_setups, self.skip_shares) or key in seen:
                continue
            seen.add(key)
            try:
                fleet = self.fleet_of_cell(cell)
                got = hashlib.sha256(fleet["path"].read_bytes()).hexdigest()
                if got != fleet["sha256"]:
                    bad.append(f"the fleet file {fleet['path']} has the checksum {got[:16]}..., and the table "
                               f"{self.args.fleets_table} has {fleet['sha256'][:16]}... for it")
            except (OSError, ValueError) as exc:
                bad.append(f"the fleet file of seed {cell['seed']}, {cell['kind']} at {cell['level']} sessions: {exc}")
        return bad

    def check_kinds(self) -> list[tuple[str, dict, int]]:
        """One call of the lane's checks for each set-up that runs, and for the 16-VM check."""
        kinds = []
        if self.kernel_mib is None:
            kinds.append(("the 16-VM check", self.check_env(), E1_CHECK_VMS))
        if not self.levels:
            return kinds  # the cells' calls need the levels, which the 16-VM check gives
        done: set[tuple] = set()
        for cell in self.plan_of(self.seeds[0]):
            key = (cell["setup"], cell.get("tuned"))  # a cell with its own setting has its own overlay
            if key in done or e1_cut(cell, self.skip_setups, self.skip_shares):
                continue
            done.add(key)
            kinds.append((f"set-up {cell['setup']}" + (f" ({cell['tuned']})" if cell.get("tuned") else ""),
                          self.cell_env(cell), cell["level"]))
        # Only the first call of the run builds the guest image, so only the first kind checks for it.
        return kinds[:1] + [(label, {k: v for k, v in env.items() if k != "COPACK_E1_BUILD_GUEST"}, n)
                            for label, env, n in kinds[1:]]

    def cell_env(self, cell: dict) -> dict:
        try:
            fleet_file = str(self.fleet_of_cell(cell)["path"])
        except (OSError, ValueError):
            fleet_file = ""
        return self.e1_env(cell["seed"], self.tag(cell), self.setup_of(cell), fleet_file,
                           limit_mb=cell.get("limit_mb", E1_LIMIT_MB),
                           real_agents=min(E1_REAL_AGENTS, cell["level"]) if cell["kind"] != "t4" else cell["level"])

    def check_env(self) -> dict:
        # The 16-VM check runs its own fleet file of 16 sessions, and the stand-in answers every one of them
        # (0 real sessions): the check reads kernel memory, which does not depend on which server answers,
        # and the real server's speed must not move the sessions' commands past the second reading. The real
        # server still starts in this call, and its own memory is read at its start; it takes no request.
        # With the settle option the harness warms every session up and sets the fleet's t0 when no park is
        # under way: at t0 the 16 VMs are live and idle, and the row's t0_mono_ms says when that was.
        try:
            fleet_file = str(self.fleet_of_cell(self.check_cell())["path"])
        except (OSError, ValueError):
            fleet_file = ""
        # The check runs under the T4 check's limit (one switch, COPACK_SB_CAP_MB): 16 guests may hold more
        # than 5,120 MiB after their guest commands, and nothing may be reclaimed before the second reading.
        return self.e1_env(E1_CHECK_SEED, f"oh_{self.stamp}_e1_vm_check", E1_CHECK_SETUP, fleet_file,
                           limit_mb=J_CAP_MB, real_agents=E1_CHECK_REAL_AGENTS,
                           more=f"--settle-cap-s {E1_CHECK_SETTLE_CAP_S}")

    # One call with the RAM rule and the two samplers.
    def watched_call(self, env: dict, agents: int, row: dict, *, planned: int | None, slot_s: float,
                     tool_agents: int | None, expect_sha: str) -> tuple[dict | None, int, dict]:
        args, tag = self.args, env["COPACK_RUN_TAG"]
        raw = self.raw(env["COPACK_EXPERIMENT_ID"])
        start, stop = raw / f"fleet_{tag}_n{agents}.start", raw / f"fleet_{tag}_n{agents}.stop"
        groups = e1_groups_of(args.cgroup_root, args.parent_cgroup)
        done, memory, fast, disk = threading.Event(), {}, {}, {}
        written = None if args.dry_run else written_bytes_reader(args.drive_mount)
        self.disk_stop = ""

        def stop_for_disk(why: str) -> None:
            self.disk_stop = why  # start_lane sees it within 0.2 s and sends the lane its one TERM

        watchers = [
            # The disk rule during the call: from before the lane's start to its end, the fleet's window or not.
            threading.Thread(target=watch_disk, daemon=True, args=(
                self.read_disk, done, disk, args.disk_min_free_pct, args.memory_sample_s, stop_for_disk)),
            threading.Thread(target=watch_memory, daemon=True, args=(start, stop, groups, args.proc_root, done, memory),
                             kwargs={"period_s": args.memory_sample_s, "written": written, "ksm_dir": args.ksm_dir}),
            threading.Thread(target=watch_fast, daemon=True, args=(
                start, stop, args.proc_root, raw / f"server_pid_{tag}_n{agents}.txt", done,
                raw / f"samplers_{tag}_n{agents}.csv", fast)),
        ]
        for w in watchers:
            w.start()
        began = time.time()
        if self.last_end is not None:
            print(f"E1: {began - self.last_end:.1f} s since the last call of the lane ended", flush=True)
        try:
            harness_row, code = self.run_lane(env, agents, row, planned=planned, slot_s=slot_s,
                                              tool_agents=tool_agents, expect_sha=expect_sha)
        finally:
            done.set()
            for w in watchers:
                w.join(30.0)
        self.last_end = time.time()
        # The time between two cells: from the fleet's stop file to the lane's end (its clean-up and the discard).
        try:
            row["between_s"] = round(self.last_end - stop.stat().st_mtime, 1)
            print(f"E1: the lane's clean-up and discard after the fleet took {row['between_s']} s", flush=True)
        except OSError:
            row["between_s"] = ""
        stat_file = raw / f"memstat_{tag}_n{agents}.json"
        try:  # the lane makes the raw folder; a call that ended before that has no file
            stat_file.write_text(json.dumps(memstat_for_disk(memory.get("memstat", {})), indent=1, sort_keys=True)
                                 + "\n", encoding="utf-8")
            row["memstat_file"] = stat_file.name
        except OSError:
            row["memstat_file"] = ""
        for column, name in (("standin_exit_code", f"llm_standin_{tag}_n{agents}.rc"),
                             # The lane's own reading of the open-files limit of the harness and the stand-in.
                             ("open_files", f"open_files_{tag}_n{agents}.txt")):
            try:
                row[column] = (raw / name).read_text(encoding="utf-8").strip()
            except OSError:
                row[column] = ""
        if self.guest_image is None:
            # The call that built the run's guest image wrote its record: the first line says which tree,
            # daemon and image, and how many packages. Every row of the run copies that line.
            try:
                self.guest_image = (raw / f"guest_image_{tag}.txt").read_text(encoding="utf-8").splitlines()[0].strip()
            except (OSError, IndexError):
                pass  # the call ended before the build: the next call builds
        row["guest_image"] = self.guest_image or ""
        if row.get("e1_setup") == "1" and not row.get("tuned_chosen_by"):
            row["tuned_chosen_by"] = self.tuned_chosen_by
        row.update({k: v for k, v in memory.items() if k not in ("memstat", "kernel_series")})
        row.update(fast)
        row["run_id"] = (harness_row or {}).get("run_id", "")
        row.update({k: (harness_row or {}).get(k, "") for k in (*E1_HARNESS_COUNTS, *E1_HARNESS_TUNED,
                                                                 *E1_HARNESS_DISK, *E1_SESSION_ERRORS)})
        row.update({k: disk.get(k, "") for k in ("disk_free_low_pct", "disk_readings", "disk_read_failures")})
        self.disk_stop = ""
        disk_why = disk.get("stopped", "")
        if not disk_why and not disk.get("disk_readings"):
            disk_why = (f"no read of the drive array's free space worked during the cell "
                        f"({disk.get('disk_read_failures', 0)} failed), so the disk rule was not applied to it")
        overlay = read_json(Path(env["COPACK_FC_CONFIG"])) if env.get("COPACK_FC_CONFIG") else {}
        cut = bool(row.get("cut_for_time")) or self.signal is not None
        # The call has stand-in sessions unless every session talks to the real server (the level of real
        # sessions only, the T4 check, a cell of at most COPACK_REAL_AGENTS sessions).
        why = e1_void(harness_row, code, cut, expect_sha, str(overlay.get("sandbox_mode", "")), ram_void(memory),
                      disk=disk_why, kv_gc_asked=env.get("COPACK_KV_GC", ""),
                      standin_sessions=answers_from(agents, env.get("COPACK_REAL_AGENTS", "")) != "real")
        row.update({"void": int(bool(why)), "void_because": "; ".join(why), "vm_kernel_mib": self.kernel_mib or "",
                    "floor_vms": round(E1_LIMIT_MB / self.kernel_mib, 1) if self.kernel_mib else "",
                    "server_max_mb": env.get("COPACK_SERVER_MAX_MB", ""),
                    "e1_limit_mb": env["COPACK_SB_CAP_MB"], "e1_real_agents": env.get("COPACK_REAL_AGENTS", ""),
                    "answers_from": answers_from(agents, env.get("COPACK_REAL_AGENTS", "")),
                    "e1_guest_pad": env.get(E1_GUEST_PAD_ENV, ""),
                    # A name of the screen only for a row of set-up 1: the 16-VM check runs plain swap too,
                    # and a second row named untuned would make choose() refuse the screen's rows.
                    "screen_name": screen_name_of(overlay) if row.get("e1_setup") == "1" else ""})
        print(f"E1 PER CELL {tag}: drive written {row.get('drive_written_mb') or '-'} MiB, zswap ratio "
              f"{row.get('zswap_ratio') or '-'}, KSM pages sharing {row.get('ksm_pages_sharing', '-')} and shared "
              f"{row.get('ksm_pages_shared', '-')}, swap bookkeeping {row.get('swap_bookkeeping_mb') or '-'} MiB, "
              f"memory outside the parent grew {row.get('outside_growth_mb')} MiB", flush=True)
        return harness_row, code, memory

    def append(self, row: dict) -> None:
        append_e1_row(self.rows_file, row)
        self.rows.append(row)
        self.after_row(self.rows_file)

    # The 16-VM check, and the levels.
    def vm_check(self) -> float:
        """16 live idle VMs of E1's guest in the 5,120 MiB group. Returns the kernel memory of one VM in MiB.

        The same call measures the server's own memory at its start, which
        fixes memory.max of the group `server` for every later cell.
        """
        print(f"=== E1 16-VM CHECK: {E1_CHECK_VMS} live VMs in the group `sandboxes` under the T4 check's limit of "
              f"{J_CAP_MB} MiB; every answer from the stand-in; read at t0 and after the sessions' guest commands ===",
              flush=True)
        env = self.check_env()
        fleet = self.fleet_of_cell(self.check_cell())
        try:
            planned, tool_agents = fleet_plan(fleet["path"])
        except (OSError, ValueError, KeyError):
            planned, tool_agents = None, None
        row = {"cell": "E1_VM16", "attempt": 1, "e1_setup": "VM16", "e1_label": E1_CHECK_SETUP["label"],
               "gate_asked": 0, "reserve_asked": 1, "slot_s": E1_CHECK_SLOT_S, "budget_rule": "E1: fixed limit",
               "c_before_a": 0}
        no_room = self.disk_gate(row, "VM16", E1_CHECK_VMS, E1_CHECK_REAL_AGENTS, fleet["horizon_s"])
        if no_room:
            self.not_started(row, env, E1_CHECK_VMS, no_room)
            self.append(row)
            raise StopRun(4, f"the 16-VM check did not start ({no_room}), so the levels are not known and no "
                             "repeat starts")
        harness_row, _code, memory = self.watched_call(env, E1_CHECK_VMS, row, planned=planned,
                                                       slot_s=E1_CHECK_SLOT_S, tool_agents=tool_agents,
                                                       expect_sha=fleet["sha256"][:16])
        why = [row["void_because"]] if row["void"] else []
        hr = harness_row or {}
        live = _int(hr, "peak_live_sandboxes")
        if live != E1_CHECK_VMS:
            why.append(f"the row has {live} live VMs at its peak, and the check needs {E1_CHECK_VMS}")
        # The second reading: after every session's guest commands, in the state that the cells run in.
        commands = read_commands(self.args.results_dir / self.args.experiment_id / "commands.csv", hr.get("run_id", ""))
        last_end = last_command_end_ms(commands, hr)
        try:
            horizon_ms = float(json.loads(fleet["path"].read_text(encoding="utf-8"))["scaling"]["horizon_ms"])
        except (OSError, ValueError, KeyError, TypeError):
            horizon_ms = None
        got = kernel_reading(memory.get("kernel_series") or [], harness_row, last_end, horizon_ms)
        when, first, second = got["key"], got["first"], got["second"]
        peak = "" if got["peak"] is None else round(got["peak"] / MIB, 3)
        row["kernel_reading"] = "after_tools" if second else when
        if peak in ("", None):
            why.append("memory.stat of the group `sandboxes` gave no kernel memory")
        elif when != "at_t0":
            # The fallback reading has a name and no use: the sessions run commands in the window, so
            # its peak is not the memory of idle VMs, and no level follows from it.
            why.append(f"the harness's row gives no {E1_T0_COLUMN} with a sample at or after it ({KERNEL_READINGS[when]}), "
                       f"so the only reading is the peak over the fleet's window ({peak} MiB in the group), which is not "
                       "an idle reading. No level is set from a peak. A value that was measured at idle goes in "
                       "with --vm-kernel-mib")
        elif second is None:
            why.append(f"no second reading after the sessions' guest commands: {got['why_second']}")
        else:
            # The second reading counts only for 16 whole sessions with nothing parked and nothing swapped out.
            for key, want in (("verified_agents", E1_CHECK_VMS), ("lost_sessions", 0), ("freezes", 0)):
                if _int(hr, key) != want:
                    why.append(f"the row has {key} {hr.get(key, 'not written')}, and the second reading needs {want}")
            swapped = (None if first["pswpout"] is None or second["pswpout"] is None
                       else second["pswpout"] - first["pswpout"])
            if swapped != 0:
                why.append(f"pswpout grew by {'an unknown count' if swapped is None else swapped} between the two "
                           "readings: a guest page was swapped out, so the kernel may have reclaimed before the second")
        # The stand-in gave every answer. Its exit code 0 is a clean end. 3 is an answer that left late: recorded
        # and printed, and not a reason of its own, because the reading's conditions already judge a session
        # that ran late. Any other code, or none, makes the check void: the answers cannot be trusted then.
        standin = str(row.get("standin_exit_code") or "")
        if standin not in ("0", "3"):
            why.append(f"the stand-in, which gave every answer, ended with exit code {standin or 'not written'}; "
                       "the check takes 0, and 3 (an answer left late)")
        # The levels follow from the second reading, with no band. A decimal has at most 6 places.
        kernel = round(second["bytes"] / MIB / E1_CHECK_VMS, 6) if not why else None
        first_mib = round(first["bytes"] / MIB / E1_CHECK_VMS, 6) if first else None
        upper = round(kernel + E1_UPPER_EXTRA_MIB, 6) if kernel else None

        def reading_of(s: dict | None) -> dict | None:
            if s is None:
                return None
            return {"mono_ms": mono_ms(s["ns"]), "kernel_mb": round(s["bytes"] / MIB, 3),
                    "kernel_mib_per_vm": round(s["bytes"] / MIB / E1_CHECK_VMS, 6), "pswpout": s["pswpout"],
                    **{f"{p}_kb": None if s["parts"].get(p) is None else int(s["parts"][p]) // 1024
                       for p in E1_KERNEL_PARTS},
                    # Counts of pages, as memory.stat has them; null when it has none. No rule reads them.
                    **{p: None if s["parts"].get(p) is None else int(s["parts"][p]) for p in E1_RECLAIM_COUNTS}}
        per_vm = {key: round(float(memory[key]) / E1_CHECK_VMS, 1) if memory.get(key) not in ("", None) else ""
                  for key in ("sb_anon_peak_mb", "sb_file_peak_mb")}
        own = self.server_own_mb(env["COPACK_RUN_TAG"], E1_CHECK_VMS)
        if self.server_start_mb is None:
            if own is None:
                why.append("the lane wrote no memory of the server at its start")
            else:
                self.server_start_mb = own
        row.update({"void": int(bool(why)), "void_because": "; ".join(why), "vm_kernel_mib": kernel or "",
                    "floor_vms": round(E1_LIMIT_MB / kernel, 1) if kernel else ""})
        self.append(row)
        self.stop_if_signalled()
        result = {"vms": E1_CHECK_VMS, "limit_mb": int(env["COPACK_SB_CAP_MB"]), "kernel_reading": row["kernel_reading"],
                  "kernel_mb": round(second["bytes"] / MIB, 3) if second else None,
                  "kernel_peak_of_window_mb": memory.get("sb_stat_kernel_peak_mb", ""), "kernel_mib_per_vm": kernel,
                  # The two readings with their times and the parts of memory.stat, in KiB.
                  "reading_at_t0": reading_of(first), "reading_after_tools": reading_of(second),
                  "second_reading_why_not": got["why_second"],
                  "last_command_end_mono_ms": None if last_end is None else round(last_end, 6),
                  "fleet_horizon_ms": horizon_ms, "after_tools_s": E1_AFTER_TOOLS_S,
                  "kernel_mib_per_vm_at_t0": first_mib, "kernel_mib_per_vm_upper_bound": upper,
                  "upper_bound_extra_mib": round(E1_UPPER_EXTRA_MIB, 6),
                  # Which server answered the check's sessions: the stand-in, all of them (0 real sessions). The
                  # stand-in's exit code is recorded (3: an answer left late); it does not make the check void.
                  "answers_from": row.get("answers_from", ""), "real_agents": _int(row, "e1_real_agents"),
                  "standin_exit_code": row.get("standin_exit_code", ""),
                  "verified_agents": hr.get("verified_agents", ""), "lost_sessions": hr.get("lost_sessions", ""),
                  "freezes": hr.get("freezes", ""),
                  # The fallback, for the record only: no level is set from it.
                  "kernel_mib_per_vm_peak_of_window": round(float(memory["sb_stat_kernel_peak_mb"]) / E1_CHECK_VMS, 6)
                  if memory.get("sb_stat_kernel_peak_mb") not in ("", None) else None,
                  "anon_mb_per_session": per_vm["sb_anon_peak_mb"], "file_mb_per_session": per_vm["sb_file_peak_mb"],
                  "harness_sb_kernel_peak_mb": (harness_row or {}).get("sb_kernel_peak_mb", ""),
                  "fleet_file": fleet["workload_id"], "fleet_sha256": fleet["sha256"],
                  "settle_cap_s": E1_CHECK_SETTLE_CAP_S,
                  # The harness's own account of its settle step: how long it took, whether the cap set
                  # t0, and how many parks were under way at t0.
                  **{k: (harness_row or {}).get(k, "") for k in (E1_T0_COLUMN, "settle_s", "settle_capped",
                                                                  "settle_parks_left")},
                  "levels_from_this_value": self.levels_text(kernel),
                  "peak_live_sandboxes": live, "server_own_mb_at_start": own,
                  "server_max_mb_by_rule": self.server_max, "failed_because": why, "run_tag": env["COPACK_RUN_TAG"]}
        self.check_file.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        code = str(row.get("standin_exit_code") or "")
        print(f"E1 16-VM CHECK: the answers came from the {row.get('answers_from') or 'server that the row does not name'} "
              f"({row.get('e1_real_agents', '')} real sessions). The stand-in's exit code: {code or 'not written'}"
              + ("" if code == "0" else ": not a clean end (3: an answer left late). It is recorded, and it does "
                 "not make the check void: the reading's own conditions judge a session that ran late" if code == "3"
                 else ": the check is void (it takes 0, and 3)") + ".", flush=True)
        counts = "; ".join(f"{p} {(result['reading_at_t0'] or {}).get(p)} at t0 and "
                           f"{(result['reading_after_tools'] or {}).get(p)} after the guest commands"
                           for p in E1_RECLAIM_COUNTS)
        print(f"E1 16-VM CHECK: reclaim counts of `sandboxes` in memory.stat, recorded only (None: the file has "
              f"none): {counts}", flush=True)
        print(f"E1 16-VM CHECK: anonymous memory {per_vm['sb_anon_peak_mb'] or '-'} MiB and file memory "
              f"{per_vm['sb_file_peak_mb'] or '-'} MiB for each session at the group's peaks")
        if why:
            raise StopRun(4, "the 16-VM check gave no kernel memory of one VM or no memory of the server ("
                             + "; ".join(why) + "), so the levels are not known and no repeat starts")
        print(f"E1 16-VM CHECK: {result['kernel_mb']} MiB of kernel memory in the group after the sessions' guest "
              f"commands, {kernel:.3f} MiB for each VM: the levels follow from it. Beside it: {first_mib:.3f} MiB for "
              f"each VM at t0 ({KERNEL_READINGS['at_t0']}), and the plan's upper bound {upper:.3f} MiB (the page "
              f"tables of the whole guest, {E1_UPPER_EXTRA_MIB:.3f} MiB more). "
              f"The server's own memory at its start: {self.server_start_mb:g} MiB -> memory.max of `server` "
              f"{self.server_max} MiB ({self.server_start_mb:g} + the CPU tier {E1_TIER_BYTES // MIB} + "
              f"{E1_SERVER_SPARE_MB}). The check is in {self.check_file}")
        return kernel

    @staticmethod
    def levels_text(kernel: float | None) -> dict:
        """The levels that a measured value gives, for the check's file: share to sessions. {} when it gives none."""
        try:
            return {share_label(s): n for s, n in e1_levels(kernel).items()} if kernel else {}
        except ValueError:
            return {}

    def server_own_mb(self, tag: str, agents: int) -> float | None:
        """The server's own memory at its start in MiB: memory.current of `server` minus its shmem (the CPU tier).

        The lane writes the two values in KiB.
        """
        try:
            current, shmem = (int(x) for x in (self.raw(self.args.experiment_id) / f"server_memory_{tag}_n{agents}.txt")
                              .read_text(encoding="utf-8").split()[:2])
        except (OSError, ValueError):
            return None
        return round((current - shmem) / 1024, 1)

    def fix_levels(self) -> None:
        """The levels from the measured value, before any repeat starts. A failed check of a cell stops the run here."""
        if self.smoke:
            # L0 measures the value and prints the levels that follow from it, as launch inputs of the
            # repeats. Its own cells stay at the draft levels, whose fleet files exist. So a void check does
            # not end L0: it is a failed stop rule, L0's cells run on, and L0 ends with exit code 3, so that
            # no repeat starts without a value. (A signal still ends L0 here.)
            try:
                self.kernel_mib = self.vm_check()
            except StopRun as exc:
                if exc.code != 4:
                    raise
                self.measured = True
                self.verdict("the 16-VM check", False, f"{exc}. L0's own cells run on at the draft levels; the "
                             "repeats get no value from this launch")
                print_e1_levels(E1_PREDICTED_KERNEL_MIB, self.levels, "the draft levels; L0's own cells run at them")
                return
            self.measured = True
            try:
                print_e1_levels(self.kernel_mib, e1_levels(self.kernel_mib), "measured by the 16-VM check; the "
                                "levels of the repeats")
            except ValueError as exc:
                raise StopRun(4, f"the levels of the repeats: {exc}") from None
            print_e1_levels(E1_PREDICTED_KERNEL_MIB, self.levels, "the draft levels; L0's own cells run at them")
            return
        if self.kernel_mib is None:
            self.kernel_mib = self.vm_check()
            self.measured = True
            try:
                self.levels = e1_levels(self.kernel_mib)
            except ValueError as exc:
                raise StopRun(4, f"the levels: {exc}. No repeat starts") from None
            # The cells' checks wait for the levels: their fleet files, then part 1 of the lane for each set-up.
            bad = self.fleet_checks()
            if not bad:
                bad = lane_checks(self.args, self.check_kinds())
            if bad:
                for line in bad:
                    print(f"CHECK FAILED: {line}", file=sys.stderr)
                raise StopRun(1, "a check of the cells at the measured levels failed. No repeat starts")
        print_e1_levels(self.kernel_mib, self.levels, "measured by the 16-VM check" if self.measured
                        else "given by --vm-kernel-mib")

    # One cell.
    def run_e1_cell(self, cell: dict) -> dict:
        fleet = self.fleet_of_cell(cell)
        try:
            planned, tool_agents = fleet_plan(fleet["path"])
        except (OSError, ValueError, KeyError):
            planned, tool_agents = None, None
        setup = self.setup_of(cell)
        env = self.cell_env(cell)
        print(f"=== E1 SEED {cell['seed']} CELL {cell['order']:02d} ({cell['group']}): set-up {cell['setup']} "
              f"({setup['label']}), {cell['level']} sessions, {cell['kind']} ===", flush=True)
        row = e1_row_of(cell, setup)
        row["slot_s"] = round(self.e1_slot(cell) or 0.0, 1)
        if cell["kind"] == "screen":
            # Before the cell writes anything: how many kernel values its candidate changes on this host.
            row["kernel_values"] = candidate_kernel_values(cell["tuned"], self.args.sys_root, self.args.proc_root)
        no_room = self.disk_gate(row, cell["setup"], cell["level"], int(env["COPACK_REAL_AGENTS"]), fleet["horizon_s"])
        if no_room:
            # The cell does not start. It is void, with a folder that says so for the analysis, and it is
            # no result of the set-up. A candidate of the screen gets its row, void: it cannot win.
            self.not_started(row, env, cell["level"], no_room)
            rows, window = {"commands": [], "requests": [], "harness": None, "fleet": None}, {}
        else:
            harness_row, _code, _memory = self.watched_call(
                env, cell["level"], row, planned=planned, slot_s=self.e1_slot(cell) or E1_CELL_OVERHEAD_S,
                tool_agents=tool_agents, expect_sha=fleet["sha256"][:16])
            # The access log by its name in the run's raw folder, not by a path of the host: the leak rule
            # refuses a path, also one relative to the results folder (it starts with ../).
            row["access_log"] = Path(env.get("COPACK_ACCESS_LOG", "")).name
            rows = self.cell_rows(row, harness_row, fleet)
            window = self.run_clock_window(fleet, rows)
        if window and window.get("fleet_zero_s") is None and cell["kind"] in E1_ANALYSIS_KIND and not row["void"]:
            # A cell that the analysis reads has its window on the run clock, or it is void: the zero is
            # the one that the analysis works out, and it stops on a cell whose rows do not agree on it.
            row["void"] = 1
            row["void_because"] = (f"the fleet clock's zero on the run clock is not known ({window['no_zero_because']}), "
                                   "so the cell's window cannot be put on the clock of its rows")
        if cell["kind"] == "screen" and no_room:
            row.update({"screen_offered": 0, "screen_failed_share": 1.0, "screen_p95_ms": E1_COMMAND_COUNTS_AS_MS,
                        "screen_failed": 0})
        elif cell["kind"] == "screen":
            self.screen_row(cell, row, window, rows)
        self.write_cell(cell, row, fleet, window)
        if cell["kind"] == "screen":
            self.write_screen_row(cell, row)
        self.append(row)
        self.cells_run += 0 if no_room else 1
        if no_room and row["disk_total_mb"] != "":
            # A cell that does not fit the array is the plan's sizes against this host, not a fault of the
            # machine: it is void and named, and it neither adds to nor ends the count of void cells in a row.
            self.void_cells.append(f"{cell['order']:02d} (set-up {cell['setup']} at {cell['level']})")
            print(f"E1 CELL {cell['order']:02d}: VOID, NOT STARTED: {row['void_because']}. It does not run again.")
        elif row["void"]:
            self.voids_in_a_row += 1
            self.void_cells.append(f"{cell['order']:02d} (set-up {cell['setup']} at {cell['level']})")
            print(f"E1 CELL {cell['order']:02d}: VOID: {row['void_because']}. It does not run again. Void cells in a "
                  f"row: {self.voids_in_a_row}")
        else:
            self.voids_in_a_row = 0
            self.cells_held += 1
        return row

    # The screen's rows, and the cell's folder for the analysis.
    def cell_rows(self, row: dict, harness_row: dict | None, fleet: dict) -> dict:
        """The cell's own rows of the harness's files, its result row and its parsed fleet file."""
        results, run_id = self.args.results_dir / self.args.experiment_id, row.get("run_id", "")
        try:
            doc = json.loads(fleet["path"].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = None
        return {"commands": read_commands(results / "commands.csv", run_id),
                "requests": read_commands(results / "requests.csv", run_id), "harness": harness_row, "fleet": doc}

    @staticmethod
    def run_clock_window(fleet: dict, rows: dict) -> dict:
        """The fleet file's window and burst instants on the run clock, as the analysis compares them with sched_s.

        The file gives them on the fleet clock; its zero on the run clock comes from the row's t0_mono_ms less
        run_start_mono_ms, else from the rows that join the file. With no fixed times in the file (or no zero)
        they stay on the fleet clock.
        """
        window = fleet_window(fleet["path"])
        why = "the row has no t0_mono_ms with run_start_mono_ms, and the fleet file has no fixed time"
        try:
            zero = fleet_zero_s(rows["commands"], rows["fleet"], rows["harness"])
        except (ValueError, KeyError) as exc:
            zero, why = None, str(exc)
        if not window:
            return window
        if zero is None:
            # No zero: the window stays on the fleet clock, and the caller makes the cell void. A cell file
            # never holds a window whose clock it does not name.
            return dict(window, fleet_zero_s=None, no_zero_because=why)
        return {"window_start_s": round(window["window_start_s"] + zero, 6),
                "window_end_s": round(window["window_end_s"] + zero, 6),
                "burst_instants_s": [round(x + zero, 6) for x in window["burst_instants_s"]], "fleet_zero_s": round(zero, 6)}

    def screen_row(self, cell: dict, row: dict, window: dict, rows: dict) -> None:
        """One row of the screen for the cell's candidate, in the form that --tuned-screen reads.

        The failed share and the p95 are the headline measure's, by the rule of
        the analysis. A candidate whose cell is void, or offered no command of
        the measure, held no session in a valid cell: its row has the failed
        share 1 and the time that a failed command counts as, so it cannot
        win, and its `void` says why. Untuned swap runs first, so the screen
        has its row whenever a cell ran.
        """
        span = (window["window_start_s"], window["window_end_s"]) if window else None
        try:
            offered, bad, p95 = headline(rows["commands"], span, "real" if cell["share"] == E1_ALL_REAL else "standin",
                                         fleet=rows["fleet"], harness_row=rows["harness"], requests=rows["requests"])
        except (ValueError, KeyError) as exc:
            # Rows that the analysis's reader stops on (a second first command of a step, an ok end before its
            # fixed time, a fleet zero that the rows do not agree on): the cell gave no measure that it may use.
            offered, bad, p95 = 0, 0, None
            row["void"] = 1
            row["void_because"] = "; ".join(x for x in (row["void_because"], f"the headline cannot be read: {exc}") if x)
        if row["void"] or not offered:
            share, p95 = 1.0, E1_COMMAND_COUNTS_AS_MS
        else:  # at most 6 decimal places, as every number on disk
            share, p95 = round(bad / offered, 6), round(p95, 6)
        row.update({"screen_offered": offered, "screen_failed_share": share, "screen_p95_ms": p95, "screen_failed": bad})

    def write_screen_row(self, cell: dict, row: dict) -> None:
        """The candidate's row of the screen's file, after the cell's folder: a cell that its file made void is void."""
        share, p95, offered, bad = (row["screen_failed_share"], row["screen_p95_ms"], row["screen_offered"],
                                    row["screen_failed"])
        if row["void"]:
            share, p95 = 1.0, E1_COMMAND_COUNTS_AS_MS
        new = not self.screen_file.exists()
        with self.screen_file.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(E1_SCREEN_COLUMNS)
            w.writerow([cell["tuned"], share, p95, row["kernel_values"], offered, bad, int(row["void"]),
                        row.get("run_tag", "")])
        print(f"TUNED SCREEN ROW {cell['tuned']}: {offered} offered first commands after idle, {bad} failed or timed "
              f"out (share {share:.4f}), p95 {p95:.1f} ms, {row['kernel_values']} kernel values changed"
              + (" (the cell is void: it cannot win)" if row["void"] else ""), flush=True)

    def write_cell(self, cell: dict, row: dict, fleet: dict, window: dict) -> None:
        """The cell's folder for the analysis (analysis/e1_returns.py), <results>/cells/<run tag>/.

        It holds the cell's own rows of the harness's files, the samplers'
        file, and the cell file, which names each of them in `files` by its
        path from the folder (null for a file that the cell does not have).
        Only a cell of a kind that the analysis reads gets a folder. The cell
        file of a void cell is cell_void.json: the analysis reads every
        cell.json, and a void cell gave nothing that it may use.
        """
        kind, tag = E1_ANALYSIS_KIND.get(cell["kind"], ("", ""))
        run_tag, run_id = str(row.get("run_tag") or ""), str(row.get("run_id") or "")
        if not kind or not run_tag or (cell["kind"] == "c0" and not cell.get("precondition")):
            return
        results, raw = self.args.results_dir / self.args.experiment_id, self.raw(self.args.experiment_id)
        folder = results / "cells" / run_tag
        # The one other folder that an E1 run makes, inside the run's own one, after a cell ran.
        os.makedirs(folder, exist_ok=True)
        files: dict[str, str | None] = dict.fromkeys(E1_CELL_FILES)
        # A copy of the fleet file in the folder, so that a copy of the folder holds it (the analysis stops on
        # a cell with no fleet file), and the cell file names no path of the host.
        link = folder / "fleet.json"
        shutil.copyfile(fleet["path"], link)
        for key, source in (("row", results / str(row.get("harness_rows") or "-")),
                            ("samplers", raw / str(row.get("fast_file") or "-"))):
            if source.is_file():
                shutil.copyfile(source, folder / E1_CELL_FILES[key])
                files[key] = E1_CELL_FILES[key]
        for key, copy in (("commands", copy_rows), ("requests", copy_rows), ("parks", copy_lines),
                          ("freezes", copy_lines)):
            name = E1_CELL_FILES[key]
            if run_id and copy(results / name, folder / name, run_id) is not None:
                files[key] = name
        meta = {
            "schema": E1_CELL_SCHEMA, "setup": cell["setup"], "kind": kind, "tag": tag,
            "level": level_name(cell),
            "repeat": cell["seed"], "sessions": cell["level"],
            "burst": int(cell["kind"][len("burst"):]) if kind == "burst" else 0,
            "burst_instants_s": window.get("burst_instants_s", []),
            "window_start_s": window.get("window_start_s"), "window_end_s": window.get("window_end_s"),
            # The window and the instants are on the run clock: the fleet clock plus this zero, in s.
            "fleet_zero_s": window.get("fleet_zero_s"),
            # The fleet file by the link in the folder, and by its id and checksum in the table.
            "fleet_file": link.name, "workload_id": fleet["workload_id"],
            "workload_sha256": fleet["sha256"], "experiment_id": self.args.experiment_id,
            "run_id": run_id, "run_tag": run_tag, "void": int(row["void"]), "void_because": row["void_because"],
            "tuned_setting": row.get("screen_name") or None,
            "kernel_values": row.get("kernel_values") if cell["kind"] == "screen" else None,
            "floor_sessions": row.get("floor_vms") or None, "no_room_sessions": None,
            **{k: None if row.get(k) in ("", None) else row[k] for k in E1_CELL_VALUES},
            "files": files,
        }
        # The leak rule before the write: a cell file that the rule refuses is not written, and the cell is void.
        why = leak_problem(meta)
        if why:
            row["void"] = 1
            row["void_because"] = "; ".join(x for x in (row["void_because"], f"the cell file breaks the leak rule: {why}") if x)
            meta.update(void=1, void_because="the cell file broke the leak rule")
            print(f"E1 CELL FILE REFUSED by the leak rule ({why}); the cell is void", flush=True)
        name = "cell_void.json" if row["void"] else "cell.json"
        (folder / name).write_text(json.dumps(meta if not why else {k: meta[k] for k in (
            "schema", "setup", "kind", "level", "repeat", "run_id", "run_tag", "void", "void_because")}, indent=1) + "\n",
            encoding="utf-8")
        row["cell_dir"] = f"cells/{run_tag}"
        if cell["kind"] == "screen" and not row["void"]:
            self.screen_cells.append(folder)

    def finish_screen(self) -> None:
        """After the screen's cells: the rule's choice of the rows, printed and written into each cell file."""
        if not self.screen_file.exists():
            print("TUNED SCREEN: no cell of the screen ran, so the screen has no rows")
            return
        try:
            got = screen_choice(screen_rows(self.screen_file), load_tool(TREE_SCREEN_TOOL, "tuned_screen_tool"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError) as exc:
            print(f"TUNED SCREEN: the rows {self.screen_file} give no choice ({exc})")
            return
        for what in ("missing", "void"):
            if got[what]:
                print(f"TUNED SCREEN: {'no row' if what == 'missing' else 'a void cell'} for {', '.join(got[what])}: a "
                      "repeat takes these rows only with --tuned-reason")
        if got["choice"] is None:
            print(f"TUNED SCREEN: no choice: {got['why_not']}")
            return
        lines = got["choice"].lines()
        for line in lines:
            print(f"TUNED SCREEN: {line}")
        # The leak rule before the lines go into a cell file: lines that it refuses are not written there.
        why = leak_problem({"screen_choice_lines": lines})
        if why:
            print(f"TUNED SCREEN: the choice's lines are not written into the screen's cell files: the leak rule "
                  f"refuses them ({why}). The rows are in {self.screen_file}")
            return
        for folder in self.screen_cells:
            meta = read_json(folder / "cell.json")
            meta["screen_choice_lines"] = lines
            (folder / "cell.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        print(f"TUNED SCREEN: the rows are in {self.screen_file}. The repeats take them with --tuned-screen, and "
              "their run chooses again by the same rule")

    def left_out_e1(self, cell: dict, why: str) -> None:
        """A cell of the plan that does not run gets a row that says why."""
        row = e1_row_of(cell, self.setup_of(cell))
        row.update({"experiment_id": self.args.experiment_id, "not_run_because": why, "harness": self.args.harness})
        append_e1_row(self.rows_file, row)
        print(f"NOT RUN: seed {cell['seed']} E1 cell {cell['order']:02d} (set-up {cell['setup']} at {cell['level']}, "
              f"{cell['kind']}): {why}")

    def verdict(self, name: str, ok: bool, why: str) -> None:
        self.verdicts.append((name, ok, why))
        print(f"L0 RULE {name}: {'PASS' if ok else 'FAIL'}: {why}", flush=True)

    def commands_of(self, row: dict) -> list[dict]:
        return read_commands(self.args.results_dir / self.args.experiment_id / "commands.csv", row.get("run_id", ""))

    def judge_smoke_cell(self, cell: dict, row: dict) -> None:
        """The stop rules of L0 that read one cell."""
        name = f"{cell['group']}, set-up {cell['setup']}, {cell['level']} sessions"
        if row["void"]:
            self.verdict(name, False, f"void: {row['void_because']}")
            return
        # Two rules of every cell: the harness's two files have their clock columns, and a stand-in
        # that the cell used ended clean (exit code 0: every request was a call of the file, and none late).
        folder = self.args.results_dir / self.args.experiment_id
        missing = [f"{c} of {name_}" for name_, columns in E1_CLOCK_COLUMNS.items()
                   for c in columns if c not in csv_header(folder / name_)]
        self.verdict(f"{name}: clock columns", not missing,
                     "every clock column is in commands.csv and requests.csv" if not missing
                     else "missing: " + ", ".join(missing))
        real = _int(row, "e1_real_agents")  # 0 is a count, not "not written": it must not read as 48
        if cell["level"] > (E1_REAL_AGENTS if real is None else real):
            code = str(row.get("standin_exit_code") or "")
            self.verdict(f"{name}: the stand-in's end", code == "0",
                         "exit code 0, a clean end" if code == "0"
                         else f"exit code {code or 'not written'}: its end line is not clean")
        if cell["kind"] == "t4":
            late = nearest_rank(offer_lateness_ms(self.commands_of(row)), 0.95)
            ok = late is not None and late <= E1_T4_LATE_P95_MS
            self.verdict(f"T4 serves {cell['level']} sessions", ok,
                         f"the p95 lateness of their tool commands against the fleet file's times is "
                         f"{'none' if late is None else f'{late:.0f} ms'}, limit {E1_T4_LATE_P95_MS:g} ms")
        elif cell["kind"] == "ladder":
            thaws, restored = session_cycles(self.commands_of(row))
            if cell["setup"] in E1_FREEZE_SETUPS:
                ok, what = thaws >= E1_SMOKE_CYCLES, f"the most wakes from the drive of one session: {thaws}"
            else:
                swapped = row.get("pswpout_delta")
                ok = restored >= E1_SMOKE_CYCLES and swapped not in ("", None) and int(swapped) > 0
                what = (f"pswpout grew by {swapped if swapped not in ('', None) else 'an unknown count'}, the most "
                        f"tool steps of one session that brought memory back: {restored}")
            self.verdict(name, ok, f"{what}, needed {E1_SMOKE_CYCLES} (park, wake, park and wake one session)")
            if cell.get("tuned") == E1_SMOKE_SOFT_LIMIT:
                # The tuned cell under a soft limit: the setting was applied, memory.high was set, and the
                # cell came to its end with a row. A wake or a command past its limit is a count of
                # that row and never ends the cell; the pilot's tuned runs ended as harness errors.
                high = str(row.get("tuned_memory_high") or "")
                ok = str(row.get("tuned_applied") or "") == "1" and high not in ("", "max")
                self.verdict(f"{name}: the soft limit", ok,
                             f"tuned_applied {row.get('tuned_applied') or 'not written'}, memory.high "
                             f"{high or 'not written'}; counted, and none of them ended the cell: "
                             f"{row.get('failed_commands') or 0} failed commands, {row.get('wake_timeouts') or 0} "
                             f"wakes and {row.get('command_timeouts') or 0} commands past their limit, "
                             f"{row.get('lost_sessions') or 0} lost sessions")
        elif cell["kind"] == "ramp":
            late = _num(row.get("send_late_p99_ms"))
            self.verdict(name, late is not None and late <= E1_SMOKE_SEND_LATE_P99_MS,
                         f"send lateness p99 {row.get('send_late_p99_ms') or 'none'} ms, limit "
                         f"{E1_SMOKE_SEND_LATE_P99_MS:g} ms")
        elif cell["group"] == "gate under load":
            freezes = _int(row, "freezes") or 0
            self.verdict(name, freezes > 0, f"{freezes} freezes and {row.get('freeze_rollbacks') or 0} rollbacks "
                                            "with the gate on")
        else:
            self.verdict(name, True, "not void; the precondition of set-up 4's decision rule is read from this "
                                     "cell (C0), never from a repeat's cells")


def _num(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def e1_row_of(cell: dict, setup: dict) -> dict:
    return {"cell": f"E1_{cell['setup']}", "attempt": 1, "seed": cell["seed"], "cell_order": cell["order"],
            "e1_order": cell["order"], "e1_group": cell["group"], "e1_setup": cell["setup"], "e1_label": setup["label"],
            "e1_level_share": "" if cell["share"] is None else f"{cell['share']:.2f}", "e1_level": cell["level"],
            "e1_kind": cell["kind"], "e1_precondition_cell": cell.get("precondition", 0),
            "e1_guest_pad": setup.get("env", {}).get(E1_GUEST_PAD_ENV, ""),
            # A cell that names its own setting of set-up 1 (the screen, L0's tuned cell): the plan chose it.
            "tuned_chosen_by": "plan" if cell.get("tuned") else "",
            "gate_asked": setup["gate"], "reserve_asked": 1, "budget_rule": "E1: fixed limit", "c_before_a": 0}


def append_e1_row(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=E1_ROW_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in E1_ROW_COLUMNS})


def print_e1_levels(kernel_mib: float, levels: dict[float, int], source: str) -> None:
    floor = E1_LIMIT_MB / kernel_mib
    print(f"COMPUTED E1 levels: {kernel_mib:.3f} MiB of kernel memory for each live idle VM ({source}) -> floor "
          f"{E1_LIMIT_MB} / {kernel_mib:.3f} = {floor:.1f} VMs -> levels "
          + ", ".join(f"{s:.2f}: {levels[s]}" for s in E1_LEVEL_SHARES)
          + f" sessions (each share of the floor, to a multiple of {E1_LEVEL_STEP}, at most {E1_LEVEL_CAP}), and "
            f"{levels[E1_ALL_REAL]} sessions all on the real server")


def run_e1_plan(run: E1Run) -> int:
    """The 16-VM check, the levels, then the cells of each repeat once (or L0's cells). Returns the exit code."""
    try:
        run.fix_levels()
        for seed in run.seeds:
            cells = run.plan_of(seed)
            print(f"E1 ORDER seed {seed}: {e1_order_text(cells)}")
            i = 0
            while i < len(cells):
                cell = cells[i]
                run.stop_if_signalled()
                cut = e1_cut(cell, run.skip_setups, run.skip_shares)
                if cut:
                    run.left_out_e1(cell, cut)
                    i += 1
                    continue
                if run.server_start_mb is None:
                    # Only after a 16-VM check of L0 that gave no memory of the server: the group `server` would
                    # have no limit (memory.max max). No cell is measured that way, so C0 leaves no cell file.
                    why = ("the server's own memory at its start is not known (the 16-VM check gave none), so the "
                           "group `server` would run with no limit; the cell is not run")
                    if not any(name == "the server's limit" for name, _, _ in run.verdicts):
                        run.verdict("the server's limit", False, why)
                    run.left_out_e1(cell, why)
                    i += 1
                    continue
                if run.too_late(run.e1_slot(cell) or E1_CELL_OVERHEAD_S):
                    end = run.args.end_by.isoformat()
                    for rest in cells[i:]:
                        run.left_out_e1(rest, e1_cut(rest, run.skip_setups, run.skip_shares)
                                        or f"the hard end time {end} leaves no slot for it")
                    raise TimeoutError(f"the hard end time {end} leaves no slot for cell {cell['order']:02d} of seed "
                                       f"{seed}")
                row = run.run_e1_cell(cell)
                run.stop_if_signalled()
                if run.smoke:
                    run.judge_smoke_cell(cell, row)
                    # The fallback of the T4 check: 24 sessions, once, right after a T4 check that failed.
                    if cell["kind"] == "t4" and cell["level"] != E1_T4_FALLBACK and not run.verdicts[-1][1]:
                        cells.insert(i + 1, dict(cell, level=E1_T4_FALLBACK, group="T4 check, fallback"))
                if run.voids_in_a_row >= E1_VOIDS_END_MACHINE:
                    raise StopRun(4, f"{E1_VOIDS_END_MACHINE} void cells in a row ({', '.join(run.void_cells[-3:])}) "
                                     "end the machine")
                i += 1
    except TimeoutError as exc:
        print(f"STOPPED: {exc}.")
        return 5
    except StopRun as exc:
        print(f"STOPPED: {exc}.")
        return exc.code
    if run.smoke:
        failed = [name for name, ok, _ in run.verdicts if not ok]
        t4 = [name for name, ok, _ in run.verdicts if name.startswith("T4 serves") and ok]
        print("L0 T4: " + (f"{t4[0][len('T4 serves '):]} on the real server" if t4 else
                           f"neither 48 nor {E1_T4_FALLBACK} sessions: the fallback is the 3B model, in a new launch"))
        if failed:
            print(f"L0: a stop rule failed ({'; '.join(failed)}). The repeats do not start until a fix. "
                  f"Rows: {run.rows_file}")
            return 3
        print(f"L0: every stop rule passed. Rows: {run.rows_file}")
        return 0
    if run.void_cells:
        print(f"E1: ended with {len(run.void_cells)} void cell(s): {', '.join(run.void_cells)}. A void cell is filled "
              f"only by a replacement launch. Rows: {run.rows_file}")
        return 4
    print(f"E1: done. {run.cells_run} cells ran once each, none void. Rows: {run.rows_file}")
    return 0


def e1_dry_run(run: E1Run, bad: list[str]) -> int:
    """Print every check, the 16-VM check, the levels, and every cell of each repeat in its order."""
    args = run.args

    def lane(env: dict, agents: int, lines: bool) -> None:
        if run.guest_image is None:  # the first call of the run builds the guest image; the later ones do not
            run.guest_image = ""
        show_call(env, lane_command(args, agents))
        res = call_lane(args, env, agents, dry=True)
        if lines:
            for line in (res.stdout or "").splitlines():
                print("    " + line)
        if res.returncode != 0:
            print(f"    THE LANE REFUSES THESE SWITCHES (exit code {res.returncode}): "
                  + " | ".join((res.stdout or "").strip().splitlines()[-2:]))
        elif not lines:
            print("    the lane's print of this call: exit code 0")

    what = ("L0, the smoke launch" if run.smoke else "L1, the screen of set-up 1" if run.screen else
            "C, the packing run" if args.plan == "e1-packing" else
            f"E1 with packing {args.packing}" if args.packing else "E1")
    print(f"DRY RUN of the one-host script, plan {what}: it prints, and it makes, starts, stops and removes nothing.")
    for line in bad:
        print(f"CHECK THAT A REAL RUN WOULD FAIL: {line}")
    print(f"FIXED IN EVERY CELL: three groups below the parent {args.parent_cgroup}: `sandboxes` with memory.max "
          f"{E1_LIMIT_MB} MiB, `server` with memory.max by the rule (its own memory at its start + the CPU tier "
          f"{E1_TIER_BYTES // MIB} MiB + {E1_SERVER_SPARE_MB} MiB; now {run.server_max}), and `driver` for the "
          f"harness and the stand-in; the CPU tier {E1_TIER_BYTES} bytes; the GPU KV memory {args.kv_cache_memory} "
          f"bytes; arrival order in the server's queue (fcfs; the deadline key is off); {E1_REAL_AGENTS} sessions on "
          "the real server, all others on the stand-in; the harness's limits: a wake "
          f"{E1_WAKE_LIMIT_S} s, a guest command {E1_COMMAND_LIMIT_S} s, with its request file.")
    print("SET-UPS: " + "; ".join(
        f"{n} {run.setup(n)['label']} (overlay {run.overlay_path(run.setup(n)).name}, evict "
        f"{args.phase_level if s['evict'] == 'phase' else 'lru'}, gate {'on' if s['gate'] else 'off'}"
        + "".join(f", {k}={v} for the harness" for k, v in s.get("env", {}).items()) + ")"
        + (f" NOT RUN: {run.skip_setups[n]}" if n in run.skip_setups else "")
        for n, s in E1_SETUPS.items()))
    if run.tuned_choice is not None:
        for line in run.tuned_choice.lines():
            print(f"TUNED SCREEN ({args.tuned_screen}): {line}")
        for line in run.tuned_cut[1]:
            print(f"TUNED SCREEN, taken with --tuned-reason '{args.tuned_reason.strip()}': {line}")
    print("EACH CELL RUNS ONCE: a cell that is void does not run again (E-COLO-1's second run is off). "
          f"{E1_VOIDS_END_MACHINE} void cells in a row end the machine. A cell is void with no row of the harness, an "
          "exit code other than 0, a cut, a row whose fleet file or sandbox mode is not the plan's, or memory outside "
          f"the parent group that grew by more than {E1_OUTSIDE_GROWTH_MB} MiB (the swap area's bookkeeping of "
          f"{E1_SWAP_SLOT_BYTES} bytes a page is recorded and kept out of it).")
    print(f"DISK RULE: the harness's collector of KV files is {E1_KV_GC} in every cell (COPACK_KV_GC), and the row "
          f"says what ran. Before a cell the free space of {args.drive_mount} is read. The cell adds at most "
          f"{args.disk_snapshot_mib:g} MiB for each session of set-up {', '.join(E1_SNAPSHOT_SETUPS)}, "
          f"{args.disk_delta_mib:g} MiB for each session of the other set-ups that park a VM on the drive, and "
          f"{args.disk_kv_mib_s:g} MiB/s of KV files for each real session over the fleet file's horizon. A cell "
          f"that would leave under {args.disk_min_free_pct:g}% of the array free does not start, and a reading under "
          f"that during a cell (every {args.memory_sample_s:g} s) ends it. Both are void and no result of the "
          "set-up, as is a row with the end cause disk_full, and a row whose kv_gc_on is not 0 (the collector "
          "ran, or the row does not say).")
    print(f"SESSION ERRORS: the harness's row counts the sessions whose thread ended with an error that is not a "
          f"counted loss, by their server ({', '.join(E1_SESSION_ERRORS)}). A cell with stand-in sessions is void "
          "when the stand-in's count is above 0, whatever the row's end cause says: the stand-in or the harness "
          "failed or stalled, and such a session's later commands have no row. A lost session is a result and "
          "is not in the count. The real sessions' count is recorded and makes no cell void.")
    print(f"HARD END: {args.end_by.isoformat() if args.end_by else 'none given (--end-by)'}. A cell starts only if its "
          f"slot (the fleet file's horizon + {E1_CELL_OVERHEAD_S:g} s) ends before it. Else it and every later cell "
          "get a row that says so, and the run ends with exit code 5.")
    print("FLEET FILES: " + ("built before the first cell, and checked against the table: "
                             + " ".join(shlex.quote(c) for c in run.fleets_build_command()) if args.build_fleets
                             else f"read from {args.fleet_dir} (no --build-fleets)"))
    print("GUEST IMAGE: the first call of the run (COPACK_E1_BUILD_GUEST=1) builds it once from this tree, before "
          "its server. Every cell reads that image, and every row copies its record. No cell builds an image.")
    if run.screen:
        print("SCREEN: set-up 1 runs once with each candidate at the level "
              f"{E1_SCREEN_SHARE:.2f} of the floor: " + "; ".join(
                  f"{name} (overlay {run.overlay_path(run.setup('1', name)).name})" for name in E1_SCREEN)
              + ". After each cell one row goes into tuned_screen_<stamp>.csv, the file that --tuned-screen reads: "
              + ", ".join(E1_SCREEN_COLUMNS[:4]) + " (then " + ", ".join(E1_SCREEN_COLUMNS[4:]) + "). The failed "
              "share and the p95 are the headline measure's: a step's first command after "
              f"{E1_AFTER_IDLE_MS / 1000:g} s of idle or more, in the file's window, of the stand-in sessions; a "
              f"command that failed or took more than {E1_COMMAND_COUNTS_AS_MS / 1000:g} s counts as that time. "
              "kernel_values is the count of kernel values that the setting changes on this host, read before its "
              "cell (0 for untuned). A void cell's row has the failed share 1, so it cannot win. At the end the "
              "tree's rule of choice prints its lines.")
    elif "1" not in run.skip_setups:
        print(f"SET-UP 1: its setting {args.tuned_setting or '(none given)'} is chosen by the {run.tuned_chosen_by}"
              + ("." if run.tuned_choice is not None else f", with the reason '{args.tuned_reason.strip()}'. A real "
                 "run takes a name only with --tuned-reason, and writes it into the choice's record."))
    print(f"OPEN FILES: the harness and the stand-in run with a limit of {E1_OPEN_FILES}, soft and hard, in every "
          "cell (the lane's prlimit), and the cell's row records it.")
    print("BETWEEN TWO CELLS (the lane, COPACK_E1=1): the cell's files go with its record, the drive's free space is "
          "discarded (fstrim), and the page cache of the files that every VM reads is dropped before the next fleet. "
          "The time from the fleet's stop file to the lane's end is measured and printed for each cell.")
    print(f"SAMPLERS: every {E1_FAST_SAMPLE_S * 1000:g} ms pswpout of /proc/vmstat and read_bytes of the server's "
          f"processes; every {args.memory_sample_s:g} s memory.stat of the parent, the three children and the root, "
          "the bytes written to the drive, zswap's ratio and at the end KSM's counts; the drive each second.")
    print(f"=== E1 16-VM CHECK, before any repeat: {E1_CHECK_VMS} live VMs under the T4 check's limit of {J_CAP_MB} "
          f"MiB, slot {E1_CHECK_SLOT_S:g} s; the stand-in answers every session ({E1_CHECK_REAL_AGENTS} real "
          "sessions; the row and the check's file say answers_from standin), so the real server's speed cannot move "
          "a command; the real server still starts, and its own memory is read at its start; kernel memory of one VM = `kernel` in memory.stat of `sandboxes` / "
          f"{E1_CHECK_VMS} at the first sample at least {E1_AFTER_TOOLS_S:g} s after the last command's end and "
          f"before t0 + the file's horizon (the second reading). It counts with 16 verified sessions, 0 lost, 0 "
          f"freezes, 16 live at the peak and no pswpout growth since the first reading, at the first sample at or "
          f"after the harness's t0 ({E1_T0_COLUMN}, after its warm-up and settle, --settle-cap-s "
          f"{E1_CHECK_SETTLE_CAP_S}); else the check is void and the run stops. Both readings and "
          f"{', '.join(E1_KERNEL_PARTS)} at each go into the check's file. A row with no t0 leaves only the peak "
          "over the window, which is recorded and sets no level ===")
    if run.kernel_mib is None:
        try:
            print(f"  fleet {run.fleet_of_cell(run.check_cell())['workload_id']}")
        except (OSError, ValueError):
            print(f"  fleet NOT IN THE TABLE ({E1_KIND_EXPERIMENT['vm16']}, {E1_CHECK_VMS} sessions, seed "
                  f"{E1_CHECK_SEED})")
        lane(run.check_env(), E1_CHECK_VMS, True)
        kernel, source = E1_PREDICTED_KERNEL_MIB, "PREDICTED by the plan (S): a real run uses the 16-VM check's value"
    else:
        print("  no 16-VM check runs: --vm-kernel-mib gives its value")
        kernel, source = run.kernel_mib, "given by --vm-kernel-mib"
    try:
        run.levels = e1_levels(kernel)
    except ValueError as exc:
        print(f"THE DRY RUN STOPS HERE: {exc}")
        return 1
    print_e1_levels(kernel, run.levels, source)
    if run.smoke:
        print("L0 LEVELS: L0's own cells run at these draft levels, whose fleet files exist. The 16-VM check's value "
              "and the levels that follow from it are printed and written to the check's file, for the repeats.")
    shown: set[str] = set()
    for seed in run.seeds:
        cells = run.plan_of(seed)
        total = 0.0
        unknown = 0
        print(f"=== E1 {'L0' if run.smoke else 'L1 SCREEN' if run.screen else 'REPEAT'} seed {seed}: {len(cells)} "
              "cells. "
              + ("Their order is fixed." if run.smoke else
                 f"Untuned swap first, the candidates that can win in an order drawn from random.Random({seed}), "
                 "swapdrive last ===" if run.screen else
                 f"The groups in a fixed order; inside each group the order is drawn from random.Random({seed}) ==="))
        for cell in cells:
            setup = run.setup_of(cell)
            try:
                where = f"fleet {run.fleet_of_cell(cell)['workload_id']}"
            except (OSError, ValueError):
                where = f"fleet NOT IN THE TABLE ({E1_KIND_EXPERIMENT[cell['kind']]}, {cell['level']} sessions)"
            cut = e1_cut(cell, run.skip_setups, run.skip_shares)
            slot = run.e1_slot(cell)
            print(f"E1 CELL {cell['order']:02d}/{len(cells)} seed {seed} group '{cell['group']}' set-up {cell['setup']} "
                  f"({setup['label']}) level {cell['level']} "
                  f"({'a fixed count' if cell['share'] is None and cell['kind'] == 'main' else share_label(cell['share'])}) "
                  f"kind {cell['kind']} "
                  f"limit {cell.get('limit_mb', E1_LIMIT_MB)} MiB {where}"
                  + (f" NOT RUN: {cut}" if cut else f" slot {slot:g} s" if slot else " slot not known"))
            if cut:
                continue
            if slot:
                total += slot
            else:
                unknown += 1
            lane(run.cell_env(cell), cell["level"], cell["setup"] not in shown)
            shown.add(cell["setup"])
        order = e1_order_text(cells)
        print(f"E1 ORDER seed {seed}: {order}")
        print(f"E1 ORDER CHECKSUM seed {seed}: {hashlib.sha256(order.encode()).hexdigest()[:16]}")
        print(f"COMPUTED seed {seed}: the cells that run take {total:g} s ({total / 3600:.2f} h)"
              + (f", and {unknown} cell(s) have no fleet file in the table, so their time is not known" if unknown
                 else ""))
        print(f"COST seed {seed}: the cells that run take {total / 60:.1f} min, {total / 3600 * E1_USD_AN_HOUR:.2f} USD "
              f"at {E1_USD_AN_HOUR} USD an hour (the cells' slots only: no 16-VM check, no machine start)")
    if run.smoke:
        print(f"L0 STOP RULES: the 16-VM check gives its values; the T4 check: the p95 lateness of the real sessions' "
              f"tool commands against the fleet file's times is {E1_T4_LATE_P95_MS:g} ms or less with 48 sessions, "
              f"else with {E1_T4_FALLBACK}, else the 3B model in a new launch; the ladder under {args.smoke_limit_mb} "
              f"MiB: one session of each set-up parked and woken {E1_SMOKE_CYCLES} times or more (a swap line: swapped "
              f"out, and {E1_SMOKE_CYCLES} steps of one session that brought memory back); the tuned cell under a "
              f"soft limit (set-up 1 with {E1_SMOKE_SOFT_LIMIT}, on the ladder's file and limit): the same rule, the "
              "setting applied and memory.high set, and a row at its end, with every wake or command past its limit "
              "as a count of that row; the ramp-only cell: send "
              f"lateness p99 {E1_SMOKE_SEND_LATE_P99_MS:g} ms or less; the cell with the gate on: one freeze or more; "
              "no cell void. C0 is the cell that the precondition of set-up 4's decision rule is read from, never a "
              "repeat's cell.")
        print(f"L0 HARD END: {E1_SMOKE_HARD_END_MIN} minutes after the start when --end-by is not given. L0's "
              f"longest path, with the T4 check's fallback: the 16-VM check's slot {E1_CHECK_SLOT_S:g} s, the cells "
              f"above, and one more T4 cell, plus {E1_SMOKE_BOOT_MIN} minutes for the machine's start.")
    print(f"DRY RUN END of the one-host script, plan {what}: nothing was made, started, stopped or removed.")
    return 0


def e1_main(args, seeds: list[int]) -> int:
    if args.plan == "e1-smoke" and args.end_by is None:
        args.end_by = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=E1_SMOKE_HARD_END_MIN)
    run = E1Run(args, seeds, e1_skips(args))
    bad = run.own_checks()
    if args.dry_run:
        return e1_dry_run(run, bad)
    built = False
    if not bad and args.build_fleets is not None:
        # Before the first cell: the fleet files from the trace. A file that is not the table's stops the run.
        bad, built = run.build_fleets(), True
    if not bad:
        bad = lane_checks(args, run.check_kinds())
    if bad:
        for line in bad:
            print(f"CHECK FAILED: {line}", file=sys.stderr)
        print("Nothing was started or stopped." + (f" The fleet files are in {args.fleet_dir}." if built else
                                                     " Nothing was made or removed."), file=sys.stderr)
        return 1
    for name, why in sorted(run.skip_setups.items()):
        print(f"NOT RUN: set-up {name}: {why}")
    print("CHECKS OK: every check has passed.")
    # The one folder that the run makes, after every check (as main makes the folders of E-COLO-1).
    os.makedirs(args.results_dir / args.experiment_id, exist_ok=True)
    if "1" not in run.skip_setups and not run.screen:
        # Who chose set-up 1's setting goes into the run's record, beside its rows: the screen's rule
        # with its lines, or the name on the command line with the reason that was given for it.
        record = run.tuned_record()
        for line in record.get("lines", [f"chosen by name: {args.tuned_setting}: {record['reason']}"]):
            print(f"TUNED SCREEN: {line}")
        path = args.results_dir / args.experiment_id / f"one_host_e1_tuned_choice_{run.stamp}.json"
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"TUNED SCREEN: set-up 1 runs {args.tuned_setting}, chosen by the {record['chosen_by']}. The choice is "
              f"in {path}")

    def on_signal(signum, _frame) -> None:
        run.signal = signum

    old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        code = run_e1_plan(run)
        if run.screen:
            run.finish_screen()
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
    if not run.last_copies() and code == 0:
        code = 7
    return code


# --- Test C: the eviction rules against each other on eight real servers of one host. ---
#
# --plan c8 is one launch of test C: one Latin square of eight cells. --plan c8-smoke is its smoke.
# One call of the lane starts one server on each GPU, each with its own rule, CPU tier, KV folder and
# file-tier switch (the lane's COPACK_C switches). In a cell of c8 server g gets the sessions
# 48g to 48g + 47 of the fleet file, so a session group, a GPU and a server have one index.

C8_PLANS = ("c8", "c8-smoke")
C8_EXPERIMENT_IDS = {"c8": "E64", "c8-smoke": "E64s"}
# The default table of the built fleet files, by plan. C's lines have their own table, because the tests of
# fleets.manifest hold each of its seed groups to seeds from 42 with no gap.
E1_FLEETS_TABLE = Path("benchmarks/trace_replay/fleets.built")
C8_FLEETS_TABLE = Path("benchmarks/trace_replay/fleets_c8.built")
C8_SEEDS = (2001, 2002, 2003)  # launch 1, launch 2, and the seed of one replacement launch
C8_SMOKE_SEED = 2000
C8_SERVERS = 8
C8_GROUP_SESSIONS = 48  # sessions a server; --group-sessions 24 is the cut of every server to 24
C8_GROUP_CHOICES = (48, 24)
C8_TIER2_GIB_RANGE = (4, 16)  # --tier2-gib: the tier of conditions 2 to 7, a whole number of GiB
C8_HORIZON_S = 1200.0
C8_STEP_S = 180.0  # the time that a call with no fleet file (the restart step, the probe alone) is given
# A start of eight servers may take up to 855 s, and a slot plans 150 s for it. A call with no fleet file is short,
# so its slot times --slot-limit-factor would cut a slow start. Such a call is cut no earlier than its slot plus
# the difference. A call with a fleet file keeps its limit: its horizon times the factor leaves that room.
C8_SLOW_START_S = 855.0
C8_PLANNED_START_S = 150.0
C8_NO_FLEET_EXTRA_S = C8_SLOW_START_S - C8_PLANNED_START_S
# The smoke's steps, in the plan's order. --smoke-calls runs a part of them, in this order.
C8_SMOKE_STEPS = ("full", "restart", "probe_alonea", "probe_aloneb", "probe_busy")
C8_SMALL_TIER = 3 * GIB
C8_BIG_TIER = 16 * GIB
C8_CORRECTED_ORDERS = ("think_as_acting", "none")
C8_HOLD_RELOAD_S_PER_BLOCK = "0.0225"  # ttl_hold's constant, given to every server
C8_SB_CAP_MB = 393216  # the harness's --sandbox-ram-mb: the host's 384 GiB. The lane writes max into memory.max
C8_OOM_SCORE_ADJ = -900
C8_BASE_PORT = 8000
C8_KV_ROOT = "/mnt/nvme/coloc/kvcache"  # the lane takes only <this>/s<i> as the KV folder of server i
C8_SHM_FORM = "/dev/shm/coloc_phase_table_s{i}.shm"
C8_OVERLAY = "overlay_c8.json"  # {"sandbox_mode": "dram"}: every VM stays live, nothing is parked or swapped
C8_SANDBOX_MODE = "dram"
C8_CPU_KV_BYTES = 3 * GIB  # the lane's own default of COPACK_CPU_KV_BYTES, which a C cell does not read
C8_SERVERS_SCHEMA = "copack-c8-servers/1"
C8_PROBE_SCHEMA = "copack-c8-probe/1"
C8_CELL_SCHEMA = "copack-c8-cell/1"
C8_HOST_SCHEMA = "copack-c8-host/1"
# C's cell files have names of their own: E1's reader reads every cell.json and cell_void.json under its
# runs folder.
C8_CELL_FILE, C8_CELL_VOID_FILE = "c8_cell.json", "c8_cell_void.json"
# The fleet file of a call, by the call's kind: the experiment name in the table of built fleet files.
C8_FLEET_EXPERIMENT = {"cell": "C8", "smoke_full": "C8-smoke", "smoke_probe_busy": "C8-probe"}
# The files of a cell's folder, by their key in the cell file's `files`.
C8_CELL_FILES = {"row": "messy_real_world_stress.csv", "commands": "commands.csv", "parks": "parks.jsonl",
                 "calls": "calls.csv", "servers": "servers.csv", "metrics": "metrics.csv", "host": "host.csv",
                 "probe": "probe.csv"}
# The switches that only a C cell sets. No call inherits them from the shell.
C8_LANE_SWITCHES = ("COPACK_C", "COPACK_C_GPUS", "COPACK_C_PORTS", "COPACK_C_RULES", "COPACK_C_TIER_BYTES",
                    "COPACK_C_FILE_TIER", "COPACK_C_KV_DIRS", "COPACK_C_PHASE_SHMS", "COPACK_HOLD_RELOAD_S_PER_BLOCK",
                    "COPACK_C_OOM_SCORE_ADJ", "COPACK_C_SERVERS_FILE", "COPACK_C_PROBE", "COPACK_C_PROBE_ONLY")
# The scripted probe of the smoke. Its prompts are the filler text of each step's seed and size. The sizes are
# set, not measured. The filler makes about one server token for each 1.56 characters (an estimate), so a
# prompt of 30,400 characters is at most 20,000 server tokens at the fleets' 1.52 characters a token, under the
# servers' 28,672. A block holds 256 tokens: the GPU cache holds 293 blocks (75,008 tokens), the 3 GiB tier 219
# (56,064) and the 16 GiB tier 299,520 tokens. Six fills (120,000 tokens) push the prompt out of the GPU cache
# and leave it in the 16 GiB tier; ten fills push it out of the 3 GiB tier too. Each answer's cached_tokens
# shows whether its case held. shortcut: sizes from an estimate of the token unit; the smoke's probe
# rows show the real counts, and a size moves here if they do not agree with the cases.
C8_PROBE_CHARS = 30400
C8_PROBE_MAX_TOKENS = 16
C8_PROBE_FILL = 6  # fills that push the probe prompt out of the GPU cache into the 16 GiB tier
C8_PROBE_FILL_SMALL = 10  # fills that push it out of the GPU cache and out of the 3 GiB tier
C8_PROBE_ROUNDS = 3  # three CPU-tier hits for the median of the 10% rule
C8_PROBE_SMALL_ROUNDS = 1  # one miss of the small tier, inside the step's 6.5 minutes
C8_PROBE_SEED = 5000
C8_PROBE_BUSY_AFTER_S = 300.0  # the busy probe starts when every session of the busy servers has started
C8_RESTART_CHARS = 2000
C8_RESTART_SEED = 7000
# The probe's own server: one server with no file tier and a 16 GiB tier. It runs vLLM's LRU order
# (lru_logged), so that which blocks leave each cache follows from the sizes above and from no phase table.
C8_PROBE_SERVER = {"rule": "lru_logged", "tier_bytes": C8_BIG_TIER, "file_tier": 0}


def c8_conditions(corrected: str, tier2: int = C8_BIG_TIER) -> tuple[dict, ...]:
    """The eight conditions. Condition 5 is the corrected order, or ttl_hold with a file tier without it.
    Conditions 0 and 1 have the 3 GiB tier, conditions 2 to 7 the second tier `tier2` (16 GiB by default)."""
    if corrected not in C8_CORRECTED_ORDERS:
        raise ValueError(f"the corrected order is {' or '.join(C8_CORRECTED_ORDERS)}, got '{corrected}'")

    def cond(rule: str, tier: int, file_tier: int) -> dict:
        return {"rule": rule, "tier_bytes": tier, "file_tier": file_tier}

    five = cond("think_as_acting", tier2, 0) if corrected == "think_as_acting" else cond("ttl_hold", tier2, 1)
    return (cond("phase_eta_v1", C8_SMALL_TIER, 0), cond("lru_logged", C8_SMALL_TIER, 0),
            cond("phase_eta_v1", tier2, 0), cond("lru_logged", tier2, 0), cond("ttl_hold", tier2, 0),
            five, cond("phase_eta_v1", tier2, 1), cond("lru_logged", tier2, 1))


def c8_square(seed: int) -> tuple[list[int], list[int]]:
    """A launch's square from two string-seeded draws of its seed: (perm, order).

    In cell c, server g runs condition perm[(g + c) % 8]. The cells run in the order `order`: order[k] is the
    cell that runs at place k.
    """
    perm, order = list(range(C8_SERVERS)), list(range(C8_SERVERS))
    random.Random(f"{seed}:conditions").shuffle(perm)
    random.Random(f"{seed}:cells").shuffle(order)
    return perm, order


def c8_spec(server: int, condition: int | None, values: dict, sessions: int) -> dict:
    return {"server": server, "condition": condition, "rule": values["rule"], "tier_bytes": values["tier_bytes"],
            "file_tier": values["file_tier"], "sessions": sessions}


def c8_call(plan: str, kind: str, seed: int, order: int, step: str, specs: list[dict], *, cell: int | None = None,
            probe: dict | None = None) -> dict:
    fleet = C8_FLEET_EXPERIMENT.get(kind)
    return {"plan": plan, "kind": kind, "seed": seed, "cell": cell, "order": order, "step": step, "fleet": fleet,
            "sessions": sum(s["sessions"] for s in specs), "horizon_s": C8_HORIZON_S if fleet else None,
            "servers": specs, "probe": probe}


def c8_plan(seed: int, corrected: str, group: int = C8_GROUP_SESSIONS, tier2: int = C8_BIG_TIER) -> list[dict]:
    """The eight cells of a launch, in their run order. Each server gets `group` sessions."""
    perm, order = c8_square(seed)
    conds = c8_conditions(corrected, tier2)
    return [c8_call("c8", "cell", seed, place, f"{place:02d}",
                    [c8_spec(g, perm[(g + c) % C8_SERVERS], conds[perm[(g + c) % C8_SERVERS]], group)
                     for g in range(C8_SERVERS)], cell=c)
            for place, c in enumerate(order)]


def c8_probe_steps(server: int, small: bool) -> list[dict]:
    """The probe's steps on one server. Each round: a miss, a GPU hit, the fills, a CPU-tier hit. With a tier too
    small to hold the prompt: a miss, the fills, and the prompt again, a miss of the small tier."""
    steps: list[dict] = []
    for r in range(C8_PROBE_SMALL_ROUNDS if small else C8_PROBE_ROUNDS):
        seed = C8_PROBE_SEED + 100 * r + (50 if small else 0)
        fills = C8_PROBE_FILL_SMALL if small else C8_PROBE_FILL
        cases = [("miss", seed)] + ([] if small else [("gpu_hit", seed)]) + \
            [("fill", seed + 1 + k) for k in range(fills)] + [("miss_small_tier" if small else "cpu_hit", seed)]
        steps += [{"step": len(steps) + i, "server": server, "case": case, "seed": s, "prompt_chars": C8_PROBE_CHARS,
                   "max_tokens": C8_PROBE_MAX_TOKENS} for i, (case, s) in enumerate(cases)]
    return steps


def c8_smoke_calls(text: str | None) -> tuple[str, ...]:
    """The steps of --smoke-calls: names of the smoke's steps with commas between them, each once, in the plan's
    order. None is every step. Raises ValueError with the reason."""
    if text is None:
        return C8_SMOKE_STEPS
    names = text.split(",")
    known = ", ".join(C8_SMOKE_STEPS)
    for name in names:
        if name not in C8_SMOKE_STEPS:
            raise ValueError(f"--smoke-calls: '{name}' is no step of the smoke ({known})")
    if len(set(names)) != len(names):
        twice = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"--smoke-calls names {', '.join(twice)} more than once: each step runs at most once")
    if names != [n for n in C8_SMOKE_STEPS if n in names]:
        raise ValueError(f"--smoke-calls '{text}' is not in the plan's order ({known})")
    return tuple(names)


def c8_smoke_plan(seed: int, corrected: str, group: int = C8_GROUP_SESSIONS, tier2: int = C8_BIG_TIER,
                  steps: tuple[str, ...] = C8_SMOKE_STEPS) -> list[dict]:
    """The smoke's calls in their order: the full cell, the restart step, the probe alone (two calls: the
    16 GiB tier, then the 3 GiB tier after a restart), and the probe beside seven busy servers. Only the steps
    of `steps` run, and a call's `order` is its place among them.

    The full cell runs all eight conditions: server g runs condition g. The restart step starts that layout
    again with one short prompt for each server and no harness. The probe's own server keeps its 16 GiB tier
    whatever `tier2` is, so that its sizes hold.
    """
    conds = c8_conditions(corrected, tier2)
    full = [c8_spec(g, g, conds[g], group) for g in range(C8_SERVERS)]
    restart = [dict(s, sessions=0) for s in full]
    hello = [{"step": g, "server": g, "case": "miss", "seed": C8_RESTART_SEED + g, "prompt_chars": C8_RESTART_CHARS,
              "max_tokens": 1} for g in range(C8_SERVERS)]
    alone = [c8_spec(0, None, C8_PROBE_SERVER, 0)]
    small = [c8_spec(0, None, dict(C8_PROBE_SERVER, tier_bytes=C8_SMALL_TIER), 0)]
    busy = alone + [c8_spec(g, None, conds[g], group) for g in range(1, C8_SERVERS)]
    every = [
        c8_call("c8-smoke", "smoke_full", seed, 0, "full", full),
        c8_call("c8-smoke", "smoke_restart", seed, 1, "restart", restart, probe={"start_after_s": 0.0, "steps": hello}),
        c8_call("c8-smoke", "smoke_probe_alone", seed, 2, "probe_alonea", alone,
                probe={"start_after_s": 0.0, "steps": c8_probe_steps(0, small=False)}),
        c8_call("c8-smoke", "smoke_probe_alone", seed, 3, "probe_aloneb", small,
                probe={"start_after_s": 0.0, "steps": c8_probe_steps(0, small=True)}),
        c8_call("c8-smoke", "smoke_probe_busy", seed, 4, "probe_busy", busy,
                probe={"start_after_s": C8_PROBE_BUSY_AFTER_S, "steps": c8_probe_steps(0, small=False)}),
    ]
    return [dict(call, order=place) for place, call in enumerate(c for c in every if c["step"] in steps)]


def c8_lane_n(call: dict) -> int:
    """The lane's one fleet size: the call's sessions, or for a call with no harness its count of servers."""
    return call["sessions"] if call["fleet"] else len(call["servers"])


def c8_servers(call: dict, tag: str, n: int, raw: Path, runtime: str) -> list[dict]:
    """The servers file's list, in index order. The lane's lists are made from this one list."""
    out = []
    for s in sorted(call["servers"], key=lambda s: s["server"]):
        i = s["server"]
        out.append({"server": i, "gpu": i, "port": C8_BASE_PORT + i, "base_url": f"http://127.0.0.1:{C8_BASE_PORT + i}",
                    "condition": s["condition"], "rule": s["rule"], "tier_bytes": s["tier_bytes"],
                    "file_tier": s["file_tier"], "sessions": s["sessions"], "kv_dir": f"{C8_KV_ROOT}/s{i}",
                    "phase_shm": C8_SHM_FORM.format(i=i), "server_log": str(raw / f"vllm_fc_pathfinder_{tag}_n{n}_s{i}.log"),
                    "stats_file": str(raw / f"stats_fc_pathfinder_{runtime}_{tag}_s{i}.json")})
    return out


def c8_write_servers(path: Path, servers: list[dict]) -> Path:
    """Write one call's servers file, in its folder (made when it is not there). The lane's checks and the call
    write it with this one function, so both have the same bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": C8_SERVERS_SCHEMA, "servers": servers}, indent=1) + "\n", encoding="utf-8")
    return path


C8_SERVER_PATH_KEYS = ("base_url", "kv_dir", "phase_shm", "server_log", "stats_file")


def c8_lane_lists(servers: list[dict]) -> dict:
    """The lane's lists of a call, one entry for each server of the servers file, in its order."""
    def join(key: str) -> str:
        return ",".join(str(s[key]) for s in servers)

    return {"COPACK_C_GPUS": join("gpu"), "COPACK_C_PORTS": join("port"), "COPACK_C_RULES": join("rule"),
            "COPACK_C_TIER_BYTES": join("tier_bytes"), "COPACK_C_FILE_TIER": join("file_tier"),
            "COPACK_C_KV_DIRS": join("kv_dir"), "COPACK_C_PHASE_SHMS": join("phase_shm")}


def c8_server_max_mb(own_mb: float, servers: list[dict]) -> int:
    """memory.max of the group `server` in MiB: for each server its own memory at its start, its CPU tier, and
    1 GiB, as E1's rule for one server (server_max_mb)."""
    return int(len(servers) * (own_mb + E1_SERVER_SPARE_MB) + sum(s["tier_bytes"] for s in servers) / MIB + 0.999)


def c8_seed_problem(plan: str, seeds: list[int]) -> str:
    if plan == "c8" and (len(seeds) != 1 or seeds[0] not in C8_SEEDS):
        return (f"--plan c8 runs one seed a call: 2001 (launch 1), 2002 (launch 2) or 2003 (a replacement launch); "
                f"got {','.join(map(str, seeds))}")
    if plan == "c8-smoke" and seeds != [C8_SMOKE_SEED]:
        return f"--plan c8-smoke runs the seed {C8_SMOKE_SEED} only; got {','.join(map(str, seeds))}"
    return ""


def c8_cut_24(commands: list[dict], fleet: dict | None, servers: list[dict]) -> tuple[int, list]:
    """The cut to 24 sessions of the smoke's full cell: 1 when the p95 offer lateness of the tool
    commands of any server's sessions is above E1's limit, or cannot be read. E1's own functions read it.
    Returns (cut, the p95 of each server in index order), the second for tests only: no line prints it."""
    agents = [str(a.get("agent_id")) for a in (fleet or {}).get("agents", [])]
    p95s, start = [], 0
    for s in servers:
        ids = set(agents[start:start + s["sessions"]])
        start += s["sessions"]
        p95s.append(nearest_rank(offer_lateness_ms([r for r in commands if r.get("agent_id") in ids]), 0.95))
    return int(any(p is None or p > E1_T4_LATE_P95_MS for p in p95s)), p95s


# The host sampler: one row each second, from the lane's start file to its stop file.
C8_HOST_COLUMNS = ("schema", "sample_mono_ms", "mem_available_mb", "shm_size_mb", "shm_used_mb", "guest_rss_max_mb",
                   "guests", "pswpout", "array_total_mb", "array_used_mb",
                   *(f"server_mem_mb_s{i}" for i in range(C8_SERVERS)), *(f"kv_dir_mb_s{i}" for i in range(C8_SERVERS)))


def guest_rss_kb(proc_root: Path) -> list[int]:
    """VmRSS in KiB of each Firecracker process (comm `firecracker`)."""
    out = []
    try:
        entries = [e for e in os.listdir(proc_root) if e.isdigit()]
    except OSError:
        return out
    for entry in entries:
        try:
            if Path(proc_root, entry, "comm").read_text(encoding="utf-8").strip() != "firecracker":
                continue
            for line in Path(proc_root, entry, "status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    out.append(int(line.split()[1]))
                    break
        except (OSError, ValueError, IndexError):
            pass  # a process that ended between the list and the read
    return out


def _mb(n_bytes: int | None) -> float | str:
    return "" if n_bytes is None else round(n_bytes / MIB, 1)


def c8_host_sample(proc_root: Path, shm_mount: Path, drive_mount: Path, server_groups: dict[int, Path],
                   kv_dirs: dict[int, Path]) -> dict:
    """One row of host.csv. A value that was not read is the empty string."""
    info = host_meminfo(proc_root)
    row = {"schema": C8_HOST_SCHEMA, "sample_mono_ms": mono_ms(time.monotonic_ns()),
           "mem_available_mb": _mb(info.get("MemAvailable"))}
    for prefix, mount in (("shm", shm_mount), ("array", drive_mount)):
        try:
            usage = shutil.disk_usage(mount)
            size, used = usage.total, usage.used
        except OSError:
            size = used = None
        row[f"{prefix}_{'size' if prefix == 'shm' else 'total'}_mb"], row[f"{prefix}_used_mb"] = _mb(size), _mb(used)
    rss = guest_rss_kb(proc_root)
    row.update({"guest_rss_max_mb": round(max(rss) / 1024, 1) if rss else "", "guests": len(rss),
                "pswpout": read_pswpout(proc_root)})
    for i in range(C8_SERVERS):
        try:
            current = int(Path(server_groups[i], "memory.current").read_text(encoding="utf-8").strip())
        except (KeyError, OSError, ValueError):
            current = None
        row[f"server_mem_mb_s{i}"] = _mb(current)
        row[f"kv_dir_mb_s{i}"] = _mb(folder_bytes(kv_dirs[i])) if i in kv_dirs else ""
    if row["pswpout"] is None:
        row["pswpout"] = ""
    return {k: row[k] for k in C8_HOST_COLUMNS}


def watch_host(start_file: Path, stop_file: Path, done: threading.Event, csv_path: Path, out: dict, sample,
               period_s: float = 1.0) -> None:
    """Between the lane's start file and its stop file, every `period_s`: one row of `sample()` into host.csv."""
    rows: list[dict] = []
    while not done.is_set() and not start_file.exists():
        time.sleep(0.02)
    if start_file.exists():
        while True:
            t = time.monotonic()
            rows.append(sample())
            if done.is_set() or stop_file.exists():
                break
            done.wait(max(0.0, period_s - (time.monotonic() - t)))
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=C8_HOST_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        written = csv_path.name
    except OSError:
        written = ""

    def values(key: str) -> list[float]:
        return [float(r[key]) for r in rows if r.get(key) not in ("", None)]

    swaps, avail, rss, shm = values("pswpout"), values("mem_available_mb"), values("guest_rss_max_mb"), values("shm_used_mb")
    out.update({"host_samples": len(rows), "host_file": written,
                "pswpout_delta": int(swaps[-1] - swaps[0]) if swaps else None,
                "mem_available_low_mb": min(avail) if avail else "", "guest_rss_max_mb": max(rss) if rss else "",
                "shm_used_peak_mb": max(shm) if shm else ""})


def read_oom_kill_count(proc_root: Path) -> int | None:
    """The count of processes that the kernel's OOM killer ended since the boot (oom_kill of /proc/vmstat).
    None when the file or the line cannot be read."""
    try:
        for line in Path(proc_root, "vmstat").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(" ")
            if key == "oom_kill":
                return int(value)
    except (OSError, ValueError):
        pass
    return None


def c8_other_rules(servers: list[dict], raw: Path, hold: str = C8_HOLD_RELOAD_S_PER_BLOCK) -> list[str]:
    """The servers whose stats file does not show the rule that the call names for them, each as a few words:
    the file's `mode` is another rule, or the file is missing or cannot be read. A ttl_hold server's file also
    shows ttl_hold's constant as the lane was given it (`hold`): a file with no value or another value counts."""
    out = []
    for s in servers:
        stats = read_json(raw / Path(s["stats_file"]).name)
        # A file that holds JSON and no object (a list, a text, a number) shows no rule, as a file that is
        # missing, empty or cut does.
        if not isinstance(stats, dict) or not stats:
            out.append(f"s{s['server']} has no stats file that can be read")
        elif stats.get("mode") != s["rule"]:
            out.append(f"s{s['server']} shows {stats.get('mode') or 'no rule'} and the cell names {s['rule']}")
        elif s["rule"] == "ttl_hold" and stats.get("hold_reload_s_per_block") != float(hold):
            got = stats.get("hold_reload_s_per_block")
            out.append(f"s{s['server']} ran ttl_hold with the constant {'none' if got is None else got} and the lane "
                       f"was given {hold}")
    return out


def c8_void(harness_row: dict | None, code: int, cut: bool, *, harness: bool, expect_sha: str, disk: str = "",
            swap_total_mb: float | None = None, probe: bool = False, probe_rows: bool = True,
            pswpout_delta: int | None = None, oom_kill_delta: int | None = None,
            other_rule: list[str] | None = None) -> list[str]:
    """Why a call of test C is void. A lost session is a result: the
    analysis reads it. A void cell makes every pair void that has a server-cell in it; the analysis applies that."""
    why = [disk] if disk else []
    if harness and harness_row is None:
        why.append(f"no row of the harness; exit code {code}")
    elif code != 0:
        why.append(f"exit code {code}")
    if cut:
        why.append("the call of the lane was cut")
    if harness_row is not None:
        if harness_row.get("end_cause") == "disk_full":
            why.append("the harness's row has the end cause disk_full: the drive array was full during the cell")
        ran = str(harness_row.get("kv_gc_on", "")).strip()
        if ran != "0":
            why.append("the collector of KV files was asked off (COPACK_KV_GC), and the harness's row "
                       + (f"has kv_gc_on {ran}: the collector ran in the cell" if ran
                          else "does not say that it was off (no kv_gc_on)"))
        deleted = _int(harness_row, "kv_gc_files_deleted")
        if deleted is None or deleted > 0:
            why.append("the harness's row " + ("gives no kv_gc_files_deleted" if deleted is None
                                               else f"has kv_gc_files_deleted {deleted}: KV files were deleted"))
        if expect_sha and harness_row.get("workload_sha") != expect_sha:
            why.append(f"the row's workload_sha is {harness_row.get('workload_sha') or 'empty'}, the planned fleet "
                       f"file's {expect_sha}")
        if harness_row.get("sandbox_mode") != C8_SANDBOX_MODE:
            why.append(f"the row's sandbox_mode is {harness_row.get('sandbox_mode') or 'empty'}, the overlay's "
                       f"{C8_SANDBOX_MODE}")
    if swap_total_mb is not None and swap_total_mb > 0:
        why.append(f"SwapTotal was {swap_total_mb:g} MiB at the cell's start: a C cell runs with no swap")
    if pswpout_delta is not None and pswpout_delta > 0:
        why.append(f"pswpout grew by {pswpout_delta} pages during the cell: a C cell swaps nothing out")
    if oom_kill_delta is not None and oom_kill_delta > 0:
        why.append(f"oom_kill grew by {oom_kill_delta} during the call: the kernel's OOM killer ended a process on "
                   "the host")
    if probe and not probe_rows:
        why.append("the probe wrote no rows (its rows file is missing)")
    if other_rule:
        why.append("a server's stats file does not show the rule that the cell names: " + ", ".join(other_rule))
    return why


C8_COLUMNS = ("c8_plan", "c8_kind", "c8_step", "c8_cell", "c8_order", "corrected_order", "c8_servers", "server_max_mb",
              "swap_total_mb", "pswpout_delta", "host_samples", "mem_available_low_mb", "guest_rss_max_mb",
              "shm_used_peak_mb", "start_s", "stop_s", "empty_s", "cut_24", "run_id", "void", "void_because", "cell_dir",
              "kv_gc_asked", "kv_gc_on", "kv_gc_files_deleted", "nvme_used_pct", "lost_sessions", "disk_total_mb",
              "disk_free_before_mb", "disk_adds_kv_mb", "disk_free_after_pct", "disk_free_low_pct", "disk_readings",
              "disk_read_failures", "oom_kill_delta", "smoke_calls")
C8_ROW_COLUMNS = (*ROW_COLUMNS, *C8_COLUMNS)


def c8_servers_text(specs: list[dict]) -> str:
    """The servers of a call in one cell of the rows file: s<i>:c<condition>:<rule>:<tier MiB>:<file tier>:<sessions>."""
    return " ".join(f"s{s['server']}:c{'-' if s['condition'] is None else s['condition']}:{s['rule']}:"
                    f"{s['tier_bytes'] // MIB}:{s['file_tier']}:{s['sessions']}" for s in specs)


def append_c8_row(path: Path, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=C8_ROW_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in C8_ROW_COLUMNS})


class C8Run(Run):
    """One launch of test C (--plan c8: the eight cells of one square) or its smoke (--plan c8-smoke)."""

    def __init__(self, args, seeds: list[int]) -> None:
        super().__init__(args, seeds, {})
        self.smoke = args.plan == "c8-smoke"
        kind = "c8_smoke" if self.smoke else "c8"
        self.rows_file = args.results_dir / args.experiment_id / f"one_host_{kind}_rows_{self.stamp}.csv"
        self.server_start_mb: float | None = args.server_start_mb
        self.guest_image: str | None = None
        self.voids_in_a_row = 0
        self.void_cells: list[str] = []
        self._table: list[dict] | None = None
        self.read_disk = lambda: disk_space(str(args.drive_mount))
        self.limit_floor_s = 0.0  # the least time limit of the call that runs now (call_floor_s)

    def plan_of(self, seed: int) -> list[dict]:
        if self.smoke:
            return c8_smoke_plan(seed, self.args.corrected_order, self.args.group_sessions, self.tier2,
                                 self.args.smoke_calls)
        return c8_plan(seed, self.args.corrected_order, self.args.group_sessions, self.tier2)

    def limit(self, slot_s: float) -> float:
        """The time limit of one call of the lane: its slot times the factor, for a call with no fleet file at
        least its slot plus the room for a slow start of the servers, and never past the hard end."""
        limit = max(slot_s * self.args.slot_limit_factor, self.limit_floor_s)
        if self.args.end_by is not None:
            limit = min(limit, (self.args.end_by - dt.datetime.now(dt.timezone.utc)).total_seconds())
        return max(1.0, limit)

    def call_floor_s(self, call: dict) -> float:
        """The least time limit of a call: for a call with no fleet file its slot plus the room for a slow start."""
        return 0.0 if call["fleet"] else self.call_slot(call) + C8_NO_FLEET_EXTRA_S

    @property
    def tier2(self) -> int:
        return self.args.tier2_gib * GIB

    def tag(self, call: dict) -> str:
        if call["plan"] == "c8":
            return f"oh_{self.stamp}_s{call['seed']}_c8_{call['order']:02d}_n{c8_lane_n(call)}"
        return f"oh_{self.stamp}_s{call['seed']}_c8s_{call['step']}_n{c8_lane_n(call)}"

    def table(self) -> list[dict]:
        if self._table is None:
            self._table = read_fleets_table(self.args.fleets_table)
        return self._table

    def fleet_of_call(self, call: dict) -> dict | None:
        """The table's line of the call's fleet file, with its path. None for a call with no fleet file.
        Raises ValueError or OSError."""
        if not call["fleet"]:
            return None
        line = fleet_of_seed(self.table(), call["seed"], call["sessions"], experiment=call["fleet"],
                             horizon_s=call["horizon_s"])
        return dict(line, path=(self.args.fleet_dir or Path("<fleet-dir>")) / f"{line['workload_id']}.json")

    def call_slot(self, call: dict) -> float:
        return (call["horizon_s"] or C8_STEP_S) + E1_CELL_OVERHEAD_S

    def server_max(self, call: dict) -> str:
        """memory.max of `server` by the rule, or "max" until a server's own memory is known."""
        return "max" if self.server_start_mb is None else str(c8_server_max_mb(self.server_start_mb, call["servers"]))

    def own_checks(self) -> list[str]:
        args, bad = self.args, host_checks(self.args)
        if args.experiment_id != C8_EXPERIMENT_IDS[args.plan]:
            bad.append(f"--experiment-id '{args.experiment_id}' is not the id of --plan {args.plan}, which writes "
                       f"under {C8_EXPERIMENT_IDS[args.plan]} only")
        if args.harness != "replay":
            bad.append(f"--plan {args.plan} needs --harness replay: C's cells are fleet files of the fleet harness")
        if args.fleet_dir is None:
            bad.append(f"--plan {args.plan} needs --fleet-dir, the folder of the built fleet files")
        if args.build_fleets is not None:
            bad.append(f"--plan {args.plan} builds no fleet file: C's files are built and checked by the fleets build "
                       f"(benchmarks/trace_replay), and the run reads them through {args.fleets_table}")
        for word in kv_gc_words(args.all_cells_args):
            bad.append(f"--all-cells-args holds '{word}', the harness's option --kv-gc: a C cell runs with the "
                       f"collector of KV files {E1_KV_GC} (COPACK_KV_GC), and no cell may change that")
        overlay = OVERLAY_DIR / C8_OVERLAY
        if read_json(overlay).get("sandbox_mode") != C8_SANDBOX_MODE:
            bad.append(f"the overlay file {overlay} is missing or its sandbox_mode is not {C8_SANDBOX_MODE}")
        bad += self.fleet_checks()
        folder = args.results_dir / args.experiment_id
        left = sorted(folder.iterdir()) if folder.is_dir() else []
        if left:
            bad.append(f"the results folder {folder} holds {left[0].name}: a C run writes into a folder of its own. "
                       "Give another --results-dir or move the files away")
        return bad + run_checks(args)

    def fleet_checks(self) -> list[str]:
        """Every call with a fleet file has its line in the table, the file, its checksum and its session count."""
        bad, seen = [], set()
        for seed in self.seeds:
            for call in self.plan_of(seed):
                key = (call["fleet"], call["sessions"], seed)
                if not call["fleet"] or key in seen:
                    continue
                seen.add(key)
                try:
                    fleet = self.fleet_of_call(call)
                    data = fleet["path"].read_bytes()
                    got = hashlib.sha256(data).hexdigest()
                    if got != fleet["sha256"]:
                        bad.append(f"the fleet file {fleet['path']} has the checksum {got[:16]}..., and the table "
                                   f"{self.args.fleets_table} has {fleet['sha256'][:16]}... for it")
                    elif len(json.loads(data)["agents"]) != call["sessions"]:
                        bad.append(f"the fleet file {fleet['path']} does not hold {call['sessions']} sessions")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    bad.append(f"the fleet file of seed {seed}, {call['fleet']} with {call['sessions']} sessions: {exc}")
        return bad

    def call_env(self, call: dict, fleet: dict | None) -> tuple[dict, list[dict]]:
        """The switches of one call of the lane, and the servers file's list that its lists come from."""
        args, tag, n = self.args, self.tag(call), c8_lane_n(call)
        raw = self.raw(args.experiment_id)
        servers = c8_servers(call, tag, n, raw, args.runtime)
        extra = " ".join(x for x in (args.all_cells_args.replace("{seed}", str(call["seed"])),
                                     f"--wake-limit-s {E1_WAKE_LIMIT_S} --command-limit-s {E1_COMMAND_LIMIT_S}") if x)
        env = lane_env(args, seed=call["seed"], experiment_id=args.experiment_id, tag=tag, cap_mb=C8_SB_CAP_MB,
                       tier_bytes=C8_CPU_KV_BYTES,
                       cell={"mode": "delta", "evict": "per_server", "sched": "fcfs", "overlay": "", "gate": 0},
                       extra=extra, fleet_file=str(fleet["path"]) if fleet else "")
        env.update({"COPACK_E1": "1", "COPACK_C": "1", "COPACK_SERVER_MAX_MB": self.server_max(call),
                    "COPACK_KV_GC": E1_KV_GC, "COPACK_REAL_AGENTS": str(n),
                    "COPACK_FC_CONFIG": str(OVERLAY_DIR / C8_OVERLAY), "COPACK_PARENT_CGROUP": args.parent_cgroup,
                    "COPACK_HOLD_RELOAD_S_PER_BLOCK": C8_HOLD_RELOAD_S_PER_BLOCK,
                    "COPACK_C_OOM_SCORE_ADJ": str(C8_OOM_SCORE_ADJ),
                    "COPACK_C_SERVERS_FILE": str(raw / f"c8_servers_{tag}.json"), **c8_lane_lists(servers)})
        if call["probe"] is not None:
            env.update({"COPACK_C_PROBE": str(raw / f"c8_probe_prompts_{tag}.json"),
                        "COPACK_C_PROBE_ONLY": "0" if call["fleet"] else "1"})
        if self.guest_image is None:
            env["COPACK_E1_BUILD_GUEST"] = "1"  # the first call of the run builds the guest image, once
        return env, servers

    def check_kinds(self) -> list[tuple[str, dict, int]]:
        """The lane's checks: the first cell of c8, or every call of the smoke (their lists differ). Each kind's
        servers file is written, and its path kept in check_files."""
        calls = self.plan_of(self.seeds[0])
        kinds = []
        self.check_files: list[Path] = []
        for call in calls if self.smoke else calls[:1]:
            try:
                fleet = self.fleet_of_call(call)
            except (OSError, ValueError):
                fleet = None
            env, servers = self.call_env(call, fleet)
            # The lane's checks give the harness this call's servers file (--c8-servers), and the harness reads it
            # in its checks: the file is written here as the call itself writes it.
            self.check_files.append(c8_write_servers(Path(env["COPACK_C_SERVERS_FILE"]), servers))
            kinds.append((f"the {call['kind']} call {call['step']}", env, c8_lane_n(call)))
        return kinds[:1] + [(label, {k: v for k, v in env.items() if k != "COPACK_E1_BUILD_GUEST"}, n)
                            for label, env, n in kinds[1:]]

    def row_of(self, call: dict) -> dict:
        return {"experiment_id": self.args.experiment_id, "seed": call["seed"], "cell": f"C8_{call['step']}",
                "attempt": 1, "cell_order": call["order"], "harness": self.args.harness, "c8_plan": call["plan"],
                "c8_kind": call["kind"], "c8_step": call["step"], "c8_cell": "" if call["cell"] is None else call["cell"],
                "c8_order": call["order"], "corrected_order": self.args.corrected_order,
                "c8_servers": c8_servers_text(call["servers"]), "slot_s": self.call_slot(call), "kv_gc_asked": E1_KV_GC,
                "smoke_calls": ",".join(self.args.smoke_calls) if self.smoke else ""}

    def own_memory_mb(self, tag: str, n: int, servers: list[dict]) -> float | None:
        """The largest own memory at the start over the call's servers, from the lane's memory files: memory.current minus shmem, in MiB."""
        got = []
        for s in servers:
            try:
                current, shmem = (int(x) for x in (self.raw(self.args.experiment_id) /
                                                   f"server_memory_{tag}_n{n}_s{s['server']}.txt")
                                  .read_text(encoding="utf-8").split()[:2])
                got.append((current - shmem) / 1024)
            except (OSError, ValueError):
                pass
        return round(max(got), 1) if got else None

    def run_call(self, call: dict) -> dict:
        args = self.args
        fleet = self.fleet_of_call(call)
        n, tag = c8_lane_n(call), self.tag(call)
        raw = self.raw(args.experiment_id)
        env, servers = self.call_env(call, fleet)
        row = self.row_of(call)
        print(f"=== C8 SEED {call['seed']} {call['kind']} {call['step']} (place {call['order']}"
              + ("" if call["cell"] is None else f", cell {call['cell']}") + f"): {len(servers)} servers, "
              f"{call['sessions']} sessions ===", flush=True)
        # The disk rule before the call: the KV folders of the file-tier servers grow at most this much.
        kv = sum(s["sessions"] for s in servers if s["file_tier"]) * args.disk_kv_mib_s * (call["horizon_s"] or 0.0)
        space = self.read_disk()
        after, no_room = e1_disk_start(space, kv, args.disk_min_free_pct)
        row.update({"disk_total_mb": "" if space is None else round(space[0] / MIB, 1),
                    "disk_free_before_mb": "" if space is None else round(space[1] / MIB, 1),
                    "disk_adds_kv_mb": round(kv, 1), "disk_free_after_pct": "" if after is None else round(after, 2)})
        raw.mkdir(parents=True, exist_ok=True)  # the lane's raw folder: the servers file goes there before the call
        info = host_meminfo(args.proc_root)
        swap_mb = round(info["SwapTotal"] / MIB, 1) if "SwapTotal" in info else None
        harness_row, host, times, probe_rows = None, {}, {}, False
        if no_room:
            row.update({"void": 1, "void_because": no_room, "run_tag": tag, "asked_agents": n,
                        "fleet_file": Path(env.get("COPACK_FLEET_FILE", "")).name})
            print(f"C8 {call['step']}: VOID, NOT STARTED: {no_room}. It does not run again.")
        else:
            c8_write_servers(raw / f"c8_servers_{tag}.json", servers)
            if call["probe"] is not None:
                (raw / f"c8_probe_prompts_{tag}.json").write_text(json.dumps(
                    {"schema": C8_PROBE_SCHEMA, **call["probe"]}, indent=1) + "\n", encoding="utf-8")
            harness_row, code, host, disk = self.watched_call(env, n, row, call, fleet, servers)
            times = read_json(raw / f"c8_times_{tag}_n{n}.json")
            probe_rows = (raw / f"c8_probe_{tag}_n{n}.csv").is_file()
            # A cell of a launch: each server's stats file names the rule that the server ran. In the smoke's
            # calls the rule is not read here: its report prints each server's own line.
            other_rule = (c8_other_rules(servers, raw, env["COPACK_HOLD_RELOAD_S_PER_BLOCK"])
                          if call["kind"] == "cell" else [])
            if self.server_start_mb is None:
                self.server_start_mb = self.own_memory_mb(tag, n, servers)
            disk_why = disk.get("stopped", "")
            if not disk_why and not disk.get("disk_readings"):
                disk_why = (f"no read of the drive array's free space worked during the cell "
                            f"({disk.get('disk_read_failures', 0)} failed), so the disk rule was not applied to it")
            cut = bool(row.get("cut_for_time")) or self.signal is not None
            why = c8_void(harness_row, code, cut, harness=bool(fleet), expect_sha=fleet["sha256"][:16] if fleet else "",
                          disk=disk_why, swap_total_mb=swap_mb, probe=call["probe"] is not None, probe_rows=probe_rows,
                          pswpout_delta=host.get("pswpout_delta"), oom_kill_delta=host.get("oom_kill_delta"),
                          other_rule=other_rule)
            row.update({k: (harness_row or {}).get(k, "") for k in ("kv_gc_on", "kv_gc_files_deleted",
                                                                     "nvme_used_pct", "lost_sessions")})
            row.update({k: disk.get(k, "") for k in ("disk_free_low_pct", "disk_readings", "disk_read_failures")})
            row.update({"void": int(bool(why)), "void_because": "; ".join(why),
                        "run_id": (harness_row or {}).get("run_id", "")})
        row.update({"swap_total_mb": "" if swap_mb is None else swap_mb, "server_max_mb": env["COPACK_SERVER_MAX_MB"],
                    **{k: "" if host.get(k) is None else host[k] for k in ("pswpout_delta", "host_samples",
                                                                           "mem_available_low_mb", "guest_rss_max_mb",
                                                                           "shm_used_peak_mb", "oom_kill_delta")},
                    **{k: "" if times.get(k) is None else times[k] for k in ("start_s", "stop_s", "empty_s")}})
        self.write_c8_cell(call, row, fleet, servers, host, times, swap_mb)
        append_c8_row(self.rows_file, row)
        self.rows.append(row)
        self.after_row(self.rows_file)
        self.cells_run += 0 if no_room else 1
        if row["void"] and not (no_room and row["disk_total_mb"] != ""):
            self.voids_in_a_row += 1
        elif not row["void"]:
            self.voids_in_a_row = 0
        if row["void"]:
            self.void_cells.append(call["step"])
            print(f"C8 {call['step']}: VOID: {row['void_because']}. It does not run again. Void calls in a row: "
                  f"{self.voids_in_a_row}", flush=True)
        return row

    def watched_call(self, env: dict, n: int, row: dict, call: dict, fleet: dict | None,
                     servers: list[dict]) -> tuple[dict | None, int, dict, dict]:
        """One call of the lane with the host sampler and the disk rule. Returns (harness row, exit code, host, disk)."""
        args, tag = self.args, env["COPACK_RUN_TAG"]
        raw = self.raw(args.experiment_id)
        start, stop = raw / f"fleet_{tag}_n{n}.start", raw / f"fleet_{tag}_n{n}.stop"
        groups = {s["server"]: args.cgroup_root / args.parent_cgroup / "server" / f"s{s['server']}" for s in servers}
        kv_dirs = {s["server"]: Path(s["kv_dir"]) for s in servers}
        done, host, disk = threading.Event(), {}, {}
        self.disk_stop = ""

        def stop_for_disk(why: str) -> None:
            self.disk_stop = why  # start_lane sees it within 0.2 s and sends the lane its one TERM

        def sample() -> dict:
            return c8_host_sample(args.proc_root, args.shm_mount, Path(args.drive_mount), groups, kv_dirs)

        watchers = [
            threading.Thread(target=watch_host, daemon=True, args=(start, stop, done, raw / f"c8_host_{tag}_n{n}.csv",
                                                                   host, sample, args.memory_sample_s)),
            threading.Thread(target=watch_disk, daemon=True, args=(
                self.read_disk, done, disk, args.disk_min_free_pct, args.memory_sample_s, stop_for_disk)),
        ]
        for w in watchers:
            w.start()
        planned = tool_agents = None
        if fleet:
            try:
                planned, tool_agents = fleet_plan(fleet["path"])
            except (OSError, ValueError, KeyError):
                pass
        self.limit_floor_s = self.call_floor_s(call)
        oom_before = read_oom_kill_count(args.proc_root)
        try:
            harness_row, code = self.run_lane(env, n, row, planned=planned, slot_s=self.call_slot(call),
                                              tool_agents=tool_agents, expect_sha=fleet["sha256"][:16] if fleet else "")
        finally:
            done.set()
            for w in watchers:
                w.join(30.0)
            self.limit_floor_s = 0.0
        # The OOM kills over the whole call of the lane, the servers' start and the clean-up too.
        oom_after = read_oom_kill_count(args.proc_root)
        host["oom_kill_delta"] = None if oom_before is None or oom_after is None else oom_after - oom_before
        self.disk_stop = ""
        if self.guest_image is None:
            try:
                self.guest_image = (raw / f"guest_image_{tag}.txt").read_text(encoding="utf-8").splitlines()[0].strip()
            except (OSError, IndexError):
                pass  # the call ended before the build: the next call builds
        return harness_row, code, host, disk

    def write_c8_cell(self, call: dict, row: dict, fleet: dict | None, servers: list[dict], host: dict, times: dict,
                   swap_mb: float | None) -> None:
        """The call's folder, <results>/<id>/cells/<run tag>/, with c8_cell.json."""
        args = self.args
        results, raw = args.results_dir / args.experiment_id, self.raw(args.experiment_id)
        tag, run_id = str(row.get("run_tag") or self.tag(call)), str(row.get("run_id") or "")
        n = c8_lane_n(call)
        folder = results / "cells" / tag
        folder.mkdir(parents=True, exist_ok=True)  # after the checks: run_call runs only after them
        files: dict[str, str | None] = dict.fromkeys(C8_CELL_FILES)
        doc = None
        if fleet is not None:
            shutil.copyfile(fleet["path"], folder / "fleet.json")
            doc = read_json(folder / "fleet.json")
        for key, source in (("row", results / str(row.get("harness_rows") or "-")),
                            ("host", raw / str(host.get("host_file") or "-")),
                            ("probe", raw / f"c8_probe_{tag}_n{n}.csv")):
            if source.is_file():
                shutil.copyfile(source, folder / C8_CELL_FILES[key])
                files[key] = C8_CELL_FILES[key]
        for key, copy in (("commands", copy_rows), ("parks", copy_lines), ("calls", copy_rows), ("servers", copy_rows),
                          ("metrics", copy_rows)):
            name = C8_CELL_FILES[key]
            if run_id and copy(results / name, folder / name, run_id) is not None:
                files[key] = name
        for s in servers:  # each server's stats file of the plugin, after the servers ended
            source = raw / Path(s["stats_file"]).name
            if source.is_file():
                shutil.copyfile(source, folder / f"policy_stats_s{s['server']}.json")
        cut_24 = None
        if call["kind"] == "smoke_full" and not row.get("void"):
            cut_24 = c8_cut_24(read_commands(results / "commands.csv", run_id), doc, servers)[0]
        row["cut_24"] = "" if cut_24 is None else cut_24
        harness = {k: _int({k: row.get(k)}, k) for k in ("kv_gc_on", "kv_gc_files_deleted")}
        meta = {
            "schema": C8_CELL_SCHEMA, "plan": call["plan"], "kind": call["kind"], "experiment_id": args.experiment_id,
            "seed": call["seed"], "cell": call["cell"], "order": call["order"], "corrected_order": args.corrected_order,
            "group_sessions": args.group_sessions, "tier2_gib": args.tier2_gib,
            "sessions": call["sessions"], "horizon_s": call["horizon_s"], "fleet_file": "fleet.json" if fleet else None,
            "workload_id": fleet["workload_id"] if fleet else None, "workload_sha256": fleet["sha256"] if fleet else None,
            "run_id": run_id or None, "run_tag": tag, "void": int(bool(row.get("void"))),
            "void_because": row.get("void_because", ""),
            "servers": [{k: v for k, v in s.items() if k not in C8_SERVER_PATH_KEYS} for s in servers],
            **{k: times.get(k) for k in ("start_s", "ready_s", "stop_s", "empty_s")},
            "pswpout_delta": host.get("pswpout_delta"), "swap_total_mb": swap_mb,
            "hold_reload_s_per_block": float(C8_HOLD_RELOAD_S_PER_BLOCK), "kv_gc_asked": E1_KV_GC, **harness,
            "disk_free_low_pct": None if row.get("disk_free_low_pct") in ("", None) else row["disk_free_low_pct"],
            "cut_24": cut_24, "files": files,
            # The growth of the kernel's count of OOM kills over the call (null: not read), and for a call of
            # the smoke the steps that its run was asked for, in their order (null in a cell of a launch).
            "oom_kill_delta": host.get("oom_kill_delta"),
            "smoke_calls": list(args.smoke_calls) if self.smoke else None,
        }
        why = leak_problem(meta)
        if why:
            row["void"] = 1
            row["void_because"] = "; ".join(x for x in (row.get("void_because"),
                                                        f"the cell file breaks the leak rule: {why}") if x)
            # What says which call the file is: the plan, the kind, the seed, the cell, the place, the servers with
            # their tiers (the two probes alone differ in the tier only) and the run's steps.
            keep = ("schema", "plan", "kind", "seed", "cell", "order", "run_tag", "servers", "smoke_calls")
            if leak_problem({k: meta[k] for k in keep}):
                keep = tuple(k for k in keep if k != "servers")
            meta = {k: meta[k] for k in keep}
            meta.update(void=1, void_because="the cell file broke the leak rule")
            print(f"C8 CELL FILE REFUSED by the leak rule ({why}); the call is void", flush=True)
        name = C8_CELL_VOID_FILE if row.get("void") else C8_CELL_FILE
        (folder / name).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        row["cell_dir"] = f"cells/{tag}"

    def left_out_c8(self, call: dict, why: str) -> None:
        row = self.row_of(call)
        row["not_run_because"] = why
        append_c8_row(self.rows_file, row)
        print(f"NOT RUN: seed {call['seed']} C8 {call['step']}: {why}")


def c8_order_text(calls: list[dict]) -> str:
    return " ".join(f"{c['order']}:{c['step'] if c['cell'] is None else 'cell' + str(c['cell'])}" for c in calls)


def run_c8_plan(run: C8Run) -> int:
    """The calls of the launch (or of the smoke) once each, in their order. Returns the exit code."""
    try:
        for seed in run.seeds:
            calls = run.plan_of(seed)
            print(f"C8 ORDER seed {seed}: {c8_order_text(calls)}")
            for i, call in enumerate(calls):
                run.stop_if_signalled()
                if run.too_late(run.call_slot(call)):
                    end = run.args.end_by.isoformat()
                    for rest in calls[i:]:
                        run.left_out_c8(rest, f"the hard end time {end} leaves no slot for it")
                    raise TimeoutError(f"the hard end time {end} leaves no slot for {call['step']} of seed {seed}")
                run.run_call(call)
                run.stop_if_signalled()
                if run.voids_in_a_row >= E1_VOIDS_END_MACHINE:
                    why = (f"{E1_VOIDS_END_MACHINE} void calls in a row ({', '.join(run.void_cells[-3:])}) end the "
                           "machine")
                    for rest in calls[i + 1:]:  # each call that does not run gets its row, as at the hard end
                        run.left_out_c8(rest, why)
                    raise StopRun(4, why)
    except TimeoutError as exc:
        print(f"STOPPED: {exc}.")
        return 5
    except StopRun as exc:
        print(f"STOPPED: {exc}.")
        return exc.code
    if run.void_cells:
        print(f"C8: ended with {len(run.void_cells)} void call(s): {', '.join(run.void_cells)}. A void cell is filled "
              f"only by a replacement launch. Rows: {run.rows_file}")
        return 4
    print(f"C8: done. {run.cells_run} calls ran once each, none void. Rows: {run.rows_file}")
    return 0


def c8_dry_run(run: C8Run, bad: list[str]) -> int:
    """Print every check, the square, the run order and every call with each server's GPU, port, rule, tier,
    KV folder and file-tier switch. It makes, starts, stops and removes nothing."""
    args = run.args
    what = "c8, one launch of test C" if not run.smoke else "c8-smoke, the smoke of test C"
    print(f"DRY RUN of the one-host script, plan {what}, experiment {args.experiment_id}, corrected order "
          f"{args.corrected_order}: it prints, and it makes, starts, stops and removes nothing.")
    for line in bad:
        print(f"CHECK THAT A REAL RUN WOULD FAIL: {line}")
    print(f"FLEETS TABLE: {args.fleets_table} ("
          + ("given by --fleets-table" if args.fleets_table_given else f"the default of --plan {args.plan}") + ")")
    conds = c8_conditions(args.corrected_order, run.tier2)
    print(f"SESSIONS AND TIER 2: {args.group_sessions} sessions a server (--group-sessions), the tier of conditions "
          f"2 to 7 {args.tier2_gib} GiB (--tier2-gib); conditions 0 and 1 keep {C8_SMALL_TIER // GIB} GiB and the "
          f"probe's own server {C8_BIG_TIER // GIB} GiB")
    print("CONDITIONS: " + "; ".join(f"{i} {c['rule']} tier {c['tier_bytes']} file tier {c['file_tier']}"
                                     for i, c in enumerate(conds)))
    print(f"FIXED IN EVERY CALL: one server for each GPU, each with its own rule, tier, KV folder, phase table and "
          f"stats file; the GPU KV memory {args.kv_cache_memory} bytes; arrival order (fcfs); every LRU server loads "
          f"the plugin (lru_logged); ttl_hold's constant {C8_HOLD_RELOAD_S_PER_BLOCK} s for every server; "
          f"oom_score_adj {C8_OOM_SCORE_ADJ}; the sandboxes with no memory limit (the harness's cap {C8_SB_CAP_MB} MiB, "
          f"memory.max max) and the overlay {C8_OVERLAY} (sandbox mode {C8_SANDBOX_MODE}); memory.max of `server` by "
          "the rule (each server's own memory at its start + its tier + 1 GiB; now "
          + ("max: no server's own memory is known yet" if run.server_start_mb is None else
             f"from {run.server_start_mb:g} MiB a server") + f"); the collector of KV files {E1_KV_GC}; no swap; "
          f"the harness's limits: a wake {E1_WAKE_LIMIT_S} s, a guest command {E1_COMMAND_LIMIT_S} s.")
    print("VOID RULES: a call is void with an exit code other than 0, a cut, no row of the harness when it runs, the "
          "disk rule, kv_gc_on other than 0, kv_gc_files_deleted above 0 or not given, the end cause disk_full, a "
          f"fleet file or sandbox mode that is not the planned one, SwapTotal above 0 at its start, a growth of "
          "pswpout above 0 during it, a growth of oom_kill above 0 over it, a probe with "
          "no rows, or, in a cell of a launch, a server whose stats file shows another rule than the cell names or "
          f"is missing, or a ttl_hold server whose stats file does not show the constant {C8_HOLD_RELOAD_S_PER_BLOCK} "
          f"that the lane was given. A void call gets {C8_CELL_VOID_FILE} and does not run again; "
          f"{E1_VOIDS_END_MACHINE} in a row end "
          "the machine. A lost session is a result. The analysis voids each pair with a server-cell of a void cell.")
    print(f"HARD END: {args.end_by.isoformat() if args.end_by else 'none given (--end-by)'}. A call starts only if its "
          f"slot (its horizon, or {C8_STEP_S:g} s with no fleet file, + {E1_CELL_OVERHEAD_S:g} s) ends before it.")
    no_fleet_slot = C8_STEP_S + E1_CELL_OVERHEAD_S
    print(f"TIME LIMIT: a call is cut when it runs longer than its slot times {args.slot_limit_factor:g} "
          f"(--slot-limit-factor). A call with no fleet file is cut no earlier than its slot + "
          f"{C8_NO_FLEET_EXTRA_S:g} s, the room for a start of the servers of {C8_SLOW_START_S:g} s against the planned "
          f"{C8_PLANNED_START_S:g} s: after {max(no_fleet_slot * args.slot_limit_factor, no_fleet_slot + C8_NO_FLEET_EXTRA_S):g} "
          "s. The hard end comes before both.")
    if run.smoke:
        left = [s for s in C8_SMOKE_STEPS if s not in args.smoke_calls]
        print(f"SMOKE CALLS: {','.join(args.smoke_calls)} (--smoke-calls; "
              + (f"the smoke's steps that do not run: {', '.join(left)}" if left else "every step of the smoke") + ")")
    for seed in run.seeds:
        calls = run.plan_of(seed)
        if not run.smoke:
            perm, order = c8_square(seed)
            print(f"SQUARE seed {seed}: the conditions' numbers from random.Random('{seed}:conditions'): perm {perm}. "
                  "In cell c, server g runs condition perm[(g + c) % 8]")
            for c in range(C8_SERVERS):
                print(f"SQUARE seed {seed} cell {c}: " + " ".join(f"s{g}:{perm[(g + c) % C8_SERVERS]}"
                                                                   for g in range(C8_SERVERS)))
            print(f"RUN ORDER seed {seed} from random.Random('{seed}:cells'): {order} (order[k] is the cell at place k)")
        total = 0.0
        for call in calls:
            try:
                fleet = run.fleet_of_call(call)
                where = f"fleet {fleet['workload_id']}" if fleet else "no fleet file and no harness: the probe only"
            except (OSError, ValueError):
                fleet, where = None, (f"fleet NOT IN THE TABLE ({call['fleet']}, {call['sessions']} sessions, "
                                      f"seed {seed})")
            env, servers = run.call_env(call, fleet)
            total += run.call_slot(call)
            print(f"C8 CALL place {call['order']} of {len(calls)} seed {seed} "
                  + (f"cell {call['cell']}" if call["cell"] is not None else f"{call['kind']} step {call['step']}")
                  + f" tag {env['COPACK_RUN_TAG']} "
                  f"{call['sessions']} sessions {where} slot {run.call_slot(call):g} s")
            for s in servers:
                print(f"  s{s['server']}: GPU {s['gpu']} port {s['port']} condition "
                      f"{'-' if s['condition'] is None else s['condition']} rule {s['rule']} tier {s['tier_bytes']} "
                      f"KV folder {s['kv_dir']} file tier {s['file_tier']} phase table {s['phase_shm']} sessions "
                      f"{s['sessions']}")
            if call["probe"] is not None:
                steps = call["probe"]["steps"]
                print(f"  probe: {len(steps)} steps on server(s) {sorted({p['server'] for p in steps})}, from "
                      f"{call['probe']['start_after_s']:g} s, cases " + " ".join(
                          f"{p['step']}:{p['case']}:{p['seed']}:{p['prompt_chars']}" for p in steps)
                      + (" (no harness: COPACK_C_PROBE_ONLY=1)" if not call["fleet"] else " (beside the harness)"))
            show_call(env, lane_command(args, c8_lane_n(call)))
            res = call_lane(args, env, c8_lane_n(call), dry=True)
            first = call is calls[0]
            if first:
                for line in (res.stdout or "").splitlines():
                    print("    " + line)
            if res.returncode != 0:
                print(f"    THE LANE REFUSES THESE SWITCHES (exit code {res.returncode}): "
                      + " | ".join((res.stdout or "").strip().splitlines()[-2:]))
            elif not first:
                print("    the lane's print of this call: exit code 0")
            run.guest_image = run.guest_image or ""  # only the first call builds the guest image
        order = c8_order_text(calls)
        print(f"C8 ORDER seed {seed}: {order}")
        print(f"C8 ORDER CHECKSUM seed {seed}: {hashlib.sha256(order.encode()).hexdigest()[:16]}")
        print(f"COST seed {seed}: the calls' slots take {total / 60:.1f} min, {total / 3600 * E1_USD_AN_HOUR:.2f} USD at "
              f"{E1_USD_AN_HOUR} USD an hour (no machine start)")
    print(f"DRY RUN END of the one-host script, plan {what}: nothing was made, started, stopped or removed.")
    return 0


def c8_main(args, seeds: list[int]) -> int:
    run = C8Run(args, seeds)
    bad = run.own_checks()
    if args.dry_run:
        return c8_dry_run(run, bad)
    made: list[Path] = []
    if not bad:
        bad = lane_checks(args, run.check_kinds())
        made = run.check_files
    if bad:
        for line in bad:
            print(f"CHECK FAILED: {line}", file=sys.stderr)
        if made:  # the lane's checks read the servers files, so they were written before them
            print("Nothing was started, stopped or removed. Made before the checks: the servers files "
                  + ", ".join(str(p) for p in made), file=sys.stderr)
        else:
            print("Nothing was made, started, stopped or removed.", file=sys.stderr)
        return 1
    print("CHECKS OK: every check has passed.")
    (args.results_dir / args.experiment_id).mkdir(parents=True, exist_ok=True)  # the run's folder, after the checks

    def on_signal(signum, _frame) -> None:
        run.signal = signum

    old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        code = run_c8_plan(run)
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
    if not run.last_copies() and code == 0:
        code = 7
    return code


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="The one-host run on one lane: the ladder, then E-COLO-1 seed by seed.")
    ap.add_argument("--dry-run", action="store_true", help="print every check, call and computed value; start nothing")
    ap.add_argument("--made-up-rows", type=Path, help="with --dry-run: a CSV of made-up rows (seed, cell, and the "
                    "columns that a rule reads: sb_ram_peak_mb and kv_working_set_bytes for cell J)")
    ap.add_argument("--harness", choices=("real", "replay"), required=True, help="real: the real-agent harness. "
                    "replay: the fleet harness on the fleet file of each seed (E-COLO-1)")
    ap.add_argument("--fleet-dir", type=Path, help="with --harness replay: the folder of the built fleet files, "
                    "<workload id>.json each")
    ap.add_argument("--fleets-table", type=Path, default=None,
                    help="the table of the built fleet files: the id, the checksum and the horizon of each seed. "
                    f"Default: {C8_FLEETS_TABLE} for --plan c8 and c8-smoke, {E1_FLEETS_TABLE} for every other plan")
    ap.add_argument("--corrected-order", choices=C8_CORRECTED_ORDERS, default=None, help="with --plan c8 or "
                    "c8-smoke, and needed there: think_as_acting runs the corrected order as condition 5; none runs "
                    "ttl_hold with a file tier there")
    ap.add_argument("--group-sessions", type=int, choices=C8_GROUP_CHOICES, default=None, help="with --plan c8 or "
                    f"c8-smoke: the sessions of each server, {C8_GROUP_SESSIONS} (the default) or 24 when every "
                    "server is cut to 24. A cell then has 8 times that count, the busy probe 7 times")
    ap.add_argument("--tier2-gib", type=int, default=None, help="with --plan c8 or c8-smoke: the CPU tier of "
                    f"conditions 2 to 7 in GiB, a whole number from {C8_TIER2_GIB_RANGE[0]} to {C8_TIER2_GIB_RANGE[1]}, "
                    f"default {C8_BIG_TIER // GIB}. Conditions 0 and 1 keep {C8_SMALL_TIER // GIB} GiB, and the "
                    f"probe's own server {C8_BIG_TIER // GIB} GiB")
    ap.add_argument("--smoke-calls", default=None, metavar="STEPS", help="with --plan c8-smoke: the smoke's steps "
                    "that run, with a comma between them, each once and in the plan's order ("
                    + ", ".join(C8_SMOKE_STEPS) + "). Default: every step. full,probe_busy is the second pass "
                    "after a cut to 24 sessions, and full is one more full cell")
    ap.add_argument("--shm-mount", type=Path, default=Path("/dev/shm"), help="with --plan c8 or c8-smoke: the file "
                    "system of the phase tables and the CPU tiers, for the host sampler's size and use")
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
    ap.add_argument("--seeds", default=None, help="the seeds, as 42-46 or 42,44. Default: 42-51 for E-COLO-1, "
                    "42 for E1 (one repeat for each seed)")
    ap.add_argument("--instance-type", default=os.environ.get("COPACK_INSTANCE_TYPE", "unknown"))
    ap.add_argument("--experiment-id", default=None, help="default: E21 for E-COLO-1, E61 for E1's repeats, E61s "
                    "for L0, E61t for the screen. An E1 plan takes only an id that the harness takes: E, two digits and an optional letter")
    ap.add_argument("--plan", choices=("e_colo_1", *E1_PLANS, *C8_PLANS), default="e_colo_1", help="c8: one launch "
                    "of test C, the eight cells of one square on eight servers (one seed: 2001, 2002 or 2003). "
                    "c8-smoke: test C's smoke (seed 2000). e_colo_1: the "
                    "ladder and the cells of E-COLO-1 (the default). e1: the 16-VM check, the levels and the cells of "
                    "E1's repeats, each once. e1-smoke: L0, the smoke launch of E1. e1-screen: L1, the screen of "
                    "set-up 1: the 16-VM check, then set-up 1 once with each candidate at the level 0.50, and the "
                    "screen's rows for --tuned-screen. e1-packing: plan C, the 16-VM check, then one run of the "
                    "packing cells (see --packing)")
    ap.add_argument("--packing", choices=E1_PACKINGS, default=None, help="with --plan e1: b2 adds set-up 3O to the "
                    "lines at the five levels and in the bursts, adds set-ups 3, 4 and 3O at "
                    + " and ".join(f"{n:,}" for n in E1_PACKING_LEVELS) + " sessions, and drops the arms 4G and 4E. "
                    "Without it the repeat is as before. --plan e1-packing (C) is one run of set-ups "
                    + ", ".join(E1_PACKING_C_SETUPS) + " at " + ", ".join(f"{n:,}" for n in E1_PACKING_C_LEVELS)
                    + " sessions, under its own id")
    ap.add_argument("--sys-root", type=Path, default=Path("/sys"), help="with --plan e1-screen: where the kernel "
                    "files of the host's settings are, for the count of the values that a candidate changes")
    ap.add_argument("--vm-kernel-mib", type=float, default=None, help="with --plan e1: the kernel memory of one live "
                    "idle VM of E1's guest, in MiB, measured by an earlier 16-VM check. Then no check runs, and the "
                    "levels follow from this value. Without it the run makes the 16-VM check first")
    ap.add_argument("--tuned-setting", default="", help="with --plan e1: the winner of the screen of set-up 1 "
                    f"({', '.join(E1_TUNED)})")
    ap.add_argument("--tuned-screen", type=Path, default=None, help="with --plan e1: a CSV of the screen's rows "
                    "(name, failed_share, p95_ms, kernel_values; an empty kernel_values is counted from the tuned_ "
                    "and was_ columns). The rule of choice of --tuned-screen-tool names set-up 1's setting, or "
                    "untuned swap when no candidate held its sessions")
    ap.add_argument("--tuned-screen-tool", type=Path, default=TREE_SCREEN_TOOL, help="the file with the screen's "
                    "rule of choice. A real run takes only the tree's own analysis/tuned_screen.py")
    ap.add_argument("--tuned-reason", default="", help="with --tuned-setting and no --tuned-screen: why no screen "
                    "chose set-up 1's setting. A real run needs it, and the choice's record keeps it")
    ap.add_argument("--build-fleets", type=Path, default=None, metavar="SLIM_TRACE", help="with --plan e1 or "
                    "e1-smoke: before the first cell, build every fleet file of --fleets-manifest from this folder "
                    "of the slim trace into --fleet-dir (a new folder outside the repository), and check each "
                    "against --fleets-table. A file that differs stops the run")
    ap.add_argument("--fleets-manifest", type=Path, default=Path("benchmarks/trace_replay/fleets.manifest"))
    ap.add_argument("--skip-setups", default="", help="with --plan e1: set-ups that do not run on this machine, "
                    "with a comma between them (the plan's cuts: 4,4G,4E, then 5)")
    ap.add_argument("--skip-levels", default="", help="with --plan e1: levels that do not run, as shares of the "
                    "floor (1.10 for the plan's second cut). A fixed count of --packing b2 or of --plan e1-packing "
                    "as n<count> (n2048). A value that names no level ends the script with exit code 2")
    ap.add_argument("--server-start-mb", type=float, default=None, help="with --plan e1: the server's own memory at "
                    "its start in MiB, as L0's 16-VM check measured it. memory.max of the group `server` is this "
                    "value plus the CPU tier plus 1 GiB. Without it the 16-VM check of this machine measures it")
    ap.add_argument("--smoke-limit-mb", type=int, default=E1_SMOKE_LIMIT_MB, help="with --plan e1-smoke: the "
                    "lowered limit of the ladder, so that every set-up parks and wakes a session twice or more")
    ap.add_argument("--ksm-dir", type=Path, default=Path("/sys/kernel/mm/ksm"))
    ap.add_argument("--parent-cgroup", default=os.environ.get("COPACK_PARENT_CGROUP", "copack_colo"),
                    help="with --plan e1: the parent group of the lane, as the lane names it (COPACK_PARENT_CGROUP)")
    ap.add_argument("--cgroup-root", type=Path, default=Path("/sys/fs/cgroup"))
    ap.add_argument("--proc-root", type=Path, default=Path("/proc"))
    ap.add_argument("--memory-sample-s", type=float, default=1.0, help="with --plan e1: the period of the samples "
                    "of memory.stat, and of the disk rule's readings of the drive array's free space")
    ap.add_argument("--disk-min-free-pct", type=float, default=E1_DISK_MIN_FREE_PCT, help="with --plan e1: the "
                    "share of --drive-mount that stays free. A cell that would leave less does not start, and a "
                    "reading below it during a cell ends the cell. Both are void cells")
    ap.add_argument("--disk-snapshot-mib", type=float, default=E1_DISK_SNAPSHOT_MIB, help="with --plan e1: what one "
                    "session of the stock-snapshot set-up adds to the drive at most, in MiB (the guest's memory)")
    ap.add_argument("--disk-delta-mib", type=float, default=E1_DISK_DELTA_MIB, help="with --plan e1: what one "
                    "session of every other set-up that parks a VM on the drive adds at most, in MiB")
    ap.add_argument("--disk-kv-mib-s", type=float, default=E1_DISK_KV_MIB_S, help="with --plan e1: the growth of "
                    "the KV folder for each real session at most, in MiB for each second of the fleet file's horizon")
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
    e1 = args.plan in E1_PLANS
    c8 = args.plan in C8_PLANS
    if c8:
        if args.seeds is None and args.plan == "c8":
            ap.error("--plan c8 needs --seeds: one seed a call, 2001 (launch 1), 2002 (launch 2) or 2003 (a "
                     "replacement launch)")
        if args.corrected_order is None:
            ap.error(f"--plan {args.plan} needs --corrected-order think_as_acting or --corrected-order none: it has "
                     "no default")
        if args.tier2_gib is not None and not C8_TIER2_GIB_RANGE[0] <= args.tier2_gib <= C8_TIER2_GIB_RANGE[1]:
            ap.error(f"--tier2-gib is a whole number from {C8_TIER2_GIB_RANGE[0]} to {C8_TIER2_GIB_RANGE[1]}, "
                     f"got {args.tier2_gib}")
        args.group_sessions = C8_GROUP_SESSIONS if args.group_sessions is None else args.group_sessions
        args.tier2_gib = C8_BIG_TIER // GIB if args.tier2_gib is None else args.tier2_gib
    else:
        for name, value in (("--corrected-order", args.corrected_order), ("--group-sessions", args.group_sessions),
                            ("--tier2-gib", args.tier2_gib)):
            if value is not None:
                ap.error(f"{name} is an option of --plan c8 and c8-smoke only")
    if args.plan == "c8-smoke":
        try:
            args.smoke_calls = c8_smoke_calls(args.smoke_calls)
        except ValueError as exc:
            ap.error(str(exc))
    elif args.smoke_calls is not None:
        ap.error("--smoke-calls is an option of --plan c8-smoke only")
    if args.seeds is None:
        args.seeds = str(C8_SMOKE_SEED) if c8 else "42" if e1 else "42-51"
    args.fleets_table_given = args.fleets_table is not None
    if args.fleets_table is None:
        args.fleets_table = C8_FLEETS_TABLE if c8 else E1_FLEETS_TABLE
    if args.experiment_id is None:
        args.experiment_id = C8_EXPERIMENT_IDS.get(args.plan) or E1_EXPERIMENT_IDS.get(args.plan, "E21")
    if (e1 or c8) and (args.memory_sample_s <= 0 or args.smoke_limit_mb < MIN_BUDGET_MB):
        ap.error(f"--memory-sample-s is above 0, and --smoke-limit-mb is {MIN_BUDGET_MB} or more")
    if (e1 or c8) and (not 0 <= args.disk_min_free_pct < 100
               or min(args.disk_snapshot_mib, args.disk_delta_mib, args.disk_kv_mib_s) < 0):
        ap.error("--disk-min-free-pct is 0 or more and below 100, and --disk-snapshot-mib, --disk-delta-mib and "
                 "--disk-kv-mib-s are 0 or more")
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
    if args.plan in C8_PLANS:
        if args.made_up_rows is not None:
            print("--made-up-rows is for the dry run of E-COLO-1. A dry run of test C needs no rows.")
            return 2
        problem = c8_seed_problem(args.plan, seeds)
        if problem:
            print(problem)
            return 2
        return c8_main(args, seeds)
    if args.plan in E1_PLANS:
        if args.made_up_rows is not None:
            print("--made-up-rows is for the dry run of E-COLO-1. A dry run of E1 needs no rows.")
            return 2
        no_level = e1_skip_levels(args)[1]
        for line in no_level:
            print(line)
        if no_level:
            return 2
        return e1_main(args, seeds)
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
