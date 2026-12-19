"""Simulator matrix: eviction level x scheduler x seed x cell, with results rows.

Each run drives the KV simulator (`kv_sim_server.py`, mock I/O, the
qwen25_7b_a100 profile) on one trace seed in virtual time
(`kv_sim_drive.py`), so a run gives the same numbers every time.

A cell is a trace, a fleet size, a workload shape and a CPU tier size. All
four are options, and `--cells study46` runs the 23 fixed cells of the policy
study (46 with the two schedulers):

    python3 -m benchmarks.kv_sim_matrix --out rows.jsonl --cells study46 \
        --seeds 200-209 --settings A,B --replay --publish-deadline --workers 24

Eviction levels: lru, arc, closed_only (LRU plus the CLOSED rule, the
baseline for the phase-aware rules), auto_belady (v0), phase_eta_v1 (v1),
phase_eta_v1_oracle, high_queue, low_queue.

Settings: A = an agent that has run its last turn stays in its last phase.
B = the driver publishes CLOSED after the last turn, as a harness does on
teardown.

With `--replay`, each run writes its block access log, and the row gets
the offline replay's counts on that run's OWN stream:

    own_stream_min_misses    the least block-miss count for this run's
                             stream of equal-size blocks. Not a bound in
                             bytes or in time, and not a bound for another
                             run (see benchmarks/kv_replay.py).
    own_stream_self_misses   the run's own level replayed; equals the live count
    own_stream_<level>_misses  on LRU rows (or every row with --replay-all):
                             each default level replayed on this stream

    own_stream_reference_misses  MIN under vLLM's walk rule (blocks that
                             are not retained go first). The simulator
                             retains no block, so here it equals MIN.
    gap_blocks, gap_tokens, gap_bytes  the run's own level minus the
                             reference on this stream, in blocks, in
                             tokens (256 a block) and in bytes

`--evict study` is the list of the study of published rules: lru, arc,
closed_only, phase_eta_v1 (the paper's order), ttl_hold (a time-to-live
hold in the CPU tier, after Continuum, without its GPU pin, its per-tool
records and its queue priority), idle_share (a ranking by recent idle
share in the CPU tier, after MORI, without its GPU tier, its admission
control and its control loop) and phase_eta_v1_oracle.

`--fleet-file PATH[,PATH]` runs fleet files (`copack-fleet/1`) in place of
the built-in traces, through the mapping of `fleet_file_trace`. A fleet file is
fixed and the simulator draws nothing at random, so each file gives one
run per level, scheduler, setting and tier size; `--seeds` only labels it.

Every result here is simulator-only. Rows go to a JSONL file. Each row has
the 30 common columns first (experiment id DRY unless
COPACK_EXPERIMENT_ID is set), then the cell and the metrics. The row writer
checks every row with the shared leak rule (`copack_agents/leak_check.py`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import functools
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Iterator

import benchmarks.kv_sim_server as srvmod
from benchmarks.kv_sim_drive import run_fleet
from benchmarks.workloads import PROFILES, TRACE_SHAPES, shaped_trace
from copack_agents import __version__
from copack_agents import provenance as _prov
from copack_agents.leak_check import check_row, on_off
from copack_agents.vllm_phase_policy import RULE_MODES, RuleParams, V1Params

TRACE = "T4_real_prompts_n16"
PROFILE = "qwen25_7b_a100"
CPU_KV_GB = 3.0
TRACE_ALIASES = {
    "T1": "T1_adversarial_n24",
    "T2": "T2_coding_locality_n24",
    "T3n64": "T3_sparse_desktop_n64",
    "T3n100": "T3_sparse_desktop_n100",
    "T4": "T4_real_prompts_n16",
    "T5": "T5_hetero_burst_n24",
}
DEFAULT_LEVELS = ("lru", "arc", "closed_only", "auto_belady", "phase_eta_v1")
REPLAY_LEVELS = ("lru", "arc", "closed_only", "auto_belady", "phase_eta_v1")
# The study of published rules: every level beside the two rebuilt rules and the oracle.
STUDY_LEVELS = ("lru", "arc", "closed_only", "phase_eta_v1", "ttl_hold", "idle_share", "phase_eta_v1_oracle")
FLEET_SCHEMA = "copack-fleet/1"
SCHED_TO_SIM = {"fcfs": "fcfs", "vft": "priority"}
END_CAUSE = "target_reached"
REPO = Path(__file__).resolve().parent.parent


def study46_cells() -> list[dict[str, Any]]:
    """The 23 fixed cells of the policy study (46 with the two schedulers).
    `label` is the study's name for the cell's workload."""
    cells: list[dict[str, Any]] = []

    def add(label: str, trace: str, shape: str, tier: float, fleet_n: int | None = None) -> None:
        cells.append({"label": label, "trace": TRACE_ALIASES[trace], "shape": shape,
                      "tier": tier, "fleet_n": fleet_n})

    for tier in (0.5, 1.0, 1.5, 2.0, 3.0, 6.0):
        add("base", "T4", "base", tier)
    for shape in ("longtool5", "longtool20", "burst0", "waves"):
        add(shape, "T4", shape, 3.0)
    add("fleet48", "T4", "base", 3.0, 48)
    for t in ("T1", "T2", "T5", "T3n64"):
        add(t, t, "base", 3.0)
    for shape in ("bimodal", "heavytail", "idleshort", "idlemix"):
        for tier in (1.5, 3.0):
            add(shape, "T4", shape, tier)
    return cells


def fleet_file_trace(path: str | Path) -> tuple[dict[str, Any], str]:
    """Read a fleet file (`copack-fleet/1`) and return it in the simulator's
    trace form, with its workload id. The mapping: a call's
    tool and idle times are those that FOLLOW it (the next call's tool and
    gaps, or `end` after the last call), because the old form runs tool,
    then idle. A null tool or a null `ms` counts as 0."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or doc.get("schema") != FLEET_SCHEMA:
        raise ValueError(f"{path}: not a {FLEET_SCHEMA} file")
    agents = doc.get("agents")
    if not isinstance(agents, list) or not agents:
        raise ValueError(f"{path}: no agents")

    def tool_ms(step: dict[str, Any]) -> float:
        tool = step.get("tool")
        return float(tool.get("ms") or 0.0) if isinstance(tool, dict) else 0.0

    def gaps_ms(step: dict[str, Any]) -> float:
        return float(step.get("gap_ms") or 0.0) + float(step.get("gap_after_tool_ms") or 0.0)

    out = []
    for a in agents:
        calls = a.get("calls")
        if not isinstance(calls, list) or not calls:
            raise ValueError(f"{path}: agent {a.get('agent_id')!r} has no calls")
        steps = [*calls, a.get("end") or {}]
        turns = []
        for i, call in enumerate(calls):
            nxt = steps[i + 1]
            prompt, cached = int(call["prompt_tokens"]), int(call["cached_tokens"])
            if not 0 <= cached <= prompt:
                raise ValueError(f"{path}: agent {a.get('agent_id')!r} call {i}: cached_tokens out of range")
            tool_s = tool_ms(nxt) / 1000.0
            if nxt.get("initiator") == "user":
                kind = "human_wait"
            else:
                kind = "medium" if tool_s >= 2.0 else "short"
            turns.append({
                "turn_idx": i,
                "prompt_tokens": prompt,
                "new_tokens": prompt - cached,
                "output_tokens": int(call["output_tokens"]),
                "tool_sleep_s": tool_s,
                "human_idle_s": gaps_ms(nxt) / 1000.0,
                "turn_kind": kind,
            })
        out.append({
            "agent_id": str(a["agent_id"]),
            "numeric_id": int(a["numeric_id"]),
            "stagger_s": (float(a.get("arrival_ms") or 0.0) + gaps_ms(calls[0]) + tool_ms(calls[0])) / 1000.0,
            "turns": turns,
        })
    return {"agents": out}, str(doc.get("workload_id") or Path(path).stem)


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def provenance(seed: int, cell: dict[str, Any]) -> dict[str, Any]:
    """The 30 common columns. The shared provenance module builds and checks them."""
    on_off("COPACK_ENFORCE_EAGER", "1")  # not used by this server; checked as every on-off variable
    return _prov.provenance(
        "kv_sim",
        seed,
        {
            "evict": cell["evict"],
            "sched": cell["sched"],
            "io_gate": 0,
            "admit_order": "none",
            "sandbox_runtime": "none",
            "offload": 1,
            "fleet_n": int(cell.get("fleet_n", 16)),
            "workload_id": cell.get("workload_id", f"{TRACE}-s{seed}"),
            "workload_sha": "",
            "cell_extra": cell.get("cell_extra", {}),
        },
        server="kv_sim",
        server_version=__version__,
        model=PROFILE,
        harness_version=__version__,
        repo_dir=REPO,
    )


@contextlib.contextmanager
def _server_rules(rules: RuleParams | None) -> Iterator[None]:
    """The server builds its policy with the level and the v1 constants
    only. A run with its own rule constants (a tuning run) swaps the class
    the server calls for one that adds them, for this run alone."""
    if rules is None:
        yield
        return
    cls = srvmod.PhaseAwareCachePolicy
    srvmod.PhaseAwareCachePolicy = functools.partial(cls, rule_params=rules)  # type: ignore[assignment,misc]
    try:
        yield
    finally:
        srvmod.PhaseAwareCachePolicy = cls  # type: ignore[misc]


def run_cell(job: dict[str, Any]) -> dict[str, Any]:
    """One run. `job` needs seed, evict and sched. Optional: trace, shape,
    fleet_n, tier, label, close_on_exit, oracle, publish_deadline, v1 (dict
    of V1Params fields), v1_tag, rules (dict of RuleParams fields),
    rules_tag, fleet_file, replay, replay_all, log_dir."""
    seed, evict, sched = int(job["seed"]), job["evict"], job["sched"]
    trace_name = TRACE_ALIASES.get(job.get("trace") or TRACE, job.get("trace") or TRACE)
    shape = job.get("shape") or "base"
    tier = float(job.get("tier") or CPU_KV_GB)
    v1 = V1Params(**job["v1"]) if job.get("v1") else None
    rules = RuleParams(**job["rules"]) if job.get("rules") else None
    srv_kw: dict[str, Any] = {}
    if v1 is not None:
        srv_kw["v1_params"] = v1
    if job.get("publish_deadline"):
        srv_kw["publish_deadline"] = True
    drive_kw: dict[str, Any] = {}
    for k in ("close_on_exit", "oracle"):
        if job.get(k):
            drive_kw[k] = True
    fleet_id = ""
    if job.get("fleet_file"):
        trace, fleet_id = fleet_file_trace(job["fleet_file"])
        trace_name, shape = "fleet_file", "base"
    else:
        trace = shaped_trace(trace_name, seed, shape=shape, fleet_n=job.get("fleet_n"))
    fleet_n = len(trace["agents"])
    log_name = ""
    with tempfile.TemporaryDirectory() as td, _server_rules(rules):
        log_path = None
        if job.get("replay"):
            log_dir = Path(job.get("log_dir") or td)
            log_name = f"access-{evict}-{sched}-s{seed}-{uuid.uuid4().hex[:8]}.jsonl"
            log_path = log_dir / log_name

        def mk() -> Any:
            return srvmod.CalibratedNVMeKVServer(
                profile=PROFILES[PROFILE], cpu_kv_gb=tier, nvme_dir=td, policy=evict,
                sched=SCHED_TO_SIM[sched], mock_io=True, access_log=log_path, **srv_kw)

        summ = run_fleet(mk, trace, virtual=True, server_module=srvmod, **drive_kw)
        rep: dict[str, Any] = {}
        if log_path is not None:
            from benchmarks.kv_replay import gap_to_reference, load_log, replay_min, replay_online, replay_reference

            (seg,) = load_log(log_path)
            kw = {"policy_kwargs": {"v1_params": v1}} if v1 else {}
            rule_kw = {"policy_kwargs": {"rule_params": rules}} if rules else {}
            mn = replay_min(seg)
            rep["stream"] = seg.stream
            rep["stream_sizes"] = seg.sizes
            rep["capacity_blocks"] = seg.capacity
            rep["own_stream_refs"] = mn.refs
            rep["own_stream_cold"] = mn.cold
            rep["own_stream_min_misses"] = mn.misses
            levels = [evict]
            if evict == "lru" or job.get("replay_all"):
                levels = list(dict.fromkeys([evict, *REPLAY_LEVELS]))
            for lv in levels:
                lv_kw = kw if lv.startswith("phase_eta_v1") else rule_kw if lv in RULE_MODES else {}
                misses = replay_online(seg, lv, **lv_kw).misses
                rep[f"own_stream_{lv}_misses"] = misses
                if lv == evict:
                    rep["own_stream_self_misses"] = misses
            ref = replay_reference(seg)
            gap = gap_to_reference(rep["own_stream_self_misses"], ref.misses, srvmod.BLOCK_TOKENS, seg.block_bytes)
            rep["own_stream_reference_misses"] = gap.pop("reference_misses")
            rep.update(gap)
            if not job.get("log_dir"):
                log_name = ""
    extra = {
        "clock": "virtual",
        "close_on_exit": int(bool(job.get("close_on_exit"))),
        "cpu_kv_gb": tier,
        "mock_io": 1,
        "oracle": int(bool(job.get("oracle"))),
        "publish_deadline": int(bool(job.get("publish_deadline"))),
        "shape": shape,
    }
    if job.get("v1"):
        extra["v1_params"] = job.get("v1_tag", "custom")
    if job.get("rules"):
        extra["rule_params"] = job.get("rules_tag", "custom")
    if log_name:
        extra["access_log"] = log_name
    workload_id = fleet_id or f"{trace_name}-n{fleet_n}-s{seed}" + ("" if shape == "base" else f"-{shape}")
    row = provenance(seed, {"evict": evict, "sched": sched, "cell_extra": extra,
                            "fleet_n": fleet_n, "workload_id": workload_id})
    row["trace"] = trace_name
    row["shape"] = shape
    row["cell_label"] = job.get("label") or shape
    row["cpu_kv_gb"] = tier
    row["setting"] = "B" if job.get("close_on_exit") else "A"
    policy_stats = summ.pop("policy_stats")
    row.update(summ)
    row.update(rep)
    row["policy_stats"] = json.dumps(policy_stats, sort_keys=True)
    # Why the run ended, of the closed list of the results contract. A row is written only
    # for a run of the simulator that played its whole trace, so the value is always this one.
    row["end_cause"] = END_CAUSE
    check_row(row)
    return row


def run_jobs(jobs: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    if workers <= 1:
        return [run_cell(j) for j in jobs]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_cell, jobs, chunksize=2))


def build_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    seeds = parse_seeds(args.seeds)
    levels = list(STUDY_LEVELS) if args.evict == "study" else args.evict.split(",")
    if args.fleet_file:
        if args.cells:
            raise ValueError("--fleet-file and --cells do not go together")
        cells = [{"label": "fleet-" + Path(p).stem[:40], "fleet_file": p, "tier": float(tier)}
                 for p in args.fleet_file.split(",") for tier in args.cpu_kv_gb.split(",")]
        seeds = seeds[:1]  # a fleet file is one fixed workload
    elif args.cells == "study46":
        cells = study46_cells()
    elif args.cells:
        raise ValueError(f"unknown --cells {args.cells!r}; expected study46")
    else:
        cells = []
        for shape in args.shape.split(","):
            if shape not in TRACE_SHAPES:
                raise ValueError(f"unknown shape {shape!r}; expected one of {TRACE_SHAPES}")
            for tier in args.cpu_kv_gb.split(","):
                cells.append({"label": shape, "trace": args.trace, "shape": shape,
                              "tier": float(tier), "fleet_n": args.fleet_n})
    settings = ["B"] if args.close_on_exit else [s for s in args.settings.split(",") if s]
    for s in settings:
        if s not in ("A", "B"):
            raise ValueError(f"unknown setting {s!r}; expected A or B")
    jobs = []
    for cell in cells:
        for setting in settings:
            for seed in seeds:
                for ev in levels:
                    for sch in args.sched.split(","):
                        jobs.append({
                            **cell, "seed": seed, "evict": ev, "sched": sch,
                            "replay": args.replay or args.replay_all, "replay_all": args.replay_all,
                            "log_dir": args.log_dir, "close_on_exit": setting == "B",
                            "oracle": ev.endswith("_oracle"),
                            "publish_deadline": args.publish_deadline and sch == "vft",
                        })
    return jobs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="KV simulator matrix (simulator-only results)")
    ap.add_argument("--out", required=True, help="JSONL file to append rows to")
    ap.add_argument("--seeds", default="7")
    ap.add_argument("--evict", default=",".join(DEFAULT_LEVELS),
                    help=f"levels, comma list, or 'study' for {','.join(STUDY_LEVELS)}")
    ap.add_argument("--fleet-file", default="",
                    help="fleet files (copack-fleet/1), comma list; replaces --trace, --fleet-n and --shape")
    ap.add_argument("--sched", default="fcfs,vft")
    ap.add_argument("--trace", default=TRACE, help="a trace of workloads.generate_trace, or T1, T2, T3n64, T3n100, T4, T5")
    ap.add_argument("--cpu-kv-gb", default=str(CPU_KV_GB), help="CPU tier sizes in GiB, comma list")
    ap.add_argument("--fleet-n", type=int, default=None, help="number of agents (default: the trace's own)")
    ap.add_argument("--shape", default="base", help=f"workload shapes, comma list of {','.join(TRACE_SHAPES)}")
    ap.add_argument("--cells", default="", help="study46: the 23 fixed cells of the policy study; replaces --trace, --cpu-kv-gb, --fleet-n and --shape")
    ap.add_argument("--settings", default="A", help="A (no CLOSED after the last turn), B (CLOSED), or A,B")
    ap.add_argument("--replay", action="store_true", help="log each run and add the replay's counts on its own stream")
    ap.add_argument("--replay-all", action="store_true", help="as --replay, with every default level on every row")
    ap.add_argument("--log-dir", default="", help="keep the access logs here (default: not kept)")
    ap.add_argument("--close-on-exit", action="store_true", help="same as --settings B")
    ap.add_argument("--publish-deadline", action="store_true", help="vft cells publish deadlines")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    rows = run_jobs(build_jobs(args), args.workers)
    with open(args.out, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
