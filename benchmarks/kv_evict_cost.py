"""Cost of one eviction call of the phase policy, against tier size.

Five ways are timed. All pick the same victims
(tests/test_policy_evict_index.py, tests/test_policy_cost.py):

    sorted      the core's old rule (df43d56): score every block and sort
                them all (`PhaseAwareCachePolicy(use_index=False)`)
    index       the core's default: one score per owner set, then a merge
                of the groups' least recently used blocks
    rank        ranking only: `PhaseAwareCachePolicy.rank_keys` over a key
                list that is built before the clock starts. It is a part
                of the plugin's call, not the call.
    plugin      the whole `evict()` call of the vLLM plugin, against a
                stand-in for vLLM's base class (benchmarks/vllm_standin.py):
                the phase reload check, the walk of the base class's order,
                a chunk lookup for each block, the ranking and the removal
                of the victim.
    plugin_old  the plugin's old rule in the same harness: the walk, a score
                for every block and a sort of them all. The victim's removal
                is not in the time.

`sorted` and `index` are what the simulator and the replay pay. `plugin` is
the nearest thing here to what an engine thread pays, with one limit: the
stand-in's walk is not vLLM's walk, so a real server can cost more or less.

The script fills a tier with N blocks owned by A agents in mixed phases and
times calls that evict one block (the block is put back, untimed, so N
stays fixed).

    python3 -m benchmarks.kv_evict_cost --sizes 1000,10000,100000 --agents 96

Prints one JSON line per (mode, way, size): what the line times, and the
median, p95 and max microseconds per call. A plain OrderedDict LRU pop is
timed as the floor. The numbers are for this host's CPU and Python, with no
vLLM. A live run measures the real cost: the policy adds the time of every
evict() call to its `timing` values, and the plugin writes them to
COPACK_POLICY_STATS_OUT.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import tempfile
import time
from collections import OrderedDict
from typing import Any
from unittest import mock

from benchmarks.vllm_standin import StandInChunk, StandInReq, load_plugin_module
from copack_agents.vllm_phase_policy import PhaseAwareCachePolicy

PHASES = ("THINKING", "ACTING", "IDLE", "CLOSED")
WAYS = ("sorted", "index", "rank", "plugin", "plugin_old")
WHAT = {
    "floor": "one OrderedDict pop",
    "sorted": "core, old rule: score and sort every block",
    "index": "core, index: one score per owner set",
    "rank": "ranking only (rank_keys); not the plugin's call",
    "plugin": "whole evict() call of the plugin, stand-in base class",
    "plugin_old": "plugin's old rule, stand-in base class: walk, score and sort every block",
}


def _phase_table(mode: str, n_blocks: int, n_agents: int, seed: int) -> tuple[random.Random, dict[str, Any], float]:
    rng = random.Random(f"{seed}:{mode}:{n_blocks}")
    now = 10_000.0
    table = {}
    for i in range(n_agents):
        ph = PHASES[i % 3] if i % 25 else "CLOSED"
        table[f"a{i:04d}"] = {"phase": ph, "ts": now - rng.uniform(0.0, 30.0),
                              "expected_tool_s": rng.uniform(0.5, 4.0), "est_prefill_toks": 2048}
    return rng, table, now


def make_policy(
    mode: str, n_blocks: int, n_agents: int, seed: int = 0, use_index: bool = True
) -> tuple[PhaseAwareCachePolicy, float]:
    rng, table, now = _phase_table(mode, n_blocks, n_agents, seed)
    pol = PhaseAwareCachePolicy(mode=mode, use_index=use_index)
    pol.set_phases_direct(table, queue_wait_ewma_s=1.0, tool_dur_ewma_s=3.0, priority_enabled=True)
    for b in range(n_blocks):
        pol.put(("blk", b), agent_id=f"a{rng.randrange(n_agents):04d}")
    return pol, now


def make_plugin(mode: str, n_blocks: int, n_agents: int, seed: int = 0) -> tuple[Any, dict[Any, str], float]:
    """The vLLM plugin on the stand-in base class, with the blocks, owners
    and phase table of `make_policy`. Returns the plugin, each block's
    owner, and the clock value of the phase table."""
    rng, table, now = _phase_table(mode, n_blocks, n_agents, seed)
    mod = load_plugin_module()
    with tempfile.TemporaryDirectory() as td:
        env = {"COPACK_POLICY_MODE": mode, "COPACK_PHASE_MAP_PATH": os.path.join(td, "no-phase-map.json")}
        with mock.patch.dict(os.environ, env):
            for name in ("COPACK_ACCESS_LOG", "COPACK_PHASE_SHM_PATH", "COLOC_PHASE_SHM_PATH",
                         "COPACK_POLICY_STATS_OUT", "COLOC_POLICY_STATS_OUT", "COPACK_HOLD_RELOAD_S_PER_BLOCK"):
                os.environ.pop(name, None)
            pol = mod.VLLMPhaseAwareCachePolicy(cache_capacity=n_blocks)
    pol._core.set_phases_direct(table, queue_wait_ewma_s=1.0, tool_dur_ewma_s=3.0, priority_enabled=True)
    owners: dict[Any, str] = {}
    for b in range(n_blocks):
        key = ("blk", b)
        owners[key] = f"a{rng.randrange(n_agents):04d}"
        pol.insert(key, StandInChunk(b), StandInReq(owners[key]))
    return pol, owners, now


def time_plugin(mode: str, n_blocks: int, n_agents: int, calls: int, way: str = "plugin") -> list[float]:
    pol, owners, now = make_plugin(mode, n_blocks, n_agents)
    out = []
    for i in range(calls):
        t = now + i * 1e-3
        # The plugin reads the clock itself. Give it the clock of the phase table.
        with mock.patch("time.monotonic", return_value=t):
            if way == "plugin":
                t0 = time.perf_counter()
                ((victim, chunk),) = pol.evict(1, set())
                out.append((time.perf_counter() - t0) * 1e6)
            else:
                t0 = time.perf_counter()
                (victim,) = pol._victim_keys_reference(1, set(), t)
                out.append((time.perf_counter() - t0) * 1e6)
                ((evicted, chunk),) = pol.evict(1, set())
                assert evicted == victim
        pol.insert(victim, StandInChunk(chunk.chunk_id), StandInReq(owners[victim]))
    return out


def time_mode(mode: str, n_blocks: int, n_agents: int, calls: int, way: str = "index") -> list[float]:
    if way not in WAYS:
        raise ValueError(f"way must be one of {WAYS}")
    if way in ("plugin", "plugin_old"):
        return time_plugin(mode, n_blocks, n_agents, calls, way)
    pol, now = make_policy(mode, n_blocks, n_agents, use_index=(way != "sorted"))
    owners = {k: next(iter(v)) for k, v in pol._owners.items()}
    out = []
    for i in range(calls):
        t = now + i * 1e-3
        if way == "rank":
            keys = list(pol._lru)  # the order; building it is not timed
            t0 = time.perf_counter()
            (victim,), _ = pol.rank_keys(((k, 0) for k in keys), 1, t)
            out.append((time.perf_counter() - t0) * 1e6)
            pol.remove(victim)
        else:
            t0 = time.perf_counter()
            (victim,) = pol.select_victims(count=1, now=t)
            out.append((time.perf_counter() - t0) * 1e6)
        pol.put(victim, agent_id=owners.get(victim))
    return out


def time_lru(n_blocks: int, calls: int) -> list[float]:
    d: OrderedDict = OrderedDict((("blk", b), None) for b in range(n_blocks))
    out = []
    for _ in range(calls):
        t0 = time.perf_counter()
        k, _ = d.popitem(last=False)
        out.append((time.perf_counter() - t0) * 1e6)
        d[k] = None
    return out


def summarize(xs: list[float]) -> dict[str, float]:
    s = sorted(xs)
    return {
        "median_us": round(statistics.median(s), 1),
        "p95_us": round(s[min(len(s) - 1, int(0.95 * (len(s) - 1)))], 1),
        "max_us": round(s[-1], 1),
        "calls": len(s),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="evict() cost against CPU-tier size")
    ap.add_argument("--sizes", default="1000,10000,100000")
    ap.add_argument("--agents", type=int, default=96)
    ap.add_argument("--modes", default="auto_belady,phase_eta_v1,closed_only")
    ap.add_argument("--ways", default=",".join(WAYS))
    ap.add_argument("--budget-calls", type=int, default=2_000_000,
                    help="calls x blocks per (mode, way, size), at least 20 calls")
    args = ap.parse_args(argv)
    for n in (int(x) for x in args.sizes.split(",")):
        calls = max(20, min(2000, args.budget_calls // n))
        print(json.dumps({"mode": "ordered_dict_lru_pop", "way": "floor", "times": WHAT["floor"], "blocks": n,
                          **summarize(time_lru(n, calls))}))
        for mode in args.modes.split(","):
            for way in args.ways.split(","):
                xs = time_mode(mode, n, args.agents, calls, way)
                print(json.dumps({"mode": mode, "way": way, "times": WHAT[way], "blocks": n,
                                  "agents": args.agents, **summarize(xs)}))
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
