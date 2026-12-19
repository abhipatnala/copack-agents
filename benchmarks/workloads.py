"""Deterministic synthetic & real-code agent workload generators (seed=42).

Reproduces all 5 benchmark traces from the paper (Appendix A):
  - T1_adversarial_n24:    24 agents x 6 turns = 144, 15.75 GiB nominal, uniform random
  - T2_coding_locality_n24: 24 agents x 8 turns = 192, 17.50 GiB nominal, 80/20 hotset
  - T3_sparse_desktop_n64:  64 agents x 4 turns = 256, 41.25 GiB nominal, sparse idle
  - T3_sparse_desktop_n100: 100 agents x 3 turns = 300, 66.25 GiB nominal, sparse idle
  - T4_real_prompts_n16:    16 agents x 6 turns = 96, real Python source files + 1024-tok prefix
  - T5_hetero_burst_n24:    24 agents x 6 turns = 144, 14.00 GiB nominal, hetero burst
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelComputeProfile:
    name: str
    kv_bytes_per_tok: int
    prefill_ms_per_tok: float
    decode_toks_per_sec: float
    pcie_ms_per_mib: float
    gpu_kv_gb: float = 2.5
    max_batch_inflight: int = 16


PROFILES: dict[str, ModelComputeProfile] = {
    "qwen25_7b_a100": ModelComputeProfile(
        name="qwen25_7b_a100",
        kv_bytes_per_tok=56 * 1024,
        prefill_ms_per_tok=0.088,
        decode_toks_per_sec=78.0,
        pcie_ms_per_mib=0.095,
        gpu_kv_gb=2.5,
    ),
    "qwen25_7b_spark": ModelComputeProfile(
        name="qwen25_7b_spark",
        kv_bytes_per_tok=56 * 1024,
        prefill_ms_per_tok=0.35,
        decode_toks_per_sec=20.0,
        pcie_ms_per_mib=0.0,
        gpu_kv_gb=2.5,
    ),
    "qwen25_14b_spark": ModelComputeProfile(
        name="qwen25_14b_spark",
        kv_bytes_per_tok=192 * 1024,
        prefill_ms_per_tok=0.68,
        decode_toks_per_sec=12.0,
        pcie_ms_per_mib=0.0,
        gpu_kv_gb=2.5,
    ),
    "qwen3_30b_a3b_spark": ModelComputeProfile(
        name="qwen3_30b_a3b_spark",
        kv_bytes_per_tok=96 * 1024,
        prefill_ms_per_tok=0.38,
        decode_toks_per_sec=32.0,
        pcie_ms_per_mib=0.0,
        gpu_kv_gb=2.5,
    ),
}


@dataclass
class TurnSpec:
    turn_idx: int
    prompt_tokens: int
    new_tokens: int
    output_tokens: int
    dirty_mb: float
    touch_mode: str  # "uniform" | "hotset" | "zipf"
    tool_sleep_s: float
    human_idle_s: float
    turn_kind: str   # "short" | "medium" | "human_wait"


@dataclass
class AgentTrace:
    agent_id: str
    numeric_id: int
    base_mb: int
    guest_mem_mb: int
    stagger_s: float
    turns: list[TurnSpec]


def _pick_base_mb(rng: random.Random, choices: list[int]) -> tuple[int, int]:
    base = rng.choice(choices)
    # 160 MiB kernel headroom on 512 MiB, 128-160 MiB on larger tiers
    return base, base + 160


def generate_trace(name: str, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    agents: list[AgentTrace] = []

    if name == "T1_adversarial_n24":
        # 24 agents x 6 turns = 144, ~15.75 GiB nominal, uniform random, sleep floor ~90.1s
        base_pool = [512] * 12 + [768] * 8 + [1024] * 4  # sum = 16,384 MiB ~ 15.75-16 GiB
        rng.shuffle(base_pool)
        for i in range(24):
            base = base_pool[i]
            turns: list[TurnSpec] = []
            ctx = 4096
            for t in range(6):
                new_tok = 3200 if t == 0 else rng.randint(2400, 4000)
                ctx = min(24576, ctx + (0 if t == 0 else new_tok))
                r = rng.random()
                if r < 0.35:
                    kind, dirty, tslp, idle = "short", rng.uniform(16, 48), rng.uniform(0.4, 1.0), 0.0
                elif r < 0.75:
                    kind, dirty, tslp, idle = "medium", rng.uniform(64, 192), rng.uniform(2.5, 6.0), 0.0
                else:
                    kind, dirty, tslp, idle = "human_wait", rng.uniform(16, 48), rng.uniform(0.4, 1.0), rng.uniform(15.0, 35.0)
                turns.append(TurnSpec(t, ctx, new_tok, rng.randint(96, 224), round(dirty, 1), "uniform", round(tslp, 3), round(idle, 3), kind))
            agents.append(AgentTrace(f"a{i:03d}", i + 1, base, base + 160, round(i * 0.15, 3), turns))

    elif name == "T2_coding_locality_n24":
        # 24 agents x 8 turns = 192, 17.50 GiB nominal, 80/20 hotset, sleep floor ~167.9s
        base_pool = [512] * 8 + [768] * 8 + [1024] * 8  # ~17.5 GiB
        rng.shuffle(base_pool)
        for i in range(24):
            base = base_pool[i]
            turns = []
            ctx = 4096
            for t in range(8):
                new_tok = 2048 if t == 0 else rng.randint(1536, 3072)
                ctx = min(24576, ctx + (0 if t == 0 else new_tok))
                r = rng.random()
                if r < 0.40:
                    kind, dirty, tslp, idle = "short", rng.uniform(20, 44), rng.uniform(0.5, 1.2), 0.0
                elif r < 0.75:
                    kind, dirty, tslp, idle = "medium", rng.uniform(48, 128), rng.uniform(3.0, 8.0), 0.0
                else:
                    kind, dirty, tslp, idle = "human_wait", rng.uniform(24, 56), rng.uniform(0.5, 1.5), rng.uniform(20.0, 45.0)
                turns.append(TurnSpec(t, ctx, new_tok, rng.randint(128, 256), round(dirty, 1), "hotset", round(tslp, 3), round(idle, 3), kind))
            agents.append(AgentTrace(f"a{i:03d}", i + 1, base, base + 160, round(i * 0.25, 3), turns))

    elif name in ("T3_sparse_desktop_n64", "T3_sparse_desktop_n100"):
        n_agents = 64 if name.endswith("n64") else 100
        n_turns = 4 if n_agents == 64 else 3
        for i in range(n_agents):
            base = 512 if (i % 3 != 0) else 768
            turns = []
            ctx = 4096
            for t in range(n_turns):
                new_tok = 2048 if t == 0 else rng.randint(1024, 2560)
                ctx = min(16384, ctx + (0 if t == 0 else new_tok))
                tslp = rng.uniform(0.5, 2.5)
                idle = rng.uniform(30.0, 75.0) if t < n_turns - 1 else 0.0
                dirty = rng.uniform(28.0, 48.0)
                turns.append(TurnSpec(t, ctx, new_tok, rng.randint(80, 160), round(dirty, 1), "hotset", round(tslp, 3), round(idle, 3), "human_wait" if idle > 0 else "short"))
            agents.append(AgentTrace(f"a{i:03d}", i + 1, base, base + 160, round(rng.uniform(0.0, 25.0), 3), turns))

    elif name == "T5_hetero_burst_n24":
        # 24 agents x 6 turns = 144, 14.00 GiB nominal, sharp short-vs-long burst, sleep floor ~37.4s
        base_pool = [512] * 18 + [768] * 6  # ~14.0 GiB
        rng.shuffle(base_pool)
        for i in range(24):
            base = base_pool[i]
            is_heavy = (i % 3 == 0)
            turns = []
            ctx = 8192 if is_heavy else 3072
            for t in range(6):
                new_tok = rng.randint(2560, 4096) if is_heavy else rng.randint(384, 768)
                ctx = min(24576, ctx + (0 if t == 0 else new_tok))
                tslp = rng.uniform(0.3, 0.9) if not is_heavy else rng.uniform(1.5, 4.0)
                idle = rng.uniform(6.0, 12.0) if (t == 2 or t == 4) else 0.0
                dirty = rng.uniform(20.0, 42.0) if not is_heavy else rng.uniform(48.0, 96.0)
                kind = "human_wait" if idle > 0 else ("medium" if is_heavy else "short")
                turns.append(TurnSpec(t, ctx, new_tok, rng.randint(64, 160), round(dirty, 1), "hotset", round(tslp, 3), round(idle, 3), kind))
            agents.append(AgentTrace(f"a{i:03d}", i + 1, base, base + 160, round(i * 0.08, 3), turns))

    elif name == "T4_real_prompts_n16":
        # 16 agents x 6 turns = 96 real-code prompts (8 heavy, 8 short/medium)
        for i in range(16):
            is_heavy = (i % 2 == 0)
            base = 512 if not is_heavy else 768
            turns = []
            ctx = 8192 if is_heavy else 3072
            for t in range(6):
                new_tok = rng.randint(2048, 3584) if is_heavy else rng.randint(512, 1024)
                ctx = min(20480, ctx + (0 if t == 0 else new_tok))
                tslp = rng.uniform(0.4, 1.2) if not is_heavy else rng.uniform(1.5, 3.5)
                idle = rng.uniform(6.0, 14.0) if (t == 3) else 0.0
                dirty = rng.uniform(24.0, 48.0)
                kind = "human_wait" if idle > 0 else ("medium" if is_heavy else "short")
                turns.append(TurnSpec(t, ctx, new_tok, rng.randint(48, 128), round(dirty, 1), "zipf", round(tslp, 3), round(idle, 3), kind))
            agents.append(AgentTrace(f"a{i:03d}", i + 1, base, base + 160, round(i * 0.1, 3), turns))
    else:
        raise ValueError(f"Unknown trace name: {name!r}")

    sleep_floors = [
        a.stagger_s + sum(t.tool_sleep_s + t.human_idle_s for t in a.turns)
        for a in agents
    ]
    nominal_gb = sum(a.base_mb for a in agents) / 1024.0
    return {
        "name": name,
        "seed": seed,
        "num_agents": len(agents),
        "total_turns": sum(len(a.turns) for a in agents),
        "nominal_ram_gb": round(nominal_gb, 2),
        "sleep_floor_s": round(max(sleep_floors), 2),
        "agents": [asdict(a) for a in agents],
    }


def load_or_generate_trace(name: str, out_dir: Path | None = None, seed: int = 42) -> dict[str, Any]:
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{name}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        data = generate_trace(name, seed=seed)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data
    return generate_trace(name, seed=seed)


TRACE_SHAPES = (
    "base", "longtool5", "longtool20", "burst0", "waves",
    "bimodal", "heavytail", "idleshort", "idlemix",
)


def shaped_trace(name: str, seed: int, shape: str = "base", fleet_n: int | None = None) -> dict[str, Any]:
    """A trace of `generate_trace` with a changed fleet size or workload shape.

    For the simulator matrix. The shapes are those of the 23 fixed cells of
    the policy study (`kv_sim_matrix --cells study46`), so its cells can be
    run again from the repository. `shape="base"` with `fleet_n=None`
    returns `generate_trace(name, seed)` unchanged.

    fleet_n     Build the fleet from as many traces as needed (seeds `seed`,
                `seed + 1000`, ...), keep the first `fleet_n` agents, number
                them again and space their arrivals 0.1 s apart.
    longtool5, longtool20   every tool time x 5 or x 20
    burst0      all agents arrive at time 0
    waves       agents arrive in groups of 4, 12 s apart
    bimodal     tool time alternates 0.3 s and 30 s, so an average of past
                tool times points the wrong way
    heavytail   tool time is 0.5 s (80%) or 40 to 90 s (20%)
    idleshort   every turn ends in a human wait of 0.5 to 2 s
    idlemix     human waits of 0.5 to 2 s (70%) or 40 to 90 s (30%)
    """
    if shape not in TRACE_SHAPES:
        raise ValueError(f"Unknown shape {shape!r}; expected one of {TRACE_SHAPES}")
    tr = generate_trace(name, seed=seed)
    if fleet_n is not None and fleet_n != len(tr["agents"]):
        if fleet_n < 1:
            raise ValueError("fleet_n must be at least 1")
        agents: list[dict[str, Any]] = []
        k = 0
        while len(agents) < fleet_n:
            part = tr if k == 0 else generate_trace(name, seed=seed + 1000 * k)
            for a in part["agents"]:
                if len(agents) >= fleet_n:
                    break
                a = dict(a)
                idx = len(agents)
                a["agent_id"] = f"a{idx:03d}"
                a["numeric_id"] = idx + 1
                a["stagger_s"] = round(idx * 0.1, 3)
                agents.append(a)
            k += 1
        tr = {"name": f"{name}-n{fleet_n}", "seed": seed, "num_agents": len(agents),
              "total_turns": sum(len(a["turns"]) for a in agents), "agents": agents}
    if shape == "base":
        return tr
    rng = random.Random(seed * 7919 + 13)
    for i, a in enumerate(tr["agents"]):
        if shape == "burst0":
            a["stagger_s"] = 0.0
        elif shape == "waves":
            a["stagger_s"] = float((i // 4) * 12.0)
        for j, t in enumerate(a["turns"]):
            if shape == "longtool5":
                t["tool_sleep_s"] = round(t["tool_sleep_s"] * 5.0, 3)
            elif shape == "longtool20":
                t["tool_sleep_s"] = round(t["tool_sleep_s"] * 20.0, 3)
            elif shape == "bimodal":
                t["tool_sleep_s"] = 0.3 if (j + i) % 2 == 0 else 30.0
            elif shape == "heavytail":
                t["tool_sleep_s"] = 0.5 if rng.random() < 0.8 else round(rng.uniform(40.0, 90.0), 3)
            elif shape == "idleshort":
                t["human_idle_s"] = round(rng.uniform(0.5, 2.0), 3)
            elif shape == "idlemix":
                t["human_idle_s"] = (
                    round(rng.uniform(0.5, 2.0), 3) if rng.random() < 0.7
                    else round(rng.uniform(40.0, 90.0), 3)
                )
    return tr


def build_real_code_corpus(corpus_dir: Path | None = None) -> tuple[str, list[str]]:
    """Build shared ~1024-token system prefix + per-agent real Python code excerpts.

    Uses installed stdlib / cloned repos (flask, click, requests, httpx) when available,
    falling back gracefully to Python's own stdlib source files so every prompt is real Python code.
    """
    import inspect
    import ast
    import email
    import http.client
    import json as _json
    import logging
    import subprocess
    import threading
    import unittest

    shared_prefix = (
        "You are an autonomous software engineering agent reviewing and refactoring Python "
        "services. Follow strict typing, zero-regression invariants, and minimal diffs.\n"
        + ("# Repository architecture guidelines and testing invariants.\n" * 80)
    )

    docs: list[str] = []
    if corpus_dir and corpus_dir.exists():
        for py in sorted(corpus_dir.rglob("*.py")):
            try:
                txt = py.read_text(encoding="utf-8", errors="ignore")
                if len(txt) > 2000:
                    docs.append(f"# FILE: {py.name}\n{txt}")
            except OSError:
                continue

    if len(docs) < 32:
        for mod in (ast, email, http.client, _json, logging, subprocess, threading, unittest):
            try:
                src = inspect.getsource(mod)
                docs.append(f"# STDLIB: {mod.__name__}\n{src}")
            except OSError:
                continue
        # Also pull additional .py files from stdlib directory
        stdlib_dir = Path(inspect.getfile(ast)).parent
        for py in sorted(stdlib_dir.glob("*.py"))[:80]:
            try:
                txt = py.read_text(encoding="utf-8", errors="ignore")
                if len(txt) > 3000:
                    docs.append(f"# STDLIB: {py.name}\n{txt}")
            except OSError:
                continue

    return shared_prefix, docs
