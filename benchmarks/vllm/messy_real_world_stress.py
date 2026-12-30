"""True Messy Real-World Heterogeneous Coding-Agent Stress Test (v2.4).

Randomly composes a realistic, messy developer fleet inside a single total agent count N
with mixed workflow complexities, expanding long-horizon contexts, variable tool RSS &
durations, long human-in-the-loop/CI pauses, and unique per-agent prompts + cache_salts.

Four randomly mixed tiers (reproducible via --seed for exact A/B across schedulers):
  1. SIMPLE  (~45%): 2-3 turns,  1.5k ->  3.5k tok ctx,  48-96  out toks,  75-95  MiB RSS, 0.5-2.0s pause
  2. MEDIUM  (~35%): 4-6 turns,  4.0k -> 10.0k tok ctx,  96-192 out toks, 130-170 MiB RSS, 2.0-6.0s pause
  3. COMPLEX (~15%): 8-12 turns, 10.0k -> 22.0k tok ctx, 160-320 out toks, 200-270 MiB RSS, 3.0-9.0s pause
     -> Tests real KV-cache expansion (~1.2 GiB KV per agent on 7B!), NVMe KV reload hits,
        multi-turn delta growth, and starvation-free Virtual Finish Time (VFT) scheduling!
  4. SLEEPER (~5%):  3-5 turns,  6.0k -> 14.0k tok ctx,  96-160 out toks, 140-180 MiB RSS, 15-28s IDLE!
     -> Tests human-in-the-loop / slow-CI pauses: verifies zero-swap NVMe freeze/thaw,
        auto_belady IDLE-first KV eviction, and SHA-256 state restore!

Ground-truth KV-Cache Hit Verification:
  Scrapes live vLLM 0.35.0 Prometheus /metrics before & after each run to measure:
    - GPU VRAM prefix cache hit rate   (vllm:prefix_cache_hits_total / queries)
    - CPU+NVMe offload KV hit rate     (vllm:external_prefix_cache_hits_total / queries)
    - Combined total KV cache hit rate & total KV tokens reused (millions)
    - Complex long-horizon Turn-0 (cold) vs Turn-t>=1 (warm expanding) TTFT speedup!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime
import errno
import hashlib
import json
import math
import os
import random
import re
import resource
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from copack_agents import __version__ as HARNESS_VERSION
from copack_agents import leak_check as _leak, phase_shm as _phase_shm, provenance as _prov
from copack_agents.budget_shm import BudgetSHM
from copack_agents.io_gate import NVMeIOGate
from copack_agents.nvme_kv_gc import NVMeKVGarbageCollector
from copack_agents.phase_shm import QOS_BATCH, QOS_HIGH, QOS_NORMAL, PhaseMapSHM
from copack_agents.priority_proxy import (
    SCHED_KEYS,
    CacheSaltRegistry,
    PrioritySchedulerHelper,
    QueuePacingGate,
    check_sched_key,
)
from copack_agents.rebalancer import (
    ElasticMemoryOrchestrator,
    SandboxPressure,
    scrape_vllm_metrics,
)
from copack_agents.vllm_phase_policy import (
    PHASE_ACTING,
    PHASE_CLOSED,
    PHASE_IDLE,
    PHASE_THINKING,
    VALID_MODES as PLUGIN_EVICT_MODES,
)

from benchmarks.firecracker.density_stress import detect_block_device, get_block_rw_bytes, percentile
from benchmarks.vllm.real_agent_stress import (
    CoLocatedSandboxCoordinator,
    GpuTelemetrySampler,
    parent_cgroup_name,
    record_run_names,
    unix_json_rpc,
)
from benchmarks.vllm.vllm_bench import stream_vllm_completion


@dataclass(frozen=True)
class MessyAgentProfile:
    agent_id: str
    tier: str                 # "simple" | "medium" | "complex" | "sleeper"
    repo_idx: int
    turns: int
    init_context_chars: int   # ~4 chars/token; controls Turn-0 KV size
    delta_chars_per_turn: int # controls multi-turn KV expansion
    max_prompt_chars: int     # caps inside 24k tok max_model_len
    max_output_tokens: int
    target_rss_mb: float
    idle_pause_s: float
    arrival_delay_s: float
    extra_pytest_passes: int  # 1 for simple/medium, 2 for complex heavy builds


def agent_rng(seed: int, agent_id: str, purpose: str = "") -> random.Random:
    """Per-agent generator that is the same in every process.

    Python seeds a str through SHA-512. hash() of a str or of a tuple that
    holds one changes from process to process, so it must never be a seed.
    """
    key = f"{seed}:{purpose}:{agent_id}" if purpose else f"{seed}:{agent_id}"
    return random.Random(key)


def sample_messy_fleet(
    total_n: int,
    num_repos: int,
    seed: int = 42,
    weights: tuple[float, float, float, float] = (0.45, 0.35, 0.15, 0.05),
    arrival_rate_per_s: float = 0.0,
) -> list[MessyAgentProfile]:
    """Randomly compose a heterogeneous batch of `total_n` coding agents.

    When `arrival_rate_per_s > 0`, uses an open-loop Poisson arrival process
    (`expovariate(arrival_rate_per_s)`) instead of a bounded uniform wave.
    """
    rng = random.Random(seed)
    tiers = ["simple", "medium", "complex", "sleeper"]

    # Sample tier labels randomly according to weights, ensuring at least 1 complex & 1 sleeper for N>=16
    chosen = rng.choices(tiers, weights=weights, k=total_n)
    if total_n >= 16:
        if "complex" not in chosen:
            chosen[0] = "complex"
        if "sleeper" not in chosen:
            chosen[1] = "sleeper"
    rng.shuffle(chosen)

    profiles: list[MessyAgentProfile] = []
    wave_span_s = max(6.0, min(90.0, total_n * 0.45))
    poisson_t = 0.0

    for i, tier in enumerate(chosen):
        aid = f"mdev_{i:03d}"
        repo_idx = rng.randrange(num_repos)
        if arrival_rate_per_s > 0.0:
            poisson_t += rng.expovariate(arrival_rate_per_s)
            arrival = round(poisson_t, 2)
        else:
            arrival = round(rng.uniform(0.0, wave_span_s), 2)

        if tier == "simple":
            profiles.append(
                MessyAgentProfile(
                    agent_id=aid,
                    tier=tier,
                    repo_idx=repo_idx,
                    turns=rng.randint(2, 3),
                    init_context_chars=rng.randint(5_000, 9_000),      # ~1.3k-2.2k tok
                    delta_chars_per_turn=rng.randint(2_000, 3_500),    # expands to ~3.5k tok
                    max_prompt_chars=18_000,
                    max_output_tokens=rng.randint(48, 96),
                    target_rss_mb=round(rng.uniform(75.0, 95.0), 1),
                    idle_pause_s=round(rng.uniform(0.5, 2.0), 2),
                    arrival_delay_s=arrival,
                    extra_pytest_passes=1,
                )
            )
        elif tier == "medium":
            profiles.append(
                MessyAgentProfile(
                    agent_id=aid,
                    tier=tier,
                    repo_idx=repo_idx,
                    turns=rng.randint(4, 6),
                    init_context_chars=rng.randint(14_000, 22_000),    # ~3.5k-5.5k tok
                    delta_chars_per_turn=rng.randint(3_500, 5_500),    # expands to ~10k tok
                    max_prompt_chars=44_000,
                    max_output_tokens=rng.randint(96, 176),
                    target_rss_mb=round(rng.uniform(130.0, 170.0), 1),
                    idle_pause_s=round(rng.uniform(2.0, 5.5), 2),
                    arrival_delay_s=arrival,
                    extra_pytest_passes=1,
                )
            )
        elif tier == "complex":
            profiles.append(
                MessyAgentProfile(
                    agent_id=aid,
                    tier=tier,
                    repo_idx=repo_idx,
                    turns=rng.randint(8, 12),
                    init_context_chars=rng.randint(34_000, 46_000),    # ~8.5k-11.5k tok cold!
                    delta_chars_per_turn=rng.randint(4_500, 7_000),    # expands up to ~22k tok!
                    max_prompt_chars=88_000,                           # ~22k tokens (fits 28k ctx)
                    max_output_tokens=rng.randint(160, 288),
                    target_rss_mb=round(rng.uniform(200.0, 265.0), 1),
                    idle_pause_s=round(rng.uniform(3.0, 8.0), 2),
                    arrival_delay_s=arrival,
                    extra_pytest_passes=2,
                )
            )
        else:  # sleeper (human-in-the-loop / slow CI)
            profiles.append(
                MessyAgentProfile(
                    agent_id=aid,
                    tier=tier,
                    repo_idx=repo_idx,
                    turns=rng.randint(3, 5),
                    init_context_chars=rng.randint(20_000, 30_000),    # ~5k-7.5k tok
                    delta_chars_per_turn=rng.randint(4_000, 6_000),    # expands to ~14k tok
                    max_prompt_chars=60_000,
                    max_output_tokens=rng.randint(96, 160),
                    target_rss_mb=round(rng.uniform(140.0, 180.0), 1),
                    idle_pause_s=round(rng.uniform(15.0, 26.0), 2),
                    arrival_delay_s=arrival,
                    extra_pytest_passes=1,
                )
            )
    return profiles


def scrape_vllm_kv_metrics(base_url: str) -> dict[str, float]:
    """Scrape live vLLM 0.35.0 Prometheus counters for exact KV cache hit verification."""
    out: dict[str, float] = {
        "prefix_queries": 0.0,
        "prefix_hits": 0.0,
        "ext_queries": 0.0,
        "ext_hits": 0.0,
        "kv_usage_perc": 0.0,
        "waiting_capacity": 0.0,
        "tier2_dram_hits": 0.0,
        "tier2_dram_queries": 0.0,
        "tier2_dram_read_bytes": 0.0,
        "tier3_fs_hits": 0.0,
        "tier3_fs_queries": 0.0,
        "tier3_fs_read_bytes": 0.0,
    }
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=5.0) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            metric, val_s = parts[0], parts[1]
            try:
                val = float(val_s)
            except ValueError:
                continue
            if metric.startswith("vllm:prefix_cache_queries_total"):
                out["prefix_queries"] += val
            elif metric.startswith("vllm:prefix_cache_hits_total"):
                out["prefix_hits"] += val
            elif metric.startswith("vllm:external_prefix_cache_queries_total"):
                out["ext_queries"] += val
            elif metric.startswith("vllm:external_prefix_cache_hits_total"):
                out["ext_hits"] += val
            elif metric.startswith("vllm:kv_cache_usage_perc"):
                out["kv_usage_perc"] = max(out["kv_usage_perc"], val)
            elif metric.startswith("vllm:num_requests_waiting_by_reason") and 'reason="capacity"' in metric:
                out["waiting_capacity"] += val
            elif metric.startswith("vllm:kv_offload_tiering_chunk_hits_total"):
                if "ElasticRAMSlabTierManager" in metric:
                    out["tier2_dram_hits"] += val
                elif 'tier="fs"' in metric or ':fs"' in metric or "FileSystem" in metric:
                    out["tier3_fs_hits"] += val
            elif metric.startswith("vllm:kv_offload_tiering_chunk_queries_total"):
                if "ElasticRAMSlabTierManager" in metric:
                    out["tier2_dram_queries"] += val
                elif 'tier="fs"' in metric or ':fs"' in metric or "FileSystem" in metric:
                    out["tier3_fs_queries"] += val
            elif metric.startswith("vllm:kv_offload_tiering_read_bytes_total"):
                if "ElasticRAMSlabTierManager" in metric:
                    out["tier2_dram_read_bytes"] += val
                elif 'tier="fs"' in metric or ':fs"' in metric or "FileSystem" in metric:
                    out["tier3_fs_read_bytes"] += val
    except Exception:
        pass
    return out


def _build_unique_repo_dossier(repo_dir: Path, agent_id: str, target_chars: int, rng: random.Random) -> str:
    """Assemble a unique real-code context dossier from the repo up to `target_chars`."""
    py_files = sorted(
        [p for p in repo_dir.rglob("*.py") if ".git" not in p.parts and "__pycache__" not in p.parts]
    )
    rng.shuffle(py_files)
    chunks = [
        f"# UNIQUE_AGENT_SESSION={agent_id} REPO={repo_dir.name} NONCE={rng.getrandbits(64):016x}\n"
        "You are an autonomous staff engineer working on a multi-turn repository task. "
        "Inspect the code and test outputs carefully and propose exact fixes.\n"
    ]
    used = len(chunks[0])
    idx = 0
    while used < target_chars and py_files:
        p = py_files[idx % len(py_files)]
        idx += 1
        try:
            src = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = p.relative_to(repo_dir)
        block = f"\n# FILE[{idx}]: {repo_dir.name}/{rel}\n{src[: min(len(src), 6000)]}\n"
        chunks.append(block)
        used += len(block)
    return "".join(chunks)[:target_chars]


SYNTHETIC_FLEET_SCHEMA = "copack-synthetic-fleet/1"


def synthetic_workload_sha(profiles: list[MessyAgentProfile], repos: list[Path], workload_seed: int) -> str:
    """The workload_sha of a generated fleet: the first 16 hex of a SHA-256 over what the agents are given.

    It covers the name and the .py files of every repo (the dossier and the
    sandbox tools read them), every drawn profile (which fixes the agent's
    tool steps), and each agent's first prompt as the run builds it. No path
    of this host is in it. The same arguments and seed give the same value in
    every process. It does not cover what a sandbox command prints at run
    time, such as the time line of pytest.
    """
    h = hashlib.sha256(f"{SYNTHETIC_FLEET_SCHEMA}\nseed={workload_seed}\n".encode("utf-8"))
    for repo in repos:
        h.update(f"repo={repo.name}\n".encode("utf-8"))
        for p in sorted(q for q in repo.rglob("*.py") if ".git" not in q.parts and "__pycache__" not in q.parts):
            h.update(f"{p.relative_to(repo).as_posix()}\n".encode("utf-8"))
            try:
                h.update(hashlib.sha256(p.read_bytes()).digest())
            except OSError:
                h.update(b"unreadable\n")  # the dossier skips such a file too
    for prof in profiles:
        dossier = _build_unique_repo_dossier(
            repos[prof.repo_idx], prof.agent_id, prof.init_context_chars, agent_rng(workload_seed, prof.agent_id)
        )
        h.update(json.dumps(asdict(prof), sort_keys=True).encode("utf-8") + b"\n")
        h.update(hashlib.sha256(dossier.encode("utf-8")).digest())
    return h.hexdigest()[:16]


PLUGIN_POLICY_CLASS = "VLLMPhaseAwareCachePolicy"
# Where the row's eviction level comes from. "server": the server's side said
# it and it is the cell's level. "launched": nothing on the server's side said
# it, so the level is the one that was launched and was not read back.
EVICT_SOURCES = ("server", "launched")
# `eviction_policy` as the server prints it: in a dict, in JSON, or in JSON inside a quoted string.
_PRINTED_POLICY_RE = re.compile(r"""eviction_policy[\\'"]*\s*[:=]\s*[\\'"]*([A-Za-z_][A-Za-z0-9_]*)""")


_UTC_FORM = "%Y-%m-%dT%H:%M:%SZ"


def _utc_seconds(text: str) -> float:
    """Seconds since the epoch of a UTC time in the form 2026-01-01T00:00:00Z. Raises ValueError."""
    return datetime.datetime.strptime(text, _UTC_FORM).replace(tzinfo=datetime.timezone.utc).timestamp()


def _printed_policy(server_log: str, not_before: float) -> str | None:
    """The last `eviction_policy` that this run's server printed into its log, or None.

    A log that was last written before the server started is an earlier run's.
    """
    if not server_log:
        return None
    try:
        if os.stat(server_log).st_mtime < not_before:
            return None
        text = Path(server_log).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    found = _PRINTED_POLICY_RE.findall(text)
    return found[-1] if found else None


def _plugin_level(access_log: str, not_before: float) -> str | None:
    """`policy` in the last start line that this run's server wrote into the access log's side file, or None.

    The plugin writes that line when the server builds it, with the level it
    took from its own environment and with the time. A start line from before
    the server started, or with no time, is an earlier run's and does not count.
    """
    if not access_log:
        return None
    level: str | None = None
    try:
        with open(access_log + ".aux.jsonl", encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"start"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                    fresh = _utc_seconds(str(rec.get("start_utc"))) >= not_before
                except (json.JSONDecodeError, ValueError, AttributeError):
                    continue
                if fresh and rec.get("ev") == "start" and isinstance(rec.get("policy"), str):
                    level = rec["policy"]
    except OSError:
        return None
    return level or None


def read_tier_size(access_log: str, server_started: float | None) -> dict[str, Any]:
    """What this run's server said of its CPU KV tier in the access log's first line.

    `kv_capacity_blocks` is the number of chunks that the server made, and
    `kv_chunk_bytes` the chunk size that the run script named. The tier's
    budget divided by the chunk size must give the number of chunks; a reader
    checks that from the row. Nothing stops here. Both are "" when this run's
    server wrote no such line.
    """
    out: dict[str, Any] = {"kv_capacity_blocks": "", "kv_chunk_bytes": ""}
    if not access_log or server_started is None:
        return out
    try:
        with open(access_log, encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"start"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("ev") == "start" and _utc_seconds(str(rec.get("start_utc"))) >= server_started:
                        out = {"kv_capacity_blocks": int(rec["capacity_blocks"]),
                               "kv_chunk_bytes": int(rec["block_bytes"])}
                except (json.JSONDecodeError, ValueError, AttributeError, KeyError, TypeError):
                    continue
    except OSError:
        pass
    return out


GIB = 1024 ** 3
# vLLM 0.35.0 prints the KV memory of the GPU that it took, in GiB with two decimals, in one of two lines. With
# --kv-cache-memory: "reserved <n> GiB memory for KV Cache as specified by kv_cache_memory_bytes"
# (vllm/v1/worker/gpu_worker.py:767-779), and no other. Without it: "Available KV cache memory: <n> GiB" (:866-868).
_KV_MEMORY_RE = re.compile(r"Available KV cache memory: ([0-9]+(?:\.[0-9]+)?) GiB"
                           r"|reserved ([0-9]+(?:\.[0-9]+)?) GiB memory for KV Cache as specified by kv_cache_memory_bytes")
KV_MEMORY_TOLERANCE = 0.01  # a printed size more than 1% from the asked size is not the asked server


def _server_log_text(server_log: str, server_started: float | None) -> str | None:
    """The text of this run's server log, or None when there is no such log.

    A log that was last written before the server started is an earlier run's.
    Without the server's start time nothing can be told apart, so nothing is read.
    """
    if not server_log or server_started is None:
        return None
    try:
        if os.stat(server_log).st_mtime < server_started:
            return None
        return Path(server_log).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def read_kv_memory(server_log: str, server_started: float | None, asked_bytes: int | None) -> dict[str, Any]:
    """The GPU KV memory that was asked for, and the one that the server printed.

    `kv_memory_log_gib` is the size of the last of the two lines of
    _KV_MEMORY_RE in this run's server log, "" when the log has none. `kv_memory_ok` is 1 when the
    printed size is within 1% of the asked size and 0 when it is not; it is ""
    when no size was asked for or none was printed. A row with 0 is not a row
    of the asked server. Nothing stops here: the run's time is not lost, and
    the reader of the row decides.
    """
    out: dict[str, Any] = {
        "kv_memory_asked_bytes": "" if asked_bytes is None else int(asked_bytes),
        "kv_memory_log_gib": "", "kv_memory_ok": "",
    }
    text = _server_log_text(server_log, server_started)
    found = [a or b for a, b in _KV_MEMORY_RE.findall(text)] if text else []
    if found:
        printed = float(found[-1])
        out["kv_memory_log_gib"] = printed
        if asked_bytes is not None:
            out["kv_memory_ok"] = int(abs(printed * GIB - asked_bytes) <= KV_MEMORY_TOLERANCE * asked_bytes)
    return out


def c8_kv_memory(servers: list[dict[str, Any]], server_started: float | None, asked_bytes: int | None) -> dict[str, Any]:
    """Test C: read_kv_memory over each server's own log, as the row's three values.

    `kv_memory_log_gib` is the smallest size that a server printed, "" when one printed none.
    `kv_memory_ok` is 1 only when every server is within 1% of the asked size, 0 when one is not.
    """
    each = [read_kv_memory(s["server_log"], server_started, asked_bytes) for s in servers]
    out = dict(each[0])
    printed = [e["kv_memory_log_gib"] for e in each]
    out["kv_memory_log_gib"] = "" if "" in printed else min(printed)
    oks = [e["kv_memory_ok"] for e in each]
    out["kv_memory_ok"] = 0 if 0 in oks else ("" if "" in oks else 1)
    return out


def c8_tables_published(servers: list[dict[str, Any]]) -> Any:
    """Test C: phase_table_published over the servers' tables. 1: each holds an agent; 0: one holds none; "": unread."""
    values = [read_run_facts("", None, "", s["phase_shm"], True)["phase_table_published"] for s in servers]
    if "" in values:
        return ""
    return int(all(values))


# What vLLM prints of its CUDA graphs. 0.35.0 gives the graphs' memory in its
# start line ("... and 0.0 GiB for CUDAGraph memory" with eager mode on).
_GRAPH_MEMORY_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?) GiB for CUDAGraph memory")
_GRAPH_DONE_RE = re.compile(r"Graph capturing finished")
_SERVER_START_MARK = "non-default args:"  # one such line for each start of a server


def read_run_facts(
    server_log: str, server_started: float | None, access_log: str, phase_table: str, uses_phase_table: bool
) -> dict[str, Any]:
    """Three facts of a finished run, each read from the server's log or from the run's files.

    cuda_graphs            1: the server's log says that it captured CUDA graphs; 0: it says that
                           the graphs took no memory; "": the log says neither, or there is no log
    access_log_bytes       the size of this run's access log; "" when there is none
    phase_table_published  1: the phase table holds an agent; 0: it holds none; "": the cell
                           uses no table, or the table cannot be read
    A fact that cannot be read is "", never 0. No value comes from the command line.
    """
    out: dict[str, Any] = {"cuda_graphs": "", "access_log_bytes": "", "phase_table_published": ""}
    text = _server_log_text(server_log, server_started)
    if text:
        # The lines of the last server start only, if the log holds more than one start.
        text = text[max(0, text.rfind(_SERVER_START_MARK)):]
        memory = _GRAPH_MEMORY_RE.findall(text)
        if _GRAPH_DONE_RE.search(text) or (memory and float(memory[-1]) > 0):
            out["cuda_graphs"] = 1
        elif memory:
            out["cuda_graphs"] = 0
    if access_log and server_started is not None:
        try:
            st = os.stat(access_log)
            if st.st_mtime >= server_started:  # an older file is an earlier run's
                out["access_log_bytes"] = int(st.st_size)
        except OSError:
            pass
    if uses_phase_table and phase_table:
        try:
            table = _phase_shm.PhaseMapSHM(phase_table, create=False)
            try:
                snapshot = table.read_if_changed(force=True)
            finally:
                table.close()
            if snapshot is not None:
                out["phase_table_published"] = int(len(snapshot.agents) > 0)
        except (OSError, ValueError, AssertionError):
            pass  # no table file, or not a table: the fact cannot be read
    return out


def read_server_level(
    evict: str, access_log: str = "", server_log: str = "", server_started: float | None = None
) -> str:
    """Read the eviction level back from the server's side. Returns one of EVICT_SOURCES.

    A stock level (lru, arc) is the `eviction_policy` in the server's log. A
    plugin level is the plugin's own word in the access log's side file, and
    the server's log, if it prints a policy, must name the plugin's class.
    Raises ValueError when the server's side names another level than the cell.
    Never returns "server" for a level that nothing on the server's side named.

    Only this run's server counts: `server_started` is the time at which the
    run script started it, in whole seconds. A line or a log from before that
    time is an earlier run's. Without the time nothing can be told apart, so
    nothing is read and the answer is "launched".
    """
    if server_started is None:
        return "launched"
    printed = _printed_policy(server_log, server_started)
    if evict in EVICT_STOCK or evict == "none":
        if printed is None:
            return "launched"
        if printed != evict:
            raise ValueError(f"the cell says --evict {evict}, but the server's log says eviction_policy {printed}")
        return "server"
    if printed is not None and printed != PLUGIN_POLICY_CLASS:
        raise ValueError(
            f"the cell says --evict {evict}, a level of the plugin, but the server's log says eviction_policy {printed}"
        )
    level = _plugin_level(access_log, server_started)
    if level is None:
        return "launched"
    if level != evict:
        raise ValueError(f"the cell says --evict {evict}, but the plugin in the server says that it runs {level}")
    return "server"


def require_answer(agent_id: str, turn: int, tokens: int) -> None:
    """A turn whose stream held no token got no answer. It fails its agent.

    The LLM client returns 0 tokens for such a stream and raises nothing.
    Without this check the turn counts as done and the row says target_reached.
    """
    if tokens <= 0:
        raise RuntimeError(f"turn {turn} of agent {agent_id} got no answer: the stream held no token")


# --- one-factor switches ------------------------------------------------------
# At df43d56 one --mode value chose the sandbox runtime, the I/O gate, the phase
# table, the KV garbage collector and the admission order together. The four
# switches below choose each of them alone. A switch that is not given keeps
# what its --mode chose at df43d56.
LEGACY_MODES = ("unscheduled", "delta_lru_fcfs", "coloc_v22", "coloc_v23", "coloc_v24")
MODES = LEGACY_MODES + ("delta",)  # "delta": the delta runtime with no bundle; needs all four switches
EVICT_STOCK = ("lru", "arc")  # vLLM's own classes; they read no phase table
EVICT_CHOICES = EVICT_STOCK + tuple(PLUGIN_EVICT_MODES) + ("none",)  # "none": no KV connector
# Test C: each server of --c8-servers runs its own rule; one phase table for each server.
EVICT_CHOICES += ("per_server",)
# The `sched` token of a cell -> the key of the priority helper that stamps its
# requests. `vft` is the helper's default key, `deadline`. `fcfs` has no key:
# the server runs arrival order and nothing is stamped.
SCHED_KEY_OF = {check_sched_key(key): key for key in SCHED_KEYS}
SCHED_CHOICES = ("fcfs", "srpf", "vft") + tuple(t for t in SCHED_KEY_OF if t not in ("srpf", "vft"))
ADMIT_CHOICES = ("fifo", "warm", "none")  # none: a VM runtime, which applies no order
SANDBOX_RUNTIMES = ("process", "firecracker", "mock")
SALT_SCOPES = ("agent", "repo", "none")  # none: no cache_salt is sent
# --kv-gc: the collector that deletes the oldest KV files when the drive is over 70% full.
KV_GC_CHOICES = ("on", "off")
CLIENT_TIMEOUT_S = 600  # the default of stream_vllm_completion; recorded in cell_extra


@dataclass(frozen=True)
class CellConfig:
    """One cell of the experiment grid, with every factor spelled out."""

    mode: str               # the --mode value, also the results column `mode`
    coordinator_mode: str   # what the sandbox coordinator is given
    evict: str              # label of the server's eviction policy
    sched: str
    io_gate: bool
    admit_order: str
    offload: bool           # False: the server has no KV connector
    use_phase_shm: bool     # the shared phase table that a plugin policy reads
    use_kv_gc: bool
    pass_admit_order: bool  # False: the coordinator picks the order from its mode
    sandbox_runtime: str = "process"  # the coordinator owns its meaning


def resolve_cell(
    mode: str,
    evict: str | None = None,
    sched: str | None = None,
    io_gate: bool | None = None,
    admit_order: str | None = None,
    priority: bool = False,
    sandbox_runtime: str = "process",
    kv_gc: str | None = None,
) -> CellConfig:
    """Turn --mode and the switches into one explicit cell. Raises ValueError.

    `kv_gc` is --kv-gc: "on" or "off" for the collector of KV files on the
    drive. None keeps the rule of the mode and of --evict, as before the option.
    """
    if kv_gc is not None and kv_gc not in KV_GC_CHOICES:
        raise ValueError(f"unknown --kv-gc {kv_gc!r}; expected one of {KV_GC_CHOICES}")
    if mode not in MODES:
        raise ValueError(f"unknown --mode {mode!r}; expected one of {MODES}")
    if sandbox_runtime not in SANDBOX_RUNTIMES:
        raise ValueError(f"unknown --sandbox-runtime {sandbox_runtime!r}; expected one of {SANDBOX_RUNTIMES}")
    if evict is not None and evict not in EVICT_CHOICES:
        raise ValueError(f"unknown --evict {evict!r}; expected one of {EVICT_CHOICES}")
    if sched is not None and sched not in SCHED_CHOICES:
        raise ValueError(f"unknown --sched {sched!r}; expected one of {SCHED_CHOICES}")
    if admit_order is not None and admit_order not in ADMIT_CHOICES:
        raise ValueError(f"unknown --admit-order {admit_order!r}; expected one of {ADMIT_CHOICES}")
    if mode == "delta" and (
        evict is None or sched is None or io_gate is None
        or (admit_order is None and sandbox_runtime == "process")
    ):
        raise ValueError(
            "--mode delta bundles nothing: give --evict, --sched, --admit-order and --io-gate or --no-io-gate"
        )
    if priority and sched == "fcfs":
        raise ValueError("--priority contradicts --sched fcfs")
    vm_runtime = sandbox_runtime != "process"
    if vm_runtime and admit_order not in (None, "none"):
        # A microVM coordinator applies no admit order, and a row must not name
        # an order that the runtime did not apply.
        raise ValueError(
            f"--sandbox-runtime {sandbox_runtime} applies no admit order: use --admit-order none or leave it out"
        )
    if not vm_runtime and admit_order == "none":
        raise ValueError("--admit-order none is for a VM runtime; the process runtime applies fifo or warm")
    is_v23_plus = mode in ("coloc_v23", "coloc_v24")
    if evict is None:
        # The harness of df43d56 did not know the server's policy. The label is
        # the policy that run_messy_real_world_gpu.sh paired with each mode.
        evict_label = "auto_belady" if mode in ("coloc_v22", "coloc_v23", "coloc_v24") else "lru"
        use_phase_shm = is_v23_plus
        use_kv_gc = is_v23_plus
    else:
        evict_label = evict
        # per_server (test C): the run writes one table for each server, at the servers file's paths.
        use_phase_shm = evict in PLUGIN_EVICT_MODES or evict == "per_server"
        use_kv_gc = evict != "none"
    if kv_gc is not None:
        use_kv_gc = kv_gc == "on"
    return CellConfig(
        mode=mode,
        coordinator_mode="coloc_v24" if mode == "delta" else mode,
        evict=evict_label,
        sched=sched if sched is not None else ("vft" if priority else "fcfs"),
        io_gate=is_v23_plus if io_gate is None else bool(io_gate),
        admit_order=(
            "none" if vm_runtime
            else admit_order if admit_order is not None
            else ("warm" if is_v23_plus else "fifo")
        ),
        offload=evict_label != "none",
        use_phase_shm=use_phase_shm,
        use_kv_gc=use_kv_gc,
        pass_admit_order=admit_order is not None and not vm_runtime,
        sandbox_runtime=sandbox_runtime,
    )


# --- results row and provenance ------------------------------------------------
# The leak rule and the common columns come from the shared modules
# (copack_agents/leak_check.py and copack_agents/provenance.py). This file lists no
# deny pattern. The names below are this harness's names for the shared rule.
RESULTS_SCHEMA = _prov.RESULTS_SCHEMA
HARNESS_NAME = "messy"
REPO_DIR = Path(__file__).resolve().parents[2]
EXPERIMENT_ID_RE = re.compile(r"(DRY|OLD|E\d\d[a-z]?)")  # used with fullmatch
LEAK_PATTERNS = tuple(_leak.GENERIC_LEAK_PATTERNS)
PATH_RULE = _leak.PATH_RULE
ACCOUNT_RULE = _leak.GROUPED_ACCOUNT_RULE
FAKE_HOST = dict(_prov.FAKE_HOST)
# On-off switches that come from the environment. Each takes 0 or 1 and nothing else.
FLAG_VARS = ("COPACK_PROVENANCE_FAKE", "COPACK_ENFORCE_EAGER", "RUN_V24_ONLY")


def env_flag(name: str, default: bool) -> bool:
    """An on-off switch: unset or empty gives the default; a set value must be 0 or 1."""
    return _leak.on_off(name, "1" if default else "0")


def leak_patterns() -> list[Any]:
    """The shared deny patterns, with one pattern for each line of the site's file."""
    return _leak.load_leak_patterns()


def sanitize_error(text: str) -> str:
    """For free-text columns: the shared rule for free text.

    A path becomes <path>, an address other than the local ones <ip>, and the
    text has at most 160 characters. A text that still matches a pattern after
    that becomes one fixed token, so that the row is kept.
    """
    return _leak.free_text(text)


FREE_TEXT_REFUSED = _leak.REDACTED
# Free-text columns: first_error of a results row, error of a commands row.
FREE_TEXT_COLUMNS = ("first_error", "error")


def free_text(value: str) -> str:
    """A free-text value that still matches a pattern becomes a fixed token; the row is kept."""
    return FREE_TEXT_REFUSED if _leak.find_leak(value, leak_patterns()) is not None else value


def keep_free_text(row: dict[str, Any]) -> dict[str, Any]:
    """The row with its free-text columns passed through free_text() once more."""
    return {
        k: free_text(v) if k in FREE_TEXT_COLUMNS and isinstance(v, str) else v
        for k, v in row.items()
    }


def check_row_leaks(row: dict[str, Any]) -> None:
    """Raise if a value breaks the shared leak rule. The caller then writes nothing.

    A value is a string, a number or None. A number is checked as the text
    that the file holds. A flag, a list or a nested object is refused.
    """
    _leak.check_row(row)


def check_diff_leaks(diff: str) -> None:
    """Raise if new text of the uncommitted change breaks the shared leak rule (added lines and file names)."""
    _leak.check_diff(diff)


def raw_dir_for(out_p: Path, experiment_id: str) -> Path:
    """The folder for raw logs and refused rows: <COPACK_RAW_DIR>/runs/<experiment id>.

    Raw files are not checked against the leak rule, so the folder must not be
    inside the results folder.
    """
    root = os.environ.get("COPACK_RAW_DIR") or "raw"
    if not os.path.realpath(root).strip("/"):
        # "/", "//" or a path that leads there: a real run would make folders
        # and delete a statistics file at the top of the file system.
        raise ValueError("COPACK_RAW_DIR must not be the root folder")
    raw = Path(root) / "runs" / experiment_id
    # The shared rule: every link is followed, and a results folder on the path is refused.
    try:
        resolved = _prov.check_raw_path(raw, REPO_DIR)
    except _prov.ProvenanceError:
        raise ValueError("COPACK_RAW_DIR must not be inside the results folder") from None
    out_dir = out_p.resolve().parent
    # Forbidden: the folder of the results file, the working folder's results/,
    # and every folder named results on the way to the results file.
    forbidden = [out_dir, Path("results").resolve()] + [p for p in out_dir.parents if p.name == "results"]
    if any(resolved == f or f in resolved.parents for f in forbidden):
        raise ValueError("COPACK_RAW_DIR must not be inside the results folder")
    return raw


def save_refused_row(raw_dir: Path, row: dict[str, Any], commands: list[dict[str, Any]], reason: str) -> Path:
    """Keep the row of a finished run that the results file did not take."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"refused-row-{row['run_id']}.json"
    payload = {"reason": reason, "row": row, "commands": commands}
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def git_state(repo_dir: Path = REPO_DIR) -> dict[str, Any]:
    """Commit, dirty flag and patch hash of the code that runs. Read once, at the start.

    The shared provenance module reads them. Git gives them in a clone. A tree
    with no .git (a kit ships one) takes them from COPACK_COMMIT and
    COPACK_PATCH_SHA, and its diff is then empty.
    """
    state = _prov.source_state(repo_dir)
    return {"commit": state.commit, "dirty": state.dirty, "patch_sha": state.patch_sha, "diff": state.diff}


def fetch_server_version(base_url: str) -> str:
    """The `version` field of the server's GET /version, or `unknown`."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/version", timeout=5.0) as resp:
            version = json.loads(resp.read().decode("utf-8")).get("version")
    except Exception:
        return "unknown"
    if isinstance(version, str) and re.fullmatch(r"[A-Za-z0-9.+_-]{1,40}", version):
        return version
    return "unknown"


def fetch_server_name(base_url: str) -> str:
    """The row's `server`: the `server` field of the server's GET /version.

    A real vLLM gives no such field, and its row says `vllm`. A stand-in names
    itself, so its row can never be taken for a real server's. `unknown` when
    the field is no plain name, or when three tries got no JSON object: a
    server that did not say what it is must not be written as vLLM.
    """
    for _ in range(3):
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}/version", timeout=5.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        if not isinstance(body, dict):
            continue
        name = body.get("server", "vllm")
        return name if isinstance(name, str) and re.fullmatch(r"[a-z0-9_]{1,24}", name) else "unknown"
    return "unknown"


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_cell_extra(extra: dict[str, Any]) -> str:
    """`key=value` pairs joined with `;`, keys sorted (the column cell_extra)."""
    for k, v in extra.items():
        if not re.fullmatch(r"[a-z0-9_]+", k) or not str(v) or re.search(r"[;=,]", str(v)):
            raise ValueError(f"cell_extra entry {k}={v} breaks the rule: key [a-z0-9_]+, no ; = or , in the value")
    return ";".join(f"{k}={extra[k]}" for k in sorted(extra))


def provenance(
    seed: int,
    cell: CellConfig,
    *,
    git: dict[str, Any],
    fleet_n: int,
    workload_id: str,
    workload_sha: str = "",
    cell_extra: dict[str, Any] | None = None,
    server_version: str = "unknown",
    model: str = "",
    start_utc: str = "",
    server: str = "vllm",
) -> dict[str, Any]:
    """The 30 common columns, in the contract's order. The shared module builds and checks the row."""
    extra = dict(cell_extra or {})
    format_cell_extra(extra)  # this harness's own message for an entry that breaks the rule
    # The state that git_state() read at the start of the run. The diff of a dirty tree is
    # checked once, at the start (check_diff_leaks), so it is not given again for each row.
    state = _prov.SourceState(str(git["commit"]), str(git["patch_sha"]), "", "git")
    return _prov.provenance(
        HARNESS_NAME,
        seed,
        {
            "evict": cell.evict if cell.offload else "none",
            "sched": cell.sched,
            "io_gate": int(cell.io_gate),
            "admit_order": cell.admit_order,
            "sandbox_runtime": cell.sandbox_runtime,
            "offload": int(cell.offload),
            "fleet_n": int(fleet_n),
            "workload_id": workload_id,
            "workload_sha": workload_sha,
            "cell_extra": extra,
        },
        server=server,
        server_version=server_version,
        model=model,
        harness_version=HARNESS_VERSION,
        state=state,
        # This harness's own --cell-extra block=N wins over COPACK_BLOCK.
        block=int(extra["block"]) if str(extra.get("block", "")).isdigit() else None,
        start_utc=start_utc,
    )


COMMON_COLUMNS = (
    "schema", "run_id", "experiment_id", "harness", "commit", "dirty", "patch_sha", "harness_version",
    "server", "server_version", "fc_version", "model", "gpu_class", "host_class", "instance_type",
    "kernel", "seed", "hash_seed", "start_utc", "evict", "sched", "io_gate", "admit_order",
    "sandbox_runtime", "offload", "enforce_eager", "fleet_n", "workload_id", "workload_sha", "cell_extra",
)


# The metric columns, with the names and the order they have at df43d56.
METRIC_COLUMNS = (
    "mode", "n_agents", "mix_simple", "mix_medium", "mix_complex", "mix_sleeper", "completed_turns",
    "nominal_sb_gb", "makespan_s", "turns_per_min", "gen_toks_per_s", "ttft_p50_ms", "ttft_p95_ms",
    "simple_ttft_p95_ms", "medium_ttft_p95_ms", "complex_ttft_p95_ms", "complex_cold_t0_p50_ms",
    "complex_warm_p50_ms", "complex_kv_speedup_x", "max_ctx_est_toks", "vllm_gpu_kv_hit_pct",
    "vllm_offload_kv_hit_pct", "vllm_total_kv_hit_pct", "vllm_kv_tokens_reused_m", "vllm_gpu_kv_peak_pct",
    "wake_p50_ms", "wake_p95_ms", "simple_avg_done_s", "complex_avg_done_s", "gpu_util_avg_pct",
    "gpu_util_p95_pct", "gpu_mem_bw_avg_pct", "gpu_vram_peak_mb", "gpu_vram_total_mb", "gpu_power_avg_w",
    "gpu_temp_max_c", "host_cpu_avg_pct", "sb_ram_peak_mb", "sb_kernel_peak_mb", "peak_live_sandboxes",
    "kv_gc_files_deleted", "freezes", "restores", "avg_freeze_mb", "io_gate_yields", "oom_kills",
    "verified_agents", "errors", "first_error", "nvme_read_gb", "nvme_write_gb", "nvme_used_pct",
    # The stamps of the scheduler key (one for each request under a key, 0 under fcfs)
    # and the finished requests that were reported to it.
    "sched_stamps", "sched_service_reports",
    # The turns that the fleet was to make, and the agents that the harness was to verify.
    "planned_turns", "verify_planned",
    # The chunks of the server's CPU KV tier and the chunk size that the run script
    # named, from the first line of this run's access log. "" when there is no such line.
    "kv_capacity_blocks", "kv_chunk_bytes",
    # The GPU KV memory that the run script asked the server for (bytes, "" when it asked
    # for none), the size that the server printed (GiB), and 1 or 0: the two agree within 1%.
    "kv_memory_asked_bytes", "kv_memory_log_gib", "kv_memory_ok",
    # Three facts of the run, from the server's log and the run's files (read_run_facts).
    # "" means that the fact could not be read.
    "cuda_graphs", "access_log_bytes", "phase_table_published",
    # Whether `evict` was read back from the server's side. One value of EVICT_SOURCES.
    "evict_source",
    # What ended the run. One value of END_CAUSES.
    "end_cause",
)
# The shared closed list of end causes. The order is the order of choice when a
# run has errors of several kinds (after oom_kill, which the cgroup reports).
END_CAUSES = (
    "oom_kill", "disk_full", "admission_timeout", "rpc_timeout", "step_timeout", "ttft_limit",
    "sweep_failed", "harness_error", "target_reached",
)


def error_cause(exc: BaseException) -> str:
    """The end cause that one failed agent stands for."""
    tagged = getattr(exc, "copack_end_cause", "")
    if tagged in END_CAUSES:
        return tagged
    if any(c.__name__ == "AdmissionTimeoutError" for c in type(exc).__mro__):
        return "admission_timeout"
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return "disk_full"
    reason = getattr(exc, "reason", None)
    if isinstance(exc, TimeoutError) or isinstance(reason, TimeoutError):
        # Not tagged as a sandbox call, so it is the LLM call: the client's time
        # limit ran out before the stream gave a token.
        return "ttft_limit"
    return "harness_error"
# Columns a replay adds. A generated fleet writes them as "" (not measured), so
# that every row of one file has one header.
# Send lateness of a replay: how long after the fleet file's time a thread of
# this harness hands an LLM call to its HTTP client. The file's time is the end
# of the step before (the fleet's start, a tool, an answer) plus the file's
# pauses. Late thread starts, late wake-ups and the prompt build are in it.
# shortcut: the client's own connect and write are not in it; the server's log
# has that part. Upgrade when the client reports the end of its write.
SEND_LATE_COLUMNS = ("send_late_p50_ms", "send_late_p99_ms", "send_late_max_ms")
# The horizon of a replay (scaling.horizon_ms of the fleet file, on the clock of
# arrival_ms). At the horizon the run ends in every mode: an LLM call that has
# no whole answer yet is closed and counted in open_turns, and a call that was
# not sent yet is counted in unstarted_turns. Neither is a failed turn, sets an
# end cause or gives a latency sample. A file with no horizon has "" in all three.
# shortcut: a wake that waits for admission at the horizon is not cut; it ends
# by the sandbox mode's own limit. Upgrade when acquire_hot takes a deadline.
HORIZON_COLUMNS = ("horizon_ms", "open_turns", "unstarted_turns")
# An answer that was due less than this before the horizon can still be on its
# way at the horizon: the stand-in may send up to 0.1 s late, and the client
# reads a long answer after that. Such a call is open, not failed.
HORIZON_SLACK_S = 1.0
REPLAY_COLUMNS = (
    "mix_trace", "usage_calls", "usage_prompt_tokens", "usage_completion_tokens",
    *SEND_LATE_COLUMNS, *HORIZON_COLUMNS,
)


class HorizonReached(Exception):
    """The run's clock reached the horizon in an agent's thread. Not an error."""


class SessionLost(Exception):
    """E1: a wake or a command of the agent failed or passed its limit. Counted, not an error."""


class RunStopped(Exception):
    """E1: the sandbox runtime cannot run the cell, so this agent's thread stops at its wait."""


# The first guest command of a tool step, by the fleet file's op: the `op` of a
# row for a step that did not run.
FIRST_OP_OF = {"analyze": "ANALYZE", "patch_and_test": "PATCH_AND_TEST",
               "patch_and_test+analyze": "PATCH_AND_TEST", "sleep": "SLEEP"}


def _is_unavailable(exc: BaseException) -> bool:
    """The sandbox runtime says that the host or the guest image cannot run the cell.

    SandboxRuntimeUnavailable of benchmarks/fc_sandbox_runtime.py, by its
    name: this module imports that one only when a VM runtime is asked for.
    It ends the run and is never a counted loss.
    """
    return any(c.__name__ == "SandboxRuntimeUnavailable" for c in type(exc).__mro__)


def _is_timeout(exc: BaseException) -> bool:
    """A wake or a command that passed its limit, by the exception's class."""
    return isinstance(exc, TimeoutError) or any(
        c.__name__ == "AdmissionTimeoutError" for c in type(exc).__mro__
    )


# A wait that ends on its limit can return this much before it on the caller's clock.
WAKE_LIMIT_SLACK_S = 0.05


def _wake_cause(exc: BaseException, waited_s: float, limit_s: float | None) -> str:
    """The cause word of a failed wake: wake_timeout only when the wake reached the wake limit.

    A limit inside the wake that ends earlier (the guest's INIT has its own of
    60 s) raises TimeoutError too. That wake did not reach --wake-limit-s, so
    it is wake_failed, and its row's error holds the exception's text.
    """
    reached = limit_s is not None and waited_s >= float(limit_s) - WAKE_LIMIT_SLACK_S
    return "wake_timeout" if _is_timeout(exc) and reached else "wake_failed"


# E1's own bound for "idle": a pause of this length or more before a tool means
# that the answer before it held no tool call. The same 30 s select the
# "after idle" commands (idle_before_ms).
E1_IDLE_GAP_MS = 30_000.0


def tool_follows_answer(call: dict[str, Any]) -> bool:
    """Whether the answer before `call` asked for the call's tool, as a real system knows at that answer.

    True when the call has a tool, its initiator is not the user, and its
    gap_ms is under E1_IDLE_GAP_MS. A user turn and a long pause mean that
    the answer held no tool call.
    """
    return (
        call.get("tool") is not None and call.get("initiator") != "user"
        and float(call["gap_ms"]) < E1_IDLE_GAP_MS
    )


def end_pause_after_ms(agent: dict[str, Any]) -> float:
    """The pause after the tool of `end`, in ms: end.gap_ms less the pause before that tool.

    end.gap_ms of a fleet file holds both pauses. With `sched_ms` on `end`:
    1. T_last, the file's clock at the end of the last call (not the run's
       clock): arrival_ms plus, for each call, gap_ms, its tool's ms if it has
       a tool, gap_after_tool_ms and llm_ms. A tool with no ms and a call
       with no llm_ms add 0.
    2. pre = end.sched_ms - T_last: the pause before the tool, which the wait
       to the fixed time already holds.
    3. The pause after the tool is max(0, end.gap_ms - pre). Rounding in the
       file can put the difference a little below 0.
    With no tool or no fixed time on `end`, the whole end.gap_ms is the pause, as before.
    """
    end = agent["end"]
    gap_ms = float(end["gap_ms"])
    if end.get("tool") is None or end.get("sched_ms") is None:
        return gap_ms
    t_last = float(agent["arrival_ms"])
    for c in agent["calls"]:
        tool_ms = (c.get("tool") or {}).get("ms")
        llm_ms = c.get("llm_ms")
        t_last += float(c["gap_ms"]) + float(tool_ms or 0.0) + float(c["gap_after_tool_ms"])
        t_last += float(llm_ms) if isinstance(llm_ms, (int, float)) else 0.0
    pre_ms = float(end["sched_ms"]) - t_last
    return max(0.0, gap_ms - pre_ms)


def nofile_limits() -> tuple[int, int]:
    """This process's soft and hard limit of open files. -1 is "no limit" (RLIM_INFINITY)."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    return (-1 if soft == resource.RLIM_INFINITY else int(soft),
            -1 if hard == resource.RLIM_INFINITY else int(hard))


def _proc_majflt(pid: int, proc_root: str = "/proc") -> int | None:
    """Major page faults of one process (field 12 of /proc/<pid>/stat), or None."""
    try:
        text = Path(proc_root, str(pid), "stat").read_text(encoding="utf-8", errors="replace")
        return int(text.rsplit(")", 1)[1].split()[9])
    except (OSError, IndexError, ValueError):
        return None


def _proc_read_bytes(pid: int, proc_root: str = "/proc") -> int | None:
    """read_bytes of one process (/proc/<pid>/io), or None."""
    try:
        for line in Path(proc_root, str(pid), "io").read_text(encoding="utf-8").splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except (OSError, IndexError, ValueError):
        return None
    return None


def _vm_counters(rec: Any) -> tuple[int, int, int, int] | None:
    """(VM pid, its major faults, pager pid, the pager's read bytes) of a VM record.

    None when the VM process cannot be read (no process, or the mock). A pager
    that cannot be read counts 0 bytes.
    """
    fc_pid = int(getattr(rec, "fc_pid", 0) or 0)
    if fc_pid <= 0:
        return None
    maj = _proc_majflt(fc_pid)
    if maj is None:
        return None
    pager_pid = int(getattr(rec, "uffd_pid", 0) or 0)
    read_b = (_proc_read_bytes(pager_pid) or 0) if pager_pid > 0 else 0
    return fc_pid, maj, pager_pid, read_b
# Names of the coordinator that return extra result columns. The coordinator
# owns the column names; this file holds none of them.
COORDINATOR_COLUMN_SOURCES = ("parent_cgroup_columns", "runtime_columns")


class _NoCoordinator:
    """Stands for `self` when no coordinator exists yet: every attribute is None."""

    def __getattr__(self, name: str) -> None:
        return None


def coordinator_column_names(coordinator_class: Any) -> tuple[str, ...]:
    """The extra column names of the coordinator, read before a coordinator exists.

    The check before the server starts has no coordinator, so each source is
    called on the class: with no argument (a static or class method), and if
    that needs `self`, with a stand-in whose every attribute is None. The
    source must then return its keys, with empty values.
    """
    names: list[str] = []
    for source in COORDINATOR_COLUMN_SOURCES:
        fn = getattr(coordinator_class, source, None)
        if fn is None:
            continue
        try:
            try:
                cols = fn()
            except TypeError:
                cols = fn(_NoCoordinator())
            names.extend(str(k) for k in dict(cols))
        except Exception as exc:
            raise ValueError(
                f"the coordinator's {source}() cannot name its columns before a run "
                f"({type(exc).__name__}); nothing was started"
            ) from exc
    return tuple(names)


ELASTIC_ROW_COLUMNS = (
    "git_sha",
    "arrival_rate_per_s",
    "engine_ttft_p50_ms",
    "engine_ttft_p95_ms",
    "complex_user_cold_t0_p50_ms",
    "complex_user_warm_p50_ms",
    "tier2_dram_chunk_hits",
    "tier2_dram_read_gb",
    "tier3_fs_chunk_hits",
    "tier3_fs_read_gb",
    "sb_effective_end_mb",
    "sb_anon_end_mb",
    "sb_file_end_mb",
    "sb_inactive_file_end_mb",
    "elastic_shifts_to_kv",
    "elastic_shifts_to_sb",
    "elastic_sb_cap_min_mb",
    "elastic_sb_cap_max_mb",
    "elastic_kv_target_max_mb",
    "elastic_kv_used_peak_mb",
    "high_qos_ttft_p50_ms",
    "high_qos_ttft_p95_ms",
    "normal_ttft_p95_ms",
    "batch_ttft_p95_ms",
    "gate_wait_p50_ms",
    "gate_wait_p95_ms",
)


def result_columns(extra: tuple[str, ...] = (), e1: bool = False, elastic: bool = False) -> tuple[str, ...]:
    """The one header of the results file: common, metric, coordinator and replay columns.

    It is known before a run, so it is checked before a server starts. An E1
    replay has the columns E1_ROW_COLUMNS after the replay columns. When v0.0.2
    elastic/pacing/QoS/Poisson options are active (`elastic=True`), the
    ELASTIC_ROW_COLUMNS follow.
    """
    tail = REPLAY_COLUMNS + (E1_ROW_COLUMNS if e1 else ()) + (ELASTIC_ROW_COLUMNS if elastic else ())
    fixed = COMMON_COLUMNS + METRIC_COLUMNS + tail
    for name in extra:
        if name in fixed or extra.count(name) > 1 or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError(f"coordinator column {name} is a column already, or is not a column name")
    return COMMON_COLUMNS + METRIC_COLUMNS + tuple(extra) + tail


def check_csv_header(path: Path, fields: list[str] | tuple[str, ...]) -> bool:
    """True if `path` needs a header line. Raises if its header is not `fields`.

    main() checks the full header before a run starts, so that a wrong file
    stops the run and not its last line.
    """
    if not path.exists() or path.stat().st_size == 0:
        return True
    with path.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if header != list(fields):
        raise RuntimeError(
            f"{path.name} exists and its header is not this writer's; nothing was written. "
            "Rows of this schema go under results/runs/<experiment id>/."
        )
    return False


def result_row(common: dict[str, Any], metrics: dict[str, Any], columns: tuple[str, ...]) -> dict[str, Any]:
    """One row with exactly `columns`. A column that was not measured is ""."""
    merged = {**common, **metrics}
    for name in merged:
        if name not in columns:
            raise ValueError(f"column {name} is not in the results header; nothing was written")
    return {name: merged.get(name, "") for name in columns}


def append_csv_row(path: Path, row: dict[str, Any], columns: tuple[str, ...] | None = None) -> None:
    """Append one row. Checks the leak rule and the header first."""
    fields = tuple(columns) if columns is not None else tuple(row)
    for name in row:
        if name not in fields:
            raise ValueError(f"column {name} is not in the results header; nothing was written")
    check_row_leaks(row)
    write_hdr = check_csv_header(path, fields)
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), restval="")
        if write_hdr:
            w.writeheader()
        w.writerow(row)


# --- fleet file replay (schema copack-fleet/1) ----------------------------------
FLEET_SCHEMA = "copack-fleet/1"
TOOL_OPS = ("analyze", "patch_and_test", "patch_and_test+analyze", "sleep")
_FLEET_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,32}")      # used with fullmatch
_WORKLOAD_RE = re.compile(r"[A-Za-z0-9_.-]{1,48}")      # used with fullmatch
# The replay starts one thread per agent, and the fleet loop has at most this
# many threads. The largest planned replay fleet has 2,496 agents (E1's
# packing level; the trace's pool holds 2,510 sessions of 1,200 s).
# A fleet of hundreds starts late, so each replay row
# gives the send lateness of these threads (SEND_LATE_COLUMNS).
MAX_FLEET_THREADS = 2496
# Keys of a call (and of `end`) that only an E1 fleet file gives. _check_e1_keys()
# checks them, and _run_replay_agent() acts on them.
E1_CALL_KEYS = ("sched_ms", "idle_before_ms")


@dataclass(frozen=True)
class ReplayAgent:
    """One agent of a fleet file, with the fields the batch setup reads."""

    agent_id: str
    tier: str
    repo_idx: int       # already reduced modulo the number of repos
    target_rss_mb: float
    turns: int          # number of calls
    spec: dict[str, Any]


def _num(v: Any, what: str, minimum: float = 0.0, integer: bool = False) -> None:
    ok_type = isinstance(v, int) if integer else isinstance(v, (int, float))
    # NaN compares false with every number and Infinity is above every minimum,
    # so both need their own test (json.loads reads the tokens NaN and Infinity).
    if isinstance(v, bool) or not ok_type or not math.isfinite(v) or v < minimum:
        raise ValueError(
            f"fleet file: {what} must be {'an integer' if integer else 'a finite number'} >= {minimum}"
        )


def _check_tool(tool: Any, where: str) -> None:
    if tool is None:
        return
    if not isinstance(tool, dict) or tool.get("op") not in TOOL_OPS:
        raise ValueError(f"fleet file: {where} tool op must be one of {TOOL_OPS}")
    if tool.get("ms") is None:
        if tool["op"] == "sleep":
            raise ValueError(f"fleet file: {where} a sleep tool needs ms")
    else:
        _num(tool["ms"], f"{where} tool ms")
    _num(tool.get("n_calls"), f"{where} tool n_calls", 1, integer=True)
    if "no_class" in tool and (tool["no_class"] is not True or tool["op"] != "analyze"):
        # The mark of the E1 fleet files for a tool after idle whose names have no class.
        raise ValueError(f"fleet file: {where} tool no_class must be true, on the op analyze")


def validate_fleet(d: Any) -> None:
    """The rules of a fleet file. Raises ValueError on the first broken rule."""
    if not isinstance(d, dict) or d.get("schema") != FLEET_SCHEMA:
        raise ValueError(f"fleet file: schema must be {FLEET_SCHEMA}")
    if not isinstance(d.get("workload_id"), str) or not _WORKLOAD_RE.fullmatch(d["workload_id"]):
        raise ValueError("fleet file: workload_id must match [A-Za-z0-9_.-]{1,48}")
    # random.Random takes the absolute value of an integer seed, so -42 would
    # draw the fleet of 42 under another name.
    _num(d.get("seed"), "seed", 0, integer=True)
    sc = d.get("scaling")
    if not isinstance(sc, dict):
        raise ValueError("fleet file: scaling is missing")
    _num(sc.get("max_context_tokens"), "scaling.max_context_tokens", 1, integer=True)
    _num(sc.get("chars_per_token"), "scaling.chars_per_token", 0.01)
    if "horizon_ms" in sc:
        _num(sc["horizon_ms"], "scaling.horizon_ms", 1e-9)
    agents = d.get("agents")
    if not isinstance(agents, list) or not 1 <= len(agents) <= 4095:
        raise ValueError("fleet file: agents must hold 1 to 4095 entries")
    if len(agents) > MAX_FLEET_THREADS:
        raise ValueError(
            f"fleet file: {len(agents)} agents, but the replay starts at most {MAX_FLEET_THREADS} on time"
        )
    ids: set[str] = set()
    nums: set[int] = set()
    for a in agents:
        aid = a.get("agent_id") if isinstance(a, dict) else None
        if not isinstance(aid, str) or not _FLEET_ID_RE.fullmatch(aid) or aid in ids:
            raise ValueError("fleet file: agent_id must be unique and match [A-Za-z0-9_.-]{1,32}")
        ids.add(aid)
        _num(a.get("numeric_id"), f"{aid} numeric_id", 1, integer=True)
        if a["numeric_id"] in nums:
            raise ValueError("fleet file: numeric_id must be unique")
        nums.add(a["numeric_id"])
        if not isinstance(a.get("tier"), str) or a.get("prompt_content") not in ("filler", "repo"):
            raise ValueError(f"fleet file: {aid} tier or prompt_content")
        _num(a.get("repo_idx"), f"{aid} repo_idx", 0, integer=True)
        _num(a.get("arrival_ms"), f"{aid} arrival_ms")
        _num(a.get("target_rss_mb"), f"{aid} target_rss_mb", 1e-9)
        calls = a.get("calls")
        if not isinstance(calls, list) or not calls:
            raise ValueError(f"fleet file: {aid} needs at least one call")
        prev = 0
        last_sched = 0.0
        for k, c in enumerate(calls):
            where = f"{aid} call {k}"
            if not isinstance(c, dict) or c.get("initiator") not in ("user", "agent"):
                raise ValueError(f"fleet file: {where} initiator must be user or agent")
            last_sched = _check_e1_keys(c, where, last_sched, float(a["arrival_ms"]))
            _num(c.get("gap_ms"), f"{where} gap_ms")
            _num(c.get("gap_after_tool_ms"), f"{where} gap_after_tool_ms")
            _num(c.get("prompt_tokens"), f"{where} prompt_tokens", 0, integer=True)
            _num(c.get("cached_tokens"), f"{where} cached_tokens", 0, integer=True)
            _num(c.get("output_tokens"), f"{where} output_tokens", 1, integer=True)
            if c["cached_tokens"] > min(prev, c["prompt_tokens"]):
                raise ValueError(f"fleet file: {where} cached_tokens above the previous or this prompt")
            if c["prompt_tokens"] + c["output_tokens"] > sc["max_context_tokens"]:
                raise ValueError(f"fleet file: {where} prompt_tokens + output_tokens above max_context_tokens")
            _check_tool(c.get("tool"), where)
            prev = c["prompt_tokens"]
        end = a.get("end")
        if not isinstance(end, dict):
            raise ValueError(f"fleet file: {aid} end is missing")
        _check_tool(end.get("tool"), f"{aid} end")
        _num(end.get("gap_ms"), f"{aid} end gap_ms")
        _check_e1_keys(end, f"{aid} end", last_sched, float(a["arrival_ms"]))


def _check_e1_keys(step: dict[str, Any], where: str, last_sched: float, arrival_ms: float = 0.0) -> float:
    """The two optional keys of an E1 fleet file on one call or `end`. Returns the last sched_ms."""
    for key in E1_CALL_KEYS:
        if key not in step:
            continue
        if step.get("tool") is None:
            raise ValueError(f"fleet file: {where} has {key} but no tool")
        _num(step[key], f"{where} {key}")
    if "sched_ms" in step:
        if step["sched_ms"] < last_sched:
            raise ValueError(f"fleet file: {where} sched_ms is below the sched_ms of an earlier call")
        if step["sched_ms"] < arrival_ms:
            # The command's clock would start before the agent exists.
            raise ValueError(f"fleet file: {where} sched_ms is below the agent's arrival_ms")
        return float(step["sched_ms"])
    return last_sched


def fleet_has_e1_keys(fleet: dict[str, Any] | None) -> bool:
    """True if a call or an `end` of the fleet file gives sched_ms or idle_before_ms."""
    if fleet is None:
        return False
    return any(
        key in step
        for a in fleet["agents"]
        for step in (*a["calls"], a["end"])
        for key in E1_CALL_KEYS
    )


def load_fleet_file(path: str | Path) -> tuple[dict[str, Any], str]:
    """Read and check one fleet file. Returns the fleet and its workload_sha."""
    raw = Path(path).read_bytes()
    try:
        d = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"fleet file is not UTF-8 JSON: {exc}") from exc
    validate_fleet(d)
    return d, hashlib.sha256(raw).hexdigest()[:16]


def _filler_text(seed: int, agent_id: str, call_idx: int, n: int) -> str:
    """`n` characters of new text that start with a tag unique to the agent and call."""
    tag = f"\n# AGENT={agent_id} CALL={call_idx}\n"
    rng = agent_rng(seed, agent_id, f"filler{call_idx}")
    words: list[str] = [tag]
    used = len(tag)
    while used < n:
        w = f"tok{rng.getrandbits(24):06x} "
        words.append(w)
        used += len(w)
    return "".join(words)[:n]


def _int_field(value: Any) -> int | None:
    """An integer of a usage chunk, or None. A JSON true is not a count."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _report_usage(report: dict[str, Any], u: dict[str, Any]) -> None:
    """Note one usage chunk in a call's report. An absent field stays absent, never 0."""
    report["usage_t"] = time.monotonic()
    prompt_tokens = _int_field(u.get("prompt_tokens"))
    if prompt_tokens is not None:
        report["usage_prompt_tokens"] = prompt_tokens
    details = u.get("prompt_tokens_details")
    cached = _int_field(details.get("cached_tokens")) if isinstance(details, dict) else None
    if cached is not None:
        report["cached_tokens"] = cached


def stream_completion_with_usage(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    priority: int | None = None,
    cache_salt: str | None = None,
    agent_id: str | None = None,
    io_gate: Any | None = None,
    timeout_s: float = float(CLIENT_TIMEOUT_S),
    deadline: float | None = None,
    report: dict[str, Any] | None = None,
) -> tuple[float, float, int, dict[str, int]]:
    """As stream_vllm_completion, and also return the server's `usage` field.

    The request asks for a last chunk that carries usage. That chunk has no
    choices and is not counted as an output token.

    `deadline` is the run's horizon on time.monotonic(). With it, the limit on
    silence is the time left to the horizon and not `timeout_s`, and a stream
    that is still open at the horizon ends with TimeoutError.

    `report` (test C only): a dict that the call fills while it runs, so
    that a call that ends with an exception still says what it got. Keys:
    `first_token_t` (time.monotonic() of the first token), `tokens` (tokens so
    far), `usage_t` (when a usage chunk arrived), `usage_prompt_tokens` and
    `cached_tokens` (as that chunk gave them; a key is absent when the chunk
    has no such integer). The returned `usage` is the same with or without it.
    """
    if deadline is not None:
        timeout_s = max(0.001, deadline - time.monotonic())
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if priority is not None:
        payload["priority"] = int(priority)
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt
    if agent_id is not None:
        payload["kv_transfer_params"] = {"agent_id": agent_id}
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft_ms = 0.0
    toks = 0
    usage: dict[str, int] = {}
    gate_entered = False
    if io_gate is not None:
        io_gate.enter_kv_read()
        gate_entered = True
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("the call is open at the run's horizon")
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except json.JSONDecodeError:
                    chunk = {}
                if isinstance(chunk.get("usage"), dict):
                    u = chunk["usage"]
                    usage = {k: int(u[k]) for k in ("prompt_tokens", "completion_tokens") if isinstance(u.get(k), int)}
                    if report is not None:
                        _report_usage(report, u)
                if not chunk.get("choices") and "usage" in chunk:
                    continue
                if ttft_ms == 0.0:
                    ttft_ms = (time.monotonic() - t0) * 1000.0
                    if report is not None:
                        report["first_token_t"] = t0 + ttft_ms / 1000.0
                    if gate_entered:
                        io_gate.exit_kv_read()
                        gate_entered = False
                toks += 1
                if report is not None:
                    report["tokens"] = toks
    finally:
        if gate_entered:
            io_gate.exit_kv_read()
    total_ms = (time.monotonic() - t0) * 1000.0
    return ttft_ms or total_ms, total_ms, toks, usage


# --- per-command timing ---------------------------------------------------------
COMMANDS_SCHEMA = "copack-commands/1"
COMMANDS_FILE = "commands.csv"
COMMAND_COLUMNS = (
    "schema", "run_id", "agent_id", "turn", "step", "op", "arrival_s", "start_s", "end_s",
    "wake_ms", "cmd_ms", "since_arrival_ms", "ok", "error",
)
# An E1 replay (E1Options.active) writes schema 2: the columns of schema 1, then
# these. _e1_values() fills them.
COMMANDS_SCHEMA_E1 = "copack-commands/2"
E1_COMMAND_COLUMNS = (
    "sched_s", "idle_before_ms", "lease_wait_ms", "wake_kind", "restored_kb",
    "submit_late_ms", "server", "lost_cause",
)
# One row for each LLM request of an E1 replay that asks for it (--request-log).
REQUESTS_SCHEMA = "copack-requests/1"
REQUESTS_FILE = "requests.csv"
REQUEST_COLUMNS = (
    "schema", "run_id", "agent_id", "call", "server", "submit_s", "ttft_ms", "end_s",
    "prompt_tokens", "new_tokens", "gen_tokens", "ok", "error",
)
# The causes of a lost session, in the order of the row's lost_by_cause.
LOST_CAUSES = ("wake_timeout", "wake_failed", "command_timeout", "command_failed", "verify_failed")
# The columns that an E1 replay adds to the results row, after the replay columns.
E1_ROW_COLUMNS = (
    "lost_sessions", "failed_commands", "wake_timeouts", "command_timeouts", "lost_by_cause",
    "settle_s", "settle_capped", "settle_parks_left",
    "lost_turns", "run_start_mono_ms", "park_records",
    "guest_pad", "nofile_soft", "nofile_hard", "t0_mono_ms", "verify_failed", "kv_gc_on",
    "session_errors_standin", "session_errors_real",
)
# One JSON object on a line for each park that ended a real VM (the runtime's
# park_records()), beside commands.csv.
PARKS_SCHEMA = "copack-parks/1"
PARKS_FILE = "parks.jsonl"


def mono_ms(ns: int) -> float | int:
    """A CLOCK_MONOTONIC stamp in ns as the files hold it: ms with at most 6 decimal places.

    A stamp in ns has exactly 12 digits while a host is up 100 to 1,000 s, and
    the leak rule refuses a number of 12 digits. round(ms * 1000000) gives the
    ns back while the host has been up less than about 104 days (2^53 ns);
    above that the product is off by a few ns. 0 means "no stamp" and stays 0.
    """
    return 0 if not ns else round(int(ns) / 1_000_000, 6)


def park_line(record: dict[str, Any], run_id: str) -> dict[str, Any]:
    """One park record as its line of the parks file.

    A key that ends in _mono_ns is written as _mono_ms (mono_ms). A flag
    becomes 1 or 0, and a decimal has at most 6 places. Every other value is
    copied; the row check refuses a list or an object.
    """
    line: dict[str, Any] = {"schema": PARKS_SCHEMA, "run_id": run_id}
    for key, value in record.items():
        if key.endswith("_mono_ns") and isinstance(value, int) and not isinstance(value, bool):
            line[key[: -len("_mono_ns")] + "_mono_ms"] = mono_ms(value)
        elif isinstance(value, bool):
            line[key] = int(value)
        elif isinstance(value, float):
            line[key] = round(value, 6)
        else:
            line[key] = value
    return line


def json_lines(lines: list[dict[str, Any]]) -> str:
    """One JSON object on a line for each entry, as text. Raises ValueError for a line that cannot be written.

    Every line passes the row check, and its JSON text is made here, so a
    value that JSON refuses (NaN, an infinity) stops the write before any file
    was appended to.
    """
    for line in lines:
        check_row_leaks(line)
    return "".join(json.dumps(line, allow_nan=False) + "\n" for line in lines)


def append_json_lines(path: Path, lines: list[dict[str, Any]]) -> None:
    """Append one JSON object on a line for each entry. The text of every line is made before the first is written."""
    text = json_lines(lines)
    with path.open("a", encoding="utf-8") as f:
        f.write(text)


# --- test C: eight servers on one host, each with its own eviction rule ---------
# The run script writes the servers file; --c8-servers makes the run a C run.
C8_SERVERS_SCHEMA = "copack-c8-servers/1"
C8_SERVER_KEYS = (
    "server", "gpu", "port", "base_url", "condition", "rule", "tier_bytes", "file_tier", "sessions",
    "kv_dir", "phase_shm", "server_log", "stats_file",
)
C8_MAX_SERVERS = 8
C8_EVICT = "per_server"  # --evict of a C run: each server runs its own rule from the servers file
C8_SAMPLE_S = 5.0        # the period of the samples of metrics.csv
C8_METRICS_TIMEOUT_S = 5.0
# calls.csv: one row for each LLM call that was sent.
C8_CALLS_SCHEMA = "copack-c8-calls/1"
C8_CALLS_FILE = "calls.csv"
C8_CALL_COLUMNS = (
    "schema", "run_id", "agent_id", "call", "server", "condition", "submit_s", "end_s", "ttft_ms", "state",
    "prefix_chars", "prompt_chars", "usage_prompt_tokens", "cached_tokens", "gen_tokens", "error",
)
C8_STATES = ("answered", "open_token", "open_no_token", "failed")
# servers.csv: the lines of /metrics that are read at the run's start and end, by the name of their
# two columns (m_<name>_start, m_<name>_end). Each is a line as vLLM 0.35.0 prints it
# (prometheus_client adds _total to a counter), and the label that a line must hold, or None.
# The names are those of vLLM 0.35.0's source; they were not read from a running server.
C8_TIER_LABEL = 'tier="1:fs"'  # the file tier: the one secondary tier, of type fs
C8_METRIC_LINES = (
    ("prefix_queries", "vllm:prefix_cache_queries_total", None),
    ("prefix_hits", "vllm:prefix_cache_hits_total", None),
    ("ext_queries", "vllm:external_prefix_cache_queries_total", None),
    ("ext_hits", "vllm:external_prefix_cache_hits_total", None),
    ("queue_time_sum", "vllm:request_queue_time_seconds_sum", None),
    ("queue_time_count", "vllm:request_queue_time_seconds_count", None),
    ("preemptions", "vllm:num_preemptions_total", None),
    ("tier_chunk_hits", "vllm:kv_offload_tiering_chunk_hits_total", C8_TIER_LABEL),
    ("tier_read_mb", "vllm:kv_offload_tiering_read_bytes_total", C8_TIER_LABEL),
)
# metrics.csv: the gauges of the samples, by their column.
C8_SAMPLE_LINES = (
    ("requests_waiting", "vllm:num_requests_waiting", None),
    ("requests_running", "vllm:num_requests_running", None),
    ("kv_usage", "vllm:kv_cache_usage_perc", None),
)
C8_SERVER_ROWS_SCHEMA = "copack-c8-server-rows/1"
C8_SERVERS_FILE = "servers.csv"
C8_SERVER_COLUMNS = (
    "schema", "run_id", "server", "condition", "rule", "tier_bytes", "file_tier", "sessions",
    "lost_sessions", "sent_calls", "unstarted_calls",
    "answered_calls", "answered_prefix_chars", "answered_prompt_chars",
    "usage_calls", "usage_prompt_tokens", "cached_calls", "cached_tokens",
    "open_token_calls", "open_token_prefix_chars", "open_token_prompt_chars",
    "open_no_token_calls", "open_no_token_prefix_chars", "open_no_token_prompt_chars",
    "failed_calls", "metrics_start_s", "metrics_end_s",
) + tuple(f"m_{name}_{end}" for name, _line, _label in C8_METRIC_LINES for end in ("start", "end"))
C8_METRICS_SCHEMA = "copack-c8-metrics/1"
C8_METRICS_FILE = "metrics.csv"
C8_METRICS_COLUMNS = ("schema", "run_id", "server", "sample_s") + tuple(n for n, _l, _b in C8_SAMPLE_LINES)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_c8_servers(data: Any, fleet_agents: int | None = None) -> list[dict[str, Any]]:
    """The rules of a servers file. Returns its servers. Raises ValueError on the first broken rule.

    `fleet_agents`: the count of sessions of the fleet file; the servers' `sessions` must add up to it.
    """
    where = "the servers file (--c8-servers)"
    if not isinstance(data, dict) or set(data) != {"schema", "servers"} or data["schema"] != C8_SERVERS_SCHEMA:
        raise ValueError(f"{where} must be {{\"schema\": \"{C8_SERVERS_SCHEMA}\", \"servers\": [...]}}")
    servers = data["servers"]
    if not isinstance(servers, list) or not 1 <= len(servers) <= C8_MAX_SERVERS:
        raise ValueError(f"{where}: servers must hold 1 to {C8_MAX_SERVERS} entries")
    # What each server has for itself: no two servers may name one of these.
    seen: dict[str, set[Any]] = {
        "port": set(), "kv_dir": set(), "phase_shm": set(), "server_log": set(), "stats_file": set(),
    }
    for i, s in enumerate(servers):
        if not isinstance(s, dict) or set(s) != set(C8_SERVER_KEYS):
            raise ValueError(f"{where}: server {i} must have exactly the keys {', '.join(C8_SERVER_KEYS)}")
        # One index for a server, its GPU and its group of sessions: the place in the list.
        if not (_is_int(s["server"]) and s["server"] == i and _is_int(s["gpu"]) and s["gpu"] == i):
            raise ValueError(f"{where}: entry {i} must have server {i} and gpu {i}")
        if not (_is_int(s["port"]) and 1 <= s["port"] <= 65535) or s["base_url"] != f"http://127.0.0.1:{s['port']}":
            raise ValueError(f"{where}: server {i} needs a port of 1 to 65535 and base_url http://127.0.0.1:<port>")
        if s["condition"] is not None and not (_is_int(s["condition"]) and 0 <= s["condition"] <= 7):
            raise ValueError(f"{where}: server {i} condition must be 0 to 7, or null")
        if s["rule"] not in PLUGIN_EVICT_MODES:
            raise ValueError(f"{where}: server {i} rule must be one of the plugin's levels {tuple(PLUGIN_EVICT_MODES)}")
        if not (_is_int(s["tier_bytes"]) and s["tier_bytes"] > 0) or s["file_tier"] not in (0, 1) \
                or isinstance(s["file_tier"], bool):
            raise ValueError(f"{where}: server {i} needs tier_bytes above 0 and file_tier 0 or 1")
        if not (_is_int(s["sessions"]) and s["sessions"] >= 0):
            raise ValueError(f"{where}: server {i} sessions must be a whole number of 0 or more")
        for key in ("kv_dir", "phase_shm", "server_log", "stats_file"):
            if not isinstance(s[key], str) or not s[key]:
                raise ValueError(f"{where}: server {i} {key} must be a path")
        for key in seen:
            if s[key] in seen[key]:
                raise ValueError(f"{where}: two servers have the {key} {s[key]}")
            seen[key].add(s[key])
    if fleet_agents is not None and sum(s["sessions"] for s in servers) != fleet_agents:
        raise ValueError(
            f"{where}: the servers' sessions add up to {sum(s['sessions'] for s in servers)}, "
            f"but the fleet file has {fleet_agents} sessions"
        )
    return servers


def load_c8_servers(path: str | Path, fleet_agents: int | None = None) -> list[dict[str, Any]]:
    """Read and check one servers file."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"the servers file (--c8-servers) cannot be read as JSON: {type(exc).__name__}") from exc
    return check_c8_servers(data, fleet_agents)


def c8_server_of(servers: list[dict[str, Any]], agent_ids: list[str]) -> dict[str, int]:
    """Session -> server: in the fleet file's order, the first `sessions` to server 0, then server 1, and so on."""
    out: dict[str, int] = {}
    pos = 0
    for s in servers:
        for aid in agent_ids[pos: pos + s["sessions"]]:
            out[aid] = s["server"]
        pos += s["sessions"]
    return out


def _metric_number(value: float, ndigits: int) -> float | int:
    """A value of /metrics as a file holds it: a whole number as an int, else at most `ndigits` places."""
    if math.isfinite(value) and value == int(value) and abs(value) < 1e15:
        return int(value)
    return round(value, ndigits)


def parse_metrics_lines(text: str, wanted: tuple[tuple[str, str, str | None], ...]) -> dict[str, Any]:
    """The value of each wanted line of a /metrics text, by its name; "" when the text has no such line.

    A line is `name{labels} value` or `name value`. The name must be equal, and the labels must
    hold the wanted label. Two series of one name (two engines) are added. Nothing becomes 0.
    """
    sums: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        head, sep, val_s = line.rpartition(" ")
        if not sep:
            continue
        name, _brace, labels = head.partition("{")
        try:
            val = float(val_s)
        except ValueError:
            continue
        for key, metric, label in wanted:
            if name.strip() == metric and (label is None or label in labels):
                sums[key] = sums.get(key, 0.0) + val
    out: dict[str, Any] = {}
    for key, _metric, _label in wanted:
        if key not in sums or not math.isfinite(sums[key]):
            out[key] = ""  # no such line, or a line that prints NaN or an infinity: not a number, so not written
        elif key == "tier_read_mb":
            out[key] = round(sums[key] / (1024 * 1024), 1)  # bytes -> MiB: no value reaches 12 digits
        else:
            out[key] = _metric_number(sums[key], 6)
    return out


def c8_next_pass(now_s: float, period_s: float) -> float:
    """When the next pass of samples starts, in seconds since the run's zero: the first whole period after `now_s`.

    The passes are on a fixed grid (0, period, 2 x period, ...). A pass that took longer than one
    period leaves out the grid times that it ran over; it never moves the grid.
    """
    return (math.floor(now_s / period_s) + 1) * period_s


def scrape_c8_metrics(base_url: str, wanted: tuple[tuple[str, str, str | None], ...]) -> dict[str, Any]:
    """Read the wanted lines of one server's /metrics. A read that fails gives "" for each line, never 0."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=C8_METRICS_TIMEOUT_S) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return {key: "" for key, _m, _l in wanted}
    return parse_metrics_lines(text, wanted)


def c8_call_state(report: dict[str, Any], error: BaseException | None, now: float, horizon_t: float | None) -> str:
    """The state of one call, for its row of calls.csv.

    answered: its last chunk with usage arrived before the horizon, and the call did not end with an
    error; a whole answer is not enough. A call that the horizon cut is
    not an error. open_token and open_no_token: cut at the horizon, after a first token or with none.
    failed: every other end; a whole answer with no usage chunk is failed with the error no_usage.
    """
    cut = horizon_t is not None and now >= horizon_t
    if error is not None and not cut:
        return "failed"
    if "usage_t" in report and (horizon_t is None or report["usage_t"] < horizon_t):
        return "answered"
    if cut:
        return "open_token" if "first_token_t" in report else "open_no_token"
    return "failed"


def c8_server_rows(
    servers: list[dict[str, Any]], calls: list[dict[str, Any]], planned: dict[int, int], lost: dict[int, int],
    reads: dict[int, dict[str, Any]], run_id: str,
) -> list[dict[str, Any]]:
    """servers.csv: one row for each server, its sums over its rows of calls.csv and its two reads of /metrics."""
    rows: list[dict[str, Any]] = []
    for s in servers:
        i = s["server"]
        mine = [c for c in calls if c["server"] == i]

        def of(state: str) -> list[dict[str, Any]]:
            return [c for c in mine if c["state"] == state]

        answered, opened, unopened = of("answered"), of("open_token"), of("open_no_token")
        with_usage = [c for c in answered if c["usage_prompt_tokens"] != ""]
        with_cached = [c for c in answered if c["cached_tokens"] != ""]
        row: dict[str, Any] = {
            "schema": C8_SERVER_ROWS_SCHEMA, "run_id": run_id,
            **{k: s[k] for k in ("server", "condition", "rule", "tier_bytes", "file_tier", "sessions")},
            "lost_sessions": lost.get(i, 0),
            "sent_calls": len(mine),
            "unstarted_calls": planned.get(i, 0) - len(mine),
            "answered_calls": len(answered),
            "answered_prefix_chars": sum(c["prefix_chars"] for c in answered),
            "answered_prompt_chars": sum(c["prompt_chars"] for c in answered),
            "usage_calls": len(with_usage),
            "usage_prompt_tokens": sum(c["usage_prompt_tokens"] for c in with_usage),
            "cached_calls": len(with_cached),
            "cached_tokens": sum(c["cached_tokens"] for c in with_cached),
            "open_token_calls": len(opened),
            "open_token_prefix_chars": sum(c["prefix_chars"] for c in opened),
            "open_token_prompt_chars": sum(c["prompt_chars"] for c in opened),
            "open_no_token_calls": len(unopened),
            "open_no_token_prefix_chars": sum(c["prefix_chars"] for c in unopened),
            "open_no_token_prompt_chars": sum(c["prompt_chars"] for c in unopened),
            "failed_calls": len(of("failed")),
        }
        read = reads.get(i, {})
        row["metrics_start_s"] = read.get("start_s", "")
        row["metrics_end_s"] = read.get("end_s", "")
        for name, _line, _label in C8_METRIC_LINES:
            for end in ("start", "end"):
                row[f"m_{name}_{end}"] = read.get(end, {}).get(name, "")
        rows.append({k: row[k] for k in C8_SERVER_COLUMNS})
    return rows


class C8Helpers:
    """Test C: one PrioritySchedulerHelper for each server, behind the calls that the run makes on one.

    Each call about a session goes to the helper of the session's server, so each server's phase
    table holds its own sessions only, and its queue-wait average is its own server's.
    """

    def __init__(self, helpers: list[Any], server_of: dict[str, int]) -> None:
        self.helpers = helpers
        self.server_of = server_of

    def of(self, agent_id: str) -> Any:
        return self.helpers[self.server_of[agent_id]]

    def set_agent_phase(self, agent_id: str, *args: Any, **kwargs: Any) -> None:
        self.of(agent_id).set_agent_phase(agent_id, *args, **kwargs)

    def observe_tool_duration(self, agent_id: str, dur_s: float) -> None:
        self.of(agent_id).observe_tool_duration(agent_id, dur_s)

    def observe_service(self, agent_id: str, service_s: float, output_tokens: int = 0) -> None:
        self.of(agent_id).observe_service(agent_id, service_s, output_tokens=output_tokens)

    def observe_ttft(self, agent_id: str, ttft_s: float, *args: Any, **kwargs: Any) -> None:
        self.of(agent_id).observe_ttft(agent_id, ttft_s, *args, **kwargs)

    def compute_priority(self, agent_id: str, *args: Any, **kwargs: Any) -> int:
        return self.of(agent_id).compute_priority(agent_id, *args, **kwargs)

    def sched_row(self) -> dict[str, Any]:
        """The row's three sched columns: the one token, and the counts added over the servers."""
        rows = [h.sched_row() for h in self.helpers]
        return {
            "sched": rows[0]["sched"],
            "sched_stamps": sum(r["sched_stamps"] for r in rows),
            "sched_service_reports": sum(r["sched_service_reports"] for r in rows),
        }


SETTLE_POLL_S = 0.5    # how often the settle step asks the runtime for its parks in flight
SETTLE_QUIET_POLLS = 4  # t0 is the first moment after this many answers of 0 in a row
WARMUP_WORKERS = 16     # wakes of the warm-up at one time, as the registration of the sandboxes


@dataclass(frozen=True)
class E1Options:
    """The inputs of an E1 replay. All unset: the replay is as at 37ce9b9."""

    standin_url: str = ""
    real_agents: int | None = None
    wake_limit_s: float | None = None
    command_limit_s: float | None = None
    request_log: bool = False
    settle_cap_s: float | None = None
    fleet_keys: bool = False  # the fleet file gives sched_ms or idle_before_ms
    # Test C (--c8-servers): the checked servers, in index order. Empty: no C run.
    # A C run is an E1 replay too: its row has E1's header, with no column of its own.
    c8_servers: tuple[dict[str, Any], ...] = ()

    @property
    def active(self) -> bool:
        return bool(
            self.standin_url or self.real_agents is not None or self.wake_limit_s is not None
            or self.command_limit_s is not None or self.request_log or self.settle_cap_s is not None
            or self.fleet_keys or self.c8_servers
        )


def command_columns(e1: bool) -> tuple[str, ...]:
    return COMMAND_COLUMNS + E1_COMMAND_COLUMNS if e1 else COMMAND_COLUMNS


def check_e1_options(e1: E1Options, fleet: dict[str, Any] | None, sandbox_runtime: str) -> None:
    """Refuse inputs of an E1 replay that cannot work together, before anything starts."""
    if not e1.active:
        return
    if fleet is None:
        raise ValueError("the E1 inputs (stand-in, limits, request log, settle) need --fleet-file")
    if e1.c8_servers:
        # Test C: every session goes to its own real server; requests.csv is not written.
        if e1.standin_url or e1.real_agents is not None or e1.request_log:
            raise ValueError("--c8-servers takes no --standin-url, --real-agents or --request-log: "
                             "every session sends its calls to its server of the servers file")
        check_c8_servers({"schema": C8_SERVERS_SCHEMA, "servers": list(e1.c8_servers)}, len(fleet["agents"]))
    if bool(e1.standin_url) != (e1.real_agents is not None):
        raise ValueError("--standin-url and --real-agents go together: one names the server, the other its agents")
    if e1.real_agents is not None and e1.real_agents < 0:
        raise ValueError("--real-agents must be 0 or more")
    for name, value in (("--wake-limit-s", e1.wake_limit_s), ("--command-limit-s", e1.command_limit_s),
                        ("--settle-cap-s", e1.settle_cap_s)):
        if value is not None and not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a number of seconds above 0")
    if e1.settle_cap_s is not None and sandbox_runtime not in ("firecracker", "mock"):
        raise ValueError("--settle-cap-s needs --sandbox-runtime firecracker or mock: it asks the VM runtime "
                         "for its parks in flight")


def number_command_steps(
    raw: list[dict[str, Any]], run_id: str, columns: tuple[str, ...] = COMMAND_COLUMNS
) -> list[dict[str, Any]]:
    """Rows in key order, with `step` = the command's place in its turn by start time.

    A command that starts with another and ends later (a sleep tool that holds
    the slot around VERIFY) comes first.
    """
    schema = COMMANDS_SCHEMA if columns == COMMAND_COLUMNS else COMMANDS_SCHEMA_E1
    rows = sorted(raw, key=lambda r: (r["agent_id"], r["turn"], r["_t0"], -r["_t1"], r["_seq"]))
    out: list[dict[str, Any]] = []
    last: tuple[str, int] | None = None
    step = 0
    for r in rows:
        key = (r["agent_id"], r["turn"])
        step = 0 if key != last else step + 1
        last = key
        row = {"schema": schema, "run_id": run_id, **{k: v for k, v in r.items() if not k.startswith("_")}}
        row["step"] = step
        out.append({k: row[k] for k in columns})
    return out


def append_csv_rows(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    """Append rows with a fixed header. Every row is checked before the first is written."""
    for row in rows:
        check_row_leaks(row)
    write_hdr = check_csv_header(path, list(fields))
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        if write_hdr:
            w.writeheader()
        w.writerows(rows)


def run_messy_batch(
    total_n: int,
    mode: str,  # one of MODES
    base_url: str,
    model: str,
    sandbox_ram_mb: int,
    repos: list[Path],
    work_dir: Path,
    phase_map_path: str,
    phase_shm_path: str,
    io_gate_path: str,
    nvme_mount: str,
    use_priority: bool,
    seed: int,
    salt_scope: str = "agent",
    cell: CellConfig | None = None,
    fleet: dict[str, Any] | None = None,
    command_log: list[dict[str, Any]] | None = None,
    trace_seed: int | None = None,
    run_record: str = "",
    e1: E1Options | None = None,
    request_log: list[dict[str, Any]] | None = None,
    park_log: list[dict[str, Any]] | None = None,
    c8_out: dict[str, Any] | None = None,
    budget_shm_path: str = "",
    elastic_total_ram_mb: int = 0,
    elastic_kv_pinned_mb: int = 1536,
    elastic_min_sb_mb: int = 1024,
    elastic_slab_mb: int = 128,
    elastic_max_step_slabs: int = 1,
    elastic_trace_csv: str = "",
    pacing_max_inflight: int = 0,
    pacing_high_qos_reserve: int = 12,
    pacing_batch_max_wait_s: float = 45.0,
    pacing_cold_max_wait_s: float = 30.0,
    warm_priority_boost_ms: float = 0.0,
    high_qos_frac: float = 0.0,
    batch_qos_frac: float = 0.0,
    arrival_rate_per_s: float = 0.0,
    use_nvme_io_gate: bool | None = None,
    elastic_columns: bool = False,
) -> dict[str, Any]:
    # Without `cell` the call means what it meant at df43d56: the mode's bundle.
    if cell is None:
        cell = resolve_cell(mode, priority=use_priority)
    # The inputs of an E1 replay. With none of
    # them the replay is as at 37ce9b9.
    if e1 is None:
        e1 = E1Options(fleet_keys=fleet_has_e1_keys(fleet))
    check_e1_options(e1, fleet, cell.sandbox_runtime)
    e1_on = e1.active
    # Test C: the servers of the servers file, in index order. Empty in every other run.
    c8 = list(e1.c8_servers)
    if c8 and (cell.evict != C8_EVICT or cell.sched != "fcfs"):
        raise ValueError(f"--c8-servers needs --evict {C8_EVICT} and --sched fcfs")
    if cell.evict == C8_EVICT and not c8:
        raise ValueError(f"--evict {C8_EVICT} needs --c8-servers: the servers file names each server's rule")
    if salt_scope not in SALT_SCOPES:
        raise ValueError(f"unknown salt scope {salt_scope!r}; expected one of {SALT_SCOPES}")
    use_priority = cell.sched != "fcfs"
    elastic_metrics_on = bool(
        elastic_columns
        or elastic_total_ram_mb > 0
        or pacing_max_inflight > 0
        or high_qos_frac > 0.0
        or batch_qos_frac > 0.0
        or arrival_rate_per_s > 0.0
        or warm_priority_boost_ms != 0.0
    )
    # The workload (fleet draw, dossier, filler text) follows the trace seed,
    # which defaults to the run seed as at df43d56.
    wseed = seed if trace_seed is None else int(trace_seed)
    profiles: list[Any]
    if fleet is None:
        profiles = sample_messy_fleet(
            total_n=total_n,
            num_repos=len(repos),
            seed=wseed,
            arrival_rate_per_s=arrival_rate_per_s,
        )
    else:
        # The fleet size is the file's; the caller's total_n is ignored.
        validate_fleet(fleet)
        profiles = [
            ReplayAgent(
                agent_id=a["agent_id"],
                tier=a["tier"],
                repo_idx=a["repo_idx"] % len(repos),
                target_rss_mb=float(a["target_rss_mb"]),
                turns=len(a["calls"]),
                spec=a,
            )
            for a in fleet["agents"]
        ]
        total_n = len(profiles)
    # Deterministic QoS assignment (reproducible per seed; defaults to 100% NORMAL)
    qos_rng = random.Random(wseed + 1009)
    agent_qos: dict[str, str] = {}
    for p in profiles:
        u = qos_rng.random()
        if high_qos_frac > 0.0 and u < high_qos_frac:
            agent_qos[p.agent_id] = QOS_HIGH
        elif batch_qos_frac > 0.0 and u >= (1.0 - batch_qos_frac):
            agent_qos[p.agent_id] = QOS_BATCH
        else:
            agent_qos[p.agent_id] = QOS_NORMAL
    tier_counts = {
        t: sum(1 for p in profiles if p.tier == t)
        for t in ("simple", "medium", "complex", "sleeper")
    }
    if fleet is not None:
        # Per-tier lists for every tier the file names; the row keeps the four
        # columns of df43d56 and counts the rest in mix_trace.
        for p in profiles:
            tier_counts.setdefault(p.tier, 0)
            if p.tier not in ("simple", "medium", "complex", "sleeper"):
                tier_counts[p.tier] += 1
    nominal_sb_gb = round(sum(p.target_rss_mb for p in profiles) / 1024.0, 2)
    # The agents that the harness verifies. A generated agent is verified in its
    # last turn. A replayed agent is verified at its last tool step,
    # so one with no tool step is never verified.
    verify_planned = total_n if fleet is None else sum(
        1 for p in profiles
        if any(c.get("tool") is not None for c in p.spec["calls"]) or p.spec["end"].get("tool") is not None
    )
    print(
        f"Sampled messy fleet N={total_n} (seed={wseed}): {tier_counts}, "
        f"nominal_sb_ram={nominal_sb_gb} GiB, total_planned_turns={sum(p.turns for p in profiles)}",
        flush=True,
    )

    daemon_script = Path(__file__).resolve().parent / "real_coding_sandbox_daemon.py"
    python_bin = sys.executable
    pytest_bin = str(Path(sys.executable).parent / "pytest")
    if not Path(pytest_bin).exists():
        pytest_bin = shutil.which("pytest") or "pytest"

    uses_delta_runtime = mode in ("coloc_v23", "coloc_v24", "delta_lru_fcfs", "delta")
    # E1: which agents send their LLM requests to the real server (--base-url).
    # The first `real_agents` of the file, in its order; with no stand-in, all.
    if e1.standin_url and fleet is not None:
        real_ids = {a["agent_id"] for a in fleet["agents"][: e1.real_agents]}
    else:
        real_ids = {p.agent_id for p in profiles}
    # Test C: every session is real, and goes to its own server (the fleet file's order).
    c8_server = c8_server_of(c8, [p.agent_id for p in profiles]) if c8 else {}
    # The wake limit of every tool step: E1's one limit, or what each runtime had.
    wake_limit_s: float | None = (
        e1.wake_limit_s if e1.wake_limit_s is not None else (None if uses_delta_runtime else 240.0)
    )
    io_gate: NVMeIOGate | None = None
    phase_shm: PhaseMapSHM | None = None
    kv_gc: NVMeKVGarbageCollector | None = None
    if cell.io_gate:
        io_gate = NVMeIOGate(io_gate_path, create=True, mode=0o660)
        io_gate.reset()
    c8_tables: list[Any] = []  # test C: one phase table for each server, at its phase_shm
    if cell.use_phase_shm and c8:
        for s in c8:
            table = PhaseMapSHM(s["phase_shm"], create=True, mode=0o644)
            c8_tables.append(table)
            table.reset()
    elif cell.use_phase_shm:
        phase_shm = PhaseMapSHM(phase_shm_path, create=True, mode=0o644)
        phase_shm.reset()
    if cell.use_kv_gc:
        kv_gc = NVMeKVGarbageCollector(
            kv_dir=Path(nvme_mount) / "coloc" / "kvcache",
            mount_path=nvme_mount,
            high_watermark_pct=70.0,
            target_watermark_pct=55.0,
            min_file_age_s=60.0,
            interval_s=15.0,
        )
        kv_gc.start()

    cg_name = f"messy_{mode}_n{total_n}_{int(time.time())}"
    if run_record:
        # Before the step makes any of them: the names that a clean-up after a
        # killed run needs, in the lines that the real-agent harness writes.
        parent_name = parent_cgroup_name()
        recorded = {"cgroup": f"{parent_name}/{cg_name}" if parent_name else cg_name}
        if cell.sandbox_runtime == "firecracker":
            from benchmarks.firecracker.fc_sandbox_runtime import diff_slot_path

            recorded["diff_slot"] = diff_slot_path(recorded["cgroup"])
        recorded["work_dir"] = str((work_dir / f"messy_{mode}_n{total_n}").resolve())
        record_run_names(run_record, recorded)
    coord_kwargs: dict[str, Any] = dict(
        mode=cell.coordinator_mode,
        cgroup_name=cg_name,
        sandbox_ram_mb=sandbox_ram_mb,
        work_dir=work_dir / f"messy_{mode}_n{total_n}",
        daemon_script=daemon_script,
        python_bin=python_bin,
        pytest_bin=pytest_bin,
        io_gate_path=io_gate_path if cell.io_gate else "",
    )
    if cell.pass_admit_order:
        coord_kwargs["use_smart_admit_order"] = cell.admit_order == "warm"
    if cell.sandbox_runtime != "process":
        # Only a non-default runtime names the keyword.
        coord_kwargs["sandbox_runtime"] = cell.sandbox_runtime
    coord = CoLocatedSandboxCoordinator(**coord_kwargs)
    # Only write JSON phase map on modes that actually consume it (coloc_v22);
    # coloc_v23/v24 use PhaseMapSHM, and LRU controls must not pay unused JSON fsyncs!
    write_json_phase_map = mode == "coloc_v22"
    c8_helpers: list[Any] = []
    pri_helper: Any
    if c8:
        # Test C: one helper for each server, so that each table holds its own sessions and
        # its own server's queue-wait average. No JSON phase map: fcfs, and no coloc_v22.
        c8_helpers = [
            PrioritySchedulerHelper(
                warm_priority_boost_ms=warm_priority_boost_ms,
                batch_promotion_wait_s=pacing_batch_max_wait_s,
                phase_map_path=None,
                phase_map_mode=0o644,
                phase_shm=c8_tables[i] if c8_tables else None,
                priority_enabled=use_priority,
                sched_key=SCHED_KEY_OF.get(cell.sched, "deadline"),
            )
            for i in range(len(c8))
        ]
        pri_helper = C8Helpers(c8_helpers, c8_server)
    else:
        pri_helper = PrioritySchedulerHelper(
            warm_priority_boost_ms=warm_priority_boost_ms,
            batch_promotion_wait_s=pacing_batch_max_wait_s,
            phase_map_path=Path(phase_map_path) if write_json_phase_map else None,
            phase_map_mode=0o644,
            phase_shm=phase_shm,
            priority_enabled=use_priority,
            sched_key=SCHED_KEY_OF.get(cell.sched, "deadline"),
        )
    pacing_gate: QueuePacingGate | None = (
        QueuePacingGate(
            max_inflight=pacing_max_inflight,
            high_qos_reserve=pacing_high_qos_reserve,
            warm_kv_first=True,
            adaptive=True,
            batch_max_wait_s=pacing_batch_max_wait_s,
            cold_max_wait_s=pacing_cold_max_wait_s,
        )
        if pacing_max_inflight > 0
        else None
    )
    salt_reg = CacheSaltRegistry()

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as reg_pool:
        reg_futs = [
            reg_pool.submit(
                coord.register, p.agent_id, repos[p.repo_idx], p.target_rss_mb
            )
            for p in profiles
        ]
        for f in reg_futs:
            f.result()

    # A replayed `repo` agent's text is built here, before the run's clock starts.
    # Built in the agent's thread, the build time would add to its arrival_ms.
    replay_pools: dict[str, str] = {}
    if fleet is not None:
        chars_per_token = float(fleet["scaling"]["chars_per_token"])
        for p in profiles:
            if p.spec["prompt_content"] == "repo":
                pool_chars = int(max(c["prompt_tokens"] for c in p.spec["calls"]) * chars_per_token) + 1
                replay_pools[p.agent_id] = _build_unique_repo_dossier(
                    repos[p.repo_idx], p.agent_id, pool_chars, agent_rng(wseed, p.agent_id)
                )

    try:
        coord.start()
    except BaseException:
        # The sandboxes are registered: a start that failed must not leave
        # their sockets, their threads or a host setting behind.
        coord.stop()
        raise

    # Optional Milestone-2 bidirectional elastic RAM orchestrator (Sandbox cgroup <-> Tier-2 KV slabs)
    budget_shm: BudgetSHM | None = None
    elastic_orch: ElasticMemoryOrchestrator | None = None
    if elastic_total_ram_mb > 0 and budget_shm_path:
        mb = 1024 * 1024
        try:
            budget_shm = BudgetSHM(budget_shm_path, create=True, mode=0o660)

            def _sb_pressure() -> SandboxPressure:
                p = coord.pressure_snapshot()
                return SandboxPressure(
                    memory_current_bytes=int(p["memory_current_bytes"]),
                    memory_max_bytes=int(p["memory_max_bytes"]),
                    inflight_bytes=int(p["inflight_bytes"]),
                    psi_some_avg10=float(p["psi_some_avg10"]),
                    psi_full_avg10=float(p.get("psi_full_avg10", 0.0)),
                    waiting_admitters=int(p["waiting_admitters"]),
                    live_count=int(p["live_count"]),
                    freezes_total=int(p["freezes_total"]),
                    wake_p50_ms=float(p.get("wake_p50_ms", 0.0)),
                    avg_sandbox_bytes=int(p.get("avg_sandbox_bytes", 0)) or None,
                )

            elastic_orch = ElasticMemoryOrchestrator(
                total_budget_bytes=elastic_total_ram_mb * mb,
                kv_pinned_bytes=elastic_kv_pinned_mb * mb,
                initial_sandbox_bytes=sandbox_ram_mb * mb,
                min_sandbox_bytes=elastic_min_sb_mb * mb,
                min_kv_elastic_bytes=0,
                slab_size_bytes=elastic_slab_mb * mb,
                step_slabs=1,
                max_step_slabs=max(1, elastic_max_step_slabs),
                min_interval_s=2.0,
                shrink_ack_timeout_s=2.0,
                budget_shm=budget_shm,
                cgroup=coord.cgroup,
                pre_shrink_hook=coord.prepare_shrink_to,
                post_resize_hook=coord.apply_memory_cap,
                sandbox_pressure_fn=_sb_pressure,
                vllm_base_url=base_url,
                pacing_gate=pacing_gate,
            )
            elastic_orch.start(poll_interval_s=0.5)
        except BaseException:
            if elastic_orch is not None:
                elastic_orch.stop()
            if budget_shm is not None:
                budget_shm.close()
            coord.stop()
            raise
    block_dev = detect_block_device(nvme_mount)
    r0, w0 = get_block_rw_bytes(block_dev)
    c8_urls = [s["base_url"] for s in c8]

    def _kv_read() -> dict[str, float]:
        """The row's KV counters: the one server's, or (test C) the sum over the servers."""
        if not c8:
            return scrape_vllm_kv_metrics(base_url)
        total: dict[str, float] = {}
        for url in c8_urls:
            for key, value in scrape_vllm_kv_metrics(url).items():
                total[key] = total.get(key, 0.0) + value
        return total

    kv0 = _kv_read()
    gpu_sampler = GpuTelemetrySampler(interval_s=0.5)
    gpu_sampler.start()
    t_run0 = time.monotonic()
    # E1 only: the same moment on CLOCK_MONOTONIC in ns, for the stamps of the park
    # records, and this process's own limit of open files as the run starts.
    t_run0_ns = time.monotonic_ns() if e1_on else 0
    t_fleet0_ns = 0  # set with t_fleet0, when the agents' threads start
    nofile_soft, nofile_hard = nofile_limits() if e1_on else (0, 0)
    # Test C: each server's first read of /metrics for servers.csv, before the first session's thread.
    # The reads come after the two stamps above, so that the row's run_start_mono_ms is the zero of
    # every time of calls.csv, servers.csv and metrics.csv.
    c8_reads: dict[int, dict[str, Any]] = {}
    for s in c8:
        t_read = time.monotonic()
        c8_reads[s["server"]] = {"start": scrape_c8_metrics(s["base_url"], C8_METRIC_LINES),
                                 "start_s": round(t_read - t_run0, 2)}

    # Per-tier metrics + separated engine_ttft vs gate_wait vs user_ttft
    lock = threading.Lock()
    tier_ttfts: dict[str, list[float]] = {t: [] for t in tier_counts}
    tier_engine_ttfts: dict[str, list[float]] = {t: [] for t in tier_counts}
    qos_ttfts: dict[str, list[float]] = {QOS_HIGH: [], QOS_NORMAL: [], QOS_BATCH: []}
    qos_engine_ttfts: dict[str, list[float]] = {QOS_HIGH: [], QOS_NORMAL: [], QOS_BATCH: []}
    gate_waits: list[float] = []
    tier_done_s: dict[str, list[float]] = {t: [] for t in tier_counts}
    tier_wakes: dict[str, list[float]] = {t: [] for t in tier_counts}
    complex_turn0_user_ttfts: list[float] = []
    complex_warm_user_ttfts: list[float] = []
    complex_turn0_engine_ttfts: list[float] = []
    complex_warm_engine_ttfts: list[float] = []
    max_prompt_chars_seen = 0
    total_gen_toks = 0
    total_turns_done = 0
    verified_ok = 0
    idle_slot_releases = 0
    errors: list[str] = []
    error_causes: list[str] = []  # one END_CAUSES value per entry of `errors`
    kv_usage_samples: list[float] = []

    tuner_stop = threading.Event()
    peak_kernel_mb = 0.0

    def _tuner_loop() -> None:
        nonlocal peak_kernel_mb
        while not tuner_stop.is_set():
            tuner_stop.wait(1.0)
            if tuner_stop.is_set():
                break
            snap_cg = coord.cgroup.snapshot()
            if snap_cg.kernel_mb > peak_kernel_mb:
                peak_kernel_mb = snap_cg.kernel_mb
            for url in c8_urls or [base_url]:
                m = scrape_vllm_metrics(url)
                if m.kv_usage_perc > 0:
                    with lock:
                        kv_usage_samples.append(m.kv_usage_perc * 100.0)
            if phase_shm is not None:
                gu = gpu_sampler.recent_gpu_util_avg(window=6)
                phase_shm.update_meta(
                    queue_wait_ewma_s=pri_helper._queue_wait_ewma_s,
                    tool_dur_ewma_s=pri_helper._tool_dur_ewma_s,
                    priority_enabled=use_priority,
                    active_set_cap=total_n,
                    gpu_util_pct=gu,
                )
            if c8_tables:
                # Test C: each table gets its own server's averages and its own count of sessions.
                gu = gpu_sampler.recent_gpu_util_avg(window=6)
                for table, helper, s in zip(c8_tables, c8_helpers, c8):
                    table.update_meta(
                        queue_wait_ewma_s=helper._queue_wait_ewma_s,
                        tool_dur_ewma_s=helper._tool_dur_ewma_s,
                        priority_enabled=use_priority,
                        active_set_cap=s["sessions"],
                        gpu_util_pct=gu,
                    )

    tuner_thread = threading.Thread(target=_tuner_loop, daemon=True)
    tuner_thread.start()

    # Test C: the samples of metrics.csv, one row for each server every C8_SAMPLE_S.
    c8_samples: list[dict[str, Any]] = []
    c8_stop = threading.Event()

    def _c8_sampler() -> None:
        while True:
            for s in c8:
                # Each read has its own time: a slow server moves its own sample, not the others'.
                t_sample = time.monotonic()
                values = scrape_c8_metrics(s["base_url"], C8_SAMPLE_LINES)
                with lock:
                    c8_samples.append({"server": s["server"], "sample_s": round(t_sample - t_run0, 2), **values})
            # The next pass starts at the next whole period after the run's zero, however long this one took.
            now_s = time.monotonic() - t_run0
            if c8_stop.wait(c8_next_pass(now_s, C8_SAMPLE_S) - now_s):
                return

    c8_thread: threading.Thread | None = None
    if c8:
        c8_thread = threading.Thread(target=_c8_sampler, daemon=True)
        c8_thread.start()

    # One timing row per sandbox command, keyed by agent, turn and step.
    # Times are seconds since the run started; nothing here names the host.
    def _turn_ctx(aid: str, turn: int, arrival: float, wake_ms: float) -> dict[str, Any]:
        return {"aid": aid, "turn": turn, "arrival": arrival, "wake_ms": wake_ms}

    def _e1_values(ctx: dict[str, Any]) -> dict[str, Any]:
        """The E1 columns of one command row, from the step's context."""
        sched = ctx.get("sched")
        return {
            "sched_s": "" if sched is None else round(sched - t_run0, 4),
            "idle_before_ms": ctx.get("idle_before_ms", ""),
            "lease_wait_ms": round(ctx.get("lease_wait_ms", 0.0), 1),
            "wake_kind": ctx.get("wake_kind", ""),
            "restored_kb": ctx.get("restored_kb", ""),
            "submit_late_ms": "" if sched is None else round((ctx["arrival"] - sched) * 1000.0, 1),
            "server": "real" if ctx["aid"] in real_ids else "standin",
            "lost_cause": ctx.get("lost_cause", ""),
        }

    def _log_cmd(
        ctx: dict[str, Any], op: str, t0: float, t1: float, ok: int, err: str
    ) -> dict[str, Any] | None:
        if command_log is None:
            return None
        row = {
            "agent_id": ctx["aid"],
            "turn": ctx["turn"],
            "step": -1,  # numbered by number_command_steps() once the run is over
            "op": op,
            "arrival_s": round(ctx["arrival"] - t_run0, 4),
            "start_s": round(t0 - t_run0, 4),
            "end_s": round(t1 - t_run0, 4),
            "wake_ms": round(ctx["wake_ms"], 1),
            "cmd_ms": round((t1 - t0) * 1000.0, 1),
            "since_arrival_ms": round((t1 - ctx["arrival"]) * 1000.0, 1),
            "ok": ok,
            "error": sanitize_error(err) if err else "",
            "_t0": t0,
            "_t1": t1,
        }
        if e1_on:
            # The E1 values are read from the step's context when the fleet has
            # ended, so a loss found later in the step reaches every row of it.
            row["_ctx"] = ctx
        with lock:
            row["_seq"] = len(command_log)
            command_log.append(row)
        return row

    def _rpc(ctx: dict[str, Any], slot: Any, payload: dict[str, Any]) -> dict[str, Any]:
        """unix_json_rpc with the same arguments, plus one timing row."""
        # No command starts at or after the horizon, in any mode: a wake that
        # waited for admission past it is released by its caller, and the agent is cut.
        _pause(0.0)
        t0 = time.monotonic()
        ok, err = 0, ""
        try:
            if e1.command_limit_s is not None:
                resp = unix_json_rpc(slot.sock_path, payload, timeout_s=e1.command_limit_s)
            else:
                resp = unix_json_rpc(slot.sock_path, payload)
            ok = 1 if resp.get("ok") else 0
            if not ok:
                err = str(resp.get("error", "not ok"))
            return resp
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, TimeoutError):
                exc.copack_end_cause = "rpc_timeout"  # type: ignore[attr-defined]
            raise
        finally:
            _log_cmd(ctx, str(payload.get("op")), t0, time.monotonic(), ok, err)

    usage_calls = 0
    usage_prompt_tokens = 0
    usage_completion_tokens = 0
    send_late_ms: list[float] = []  # one value per answered LLM call of a replay
    t_fleet0 = time.monotonic()     # set again when the agents' threads start
    horizon_s: float | None = None
    if fleet is not None and "horizon_ms" in fleet["scaling"]:
        horizon_s = float(fleet["scaling"]["horizon_ms"]) / 1000.0
    open_turns = 0
    unstarted_turns = 0
    lost_turns = 0  # E1: the calls of lost sessions that got no answer
    lost_rows: dict[str, dict[str, Any]] = {}  # E1: the failed row of each lost session

    def _horizon_t() -> float | None:
        """The horizon on time.monotonic(), or None when the fleet file has none."""
        return None if horizon_s is None else t_fleet0 + horizon_s

    def _pause(seconds: float) -> None:
        """Sleep `seconds`, at most to the horizon. Raises HorizonReached there."""
        t_end = _horizon_t()
        if t_end is None:
            if e1_on:
                _wait(seconds)
            elif seconds > 0:
                time.sleep(seconds)
            return
        _wait(max(0.0, min(seconds, t_end - time.monotonic())))
        if time.monotonic() >= t_end:
            raise HorizonReached()

    stop_run = threading.Event()  # E1: set when the runtime cannot run the cell

    def _wait(seconds: float) -> None:
        """Sleep `seconds`. In an E1 replay the wait ends at once, with RunStopped, when the run was stopped."""
        if not e1_on:
            time.sleep(seconds)
        elif stop_run.wait(max(0.0, seconds)):
            raise RunStopped("the run was stopped: the sandbox runtime cannot run the cell")

    def _run_replay_agent_to_horizon(prof: ReplayAgent) -> None:
        """_run_replay_agent, and the end of an agent that the horizon cut."""
        nonlocal open_turns, unstarted_turns, verified_ok, lost_turns
        progress: dict[str, Any] = {"answered": 0, "in_flight": 0, "state": None}
        try:
            _run_replay_agent(prof, progress)
        except SessionLost:
            # E1: the loss is counted and its rows are written. The agent ends
            # here, with no exception, and its sandbox is torn down.
            try:
                if uses_delta_runtime:
                    coord.destroy_agent(prof.agent_id)
                    pri_helper.set_agent_phase(prof.agent_id, PHASE_CLOSED)
                else:
                    pri_helper.set_agent_phase(prof.agent_id, PHASE_IDLE)
            except Exception as exc:
                # A teardown that fails after a loss (a guest that still runs its
                # command) does not end the cell: its text goes to the lost row.
                row = lost_rows.get(prof.agent_id)
                if row is not None:
                    row["error"] = sanitize_error(f"{row['error']}; teardown: {type(exc).__name__}: {exc}")
            with lock:
                if c8:
                    c8_lost[c8_server[prof.agent_id]] = c8_lost.get(c8_server[prof.agent_id], 0) + 1
                # The calls that the session got no answer for: the row's turn sum adds up with them.
                lost_turns += prof.turns - progress["answered"]
                if progress["state"] is not None:
                    tier_wakes[prof.tier].extend(progress["state"]["wakes"])
        except Exception as exc:
            t_end = _horizon_t()
            if not isinstance(exc, HorizonReached):
                # A call in flight at the horizon is open only if its answer was
                # not due yet: its send time plus the file's llm_ms is past the
                # horizon. An answer that was due and did not come is a failed
                # turn of a stalled or failed LLM side. A file that gives a call
                # no time cannot tell the two apart; such a call is open.
                due_t = progress.get("due_t")
                if not (progress["in_flight"] and t_end is not None and time.monotonic() >= t_end) or (
                    due_t is not None and due_t + HORIZON_SLACK_S < t_end
                ):
                    raise
            # Torn down as after the agent's last call.
            if uses_delta_runtime:
                coord.destroy_agent(prof.agent_id)
                pri_helper.set_agent_phase(prof.agent_id, PHASE_CLOSED)
            else:
                pri_helper.set_agent_phase(prof.agent_id, PHASE_IDLE)
            with lock:
                open_turns += progress["in_flight"]
                unstarted_turns += prof.turns - progress["answered"] - progress["in_flight"]
                if progress["state"] is not None:
                    tier_wakes[prof.tier].extend(progress["state"]["wakes"])
                    if progress["state"]["verified"]:
                        verified_ok += 1
    cpt = float(fleet["scaling"]["chars_per_token"]) if fleet is not None else 4.0

    def _tell_coord(moment: str, aid: str, *detail: str) -> None:
        """Tell the coordinator a moment of an agent's idle time.

        llm_submitted is the start of an LLM call. llm_answered is its end,
        told only when a tool command follows the answer in the file.
        agent_idle is the start of a pause of the fleet file: `pause` before a
        call, `end` after the agent's last step. These are the idle periods
        that the reaper gets through the sandbox's phase, so a sandbox mode
        that acts on idle time gets the same ones. A coordinator without the
        method is not told.
        """
        fn = getattr(coord, moment, None)
        if fn is not None:
            fn(aid, *detail)

    def _c8_call_row(aid: str, k: int, t_submit: float, rep: dict[str, Any], exc: BaseException | None,
                     prefix_chars: int, prompt_chars: int) -> None:
        """Test C: the row of calls.csv of one call that was sent, as the call ended."""
        now = time.monotonic()
        state = c8_call_state(rep, exc, now, _horizon_t())
        answered = state == "answered"
        if state != "failed":
            error = ""  # a cut at the horizon is no error
        elif exc is not None:
            error = sanitize_error(f"{type(exc).__name__}: {exc}")
        else:
            error = "no_usage"  # a whole answer with no usage chunk
        server = c8_server[aid]
        condition = c8[server]["condition"]
        row = {
            "agent_id": aid, "call": k, "server": server, "condition": "" if condition is None else condition,
            "submit_s": round(t_submit - t_run0, 4), "end_s": round(now - t_run0, 4),
            "ttft_ms": round((rep["first_token_t"] - t_submit) * 1000.0, 1) if "first_token_t" in rep else "",
            "state": state, "prefix_chars": prefix_chars, "prompt_chars": prompt_chars,
            # As the server gave them, for an answered call only. An absent field is "", never 0.
            "usage_prompt_tokens": rep.get("usage_prompt_tokens", "") if answered else "",
            "cached_tokens": rep.get("cached_tokens", "") if answered else "",
            "gen_tokens": int(rep.get("tokens", 0)), "error": error,
        }
        with lock:
            c8_calls.append(row)

    def _publish_idle(aid: str) -> None:
        pri_helper.set_agent_phase(aid, PHASE_IDLE)
        with coord._lock:
            coord._slots[aid].phase = PHASE_IDLE

    lost_counts: dict[str, int] = dict.fromkeys(LOST_CAUSES, 0)
    lost_before: dict[str, str] = {}  # agents whose warm-up wake failed: their cause
    c8_lost: dict[int, int] = {}       # test C: the lost sessions of each server
    c8_calls: list[dict[str, Any]] = []  # test C: the rows of calls.csv, without schema and run_id

    def _lose(prof: ReplayAgent, state: dict[str, Any], ctx: dict[str, Any], cause: str,
              steps_after: list[tuple[int, dict[str, Any]]]) -> None:
        """E1: the session is lost. Count it, and give each later tool step one row that did not run."""
        ctx["lost_cause"] = cause
        state["lost"] = cause
        with lock:
            lost_counts[cause] += 1
        t_end = _horizon_t()
        for k, step in steps_after:
            t_fixed = _fixed_time(step)
            t_now = time.monotonic()
            at = t_now if t_fixed is None else t_fixed
            if t_end is not None and at >= t_end:
                # No set-up runs a step at or after the horizon: a healthy
                # session stops there, so a lost one has no row for it either.
                continue
            later = _turn_ctx(prof.agent_id, k, at, 0.0)
            later.update(sched=t_fixed, idle_before_ms=step.get("idle_before_ms", ""), lost_cause=cause)
            _log_cmd(later, FIRST_OP_OF.get(step["tool"]["op"], "SLEEP"), at, at, 0, "session_lost")

    def _vm_rec(aid: str) -> Any:
        """The VM manager's record of the agent's sandbox, or None (the process runtime)."""
        return getattr(coord._slots.get(aid), "fc_rec", None)

    def _vm_before(aid: str) -> tuple[str, float, tuple[int, int, int, int] | None]:
        """What a step needs from before its wake: the VM's state, its last freeze and its counters."""
        rec = _vm_rec(aid)
        if rec is None:
            return "", 0.0, None
        state_name = str(getattr(rec.state, "value", rec.state))
        return state_name, float(rec.last_freeze_ts), _vm_counters(rec)

    def _wake_kind(aid: str, before: tuple[str, float, Any]) -> str:
        """hot, fork or thaw, from the state before the wake and the freezes since."""
        rec = _vm_rec(aid)
        state_name, freeze_ts, _ = before
        if rec is None or not state_name:
            return ""
        if state_name == "COLD":
            return "fork"
        if state_name in ("FROZEN", "ERROR") or float(rec.last_freeze_ts) != freeze_ts:
            # shortcut: a freeze that failed between the read and the wake leaves
            # last_freeze_ts as it was, so such a wake reads as hot. Upgrade when
            # the VM manager returns the kind of each wake.
            return "thaw"
        return "hot"

    def _restored_kb(aid: str, before: tuple[str, float, Any]) -> Any:
        """KiB that the step brought back: 4 KiB for each major fault of the VM
        process, plus what the pager read. A process that is new since `before`
        counts from 0. "" when no VM process can be read."""
        rec = _vm_rec(aid)
        if rec is None:
            return ""
        now = _vm_counters(rec)
        old = before[2]
        if now is None:
            return ""
        fc_pid, maj, pager_pid, read_b = now
        if old is not None and old[0] == fc_pid:
            maj -= old[1]
        if old is not None and old[2] == pager_pid:
            read_b -= old[3]
        return round(4 * max(0, maj) + max(0, read_b) / 1024.0, 1)

    def _fixed_time(step: dict[str, Any]) -> float | None:
        """The fixed time of a step's tool command on time.monotonic(), or None."""
        sched_ms = step.get("sched_ms")
        return None if sched_ms is None else t_fleet0 + float(sched_ms) / 1000.0

    def _timed_tool(call: dict[str, Any]) -> float | None:
        """The fixed time of a call's tool, or None when the call has no tool or no fixed time.

        The one test of "a tool with a fixed time": the top of a call and the
        answer before it both decide by it (the answer signal).
        """
        return _fixed_time(call) if call.get("tool") is not None else None

    def _replay_tool(
        prof: ReplayAgent, tool: dict[str, Any], est_prefill: int, call_idx: int,
        analyze_chars: int, state: dict[str, Any], step: dict[str, Any] | None = None,
        steps_after: list[tuple[int, dict[str, Any]]] | None = None,
    ) -> str:
        """The tool step of one call of a fleet file. Returns the tool's text for a `repo` prompt.

        In an E1 replay a failed wake or command is a counted result: the step's
        rows say so, the session is lost (SessionLost), and the cell goes on.
        """
        aid = prof.agent_id
        step = step or {}
        t_arrive = time.monotonic()
        pri_helper.set_agent_phase(aid, PHASE_ACTING, est_prefill_toks=est_prefill, expected_tool_s=None)
        ctx = _turn_ctx(aid, call_idx, t_arrive, 0.0)
        before: tuple[str, float, tuple[int, int, int, int] | None] | None = None
        if e1_on:
            ctx.update(sched=_fixed_time(step), idle_before_ms=step.get("idle_before_ms", ""))
            before = _vm_before(aid)
        try:
            slot, wms = coord.acquire_hot(aid, timeout_s=wake_limit_s)
        except Exception as exc:
            # A runtime that cannot run the cell ends the run: never a counted loss.
            if _is_unavailable(exc):
                stop_run.set()  # E1: the other agents' threads stop at their next wait
            if not e1_on or _is_unavailable(exc):
                raise
            cause = _wake_cause(exc, time.monotonic() - t_arrive, wake_limit_s)
            row = _log_cmd(ctx, "WAKE", t_arrive, time.monotonic(), 0, f"{cause}: {type(exc).__name__}: {exc}")
            if row is not None:
                lost_rows[aid] = row
            _lose(prof, state, ctx, cause, steps_after or [])
            raise SessionLost(cause) from exc
        t_hold0 = time.monotonic()
        state["wakes"].append(wms)
        ctx["wake_ms"] = wms
        if before is not None:
            ctx["wake_kind"] = _wake_kind(aid, before)
        op = tool["op"]
        text = ""
        lost = ""
        verify_bad = False
        try:
            if op in ("analyze",):
                an = _rpc(ctx, slot, {"op": "ANALYZE", "query": "", "max_chars": analyze_chars})
                if not an.get("ok"):
                    raise RuntimeError(f"ANALYZE failed: {an}")
                text = an["context_text"]
            elif op in ("patch_and_test", "patch_and_test+analyze"):
                t_lease0 = time.monotonic()
                coord.acquire_tool_burst_lease()
                ctx["lease_wait_ms"] = (time.monotonic() - t_lease0) * 1000.0
                try:
                    pt = _rpc(ctx, slot, {"op": "PATCH_AND_TEST", "turn_idx": call_idx})
                    if not pt.get("ok"):
                        raise RuntimeError(f"PATCH_AND_TEST failed: {pt}")
                    state["patches"] += 1
                    text = (
                        f"PYTEST_RC={pt['pytest_rc']}\n"
                        f"GIT_STATUS:\n{pt['git_status']}\n"
                        f"PYTEST_OUT:\n{pt['pytest_out']}\n"
                    )
                    if op == "patch_and_test+analyze":
                        an2 = _rpc(ctx, slot, {"op": "ANALYZE", "query": f"t{call_idx}", "max_chars": analyze_chars})
                        if an2.get("ok"):
                            text += "\n" + an2["context_text"][:analyze_chars]
                        elif e1_on:
                            # E1: every command that answers not ok loses its session.
                            raise RuntimeError(f"ANALYZE failed: {an2}")
                finally:
                    coord.release_tool_burst_lease()
            if state["verify_at"] == call_idx:
                # The harness's own check, not part of the file.
                vr = _rpc(ctx, slot, {"op": "VERIFY", "agent_id": aid, "expected_turns": state["patches"]})
                if not vr.get("ok"):
                    # The sandbox no longer holds every patch: a loss of state, not a slow command.
                    verify_bad = True
                    raise RuntimeError(f"VERIFY failed: {vr}")
                state["verified"] = True
            if tool.get("ms") is not None:
                # Hold the slot until `ms` after acquire_hot returned; never cut a longer operation.
                hold_left = t_hold0 + float(tool["ms"]) / 1000.0 - time.monotonic()
                if hold_left > 0:
                    _pause(hold_left)
                if op == "sleep":
                    # A sleep tool is one command: the whole hold.
                    _log_cmd(ctx, "SLEEP", t_hold0, time.monotonic(), 1, "")
        except Exception as exc:
            # E1: a command that failed or passed its limit is a counted result.
            # The horizon is no failure, and every error outside E1 ends the agent as before.
            if not e1_on or isinstance(exc, HorizonReached):
                raise
            if verify_bad:
                lost = "verify_failed"  # VERIFY answered not ok
            else:
                lost = "command_timeout" if _is_timeout(exc) else "command_failed"
            rows = [r for r in (command_log or []) if r.get("_ctx") is ctx]
            if rows and not rows[-1]["ok"]:
                rows[-1]["error"] = sanitize_error(f"{lost}: {rows[-1]['error'] or exc}")
                lost_rows[aid] = rows[-1]
            else:
                # The guest answered, but not ok: the answer is in the exception's text.
                now = time.monotonic()
                row = _log_cmd(ctx, FIRST_OP_OF.get(op, "SLEEP"), now, now, 0, f"{lost}: {exc}")
                if row is not None:
                    lost_rows[aid] = row
        finally:
            if before is not None:
                ctx["restored_kb"] = _restored_kb(aid, before)
            coord.release(aid, PHASE_THINKING)
        if lost:
            _lose(prof, state, ctx, lost, steps_after or [])
            raise SessionLost(lost)
        pri_helper.observe_tool_duration(aid, time.monotonic() - t_hold0)
        return text

    def _run_replay_agent(prof: ReplayAgent, progress: dict[str, Any] | None = None) -> None:
        nonlocal total_gen_toks, total_turns_done, verified_ok, max_prompt_chars_seen
        nonlocal usage_calls, usage_prompt_tokens, usage_completion_tokens
        aid = prof.agent_id
        spec = prof.spec
        calls = spec["calls"]
        repo_path = repos[prof.repo_idx]
        salt: str | None = salt_reg.derive_scoped(aid, repo_name=repo_path.name, scope=salt_scope)
        if salt_scope == "none":
            salt = None
        tool_idx = [k for k, c in enumerate(calls) if c.get("tool") is not None]
        if spec["end"].get("tool") is not None:
            tool_idx.append(len(calls))
        state: dict[str, Any] = {
            "wakes": [], "patches": 0, "verified": False,
            "verify_at": tool_idx[-1] if tool_idx else None,
        }
        pool = replay_pools.get(aid, "")  # built before the fleet's clock started
        pool_pos = 0

        def _pool_take(n: int) -> str:
            nonlocal pool_pos
            out: list[str] = []
            while n > 0 and pool:
                piece = pool[pool_pos: pool_pos + n]
                if not piece:
                    pool_pos = 0
                    continue
                out.append(piece)
                pool_pos += len(piece)
                n -= len(piece)
            return "".join(out)

        # Send lateness: `anchor` is the end of the step before, `owed_s` the file's pauses since.
        anchor, owed_s = t_fleet0, float(spec["arrival_ms"]) / 1000.0
        if progress is None:
            progress = {"answered": 0, "in_flight": 0}
        progress["state"] = state
        # E1: the tool steps of the agent, for the rows of a session that is lost.
        steps = [(k, c) for k, c in enumerate(calls) if c.get("tool") is not None]
        if spec["end"].get("tool") is not None:
            steps.append((len(calls), spec["end"]))
        if aid in lost_before:
            # Its warm-up wake failed: every tool step gets one row that did not run.
            ctx0 = _turn_ctx(aid, -1, time.monotonic(), 0.0)
            _lose(prof, state, ctx0, lost_before[aid], steps)
            raise SessionLost(lost_before[aid])
        _pause(float(spec["arrival_ms"]) / 1000.0)
        t_start = time.monotonic()
        prev_prompt = ""
        for k, c in enumerate(calls):
            new_toks = c["prompt_tokens"] - c["cached_tokens"]
            owed_s += float(c["gap_ms"]) / 1000.0
            t_fixed = _timed_tool(c)
            if k > 0 and t_fixed is not None:
                # E1, the answer signal. The answer of
                # the call before is acted on at the file's answer time T: the later
                # of the real answer (now) and the tool's fixed time less gap_ms.
                # Before T nothing is sent, and the phase stays THINKING.
                _pause(max(0.0, t_fixed - float(c["gap_ms"]) / 1000.0 - time.monotonic()))
                if tool_follows_answer(c):
                    # The answer asked for this tool: every set-up is told so now.
                    _tell_coord("llm_answered", aid)
                    pri_helper.set_agent_phase(aid, PHASE_ACTING, est_prefill_toks=new_toks, expected_tool_s=None)
                    with coord._lock:
                        coord._slots[aid].phase = PHASE_ACTING
                else:
                    # A user turn or a pause of the idle bound or more: the answer
                    # held no tool call, so the sandbox is idle and told as such.
                    _publish_idle(aid)
                    _tell_coord("agent_idle", aid, "pause")
            elif c["gap_ms"] > 0 or (t_fixed is not None and t_fixed > time.monotonic()):
                # A pause before the call: the file's gap_ms, or (E1) a fixed time of
                # the first call's tool that lies ahead, as for the tool of `end`.
                _publish_idle(aid)
                _tell_coord("agent_idle", aid, "pause")
            if t_fixed is None:
                _pause(float(c["gap_ms"]) / 1000.0)  # also with no pause: no step starts at the horizon
            else:
                # E1: the tool command is offered at its fixed time, in place of the pause.
                _pause(max(0.0, t_fixed - time.monotonic()))
            target = int(c["prompt_tokens"] * cpt)
            new_chars = max(0, target - int(c["cached_tokens"] * cpt))
            tool_text = ""
            if c.get("tool") is not None:
                # shortcut: ANALYZE asks for the call's new characters, at most the
                # daemon's default of 8000, so a `repo` call 0 keeps its dossier as at
                # df43d56. Upgrade if a trace needs tool output above 8000 characters.
                analyze_chars = max(512, min(new_chars, 8000))
                tool_text = _replay_tool(
                    prof, c["tool"], new_toks, k, analyze_chars, state,
                    step=c, steps_after=[s for s in steps if s[0] > k],
                )
                anchor, owed_s = time.monotonic(), 0.0
            owed_s += float(c["gap_after_tool_ms"]) / 1000.0
            if c["gap_after_tool_ms"] > 0:
                pri_helper.set_agent_phase(aid, PHASE_IDLE)
                if c.get("tool") is not None:
                    # The sandbox is idle from its tool's end: the VM manager has it
                    # in the thinking phase from there. The pause is told as such.
                    _tell_coord("agent_idle", aid, "tool")
            _pause(float(c["gap_after_tool_ms"]) / 1000.0)

            # Build the prompt.
            prefix = prev_prompt[: int(c["cached_tokens"] * cpt)]
            if spec["prompt_content"] == "filler":
                prompt = prefix + _filler_text(wseed, aid, k, target - len(prefix))
            else:
                addition = (
                    f"\n# --- AGENT={aid} TURN={k}/{len(calls)} ({prof.tier}) ---\n"
                    f"{tool_text}\n# Analysis & next patch:\n"
                )
                if not prefix:
                    body = _pool_take(max(0, target - len(addition))) + addition
                else:
                    body = prefix + addition
                if len(body) < target:
                    body += _pool_take(target - len(body))
                prompt = body[:target]
            prev_prompt = prompt

            pri_helper.set_agent_phase(aid, PHASE_THINKING, est_prefill_toks=new_toks)
            if e1_on:
                # E1: the VM manager is told THINKING at the submit too, as the phase
                # table is, so that both readers of the phase agree while the
                # request runs and up to the file's answer time. A real runtime knows
                # that a request is in flight. A plain replay stays as it was.
                with coord._lock:
                    coord._slots[aid].phase = PHASE_THINKING
            pri: int | None = None
            if cell.sched != "fcfs":
                # One stamp for each request, by the cell's key.
                pri = pri_helper.compute_priority(aid, new_toks, warm_in_cpu_kv=(k > 0))
            _pause(0.0)
            progress["in_flight"] = 1
            # The coordinator is told first: what it makes the agent wait for
            # (a read-back that is still in flight) sends the call late.
            _tell_coord("llm_submitted", aid)
            late_ms = (time.monotonic() - anchor - owed_s) * 1000.0
            # Test C: no answer is due by the file's llm_ms. The trace's time is not the time of
            # this host's server, so a call open at the horizon is open, never failed.
            progress["due_t"] = (
                time.monotonic() + float(c["llm_ms"]) / 1000.0
                if isinstance(c.get("llm_ms"), (int, float)) and not c8 else None
            )
            service_s, served_toks = 0.0, 0
            # E1: the agent's server, and the gate only for a request to the real one.
            real = aid in real_ids
            t_submit = time.monotonic()
            req_row: dict[str, Any] | None = None
            if request_log is not None and e1.request_log:
                req_row = {
                    "agent_id": aid, "call": k, "server": "real" if real else "standin",
                    "submit_s": round(t_submit - t_run0, 4), "ttft_ms": "", "end_s": "",
                    "prompt_tokens": c["prompt_tokens"], "new_tokens": new_toks, "gen_tokens": "",
                    "ok": 0, "error": "",
                }
                with lock:
                    request_log.append(req_row)
            # Test C: the call goes to the session's server, and reports what it got as it runs.
            call_url = c8[c8_server[aid]]["base_url"] if c8 else (base_url if real else e1.standin_url)
            c8_report: dict[str, Any] | None = {} if c8 else None
            c8_error: BaseException | None = None
            try:
                ttft_ms, total_ms, gen_toks, usage = stream_completion_with_usage(
                    deadline=_horizon_t(),
                    base_url=call_url,
                    model=model,
                    prompt=prompt,
                    max_tokens=int(c["output_tokens"]),
                    priority=pri,
                    cache_salt=salt,
                    agent_id=aid,
                    io_gate=io_gate if real else None,
                    **({} if c8_report is None else {"report": c8_report}),
                )
                if req_row is not None:
                    # The client returns its total time in place of a first token
                    # that never came; with no token the row has none.
                    req_row.update(
                        ttft_ms=round(ttft_ms, 1) if gen_toks > 0 else "",
                        gen_tokens=gen_toks, ok=1 if gen_toks > 0 else 0,
                        error="" if gen_toks > 0 else "no token",
                    )
                service_s, served_toks = (total_ms - ttft_ms) / 1000.0, gen_toks
                anchor, owed_s = time.monotonic(), 0.0
                progress["in_flight"] = 0
                # The answer is told exactly when a tool command follows it in the
                # file: the tool of the next call, with or without a pause before
                # it, or the tool at the agent's end. An agent-aware mode starts
                # the sandbox's read-back there, so that the command finds it
                # under way. With no tool next, nothing uses the sandbox: it stays
                # idle, and the next call is not sent late by a read-back.
                nxt = calls[k + 1] if k + 1 < len(calls) else spec["end"]
                # E1: for a next call whose tool has a fixed time, the answer is told
                # at the file's answer time, at the top of that call (the answer signal).
                at_file_time = k + 1 < len(calls) and _timed_tool(nxt) is not None
                if nxt.get("tool") is not None and not at_file_time:
                    _tell_coord("llm_answered", aid)
                require_answer(aid, k, gen_toks)
                progress["answered"] += 1
            except BaseException as exc:
                c8_error = exc
                if req_row is not None:
                    req_row["error"] = sanitize_error(f"{type(exc).__name__}: {exc}")
                raise
            finally:
                if req_row is not None:
                    req_row["end_s"] = round(time.monotonic() - t_run0, 4)
                if c8_report is not None:
                    _c8_call_row(aid, k, t_submit, c8_report, c8_error, len(prefix), len(prompt))
                # The attained and vtc keys count each request that ended: the time from
                # its first token to its last, and its tokens. A request that ended in a
                # time limit or an error is reported too, with what it got: without the
                # report the vtc key would hold the agent as waiting for the rest of the run.
                pri_helper.observe_service(aid, service_s, output_tokens=served_toks)
            if real:
                # The queue-wait average that the phase table and the priority key
                # read is the real server's: a stand-in's answer time is the trace's.
                pri_helper.observe_ttft(aid, ttft_ms / 1000.0)
            with lock:
                send_late_ms.append(late_ms)
                if real:
                    # Only requests to the real server count in the first-token lists.
                    tier_ttfts[prof.tier].append(ttft_ms)
                    tier_engine_ttfts[prof.tier].append(ttft_ms)
                total_gen_toks += gen_toks
                total_turns_done += 1
                if usage:
                    usage_calls += 1
                    usage_prompt_tokens += usage.get("prompt_tokens", 0)
                    usage_completion_tokens += usage.get("completion_tokens", 0)
                if len(prompt) > max_prompt_chars_seen:
                    max_prompt_chars_seen = len(prompt)
                if prof.tier == "complex" and real:
                    if k == 0:
                        complex_turn0_user_ttfts.append(ttft_ms)
                        complex_turn0_engine_ttfts.append(ttft_ms)
                    else:
                        complex_warm_user_ttfts.append(ttft_ms)
                        complex_warm_engine_ttfts.append(ttft_ms)

        end = spec["end"]
        if end.get("tool") is not None:
            t_fixed = _fixed_time(end)
            if t_fixed is not None and t_fixed > time.monotonic():
                # E1: the pause before the tool of `end` is in its fixed time. It is an
                # idle time of the sandbox, told as the pause before a call's tool is.
                _publish_idle(aid)
                _tell_coord("agent_idle", aid, "pause")
            _pause(0.0 if t_fixed is None else max(0.0, t_fixed - time.monotonic()))
            _replay_tool(prof, end["tool"], 0, len(calls), 512, state, step=end, steps_after=[])
        # With a fixed time on the tool of `end`, the pause before that tool was
        # taken in the wait for it: only the rest of end.gap_ms is left.
        end_gap_ms = end_pause_after_ms(spec)
        if end_gap_ms > 0:
            _publish_idle(aid)
            _tell_coord("agent_idle", aid, "end")
            _pause(end_gap_ms / 1000.0)
        if uses_delta_runtime:
            coord.destroy_agent(aid)
            pri_helper.set_agent_phase(aid, PHASE_CLOSED)
        else:
            pri_helper.set_agent_phase(aid, PHASE_IDLE)
        with lock:
            tier_wakes[prof.tier].extend(state["wakes"])
            if state["verified"]:
                verified_ok += 1
            tier_done_s[prof.tier].append(time.monotonic() - t_start)

    def _run_agent(prof: MessyAgentProfile) -> None:
        nonlocal total_gen_toks, total_turns_done, verified_ok, max_prompt_chars_seen, idle_slot_releases
        aid = prof.agent_id
        qos = agent_qos.get(aid, QOS_NORMAL)
        repo_path = repos[prof.repo_idx]
        dossier_rng = agent_rng(wseed, aid)
        salt: str | None = salt_reg.derive_scoped(aid, repo_name=repo_path.name, scope=salt_scope)
        if salt_scope == "none":
            salt = None  # no cache_salt: agents may share prefix blocks

        time.sleep(prof.arrival_delay_s)
        t_start = time.monotonic()

        # Build authentic unique starting context (2k simple -> 11k complex!)
        # TRUE CONCURRENT DENSITY: ALL N agents enter and run concurrently — ZERO artificial cap!
        history = _build_unique_repo_dossier(repo_path, aid, prof.init_context_chars, dossier_rng)

        for t in range(prof.turns):
            # 1. ACTING: real repo AST analysis or real patch + pytest (uses observed tool EWMA, never tier!)
            t_arrive = time.monotonic()
            pri_helper.set_agent_phase(
                aid,
                PHASE_ACTING,
                est_prefill_toks=max(512, prof.delta_chars_per_turn // 4),
                expected_tool_s=None,
                **({"qos_class": qos} if qos != QOS_NORMAL else {}),
            )
            slot, wms = coord.acquire_hot(
                aid,
                timeout_s=wake_limit_s,
            )
            t_tool0 = time.monotonic()
            ctx = _turn_ctx(aid, t, t_arrive, wms)
            try:
                if t == 0:
                    an = _rpc(
                        ctx,
                        slot,
                        {"op": "ANALYZE", "query": "", "max_chars": prof.delta_chars_per_turn},
                    )
                    if not an.get("ok"):
                        raise RuntimeError(f"ANALYZE failed: {an}")
                    tool_text = an["context_text"]
                else:
                    coord.acquire_tool_burst_lease()
                    try:
                        pt = _rpc(ctx, slot, {"op": "PATCH_AND_TEST", "turn_idx": t})
                        if not pt.get("ok"):
                            raise RuntimeError(f"PATCH_AND_TEST failed: {pt}")
                        tool_text = (
                            f"PYTEST_RC={pt['pytest_rc']}\n"
                            f"GIT_STATUS:\n{pt['git_status']}\n"
                            f"PYTEST_OUT:\n{pt['pytest_out']}\n"
                        )
                        # Complex agents also query additional repository files each turn -> real KV expansion!
                        if prof.extra_pytest_passes > 1:
                            an2 = _rpc(
                                ctx,
                                slot,
                                {"op": "ANALYZE", "query": f"t{t}", "max_chars": prof.delta_chars_per_turn},
                            )
                            if an2.get("ok"):
                                tool_text += "\n" + an2["context_text"][: prof.delta_chars_per_turn]
                    finally:
                        coord.release_tool_burst_lease()
                if t == prof.turns - 1:
                    vr = _rpc(
                        ctx,
                        slot,
                        {"op": "VERIFY", "agent_id": aid, "expected_turns": prof.turns - 1},
                    )
                    if not vr.get("ok"):
                        raise RuntimeError(f"VERIFY failed: {vr}")
                    with lock:
                        verified_ok += 1
            finally:
                coord.release(aid, PHASE_THINKING)
            tool_ms = (time.monotonic() - t_tool0) * 1000.0
            pri_helper.observe_tool_duration(aid, tool_ms / 1000.0)

            # 2. THINKING: Expand prompt monotonically so every turn t>=1 tests real KV prefix hit + expansion!
            turn_addition = f"\n# --- AGENT={aid} TURN={t}/{prof.turns} ({prof.tier}) ---\n{tool_text[: prof.delta_chars_per_turn]}\n# Analysis & next patch:\n"
            if len(history) + len(turn_addition) <= prof.max_prompt_chars:
                history += turn_addition
            else:
                room = max(512, prof.max_prompt_chars - len(history))
                if room > 600:
                    history += turn_addition[:room]

            est_new_toks = max(256, (len(history) if t == 0 else len(turn_addition)) // 4)
            t_think0 = time.monotonic()
            pri_helper.set_agent_phase(
                aid,
                PHASE_THINKING,
                est_prefill_toks=est_new_toks,
                **({"qos_class": qos} if qos != QOS_NORMAL else {}),
            )
            pri: int | None = None
            if cell.sched != "fcfs":
                # One stamp for each request, by the cell's key. srpf is the
                # new-token count with no time anchor, so it can starve.
                pri_kw: dict[str, Any] = {}
                if qos != QOS_NORMAL:
                    pri_kw["qos_class"] = qos
                if pacing_gate is not None:
                    pri_kw["now_ts"] = t_think0
                pri = pri_helper.compute_priority(aid, est_new_toks, warm_in_cpu_kv=(t > 0), **pri_kw)

            # In elastic Tier-2 DRAM mode, skip NVMeIOGate unless --use-nvme-io-gate is set
            # (avoids 15ms sleep overhead on pure GPU/Tier-2 DRAM turns). In non-elastic runs,
            # obey cell.io_gate (--io-gate / --no-io-gate) unless use_nvme_io_gate overrides it.
            if use_nvme_io_gate is not None:
                turn_io_gate = io_gate if use_nvme_io_gate else None
            elif elastic_total_ram_mb > 0:
                turn_io_gate = None
            else:
                turn_io_gate = io_gate

            gate_wait_ms = 0.0
            service_s, served_toks = 0.0, 0
            try:
                if pacing_gate is not None:
                    with pacing_gate.acquire(
                        agent_id=aid,
                        qos_class=qos,
                        warm_in_cpu_kv=(t > 0),
                        priority=pri if pri is not None else 0,
                    ) as gw_ms:
                        gate_wait_ms = gw_ms
                        eff_pri = (
                            pri_helper.compute_priority(
                                aid,
                                est_new_toks,
                                warm_in_cpu_kv=(t > 0),
                                wait_elapsed_s=gw_ms / 1000.0,
                                now_ts=t_think0,
                                qos_class=qos,
                            )
                            if cell.sched != "fcfs"
                            else None
                        )
                        engine_ttft_ms, total_ms, gen_toks = stream_vllm_completion(
                            base_url=base_url,
                            model=model,
                            prompt=history,
                            max_tokens=prof.max_output_tokens,
                            priority=eff_pri,
                            cache_salt=salt,
                            agent_id=aid,
                            io_gate=turn_io_gate,
                        )
                    user_ttft_ms = gate_wait_ms + engine_ttft_ms
                else:
                    engine_ttft_ms, total_ms, gen_toks = stream_vllm_completion(
                        base_url=base_url,
                        model=model,
                        prompt=history,
                        max_tokens=prof.max_output_tokens,
                        priority=pri,
                        cache_salt=salt,
                        agent_id=aid,
                        io_gate=turn_io_gate,
                    )
                    user_ttft_ms = engine_ttft_ms
                service_s, served_toks = (total_ms - engine_ttft_ms) / 1000.0, gen_toks
                require_answer(aid, t, gen_toks)
            finally:
                # Each request that ended is reported to the key, also one that ended in
                # a time limit or an error (see the replay loop).
                pri_helper.observe_service(aid, service_s, output_tokens=served_toks)
            if elastic_metrics_on:
                pri_helper.observe_ttft(aid, engine_ttft_ms / 1000.0, prompt_tokens=est_new_toks)
            else:
                pri_helper.observe_ttft(aid, engine_ttft_ms / 1000.0)

            with lock:
                tier_ttfts[prof.tier].append(user_ttft_ms)
                tier_engine_ttfts[prof.tier].append(engine_ttft_ms)
                qos_ttfts[qos].append(user_ttft_ms)
                qos_engine_ttfts[qos].append(engine_ttft_ms)
                if pacing_gate is not None:
                    gate_waits.append(gate_wait_ms)
                tier_wakes[prof.tier].append(wms)
                total_gen_toks += gen_toks
                total_turns_done += 1
                if len(history) > max_prompt_chars_seen:
                    max_prompt_chars_seen = len(history)
                if prof.tier == "complex":
                    if t == 0:
                        complex_turn0_user_ttfts.append(user_ttft_ms)
                        complex_turn0_engine_ttfts.append(engine_ttft_ms)
                    else:
                        complex_warm_user_ttfts.append(user_ttft_ms)
                        complex_warm_engine_ttfts.append(engine_ttft_ms)

            # 3. IDLE: Real pause between turns (sandbox eligible for zero-swap NVMe freeze!)
            if t < prof.turns - 1 and prof.idle_pause_s > 0:
                pri_helper.set_agent_phase(aid, PHASE_IDLE)
                with coord._lock:
                    coord._slots[aid].phase = PHASE_IDLE
                time.sleep(prof.idle_pause_s)

        # Identical sandbox teardown on BOTH delta_lru_fcfs control and coloc_v24 so 100% of
        # measured difference is PURE SCHEDULER IMPACT!
        if uses_delta_runtime:
            coord.destroy_agent(aid)
            pri_helper.set_agent_phase(aid, PHASE_CLOSED)
        else:
            pri_helper.set_agent_phase(aid, PHASE_IDLE)
        with lock:
            tier_done_s[prof.tier].append(time.monotonic() - t_start)

    settle: dict[str, Any] = {}

    def _warm_one(prof: ReplayAgent) -> None:
        """E1 warm-up: the agent's first wake and the guest's first answer, then idle."""
        aid = prof.agent_id
        t_wake0 = time.monotonic()
        try:
            coord.acquire_hot(aid, timeout_s=wake_limit_s)
        except Exception as exc:
            if _is_unavailable(exc):
                raise  # the host or the guest image cannot run the cell: no row
            cause = _wake_cause(exc, time.monotonic() - t_wake0, wake_limit_s)
            # One WAKE row with turn -1, as a failed wake of a step has one.
            ctx = _turn_ctx(aid, -1, t_wake0, 0.0)
            ctx["lost_cause"] = cause
            row = _log_cmd(ctx, "WAKE", t_wake0, time.monotonic(), 0, f"{cause}: {type(exc).__name__}: {exc}")
            with lock:
                lost_before[aid] = cause
                if row is not None:
                    lost_rows[aid] = row
            return
        coord.release(aid, PHASE_IDLE)
        pri_helper.set_agent_phase(aid, PHASE_IDLE)
        # The idle signal that the agent-aware swap modes act on: at t0 a warmed
        # VM is idle for every set-up, as CoPack's reaper has it by its phase.
        _tell_coord("agent_idle", aid, "pause")

    def _settle_fleet() -> None:
        """E1 t0: every agent woken once, then no park in flight, or the cap."""
        parks = getattr(getattr(coord, "_fc", None), "parks_in_flight", None)
        if parks is None:
            raise RuntimeError(
                "--settle-cap-s: the sandbox runtime has no parks_in_flight(); the fleet was not started"
            )
        t_first = time.monotonic()
        cap_t = t_first + float(e1.settle_cap_s or 0.0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=WARMUP_WORKERS) as warm_pool:
            list(warm_pool.map(_warm_one, profiles))
        quiet, left, capped = 0, int(parks()), 0
        while True:
            quiet = quiet + 1 if left == 0 else 0
            if quiet >= SETTLE_QUIET_POLLS:
                break
            if time.monotonic() >= cap_t:
                capped = 1
                break
            time.sleep(SETTLE_POLL_S)
            left = int(parks())
        settle.update(settle_s=round(time.monotonic() - t_first, 2), settle_capped=capped,
                      settle_parks_left=left)

    # The session threads that ended with an error, by the session's server (the E1 row's two counts).
    session_errors = {"standin": 0, "real": 0}
    try:
        if e1.settle_cap_s is not None:
            _settle_fleet()
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(total_n, MAX_FLEET_THREADS)) as pool:
            agent_fn = _run_agent if fleet is None else _run_replay_agent_to_horizon
            t_fleet0 = time.monotonic()
            # E1: the same t0 on CLOCK_MONOTONIC in ns, for the row (t0_mono_ms).
            t_fleet0_ns = time.monotonic_ns() if e1_on else 0
            futs = [pool.submit(agent_fn, p) for p in profiles]
            agent_of = {f: p.agent_id for f, p in zip(futs, profiles)}
            unavailable: BaseException | None = None
            for f in concurrent.futures.as_completed(futs):
                try:
                    f.result()
                except Exception as exc:
                    if unavailable is None and _is_unavailable(exc):
                        unavailable = exc
                    with lock:
                        errors.append(str(exc)[:160])
                        error_causes.append(error_cause(exc))
                        # A session whose thread ended with an error. A session that the set-up lost, and
                        # one that the horizon cut, end with none: this is never a counted loss.
                        session_errors["real" if agent_of[f] in real_ids else "standin"] += 1
        if unavailable is not None:
            # The host or the guest image cannot run this cell: the run ends with no row.
            raise unavailable

        elapsed_s = time.monotonic() - t_run0
        if c8:
            # Test C: the last samples, then each server's second read of /metrics, after the last call was closed.
            c8_stop.set()
            if c8_thread is not None:
                c8_thread.join(timeout=2.0 * C8_METRICS_TIMEOUT_S * len(c8))
            for s in c8:
                t_read = time.monotonic()
                c8_reads[s["server"]].update(end=scrape_c8_metrics(s["base_url"], C8_METRIC_LINES),
                                             end_s=round(t_read - t_run0, 2))
            if c8_out is not None:
                planned: dict[int, int] = {}
                for p in profiles:
                    planned[c8_server[p.agent_id]] = planned.get(c8_server[p.agent_id], 0) + p.turns
                with lock:
                    c8_out.update(
                        calls=sorted(c8_calls, key=lambda r: (r["submit_s"], r["agent_id"], r["call"])),
                        samples=sorted(c8_samples, key=lambda r: (r["sample_s"], r["server"])),
                        reads=c8_reads, lost=dict(c8_lost), planned=planned, servers=c8,
                    )
        tuner_stop.set()
        tuner_thread.join(timeout=2.0)
        if elastic_orch is not None:
            elastic_orch.stop()
            if elastic_trace_csv:
                elastic_orch.export_trace_csv(elastic_trace_csv)
        gpu_stats = gpu_sampler.stop_and_summarize()
        cg = coord.cgroup.snapshot()
        r1, w1 = get_block_rw_bytes(block_dev)
        kv1 = _kv_read()
        gate_stats = io_gate.stats() if io_gate is not None else {"total_yields": 0}

        dq = max(1.0, kv1["prefix_queries"] - kv0["prefix_queries"])
        dh = max(0.0, kv1["prefix_hits"] - kv0["prefix_hits"])
        deq = max(1.0, kv1["ext_queries"] - kv0["ext_queries"])
        deh = max(0.0, kv1["ext_hits"] - kv0["ext_hits"])

        all_ttfts = [x for v in tier_ttfts.values() for x in v]
        all_engine_ttfts = [x for v in tier_engine_ttfts.values() for x in v]
        all_wakes = [x for v in tier_wakes.values() for x in v]
        c_cold_eng = percentile(complex_turn0_engine_ttfts, 50)
        c_warm_eng = percentile(complex_warm_engine_ttfts, 50)
        c_cold_usr = percentile(complex_turn0_user_ttfts, 50)
        c_warm_usr = percentile(complex_warm_user_ttfts, 50)
        try:
            git_sha = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(Path(__file__).resolve().parents[2]),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            ).strip()
        except Exception:
            git_sha = "unknown"

        # The coordinator's own columns, read again now for their values (the
        # names were read before the server started). The coordinator owns them.
        coordinator_cols: dict[str, Any] = {}
        for source in COORDINATOR_COLUMN_SOURCES:
            try:
                coordinator_cols.update(dict(getattr(coord, source, dict)()))
            except Exception as exc:
                # The fleet has finished. Its row must not be lost to a fault in
                # the coordinator: the columns stay empty and the row says so.
                errors.append(f"{source}() failed: {type(exc).__name__}")
                error_causes.append("harness_error")
        # E1: two more facts of the VM runtime, read under the same guard. A
        # value that could not be read stays "" and the row says so.
        guest_pad: Any = ""
        park_list: list[dict[str, Any]] | None = None
        vm_runtime = getattr(coord, "_fc", None) if e1_on else None
        if vm_runtime is not None:
            try:
                # The guest's padding as the VM runtime records it (its cell_extra entry
                # guest_pad, which it has only when another padding was asked for).
                guest_pad = str(vm_runtime.cell_extra().get("guest_pad", "shared"))
            except Exception as exc:
                errors.append(f"cell_extra() failed: {type(exc).__name__}")
                error_causes.append("harness_error")
            # One entry for each park that ended a real VM, in every sandbox mode
            # (the runtime's park_records()). The caller writes them beside commands.csv.
            parks_fn = getattr(vm_runtime, "park_records", None)
            if parks_fn is not None:
                try:
                    park_list = list(parks_fn())
                except Exception as exc:
                    errors.append(f"park_records() failed: {type(exc).__name__}")
                    error_causes.append("harness_error")
        oom_kills = cg.oom_kill_events
        if oom_kills > 0:
            end_cause = "oom_kill"
        elif error_causes:
            end_cause = min(error_causes, key=END_CAUSES.index)
        else:
            end_cause = "target_reached"
        replay_cols: dict[str, Any] = {}
        if fleet is not None:
            replay_cols = {
                "mix_trace": sum(1 for p in profiles if p.tier not in ("simple", "medium", "complex", "sleeper")),
                "usage_calls": usage_calls,
                "usage_prompt_tokens": usage_prompt_tokens,
                "usage_completion_tokens": usage_completion_tokens,
                "send_late_p50_ms": round(percentile(send_late_ms, 50), 1),
                "send_late_p99_ms": round(percentile(send_late_ms, 99), 1),
                "send_late_max_ms": round(max(send_late_ms, default=0.0), 1),
            }
            if horizon_s is not None:
                replay_cols.update(
                    horizon_ms=fleet["scaling"]["horizon_ms"],
                    open_turns=open_turns,
                    unstarted_turns=unstarted_turns,
                )
        if e1_on:
            # The E1 columns of each command row, read now from its step's context.
            failed = 0
            for r in command_log or []:
                r.update(_e1_values(r.pop("_ctx")))
                failed += 0 if r["ok"] else 1
            # Each timeout loses its session, so the two counts are those of the causes.
            replay_cols.update(
                lost_sessions=sum(lost_counts.values()),
                failed_commands=failed,
                wake_timeouts=lost_counts["wake_timeout"],
                command_timeouts=lost_counts["command_timeout"],
                lost_by_cause=" ".join(f"{c}={lost_counts[c]}" for c in LOST_CAUSES),
                settle_s=settle.get("settle_s", ""),
                settle_capped=settle.get("settle_capped", ""),
                settle_parks_left=settle.get("settle_parks_left", ""),
                lost_turns=lost_turns,
                run_start_mono_ms=mono_ms(t_run0_ns),
                park_records="" if park_list is None else len(park_list),
                guest_pad=guest_pad,
                nofile_soft=nofile_soft,
                nofile_hard=nofile_hard,
                t0_mono_ms=mono_ms(t_fleet0_ns),
                verify_failed=lost_counts["verify_failed"],
                # Whether the collector of KV files ran in this cell (--kv-gc, or the cell's own rule).
                kv_gc_on=int(kv_gc is not None),
                # The sessions whose thread ended with an error that is not a counted loss: the LLM side
                # failed or stalled, or the harness did. Their later steps have no row. By the session's
                # server, because the end cause names one cause only, and an OOM kill comes first in it.
                session_errors_standin=session_errors["standin"],
                session_errors_real=session_errors["real"],
            )
            if park_list and park_log is not None:
                park_log.extend(park_list)
        elastic_cols: dict[str, Any] = {}
        if elastic_metrics_on:
            elastic_cols = {
                "git_sha": git_sha,
                "arrival_rate_per_s": arrival_rate_per_s,
                "engine_ttft_p50_ms": round(percentile(all_engine_ttfts, 50), 1),
                "engine_ttft_p95_ms": round(percentile(all_engine_ttfts, 95), 1),
                "complex_user_cold_t0_p50_ms": round(c_cold_usr, 1),
                "complex_user_warm_p50_ms": round(c_warm_usr, 1),
                "tier2_dram_chunk_hits": int(max(0.0, kv1.get("tier2_dram_hits", 0.0) - kv0.get("tier2_dram_hits", 0.0))),
                "tier2_dram_read_gb": round(
                    max(0.0, kv1.get("tier2_dram_read_bytes", 0.0) - kv0.get("tier2_dram_read_bytes", 0.0)) / (1024**3),
                    2,
                ),
                "tier3_fs_chunk_hits": int(max(0.0, kv1.get("tier3_fs_hits", 0.0) - kv0.get("tier3_fs_hits", 0.0))),
                "tier3_fs_read_gb": round(
                    max(0.0, kv1.get("tier3_fs_read_bytes", 0.0) - kv0.get("tier3_fs_read_bytes", 0.0)) / (1024**3),
                    2,
                ),
                "sb_effective_end_mb": round(float(getattr(cg, "effective_working_mb", 0.0)), 1),
                "sb_anon_end_mb": round(float(getattr(cg, "anon_bytes", 0)) / (1024.0 * 1024.0), 1),
                "sb_file_end_mb": round(float(getattr(cg, "file_bytes", 0)) / (1024.0 * 1024.0), 1),
                "sb_inactive_file_end_mb": round(float(getattr(cg, "inactive_file_bytes", 0)) / (1024.0 * 1024.0), 1),
                "elastic_shifts_to_kv": elastic_orch.shifts_to_kv if elastic_orch else 0,
                "elastic_shifts_to_sb": elastic_orch.shifts_to_sandbox if elastic_orch else 0,
                "elastic_sb_cap_min_mb": elastic_orch.summary()["sb_cap_min_mb"] if elastic_orch else sandbox_ram_mb,
                "elastic_sb_cap_max_mb": elastic_orch.summary()["sb_cap_max_mb"] if elastic_orch else sandbox_ram_mb,
                "elastic_kv_target_max_mb": elastic_orch.summary()["kv_target_max_mb"] if elastic_orch else 0.0,
                "elastic_kv_used_peak_mb": elastic_orch.summary()["kv_used_peak_mb"] if elastic_orch else 0.0,
                "high_qos_ttft_p50_ms": round(percentile(qos_ttfts[QOS_HIGH], 50), 1),
                "high_qos_ttft_p95_ms": round(percentile(qos_ttfts[QOS_HIGH], 95), 1),
                "normal_ttft_p95_ms": round(percentile(qos_ttfts[QOS_NORMAL], 95), 1),
                "batch_ttft_p95_ms": round(percentile(qos_ttfts[QOS_BATCH], 95), 1),
                "gate_wait_p50_ms": round(percentile(gate_waits, 50), 1),
                "gate_wait_p95_ms": round(percentile(gate_waits, 95), 1),
            }
        return {
            "mode": mode,
            "n_agents": total_n,
            "seed": seed,
            "mix_simple": tier_counts["simple"],
            "mix_medium": tier_counts["medium"],
            "mix_complex": tier_counts["complex"],
            "mix_sleeper": tier_counts["sleeper"],
            "completed_turns": total_turns_done,
            "nominal_sb_gb": nominal_sb_gb,
            "makespan_s": round(elapsed_s, 2),
            "turns_per_min": round(total_turns_done / max(0.01, elapsed_s / 60.0), 1),
            "gen_toks_per_s": round(total_gen_toks / max(0.1, elapsed_s), 1),
            # Overall & per-tier latency (user_ttft = gate_wait + engine_ttft; speedup STRICTLY on engine_ttft!)
            "ttft_p50_ms": round(percentile(all_ttfts, 50), 1),
            "ttft_p95_ms": round(percentile(all_ttfts, 95), 1),
            "simple_ttft_p95_ms": round(percentile(tier_ttfts["simple"], 95), 1),
            "medium_ttft_p95_ms": round(percentile(tier_ttfts["medium"], 95), 1),
            "complex_ttft_p95_ms": round(percentile(tier_ttfts["complex"], 95), 1),
            "complex_cold_t0_p50_ms": round(c_cold_eng, 1),
            "complex_warm_p50_ms": round(c_warm_eng, 1),
            "complex_kv_speedup_x": round(c_cold_eng / max(1.0, c_warm_eng), 2) if c_warm_eng > 0 else 0.0,
            "max_ctx_est_toks": max_prompt_chars_seen // 4,
            # Ground-truth vLLM Prometheus KV cache hit verification!
            "vllm_gpu_kv_hit_pct": round(100.0 * dh / dq, 1),
            "vllm_offload_kv_hit_pct": round(100.0 * deh / deq, 1),
            "vllm_total_kv_hit_pct": round(100.0 * (dh + deh) / dq, 1),
            "vllm_kv_tokens_reused_m": round((dh + deh) / 1e6, 2),
            "vllm_gpu_kv_peak_pct": round(max(kv_usage_samples), 1) if kv_usage_samples else 0.0,
            # Sandbox & hardware telemetry
            "wake_p50_ms": round(percentile(all_wakes, 50), 1),
            "wake_p95_ms": round(percentile(all_wakes, 95), 1),
            "simple_avg_done_s": round(sum(tier_done_s["simple"]) / max(1, len(tier_done_s["simple"])), 1),
            "complex_avg_done_s": round(sum(tier_done_s["complex"]) / max(1, len(tier_done_s["complex"])), 1),
            **gpu_stats,
            "sb_ram_peak_mb": round(cg.memory_peak_mb, 1),
            "sb_kernel_peak_mb": round(max(peak_kernel_mb, cg.kernel_mb), 1),
            "peak_live_sandboxes": coord.peak_live,
            "kv_gc_files_deleted": kv_gc.stats.files_deleted if kv_gc else 0,
            "freezes": coord.freezes,
            "restores": coord.restores,
            "avg_freeze_mb": round(
                sum(coord.freeze_mb_samples) / len(coord.freeze_mb_samples), 2
            ) if coord.freeze_mb_samples else 0.0,
            "io_gate_yields": gate_stats.get("total_yields", 0),
            "oom_kills": cg.oom_kill_events,
            "verified_agents": verified_ok,
            "errors": len(errors),
            "first_error": sanitize_error(errors[0]) if errors else "",
            "nvme_read_gb": round(max(0, r1 - r0) / (1024**3), 2),
            "nvme_write_gb": round(max(0, w1 - w0) / (1024**3), 2),
            "nvme_used_pct": round(
                100.0 * shutil.disk_usage(nvme_mount).used / max(1, shutil.disk_usage(nvme_mount).total), 1
            ),
            "end_cause": end_cause,
            # The key that stamped the requests, in the helper's own words: the
            # `sched` token, the number of stamps and the number of finish reports.
            **pri_helper.sched_row(),
            # What the fleet was to do, so that a reader can judge the two counts
            # completed_turns and verified_agents from the row alone.
            "planned_turns": sum(p.turns for p in profiles),
            "verify_planned": verify_planned,
            **replay_cols,
            **coordinator_cols,
            **elastic_cols,
        }
    finally:
        tuner_stop.set()
        c8_stop.set()
        if elastic_orch is not None:
            elastic_orch.stop()
        if budget_shm is not None:
            budget_shm.close()
        if kv_gc is not None:
            kv_gc.stop()
        gpu_sampler.stop_and_summarize()
        coord.stop()
        if io_gate is not None:
            io_gate.close()
        if phase_shm is not None:
            phase_shm.close()
        if c8_tables:
            # The tuner may still write a table's averages; it has stopped within its one second.
            tuner_thread.join(timeout=2.0)
            for table in c8_tables:
                table.close()
        shutil.rmtree(work_dir / f"messy_{mode}_n{total_n}", ignore_errors=True)


DEFAULT_IO_GATE_PATH = "/dev/shm/coloc_io_gate.shm"
_GATE_ON = "\0bare"  # what argparse stores for --io-gate with no value


def resolve_io_gate(io_gate_arg: str | None, no_io_gate: bool, io_gate_path: str | None) -> tuple[bool | None, str]:
    """Return (switch, gate file path). The switch is None when no flag chose it.

    At df43d56 `--io-gate PATH` named the gate file, and the mode chose whether
    a gate existed. A path value still means that. The bare flag and
    --no-io-gate are the switch.
    """
    switch: bool | None = None
    path = io_gate_path
    if io_gate_arg == _GATE_ON:
        switch = True
    elif io_gate_arg is not None:
        if io_gate_arg.lower() in ("on", "off", "true", "false", "yes", "no", "0", "1"):
            raise ValueError("--io-gate takes no on or off value: use --io-gate or --no-io-gate")
        if io_gate_path is not None and io_gate_path != io_gate_arg:
            raise ValueError("--io-gate PATH and --io-gate-path name two different files")
        path = io_gate_arg
    if no_io_gate:
        if switch:
            raise ValueError("--io-gate and --no-io-gate contradict each other")
        switch = False
    return switch, path or DEFAULT_IO_GATE_PATH


def parse_cell_extra(pairs: list[str], taken: tuple[str, ...] = ()) -> dict[str, str]:
    """KEY=VALUE pairs for cell_extra. A key given twice, or one in `taken`, is refused."""
    out: dict[str, str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"--cell-extra needs KEY=VALUE, got {pair!r}")
        if key in out or key in taken:
            raise ValueError(f"--cell-extra key {key} is given twice or is set by the harness")
        if key == "block" and not re.fullmatch(r"[1-9][0-9]*", value):
            # The block factor of an experiment: which whole (seed, N) block a run is in.
            raise ValueError("--cell-extra block must be an integer of 1 or more")
        out[key] = value
    format_cell_extra(out)
    return out


def _bytes_arg(text: str) -> int:
    """A size as a whole number of bytes above 0, with no unit."""
    if not re.fullmatch(r"[1-9][0-9]*", text):
        raise argparse.ArgumentTypeError("a size is a whole number of bytes above 0, with no unit")
    return int(text)


def _utc_arg(text: str) -> float:
    """A UTC time in whole seconds, as the run script writes it."""
    try:
        return _utc_seconds(text)
    except ValueError:
        raise argparse.ArgumentTypeError("a time has the form 2026-01-01T00:00:00Z") from None


def _sha16_arg(text: str) -> str:
    """A workload_sha as the row holds it: 16 lower-case hex characters."""
    if not re.fullmatch(r"[0-9a-f]{16}", text):
        raise argparse.ArgumentTypeError("a workload_sha is 16 lower-case hex characters")
    return text


def _seed_arg(text: str) -> int:
    """A seed of 0 or more. random.Random gives -n the stream of n."""
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("a seed must be 0 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="True Messy Real-World Heterogeneous Coding-Agent Stress Test")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--mode", choices=MODES, required=True,
                    help="Sandbox runtime. The five old values also keep their bundle of df43d56 for "
                         "every switch that is not given. `delta` bundles nothing.")
    ap.add_argument("--n-list", default="48,96,160", help="Batch sizes of randomized messy agents")
    ap.add_argument("--seed", type=_seed_arg, default=42, help="Run seed, 0 or more")
    ap.add_argument("--trace-seed", type=_seed_arg, default=None,
                    help="Seed of the workload: the fleet draw, the dossiers and the filler text. "
                         "Default: the run seed.")
    ap.add_argument("--sandbox-ram-mb", type=int, default=3072)
    ap.add_argument("--salt-scope", choices=SALT_SCOPES, default="agent",
                    help="cache_salt per agent, per repo, or none (agents may share prefix blocks)")
    ap.add_argument("--repos-dir", default="/mnt/nvme/repos")
    ap.add_argument("--work-dir", default="/mnt/nvme/coloc_messy_stress")
    ap.add_argument("--phase-map", default="/dev/shm/coloc_agent_phases.json")
    ap.add_argument("--phase-shm", default="/dev/shm/coloc_phase_table.shm")
    ap.add_argument("--io-gate", nargs="?", const=_GATE_ON, default=None, metavar="PATH",
                    help="With no value: turn the NVMe I/O gate on. With a value: the gate file "
                         "path, as at df43d56 (prefer --io-gate-path).")
    ap.add_argument("--no-io-gate", action="store_true", help="Turn the NVMe I/O gate off")
    ap.add_argument("--io-gate-path", default=None, help=f"Gate file path (default {DEFAULT_IO_GATE_PATH})")
    ap.add_argument("--budget-shm", default="/dev/shm/copack_budget.shm")
    ap.add_argument("--elastic-total-ram-mb", type=int, default=0, help="Enable Milestone-2 elastic RAM pool (MiB)")
    ap.add_argument("--elastic-kv-pinned-mb", type=int, default=1536)
    ap.add_argument("--elastic-min-sb-mb", type=int, default=1024)
    ap.add_argument("--elastic-slab-mb", type=int, default=128)
    ap.add_argument("--elastic-max-step-slabs", type=int, default=1)
    ap.add_argument("--elastic-trace-csv", default="")
    ap.add_argument("--pacing-max-inflight", type=int, default=0)
    ap.add_argument("--pacing-high-qos-reserve", type=int, default=12)
    ap.add_argument("--pacing-batch-max-wait-s", type=float, default=45.0)
    ap.add_argument("--pacing-cold-max-wait-s", type=float, default=30.0)
    ap.add_argument("--warm-priority-boost-ms", type=float, default=0.0)
    ap.add_argument("--high-qos-frac", type=float, default=0.0)
    ap.add_argument("--batch-qos-frac", type=float, default=0.0)
    ap.add_argument(
        "--arrival-rate",
        type=float,
        default=0.0,
        help="Optional open-loop Poisson arrival rate in agents/s (0 = closed-wave default)",
    )
    ap.add_argument(
        "--use-nvme-io-gate",
        action="store_true",
        default=None,
        help="Engage NVMeIOGate during vLLM KV reloads (only needed when elastic Tier-2 DRAM + Tier-3 NVMe are both active)",
    )
    ap.add_argument(
        "--elastic-columns",
        action="store_true",
        help="Always include v0.0.2 elastic/QoS/Tier-2/Tier-3 columns in the CSV header (implied when any elastic/pacing/QoS/arrival-rate option is set)",
    )
    ap.add_argument("--nvme-mount", default="/mnt/nvme")
    ap.add_argument("--priority", action="store_true", help="Old spelling of --sched vft")
    ap.add_argument("--evict", choices=EVICT_CHOICES, default=None,
                    help="Eviction policy the server runs. lru and arc are vLLM's own; `none` means "
                         "the server has no KV connector; the others are the plugin's modes.")
    ap.add_argument("--kv-gc", choices=KV_GC_CHOICES, default=None,
                    help="The collector of KV files on the drive: above 70%% of --nvme-mount in use it deletes "
                         "the oldest files of the KV folder. Default: on with --evict other than none, and "
                         "with no --evict on in the modes coloc_v23 and coloc_v24. An E1 replay writes what "
                         "ran into the row's column kv_gc_on")
    ap.add_argument("--sched", choices=SCHED_CHOICES, default=None,
                    help="fcfs: no priority. vft: the deadline key. srpf: the new-token count. "
                         "aging, attained, vtc: the other keys of the priority helper.")
    ap.add_argument("--admit-order", choices=ADMIT_CHOICES, default=None, help="Sandbox admission order")
    ap.add_argument("--sandbox-runtime", choices=SANDBOX_RUNTIMES, default="process",
                    help="process: the OS-process daemon. firecracker: a microVM (needs KVM). "
                         "mock: the VM runtime without KVM.")
    ap.add_argument("--cell-extra", action="append", default=[], metavar="KEY=VALUE",
                    help="One more factor of the cell for the results column cell_extra; repeatable")
    ap.add_argument("--fleet-file", default=None, metavar="PATH",
                    help="Replay this fleet file (schema copack-fleet/1). --n-list is then ignored.")
    ap.add_argument("--workload-sha", default=None, type=_sha16_arg, metavar="HEX16",
                    help="The workload_sha that the fleet file must have (the first 16 hex of its SHA-256). "
                         "Another file stops the run before anything starts.")
    ap.add_argument("--server-log", default="", metavar="PATH",
                    help="The server's own log. A stock eviction level (lru, arc) is read back from it.")
    ap.add_argument("--kv-cache-memory", default=None, type=_bytes_arg, metavar="BYTES",
                    help="The GPU KV memory that the run script asked the server for, in bytes. The row "
                         "holds it beside the size that the server printed.")
    ap.add_argument("--server-started-utc", default=None, type=_utc_arg, metavar="UTC",
                    help="When the run script started this run's server, as 2026-01-01T00:00:00Z. The level is "
                         "read back only from lines that are not older. Without it nothing is read back.")
    ap.add_argument("--run-record", default="", metavar="FILE",
                    help="A file that gets the names of what each step makes (cgroup, diff slot, work folder), "
                         "for the clean-up after a killed run. Default: none")
    # The inputs of an E1 replay. With none of
    # them, and no E1 key in the fleet file, the replay is as at 37ce9b9.
    ap.add_argument("--standin-url", default="", metavar="URL",
                    help="E1: the stand-in LLM server. Every agent but the first --real-agents of the "
                         "fleet file sends its requests there. Needs --fleet-file")
    ap.add_argument("--real-agents", type=int, default=None, metavar="N",
                    help="E1: the first N agents of the fleet file send their requests to --base-url")
    ap.add_argument("--wake-limit-s", type=float, default=None, metavar="S",
                    help="E1: one wake limit for every sandbox mode; a wake past it is counted and loses its session")
    ap.add_argument("--command-limit-s", type=float, default=None, metavar="S",
                    help="E1: the limit of each guest command (default 90 s); a command past it is counted "
                         "and loses its session")
    ap.add_argument("--request-log", action="store_true",
                    help=f"E1: write {REQUESTS_FILE} beside {COMMANDS_FILE}, one row for each LLM request")
    ap.add_argument("--settle-cap-s", type=float, default=None, metavar="S",
                    help="E1: start the fleet clock when every agent was woken once and no park is in "
                         "flight, after at most S seconds")
    ap.add_argument("--c8-servers", default="", metavar="FILE",
                    help=f"Test C: the servers file ({C8_SERVERS_SCHEMA}). Each session goes to its server, "
                         f"each server gets its own phase table, and the run writes {C8_CALLS_FILE}, "
                         f"{C8_SERVERS_FILE} and {C8_METRICS_FILE} beside {COMMANDS_FILE}. Needs --fleet-file, "
                         f"--sched fcfs and --evict {C8_EVICT}")
    ap.add_argument("--preflight", action="store_true",
                    help="Run every check that can stop a cell, also those of the VM runtime and of its "
                         "sandbox mode, then exit: code 0, or 2 with one line. Needs no LLM server")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print the resolved cell and the common columns of each row, then stop")
    ap.add_argument("--out-csv", default=None,
                    help="Results file (default results/runs/<experiment id>/messy_real_world_stress.csv)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        gate_switch, gate_path = resolve_io_gate(args.io_gate, args.no_io_gate, args.io_gate_path)
        cell = resolve_cell(
            args.mode, args.evict, args.sched, gate_switch, args.admit_order, args.priority,
            sandbox_runtime=args.sandbox_runtime, kv_gc=args.kv_gc,
        )
        if cell.offload and cell.evict == "phase_eta_v1_oracle":
            # shortcut: the oracle level reads the true time to each agent's next
            # request from the phase table, and this harness does not publish it.
            # Build that before a cell names this level.
            raise ValueError(
                "--evict phase_eta_v1_oracle cannot run in the fleet harness: the harness does not publish "
                "the true time to an agent's next request, so the level would be another order under this name"
            )
        for name in FLAG_VARS:
            env_flag(name, False)
        access_log = os.environ.get("COPACK_ACCESS_LOG", "")
        cell_extra: dict[str, Any] = {
            "client_timeout_s": CLIENT_TIMEOUT_S,
            "salt_scope": args.salt_scope,
            "sandbox_ram_mb": args.sandbox_ram_mb,
        }
        if args.trace_seed is not None:
            cell_extra["trace_seed"] = args.trace_seed
        if access_log:
            cell_extra["access_log"] = Path(access_log).name
        cell_extra.update(parse_cell_extra(args.cell_extra, taken=tuple(cell_extra)))
        # The block factor: --cell-extra block=N wins; if it is not given, COPACK_BLOCK.
        block = os.environ.get("COPACK_BLOCK", "")
        if block and "block" not in cell_extra:
            cell_extra.update(parse_cell_extra([f"block={block}"]))
        n_list = [int(x.strip()) for x in args.n_list.split(",") if x.strip()]
        if not n_list:
            raise ValueError("--n-list holds no fleet size")
        if any(not 1 <= n <= 4095 for n in n_list):
            # 4095 is the size of the phase table.
            raise ValueError("--n-list sizes must be 1 to 4095")
        workload_seed = args.seed if args.trace_seed is None else args.trace_seed
        fleet: dict[str, Any] | None = None
        workload_sha = ""
        if args.fleet_file:
            fleet, workload_sha = load_fleet_file(args.fleet_file)
            if args.workload_sha is not None and workload_sha != args.workload_sha:
                # Two cells of a pair name one expected hash, so they cannot run on two files.
                raise ValueError(
                    f"the fleet file has workload_sha {workload_sha}, but --workload-sha expects "
                    f"{args.workload_sha}; nothing was started"
                )
            n_list = [len(fleet["agents"])]
            # Agent ids go into commands.csv. An id that the leak rule refuses
            # must stop the run here, not after its last turn.
            for a in fleet["agents"]:
                check_row_leaks({"agent_id": a["agent_id"]})
        else:
            for n in n_list:
                if not _WORKLOAD_RE.fullmatch(f"messy-n{n}-s{workload_seed}"):
                    raise ValueError("the seed makes a workload_id of more than 48 characters")
            if args.workload_sha is not None:
                raise ValueError("--workload-sha needs --fleet-file: it is the hash that the file must have")
        # Test C: the servers file makes the run a C run, and --evict per_server needs it.
        c8_servers: list[dict[str, Any]] = []
        if args.c8_servers:
            if fleet is None:
                raise ValueError("--c8-servers needs --fleet-file: the servers share the file's sessions")
            if cell.evict != C8_EVICT or cell.sched != "fcfs":
                raise ValueError(f"--c8-servers needs --evict {C8_EVICT} and --sched fcfs")
            c8_servers = load_c8_servers(args.c8_servers, len(fleet["agents"]))
            for s in c8_servers:
                # The values that servers.csv copies must pass the leak rule before anything starts.
                check_row_leaks({k: s[k] for k in ("server", "condition", "rule", "tier_bytes", "file_tier", "sessions")})
        elif cell.evict == C8_EVICT:
            raise ValueError(f"--evict {C8_EVICT} needs --c8-servers: the servers file names each server's rule")
        e1 = E1Options(
            standin_url=args.standin_url,
            real_agents=args.real_agents,
            wake_limit_s=args.wake_limit_s,
            command_limit_s=args.command_limit_s,
            request_log=args.request_log,
            settle_cap_s=args.settle_cap_s,
            fleet_keys=fleet_has_e1_keys(fleet),
            c8_servers=tuple(c8_servers),
        )
        check_e1_options(e1, fleet, cell.sandbox_runtime)
        if e1.settle_cap_s is not None:
            from benchmarks.firecracker.fc_sandbox_runtime import FCSandboxRuntime

            if not callable(getattr(FCSandboxRuntime, "parks_in_flight", None)):
                raise ValueError("--settle-cap-s: the sandbox runtime has no parks_in_flight()")
        experiment_id = os.environ.get("COPACK_EXPERIMENT_ID", "DRY")
        if not EXPERIMENT_ID_RE.fullmatch(experiment_id):
            raise ValueError("COPACK_EXPERIMENT_ID must be DRY, OLD or E and two digits with an optional letter")
        out_p = (
            Path(args.out_csv)
            if args.out_csv
            else Path("results") / "runs" / experiment_id / "messy_real_world_stress.csv"
        )
        raw_dir = raw_dir_for(out_p, experiment_id)
        elastic_metrics_on = bool(
            args.elastic_columns
            or args.elastic_total_ram_mb > 0
            or args.pacing_max_inflight > 0
            or args.high_qos_frac > 0.0
            or args.batch_qos_frac > 0.0
            or args.arrival_rate > 0.0
            or args.warm_priority_boost_ms != 0.0
        )
        columns = result_columns(
            coordinator_column_names(CoLocatedSandboxCoordinator),
            e1=e1.active,
            elastic=elastic_metrics_on,
        )
        cmd_columns = command_columns(e1.active)
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    if experiment_id in ("DRY", "OLD") and not os.environ.get("COPACK_LEAK_PATTERNS_FILE"):
        print(
            "warning: COPACK_LEAK_PATTERNS_FILE is not set; only the tracked patterns are checked",
            file=sys.stderr, flush=True,
        )

    git = git_state()
    repos_root = Path(args.repos_dir)
    repos = (
        sorted([p for p in repos_root.iterdir() if p.is_dir() and not p.name.startswith(".")])
        if repos_root.is_dir() else []
    )
    # A generated fleet has no file to hash. Its workload_sha covers what the
    # generator gives the agents, one value for each fleet size. A dry run on a
    # host with no repos leaves it empty; a real run stops below without repos.
    synthetic_sha: dict[int, str] = {}
    if fleet is None and repos:
        for n in n_list:
            synthetic_sha[n] = synthetic_workload_sha(
                sample_messy_fleet(
                    total_n=n,
                    num_repos=len(repos),
                    seed=workload_seed,
                    arrival_rate_per_s=args.arrival_rate,
                ),
                repos,
                workload_seed,
            )

    def common(
        n: int, server_version: str = "unknown", start_utc: str = "", server: str = "vllm"
    ) -> dict[str, Any]:
        return provenance(
            args.seed,
            cell,
            git=git,
            fleet_n=n,
            workload_id=fleet["workload_id"] if fleet is not None else f"messy-n{n}-s{workload_seed}",
            workload_sha=workload_sha if fleet is not None else synthetic_sha.get(n, ""),
            cell_extra=cell_extra,
            server_version=server_version,
            model=args.model,
            start_utc=start_utc,
            server=server,
        )

    # Pre-flight: every label passes the leak rule and the results file is this
    # writer's. A wrong label must stop the run before the fleet starts, not
    # after its last turn.
    # The same holds for the lines an uncommitted change adds: the run keeps
    # its diff beside the results, so a hit stops the run here.
    # The rows of this check are kept: if the common columns are refused after a run
    # (the operator's pattern file can change during it), the run's row is built from them.
    preflight: dict[int, dict[str, Any]] = {}
    for n in n_list:
        preflight[n] = common(n)
        check_row_leaks(preflight[n])
    check_diff_leaks(git["diff"])
    check_csv_header(out_p, columns)
    commands_p = out_p.parent / COMMANDS_FILE
    check_csv_header(commands_p, list(cmd_columns))
    requests_p = out_p.parent / REQUESTS_FILE
    if e1.request_log:
        check_csv_header(requests_p, list(REQUEST_COLUMNS))
    c8_paths = {
        "calls": (out_p.parent / C8_CALLS_FILE, C8_CALL_COLUMNS),
        "servers": (out_p.parent / C8_SERVERS_FILE, C8_SERVER_COLUMNS),
        "samples": (out_p.parent / C8_METRICS_FILE, C8_METRICS_COLUMNS),
    }
    if c8_servers:
        for path, fields in c8_paths.values():
            check_csv_header(path, list(fields))

    if args.preflight:
        # Every check above, and the checks of the VM runtime and of its sandbox
        # mode. Nothing is made and no server is needed.
        sandbox_mode = "none"
        try:
            if cell.sandbox_runtime != "process":
                from benchmarks.firecracker.fc_sandbox_runtime import preflight_sandbox_mode, preflight_vm_runtime

                agent_ids = [a["agent_id"] for a in fleet["agents"]] if fleet is not None else []
                for n in n_list:
                    step_dir = Path(args.work_dir) / f"messy_{args.mode}_n{n}"
                    preflight_vm_runtime(
                        cell.sandbox_runtime, cell.coordinator_mode, step_dir, args.sandbox_ram_mb, agent_ids
                    )
                    sandbox_mode = preflight_sandbox_mode(
                        cell.sandbox_runtime, cell.coordinator_mode, step_dir, args.sandbox_ram_mb
                    )
        except (ValueError, OSError, RuntimeError) as exc:
            ap.error(str(exc))
        print(
            f"PREFLIGHT OK: runtime={cell.sandbox_runtime} sandbox_mode={sandbox_mode} "
            f"fleet sizes={n_list} rows={out_p.name}",
            flush=True,
        )
        return 0

    if args.dry_run:
        for n in n_list:
            dry: dict[str, Any] = {
                "dry_run": True,
                "cell": asdict(cell),
                "io_gate_path": gate_path,
                "out_csv": str(out_p),
                "commands_csv": str(commands_p),
                "raw_dir": str(raw_dir),
                "columns": len(columns),
                "row": common(n),
            }
            if c8_servers:
                # Test C: each server's index, rule and sessions, and the three files of the run.
                dry["c8_servers"] = [{k: s[k] for k in ("server", "port", "condition", "rule", "sessions")}
                                     for s in c8_servers]
                dry["c8_files"] = [str(path) for path, _fields in c8_paths.values()]
            print(json.dumps(dry), flush=True)
        return 0

    if not repos:
        raise SystemExit(f"No cloned OSS repos in {repos_root}")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    if git["dirty"]:
        # A dirty run keeps its diff beside its results.
        patch_p = out_p.parent / f"patch-{git['patch_sha']}.diff"
        if not patch_p.exists():
            patch_p.write_text(git["diff"], encoding="utf-8")
    # The server is up and the fleet has not started. A row must not name a
    # level that another server than the cell's runs.
    if c8_servers:
        # Test C: each server's level is its stats file's `mode`, which the analysis reads.
        evict_source = "launched"
    else:
        try:
            evict_source = read_server_level(
                cell.evict if cell.offload else "none", access_log, args.server_log, args.server_started_utc
            )
        except ValueError as exc:
            raise SystemExit(f"error: {exc}; the fleet was not started") from exc
    tier_size = read_tier_size(access_log, args.server_started_utc)
    if c8_servers:
        kv_memory = c8_kv_memory(c8_servers, args.server_started_utc, args.kv_cache_memory)
    else:
        kv_memory = read_kv_memory(args.server_log, args.server_started_utc, args.kv_cache_memory)
    if kv_memory["kv_memory_ok"] == 0:
        print(
            f"warning: the server printed {kv_memory['kv_memory_log_gib']} GiB of KV memory and "
            f"{args.kv_cache_memory} bytes were asked for; the row will say kv_memory_ok=0",
            file=sys.stderr, flush=True,
        )
    if c8_servers:
        # One version and one server name for the row: every server must give the same.
        names = {(fetch_server_version(s["base_url"]), fetch_server_name(s["base_url"])) for s in c8_servers}
        if len(names) != 1:
            raise SystemExit(f"error: the servers of --c8-servers give {len(names)} different versions or names "
                             "on GET /version; the fleet was not started")
        server_version, server_name = names.pop()
    else:
        server_version = fetch_server_version(args.base_url)
        server_name = fetch_server_name(args.base_url)
    exit_code = 0

    for n in n_list:
        print(
            f"\n=== MESSY REAL-WORLD MIX: mode={args.mode} N={n} salt_scope={args.salt_scope} "
            f"evict={cell.evict} sched={cell.sched} io_gate={int(cell.io_gate)} "
            f"admit_order={cell.admit_order} ===",
            flush=True,
        )
        start_utc = utc_now()
        command_log: list[dict[str, Any]] = []
        request_log: list[dict[str, Any]] = []
        park_log: list[dict[str, Any]] = []
        batch_args: dict[str, Any] = dict(
            total_n=n,
            mode=args.mode,
            base_url=args.base_url,
            model=args.model,
            sandbox_ram_mb=args.sandbox_ram_mb,
            repos=repos,
            work_dir=Path(args.work_dir),
            phase_map_path=args.phase_map,
            phase_shm_path=args.phase_shm,
            io_gate_path=gate_path,
            nvme_mount=args.nvme_mount,
            use_priority=args.priority,
            seed=args.seed,
            salt_scope=args.salt_scope,
            cell=cell,
            fleet=fleet,
            command_log=command_log,
            trace_seed=args.trace_seed,
            run_record=args.run_record,
            e1=e1,
            request_log=request_log,
            park_log=park_log,
            budget_shm_path=args.budget_shm,
            elastic_total_ram_mb=args.elastic_total_ram_mb,
            elastic_kv_pinned_mb=args.elastic_kv_pinned_mb,
            elastic_min_sb_mb=args.elastic_min_sb_mb,
            elastic_slab_mb=args.elastic_slab_mb,
            elastic_max_step_slabs=args.elastic_max_step_slabs,
            elastic_trace_csv=args.elastic_trace_csv,
            pacing_max_inflight=args.pacing_max_inflight,
            pacing_high_qos_reserve=args.pacing_high_qos_reserve,
            pacing_batch_max_wait_s=args.pacing_batch_max_wait_s,
            pacing_cold_max_wait_s=args.pacing_cold_max_wait_s,
            warm_priority_boost_ms=args.warm_priority_boost_ms,
            high_qos_frac=args.high_qos_frac,
            batch_qos_frac=args.batch_qos_frac,
            arrival_rate_per_s=args.arrival_rate,
            use_nvme_io_gate=args.use_nvme_io_gate,
            elastic_columns=elastic_metrics_on,
        )
        c8_out: dict[str, Any] = {}
        if c8_servers:
            batch_args["c8_out"] = c8_out
        try:
            metrics = run_messy_batch(**batch_args)
        except Exception as exc:
            if not _is_unavailable(exc):
                raise
            # The host or the guest image cannot run this cell. No row: a row would
            # count sessions as failed or lost that no sandbox could have served.
            # The runtime's line whole, on one line: the console is a raw log, not a row.
            raise SystemExit(f"error: {' '.join(str(exc).split())}; the run was ended and has no row") from exc
        # The run is over. Its row must not be lost: it goes into the results
        # file, or, if that file cannot take it, into one JSON file in the raw folder.
        # What the run read back from the server's side goes into the row with the metrics.
        if c8_servers:
            # Test C: the CUDA graphs of server 0's log; the phase tables of every server.
            facts = read_run_facts(c8_servers[0]["server_log"], args.server_started_utc, access_log, "", False)
            facts["phase_table_published"] = c8_tables_published(c8_servers)
        else:
            facts = read_run_facts(
                args.server_log, args.server_started_utc, access_log, args.phase_shm, cell.use_phase_shm
            )
        read_back = {"evict_source": evict_source, **tier_size, **kv_memory, **facts}
        row = {
            **preflight[n], "server": server_name, "server_version": server_version, "start_utc": start_utc,
            **metrics, **read_back,
        }
        commands: list[dict[str, Any]] = []
        requests: list[dict[str, Any]] = []
        c8_rows: dict[str, list[dict[str, Any]]] = {}  # test C: calls, servers and samples rows
        try:
            # The shared module checks the common columns when it builds them, so this is in the try.
            row = {**common(n, server_version, start_utc, server_name), **metrics, **read_back}
            commands = [
                keep_free_text(c) for c in number_command_steps(command_log, str(row["run_id"]), cmd_columns)
            ]
            if e1.request_log:
                requests = [
                    keep_free_text({"schema": REQUESTS_SCHEMA, "run_id": row["run_id"], **r})
                    for r in sorted(request_log, key=lambda r: (r["submit_s"], r["agent_id"], r["call"]))
                ]
            # The park records as the file holds them: stamps in ms, never in ns.
            parks = [park_line(r, str(row["run_id"])) for r in park_log]
            # Test C: the rows of calls.csv, servers.csv and metrics.csv, by run_id.
            if c8_servers:
                run_id = str(row["run_id"])
                c8_rows["calls"] = [
                    keep_free_text({"schema": C8_CALLS_SCHEMA, "run_id": run_id, **c}) for c in c8_out["calls"]
                ]
                c8_rows["servers"] = c8_server_rows(
                    c8_servers, c8_out["calls"], c8_out["planned"], c8_out["lost"], c8_out["reads"], run_id
                )
                c8_rows["samples"] = [
                    {"schema": C8_METRICS_SCHEMA, "run_id": run_id, **m} for m in c8_out["samples"]
                ]
            # One header for every row of the file; a column that was not measured is "".
            row = keep_free_text(result_row(row, {}, columns))
            check_row_leaks(row)
            for c in commands + requests + [r for rows in c8_rows.values() for r in rows]:
                check_row_leaks(c)  # all files or none
            parks_text = json_lines(parks)  # checked and made before the first append, for the same reason
            append_csv_row(out_p, row, columns)
            append_csv_rows(commands_p, commands, cmd_columns)
            if e1.request_log:
                append_csv_rows(requests_p, [{k: r[k] for k in REQUEST_COLUMNS} for r in requests], REQUEST_COLUMNS)
            for key, rows in c8_rows.items():
                path, fields = c8_paths[key]
                append_csv_rows(path, [{k: r[k] for k in fields} for r in rows], fields)
            if parks_text:
                with (out_p.parent / PARKS_FILE).open("a", encoding="utf-8") as f:
                    f.write(parks_text)
        except Exception as exc:  # whatever stops the write, the row is kept
            reason = f"{type(exc).__name__}: {exc}"
            try:
                # The park records go as park_line makes them: a kept file holds no stamp in ns either.
                kept_parks = [park_line(r, str(row.get("run_id", ""))) for r in park_log]
                kept_c8 = [r for rows in c8_rows.values() for r in rows]
                kept = save_refused_row(raw_dir, row, commands + requests + kept_parks + kept_c8, reason)
                where = f"kept in {kept.name} in the raw folder"
            except Exception:
                # Last resort: the console, which is a raw log too.
                kept_lines = commands + requests + [park_line(r, str(row.get("run_id", ""))) for r in park_log]
                print(json.dumps({"refused_row": row, "commands": kept_lines}, default=str), file=sys.stderr, flush=True)
                where = "printed above, because the raw folder cannot be written"
            print(f"error: the row of this finished run was not written: {reason}. The row is {where}.",
                  file=sys.stderr, flush=True)
            return 1
        print(json.dumps(row, indent=2), flush=True)  # only after the check
        if row["end_cause"] == "harness_error":
            # The row is written and says so; the exit code says so too.
            print(f"error: the run at N={n} ended with end_cause=harness_error", file=sys.stderr, flush=True)
            exit_code = 1
        if row["oom_kills"] > 0 and row["errors"] >= max(2, n // 10):
            print(f"STOPPING {args.mode} at N={n}: OOM collapse", flush=True)
            break
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
