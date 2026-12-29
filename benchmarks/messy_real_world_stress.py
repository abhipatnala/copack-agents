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
import json
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from copack_agents.budget_shm import BudgetSHM
from copack_agents.io_gate import NVMeIOGate
from copack_agents.nvme_kv_gc import NVMeKVGarbageCollector
from copack_agents.phase_shm import QOS_BATCH, QOS_HIGH, QOS_NORMAL, PhaseMapSHM
from copack_agents.priority_proxy import CacheSaltRegistry, PrioritySchedulerHelper, QueuePacingGate
from copack_agents.rebalancer import (
    ElasticMemoryOrchestrator,
    SandboxPressure,
    scrape_vllm_metrics,
)
from copack_agents.vllm_phase_policy import PHASE_ACTING, PHASE_CLOSED, PHASE_IDLE, PHASE_THINKING

from .density_stress import detect_block_device, get_block_rw_bytes, percentile
from .real_agent_stress import CoLocatedSandboxCoordinator, GpuTelemetrySampler, unix_json_rpc
from .vllm_bench import stream_vllm_completion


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


def run_messy_batch(
    total_n: int,
    mode: str,  # "unscheduled" | "coloc_v22" | "coloc_v23"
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
    use_nvme_io_gate: bool = False,
) -> dict[str, Any]:
    profiles = sample_messy_fleet(
        total_n=total_n,
        num_repos=len(repos),
        seed=seed,
        arrival_rate_per_s=arrival_rate_per_s,
    )
    # Deterministic QoS assignment (reproducible per seed; defaults to 100% NORMAL)
    qos_rng = random.Random(seed + 1009)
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
    nominal_sb_gb = round(sum(p.target_rss_mb for p in profiles) / 1024.0, 2)
    print(
        f"Sampled messy fleet N={total_n} (seed={seed}): {tier_counts}, "
        f"nominal_sb_ram={nominal_sb_gb} GiB, total_planned_turns={sum(p.turns for p in profiles)}",
        flush=True,
    )

    daemon_script = Path(__file__).resolve().parent / "real_coding_sandbox_daemon.py"
    python_bin = sys.executable
    pytest_bin = str(Path(sys.executable).parent / "pytest")
    if not Path(pytest_bin).exists():
        pytest_bin = shutil.which("pytest") or "pytest"

    is_v23_plus = mode in ("coloc_v23", "coloc_v24")
    is_v24 = mode == "coloc_v24"
    uses_delta_runtime = mode in ("coloc_v23", "coloc_v24", "delta_lru_fcfs")
    io_gate: NVMeIOGate | None = None
    phase_shm: PhaseMapSHM | None = None
    kv_gc: NVMeKVGarbageCollector | None = None
    if is_v23_plus:
        io_gate = NVMeIOGate(io_gate_path, create=True, mode=0o660)
        io_gate.reset()
        phase_shm = PhaseMapSHM(phase_shm_path, create=True, mode=0o644)
        phase_shm.reset()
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
    coord = CoLocatedSandboxCoordinator(
        mode=mode,
        cgroup_name=cg_name,
        sandbox_ram_mb=sandbox_ram_mb,
        work_dir=work_dir / f"messy_{mode}_n{total_n}",
        daemon_script=daemon_script,
        python_bin=python_bin,
        pytest_bin=pytest_bin,
        io_gate_path=io_gate_path if is_v23_plus else "",
    )
    # Only write JSON phase map on modes that actually consume it (coloc_v22);
    # coloc_v23/v24 use PhaseMapSHM, and LRU controls must not pay unused JSON fsyncs!
    write_json_phase_map = mode == "coloc_v22"
    pri_helper = PrioritySchedulerHelper(
        warm_priority_boost_ms=warm_priority_boost_ms,
        batch_promotion_wait_s=pacing_batch_max_wait_s,
        phase_map_path=Path(phase_map_path) if write_json_phase_map else None,
        phase_map_mode=0o644,
        phase_shm=phase_shm,
        priority_enabled=use_priority,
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

    coord.start()

    # Optional Milestone-2 bidirectional elastic RAM orchestrator (Sandbox cgroup <-> Tier-2 KV slabs)
    budget_shm: BudgetSHM | None = None
    elastic_orch: ElasticMemoryOrchestrator | None = None
    if elastic_total_ram_mb > 0 and budget_shm_path:
        mb = 1024 * 1024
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

    block_dev = detect_block_device(nvme_mount)
    r0, w0 = get_block_rw_bytes(block_dev)
    kv0 = scrape_vllm_kv_metrics(base_url)
    gpu_sampler = GpuTelemetrySampler(interval_s=0.5)
    gpu_sampler.start()
    t_run0 = time.monotonic()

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
            m = scrape_vllm_metrics(base_url)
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

    tuner_thread = threading.Thread(target=_tuner_loop, daemon=True)
    tuner_thread.start()

    def _run_agent(prof: MessyAgentProfile) -> None:
        nonlocal total_gen_toks, total_turns_done, verified_ok, max_prompt_chars_seen, idle_slot_releases
        aid = prof.agent_id
        qos = agent_qos.get(aid, QOS_NORMAL)
        repo_path = repos[prof.repo_idx]
        agent_rng = random.Random(hash((seed, aid)))
        salt = salt_reg.derive_scoped(aid, repo_name=repo_path.name, scope=salt_scope)

        time.sleep(prof.arrival_delay_s)
        t_start = time.monotonic()

        # Build authentic unique starting context (2k simple -> 11k complex!)
        # TRUE CONCURRENT DENSITY: ALL N agents enter and run concurrently — ZERO artificial cap!
        history = _build_unique_repo_dossier(repo_path, aid, prof.init_context_chars, agent_rng)

        for t in range(prof.turns):
            # 1. ACTING: real repo AST analysis or real patch + pytest (uses observed tool EWMA, never tier!)
            pri_helper.set_agent_phase(
                aid,
                PHASE_ACTING,
                est_prefill_toks=max(512, prof.delta_chars_per_turn // 4),
                expected_tool_s=None,
                qos_class=qos,
            )
            slot, wms = coord.acquire_hot(
                aid,
                timeout_s=None if uses_delta_runtime else 240.0,
            )
            t_tool0 = time.monotonic()
            try:
                if t == 0:
                    an = unix_json_rpc(
                        slot.sock_path,
                        {"op": "ANALYZE", "query": "", "max_chars": prof.delta_chars_per_turn},
                    )
                    if not an.get("ok"):
                        raise RuntimeError(f"ANALYZE failed: {an}")
                    tool_text = an["context_text"]
                else:
                    coord.acquire_tool_burst_lease()
                    try:
                        pt = unix_json_rpc(slot.sock_path, {"op": "PATCH_AND_TEST", "turn_idx": t})
                        if not pt.get("ok"):
                            raise RuntimeError(f"PATCH_AND_TEST failed: {pt}")
                        tool_text = (
                            f"PYTEST_RC={pt['pytest_rc']}\n"
                            f"GIT_STATUS:\n{pt['git_status']}\n"
                            f"PYTEST_OUT:\n{pt['pytest_out']}\n"
                        )
                        # Complex agents also query additional repository files each turn -> real KV expansion!
                        if prof.extra_pytest_passes > 1:
                            an2 = unix_json_rpc(
                                slot.sock_path,
                                {"op": "ANALYZE", "query": f"t{t}", "max_chars": prof.delta_chars_per_turn},
                            )
                            if an2.get("ok"):
                                tool_text += "\n" + an2["context_text"][: prof.delta_chars_per_turn]
                    finally:
                        coord.release_tool_burst_lease()
                if t == prof.turns - 1:
                    vr = unix_json_rpc(
                        slot.sock_path,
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
                aid, PHASE_THINKING, est_prefill_toks=est_new_toks, qos_class=qos
            )
            pri = (
                pri_helper.compute_priority(
                    aid, est_new_toks, warm_in_cpu_kv=(t > 0), now_ts=t_think0, qos_class=qos
                )
                if use_priority
                else None
            )

            # Only engage NVMeIOGate when NVMe tier is explicitly active (avoids 15ms sleep
            # overhead on pure GPU/Tier-2 DRAM turns).
            turn_io_gate = io_gate if use_nvme_io_gate else None
            gate_wait_ms = 0.0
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
                        if use_priority
                        else None
                    )
                    engine_ttft_ms, _, gen_toks = stream_vllm_completion(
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
                engine_ttft_ms, _, gen_toks = stream_vllm_completion(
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
            pri_helper.observe_ttft(aid, engine_ttft_ms / 1000.0, prompt_tokens=est_new_toks)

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

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(total_n, 512)) as pool:
            futs = [pool.submit(_run_agent, p) for p in profiles]
            for f in concurrent.futures.as_completed(futs):
                try:
                    f.result()
                except Exception as exc:
                    with lock:
                        errors.append(str(exc)[:160])

        elapsed_s = time.monotonic() - t_run0
        tuner_stop.set()
        tuner_thread.join(timeout=2.0)
        if elastic_orch is not None:
            elastic_orch.stop()
            if elastic_trace_csv:
                elastic_orch.export_trace_csv(elastic_trace_csv)
        gpu_stats = gpu_sampler.stop_and_summarize()
        cg = coord.cgroup.snapshot()
        r1, w1 = get_block_rw_bytes(block_dev)
        kv1 = scrape_vllm_kv_metrics(base_url)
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
                cwd=str(Path(__file__).resolve().parent.parent),
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            ).strip()
        except Exception:
            git_sha = "unknown"

        return {
            "git_sha": git_sha,
            "mode": mode,
            "n_agents": total_n,
            "seed": seed,
            "arrival_rate_per_s": arrival_rate_per_s,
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
            "engine_ttft_p50_ms": round(percentile(all_engine_ttfts, 50), 1),
            "engine_ttft_p95_ms": round(percentile(all_engine_ttfts, 95), 1),
            "simple_ttft_p95_ms": round(percentile(tier_ttfts["simple"], 95), 1),
            "medium_ttft_p95_ms": round(percentile(tier_ttfts["medium"], 95), 1),
            "complex_ttft_p95_ms": round(percentile(tier_ttfts["complex"], 95), 1),
            "complex_cold_t0_p50_ms": round(c_cold_eng, 1),
            "complex_warm_p50_ms": round(c_warm_eng, 1),
            "complex_user_cold_t0_p50_ms": round(c_cold_usr, 1),
            "complex_user_warm_p50_ms": round(c_warm_usr, 1),
            "complex_kv_speedup_x": round(c_cold_eng / max(1.0, c_warm_eng), 2) if c_warm_eng > 0 else 0.0,
            "max_ctx_est_toks": max_prompt_chars_seen // 4,
            # Ground-truth vLLM Prometheus KV cache hit verification!
            "vllm_gpu_kv_hit_pct": round(100.0 * dh / dq, 1),
            "vllm_offload_kv_hit_pct": round(100.0 * deh / deq, 1),
            "vllm_total_kv_hit_pct": round(100.0 * (dh + deh) / dq, 1),
            "vllm_kv_tokens_reused_m": round((dh + deh) / 1e6, 2),
            "vllm_gpu_kv_peak_pct": round(max(kv_usage_samples), 1) if kv_usage_samples else 0.0,
            "tier2_dram_chunk_hits": int(max(0.0, kv1["tier2_dram_hits"] - kv0["tier2_dram_hits"])),
            "tier2_dram_read_gb": round(max(0.0, kv1["tier2_dram_read_bytes"] - kv0["tier2_dram_read_bytes"]) / (1024**3), 2),
            "tier3_fs_chunk_hits": int(max(0.0, kv1["tier3_fs_hits"] - kv0["tier3_fs_hits"])),
            "tier3_fs_read_gb": round(max(0.0, kv1["tier3_fs_read_bytes"] - kv0["tier3_fs_read_bytes"]) / (1024**3), 2),
            # Sandbox & hardware telemetry (incl. cgroup anon/file breakdown)
            "wake_p50_ms": round(percentile(all_wakes, 50), 1),
            "wake_p95_ms": round(percentile(all_wakes, 95), 1),
            "simple_avg_done_s": round(sum(tier_done_s["simple"]) / max(1, len(tier_done_s["simple"])), 1),
            "complex_avg_done_s": round(sum(tier_done_s["complex"]) / max(1, len(tier_done_s["complex"])), 1),
            **gpu_stats,
            "sb_ram_peak_mb": round(cg.memory_peak_mb, 1),
            "sb_effective_end_mb": round(cg.effective_working_mb, 1),
            "sb_anon_end_mb": round(cg.anon_bytes / (1024.0 * 1024.0), 1),
            "sb_file_end_mb": round(cg.file_bytes / (1024.0 * 1024.0), 1),
            "sb_inactive_file_end_mb": round(cg.inactive_file_bytes / (1024.0 * 1024.0), 1),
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
            "first_error": errors[0] if errors else "",
            "nvme_read_gb": round(max(0, r1 - r0) / (1024**3), 2),
            "nvme_write_gb": round(max(0, w1 - w0) / (1024**3), 2),
            "nvme_used_pct": round(
                100.0 * shutil.disk_usage(nvme_mount).used / max(1, shutil.disk_usage(nvme_mount).total), 1
            ),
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
    finally:
        tuner_stop.set()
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
        shutil.rmtree(work_dir / f"messy_{mode}_n{total_n}", ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="True Messy Real-World Heterogeneous Coding-Agent Stress Test")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--mode", choices=("unscheduled", "delta_lru_fcfs", "coloc_v22", "coloc_v23", "coloc_v24"), required=True)
    ap.add_argument("--n-list", default="48,96,160", help="Batch sizes of randomized messy agents")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sandbox-ram-mb", type=int, default=3072)
    ap.add_argument("--salt-scope", choices=("agent", "repo"), default="agent")
    ap.add_argument("--repos-dir", default="/mnt/nvme/repos")
    ap.add_argument("--work-dir", default="/mnt/nvme/coloc_messy_stress")
    ap.add_argument("--phase-map", default="/dev/shm/coloc_agent_phases.json")
    ap.add_argument("--phase-shm", default="/dev/shm/coloc_phase_table.shm")
    ap.add_argument("--io-gate", default="/dev/shm/coloc_io_gate.shm")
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
        help="Engage NVMeIOGate during vLLM KV reloads (only enable when Tier-3 NVMe is active)",
    )
    ap.add_argument("--nvme-mount", default="/mnt/nvme")
    ap.add_argument("--priority", action="store_true")
    ap.add_argument("--out-csv", default="results/messy_real_world_stress.csv")
    args = ap.parse_args()

    repos_root = Path(args.repos_dir)
    repos = sorted([p for p in repos_root.iterdir() if p.is_dir() and not p.name.startswith(".")])
    if not repos:
        raise SystemExit(f"No cloned OSS repos in {repos_root}")

    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not out_p.exists()

    for n in [int(x.strip()) for x in args.n_list.split(",") if x.strip()]:
        print(f"\n=== MESSY REAL-WORLD MIX: mode={args.mode} N={n} salt_scope={args.salt_scope} ===", flush=True)
        row = run_messy_batch(
            total_n=n,
            mode=args.mode,
            base_url=args.base_url,
            model=args.model,
            sandbox_ram_mb=args.sandbox_ram_mb,
            repos=repos,
            work_dir=Path(args.work_dir),
            phase_map_path=args.phase_map,
            phase_shm_path=args.phase_shm,
            io_gate_path=args.io_gate,
            nvme_mount=args.nvme_mount,
            use_priority=args.priority,
            seed=args.seed,
            salt_scope=args.salt_scope,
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
        )
        print(json.dumps(row, indent=2), flush=True)
        with out_p.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_hdr:
                w.writeheader()
                write_hdr = False
            w.writerow(row)
        if row["oom_kills"] > 0 and row["errors"] >= max(2, n // 10):
            print(f"STOPPING {args.mode} at N={n}: OOM collapse", flush=True)
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
