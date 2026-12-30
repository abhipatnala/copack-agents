"""Paper 2 Experiment E3: Live 3-Wave Phase-Shifting Bidirectional Burst on DGX Spark.

Proves bidirectional KV <-> Sandbox RAM breathing against live vLLM 0.35.0 + real
Linux cgroup v2 zero-swap coding sandboxes inside a matched shared host RAM pool
(default 24 GiB total = 1.5 GiB Tier-1 pinned + 22.5 GiB shared):

  Wave 1 (Heavy LLM Long-Context Wave, ~48 agents x 3 turns, ~14k-20k tok ctx, minimal sandboxes):
    Tier-2 DRAM KV fills to >18 GiB while sandboxes sit idle (<3 GiB).
    Elastic controller reclaims idle sandbox RAM -> expands Tier-2 KV slabs!

  Wave 2 (Heavy Sandbox Tool Burst, ~96 simultaneous real coding sandboxes ~180 MiB each = ~17 GiB):
    40 of the Wave-1 LLM agents finish (PHASE_CLOSED); 8 hot complex agents keep running
    while 96 sandboxes wake concurrently for real AST/pytest bursts.
    Elastic controller reaps CLOSED KV slabs + evacuates hot chunks + munmap()s slabs ->
    expands sandbox cgroup memory.max to eliminate freeze/wake thrashing!

  Wave 3 (Return to Heavy LLM Long-Context Wave, ~48 new agents x 3 turns, sandboxes cool):
    Sandbox burst finishes; new LLM wave demands KV DRAM again -> controller shifts RAM
    back SB -> KV cleanly!

Compares under the EXACT same total host RAM budget:
  - `Static 50/50`  (11.25 GiB SB / 11.25 GiB KV fixed)
  - `Elastic-Basic` (Elastic slabs step=1, lazy reap, inclusive fs)
  - `CoPack (Full)` (Elastic slabs max_step=8, proactive reap+compaction, exclusive spill)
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
from pathlib import Path
from typing import Any

from copack_agents.budget_shm import BudgetSHM
from copack_agents.phase_shm import QOS_NORMAL, PhaseMapSHM
from copack_agents.priority_proxy import CacheSaltRegistry, PrioritySchedulerHelper, QueuePacingGate
from copack_agents.rebalancer import ElasticMemoryOrchestrator, SandboxPressure
from copack_agents.vllm_phase_policy import PHASE_ACTING, PHASE_CLOSED, PHASE_IDLE, PHASE_THINKING

from benchmarks.firecracker.density_stress import detect_block_device, get_block_rw_bytes, percentile
from benchmarks.vllm.messy_real_world_stress import _build_unique_repo_dossier, scrape_vllm_kv_metrics
from benchmarks.vllm.real_agent_stress import CoLocatedSandboxCoordinator, GpuTelemetrySampler, unix_json_rpc
from benchmarks.vllm.vllm_bench import stream_vllm_completion


def run_phase_shift(
    label: str,
    base_url: str,
    model: str,
    repos: list[Path],
    work_dir: Path,
    nvme_mount: str,
    total_ram_mb: int,
    kv_pinned_mb: int,
    init_sb_mb: int,
    min_sb_mb: int,
    slab_mb: int,
    elastic: bool,
    max_step_slabs: int,
    budget_shm_path: str,
    phase_shm_path: str,
    trace_csv: str,
    seed: int = 42,
    wave1_llm_n: int = 40,
    wave2_sb_n: int = 80,
    wave3_llm_n: int = 40,
    pacing_max_inflight: int = 0,
) -> dict[str, Any]:
    mb = 1024 * 1024
    daemon_script = Path(__file__).resolve().parents[1] / "vllm" / "real_coding_sandbox_daemon.py"
    pytest_bin = str(Path(sys.executable).parent / "pytest")
    if not Path(pytest_bin).exists():
        pytest_bin = shutil.which("pytest") or "pytest"

    phase_shm = PhaseMapSHM(phase_shm_path, create=True, mode=0o644)
    phase_shm.reset()

    cg_name = f"e3_{label}_{int(time.time())}"
    coord = CoLocatedSandboxCoordinator(
        mode="coloc_v24",
        cgroup_name=cg_name,
        sandbox_ram_mb=init_sb_mb,
        work_dir=work_dir / f"e3_{label}",
        daemon_script=daemon_script,
        python_bin=sys.executable,
        pytest_bin=pytest_bin,
    )
    pri_helper = PrioritySchedulerHelper(phase_shm=phase_shm, priority_enabled=True)
    salt_reg = CacheSaltRegistry()
    pacing_gate = (
        QueuePacingGate(max_inflight=pacing_max_inflight, high_qos_reserve=8, warm_kv_first=True)
        if pacing_max_inflight > 0
        else None
    )

    # Pre-register Wave-2 burst sandboxes cleanly before timer starts
    sb_agents = [f"e3_sb_{i:03d}" for i in range(wave2_sb_n)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = [
            pool.submit(coord.register, aid, repos[i % len(repos)], 180.0)
            for i, aid in enumerate(sb_agents)
        ]
        for f in futs:
            f.result()

    coord.start()

    budget_shm: BudgetSHM | None = None
    orch: ElasticMemoryOrchestrator | None = None
    if elastic:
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

        orch = ElasticMemoryOrchestrator(
            total_budget_bytes=total_ram_mb * mb,
            kv_pinned_bytes=kv_pinned_mb * mb,
            initial_sandbox_bytes=init_sb_mb * mb,
            min_sandbox_bytes=min_sb_mb * mb,
            min_kv_elastic_bytes=0,
            slab_size_bytes=slab_mb * mb,
            step_slabs=1,
            max_step_slabs=max(1, max_step_slabs),
            min_interval_s=1.0,
            shrink_ack_timeout_s=2.0,
            budget_shm=budget_shm,
            cgroup=coord.cgroup,
            pre_shrink_hook=coord.prepare_shrink_to,
            post_resize_hook=coord.apply_memory_cap,
            sandbox_pressure_fn=_sb_pressure,
            vllm_base_url=base_url,
            pacing_gate=pacing_gate,
        )
        orch.start(poll_interval_s=0.4)

    block_dev = detect_block_device(nvme_mount)
    r0, w0 = get_block_rw_bytes(block_dev)
    kv0 = scrape_vllm_kv_metrics(base_url)
    gpu_sampler = GpuTelemetrySampler(interval_s=0.5)
    gpu_sampler.start()
    t0 = time.monotonic()

    w1_eng_ttfts: list[float] = []
    w1_user_ttfts: list[float] = []
    w1_gate_waits: list[float] = []
    w2_wakes: list[float] = []
    w2_hot_eng_ttfts: list[float] = []
    w2_hot_user_ttfts: list[float] = []
    w2_hot_gate_waits: list[float] = []
    w3_eng_ttfts: list[float] = []
    w3_user_ttfts: list[float] = []
    w3_gate_waits: list[float] = []
    errors: list[str] = []
    lock = threading.Lock()

    def _run_llm_agent(
        aid: str,
        repo_idx: int,
        turns: int,
        keep_open: bool,
        eng_bucket: list[float],
        user_bucket: list[float],
        gate_bucket: list[float],
    ) -> None:
        rng = random.Random(hash((seed, aid)))
        salt = salt_reg.derive(aid)
        hist = _build_unique_repo_dossier(repos[repo_idx], aid, 48_000, rng)  # ~12k tok cold
        for t in range(turns):
            if t > 0:
                hist += f"\n# TURN {t} EXPANSION ({aid})\n" + ("check_invariant_line();\n" * 160)
            est_new = max(512, (len(hist) if t == 0 else 4000) // 4)
            pri_helper.set_agent_phase(aid, PHASE_THINKING, est_prefill_toks=est_new, qos_class=QOS_NORMAL)
            pri = pri_helper.compute_priority(aid, est_new, warm_in_cpu_kv=(t > 0), qos_class=QOS_NORMAL)
            gate_wait_ms = 0.0
            if pacing_gate is not None:
                with pacing_gate.acquire(
                    aid, qos_class=QOS_NORMAL, warm_in_cpu_kv=(t > 0), priority=pri
                ) as gw_ms:
                    gate_wait_ms = gw_ms
                    eng_ms, _, _ = stream_vllm_completion(
                        base_url, model, hist, max_tokens=48, priority=pri, cache_salt=salt, agent_id=aid
                    )
            else:
                eng_ms, _, _ = stream_vllm_completion(
                    base_url, model, hist, max_tokens=48, priority=pri, cache_salt=salt, agent_id=aid
                )
            user_ms = gate_wait_ms + eng_ms
            with lock:
                eng_bucket.append(eng_ms)
                user_bucket.append(user_ms)
                gate_bucket.append(gate_wait_ms)
            pri_helper.set_agent_phase(aid, PHASE_ACTING, est_prefill_toks=1024, expected_tool_s=1.5)
            time.sleep(1.0)
        if not keep_open:
            pri_helper.set_agent_phase(aid, PHASE_CLOSED)

    def _run_sb_burst_agent(aid: str, rounds: int) -> None:
        for r in range(rounds):
            slot, wms = coord.acquire_hot(aid, timeout_s=None)
            with lock:
                w2_wakes.append(wms)
            try:
                if r == 0:
                    an = unix_json_rpc(slot.sock_path, {"op": "ANALYZE", "query": "", "max_chars": 4000})
                    if not an.get("ok"):
                        raise RuntimeError(f"ANALYZE failed: {an}")
                else:
                    coord.acquire_tool_burst_lease()
                    try:
                        pt = unix_json_rpc(slot.sock_path, {"op": "PATCH_AND_TEST", "turn_idx": r})
                        if not pt.get("ok"):
                            raise RuntimeError(f"PATCH_AND_TEST failed: {pt}")
                    finally:
                        coord.release_tool_burst_lease()
            finally:
                coord.release(aid, PHASE_IDLE)
            time.sleep(0.5)
        coord.destroy_agent(aid)

    try:
        # === WAVE 1: Heavy LLM Long-Context Wave (minimal sandbox RAM) ===
        print(f"[E3:{label}] Wave 1: {wave1_llm_n} long-context LLM agents (3 turns)...", flush=True)
        w1_t0 = time.monotonic()
        hot_survivors = [f"e3_w1_{i:03d}" for i in range(min(8, wave1_llm_n))]
        with concurrent.futures.ThreadPoolExecutor(max_workers=wave1_llm_n) as pool:
            futs = [
                pool.submit(
                    _run_llm_agent,
                    f"e3_w1_{i:03d}",
                    i % len(repos),
                    3,
                    i < len(hot_survivors),
                    w1_eng_ttfts,
                    w1_user_ttfts,
                    w1_gate_waits,
                )
                for i in range(wave1_llm_n)
            ]
            for f in futs:
                try:
                    f.result()
                except Exception as exc:
                    errors.append(f"w1:{exc}")
        w1_s = time.monotonic() - w1_t0

        # === WAVE 2: Sudden Heavy Sandbox Burst + 8 hot LLM survivors ===
        print(f"[E3:{label}] Wave 2: {wave2_sb_n} concurrent real sandboxes + {len(hot_survivors)} hot LLM survivors...", flush=True)
        w2_t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=wave2_sb_n + len(hot_survivors)) as pool:
            futs = [pool.submit(_run_sb_burst_agent, aid, 2) for aid in sb_agents]
            futs += [
                pool.submit(
                    _run_llm_agent,
                    aid,
                    idx % len(repos),
                    2,
                    False,
                    w2_hot_eng_ttfts,
                    w2_hot_user_ttfts,
                    w2_hot_gate_waits,
                )
                for idx, aid in enumerate(hot_survivors)
            ]
            for f in futs:
                try:
                    f.result()
                except Exception as exc:
                    errors.append(f"w2:{exc}")
        w2_s = time.monotonic() - w2_t0

        # === WAVE 3: Return to Heavy LLM Long-Context Wave (sandboxes destroyed -> RAM returns to KV!) ===
        print(f"[E3:{label}] Wave 3: {wave3_llm_n} long-context LLM agents (3 turns)...", flush=True)
        w3_t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=wave3_llm_n) as pool:
            futs = [
                pool.submit(
                    _run_llm_agent,
                    f"e3_w3_{i:03d}",
                    i % len(repos),
                    3,
                    False,
                    w3_eng_ttfts,
                    w3_user_ttfts,
                    w3_gate_waits,
                )
                for i in range(wave3_llm_n)
            ]
            for f in futs:
                try:
                    f.result()
                except Exception as exc:
                    errors.append(f"w3:{exc}")
        w3_s = time.monotonic() - w3_t0

        total_s = time.monotonic() - t0
        if orch is not None:
            orch.stop()
            if trace_csv:
                orch.export_trace_csv(trace_csv)
        gpu_stats = gpu_sampler.stop_and_summarize()
        cg = coord.cgroup.snapshot()
        r1, w1 = get_block_rw_bytes(block_dev)
        kv1 = scrape_vllm_kv_metrics(base_url)

        dq = max(1.0, kv1["prefix_queries"] - kv0["prefix_queries"])
        dh = max(0.0, kv1["prefix_hits"] - kv0["prefix_hits"])
        deq = max(1.0, kv1["ext_queries"] - kv0["ext_queries"])
        deh = max(0.0, kv1["ext_hits"] - kv0["ext_hits"])

        return {
            "label": label,
            "elastic": elastic,
            "total_ram_mb": total_ram_mb,
            "total_s": round(total_s, 2),
            "wave1_s": round(w1_s, 2),
            "wave2_s": round(w2_s, 2),
            "wave3_s": round(w3_s, 2),
            "w1_ttft_p50_ms": round(percentile(w1_user_ttfts, 50), 1),
            "w1_ttft_p95_ms": round(percentile(w1_user_ttfts, 95), 1),
            "w1_eng_ttft_p50_ms": round(percentile(w1_eng_ttfts, 50), 1),
            "w1_eng_ttft_p95_ms": round(percentile(w1_eng_ttfts, 95), 1),
            "w1_user_ttft_p50_ms": round(percentile(w1_user_ttfts, 50), 1),
            "w1_user_ttft_p95_ms": round(percentile(w1_user_ttfts, 95), 1),
            "w1_gate_wait_p50_ms": round(percentile(w1_gate_waits, 50), 1),
            "w1_gate_wait_p95_ms": round(percentile(w1_gate_waits, 95), 1),
            "w2_wake_p50_ms": round(percentile(w2_wakes, 50), 1),
            "w2_wake_p95_ms": round(percentile(w2_wakes, 95), 1),
            "w2_hot_ttft_p50_ms": round(percentile(w2_hot_user_ttfts, 50), 1),
            "w2_hot_eng_ttft_p50_ms": round(percentile(w2_hot_eng_ttfts, 50), 1),
            "w2_hot_user_ttft_p50_ms": round(percentile(w2_hot_user_ttfts, 50), 1),
            "w3_ttft_p50_ms": round(percentile(w3_user_ttfts, 50), 1),
            "w3_ttft_p95_ms": round(percentile(w3_user_ttfts, 95), 1),
            "w3_eng_ttft_p50_ms": round(percentile(w3_eng_ttfts, 50), 1),
            "w3_eng_ttft_p95_ms": round(percentile(w3_eng_ttfts, 95), 1),
            "w3_user_ttft_p50_ms": round(percentile(w3_user_ttfts, 50), 1),
            "w3_user_ttft_p95_ms": round(percentile(w3_user_ttfts, 95), 1),
            "w3_gate_wait_p50_ms": round(percentile(w3_gate_waits, 50), 1),
            "w3_gate_wait_p95_ms": round(percentile(w3_gate_waits, 95), 1),
            "vllm_gpu_kv_hit_pct": round(100.0 * dh / dq, 1),
            "vllm_offload_kv_hit_pct": round(100.0 * deh / deq, 1),
            "tier2_dram_chunk_hits": int(max(0.0, kv1["tier2_dram_hits"] - kv0["tier2_dram_hits"])),
            "tier3_fs_chunk_hits": int(max(0.0, kv1["tier3_fs_hits"] - kv0["tier3_fs_hits"])),
            "freezes": coord.freezes,
            "restores": coord.restores,
            "peak_live_sandboxes": coord.peak_live,
            "oom_kills": cg.oom_kill_events,
            "sb_ram_peak_mb": round(cg.memory_peak_mb, 1),
            "nvme_read_gb": round(max(0, r1 - r0) / (1024**3), 3),
            "nvme_write_gb": round(max(0, w1 - w0) / (1024**3), 3),
            "shifts_to_kv": orch.shifts_to_kv if orch else 0,
            "shifts_to_sb": orch.shifts_to_sandbox if orch else 0,
            "sb_cap_min_mb": orch.summary()["sb_cap_min_mb"] if orch else init_sb_mb,
            "sb_cap_max_mb": orch.summary()["sb_cap_max_mb"] if orch else init_sb_mb,
            "kv_target_min_mb": orch.summary()["kv_target_min_mb"] if orch else 0.0,
            "kv_target_max_mb": orch.summary()["kv_target_max_mb"] if orch else 0.0,
            "kv_used_peak_mb": orch.summary()["kv_used_peak_mb"] if orch else 0.0,
            "errors": len(errors),
            "first_error": errors[0] if errors else "",
            **gpu_stats,
        }
    finally:
        if orch is not None:
            orch.stop()
        if budget_shm is not None:
            budget_shm.close()
        gpu_sampler.stop_and_summarize()
        coord.stop()
        phase_shm.close()
        shutil.rmtree(work_dir / f"e3_{label}", ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Paper 2 E3: Live Phase-Shifting Bidirectional Burst")
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--repos-dir", default="/workspace/repos")
    ap.add_argument("--work-dir", default="/workspace/coloc_e3")
    ap.add_argument("--nvme-mount", default="/workspace")
    ap.add_argument("--total-ram-mb", type=int, default=24576)
    ap.add_argument("--kv-pinned-mb", type=int, default=1536)
    ap.add_argument("--init-sb-mb", type=int, default=11520)
    ap.add_argument("--min-sb-mb", type=int, default=3072)
    ap.add_argument("--slab-mb", type=int, default=256)
    ap.add_argument("--elastic", action="store_true")
    ap.add_argument("--max-step-slabs", type=int, default=8)
    ap.add_argument("--budget-shm", default="/dev/shm/copack_budget.shm")
    ap.add_argument("--phase-shm", default="/dev/shm/coloc_phase_table.shm")
    ap.add_argument("--trace-csv", default="")
    ap.add_argument("--wave1-llm-n", type=int, default=40)
    ap.add_argument("--wave2-sb-n", type=int, default=80)
    ap.add_argument("--wave3-llm-n", type=int, default=40)
    ap.add_argument("--pacing-max-inflight", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-csv", default="/workspace/results/paper2/e3_phase_shift.csv")
    args = ap.parse_args()

    repos = sorted([p for p in Path(args.repos_dir).iterdir() if p.is_dir() and not p.name.startswith(".")])
    row = run_phase_shift(
        label=args.label,
        base_url=args.base_url,
        model=args.model,
        repos=repos,
        work_dir=Path(args.work_dir),
        nvme_mount=args.nvme_mount,
        total_ram_mb=args.total_ram_mb,
        kv_pinned_mb=args.kv_pinned_mb,
        init_sb_mb=args.init_sb_mb,
        min_sb_mb=args.min_sb_mb,
        slab_mb=args.slab_mb,
        elastic=args.elastic,
        max_step_slabs=args.max_step_slabs,
        budget_shm_path=args.budget_shm,
        phase_shm_path=args.phase_shm,
        trace_csv=args.trace_csv,
        seed=args.seed,
        wave1_llm_n=args.wave1_llm_n,
        wave2_sb_n=args.wave2_sb_n,
        wave3_llm_n=args.wave3_llm_n,
        pacing_max_inflight=args.pacing_max_inflight,
    )
    print(json.dumps(row, indent=2), flush=True)
    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not out_p.exists()
    with out_p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_hdr:
            w.writeheader()
        w.writerow(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
