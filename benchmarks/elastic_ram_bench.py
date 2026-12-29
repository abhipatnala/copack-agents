"""Milestone 2 Benchmark: Static Split vs. CoPack-Agents Elastic Slab Swapper (Non-Oracle).

Evaluates a phase-shifting multi-agent workload under an IDENTICAL total shared
host RAM budget (`M_total = M_kv_pinned + M_shared_elastic`) using real OS `mmap`/`munmap`
slabs, real `BudgetSHM` + `PhaseMapSHM`, real `ElasticRAMSlabTierManager.submit_store()` /
`submit_load()` worker jobs, and real live physical footprint measurement (`read_pid_rss_bytes`)
with ZERO oracle GPU-utilization hints.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from copack_agents.adapters import read_pid_rss_bytes
from copack_agents.budget_shm import BudgetSHM
from copack_agents.cgroup import CgroupV2Controller
from copack_agents.elastic_kv_tier import ElasticRAMSlabTierManager, StandaloneJobMetadata
from copack_agents.phase_shm import PhaseMapSHM
from copack_agents.rebalancer import ElasticMemoryOrchestrator, SandboxPressure, VLLMMetricsSnapshot
from copack_agents.vllm_phase_policy import PHASE_ACTING, PHASE_CLOSED, PHASE_THINKING


def current_process_rss_mb() -> float:
    """Measure live physical resident memory (MiB) on Linux (/proc) or macOS (proc_pid_rusage)."""
    b = read_pid_rss_bytes(os.getpid())
    return b / (1024.0 * 1024.0) if b > 0 else 0.0


@dataclass
class _WaveSpec:
    name: str
    steps: int
    active_sandboxes: int
    sb_rss_per_agent_mb: int
    active_kv_agents: int
    chunks_per_agent: int
    closed_agents: int


def run_local_comparison(
    total_mb: int = 512,
    pinned_mb: int = 64,
    slab_mb: int = 32,
    chunk_kb: int = 512,
    out_trace_dir: Path | None = None,
) -> dict[str, Any]:
    """Run an apples-to-apples, zero-oracle real-mmap A/B test: Static 50/50 vs. Elastic Slabs."""
    mb = 1024 * 1024
    kb = 1024
    shared_mb = total_mb - pinned_mb
    half_mb = (shared_mb // 2 // slab_mb) * slab_mb
    min_sb_mb = max(slab_mb * 2, shared_mb // 4 // slab_mb * slab_mb)

    waves = [
        _WaveSpec(
            name="wave1_llm_heavy",
            steps=10,
            active_sandboxes=2,
            sb_rss_per_agent_mb=32,
            active_kv_agents=10,
            chunks_per_agent=64,  # 10 * 64 * 512 KiB = 320 MiB live KV (> half_mb=224 MiB)
            closed_agents=2,
        ),
        _WaveSpec(
            name="wave2_sandbox_burst",
            steps=10,
            active_sandboxes=10,
            sb_rss_per_agent_mb=32,  # 320 MiB active sandbox demand (> half_mb=224 MiB)
            active_kv_agents=4,
            chunks_per_agent=32,  # 64 MiB active KV
            closed_agents=6,
        ),
        _WaveSpec(
            name="wave3_mixed_return",
            steps=10,
            active_sandboxes=3,
            sb_rss_per_agent_mb=32,
            active_kv_agents=9,
            chunks_per_agent=64,  # 288 MiB live KV again
            closed_agents=1,
        ),
    ]

    results: dict[str, Any] = {}
    payload_chunk = bytes([0xA5]) * (chunk_kb * kb)
    job_seq = 0

    for mode in ("static_split", "copack_elastic"):
        with tempfile.TemporaryDirectory(prefix=f"copack_bench_{mode}_") as td:
            tdir = Path(td)
            bshm = BudgetSHM(tdir / "budget.shm", create=True)
            pshm = PhaseMapSHM(tdir / "phases.shm", create=True)
            cg = CgroupV2Controller(
                name=f"mock_{mode}",
                memory_max_bytes=half_mb * mb,
                swap_max_bytes=0,
                mock=True,
            )

            sb_state = {"cur_bytes": 0, "freezes": 0, "stalls": 0}

            def _pre_shrink(target_sb: int) -> bool:
                limit = int(target_sb * 0.88)
                while sb_state["cur_bytes"] > limit and sb_state["cur_bytes"] >= 32 * mb:
                    sb_state["cur_bytes"] = max(0, sb_state["cur_bytes"] - 32 * mb)
                    sb_state["freezes"] += 1
                    cg.set_mock_usage(sb_state["cur_bytes"])
                return sb_state["cur_bytes"] <= limit

            orch = ElasticMemoryOrchestrator(
                total_budget_bytes=total_mb * mb,
                kv_pinned_bytes=pinned_mb * mb,
                initial_sandbox_bytes=half_mb * mb,
                min_sandbox_bytes=min_sb_mb * mb,
                min_kv_elastic_bytes=slab_mb * mb,
                slab_size_bytes=slab_mb * mb,
                step_slabs=1,
                min_interval_s=0.0,
                budget_shm=bshm,
                cgroup=cg,
                pre_shrink_hook=_pre_shrink,
            )

            tier = ElasticRAMSlabTierManager(
                slab_size_bytes=slab_mb * mb,
                slot_size_bytes=chunk_kb * kb,
                initial_budget_bytes=orch.kv_elastic_bytes,
                max_budget_bytes=(shared_mb - min_sb_mb) * mb,
                budget_shm_path=tdir / "budget.shm",
                phase_shm_path=tdir / "phases.shm",
                policy_mode="auto_belady",
                proactive_reap_closed=(mode == "copack_elastic"),
                n_workers=4,
            )

            total_kv_queries = 0
            total_kv_hits = 0
            total_nvme_spills = 0
            max_invariant_sum_mb = 0.0
            rss_samples: list[float] = []
            now_sim = 1.0

            try:
                for wave in waves:
                    for i in range(wave.active_kv_agents):
                        pshm.set_agent(
                            f"agent_{i}",
                            PHASE_ACTING if i < wave.active_sandboxes else PHASE_THINKING,
                            ts=time.monotonic(),
                            expected_tool_s=1.0,
                        )
                    for i in range(wave.active_kv_agents, wave.active_kv_agents + wave.closed_agents):
                        pshm.set_agent(f"agent_{i}", PHASE_CLOSED, ts=time.monotonic())

                    if mode == "copack_elastic":
                        tier.reap_closed_agents(compact=True)

                    for step_idx in range(wave.steps):
                        now_sim += 1.0
                        demand_sb_bytes = wave.active_sandboxes * wave.sb_rss_per_agent_mb * mb
                        sb_cap = cg.memory_max_bytes
                        usable_sb = int(sb_cap * 0.85)
                        if demand_sb_bytes > usable_sb:
                            overflow_agents = (demand_sb_bytes - usable_sb + 32 * mb - 1) // (32 * mb)
                            sb_state["stalls"] += int(overflow_agents)
                            sb_state["freezes"] += int(overflow_agents)
                            sb_state["cur_bytes"] = usable_sb
                            waiting = int(overflow_agents)
                            psi = min(15.0, float(overflow_agents) * 2.5)
                        else:
                            sb_state["cur_bytes"] = demand_sb_bytes
                            waiting = 0
                            psi = 0.0
                        cg.set_mock_usage(sb_state["cur_bytes"], psi_avg10=psi)

                        # Exercise the REAL ElasticRAMSlabTierManager submit_store/submit_load path!
                        for a_idx in range(wave.active_kv_agents):
                            aid = f"agent_{a_idx}"
                            req_ctx = type("Req", (), {"kv_transfer_params": {"agent_id": aid}})()
                            keys = [f"{aid}:blk_{c_idx}" for c_idx in range(wave.chunks_per_agent)]
                            if step_idx == 0:
                                job_seq += 1
                                tier.submit_store(
                                    StandaloneJobMetadata(
                                        job_id=job_seq,
                                        keys=keys,
                                        buffers=[payload_chunk] * len(keys),
                                        req_context=req_ctx,
                                    )
                                )
                                tier.drain_jobs()
                                tier.get_finished_jobs()
                            else:
                                bufs = [bytearray(chunk_kb * kb) for _ in keys]
                                job_seq += 1
                                tier.submit_load(
                                    StandaloneJobMetadata(
                                        job_id=job_seq,
                                        keys=keys,
                                        buffers=bufs,
                                        is_promotion=True,
                                        req_context=req_ctx,
                                    )
                                )
                                tier.drain_jobs()
                                fin = tier.get_finished_jobs()
                                total_kv_queries += len(keys)
                                res = fin[-1] if fin else None
                                if res is not None and res.success:
                                    hit_set = set(keys)
                                elif res is not None and res.successful_keys is not None:
                                    hit_set = set(res.successful_keys)
                                else:
                                    hit_set = set()
                                total_kv_hits += len(hit_set)
                                missed_keys = [k for k in keys if k not in hit_set]
                                total_nvme_spills += len(missed_keys)
                                if missed_keys:
                                    job_seq += 1
                                    tier.submit_store(
                                        StandaloneJobMetadata(
                                            job_id=job_seq,
                                            keys=missed_keys,
                                            buffers=[payload_chunk] * len(missed_keys),
                                            req_context=req_ctx,
                                        )
                                    )
                                    tier.drain_jobs()
                                    tier.get_finished_jobs()

                        tier.pool.poll_budget_shm()

                        if mode == "copack_elastic":
                            # Zero-oracle telemetry: driven STRICTLY by BudgetSHM Tier-2 fill,
                            # real evictions/misses, and live SandboxPressure!
                            for _ in range(2):
                                sb_p = SandboxPressure(
                                    memory_current_bytes=sb_state["cur_bytes"],
                                    memory_max_bytes=cg.memory_max_bytes,
                                    psi_some_avg10=psi,
                                    waiting_admitters=waiting,
                                    live_count=wave.active_sandboxes,
                                    freezes_total=sb_state["freezes"],
                                )
                                vm = VLLMMetricsSnapshot(
                                    ext_queries=float(total_kv_queries),
                                    ext_hits=float(total_kv_hits),
                                )
                                orch.step(sb_p, vm, now=now_sim)
                                tier.pool.poll_budget_shm()
                                usable_sb = int(cg.memory_max_bytes * 0.85)
                                waiting = (
                                    max(0, (demand_sb_bytes - usable_sb + 32 * mb - 1) // (32 * mb))
                                    if demand_sb_bytes > usable_sb
                                    else 0
                                )
                                psi = min(15.0, float(waiting) * 2.5) if waiting > 0 else 0.0
                                now_sim += 0.1

                        ack = bshm.read_ack()
                        total_used_budget = (
                            cg.memory_max_bytes + pinned_mb * mb + ack.allocated_kv_bytes
                        ) / float(mb)
                        if total_used_budget > max_invariant_sum_mb:
                            max_invariant_sum_mb = total_used_budget
                        assert total_used_budget <= total_mb + 0.01, (
                            f"RAM invariant violated: {total_used_budget:.1f} > {total_mb} MiB"
                        )
                        rss_samples.append(current_process_rss_mb())

                if out_trace_dir is not None and mode == "copack_elastic":
                    orch.export_trace_csv(out_trace_dir / "elastic_local_trace.csv")

                hit_pct = 100.0 * total_kv_hits / max(1, total_kv_queries)
                results[mode] = {
                    "total_budget_mb": total_mb,
                    "kv_queries": total_kv_queries,
                    "kv_dram_hits": total_kv_hits,
                    "kv_dram_hit_pct": round(hit_pct, 1),
                    "nvme_spills": total_nvme_spills,
                    "sandbox_stalls": sb_state["stalls"],
                    "sandbox_freezes": sb_state["freezes"],
                    "max_invariant_sum_mb": round(max_invariant_sum_mb, 1),
                    "orchestrator": orch.summary(),
                    "slab_pool": tier.stats(),
                    "proc_rss_peak_mb": round(max(rss_samples), 1) if rss_samples else 0.0,
                }
            finally:
                tier.shutdown()
                pshm.close()
                bshm.close()

    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="CoPack-Agents Milestone 2 Elastic RAM Sharing Benchmark")
    ap.add_argument("--total-mb", type=int, default=512)
    ap.add_argument("--pinned-mb", type=int, default=64)
    ap.add_argument("--slab-mb", type=int, default=32)
    ap.add_argument("--chunk-kb", type=int, default=512)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else None
    rep = run_local_comparison(
        total_mb=args.total_mb,
        pinned_mb=args.pinned_mb,
        slab_mb=args.slab_mb,
        chunk_kb=args.chunk_kb,
        out_trace_dir=out_dir,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
