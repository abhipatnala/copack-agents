"""Part 3 End-to-End Firecracker + Calibrated 14 MiB O_DIRECT NVMe KV Benchmark (Table 2).

Runs deterministic multi-agent traces (T5, T1, T3-64, T3-100, T2) inside a strict
10.0 GiB total host RAM budget (KV CPU tier + strict sandbox cgroup v2) comparing:
  - B0_swap_golden:      Golden-forked Linux swap (honest speed baseline)
  - V4_file_sh:          v2 File backend + shadow-cache drop + MADV_PAGEOUT
  - V4_uffd:             v2 Layered O_DIRECT UFFD (4 KiB faults, 0 swap)
  - V5_smart_uffd:       v2.1 Smart UFFD (32 KiB coalescing, hot-set prefetch,
                         PSI adaptive watermark, O_DIRECT in-cgroup merge,
                         auto_belady KV policy, deadline priority)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from copack_agents.config import CoordinatorConfig, PathsConfig, ensure_private_dir
from copack_agents.fc_coordinator import AgentPhase, FCCoordinator

from benchmarks.firecracker.density_stress import detect_block_device, get_block_rw_bytes, percentile
from benchmarks.vllm.kv_sim_server import CalibratedNVMeKVServer
from benchmarks.vllm.workloads import PROFILES, load_or_generate_trace


def run_e2e_mode(
    trace_name: str,
    profile_name: str,
    mode: str,
    kv_gb: float,
    sb_gb: float,
    paths: PathsConfig,
    nvme_mount: str,
    block_dev: str,
) -> dict[str, Any]:
    trace = load_or_generate_trace(trace_name, out_dir=Path(paths.work_dir) / "traces")
    profile = PROFILES[profile_name]

    for d in (paths.snapshots_dir, paths.sockets_dir):
        p = Path(d)
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
        ensure_private_dir(p, 0o700)

    is_swap = "swap" in mode
    backend = "uffd" if "uffd" in mode else "file"
    smart = "smart" in mode
    policy = "auto_belady" if smart else ("high_queue" if "v4" in mode.lower() else "lru")
    sched = "priority" if (smart or "srpf" in mode) else "fcfs"

    cfg = CoordinatorConfig(
        backend=backend,
        cgroup_name=f"bench_e2e_{mode}",
        memory_max_mb=int(sb_gb * 1024),
        swap_max_mb=32768 if is_swap else 0,
        high_wm_frac=0.99 if is_swap else 0.72,
        admit_cap_frac=0.995 if is_swap else 0.88,
        smart_mode=smart,
        paths=paths,
    )
    if is_swap:
        cfg.high_wm_frac = 0.96
        cfg.admit_cap_frac = 0.98
        cfg.drop_shadow_cache = False
        # Share single read-only mem.golden inode across VMs (MAP_PRIVATE CoW) so
        # Linux page cache does not duplicate golden base pages across reflink inodes.
        cfg.share_golden_file = True

    coord = FCCoordinator(cfg)

    # Pre-build golden snapshots for all tiers in trace
    tiers = sorted({int(a["guest_mem_mb"]) for a in trace["agents"]})
    for tmb in tiers:
        base_mb = tmb - 160
        coord.build_golden_snapshot(tier_mb=tmb, guest_init_cmds=[f"ALLOC {base_mb} 0"], force=False)

    kv_srv = CalibratedNVMeKVServer(
        profile=profile,
        cpu_kv_gb=kv_gb,
        nvme_dir=paths.kv_dir,
        policy=policy,
        sched=sched,
        exclusive_cpu=True,
        io_gate=coord.io_gate,
    )

    for a in trace["agents"]:
        coord.register_agent(a["agent_id"], int(a["numeric_id"]), tier_mb=int(a["guest_mem_mb"]))

    coord.cgroup.reset_peaks()
    if not is_swap:
        coord.start()

    r_start, w_start = get_block_rw_bytes(block_dev)
    t_start = time.monotonic()

    ttft_list: list[float] = []
    wake_t1_list: list[float] = []
    turn_list: list[float] = []
    errors: list[str] = []
    lock = threading.Lock()

    def _run_agent(agent: dict[str, Any]) -> None:
        aid = agent["agent_id"]
        nid = int(agent["numeric_id"])
        stagger = float(agent["stagger_s"])
        if stagger > 0:
            time.sleep(stagger)

        inited = False
        for turn in agent["turns"]:
            t_turn0 = time.monotonic()
            tidx = int(turn["turn_idx"])
            ptoks = int(turn["prompt_tokens"])
            ntoks = int(turn["new_tokens"])
            otoks = int(turn["output_tokens"])
            dirty_mb = float(turn["dirty_mb"])
            tmode = str(turn["touch_mode"])
            tslp = float(turn["tool_sleep_s"])
            idle_s = float(turn["human_idle_s"])

            # 1. THINKING: LLM call with calibrated NVMe KV tier
            kv_res = kv_srv.run_turn(aid, ptoks, ntoks, otoks)

            # 2. ACTING: Wake/keep Firecracker sandbox and run tool inside guest
            # Use observed EWMA tool duration (never pass future trace tslp oracle)
            kv_srv.set_agent_phase(aid, "ACTING", est_prefill_toks=ntoks, expected_tool_s=None)
            _, wake_ms = coord.acquire_hot(aid, timeout_s=60.0)
            try:
                if not inited:
                    coord.run_guest_cmd(aid, f"SET_AGENT {nid}", timeout_s=60.0)
                    inited = True
                slp_ms = int(tslp * 1000)
                rep = coord.run_guest_cmd(
                    aid, f"TOUCH {dirty_mb} {tmode} {1000 * nid + tidx} {slp_ms}", timeout_s=60.0
                )
                if not rep.startswith("OK"):
                    raise RuntimeError(f"{aid} turn {tidx} TOUCH failed: {rep}")
            finally:
                next_ph = AgentPhase.IDLE if idle_s > 0 else AgentPhase.THINKING
                coord.release_after_turn(
                    aid, next_phase=next_ph, expected_idle_s=max(0.5, idle_s), dirty_mb_hint=dirty_mb
                )

            kv_srv.pri_helper.observe_tool_duration(aid, tslp)
            turn_s = time.monotonic() - t_turn0
            with lock:
                if tidx >= 1:
                    ttft_list.append(kv_res.ttft_ms)
                    wake_t1_list.append(wake_ms)
                turn_list.append(turn_s)

            # 3. IDLE: Human wait
            if idle_s > 0:
                kv_srv.set_agent_phase(aid, "IDLE")
                time.sleep(idle_s)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(trace["agents"])) as pool:
            futs = [pool.submit(_run_agent, a) for a in trace["agents"]]
            for f in concurrent.futures.as_completed(futs):
                try:
                    f.result()
                except Exception as exc:
                    with lock:
                        errors.append(str(exc))

        makespan_s = time.monotonic() - t_start
        r_end, w_end = get_block_rw_bytes(block_dev)
        cg = coord.cgroup.snapshot()
        summ = coord.summary()

        total_read_mb = max(0, r_end - r_start) / (1024**2)
        total_write_mb = max(0, w_end - w_start) / (1024**2)
        kv_read_mb = kv_srv.total_nvme_read_bytes / (1024**2)
        kv_write_mb = kv_srv.total_nvme_write_bytes / (1024**2)
        sb_read_mb = max(0.0, total_read_mb - kv_read_mb)
        sb_write_mb = max(0.0, total_write_mb - kv_write_mb)

        return {
            "trace": trace_name,
            "profile": profile_name,
            "mode": mode,
            "kv_gb": kv_gb,
            "sb_gb": sb_gb,
            "sleep_floor_s": trace["sleep_floor_s"],
            "makespan_s": round(makespan_s, 2),
            "ttft_p50_ms": round(percentile(ttft_list, 50), 1),
            "ttft_p95_ms": round(percentile(ttft_list, 95), 1),
            "wait_p95_ms": round(percentile(wake_t1_list, 95), 1),
            "turn_p95_s": round(percentile(turn_list, 95), 2),
            "sb_write_mb": round(sb_write_mb, 1),
            "sb_read_mb": round(sb_read_mb, 1),
            "kv_read_mb": round(kv_read_mb, 1),
            "kv_cpu_hits": kv_srv.total_cpu_hits,
            "ram_peak_gb": round(cg.memory_peak_mb / 1024.0, 2),
            "swap_peak_gb": round(cg.swap_peak_mb / 1024.0, 2),
            "trims": summ["trims"],
            "diffs": summ["diffs_merged"],
            "restores": summ["restores"],
            "io_gate_yields": summ["io_gate_yields"],
            "oom_kills": cg.oom_kill_events,
            "errors": len(errors),
        }
    finally:
        coord.stop()
        kv_srv.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Part 3 End-to-End Firecracker + Calibrated KV Runner")
    ap.add_argument("--trace", default="T5_hetero_burst_n24")
    ap.add_argument("--profile", default="qwen25_7b_a100", choices=list(PROFILES.keys()))
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["B0_swap_golden:3.0:7.0", "V4_file_sh:6.5:3.5", "V4_uffd:5.0:5.0", "V5_smart_uffd:5.0:5.0"],
        help="List of mode:kv_gb:sb_gb triples",
    )
    ap.add_argument("--work-dir", default="/mnt/nvme/coloc")
    ap.add_argument("--nvme-mount", default="/mnt/nvme")
    ap.add_argument("--bin-dir", default="./bin")
    ap.add_argument("--kernel", default="/mnt/nvme/coloc/assets/vmlinux")
    ap.add_argument("--rootfs", default="/mnt/nvme/coloc/assets/rootfs.ext4")
    ap.add_argument("--out-csv", default="results/fc_e2e.csv")
    args = ap.parse_args()

    block_dev = detect_block_device(args.nvme_mount)
    paths = PathsConfig(
        work_dir=args.work_dir,
        snapshots_dir=f"{args.work_dir}/snapshots",
        sockets_dir=f"{args.work_dir}/sockets",
        logs_dir=f"{args.work_dir}/logs",
        golden_dir=f"{args.work_dir}/golden_e2e",
        kv_dir=f"{args.work_dir}/kvcache",
        bin_dir=args.bin_dir,
        kernel_path=args.kernel,
        rootfs_path=args.rootfs,
    )

    rows: list[dict[str, Any]] = []
    for spec in args.modes:
        parts = spec.split(":")
        mode = parts[0]
        kv_gb = float(parts[1]) if len(parts) > 1 else 3.0
        sb_gb = float(parts[2]) if len(parts) > 2 else 7.0
        print(f"\n=== E2E {args.trace} ({args.profile}) mode={mode} split={kv_gb}G/{sb_gb}G ===", flush=True)
        row = run_e2e_mode(args.trace, args.profile, mode, kv_gb, sb_gb, paths, args.nvme_mount, block_dev)
        print(json.dumps(row), flush=True)
        rows.append(row)

    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
