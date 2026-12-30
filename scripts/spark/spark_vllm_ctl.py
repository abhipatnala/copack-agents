#!/usr/bin/env python3
"""Clean Docker vLLM 0.35.0 launcher/cleaner for matched DGX Spark Paper 2 runs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def stop_and_clean(keep_kv_dirs: bool = False) -> None:
    subprocess.run(["docker", "rm", "-f", "vllm_spark"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    for shm_p in (
        "/dev/shm/copack_budget.shm",
        "/dev/shm/coloc_phase_table.shm",
        "/dev/shm/coloc_agent_phases.json",
        "/dev/shm/coloc_io_gate.shm",
    ):
        try:
            os.unlink(shm_p)
        except OSError:
            pass
    for p in Path("/dev/shm").glob("vllm_offload_*.mmap*"):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    if not keep_kv_dirs:
        for d in ("/workspace/kvcache", "/workspace/kvcache_spill"):
            shutil.rmtree(d, ignore_errors=True)
            Path(d).mkdir(parents=True, exist_ok=True)


def wait_vllm_ready(port: int = 8000, timeout_s: float = 300.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        # Check container is still running
        ps = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", "vllm_spark"],
            capture_output=True,
            text=True,
            check=False,
        )
        if ps.stdout.strip() != "true":
            logs = subprocess.run(["docker", "logs", "--tail", "60", "vllm_spark"], capture_output=True, text=True, check=False)
            raise RuntimeError(f"vllm_spark exited during startup:\n{logs.stdout}\n{logs.stderr}")
        try:
            with _DIRECT_OPENER.open(url, timeout=2.0) as resp:
                if 200 <= resp.status < 300:
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"vllm_spark failed to become healthy within {timeout_s}s")


def start_vllm(args: argparse.Namespace) -> None:
    stop_and_clean(keep_kv_dirs=False)
    Path(args.stats_dir).mkdir(parents=True, exist_ok=True)

    secondary_tiers: list[dict[str, Any]] = []
    if args.elastic_max_gb > 0:
        tier2: dict[str, Any] = {
            "type": "ElasticRAMSlabTierManager",
            "module_path": "copack_agents.elastic_kv_tier",
            "slab_size_bytes": int(args.elastic_slab_mb * 1024 * 1024),
            "initial_budget_bytes": int(args.elastic_init_gb * (1024**3)),
            "max_budget_bytes": int(args.elastic_max_gb * (1024**3)),
            "policy_mode": args.policy_mode,
            "proactive_reap_closed": not args.no_proactive_reap,
            "phase_shm_path": "/dev/shm/coloc_phase_table.shm",
        }
        if args.use_budget_shm:
            tier2["budget_shm_path"] = "/dev/shm/copack_budget.shm"
        if args.exclusive_spill_dir:
            tier2["spill_dir"] = args.exclusive_spill_dir
        secondary_tiers.append(tier2)

    if not args.no_nvme_tier:
        secondary_tiers.append(
            {
                "type": "fs",
                "root_dir": "/workspace/kvcache",
                "n_read_threads": 16,
                "n_write_threads": 16,
            }
        )

    extra_cfg: dict[str, Any] = {
        "spec_name": "TieringOffloadingSpec",
        "cpu_bytes_to_use": int(args.cpu_gb * (1024**3)),
        "block_size": 256,
        "secondary_tiers": secondary_tiers,
    }
    if not args.stock_lru:
        extra_cfg["eviction_policy"] = "VLLMPhaseAwareCachePolicy"
        extra_cfg["cache_policy_module_path"] = "copack_agents.vllm_phase_policy"

    kv_cfg = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": extra_cfg,
    }

    policy_stats = str(Path(args.stats_dir) / f"policy_stats_{args.run_id}.json")
    elastic_stats = str(Path(args.stats_dir) / f"elastic_stats_{args.run_id}.json")

    cmd = [
        "docker", "run", "-d", "--name", "vllm_spark",
        "--gpus", "all", "--ipc=host", "--net=host", "--pid=host",
        "-v", "/dev/shm:/dev/shm",
        "-v", "/workspace:/workspace",
        "-e", "HF_HOME=/workspace/hf_cache",
        "-e", "PYTHONPATH=/workspace/copack-agents",
        "-e", "COPACK_PHASE_SHM_PATH=/dev/shm/coloc_phase_table.shm",
        "-e", f"COPACK_POLICY_MODE={args.policy_mode}",
        "-e", f"COPACK_TIER1_POLICY_MODE={args.tier1_policy_mode or ('low_queue' if args.elastic_max_gb > 0 else args.policy_mode)}",
        "-e", f"COPACK_POLICY_STATS_OUT={policy_stats}",
        "-e", f"COPACK_ELASTIC_STATS_OUT={elastic_stats}",
    ]
    if args.use_budget_shm:
        cmd += ["-e", "COPACK_BUDGET_SHM_PATH=/dev/shm/copack_budget.shm"]

    cmd += [
        "vllm/vllm-openai:v0.35.0",
        "--model", args.model,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--max-model-len", str(args.max_model_len),
        "--gpu-memory-utilization", str(args.gpu_mem_util),
        "--scheduling-policy", args.scheduling_policy,
        "--enable-prefix-caching",
        "--enforce-eager",
        "--kv-transfer-config", json.dumps(kv_cfg),
    ]
    if args.quantization and args.quantization != "none":
        cmd += ["--quantization", args.quantization]
    if args.kv_cache_dtype and args.kv_cache_dtype != "auto":
        cmd += ["--kv-cache-dtype", args.kv_cache_dtype]
    if args.extra_vllm_args:
        cmd += args.extra_vllm_args.split()

    print(f"[spark_vllm_ctl] Launching {args.run_id}: model={args.model} stock_lru={args.stock_lru} "
          f"cpu_gb={args.cpu_gb} elastic={args.elastic_init_gb}/{args.elastic_max_gb}G "
          f"reap={not args.no_proactive_reap} excl_spill={bool(args.exclusive_spill_dir)} "
          f"fs={not args.no_nvme_tier} sched={args.scheduling_policy}", flush=True)
    subprocess.run(cmd, check=True)
    wait_vllm_ready(port=args.port, timeout_s=args.startup_timeout_s)
    print(f"[spark_vllm_ctl] READY: {args.run_id}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stop")

    p = sub.add_parser("start")
    p.add_argument("--run-id", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    p.add_argument("--quantization", default="fp8")
    p.add_argument("--kv-cache-dtype", default="fp8")
    p.add_argument("--max-model-len", type=int, default=28672)
    p.add_argument("--gpu-mem-util", type=float, default=0.30)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--scheduling-policy", choices=("fcfs", "priority"), default="priority")
    p.add_argument("--stock-lru", action="store_true")
    p.add_argument("--policy-mode", default="auto_belady")
    p.add_argument("--tier1-policy-mode", default="")
    p.add_argument("--cpu-gb", type=float, default=1.5)
    p.add_argument("--elastic-init-gb", type=float, default=0.0)
    p.add_argument("--elastic-max-gb", type=float, default=0.0)
    p.add_argument("--elastic-slab-mb", type=int, default=256)
    p.add_argument("--use-budget-shm", action="store_true")
    p.add_argument("--no-proactive-reap", action="store_true")
    p.add_argument("--exclusive-spill-dir", default="")
    p.add_argument("--no-nvme-tier", action="store_true")
    p.add_argument("--stats-dir", default="/workspace/results/paper2/stats")
    p.add_argument("--startup-timeout-s", type=float, default=300.0)
    p.add_argument("--extra-vllm-args", default="")

    args = ap.parse_args()
    if args.cmd == "stop":
        stop_and_clean(keep_kv_dirs=False)
        return 0
    start_vllm(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
