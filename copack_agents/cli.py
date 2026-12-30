"""CLI for host prerequisite checks (doctor), config validation, and vLLM tiering config."""

from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import resource
import sys
from pathlib import Path
from typing import Any

from .config import MODEL_KV_BYTES_PER_TOKEN, VLLMConfig, load_config


def run_doctor(nvme_mount: str = "/mnt/nvme") -> dict[str, Any]:
    """Check Linux host prerequisites and warn on common performance/stability traps."""
    checks: dict[str, Any] = {
        "os": platform.system(),
        "kernel": platform.release(),
        "warnings": [],
        "errors": [],
    }

    if platform.system() != "Linux":
        checks["warnings"].append("Host is not Linux; Firecracker /dev/kvm & cgroup v2 require Linux.")
        return checks

    # 1. /dev/kvm
    kvm_ok = os.path.exists("/dev/kvm") and os.access("/dev/kvm", os.R_OK | os.W_OK)
    checks["kvm_accessible"] = kvm_ok
    if not kvm_ok:
        checks["errors"].append("/dev/kvm not accessible (enable nested virtualization or KVM).")

    # 2. cgroup v2
    cg2_ok = Path("/sys/fs/cgroup/cgroup.controllers").exists()
    checks["cgroup_v2"] = cg2_ok
    if not cg2_ok:
        checks["errors"].append("cgroup v2 unified hierarchy not detected at /sys/fs/cgroup.")

    # 3. XFS mount options (specifically warn on -o discard!)
    mount_info = None
    try:
        for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[1] == nvme_mount:
                mount_info = {"device": parts[0], "fstype": parts[2], "options": parts[3]}
                break
    except OSError:
        pass
    checks["nvme_mount"] = mount_info
    if mount_info is None:
        checks["warnings"].append(f"Mountpoint {nvme_mount} not found in /proc/mounts.")
    else:
        opts = mount_info["options"].split(",")
        if mount_info["fstype"] != "xfs":
            checks["warnings"].append(
                f"{nvme_mount} uses {mount_info['fstype']} (XFS with reflink=1 recommended)."
            )
        if "discard" in opts:
            checks["warnings"].append(
                f"{nvme_mount} is mounted with -o discard! Online TRIM causes severe 4 KiB "
                "extent-free stalls on sparse mem.delta files. Remount with -o relatime "
                "(or -o noatime when using mtime-based KV GC) and run periodic fstrim."
            )

    # 4. File-descriptor & sysctl limits for 512-1024+ VMs
    soft_nofile, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
    checks["rlimit_nofile"] = [soft_nofile, hard_nofile]
    if hard_nofile < 65536:
        checks["warnings"].append(f"RLIMIT_NOFILE={hard_nofile} < 65536 (raise for 512+ VMs).")

    for sysctl_path, rec_min in (
        ("/proc/sys/fs/mount-max", 500000),
        ("/proc/sys/fs/file-max", 2097152),
        ("/proc/sys/vm/max_map_count", 524288),
    ):
        try:
            val = int(Path(sysctl_path).read_text(encoding="utf-8").strip())
            checks[sysctl_path] = val
            if val < rec_min:
                checks["warnings"].append(f"{sysctl_path}={val} < recommended {rec_min}")
        except (OSError, ValueError):
            pass

    # 5. Stale vLLM /dev/shm mmap files
    stale = glob.glob("/dev/shm/vllm_offload_*.mmap*")
    checks["stale_vllm_shm_files"] = len(stale)
    if stale:
        checks["warnings"].append(
            f"Found {len(stale)} stale /dev/shm/vllm_offload_*.mmap* files (run cleanup-shm)."
        )

    return checks


def cleanup_vllm_shm() -> int:
    removed = 0
    for path in glob.glob("/dev/shm/vllm_offload_*.mmap*"):
        try:
            os.unlink(path)
            removed += 1
        except OSError:
            pass
    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="copack-agents",
        description="copack-agents CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Check Linux host prerequisites and XFS mount options")
    p_doc.add_argument("--nvme-mount", default="/mnt/nvme")

    p_val = sub.add_parser("validate", help="Validate a JSON CoordinatorConfig file")
    p_val.add_argument("config_path")

    p_vllm = sub.add_parser(
        "gen-vllm-config",
        help="Generate vLLM 0.35.0 TieringOffloadingSpec JSON (guards against staging cliff)",
    )
    p_vllm.add_argument("--model", required=True)
    p_vllm.add_argument("--max-prompt-tokens", type=int, default=24576)
    p_vllm.add_argument("--cpu-gb", type=float, required=True)
    p_vllm.add_argument("--kv-bytes-per-token", type=int, default=None)
    p_vllm.add_argument(
        "--hf-config",
        default=None,
        help="Optional local HuggingFace config.json to auto-compute KV bytes/token for any LLM/VLM",
    )
    p_vllm.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Must be 1 (single-node unified-memory deployments only)",
    )
    p_vllm.add_argument(
        "--auto-align-slab",
        action="store_true",
        help="Round elastic_slab_bytes to whole KV block multiples (prevents fragmentation on 32B-70B)",
    )
    p_vllm.add_argument(
        "--kv-cache-dtype",
        choices=("auto", "bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2"),
        default="auto",
        help="KV cache dtype (fp8 halves single-prompt KV bytes for cliff calculation)",
    )
    p_vllm.add_argument("--nvme-dir", default="/mnt/nvme/coloc/kvcache")
    p_vllm.add_argument("--phase-map", default="/dev/shm/coloc_agent_phases.json")
    p_vllm.add_argument("--phase-shm", default="/dev/shm/coloc_phase_table.shm")
    p_vllm.add_argument("--budget-shm", default="/dev/shm/copack_budget.shm")
    p_vllm.add_argument(
        "--elastic-max-gb",
        type=float,
        default=0.0,
        help="Enable Tier-2 ElasticRAMSlabTierManager with this max DRAM ceiling in GiB",
    )
    p_vllm.add_argument(
        "--elastic-init-gb",
        type=float,
        default=None,
        help="Initial Tier-2 elastic slab budget in GiB (defaults to min(max, 4 slabs))",
    )
    p_vllm.add_argument(
        "--elastic-slab-mb",
        type=int,
        default=128,
        help="OS mmap slab granularity in MiB for Tier-2 elastic KV pool (default: 128)",
    )
    p_vllm.add_argument(
        "--no-nvme-tier",
        action="store_true",
        help="Omit stock inclusive NVMe fs tier (recommended with --exclusive-spill-dir)",
    )
    p_vllm.add_argument(
        "--exclusive-spill-dir",
        default=None,
        help="Enable write-on-evict exclusive NVMe spill inside Tier-2 (zero write amp for DRAM hits)",
    )
    p_vllm.add_argument(
        "--exclusive-spill-max-gb",
        type=float,
        default=None,
        help="Optional max disk quota in GiB for exclusive spill store",
    )
    p_vllm.add_argument(
        "--no-proactive-reap",
        action="store_true",
        help="Disable proactive CLOSED-agent KV slab reaping & compaction",
    )
    p_vllm.add_argument(
        "--policy-mode",
        choices=("high_queue", "low_queue", "eta_s", "auto_belady"),
        default="auto_belady",
    )

    sub.add_parser("cleanup-shm", help="Remove stale /dev/shm/vllm_offload_*.mmap* files")

    p_demo = sub.add_parser(
        "demo",
        help="Run a local (<60s, no GPU) elastic RAM breathing simulation with real mmap/munmap",
    )
    p_demo.add_argument("--fast", action="store_true", help="~10 s run (same workload, shorter ticks)")
    p_demo.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    p_demo.add_argument(
        "--no-live",
        action="store_true",
        help="print periodic snapshots instead of redrawing in place",
    )

    p_srv = sub.add_parser(
        "serve",
        help="Run drop-in OpenAI-compatible copackd proxy & elastic memory daemon",
    )
    p_srv.add_argument("--listen-host", default="127.0.0.1")
    p_srv.add_argument("--listen-port", type=int, default=8080)
    p_srv.add_argument("--backend-url", default="http://127.0.0.1:8000")
    p_srv.add_argument(
        "--backend-type",
        choices=("vllm", "llamacpp", "sglang", "ollama", "mlx", "generic"),
        default="vllm",
    )
    p_srv.add_argument(
        "--max-inflight",
        type=int,
        default=0,
        help="Static in-flight LLM request cap (default: 0 = unpaced pass-through; set >0 for static WFQ pacing)",
    )
    p_srv.add_argument(
        "--pacing-auto-engage",
        action="store_true",
        help="Opt-in: start in 0-gate bypass and self-engage engine-agnostic pacing on latency/timeout degradation",
    )
    p_srv.add_argument(
        "--pacing-use-engine-metrics",
        action="store_true",
        help="Optional fast-path: also feed backend /metrics queue/KV/preemption signals into auto-engage pacing",
    )
    p_srv.add_argument(
        "--pacing-max-inflight-kv-gb",
        type=float,
        default=0.0,
        help="Optional model-agnostic in-flight KV byte burst guard in GiB (0 = disabled)",
    )
    p_srv.add_argument("--high-qos-reserve", type=int, default=12)
    p_srv.add_argument("--batch-max-wait-s", type=float, default=45.0)
    p_srv.add_argument("--cold-max-wait-s", type=float, default=30.0)
    p_srv.add_argument("--warm-priority-boost-ms", type=float, default=10000.0)
    p_srv.add_argument("--phase-shm", default=None)
    p_srv.add_argument("--budget-shm", default=None)
    p_srv.add_argument("--elastic-total-ram-gb", type=float, default=0.0)
    p_srv.add_argument("--elastic-kv-pinned-gb", type=float, default=0.0)
    p_srv.add_argument("--elastic-init-sb-gb", type=float, default=0.0)
    p_srv.add_argument("--elastic-min-sb-gb", type=float, default=0.0)
    p_srv.add_argument("--elastic-slab-mb", type=int, default=128)
    p_srv.add_argument("--elastic-max-step-slabs", type=int, default=8)
    p_srv.add_argument(
        "--sandbox-driver",
        choices=("auto", "cgroup_v2", "posix"),
        default="auto",
    )
    p_srv.add_argument(
        "--sandbox-group",
        default="copackd_sandboxes",
        help="Sandbox cgroup v2 directory/slice name (e.g., openclaw-sandboxes.slice)",
    )
    p_srv.add_argument(
        "--max-heavy-tools",
        type=int,
        default=0,
        help="Optional concurrency cap for heavy tools via /v1/copack/tools/acquire (0 = unlimited)",
    )
    p_srv.add_argument(
        "--heavy-tool-high-reserve",
        type=int,
        default=1,
        help="Extra heavy-tool slots reserved exclusively for HIGH QoS interactive sessions",
    )
    p_srv.add_argument("--idle-close-ttl-s", type=float, default=300.0)
    p_srv.add_argument(
        "--salt-scope",
        choices=("agent", "tenant", "repo", "shared"),
        default="agent",
        help="Prefix isolation scope for cache_salt derivation (default: agent)",
    )
    p_srv.add_argument(
        "--control-token",
        default=None,
        help="Optional routine control-plane token (X-CoPack-Control-Token) protecting /v1/copack/* and /metrics without granting cross-session admin reap",
    )
    p_srv.add_argument(
        "--admin-token",
        default=None,
        help="Optional privileged admin token (X-CoPack-Admin-Token) required for cross-session admin reap (also satisfies control-plane auth if --control-token is unset)",
    )
    p_srv.add_argument(
        "--max-body-mb",
        type=int,
        default=32,
        help="Max HTTP request body size in MiB (default: 32)",
    )

    p_oc = sub.add_parser(
        "openclaw",
        help="Detect host capabilities and generate OpenClaw plugin configs (qos & elastic modes)",
    )
    oc_sub = p_oc.add_subparsers(dest="openclaw_cmd", required=True)
    p_oc_det = oc_sub.add_parser("detect", help="Inspect OS, RAM, GPU, cgroup v2, and local LLM servers")
    p_oc_det.add_argument("--no-probe", action="store_true", help="Skip localhost HTTP probes")

    p_oc_init = oc_sub.add_parser("init", help="Generate OpenClaw plugin snippet and copackd launch command")
    p_oc_init.add_argument(
        "--profile",
        choices=("auto", "qos", "elastic", "laptop", "dgx-spark"),
        default="auto",
        help="Capability profile: auto (default), qos (any OS/engine), or elastic (Linux vLLM + cgroup v2)",
    )
    p_oc_init.add_argument(
        "--backend-type",
        choices=("vllm", "llamacpp", "sglang", "ollama", "mlx", "generic"),
        default=None,
    )
    p_oc_init.add_argument("--backend-url", default=None)
    p_oc_init.add_argument("--listen-host", default="127.0.0.1")
    p_oc_init.add_argument("--listen-port", type=int, default=8089)
    p_oc_init.add_argument("--model", default=None)
    p_oc_init.add_argument("--elastic-total-ram-gb", type=float, default=32.0)
    p_oc_init.add_argument("--elastic-kv-pinned-gb", type=float, default=4.0)
    p_oc_init.add_argument("--elastic-slab-mb", type=int, default=256)
    p_oc_init.add_argument("--max-heavy-tools", type=int, default=None)
    p_oc_init.add_argument("--sandbox-slice", default="openclaw-sandboxes.slice")
    p_oc_init.add_argument("--out-dir", default=None, help="Optional directory to write snippet + start script")
    p_oc_init.add_argument("--no-probe", action="store_true", help="Skip localhost HTTP probes")

    args = parser.parse_args(argv)

    if args.cmd == "doctor":
        rep = run_doctor(args.nvme_mount)
        print(json.dumps(rep, indent=2))
        return 1 if rep["errors"] else 0

    if args.cmd == "validate":
        try:
            cfg = load_config(args.config_path)
            print(json.dumps({"valid": True, "backend": cfg.backend, "smart_mode": cfg.smart_mode}))
            return 0
        except Exception as exc:
            print(json.dumps({"valid": False, "error": str(exc)}), file=sys.stderr)
            return 1

    if args.cmd == "gen-vllm-config":
        vcfg = VLLMConfig(
            model=args.model,
            max_prompt_tokens=args.max_prompt_tokens,
            cpu_bytes_to_use=int(args.cpu_gb * (1024**3)),
            kv_bytes_per_token=args.kv_bytes_per_token or MODEL_KV_BYTES_PER_TOKEN.get(args.model),
            hf_config_path=args.hf_config,
            tensor_parallel_size=args.tensor_parallel_size,
            auto_align_slab=args.auto_align_slab,
            kv_cache_dtype=args.kv_cache_dtype,
            nvme_dir=args.nvme_dir,
            policy_mode=args.policy_mode,
            elastic_max_bytes=int(max(0.0, args.elastic_max_gb) * (1024**3)),
            elastic_initial_bytes=(
                int(max(0.0, args.elastic_init_gb) * (1024**3))
                if args.elastic_init_gb is not None
                else None
            ),
            elastic_slab_bytes=args.elastic_slab_mb * 1024 * 1024,
            budget_shm_path=args.budget_shm,
            phase_shm_path=args.phase_shm,
            include_nvme_tier=not args.no_nvme_tier,
            proactive_reap_closed=not args.no_proactive_reap,
            exclusive_spill_dir=args.exclusive_spill_dir,
            exclusive_spill_max_bytes=(
                int(args.exclusive_spill_max_gb * (1024**3))
                if args.exclusive_spill_max_gb is not None
                else None
            ),
        )
        try:
            out = vcfg.to_kv_transfer_config(args.phase_map)
            print(json.dumps(out, indent=2))
            env_hint = (
                f"# Configure policy via env vars: COPACK_PHASE_SHM_PATH={args.phase_shm} "
                f"COPACK_PHASE_MAP_PATH={args.phase_map} COPACK_POLICY_MODE={args.policy_mode}"
            )
            if args.elastic_max_gb > 0:
                env_hint += f" COPACK_BUDGET_SHM_PATH={args.budget_shm}"
            print(env_hint, file=sys.stderr)
            return 0
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.cmd == "cleanup-shm":
        n = cleanup_vllm_shm()
        print(json.dumps({"removed": n}))
        return 0

    if args.cmd == "demo":
        from .runtime.demo import main_from_args

        return main_from_args(args)

    if args.cmd == "serve":
        from .runtime.copackd import CoPackDaemon

        daemon = CoPackDaemon(
            backend_url=args.backend_url,
            backend_type=args.backend_type,
            listen_host=args.listen_host,
            listen_port=args.listen_port,
            max_inflight=args.max_inflight,
            pacing_auto_engage=args.pacing_auto_engage,
            pacing_use_engine_metrics=args.pacing_use_engine_metrics,
            pacing_max_inflight_kv_bytes=int(max(0.0, args.pacing_max_inflight_kv_gb) * (1024**3)),
            high_qos_reserve=args.high_qos_reserve,
            batch_max_wait_s=args.batch_max_wait_s,
            cold_max_wait_s=args.cold_max_wait_s,
            warm_priority_boost_ms=args.warm_priority_boost_ms,
            phase_shm_path=args.phase_shm,
            budget_shm_path=args.budget_shm,
            elastic_total_ram_bytes=int(max(0.0, args.elastic_total_ram_gb) * (1024**3)),
            elastic_kv_pinned_bytes=int(max(0.0, args.elastic_kv_pinned_gb) * (1024**3)),
            elastic_init_sb_bytes=int(max(0.0, args.elastic_init_sb_gb) * (1024**3)),
            elastic_min_sb_bytes=int(max(0.0, args.elastic_min_sb_gb) * (1024**3)),
            elastic_slab_bytes=args.elastic_slab_mb * 1024 * 1024,
            elastic_max_step_slabs=args.elastic_max_step_slabs,
            sandbox_driver_kind=args.sandbox_driver,
            sandbox_group_name=args.sandbox_group,
            max_concurrent_heavy_tools=args.max_heavy_tools,
            heavy_tool_high_reserve=args.heavy_tool_high_reserve,
            idle_close_ttl_s=args.idle_close_ttl_s,
            salt_scope=args.salt_scope,
            control_token=args.control_token,
            admin_token=args.admin_token,
            max_body_bytes=max(1, args.max_body_mb) * 1024 * 1024,
        )
        print(
            json.dumps(
                {
                    "copackd": "starting",
                    "listen": f"http://{args.listen_host}:{args.listen_port}",
                    "backend": args.backend_type,
                    "backend_url": args.backend_url,
                    "max_inflight": args.max_inflight,
                }
            ),
            flush=True,
        )
        try:
            daemon.start(background=False)
        except KeyboardInterrupt:
            pass
        finally:
            daemon.stop()
        return 0

    if args.cmd == "openclaw":
        from .integrations.openclaw import (
            detect_openclaw_environment,
            generate_openclaw_bundle,
            write_openclaw_bundle,
        )

        if args.openclaw_cmd == "detect":
            print(json.dumps(detect_openclaw_environment(probe_endpoints=not args.no_probe), indent=2))
            return 0
        if args.openclaw_cmd == "init":
            bundle = generate_openclaw_bundle(
                profile=args.profile,
                backend_type=args.backend_type,
                backend_url=args.backend_url,
                listen_host=args.listen_host,
                listen_port=args.listen_port,
                model_id=args.model,
                elastic_total_ram_gb=args.elastic_total_ram_gb,
                elastic_kv_pinned_gb=args.elastic_kv_pinned_gb,
                elastic_slab_mb=args.elastic_slab_mb,
                max_heavy_tools=args.max_heavy_tools,
                sandbox_cgroup_slice=args.sandbox_slice,
                probe_endpoints=not args.no_probe,
            )
            if args.out_dir:
                bundle["written_files"] = write_openclaw_bundle(bundle, args.out_dir)
            print(json.dumps(bundle, indent=2))
            return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
