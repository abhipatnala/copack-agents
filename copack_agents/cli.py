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
    p_vllm.add_argument("--nvme-dir", default="/mnt/nvme/coloc/kvcache")
    p_vllm.add_argument("--phase-map", default="/dev/shm/coloc_agent_phases.json")
    p_vllm.add_argument(
        "--policy-mode",
        choices=("high_queue", "low_queue", "eta_s", "auto_belady"),
        default="auto_belady",
    )

    sub.add_parser("cleanup-shm", help="Remove stale /dev/shm/vllm_offload_*.mmap* files")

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
            nvme_dir=args.nvme_dir,
            policy_mode=args.policy_mode,
        )
        try:
            out = vcfg.to_kv_transfer_config(args.phase_map)
            print(json.dumps(out, indent=2))
            print(
                f"# Configure policy via env vars: COPACK_PHASE_MAP_PATH={args.phase_map} "
                f"COPACK_POLICY_MODE={args.policy_mode}",
                file=sys.stderr,
            )
            return 0
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.cmd == "cleanup-shm":
        n = cleanup_vllm_shm()
        print(json.dumps({"removed": n}))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
