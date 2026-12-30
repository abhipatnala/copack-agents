#!/usr/bin/env python3
"""Diagnostic probe for DGX Spark / Linux unified-memory & vLLM Tier-2 readiness.

Run right after SSHing into a DGX Spark (or any Linux GPU host) to verify:
  1. Architecture, OS page size, CPU count, total RAM, GPU / unified memory state
  2. Writable cgroup v2 memory controller (`/sys/fs/cgroup`) and `/dev/kvm`
  3. Installed `vLLM` version and exact `SecondaryTierManager` / `JobMetadata` /
     `ParentContext` signatures for `ElasticRAMSlabTierManager`
"""

from __future__ import annotations

import inspect
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any


def main() -> int:
    report: dict[str, Any] = {
        "arch": platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "page_size_bytes": os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 0,
        "cpu_count": os.cpu_count(),
        "euid": os.geteuid() if hasattr(os, "geteuid") else -1,
    }

    # Memory info
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        mi: dict[str, str] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                if k in ("MemTotal", "MemAvailable", "SwapTotal"):
                    mi[k] = v.strip()
        report["meminfo"] = mi

    # cgroup v2 & /dev/kvm
    cg_root = Path("/sys/fs/cgroup")
    report["cgroup_v2_present"] = (cg_root / "cgroup.controllers").exists()
    report["cgroup_v2_writable"] = os.access(cg_root, os.W_OK)
    if (cg_root / "cgroup.controllers").exists():
        report["cgroup_controllers"] = (cg_root / "cgroup.controllers").read_text(encoding="utf-8").strip()
    report["dev_kvm_exists"] = Path("/dev/kvm").exists()
    report["dev_kvm_rw"] = os.access("/dev/kvm", os.R_OK | os.W_OK)

    # nvidia-smi
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=5.0,
        ).strip()
        report["nvidia_smi"] = smi
    except Exception as exc:
        report["nvidia_smi"] = f"unavailable: {exc}"

    # Inspect installed vLLM tiering interfaces
    vllm_info: dict[str, Any] = {}
    try:
        import vllm  # type: ignore[import-not-found]

        vllm_info["version"] = getattr(vllm, "__version__", "unknown")
        for mod_name in (
            "vllm.v1.kv_offload.tiering.base",
            "vllm.v1.kv_offload.tiering.example.manager",
            "vllm.v1.kv_offload.tiering.fs.manager",
            "vllm.v1.kv_offload.cpu.policies.lru",
        ):
            try:
                m = __import__(mod_name, fromlist=["*"])
                sigs: dict[str, str] = {}
                for attr in (
                    "SecondaryTierManager",
                    "ExampleSecondaryTierManager",
                    "FileSystemTierManager",
                    "JobMetadata",
                    "JobResult",
                    "LookupResult",
                    "ParentContext",
                    "LRUCachePolicy",
                ):
                    obj = getattr(m, attr, None)
                    if obj is not None:
                        try:
                            sigs[attr] = str(inspect.signature(obj))
                        except (TypeError, ValueError):
                            sigs[attr] = repr(obj)
                        for meth in ("lookup", "submit_store", "submit_load", "get_finished_jobs", "drain_jobs"):
                            fn = getattr(obj, meth, None)
                            if callable(fn):
                                try:
                                    sigs[f"{attr}.{meth}"] = str(inspect.signature(fn))
                                except (TypeError, ValueError):
                                    pass
                vllm_info[mod_name] = sigs
            except Exception as exc:
                vllm_info[mod_name] = f"import error: {exc}"
    except Exception as exc:
        vllm_info["installed"] = False
        vllm_info["error"] = str(exc)

    report["vllm"] = vllm_info
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
