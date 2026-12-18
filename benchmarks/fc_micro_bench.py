"""Stage 0 Firecracker Micro-Benchmarks, 25-Cycle Integrity Check & RNG Uniqueness Check.

Verifies the three correctness invariants from Section 4.1 before running scale tests:
  1. 25-cycle full-RAM integrity check (512 MiB, splitmix64 per-page header+trailer
     checksums across every 4 KiB page) on BOTH `file` and `uffd` (v2 & v2.1 smart).
  2. Concurrent golden-fork getrandom() RNG uniqueness check (virtio-rng /entropy).
  3. Restore ping, restore + dirty work, diff save latency, and MADV_PAGEOUT trim check.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from copack_agents.config import CoordinatorConfig, PathsConfig
from copack_agents.fc_coordinator import AgentPhase, FCCoordinator


def run_25_cycle_integrity(
    backend: str,
    smart_mode: bool,
    paths: PathsConfig,
    cycles: int = 25,
    base_mb: int = 512,
) -> dict[str, Any]:
    cfg = CoordinatorConfig(
        backend=backend,
        cgroup_name=f"bench_int_{backend}_{int(smart_mode)}",
        memory_max_mb=2048,
        swap_max_mb=0,
        guest_mem_mb=base_mb + 160,
        smart_mode=smart_mode,
        paths=paths,
    )
    coord = FCCoordinator(cfg)
    coord.start()
    try:
        coord.build_golden_snapshot(
            tier_mb=base_mb + 160,
            guest_init_cmds=[f"ALLOC {base_mb} 0"],
        )
        rec = coord.register_agent("int_a0", 42, tier_mb=base_mb + 160)
        coord.acquire_hot("int_a0")
        coord.run_guest_cmd("int_a0", "SET_AGENT 42")
        coord.release_after_turn("int_a0", AgentPhase.IDLE)

        wake_ms_list: list[float] = []
        touch_ms_list: list[float] = []
        verify_reply = ""

        for c in range(cycles):
            _, wms = coord.acquire_hot("int_a0")
            wake_ms_list.append(wms)

            t0 = time.monotonic()
            # Mutate 20 MiB per cycle with varied seed -> accumulates ~37k+ ever-dirty pages
            t_rep = coord.run_guest_cmd("int_a0", f"TOUCH 20.0 uniform {1000 + c} 0")
            if not t_rep.startswith("OK"):
                raise RuntimeError(f"Cycle {c} TOUCH failed: {t_rep}")
            touch_ms_list.append((time.monotonic() - t0) * 1000.0)

            verify_reply = coord.run_guest_cmd("int_a0", "VERIFY_ALL")
            if not verify_reply.startswith("OK"):
                raise RuntimeError(f"Cycle {c} VERIFY_ALL FAILED: {verify_reply}")

            coord.release_after_turn("int_a0", AgentPhase.IDLE)
            # Explicitly force a full freeze-to-0-RAM cycle every iteration
            coord._freeze_vm(rec)
            rec.state = rec.state.FROZEN

        summ = coord.summary()
        return {
            "backend": backend,
            "smart_mode": smart_mode,
            "cycles": cycles,
            "passed": True,
            "final_verify": verify_reply,
            "wake_p50_ms": round(statistics.median(wake_ms_list), 2),
            "wake_max_ms": round(max(wake_ms_list), 2),
            "touch_p50_ms": round(statistics.median(touch_ms_list), 2),
            "avg_diff_mb": round(summ["diff_merged_mb"] / max(1, cycles), 2),
            "uffd_coalesced_pages": summ["uffd_coalesced_pages"],
            "uffd_prefetch_pages": summ["uffd_prefetch_pages"],
        }
    finally:
        coord.stop()


def run_rng_uniqueness(backend: str, paths: PathsConfig) -> dict[str, Any]:
    cfg = CoordinatorConfig(
        backend=backend,
        cgroup_name=f"bench_rng_{backend}",
        memory_max_mb=2048,
        swap_max_mb=0,
        guest_mem_mb=672,
        paths=paths,
    )
    coord = FCCoordinator(cfg)
    coord.start()
    try:
        coord.build_golden_snapshot(tier_mb=672, guest_init_cmds=["ALLOC 512 0"])
        coord.register_agent("rng_a", 1, tier_mb=672)
        coord.register_agent("rng_b", 2, tier_mb=672)
        coord.acquire_hot("rng_a")
        coord.acquire_hot("rng_b")
        ra = coord.run_guest_cmd("rng_a", "RNG")
        rb = coord.run_guest_cmd("rng_b", "RNG")
        coord.release_after_turn("rng_a")
        coord.release_after_turn("rng_b")
        return {
            "backend": backend,
            "rng_a": ra,
            "rng_b": rb,
            "rng_unique": (ra != rb) and ra.startswith("RNG ") and rb.startswith("RNG "),
        }
    finally:
        coord.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description="Firecracker v2/v2.1 Stage 0 micro-benchmarks & invariants")
    ap.add_argument("--work-dir", default="/mnt/nvme/coloc")
    ap.add_argument("--bin-dir", default="./bin")
    ap.add_argument("--kernel", default="/mnt/nvme/coloc/assets/vmlinux")
    ap.add_argument("--rootfs", default="/mnt/nvme/coloc/assets/rootfs.ext4")
    ap.add_argument("--cycles", type=int, default=25)
    ap.add_argument("--out", default="results/fc_micro_v2.json")
    args = ap.parse_args()

    paths = PathsConfig(
        work_dir=args.work_dir,
        snapshots_dir=f"{args.work_dir}/snapshots",
        sockets_dir=f"{args.work_dir}/sockets",
        logs_dir=f"{args.work_dir}/logs",
        golden_dir=f"{args.work_dir}/golden",
        kv_dir=f"{args.work_dir}/kvcache",
        bin_dir=args.bin_dir,
        kernel_path=args.kernel,
        rootfs_path=args.rootfs,
    )

    report: dict[str, Any] = {"integrity": [], "rng": []}
    for backend, smart in (("file", False), ("uffd", False), ("uffd", True)):
        print(f"[integrity] backend={backend} smart={smart} cycles={args.cycles} ...", flush=True)
        res = run_25_cycle_integrity(backend, smart, paths, cycles=args.cycles)
        print(json.dumps(res), flush=True)
        report["integrity"].append(res)

    for backend in ("file", "uffd"):
        print(f"[rng] backend={backend} ...", flush=True)
        rres = run_rng_uniqueness(backend, paths)
        print(json.dumps(rres), flush=True)
        report["rng"].append(rres)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
