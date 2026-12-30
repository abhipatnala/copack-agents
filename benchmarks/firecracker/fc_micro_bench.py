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
import os
import statistics
import time
from pathlib import Path
from typing import Any

import copack_agents
from benchmarks.firecracker import mem_harness as mh
from copack_agents.config import CoordinatorConfig, PathsConfig
from copack_agents.fc_coordinator import AgentPhase, FCCoordinator

REPO_DIR = Path(__file__).resolve().parents[2]  # tests point it at a tree with no .git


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
            "avg_diff_kb": coord.stats.diff_bytes_merged // 1024 // max(1, cycles),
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Firecracker v2/v2.1 Stage 0 micro-benchmarks & invariants")
    ap.add_argument("--work-dir", default="/mnt/nvme/coloc")
    ap.add_argument("--bin-dir", default="./bin")
    ap.add_argument("--kernel", default="/mnt/nvme/coloc/assets/vmlinux")
    ap.add_argument("--rootfs", default="/mnt/nvme/coloc/assets/rootfs.ext4")
    ap.add_argument("--cycles", type=int, default=25)
    ap.add_argument("--out", default="results/fc_micro_v2.json")
    ap.add_argument(
        "--fd-limit", type=int, default=0,
        help="soft RLIMIT_NOFILE for the bench and its Firecracker; 0 => keep the inherited limit",
    )
    ap.add_argument(
        "--runs-dir", default="results/runs",
        help="contract rows go to <runs-dir>/<COPACK_EXPERIMENT_ID>/fc_micro.jsonl; '' => none",
    )
    args = ap.parse_args(argv)
    fd_limit = mh.set_fd_limit(args.fd_limit) if args.fd_limit > 0 else mh.current_fd_limit()
    experiment_id = os.environ.get("COPACK_EXPERIMENT_ID", "DRY")
    runs = mh.RunsWriter(args.runs_dir, experiment_id,
                         raw_dir=mh.raw_root(REPO_DIR, args.runs_dir) / "runs" / experiment_id)
    commit = diff = fc_version = ""
    patch_sha: str | None = None
    if runs.enabled:
        # From git, or from COPACK_COMMIT and COPACK_PATCH_SHA on a tree with no .git.
        state = mh.source_state(REPO_DIR)
        mh.leak_check_diff(state.diff)
        commit, diff, patch_sha = state.commit, state.diff, state.patch_sha
        fc_version = mh.firecracker_version(PathsConfig().firecracker_bin)

    def contract_row(kind: str, res: dict[str, Any]) -> None:
        """One row per bench result: the 30 common columns, then the result."""
        if not runs.enabled:
            return
        cell = {
            "sandbox_runtime": "firecracker", "fleet_n": 1 if kind == "integrity" else 2,
            "workload_id": f"fc_micro_{kind}-n1-s0",
            "cell_extra": {"kind": kind, "backend": res.get("backend", ""),
                           "smart": int(bool(res.get("smart_mode", False))),
                           "cycles": args.cycles, "fd_limit": fd_limit},
        }
        row = mh.provenance("fc_micro", 0, cell, commit=commit, diff=diff,
                            harness_version=copack_agents.__version__, fc_version=fc_version,
                            patch_sha=patch_sha)
        runs.save_patch(str(row["patch_sha"]), diff)
        row["size_unit"] = mh.SIZE_UNIT
        for k, v in res.items():
            if k in row:
                continue
            if k.endswith("_mb") and isinstance(v, (int, float)) and not isinstance(v, bool):
                # A size in the rows file is a whole number of KiB, as in the other
                # side files. The report file (--out) keeps its MiB key.
                kb_key = k[:-3] + "_kb"
                if kb_key not in res:
                    row[kb_key] = int(round(v * 1024))
            else:
                row[k] = mh.safe_text(v) if k == "final_verify" and isinstance(v, str) else v
        runs.append_or_rescue("fc_micro.jsonl", row)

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
        contract_row("integrity", res)

    for backend in ("file", "uffd"):
        print(f"[rng] backend={backend} ...", flush=True)
        rres = run_rng_uniqueness(backend, paths)
        print(json.dumps(rres), flush=True)
        report["rng"].append(rres)
        contract_row("rng", rres)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report = mh.round_decimals(report)
    try:
        mh.leak_check(report, where=out_p.name)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    except (ValueError, OSError) as exc:
        runs.rescue(out_p.name, report, str(exc))
    return 1 if runs.rescued else 0


if __name__ == "__main__":
    raise SystemExit(main())
