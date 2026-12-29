"""Part 4 Progressive Density Stress Ramp (Table 1 reproduction + v2.1 smart comparison).

Runs inside a strict 5.0 GiB (5,120 MiB) cgroup v2 cap with 8 concurrent workers:
  - Calibrated C workload (36.5 MiB unique dirty/VM, cap N = 1,024)
  - Real Alpine Python microVMs (260 stdlib files + 120 ASTs + SHA-256 VERIFY, cap N = 512)

Supported modes:
  Unscheduled baselines (no freeze/exit; all VMs stay alive inside 5 GiB cgroup):
    - S0_noswap_unique      (fresh boot, 0 GiB swap)
    - S3_swap_32g_unique    (fresh boot, 32 GiB swap)
    - S0_noswap_golden      (shared golden base, 0 GiB swap)
    - S1_swap_8g_golden     (shared golden base, 8 GiB swap)
    - S2_swap_32g_golden    (shared golden base, 32 GiB swap)
  Scheduled modes (0 GiB swap):
    - V2_file_noswap        (v2 File backend + shadow drop + MADV_PAGEOUT)
    - V2_uffd_noswap        (v2 Layered O_DIRECT UFFD, 4 KiB demand faults)
    - V2_smart_uffd_noswap  (v2.1 Smart UFFD: adaptive 32 KiB coalescing, hot-set
                             prefetch, PSI adaptive watermark, O_DIRECT in-cgroup merge)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import random
import resource
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from copack_agents.cgroup import CgroupV2Controller, read_host_mem_available_bytes
from copack_agents.config import CoordinatorConfig, PathsConfig, ensure_private_dir
from copack_agents.fc_coordinator import (
    AgentPhase,
    FCCoordinator,
    fc_api_request,
    vsock_rpc,
    wait_file,
    wait_guest_ready,
)

MILESTONES = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def get_df_used_bytes(mount_path: str) -> int:
    try:
        out = subprocess.check_output(
            ["df", "-B1", "--output=used", mount_path], text=True
        ).strip().splitlines()
        return int(out[-1].strip())
    except Exception:
        return 0


def get_block_rw_bytes(block_dev: str) -> tuple[int, int]:
    """Read (bytes_read, bytes_written) from /sys/block/<dev>/stat (sectors * 512)."""
    if not block_dev:
        return 0, 0
    stat_p = Path(f"/sys/block/{block_dev}/stat")
    try:
        fields = stat_p.read_text(encoding="utf-8").split()
        # Field 2 = sectors read, Field 6 = sectors written
        return int(fields[2]) * 512, int(fields[6]) * 512
    except Exception:
        return 0, 0


def detect_block_device(mount_path: str) -> str:
    """Resolve the underlying physical block device (e.g. nvme0n1) for any path or mountpoint.

    Uses `findmnt -T` (handles subdirectories on root/LVM/dm-crypt mounts) and peels
    device-mapper / partition layers via `lsblk -no PKNAME` until `/sys/block/<dev>/stat` exists.
    """
    try:
        out = subprocess.check_output(
            ["findmnt", "-T", mount_path, "-n", "-o", "SOURCE"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if not out:
            return ""
        # Handle btrfs/bind source syntax like /dev/mapper/gwt-i-49014a913b[/ws]
        src = out.split("[", 1)[0].strip()
        src_name = Path(src).name

        # 1. Check device-mapper names (/sys/block/dm-*/dm/name) first — gives exact per-volume
        #    I/O counters on LVM/dm-crypt/multi-tenant NVMe mounts (e.g., DGX Spark /workspace).
        sys_block = Path("/sys/block")
        if sys_block.exists():
            for dm_dir in sorted(sys_block.glob("dm-*")):
                try:
                    if (dm_dir / "dm" / "name").read_text(encoding="utf-8").strip() == src_name:
                        if (dm_dir / "stat").exists():
                            return dm_dir.name
                except OSError:
                    continue

        cur = src
        for _ in range(6):
            name = Path(cur).name
            try:
                pk = subprocess.check_output(
                    ["lsblk", "-no", "PKNAME", cur],
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip().splitlines()
                parent = pk[0].strip() if pk else ""
            except Exception:
                parent = ""
            if parent:
                cur = f"/dev/{parent}" if not parent.startswith("/") else parent
                continue
            if Path(f"/sys/block/{name}/stat").exists():
                return name
            break

        dev = Path(cur).name
        for cand in (dev, dev.rstrip("0123456789").rstrip("p")):
            if cand and Path(f"/sys/block/{cand}/stat").exists():
                return cand
    except Exception:
        pass
    return ""


def raise_host_limits() -> None:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(max(65536, soft), hard if hard != resource.RLIM_INFINITY else 65536)
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (OSError, ValueError):
        pass


class UnscheduledBaselineRunner:
    """Spawns Firecracker VMs directly inside the strict 5.0 GiB cgroup without freezing."""

    def __init__(
        self,
        mode: str,
        workload: str,
        paths: PathsConfig,
        memory_max_mb: int,
        swap_max_mb: int,
        guest_mem_mb: int,
        golden_vmstate: Path | None,
        golden_mem: Path | None,
    ) -> None:
        self.mode = mode
        self.workload = workload
        self.paths = paths
        self.guest_mem_mb = guest_mem_mb
        self.use_golden = "golden" in mode
        self.golden_vmstate = golden_vmstate
        self.golden_mem = golden_mem

        self.slot_dir = ensure_private_dir(Path(paths.work_dir) / "slot", 0o700)
        self.slot_vsock = self.slot_dir / "vsock.sock"

        self.cgroup = CgroupV2Controller(
            name=f"bench_base_{workload}_{mode}_{int(time.time())}",
            memory_max_bytes=memory_max_mb * 1024 * 1024,
            swap_max_bytes=swap_max_mb * 1024 * 1024,
        )
        self.cgroup.setup()
        self.cgroup.reset_peaks()

        self._lock = threading.Lock()
        self._procs: dict[str, tuple[subprocess.Popen[bytes], Path]] = {}

    def launch_and_init(self, idx: int) -> float:
        aid = f"a{idx:04d}"
        sock_dir = ensure_private_dir(Path(self.paths.sockets_dir) / aid, 0o700)
        api_sock = sock_dir / "api.sock"
        vsock = sock_dir / "vsock.sock"
        for p in (api_sock, vsock):
            p.unlink(missing_ok=True)

        t0 = time.monotonic()
        cmd = [
            "unshare", "-m", "--propagation", "private", "--",
            "sh", "-c", 'mount --bind "$1" "$2" && exec "$3" --api-sock "$4"', "_",
            str(sock_dir), str(self.slot_dir), self.paths.firecracker_bin, str(api_sock),
        ]
        proc = self.cgroup.spawn_in_cgroup(cmd)
        with self._lock:
            self._procs[aid] = (proc, vsock)

        wait_file(api_sock, proc, timeout_s=60.0)
        if self.use_golden:
            assert self.golden_vmstate and self.golden_mem
            # Shared read-only base File mapping (MAP_PRIVATE CoW inside Firecracker)
            body = {
                "snapshot_path": str(self.golden_vmstate),
                "mem_backend": {"backend_type": "File", "backend_path": str(self.golden_mem)},
                "resume_vm": True,
            }
            st, raw = fc_api_request(api_sock, "PUT", "/snapshot/load", body, timeout=60.0)
            if st >= 300:
                raise RuntimeError(f"snapshot/load failed ({st}): {raw}")
            wait_guest_ready(vsock, 5252, proc, timeout_s=60.0)
        else:
            for ep, payload in (
                ("/boot-source", {"kernel_image_path": self.paths.kernel_path, "boot_args": "console=ttyS0 reboot=k panic=1 pci=off quiet init=/sbin/init"}),
                ("/drives/rootfs", {"drive_id": "rootfs", "path_on_host": self.paths.rootfs_path, "is_root_device": True, "is_read_only": True}),
                ("/machine-config", {"vcpu_count": 1, "mem_size_mib": self.guest_mem_mb}),
                ("/entropy", {}),
                ("/vsock", {"guest_cid": 3, "uds_path": str(self.slot_vsock)}),
                ("/actions", {"action_type": "InstanceStart"}),
            ):
                st, raw = fc_api_request(api_sock, "PUT", ep, payload, timeout=60.0)
                if st >= 300:
                    raise RuntimeError(f"boot {ep} failed ({st}): {raw}")
            wait_guest_ready(vsock, 5252, proc, timeout_s=60.0)
            if self.workload == "calib_c":
                rep = vsock_rpc(vsock, 5252, f"ALLOC 512 {idx + 1}", timeout_s=60.0)
                if not rep.startswith("OK"):
                    raise RuntimeError(f"ALLOC failed: {rep}")
            else:
                rep = vsock_rpc(vsock, 5252, f"PRELOAD {idx + 1}", timeout_s=60.0)
                if not rep.startswith("OK"):
                    raise RuntimeError(f"PRELOAD failed: {rep}")

        wake_ms = (time.monotonic() - t0) * 1000.0
        # Perform Turn-1 unique work
        if self.workload == "calib_c":
            if self.use_golden:
                rep = vsock_rpc(vsock, 5252, f"SET_AGENT {idx + 1}", timeout_s=60.0)
                if not rep.startswith("OK"):
                    raise RuntimeError(f"SET_AGENT failed: {rep}")
            rep = vsock_rpc(vsock, 5252, f"TOUCH 36.5 uniform {10000 + idx} 0", timeout_s=60.0)
            if not rep.startswith("OK"):
                raise RuntimeError(f"TOUCH failed: {rep}")
        else:
            rep = vsock_rpc(vsock, 5252, f"TURN1 {idx + 1}", timeout_s=60.0)
            if not rep.startswith("OK"):
                raise RuntimeError(f"TURN1 failed: {rep}")
        return wake_ms

    def rewake_and_verify(self, idx: int) -> float:
        aid = f"a{idx:04d}"
        with self._lock:
            proc, vsock = self._procs[aid]
        if proc.poll() is not None:
            raise RuntimeError(f"Parked VM {aid} exited unexpectedly ({proc.returncode})")
        t0 = time.monotonic()
        cmd = "VERIFY_DIRTY" if self.workload == "calib_c" else f"VERIFY {idx + 1}"
        rep = vsock_rpc(vsock, 5252, cmd, timeout_s=60.0)
        if not rep.startswith("OK"):
            raise RuntimeError(f"VERIFY failed for {aid}: {rep}")
        wake_ms = (time.monotonic() - t0) * 1000.0
        if self.workload == "calib_c":
            rep2 = vsock_rpc(vsock, 5252, f"TOUCH 4.0 uniform {50000 + idx} 0", timeout_s=60.0)
        else:
            rep2 = vsock_rpc(vsock, 5252, f"MUTATE {idx + 1} 2", timeout_s=60.0)
        if not rep2.startswith("OK"):
            raise RuntimeError(f"Mutate failed for {aid}: {rep2}")
        return wake_ms

    def count_alive(self) -> int:
        with self._lock:
            return sum(1 for p, _ in self._procs.values() if p.poll() is None)

    def cleanup(self) -> None:
        self.cgroup.kill_all()
        with self._lock:
            for p, _ in self._procs.values():
                try:
                    p.kill()
                    p.wait(timeout=10.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self._procs.clear()
        try:
            self.cgroup.path.rmdir()
        except OSError:
            pass


def run_density_mode(
    mode: str,
    workload: str,
    max_vms: int,
    concurrency: int,
    memory_max_mb: int,
    paths: PathsConfig,
    nvme_mount: str,
    block_dev: str,
    csv_writer: csv.DictWriter[str],
    csv_file: Any,
) -> dict[str, Any]:
    raise_host_limits()
    rng = random.Random(42)

    # Clean per-run agent dirs
    for d in (paths.snapshots_dir, paths.sockets_dir):
        p = Path(d)
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
        ensure_private_dir(p, 0o700)

    is_scheduled = mode.startswith("V2_")
    swap_mb = 0
    if "swap_8g" in mode:
        swap_mb = 8192
    elif "swap_32g" in mode:
        swap_mb = 32768

    guest_mem_mb = 672  # 512 MiB base + 160 MiB kernel headroom
    golden_cmds = ["ALLOC 512 0"] if workload == "calib_c" else ["PRELOAD 0"]

    # Build/reuse golden snapshot first (outside df delta measurement!)
    tmp_cfg = CoordinatorConfig(
        backend="uffd",
        cgroup_name="bench_golden_build",
        memory_max_mb=4096,
        swap_max_mb=0,
        guest_mem_mb=guest_mem_mb,
        paths=paths,
    )
    golden_coord = FCCoordinator(tmp_cfg)
    g_vmstate, g_mem = golden_coord.build_golden_snapshot(
        tier_mb=guest_mem_mb, guest_init_cmds=golden_cmds, force=False
    )
    golden_coord.stop()

    df_start = get_df_used_bytes(nvme_mount)
    r_start, w_start = get_block_rw_bytes(block_dev)
    mem_avail_start = read_host_mem_available_bytes()
    t_run_start = time.monotonic()

    wake_latencies_ms: list[float] = []
    launched_ids: list[int] = []
    failure_reason = "None (cap)"
    max_ok = 0

    coord: FCCoordinator | None = None
    base_runner: UnscheduledBaselineRunner | None = None

    if is_scheduled:
        backend = "file" if "file" in mode else "uffd"
        smart = "smart" in mode
        cfg = CoordinatorConfig(
            backend=backend,
            cgroup_name=f"bench_fc2_{workload}_{mode}_{int(time.time())}",
            memory_max_mb=memory_max_mb,
            swap_max_mb=0,
            guest_mem_mb=guest_mem_mb,
            smart_mode=smart,
            paths=paths,
        )
        coord = FCCoordinator(cfg)
        coord.register_golden_snapshot(guest_mem_mb, g_vmstate, g_mem)
        coord.cgroup.reset_peaks()
        coord.start()
        for i in range(max_vms):
            coord.register_agent(f"a{i:04d}", i + 1, tier_mb=guest_mem_mb)
    else:
        base_runner = UnscheduledBaselineRunner(
            mode=mode,
            workload=workload,
            paths=paths,
            memory_max_mb=memory_max_mb,
            swap_max_mb=swap_mb,
            guest_mem_mb=guest_mem_mb,
            golden_vmstate=g_vmstate,
            golden_mem=g_mem,
        )

    def _record_milestone(n_done: int, status: str) -> dict[str, Any]:
        cg = coord.cgroup.snapshot() if coord else base_runner.cgroup.snapshot()  # type: ignore[union-attr]
        live = coord.live_vm_count() if coord else base_runner.count_alive()     # type: ignore[union-attr]
        df_now = get_df_used_bytes(nvme_mount)
        r_now, w_now = get_block_rw_bytes(block_dev)
        row = {
            "workload": workload,
            "mode": mode,
            "n_ok": n_done,
            "status": status,
            "live_vms": live,
            "ram_cur_mb": round(cg.memory_current_mb, 1),
            "ram_peak_mb": round(cg.memory_peak_mb, 1),
            "swap_peak_mb": round(cg.swap_peak_mb, 1),
            "kernel_mb": round(cg.kernel_mb, 1),
            "pagetables_mb": round(cg.pagetables_bytes / (1024**2), 1),
            "slab_mb": round(cg.slab_bytes / (1024**2), 1),
            "shmem_mb": round(cg.shmem_mb, 1),
            "oom_kills": cg.oom_kill_events,
            "disk_delta_gb": round(max(0, df_now - df_start) / (1024**3), 2),
            "ssd_read_gb": round(max(0, r_now - r_start) / (1024**3), 2),
            "ssd_write_gb": round(max(0, w_now - w_start) / (1024**3), 2),
            "wake_p50_ms": round(percentile(wake_latencies_ms, 50), 1),
            "wake_p95_ms": round(percentile(wake_latencies_ms, 95), 1),
            "wake_max_ms": round(max(wake_latencies_ms) if wake_latencies_ms else 0.0, 1),
            "elapsed_s": round(time.monotonic() - t_run_start, 2),
            "coord_rss_mb": round(coord.stats.peak_coord_rss_mb, 1) if coord else 0.0,
            "uffd_rss_mb": round(coord.stats.peak_uffd_total_rss_mb, 1) if coord else 0.0,
            "host_avail_drop_gb": round(
                max(0, mem_avail_start - read_host_mem_available_bytes()) / (1024**3), 2
            ),
        }
        csv_writer.writerow(row)
        csv_file.flush()
        print(
            f"[{workload}/{mode}] N={n_done} ({status}) live={live} "
            f"ram={row['ram_cur_mb']}/{row['ram_peak_mb']} MiB kern={row['kernel_mb']} MiB "
            f"oom={row['oom_kills']} disk={row['disk_delta_gb']} GiB read={row['ssd_read_gb']} GiB "
            f"wake_p50/95={row['wake_p50_ms']}/{row['wake_p95_ms']} ms t={row['elapsed_s']}s",
            flush=True,
        )
        return row

    stop_flag = threading.Event()
    err_lock = threading.Lock()
    first_err: list[str] = []

    def _launch_one(idx: int) -> float:
        if stop_flag.is_set():
            return 0.0
        if coord is not None:
            aid = f"a{idx:04d}"
            _, wms = coord.acquire_hot(aid, timeout_s=60.0)
            try:
                if workload == "calib_c":
                    rep0 = coord.run_guest_cmd(aid, f"SET_AGENT {idx + 1}", timeout_s=60.0)
                    if not rep0.startswith("OK"):
                        raise RuntimeError(f"SET_AGENT failed: {rep0}")
                    rep = coord.run_guest_cmd(aid, f"TOUCH 36.5 uniform {10000 + idx} 0", timeout_s=60.0)
                    if not rep.startswith("OK"):
                        raise RuntimeError(f"TOUCH failed: {rep}")
                else:
                    rep = coord.run_guest_cmd(aid, f"TURN1 {idx + 1}", timeout_s=60.0)
                    if not rep.startswith("OK"):
                        raise RuntimeError(f"TURN1 failed: {rep}")
            finally:
                coord.release_after_turn(aid, AgentPhase.IDLE, expected_idle_s=60.0, dirty_mb_hint=36.5)
            return wms
        else:
            assert base_runner is not None
            return base_runner.launch_and_init(idx)

    def _rewake_one(idx: int) -> float:
        if coord is not None:
            aid = f"a{idx:04d}"
            _, wms = coord.acquire_hot(aid, timeout_s=60.0)
            try:
                vcmd = "VERIFY_DIRTY" if workload == "calib_c" else f"VERIFY {idx + 1}"
                vrep = coord.run_guest_cmd(aid, vcmd, timeout_s=60.0)
                if not vrep.startswith("OK"):
                    raise RuntimeError(f"VERIFY failed on {aid}: {vrep}")
                mcmd = (
                    f"TOUCH 4.0 uniform {50000 + idx} 0"
                    if workload == "calib_c"
                    else f"MUTATE {idx + 1} 2"
                )
                mrep = coord.run_guest_cmd(aid, mcmd, timeout_s=60.0)
                if not mrep.startswith("OK"):
                    raise RuntimeError(f"Mutate failed on {aid}: {mrep}")
            finally:
                coord.release_after_turn(aid, AgentPhase.IDLE, expected_idle_s=60.0)
            return wms
        else:
            assert base_runner is not None
            return base_runner.rewake_and_verify(idx)

    try:
        # Wave-based concurrent launches (chunks of 8 matching concurrency=8)
        idx = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            while idx < max_vms and not stop_flag.is_set():
                batch = list(range(idx, min(max_vms, idx + concurrency)))
                futs = {pool.submit(_launch_one, i): i for i in batch}
                for fut in concurrent.futures.as_completed(futs):
                    i = futs[fut]
                    try:
                        wms = fut.result()
                        wake_latencies_ms.append(wms)
                        launched_ids.append(i)
                        max_ok += 1
                    except Exception as exc:
                        with err_lock:
                            if not first_err:
                                first_err.append(f"N={i + 1}: {exc}")
                        stop_flag.set()

                # Check cgroup OOM kills immediately
                cg_now = coord.cgroup.snapshot() if coord else base_runner.cgroup.snapshot()  # type: ignore[union-attr]
                if cg_now.oom_kill_events > 0:
                    with err_lock:
                        if not first_err:
                            first_err.append(f"OOM ({cg_now.oom_kill_events} kills) at N={max_ok + 1}")
                    stop_flag.set()
                    break

                idx += len(batch)

                # Every 16th launch: re-wake and verify a random VM from oldest half!
                if not stop_flag.is_set() and len(launched_ids) >= 16 and (idx % 16 == 0):
                    oldest_half = launched_ids[: max(1, len(launched_ids) // 2)]
                    pick = rng.choice(oldest_half)
                    try:
                        rw_ms = _rewake_one(pick)
                        wake_latencies_ms.append(rw_ms)
                    except Exception as exc:
                        with err_lock:
                            if not first_err:
                                first_err.append(f"Rewake a{pick:04d} at N={max_ok}: {exc}")
                        stop_flag.set()
                        break

                if not stop_flag.is_set() and idx in MILESTONES:
                    _record_milestone(max_ok, "ok")

        # Final random integrity verification sweep for modes reaching the cap
        final_verified = 0
        final_target = 100 if workload == "calib_c" else 64
        if not stop_flag.is_set() and max_ok >= max_vms:
            half = max_ok // 2
            sample_old = rng.sample(range(0, half), min(final_target // 2, half))
            sample_new = rng.sample(range(half, max_ok), min(final_target - len(sample_old), max_ok - half))
            for pick in sample_old + sample_new:
                try:
                    rw_ms = _rewake_one(pick)
                    wake_latencies_ms.append(rw_ms)
                    final_verified += 1
                except Exception as exc:
                    failure_reason = f"Final VERIFY failed a{pick:04d}: {exc}"
                    stop_flag.set()
                    break
        elif first_err:
            failure_reason = first_err[0]

        final_row = _record_milestone(max_ok, f"DONE:{failure_reason}" if stop_flag.is_set() else f"CAP_OK:{final_verified}/{final_target}")
        if coord is not None:
            final_row["coordinator_summary"] = coord.summary()
        return final_row
    finally:
        if coord is not None:
            coord.stop()
        if base_runner is not None:
            base_runner.cleanup()


def main() -> int:
    ap = argparse.ArgumentParser(description="Part 4 progressive density stress ramp (strict 5 GiB cgroup v2)")
    ap.add_argument("--workload", choices=("calib_c", "py314"), default="calib_c")
    ap.add_argument(
        "--modes",
        nargs="+",
        default=[
            "S0_noswap_unique",
            "S0_noswap_golden",
            "S1_swap_8g_golden",
            "V2_file_noswap",
            "V2_uffd_noswap",
            "V2_smart_uffd_noswap",
        ],
    )
    ap.add_argument("--max-vms", type=int, default=0, help="0 => 1024 for calib_c, 512 for py314")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--memory-max-mb", type=int, default=5120)
    ap.add_argument("--work-dir", default="/mnt/nvme/coloc")
    ap.add_argument("--nvme-mount", default="/mnt/nvme")
    ap.add_argument("--bin-dir", default="./bin")
    ap.add_argument("--kernel", default="/mnt/nvme/coloc/assets/vmlinux")
    ap.add_argument("--rootfs", default="/mnt/nvme/coloc/assets/rootfs.ext4")
    ap.add_argument("--out-csv", default="results/density_stress.csv")
    args = ap.parse_args()

    max_vms = args.max_vms or (1024 if args.workload == "calib_c" else 512)
    block_dev = detect_block_device(args.nvme_mount)
    paths = PathsConfig(
        work_dir=args.work_dir,
        snapshots_dir=f"{args.work_dir}/snapshots",
        sockets_dir=f"{args.work_dir}/sockets",
        logs_dir=f"{args.work_dir}/logs",
        golden_dir=f"{args.work_dir}/golden_{args.workload}",
        kv_dir=f"{args.work_dir}/kvcache",
        bin_dir=args.bin_dir,
        kernel_path=args.kernel,
        rootfs_path=args.rootfs,
    )

    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "workload", "mode", "n_ok", "status", "live_vms",
        "ram_cur_mb", "ram_peak_mb", "swap_peak_mb",
        "kernel_mb", "pagetables_mb", "slab_mb", "shmem_mb", "oom_kills",
        "disk_delta_gb", "ssd_read_gb", "ssd_write_gb",
        "wake_p50_ms", "wake_p95_ms", "wake_max_ms", "elapsed_s",
        "coord_rss_mb", "uffd_rss_mb", "host_avail_drop_gb",
    ]

    summary_rows: list[dict[str, Any]] = []
    with out_p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for mode in args.modes:
            print(f"\n=== Running density ramp: workload={args.workload} mode={mode} max_vms={max_vms} ===", flush=True)
            row = run_density_mode(
                mode=mode,
                workload=args.workload,
                max_vms=max_vms,
                concurrency=args.concurrency,
                memory_max_mb=args.memory_max_mb,
                paths=paths,
                nvme_mount=args.nvme_mount,
                block_dev=block_dev,
                csv_writer=writer,
                csv_file=f,
            )
            summary_rows.append(row)

    summary_json = out_p.with_suffix(".summary.json")
    summary_json.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"\nSaved CSV to {out_p} and summary to {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
