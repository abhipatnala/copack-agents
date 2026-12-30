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
  Other ways to park an idle VM, under the same reaper, admission and cap
  (benchmarks/mem_modes.py; not in the default list):
    - V2_fullsnap_noswap    (stock Firecracker Full snapshot + exit + File restore)
    - V2_keepalive_noswap   (keep-alive delta: pause, same layered delta, trim, process kept)
    - V2_teardown_noswap    (kill and drop; a wake forks fresh and redoes the first turn)
  A swap baseline may also be named S_swap_<N>g_golden, or S_swap_golden with --swap-gb.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import logging
import os
import random
import re
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import copack_agents
from benchmarks.firecracker import fault_plan
from benchmarks.firecracker import mem_harness as mh
from benchmarks.firecracker import mem_modes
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

MILESTONES = mh.MILESTONES

# Where the harness looks for its own tree, the host's meminfo and the cgroup root.
# Tests point them at scratch files.
REPO_DIR = Path(__file__).resolve().parents[2]
MEMINFO_PATH = Path("/proc/meminfo")
CGROUP_ROOT = Path("/sys/fs/cgroup")
GIB = 1024 ** 3

# Called with (coordinator, baseline runner) after the ramp, before the final
# check. The wake drivers (wake_burst, wake_cost) and the tests set it.
_SWEEP_HOOK: Any = None

# The 23 columns the CSV has always had. New columns go after them.
FIELDNAMES = [
    "workload", "mode", "n_ok", "status", "live_vms",
    "ram_cur_mb", "ram_peak_mb", "swap_peak_mb",
    "kernel_mb", "pagetables_mb", "slab_mb", "shmem_mb", "oom_kills",
    "disk_delta_gb", "ssd_read_gb", "ssd_write_gb",
    "wake_p50_ms", "wake_p95_ms", "wake_max_ms", "elapsed_s",
    "coord_rss_mb", "uffd_rss_mb", "host_avail_drop_gb",
]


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


def remove_cgroup_dir(path: Path) -> None:
    """Remove a cgroup folder this run made, once its processes have gone, with
    the child cgroups that a mode made in it for its VMs."""
    deadline = time.monotonic() + 5.0
    while path.exists():
        if mh.remove_cgroup_tree(path):
            return
        if time.monotonic() >= deadline:
            print(f"WARNING: cgroup {path.name} could not be removed", flush=True)
            return
        time.sleep(0.05)


# Ctrl-C, SIGTERM and SIGHUP end a run in the same way. The handler only sets
# this flag and keeps the signal's name. It never raises: an exception thrown
# into the main thread at an arbitrary point can cut a cleanup short, or leave
# a thread pool waiting on a lock for ever. The ramp, the sweep and the settle
# wait read the flag. The wave of launches in flight is finished (each launch
# has its own timeouts), then the mode goes through its whole cleanup and
# writes its row. A further signal changes nothing.
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_STOP = threading.Event()
_STOP_NAME: list[str] = []  # the name of the first stop signal


class _NotLaunched(Exception):
    """A launch skipped because the run is stopping (not counted, not an error)."""


def _note_stop(signame: str) -> None:
    if not _STOP_NAME:
        _STOP_NAME.append(signame)
    _STOP.set()


def _on_stop_signal(signum: int, _frame: Any) -> None:
    _note_stop(signal.Signals(signum).name)


def stop_signal() -> str:
    """The name of the signal that asked the run to stop, "" if none did."""
    return _STOP_NAME[0] if _STOP.is_set() and _STOP_NAME else ""


def spawn_in_cgroup_folder(
    cgroup: CgroupV2Controller, folder: Path | None, cmd: list[str]
) -> subprocess.Popen[bytes]:
    """Start `cmd` in the cgroup `folder`, or in the run's cgroup when it is None.

    `CgroupV2Controller.spawn_in_cgroup()` takes no folder: before the exec it
    writes the new process id to `cgroup.procs` under its own `path`. So the
    folder goes in as the `path` of a copy of the run's controller. The run's
    controller is not changed, and the process never enters the run's cgroup
    itself (the kernel refuses a process there once the children have the
    memory controller).
    """
    if folder is None:
        return cgroup.spawn_in_cgroup(cmd)
    vm_cgroup = copy.copy(cgroup)
    vm_cgroup.path = Path(folder)
    return vm_cgroup.spawn_in_cgroup(cmd)


def raise_host_limits() -> None:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(max(65536, soft), hard if hard != resource.RLIM_INFINITY else 65536)
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (OSError, ValueError):
        pass


class UnscheduledBaselineRunner:
    """Spawns Firecracker VMs directly inside the strict 5.0 GiB cgroup without freezing."""

    hooks = mh.HookCalls()  # the mode's hooks; the harness sets them (none: every call returns)
    shape = mh.Shape()      # the shape of the cell's VMs; the harness sets it
    tap_prefix = "fctap"    # --net-device tap: VM i uses the tap <prefix><i>
    first_pages: dict[int, int] | None = None  # VM -> pages its first turn wrote; made at the first count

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
        self.ledger: mh.IntegrityLedger | None = None  # host-side ledger, set for a full sweep
        self.times = mh.StepTimes()

        self._lock = threading.Lock()
        self._procs: dict[str, tuple[subprocess.Popen[bytes], Path]] = {}

    def vm_counts(self) -> dict[str, int]:
        return {"live_vms": self.count_alive(), "frozen_vms": 0, "parked_alive": 0}

    def launch_and_init(self, idx: int) -> float:
        aid = f"a{idx:04d}"
        sock_dir = ensure_private_dir(Path(self.paths.sockets_dir) / aid, 0o700)
        api_sock = sock_dir / "api.sock"
        vsock = sock_dir / "vsock.sock"
        for p in (api_sock, vsock):
            p.unlink(missing_ok=True)

        t0 = time.monotonic()
        cmd = [
            # --fc-fd-limit: the descriptor limit of this process alone (no word for 0).
            *mh.fc_fd_limit_words(self.shape.fc_fd_limit),
            "unshare", "-m", "--propagation", "private", "--",
            "sh", "-c", 'mount --bind "$1" "$2" && exec "$3" --api-sock "$4"', "_",
            str(sock_dir), str(self.slot_dir), self.paths.firecracker_bin, str(api_sock),
        ]
        # A mode may give the VM its own cgroup folder. It is made before the spawn,
        # and the process starts in it. `unshare` and `sh ... exec` keep the process
        # id, so proc.pid is the Firecracker process that the hooks get.
        proc = spawn_in_cgroup_folder(self.cgroup, self.hooks.vm_cgroup(aid), cmd)
        with self._lock:
            self._procs[aid] = (proc, vsock)

        try:
            wait_file(api_sock, proc, timeout_s=60.0)
        except RuntimeError as exc:
            note = self._wrapper_note(exc, proc)
            if note is exc:
                raise
            raise note from exc
        # The socket file exists as soon as Firecracker binds it, and a connect is
        # refused until it listens. So the first request is retried until the launch
        # deadline; a refused connect never reached the VM, so a retry repeats nothing.
        deadline = t0 + 60.0

        def api_put(ep: str, payload: dict[str, Any]) -> tuple[int, str]:
            try:
                return mh.retry_first_request(
                    lambda: fc_api_request(api_sock, "PUT", ep, payload, timeout=60.0), deadline, proc
                )
            except RuntimeError as exc:
                note = self._wrapper_note(exc, proc)
                if note is exc:
                    raise
                raise note from exc

        if self.use_golden:
            assert self.golden_vmstate and self.golden_mem
            # Shared read-only base File mapping (MAP_PRIVATE CoW inside Firecracker)
            body = {
                "snapshot_path": str(self.golden_vmstate),
                "mem_backend": {"backend_type": "File", "backend_path": str(self.golden_mem)},
                "resume_vm": True,
            }
            st, raw = api_put("/snapshot/load", body)
            if st >= 300:
                raise RuntimeError(f"snapshot/load failed ({st}): {raw}")
            wait_guest_ready(vsock, 5252, proc, timeout_s=60.0)
        else:
            for ep, payload in (
                ("/boot-source", {"kernel_image_path": self.paths.kernel_path, "boot_args": "console=ttyS0 reboot=k panic=1 pci=off quiet init=/sbin/init"}),
                ("/drives/rootfs", {"drive_id": "rootfs", "path_on_host": self.paths.rootfs_path, "is_root_device": True, "is_read_only": True}),
                # The cold boot takes the cell's shape: vCPUs, memory, huge pages of
                # 2 MiB and dirty-page tracking, and one tap device if the shape has one.
                ("/machine-config", self.shape.machine_config()),
                *([("/network-interfaces/eth0",
                    {"iface_id": "eth0", "host_dev_name": f"{self.tap_prefix}{idx}"})]
                  if self.shape.net_device == "tap" else []),
                ("/entropy", {}),
                ("/vsock", {"guest_cid": 3, "uds_path": str(self.slot_vsock)}),
                ("/actions", {"action_type": "InstanceStart"}),
            ):
                st, raw = api_put(ep, payload)
                if st >= 300:
                    raise RuntimeError(f"boot {ep} failed ({st}): {raw}")
            wait_guest_ready(vsock, 5252, proc, timeout_s=60.0)
            if self.workload == "calib_c":
                rep = vsock_rpc(vsock, 5252, f"ALLOC {self.shape.heap_mb()} {idx + 1}", timeout_s=60.0)
                if not rep.startswith("OK"):
                    raise RuntimeError(f"ALLOC failed: {rep}")
            else:
                rep = vsock_rpc(vsock, 5252, f"PRELOAD {idx + 1}", timeout_s=60.0)
                if not rep.startswith("OK"):
                    raise RuntimeError(f"PRELOAD failed: {rep}")

        wake_ms = (time.monotonic() - t0) * 1000.0
        self.times.add("fork", wake_ms)
        # Perform Turn-1 unique work
        if self.workload == "calib_c":
            if self.use_golden:
                rep = vsock_rpc(vsock, 5252, f"SET_AGENT {idx + 1}", timeout_s=60.0)
                if not rep.startswith("OK"):
                    raise RuntimeError(f"SET_AGENT failed: {rep}")
            rep = vsock_rpc(vsock, 5252, f"TOUCH {self.shape.touch_mb} {self.shape.touch_word()} {10000 + idx} 0",
                            timeout_s=60.0)
            if not rep.startswith("OK"):
                raise RuntimeError(f"TOUCH failed: {rep}")
        else:
            rep = vsock_rpc(vsock, 5252, f"TURN1 {idx + 1}", timeout_s=60.0)
            if not rep.startswith("OK"):
                raise RuntimeError(f"TURN1 failed: {rep}")
        mh.ledger_record(self.ledger, idx, rep, lambda c: vsock_rpc(vsock, 5252, c, timeout_s=60.0))
        pages = mh.touch_reply_pages(rep) if self.workload == "calib_c" else None
        if pages is not None:
            with self._lock:
                if self.first_pages is None:
                    self.first_pages = {}  # this runner's own, not the class's
                self.first_pages[idx] = pages  # the pages that this VM's first turn wrote
        self._turn_over(aid, proc)
        return wake_ms

    def _wrapper_note(self, exc: RuntimeError, proc: subprocess.Popen[bytes]) -> RuntimeError:
        """With --fc-fd-limit the process of the spawn is the prlimit wrapper until it
        runs Firecracker: a process that exited at once may be the wrapper. Without
        the option, or with a live process, the error is the one that was raised."""
        if not self.shape.fc_fd_limit or proc.poll() is None:
            return exc
        return RuntimeError(f"{exc}; with --fc-fd-limit {self.shape.fc_fd_limit} that process was the prlimit "
                            f"wrapper, which may have failed before Firecracker started")

    def _hook(self, place: str, aid: str, proc: subprocess.Popen[bytes]) -> None:
        if self.hooks.hooks is not None:
            self.hooks.call(place, aid, proc.pid, self.cgroup.path)

    def _turn_over(self, aid: str, proc: subprocess.Popen[bytes]) -> None:
        """The VM's turn has ended, and in a live baseline it is parked at once."""
        self._hook("turn_ended", aid, proc)
        self._hook("parked", aid, proc)

    def rewake_and_verify(self, idx: int, mutate: bool = True) -> float:
        aid = f"a{idx:04d}"
        with self._lock:
            proc, vsock = self._procs[aid]
        if proc.poll() is not None:
            raise mem_modes.VMDead(f"Parked VM {aid} exited unexpectedly ({proc.returncode})")
        t0 = time.monotonic()
        # After the check for a dead VM, and inside the re-wake time: what the mode
        # does before the VM answers is part of the wait for the answer.
        self._hook("before_rewake", aid, proc)
        cmd = "VERIFY_DIRTY" if self.workload == "calib_c" else f"VERIFY {idx + 1}"
        rep = vsock_rpc(vsock, 5252, cmd, timeout_s=60.0)
        if not rep.startswith("OK"):
            raise RuntimeError(f"VERIFY failed for {aid}: {rep}")
        wake_ms = (time.monotonic() - t0) * 1000.0
        self.times.add("rewake_verify", wake_ms)
        mh.ledger_check(self.ledger, idx, rep, lambda c: vsock_rpc(vsock, 5252, c, timeout_s=60.0))
        if not mutate:
            self._turn_over(aid, proc)
            return wake_ms
        if self.workload == "calib_c":
            rep2 = vsock_rpc(vsock, 5252, f"TOUCH 4.0 {self.shape.touch_word()} {50000 + idx} 0", timeout_s=60.0)
        else:
            rep2 = vsock_rpc(vsock, 5252, f"MUTATE {idx + 1} 2", timeout_s=60.0)
        if not rep2.startswith("OK"):
            raise RuntimeError(f"Mutate failed for {aid}: {rep2}")
        mh.ledger_record(self.ledger, idx, rep2, lambda c: vsock_rpc(vsock, 5252, c, timeout_s=60.0))
        self._turn_over(aid, proc)
        return wake_ms

    def count_alive(self) -> int:
        with self._lock:
            return sum(1 for p, _ in self._procs.values() if p.poll() is None)

    def one_vm_pid(self) -> int:
        """The process id of one live VM of the run (0 if there is none)."""
        with self._lock:
            return next((p.pid for p, _ in self._procs.values() if p.poll() is None), 0)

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

    def remove_cgroup(self) -> None:
        remove_cgroup_dir(self.cgroup.path)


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
    swap_gb: int = 0,
    ctx: mh.RunContext | None = None,
) -> dict[str, Any]:
    ctx = ctx or mh.RunContext()
    mock = ctx.runtime == "mock"
    if ctx.fd_limit > 0:
        fd_limit_now = mh.set_fd_limit(ctx.fd_limit)
    else:
        raise_host_limits()
        fd_limit_now = mh.current_fd_limit()
        if fd_limit_now > 65536:
            print(
                f"WARNING: inherited file-descriptor limit is {fd_limit_now}; each Firecracker "
                f"sizes its descriptor table to it. Pass --fd-limit to set it.",
                flush=True,
            )
    rng = random.Random(ctx.seed)
    # A registered mode (mh.ModeHooks) runs on a built-in mode. Its own name is the
    # label of the rows; every decision below reads the built-in mode's name.
    mode_label = mode
    mode = mh.base_mode(mode)
    swap_mb_cell = mh.swap_mb_for_mode(mode, swap_gb)
    style = mem_modes.snapshot_style(mode) if mode.startswith("V2_") else "live"
    cell_flags: dict[str, object] = {"block": ctx.block, "page_check": mh.page_check_kind(workload, mock)}
    if style == "fullsnap":
        # The stock baseline drops its memory file's page cache after each commit,
        # and loads without dirty-page tracking when the coordinator can.
        cell_flags["snap_cache_drop"] = 1
        cell_flags["snap_track_dirty"] = 0 if mem_modes.load_takes_track_keyword() else 1
    cell: dict[str, object] = {
        "sandbox_runtime": ctx.runtime,
        "fleet_n": max_vms,
        "workload_id": f"{workload}-n{max_vms}-s{ctx.seed}",
        "cell_extra": {
            "mode": mode_label,
            "swap_gb": swap_mb_cell // 1024,
            "mem_max_mb": memory_max_mb,
            "concurrency": concurrency,
            "fd_limit": fd_limit_now,
            "verify_sweep": ctx.verify_sweep,
            "mem_high_pct": ctx.memory_high_pct,
            "zswap_max_mb": ctx.zswap_max_mb,
            "reclaim": ctx.reclaim,
            "golden_cache": ctx.golden_cache,
            **cell_flags,
            **ctx.shape.cell_extra(),  # only what differs from the default shape
            # --merge-gate-budget-ms, in the name of a scheduled cell that has a budget only.
            **({"merge_gate_budget_ms": ctx.merge_gate_budget_ms}
               if ctx.merge_gate_budget_ms and mode.startswith("V2_") else {}),
        },
    }
    if ctx.runs.enabled:
        # Built before any VM starts, so a refused host label costs no run time.
        prov = mh.provenance(
            "density", ctx.seed, cell,
            commit=ctx.commit, diff=ctx.diff, harness_version=ctx.harness_version,
            fc_version=ctx.fc_version, patch_sha=ctx.patch_sha,
        )
        ctx.runs.save_patch(str(prov["patch_sha"]), ctx.diff)
    else:
        prov = {"run_id": mh.new_run_id("density")}
    run_id = str(prov["run_id"])
    try:
        meminfo_text = MEMINFO_PATH.read_text(encoding="utf-8")
    except OSError:
        meminfo_text = ""
    host_swap_total_mb = mh.host_swap_total_mb(meminfo_text)

    # Clean per-run agent dirs
    for d in (paths.snapshots_dir, paths.sockets_dir):
        p = Path(d)
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
        ensure_private_dir(p, 0o700)

    is_scheduled = mode.startswith("V2_")
    swap_mb = swap_mb_cell
    if swap_mb > 0 and not is_scheduled and not mock:
        mh.check_host_swap(mode, swap_mb, meminfo_text)  # main checked it too, before any mode

    # --- The shape of the cell's VMs (mh.Shape). The default is 672 MiB (512 MiB of
    # heap + 160 MiB for the guest kernel), 1 vCPU, 4 KiB pages, scattered touches.
    shape = ctx.shape
    guest_mem_mb = shape.guest_mem_mb
    touch = shape.touch_word()
    cold_boot = not is_scheduled and "golden" not in mode
    # A scheduled mode's loads ask for dirty-page tracking, but for the Full-snapshot
    # style when the coordinator can load without it. A live baseline's load names none.
    restore_tracks = is_scheduled and not (style == "fullsnap" and mem_modes.load_takes_track_keyword())
    shape_cols = shape.columns(cold_boot, restore_tracks)
    golden_cmds = [f"ALLOC {shape.heap_mb()} 0"] if workload == "calib_c" else ["PRELOAD 0"]
    golden_tier = Path(paths.golden_dir) / f"tier_{guest_mem_mb}m"
    had_golden = (golden_tier / "vmstate").exists() and (golden_tier / "mem.golden").exists()
    # --- end of the shape block

    # Build/reuse golden snapshot first (outside df delta measurement!)
    tmp_cfg = CoordinatorConfig(
        backend="uffd",
        cgroup_name="bench_golden_build",
        memory_max_mb=max(4096, 2 * guest_mem_mb),
        swap_max_mb=0,
        guest_mem_mb=guest_mem_mb,
        vcpu_count=shape.vcpus,
        paths=paths,
    )
    golden_coord = FCCoordinator(tmp_cfg, mock_runtime=mock)
    try:
        g_vmstate, g_mem = golden_coord.build_golden_snapshot(
            tier_mb=guest_mem_mb, guest_init_cmds=golden_cmds, force=False
        )
    finally:
        golden_coord.stop()
        if not mock:
            remove_cgroup_dir(golden_coord.cgroup.path)
    # A reused golden snapshot is named by its hash, so rows from another build show.
    key = str(g_mem)
    if key not in ctx.golden_sha:
        ctx.golden_sha[key] = mh.file_sha16(g_vmstate) + mh.file_sha16(g_mem)
    golden_sha = ctx.golden_sha[key]
    # A shape refuses another shape's golden snapshot, by its hash (golden.shape).
    mh.check_golden_shape(g_mem.parent, shape, golden_sha, built_now=not had_golden)
    golden_disk_gb = round(mh.tree_bytes(g_mem.parent) / GIB, 2)
    # Charge the golden file's page cache to the harness, not to the sandboxes.
    golden_pin = mh.GoldenPin(g_mem) if ctx.golden_cache == "host" else None
    tuning = mh.read_tuning()

    df_start = get_df_used_bytes(nvme_mount)
    r_start, w_start = get_block_rw_bytes(block_dev)
    mem_avail_start = read_host_mem_available_bytes()
    t_run_start = time.monotonic()

    # The density: the count at the end of the last wave at which every launch and
    # every re-wake so far had answered and verified and no OOM kill had been found.
    # "prev" is the wave before it, for a check at the target that fails.
    # "count" is the VMs of every wave that ran, counted or not.
    ramp = {"density": 0, "prev": 0, "count": 0}
    wake_latencies_ms: list[float] = []
    rewake_ids: list[int] = []  # VMs re-woken during the ramp, in order
    launched_ids: list[int] = []
    failure_reason = "None (cap)"
    max_ok = 0

    coord: mem_modes.HarnessCoordinator | None = None
    base_runner: UnscheduledBaselineRunner | mem_modes.MockBaselineRunner | None = None
    agent_recs: dict[str, Any] = {}  # scheduled modes: the coordinator's record of each VM

    if is_scheduled:
        backend = mem_modes.mode_backend(mode)
        smart = "smart" in mode
        cfg = CoordinatorConfig(
            backend=backend,
            cgroup_name=f"bench_fc2_{workload}_{mode}_{int(time.time())}",
            memory_max_mb=memory_max_mb,
            swap_max_mb=0,
            guest_mem_mb=guest_mem_mb,
            smart_mode=smart,
            paths=paths,
            merge_gate_budget_ms=ctx.merge_gate_budget_ms,  # --merge-gate-budget-ms; 0 (off) by default
        )
        style = mem_modes.snapshot_style(mode)
        coord = mem_modes.HarnessCoordinator(
            cfg, mock_runtime=mock, style=style, fresh_vm_mb=fresh_vm_mb_for(style, ctx, mock, guest_mem_mb)
        )
        coord.register_golden_snapshot(guest_mem_mb, g_vmstate, g_mem)
        coord.cgroup.reset_peaks()
        coord.start()
        for i in range(max_vms):
            agent_recs[f"a{i:04d}"] = coord.register_agent(f"a{i:04d}", i + 1, tier_mb=guest_mem_mb)
    elif mock:
        base_runner = mem_modes.MockBaselineRunner(workload, memory_max_mb, swap_mb)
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

    if base_runner is not None:
        base_runner.shape, base_runner.tap_prefix = shape, ctx.tap_prefix  # the cell's shape

    # Per-cgroup tuning and proactive reclaim, on the sandbox cgroup.
    sandbox_cg = coord.cgroup.path if coord else base_runner.cgroup.path  # type: ignore[union-attr]

    # The seam: the mode's hooks, if it has any (mh.MODE_HOOKS). A live baseline
    # calls them itself. For a scheduled mode the harness calls them around each
    # turn, and the coordinator reports each park. The mode's object is made
    # inside the cell's try below, so that an error of its __init__ gives a row.
    hooks = mh.HookCalls()
    if base_runner is not None:
        base_runner.hooks = hooks
    else:
        coord.on_parked = lambda name, pid: hooks.call("parked", name, pid, sandbox_cg)  # type: ignore[union-attr]

    def _hook(place: str, aid: str) -> None:
        """Scheduled modes: a hook call with the VM's present Firecracker process id."""
        if hooks.hooks is not None:
            hooks.call(place, aid, agent_recs[aid].fc_pid, sandbox_cg)

    # The stall rule: the ramp ends when no new VM was launched for
    # ctx.stall_s seconds while the sandbox cgroup sat at memory.max or memory.high.
    def _memory_now() -> tuple[float, float, float]:
        cg = coord.cgroup.snapshot() if coord else base_runner.cgroup.snapshot()  # type: ignore[union-attr]
        return cg.memory_current_mb, float(memory_max_mb), float(tuned["memory_high_mb"])

    stall = mh.StallWatch(ctx.stall_s, lambda: max_ok, _memory_now, lambda: stop_flag.set())

    tuned = mh.apply_cgroup_tuning(
        sandbox_cg, memory_max_mb, ctx.memory_high_pct, ctx.zswap_max_mb, write=not mock
    )
    reclaimer: mh.ProactiveReclaimer | None = None
    if ctx.reclaim == "psi":
        reclaimer = mh.ProactiveReclaimer(sandbox_cg, ctx.reclaim_policy, ctx.reclaim_interval_s)
        reclaimer.start()

    # Host-side ledger: on for a full sweep, off for the sampled check of the old harness.
    ledger = mh.IntegrityLedger(workload) if ctx.verify_sweep == "full" else None
    if base_runner is not None:
        base_runner.ledger = ledger
    sweep_cols = dict.fromkeys(mh.SWEEP_COLUMNS, 0)

    samples: list[dict[str, Any]] = []  # the last sample is kept for the contract row

    def _cgroup_dir() -> Path:
        return coord.cgroup.path if coord else base_runner.cgroup.path  # type: ignore[union-attr]

    def _write_sample(sample: dict[str, Any], n_done: int, status: str, counts: dict[str, int]) -> None:
        head = {
            "schema": mh.SAMPLES_SCHEMA, "run_id": run_id, "seq": len(samples),
            "n_ok": n_done, "status": mh.safe_text(status), **counts,
        }
        samples.append(sample)
        ctx.runs.append_or_rescue("density-samples.jsonl", {**head, **sample})

    def _record_milestone(n_done: int, status: str, end_cause: str = "", cg: Any = None) -> dict[str, Any]:
        if cg is None:  # the last row gets the read that named the end
            cg = coord.cgroup.snapshot() if coord else base_runner.cgroup.snapshot()  # type: ignore[union-attr]
        counts = (coord or base_runner).vm_counts()  # type: ignore[union-attr]
        live = counts["live_vms"]
        df_now = get_df_used_bytes(nvme_mount)
        r_now, w_now = get_block_rw_bytes(block_dev)
        own_bytes = mh.tree_bytes(paths.snapshots_dir)
        # The whole memory.stat, the host's meminfo and the KVM slab caches at this step.
        sample = mh.sample_cgroup(_cgroup_dir())
        # For the descriptor-limit cells: FDSize of one live VM process of the run.
        vm_pid = (next((r.fc_pid for r in list(agent_recs.values()) if r.fc_pid > 0), 0) if coord
                  else base_runner.one_vm_pid())  # type: ignore[union-attr]
        if vm_pid:
            sample["vm_fdsize"] = mh.fd_size(vm_pid)
        host_mi = sample["host"]["meminfo"]
        host_swap_full = (
            host_mi.get("SwapTotal_kb", 0) > 0
            and host_mi.get("SwapFree_kb", 0) < host_mi.get("SwapTotal_kb", 0) * 0.005
        )
        swap_full = 1 if (mh.swap_is_full(swap_mb if not is_scheduled else 0, cg.swap_peak_mb,
                                           sample.get("swap_events", {})) or
                          (swap_mb > 0 and not is_scheduled and host_swap_full)) else 0
        row = {
            "workload": workload,
            "mode": mode_label,
            "n_ok": n_done,
            "status": mh.safe_text(status),
            "live_vms": live,
            "ram_cur_mb": round(cg.memory_current_mb, 1),
            "ram_peak_mb": round(cg.memory_peak_mb, 1),
            "swap_peak_mb": round(cg.swap_peak_mb, 1),
            "kernel_mb": round(cg.kernel_mb, 1),
            "pagetables_mb": round(cg.pagetables_bytes / (1024**2), 1),
            "slab_mb": round(cg.slab_bytes / (1024**2), 1),
            "shmem_mb": round(cg.shmem_mb, 1),
            "oom_kills": cg.oom_kill_events,
            # The run's own snapshot files (not the golden snapshot: golden_disk_gb).
            "disk_delta_gb": round(own_bytes / GIB, 2),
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
            # Columns added after the original 23 (mh.DENSITY_NEW_COLUMNS).
            "run_id": run_id,
            "seed": ctx.seed,
            "fd_limit": fd_limit_now,
            "swap_max_mb": swap_mb if not is_scheduled else 0,
            "host_swap_total_mb": round(host_swap_total_mb, 1),
            "frozen_vms": counts["frozen_vms"],
            "peak_live_vms": coord.stats.peak_live_vms if coord else live,
            "park_style": coord.style if coord else "live",
            "parked_alive": counts["parked_alive"],
            "rebuilds": rebuilds[0],
            **tuned,
            "zswap_enabled": tuning.get("zswap_enabled", ""),
            "zswap_compressor": tuning.get("zswap_compressor", ""),
            "lru_gen_enabled": tuning.get("lru_gen_enabled", ""),
            "swappiness": tuning.get("swappiness", ""),
            "thp_enabled": tuning.get("thp_enabled", ""),
            "reclaim_mode": ctx.reclaim,
            **(reclaimer.columns() if reclaimer else
               {"reclaim_writes": 0, "reclaim_errors": 0, "reclaim_asked_mb": 0.0}),
            "golden_cache": ctx.golden_cache,
            "golden_pin_rss_mb": golden_pin.rss_mb() if golden_pin else 0.0,
            "end_cause": end_cause,
            "swap_full": swap_full,
            "block": ctx.block,
            "golden_sha": golden_sha,
            "ledger_check": ledger.mode() if ledger is not None else "none",
            "golden_disk_gb": golden_disk_gb,
            "dev_used_delta_gb": round(max(0, df_now - df_start) / GIB, 2),
            "dev_read_gb": round(max(0, r_now - r_start) / GIB, 2),
            "dev_write_gb": round(max(0, w_now - w_start) / GIB, 2),
            "freeze_failures": coord.freeze_failures if coord else 0,
            "freeze_rollbacks": getattr(coord.stats, "freeze_rollbacks", 0) if coord else 0,
            "cache_drop_failures": coord.cache_drop_failures if coord else 0,
            # The two cases that the admission reserve cannot hold back, as the coordinator counts them.
            "admission_escapes": getattr(coord.stats, "admission_escapes", 0) if coord else 0,
            "margin_overruns": getattr(coord.stats, "margin_overruns", 0) if coord else 0,
            "density": ramp["density"],
            "stall_s": ctx.stall_s,
            # Only a run that ended on the stall rule names a limit here.
            "stall_limit": stall.limit if end_cause == "step_timeout" else "",
            # The cell's shape, and the huge pages taken since the first sample.
            **shape_cols,
            **mh.huge_page_use(samples[0]["host"]["meminfo"] if samples else host_mi, host_mi),
            # --touch-mb and --fc-fd-limit: three columns in a run that sets one, else none.
            **_late_columns(),
        }
        row.update(mh.memstat_csv_columns(sample))
        row.update(sweep_cols)
        row.update((coord or base_runner).times.columns())  # type: ignore[union-attr]
        row.update((coord or base_runner).times.rewake_window_columns())  # type: ignore[union-attr]
        _write_sample(sample, n_done, status, counts)
        csv_writer.writerow(row)
        print(
            f"[{workload}/{mode_label}] N={n_done} ({status}) live={live} "
            f"ram={row['ram_cur_mb']}/{row['ram_peak_mb']} MiB kern={row['kernel_mb']} MiB "
            f"oom={row['oom_kills']} disk={row['disk_delta_gb']} GiB read={row['ssd_read_gb']} GiB "
            f"wake_p50/95={row['wake_p50_ms']}/{row['wake_p95_ms']} ms t={row['elapsed_s']}s",
            flush=True,
        )
        return row

    stop_flag = threading.Event()
    err_lock = threading.Lock()
    first_err: list[tuple[str, BaseException]] = []  # (text, the error) of the first failure
    rebuilds = [0]  # teardown mode: wakes that had to redo the first turn
    first_pages: dict[int, int] = {}  # scheduled modes: VM -> the pages that its first turn wrote

    def _late_columns() -> dict[str, Any]:
        """The columns of --touch-mb and --fc-fd-limit (none in a run that sets neither):
        the size that the TOUCH command asked for (None for a guest that is sent none),
        the limit, and the mean size that the VMs wrote in their first turn so far."""
        late = shape.late_columns()
        if not late:
            return {}
        if workload != "calib_c":
            late["touch_mb"] = None
        written = first_pages if coord is not None else (getattr(base_runner, "first_pages", None) or {})
        late[mh.TOUCH_WRITTEN_COLUMN] = mh.touch_written_mb(list(written.values()), mock)
        return late

    def _turn1(aid: str, idx: int) -> None:
        """The first turn's unique work, then the ledger record."""
        assert coord is not None
        if workload == "calib_c":
            rep0 = coord.run_guest_cmd(aid, f"SET_AGENT {idx + 1}", timeout_s=60.0)
            if not rep0.startswith("OK"):
                raise RuntimeError(f"SET_AGENT failed: {rep0}")
            rep = coord.run_guest_cmd(aid, f"TOUCH {shape.touch_mb} {touch} {10000 + idx} 0", timeout_s=60.0)
            if not rep.startswith("OK"):
                raise RuntimeError(f"TOUCH failed: {rep}")
            pages = mh.touch_reply_pages(rep)
            if pages is not None:
                first_pages[idx] = pages  # a rebuild of teardown mode replaces its own count
        else:
            rep = coord.run_guest_cmd(aid, f"TURN1 {idx + 1}", timeout_s=60.0)
            if not rep.startswith("OK"):
                raise RuntimeError(f"TURN1 failed: {rep}")
        mh.ledger_record(ledger, idx, rep, lambda c: coord.run_guest_cmd(aid, c, timeout_s=60.0))

    def _launch_one(idx: int) -> float:
        if stop_flag.is_set() or _STOP.is_set():
            raise _NotLaunched()
        if coord is not None:
            aid = f"a{idx:04d}"
            _, wms = coord.acquire_hot(aid, timeout_s=60.0)
            try:
                _turn1(aid, idx)
                _hook("turn_ended", aid)  # before the release: a park comes only after it
            finally:
                coord.release_after_turn(aid, AgentPhase.IDLE, expected_idle_s=60.0,
                                         dirty_mb_hint=shape.touch_mb)
            return wms
        else:
            assert base_runner is not None
            return base_runner.launch_and_init(idx)

    def _rewake_one(idx: int, mutate: bool = True) -> float:
        if coord is not None:
            aid = f"a{idx:04d}"
            t_wake = time.monotonic()
            _, wms = coord.acquire_hot(aid, timeout_s=60.0)
            try:
                # The coordinator has the VM running and busy, so it cannot be parked
                # under the hook, and its process id is the live one. No command has
                # gone to it yet. The hook's time is in the re-wake time.
                _hook("before_rewake", aid)
                if coord.style == "teardown" and coord.last_wake()["kind"] == "thaw":
                    # Teardown kept nothing: redo the first turn. Later mutations are lost.
                    _turn1(aid, idx)
                    with err_lock:
                        rebuilds[0] += 1
                vcmd = "VERIFY_DIRTY" if workload == "calib_c" else f"VERIFY {idx + 1}"
                vrep = coord.run_guest_cmd(aid, vcmd, timeout_s=60.0)
                if not vrep.startswith("OK"):
                    raise RuntimeError(f"VERIFY failed on {aid}: {vrep}")
                coord.times.add("rewake_verify", (time.monotonic() - t_wake) * 1000.0)
                mh.ledger_check(ledger, idx, vrep, lambda c: coord.run_guest_cmd(aid, c, timeout_s=60.0))
                if mutate:
                    mcmd = (
                        f"TOUCH 4.0 {touch} {50000 + idx} 0"
                        if workload == "calib_c"
                        else f"MUTATE {idx + 1} 2"
                    )
                    mrep = coord.run_guest_cmd(aid, mcmd, timeout_s=60.0)
                    if not mrep.startswith("OK"):
                        raise RuntimeError(f"Mutate failed on {aid}: {mrep}")
                    mh.ledger_record(ledger, idx, mrep, lambda c: coord.run_guest_cmd(aid, c, timeout_s=60.0))
                _hook("turn_ended", aid)  # before the release: a park comes only after it
            finally:
                coord.release_after_turn(aid, AgentPhase.IDLE, expected_idle_s=60.0)
            return wms
        else:
            assert base_runner is not None
            return base_runner.rewake_and_verify(idx, mutate)

    def _sweep_one(idx: int) -> tuple[str, str, float]:
        """Check one VM against the ledger. Never raises: the sweep reports every VM."""
        if _STOP.is_set():
            return "error", "not checked: the run was stopped", 0.0
        try:
            return "ok", "", _rewake_one(idx, mutate=False)
        except Exception as exc:
            return mh.classify_sweep_error(exc), mh.safe_text(str(exc)), 0.0

    # What ended the run, and its text for `status`.
    end_cause = "target_reached"
    oom_text = ""
    unexpected: BaseException | None = None
    final_check_exc: BaseException | None = None
    sweep_failed = False

    try:
      try:
        # The mode's object, then its set-up for the whole cell (host settings),
        # before the first VM. An error of either ends the cell with its row. The
        # tear-down is in the cleanup.
        hooks.hooks = mh.hooks_for_mode(mode_label, sandbox_cg, ctx.runtime)
        if hooks.hooks is not None:
            # What a mode gets beside its hooks' arguments: the run's coordinator for a
            # scheduled mode, and None for a live baseline, which has none.
            hooks.hooks.coordinator = coord
        hooks.cell_setup()
        # The before-launch sample: the host and the empty cgroup with the golden pin in
        # place. With the after-cleanup samples it bounds the host-wide change per VM.
        _write_sample(mh.sample_cgroup(_cgroup_dir()), 0, "before_launch",
                      {"live_vms": 0, "frozen_vms": 0, "parked_alive": 0})
        if coord is not None and coord.full_file_bytes_per_vm() > 0:
            # One full memory file per parked VM: check the room before the first launch.
            need = coord.full_file_bytes_per_vm() * max_vms + GIB
            free = mh.free_bytes(paths.snapshots_dir)
            if free < need:
                raise mh.DiskFull(
                    f"disk: {mode} keeps one full memory file per VM and needs about "
                    f"{need / GIB:.0f} GiB; {free / GIB:.0f} GiB are free"
                )
        # Wave-based concurrent launches (chunks of 8 matching concurrency=8)
        idx = 0
        stall.start()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            while idx < max_vms and not stop_flag.is_set() and not _STOP.is_set():
                batch = list(range(idx, min(max_vms, idx + concurrency)))
                futs = {pool.submit(_launch_one, i): i for i in batch}
                for fut in concurrent.futures.as_completed(futs):
                    i = futs[fut]
                    try:
                        wms = fut.result()
                        wake_latencies_ms.append(wms)
                        launched_ids.append(i)
                        max_ok += 1
                    except _NotLaunched:
                        pass
                    except Exception as exc:
                        with err_lock:
                            if not first_err:
                                first_err.append((f"N={i + 1}: {exc}", exc))
                        stop_flag.set()

                # Check cgroup OOM kills immediately. An error in the same wave as a
                # kill is the kill's doing, so the kill names the end.
                cg_now = coord.cgroup.snapshot() if coord else base_runner.cgroup.snapshot()  # type: ignore[union-attr]
                if cg_now.oom_kill_events > 0:
                    oom_text = f"OOM ({cg_now.oom_kill_events} kills) at N={max_ok + 1}"
                    stop_flag.set()
                    break
                # A freeze that met a full disk, or a stop signal, ends the ramp here.
                if (coord is not None and coord.disk_full_error is not None) or _STOP.is_set():
                    stop_flag.set()
                    break

                idx += len(batch)
                ramp["count"] = idx

                # Every 16th launch: re-wake and verify a random VM from oldest half!
                if not stop_flag.is_set() and len(launched_ids) >= 16 and (idx % 16 == 0):
                    # Sorted, so that the pick depends on the seed and not on the order
                    # in which the launches of a wave happened to finish.
                    oldest_half = sorted(launched_ids[: max(1, len(launched_ids) // 2)])
                    pick = rng.choice(oldest_half)
                    rewake_ids.append(pick)
                    try:
                        rw_ms = _rewake_one(pick)
                        wake_latencies_ms.append(rw_ms)
                    except Exception as exc:
                        with err_lock:
                            if not first_err:
                                first_err.append((f"Rewake a{pick:04d} at N={max_ok}: {exc}", exc))
                        stop_flag.set()
                        break

                if not stop_flag.is_set():
                    # Read the kill count again before the wave is counted. A kill that
                    # the cgroup counted after this wave's own check (during its re-wake,
                    # for one) came while the fleet had this size, so this size did not hold.
                    cg_now = coord.cgroup.snapshot() if coord else base_runner.cgroup.snapshot()  # type: ignore[union-attr]
                    if cg_now.oom_kill_events > 0:
                        oom_text = f"OOM ({cg_now.oom_kill_events} kills) at N={max_ok}"
                        stop_flag.set()
                        break
                    # A clean wave: this count held. A wave with a failed launch, a
                    # failed re-wake, a kill or a stall does not move the density.
                    ramp["prev"], ramp["density"] = ramp["density"], idx
                if not stop_flag.is_set() and idx in MILESTONES:
                    _record_milestone(max_ok, "ok")
        stall.stop()  # the stall rule is the ramp's: the last check has its own timeouts

        # Final random integrity verification sweep for modes reaching the cap.
        # With fewer VMs than the sample size, the target is the VM count, so the
        # line cannot be read as failures.
        final_verified = 0
        final_target = min(100 if workload == "calib_c" else 64, max_ok)
        if _STOP.is_set():
            stop_flag.set()
        if _SWEEP_HOOK is not None and not stop_flag.is_set():
            _SWEEP_HOOK(coord, base_runner)
        if ledger is not None and not stop_flag.is_set() and max_ok >= max_vms:
            # Full sweep: every VM is woken and compared with the host ledger. A VM that
            # fails or has died is counted and the sweep goes on.
            final_target = max_ok
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                results = list(pool.map(_sweep_one, range(max_ok)))
            for vm, (result, reason, rw_ms) in enumerate(results):
                sweep_cols[f"sweep_{result}"] += 1
                if result == "ok":
                    wake_latencies_ms.append(rw_ms)
                ctx.runs.append_or_rescue("density-ledger.jsonl", {
                    "schema": mh.LEDGER_SCHEMA, "run_id": run_id, "vm": vm,
                    "result": result, "reason": reason, "wake_ms": round(rw_ms, 1),
                })
            sweep_cols["sweep_total"] = max_ok
            final_verified = sweep_cols["sweep_ok"]
            if final_verified < max_ok:
                failure_reason = (
                    f"Sweep {final_verified}/{max_ok} ok, {sweep_cols['sweep_mismatch']} mismatch, "
                    f"{sweep_cols['sweep_dead']} dead, {sweep_cols['sweep_error']} error"
                )
                sweep_failed = True
                stop_flag.set()
        elif not stop_flag.is_set() and max_ok >= max_vms:
            half = max_ok // 2
            sample_old = rng.sample(range(0, half), min(final_target // 2, half))
            sample_new = rng.sample(range(half, max_ok), min(final_target - len(sample_old), max_ok - half))
            for pick in sample_old + sample_new:
                if _STOP.is_set():
                    break
                try:
                    rw_ms = _rewake_one(pick)
                    wake_latencies_ms.append(rw_ms)
                    final_verified += 1
                except Exception as exc:
                    failure_reason = f"Final VERIFY failed a{pick:04d}: {exc}"
                    final_check_exc = exc
                    stop_flag.set()
                    break
        # E-MEM-10: freeze and wake cycles of fresh VMs, when a run through
        # benchmarks/freeze_cycles.py asked for them. With no such plan the call
        # returns at once. (Imported here: that file imports this one for its main.)
        from benchmarks.firecracker import freeze_cycles
        freeze_cycles.after_ramp(coord, workload, max_vms, ctx.runs, run_id, mode_label,
                                 ok=not stop_flag.is_set(), stop=_STOP, touch_mb=shape.touch_mb)
      except KeyboardInterrupt:
        # Ctrl-C under a caller that left Python's own handler in place.
        _note_stop("SIGINT")
      except Exception as exc:  # noqa: BLE001 - the row must say how the run ended
        unexpected = exc
        stop_flag.set()

      # A stop that came while the run was still going ends it. One that comes
      # later, during the cleanup, leaves the row as the run ended.
      stopped = stop_signal()
      disk_exc = coord.disk_full_error if coord is not None else None
      cg_end = coord.cgroup.snapshot() if coord else base_runner.cgroup.snapshot()  # type: ignore[union-attr]
      if stopped:
        stop_flag.set()
        end_cause, failure_reason = "harness_error", f"stopped by {stopped}"
      elif cg_end.oom_kill_events > 0 and not sweep_failed and final_check_exc is None:
        end_cause = "oom_kill"
        failure_reason = oom_text or f"OOM ({cg_end.oom_kill_events} kills) at N={max_ok + 1}"
      elif disk_exc is not None:
        # A full disk fails freezes, and what follows (an admission timeout, a
        # VM lost) is its doing. So the full disk names the end.
        stop_flag.set()
        end_cause = "disk_full"
        failure_reason = f"disk full: {coord.freeze_failures} freeze(s) failed"  # type: ignore[union-attr]
      elif stall.limit:
        # The ramp stalled at a memory limit. A launch that then ran into its own
        # timeout is the stall's doing, so the stall names the end.
        stop_flag.set()
        end_cause = "step_timeout"
        failure_reason = f"stall: no new VM for {ctx.stall_s:g} s at {stall.limit}"
      elif unexpected is not None:
        end_cause = mh.classify_end(unexpected)
        failure_reason = f"{type(unexpected).__name__}: {unexpected}"
      elif sweep_failed:
        end_cause = "sweep_failed"
      elif final_check_exc is not None:
        end_cause = mh.classify_end(final_check_exc)
      elif first_err:
        failure_reason = first_err[0][0]
        end_cause = mh.classify_end(first_err[0][1])
      # A kill that no wave's check saw, with the last wave counted: the kill came
      # after it, while the fleet had that size (at the target, during the last
      # check). That size did not hold. This is so whatever names the end, a stop
      # signal too.
      late_kill = cg_end.oom_kill_events > 0 and not oom_text and ramp["density"] == ramp["count"]
      if late_kill or sweep_failed or final_check_exc is not None:
          # Also: the check at the target failed, so the target is not a count that held.
          ramp["density"] = ramp["prev"]

      # The last row is written from the read of the cgroup that named the end
      # (cg_end). A second read could count a kill that the end cause does not know.
      final_row = _record_milestone(
          max_ok,
          f"DONE:{failure_reason}" if stop_flag.is_set() else f"CAP_OK:{final_verified}/{final_target}",
          end_cause,
          cg_end,
      )
      final_row["rewake_ids"] = rewake_ids
      if coord is not None:
          # The coordinator's own texts (an error it kept) can hold a path.
          final_row["coordinator_summary"] = {
              k: mh.safe_text(v) if isinstance(v, str) else v for k, v in coord.summary().items()
          }
      # --fault-plan: the faults, after the run's row and before the VMs go. No plan: {}.
      final_row.update(fault_plan.run_phase(coord, workload, max_ok, ctx, run_id, stop_flag.is_set(), _STOP))
    finally:
        try:
            stall.stop()
            if reclaimer is not None:
                reclaimer.stop()
            if coord is not None:
                coord.stop()
            if base_runner is not None:
                base_runner.cleanup()
            if golden_pin is not None:
                golden_pin.close()
        finally:
            # After the last VM has gone, also after a stop signal or an error, and
            # also when the cleanup above raised: the mode's tear-down for the cell,
            # so that host settings are put back. Its error is counted in the row.
            hooks.cell_teardown()

    # After every VM process has gone: what the exit gave back. One sample now, one
    # after the kernel has had a few seconds to free what the VMs held.
    end_sample = samples[-1]
    no_vms = {"live_vms": 0, "frozen_vms": 0, "parked_alive": 0}
    after = mh.sample_cgroup(_cgroup_dir())
    _write_sample(after, max_ok, "after_cleanup", no_vms)
    # Processes that are still in the sandbox cgroup after the cleanup. A cgroup
    # that is gone holds none (the kernel removes only an empty one).
    procs_left = mh.procs_in_tree(_cgroup_dir())  # with the VMs' own cgroups, if the mode made any
    if not mock:
        if coord is not None:
            remove_cgroup_dir(coord.cgroup.path)
        if isinstance(base_runner, UnscheduledBaselineRunner):
            base_runner.remove_cgroup()
    # The settle wait ends at once on a stop signal, and the last sample is then left out.
    if ctx.settle_s > 0 and not _STOP.wait(ctx.settle_s):
        after = mh.sample_cgroup(_cgroup_dir())
        _write_sample(after, max_ok, "after_settle", no_vms)

    final_row["end_cause"] = end_cause
    final_row["procs_left"] = procs_left
    if ctx.runs.enabled:
        # One contract row per run: the 30 common columns, then this harness's metrics.
        contract_row = dict(prov)
        for key, val in final_row.items():
            if key not in contract_row and key not in ("coordinator_summary", "rewake_ids"):
                contract_row[key] = val
        contract_row["samples"] = len(samples)
        contract_row.update({f"tuning_{k}": v for k, v in tuning.items()})
        contract_row.update(mh.memstat_row_columns(end_sample))
        contract_row.update(mh.kvm_slab_columns(after["host"]["kvm_slabs"], "kvmslab_after"))
        # A mode with hooks: its calls, its errors and its own totals. None for the other modes.
        contract_row.update({k: v for k, v in hooks.columns().items() if k not in contract_row})
        ctx.runs.append_or_rescue("density.jsonl", contract_row)
        # One line for each freeze that ended a real VM (FCCoordinator.freeze_entries): its
        # stamps and the helper's split. After the run's row, so that a record cannot cost
        # the row. The stand-in runtime, a live baseline and a coordinator without the
        # function have no record, and then no file is made.
        entries = getattr(coord, "freeze_entries", list)()
        if entries:
            # Here and not at the top: the import puts that mode into the registry.
            from benchmarks.firecracker import mode_copack_loss
            for entry in entries:
                ctx.runs.append_or_rescue(
                    mode_copack_loss.FREEZES_FILE,
                    {"schema": mode_copack_loss.FREEZES_SCHEMA, "run_id": run_id, **stamps_in_ms(entry)},
                )
    return final_row


def stamps_in_ms(entry: dict[str, Any]) -> dict[str, Any]:
    """A freeze record as its line holds it: each stamp `<name>_mono_ns` becomes
    `<name>_mono_ms` in its place, in ms with 6 decimal places. A results file holds
    a time in seconds or milliseconds only (the leak rule's own text): a stamp in ns
    has 12 digits while the host has been up for 100 to 1,000 s, and the rule refuses
    12 digits. A stamp of 0 ("no stamp") stays 0. The record itself stays in ns."""
    return {
        (key[: -len("_ns")] + "_ms" if key.endswith("_mono_ns") else key):
            (round(val / 1_000_000, 6) if key.endswith("_mono_ns") and val else val)
        for key, val in entry.items()
    }


def build_arg_parser() -> argparse.ArgumentParser:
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
    ap.add_argument("--max-vms", type=int, default=0,
                    help="0 => 1024 for calib_c, 512 for py314; at most 4095. A run goes on until "
                         "something stops it (see end_cause) or to this count.")
    ap.add_argument(
        "--swap-gb", type=int, default=0,
        help="memory.swap.max in GiB for swap modes; 0 => the size in the mode name (swap_<N>g)",
    )
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--memory-max-mb", type=int, default=5120)
    ap.add_argument("--work-dir", default="/mnt/nvme/coloc")
    ap.add_argument("--nvme-mount", default="/mnt/nvme")
    ap.add_argument("--bin-dir", default="./bin")
    ap.add_argument("--kernel", default="/mnt/nvme/coloc/assets/vmlinux")
    ap.add_argument("--rootfs", default="/mnt/nvme/coloc/assets/rootfs.ext4")
    ap.add_argument("--out-csv", default="results/density_stress.csv")
    ap.add_argument("--seed", type=int, default=42, help="seed of the re-wake and sweep choices")
    ap.add_argument(
        "--fd-limit", type=int, default=0,
        help="soft RLIMIT_NOFILE for the harness and every Firecracker; 0 => keep the inherited "
             "limit (raised to 65536 if lower). Recorded in every row.",
    )
    ap.add_argument(
        "--runs-dir", default="results/runs",
        help="contract rows go to <runs-dir>/<COPACK_EXPERIMENT_ID>/density.jsonl; '' => none",
    )
    ap.add_argument(
        "--runtime", choices=("firecracker", "mock"), default="firecracker",
        help="mock runs the coordinator without KVM (dry runs and tests)",
    )
    ap.add_argument(
        "--verify-sweep", choices=("sample", "full"), default="sample",
        help="sample: re-wake 100 (C) or 64 (Python) VMs at the end and stop at the first failure. "
             "full: keep a host-side ledger, check every VM at the end and report each one.",
    )
    ap.add_argument(
        "--memory-high-pct", type=float, default=0.0,
        help="memory.high of the sandbox cgroup as a percent of --memory-max-mb; 0 => unset",
    )
    ap.add_argument(
        "--zswap-max-mb", type=int, default=-1,
        help="memory.zswap.max of the sandbox cgroup in MiB; -1 => unset",
    )
    ap.add_argument(
        "--proactive-reclaim", choices=("off", "psi"), default="off",
        help="psi: a TMO-style loop writes memory.reclaim while memory PSI is under the target",
    )
    ap.add_argument("--reclaim-psi-target", type=float, default=0.1,
                    help="memory PSI some avg10 (percent) under which the loop reclaims")
    ap.add_argument("--reclaim-step-pct", type=float, default=0.5,
                    help="share of memory.current asked for per step, in percent")
    ap.add_argument("--reclaim-interval-s", type=float, default=1.0)
    ap.add_argument(
        "--golden-cache", choices=("sandbox", "host"), default="sandbox",
        help="host: the harness reads and maps the golden memory file before the first VM, "
             "so its page cache is charged outside the sandbox cgroup. sandbox: the harness does not, "
             "so that page cache is charged to the sandbox cgroup.",
    )
    ap.add_argument(
        "--block", type=int, default=None,
        help="launch number of the machine within the experiment (block=<n> in cell_extra); "
             "default: COPACK_BLOCK, else 0",
    )
    ap.add_argument(
        "--settle-s", type=float, default=None,
        help="seconds between cleanup and the last memory sample; default 3 (0 with --runtime mock)",
    )
    ap.add_argument(
        "--fresh-vm-mb", type=float, default=-1.0,
        help="size of a fresh VM that a CoPack mode gives to the coordinator's admission reserve, in MiB; "
             "default -1 = the VM's guest memory; 0 = none (the coordinator learns it from the first VM)",
    )
    ap.add_argument(
        "--stall-s", type=float, default=120.0,
        help="the stall rule: end the ramp as step_timeout when no new VM was launched for this "
             "many seconds while the sandbox cgroup sat at memory.max (99%%) or memory.high",
    )
    ap.add_argument(
        "--merge-gate-budget-ms", type=int, default=0,
        help="scheduled modes: the coordinator's merge_gate_budget_ms, the ms that one merge may wait at "
             "the I/O gate in all before it goes on without waiting; 0 => off (the merge waits as it did)",
    )
    ap.add_argument(
        "--stale-cgroups", choices=("refuse", "clean"), default="refuse",
        help="cgroups that an earlier run left: refuse to start (default), or kill and remove them",
    )
    # --- The shape of the cell's VMs (mh.Shape). Every default is the harness as it was.
    ap.add_argument("--guest-mem-mb", type=int, default=672,
                    help="guest memory in MiB (calib_c); the heap is this less 160 MiB for the guest kernel")
    ap.add_argument("--vcpus", type=int, default=1, help="vCPUs of each VM")
    ap.add_argument(
        "--page-size", choices=mh.PAGE_SIZES, default="4k",
        help="4k; 2m: hugetlbfs pages of 2 MiB, from a pool the host has; thp: the host's transparent "
             "huge pages. 2m and thp need a cold-boot mode (S<n>_..._unique)",
    )
    ap.add_argument("--track-dirty", type=int, choices=(0, 1), default=0,
                    help="cold boots: KVM dirty-page tracking off (0) or on (1)")
    ap.add_argument("--net-device", choices=mh.NET_DEVICES, default="none",
                    help="tap: each cold-booted VM gets the tap device <--tap-prefix><its number>")
    ap.add_argument("--tap-prefix", default="fctap", help="name prefix of the tap devices")
    ap.add_argument("--touch", choices=tuple(mh.TOUCH_WORDS), default="scattered",
                    help="how a turn touches the heap (calib_c): scattered or dense")
    ap.add_argument("--touch-mb", type=float, default=36.5,
                    help="MiB that the first turn touches (calib_c), from one page to the guest's heap")
    ap.add_argument(
        "--fc-fd-limit", type=int, default=0,
        help="RLIMIT_NOFILE (soft and hard) of each Firecracker process of a live baseline (S... modes), "
             "set at its spawn with prlimit; the harness keeps its own limit. 0 => the process inherits "
             "the limit of the harness (--fd-limit). 64 or more.",
    )
    # --- end of the shape options
    ap.add_argument(
        "--check-only", action="store_true",
        help="make every check of this command line, then exit: 0 if the command line is valid. "
             "Nothing is started, written or removed.",
    )
    ap.add_argument(
        "--fault-plan", default="", type=fault_plan.plan_arg,
        help="E-MEM-5: faults to fire when the run has reached its target, one VM for each, as "
             "<kind>:<moment>[-<to>][*<count>] with commas between; kinds: helper_kill, "
             "coord_kill_freeze, pager_kill, disk_full, and no_fault:0 for the same steps with "
             "no fault (benchmarks/fault_plan.py)",
    )
    return ap


def _block_number(arg: int | None) -> int:
    if arg is not None:
        val = arg
    else:
        text = os.environ.get("COPACK_BLOCK", "")
        if text and not re.fullmatch(r"[0-9]+", text):
            raise ValueError("COPACK_BLOCK must be a whole number")
        val = int(text) if text else 0
    if val < 0:
        raise ValueError(f"--block must be 0 or more, got {val}")
    return val


def fresh_vm_mb_for(style: str, ctx: mh.RunContext, mock: bool, guest_mem_mb: int) -> float:
    """The size of a fresh VM that the CoPack style gives to the coordinator, in MiB.

    The coordinator's admission reserve counts a first wake at this size. Without it,
    the coordinator knows no size before the first VM has finished a turn, and the
    first wakes together can pass the cap. The default is the declared size of a VM:
    its guest memory (the size of the mock guest in a mock run). `--fresh-vm-mb`
    gives another size, and 0 gives none. The baseline styles give none.
    """
    if style != "copack":
        return 0.0
    if ctx.fresh_vm_mb >= 0:
        return float(ctx.fresh_vm_mb)
    return _full_snapshot_bytes(mock, guest_mem_mb) / (1024.0 * 1024.0)


def _full_snapshot_bytes(mock: bool, guest_mem_mb: int = 672) -> int:
    """Disk space of one parked VM of the Full-snapshot style."""
    return mem_modes.MOCK_PAGES * mem_modes.PAGE if mock else guest_mem_mb * 1024 * 1024


def _check_full_snapshot_room(mode: str, max_vms: int, mock: bool, work_dir: str) -> None:
    """--check-only: the room for one full memory file per VM, on the nearest
    folder of `work_dir` that exists. The run makes the same check on its
    snapshots folder before its first launch."""
    probe = Path(work_dir).resolve()
    while not probe.exists():
        probe = probe.parent
    need = _full_snapshot_bytes(mock) * max_vms + GIB
    free = mh.free_bytes(probe)
    if free < need:
        raise mh.DiskFull(
            f"disk: {mode} keeps one full memory file per VM and needs about "
            f"{need / GIB:.0f} GiB; {free / GIB:.0f} GiB are free"
        )


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    fault_plan.check_run(args, REPO_DIR)  # --fault-plan: a plan that this run cannot take ends here, exit 2
    # From the first line on, a terminal that has gone cannot stop the harness:
    # every print goes through the console object, which leaves a lost stream alone.
    old_stdout = sys.stdout
    console = mh.ConsoleTee(old_stdout)
    sys.stdout = console  # type: ignore[assignment]
    # A warning that a library logs (the coordinator counts an admission case with one) goes
    # through the console too. With no handler, the logging module writes it to stderr, and a
    # stderr that has gone would change the exit code at the interpreter's last flush.
    log_handler = logging.StreamHandler(console)
    log_handler.setLevel(logging.WARNING)
    logging.getLogger().addHandler(log_handler)
    try:
        return _run(args, console)
    finally:
        logging.getLogger().removeHandler(log_handler)
        sys.stdout = old_stdout
        console.close()
        if console.stream_lost:
            # Point the lost stream at the null device, so that the interpreter's
            # last flush of it cannot change the exit code.
            try:
                null_fd = os.open(os.devnull, os.O_WRONLY)
                os.dup2(null_fd, old_stdout.fileno())
                os.close(null_fd)
            except (OSError, ValueError, AttributeError):
                pass
        # The same for the error stream: a warning of the coordinator's log goes
        # there, and what a terminal that has gone did not take is still in its buffer.
        # A process that starts with descriptor 2 closed has no error stream at all
        # (sys.stderr is None): that is no error of the run either.
        try:
            sys.stderr.flush()
        except (OSError, ValueError, AttributeError):
            try:
                null_fd = os.open(os.devnull, os.O_WRONLY)
                os.dup2(null_fd, sys.stderr.fileno())
                os.close(null_fd)
            except (OSError, ValueError, AttributeError):
                pass


def _run(args: argparse.Namespace, console: mh.ConsoleTee) -> int:
    mock = args.runtime == "mock"

    # --- Every check that can refuse the run comes before any VM, cgroup or file. ---
    max_vms = mh.check_max_vms(args.max_vms or (1024 if args.workload == "calib_c" else 512))
    for mode in args.modes:
        mh.swap_mb_for_mode(mode, args.swap_gb)  # a bad mode name or size fails here
    mh.apply_cgroup_tuning(".", args.memory_max_mb, args.memory_high_pct, args.zswap_max_mb, write=False)
    block = _block_number(args.block)
    # `not (0 <= x <= 600)` also refuses nan; inf is above the range.
    if args.settle_s is not None and not 0.0 <= args.settle_s <= 600.0:
        raise ValueError(f"--settle-s must be from 0 to 600 seconds, got {args.settle_s}")
    if not 0.0 < args.stall_s <= 3600.0:  # also refuses nan
        raise ValueError(f"--stall-s must be above 0 and at most 3600 seconds, got {args.stall_s}")
    # --- The shape: refused here when it cannot run with these modes or on this host.
    shape = mh.Shape(guest_mem_mb=args.guest_mem_mb, vcpus=args.vcpus, page_size=args.page_size,
                     track_dirty=args.track_dirty, net_device=args.net_device, touch=args.touch,
                     touch_mb=args.touch_mb, fc_fd_limit=args.fc_fd_limit)
    shape.check(args.workload, [mh.base_mode(m) for m in args.modes])
    if not mock:
        try:
            mh.check_huge_page_pool(shape, max_vms, MEMINFO_PATH.read_text(encoding="utf-8"))
        except OSError:
            mh.check_huge_page_pool(shape, max_vms, "")
        mh.check_taps(shape, max_vms, args.tap_prefix)
    # --- end of the shape checks
    mh.check_fd_limit(args.fd_limit)
    mh.check_fc_fd_limit(shape.fc_fd_limit, mock)
    if not 0 <= args.merge_gate_budget_ms <= 2147483647:  # the coordinator's own range
        raise ValueError(f"--merge-gate-budget-ms must be 0 (off) to 2147483647, got {args.merge_gate_budget_ms}")
    mh.provenance_is_fake()  # the two on-off switches of the environment take 0 or 1 only
    mh.env_switch("COPACK_ENFORCE_EAGER", "1")
    experiment_id = os.environ.get("COPACK_EXPERIMENT_ID", "DRY")
    if not re.fullmatch(r"E[0-9]{2}[a-z]?|DRY|OLD", experiment_id):
        raise ValueError(f"COPACK_EXPERIMENT_ID {experiment_id!r} is not E<nn>[a-z], DRY or OLD")
    mh.check_patterns_file(experiment_id)
    mh.leak_patterns()  # a patterns file that is set and cannot be read stops the run here
    if not mock:
        try:
            meminfo_text = MEMINFO_PATH.read_text(encoding="utf-8")
        except OSError:
            meminfo_text = ""
        for mode in args.modes:
            if not mh.base_mode(mode).startswith("V2_"):
                mh.check_host_swap(mode, mh.swap_mb_for_mode(mode, args.swap_gb), meminfo_text)
    raw_dir = mh.raw_root(REPO_DIR, args.runs_dir) / "runs" / experiment_id
    runs = mh.RunsWriter(args.runs_dir, experiment_id, raw_dir=raw_dir)
    state: mh.SourceState | None = None
    if args.runs_dir:
        state = mh.source_state(REPO_DIR)
        mh.leak_check_diff(state.diff)
    out_p = Path(args.out_csv)
    # A run that sets --touch-mb or --fc-fd-limit has their two columns after all the others.
    late = list(shape.late_columns())
    fieldnames = FIELDNAMES + mh.DENSITY_NEW_COLUMNS + late + ([mh.TOUCH_WRITTEN_COLUMN] if late else [])
    summary_json = out_p.with_suffix(".summary.json")
    prior_summary = mh.read_summary(summary_json)
    mh.check_csv_header(out_p, fieldnames)
    stale: list[str] = []
    if not mock:
        stale = mh.clear_stale_cgroups(CGROUP_ROOT, args.stale_cgroups, dry=args.check_only)
    if args.check_only:
        # Every check above has passed. Nothing was made, removed or started.
        for mode in args.modes:
            base = mh.base_mode(mode)
            if mem_modes.snapshot_style(base) == "fullsnap" and base.startswith("V2_"):
                _check_full_snapshot_room(mode, max_vms, mock, args.work_dir)
        if stale:
            print(f"check-only: a run would remove {len(stale)} cgroup(s) of an earlier run", flush=True)
        print(f"check-only: every check passed for {len(args.modes)} mode(s) with {max_vms} VMs; "
              f"nothing was started, written or removed", flush=True)
        return 0
    block_dev = detect_block_device(args.nvme_mount)
    paths = PathsConfig(
        work_dir=args.work_dir,
        snapshots_dir=f"{args.work_dir}/snapshots",
        sockets_dir=f"{args.work_dir}/sockets",
        logs_dir=f"{args.work_dir}/logs",
        # Each shape that needs its own golden snapshot has its own folder; the
        # default shape keeps the old one.
        golden_dir=f"{args.work_dir}/golden_{args.workload}{shape.golden_suffix()}",
        kv_dir=f"{args.work_dir}/kvcache",
        bin_dir=args.bin_dir,
        kernel_path=args.kernel,
        rootfs_path=args.rootfs,
    )

    ctx = mh.RunContext(
        seed=args.seed, fd_limit=args.fd_limit, runtime=args.runtime,
        merge_gate_budget_ms=args.merge_gate_budget_ms,
        verify_sweep=args.verify_sweep,
        memory_high_pct=args.memory_high_pct, zswap_max_mb=args.zswap_max_mb,
        reclaim=args.proactive_reclaim,
        reclaim_policy=mh.ReclaimPolicy(
            psi_target_avg10=args.reclaim_psi_target, step_frac=args.reclaim_step_pct / 100.0
        ),
        reclaim_interval_s=args.reclaim_interval_s,
        golden_cache=args.golden_cache,
        block=block,
        settle_s=args.settle_s if args.settle_s is not None else (0.0 if mock else 3.0),
        fresh_vm_mb=args.fresh_vm_mb,
        stall_s=args.stall_s,
        shape=shape,
        tap_prefix=args.tap_prefix,
    )
    ctx.runs = runs
    if state is not None:
        ctx.commit, ctx.diff, ctx.patch_sha = state.commit, state.diff, state.patch_sha
        ctx.fc_version = mh.firecracker_version(paths.firecracker_bin)
        ctx.harness_version = copack_agents.__version__

    # The CSV is opened for appending; a file with another header stops the run here.
    writer = mh.CheckedCsv(out_p, fieldnames, runs)
    console.open_log(raw_dir / f"console-{mh.utc_now().replace(':', '')}-{os.getpid()}.log")
    old_handlers: dict[int, Any] = {}
    _STOP.clear()
    _STOP_NAME.clear()
    if threading.current_thread() is threading.main_thread():
        for sig in STOP_SIGNALS:
            old_handlers[sig] = signal.signal(sig, _on_stop_signal)

    summary_rows: list[dict[str, Any]] = []
    rc = 0
    finished = False
    try:
        for mode in args.modes:
            if _STOP.is_set():
                break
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
                csv_writer=writer,  # type: ignore[arg-type]
                csv_file=None,
                swap_gb=args.swap_gb,
                ctx=ctx,
            )
            summary_rows.append(row)
            if row.get("end_cause") in mh.FAILED_END_CAUSES:
                rc = rc or 1
            if _STOP.is_set():
                # Said after the mode's cleanup and its row, from what was found then.
                left = int(row.get("procs_left", 0))
                ended = ("its VMs were ended" if left == 0 else
                         f"{left} process(es) of its VMs could not be ended")
                not_run = len(args.modes) - len(summary_rows)
                print(f"\nStopped by {stop_signal()}: mode {mode} went through its cleanup, {ended} "
                      f"and its row is written; {not_run} mode(s) after it did not run.", flush=True)
        if _STOP.is_set():
            rc = 128 + int(getattr(signal, stop_signal()))
        finished = True
    finally:
        # The handlers stay until the last write, so that a signal cannot cut one.
        writer.close()
        if summary_rows:
            mh.write_summary(summary_json, prior_summary, summary_rows, runs)
        if runs.rescued:
            print(f"ERROR: {runs.rescued} row(s) could not be written; they are in the raw folder", flush=True)
            rc = rc or 1
        if finished:
            print(f"\nSaved CSV to {out_p} and summary to {summary_json}", flush=True)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
