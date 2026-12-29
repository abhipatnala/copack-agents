"""Strict Linux cgroup v2 memory/swap controller, working-set accounting, PSI monitor, and RSS telemetry."""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("copack_agents.cgroup")


@dataclass
class CgroupSnapshot:
    memory_current_bytes: int = 0
    memory_peak_bytes: int = 0
    swap_current_bytes: int = 0
    swap_peak_bytes: int = 0
    anon_bytes: int = 0
    file_bytes: int = 0
    active_file_bytes: int = 0
    inactive_file_bytes: int = 0
    shmem_bytes: int = 0
    kernel_bytes: int = 0
    pagetables_bytes: int = 0
    slab_bytes: int = 0
    slab_reclaimable_bytes: int = 0
    slab_unreclaimable_bytes: int = 0
    oom_events: int = 0
    oom_kill_events: int = 0
    psi_some_avg10: float = 0.0
    psi_full_avg10: float = 0.0
    psi_some_total_us: int = 0
    psi_full_total_us: int = 0

    @property
    def reclaimable_cache_bytes(self) -> int:
        """Clean file page cache + reclaimable kernel slab that Linux evicts on demand."""
        return self.inactive_file_bytes + self.slab_reclaimable_bytes

    @property
    def effective_working_bytes(self) -> int:
        """Non-reclaimable working-set bytes (excludes dead clean inactive_file/slab_reclaimable).

        Prevents clean page cache left behind by exited sandboxes from ratcheting up
        elastic memory requests or triggering spurious OOM backpressure.
        """
        if self.memory_current_bytes <= 0:
            return 0
        reclaimable = self.reclaimable_cache_bytes
        if reclaimable <= 0:
            return self.memory_current_bytes
        return max(
            self.anon_bytes + self.shmem_bytes,
            max(0, self.memory_current_bytes - reclaimable),
        )

    @property
    def memory_current_mb(self) -> float:
        return self.memory_current_bytes / (1024.0 * 1024.0)

    @property
    def effective_working_mb(self) -> float:
        return self.effective_working_bytes / (1024.0 * 1024.0)

    @property
    def memory_peak_mb(self) -> float:
        return self.memory_peak_bytes / (1024.0 * 1024.0)

    @property
    def swap_peak_mb(self) -> float:
        return self.swap_peak_bytes / (1024.0 * 1024.0)

    @property
    def kernel_mb(self) -> float:
        return self.kernel_bytes / (1024.0 * 1024.0)

    @property
    def shmem_mb(self) -> float:
        return self.shmem_bytes / (1024.0 * 1024.0)


def read_proc_vmrss_bytes(pid: int) -> int:
    """Read live VmRSS from /proc/<pid>/status (returns 0 if unavailable)."""
    status_path = Path(f"/proc/{pid}/status")
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except OSError:
        return 0
    return 0


def read_host_mem_available_bytes() -> int:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return 0
    return 0


class CgroupV2Controller:
    """Manages /sys/fs/cgroup/<name> with strict memory.max and memory.swap.max."""

    def __init__(
        self,
        name: str,
        memory_max_bytes: int,
        swap_max_bytes: int = 0,
        root: str | Path = "/sys/fs/cgroup",
        mock: bool = False,
    ) -> None:
        self.name = name
        self.memory_max_bytes = int(memory_max_bytes)
        self.swap_max_bytes = int(swap_max_bytes)
        self.root = Path(root)
        self.path = self.root / name
        self.mock = mock
        self._mock_current_bytes = 0
        self._mock_peak_bytes = 0
        self._mock_psi_avg10 = 0.0

    def setup(self) -> None:
        if self.mock:
            return
        subtree = self.root / "cgroup.subtree_control"
        if subtree.exists():
            try:
                cur = subtree.read_text(encoding="utf-8")
                if "memory" not in cur:
                    subtree.write_text("+memory +pids\n", encoding="utf-8")
            except OSError:
                pass

        self.path.mkdir(parents=True, exist_ok=True)
        self._write("memory.max", str(self.memory_max_bytes))
        self._write("memory.swap.max", str(self.swap_max_bytes))
        try:
            self._write("pids.max", "max")
        except OSError:
            pass

    def set_memory_max(self, new_bytes: int) -> bool:
        """Apply new memory.max to kernel cgroup v2. Returns False on OSError without mutating state."""
        target = max(4096, int(new_bytes))
        if self.mock:
            self.memory_max_bytes = target
            return True
        try:
            self._write("memory.max", str(target))
        except OSError as exc:
            log.warning("Failed to set cgroup %s memory.max=%d: %s", self.name, target, exc)
            return False
        self.memory_max_bytes = target
        return True

    def reclaim_clean_cache(self, target_bytes: int) -> bool:
        """Proactively ask Linux 6.1+ cgroup v2 memory.reclaim to evict clean page cache."""
        if self.mock or target_bytes <= 0:
            return False
        reclaim_file = self.path / "memory.reclaim"
        if not reclaim_file.exists():
            return False
        try:
            # Kernel returns EAGAIN if fewer bytes than requested were reclaimable; that is normal.
            reclaim_file.write_text(f"{int(target_bytes)}\n", encoding="utf-8")
            return True
        except OSError:
            return False

    def reset_peaks(self) -> None:
        if self.mock:
            self._mock_peak_bytes = self._mock_current_bytes
            return
        for fname in ("memory.peak", "memory.swap.peak"):
            p = self.path / fname
            if p.exists():
                try:
                    p.write_text("reset\n", encoding="utf-8")
                except OSError:
                    pass

    def add_pid(self, pid: int) -> None:
        if self.mock:
            return
        self._write("cgroup.procs", str(pid))

    def list_pids(self) -> list[int]:
        if self.mock:
            return []
        try:
            txt = (self.path / "cgroup.procs").read_text(encoding="utf-8")
            return [int(x) for x in txt.split() if x.isdigit()]
        except OSError:
            return []

    def kill_all(self) -> None:
        if self.mock:
            return
        kill_file = self.path / "cgroup.kill"
        if kill_file.exists():
            try:
                kill_file.write_text("1\n", encoding="utf-8")
                return
            except OSError:
                pass
        for pid in self.list_pids():
            try:
                os.kill(pid, 9)
            except OSError:
                pass

    def set_mock_usage(self, current_bytes: int, psi_avg10: float = 0.0) -> None:
        self._mock_current_bytes = max(0, current_bytes)
        if self._mock_current_bytes > self._mock_peak_bytes:
            self._mock_peak_bytes = self._mock_current_bytes
        self._mock_psi_avg10 = psi_avg10

    def read_memory_current(self) -> int:
        if self.mock:
            return self._mock_current_bytes
        return self._read_int("memory.current", 0)

    def read_effective_memory_bytes(self) -> int:
        """Read non-reclaimable working-set bytes (anon/active, excluding dead inactive_file)."""
        if self.mock:
            # Delegate so a test that patches read_memory_current sees the same value here.
            return self.read_memory_current()
        return self.snapshot().effective_working_bytes

    def snapshot(self) -> CgroupSnapshot:
        if self.mock:
            return CgroupSnapshot(
                memory_current_bytes=self._mock_current_bytes,
                memory_peak_bytes=self._mock_peak_bytes,
                psi_some_avg10=self._mock_psi_avg10,
            )

        snap = CgroupSnapshot(
            memory_current_bytes=self._read_int("memory.current", 0),
            memory_peak_bytes=self._read_int("memory.peak", 0),
            swap_current_bytes=self._read_int("memory.swap.current", 0),
            swap_peak_bytes=self._read_int("memory.swap.peak", 0),
        )

        stat_p = self.path / "memory.stat"
        if stat_p.exists():
            try:
                kv: dict[str, int] = {}
                for line in stat_p.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1].isdigit():
                        kv[parts[0]] = int(parts[1])
                snap.anon_bytes = kv.get("anon", 0)
                snap.file_bytes = kv.get("file", 0)
                snap.active_file_bytes = kv.get("active_file", 0)
                snap.inactive_file_bytes = kv.get("inactive_file", 0)
                snap.shmem_bytes = kv.get("shmem", 0)
                snap.kernel_bytes = kv.get("kernel", 0)
                snap.pagetables_bytes = kv.get("pagetables", 0)
                snap.slab_bytes = kv.get("slab", 0)
                snap.slab_reclaimable_bytes = kv.get("slab_reclaimable", 0)
                snap.slab_unreclaimable_bytes = kv.get("slab_unreclaimable", 0)
            except OSError:
                pass

        ev_p = self.path / "memory.events"
        if ev_p.exists():
            try:
                for line in ev_p.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) == 2 and parts[1].isdigit():
                        if parts[0] == "oom":
                            snap.oom_events = int(parts[1])
                        elif parts[0] == "oom_kill":
                            snap.oom_kill_events = int(parts[1])
            except OSError:
                pass

        psi_p = self.path / "memory.pressure"
        if psi_p.exists():
            try:
                for line in psi_p.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    kind = parts[0]
                    vals: dict[str, str] = {}
                    for tok in parts[1:]:
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            vals[k] = v
                    if kind == "some":
                        snap.psi_some_avg10 = float(vals.get("avg10", "0"))
                        snap.psi_some_total_us = int(vals.get("total", "0"))
                    elif kind == "full":
                        snap.psi_full_avg10 = float(vals.get("avg10", "0"))
                        snap.psi_full_total_us = int(vals.get("total", "0"))
            except (OSError, ValueError):
                pass

        return snap

    def run_in_cgroup_cmd(self, cmd: list[str]) -> list[str]:
        """Wrap command so child enters cgroup.procs BEFORE exec."""
        if self.mock:
            return cmd
        procs_file = str(self.path / "cgroup.procs")
        return ["sh", "-c", f'echo $$ > "{procs_file}" && exec "$@"', "_", *cmd]

    def spawn_in_cgroup(
        self,
        cmd: list[str],
        stdout: object = subprocess.DEVNULL,
        stderr: object = subprocess.DEVNULL,
        *,
        raw_log: str | os.PathLike[str] | None = None,
    ) -> subprocess.Popen[bytes]:
        """Start ``cmd`` as a member of the cgroup.

        By default the child's output is dropped. With ``raw_log``
        the child's stdout and stderr are appended to that file. Its folder
        must exist. The file is a raw log: nothing checks it for host names
        or paths, so it belongs in the raw folder of a run, never in results/.

        This function does not check where the file is. The caller takes the
        path from the raw-folder helper, which refuses results/ and any folder
        in it: ``raw_dir`` in copack_agents/provenance.py for a harness, and
        ``copack_check_raw_dir`` in scripts/copack_env.sh for a run script
        (no run script sources that file yet; each has its own copy of the
        check). A path that a caller builds by another route is not checked
        by anything.
        """
        if raw_log is not None:
            if stdout != subprocess.DEVNULL or stderr != subprocess.DEVNULL:
                raise ValueError("give raw_log or stdout and stderr, not both")
            with open(raw_log, "ab") as log:
                # The child gets its own copy of the descriptor, so the file can close here.
                return self._spawn(cmd, log, subprocess.STDOUT)
        return self._spawn(cmd, stdout, stderr)

    def _spawn(self, cmd: list[str], stdout: object, stderr: object) -> subprocess.Popen[bytes]:
        if self.mock:
            return subprocess.Popen(cmd, stdout=stdout, stderr=stderr)
        procs_file = str(self.path / "cgroup.procs")

        def _preexec() -> None:
            with open(procs_file, "w", encoding="utf-8") as f:
                f.write(f"{os.getpid()}\n")

        return subprocess.Popen(cmd, stdout=stdout, stderr=stderr, preexec_fn=_preexec)

    def _write(self, rel: str, value: str) -> None:
        (self.path / rel).write_text(f"{value}\n", encoding="utf-8")

    def _read_int(self, rel: str, default: int = 0) -> int:
        try:
            txt = (self.path / rel).read_text(encoding="utf-8").strip()
            return int(txt) if txt != "max" else -1
        except (OSError, ValueError):
            return default
