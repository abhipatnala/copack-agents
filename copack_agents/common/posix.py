"""Shared POSIX / OS low-level helpers (barriers, PID checks, fadvise, clamping, host RAM)."""

from __future__ import annotations

import os
import platform
import subprocess
import threading
from pathlib import Path

_U64_MAX = (1 << 64) - 1
_U32_MAX = (1 << 32) - 1

# Uncontended OS mutex acting as a portable full acquire/release hardware memory
# barrier on weakly-ordered ARM64 (Grace / Apple Silicon) and x86_64 seqlocks.
_FENCE_LOCK = threading.Lock()


def memory_fence() -> None:
    """Full acquire/release barrier for lock-free cross-process mmap seqlocks."""
    with _FENCE_LOCK:
        pass


def clamp_u64(val: int) -> int:
    iv = int(val)
    if iv < 0:
        return 0
    if iv > _U64_MAX:
        return _U64_MAX
    return iv


def clamp_u32(val: int) -> int:
    iv = int(val)
    if iv < 0:
        return 0
    if iv > _U32_MAX:
        return _U32_MAX
    return iv


def pid_alive(pid: int) -> bool:
    """Return True if process `pid` currently exists (including across privilege boundaries)."""
    if pid <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def fadvise_dontneed_fd(fd: int, sync_dirty: bool = False) -> None:
    """Evict file pages for `fd` from the OS page cache via POSIX_FADV_DONTNEED (safe no-op on macOS)."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    if sync_dirty and hasattr(os, "fdatasync"):
        try:
            os.fdatasync(fd)
        except OSError:
            pass
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def drop_file_page_cache(path: Path) -> None:
    """Drop OS page cache for a file path via a single non-blocking POSIX_FADV_DONTNEED call."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")) or not path.exists():
        return
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        fadvise_dontneed_fd(fd, sync_dirty=False)
    finally:
        os.close(fd)


def read_total_ram_gb() -> float:
    """Return host physical RAM in GiB (rounded to 0.1 GiB) on macOS and Linux."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.0,
            ).strip()
            return round(int(out) / (1024**3), 1)
        except Exception:
            return 0.0
    if sys_name == "Linux":
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 1)
        except (OSError, ValueError):
            return 0.0
    return 0.0
