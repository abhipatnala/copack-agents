"""Background Disk-Quota Garbage Collector for vLLM's NVMe FS KV Cache Tier.

Stock vLLM 0.35.0 TieringOffloadingSpec (fs tier) writes offloaded KV block files
to disk without deleting old blocks once agents exit.

This stdlib-only GC monitors disk utilization (or kv_dir byte quota) and evicts
the oldest KV block files whenever usage crosses high_watermark_pct down to
target_watermark_pct, leaving recently touched files (age < min_file_age_s) alone.

Timestamp caveat: on Linux filesystems mounted with `-o noatime`, the kernel does
not update `st_atime` on reads, so `max(st_mtime, st_atime)` falls back to `st_mtime`
(creation-age FIFO order rather than true read-LRU). Mount the KV volume with
`-o relatime` if read-age preservation is required.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class NVMeGCStats:
    sweeps: int = 0
    files_deleted: int = 0
    bytes_reclaimed: int = 0
    last_used_pct: float = 0.0


class NVMeKVGarbageCollector:
    """Periodic disk-quota sweeper bounding growth of vLLM's NVMe FS KV tier."""

    def __init__(
        self,
        kv_dir: str | Path,
        mount_path: str | Path | None = None,
        high_watermark_pct: float = 70.0,
        target_watermark_pct: float = 55.0,
        max_kv_dir_bytes: int | None = None,
        min_file_age_s: float = 60.0,
        interval_s: float = 15.0,
        timestamp_mode: str = "mtime",
    ) -> None:
        if timestamp_mode not in ("mtime", "max_mtime_atime"):
            raise ValueError(f"Unsupported timestamp_mode: {timestamp_mode!r}")
        self.kv_dir = Path(kv_dir)
        self.mount_path = Path(mount_path) if mount_path is not None else self.kv_dir
        self.high_watermark_pct = high_watermark_pct
        self.target_watermark_pct = min(target_watermark_pct, high_watermark_pct - 2.0)
        self.max_kv_dir_bytes = max_kv_dir_bytes
        self.min_file_age_s = max(0.0, min_file_age_s)
        self.interval_s = max(1.0, interval_s)
        self.timestamp_mode = timestamp_mode

        self.stats = NVMeGCStats()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.sweep_once()
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def _list_kv_files(self) -> list[tuple[float, int, Path]]:
        """Return [(last_access_ts, size_bytes, path)] sorted oldest-first."""
        items: list[tuple[float, int, Path]] = []
        if not self.kv_dir.exists():
            return items
        for root, _, filenames in os.walk(self.kv_dir):
            for fname in filenames:
                p = Path(root) / fname
                try:
                    st = p.lstat()
                    if not os.path.isfile(p) or os.path.islink(p):
                        continue
                    # Default to explicit st_mtime (honest FIFO age even on -o noatime mounts);
                    # callers on -o relatime mounts can opt into max(st_mtime, st_atime).
                    ts = (
                        max(st.st_mtime, st.st_atime)
                        if self.timestamp_mode == "max_mtime_atime"
                        else st.st_mtime
                    )
                    items.append((ts, st.st_size, p))
                except OSError:
                    continue
        items.sort(key=lambda x: x[0])
        return items

    def sweep_once(self) -> int:
        """Run one quota check & LRU eviction pass. Returns bytes reclaimed."""
        if not self.kv_dir.exists():
            return 0

        now = time.time()
        reclaimed_bytes = 0
        reclaimed_files = 0
        need_reclaim_bytes = 0

        # Check disk watermark on mount_path
        used_pct = 0.0
        if self.mount_path.exists():
            du = shutil.disk_usage(self.mount_path)
            if du.total > 0:
                used_pct = 100.0 * du.used / du.total
                if used_pct >= self.high_watermark_pct:
                    target_used = int(du.total * (self.target_watermark_pct / 100.0))
                    need_reclaim_bytes = max(need_reclaim_bytes, max(0, du.used - target_used))

        files: list[tuple[float, int, Path]] | None = None
        if self.max_kv_dir_bytes is not None:
            files = self._list_kv_files()
            total_dir_bytes = sum(sz for _, sz, _ in files)
            if total_dir_bytes > self.max_kv_dir_bytes:
                target_dir = int(self.max_kv_dir_bytes * 0.80)
                need_reclaim_bytes = max(need_reclaim_bytes, max(0, total_dir_bytes - target_dir))

        if need_reclaim_bytes > 0:
            if files is None:
                files = self._list_kv_files()
            for ts, sz, p in files:
                if reclaimed_bytes >= need_reclaim_bytes:
                    break
                if (now - ts) < self.min_file_age_s:
                    continue
                try:
                    p.unlink()
                    reclaimed_bytes += sz
                    reclaimed_files += 1
                except OSError:
                    continue

        with self._lock:
            self.stats.sweeps += 1
            self.stats.files_deleted += reclaimed_files
            self.stats.bytes_reclaimed += reclaimed_bytes
            self.stats.last_used_pct = round(used_pct, 2)
        return reclaimed_bytes
