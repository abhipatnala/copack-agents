"""Live vLLM Prometheus Metrics Reader & Dynamic Unified-Memory Budget Rebalancer (v2.4).

1. scrape_vllm_metrics():
   Reads live engine-internal telemetry directly from vLLM 0.35.0 /metrics:
     - vllm:kv_cache_usage_perc (GPU VRAM KV pressure)
     - vllm:num_requests_waiting_by_reason{reason="capacity"} (true KV exhaustion)
     - vllm:num_requests_kv_fetch_by_stage{stage="in_progress"} (active NVMe KV fetches)
     - vllm:prefix_cache_{queries,hits}_total & external_prefix_cache_{queries,hits}_total

2. UnifiedMemoryRebalancer:
   Designed for single-pool unified-memory hardware (Apple Silicon, NVIDIA DGX Spark,
   AMD Strix Halo) and Linux cgroup v2 hosts: dynamically shifts RAM between the
   sandbox cgroup (`memory.max`) and the LLM KV/host pool based on live bidirectional
   pressure (sandbox wake latency + PSI vs. vLLM KV occupancy + offload miss pressure),
   always honoring safe floors (min sandbox budget and vLLM staging-buffer cliff!).
"""

from __future__ import annotations

import threading
import time
import urllib.request
from dataclasses import dataclass

from .cgroup import CgroupV2Controller


@dataclass
class VLLMMetricsSnapshot:
    prefix_queries: float = 0.0
    prefix_hits: float = 0.0
    ext_queries: float = 0.0
    ext_hits: float = 0.0
    kv_usage_perc: float = 0.0
    waiting_capacity: float = 0.0
    kv_fetch_in_progress: float = 0.0
    requests_running: float = 0.0
    requests_waiting: float = 0.0


def scrape_vllm_metrics(base_url: str, timeout_s: float = 3.0) -> VLLMMetricsSnapshot:
    """Scrape live vLLM 0.35.0 Prometheus counters (returns zeros cleanly if unreachable)."""
    snap = VLLMMetricsSnapshot()
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=timeout_s) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return snap

    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        metric, val_s = parts[0], parts[1]
        try:
            val = float(val_s)
        except ValueError:
            continue
        if metric.startswith("vllm:prefix_cache_queries_total"):
            snap.prefix_queries += val
        elif metric.startswith("vllm:prefix_cache_hits_total"):
            snap.prefix_hits += val
        elif metric.startswith("vllm:external_prefix_cache_queries_total"):
            snap.ext_queries += val
        elif metric.startswith("vllm:external_prefix_cache_hits_total"):
            snap.ext_hits += val
        elif metric.startswith("vllm:kv_cache_usage_perc"):
            snap.kv_usage_perc = max(snap.kv_usage_perc, val)
        elif metric.startswith("vllm:num_requests_waiting_by_reason") and 'reason="capacity"' in metric:
            snap.waiting_capacity += val
        elif metric.startswith("vllm:num_requests_kv_fetch_by_stage") and 'stage="in_progress"' in metric:
            snap.kv_fetch_in_progress += val
        elif metric.startswith("vllm:num_requests_running"):
            snap.requests_running += val
        elif metric.startswith("vllm:num_requests_waiting{"):
            snap.requests_waiting += val
    return snap


class UnifiedMemoryRebalancer:
    """Dynamic bidirectional RAM rebalancer between agent sandboxes and LLM KV pool.

    Enforces hard safety bounds:
      - sandbox_cap_bytes in [min_sandbox_bytes, total_budget_bytes - min_kv_bytes]
      - kv_target_bytes   = total_budget_bytes - sandbox_cap_bytes >= min_kv_bytes
    Uses hysteresis (min_interval_s + deadband thresholds) to prevent oscillation,
    and updates cgroup v2 `memory.max` live when a controller is attached.
    """

    def __init__(
        self,
        total_budget_bytes: int,
        initial_sandbox_bytes: int,
        min_sandbox_bytes: int,
        min_kv_bytes: int,
        step_bytes: int = 128 * 1024 * 1024,
        min_interval_s: float = 5.0,
        cgroup: CgroupV2Controller | None = None,
    ) -> None:
        if min_sandbox_bytes + min_kv_bytes > total_budget_bytes:
            raise ValueError("min_sandbox_bytes + min_kv_bytes exceeds total_budget_bytes")
        self.total_budget_bytes = total_budget_bytes
        self.min_sandbox_bytes = min_sandbox_bytes
        self.min_kv_bytes = min_kv_bytes
        self.max_sandbox_bytes = total_budget_bytes - min_kv_bytes
        self.step_bytes = max(32 * 1024 * 1024, step_bytes)
        self.min_interval_s = min_interval_s
        self.cgroup = cgroup

        self._lock = threading.Lock()
        self.sandbox_cap_bytes = max(
            self.min_sandbox_bytes, min(self.max_sandbox_bytes, initial_sandbox_bytes)
        )
        self.kv_target_bytes = self.total_budget_bytes - self.sandbox_cap_bytes
        self._last_shift_ts = 0.0
        self.shifts_to_sandbox = 0
        self.shifts_to_kv = 0

    def step(
        self,
        sandbox_wake_p50_ms: float,
        sandbox_psi_avg10: float,
        kv_usage_pct: float,
        kv_waiting_capacity: float = 0.0,
        now: float | None = None,
    ) -> tuple[int, int]:
        """Evaluate live bidirectional pressure and return (sandbox_cap_bytes, kv_target_bytes)."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            if self._last_shift_ts > 0 and (ts - self._last_shift_ts) < self.min_interval_s:
                return self.sandbox_cap_bytes, self.kv_target_bytes

            sb_hot = (sandbox_wake_p50_ms > 2500.0) or (sandbox_psi_avg10 >= 3.0)
            kv_hot = (kv_usage_pct >= 82.0) or (kv_waiting_capacity > 0.0)
            sb_cool = (sandbox_wake_p50_ms < 1200.0) and (sandbox_psi_avg10 < 0.5)
            kv_cool = (kv_usage_pct < 65.0) and (kv_waiting_capacity == 0.0)

            new_sb = self.sandbox_cap_bytes
            if sb_hot and kv_cool:
                # Sandboxes are waking slowly while KV has spare room -> shift RAM to sandboxes
                new_sb = min(self.max_sandbox_bytes, self.sandbox_cap_bytes + self.step_bytes)
                if new_sb > self.sandbox_cap_bytes:
                    self.shifts_to_sandbox += 1
            elif kv_hot and sb_cool:
                # LLM KV is pressured while sandboxes are cruising -> reclaim RAM for KV pool
                new_sb = max(self.min_sandbox_bytes, self.sandbox_cap_bytes - self.step_bytes)
                if new_sb < self.sandbox_cap_bytes:
                    self.shifts_to_kv += 1

            if new_sb != self.sandbox_cap_bytes:
                self.sandbox_cap_bytes = new_sb
                self.kv_target_bytes = self.total_budget_bytes - new_sb
                self._last_shift_ts = ts
                if self.cgroup is not None:
                    self.cgroup.memory_max_bytes = new_sb
                    if not self.cgroup.mock:
                        try:
                            self.cgroup._write("memory.max", str(new_sb))
                        except OSError:
                            pass

            return self.sandbox_cap_bytes, self.kv_target_bytes
