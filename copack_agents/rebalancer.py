"""Live vLLM Prometheus Metrics Reader & Bidirectional Elastic RAM Orchestrator.

1. scrape_vllm_metrics():
   Reads live engine-internal telemetry directly from vLLM 0.35.0 /metrics with
   URL scheme validation, response size cap (4 MiB), loopback-direct proxy bypass,
   and support for both labeled and label-less `vllm:num_requests_waiting`.

2. UnifiedMemoryRebalancer:
   Lightweight hysteresis budget controller for unit tests and single-cgroup checks.

3. ElasticMemoryOrchestrator:
   Production two-phase bidirectional RAM swapper enforcing strict RAM conservation
   between a zero-swap sandbox cgroup/driver (`memory.max`) and an out-of-tree
   elastic KV cache slab pool (`ElasticSlabPool` / `ElasticRAMSlabTierManager`):

       sandbox_cap_bytes + kv_pinned_bytes + kv_elastic_granted_bytes <= total_budget_bytes

   Hardening invariants:
     - Tier-2 host DRAM pressure (`kv_fill`, `evict_delta`, `miss_delta`) is decoupled
       from GPU HBM (`vllm_kv_pct`) whenever a live Tier-2 peer is attached (`kv_pid > 0`),
       eliminating premature sandbox theft and keeping `hot_evacuations` active on
       non-emergency bursts.
     - `drain_urgent` (skip hot evacuation) is gated strictly on physical OOM/PSI emergency.
     - Verifies BOTH `acked_kv_bytes <= target_kv` AND `allocated_kv_bytes <= target_kv`
       before growing sandbox RAM, and aborts cleanly if cgroup `set_memory_max()` fails.
     - Splits `_rebalance_lock` from `_state_lock` so status/metrics reads never stall
       behind 2s-5s shrink handshakes; bounds `self.trace` (`deque(maxlen=50_000)`).
"""

from __future__ import annotations

import collections
import csv
import logging
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .budget_shm import BudgetAck, BudgetSHM
from .cgroup import CgroupV2Controller, read_proc_vmrss_bytes

log = logging.getLogger("copack_agents.rebalancer")

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_MAX_METRICS_BYTES = 4 * 1024 * 1024


@dataclass
class VLLMMetricsSnapshot:
    prefix_queries: float = 0.0
    prefix_hits: float = 0.0
    ext_queries: float = 0.0
    ext_hits: float = 0.0
    kv_usage_perc: float = 0.0  # Raw vLLM Prometheus gauge in [0.0, 1.0]
    waiting_capacity: float = 0.0
    kv_fetch_in_progress: float = 0.0
    requests_running: float = 0.0
    requests_waiting: float = 0.0
    preemptions_total: float = 0.0

    @property
    def kv_usage_pct(self) -> float:
        """Return KV cache occupancy as a percentage in [0.0, 100.0]."""
        if 0.0 <= self.kv_usage_perc <= 1.0:
            return self.kv_usage_perc * 100.0
        return self.kv_usage_perc


def scrape_vllm_metrics(base_url: str, timeout_s: float = 3.0) -> VLLMMetricsSnapshot:
    """Scrape live vLLM 0.35.0 Prometheus counters (returns zeros cleanly if unreachable)."""
    snap = VLLMMetricsSnapshot()
    try:
        url = f"{base_url.rstrip('/')}/metrics"
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return snap
        host = (parsed.hostname or "").lower()
        opener = _DIRECT_OPENER if host in ("127.0.0.1", "localhost", "::1") else None
        ctx = opener.open(url, timeout=timeout_s) if opener else urllib.request.urlopen(url, timeout=timeout_s)
        with ctx as resp:
            text = resp.read(_MAX_METRICS_BYTES).decode("utf-8", errors="ignore")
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
        elif metric == "vllm:num_requests_running" or metric.startswith("vllm:num_requests_running{"):
            snap.requests_running += val
        elif metric == "vllm:num_requests_waiting" or metric.startswith("vllm:num_requests_waiting{"):
            snap.requests_waiting += val
        elif metric.startswith("vllm:num_preemptions_total"):
            snap.preemptions_total += val
    return snap


class UnifiedMemoryRebalancer:
    """Hysteresis RAM budget controller with optional two-phase pre_shrink_hook."""

    def __init__(
        self,
        total_budget_bytes: int,
        initial_sandbox_bytes: int,
        min_sandbox_bytes: int,
        min_kv_bytes: int,
        step_bytes: int = 128 * 1024 * 1024,
        min_interval_s: float = 5.0,
        cgroup: CgroupV2Controller | None = None,
        pre_shrink_hook: Callable[[int], bool] | None = None,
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
        self.pre_shrink_hook = pre_shrink_hook

        self._lock = threading.Lock()
        self.sandbox_cap_bytes = max(
            self.min_sandbox_bytes, min(self.max_sandbox_bytes, initial_sandbox_bytes)
        )
        self.kv_target_bytes = self.total_budget_bytes - self.sandbox_cap_bytes
        self._last_shift_ts = 0.0
        self.shifts_to_sandbox = 0
        self.shifts_to_kv = 0

    def step_from_metrics(
        self,
        sandbox_wake_p50_ms: float,
        sandbox_psi_avg10: float,
        metrics: VLLMMetricsSnapshot,
        now: float | None = None,
    ) -> tuple[int, int]:
        """Convert VLLMMetricsSnapshot cleanly without 0..1 vs 0..100 percentage ambiguity."""
        return self.step(
            sandbox_wake_p50_ms=sandbox_wake_p50_ms,
            sandbox_psi_avg10=sandbox_psi_avg10,
            kv_usage_pct=metrics.kv_usage_pct,
            kv_waiting_capacity=metrics.waiting_capacity,
            now=now,
            kv_usage_is_ratio=False,
        )

    def step(
        self,
        sandbox_wake_p50_ms: float,
        sandbox_psi_avg10: float,
        kv_usage_pct: float,
        kv_waiting_capacity: float = 0.0,
        now: float | None = None,
        kv_usage_is_ratio: bool | None = None,
    ) -> tuple[int, int]:
        ts = time.monotonic() if now is None else now
        if kv_usage_is_ratio is True:
            kv_pct = kv_usage_pct * 100.0
        elif kv_usage_is_ratio is False:
            kv_pct = kv_usage_pct
        else:
            kv_pct = kv_usage_pct * 100.0 if (0.0 < kv_usage_pct <= 1.0) else kv_usage_pct

        with self._lock:
            if self._last_shift_ts > 0 and (ts - self._last_shift_ts) < self.min_interval_s:
                return self.sandbox_cap_bytes, self.kv_target_bytes

            sb_hot = (sandbox_wake_p50_ms > 2500.0) or (sandbox_psi_avg10 >= 3.0)
            kv_hot = (kv_pct >= 82.0) or (kv_waiting_capacity > 0.0)
            sb_cool = (sandbox_wake_p50_ms < 1200.0) and (sandbox_psi_avg10 < 0.5)
            kv_cool = (kv_pct < 65.0) and (kv_waiting_capacity == 0.0)

            new_sb = self.sandbox_cap_bytes
            direction = 0
            if sb_hot and kv_cool:
                new_sb = min(self.max_sandbox_bytes, self.sandbox_cap_bytes + self.step_bytes)
                if new_sb > self.sandbox_cap_bytes:
                    direction = 1
            elif kv_hot and sb_cool:
                new_sb = max(self.min_sandbox_bytes, self.sandbox_cap_bytes - self.step_bytes)
                if new_sb < self.sandbox_cap_bytes:
                    direction = -1

            if direction == -1 and self.pre_shrink_hook is not None:
                if not self.pre_shrink_hook(new_sb):
                    return self.sandbox_cap_bytes, self.kv_target_bytes

            if new_sb != self.sandbox_cap_bytes:
                if self.cgroup is not None:
                    if not self.cgroup.set_memory_max(new_sb):
                        return self.sandbox_cap_bytes, self.kv_target_bytes
                if direction == 1:
                    self.shifts_to_sandbox += 1
                elif direction == -1:
                    self.shifts_to_kv += 1
                self.sandbox_cap_bytes = new_sb
                self.kv_target_bytes = self.total_budget_bytes - new_sb
                self._last_shift_ts = ts

            return self.sandbox_cap_bytes, self.kv_target_bytes


@dataclass(frozen=True)
class SandboxPressure:
    memory_current_bytes: int = 0
    memory_max_bytes: int = 0
    inflight_bytes: int = 0
    psi_some_avg10: float = 0.0
    psi_full_avg10: float = 0.0
    waiting_admitters: int = 0
    live_count: int = 0
    freezes_total: int = 0
    wake_p50_ms: float = 0.0
    avg_sandbox_bytes: int | None = None

    @property
    def effective_avg_sandbox_bytes(self) -> int:
        if self.avg_sandbox_bytes is not None and self.avg_sandbox_bytes > 0:
            return int(self.avg_sandbox_bytes)
        if self.live_count > 0 and self.memory_current_bytes > 0:
            return max(16 * 1024 * 1024, self.memory_current_bytes // self.live_count)
        return 128 * 1024 * 1024

    @property
    def utilization(self) -> float:
        if self.memory_max_bytes <= 0:
            return 0.0
        return (self.memory_current_bytes + self.inflight_bytes) / float(self.memory_max_bytes)


@dataclass(frozen=True)
class ElasticTraceSample:
    t_s: float
    sb_cap_mb: float
    sb_cur_mb: float
    kv_pinned_mb: float
    kv_target_mb: float
    kv_acked_mb: float
    kv_used_mb: float
    active_slabs: int
    kv_pid_rss_mb: float
    psi_avg10: float
    waiting_admitters: int
    tier2_hits: int
    tier2_misses: int
    tier2_evictions: int
    last_drain_us: int
    shifts_to_kv: int
    shifts_to_sb: int
    action: str


class ElasticMemoryOrchestrator:
    """Two-phase bidirectional RAM swapper between sandbox cgroup/driver and ElasticSlabPool."""

    def __init__(
        self,
        total_budget_bytes: int,
        kv_pinned_bytes: int,
        initial_sandbox_bytes: int,
        min_sandbox_bytes: int,
        min_kv_elastic_bytes: int = 0,
        slab_size_bytes: int = 128 * 1024 * 1024,
        step_slabs: int = 1,
        max_step_slabs: int | None = None,
        min_interval_s: float = 2.0,
        shrink_ack_timeout_s: float = 2.0,
        proactive_psi_threshold: float = 0.8,
        budget_shm: BudgetSHM | None = None,
        cgroup: CgroupV2Controller | None = None,
        pre_shrink_hook: Callable[[int], bool] | None = None,
        post_resize_hook: Callable[[int], bool | None] | None = None,
        sandbox_pressure_fn: Callable[[], SandboxPressure] | None = None,
        vllm_base_url: str | None = None,
        metrics_fn: Callable[[], VLLMMetricsSnapshot] | None = None,
        pacing_gate: Any | None = None,
        max_trace_samples: int = 50_000,
    ) -> None:
        if slab_size_bytes < 4096:
            raise ValueError(f"slab_size_bytes must be >= 4096, got {slab_size_bytes}")
        if step_slabs < 1:
            raise ValueError(f"step_slabs must be >= 1, got {step_slabs}")
        if max_step_slabs is not None and max_step_slabs < step_slabs:
            raise ValueError(
                f"max_step_slabs ({max_step_slabs}) must be >= step_slabs ({step_slabs})"
            )
        elastic_pool_total = int(total_budget_bytes) - int(kv_pinned_bytes)
        if elastic_pool_total <= 0:
            raise ValueError("total_budget_bytes must exceed kv_pinned_bytes")

        # Align min_kv_elastic UPWARD to whole slabs BEFORE validating budget feasibility!
        aligned_min_kv = (
            (max(0, int(min_kv_elastic_bytes)) + int(slab_size_bytes) - 1) // int(slab_size_bytes)
        ) * int(slab_size_bytes)
        if int(min_sandbox_bytes) + aligned_min_kv > elastic_pool_total:
            raise ValueError(
                f"min_sandbox_bytes ({min_sandbox_bytes}) + aligned min_kv_elastic_bytes "
                f"({aligned_min_kv}) + kv_pinned_bytes ({kv_pinned_bytes}) exceeds "
                f"total_budget_bytes ({total_budget_bytes})"
            )

        self.total_budget_bytes = int(total_budget_bytes)
        self.kv_pinned_bytes = int(kv_pinned_bytes)
        self.slab_size_bytes = int(slab_size_bytes)
        self.step_bytes = int(step_slabs * slab_size_bytes)
        self.max_step_bytes = int(
            (max_step_slabs if max_step_slabs is not None else step_slabs) * slab_size_bytes
        )
        self.proactive_psi_threshold = max(0.1, float(proactive_psi_threshold))
        self.min_sandbox_bytes = int(min_sandbox_bytes)
        self.min_kv_elastic_bytes = aligned_min_kv
        self.max_sandbox_bytes = elastic_pool_total - self.min_kv_elastic_bytes
        self.min_interval_s = float(min_interval_s)
        self.shrink_ack_timeout_s = float(shrink_ack_timeout_s)

        self.budget_shm = budget_shm
        self.cgroup = cgroup
        self.pre_shrink_hook = pre_shrink_hook
        self.post_resize_hook = post_resize_hook
        self.sandbox_pressure_fn = sandbox_pressure_fn
        self.vllm_base_url = vllm_base_url
        self.metrics_fn = metrics_fn
        self.pacing_gate = pacing_gate

        clamped_sb = max(self.min_sandbox_bytes, min(self.max_sandbox_bytes, int(initial_sandbox_bytes)))
        raw_kv = max(self.min_kv_elastic_bytes, elastic_pool_total - clamped_sb)
        aligned_kv = (raw_kv // self.slab_size_bytes) * self.slab_size_bytes
        self.sandbox_cap_bytes = elastic_pool_total - aligned_kv
        self.kv_elastic_bytes = aligned_kv

        # Separate rebalance lock from fast telemetry state lock so /v1/copack/status
        # never stalls behind a 2s wait_for_ack or 5s pre_shrink_hook!
        self._rebalance_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._start_ts = time.monotonic()
        self._last_shift_ts = 0.0
        self._prev_freezes = 0
        self._prev_evictions = 0
        self._prev_misses = 0
        self._prev_ext_queries = 0.0

        self.shifts_to_sandbox = 0
        self.shifts_to_kv = 0
        self.shrink_aborts_sandbox = 0
        self.shrink_timeouts_kv = 0
        self.trace: collections.deque[ElasticTraceSample] = collections.deque(
            maxlen=max(100, int(max_trace_samples))
        )

        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None

        if self.budget_shm is not None:
            self.budget_shm.reset(
                total_budget_bytes=self.total_budget_bytes,
                sandbox_cap_bytes=self.sandbox_cap_bytes,
                kv_pinned_bytes=self.kv_pinned_bytes,
                initial_kv_elastic_bytes=self.kv_elastic_bytes,
                slab_size_bytes=self.slab_size_bytes,
            )

    def _apply_sandbox_cap(self, new_sb_bytes: int) -> bool:
        """Apply new sandbox cap to cgroup/driver. Returns False if kernel/driver rejects resize."""
        if self.cgroup is not None:
            if not self.cgroup.set_memory_max(new_sb_bytes):
                return False
        if self.post_resize_hook is not None:
            res = self.post_resize_hook(new_sb_bytes)
            if res is False:
                if self.cgroup is not None:
                    self.cgroup.set_memory_max(self.sandbox_cap_bytes)
                return False
        return True

    def _record_trace(
        self,
        ts: float,
        sb: SandboxPressure,
        ack: BudgetAck | None,
        action: str,
    ) -> None:
        kv_rss_mb = 0.0
        if ack is not None and ack.kv_pid > 0:
            kv_rss_mb = read_proc_vmrss_bytes(ack.kv_pid) / (1024.0 * 1024.0)
        with self._state_lock:
            self.trace.append(
                ElasticTraceSample(
                    t_s=round(ts - self._start_ts, 3),
                    sb_cap_mb=round(self.sandbox_cap_bytes / (1024.0 * 1024.0), 1),
                    sb_cur_mb=round(sb.memory_current_bytes / (1024.0 * 1024.0), 1),
                    kv_pinned_mb=round(self.kv_pinned_bytes / (1024.0 * 1024.0), 1),
                    kv_target_mb=round(self.kv_elastic_bytes / (1024.0 * 1024.0), 1),
                    kv_acked_mb=round((ack.acked_kv_bytes if ack else self.kv_elastic_bytes) / (1024.0 * 1024.0), 1),
                    kv_used_mb=round((ack.used_kv_bytes if ack else 0) / (1024.0 * 1024.0), 1),
                    active_slabs=ack.active_slabs if ack else 0,
                    kv_pid_rss_mb=round(kv_rss_mb, 1),
                    psi_avg10=round(sb.psi_some_avg10, 3),
                    waiting_admitters=sb.waiting_admitters,
                    tier2_hits=ack.tier2_hits if ack else 0,
                    tier2_misses=ack.tier2_misses if ack else 0,
                    tier2_evictions=ack.tier2_evictions if ack else 0,
                    last_drain_us=ack.last_drain_us if ack else 0,
                    shifts_to_kv=self.shifts_to_kv,
                    shifts_to_sb=self.shifts_to_sandbox,
                    action=action,
                )
            )

    def step(
        self,
        sandbox: SandboxPressure,
        vllm_metrics: VLLMMetricsSnapshot | None = None,
        now: float | None = None,
    ) -> tuple[int, int, str]:
        """Run one bidirectional elastic rebalancing decision."""
        ts = time.monotonic() if now is None else now
        ack = self.budget_shm.read_ack() if self.budget_shm is not None else None

        with self._rebalance_lock:
            # Urgent sandbox starvation or full-PSI stalls bypass cooldown immediately
            sb_urgent = (
                (sandbox.waiting_admitters >= 2)
                or (sandbox.psi_some_avg10 >= 4.0)
                or (sandbox.psi_full_avg10 >= 0.5)
            )
            # Skip hot-chunk evacuation ONLY under genuine physical OOM/PSI emergency,
            # so normal multi-agent bursts still preserve SHARED/HIGH hot chunks!
            drain_emergency = (
                (sandbox.psi_full_avg10 >= 0.5)
                or (sandbox.psi_some_avg10 >= 6.0)
                or (sandbox.utilization >= 0.96)
            )

            in_cooldown = self._last_shift_ts > 0 and (ts - self._last_shift_ts) < self.min_interval_s
            if in_cooldown and not sb_urgent:
                # Preserve baseline counters across cooldown so pressure deltas accumulate!
                self._record_trace(ts, sandbox, ack, "hold_cooldown")
                return self.sandbox_cap_bytes, self.kv_elastic_bytes, "hold_cooldown"

            freeze_delta = max(0, sandbox.freezes_total - self._prev_freezes)
            self._prev_freezes = sandbox.freezes_total

            evict_delta = 0
            miss_delta = 0
            kv_fill = 0.0
            tier2_live = ack is not None and ack.kv_pid > 0
            if ack is not None:
                evict_delta = max(0, ack.tier2_evictions - self._prev_evictions)
                miss_delta = max(0, ack.tier2_misses - self._prev_misses)
                self._prev_evictions = ack.tier2_evictions
                self._prev_misses = ack.tier2_misses
                if self.kv_elastic_bytes > 0:
                    kv_fill = ack.used_kv_bytes / float(self.kv_elastic_bytes)

            ext_q_delta = 0.0
            vllm_kv_pct = 0.0
            vllm_wait_cap = 0.0
            if vllm_metrics is not None:
                ext_q_delta = max(0.0, vllm_metrics.ext_queries - self._prev_ext_queries)
                self._prev_ext_queries = vllm_metrics.ext_queries
                vllm_kv_pct = vllm_metrics.kv_usage_pct
                vllm_wait_cap = vllm_metrics.waiting_capacity

            sb_hot = (
                (sandbox.waiting_admitters > 0)
                or (sandbox.psi_some_avg10 >= self.proactive_psi_threshold)
                or (sandbox.psi_full_avg10 >= 0.2)
                or (sandbox.utilization >= 0.84 and (freeze_delta > 0 or sandbox.wake_p50_ms > 800.0))
            )

            # Decouple Tier-2 host DRAM pressure from GPU HBM occupancy whenever a live
            # Tier-2 ElasticSlabPool peer is attached (`tier2_live`). Adding host DRAM
            # slabs cannot lower GPU HBM occupancy; only Tier-2 DRAM fill/evictions justify
            # reclaiming sandbox RAM.
            if tier2_live:
                kv_hot = (
                    (self.kv_elastic_bytes == 0 and (vllm_kv_pct >= 70.0 or ext_q_delta > 0 or vllm_wait_cap > 0))
                    or (kv_fill >= 0.82 and (evict_delta > 0 or miss_delta > 0 or ext_q_delta > 0))
                    or (kv_fill >= 0.90)
                )
                kv_cool = (kv_fill < 0.72) and (evict_delta == 0)
            else:
                kv_hot = (
                    (self.kv_elastic_bytes == 0 and (vllm_kv_pct >= 70.0 or ext_q_delta > 0 or vllm_wait_cap > 0))
                    or (kv_fill >= 0.82 and (evict_delta > 0 or miss_delta > 0))
                    or (vllm_kv_pct >= 80.0)
                    or (vllm_wait_cap > 0.0)
                    or (ext_q_delta > 0 and kv_fill >= 0.78)
                )
                kv_cool = (
                    (kv_fill < 0.72)
                    and (evict_delta == 0)
                    and (vllm_kv_pct < 75.0)
                    and (vllm_wait_cap == 0.0)
                )

            sb_cool = (
                sandbox.waiting_admitters == 0
                and sandbox.psi_some_avg10 < min(1.0, self.proactive_psi_threshold)
                and sandbox.psi_full_avg10 < 0.1
                and freeze_delta == 0
                and (sandbox.memory_current_bytes + sandbox.inflight_bytes)
                <= max(self.min_sandbox_bytes, self.sandbox_cap_bytes - self.step_bytes) * 0.92
            )

            direction = 0
            if (sb_urgent or (sb_hot and kv_cool)) and self.kv_elastic_bytes > self.min_kv_elastic_bytes:
                direction = 1
            elif kv_hot and sb_cool and self.sandbox_cap_bytes > self.min_sandbox_bytes:
                direction = -1
            elif (
                kv_hot
                and sandbox.waiting_admitters == 0
                and sandbox.psi_some_avg10 < 0.5
                and self.pre_shrink_hook is not None
                and self.sandbox_cap_bytes > self.min_sandbox_bytes
            ):
                direction = -1

            if direction == 0:
                self._record_trace(ts, sandbox, ack, "hold")
                return self.sandbox_cap_bytes, self.kv_elastic_bytes, "hold"

            if direction == 1:
                avail = self.kv_elastic_bytes - self.min_kv_elastic_bytes
                delta = self._compute_proportional_delta(direction=1, sandbox=sandbox, avail_bytes=avail)
                if delta <= 0:
                    self._record_trace(ts, sandbox, ack, "hold_min_kv")
                    return self.sandbox_cap_bytes, self.kv_elastic_bytes, "hold_min_kv"

                target_kv = self.kv_elastic_bytes - delta
                target_sb = self.sandbox_cap_bytes + delta

                if self.budget_shm is not None:
                    req_seq = self.budget_shm.publish_request(
                        target_kv_bytes=target_kv,
                        sandbox_cap_bytes=self.sandbox_cap_bytes,
                        urgent=drain_emergency,
                    )
                    acked_ok, new_ack = self.budget_shm.wait_for_ack(
                        req_seq, timeout_s=self.shrink_ack_timeout_s
                    )
                    # Verify BOTH logical acked ceiling AND physical allocated_kv_bytes <= target_kv!
                    if (
                        (not acked_ok)
                        or new_ack.acked_kv_bytes > target_kv
                        or new_ack.allocated_kv_bytes > target_kv
                    ):
                        with self._state_lock:
                            self.shrink_timeouts_kv += 1
                        self._last_shift_ts = ts
                        self.budget_shm.publish_request(
                            target_kv_bytes=self.kv_elastic_bytes,
                            sandbox_cap_bytes=self.sandbox_cap_bytes,
                            urgent=False,
                        )
                        self._record_trace(ts, sandbox, new_ack, "abort_kv_timeout")
                        return self.sandbox_cap_bytes, self.kv_elastic_bytes, "abort_kv_timeout"
                    ack = new_ack

                # Phase 2: KV confirmed physical munmap() -> safe to grow sandbox cap!
                if not self._apply_sandbox_cap(target_sb):
                    # Kernel rejected memory.max raise (unexpected): roll back KV grant safely
                    if self.budget_shm is not None:
                        self.budget_shm.publish_request(
                            target_kv_bytes=self.kv_elastic_bytes,
                            sandbox_cap_bytes=self.sandbox_cap_bytes,
                            urgent=False,
                        )
                    self._last_shift_ts = ts
                    self._record_trace(ts, sandbox, ack, "abort_sb_cgroup_err")
                    return self.sandbox_cap_bytes, self.kv_elastic_bytes, "abort_sb_cgroup_err"

                with self._state_lock:
                    self.kv_elastic_bytes = target_kv
                    self.sandbox_cap_bytes = target_sb
                    self.shifts_to_sandbox += 1
                self._last_shift_ts = ts
                if self.budget_shm is not None:
                    self.budget_shm.update_sandbox_cap(target_sb)
                self._record_trace(ts, sandbox, ack, "shift_kv_to_sb")
                return self.sandbox_cap_bytes, self.kv_elastic_bytes, "shift_kv_to_sb"

            # Direction == -1: Two-phase Sandbox -> KV
            avail = self.sandbox_cap_bytes - self.min_sandbox_bytes
            delta = self._compute_proportional_delta(direction=-1, sandbox=sandbox, avail_bytes=avail)
            if delta <= 0:
                self._record_trace(ts, sandbox, ack, "hold_min_sb")
                return self.sandbox_cap_bytes, self.kv_elastic_bytes, "hold_min_sb"

            target_sb = self.sandbox_cap_bytes - delta
            target_kv = self.kv_elastic_bytes + delta

            if self.pre_shrink_hook is not None:
                if not self.pre_shrink_hook(target_sb):
                    if delta > self.step_bytes:
                        fallback_delta = (min(self.step_bytes, avail) // self.slab_size_bytes) * self.slab_size_bytes
                        if fallback_delta > 0 and self.pre_shrink_hook(self.sandbox_cap_bytes - fallback_delta):
                            delta = fallback_delta
                            target_sb = self.sandbox_cap_bytes - delta
                            target_kv = self.kv_elastic_bytes + delta
                        else:
                            with self._state_lock:
                                self.shrink_aborts_sandbox += 1
                            self._last_shift_ts = ts
                            self._record_trace(ts, sandbox, ack, "abort_sb_busy")
                            return self.sandbox_cap_bytes, self.kv_elastic_bytes, "abort_sb_busy"
                    else:
                        with self._state_lock:
                            self.shrink_aborts_sandbox += 1
                        self._last_shift_ts = ts
                        self._record_trace(ts, sandbox, ack, "abort_sb_busy")
                        return self.sandbox_cap_bytes, self.kv_elastic_bytes, "abort_sb_busy"

            # Phase 1b: Kernel MUST accept tightened memory.max BEFORE granting slabs to KV!
            if not self._apply_sandbox_cap(target_sb):
                with self._state_lock:
                    self.shrink_aborts_sandbox += 1
                self._last_shift_ts = ts
                self._record_trace(ts, sandbox, ack, "abort_sb_cgroup_err")
                return self.sandbox_cap_bytes, self.kv_elastic_bytes, "abort_sb_cgroup_err"

            # Phase 2: Sandbox tightened -> safe to grant freed slabs to KV pool!
            with self._state_lock:
                self.sandbox_cap_bytes = target_sb
                self.kv_elastic_bytes = target_kv
                self.shifts_to_kv += 1
            self._last_shift_ts = ts
            if self.budget_shm is not None:
                self.budget_shm.publish_request(
                    target_kv_bytes=target_kv,
                    sandbox_cap_bytes=target_sb,
                    urgent=False,
                )
            self._record_trace(ts, sandbox, ack, "shift_sb_to_kv")
            return self.sandbox_cap_bytes, self.kv_elastic_bytes, "shift_sb_to_kv"

    def _compute_proportional_delta(
        self,
        direction: int,
        sandbox: SandboxPressure,
        avail_bytes: int,
    ) -> int:
        slab = self.slab_size_bytes
        max_allowed = (min(self.max_step_bytes, max(0, avail_bytes)) // slab) * slab
        if max_allowed <= 0:
            return 0
        if self.max_step_bytes <= self.step_bytes:
            return (min(self.step_bytes, max_allowed) // slab) * slab

        cur_total = sandbox.memory_current_bytes + sandbox.inflight_bytes
        if direction == 1:
            avg_sb = sandbox.effective_avg_sandbox_bytes
            waiter_need = sandbox.waiting_admitters * max(slab // 2, avg_sb)
            target_sb = int(cur_total / 0.78) if cur_total > 0 else 0
            headroom_need = max(0, target_sb - self.sandbox_cap_bytes)
            raw_need = max(self.step_bytes, waiter_need + headroom_need)
            if sandbox.psi_some_avg10 >= 2.0 or sandbox.psi_full_avg10 >= 0.5:
                raw_need = max(raw_need, self.step_bytes * 2)
            slabs_needed = (raw_need + slab - 1) // slab
            return min(max_allowed, max(self.step_bytes, slabs_needed * slab))

        safe_floor = max(self.min_sandbox_bytes, int(cur_total * 1.25))
        reclaimable = max(0, self.sandbox_cap_bytes - safe_floor)
        aligned_slack = (reclaimable // slab) * slab
        return min(max_allowed, max(self.step_bytes, aligned_slack))

    def start(self, poll_interval_s: float = 0.5) -> None:
        if self.sandbox_pressure_fn is None:
            raise ValueError("sandbox_pressure_fn is required to run background orchestrator loop")
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_ev.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(poll_interval_s,),
                name="copack-elastic-orchestrator",
                daemon=True,
            )
            self._thread.start()

    def _run_loop(self, poll_interval_s: float) -> None:
        assert self.sandbox_pressure_fn is not None
        while not self._stop_ev.is_set():
            try:
                sb = self.sandbox_pressure_fn()
                if self.metrics_fn is not None:
                    vm = self.metrics_fn()
                elif self.vllm_base_url:
                    vm = scrape_vllm_metrics(self.vllm_base_url, timeout_s=1.0)
                else:
                    vm = None
                if vm is not None and self.pacing_gate is not None:
                    self.pacing_gate.observe_engine_pressure(
                        waiting_reqs=vm.requests_waiting,
                        kv_usage_pct=vm.kv_usage_pct,
                        kv_usage_is_ratio=False,
                        running_reqs=vm.requests_running,
                        preemptions_total=vm.preemptions_total,
                    )
                self.step(sb, vm)
            except Exception as exc:
                log.debug("Orchestrator poll loop error: %s", exc)
            self._stop_ev.wait(poll_interval_s)

    def stop(self) -> None:
        self._stop_ev.set()
        with self._state_lock:
            t = self._thread
            self._thread = None
        if t is not None:
            t.join(timeout=3.0)

    def export_trace_csv(self, path: str | Path) -> None:
        with self._state_lock:
            rows = list(self.trace)
        if not rows:
            return
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fields = list(asdict(rows[0]).keys())
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for sample in rows:
                w.writerow(asdict(sample))

    def summary(self) -> dict[str, Any]:
        with self._state_lock:
            sb_caps = [s.sb_cap_mb for s in self.trace]
            kv_tgts = [s.kv_target_mb for s in self.trace]
            kv_used = [s.kv_used_mb for s in self.trace]
            return {
                "total_budget_mb": round(self.total_budget_bytes / (1024.0 * 1024.0), 1),
                "kv_pinned_mb": round(self.kv_pinned_bytes / (1024.0 * 1024.0), 1),
                "final_sandbox_cap_mb": round(self.sandbox_cap_bytes / (1024.0 * 1024.0), 1),
                "final_kv_elastic_mb": round(self.kv_elastic_bytes / (1024.0 * 1024.0), 1),
                "shifts_to_kv": self.shifts_to_kv,
                "shifts_to_sandbox": self.shifts_to_sandbox,
                "shrink_aborts_sandbox": self.shrink_aborts_sandbox,
                "shrink_timeouts_kv": self.shrink_timeouts_kv,
                "sb_cap_min_mb": min(sb_caps) if sb_caps else round(self.sandbox_cap_bytes / (1024.0 * 1024.0), 1),
                "sb_cap_max_mb": max(sb_caps) if sb_caps else round(self.sandbox_cap_bytes / (1024.0 * 1024.0), 1),
                "kv_target_min_mb": min(kv_tgts) if kv_tgts else round(self.kv_elastic_bytes / (1024.0 * 1024.0), 1),
                "kv_target_max_mb": max(kv_tgts) if kv_tgts else round(self.kv_elastic_bytes / (1024.0 * 1024.0), 1),
                "kv_used_peak_mb": max(kv_used) if kv_used else 0.0,
                "trace_samples": len(self.trace),
            }
