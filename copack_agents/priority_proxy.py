"""Priority scheduling helper (SRPF + cache affinity + smooth anti-starvation WFQ aging),
HMAC-SHA256 cache_salt security registry, and engine-agnostic QueuePacingGate.

Hardened for general multi-purpose workloads & model scales (7B to 70B/VLMs):
  - Online SRPF prefill-rate calibration from observed `(prompt_tokens, ttft_s)`.
  - Smooth continuous WFQ aging (no discontinuous cliff letting newly-aged BATCH jump
    ahead of already-waiting warm NORMAL sessions) while strictly guaranteeing bounded
    tail wait and HIGH QoS fast-lane preemption.
  - Exception-safe `QueuePacingGate.acquire()` with zero slot leaks on `BaseException`,
    immediate `_dispatch_waiters_locked()` on cancellation/timeout/arrival, proportional
    pressure thresholds, and Vegas-style latency-gradient pacing (`observe_latency_ms`).
  - Domain-separated bounded-LRU `CacheSaltRegistry` and bounded-memory agent tracking.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import hmac
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .config import atomic_write_json
from .phase_shm import QOS_BATCH, QOS_HIGH, QOS_NORMAL, PhaseMapSHM
from .vllm_phase_policy import PHASE_ACTING, PHASE_CLOSED, PHASE_IDLE, PHASE_THINKING

QOS_RANK: dict[str, int] = {
    QOS_HIGH: 0,
    QOS_NORMAL: 1,
    QOS_BATCH: 2,
}


def normalize_qos_class(qos_class: str | None) -> str:
    if not qos_class:
        return QOS_NORMAL
    q = str(qos_class).strip().upper()
    if q in ("REALTIME", "RT", "URGENT", "HIGH"):
        return QOS_HIGH
    if q in ("BACKGROUND", "BG", "LOW", "BATCH"):
        return QOS_BATCH
    return QOS_NORMAL


class CacheSaltRegistry:
    """Derives 128-bit domain-separated HMAC-SHA256 cache_salt tokens with bounded LRU cache."""

    def __init__(
        self,
        master_secret: bytes | None = None,
        max_entries: int = 65_536,
    ) -> None:
        self._secret = master_secret if master_secret is not None else secrets.token_bytes(32)
        self._max_entries = max(64, int(max_entries))
        self._cache: collections.OrderedDict[str, str] = collections.OrderedDict()
        self._lock = threading.Lock()

    def _derive_raw(self, cache_key: str, hmac_input: bytes) -> str:
        with self._lock:
            salt = self._cache.get(cache_key)
            if salt is not None:
                self._cache.move_to_end(cache_key)
                return salt
            mac = hmac.new(self._secret, hmac_input, hashlib.sha256).digest()
            salt = mac[:16].hex()  # 128-bit hex token
            self._cache[cache_key] = salt
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
            return salt

    def derive(self, verified_agent_id: str) -> str:
        if not verified_agent_id:
            raise ValueError("verified_agent_id must be non-empty")
        return self._derive_raw(verified_agent_id, verified_agent_id.encode("utf-8"))

    def derive_scoped(
        self,
        verified_agent_id: str,
        repo_name: str | None = None,
        scope: str = "agent",
        tenant_id: str | None = None,
    ) -> str:
        """Derive domain-separated salt by scope: `agent` (strict isolation), `repo`, or `tenant`."""
        sc = (scope or "agent").strip().lower()
        if sc == "repo" and repo_name:
            key = f"repo\x00{repo_name}"
            return self._derive_raw(key, key.encode("utf-8"))
        if sc == "tenant" and (tenant_id or repo_name):
            tid = tenant_id or repo_name or ""
            key = f"tenant\x00{tid}"
            return self._derive_raw(key, key.encode("utf-8"))
        return self.derive(verified_agent_id)

    def evict_agent(self, verified_agent_id: str) -> None:
        with self._lock:
            self._cache.pop(verified_agent_id, None)

    def inject_into_request(
        self,
        verified_agent_id: str,
        payload: dict[str, Any],
        shared_prefix_exempt: bool = False,
        scope: str = "agent",
        scope_key: str | None = None,
    ) -> dict[str, Any]:
        """Overwrite any caller-supplied cache_salt to prevent cross-agent side channels."""
        out = dict(payload)
        if shared_prefix_exempt or scope == "shared":
            out.pop("cache_salt", None)
        else:
            out["cache_salt"] = self.derive_scoped(
                verified_agent_id,
                repo_name=scope_key,
                scope=scope,
                tenant_id=scope_key,
            )
        return out


@dataclass
class AgentRequestHistory:
    last_submit_ts: float = 0.0
    last_complete_ts: float = 0.0
    tool_dur_ewma_s: float = 3.0
    consecutive_deferrals: int = 0
    total_wait_s: float = 0.0
    qos_class: str = QOS_NORMAL


@dataclass
class PrioritySchedulerHelper:
    """Computes starvation-free Virtual Finish Time (VFT) priorities for vLLM/SGLang.

    Supports online SRPF prefill-rate calibration across 7B..70B/VLM models and
    continuous smooth BATCH-to-NORMAL promotion so background tasks never starve
    and never cause discontinuous priority jumps.
    """

    srpf_ms_per_1k_toks: float = 2000.0
    max_srpf_slack_ms: float = 20000.0
    cache_affinity_bonus_ms: float = 5000.0
    warm_priority_boost_ms: float = 0.0
    qos_band_offset_ms: int = 10_000_000
    batch_promotion_wait_s: float = 45.0
    aging_ms_per_sec: float = 1000.0
    deferral_bonus_ms: float = 2000.0
    max_aging_boost_ms: float = 25000.0
    ewma_alpha: float = 0.30
    max_tracked_agents: int = 32_768
    phase_map_path: Path | None = None
    phase_map_mode: int = 0o600
    phase_shm: PhaseMapSHM | None = None
    priority_enabled: bool = True

    _epoch_ts: float = field(default_factory=time.monotonic, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _history: collections.OrderedDict[str, AgentRequestHistory] = field(
        default_factory=collections.OrderedDict, init=False, repr=False
    )
    _phases: collections.OrderedDict[str, dict[str, Any]] = field(
        default_factory=collections.OrderedDict, init=False, repr=False
    )
    _queue_wait_ewma_s: float = field(default=1.0, init=False)
    _tool_dur_ewma_s: float = field(default=3.0, init=False)
    _observed_ms_per_1k_toks: float | None = field(default=None, init=False)
    _inflight_count: int = field(default=0, init=False)

    def _get_or_create_hist_locked(self, agent_id: str) -> AgentRequestHistory:
        hist = self._history.get(agent_id)
        if hist is None:
            hist = AgentRequestHistory()
            self._history[agent_id] = hist
            while len(self._history) > self.max_tracked_agents:
                self._history.popitem(last=False)
        else:
            self._history.move_to_end(agent_id)
        return hist

    def compute_priority(
        self,
        agent_id: str,
        new_prefill_tokens: int,
        warm_in_cpu_kv: bool = False,
        wait_elapsed_s: float = 0.0,
        now_ts: float | None = None,
        qos_class: str | None = None,
    ) -> int:
        """Return starvation-free VFT priority int (smaller = higher priority)."""
        now = time.monotonic() if now_ts is None else now_ts
        with self._lock:
            hist = self._get_or_create_hist_locked(agent_id)
            qos = normalize_qos_class(qos_class) if qos_class is not None else hist.qos_class
            elapsed_ms = max(0.0, (now - self._epoch_ts) * 1000.0)
            ms_per_1k = (
                self._observed_ms_per_1k_toks
                if self._observed_ms_per_1k_toks is not None
                else self.srpf_ms_per_1k_toks
            )
            srpf_slack = min(
                self.max_srpf_slack_ms,
                (max(0, new_prefill_tokens) / 1000.0) * ms_per_1k,
            )
            score = elapsed_ms + srpf_slack
            if warm_in_cpu_kv:
                score -= (self.cache_affinity_bonus_ms + self.warm_priority_boost_ms)
            aging = min(
                self.max_aging_boost_ms,
                max(0.0, wait_elapsed_s) * self.aging_ms_per_sec
                + hist.consecutive_deferrals * self.deferral_bonus_ms,
            )
            score -= aging
            if qos == QOS_HIGH:
                score -= self.qos_band_offset_ms
            elif qos == QOS_BATCH:
                # Smooth linear ramp-down of BATCH band offset from 50%..100% of
                # batch_promotion_wait_s (reaches 0 at batch_promotion_wait_s, staying strictly below HIGH).
                if self.batch_promotion_wait_s > 0.0:
                    w = max(0.0, wait_elapsed_s)
                    ramp_start = 0.5 * self.batch_promotion_wait_s
                    if w <= ramp_start:
                        score += self.qos_band_offset_ms
                    elif w < self.batch_promotion_wait_s:
                        frac = (self.batch_promotion_wait_s - w) / (self.batch_promotion_wait_s - ramp_start)
                        score += self.qos_band_offset_ms * frac
                    # else w >= batch_promotion_wait_s -> 0 offset (promoted cleanly to NORMAL band)
                else:
                    score += self.qos_band_offset_ms
            return int(round(score))

    def observe_ttft(
        self,
        agent_id: str,
        ttft_s: float,
        prompt_tokens: int | None = None,
    ) -> None:
        with self._lock:
            ttft = max(0.02, float(ttft_s))
            self._queue_wait_ewma_s = (
                self.ewma_alpha * ttft
                + (1.0 - self.ewma_alpha) * self._queue_wait_ewma_s
            )
            if prompt_tokens is not None and prompt_tokens >= 256:
                sample_ms_per_1k = max(50.0, min(20_000.0, (ttft * 1000.0) / (prompt_tokens / 1000.0)))
                if self._observed_ms_per_1k_toks is None:
                    self._observed_ms_per_1k_toks = sample_ms_per_1k
                else:
                    self._observed_ms_per_1k_toks = (
                        0.15 * sample_ms_per_1k + 0.85 * self._observed_ms_per_1k_toks
                    )
            hist = self._get_or_create_hist_locked(agent_id)
            hist.last_complete_ts = time.monotonic()
            if ttft > max(2.0, self._queue_wait_ewma_s * 1.35):
                hist.consecutive_deferrals += 1
            else:
                hist.consecutive_deferrals = max(0, hist.consecutive_deferrals - 1)

    def observe_tool_duration(self, agent_id: str, dur_s: float) -> None:
        with self._lock:
            dur = max(0.05, dur_s)
            self._tool_dur_ewma_s = (
                self.ewma_alpha * dur + (1.0 - self.ewma_alpha) * self._tool_dur_ewma_s
            )
            hist = self._get_or_create_hist_locked(agent_id)
            hist.tool_dur_ewma_s = (
                self.ewma_alpha * dur + (1.0 - self.ewma_alpha) * hist.tool_dur_ewma_s
            )

    def evict_agent(self, agent_id: str) -> None:
        with self._lock:
            self._history.pop(agent_id, None)
            prev = self._phases.pop(agent_id, None)
            if prev is not None and prev.get("phase") == PHASE_THINKING:
                self._inflight_count = max(0, self._inflight_count - 1)

    def set_agent_phase(
        self,
        agent_id: str,
        phase: str,
        est_prefill_toks: int = 1024,
        expected_tool_s: float | None = None,
        eta_s: float | None = None,
        flush: bool = True,
        qos_class: str | None = None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            hist = self._get_or_create_hist_locked(agent_id)
            if qos_class is not None:
                hist.qos_class = normalize_qos_class(qos_class)
            qos = hist.qos_class
            exp_tool = (
                expected_tool_s if expected_tool_s is not None else hist.tool_dur_ewma_s
            )
            prev = self._phases.get(agent_id, {}).get("phase")
            if phase == PHASE_THINKING and prev != PHASE_THINKING:
                self._inflight_count += 1
                hist.last_submit_ts = now
            elif prev == PHASE_THINKING and phase != PHASE_THINKING:
                self._inflight_count = max(0, self._inflight_count - 1)

            self._phases[agent_id] = {
                "phase": phase,
                "ts": now,
                "expected_tool_s": round(exp_tool, 3),
                "est_prefill_toks": int(est_prefill_toks),
                "eta_s": eta_s,
                "qos_class": qos,
            }
            self._phases.move_to_end(agent_id)
            while len(self._phases) > self.max_tracked_agents:
                # Prefer pruning oldest CLOSED/IDLE entry first
                victim_key = next(
                    (k for k, v in self._phases.items() if v.get("phase") in (PHASE_CLOSED, PHASE_IDLE)),
                    None,
                )
                if victim_key is not None:
                    self._phases.pop(victim_key, None)
                else:
                    self._phases.popitem(last=False)

            if self.phase_shm is not None:
                self.phase_shm.set_agent(
                    agent_id=agent_id,
                    phase=phase,
                    ts=now,
                    expected_tool_s=exp_tool,
                    est_prefill_toks=int(est_prefill_toks),
                    eta_s=eta_s,
                    queue_wait_ewma_s=self._queue_wait_ewma_s,
                    tool_dur_ewma_s=self._tool_dur_ewma_s,
                    priority_enabled=self.priority_enabled,
                    qos_class=qos,
                )
            if flush and self.phase_map_path is not None and self.phase_shm is None:
                self._flush_locked()

    def _flush_locked(self) -> None:
        assert self.phase_map_path is not None
        payload = {
            "_meta": {
                "queue_wait_ewma_s": round(self._queue_wait_ewma_s, 4),
                "tool_dur_ewma_s": round(self._tool_dur_ewma_s, 4),
                "priority_enabled": self.priority_enabled,
                "inflight": self._inflight_count,
                "ts": time.monotonic(),
            },
            "agents": dict(self._phases),
        }
        atomic_write_json(self.phase_map_path, payload, mode=self.phase_map_mode)

    def snapshot_phase_payload(self) -> dict[str, Any]:
        with self._lock:
            return {
                "_meta": {
                    "queue_wait_ewma_s": self._queue_wait_ewma_s,
                    "tool_dur_ewma_s": self._tool_dur_ewma_s,
                    "priority_enabled": self.priority_enabled,
                    "inflight": self._inflight_count,
                },
                "agents": dict(self._phases),
            }


@dataclass(order=False)
class _GateWaiter:
    qos_rank: int
    warm_rank: int
    priority: int
    seq: int
    qos_class: str
    enqueue_ts: float = field(default_factory=time.monotonic)
    admitted: bool = False
    cancelled: bool = False
    event: threading.Event = field(default_factory=threading.Event)

    def effective_state(
        self,
        now: float,
        batch_max_wait_s: float,
        cold_max_wait_s: float,
    ) -> tuple[int, int, float, bool, bool]:
        """Return `(eff_qos_rank, eff_warm_rank, wait_credit_s, aged_batch, aged_cold)`.

        `wait_credit_s` is the smooth WFQ wait surplus inside the waiter's effective band:
          - Unaged warm NORMAL: `waited`
          - Aged BATCH (`waited >= batch_max_wait_s`): `waited - batch_max_wait_s`
          - Aged cold NORMAL (`waited >= cold_max_wait_s`): `waited - cold_max_wait_s`
        This eliminates the discontinuous jump where a just-aged BATCH waiter (credit 0.01s)
        could cut in front of a warm NORMAL waiter that has already waited 30s (credit 30s),
        while guaranteeing aged waiters strictly beat newly-arriving fresh turns (credit ~0s).
        """
        waited = max(0.0, now - self.enqueue_ts)
        eff_qos = self.qos_rank
        eff_warm = self.warm_rank
        credit_s = waited
        aged_batch = False
        aged_cold = False

        if self.qos_class == QOS_BATCH and batch_max_wait_s > 0.0 and waited >= batch_max_wait_s:
            eff_qos = QOS_RANK[QOS_NORMAL]
            eff_warm = 0
            credit_s = waited - batch_max_wait_s
            aged_batch = True
        elif self.warm_rank > 0 and cold_max_wait_s > 0.0 and waited >= cold_max_wait_s:
            eff_warm = 0
            credit_s = waited - cold_max_wait_s
            aged_cold = True

        return (eff_qos, eff_warm, credit_s, aged_batch, aged_cold)


class QueuePacingGate:
    """Engine-agnostic starvation-free priority admission pacer with QoS fast-lane & smooth WFQ aging."""

    def __init__(
        self,
        max_inflight: int = 64,
        high_qos_reserve: int = 12,
        min_inflight: int = 16,
        batch_headroom: int = 8,
        warm_kv_first: bool = True,
        adaptive: bool = True,
        batch_max_wait_s: float = 45.0,
        cold_max_wait_s: float = 30.0,
    ) -> None:
        if max_inflight < 1:
            raise ValueError(f"max_inflight must be >= 1, got {max_inflight}")
        self.max_inflight = int(max_inflight)
        self.high_qos_reserve = max(0, int(high_qos_reserve))
        self.min_inflight = max(1, min(self.max_inflight, int(min_inflight)))
        self.batch_headroom = max(0, int(batch_headroom))
        self.warm_kv_first = bool(warm_kv_first)
        self.adaptive = bool(adaptive)
        self.batch_max_wait_s = max(0.0, float(batch_max_wait_s))
        self.cold_max_wait_s = max(0.0, float(cold_max_wait_s))

        self._lock = threading.Lock()
        self._effective_max_inflight = self.max_inflight
        self._inflight_total = 0
        self._inflight_by_qos: dict[str, int] = {QOS_HIGH: 0, QOS_NORMAL: 0, QOS_BATCH: 0}
        self._seq = 0
        self._waiters: list[_GateWaiter] = []
        self._waiting_by_qos: dict[str, int] = {QOS_HIGH: 0, QOS_NORMAL: 0, QOS_BATCH: 0}

        # Vegas-style latency gradient state (for backends without /metrics)
        self._baseline_ttft_ms: float | None = None
        self._ewma_ttft_ms: float | None = None

        # Telemetry
        self._admitted_by_qos: dict[str, int] = {QOS_HIGH: 0, QOS_NORMAL: 0, QOS_BATCH: 0}
        self._wait_samples_ms: dict[str, list[float]] = {QOS_HIGH: [], QOS_NORMAL: [], QOS_BATCH: []}
        self._aged_batch_promotions = 0
        self._aged_cold_promotions = 0
        self._timeouts = 0

    def _cap_for_qos_rank_locked(self, eff_qos_rank: int) -> int:
        if eff_qos_rank <= QOS_RANK[QOS_HIGH]:
            return self._effective_max_inflight + self.high_qos_reserve
        if eff_qos_rank >= QOS_RANK[QOS_BATCH]:
            return max(
                min(self.min_inflight, self._effective_max_inflight),
                self._effective_max_inflight - self.batch_headroom,
            )
        return self._effective_max_inflight

    def _can_admit_rank_locked(self, eff_qos_rank: int) -> bool:
        return self._inflight_total < self._cap_for_qos_rank_locked(eff_qos_rank)

    def _dispatch_waiters_locked(self) -> None:
        """Wake the highest effective-priority eligible waiters (with smooth WFQ aging)."""
        if not self._waiters:
            return
        now = time.monotonic()
        evaluated: list[tuple[int, int, float, bool, bool, _GateWaiter]] = []
        aged_bands: set[tuple[int, int]] = set()
        for w in self._waiters:
            if w.cancelled or w.admitted:
                continue
            eq, ew, credit_s, aged_b, aged_c = w.effective_state(
                now, self.batch_max_wait_s, self.cold_max_wait_s
            )
            if aged_b or aged_c:
                aged_bands.add((eq, ew))
            evaluated.append((eq, ew, credit_s, aged_b, aged_c, w))

        # Within a band containing promoted/aged waiters, order smoothly by descending
        # wait_credit_s (quantized to 1ms so near-ties break by priority, then FIFO seq).
        # Within purely un-aged bands, order strictly by (priority, seq).
        def _sort_key(item: tuple[int, int, float, bool, bool, _GateWaiter]) -> tuple[int, int, int, int, int]:
            eq, ew, credit_s, _ab, _ac, w = item
            if (eq, ew) in aged_bands:
                return (eq, ew, -int(round(credit_s * 1000.0)), w.priority, w.seq)
            return (eq, ew, 0, w.priority, w.seq)

        evaluated.sort(key=_sort_key)
        remaining: list[_GateWaiter] = []
        stop_admitting = False
        for eq, _ew, _credit_s, aged_b, aged_c, waiter in evaluated:
            if (not stop_admitting) and self._can_admit_rank_locked(eq):
                waiter.admitted = True
                self._waiting_by_qos[waiter.qos_class] = max(
                    0, self._waiting_by_qos[waiter.qos_class] - 1
                )
                self._inflight_total += 1
                self._inflight_by_qos[waiter.qos_class] += 1
                self._admitted_by_qos[waiter.qos_class] += 1
                if aged_b:
                    self._aged_batch_promotions += 1
                elif aged_c:
                    self._aged_cold_promotions += 1
                waiter.event.set()
            else:
                stop_admitting = True
                remaining.append(waiter)
        self._waiters = remaining

    def observe_engine_pressure(
        self,
        waiting_reqs: float,
        kv_usage_pct: float = 0.0,
        kv_usage_is_ratio: bool | None = None,
    ) -> int:
        """Adapt effective_max_inflight from live backend waiting queue & KV occupancy."""
        if kv_usage_is_ratio is True:
            kv_pct = kv_usage_pct * 100.0
        elif kv_usage_is_ratio is False:
            kv_pct = kv_usage_pct
        else:
            kv_pct = kv_usage_pct * 100.0 if (0.0 < kv_usage_pct <= 1.0) else kv_usage_pct

        with self._lock:
            if not self.adaptive:
                return self._effective_max_inflight
            cur = self._effective_max_inflight
            # Proportional queue-depth thresholds that scale cleanly from 8-slot llama-server
            # up to 64+ slot vLLM/SGLang deployments.
            wait_hi = max(4.0, 0.40 * cur)
            wait_lo = max(1.0, 0.10 * cur)
            if waiting_reqs >= wait_hi or kv_pct >= 96.0:
                step = max(1, cur // 8)
                cur = max(self.min_inflight, cur - step)
            elif waiting_reqs <= wait_lo and kv_pct < 85.0:
                step = max(1, (self.max_inflight - cur + 3) // 4)
                cur = min(self.max_inflight, cur + step)
            self._effective_max_inflight = cur
            self._dispatch_waiters_locked()
            return cur

    def observe_latency_ms(self, ttft_ms: float) -> int:
        """Vegas-style latency-gradient pacing for engines without /metrics (e.g. MLX/Ollama)."""
        val = max(1.0, float(ttft_ms))
        with self._lock:
            if self._baseline_ttft_ms is None:
                self._baseline_ttft_ms = val
                self._ewma_ttft_ms = val
                return self._effective_max_inflight
            # Slowly track lower-envelope unloaded latency floor
            if val < self._baseline_ttft_ms:
                self._baseline_ttft_ms = 0.2 * val + 0.8 * self._baseline_ttft_ms
            else:
                self._baseline_ttft_ms = 0.005 * val + 0.995 * self._baseline_ttft_ms
            assert self._ewma_ttft_ms is not None
            self._ewma_ttft_ms = 0.2 * val + 0.8 * self._ewma_ttft_ms
            if not self.adaptive:
                return self._effective_max_inflight
            ratio = self._ewma_ttft_ms / max(1.0, self._baseline_ttft_ms)
            cur = self._effective_max_inflight
            if ratio >= 3.5:
                cur = max(self.min_inflight, cur - max(1, cur // 8))
            elif ratio <= 1.6:
                cur = min(self.max_inflight, cur + max(1, (self.max_inflight - cur + 3) // 4))
            self._effective_max_inflight = cur
            self._dispatch_waiters_locked()
            return cur

    @contextlib.contextmanager
    def acquire(
        self,
        agent_id: str,
        qos_class: str = QOS_NORMAL,
        warm_in_cpu_kv: bool = False,
        priority: int = 0,
        timeout_s: float | None = None,
    ) -> Iterator[float]:
        """Acquire a dispatch slot; yields exact gate wait latency in milliseconds."""
        del agent_id
        qos = normalize_qos_class(qos_class)
        t0 = time.monotonic()
        waiter: _GateWaiter | None = None
        my_qos_rank = QOS_RANK[qos]
        my_warm_rank = 0 if (self.warm_kv_first and warm_in_cpu_kv) else 1
        my_pri = int(priority)

        with self._lock:
            # First dispatch any existing waiters that may have aged into an available slot.
            if self._waiters:
                self._dispatch_waiters_locked()

            has_higher_waiter = False
            if self._waiters:
                for w in self._waiters:
                    if w.cancelled or w.admitted:
                        continue
                    eq, ew, credit_s, aged_b, aged_c = w.effective_state(
                        t0, self.batch_max_wait_s, self.cold_max_wait_s
                    )
                    if (eq, ew) < (my_qos_rank, my_warm_rank):
                        has_higher_waiter = True
                        break
                    if (eq, ew) == (my_qos_rank, my_warm_rank):
                        if aged_b or aged_c:
                            # Any promoted waiter with non-negative surplus outranks a brand-new arrival (credit=0)
                            if credit_s >= 0.0:
                                has_higher_waiter = True
                                break
                        elif w.priority <= my_pri:
                            has_higher_waiter = True
                            break

            if (not has_higher_waiter) and self._can_admit_rank_locked(my_qos_rank):
                self._inflight_total += 1
                self._inflight_by_qos[qos] += 1
                self._admitted_by_qos[qos] += 1
            else:
                self._seq += 1
                waiter = _GateWaiter(
                    qos_rank=my_qos_rank,
                    warm_rank=my_warm_rank,
                    priority=my_pri,
                    seq=self._seq,
                    qos_class=qos,
                    enqueue_ts=t0,
                )
                self._waiting_by_qos[qos] += 1
                self._waiters.append(waiter)

        if waiter is not None:
            try:
                ok = waiter.event.wait(timeout=timeout_s)
            except BaseException:
                # C8 fix: release slot if concurrently admitted, or cancel & dispatch waiters!
                with self._lock:
                    if waiter.admitted:
                        self._inflight_total = max(0, self._inflight_total - 1)
                        self._inflight_by_qos[qos] = max(0, self._inflight_by_qos[qos] - 1)
                    else:
                        waiter.cancelled = True
                        self._waiting_by_qos[qos] = max(0, self._waiting_by_qos[qos] - 1)
                    self._dispatch_waiters_locked()
                raise

            if not ok:
                with self._lock:
                    if not waiter.admitted:
                        waiter.cancelled = True
                        self._waiting_by_qos[qos] = max(0, self._waiting_by_qos[qos] - 1)
                        self._timeouts += 1
                        self._dispatch_waiters_locked()
                        raise TimeoutError(
                            f"QueuePacingGate timeout after {timeout_s}s (qos={qos})"
                        )

        wait_ms = (time.monotonic() - t0) * 1000.0
        with self._lock:
            samples = self._wait_samples_ms[qos]
            samples.append(wait_ms)
            if len(samples) > 4096:
                del samples[: len(samples) - 4096]

        try:
            yield wait_ms
        finally:
            with self._lock:
                self._inflight_total = max(0, self._inflight_total - 1)
                self._inflight_by_qos[qos] = max(0, self._inflight_by_qos[qos] - 1)
                self._dispatch_waiters_locked()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            wait_summary: dict[str, dict[str, float]] = {}
            for q, vals in self._wait_samples_ms.items():
                if not vals:
                    wait_summary[q] = {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "avg_ms": 0.0}
                else:
                    sv = sorted(vals)
                    n = len(sv)
                    wait_summary[q] = {
                        "count": n,
                        "p50_ms": round(sv[min(n - 1, int(0.50 * (n - 1)))], 2),
                        "p95_ms": round(sv[min(n - 1, int(0.95 * (n - 1)))], 2),
                        "avg_ms": round(sum(sv) / n, 2),
                    }
            return {
                "max_inflight": self.max_inflight,
                "effective_max_inflight": self._effective_max_inflight,
                "high_qos_reserve": self.high_qos_reserve,
                "batch_max_wait_s": self.batch_max_wait_s,
                "cold_max_wait_s": self.cold_max_wait_s,
                "inflight_total": self._inflight_total,
                "inflight_by_qos": dict(self._inflight_by_qos),
                "waiting_by_qos": dict(self._waiting_by_qos),
                "admitted_by_qos": dict(self._admitted_by_qos),
                "aged_batch_promotions": self._aged_batch_promotions,
                "aged_cold_promotions": self._aged_cold_promotions,
                "timeouts": self._timeouts,
                "wait_ms_by_qos": wait_summary,
            }
