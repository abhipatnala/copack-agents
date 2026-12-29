"""Out-of-tree vLLM 0.35.0 Phase-Aware KV-Cache Eviction Policy.

Implements:
  - high_queue (phase_v1): CLOSED < IDLE < UNKNOWN < THINKING < ACTING < SHARED
  - low_queue  (phase_v2): CLOSED < IDLE < UNKNOWN < ACTING < THINKING < SHARED
  - eta_s:                 Discrete buckets over caller-supplied time-to-next-GPU-use
  - auto_belady:           Workload-adaptive Belady-MIN next-GPU-use estimator combining
                           observed EWMA queue wait, tool duration, live prefill-token
                           distribution, residency-scaled ETA buckets, and survival-tail
                           decay for overdue/abandoned THINKING and ACTING turns.

Includes a standalone cache policy core (`PhaseAwareCachePolicy`) for unit tests,
`ElasticSlabPool`, and the calibrated simulator, plus `VLLMPhaseAwareCachePolicy`
which subclasses vLLM 0.35.0's `LRUCachePolicy` for `TieringOffloadingSpec`.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Hashable, Iterable, Mapping

from .config import atomic_write_json
from .phase_shm import (
    QOS_BATCH,
    QOS_HIGH,
    QOS_NORMAL,
    PhaseMapSHM,
    normalize_agent_id,
)

# Dynamically bind strictly to vLLM 0.35.0's LRUCachePolicy (verifying expected internal hooks).
_VLLM_LRU_BASE: type | None = None
_HAS_VLLM_035_LRU: bool = False
try:
    _mod = __import__("vllm.v1.kv_offload.cpu.policies.lru", fromlist=["LRUCachePolicy"])
    _candidate = getattr(_mod, "LRUCachePolicy", None)
    if (
        isinstance(_candidate, type)
        and hasattr(_candidate, "_iter_evictable")
        and hasattr(_candidate, "_unindex")
    ):
        _VLLM_LRU_BASE = _candidate
        _HAS_VLLM_035_LRU = True
except Exception:
    _VLLM_LRU_BASE = None
    _HAS_VLLM_035_LRU = False


PHASE_CLOSED = "CLOSED"
PHASE_IDLE = "IDLE"
PHASE_UNKNOWN = "UNKNOWN"
PHASE_THINKING = "THINKING"
PHASE_ACTING = "ACTING"
PHASE_SHARED = "SHARED"

VALID_MODES = ("high_queue", "low_queue", "eta_s", "auto_belady")


@dataclass
class AgentPhaseEntry:
    phase: str = PHASE_UNKNOWN
    ts: float = 0.0
    eta_s: float | None = None
    expected_tool_s: float = 3.0
    est_prefill_toks: int = 1024
    queue_wait_s: float | None = None
    qos_class: str = QOS_NORMAL


_CLOSED_SENTINEL = AgentPhaseEntry(phase=PHASE_CLOSED)
_MAX_CLOSED_HISTORY = 32_768


class PhaseAwareCachePolicy:
    """Standalone Belady-MIN phase-aware KV cache policy core."""

    def __init__(
        self,
        phase_map_path: str | Path | None = None,
        phase_shm_path: str | Path | None = None,
        mode: str = "auto_belady",
        reload_min_interval_s: float = 0.01,
        **kwargs: Any,
    ) -> None:
        del kwargs
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")

        self.phase_map_path = Path(phase_map_path) if phase_map_path else None
        self.phase_shm_path = Path(phase_shm_path) if phase_shm_path else None
        self._phase_shm: PhaseMapSHM | None = None
        self.mode = mode
        self.reload_min_interval_s = reload_min_interval_s

        # Ordered LRU tracking: key -> None (most recently used at end)
        self._lru: OrderedDict[Hashable, None] = OrderedDict()
        # key -> set of agent_ids that have referenced this KV block (len >= 2 => SHARED)
        self._owners: dict[Hashable, set[str]] = {}
        # Secondary inverted index: normalized agent_id -> set of owned keys (for O(k_agent) reaping)
        self._agent_to_keys: dict[str, set[Hashable]] = {}
        # Active lease refcounts (never evict blocks with active leases)
        self._leases: dict[Hashable, int] = {}

        # Reloaded phase state
        self._agent_phases: dict[str, AgentPhaseEntry] = {}
        # Bounded history of recently observed CLOSED agent IDs so PhaseMapSHM slot
        # recycling never causes old closed chunks to regress to UNKNOWN / SHARED.
        self._closed_history: OrderedDict[str, None] = OrderedDict()
        self._meta_queue_wait_s: float = 1.0
        self._meta_tool_dur_s: float = 3.0
        self._meta_priority_enabled: bool = False
        self._prefill_ref_toks: float = 4096.0
        self._last_mtime_ns: int = -1
        self._last_check_ts: float = 0.0

        # Telemetry counters
        self.stats: dict[str, int] = {
            "inserts": 0,
            "touches": 0,
            "evictions": 0,
            "evicted_closed": 0,
            "evicted_idle": 0,
            "evicted_unknown": 0,
            "evicted_thinking": 0,
            "evicted_acting": 0,
            "evicted_shared": 0,
            "phase_reloads": 0,
        }

    @property
    def _shm_reader(self) -> PhaseMapSHM | None:
        return self._phase_shm

    # --- Phase map updates (lock-free SHM, atomic JSON reload, or direct in-process push) ---

    def set_phases_direct(
        self,
        agents: dict[str, dict[str, Any] | str],
        queue_wait_ewma_s: float | None = None,
        tool_dur_ewma_s: float | None = None,
        priority_enabled: bool | None = None,
    ) -> None:
        """Update phase table directly in-process (used in tests, SHM reloads, & simulator)."""
        parsed: dict[str, AgentPhaseEntry] = {}
        now = time.monotonic()
        active_prefills: list[int] = []

        for aid, val in agents.items():
            if aid == "_meta":
                continue
            if isinstance(val, str):
                ent = AgentPhaseEntry(phase=val.upper(), ts=now)
            elif isinstance(val, dict):
                ent = AgentPhaseEntry(
                    phase=str(val.get("phase", PHASE_UNKNOWN)).upper(),
                    ts=float(val.get("ts", now)),
                    eta_s=float(val["eta_s"]) if val.get("eta_s") is not None else None,
                    expected_tool_s=float(val.get("expected_tool_s", self._meta_tool_dur_s)),
                    est_prefill_toks=int(val.get("est_prefill_toks", 1024)),
                    queue_wait_s=(
                        float(val["queue_wait_s"]) if val.get("queue_wait_s") is not None else None
                    ),
                    qos_class=str(val.get("qos_class", QOS_NORMAL)).upper(),
                )
            else:
                continue

            parsed[aid] = ent
            norm = normalize_agent_id(aid)
            if ent.phase == PHASE_CLOSED:
                self._closed_history[norm] = None
                self._closed_history.move_to_end(norm)
                while len(self._closed_history) > _MAX_CLOSED_HISTORY:
                    self._closed_history.popitem(last=False)
            else:
                self._closed_history.pop(norm, None)
                if ent.phase in (PHASE_THINKING, PHASE_ACTING) and ent.est_prefill_toks > 0:
                    active_prefills.append(ent.est_prefill_toks)

        self._agent_phases = parsed
        if active_prefills:
            active_prefills.sort()
            med = float(active_prefills[len(active_prefills) // 2])
            # Smoothly track workload token scale so 32k-128k / VLM prompts don't saturate
            if med > 0.0:
                self._prefill_ref_toks = max(512.0, min(512_000.0, 0.4 * med + 0.6 * self._prefill_ref_toks))

        if queue_wait_ewma_s is not None:
            self._meta_queue_wait_s = max(0.01, float(queue_wait_ewma_s))
        if tool_dur_ewma_s is not None:
            self._meta_tool_dur_s = max(0.05, float(tool_dur_ewma_s))
        if priority_enabled is not None:
            self._meta_priority_enabled = bool(priority_enabled)

    def maybe_reload_phases(self, force: bool = False) -> bool:
        # Fastpath: lock-free mmap shared-memory phase table (sub-microsecond visibility)
        if self.phase_shm_path is not None:
            if self._phase_shm is None and self.phase_shm_path.exists():
                try:
                    self._phase_shm = PhaseMapSHM(self.phase_shm_path, create=False)
                except OSError:
                    self._phase_shm = None
            if self._phase_shm is not None:
                snap = self._phase_shm.read_if_changed(force=force)
                if snap is not None:
                    self.set_phases_direct(
                        snap.agents,
                        queue_wait_ewma_s=snap.queue_wait_ewma_s,
                        tool_dur_ewma_s=snap.tool_dur_ewma_s,
                        priority_enabled=snap.priority_enabled,
                    )
                    self.stats["phase_reloads"] += 1
                    return True
                return False

        if not self.phase_map_path:
            return False
        now = time.monotonic()
        if not force and (now - self._last_check_ts) < self.reload_min_interval_s:
            return False
        self._last_check_ts = now
        try:
            st = os.lstat(self.phase_map_path)
            if os.path.islink(self.phase_map_path):
                return False
            if not force and st.st_mtime_ns == self._last_mtime_ns:
                return False
            raw = json.loads(self.phase_map_path.read_text(encoding="utf-8"))
            self._last_mtime_ns = st.st_mtime_ns
        except (OSError, ValueError):
            return False

        meta = raw.get("_meta", {}) if isinstance(raw, dict) else {}
        if isinstance(meta, dict):
            if "queue_wait_ewma_s" in meta:
                self._meta_queue_wait_s = max(0.01, float(meta["queue_wait_ewma_s"]))
            if "tool_dur_ewma_s" in meta:
                self._meta_tool_dur_s = max(0.05, float(meta["tool_dur_ewma_s"]))
            if "priority_enabled" in meta:
                self._meta_priority_enabled = bool(meta["priority_enabled"])

        agents_dict = raw.get("agents", raw) if isinstance(raw, dict) else {}
        if isinstance(agents_dict, dict):
            self.set_phases_direct(agents_dict)
            self.stats["phase_reloads"] += 1
            return True
        return False

    # --- Core CachePolicy operations (compatible with vLLM + standalone) ---

    def tag_chunk(self, key: Hashable, agent_id: str | None) -> None:
        if not agent_id:
            return
        owners = self._owners.get(key)
        if owners is None:
            self._owners[key] = {agent_id}
        else:
            owners.add(agent_id)
        norm = normalize_agent_id(agent_id)
        kset = self._agent_to_keys.get(norm)
        if kset is None:
            self._agent_to_keys[norm] = {key}
        else:
            kset.add(key)

    def keys_for_agents(self, agent_ids: Iterable[str]) -> set[Hashable]:
        """Return all chunk keys currently indexed for any of the given agent IDs in O(k_agent)."""
        out: set[Hashable] = set()
        for aid in agent_ids:
            norm = normalize_agent_id(aid)
            kset = self._agent_to_keys.get(norm)
            if kset:
                out.update(kset)
        return out

    def _unindex_owners(self, key: Hashable) -> set[str]:
        owners = self._owners.pop(key, None)
        if not owners:
            return set()
        for aid in owners:
            norm = normalize_agent_id(aid)
            kset = self._agent_to_keys.get(norm)
            if kset is not None:
                kset.discard(key)
                if not kset:
                    self._agent_to_keys.pop(norm, None)
        return set(owners)

    def put(self, key: Hashable, agent_id: str | None = None) -> None:
        self._lru[key] = None
        self._lru.move_to_end(key)
        self.tag_chunk(key, agent_id)
        self.stats["inserts"] += 1

    def touch(self, key: Hashable, agent_id: str | None = None) -> None:
        if key in self._lru:
            self._lru.move_to_end(key)
        else:
            self._lru[key] = None
        self.tag_chunk(key, agent_id)
        self.stats["touches"] += 1

    def on_access(self, key: Hashable, agent_id: str | None = None) -> None:
        self.touch(key, agent_id=agent_id)

    def on_insert(self, key: Hashable, agent_id: str | None = None) -> None:
        self.put(key, agent_id=agent_id)

    def acquire_lease(self, key: Hashable) -> None:
        self._leases[key] = self._leases.get(key, 0) + 1

    def release_lease(self, key: Hashable) -> None:
        cur = self._leases.get(key, 0)
        if cur <= 1:
            self._leases.pop(key, None)
        else:
            self._leases[key] = cur - 1

    def remove(self, key: Hashable) -> None:
        self._lru.pop(key, None)
        self._unindex_owners(key)
        self._leases.pop(key, None)

    def clear_owners(self) -> None:
        self._owners.clear()
        self._agent_to_keys.clear()

    def __contains__(self, key: object) -> bool:
        return key in self._lru

    def __len__(self) -> int:
        return len(self._lru)

    # --- Eviction priority calculation ---

    def _lookup_entry(self, aid: str) -> AgentPhaseEntry | None:
        entry = self._agent_phases.get(aid)
        if entry is not None:
            return entry
        norm = normalize_agent_id(aid)
        if norm != aid:
            entry = self._agent_phases.get(norm)
            if entry is not None:
                return entry
        if norm in self._closed_history:
            return _CLOSED_SENTINEL
        return None

    def _classify_key(self, key: Hashable, now: float) -> tuple[int, float, str]:
        """Return (bucket_priority_asc_evict_first, neg_eta_or_tiebreak, phase_label).

        Lower tuple sorts FIRST and is evicted FIRST.
        Within equal bucket priority, OrderedDict traversal order gives exact LRU.
        """
        owners = self._owners.get(key)
        if not owners:
            return (1, -1800.0, PHASE_UNKNOWN)

        # Exclude destroyed (PHASE_CLOSED) owners so a block touched by one live
        # agent and one destroyed agent does not stay permanently pinned as SHARED.
        active_owners: list[str] = []
        for owner_id in owners:
            ent = self._lookup_entry(owner_id)
            if ent is not None and ent.phase == PHASE_CLOSED:
                continue
            active_owners.append(owner_id)

        if not active_owners:
            return (-10, -7200.0, PHASE_CLOSED)
        if len(active_owners) >= 2:
            return (100, 0.0, PHASE_SHARED)

        aid = active_owners[0]
        entry = self._lookup_entry(aid)
        if entry is None:
            return (1, -1800.0, PHASE_UNKNOWN)

        phase = entry.phase
        qos = entry.qos_class

        if phase == PHASE_CLOSED:
            return (-10, -7200.0, PHASE_CLOSED)

        def _apply_qos(bucket: int, tie: float, ph: str) -> tuple[int, float, str]:
            if qos == QOS_HIGH:
                if ph in (PHASE_IDLE, PHASE_UNKNOWN):
                    return (10 if ph == PHASE_IDLE else 11, tie, ph)
                return (bucket + 20, tie, ph)
            if qos == QOS_BATCH:
                if ph == PHASE_IDLE:
                    return (-2, tie, ph)
                if ph == PHASE_UNKNOWN:
                    return (-1, tie, ph)
                return (1, tie, ph)
            return (bucket, tie, ph)

        if self.mode == "high_queue":
            order = {
                PHASE_IDLE: 0,
                PHASE_UNKNOWN: 1,
                PHASE_THINKING: 2,
                PHASE_ACTING: 3,
            }
            return _apply_qos(order.get(phase, 1), 0.0, phase)

        if self.mode == "low_queue":
            order = {
                PHASE_IDLE: 0,
                PHASE_UNKNOWN: 1,
                PHASE_ACTING: 2,
                PHASE_THINKING: 3,
            }
            return _apply_qos(order.get(phase, 1), 0.0, phase)

        if self.mode == "eta_s":
            if phase == PHASE_IDLE:
                return _apply_qos(0, -3600.0, PHASE_IDLE)
            eta = entry.eta_s
            if eta is None:
                return _apply_qos(1, -1800.0, PHASE_UNKNOWN)
            if eta >= 15.0:
                bucket = 2
            elif eta >= 5.0:
                bucket = 3
            elif eta >= 1.0:
                bucket = 4
            else:
                bucket = 5
            return _apply_qos(bucket, -eta, phase)

        # mode == "auto_belady": workload-adaptive Belady-MIN next-GPU-use estimation
        if phase == PHASE_IDLE:
            return _apply_qos(0, -3600.0, PHASE_IDLE)
        if phase == PHASE_UNKNOWN:
            return _apply_qos(1, -1800.0, PHASE_UNKNOWN)

        elapsed = max(0.0, now - entry.ts) if entry.ts > 0 else 0.0
        q_wait = entry.queue_wait_s if entry.queue_wait_s is not None else self._meta_queue_wait_s
        ref_toks = max(512.0, self._prefill_ref_toks)

        if phase == PHASE_THINKING:
            if self._meta_priority_enabled:
                tok_factor = min(2.5, max(0.25, entry.est_prefill_toks / ref_toks))
                est_q = q_wait * tok_factor
            else:
                est_q = q_wait
            # Survival-tail decay for stalled/abandoned THINKING turns instead of pinning at 0.05s
            stale_think_s = max(3.0 * est_q, 60.0)
            if elapsed > stale_think_s:
                eta = max(est_q, elapsed - est_q)
            else:
                eta = max(0.05, est_q - elapsed)
        else:
            # PHASE_ACTING: finishes remaining tool time, then waits in GPU queue on return.
            # Guard against zombie agents (e.g. stateless API/human-in-the-loop never returning):
            # demote smoothly once overdue past max(2*expected_tool_s, 15s) and to IDLE past max(4*expected, 60s).
            exp_tool = max(0.05, entry.expected_tool_s)
            idle_cutoff_s = max(4.0 * exp_tool, 60.0)
            if elapsed >= idle_cutoff_s:
                return _apply_qos(0, -max(3600.0, elapsed), PHASE_IDLE)
            tail_cutoff_s = max(2.0 * exp_tool, 15.0)
            if elapsed > tail_cutoff_s:
                rem_tool = 0.5 * (elapsed - exp_tool)
            else:
                rem_tool = max(0.05, exp_tool - elapsed)

            if self._meta_priority_enabled:
                tok_factor = min(1.5, max(0.15, entry.est_prefill_toks / (1.5 * ref_toks)))
                ret_wait = q_wait * tok_factor
            else:
                ret_wait = q_wait
            eta = rem_tool + ret_wait

        # Dimensionless ETA bucket scaling anchored to live workload turn scale
        # T_scale = clamp(queue_wait + tool_dur, 0.25s..60s).
        # At default (1s + 3s = 4s): cutoffs are (12.0s, 4.0s, 1.2s).
        # On 34B-70B (15s + 10s = 25s): cutoffs scale to (75s, 25s, 7.5s).
        # On fast 0.2s API tools: cutoffs tighten to (1.5s, 0.5s, 0.15s).
        t_scale = max(0.25, min(60.0, self._meta_queue_wait_s + self._meta_tool_dur_s))
        if eta >= 3.0 * t_scale:
            bucket = 2
        elif eta >= 1.0 * t_scale:
            bucket = 3
        elif eta >= 0.3 * t_scale:
            bucket = 4
        else:
            bucket = 5
        return _apply_qos(bucket, -round(eta, 2), phase)

    def select_victims_with_meta(
        self, count: int = 1, candidates: Iterable[Hashable] | None = None
    ) -> list[tuple[Hashable, str, set[str]]]:
        """Select up to `count` eviction victims, returning `(key, phase, owners)` before unindexing."""
        self.maybe_reload_phases()
        now = time.monotonic()

        keys = list(self._lru.keys()) if candidates is None else list(candidates)
        scored: list[tuple[int, float, int, Hashable, str]] = []
        for lru_pos, k in enumerate(keys):
            if self._leases.get(k, 0) > 0:
                continue
            bucket, neg_eta, phase = self._classify_key(k, now)
            scored.append((bucket, neg_eta, lru_pos, k, phase))

        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        victims: list[tuple[Hashable, str, set[str]]] = []
        for _, _, _, k, phase in scored[:count]:
            owners = self._unindex_owners(k)
            self._lru.pop(k, None)
            self.stats["evictions"] += 1
            stat_key = {
                PHASE_CLOSED: "evicted_closed",
                PHASE_IDLE: "evicted_idle",
                PHASE_UNKNOWN: "evicted_unknown",
                PHASE_THINKING: "evicted_thinking",
                PHASE_ACTING: "evicted_acting",
                PHASE_SHARED: "evicted_shared",
            }.get(phase, "evicted_unknown")
            self.stats[stat_key] += 1
            victims.append((k, phase, owners))
        return victims

    def select_victims(self, count: int = 1, candidates: Iterable[Hashable] | None = None) -> list[Hashable]:
        return [k for k, _, _ in self.select_victims_with_meta(count=count, candidates=candidates)]

    def evict(self, count: int = 1) -> list[Hashable]:
        return self.select_victims(count=count)

    def pop_victim(self) -> Hashable | None:
        v = self.select_victims(count=1)
        return v[0] if v else None


class ARCCachePolicy:
    """Adaptive Replacement Cache (Megiddo & Modha, FAST '03) baseline for ablations."""

    def __init__(self, capacity: int) -> None:
        self.c = max(1, capacity)
        self.p = 0
        self.t1: OrderedDict[Hashable, None] = OrderedDict()
        self.t2: OrderedDict[Hashable, None] = OrderedDict()
        self.b1: OrderedDict[Hashable, None] = OrderedDict()
        self.b2: OrderedDict[Hashable, None] = OrderedDict()

    def __contains__(self, key: object) -> bool:
        return key in self.t1 or key in self.t2

    def __len__(self) -> int:
        return len(self.t1) + len(self.t2)

    def _replace(self, key: Hashable) -> Hashable | None:
        if self.t1 and (len(self.t1) > self.p or (key in self.b2 and len(self.t1) == self.p)):
            old, _ = self.t1.popitem(last=False)
            self.b1[old] = None
            return old
        if self.t2:
            old, _ = self.t2.popitem(last=False)
            self.b2[old] = None
            return old
        return None

    def access(self, key: Hashable) -> tuple[bool, Hashable | None]:
        if key in self.t1:
            self.t1.pop(key)
            self.t2[key] = None
            return True, None
        if key in self.t2:
            self.t2.move_to_end(key)
            return True, None

        evicted = None
        if key in self.b1:
            delta = 1 if len(self.b1) >= len(self.b2) else max(1, len(self.b2) // max(1, len(self.b1)))
            self.p = min(self.c, self.p + delta)
            evicted = self._replace(key)
            self.b1.pop(key)
            self.t2[key] = None
            return False, evicted

        if key in self.b2:
            delta = 1 if len(self.b2) >= len(self.b1) else max(1, len(self.b1) // max(1, len(self.b2)))
            self.p = max(0, self.p - delta)
            evicted = self._replace(key)
            self.b2.pop(key)
            self.t2[key] = None
            return False, evicted

        if len(self.t1) + len(self.b1) == self.c:
            if len(self.t1) < self.c:
                if self.b1:
                    self.b1.popitem(last=False)
                evicted = self._replace(key)
            else:
                evicted, _ = self.t1.popitem(last=False)
        else:
            total = len(self.t1) + len(self.t2) + len(self.b1) + len(self.b2)
            if total >= self.c:
                if total == 2 * self.c and self.b2:
                    self.b2.popitem(last=False)
                evicted = self._replace(key)
        self.t1[key] = None
        return False, evicted


def _extract_agent_id_from_req(req_context: Any) -> str | None:
    """Extract verified agent_id from vLLM 0.35.0 ReqContext."""
    if req_context is None:
        return None
    kvp = getattr(req_context, "kv_transfer_params", None)
    if isinstance(kvp, dict):
        aid = kvp.get("agent_id")
        if aid:
            return str(aid)
    req_id = getattr(req_context, "req_id", None)
    if isinstance(req_id, str) and req_id:
        if req_id.startswith("agent:"):
            parts = req_id.split(":", 2)
            if len(parts) >= 2 and parts[1]:
                return parts[1]
    return None


def _has_elastic_tier2_env(env: Mapping[str, str]) -> bool:
    """Return True when any elastic Tier-2 env var indicates Tier-2 backing is active."""
    for key in (
        "COPACK_BUDGET_SHM_PATH",
        "COPACK_ELASTIC_STATS_OUT",
        "COPACK_ELASTIC_SPILL_DIR",
    ):
        if env.get(key):
            return True
    for key in (
        "COPACK_ELASTIC_MAX_MB",
        "COPACK_ELASTIC_SLAB_MB",
        "COPACK_ELASTIC_INIT_MB",
    ):
        raw = (env.get(key) or "").strip()
        if raw and raw != "0":
            return True
    return False


def _resolve_tier1_policy_mode(env: Mapping[str, str] | None = None) -> str:
    """Resolve Tier-1 policy mode, auto-selecting `low_queue` whenever Tier-2 is configured."""
    e = os.environ if env is None else env
    explicit_tier1 = (e.get("COPACK_TIER1_POLICY_MODE") or "").strip()
    if explicit_tier1:
        return explicit_tier1
    if _has_elastic_tier2_env(e):
        return "low_queue"
    return (
        e.get("COPACK_POLICY_MODE")
        or e.get("COLOC_POLICY_MODE")
        or "auto_belady"
    )


if _HAS_VLLM_035_LRU and _VLLM_LRU_BASE is not None:
    class VLLMPhaseAwareCachePolicy(_VLLM_LRU_BASE):  # type: ignore[misc,valid-type]
        """Real out-of-tree vLLM 0.35.0 LRUCachePolicy subclass for TieringOffloadingSpec."""

        def __init__(self, cache_capacity: int) -> None:
            super().__init__(cache_capacity)
            pmap = (
                os.environ.get("COPACK_PHASE_MAP_PATH")
                or os.environ.get("COLOC_PHASE_MAP_PATH")
                or "/dev/shm/coloc_agent_phases.json"
            )
            pshm = (
                os.environ.get("COPACK_PHASE_SHM_PATH")
                or os.environ.get("COLOC_PHASE_SHM_PATH")
                or ""
            ) or None
            # Two-tier policy specialization: when Tier-2 ElasticRAMSlabTierManager backs Tier-1,
            # Tier-1 acts as a short-term DMA staging gateway (must protect actively-staging
            # THINKING blocks and cascade ACTING blocks into Tier-2 -> `low_queue`), while Tier-2
            # runs full `auto_belady` + QoS long-term DRAM retention.
            mode = _resolve_tier1_policy_mode()
            self._stats_out = (
                os.environ.get("COPACK_POLICY_STATS_OUT")
                or os.environ.get("COLOC_POLICY_STATS_OUT")
                or ""
            )
            self._core = PhaseAwareCachePolicy(
                phase_map_path=pmap,
                phase_shm_path=pshm,
                mode=mode,
            )
            self._evict_calls = 0

        def _tag_keys(self, keys: Iterable[Any], req_context: Any) -> None:
            aid = _extract_agent_id_from_req(req_context)
            if not aid:
                return
            for k in keys:
                self._core.tag_chunk(k, aid)

        def insert(self, key: Any, chunk: Any, req_context: Any) -> None:
            super().insert(key, chunk, req_context)
            self._core.tag_chunk(key, _extract_agent_id_from_req(req_context))

        def remove(self, key: Any) -> None:
            super().remove(key)
            self._core._unindex_owners(key)

        def on_request_access(self, keys: Iterable[Any], req_context: Any) -> None:
            super().on_request_access(keys, req_context)
            self._tag_keys(keys, req_context)

        def on_request_finished(
            self,
            key_groups: Any,
            insertion_only_keys: Any,
            reused_keys: Any,
            req_context: Any,
        ) -> None:
            aid = _extract_agent_id_from_req(req_context)
            if aid:
                for grp in key_groups:
                    for k in grp:
                        self._core.tag_chunk(k, aid)
            super().on_request_finished(
                key_groups, insertion_only_keys, reused_keys, req_context
            )

        def clear(self) -> None:
            super().clear()
            self._core.clear_owners()

        def evict(self, n: int, protected: set[Any]) -> list[tuple[Any, Any]] | None:
            if n <= 0:
                return []
            self._core.maybe_reload_phases()
            now = time.monotonic()

            scored: list[tuple[int, int, float, int, Any, str]] = []
            for lru_pos, (_, key) in enumerate(self._iter_evictable()):
                if key in protected:
                    continue
                chunk = self.chunks[key]
                assert chunk.ref_cnt == 0
                retained_rank = 1 if chunk.retained else 0
                bucket, neg_eta, phase = self._core._classify_key(key, now)
                scored.append((retained_rank, bucket, neg_eta, lru_pos, key, phase))

            if len(scored) < n:
                return None

            scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
            candidates: list[tuple[Any, Any]] = []
            for _, _, _, _, key, phase in scored[:n]:
                chunk = self.chunks[key]
                self._unindex(key)
                del self.chunks[key]
                del self._ranks[key]
                self._core._unindex_owners(key)
                self._core.stats["evictions"] += 1
                stat_key = {
                    PHASE_CLOSED: "evicted_closed",
                    PHASE_IDLE: "evicted_idle",
                    PHASE_UNKNOWN: "evicted_unknown",
                    PHASE_THINKING: "evicted_thinking",
                    PHASE_ACTING: "evicted_acting",
                    PHASE_SHARED: "evicted_shared",
                }.get(phase, "evicted_unknown")
                self._core.stats[stat_key] += 1
                candidates.append((key, chunk))

            self._evict_calls += 1
            if self._stats_out and (self._evict_calls % 25 == 0):
                try:
                    atomic_write_json(
                        self._stats_out,
                        {"mode": self._core.mode, **self._core.stats},
                    )
                except OSError:
                    pass
            return candidates
else:
    class VLLMPhaseAwareCachePolicy:  # type: ignore[no-redef]
        """Unavailable stub raised when vLLM 0.35.0's LRUCachePolicy is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            raise ImportError(
                "VLLMPhaseAwareCachePolicy requires vLLM 0.35.0 "
                "(vllm.v1.kv_offload.cpu.policies.lru.LRUCachePolicy with "
                "_iter_evictable/_unindex). For standalone or simulator usage, "
                "use PhaseAwareCachePolicy."
            )
