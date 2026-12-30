"""Out-of-tree vLLM 0.35.0 Phase-Aware KV-Cache Eviction Policy.

Implements:
  - high_queue (phase_v1): CLOSED < IDLE < UNKNOWN < THINKING < ACTING < SHARED
  - low_queue  (phase_v2): CLOSED < IDLE < UNKNOWN < ACTING < THINKING < SHARED
  - eta_s:                 Discrete buckets over caller-supplied time-to-next-GPU-use
  - auto_belady:           The rule of df43d56 (v0). A phase-conditioned next-use
                           heuristic inspired by Belady's rule: it guesses each
                           agent's time to its next GPU use from the TTFT average,
                           the tool-time average, a prefill-size factor and the time
                           spent in the phase, and cuts the guess into four buckets.
                           IDLE always goes before THINKING or ACTING. It makes no
                           claim to be optimal and has never been compared with MIN
                           online; `benchmarks/kv_replay.py` does that offline.
  - auto_belady_v2:        v0.0.2 (Paper 2) workload-adaptive variant of auto_belady
                           (default for Tier-2 `ElasticSlabPool`): scales the prefill
                           reference by the live median prompt size, scales bucket
                           cutoffs by the live turn scale (`queue_wait + tool_dur`),
                           and decays overdue/abandoned THINKING and ACTING turns
                           (`ACTING -> IDLE` past `max(4 * expected_tool_s, 60 s)`).
                           Also a heuristic, not optimal.
  - phase_eta_v1:          v1, the same idea with four changes to the estimator.
                           Learned idle times: it learns each agent's idle
                           times from the phase table, as phases end.
                           Learned service interval: it learns the GPU service
                           interval the same way.
                           Deadline order: under priority scheduling the
                           published deadline is the queue order.
                           Missing-agent hold: an agent that is missing from a
                           new snapshot keeps its last entry for a bounded time.
                           Also not optimal.
  - phase_eta_v1_oracle:   v1 with the true time to the next request (an upper bound
                           for experiments, never for production).
  - think_as_acting:       v1 with one change: an agent that the table calls
                           THINKING is read as ACTING. v1 keeps the blocks of
                           THINKING agents to the last. In a tier that holds
                           copies of a running request's blocks, those blocks
                           are next needed at the agent's next request, not
                           now. So this level scores them as blocks of an
                           agent in a tool call that began when the request
                           began. It is the simulator's rule of the same name
                           (the study of corrected orders on trace sessions).
                           Also not optimal.
  - closed_only:           LRU, except that blocks of CLOSED agents go first.
  - ttl_hold:              A time-to-live hold in the CPU tier, after Continuum
                           (arXiv 2511.02230v7, Section 4.2), without its GPU pin,
                           its per-tool records and its queue priority.
  - idle_share:            A ranking by recent idle share in the CPU tier, after
                           MORI (arXiv 2606.00866v2, Section 4.2), without its GPU
                           tier, its admission control and its control loop.

  - lru_logged:            vLLM's LRU order exactly, with the access log. In the
                           plugin the stock class picks the victims. For a
                           run whose stream the offline replay needs; the
                           stock `lru` policy writes no log.

Neither ttl_hold nor idle_share is the published system: each is the part of
its rule that an eviction order of one tier can express (see `RuleParams`).

Every mode falls back to LRU's exact order while the phase table's time
stamp is older than `stale_after_s`. The stats file counts the blocks evicted
in such calls (`evicted_stale_table`), for every mode that uses the table
(all but lru_logged).

QoS classes (v0.0.2): every table-driven mode but the v1 family and the rule
modes moves blocks of HIGH agents behind all NORMAL blocks and blocks of BATCH
agents ahead of them (`qos_class` of the phase table; missing = NORMAL).

Includes a standalone cache policy core (`PhaseAwareCachePolicy`) for unit tests,
`ElasticSlabPool`, and the calibrated simulator, plus `VLLMPhaseAwareCachePolicy`
which subclasses vLLM 0.35.0's `LRUCachePolicy` for `TieringOffloadingSpec`.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import struct
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Hashable, Iterable, Mapping

from copack_agents.telemetry.access_log import ACCESS_LOG_ENV, BlockAccessLog, access_log_path_from_env, block_id_for_key
from copack_agents.ipc.phase_shm import (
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

V1_MODES = ("phase_eta_v1", "phase_eta_v1_oracle")
# The corrected order: v1 on a table whose THINKING entries are read as ACTING.
THINK_AS_ACTING_MODE = "think_as_acting"
# The modes that run the v1 estimator. V1_MODES keeps its two names for its users.
_V1_FAMILY = V1_MODES + (THINK_AS_ACTING_MODE,)
# Rebuilds of two published rules (see RuleParams).
RULE_MODES = ("ttl_hold", "idle_share")
# LRU's own order through this module: in the vLLM plugin the stock class
# picks the victims and the plugin writes the access log. It is not vLLM's
# stock `lru` policy, which writes no log.
LOGGED_LRU_MODE = "lru_logged"
VALID_MODES = (
    ("high_queue", "low_queue", "eta_s", "auto_belady", "auto_belady_v2", "closed_only")
    + V1_MODES + RULE_MODES + (LOGGED_LRU_MODE,) + (THINK_AS_ACTING_MODE,)
)
# Offset of `updated_ns` in the phase table's header (phase_shm.py: "uint64 updated_ns (56..63)").
_SHM_UPDATED_NS_OFFSET = 56


@dataclass
class AgentPhaseEntry:
    phase: str = PHASE_UNKNOWN
    ts: float = 0.0
    eta_s: float | None = None
    expected_tool_s: float = 3.0
    est_prefill_toks: int = 1024
    queue_wait_s: float | None = None
    # True when eta_s holds the request's deadline, measured
    # from ts, and not a time to the next GPU use.
    eta_is_deadline: bool = False
    # True when the table said THINKING and the level think_as_acting
    # reads the entry as ACTING (`phase` then holds ACTING).
    read_as_acting: bool = False
    # QoS class from the phase table (v0.0.2); a missing value is NORMAL.
    qos_class: str = QOS_NORMAL


_CLOSED_SENTINEL = AgentPhaseEntry(phase=PHASE_CLOSED)
_MAX_CLOSED_HISTORY = 32_768


@dataclass
class V1Params:
    """Constants of the phase_eta_v1 rule. The defaults are the values tuned
    on simulator seeds 100 to 104 (benchmarks/kv_sim_matrix.py)."""

    # Prior means until the policy has observed a phase end.
    idle_prior_s: float = 20.0
    service_prior_s: float = 0.5
    ewma_alpha: float = 0.3
    # Remaining time of a phase that has run past its estimate:
    # overdue_mult x (age - estimate).
    overdue_mult: float = 1.0
    # Wait in the GPU queue on return: queue_mult x (THINKING agents) x service interval.
    queue_mult_fcfs: float = 1.0
    queue_mult_priority: float = 1.0
    # THINKING agents are ordered by their published deadline when one exists.
    use_deadline: bool = True
    # The estimate is rounded to this step; LRU order breaks ties.
    eta_quantum_s: float = 0.1
    # An agent that is missing from a new snapshot keeps its last entry (the
    # missing-agent hold) only until the last snapshot that held it is this old, and only for
    # this many snapshots. Then it is dropped and
    # its blocks count as UNKNOWN. At most missing_keep_max missing agents are
    # kept at once (4095 is the phase table's size); the longest-missing go first.
    # Not tuned: no agent leaves the table in the simulator.
    missing_keep_s: float = 30.0
    missing_keep_snapshots: int = 1024
    missing_keep_max: int = 4095


@dataclass
class RuleParams:
    """Constants of the two rebuilt published rules.

    ttl_hold, after Continuum (arXiv 2511.02230v7). When an agent's request
    ends, its blocks are held for tau* seconds, where (Section 4.2, Eq. 2)

        tau* = argmax_tau  P(tau) x (T x eta + reload) - tau

    over tau = 0 and every recorded gap. P is the share of recorded gaps
    (end of a request to the agent's next request) that are at most tau, T
    the phase table's queue-wait average, and reload the cost of bringing
    back the agent's resident blocks. tau* is worked out at each eviction
    call, from the blocks the agent has in the tier at that call, and the
    hold runs from the end of the request. Held blocks go after blocks that are
    not held; LRU order within each class. A block stays held while its
    agent's next request waits, if that request came before the hold ran
    out (Section 5.2). Blocks of CLOSED agents go first (Algorithm 1).
    Not Continuum: the hold is in the CPU tier and not in GPU memory, the
    records are per agent and not per tool, there is no queue priority.

    idle_share, after MORI (arXiv 2606.00866v2). Section 4.2, Eq. 1:

        iota = T_acting / (T_reasoning + T_acting)

    over the agent's last `idle_window` cycles, the one in progress counted
    with its elapsed time. Blocks of agents in a tool call go first, the
    highest iota first; then blocks of THINKING agents, highest iota first
    (Section 4.3); blocks shared by live agents last (Section 4.4). Blocks
    of CLOSED agents go before all. Not MORI: no GPU tier, no admission
    control, no control loop, and T_reasoning includes the queue wait.
    """

    # ttl_hold. K of the paper: with at most K records in all, the fixed
    # time-to-live for gaps ~ Exp(1); with at most K for the agent, all agents' records.
    hold_min_records: int = 100
    # The paper's "memoryfulness". Not observable here; 1 is its cold-start value.
    hold_eta: float = 1.0
    # Seconds to bring back one block. The paper profiles its hardware. Here
    # it is tuned on simulator seeds 100 to 104 (46 cells, both settings):
    # 1.44 gave the fewest blocks read back among 0.005, 0.0225, 0.09, 0.36,
    # 1.44, 5.76 and 23.04. It is 64 times the simulator profile's cold
    # prefill of one block (0.0225 s), so it is a tuned weight and no
    # longer a measured cost. It was tuned when tau* was worked out once, at
    # the end of the request. It was kept when tau* moved to the eviction
    # call, because the table on seeds 400 to 409 had been read by then.
    hold_reload_s_per_block: float = 1.44
    # shortcut: the paper keeps every record, this keeps the newest; raise it
    # if a run has more gaps than this and the old ones matter.
    hold_max_records: int = 4096
    # idle_share. k of the paper.
    idle_window: int = 5


@dataclass
class _CycleState:
    """What the rule modes know of one agent: from the phase table, and
    from the end of a request when the caller reports it (the vLLM plugin)."""

    think_start: float | None = None
    gap_start: float | None = None
    # Time stamp of the request whose end started the gap in progress. A
    # table that still shows that request does not end the gap.
    ended_think: float | None = None
    cur_reason_s: float = 0.0
    cycles: deque[tuple[float, float]] = field(default_factory=deque)
    gaps: deque[float] = field(default_factory=deque)
    queue_hold: bool = False


class PhaseAwareCachePolicy:
    """Phase-conditioned KV cache eviction policy core (no vLLM needed).

    Every mode scores each block by its owners' phases and evicts the
    lowest score first; LRU order breaks ties. `auto_belady` (the rule of
    df43d56) and `phase_eta_v1` order agents by an estimate of the time to
    their next GPU use. That is the idea of Belady's MIN rule (evict what is
    needed furthest in the future), applied to a guess: neither rule is
    optimal, and `benchmarks/kv_replay.py` measures the gap to MIN offline.
    """

    def __init__(
        self,
        phase_map_path: str | Path | None = None,
        phase_shm_path: str | Path | None = None,
        mode: str = "auto_belady",
        reload_min_interval_s: float = 0.01,
        v1_params: V1Params | None = None,
        use_index: bool = True,
        rule_params: RuleParams | None = None,
        stale_after_s: float = 30.0,
        **kwargs: Any,
    ) -> None:
        """`use_index`: pick victims through the per-owner-set index (the
        default) or by scoring and sorting every block, as df43d56 did. Both
        give the same victims in the same order (tests/test_policy_evict_index.py).

        `stale_after_s`: while the phase table's time stamp is older than
        this, every mode gives LRU's order. The stamp is the `table_ts` of
        `set_phases_direct`, else the shared table's `updated_ns`, else the
        JSON map's modification time. A table with no stamp is never stale.
        Not tuned: the simulator pushes its table with no stamp.
        """
        del kwargs
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")
        self.v1 = v1_params if v1_params is not None else V1Params()
        self.rules = rule_params if rule_params is not None else RuleParams()
        self.stale_after_s = float(stale_after_s)
        self._table_stamp: float | None = None
        self._stale_ctx: tuple[float, bool] | None = None
        # Rule modes: per-agent cycles, all agents' gap records, resident blocks per agent.
        self._cyc: dict[str, _CycleState] = {}
        self._gaps_all: deque[float] = deque(maxlen=max(1, self.rules.hold_max_records))
        self._own_cnt: dict[str, int] = {}
        # Number of gaps recorded so far; the sorted records and each agent's
        # time-to-live are kept until it, or what else they rest on, changes.
        self._gap_seq = 0
        self._gaps_sorted: tuple[int, list[float]] = (0, [])
        self._hold_memo: dict[str, tuple[tuple[Any, ...], float]] = {}
        # v1 modes: when a snapshot last held each agent, and the agents that the
        # last snapshot lacked: id -> [last seen at, snapshots missed].
        self._seen_at: dict[str, float] = {}
        self._missing: dict[str, list[float]] = {}
        # Index for select_victims: blocks grouped by owner set, LRU order per group.
        self._use_index = bool(use_index)
        self._seq = 0
        self._seq_of: dict[Hashable, int] = {}
        self._grp_of: dict[Hashable, frozenset[str]] = {}
        self._grp_heap: dict[frozenset[str], list[tuple[int, Hashable]]] = {}
        self._grp_live: dict[frozenset[str], int] = {}
        # Time spent in eviction calls (not part of `stats`, whose keys are fixed).
        self.timing: dict[str, int] = {
            "evict_calls": 0,
            "evict_ns_total": 0,
            "evict_ns_max": 0,
            "evict_ns_last": 0,
        }
        # Observed phase ends (used by the v1 modes only).
        self._obs_last: dict[str, tuple[str, float]] = {}
        self._idle_ewma_agent: dict[str, float] = {}
        self._idle_ewma_global: float | None = None
        self._svc_ewma: float | None = None
        self._last_completion_ts: float | None = None
        self._v1_ctx: tuple[float, dict[str, float]] | None = None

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
        # Blocks evicted in a call made while the phase table was stale (the
        # level then gave LRU's order). Its share of `stats["evictions"]` says
        # how much of a run was not the level's own order. Always 0 for
        # lru_logged, which does not use the table. Like `timing`, it is not
        # part of `stats`, whose keys are fixed; the stats file holds all three.
        self.table_stats: dict[str, int] = {"evicted_stale_table": 0}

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
        now: float | None = None,
        table_ts: float | None = None,
    ) -> None:
        """Update phase table directly in-process (used in tests & simulator).

        `now` is the time.monotonic() value for entries without a `ts`; the
        default, None, reads the clock (the offline replay passes log time).
        `table_ts` is the table's own time stamp on the same clock, for the
        stale check; None means that this table has no stamp.
        """
        self._table_stamp = None if table_ts is None else float(table_ts)
        self._stale_ctx = None
        parsed: dict[str, AgentPhaseEntry] = {}
        if now is None:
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
                    eta_is_deadline=bool(val.get("eta_is_deadline", False)),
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

        if self.mode == THINK_AS_ACTING_MODE:
            # The level's one change to v1: an agent in a request is read as an
            # agent in a tool call that began when the request began. Its time
            # stamp and its expected tool time stay as the table gave them.
            # Everything after this line is v1 on the changed table, so no
            # request end is seen and the queue has no THINKING agent.
            for ent in parsed.values():
                if ent.phase == PHASE_THINKING:
                    ent.phase = PHASE_ACTING
                    ent.read_as_acting = True
        if self.mode in _V1_FAMILY:
            # v1, the missing-agent hold: an agent missing from a new snapshot (a slot read
            # that failed, or a table that was reset) keeps its last entry
            # instead of falling back to UNKNOWN, for a bounded time.
            self._keep_missing(parsed, now)
            self._observe_phase_ends(parsed)
        self._agent_phases = parsed
        self._v1_ctx = None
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
        if self.mode in RULE_MODES:
            self._observe_cycles(parsed)

    # --- Fall-back: a stale phase table gives LRU's order --------------------------

    def _table_age_s(self, now: float) -> float | None:
        """Age of the phase table's time stamp, or None when it has none."""
        if self._table_stamp is not None:
            return now - self._table_stamp
        if self._phase_shm is not None:
            mm = getattr(self._phase_shm, "_mm", None)
            if mm is None:
                return None
            ns = struct.unpack_from("<Q", mm, _SHM_UPDATED_NS_OFFSET)[0]
            # The writer stamps with time.monotonic_ns(); 0 means never stamped.
            return None if ns == 0 else now - ns / 1e9
        if self.phase_map_path is not None and self._last_mtime_ns > 0:
            return time.time() - self._last_mtime_ns / 1e9
        return None

    def table_is_stale(self, now: float) -> bool:
        ctx = self._stale_ctx
        if ctx is None or ctx[0] != now:
            age = self._table_age_s(now)
            ctx = self._stale_ctx = (now, age is not None and age > self.stale_after_s)
        return ctx[1]

    # --- Rule modes: cycles of each agent, read from the phase table ---------------

    def _observe_cycles(self, new: dict[str, AgentPhaseEntry]) -> None:
        """Follow each agent through request (THINKING) and gap (any other
        live phase). A gap runs from the end of THINKING to the next
        THINKING, as Continuum measures a tool call (Section 5.1) and as
        MORI's Acting status (Section 4.2)."""
        r = self.rules
        for aid in [a for a in self._cyc if a not in new]:
            del self._cyc[aid]
            self._hold_memo.pop(aid, None)
        for aid, ent in sorted(new.items(), key=lambda kv: (kv[1].ts, kv[0])):
            if ent.phase == PHASE_CLOSED:
                continue
            st = self._cyc.get(aid)
            if st is None:
                st = self._cyc[aid] = _CycleState(
                    cycles=deque(maxlen=max(0, r.idle_window - 1)),
                    gaps=deque(maxlen=max(1, r.hold_max_records)),
                )
            if ent.phase == PHASE_THINKING:
                if st.gap_start is not None:
                    if ent.ts == st.ended_think:
                        # The request whose end the caller reported: the
                        # table has not caught up with the gap yet.
                        continue
                    gap = max(0.0, ent.ts - st.gap_start)
                    # The hold as it stood when the request came, before
                    # this gap joins the records.
                    st.queue_hold = self.mode == "ttl_hold" and ent.ts <= self._hold_until(aid, st)
                    st.cycles.append((st.cur_reason_s, gap))
                    st.gaps.append(gap)
                    self._gaps_all.append(gap)
                    self._gap_seq += 1
                    st.gap_start = None
                    st.think_start = ent.ts
                elif st.think_start is None or st.think_start != ent.ts:
                    # First sight, or a request that followed with no gap seen.
                    st.think_start = ent.ts
                    st.queue_hold = False
            elif st.gap_start is None:
                self._start_gap(st, ent.ts)

    @staticmethod
    def _start_gap(st: _CycleState, ts: float) -> None:
        st.cur_reason_s = 0.0 if st.think_start is None else max(0.0, ts - st.think_start)
        st.ended_think = st.think_start
        st.gap_start = ts
        st.think_start = None
        st.queue_hold = False

    def note_request_end(self, agent_id: str | None, now: float) -> None:
        """For a caller that sees a request end itself (the vLLM plugin, in
        `on_request_finished`): the agent's gap starts at `now`, on the
        clock of the phase table's time stamps. Continuum measures a gap
        from this point (Section 5.1, "server-side completion timestamp").
        Without it the rules would see a gap only if some call read the
        phase table while the gap ran. The agent must be in the table."""
        if self.mode not in RULE_MODES or not agent_id:
            return
        st = self._cycle_of(agent_id)
        if st is not None and st.gap_start is None:
            self._start_gap(st, now)

    def _hold_until(self, aid: str, st: _CycleState) -> float:
        """When the hold of the gap in progress runs out. The time-to-live
        is worked out when it is asked for (at an eviction call, or when
        the agent's next request comes), from the blocks the agent has in
        the tier at that time. At the end of a request that count is often
        0: the request's KV is still in GPU memory then."""
        assert st.gap_start is not None
        blocks = self._own_cnt.get(aid if len(aid) <= 8 else normalize_agent_id(aid), 0)
        key = (blocks, self._gap_seq, self._meta_queue_wait_s, st.gap_start)
        memo = self._hold_memo.get(aid)
        if memo is None or memo[0] != key:
            memo = self._hold_memo[aid] = (key, st.gap_start + self._hold_ttl(st, blocks))
        return memo[1]

    def _hold_ttl(self, st: _CycleState, blocks: int) -> float:
        """Continuum's tau* (Section 4.2, Eq. 2) for an agent with `blocks` blocks in the tier."""
        r = self.rules
        benefit = self._meta_queue_wait_s * r.hold_eta + r.hold_reload_s_per_block * blocks
        if len(self._gaps_all) <= r.hold_min_records:
            # The paper's fixed value: the best tau for gaps ~ Exp(1).
            return math.log(benefit) if benefit > 1.0 else 0.0
        if len(st.gaps) > r.hold_min_records:
            recs = sorted(st.gaps)
        else:
            if self._gaps_sorted[0] != self._gap_seq:
                self._gaps_sorted = (self._gap_seq, sorted(self._gaps_all))
            recs = self._gaps_sorted[1]
        n = len(recs)
        best_tau = 0.0
        best_val = benefit * sum(1 for t in recs if t <= 0.0) / n
        for i, tau in enumerate(recs):
            if i + 1 < n and recs[i + 1] == tau:
                continue
            val = benefit * (i + 1) / n - tau
            if val > best_val:
                best_tau, best_val = tau, val
        return best_tau

    def _cycle_of(self, aid: str) -> _CycleState | None:
        st = self._cyc.get(aid)
        if st is None and len(aid) > 8:
            st = self._cyc.get(normalize_agent_id(aid))
        return st

    def _held(self, aid: str, now: float) -> bool:
        st = self._cycle_of(aid)
        ent = self._lookup_entry(aid)
        if st is None or ent is None:
            return False
        if st.gap_start is not None:
            return now < self._hold_until(aid, st)
        return ent.phase == PHASE_THINKING and st.queue_hold

    def _idle_share(self, aid: str, now: float) -> float:
        """MORI's iota (Section 4.2, Eq. 1) over the last `idle_window` cycles."""
        st = self._cycle_of(aid)
        if st is None:
            return 0.0
        reason = sum(c[0] for c in st.cycles)
        acting = sum(c[1] for c in st.cycles)
        if st.gap_start is not None:
            reason += st.cur_reason_s
            acting += max(0.0, now - st.gap_start)
        elif st.think_start is not None:
            reason += max(0.0, now - st.think_start)
        total = reason + acting
        return acting / total if total > 0.0 else 0.0

    def _rule_classify(self, active_owners: list[str], now: float) -> tuple[int, float, str]:
        """The score of a block whose live owners are `active_owners` (one or more)."""
        if len(active_owners) == 1:
            ent = self._lookup_entry(active_owners[0])
            phase = ent.phase if ent is not None else PHASE_UNKNOWN
        else:
            phase = PHASE_SHARED
        if self.mode == "ttl_hold":
            # A block that several agents use is held while one of them holds it.
            held = any(self._held(a, now) for a in active_owners)
            return (2 if held else 1, 0.0, phase)
        if len(active_owners) >= 2:
            return (100, 0.0, PHASE_SHARED)
        iota = self._idle_share(active_owners[0], now)
        return (2 if phase == PHASE_THINKING else 1, -iota, phase)

    def _drop_owners(self, key: Hashable) -> set[str]:
        """Forget the owners of a block that left the tier, and return them."""
        owners = self._owners.pop(key, None)
        if not owners:
            return set()
        cnt = self._own_cnt
        a2k = self._agent_to_keys
        for aid in owners:
            norm = normalize_agent_id(aid)
            kset = a2k.get(norm)
            if kset is not None:
                kset.discard(key)
                if not kset:
                    a2k.pop(norm, None)
            if len(aid) > 8:
                aid = norm
            left = cnt.get(aid, 0) - 1
            if left > 0:
                cnt[aid] = left
            else:
                cnt.pop(aid, None)
        return set(owners)

    def _count_owner(self, aid: str) -> None:
        if len(aid) > 8:
            aid = normalize_agent_id(aid)
        self._own_cnt[aid] = self._own_cnt.get(aid, 0) + 1

    def _forget_agent(self, aid: str) -> None:
        self._missing.pop(aid, None)
        self._seen_at.pop(aid, None)
        self._obs_last.pop(aid, None)
        self._idle_ewma_agent.pop(aid, None)

    def _keep_missing(self, parsed: dict[str, AgentPhaseEntry], now: float) -> None:
        """Carry agents that the new snapshot lacks, within the three bounds
        of V1Params (time, snapshots, count). `parsed` is changed in place."""
        p = self.v1
        for aid in [a for a in self._missing if a in parsed]:
            del self._missing[aid]
        for aid in parsed:
            self._seen_at[aid] = now
        kept: list[tuple[float, str]] = []
        for aid, ent in self._agent_phases.items():
            if aid in parsed:
                continue
            rec = self._missing.get(aid)
            if rec is None:
                # [time of the last snapshot that held the agent, snapshots missed]
                rec = self._missing[aid] = [self._seen_at.get(aid, now), 0]
            rec[1] += 1
            if (now - rec[0]) > p.missing_keep_s or rec[1] > p.missing_keep_snapshots:
                self._forget_agent(aid)
            else:
                parsed[aid] = ent
                kept.append((rec[0], aid))
        if len(kept) > p.missing_keep_max:
            kept.sort()
            for _, aid in kept[: len(kept) - p.missing_keep_max]:
                del parsed[aid]
                self._forget_agent(aid)

    def _ewma(self, old: float | None, sample: float) -> float:
        a = self.v1.ewma_alpha
        return sample if old is None else a * sample + (1.0 - a) * old

    def _observe_phase_ends(self, new: dict[str, AgentPhaseEntry]) -> None:
        """v1, learned idle times and learned service interval: learn idle
        times and the GPU service interval from the phase table itself, as
        phases end."""
        thinking_before = sum(1 for p, _ in self._obs_last.values() if p == PHASE_THINKING)
        ended: list[tuple[float, str, str, float]] = []
        for aid, ent in new.items():
            prev = self._obs_last.get(aid)
            if prev is not None and (prev[0] != ent.phase or prev[1] != ent.ts):
                ended.append((ent.ts, aid, prev[0], prev[1]))
            self._obs_last[aid] = (ent.phase, ent.ts)
        for ts, aid, prev_phase, prev_ts in sorted(ended):
            dur = max(0.0, ts - prev_ts)
            if prev_phase == PHASE_IDLE:
                self._idle_ewma_agent[aid] = self._ewma(self._idle_ewma_agent.get(aid), dur)
                self._idle_ewma_global = self._ewma(self._idle_ewma_global, dur)
            elif prev_phase == PHASE_THINKING:
                # A request finished. The gap to the previous finish is one
                # service interval only if another request was waiting.
                if self._last_completion_ts is not None and thinking_before >= 2:
                    gap = max(0.0, ts - self._last_completion_ts)
                    self._svc_ewma = self._ewma(self._svc_ewma, gap)
                self._last_completion_ts = ts
                thinking_before -= 1

    def _v1_prepare(self, now: float) -> None:
        """Compute the v1 estimate of every agent once per eviction call."""
        p = self.v1
        live = {a: e for a, e in self._agent_phases.items() if e.phase != PHASE_CLOSED}
        thinking = [(a, e) for a, e in live.items() if e.phase == PHASE_THINKING]
        svc = self._svc_ewma if self._svc_ewma is not None else p.service_prior_s
        pri = self._meta_priority_enabled

        def order_key(item: tuple[str, AgentPhaseEntry]) -> tuple[float, str]:
            a, e = item
            # v1, deadline order: under priority scheduling the published deadline is
            # the queue order; without one, arrival order is.
            if pri and p.use_deadline and e.eta_is_deadline and e.eta_s is not None:
                return (e.ts + e.eta_s, a)
            return (e.ts, a)

        eta: dict[str, float] = {}
        for rank, (a, _) in enumerate(sorted(thinking, key=order_key)):
            eta[a] = rank * svc
        q_mult = p.queue_mult_priority if pri else p.queue_mult_fcfs
        ret_wait = q_mult * len(thinking) * svc

        def remaining(est: float, age: float) -> float:
            if age <= est:
                return est - age
            return p.overdue_mult * (age - est)

        oracle = self.mode == "phase_eta_v1_oracle"
        for a, e in live.items():
            if e.phase == PHASE_THINKING:
                continue
            age = max(0.0, now - e.ts)
            if oracle and e.eta_s is not None and not e.eta_is_deadline:
                eta[a] = max(0.0, e.eta_s - age) + ret_wait
            elif e.phase == PHASE_IDLE:
                est = self._idle_ewma_agent.get(a, self._idle_ewma_global)
                eta[a] = remaining(p.idle_prior_s if est is None else est, age) + ret_wait
            elif e.phase == PHASE_ACTING:
                eta[a] = remaining(e.expected_tool_s, age) + ret_wait
        self._v1_ctx = (now, eta)

    def _v1_classify(self, aid: str, entry: AgentPhaseEntry, now: float) -> tuple[int, float, str]:
        if self._v1_ctx is None or self._v1_ctx[0] != now:
            self._v1_prepare(now)
        assert self._v1_ctx is not None
        eta = self._v1_ctx[1].get(aid)
        if eta is None:  # UNKNOWN or SHARED phase codes
            return (1, -1800.0, entry.phase)
        q = self.v1.eta_quantum_s
        qe = round(eta / q) * q if q > 0 else eta
        return (2, -qe, entry.phase)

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
        elif agent_id in owners:
            return
        else:
            owners.add(agent_id)
        self._count_owner(agent_id)
        norm = normalize_agent_id(agent_id)
        kset = self._agent_to_keys.get(norm)
        if kset is None:
            self._agent_to_keys[norm] = {key}
        else:
            kset.add(key)
        if self._use_index and key in self._seq_of:
            self._idx_place(key, self._seq_of[key])

    # --- Index: blocks grouped by owner set, each group in LRU order -------------
    #
    # A block's score depends only on its owner set, the phase table and the
    # clock. So one eviction call scores each owner set once and merges the
    # groups by (score, LRU order), which is the order the full sort gives.
    # Each group is a heap of (sequence number, key). A block gets a new,
    # larger sequence number whenever it moves to the end of the LRU order.
    # Entries that no longer match are dropped when they reach the top.

    def _idx_place(self, key: Hashable, seq: int) -> None:
        owners = self._owners.get(key)
        fs: frozenset[str] = frozenset(owners) if owners else frozenset()
        old = self._grp_of.get(key)
        if old is not None and old != fs:
            self._idx_leave(old)
            old = None
        if old is None:
            self._grp_of[key] = fs
            self._grp_live[fs] = self._grp_live.get(fs, 0) + 1
        heap = self._grp_heap.setdefault(fs, [])
        heapq.heappush(heap, (seq, key))
        if len(heap) > 4 * self._grp_live[fs] + 64:
            live = [e for e in heap if self._seq_of.get(e[1]) == e[0] and self._grp_of.get(e[1]) == fs]
            heapq.heapify(live)
            self._grp_heap[fs] = live

    def _idx_leave(self, fs: frozenset[str]) -> None:
        n = self._grp_live.get(fs, 0) - 1
        if n <= 0:
            self._grp_live.pop(fs, None)
            self._grp_heap.pop(fs, None)
        else:
            self._grp_live[fs] = n

    def _idx_touch(self, key: Hashable) -> None:
        self._seq += 1
        self._seq_of[key] = self._seq
        self._idx_place(key, self._seq)

    def _idx_drop(self, key: Hashable) -> None:
        if self._seq_of.pop(key, None) is None:
            return
        fs = self._grp_of.pop(key, None)
        if fs is not None:
            self._idx_leave(fs)

    def _idx_head(
        self,
        fs: frozenset[str],
        heap: list[tuple[int, Hashable]],
        held: list[tuple[frozenset[str], tuple[int, Hashable]]],
    ) -> tuple[int, Hashable] | None:
        """The group's least recently used block that may be evicted. Leased
        blocks are set aside in `held`; the caller puts them back."""
        while heap:
            seq, key = heap[0]
            if self._seq_of.get(key) != seq or self._grp_of.get(key) != fs:
                heapq.heappop(heap)
            elif self._leases.get(key, 0) > 0:
                held.append((fs, heapq.heappop(heap)))
            else:
                return heap[0]
        return None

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
        """Forget the owners of a block that left the tier and return them (v0.0.2 name)."""
        return self._drop_owners(key)

    def put(self, key: Hashable, agent_id: str | None = None) -> None:
        self._lru[key] = None
        self._lru.move_to_end(key)
        self.tag_chunk(key, agent_id)
        if self._use_index:
            self._idx_touch(key)
        self.stats["inserts"] += 1

    def touch(self, key: Hashable, agent_id: str | None = None) -> None:
        if key in self._lru:
            self._lru.move_to_end(key)
        else:
            self._lru[key] = None
        self.tag_chunk(key, agent_id)
        if self._use_index:
            self._idx_touch(key)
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
        self._drop_owners(key)
        self._leases.pop(key, None)
        self._idx_drop(key)

    def clear_owners(self) -> None:
        self._owners.clear()
        self._agent_to_keys.clear()
        self._own_cnt.clear()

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
        return self._classify_owners(self._owners.get(key), now)

    def _classify_owners(self, owners: Iterable[str] | None, now: float) -> tuple[int, float, str]:
        """The score of a block with this owner set. The first two values do
        not depend on the order of `owners`; the phase label can, when a
        block has several owners."""
        if self.mode == LOGGED_LRU_MODE or self.table_is_stale(now):
            # One score for every block: the order is LRU's, block for block.
            return (0, 0.0, PHASE_UNKNOWN)
        if not owners:
            if self.mode == "closed_only" or self.mode in RULE_MODES:
                return (1, 0.0, PHASE_UNKNOWN)
            return (1, -1800.0, PHASE_UNKNOWN)

        if self.mode == "closed_only":
            # LRU plus one rule: blocks whose owners are all CLOSED go first.
            live_phase = None
            for owner_id in owners:
                ent = self._lookup_entry(owner_id)
                if ent is None or ent.phase != PHASE_CLOSED:
                    live_phase = ent.phase if ent is not None else PHASE_UNKNOWN
                    break
            if live_phase is None:
                return (-1, 0.0, PHASE_CLOSED)
            return (1, 0.0, live_phase)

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
        if self.mode in RULE_MODES:
            return self._rule_classify(active_owners, now)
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

        if self.mode in _V1_FAMILY:
            return self._v1_classify(aid, entry, now)

        if self.mode == "eta_s":
            if phase == PHASE_IDLE:
                return _apply_qos(0, -3600.0, PHASE_IDLE)
            # A published deadline is not a time to next use.
            eta = None if entry.eta_is_deadline else entry.eta_s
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

        if self.mode == "auto_belady":
            # mode == "auto_belady" (df43d56 v0): a guess of the time to the agent's
            # next GPU use, cut into fixed buckets (a heuristic, not Belady's MIN).
            if phase == PHASE_IDLE:
                return _apply_qos(0, -3600.0, PHASE_IDLE)
            if phase == PHASE_UNKNOWN:
                return _apply_qos(1, -1800.0, PHASE_UNKNOWN)

            elapsed = max(0.0, now - entry.ts) if entry.ts > 0 else 0.0
            q_wait = entry.queue_wait_s if entry.queue_wait_s is not None else self._meta_queue_wait_s

            if phase == PHASE_THINKING:
                if self._meta_priority_enabled:
                    tok_factor = min(2.0, max(0.25, entry.est_prefill_toks / 4096.0))
                    est_q = q_wait * tok_factor
                else:
                    est_q = q_wait
                eta = max(0.05, est_q - elapsed)
            else:
                rem_tool = max(0.05, entry.expected_tool_s - elapsed)
                if self._meta_priority_enabled:
                    tok_factor = min(1.5, max(0.15, entry.est_prefill_toks / 6144.0))
                    ret_wait = q_wait * tok_factor
                else:
                    ret_wait = q_wait
                eta = rem_tool + ret_wait

            if eta >= 12.0:
                bucket = 2
            elif eta >= 4.0:
                bucket = 3
            elif eta >= 1.2:
                bucket = 4
            else:
                bucket = 5
            return _apply_qos(bucket, -round(eta, 1), phase)

        # mode == "auto_belady_v2" (v0.0.2 Paper 2): workload-adaptive guess of the
        # time to the agent's next GPU use, with turn-scaled buckets and overdue decay.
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
        self,
        count: int = 1,
        candidates: Iterable[Hashable] | None = None,
        now: float | None = None,
    ) -> list[tuple[Hashable, str, set[str]]]:
        """Select up to `count` eviction victims (evicting lowest-priority / furthest-ETA first),
        returning `(key, phase, owners)` with the owners as they were before the block left.

        `now` is the time.monotonic() value to score with. The default, None,
        reads the clock. The access log and the offline replay pass
        it so that a replay scores with the same time as the live run.
        """
        t0 = time.perf_counter_ns()
        self.maybe_reload_phases()
        if now is None:
            now = time.monotonic()

        if self._use_index and candidates is None:
            chosen = self._order_indexed(count, now)
        else:
            chosen = self._order_sorted(count, now, candidates)
        stale = self.evicts_under_stale_table(now)
        victims: list[tuple[Hashable, str, set[str]]] = []
        for k, phase in chosen:
            self._lru.pop(k, None)
            owners = self._drop_owners(k)
            self._idx_drop(k)
            self._count_eviction(phase, stale)
            victims.append((k, phase, owners))
        self._note_evict_time(time.perf_counter_ns() - t0)
        return victims

    def select_victims(
        self,
        count: int = 1,
        candidates: Iterable[Hashable] | None = None,
        now: float | None = None,
    ) -> list[Hashable]:
        """Select up to `count` eviction victims (evicting lowest-priority / furthest-ETA first).
        See `select_victims_with_meta` for `now`."""
        return [k for k, _, _ in self.select_victims_with_meta(count=count, candidates=candidates, now=now)]

    def _order_sorted(
        self, count: int, now: float, candidates: Iterable[Hashable] | None = None
    ) -> list[tuple[Hashable, str]]:
        """The rule of df43d56: score every block, sort, take the first `count`.
        Changes nothing. Kept as the reference for the index."""
        keys = list(self._lru.keys()) if candidates is None else list(candidates)
        scored: list[tuple[int, float, int, Hashable, str]] = []
        for lru_pos, k in enumerate(keys):
            if self._leases.get(k, 0) > 0:
                continue
            bucket, neg_eta, phase = self._classify_key(k, now)
            scored.append((bucket, neg_eta, lru_pos, k, phase))
        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        return [(k, phase) for _, _, _, k, phase in scored[:count]]

    def _order_indexed(self, count: int, now: float) -> list[tuple[Hashable, str]]:
        """The same victims in the same order as `_order_sorted`, from the
        index: one score per owner set, then a merge of the groups' heads.
        The victims leave the index's heaps here; the caller drops the rest."""
        held: list[tuple[frozenset[str], tuple[int, Hashable]]] = []
        top: list[tuple[int, float, int, Hashable, frozenset[str]]] = []
        for fs, heap in list(self._grp_heap.items()):
            head = self._idx_head(fs, heap, held)
            if head is not None:
                bucket, neg_eta, _ = self._classify_owners(fs, now)
                top.append((bucket, neg_eta, head[0], head[1], fs))
        heapq.heapify(top)
        out: list[tuple[Hashable, str]] = []
        while top and len(out) < count:
            bucket, neg_eta, _, k, fs = heapq.heappop(top)
            heap = self._grp_heap[fs]
            heapq.heappop(heap)
            # The label uses the block's own owner set, as the full sort does.
            out.append((k, self._classify_key(k, now)[2]))
            head = self._idx_head(fs, heap, held)
            if head is not None:
                heapq.heappush(top, (bucket, neg_eta, head[0], head[1], fs))
        for fs, entry in held:
            heap = self._grp_heap.get(fs)
            if heap is not None:
                heapq.heappush(heap, entry)
        return out

    def rank_keys(
        self, items: Iterable[tuple[Hashable, int]], n: int, now: float
    ) -> tuple[list[Hashable], int]:
        """For a caller that owns the LRU order (the vLLM plugin). `items`
        yields (key, pre_rank) in that order. Returns the `n` keys that sort
        first by (pre_rank, score, position), and the number of items seen.
        One pass, one score per owner set, no sort of every block."""
        memo: dict[Any, tuple[int, float, str]] = {}
        owners_of = self._owners
        seen = 0

        def scored() -> Iterable[tuple[int, int, float, int, Hashable]]:
            nonlocal seen
            for pos, (key, pre_rank) in enumerate(items):
                seen += 1
                owners = owners_of.get(key)
                if not owners:
                    mk: Any = None
                elif len(owners) == 1:
                    (mk,) = owners
                else:
                    mk = frozenset(owners)
                cls = memo.get(mk)
                if cls is None:
                    cls = memo[mk] = self._classify_owners(owners, now)
                yield (pre_rank, cls[0], cls[1], pos, key)

        # `pos` is unique, so a comparison never reaches the key. nsmallest(n, it)
        # is documented as equivalent to sorted(it)[:n].
        best = heapq.nsmallest(n, scored())
        return [item[4] for item in best], seen

    def evicts_under_stale_table(self, now: float) -> bool:
        """True when an eviction call at `now` gets LRU's order because the
        phase table is stale. Never for lru_logged: it does not use the table
        (the plugin still reads it at every eviction call)."""
        return self.mode != LOGGED_LRU_MODE and self.table_is_stale(now)

    def _count_eviction(self, phase: str, stale: bool = False) -> None:
        self.stats["evictions"] += 1
        if stale:
            self.table_stats["evicted_stale_table"] += 1
        stat_key = {
            PHASE_CLOSED: "evicted_closed",
            PHASE_IDLE: "evicted_idle",
            PHASE_UNKNOWN: "evicted_unknown",
            PHASE_THINKING: "evicted_thinking",
            PHASE_ACTING: "evicted_acting",
            PHASE_SHARED: "evicted_shared",
        }.get(phase, "evicted_unknown")
        self.stats[stat_key] += 1

    def _note_evict_time(self, ns: int) -> None:
        t = self.timing
        t["evict_calls"] += 1
        t["evict_ns_total"] += ns
        t["evict_ns_last"] = ns
        if ns > t["evict_ns_max"]:
            t["evict_ns_max"] = ns

    def evict(self, count: int = 1, now: float | None = None) -> list[Hashable]:
        """vLLM-compatible evict entrypoint."""
        return self.select_victims(count=count, now=now)

    def phase_table_dict(self) -> dict[str, dict[str, Any]]:
        """The phase table as plain dicts (for the access log's sidecar). It
        is the table as it was published: an entry that think_as_acting reads
        as ACTING is written as THINKING, so a replay of any level sees the
        same table."""
        return {
            aid: {
                "phase": PHASE_THINKING if e.read_as_acting else e.phase,
                "ts": e.ts,
                "eta_s": e.eta_s,
                "expected_tool_s": e.expected_tool_s,
                "est_prefill_toks": e.est_prefill_toks,
                "queue_wait_s": e.queue_wait_s,
                "eta_is_deadline": e.eta_is_deadline,
            }
            for aid, e in self._agent_phases.items()
        }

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


_CHUNK_SIZE_ATTRS = ("nbytes", "size_bytes", "num_bytes", "size")


def _chunk_nbytes(chunk: Any) -> int:
    """The chunk's size in bytes for the access log, or 0 for "not known".

    In vLLM 0.35.0 this is always 0. The chunk is a `ChunkStatus` with
    `ref_cnt`, `lease_cnt`, `chunk_id`, `ready_time`, `last_demand_time`
    and `ever_used`, and no size (cpu/policies/base.py:25-63 of the 0.35.0
    source, read from the wheel and not run). A chunk is one slot of the
    CPU buffer, and every slot has the same size: `blocks_per_chunk` KV
    blocks, with `cache_capacity` slots in `cpu_bytes_to_use`
    (cpu/spec.py:167-188, cpu/manager.py:90). The policy is given the
    number of slots and not their size. So the blocks of a vLLM log are of
    one size, and the size in bytes is `cpu_bytes_to_use` divided by the
    log's `capacity_blocks`, less alignment; the run script knows it, the
    hook does not.

    The lookup of `_CHUNK_SIZE_ATTRS` stays for a chunk type that carries
    a size. A log whose lines all say 0 tells the replay that the sizes
    are not known.
    """
    for name in _CHUNK_SIZE_ATTRS:
        val = getattr(chunk, name, None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
    return 0


CHUNK_BYTES_ENV = "COPACK_KV_CHUNK_BYTES"


def chunk_bytes_from_env() -> int:
    """The size in bytes of one chunk of the CPU tier, as the run script
    gives it, or 0 when it gives none. vLLM 0.35.0 makes every chunk one
    size (kv bytes per block x blocks per chunk, aligned; cpu/spec.py:167-188)
    and tells the policy the number of chunks only."""
    raw = os.environ.get(CHUNK_BYTES_ENV, "").strip()
    if not raw:
        return 0
    try:
        val = int(raw)
    except ValueError:
        val = 0
    if val <= 0:
        raise ValueError(f"{CHUNK_BYTES_ENV} must be a whole number of bytes above 0, got {raw!r}")
    return val


HOLD_RELOAD_ENV = "COPACK_HOLD_RELOAD_S_PER_BLOCK"


def hold_reload_s_from_env() -> float | None:
    """`ttl_hold`'s block cost (`RuleParams.hold_reload_s_per_block`) in
    seconds, as the run script gives it, or None when it gives none (the
    class default then holds). A value that is not a finite number above 0
    is an error, so that a server with a wrong constant does not start."""
    raw = os.environ.get(HOLD_RELOAD_ENV, "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        val = float("nan")
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"{HOLD_RELOAD_ENV} takes a number of seconds above 0, got {raw!r}")
    return val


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
        """Real out-of-tree vLLM 0.35.0 LRUCachePolicy subclass for TieringOffloadingSpec.

        Configured via environment variables (no vLLM fork/patch required):
          - COPACK_PHASE_SHM_PATH (or COLOC_PHASE_SHM_PATH):     lock-free mmap PhaseMapSHM (preferred)
          - COPACK_PHASE_MAP_PATH (or COLOC_PHASE_MAP_PATH):     fallback atomic 0600 JSON phase map
          - COPACK_POLICY_MODE (or COLOC_POLICY_MODE):           one of VALID_MODES (default auto_belady)
          - COPACK_TIER1_POLICY_MODE:                            Tier-1 mode override; when unset and an elastic
                                                                 Tier-2 is configured (COPACK_BUDGET_SHM_PATH,
                                                                 COPACK_ELASTIC_*), Tier-1 runs low_queue
          - COPACK_ACCESS_LOG:                                   optional block access log (off if unset)
          - COPACK_KV_CHUNK_BYTES:                               bytes of one CPU-tier chunk; required with COPACK_ACCESS_LOG
          - COPACK_POLICY_STATS_OUT (or COLOC_POLICY_STATS_OUT): optional JSON stats file
          - COPACK_HOLD_RELOAD_S_PER_BLOCK:                      ttl_hold's block cost in seconds (unset: the default, 1.44)

        How vLLM 0.35.0 calls a policy (from its source, read from the wheel
        and not run; paths under vllm/v1/kv_offload/):
          - The manager builds it as `policy_cls(cache_capacity=num_chunks)`:
            the capacity is a number of chunks (cpu/manager.py:90).
          - `insert()` is called when a store into the CPU tier starts, from
            the GPU (cpu/manager.py:470) and from a secondary tier such as
            NVMe (tiering/manager.py:850 through `prepare_write`). The chunk
            is not evictable until the store completes (`mark_evictable`).
          - `on_request_access()` is called once per request for each key the
            request loads from the tier or offers to store, before any new
            chunk is allocated (cpu/manager.py:182-202, 281, 360). A read by
            a secondary tier is not reported (tiering/manager.py:181).
          - `evict(n, protected)` must return exactly n (key, chunk) pairs, or
            None with no change. The base walks `_iter_evictable()`:
            unretained chunks, then retained ones, each in (rank, key) order,
            and only chunks with `ref_cnt == 0`
            (cpu/policies/lru.py:212-217, 284-309).

        What that means for the access log of a live run:
          - `hit` is a request that found a ready block in the tier, by a
            load or by offering a block that is already there. It is a use
            of the block, as vLLM's own LRU counts it, not always a load.
          - `reload` is a block that enters the tier again after an eviction.
            The policy cannot tell a load from NVMe from a new store from
            the GPU, so `reload` is an upper count of NVMe reads.
        """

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
            # ttl_hold's block cost: the class default unless the run script
            # gives one. A bad value raises here, so the server does not start.
            hold_s = hold_reload_s_from_env()
            self._core = PhaseAwareCachePolicy(
                phase_map_path=pmap,
                phase_shm_path=pshm,
                mode=mode,
                rule_params=None if hold_s is None else RuleParams(hold_reload_s_per_block=hold_s),
            )
            self._evict_calls = 0
            # Block access log: off unless COPACK_ACCESS_LOG is set.
            # The size of one chunk comes from the run script (COPACK_KV_CHUNK_BYTES):
            # it goes into the log's first line, and every line then carries it.
            # A log with no size gives a replay in blocks only and no gap in
            # bytes, so a run that asks for the log and gives no size does not start.
            chunk_bytes = chunk_bytes_from_env()
            if chunk_bytes == 0 and access_log_path_from_env() is not None:
                raise ValueError(
                    f"{ACCESS_LOG_ENV} is set and {CHUNK_BYTES_ENV} is not: the access log needs the size "
                    "in bytes of one chunk of the CPU tier (vLLM 0.35.0 gives a policy the number of chunks only)"
                )
            self._alog: BlockAccessLog | None = BlockAccessLog.from_env(
                "vllm", int(cache_capacity), block_bytes=chunk_bytes, policy=mode
            )
            # The level that this server took, before any eviction.
            self._write_stats()

        @staticmethod
        def _req_id(req_context: Any) -> str:
            rid = getattr(req_context, "req_id", None)
            return rid if isinstance(rid, str) else ""

        def _tag_keys(self, keys: Iterable[Any], req_context: Any) -> None:
            """Record the request's agent as an owner of each resident key.

            vLLM's manager reports a request's keys before it allocates
            chunks for the new ones, and a store can then be cut short or
            fail (cpu/manager.py:360-431 of 0.35.0). A key that is not in
            the tier gets its owner in insert(), so tagging it here would
            only leave an entry that no eviction ever removes.
            """
            aid = _extract_agent_id_from_req(req_context)
            if not aid:
                return
            for k in keys:
                if k in self.chunks:
                    self._core.tag_chunk(k, aid)

        def insert(self, key: Any, chunk: Any, req_context: Any) -> None:
            super().insert(key, chunk, req_context)
            aid = _extract_agent_id_from_req(req_context)
            self._core.tag_chunk(key, aid)
            if self._alog is not None:
                self._alog.insert(
                    block_id_for_key(key), agent=aid, req=self._req_id(req_context),
                    nbytes=_chunk_nbytes(chunk) or None,
                )

        def remove(self, key: Any) -> None:
            if self._alog is not None and key in self.chunks:
                self._alog.remove(block_id_for_key(key))
            super().remove(key)
            self._core._drop_owners(key)

        def _sync_phases(self) -> float:
            """Read the phase table if it changed, log it, and return the clock."""
            reloaded = self._core.maybe_reload_phases()
            now = time.monotonic()
            if self._alog is not None and reloaded:
                self._alog.phases(
                    self._core.phase_table_dict(),
                    queue_wait_ewma_s=self._core._meta_queue_wait_s,
                    tool_dur_ewma_s=self._core._meta_tool_dur_s,
                    priority_enabled=self._core._meta_priority_enabled,
                    now=now,
                )
            return now

        def on_request_access(self, keys: Iterable[Any], req_context: Any) -> None:
            keys = list(keys)
            if self._core.mode in RULE_MODES:
                # The rebuilt rules learn each agent's requests and gaps
                # from the phase table. An eviction call alone reads it too
                # seldom: a gap with no eviction in it would never be seen.
                self._sync_phases()
            if self._alog is not None:
                aid = _extract_agent_id_from_req(req_context)
                rid = self._req_id(req_context)
                for k in keys:
                    if k in self.chunks:
                        self._alog.hit(
                            block_id_for_key(k), agent=aid, req=rid,
                            nbytes=_chunk_nbytes(self.chunks[k]) or None,
                        )
            super().on_request_access(keys, req_context)
            self._tag_keys(keys, req_context)

        def on_request_finished(
            self,
            key_groups: Any,
            insertion_only_keys: Any,
            reused_keys: Any,
            req_context: Any,
        ) -> None:
            for grp in key_groups:
                self._tag_keys(grp, req_context)
            super().on_request_finished(
                key_groups, insertion_only_keys, reused_keys, req_context
            )
            if self._core.mode in RULE_MODES:
                # The request ended: its agent's gap starts now. vLLM calls
                # this hook for a request that touched the CPU tier
                # (cpu/manager.py:546-582 of 0.35.0, read, not run).
                now = self._sync_phases()
                self._core.note_request_end(_extract_agent_id_from_req(req_context), now)

        def clear(self) -> None:
            super().clear()
            self._core.clear_owners()
            if self._alog is not None:
                self._alog.clear()

        def evict(self, n: int, protected: set[Any]) -> list[tuple[Any, Any]] | None:
            if n <= 0:
                return []
            t0 = time.perf_counter_ns()
            now = self._sync_phases()

            candidates: list[tuple[Any, Any]] = []
            if self._core.mode == LOGGED_LRU_MODE:
                # The stock class picks and removes the victims itself; this
                # level only keeps the books and writes the log.
                stock = super().evict(n, protected)
                if stock is None:
                    self._core._note_evict_time(time.perf_counter_ns() - t0)
                    return None
                candidates = list(stock)
                labelled = [(key, chunk, PHASE_UNKNOWN) for key, chunk in candidates]
            else:
                victims = self._victim_keys(n, protected, now)
                if victims is None:
                    self._core._note_evict_time(time.perf_counter_ns() - t0)
                    return None
                # Every label before any block leaves: a block that leaves
                # changes its agent's count, and with it the hold's memo.
                labelled = [(key, self.chunks[key], self._core._classify_key(key, now)[2]) for key in victims]
                for key, chunk, _ in labelled:
                    self._unindex(key)
                    del self.chunks[key]
                    del self._ranks[key]
                    candidates.append((key, chunk))
            # One answer for the call: the victims were picked at `now`.
            stale = self._core.evicts_under_stale_table(now)
            for key, chunk, phase in labelled:
                self._core._drop_owners(key)
                self._core._count_eviction(phase, stale)
                if self._alog is not None:
                    self._alog.evict(block_id_for_key(key), nbytes=_chunk_nbytes(chunk) or None, now=now)

            # The time of the call as the engine thread pays it, except for
            # the stats file's write at the first call and at every 25th
            # call, which comes after the timer stops.
            self._core._note_evict_time(time.perf_counter_ns() - t0)
            self._evict_calls += 1
            # The first call that returns victims writes the file too, so
            # that 0 evictions in the file means that no call returned any:
            # a server that stops before its 25th call has no later write.
            if self._stats_out and self._evict_calls == 1:
                self._write_stats()
            if self._stats_out and (self._evict_calls % 25 == 0):
                self._write_stats()
            return candidates

        def _write_stats(self) -> None:
            """Write the stats file of COPACK_POLICY_STATS_OUT, if one is named.
            It is written once when the server builds the plugin (the mode,
            and counts of 0), then at the first eviction call that returns
            victims, and then at every 25th such call. There is no write at
            a stop, so the file's last counts can lag by up to 24 calls, but
            0 evictions in the file means that no call returned victims.
            With the access log off it is the one file that names the level
            a server took, also for a server that never evicts. The text
            goes to `<path>.tmp` and is then moved into place, so a server
            that is killed during a write leaves the old file or the new
            one, never an empty one."""
            if not self._stats_out:
                return
            out: dict[str, Any] = {
                "mode": self._core.mode, **self._core.stats, **self._core.timing, **self._core.table_stats,
            }
            if self._core.mode == "ttl_hold":
                # The constant in use, so that a run shows what reached the plugin.
                out["hold_reload_s_per_block"] = self._core.rules.hold_reload_s_per_block
            tmp = self._stats_out + ".tmp"
            try:
                Path(tmp).write_text(
                    json.dumps(out),
                    encoding="utf-8",
                )
                os.replace(tmp, self._stats_out)
            except OSError:
                pass

        def _victim_keys(self, n: int, protected: set[Any], now: float) -> list[Any] | None:
            """The `n` keys to evict, in order, or None if fewer can go. One
            pass over the base class's order (unretained first, then LRU), one
            score per owner set. The base class owns that order, and this
            method is not tested against a live vLLM, so there is no index here:
            the call still reads every evictable block once."""

            def items() -> Iterable[tuple[Any, int]]:
                for _, key in self._iter_evictable():
                    if key in protected:
                        continue
                    chunk = self.chunks[key]
                    assert chunk.ref_cnt == 0
                    yield key, (1 if chunk.retained else 0)

            keys, seen = self._core.rank_keys(items(), n, now)
            return None if seen < n else keys

        def _victim_keys_reference(self, n: int, protected: set[Any], now: float) -> list[Any] | None:
            """The rule of df43d56 (score every block, sort). For tests only."""
            scored: list[tuple[int, int, float, int, Any]] = []
            for lru_pos, (_, key) in enumerate(self._iter_evictable()):
                if key in protected:
                    continue
                chunk = self.chunks[key]
                retained_rank = 1 if chunk.retained else 0
                bucket, neg_eta, _ = self._core._classify_key(key, now)
                scored.append((retained_rank, bucket, neg_eta, lru_pos, key))
            if len(scored) < n:
                return None
            scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
            return [item[4] for item in scored[:n]]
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
