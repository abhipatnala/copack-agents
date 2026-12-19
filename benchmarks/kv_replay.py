"""Offline replay of a block access log: miss ratios for MIN, LRU, ARC and the phase policies.

Input: the main log (schema copack-access-log/1) and its sidecar ``<log>.aux.jsonl``. The
replay stops with an error when the sidecar is missing: without it a block
that leaves the tier would stay in the replayed tier, and the counts would
differ from the run's own counts without a word.

The replay turns each segment into one list of operations, in the exact
order the two files give:

    store(b)        main ``insert``, or a ``reload`` that the sidecar marks
                    as a store: the block enters the tier, not a reference
                    that can miss.
    demand(b)       main ``hit`` with tier ``cpu``, or ``reload``: a request
                    needs the block. A hit if the replayed tier holds it, a
                    miss if not. If the sidecar removes the block at once
                    (same position), the block leaves the tier after the
                    reference (``take``). Otherwise a miss brings it in
                    (``keep``).
    remove(b)       sidecar ``remove``: the block leaves the tier.
    clear           sidecar ``clear``.
    phase           sidecar ``phase``: the phase table changes (used by the
                    phase-aware policies only).
    retain(b, on)   sidecar ``retain``: vLLM holds a lease on the block
                    (``on`` 1) or its last lease ended (``on`` 0). No writer
                    emits this line yet (vLLM 0.35.0 tells a policy through
                    ``on_retention_changed``); the replay reads it so that
                    the reference below is defined. The online replays do
                    not model leases and stop on a stream that has one.

``hit`` with tier ``gpu`` and ``evict`` lines are not operations. The live
``evict`` lines are kept to check that a replay of the live policy makes
the same choices.

What ``min`` is, and what it is not
-----------------------------------
``min`` is the least number of misses that any eviction rule can have on
ONE recorded stream of operations, when every block has the same size and
every miss costs the same. On such a stream it is exact (the tests compare
it with an exhaustive search). It is not more than that:

  1. Not a bound in bytes. Capacity and misses are counted in blocks. If
     the blocks of a stream differ in size, the furthest-next-use rule is
     not optimal. So `load_log` stops with `MixedBlockSizes` when a
     segment's ``bytes`` values differ (``allow_mixed_sizes=True`` turns
     the stop into a warning). When every ``bytes`` is 0 the sizes are not
     known (the vLLM hook writes 0 when it cannot read a chunk's size);
     the result then says ``sizes: unknown`` and holds in blocks only.
  2. Not a bound in time. A miss counts 1, whatever the read costs.
  3. Not a bound for another run. The stream depends on the policy that
     ran: a miss moves the timing, and under priority scheduling a warm
     block moves the queue order. A different policy's live run has a
     different stream and can read less than ``min`` on this one.

Every result row names its stream (``stream``: the source and the policy
of the run that recorded it), so a table can say "MIN on the LRU run's
stream (block count)". Never call ``min`` "the optimum" without those words.

Policies:

    min         Belady's MIN for this model. At a store or a miss that must
                bring a block in while the tier is full, it drops the held
                block (the new one included) whose next demand is furthest
                away. A block whose next operation is a store, a remove or
                a clear is never needed again from the tier and goes first.
                Ties go to the lower block id. Dropping a block costs
                nothing here (NVMe already holds every block), so MIN may
                drop the block that just came in. No online policy can have
                fewer misses on the same operations; the tests check MIN
                against a brute-force search on small logs.
    reference   MIN under the rule of vLLM 0.35.0's own walk
                (kv_offload/cpu/policies/lru.py:148): a chunk that is not
                retained goes before a retained one. At each drop it takes,
                among the blocks that are not retained, the one whose next
                demand is furthest away, and a retained block only when no
                other is held. On a stream with no retained block (every
                stream recorded so far) it is ``min`` and so exact. With
                retained blocks it is one rule that obeys the walk, so it
                is at or above the least count that obeys the walk and at
                or above ``min``; the tests compare it with an exhaustive
                search and keep a small log where it is one miss above.
                Each row's gap to it is given in blocks, in tokens (with
                the run script's tokens per block) and in bytes (when the
                block size is known).
    lru         As the simulator's CPU tier.
    arc         The repository's ARCCachePolicy, as the simulator uses it.
    <mode>      Any mode of PhaseAwareCachePolicy (VALID_MODES), such as
                auto_belady (the rule of df43d56, v0). The replay feeds it
                the phase table of the sidecar and scores with the log time.

Misses are split for experiment E-KV-4 (plan/experiment-ids.csv):
    cold         demands of a block never in the tier before (every policy
                 misses them)
    capacity     MIN's misses minus the cold ones
    replacement  the policy's misses minus MIN's misses

Limit: a replay of a fixed stream ignores the effect of a miss on timing,
and the scheduler's order is the one the logged run had.

``touch_on_hit``: whether a demand hit on a block that stays in the tier
counts as a use for recency. The simulator's exclusive CPU tier never
touches a block on a hit, so the default is False for a ``kv_sim`` log and
True for a ``vllm`` log.
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from copack_agents.access_log import ACCESS_AUX_SCHEMA, ACCESS_LOG_SCHEMA, AUX_SUFFIX
from copack_agents.vllm_phase_policy import VALID_MODES, ARCCachePolicy, PhaseAwareCachePolicy

# The simulator's virtual clock starts at this value (benchmarks/kv_sim_drive.py).
# Adding it back to the log time gives the exact clock values of a virtual run.
DEFAULT_CLOCK_BASE_S = 1000.0
INF = float("inf")
# The online levels a replay reports by default. closed_only (LRU plus the
# CLOSED rule) is a baseline level like the others.
DEFAULT_POLICIES = ("lru", "arc", "closed_only", "auto_belady", "phase_eta_v1")


class SidecarMissing(RuntimeError):
    pass


class MixedBlockSizes(ValueError):
    """A segment's blocks differ in size, so a block count is no optimum."""


@dataclass
class Op:
    kind: str  # store | demand | remove | clear | phase | retain
    block: str = ""
    agent: str = ""
    t: float = 0.0
    take: bool = False
    on: bool = False  # retain only
    agents: dict[str, Any] | None = None
    meta: dict[str, Any] | None = None


@dataclass
class Segment:
    head: dict[str, Any]
    aux_head: dict[str, Any]
    ops: list[Op]
    live_evictions: list[str]
    live_hits: int
    live_misses: int
    # "uniform" (one known size), "unknown" (every line says 0), "mixed"
    # (sizes differ, or some are known and some are not).
    sizes: str = "unknown"
    block_bytes: int | None = None

    @property
    def capacity(self) -> int:
        return int(self.head["capacity_blocks"])

    @property
    def stream(self) -> str:
        """Which run recorded this stream: "<source>:<policy of the run>"."""
        return f"{self.head.get('source', '?')}:{self.aux_head.get('policy') or '?'}"

    @property
    def source(self) -> str:
        return str(self.head["source"])


def _segments(lines: list[dict[str, Any]], schema: str, what: str) -> list[list[dict[str, Any]]]:
    segs: list[list[dict[str, Any]]] = []
    for i, e in enumerate(lines, 1):
        if e.get("ev") == "start":
            if e.get("schema") != schema:
                raise ValueError(f"{what} line {i}: schema {e.get('schema')!r}, expected {schema!r}")
            segs.append([e])
        elif not segs:
            raise ValueError(f"{what} line {i}: the file must start with a start line")
        else:
            segs[-1].append(e)
    return segs


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def load_log(path: str | Path, *, allow_mixed_sizes: bool = False) -> list[Segment]:
    """Read the main log and its sidecar. Raises SidecarMissing without the
    sidecar, and MixedBlockSizes when a segment's block sizes differ (a
    warning instead with `allow_mixed_sizes`)."""
    main_path = Path(path)
    aux_path = Path(str(path) + AUX_SUFFIX)
    if not aux_path.exists():
        raise SidecarMissing(
            f"sidecar {aux_path.name} not found next to {main_path.name}: the replay needs both "
            "files (remove lines and the phase table are only in the sidecar)"
        )
    main_segs = _segments(_read_jsonl(main_path), ACCESS_LOG_SCHEMA, "main log")
    aux_segs = _segments(_read_jsonl(aux_path), ACCESS_AUX_SCHEMA, "sidecar")
    if len(main_segs) != len(aux_segs):
        raise ValueError(f"main log has {len(main_segs)} segments, sidecar has {len(aux_segs)}")
    out: list[Segment] = []
    for main, aux in zip(main_segs, aux_segs):
        if main[0].get("source") != aux[0].get("source"):
            raise ValueError("main log and sidecar segments do not match (source differs)")
        seg = _build_segment(main, aux)
        if seg.sizes == "mixed":
            msg = (
                f"segment {len(out)} of {main_path.name}: the blocks differ in size (or some sizes "
                "are not known), so MIN in blocks is not an optimum for this stream"
            )
            if not allow_mixed_sizes:
                raise MixedBlockSizes(msg)
            warnings.warn(msg, stacklevel=2)
        out.append(seg)
    return out


def _build_segment(main: list[dict[str, Any]], aux: list[dict[str, Any]]) -> Segment:
    # Sidecar lines attach after main line number `after` (1 = the start line).
    by_pos: dict[int, list[dict[str, Any]]] = {}
    for a in aux[1:]:
        pos = int(a["after"])
        if pos < 1 or pos > len(main):
            raise ValueError(f"sidecar line refers to main line {pos}, the segment has {len(main)}")
        by_pos.setdefault(pos, []).append(a)

    ops: list[Op] = []
    evictions: list[str] = []
    hits = misses = 0
    for pos in range(1, len(main) + 1):
        e = main[pos - 1]
        after = by_pos.get(pos, [])
        consumed: set[int] = set()
        ev = e["ev"]
        if pos > 1:
            b = e["block"]
            is_store = ev == "insert" or (
                ev == "reload" and any(a["ev"] == "store" and a.get("block") == b for a in after)
            )
            if ev == "evict":
                evictions.append(b)
            elif ev == "hit" and e["tier"] != "cpu":
                pass
            elif is_store:
                ops.append(Op("store", b, e["agent"], float(e["t"])))
                for j, a in enumerate(after):
                    if a["ev"] == "store" and a.get("block") == b:
                        consumed.add(j)
                        break
            elif ev in ("hit", "reload"):
                take = False
                for j, a in enumerate(after):
                    if a["ev"] == "remove" and a.get("block") == b:
                        take = True
                        consumed.add(j)
                        break
                ops.append(Op("demand", b, e["agent"], float(e["t"]), take=take))
                if ev == "hit":
                    hits += 1
                else:
                    misses += 1
            else:
                raise ValueError(f"main line {pos}: unknown event {ev!r}")
        for j, a in enumerate(after):
            if j in consumed:
                continue
            if a["ev"] == "remove":
                ops.append(Op("remove", a["block"], t=float(a["t"])))
            elif a["ev"] == "clear":
                ops.append(Op("clear", t=float(a["t"])))
            elif a["ev"] == "phase":
                ops.append(Op("phase", t=float(a["t"]), agents=a.get("agents") or {}, meta=a.get("meta") or {}))
            elif a["ev"] == "retain":
                ops.append(Op("retain", a["block"], t=float(a["t"]), on=bool(a.get("on"))))
            elif a["ev"] == "store":
                raise ValueError(f"sidecar store line for {a.get('block')!r} follows no reload")
            else:
                raise ValueError(f"sidecar: unknown event {a['ev']!r}")
    seen_sizes = {int(e.get("bytes", 0)) for e in main[1:]}
    if not seen_sizes or seen_sizes == {0}:
        sizes, block_bytes = "unknown", None
    elif len(seen_sizes) == 1:
        sizes, block_bytes = "uniform", next(iter(seen_sizes))
    else:
        sizes, block_bytes = "mixed", None
    return Segment(main[0], aux[0], ops, evictions, hits, misses, sizes, block_bytes)


# --- the replayed tiers --------------------------------------------------------


class _Tier:
    def __contains__(self, b: str) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def store(self, b: str, op: Op) -> list[str]:
        raise NotImplementedError

    def touch(self, b: str, op: Op) -> None:
        raise NotImplementedError

    def remove(self, b: str) -> None:
        raise NotImplementedError

    def clear(self) -> None:
        raise NotImplementedError

    def phase(self, op: Op) -> None:
        return None


class LRUTier(_Tier):
    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.d: OrderedDict[str, None] = OrderedDict()

    def __contains__(self, b: str) -> bool:
        return b in self.d

    def store(self, b: str, op: Op) -> list[str]:
        self.d[b] = None
        self.d.move_to_end(b)
        out = []
        while len(self.d) > self.cap:
            out.append(self.d.popitem(last=False)[0])
        return out

    def touch(self, b: str, op: Op) -> None:
        self.d.move_to_end(b)

    def remove(self, b: str) -> None:
        self.d.pop(b, None)

    def clear(self) -> None:
        self.d.clear()


class ARCTier(_Tier):
    def __init__(self, cap: int) -> None:
        self.arc = ARCCachePolicy(cap)

    def __contains__(self, b: str) -> bool:
        return b in self.arc

    def store(self, b: str, op: Op) -> list[str]:
        _, ev = self.arc.access(b)
        return [] if ev is None else [str(ev)]

    def touch(self, b: str, op: Op) -> None:
        self.arc.access(b)

    def remove(self, b: str) -> None:
        self.arc.t1.pop(b, None)
        self.arc.t2.pop(b, None)

    def clear(self) -> None:
        self.arc = ARCCachePolicy(self.arc.c)


class PhaseTier(_Tier):
    def __init__(self, cap: int, mode: str, clock_base_s: float, policy_kwargs: dict[str, Any] | None = None) -> None:
        self.cap = cap
        self.base = clock_base_s
        self.pol = PhaseAwareCachePolicy(mode=mode, **(policy_kwargs or {}))
        self.table: dict[str, dict[str, Any]] = {}
        self.meta: dict[str, Any] = {}

    def __contains__(self, b: str) -> bool:
        return b in self.pol

    def store(self, b: str, op: Op) -> list[str]:
        self.pol.put(b, agent_id=op.agent or None)
        if len(self.pol) > self.cap:
            return [str(v) for v in self.pol.evict(len(self.pol) - self.cap, now=op.t + self.base)]
        return []

    def touch(self, b: str, op: Op) -> None:
        self.pol.touch(b, agent_id=op.agent or None)

    def remove(self, b: str) -> None:
        self.pol.remove(b)

    def clear(self) -> None:
        for k in list(self.pol._lru):
            self.pol.remove(k)

    def phase(self, op: Op) -> None:
        for aid, ent in (op.agents or {}).items():
            if ent is None:
                self.table.pop(aid, None)
            else:
                ent = dict(ent)
                if "ts" in ent:
                    ent["ts"] = float(ent["ts"]) + self.base
                self.table[aid] = ent
        self.meta.update(op.meta or {})
        self.pol.set_phases_direct(
            {a: dict(e) for a, e in self.table.items()},
            queue_wait_ewma_s=self.meta.get("queue_wait_ewma_s"),
            tool_dur_ewma_s=self.meta.get("tool_dur_ewma_s"),
            priority_enabled=self.meta.get("priority_enabled"),
            now=op.t + self.base,
        )


@dataclass
class ReplayResult:
    policy: str
    capacity: int
    refs: int = 0
    hits: int = 0
    misses: int = 0
    cold: int = 0
    evictions: list[str] = field(default_factory=list)

    @property
    def miss_ratio(self) -> float:
        return self.misses / self.refs if self.refs else 0.0


def _cold_flags(ops: list[Op]) -> list[bool]:
    seen: set[str] = set()
    out = []
    for op in ops:
        cold = False
        if op.kind == "demand":
            cold = op.block not in seen
            seen.add(op.block)
        elif op.kind == "store":
            seen.add(op.block)
        out.append(cold)
    return out


def replay_online(seg: Segment, policy: str, capacity: int | None = None, *,
                  touch_on_hit: bool | None = None, clock_base_s: float = DEFAULT_CLOCK_BASE_S,
                  policy_kwargs: dict[str, Any] | None = None) -> ReplayResult:
    cap = seg.capacity if capacity is None else int(capacity)
    if cap < 1:
        raise ValueError("capacity must be at least 1 block")
    touch = (seg.source != "kv_sim") if touch_on_hit is None else touch_on_hit
    if policy == "lru":
        tier: _Tier = LRUTier(cap)
    elif policy == "arc":
        tier = ARCTier(cap)
    elif policy in VALID_MODES:
        tier = PhaseTier(cap, policy, clock_base_s, policy_kwargs)
    else:
        raise ValueError(f"unknown policy {policy!r}")
    res = ReplayResult(policy, cap)
    cold = _cold_flags(seg.ops)
    for i, op in enumerate(seg.ops):
        if op.kind == "store":
            res.evictions.extend(tier.store(op.block, op))
        elif op.kind == "demand":
            res.refs += 1
            if op.block in tier:
                res.hits += 1
                if op.take:
                    tier.remove(op.block)
                elif touch:
                    tier.touch(op.block, op)
            else:
                res.misses += 1
                res.cold += int(cold[i])
                if not op.take:
                    res.evictions.extend(tier.store(op.block, op))
        elif op.kind == "remove":
            tier.remove(op.block)
        elif op.kind == "clear":
            tier.clear()
        elif op.kind == "phase":
            tier.phase(op)
        elif op.kind == "retain":
            raise ValueError(
                "this stream has retain lines; the online replays do not model retained chunks"
            )
    return res


def _next_needs(ops: list[Op]) -> list[float]:
    """next[i]: index of the next demand of ops[i].block after i, or INF if the
    block's next operation is a store or a remove (or a clear comes first)."""
    n = len(ops)
    next_need = [INF] * n
    nxt: dict[str, float] = {}
    next_clear = INF
    for i in range(n - 1, -1, -1):
        op = ops[i]
        if op.kind == "clear":
            next_clear = i
            nxt.clear()
            continue
        if op.kind == "retain":
            continue
        v = nxt.get(op.block, INF)
        next_need[i] = v if v < next_clear else INF
        if op.kind == "demand":
            nxt[op.block] = i
        else:  # store or remove: holding the block before it gains nothing
            nxt[op.block] = INF
    return next_need


def replay_reference(seg: Segment, capacity: int | None = None) -> ReplayResult:
    """MIN under vLLM's walk rule: blocks that are not retained go first
    (see the module docstring). Equal to `replay_min` in misses on a stream
    with no retain operation."""
    cap = seg.capacity if capacity is None else int(capacity)
    if cap < 1:
        raise ValueError("capacity must be at least 1 block")
    ops = [op for op in seg.ops if op.kind != "phase"]
    next_need = _next_needs(ops)
    cold = _cold_flags(ops)
    held: dict[str, float] = {}  # block -> next demand index
    retained: set[str] = set()  # by block id, resident or not, as a vLLM lease
    # One lazy heap per class: [not retained, retained], entries (-next, block).
    heaps: tuple[list[tuple[float, str]], list[tuple[float, str]]] = ([], [])
    res = ReplayResult("reference", cap)

    def push(b: str) -> None:
        heapq.heappush(heaps[b in retained], (-held[b], b))

    def put(b: str, need: float) -> None:
        held[b] = need
        push(b)
        while len(held) > cap:
            for cls in (0, 1):
                heap = heaps[cls]
                victim = None
                while heap:
                    negn, vb = heapq.heappop(heap)
                    if held.get(vb) == -negn and (vb in retained) == bool(cls):
                        victim = vb
                        break
                if victim is not None:
                    del held[victim]
                    res.evictions.append(victim)
                    break

    for i, op in enumerate(ops):
        if op.kind == "clear":
            # vLLM's reset drops the leases with the chunks (cpu/retention.py:163).
            held.clear()
            retained.clear()
            heaps[0].clear()
            heaps[1].clear()
        elif op.kind == "retain":
            if op.on:
                retained.add(op.block)
            else:
                retained.discard(op.block)
            if op.block in held:
                push(op.block)
        elif op.kind == "remove":
            held.pop(op.block, None)
        elif op.kind == "store":
            put(op.block, next_need[i])
        elif op.kind == "demand":
            res.refs += 1
            if op.block in held:
                res.hits += 1
                if op.take:
                    del held[op.block]
                else:
                    held[op.block] = next_need[i]
                    push(op.block)
            else:
                res.misses += 1
                res.cold += int(cold[i])
                if not op.take:
                    put(op.block, next_need[i])
    return res


def replay_min(seg: Segment, capacity: int | None = None) -> ReplayResult:
    """Belady's MIN on the segment's operations (see the module docstring)."""
    cap = seg.capacity if capacity is None else int(capacity)
    if cap < 1:
        raise ValueError("capacity must be at least 1 block")
    ops = [op for op in seg.ops if op.kind not in ("phase", "retain")]
    n = len(ops)
    # next_need[i]: index of the next demand of ops[i].block after i, or INF if the
    # block's next operation is a store or a remove (or a clear comes first).
    next_need = [INF] * n
    nxt: dict[str, float] = {}
    next_clear = INF
    for i in range(n - 1, -1, -1):
        op = ops[i]
        if op.kind == "clear":
            next_clear = i
            nxt.clear()
            continue
        v = nxt.get(op.block, INF)
        next_need[i] = v if v < next_clear else INF
        if op.kind == "demand":
            nxt[op.block] = i
        else:  # store or remove: holding the block before it gains nothing
            nxt[op.block] = INF
    cold = _cold_flags(ops)
    held: dict[str, float] = {}  # block -> next demand index
    heap: list[tuple[float, str]] = []  # (-next, block), lazy
    res = ReplayResult("min", cap)

    def put(b: str, need: float) -> None:
        held[b] = need
        heapq.heappush(heap, (-need, b))
        while len(held) > cap:
            negn, vb = heapq.heappop(heap)
            if held.get(vb) == -negn:
                del held[vb]
                res.evictions.append(vb)

    for i, op in enumerate(ops):
        if op.kind == "clear":
            held.clear()
            heap.clear()
        elif op.kind == "remove":
            held.pop(op.block, None)
        elif op.kind == "store":
            put(op.block, next_need[i])
        elif op.kind == "demand":
            res.refs += 1
            if op.block in held:
                res.hits += 1
                if op.take:
                    del held[op.block]
                else:
                    held[op.block] = next_need[i]
                    heapq.heappush(heap, (-next_need[i], op.block))
            else:
                res.misses += 1
                res.cold += int(cold[i])
                if not op.take and next_need[i] < INF:
                    put(op.block, next_need[i])
    return res


def gap_to_reference(misses: int, reference_misses: int, block_tokens: int | None,
                     block_bytes: int | None) -> dict[str, Any]:
    """A level's distance from the reference on one stream, in blocks, in
    tokens and in bytes. The last two are None when the size is not known."""
    gap = int(misses) - int(reference_misses)
    return {
        "reference_misses": int(reference_misses),
        "gap_blocks": gap,
        "gap_tokens": gap * int(block_tokens) if block_tokens else None,
        "gap_bytes": gap * int(block_bytes) if block_bytes else None,
    }


def summarize(seg: Segment, policies: Iterable[str], capacity: int | None = None,
              block_tokens: int | None = None, **kw: Any) -> list[dict[str, Any]]:
    """`block_tokens`: tokens in one block, from the run script (the log
    does not carry it); the gap in tokens is None without it."""
    mn = replay_min(seg, capacity)
    ref = replay_reference(seg, capacity)
    rows = []
    results = {"min": mn}
    for p in policies:
        if p != "min":
            results[p] = replay_online(seg, p, capacity, **kw)
    lru = results.get("lru")
    for p, r in results.items():
        row = {
            "policy": p,
            # Which run's stream these counts are for, and their unit. MIN is
            # the least block-miss count for this stream only.
            "stream": seg.stream,
            "unit": "block_misses",
            "sizes": seg.sizes,
            "block_bytes": seg.block_bytes,
            "capacity_blocks": r.capacity,
            "refs": r.refs,
            "hits": r.hits,
            "misses": r.misses,
            "miss_ratio": round(r.miss_ratio, 6),
            "cold": r.cold,
            "capacity_misses": mn.misses - mn.cold,
            "replacement_misses": r.misses - mn.misses,
            **gap_to_reference(r.misses, ref.misses, block_tokens, seg.block_bytes),
        }
        if lru is not None and p not in ("lru", "min"):
            gap = lru.misses - mn.misses
            row["lru_gap_closed"] = round((lru.misses - r.misses) / gap, 6) if gap else None
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", help="main access log; the sidecar <log>.aux.jsonl must be next to it")
    ap.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    ap.add_argument("--capacity", type=int, default=None, help="blocks (default: the log's own)")
    ap.add_argument("--clock-base", type=float, default=DEFAULT_CLOCK_BASE_S)
    ap.add_argument("--allow-mixed-sizes", action="store_true",
                    help="warn, and do not stop, when a segment's block sizes differ")
    ap.add_argument("--block-tokens", type=int, default=None,
                    help="tokens in one block, for the gap to the reference in tokens")
    args = ap.parse_args(argv)
    try:
        segs = load_log(args.log, allow_mixed_sizes=args.allow_mixed_sizes)
    except SidecarMissing as exc:
        print(f"kv_replay: {exc}", file=sys.stderr)
        return 2
    except MixedBlockSizes as exc:
        print(f"kv_replay: {exc}", file=sys.stderr)
        return 3
    for k, seg in enumerate(segs):
        if seg.sizes == "unknown":
            print(f"kv_replay: segment {k}: block sizes are not known; counts are in blocks only",
                  file=sys.stderr)
        for row in summarize(seg, args.policies.split(","), args.capacity,
                             block_tokens=args.block_tokens, clock_base_s=args.clock_base):
            row = {"segment": k, "source": seg.source, "live_policy": seg.aux_head.get("policy", ""),
                   "live_hits": seg.live_hits, "live_misses": seg.live_misses, **row}
            print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
