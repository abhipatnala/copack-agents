"""Block access log for the CPU KV tier.

The log records what happens to blocks in the CPU tier, which is the tier
the eviction policy controls. `benchmarks/kv_replay.py` reads it to compute
miss ratios for Belady's MIN and for the other policies on the same stream.

The hook is off unless the environment variable ``COPACK_ACCESS_LOG`` holds a
file path (or a caller passes a path). With the hook off, no file is opened
and no code path of the policy changes.

Main file: one JSON object per line with exactly seven keys.

    t      seconds since the hook opened the file (time.monotonic difference)
    req    request id, or ""
    agent  agent id the policy tags the block with, or ""
    block  block id; equal strings mean the same block within one file
    tier   where the block was before the event: gpu, cpu, nvme or none
    ev     insert | hit | evict | reload
    bytes  size of the block, or 0 if not known

The first line of a segment is a start line (``ev`` = ``start``) with the
schema, the source, the capacity in blocks and the block size. The file is
opened in append mode and is line-buffered, so one file can hold more than
one segment.

Sidecar file ``<main file>.aux.jsonl``: lines that the main file has no
event for. Only the replay tool reads it. It is written whenever the main
file is written. Each line has ``t``, ``ev`` and ``after``: the number of
main-file lines of this segment written before it (the start line is line
1), so the two files merge into one exact order.

    start   first line of a segment: schema, source, policy, and `bytes`:
            "fixed" (every main line carries the one block size) or
            "per_line_0_is_unknown" (the vLLM hook: a line carries the chunk's
            size when the hook can read it, and 0 when the size is not known)
    remove  a block left the tier and was not a victim (the simulator moves
            a block to the GPU tier on a CPU hit; vLLM calls remove())
    store   the main-file line just before it is a ``reload`` that was a
            store from the GPU tier and not a request. The main file must
            write an insert after an evict as ``reload``; the simulator
            knows when such an insert was not a miss, and says so here.
    clear   every block left the tier
    phase   the agent phase entries that changed (``agents``; null means
            the agent left the table) and the table-wide values that changed
            (``meta``), as the policy saw them. ``ts`` is on the same clock
            as ``t``, so it can be negative.

Both files hold agent ids, block ids and request ids only. Each distinct
id is checked once against the leak rule (`leak_check.py`). An agent id or a
block id that matches a deny pattern raises ValueError and nothing is
written. A request id that matches is written as "" (the contract allows an
empty request id), because server request ids are random and a random id
can look like an account number.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Hashable

from copack_agents.telemetry.leak_check import find_leak, load_leak_patterns

ACCESS_LOG_ENV = "COPACK_ACCESS_LOG"
ACCESS_LOG_SCHEMA = "copack-access-log/1"
ACCESS_AUX_SCHEMA = "copack-access-aux/1"
AUX_SUFFIX = ".aux.jsonl"

_PHASE_KEYS = (
    "phase",
    "ts",
    "expected_tool_s",
    "est_prefill_toks",
    "eta_s",
    "eta_is_deadline",
    "queue_wait_s",
)


def block_id_for_key(key: Hashable) -> str:
    """Stable 16-hex id for a vLLM block key (the key itself is not written)."""
    return hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:16]


def access_log_path_from_env() -> str | None:
    path = os.environ.get(ACCESS_LOG_ENV, "").strip()
    return path or None


class BlockAccessLog:
    """Append-only writer for one segment of the block access log."""

    def __init__(
        self,
        path: str | Path,
        source: str,
        capacity_blocks: int,
        block_bytes: int = 0,
        policy: str = "",
    ) -> None:
        if source not in ("vllm", "kv_sim"):
            raise ValueError(f"source must be 'vllm' or 'kv_sim', got {source!r}")
        self.path = Path(path)
        self.aux_path = Path(str(path) + AUX_SUFFIX)
        self._lock = threading.Lock()
        self._evicted: set[str] = set()
        self._last_t = 0.0
        self._last_phase: dict[str, dict[str, Any]] = {}
        self._last_meta: dict[str, Any] = {}
        self._block_bytes = int(block_bytes)
        self._leak_patterns = load_leak_patterns()
        self._safe_ids: set[str] = {""}
        self._blanked_req_ids = 0
        self._id_ok(policy, "policy")
        self._f = open(self.path, "a", buffering=1, encoding="utf-8")
        self._aux = open(self.aux_path, "a", buffering=1, encoding="utf-8")
        self._t0 = time.monotonic()
        start_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        head = {
            "t": 0.0,
            "req": "",
            "agent": "",
            "block": "",
            "tier": "none",
            "ev": "start",
            "bytes": 0,
            "schema": ACCESS_LOG_SCHEMA,
            "start_utc": start_utc,
            "source": source,
            "tier_logged": "cpu",
            "capacity_blocks": int(capacity_blocks),
            "block_bytes": self._block_bytes,
        }
        self._f.write(json.dumps(head) + "\n")
        self._n_main = 1  # main-file lines of this segment so far
        aux_head = {
            "t": 0.0,
            "ev": "start",
            "after": 1,
            "schema": ACCESS_AUX_SCHEMA,
            "start_utc": start_utc,
            "source": source,
            "policy": policy,
            # How to read the main file's `bytes`: one fixed block size, or a
            # size per line where 0 means that the hook could not know it.
            "bytes": "fixed" if self._block_bytes > 0 else "per_line_0_is_unknown",
        }
        self._aux.write(json.dumps(aux_head) + "\n")

    @classmethod
    def from_env(
        cls, source: str, capacity_blocks: int, block_bytes: int = 0, policy: str = ""
    ) -> "BlockAccessLog | None":
        """Return a log when COPACK_ACCESS_LOG is set, else None (hook off)."""
        path = access_log_path_from_env()
        if path is None:
            return None
        return cls(path, source, capacity_blocks, block_bytes=block_bytes, policy=policy)

    # --- leak rule -----------------------------------------------------------

    def _id_ok(self, value: str, what: str) -> str:
        """Return `value` if it passes the leak rule; raise if it does not."""
        if value in self._safe_ids:
            return value
        hit = find_leak(value, self._leak_patterns)
        if hit is not None:
            raise ValueError(f"access log: {what} matches the leak pattern {hit}; nothing was written")
        if len(self._safe_ids) < 1_000_000:
            self._safe_ids.add(value)
        return value

    def _req_ok(self, req: str) -> str:
        if not req or req in self._safe_ids:
            return req
        if find_leak(req, self._leak_patterns) is not None:
            self._blanked_req_ids += 1
            return ""
        return req

    # --- clock ---------------------------------------------------------------

    def _rel(self, now: float | None) -> float:
        """Log time for a time.monotonic() value. Never goes backwards."""
        t = (time.monotonic() if now is None else now) - self._t0
        if t < self._last_t:
            t = self._last_t
        self._last_t = t
        return t

    # --- main file -----------------------------------------------------------

    def _write(
        self, ev: str, block: str, tier: str, agent: str, req: str, nbytes: int | None, now: float | None
    ) -> None:
        self._id_ok(agent or "", "agent id")
        self._id_ok(block, "block id")
        line = {
            "t": self._rel(now),
            "req": self._req_ok(req or ""),
            "agent": agent or "",
            "block": block,
            "tier": tier,
            "ev": ev,
            "bytes": self._block_bytes if nbytes is None else int(nbytes),
        }
        self._f.write(json.dumps(line) + "\n")
        self._n_main += 1

    def _write_aux(self, ev: str, now: float | None, **fields: Any) -> None:
        line = {"t": self._rel(now), "ev": ev, "after": self._n_main, **fields}
        self._aux.write(json.dumps(line) + "\n")

    def insert(
        self,
        block: str,
        agent: str | None = "",
        req: str = "",
        tier: str = "gpu",
        nbytes: int | None = None,
        now: float | None = None,
        store: bool = False,
    ) -> None:
        """The block enters the tier. An id that was evicted before is a reload.

        `store`: the caller knows that the block comes from the GPU tier and
        not from a request that missed. If the line must still be written as
        a reload, the sidecar gets a `store` line that says so.
        """
        with self._lock:
            if block in self._evicted:
                self._evicted.discard(block)
                self._write("reload", block, "nvme", agent or "", req, nbytes, now)
                if store:
                    self._write_aux("store", now, block=block)
            else:
                self._write("insert", block, tier, agent or "", req, nbytes, now)

    def hit(
        self,
        block: str,
        agent: str | None = "",
        req: str = "",
        tier: str = "cpu",
        nbytes: int | None = None,
        now: float | None = None,
    ) -> None:
        with self._lock:
            self._write("hit", block, tier, agent or "", req, nbytes, now)

    def evict(
        self,
        block: str,
        agent: str | None = "",
        req: str = "",
        nbytes: int | None = None,
        now: float | None = None,
    ) -> None:
        with self._lock:
            self._evicted.add(block)
            self._write("evict", block, "cpu", agent or "", req, nbytes, now)

    def reload(
        self,
        block: str,
        agent: str | None = "",
        req: str = "",
        nbytes: int | None = None,
        now: float | None = None,
    ) -> None:
        """A request found the block on NVMe after an evict (a live miss)."""
        with self._lock:
            self._evicted.discard(block)
            self._write("reload", block, "nvme", agent or "", req, nbytes, now)

    # --- sidecar -------------------------------------------------------------

    def remove(self, block: str, now: float | None = None) -> None:
        """The block left the tier and was not a victim."""
        with self._lock:
            self._id_ok(block, "block id")
            self._write_aux("remove", now, block=block)

    def clear(self, now: float | None = None) -> None:
        with self._lock:
            self._evicted.clear()
            self._write_aux("clear", now)

    def phases(
        self,
        agents: dict[str, dict[str, Any]],
        queue_wait_ewma_s: float | None = None,
        tool_dur_ewma_s: float | None = None,
        priority_enabled: bool | None = None,
        now: float | None = None,
        full_table: bool = True,
    ) -> None:
        """Write the phase entries that changed since the last call.

        `agents` maps an agent id to a dict with the keys of `_PHASE_KEYS`
        (missing keys are left out). With `full_table`, an agent that is no
        longer in `agents` is written with the value null.
        """
        with self._lock:
            changed: dict[str, Any] = {}
            seen: set[str] = set()
            for aid, val in agents.items():
                if aid == "_meta" or not isinstance(val, dict):
                    continue
                seen.add(aid)
                self._id_ok(aid, "agent id")
                ent: dict[str, Any] = {}
                for k in _PHASE_KEYS:
                    if val.get(k) is None:
                        continue
                    ent[k] = (float(val[k]) - self._t0) if k == "ts" else val[k]
                if self._last_phase.get(aid) != ent:
                    self._last_phase[aid] = ent
                    changed[aid] = ent
            if full_table:
                for aid in [a for a in self._last_phase if a not in seen]:
                    del self._last_phase[aid]
                    changed[aid] = None
            meta: dict[str, Any] = {}
            for k, v in (
                ("queue_wait_ewma_s", queue_wait_ewma_s),
                ("tool_dur_ewma_s", tool_dur_ewma_s),
                ("priority_enabled", priority_enabled),
            ):
                if v is not None and self._last_meta.get(k) != v:
                    self._last_meta[k] = v
                    meta[k] = v
            if not changed and not meta:
                return
            self._write_aux("phase", now, agents=changed, meta=meta)

    def close(self) -> None:
        with self._lock:
            for f in (self._f, self._aux):
                try:
                    f.close()
                except OSError:
                    pass
