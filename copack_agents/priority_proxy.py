"""Priority helper (a deadline with a capped size term, a warm-cache bonus and a
deferral credit) and HMAC-SHA256 cache_salt registry for vLLM 0.35.0.

Key lessons from evaluation built in:
  1. Never throttle external concurrency to max_inflight=1 (starves continuous
     batching by 28-37%). Dispatch directly to vLLM's native
     --scheduling-policy priority queue instead.
  2. vLLM 0.35.0's built-in priority scheduler lacks aging (raising heavy-agent
     max latency by +52.4% on 7B). This helper stamps each request with an
     arrival-anchored deadline instead, so a later short turn can overtake an
     earlier long one only within a bounded window (see the class docstring).
  3. Always overwrite caller-supplied cache_salt with proxy-authenticated
     HMAC-SHA256(secret, agent_id) to block cross-agent prefix probing.

Scheduler keys (`sched_key`). The default, `deadline`, is the key described
above. Four more keys exist only as baselines for a comparison run. Each is a
stamp-time form of its rule: the helper computes one integer when the request
is sent and never changes it, vLLM serves by (integer, arrival), and nothing
is preempted. The helper sees no engine-side counter, only what the client
reports.

  srpf      Shortest prompt first. The integer is the number of new prompt
            tokens. Arrival time does not count, so a long prompt can wait
            without limit.
  aging     The static aging key of Liu et al. (arXiv 2606.09061, Eq. 4) with
            alpha = 1 per ms and |beta| = srpf_ms_per_1k_toks / 1000 ms per
            token: arrival time in ms plus the weighted new prompt tokens. No
            cap, no warm bonus, no wait credit. It uses the whole new prompt,
            not the remaining prefill, and is not updated per chunk.
  attained  Program-level attained service, after PLAS of Autellix (arXiv
            2502.13965): the integer is the service time in ms that the client
            reported for the agent's earlier requests (`observe_service`).
            The queues, the quanta, the preemption and the promotion rule of
            that system are not in it.
  vtc       The agent's token counter, after VTC (Sheng et al., OSDI '24):
            input tokens count at the stamp and output tokens at the finish
            report, and the integer is the counter before the request's own
            tokens. An agent that comes back with no request outstanding is
            lifted to the smallest counter of the agents that have one, or, if
            none has one, to the counter of the agent that finished last. The
            helper cannot tell a waiting request from a running one, so
            "outstanding" stands for VTC's "in the queue". The counter is read
            once per request, not at each engine step, so VTC's bound on the
            service difference does not carry over.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import atomic_write_json
from .phase_shm import PhaseMapSHM
from .vllm_phase_policy import PHASE_ACTING, PHASE_IDLE, PHASE_THINKING

DEFAULT_SCHED_KEY = "deadline"
# Key name (as a run script passes it) -> the token of the results row's `sched`
# column. `deadline` keeps the token it has always had.
_SCHED_TOKENS = {"deadline": "vft", "srpf": "srpf", "aging": "aging", "attained": "attained", "vtc": "vtc"}
SCHED_KEYS = tuple(_SCHED_TOKENS)


def check_sched_key(name: Any) -> str:
    """Return the `sched` row token of a key name, or raise ValueError.

    A run script calls this (or `python3 -m copack_agents.priority_proxy
    --check-key NAME`, exit code 2 on an unknown name) before it starts a
    server, so that no cell runs under a key that does not exist.
    """
    if not isinstance(name, str) or name not in _SCHED_TOKENS:
        raise ValueError(f"unknown scheduler key {name!r}; the keys are: {', '.join(SCHED_KEYS)}")
    return _SCHED_TOKENS[name]


class CacheSaltRegistry:
    """Derives 128-bit per-agent HMAC-SHA256 cache_salt tokens."""

    def __init__(self, master_secret: bytes | None = None) -> None:
        self._secret = master_secret if master_secret is not None else secrets.token_bytes(32)
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def derive(self, verified_agent_id: str) -> str:
        if not verified_agent_id:
            raise ValueError("verified_agent_id must be non-empty")
        with self._lock:
            salt = self._cache.get(verified_agent_id)
            if salt is None:
                mac = hmac.new(
                    self._secret,
                    verified_agent_id.encode("utf-8"),
                    hashlib.sha256,
                ).digest()
                salt = mac[:16].hex()  # 128-bit hex token
                self._cache[verified_agent_id] = salt
            return salt

    def derive_scoped(
        self,
        verified_agent_id: str,
        repo_name: str | None = None,
        scope: str = "agent",
    ) -> str:
        """Derive salt either per-agent (strict multi-tenant) or per-repo (shared base prefix)."""
        if scope == "repo" and repo_name:
            return self.derive(f"repo:{repo_name}")
        return self.derive(verified_agent_id)

    def inject_into_request(
        self,
        verified_agent_id: str,
        payload: dict[str, Any],
        shared_prefix_exempt: bool = False,
    ) -> dict[str, Any]:
        """Overwrite any caller-supplied cache_salt to prevent cross-agent side channels."""
        out = dict(payload)
        if shared_prefix_exempt:
            out.pop("cache_salt", None)
        else:
            out["cache_salt"] = self.derive(verified_agent_id)
        return out


@dataclass
class AgentRequestHistory:
    last_submit_ts: float = 0.0
    last_complete_ts: float = 0.0
    tool_dur_ewma_s: float = 3.0
    consecutive_deferrals: int = 0
    total_wait_s: float = 0.0


@dataclass
class PrioritySchedulerHelper:
    """Computes a deadline with a capped size term, as a vLLM priority integer.

    vLLM's native `--scheduling-policy priority` stores a static integer priority
    (smaller = scheduled earlier) and never re-ages waiting requests inside its
    queue. A static size-first key can therefore keep pushing a long Turn-0
    request back while short turns keep arriving.

    The key is the request's arrival time plus a size term capped at
    `max_srpf_slack_ms`, minus two bonuses, in ms since the helper was created
    (earliest deadline first; the clock is the wall clock, not a fair-queueing
    virtual clock, and no per-agent service is counted):
      priority = int(elapsed_ms + min(max_srpf_slack_ms, (new_toks/1000)*srpf_ms)
                     - cache_affinity_bonus_ms * warm_in_cpu_kv
                     - min(max_aging_boost_ms, wait_s*aging_ms + deferrals*def_ms))

    Bound: with the defaults, a request stamped more than
    (max_srpf_slack_ms + cache_affinity_bonus_ms + max_aging_boost_ms) = 50 s
    after another can never get a smaller integer, so it cannot be ordered
    ahead of it. This holds if every request is stamped by this one helper,
    the clock is monotonic, no request is resubmitted, and vLLM serves by
    (priority, arrival). A later request can overtake within that window, and
    the wait of a request still grows with the backlog ahead of it.
    """

    srpf_ms_per_1k_toks: float = 2000.0
    max_srpf_slack_ms: float = 20000.0
    cache_affinity_bonus_ms: float = 5000.0
    aging_ms_per_sec: float = 1000.0
    deferral_bonus_ms: float = 2000.0
    max_aging_boost_ms: float = 25000.0
    ewma_alpha: float = 0.30
    phase_map_path: Path | None = None
    phase_map_mode: int = 0o600
    phase_shm: PhaseMapSHM | None = None
    priority_enabled: bool = True
    # One of SCHED_KEYS (see the module docstring). Every key but the default
    # is a baseline for a comparison run.
    sched_key: str = DEFAULT_SCHED_KEY
    vtc_input_weight: float = 1.0
    vtc_output_weight: float = 2.0

    _epoch_ts: float = field(default_factory=time.monotonic, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _history: dict[str, AgentRequestHistory] = field(default_factory=dict, init=False, repr=False)
    _phases: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)
    _queue_wait_ewma_s: float = field(default=1.0, init=False)
    _tool_dur_ewma_s: float = field(default=3.0, init=False)
    _inflight_count: int = field(default=0, init=False)
    _stamps: int = field(default=0, init=False, repr=False)
    _service_reports: int = field(default=0, init=False, repr=False)
    _attained_ms: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _vtc_counter: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _vtc_outstanding: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _vtc_last_left: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        check_sched_key(self.sched_key)

    def compute_priority(
        self,
        agent_id: str,
        new_prefill_tokens: int,
        warm_in_cpu_kv: bool = False,
        wait_elapsed_s: float = 0.0,
        now_ts: float | None = None,
        *,
        publish_deadline: bool = False,
    ) -> int:
        """Return the request's deadline in ms since the helper epoch, as a
        vLLM priority integer (smaller is served first).

        With `publish_deadline`, and if the agent has a phase record, the
        helper also writes the agent's record and slot again with the same
        phase, ts, prefill estimate and tool time, and with
        eta_s = epoch + priority / 1000 - ts and eta_is_deadline = True.
        The return value does not change.

        Call it once per request: the `vtc` key counts the request's tokens
        at the call, and `sched_row` reports the number of calls. Under a key
        other than `deadline` the integer is that key's value (module
        docstring), the warm flag and the wait are not used, and nothing is
        published, because the integer is not a deadline.
        """
        now = time.monotonic() if now_ts is None else now_ts
        with self._lock:
            self._stamps += 1
            if self.sched_key != DEFAULT_SCHED_KEY:
                return self._baseline_key_locked(agent_id, max(0, new_prefill_tokens), now)
            hist = self._history.setdefault(agent_id, AgentRequestHistory())
            # Arrival time on the monotonic wall clock (ms since helper startup)
            elapsed_ms = max(0.0, (now - self._epoch_ts) * 1000.0)
            # Capped size term (a shorter new prefill gets an earlier deadline)
            srpf_slack = min(
                self.max_srpf_slack_ms,
                (max(0, new_prefill_tokens) / 1000.0) * self.srpf_ms_per_1k_toks,
            )
            score = elapsed_ms + srpf_slack
            # Cache affinity bonus (serve warm multi-turn sessions before CPU KV evicts)
            if warm_in_cpu_kv:
                score -= self.cache_affinity_bonus_ms
            # Extra credit for prior-turn deferrals / explicit client wait
            aging = min(
                self.max_aging_boost_ms,
                max(0.0, wait_elapsed_s) * self.aging_ms_per_sec
                + hist.consecutive_deferrals * self.deferral_bonus_ms,
            )
            score -= aging
            pri = int(round(score))
            if publish_deadline:
                self._publish_deadline_locked(agent_id, pri)
            return pri

    def _baseline_key_locked(self, agent_id: str, toks: int, now: float) -> int:
        key = self.sched_key
        if key == "srpf":
            return int(toks)
        if key == "aging":
            elapsed_ms = max(0.0, (now - self._epoch_ts) * 1000.0)
            return int(round(elapsed_ms + (toks / 1000.0) * self.srpf_ms_per_1k_toks))
        if key == "attained":
            return int(round(self._attained_ms.get(agent_id, 0.0)))
        # vtc
        counter = self._vtc_counter.get(agent_id, 0.0)
        if agent_id not in self._vtc_outstanding:
            if self._vtc_outstanding:
                counter = max(counter, min(self._vtc_counter.get(a, 0.0) for a in self._vtc_outstanding))
            elif self._vtc_last_left is not None:
                counter = max(counter, self._vtc_counter.get(self._vtc_last_left, 0.0))
        self._vtc_counter[agent_id] = counter + self.vtc_input_weight * toks
        self._vtc_outstanding[agent_id] = self._vtc_outstanding.get(agent_id, 0) + 1
        return int(round(counter))

    def observe_service(self, agent_id: str, service_s: float, output_tokens: int = 0) -> None:
        """Report one finished request of the agent: its service time, as the
        client measured it, and its output tokens. The `attained` and `vtc`
        keys read these sums; the other keys do not."""
        with self._lock:
            self._service_reports += 1
            self._attained_ms[agent_id] = (
                self._attained_ms.get(agent_id, 0.0) + max(0.0, service_s) * 1000.0
            )
            self._vtc_counter[agent_id] = (
                self._vtc_counter.get(agent_id, 0.0) + self.vtc_output_weight * max(0, output_tokens)
            )
            left = self._vtc_outstanding.get(agent_id, 0) - 1
            if left > 0:
                self._vtc_outstanding[agent_id] = left
            else:
                self._vtc_outstanding.pop(agent_id, None)
            self._vtc_last_left = agent_id

    def sched_row(self) -> dict[str, Any]:
        """What a results row says about the key that ran: the token of the
        `sched` column (`fcfs` if this helper stamps nothing), the number of
        stamps, which must equal the number of requests, and the number of
        finish reports, which must not be 0 for `attained` or `vtc`."""
        with self._lock:
            return {
                "sched": _SCHED_TOKENS[self.sched_key] if self.priority_enabled else "fcfs",
                "sched_stamps": self._stamps,
                "sched_service_reports": self._service_reports,
            }

    def _publish_deadline_locked(self, agent_id: str, priority: int) -> None:
        rec = self._phases.get(agent_id)
        if rec is None:
            return
        ts = float(rec["ts"])
        eta = self._epoch_ts + priority / 1000.0 - ts
        rec = dict(rec)
        rec["eta_s"] = eta
        rec["eta_is_deadline"] = True
        self._phases[agent_id] = rec
        if self.phase_shm is not None:
            self.phase_shm.set_agent(
                agent_id=agent_id,
                phase=rec["phase"],
                ts=ts,
                expected_tool_s=rec["expected_tool_s"],
                est_prefill_toks=int(rec["est_prefill_toks"]),
                eta_s=eta,
                queue_wait_ewma_s=self._queue_wait_ewma_s,
                tool_dur_ewma_s=self._tool_dur_ewma_s,
                priority_enabled=self.priority_enabled,
                eta_is_deadline=True,
            )
        elif self.phase_map_path is not None:
            self._flush_locked()

    def observe_ttft(self, agent_id: str, ttft_s: float) -> None:
        with self._lock:
            self._queue_wait_ewma_s = (
                self.ewma_alpha * max(0.02, ttft_s)
                + (1.0 - self.ewma_alpha) * self._queue_wait_ewma_s
            )
            hist = self._history.setdefault(agent_id, AgentRequestHistory())
            hist.last_complete_ts = time.monotonic()
            if ttft_s > max(2.0, self._queue_wait_ewma_s * 1.35):
                hist.consecutive_deferrals += 1
            else:
                hist.consecutive_deferrals = max(0, hist.consecutive_deferrals - 1)

    def observe_tool_duration(self, agent_id: str, dur_s: float) -> None:
        with self._lock:
            dur = max(0.05, dur_s)
            self._tool_dur_ewma_s = (
                self.ewma_alpha * dur + (1.0 - self.ewma_alpha) * self._tool_dur_ewma_s
            )
            hist = self._history.setdefault(agent_id, AgentRequestHistory())
            hist.tool_dur_ewma_s = (
                self.ewma_alpha * dur + (1.0 - self.ewma_alpha) * hist.tool_dur_ewma_s
            )

    def set_agent_phase(
        self,
        agent_id: str,
        phase: str,
        est_prefill_toks: int = 1024,
        expected_tool_s: float | None = None,
        eta_s: float | None = None,
        flush: bool = True,
        *,
        eta_is_deadline: bool = False,
    ) -> None:
        """Record the agent's phase. `eta_is_deadline` marks `eta_s` as the
        time from this record's ts to the request's deadline."""
        now = time.monotonic()
        with self._lock:
            hist = self._history.setdefault(agent_id, AgentRequestHistory())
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
                "eta_is_deadline": bool(eta_is_deadline and eta_s is not None),
            }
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
                    eta_is_deadline=eta_is_deadline,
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
            "agents": self._phases,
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


def _main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Check a scheduler key name before a server starts.")
    ap.add_argument("--check-key", required=True, metavar="NAME")
    args = ap.parse_args(argv)
    try:
        print(check_sched_key(args.check_key))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
