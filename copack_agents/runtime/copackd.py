"""Drop-in standalone OpenAI-compatible HTTP/SSE proxy & elastic memory daemon (`copackd`).

Production hardening features:
  - Multimodal-safe incremental prompt token estimation: strips raw base64 image/video
    data URLs (fixing 100-500x overestimate on screenshots and 64-tok underestimate on
    HTTP image/video URLs) and computes incremental delta tokens on warm sessions.
  - Structural prefix-hash warm detection: prevents rolling-screenshot GUI/VLM agents
    from being misclassified as warm KV cache hits.
  - True low-latency SSE streaming via `resp.read1(4096)` with `headers_sent` guard.
  - Safe `idle_close_ttl_s = 300.0` default with in-flight request protection (prevents
    zombie `PHASE_ACTING` accumulation and `PhaseMapSHM` overflow).
  - HTTP/1.1 `Transfer-Encoding: chunked` request body decoding, `max_body_bytes` cap
    (413 Payload Too Large), bounded worker thread pool, optional `control_token` /
    `admin_token` auth separation on `/v1/copack/*` & `/metrics`, standalone pacing
    metrics loop, and graceful handler drain before closing SHM on `stop()`.
"""

from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import hashlib
import hmac
import http.client
import json
import logging
import secrets
import socket
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from copack_agents.runtime.adapters import (
    KVBackendAdapter,
    SandboxMemoryDriver,
    create_backend_adapter,
    create_sandbox_driver,
    read_host_memory_pressure_score,
)
from copack_agents.ipc.budget_shm import BudgetSHM
from copack_agents.ipc.phase_shm import QOS_BATCH, QOS_HIGH, QOS_NORMAL, PhaseMapSHM
from copack_agents.memory.rebalancer import ElasticMemoryOrchestrator
from copack_agents.scheduling.priority_proxy import (
    CacheSaltRegistry,
    PrioritySchedulerHelper,
    QueuePacingGate,
    normalize_qos_class,
)
from copack_agents.scheduling.vllm_phase_policy import PHASE_ACTING, PHASE_CLOSED, PHASE_IDLE, PHASE_THINKING

log = logging.getLogger("copack_agents.copackd")


def _estimate_content_part_tokens(part: Any) -> int:
    """Estimate token weight of one OpenAI multimodal content part without counting base64 bytes."""
    if isinstance(part, str):
        return max(1, len(part) // 4)
    if not isinstance(part, dict):
        return max(1, len(str(part)) // 4)

    ptype = str(part.get("type", "")).lower()
    if ptype == "text":
        return len(str(part.get("text", ""))) // 4
    if ptype in ("image_url", "input_image", "image"):
        img = part.get("image_url")
        detail = ""
        if isinstance(img, dict):
            detail = str(img.get("detail", "")).lower()
        elif isinstance(part.get("detail"), str):
            detail = part["detail"].lower()
        if detail == "low":
            return 85
        if detail == "high":
            return 1024
        return 512
    if ptype in ("video_url", "video", "input_video"):
        frames = part.get("frames") or part.get("video")
        if isinstance(frames, list) and frames:
            return min(16384, len(frames) * 256)
        return 2048
    if ptype in ("input_audio", "audio", "audio_url"):
        return 512
    # Unknown structured part: avoid counting giant base64 strings
    text_val = part.get("text")
    if isinstance(text_val, str):
        return len(text_val) // 4
    return 64


def _estimate_prompt_tokens(payload: dict[str, Any]) -> int:
    """Multimodal-safe token estimator for OpenAI completions & chat/completions payloads."""
    toks = 0
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        toks += len(prompt) // 4
    elif isinstance(prompt, list):
        for item in prompt:
            if isinstance(item, int):
                toks += 1
            else:
                toks += _estimate_content_part_tokens(item)

    msgs = payload.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if not isinstance(m, dict):
                continue
            toks += 4  # role / message framing overhead
            c = m.get("content", "")
            if isinstance(c, str):
                toks += len(c) // 4
            elif isinstance(c, list):
                for part in c:
                    toks += _estimate_content_part_tokens(part)
    return max(64, toks)


def _fingerprint_part(part: Any) -> str:
    """Fast content fingerprint that stays O(1) on multi-MB base64 data URLs."""
    if isinstance(part, str):
        return f"s:{len(part)}:{part[:128]}:{part[-64:]}"
    if not isinstance(part, dict):
        s = str(part)
        return f"o:{len(s)}:{s[:64]}"
    ptype = str(part.get("type", "")).lower()
    if ptype == "text":
        t = str(part.get("text", ""))
        return f"t:{len(t)}:{t[:128]}:{t[-64:]}"
    if ptype in ("image_url", "input_image", "image"):
        img = part.get("image_url")
        url = img.get("url", "") if isinstance(img, dict) else str(img or part.get("image", ""))
        return f"img:{len(url)}:{url[:96]}:{url[-64:]}"
    if ptype in ("video_url", "video", "input_video"):
        vid = part.get("video_url")
        url = vid.get("url", "") if isinstance(vid, dict) else str(vid or "")
        return f"vid:{len(url)}:{url[:96]}:{url[-64:]}"
    return f"p:{ptype}:{len(str(part))}"


def _compute_prefix_fingerprint(payload: dict[str, Any]) -> str:
    """Fingerprint leading prompt/message prefix to detect true KV reuse vs rolling screenshots."""
    h = hashlib.sha256()
    msgs = payload.get("messages")
    if isinstance(msgs, list) and msgs:
        # Hash up to the first 2 messages (typically system prompt + initial context/image)
        for m in msgs[:2]:
            if not isinstance(m, dict):
                continue
            h.update(str(m.get("role", "")).encode("utf-8", errors="ignore"))
            h.update(b":")
            c = m.get("content", "")
            if isinstance(c, str):
                h.update(_fingerprint_part(c).encode("utf-8", errors="ignore"))
            elif isinstance(c, list):
                for part in c[:8]:
                    h.update(_fingerprint_part(part).encode("utf-8", errors="ignore"))
            h.update(b"\x00")
        return h.hexdigest()[:24]

    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        prefix = prompt[:512]
        h.update(prefix.encode("utf-8", errors="ignore"))
        return h.hexdigest()[:24]
    if isinstance(prompt, list) and prompt:
        h.update(str(prompt[:64]).encode("utf-8", errors="ignore"))
        return h.hexdigest()[:24]
    return ""


class _BoundedThreadPoolHTTPServer(HTTPServer):
    """High-backlog HTTPServer backed by a bounded ThreadPoolExecutor."""

    request_queue_size = 1024
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        max_workers: int = 256,
    ) -> None:
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(8, int(max_workers)),
            thread_name_prefix="copackd-worker",
        )
        self._active_lock = threading.Lock()
        self._active_cond = threading.Condition(self._active_lock)
        self._active_handlers = 0
        super().__init__(server_address, RequestHandlerClass)

    def process_request(self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any) -> None:
        with self._active_lock:
            self._active_handlers += 1
        try:
            self._pool.submit(self._handle_wrapped, request, client_address)
        except RuntimeError:
            with self._active_cond:
                self._active_handlers = max(0, self._active_handlers - 1)
                self._active_cond.notify_all()
            self.shutdown_request(request)

    def _handle_wrapped(self, request: Any, client_address: Any) -> None:
        try:
            self.finish_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)
            with self._active_cond:
                self._active_handlers = max(0, self._active_handlers - 1)
                if self._active_handlers == 0:
                    self._active_cond.notify_all()

    def drain_and_close(self, timeout_s: float = 3.0) -> None:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._active_cond:
            while self._active_handlers > 0:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._active_cond.wait(timeout=min(0.05, rem))
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.server_close()


class _PayloadTooLargeError(Exception):
    pass


class ToolConcurrencyGate:
    """QoS- and memory-pressure-aware admission gate for heavy agent tools (exec/browser/docker).

    Prevents parallel spawned subagents from launching simultaneous builds or headless
    browsers that swap-lock laptops or spike sandbox cgroup pressure, while reserving
    dedicated slots so interactive (`HIGH`) user tool calls never stall behind batch work.
    """

    def __init__(
        self,
        max_concurrent: int = 0,
        high_qos_reserve: int = 1,
        pressure_shed_threshold: float = 1.5,
        default_lease_ttl_s: float = 300.0,
    ) -> None:
        self.max_concurrent = max(0, int(max_concurrent))
        self.high_qos_reserve = max(0, int(high_qos_reserve))
        self.pressure_shed_threshold = max(0.1, float(pressure_shed_threshold))
        self.default_lease_ttl_s = max(5.0, float(default_lease_ttl_s))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._leases: dict[str, dict[str, Any]] = {}
        self._waiting = 0
        self._granted_total = 0
        self._rejected_total = 0
        self._wait_ms_total = 0.0

    @property
    def enabled(self) -> bool:
        return self.max_concurrent > 0

    def _reap_expired_locked(self, now: float) -> None:
        expired = [
            lid
            for lid, info in self._leases.items()
            if (now - float(info.get("acquired_at", now))) >= self.default_lease_ttl_s
        ]
        for lid in expired:
            self._leases.pop(lid, None)

    def _cap_for_locked(self, qos: str, host_pressure: float) -> int:
        if self.max_concurrent <= 0:
            return 10_000
        q = normalize_qos_class(qos)
        high_pressure = host_pressure >= self.pressure_shed_threshold
        critical_pressure = host_pressure >= 4.5
        if q == QOS_HIGH:
            if critical_pressure:
                return max(1, self.max_concurrent)
            return self.max_concurrent + self.high_qos_reserve
        if q == QOS_BATCH:
            if high_pressure:
                return 0
            return max(1, self.max_concurrent - 1) if self.max_concurrent > 1 else 1
        # NORMAL
        if critical_pressure:
            return 1
        if high_pressure:
            return max(1, self.max_concurrent - 1)
        return self.max_concurrent

    def acquire(
        self,
        agent_id: str,
        tool_name: str,
        qos_class: str = QOS_NORMAL,
        timeout_s: float = 10.0,
        host_pressure: float = 0.0,
    ) -> tuple[bool, str | None, float, str]:
        """Acquire a heavy-tool lease, waiting up to `timeout_s` if slots are saturated."""
        qos = normalize_qos_class(qos_class)
        t0 = time.monotonic()
        if not self.enabled:
            lid = f"lease-{uuid.uuid4().hex[:12]}"
            with self._lock:
                self._granted_total += 1
            return True, lid, 0.0, "unlimited"

        deadline = t0 + max(0.0, float(timeout_s))
        with self._cond:
            self._waiting += 1
            try:
                while True:
                    now = time.monotonic()
                    self._reap_expired_locked(now)
                    cap = self._cap_for_locked(qos, host_pressure)
                    if cap > 0 and len(self._leases) < cap:
                        lid = f"lease-{uuid.uuid4().hex[:12]}"
                        self._leases[lid] = {
                            "agent_id": agent_id,
                            "tool_name": tool_name,
                            "qos_class": qos,
                            "acquired_at": now,
                        }
                        wait_ms = (now - t0) * 1000.0
                        self._granted_total += 1
                        self._wait_ms_total += wait_ms
                        return True, lid, wait_ms, "granted"
                    rem = deadline - now
                    if rem <= 0:
                        self._rejected_total += 1
                        reason = (
                            "memory_pressure_shed"
                            if (cap == 0 and host_pressure >= self.pressure_shed_threshold)
                            else "heavy_tool_concurrency_cap"
                        )
                        return False, None, (now - t0) * 1000.0, reason
                    self._cond.wait(timeout=min(0.1, rem))
            finally:
                self._waiting = max(0, self._waiting - 1)

    def release(
        self,
        lease_id: str | None = None,
        agent_id: str | None = None,
        tool_name: str | None = None,
    ) -> bool:
        with self._cond:
            if lease_id and lease_id in self._leases:
                self._leases.pop(lease_id, None)
                self._cond.notify_all()
                return True
            if agent_id:
                for lid, info in list(self._leases.items()):
                    if info.get("agent_id") == agent_id and (
                        not tool_name or info.get("tool_name") == tool_name
                    ):
                        self._leases.pop(lid, None)
                        self._cond.notify_all()
                        return True
            return False

    def release_agent(self, agent_id: str) -> int:
        removed = 0
        with self._cond:
            for lid, info in list(self._leases.items()):
                if info.get("agent_id") == agent_id:
                    self._leases.pop(lid, None)
                    removed += 1
            if removed:
                self._cond.notify_all()
        return removed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._reap_expired_locked(time.monotonic())
            return {
                "enabled": self.enabled,
                "max_concurrent": self.max_concurrent,
                "high_qos_reserve": self.high_qos_reserve,
                "pressure_shed_threshold": self.pressure_shed_threshold,
                "active": len(self._leases),
                "waiting": self._waiting,
                "granted_total": self._granted_total,
                "rejected_total": self._rejected_total,
                "avg_wait_ms": round(
                    self._wait_ms_total / max(1, self._granted_total), 2
                ),
                "active_tools": [
                    {
                        "agent_id": info["agent_id"],
                        "tool_name": info["tool_name"],
                        "qos_class": info["qos_class"],
                    }
                    for info in self._leases.values()
                ],
            }


class CoPackDaemon:
    """Standalone drop-in proxy + scheduler + optional elastic memory orchestrator."""

    def __init__(
        self,
        backend_url: str,
        backend_type: str = "vllm",
        listen_host: str = "127.0.0.1",
        listen_port: int = 8080,
        max_inflight: int = 0,
        high_qos_reserve: int = 12,
        batch_max_wait_s: float = 45.0,
        cold_max_wait_s: float = 30.0,
        warm_priority_boost_ms: float = 10000.0,
        phase_shm_path: str | Path | None = None,
        budget_shm_path: str | Path | None = None,
        elastic_total_ram_bytes: int = 0,
        elastic_kv_pinned_bytes: int = 0,
        elastic_init_sb_bytes: int = 0,
        elastic_min_sb_bytes: int = 0,
        elastic_slab_bytes: int = 128 * 1024 * 1024,
        elastic_max_step_slabs: int = 8,
        sandbox_driver_kind: str = "auto",
        sandbox_group_name: str = "copackd_sandboxes",
        idle_close_ttl_s: float = 300.0,
        upstream_timeout_s: float = 300.0,
        salt_scope: str = "agent",
        allow_client_prefix_scope: bool = False,
        control_token: str | None = None,
        admin_token: str | None = None,
        max_body_bytes: int = 32 * 1024 * 1024,
        max_http_workers: int = 256,
        metrics_poll_interval_s: float = 1.0,
        pacing_auto_engage: bool = False,
        pacing_use_engine_metrics: bool = False,
        pacing_max_inflight_kv_bytes: int = 0,
        max_concurrent_heavy_tools: int = 0,
        heavy_tool_high_reserve: int = 1,
        heavy_tool_pressure_threshold: float = 1.5,
        backend_adapter: KVBackendAdapter | None = None,
        sandbox_driver: SandboxMemoryDriver | None = None,
    ) -> None:
        self.listen_host = listen_host
        self.listen_port = int(listen_port)
        self.upstream_timeout_s = float(upstream_timeout_s)
        self.idle_close_ttl_s = max(0.0, float(idle_close_ttl_s))
        self.salt_scope = (salt_scope or "agent").strip().lower()
        self.allow_client_prefix_scope = bool(allow_client_prefix_scope)
        self.control_token = control_token if control_token else None
        self.admin_token = admin_token if admin_token else None
        self.max_body_bytes = max(1024, int(max_body_bytes))
        self.max_http_workers = max(8, int(max_http_workers))
        self.metrics_poll_interval_s = max(0.2, float(metrics_poll_interval_s))

        self.backend: KVBackendAdapter = (
            backend_adapter
            if backend_adapter is not None
            else create_backend_adapter(backend_type, backend_url)
        )
        parsed = urllib.parse.urlparse(self.backend.base_url)
        self._upstream_scheme = parsed.scheme or "http"
        self._upstream_host = parsed.hostname or "127.0.0.1"
        self._upstream_port = parsed.port or (443 if self._upstream_scheme == "https" else 80)

        self.phase_shm: PhaseMapSHM | None = None
        if phase_shm_path is not None:
            self.phase_shm = PhaseMapSHM(phase_shm_path, create=True)

        self.budget_shm: BudgetSHM | None = None
        if budget_shm_path is not None:
            p = Path(budget_shm_path)
            self.budget_shm = BudgetSHM(p, create=not p.exists())

        self.salt_registry = CacheSaltRegistry()
        self.priority_helper = PrioritySchedulerHelper(
            warm_priority_boost_ms=warm_priority_boost_ms,
            batch_promotion_wait_s=batch_max_wait_s,
            phase_shm=self.phase_shm,
            priority_enabled=True,
        )
        self.pacing_auto_engage = bool(pacing_auto_engage)
        self.pacing_use_engine_metrics = bool(pacing_use_engine_metrics)
        pacing_enabled = (int(max_inflight) > 0) or self.pacing_auto_engage
        eff_max_inflight = int(max_inflight) if int(max_inflight) > 0 else 64
        self.pacing_gate: QueuePacingGate | None = (
            QueuePacingGate(
                max_inflight=eff_max_inflight,
                high_qos_reserve=high_qos_reserve,
                warm_kv_first=True,
                adaptive=True,
                batch_max_wait_s=batch_max_wait_s,
                cold_max_wait_s=cold_max_wait_s,
                auto_engage=self.pacing_auto_engage,
                max_inflight_kv_bytes=pacing_max_inflight_kv_bytes,
            )
            if pacing_enabled
            else None
        )
        self._feed_engine_metrics_to_pacing = (
            self.pacing_gate is not None
            and ((not self.pacing_auto_engage) or self.pacing_use_engine_metrics)
        )

        self.sandbox_driver: SandboxMemoryDriver | None = sandbox_driver
        self.orchestrator: ElasticMemoryOrchestrator | None = None
        if elastic_total_ram_bytes > 0:
            init_sb = elastic_init_sb_bytes or max(
                elastic_slab_bytes,
                (elastic_total_ram_bytes - elastic_kv_pinned_bytes) // 3,
            )
            min_sb = elastic_min_sb_bytes or max(elastic_slab_bytes, init_sb // 2)
            if self.sandbox_driver is None:
                self.sandbox_driver = create_sandbox_driver(
                    name=sandbox_group_name,
                    memory_max_bytes=init_sb,
                    driver=sandbox_driver_kind,
                )
            self.sandbox_driver.setup()
            self.orchestrator = ElasticMemoryOrchestrator(
                total_budget_bytes=elastic_total_ram_bytes,
                kv_pinned_bytes=elastic_kv_pinned_bytes,
                initial_sandbox_bytes=init_sb,
                min_sandbox_bytes=min_sb,
                slab_size_bytes=elastic_slab_bytes,
                step_slabs=1,
                max_step_slabs=max(1, elastic_max_step_slabs),
                budget_shm=self.budget_shm,
                post_resize_hook=self.sandbox_driver.set_memory_max,
                sandbox_pressure_fn=self.sandbox_driver.to_sandbox_pressure,
                metrics_fn=self.backend.scrape_metrics,
                pacing_gate=(self.pacing_gate if self._feed_engine_metrics_to_pacing else None),
            )

        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._tool_duration_ewma_s: dict[str, float] = {}
        self._total_requests = 0
        self._total_errors = 0
        self._total_closed = 0
        self._close_denied_total = 0
        self._session_hmac_key = secrets.token_bytes(32)
        self._audit_log: collections.deque[dict[str, Any]] = collections.deque(maxlen=256)
        self.tool_gate = ToolConcurrencyGate(
            max_concurrent=max_concurrent_heavy_tools,
            high_qos_reserve=heavy_tool_high_reserve,
            pressure_shed_threshold=heavy_tool_pressure_threshold,
        )

        self._stop_ev = threading.Event()
        self._reaper_thread: threading.Thread | None = None
        self._metrics_thread: threading.Thread | None = None
        self._server: _BoundedThreadPoolHTTPServer | None = None
        self._server_thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        if self._server is not None:
            host, port = self._server.server_address[:2]
            return (str(host), int(port))
        return (self.listen_host, self.listen_port)

    @property
    def base_url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}"

    def current_host_pressure(self) -> float:
        """Return live memory pressure score from attached sandbox driver or host OS."""
        if self.sandbox_driver is not None:
            try:
                return float(self.sandbox_driver.snapshot().psi_some_avg10)
            except Exception:
                pass
        return float(read_host_memory_pressure_score())

    def derive_session_token(self, agent_id: str) -> str:
        """Derive a per-daemon, session-scoped HMAC proof bound strictly to `agent_id`."""
        return hmac.new(
            self._session_hmac_key,
            agent_id.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def verify_session_token(self, agent_id: str, token: str) -> bool:
        """Constant-time check that `token` was minted for `agent_id` by this daemon."""
        if not token or not agent_id:
            return False
        expected = self.derive_session_token(agent_id)
        return hmac.compare_digest(token.strip(), expected)

    def record_close_audit(
        self,
        *,
        caller_principal: str,
        invoking_session: str | None,
        target_session: str,
        authorized: bool,
        reason: str,
        result: str,
    ) -> None:
        """Record destructive close decisions without ever logging credentials or tokens."""
        entry = {
            "ts": round(time.time(), 3),
            "caller": caller_principal or "unspecified",
            "invoking_session": invoking_session,
            "target_session": target_session,
            "authorized": bool(authorized),
            "reason": reason,
            "result": result,
        }
        with self._lock:
            self._audit_log.append(entry)
            if not authorized:
                self._close_denied_total += 1
        if authorized:
            log.info(
                "copackd close audit: caller=%s invoking=%s target=%s authorized=true reason=%s result=%s",
                entry["caller"],
                entry["invoking_session"],
                entry["target_session"],
                entry["reason"],
                entry["result"],
            )
        else:
            log.warning(
                "copackd close audit DENIED: caller=%s invoking=%s target=%s authorized=false reason=%s result=%s",
                entry["caller"],
                entry["invoking_session"],
                entry["target_session"],
                entry["reason"],
                entry["result"],
            )

    def close_agent(self, agent_id: str) -> None:
        """Mark an agent PHASE_CLOSED, release tool leases, notify backend adapter, and clear warm session."""
        with self._lock:
            self._sessions.pop(agent_id, None)
            self._tool_duration_ewma_s.pop(agent_id, None)
            self._total_closed += 1
        self.tool_gate.release_agent(agent_id)
        self.priority_helper.set_agent_phase(agent_id, PHASE_CLOSED)
        self.salt_registry.evict_agent(agent_id)
        self.backend.on_agent_closed(agent_id)

    def observe_tool_duration(self, agent_id: str, duration_s: float) -> float:
        """Record completed tool execution duration into per-agent EWMA and PhaseMapSHM."""
        dur = max(0.01, float(duration_s))
        with self._lock:
            prev = self._tool_duration_ewma_s.get(agent_id)
            ewma = dur if prev is None else (0.3 * dur + 0.7 * prev)
            self._tool_duration_ewma_s[agent_id] = ewma
            sess = self._sessions.get(agent_id)
            eff_qos = sess["qos_class"] if sess is not None else QOS_NORMAL
        self.priority_helper.set_agent_phase(
            agent_id,
            PHASE_IDLE,
            expected_tool_s=ewma,
            qos_class=eff_qos,
        )
        return ewma

    def set_agent_phase(
        self,
        agent_id: str,
        phase: str,
        qos_class: str | None = None,
        eta_s: float | None = None,
        expected_tool_s: float | None = None,
        session_kind: str | None = None,
        model: str | None = None,
        provider: str | None = None,
    ) -> None:
        ph = str(phase).upper()
        if ph == PHASE_CLOSED:
            self.close_agent(agent_id)
            return
        with self._lock:
            sess = self._sessions.setdefault(
                agent_id,
                {
                    "turns": 0,
                    "qos_class": QOS_NORMAL,
                    "last_seen": time.monotonic(),
                    "in_flight": 0,
                    "last_prefix_fp": "",
                    "last_total_tokens": 0,
                },
            )
            sess["last_seen"] = time.monotonic()
            if qos_class is not None:
                sess["qos_class"] = normalize_qos_class(qos_class)
            if session_kind:
                sess["session_kind"] = str(session_kind)
            if model:
                sess["model"] = str(model)
            if provider:
                sess["provider"] = str(provider)
            eff_qos = sess["qos_class"]
            eff_tool_s = (
                expected_tool_s
                if expected_tool_s is not None
                else self._tool_duration_ewma_s.get(agent_id)
            )
        self.priority_helper.set_agent_phase(
            agent_id,
            ph,
            expected_tool_s=eff_tool_s,
            eta_s=eta_s,
            qos_class=eff_qos,
        )

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            active_sessions = len(self._sessions)
            total_reqs = self._total_requests
            total_errs = self._total_errors
            total_closed = self._total_closed
            close_denied = self._close_denied_total
            by_qos = {QOS_HIGH: 0, QOS_NORMAL: 0, QOS_BATCH: 0}
            for sess in self._sessions.values():
                q = normalize_qos_class(str(sess.get("qos_class", QOS_NORMAL)))
                by_qos[q] = by_qos.get(q, 0) + 1

        out: dict[str, Any] = {
            "listen": self.base_url,
            "backend": {
                "type": self.backend.backend_name,
                "url": self.backend.base_url,
            },
            "requests_total": total_reqs,
            "errors_total": total_errs,
            "agents_active": active_sessions,
            "agents_closed": total_closed,
            "close_denied_total": close_denied,
            "sessions_by_qos": by_qos,
            "host_memory_pressure": round(self.current_host_pressure(), 3),
            "salt_scope": self.salt_scope,
            "idle_close_ttl_s": self.idle_close_ttl_s,
            "pacing_gate": (
                self.pacing_gate.stats()
                if self.pacing_gate is not None
                else {"enabled": False, "auto_engage": False, "engaged": False}
            ),
            "tool_gate": self.tool_gate.stats(),
        }
        if self.budget_shm is not None:
            try:
                req = self.budget_shm.read_request()
                ack = self.budget_shm.read_ack()
                out["budget_shm"] = {
                    "req_seq": req.req_seq,
                    "ack_seq": ack.ack_seq,
                    "target_kv_bytes": req.target_kv_bytes,
                    "acked_kv_bytes": ack.acked_kv_bytes,
                    "used_kv_bytes": ack.used_kv_bytes,
                    "sandbox_cap_bytes": req.sandbox_cap_bytes,
                    "active_slabs": ack.active_slabs,
                    "tier2_hits": ack.tier2_hits,
                    "tier2_misses": ack.tier2_misses,
                    "tier2_evictions": ack.tier2_evictions,
                    "last_drain_us": ack.last_drain_us,
                }
            except RuntimeError:
                pass
        if self.orchestrator is not None:
            out["orchestrator"] = self.orchestrator.summary()
        if self.sandbox_driver is not None:
            snap = self.sandbox_driver.snapshot()
            out["sandbox_driver"] = {
                "driver": self.sandbox_driver.driver_name,
                "memory_current_bytes": snap.memory_current_bytes,
                "memory_max_bytes": snap.memory_max_bytes,
                "psi_some_avg10": snap.psi_some_avg10,
                "live_pids": snap.live_pids,
            }
        return out

    def _idle_reaper_loop(self) -> None:
        while not self._stop_ev.is_set():
            now = time.monotonic()
            expired: list[str] = []
            with self._lock:
                for aid, sess in self._sessions.items():
                    if sess.get("in_flight", 0) > 0:
                        continue
                    if (now - sess.get("last_seen", now)) >= self.idle_close_ttl_s:
                        expired.append(aid)
            for aid in expired:
                self.close_agent(aid)
            self._stop_ev.wait(min(5.0, max(0.25, self.idle_close_ttl_s / 4.0)))

    def _metrics_pacing_loop(self) -> None:
        """Keep adaptive QueuePacingGate fed with live backend pressure when orchestrator is off."""
        if self.pacing_gate is None or not self._feed_engine_metrics_to_pacing:
            return
        while not self._stop_ev.is_set():
            try:
                vm = self.backend.scrape_metrics()
                self.pacing_gate.observe_engine_pressure(
                    waiting_reqs=vm.requests_waiting,
                    kv_usage_pct=vm.kv_usage_pct,
                    kv_usage_is_ratio=False,
                    running_reqs=vm.requests_running,
                    preemptions_total=vm.preemptions_total,
                )
            except Exception:
                pass
            self._stop_ev.wait(self.metrics_poll_interval_s)

    def _make_handler_class(self) -> type[BaseHTTPRequestHandler]:
        daemon = self

        class _CoPackHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

            def _extract_bearer_token(self) -> str:
                auth = self.headers.get("Authorization", "")
                if auth.lower().startswith("bearer "):
                    return auth[7:].strip()
                return ""

            def _extract_control_token(self) -> str:
                tok = self.headers.get("X-CoPack-Control-Token", "")
                return tok if tok else self._extract_bearer_token()

            def _extract_admin_token(self) -> str:
                tok = self.headers.get("X-CoPack-Admin-Token", "")
                return tok if tok else self._extract_bearer_token()

            def _has_valid_control_token(self) -> bool:
                if daemon.control_token is None:
                    return False
                tok = self._extract_control_token()
                return bool(tok and hmac.compare_digest(tok, daemon.control_token))

            def _has_valid_admin_token(self) -> bool:
                if daemon.admin_token is None:
                    return False
                tok = self._extract_admin_token()
                return bool(tok and hmac.compare_digest(tok, daemon.admin_token))

            def _check_control_auth(self) -> bool:
                if daemon.control_token is None and daemon.admin_token is None:
                    return True
                if self._has_valid_control_token() or self._has_valid_admin_token():
                    return True
                self.close_connection = True
                self._send_json(401, {"error": "unauthorized: valid control or admin token required"})
                return False

            def _authorize_agent_close(
                self,
                target_id: str,
                body: dict[str, Any] | None = None,
            ) -> tuple[bool, str, str | None, str]:
                """Enforce session ownership and explicit admin privilege on destructive closes.

                Returns `(allowed, caller_principal, invoking_session, reason)`.
                Sends HTTP 400/401/403 and records an audit entry on denial.
                """
                caller_principal = (
                    self.headers.get("X-CoPack-Caller-Principal") or ""
                ).strip() or "unspecified"
                raw_caller_hdr = self.headers.get("X-CoPack-Caller-Session")
                caller_body = (
                    body.get("caller_session")
                    if isinstance(body, dict) and "caller_session" in body
                    else None
                )
                session_tok = (self.headers.get("X-CoPack-Session-Token") or "").strip()
                admin_action = (self.headers.get("X-CoPack-Admin-Action") or "").strip().lower()

                if not target_id or not target_id.strip():
                    daemon.record_close_audit(
                        caller_principal=caller_principal,
                        invoking_session=None,
                        target_session="",
                        authorized=False,
                        reason="missing_target_session",
                        result="denied_400",
                    )
                    self._send_json(400, {"error": "target agent_id is required"})
                    return False, caller_principal, None, "missing_target_session"

                # Verify session-scoped HMAC proof whenever presented.
                valid_self_session_token = False
                if session_tok:
                    if not daemon.verify_session_token(target_id, session_tok):
                        daemon.record_close_audit(
                            caller_principal=caller_principal,
                            invoking_session=str(raw_caller_hdr or caller_body or "") or None,
                            target_session=target_id,
                            authorized=False,
                            reason="session_token_mismatch",
                            result="denied_403",
                        )
                        self._send_json(
                            403,
                            {
                                "error": "forbidden: session token does not match target session",
                                "code": "session_token_mismatch",
                            },
                        )
                        return False, caller_principal, None, "session_token_mismatch"
                    valid_self_session_token = True

                # Require routine control/admin auth unless caller holds a valid
                # session-scoped HMAC proof bound strictly to target_id for self-reap.
                has_caller_field = raw_caller_hdr is not None or caller_body is not None
                invoking_preview = (
                    str(raw_caller_hdr if raw_caller_hdr is not None else caller_body).strip()
                    if has_caller_field
                    else None
                )
                is_verified_self_session = (
                    valid_self_session_token
                    and (invoking_preview is None or invoking_preview == target_id)
                )
                if not is_verified_self_session and not self._check_control_auth():
                    return False, "unauthenticated", invoking_preview, "control_or_admin_token_required"

                if has_caller_field:
                    invoking = invoking_preview or ""
                    if not invoking or invoking.lower() in ("unknown", "anonymous", "none", "null"):
                        daemon.record_close_audit(
                            caller_principal=caller_principal,
                            invoking_session=invoking or None,
                            target_session=target_id,
                            authorized=False,
                            reason="missing_caller_identity",
                            result="denied_403",
                        )
                        self._send_json(
                            403,
                            {
                                "error": "forbidden: valid caller session identity required",
                                "code": "missing_caller_identity",
                            },
                        )
                        return False, caller_principal, None, "missing_caller_identity"

                    if invoking != target_id:
                        if self._has_valid_admin_token() and admin_action == "cross-session-reap":
                            return True, caller_principal, invoking, "authorized_admin_cross_session_reap"
                        daemon.record_close_audit(
                            caller_principal=caller_principal,
                            invoking_session=invoking,
                            target_session=target_id,
                            authorized=False,
                            reason="cross_session_reap_forbidden",
                            result="denied_403",
                        )
                        self._send_json(
                            403,
                            {
                                "error": "forbidden: cross-session reap requires configured admin_token and explicit cross-session-reap action",
                                "code": "cross_session_reap_forbidden",
                            },
                        )
                        return False, caller_principal, invoking, "cross_session_reap_forbidden"

                    return True, caller_principal, invoking, "self_session_reap"

                return True, caller_principal, None, "direct_control_api"

            def _send_json(
                self,
                status: int,
                obj: Any,
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _read_body(self) -> bytes:
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    chunks: list[bytes] = []
                    total = 0
                    while True:
                        line = self.rfile.readline(65536)
                        if not line:
                            raise ValueError("unexpected EOF in chunked request body")
                        size_str = line.split(b";", 1)[0].strip()
                        chunk_size = int(size_str, 16)
                        if chunk_size == 0:
                            # Drain trailing headers until CRLF
                            while True:
                                trailer = self.rfile.readline(65536)
                                if not trailer or trailer in (b"\r\n", b"\n"):
                                    break
                            break
                        total += chunk_size
                        if total > daemon.max_body_bytes:
                            raise _PayloadTooLargeError(
                                f"chunked body exceeds max_body_bytes ({daemon.max_body_bytes})"
                            )
                        data = self.rfile.read(chunk_size)
                        if len(data) != chunk_size:
                            raise ValueError("truncated chunk in chunked request body")
                        chunks.append(data)
                        # Consume trailing CRLF after chunk
                        self.rfile.readline(4)
                    return b"".join(chunks)

                raw_cl = self.headers.get("Content-Length")
                if not raw_cl:
                    return b""
                cl = int(raw_cl)
                if cl < 0:
                    raise ValueError("negative Content-Length")
                if cl > daemon.max_body_bytes:
                    raise _PayloadTooLargeError(
                        f"Content-Length {cl} exceeds max_body_bytes ({daemon.max_body_bytes})"
                    )
                if cl == 0:
                    return b""
                data = self.rfile.read(cl)
                if len(data) != cl:
                    raise ValueError(f"truncated request body ({len(data)}/{cl} bytes)")
                return data

            def _forward_simple_get(self, path: str) -> None:
                conn_cls = (
                    http.client.HTTPSConnection
                    if daemon._upstream_scheme == "https"
                    else http.client.HTTPConnection
                )
                conn = conn_cls(daemon._upstream_host, daemon._upstream_port, timeout=10.0)
                try:
                    conn.request("GET", path)
                    resp = conn.getresponse()
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header(
                        "Content-Type", resp.getheader("Content-Type", "application/json")
                    )
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except Exception as exc:
                    self._send_json(502, {"error": f"upstream unreachable: {exc}"})
                finally:
                    conn.close()

            def do_GET(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path
                if path == "/v1/copack/status":
                    if not self._check_control_auth():
                        return
                    self._send_json(200, daemon.status_snapshot())
                    return
                if path == "/health":
                    ok = daemon.backend.health()
                    self._send_json(200 if ok else 503, {"ok": ok, "backend": daemon.backend.backend_name})
                    return
                if path == "/metrics":
                    if not self._check_control_auth():
                        return
                    self._forward_simple_get(self.path)
                    return
                if path == "/v1/models":
                    self._forward_simple_get(self.path)
                    return
                self._send_json(404, {"error": f"unknown route {path}"})

            def do_DELETE(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path
                prefix = "/v1/copack/agents/"
                if path.startswith(prefix) and len(path) > len(prefix):
                    aid = urllib.parse.unquote(path[len(prefix) :].strip("/"))
                    allowed, caller_p, invoking, reason = self._authorize_agent_close(aid)
                    if not allowed:
                        return
                    daemon.close_agent(aid)
                    daemon.record_close_audit(
                        caller_principal=caller_p,
                        invoking_session=invoking,
                        target_session=aid,
                        authorized=True,
                        reason=reason,
                        result="closed",
                    )
                    self._send_json(200, {"closed": True, "agent_id": aid, "reason": reason})
                    return
                self._send_json(404, {"error": f"unknown route {path}"})

            def do_POST(self) -> None:  # noqa: N802
                path = urllib.parse.urlparse(self.path).path

                # Control API: POST /v1/copack/tools/acquire
                if path == "/v1/copack/tools/acquire":
                    if not self._check_control_auth():
                        return
                    try:
                        raw = self._read_body()
                        body = json.loads(raw.decode("utf-8") or "{}")
                    except _PayloadTooLargeError as exc:
                        self.close_connection = True
                        self._send_json(413, {"error": str(exc)})
                        return
                    except ValueError as exc:
                        self.close_connection = True
                        self._send_json(400, {"error": f"invalid json: {exc}"})
                        return
                    aid = str(body.get("agent_id") or "unknown")
                    tname = str(body.get("tool_name") or "tool")
                    qos = normalize_qos_class(str(body.get("qos_class") or QOS_NORMAL))
                    timeout_s = float(body.get("timeout_s", 10.0))
                    pressure = daemon.current_host_pressure()
                    granted, lease_id, wait_ms, reason = daemon.tool_gate.acquire(
                        agent_id=aid,
                        tool_name=tname,
                        qos_class=qos,
                        timeout_s=timeout_s,
                        host_pressure=pressure,
                    )
                    if granted:
                        daemon.set_agent_phase(agent_id=aid, phase=PHASE_ACTING, qos_class=qos)
                        self._send_json(
                            200,
                            {
                                "granted": True,
                                "lease_id": lease_id,
                                "wait_ms": round(wait_ms, 2),
                                "reason": reason,
                                "host_pressure": round(pressure, 3),
                                "tool_gate": daemon.tool_gate.stats(),
                            },
                        )
                    else:
                        self._send_json(
                            429,
                            {
                                "granted": False,
                                "lease_id": None,
                                "wait_ms": round(wait_ms, 2),
                                "reason": reason,
                                "host_pressure": round(pressure, 3),
                                "tool_gate": daemon.tool_gate.stats(),
                            },
                        )
                    return

                # Control API: POST /v1/copack/tools/release
                if path == "/v1/copack/tools/release":
                    if not self._check_control_auth():
                        return
                    try:
                        raw = self._read_body()
                        body = json.loads(raw.decode("utf-8") or "{}")
                    except _PayloadTooLargeError as exc:
                        self.close_connection = True
                        self._send_json(413, {"error": str(exc)})
                        return
                    except ValueError as exc:
                        self.close_connection = True
                        self._send_json(400, {"error": f"invalid json: {exc}"})
                        return
                    released = daemon.tool_gate.release(
                        lease_id=body.get("lease_id"),
                        agent_id=body.get("agent_id"),
                        tool_name=body.get("tool_name"),
                    )
                    ewma_s: float | None = None
                    if body.get("agent_id") and body.get("duration_s") is not None:
                        try:
                            ewma_s = daemon.observe_tool_duration(
                                str(body["agent_id"]), float(body["duration_s"])
                            )
                        except (TypeError, ValueError):
                            ewma_s = None
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "released": released,
                            "tool_duration_ewma_s": round(ewma_s, 3) if ewma_s is not None else None,
                        },
                    )
                    return

                # Control API: POST /v1/copack/agents/<id>/close
                if path.startswith("/v1/copack/agents/") and path.endswith("/close"):
                    aid = urllib.parse.unquote(
                        path[len("/v1/copack/agents/") : -len("/close")].strip("/")
                    )
                    try:
                        raw = self._read_body()
                        body = json.loads(raw.decode("utf-8") or "{}") if raw else {}
                        if not isinstance(body, dict):
                            raise ValueError("JSON body must be an object")
                    except _PayloadTooLargeError as exc:
                        self.close_connection = True
                        self._send_json(413, {"error": str(exc)})
                        return
                    except ValueError as exc:
                        self.close_connection = True
                        self._send_json(400, {"error": f"invalid json: {exc}"})
                        return
                    allowed, caller_p, invoking, reason = self._authorize_agent_close(aid, body)
                    if not allowed:
                        return
                    daemon.close_agent(aid)
                    daemon.record_close_audit(
                        caller_principal=caller_p,
                        invoking_session=invoking,
                        target_session=aid,
                        authorized=True,
                        reason=reason,
                        result="closed",
                    )
                    self._send_json(200, {"closed": True, "agent_id": aid, "reason": reason})
                    return

                # Control API: POST /v1/copack/agents/<id>/phase
                if path.startswith("/v1/copack/agents/") and path.endswith("/phase"):
                    aid = urllib.parse.unquote(
                        path[len("/v1/copack/agents/") : -len("/phase")].strip("/")
                    )
                    try:
                        raw = self._read_body()
                        body = json.loads(raw.decode("utf-8") or "{}")
                    except _PayloadTooLargeError as exc:
                        self.close_connection = True
                        self._send_json(413, {"error": str(exc)})
                        return
                    except ValueError as exc:
                        self.close_connection = True
                        self._send_json(400, {"error": f"invalid json: {exc}"})
                        return
                    req_phase = str(body.get("phase", "ACTING")).upper()
                    if req_phase == PHASE_CLOSED:
                        allowed, caller_p, invoking, reason = self._authorize_agent_close(aid, body)
                        if not allowed:
                            return
                        daemon.close_agent(aid)
                        daemon.record_close_audit(
                            caller_principal=caller_p,
                            invoking_session=invoking,
                            target_session=aid,
                            authorized=True,
                            reason=reason,
                            result="closed",
                        )
                        self._send_json(200, {"ok": True, "closed": True, "agent_id": aid})
                        return
                    if not self._check_control_auth():
                        return
                    daemon.set_agent_phase(
                        agent_id=aid,
                        phase=req_phase,
                        qos_class=body.get("qos_class"),
                        eta_s=body.get("eta_s"),
                        expected_tool_s=body.get("expected_tool_s"),
                        session_kind=body.get("session_kind"),
                        model=body.get("model"),
                        provider=body.get("provider"),
                    )
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "agent_id": aid,
                            "session_token": daemon.derive_session_token(aid),
                        },
                    )
                    return

                if path not in ("/v1/completions", "/v1/chat/completions"):
                    self.close_connection = True
                    self._send_json(404, {"error": f"unknown route {path}"})
                    return

                try:
                    raw_body = self._read_body()
                    payload = json.loads(raw_body.decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise ValueError("JSON body must be an object")
                except _PayloadTooLargeError as exc:
                    self.close_connection = True
                    self._send_json(413, {"error": str(exc)})
                    return
                except Exception as exc:
                    self.close_connection = True
                    self._send_json(400, {"error": f"invalid JSON payload: {exc}"})
                    return

                agent_id = (
                    self.headers.get("X-CoPack-Agent-Id")
                    or self.headers.get("X-OpenClaw-Session-Key")
                    or self.headers.get("X-OpenClaw-Agent-Id")
                    or str(payload.pop("copack_agent_id", "") or "")
                    or str(payload.get("user", "") or "")
                    or f"anon:{self.client_address[0]}"
                )
                raw_qos = self.headers.get("X-CoPack-QoS") or payload.pop("copack_qos", None)
                explicit_warm = self.headers.get("X-CoPack-Warm")
                payload.pop("copack_warm", None)

                req_scope = daemon.salt_scope
                scope_key = self.headers.get("X-CoPack-Tenant-Id") or self.headers.get("X-CoPack-Repo")
                if daemon.allow_client_prefix_scope:
                    hdr_scope = self.headers.get("X-CoPack-Prefix-Scope")
                    if hdr_scope and hdr_scope.strip().lower() in ("agent", "tenant", "repo", "shared"):
                        req_scope = hdr_scope.strip().lower()

                total_toks = _estimate_prompt_tokens(payload)
                prefix_fp = _compute_prefix_fingerprint(payload)
                t_req0 = time.monotonic()

                with daemon._lock:
                    daemon._total_requests += 1
                    sess = daemon._sessions.setdefault(
                        agent_id,
                        {
                            "turns": 0,
                            "qos_class": QOS_NORMAL,
                            "last_seen": t_req0,
                            "in_flight": 0,
                            "last_prefix_fp": "",
                            "last_total_tokens": 0,
                        },
                    )
                    sess["in_flight"] = sess.get("in_flight", 0) + 1
                    if raw_qos is not None:
                        sess["qos_class"] = normalize_qos_class(str(raw_qos))
                    qos = sess["qos_class"]
                    prev_fp = sess.get("last_prefix_fp", "")
                    prev_toks = int(sess.get("last_total_tokens", 0) or 0)
                    if explicit_warm is not None:
                        warm = explicit_warm.lower() in ("1", "true", "yes")
                    else:
                        # True KV reuse requires prior turns AND stable leading prefix
                        # (prevents rolling-screenshot VLM agents from false warm boosts!).
                        warm = (
                            sess["turns"] > 0
                            and bool(prefix_fp)
                            and prefix_fp == prev_fp
                            and total_toks >= int(prev_toks * 0.85)
                        )
                    est_new_toks = max(64, total_toks - prev_toks) if warm else total_toks
                    sess["last_seen"] = t_req0

                pri = daemon.priority_helper.compute_priority(
                    agent_id=agent_id,
                    new_prefill_tokens=est_new_toks,
                    warm_in_cpu_kv=warm,
                    now_ts=t_req0,
                    qos_class=qos,
                )
                daemon.priority_helper.set_agent_phase(
                    agent_id,
                    PHASE_THINKING,
                    est_prefill_toks=est_new_toks,
                    qos_class=qos,
                )

                if req_scope == "shared":
                    salt: str | None = None
                else:
                    salt = daemon.salt_registry.derive_scoped(
                        agent_id,
                        repo_name=scope_key,
                        scope=req_scope,
                        tenant_id=scope_key,
                    )

                headers_sent = False
                request_succeeded = False
                try:
                    est_kv_b = (
                        total_toks * 131_072
                        if (daemon.pacing_gate is not None and daemon.pacing_gate.max_inflight_kv_bytes > 0)
                        else 0
                    )
                    gate_cm = (
                        daemon.pacing_gate.acquire(
                            agent_id=agent_id,
                            qos_class=qos,
                            warm_in_cpu_kv=warm,
                            priority=pri,
                            timeout_s=daemon.upstream_timeout_s,
                            est_kv_bytes=est_kv_b,
                        )
                        if daemon.pacing_gate is not None
                        else contextlib.nullcontext(0.0)
                    )
                    with gate_cm as gate_wait_ms:
                        # Anchor post-gate VFT to original arrival `t_req0` so gate queuing
                        # NEVER penalizes the request's backend VFT deadline!
                        eff_pri = daemon.priority_helper.compute_priority(
                            agent_id=agent_id,
                            new_prefill_tokens=est_new_toks,
                            warm_in_cpu_kv=warm,
                            wait_elapsed_s=gate_wait_ms / 1000.0,
                            now_ts=t_req0,
                            qos_class=qos,
                        )
                        upstream_payload = daemon.backend.prepare_request(
                            agent_id=agent_id,
                            payload=payload,
                            priority=eff_pri,
                            cache_salt=salt,
                            qos_class=qos,
                        )
                        if req_scope == "shared":
                            upstream_payload.pop("cache_salt", None)
                        is_stream = bool(upstream_payload.get("stream", False))
                        encoded = json.dumps(upstream_payload).encode("utf-8")
                        pri = eff_pri
                        conn_cls = (
                            http.client.HTTPSConnection
                            if daemon._upstream_scheme == "https"
                            else http.client.HTTPConnection
                        )
                        conn = conn_cls(
                            daemon._upstream_host,
                            daemon._upstream_port,
                            timeout=daemon.upstream_timeout_s,
                        )
                        try:
                            headers = {
                                "Content-Type": "application/json",
                                "Content-Length": str(len(encoded)),
                            }
                            auth = self.headers.get("Authorization")
                            if auth:
                                headers["Authorization"] = auth
                            t_eng0 = time.monotonic()
                            conn.request("POST", self.path, body=encoded, headers=headers)
                            resp = conn.getresponse()

                            if is_stream:
                                headers_sent = True
                                self.send_response(resp.status)
                                self.send_header(
                                    "Content-Type",
                                    resp.getheader("Content-Type", "text/event-stream"),
                                )
                                self.send_header("Cache-Control", "no-cache")
                                self.send_header("Connection", "close")
                                self.send_header("X-CoPack-QoS", qos)
                                self.send_header("X-CoPack-Gate-Wait-Ms", f"{gate_wait_ms:.2f}")
                                self.send_header("X-CoPack-Priority", str(pri))
                                self.end_headers()
                                self.close_connection = True

                                first_byte_ts: float | None = None
                                read_chunk = getattr(resp, "read1", resp.read)
                                while True:
                                    chunk = read_chunk(4096)
                                    if not chunk:
                                        break
                                    if first_byte_ts is None:
                                        first_byte_ts = time.monotonic()
                                    self.wfile.write(chunk)
                                    self.wfile.flush()
                                eng_ttft_s = (
                                    (first_byte_ts - t_eng0)
                                    if first_byte_ts is not None
                                    else (time.monotonic() - t_eng0)
                                )
                                request_succeeded = 200 <= resp.status < 400
                                if resp.status in (429, 503) and daemon.pacing_gate is not None:
                                    daemon.pacing_gate.observe_timeout(f"http_{resp.status}")
                            else:
                                data = resp.read()
                                eng_ttft_s = time.monotonic() - t_eng0
                                headers_sent = True
                                self.send_response(resp.status)
                                self.send_header(
                                    "Content-Type",
                                    resp.getheader("Content-Type", "application/json"),
                                )
                                self.send_header("Content-Length", str(len(data)))
                                self.send_header("X-CoPack-QoS", qos)
                                self.send_header("X-CoPack-Gate-Wait-Ms", f"{gate_wait_ms:.2f}")
                                self.send_header("X-CoPack-Priority", str(pri))
                                self.end_headers()
                                self.wfile.write(data)
                                request_succeeded = 200 <= resp.status < 400
                                if resp.status in (429, 503) and daemon.pacing_gate is not None:
                                    daemon.pacing_gate.observe_timeout(f"http_{resp.status}")
                        finally:
                            conn.close()

                    if request_succeeded:
                        daemon.priority_helper.observe_ttft(
                            agent_id,
                            eng_ttft_s,
                            prompt_tokens=est_new_toks,
                        )
                        if daemon.pacing_gate is not None and (
                            daemon.backend.backend_name == "generic" or daemon.pacing_gate.auto_engage
                        ):
                            daemon.pacing_gate.observe_latency_ms(
                                eng_ttft_s * 1000.0,
                                est_new_tokens=est_new_toks,
                                total_turn_s=max(eng_ttft_s, time.monotonic() - t_req0),
                            )
                        with daemon._lock:
                            if agent_id in daemon._sessions:
                                daemon._sessions[agent_id]["turns"] += 1
                                daemon._sessions[agent_id]["last_seen"] = time.monotonic()
                                daemon._sessions[agent_id]["last_prefix_fp"] = prefix_fp
                                daemon._sessions[agent_id]["last_total_tokens"] = total_toks
                except TimeoutError as exc:
                    if daemon.pacing_gate is not None:
                        daemon.pacing_gate.observe_timeout("upstream_timeout")
                    with daemon._lock:
                        daemon._total_errors += 1
                    if not headers_sent:
                        self.close_connection = True
                        self._send_json(504, {"error": str(exc)})
                except Exception as exc:
                    with daemon._lock:
                        daemon._total_errors += 1
                    if not headers_sent:
                        self.close_connection = True
                        self._send_json(502, {"error": f"upstream proxy error: {exc}"})
                finally:
                    still_active = False
                    with daemon._lock:
                        if agent_id in daemon._sessions:
                            still_active = True
                            daemon._sessions[agent_id]["in_flight"] = max(
                                0, daemon._sessions[agent_id].get("in_flight", 1) - 1
                            )
                            daemon._sessions[agent_id]["last_seen"] = time.monotonic()
                    if still_active:
                        next_phase = PHASE_ACTING if request_succeeded else PHASE_IDLE
                        daemon.priority_helper.set_agent_phase(agent_id, next_phase, qos_class=qos)

        return _CoPackHandler

    def start(self, background: bool = True) -> None:
        self._stop_ev.clear()
        if self.orchestrator is not None:
            self.orchestrator.start(poll_interval_s=0.5)
        elif self.backend.backend_name != "generic" and self._feed_engine_metrics_to_pacing:
            self._metrics_thread = threading.Thread(
                target=self._metrics_pacing_loop,
                name="copackd-metrics-pacer",
                daemon=True,
            )
            self._metrics_thread.start()

        if self.idle_close_ttl_s > 0:
            self._reaper_thread = threading.Thread(
                target=self._idle_reaper_loop,
                name="copackd-idle-reaper",
                daemon=True,
            )
            self._reaper_thread.start()

        handler_cls = self._make_handler_class()
        self._server = _BoundedThreadPoolHTTPServer(
            (self.listen_host, self.listen_port),
            handler_cls,
            max_workers=self.max_http_workers,
        )
        if background:
            self._server_thread = threading.Thread(
                target=self._server.serve_forever,
                kwargs={"poll_interval": 0.1},
                name="copackd-http",
                daemon=True,
            )
            self._server_thread.start()
        else:
            self._server.serve_forever(poll_interval=0.2)

    def stop(self) -> None:
        self._stop_ev.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.drain_and_close(timeout_s=3.0)
            self._server = None
        if self._server_thread is not None:
            self._server_thread.join(timeout=3.0)
            self._server_thread = None
        if self._reaper_thread is not None:
            self._reaper_thread.join(timeout=3.0)
            self._reaper_thread = None
        if self._metrics_thread is not None:
            self._metrics_thread.join(timeout=3.0)
            self._metrics_thread = None
        if self.orchestrator is not None:
            self.orchestrator.stop()
        if self.budget_shm is not None:
            self.budget_shm.close()
            self.budget_shm = None
        if self.phase_shm is not None:
            self.phase_shm.close()
            self.phase_shm = None

    def __enter__(self) -> "CoPackDaemon":
        self.start(background=True)
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
