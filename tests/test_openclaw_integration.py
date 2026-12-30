"""Unit and HTTP integration tests for OpenClaw daemon endpoints, ToolConcurrencyGate, and CLI."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from copack_agents.adapters import PortablePosixDriver
from copack_agents.budget_shm import BudgetSHM
from copack_agents.cli import main as cli_main
from copack_agents.copackd import CoPackDaemon, ToolConcurrencyGate
from copack_agents.openclaw import (
    detect_openclaw_environment,
    generate_openclaw_bundle,
    write_openclaw_bundle,
)
from copack_agents.phase_shm import QOS_BATCH, QOS_HIGH, QOS_NORMAL, PhaseMapSHM
from copack_agents.vllm_phase_policy import PHASE_ACTING, PHASE_CLOSED, PHASE_THINKING

_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with _DIRECT.open(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        with err:
            return err.code, json.loads(err.read().decode("utf-8"))


class _MockLlamaServer:
    """Minimal loopback mock for llama.cpp llama-server tracking /slots/{id}?action=erase."""

    def __init__(self) -> None:
        self.erased_slots: list[int] = []
        self.chat_requests: list[dict] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                del fmt, args

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode()
                elif self.path == "/slots":
                    body = json.dumps(
                        [
                            {"id": 0, "is_processing": False, "n_ctx": 8192, "n_past": 512},
                            {"id": 1, "is_processing": False, "n_ctx": 8192, "n_past": 0},
                        ]
                    ).encode()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                cl = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                if self.path.startswith("/slots/") and "action=erase" in self.path:
                    slot_part = self.path.split("/slots/", 1)[1].split("?", 1)[0]
                    parent.erased_slots.append(int(slot_part))
                    body = json.dumps({"id_slot": int(slot_part), "n_erased": 512}).encode()
                elif self.path == "/v1/chat/completions":
                    req_obj = json.loads(raw.decode("utf-8"))
                    parent.chat_requests.append(req_obj)
                    body = json.dumps(
                        {
                            "id": "chatcmpl-test",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                        }
                    ).encode()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._srv = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thr = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thr.start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thr.join(timeout=2.0)


class TestToolConcurrencyGate(unittest.TestCase):
    def test_high_reserve_and_batch_pressure_shedding(self) -> None:
        gate = ToolConcurrencyGate(max_concurrent=1, high_qos_reserve=1, pressure_shed_threshold=1.5)

        ok1, lid1, _, r1 = gate.acquire("sub-1", "exec", qos_class=QOS_NORMAL, timeout_s=0.1)
        self.assertTrue(ok1)
        self.assertEqual(r1, "granted")
        self.assertIsNotNone(lid1)

        # Second NORMAL blocks & times out at cap=1
        ok2, lid2, _, r2 = gate.acquire("sub-2", "browser", qos_class=QOS_NORMAL, timeout_s=0.05)
        self.assertFalse(ok2)
        self.assertIsNone(lid2)
        self.assertEqual(r2, "heavy_tool_concurrency_cap")

        # HIGH session still gets the reserved slot (cap = 1 + 1 = 2)!
        ok_hi, lid_hi, _, _ = gate.acquire("main", "exec", qos_class=QOS_HIGH, timeout_s=0.1)
        self.assertTrue(ok_hi)
        self.assertIsNotNone(lid_hi)

        # Release both; under memory pressure >= 1.5, BATCH is immediately shed
        self.assertTrue(gate.release(lease_id=lid1))
        self.assertTrue(gate.release(lease_id=lid_hi))

        ok_batch, _, _, r_batch = gate.acquire(
            "cron-1", "browser", qos_class=QOS_BATCH, timeout_s=0.05, host_pressure=2.0
        )
        self.assertFalse(ok_batch)
        self.assertEqual(r_batch, "memory_pressure_shed")

        # HIGH still passes under moderate pressure (2.0 < 4.5)
        ok_hi2, lid_hi2, _, _ = gate.acquire(
            "main", "exec", qos_class=QOS_HIGH, timeout_s=0.05, host_pressure=2.0
        )
        self.assertTrue(ok_hi2)
        self.assertEqual(gate.release_agent("main"), 1)
        self.assertEqual(gate.stats()["active"], 0)
        self.assertFalse(gate.release(lease_id=lid_hi2))


class TestOpenClawDaemonIntegration(unittest.TestCase):
    def test_laptop_llamacpp_lifecycle_and_slot_erase(self) -> None:
        mock_llama = _MockLlamaServer()
        driver = PortablePosixDriver("openclaw_laptop_test", 8 * 1024**3)
        driver.set_synthetic_usage(2 * 1024**3, pressure=0.0)
        daemon = CoPackDaemon(
            backend_url=mock_llama.url,
            backend_type="llamacpp",
            listen_port=0,
            pacing_auto_engage=True,
            max_concurrent_heavy_tools=1,
            heavy_tool_high_reserve=1,
            sandbox_driver=driver,
            idle_close_ttl_s=0.0,
        )
        try:
            daemon.start(background=True)
            base = daemon.base_url

            # 1. Subagent sends chat completion with X-OpenClaw-Session-Key header -> assigned slot 0
            st, _ = _http_json(
                f"{base}/v1/chat/completions",
                method="POST",
                payload={"model": "local", "messages": [{"role": "user", "content": "hi"}]},
                headers={"X-OpenClaw-Session-Key": "agent:main:subagent:42", "X-CoPack-QoS": "NORMAL"},
            )
            self.assertEqual(st, 200)
            self.assertEqual(len(mock_llama.chat_requests), 1)
            self.assertEqual(mock_llama.chat_requests[0]["id_slot"], 0)

            # 2. Acquire heavy tool lease for subagent, verify BATCH shed under pressure
            st, acq = _http_json(
                f"{base}/v1/copack/tools/acquire",
                method="POST",
                payload={"agent_id": "agent:main:subagent:42", "tool_name": "exec", "qos_class": "NORMAL", "timeout_s": 0.2},
            )
            self.assertEqual(st, 200)
            self.assertTrue(acq["granted"])

            driver.set_synthetic_usage(7 * 1024**3, pressure=2.2)
            st, rej = _http_json(
                f"{base}/v1/copack/tools/acquire",
                method="POST",
                payload={"agent_id": "agent:main:cron:nightly", "tool_name": "browser", "qos_class": "BATCH", "timeout_s": 0.05},
            )
            self.assertEqual(st, 429)
            self.assertFalse(rej["granted"])
            self.assertEqual(rej["reason"], "memory_pressure_shed")

            # 3. Release tool lease with observed duration
            st, rel = _http_json(
                f"{base}/v1/copack/tools/release",
                method="POST",
                payload={"lease_id": acq["lease_id"], "agent_id": "agent:main:subagent:42", "tool_name": "exec", "duration_s": 3.5},
            )
            self.assertEqual(st, 200)
            self.assertTrue(rel["released"])
            self.assertAlmostEqual(rel["tool_duration_ewma_s"], 3.5, places=2)

            # 4. subagent_ended -> DELETE /v1/copack/agents/<id> erases llama-server slot 0!
            st, closed = _http_json(
                f"{base}/v1/copack/agents/agent%3Amain%3Asubagent%3A42",
                method="DELETE",
            )
            self.assertEqual(st, 200)
            self.assertTrue(closed["closed"])
            self.assertEqual(mock_llama.erased_slots, [0])

            # 5. Status reports pacing_gate (auto_engage=True) & tool_gate metrics
            st, status = _http_json(f"{base}/v1/copack/status")
            self.assertEqual(st, 200)
            self.assertTrue(status["pacing_gate"]["auto_engage"])
            self.assertEqual(status["tool_gate"]["rejected_total"], 1)
            self.assertEqual(status["agents_closed"], 1)
        finally:
            daemon.stop()
            mock_llama.close()

    def test_dgx_spark_phase_shm_and_budget_shm_status(self) -> None:
        mock_vllm = _MockLlamaServer()
        with tempfile.TemporaryDirectory() as td:
            phase_path = Path(td) / "phase.shm"
            budget_path = Path(td) / "budget.shm"
            bshm = BudgetSHM(budget_path, create=True)
            seq = bshm.publish_request(target_kv_bytes=12 * 1024**3, sandbox_cap_bytes=16 * 1024**3)
            bshm.publish_ack(
                ack_seq=seq,
                acked_kv_bytes=12 * 1024**3,
                used_kv_bytes=6 * 1024**3,
                active_slabs=24,
                slab_size_bytes=256 * 1024 * 1024,
                tier2_hits=180,
                tier2_misses=20,
                tier2_evictions=0,
            )
            bshm.close()

            daemon = CoPackDaemon(
                backend_url=mock_vllm.url,
                backend_type="vllm",
                listen_port=0,
                max_inflight=0,
                phase_shm_path=phase_path,
                budget_shm_path=budget_path,
                max_concurrent_heavy_tools=4,
                idle_close_ttl_s=0.0,
            )
            try:
                daemon.start(background=True)
                base = daemon.base_url

                # Push THINKING -> ACTING -> CLOSED via OpenClaw plugin endpoints
                st, _ = _http_json(
                    f"{base}/v1/copack/agents/agent%3Amain%3Asubagent%3A7/phase",
                    method="POST",
                    payload={"phase": "THINKING", "qos_class": "NORMAL", "session_kind": "subagent"},
                )
                self.assertEqual(st, 200)
                reader = PhaseMapSHM(phase_path, create=False)
                try:
                    snap = reader.read_if_changed(force=True)
                    self.assertIsNotNone(snap)
                    self.assertEqual(snap.agents["agent:main:subagent:7"]["phase"], PHASE_THINKING)

                    st, acq = _http_json(
                        f"{base}/v1/copack/tools/acquire",
                        method="POST",
                        payload={"agent_id": "agent:main:subagent:7", "tool_name": "exec", "qos_class": "NORMAL"},
                    )
                    self.assertEqual(st, 200)
                    snap = reader.read_if_changed(force=True)
                    self.assertEqual(snap.agents["agent:main:subagent:7"]["phase"], PHASE_ACTING)

                    st, _ = _http_json(
                        f"{base}/v1/copack/agents/agent%3Amain%3Asubagent%3A7/close",
                        method="POST",
                        payload={},
                    )
                    self.assertEqual(st, 200)
                    snap = reader.read_if_changed(force=True)
                    self.assertEqual(snap.agents["agent:main:subagent:7"]["phase"], PHASE_CLOSED)
                finally:
                    reader.close()

                st, status = _http_json(f"{base}/v1/copack/status")
                self.assertEqual(st, 200)
                self.assertFalse(status["pacing_gate"]["enabled"])
                self.assertEqual(status["budget_shm"]["active_slabs"], 24)
                self.assertEqual(status["budget_shm"]["tier2_hits"], 180)
            finally:
                daemon.stop()
                mock_vllm.close()

    def test_session_close_authorization_and_audit(self) -> None:
        mock_srv = _MockLlamaServer()
        secret_control = "test-control-secret-111"
        secret_admin = "test-admin-secret-999"
        daemon_auth = CoPackDaemon(
            backend_url=mock_srv.url,
            backend_type="llamacpp",
            listen_port=0,
            control_token=secret_control,
            admin_token=secret_admin,
            idle_close_ttl_s=0.0,
        )
        daemon_no_admin = CoPackDaemon(
            backend_url=mock_srv.url,
            backend_type="llamacpp",
            listen_port=0,
            admin_token=None,
            idle_close_ttl_s=0.0,
        )
        try:
            daemon_auth.start(background=True)
            daemon_no_admin.start(background=True)
            base_auth = daemon_auth.base_url
            base_open = daemon_no_admin.base_url
            ctrl_hdr = {"X-CoPack-Control-Token": secret_control}
            auth_hdr = {"X-CoPack-Admin-Token": secret_admin}

            # Register sessions A and B using routine control_token (no admin_token needed)
            st, ph_a = _http_json(
                f"{base_auth}/v1/copack/agents/sessA/phase",
                method="POST",
                payload={"phase": "THINKING", "qos_class": "NORMAL"},
                headers=ctrl_hdr,
            )
            self.assertEqual(st, 200)
            tok_a = ph_a["session_token"]
            st, ph_b = _http_json(
                f"{base_auth}/v1/copack/agents/sessB/phase",
                method="POST",
                payload={"phase": "THINKING", "qos_class": "HIGH"},
                headers=ctrl_hdr,
            )
            self.assertEqual(st, 200)
            self.assertNotEqual(tok_a, ph_b["session_token"])

            # 0. Control token MUST NOT authorize cross-session reap even with X-CoPack-Admin-Action
            st, err = _http_json(
                f"{base_auth}/v1/copack/agents/sessB",
                method="DELETE",
                headers={
                    **ctrl_hdr,
                    "X-CoPack-Caller-Session": "sessA",
                    "X-CoPack-Admin-Action": "cross-session-reap",
                },
            )
            self.assertEqual(st, 403)
            self.assertEqual(err["code"], "cross_session_reap_forbidden")

            # 1. Cross-session DELETE without explicit admin action -> 403 Forbidden
            st, err = _http_json(
                f"{base_auth}/v1/copack/agents/sessB",
                method="DELETE",
                headers={**auth_hdr, "X-CoPack-Caller-Session": "sessA"},
            )
            self.assertEqual(st, 403)
            self.assertEqual(err["code"], "cross_session_reap_forbidden")

            # 2. Cross-session POST /close and POST /phase CLOSED -> 403 Forbidden
            st, err = _http_json(
                f"{base_auth}/v1/copack/agents/sessB/close",
                method="POST",
                payload={"caller_session": "sessA"},
                headers=auth_hdr,
            )
            self.assertEqual(st, 403)
            self.assertEqual(err["code"], "cross_session_reap_forbidden")

            st, err = _http_json(
                f"{base_auth}/v1/copack/agents/sessB/phase",
                method="POST",
                payload={"phase": "CLOSED", "caller_session": "sessA"},
                headers=auth_hdr,
            )
            self.assertEqual(st, 403)
            self.assertEqual(err["code"], "cross_session_reap_forbidden")

            # 3. Session A token presented against Session B -> 403 session_token_mismatch
            st, err = _http_json(
                f"{base_auth}/v1/copack/agents/sessB",
                method="DELETE",
                headers={
                    **ctrl_hdr,
                    "X-CoPack-Caller-Session": "sessB",
                    "X-CoPack-Session-Token": tok_a,
                },
            )
            self.assertEqual(st, 403)
            self.assertEqual(err["code"], "session_token_mismatch")

            # 4. Empty or unknown caller identity -> 403 missing_caller_identity
            for bad_caller in ("", "unknown", "anonymous"):
                st, err = _http_json(
                    f"{base_auth}/v1/copack/agents/sessB",
                    method="DELETE",
                    headers={**ctrl_hdr, "X-CoPack-Caller-Session": bad_caller},
                )
                self.assertEqual(st, 403)
                self.assertEqual(err["code"], "missing_caller_identity")

            # 5. Unauthenticated daemon (admin_token=None) ALWAYS rejects cross-session reap
            st, err = _http_json(
                f"{base_open}/v1/copack/agents/sessB",
                method="DELETE",
                headers={
                    "X-CoPack-Caller-Session": "sessA",
                    "X-CoPack-Admin-Action": "cross-session-reap",
                },
            )
            self.assertEqual(st, 403)
            self.assertEqual(err["code"], "cross_session_reap_forbidden")

            # 6. Self-reap with matching caller + session HMAC token succeeds WITHOUT admin_token
            st, ok_self = _http_json(
                f"{base_auth}/v1/copack/agents/sessA",
                method="DELETE",
                headers={
                    "X-CoPack-Caller-Session": "sessA",
                    "X-CoPack-Session-Token": tok_a,
                },
            )
            self.assertEqual(st, 200)
            self.assertTrue(ok_self["closed"])
            self.assertEqual(ok_self["reason"], "self_session_reap")

            # 7. Explicitly authorized admin cross-session reap -> 200 OK
            st, ok_admin = _http_json(
                f"{base_auth}/v1/copack/agents/sessB",
                method="DELETE",
                headers={
                    **auth_hdr,
                    "X-CoPack-Caller-Session": "owner-main",
                    "X-CoPack-Caller-Principal": "owner-uid-1",
                    "X-CoPack-Admin-Action": "cross-session-reap",
                },
            )
            self.assertEqual(st, 200)
            self.assertTrue(ok_admin["closed"])
            self.assertEqual(ok_admin["reason"], "authorized_admin_cross_session_reap")

            # 8. Verify audit log recorded denials + successes without leaking tokens
            st, status = _http_json(f"{base_auth}/v1/copack/status", headers=ctrl_hdr)
            self.assertEqual(st, 200)
            self.assertEqual(status["close_denied_total"], 8)
            serialized_audit = json.dumps(list(daemon_auth._audit_log))
            self.assertNotIn(secret_control, serialized_audit)
            self.assertNotIn(secret_admin, serialized_audit)
            self.assertNotIn(tok_a, serialized_audit)
        finally:
            daemon_auth.stop()
            daemon_no_admin.stop()
            mock_srv.close()


class TestOpenClawCLIAndConfigGen(unittest.TestCase):
    def test_detect_and_generate_both_profiles(self) -> None:
        env = detect_openclaw_environment(probe_endpoints=False)
        self.assertIn(env["recommended_profile"], ("qos", "elastic"))
        self.assertEqual(env["recommended_plugin_id"], "copack-agents")
        self.assertEqual(env["plugin_package"], "@abhipatnala/copack-agents")

        qos = generate_openclaw_bundle(profile="qos", backend_type="ollama", probe_endpoints=False)
        self.assertEqual(qos["profile"], "qos")
        self.assertEqual(qos["plugin_id"], "copack-agents")
        self.assertEqual(qos["plugin_package"], "@abhipatnala/copack-agents")
        self.assertIn("--pacing-auto-engage", qos["copackd_command"])
        self.assertEqual(
            qos["openclaw_config_snippet"]["plugins"]["entries"]["copack-agents"]["config"]["mode"],
            "qos",
        )

        # Legacy alias compatibility
        legacy_laptop = generate_openclaw_bundle(profile="laptop", probe_endpoints=False)
        self.assertEqual(legacy_laptop["profile"], "qos")
        legacy_spark = generate_openclaw_bundle(profile="dgx-spark", probe_endpoints=False)
        self.assertEqual(legacy_spark["profile"], "elastic")

        elastic = generate_openclaw_bundle(
            profile="elastic",
            elastic_total_ram_gb=32.0,
            sandbox_cgroup_slice="openclaw-sandboxes.slice",
            probe_endpoints=False,
        )
        self.assertEqual(elastic["profile"], "elastic")
        self.assertEqual(elastic["plugin_id"], "copack-agents")
        self.assertIn("--max-inflight", elastic["copackd_command"])
        self.assertIn("--budget-shm", elastic["copackd_command"])
        self.assertEqual(
            elastic["openclaw_config_snippet"]["agents"]["defaults"]["sandbox"]["docker"]["cgroupParent"],
            "openclaw-sandboxes.slice",
        )
        self.assertEqual(
            elastic["openclaw_config_snippet"]["plugins"]["entries"]["copack-agents"]["config"]["mode"],
            "elastic",
        )

        with tempfile.TemporaryDirectory() as td:
            files = write_openclaw_bundle(elastic, td)
            self.assertTrue(Path(files["openclaw_snippet"]).exists())
            self.assertTrue(Path(files["start_script"]).exists())
            rc = cli_main(["openclaw", "init", "--profile", "qos", "--no-probe", "--out-dir", td])
            self.assertEqual(rc, 0)

    def test_plugin_manifest_and_package_are_publish_ready(self) -> None:
        pkg_root = Path(__file__).resolve().parent.parent / "plugins" / "openclaw" / "copack-agents"
        manifest = json.loads((pkg_root / "openclaw.plugin.json").read_text(encoding="utf-8"))
        pkg = json.loads((pkg_root / "package.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["id"], "copack-agents")
        self.assertEqual(
            manifest["contracts"]["tools"],
            ["copack_status", "copack_reap_session", "copack_admin_reap_session"],
        )
        self.assertIn("configSchema", manifest)
        self.assertEqual(manifest["configSchema"]["properties"]["mode"]["enum"], ["auto", "qos", "elastic"])
        self.assertEqual(pkg["name"], "@abhipatnala/copack-agents")
        self.assertEqual(pkg["openclaw"]["extensions"], ["./dist/index.js"])
        self.assertIn("compat", pkg["openclaw"])
        self.assertIn("openclaw.plugin.json", pkg["files"])
        self.assertIn("dist", pkg["files"])
        self.assertTrue((pkg_root / "dist" / "index.js").exists())
        self.assertTrue((pkg_root / "dist" / "core.js").exists())
        self.assertTrue((pkg_root / "src" / "index.ts").exists())
        self.assertTrue((pkg_root / "src" / "core.ts").exists())
        self.assertTrue((pkg_root / "LICENSE").exists())


if __name__ == "__main__":
    unittest.main()
