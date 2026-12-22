"""The guest side of the firecracker runtime, without a microVM.

The guest daemon serves a UNIX socket here in place of AF_VSOCK. A small proxy
stands in for Firecracker's host-side vsock socket: it takes the `CONNECT
<port>` line, answers `OK`, and then passes bytes both ways. The client is
FCCoordinator's own vsock code, so the test proves that the request and reply
lines of the guest fit the code that will carry them on a real host.
"""

from __future__ import annotations

import json
import socket
import threading
import unittest
from pathlib import Path

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.real_coding_sandbox_daemon as daemon
from benchmarks.real_agent_stress import CodingSandboxSlot
from copack_agents.fc_coordinator import vsock_rpc, wait_guest_ready

from test_harness_fc_support import fake_pytest, make_repos, short_tmpdir


def _pump(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def stop_listener(srv: socket.socket, thread: threading.Thread) -> None:
    """Close a listening socket and wait for the thread that serves it.

    shutdown() ends the thread's accept() with an error. close() alone does
    not: the thread stays in the call, and when the kernel starts the call
    again (after a signal, or a stop and a continue), it runs on whatever
    socket has the descriptor number by then, and takes a connection of a
    later test.
    """
    try:
        srv.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    srv.close()
    thread.join(timeout=10.0)


def start_fake_vsock_proxy(uds_path: Path, guest_path: Path) -> tuple[socket.socket, threading.Thread]:
    """Firecracker's host-side vsock socket, reduced to its handshake."""
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(uds_path))
    srv.listen(8)

    def serve() -> None:
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            line = b""
            while not line.endswith(b"\n"):
                chunk = conn.recv(1)
                if not chunk:
                    break
                line += chunk
            if not line.startswith(b"CONNECT "):
                conn.close()
                continue
            guest = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            guest.connect(str(guest_path))
            conn.sendall(b"OK 1073741824\n")
            threading.Thread(target=_pump, args=(conn, guest), daemon=True).start()
            threading.Thread(target=_pump, args=(guest, conn), daemon=True).start()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return srv, thread


class _FakeFC:
    """Only run_guest_cmd, with FCCoordinator's vsock client under it."""

    def __init__(self, uds: Path) -> None:
        self.uds = uds

    def run_guest_cmd(self, agent_id: str, cmd: str, timeout_s: float = 60.0) -> str:
        del agent_id
        return vsock_rpc(self.uds, daemon.GUEST_VSOCK_PORT, cmd, timeout_s=timeout_s)


class TestGuestDaemon(unittest.TestCase):
    def test_guest_reply_lines(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            state = daemon.RealCodingAgentState()
            pt = fake_pytest(td)
            ws = td / "ws"
            ws.mkdir()
            self.assertEqual(daemon.guest_reply(state, "PING\n", pt, str(ws)), "PONG")
            init = json.loads(
                daemon.guest_reply(
                    state,
                    json.dumps({"op": "INIT", "agent_id": "a01", "repo_dir": str(repo), "target_rss_mb": 0}),
                    pt,
                    str(ws),
                )
            )
            self.assertTrue(init["ok"], init)
            # The read-only image is left alone: the work happens in the copy.
            self.assertTrue((ws / "a01" / "pkg" / "mod0.py").exists())
            self.assertEqual(state.repo_dir, ws / "a01")
            patch = json.loads(daemon.guest_reply(state, '{"op":"PATCH_AND_TEST","turn_idx":1}', pt, str(ws)))
            self.assertTrue(patch["ok"], patch)
            self.assertFalse(list(repo.glob("test_coloc_agent_*")))
            self.assertTrue(list((ws / "a01").glob("test_coloc_agent_*")))
            for line in ("not json", '{"op":"NOPE"}', '{"op":"VERIFY","agent_id":"other"}'):
                reply = daemon.guest_reply(state, line, pt, str(ws))
                self.assertNotIn("\n", reply)
                self.assertFalse(json.loads(reply)["ok"])
            self.assertTrue(json.loads(daemon.guest_reply(state, '{"op":"QUIT"}', pt))["ok"])

    def test_requests_travel_through_fccoordinators_vsock_client(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "image")[0]
            ws = td / "ws"
            ws.mkdir()
            guest_path, uds = td / "guest.sock", td / "vsock.sock"
            guest_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            guest_srv.bind(str(guest_path))
            guest_srv.listen(8)
            guest_thread = threading.Thread(
                target=daemon.serve_guest, args=(guest_srv, fake_pytest(td), str(ws)), daemon=True
            )
            guest_thread.start()
            proxy, proxy_thread = start_fake_vsock_proxy(uds, guest_path)
            try:
                # What FCCoordinator does after it loads a snapshot.
                self.assertGreaterEqual(wait_guest_ready(uds, daemon.GUEST_VSOCK_PORT, None, timeout_s=5.0), 0.0)

                guest = fcr._VsockGuest(_FakeFC(uds))
                slot = CodingSandboxSlot(
                    agent_id="a07", repo_name=repo.name, repo_src=repo, workspace_dir=repo,
                    sock_path=uds, snap_path=td / "s", golden_base_path=td / "g",
                )
                init = guest.init_request(slot)
                self.assertEqual(init["repo_dir"], f"{fcr.GUEST_REPOS_ROOT}/{repo.name}")
                init["repo_dir"] = str(repo)  # the image path of this test
                self.assertTrue(guest.call(slot, init, 20.0)["ok"])

                an = guest.call(slot, {"op": "ANALYZE", "query": "", "max_chars": 6000}, 20.0)
                self.assertTrue(an["ok"])
                self.assertIn("# FILE: a07/pkg/mod3.py", an["context_text"])  # a reply of several kB, with newlines inside
                self.assertGreater(len(an["context_text"]), 500)
                pt = guest.call(slot, {"op": "PATCH_AND_TEST", "turn_idx": 1}, 20.0)
                self.assertEqual((pt["ok"], pt["pytest_rc"]), (True, 0))
                # The state lives in the guest across connections, as it must across a freeze.
                self.assertTrue(guest.call(slot, {"op": "VERIFY", "agent_id": "a07", "expected_turns": 1}, 20.0)["ok"])
                self.assertFalse(guest.call(slot, {"op": "VERIFY", "agent_id": "a07", "expected_turns": 2}, 20.0)["ok"])
            finally:
                stop_listener(proxy, proxy_thread)
                stop_listener(guest_srv, guest_thread)
            # No stand-in thread is left in accept() for the tests that follow.
            self.assertFalse(proxy_thread.is_alive(), "the proxy's thread still waits in accept()")
            self.assertFalse(guest_thread.is_alive(), "the guest's thread still waits in accept()")

    def test_a_guest_that_hangs_up_is_an_error(self) -> None:
        with short_tmpdir() as td:

            class Dead:
                def run_guest_cmd(self, agent_id: str, cmd: str, timeout_s: float = 60.0) -> str:
                    return ""

            slot = CodingSandboxSlot(
                agent_id="a09", repo_name="r", repo_src=td, workspace_dir=td,
                sock_path=td / "x", snap_path=td / "s", golden_base_path=td / "g",
            )
            with self.assertRaises(RuntimeError):
                fcr._VsockGuest(Dead()).call(slot, {"op": "PING"}, 1.0)


if __name__ == "__main__":
    unittest.main()
