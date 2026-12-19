"""The row's `server` is what the server says it is in GET /version."""

from __future__ import annotations

import http.server
import json
import threading
import unittest

import benchmarks.messy_real_world_stress as messy

from fleet_llm_standin_support import Server, write_fleet
from fleet_vm_support import small_fleet
from test_harness_fc_support import StubLLM, short_tmpdir


class _Version(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        del args

    def do_GET(self) -> None:  # noqa: N802
        body = self.server.body  # type: ignore[attr-defined]
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def name_for(body: bytes) -> str:
    """fetch_server_name against a server whose GET /version answers `body`."""
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Version)
    srv.body = body  # type: ignore[attr-defined]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        return messy.fetch_server_name(f"http://127.0.0.1:{srv.server_address[1]}")
    finally:
        srv.shutdown()
        srv.server_close()


class TestServerName(unittest.TestCase):
    def test_a_stand_in_names_itself_and_a_real_server_is_vllm(self) -> None:
        with short_tmpdir() as td:
            path = write_fleet(td / "f.json", small_fleet(1, calls=1))
            with Server(path, td / "standin.jsonl") as server:
                self.assertEqual(messy.fetch_server_name(server.url), "llm_standin")
        # A body with no `server` field is a real server's: vLLM names only its version.
        with StubLLM() as llm:
            self.assertEqual(messy.fetch_server_name(llm.base_url), "vllm")
        self.assertEqual(name_for(json.dumps({"version": "0.35.0"}).encode()), "vllm")

    def test_a_server_that_does_not_say_what_it_is_is_not_written_as_vllm(self) -> None:
        for body in (b"not json", b"[1]", b'{"server": 7}', b'{"server": "Has Space"}', b'{"server": ""}',
                     json.dumps({"server": "x" * 25}).encode()):
            self.assertEqual(name_for(body), "unknown", body)
        # No server at the address at all.
        with StubLLM() as llm:
            gone = llm.base_url
        self.assertEqual(messy.fetch_server_name(gone), "unknown")

    def test_the_row_takes_the_name(self) -> None:
        cell = messy.resolve_cell("delta", evict="none", sched="fcfs", io_gate=False, sandbox_runtime="mock")
        git = {"commit": "0" * 40, "dirty": 0, "patch_sha": "", "diff": ""}
        kwargs = dict(git=git, fleet_n=1, workload_id="w")
        self.assertEqual(messy.provenance(1, cell, **kwargs)["server"], "vllm")
        self.assertEqual(messy.provenance(1, cell, server="llm_standin", **kwargs)["server"], "llm_standin")


if __name__ == "__main__":
    unittest.main()
