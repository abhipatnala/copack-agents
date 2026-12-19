"""A stand-in for the vLLM HTTP server, for the harness-sweep tests.

It answers the three calls that benchmarks/vllm_bench.py makes (GET /health,
GET /version, POST /v1/completions) and keeps every request it gets. The
prompt size it reports in `usage` is a known function of the prompt text, so a
test can say what the harness must have measured. It loads no model.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def stub_prompt_tokens(prompt: str, chars_per_token: float) -> int:
    """The token count the stub reports for a prompt."""
    return max(1, math.ceil(len(prompt) / chars_per_token))


class StubVLLM:
    def __init__(
        self,
        chars_per_token: float = 3.2,
        send_usage: bool = True,
        version: str | None = "0.0.0-stub",
        max_model_len: int | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.delay_s = delay_s  # time each completion stays open, to make overlap visible
        self.chars_per_token = chars_per_token
        self.send_usage = send_usage
        self.version = version
        self.max_model_len = max_model_len
        self.on_post: Any = None  # called with the payload of each POST, before the answer
        self.requests: list[dict[str, Any]] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # -- life cycle -----------------------------------------------------------
    def start(self) -> str:
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _json(self, code: int, obj: Any) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                stub._record("GET", self.path, None)
                if self.path == "/health":
                    self._json(200, {})
                elif self.path == "/version" and stub.version is not None:
                    self._json(200, {"version": stub.version})
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                stub._record("POST", self.path, payload)
                if stub.on_post is not None:
                    stub.on_post(payload)
                if self.path != "/v1/completions":
                    self._json(404, {"error": "not found"})
                    return
                with stub._lock:
                    stub.in_flight += 1
                    stub.max_in_flight = max(stub.max_in_flight, stub.in_flight)
                try:
                    if stub.delay_s:
                        time.sleep(stub.delay_s)
                    self._complete(payload)
                finally:
                    with stub._lock:
                        stub.in_flight -= 1

            def _complete(self, payload: dict[str, Any]) -> None:
                p_toks = stub_prompt_tokens(payload["prompt"], stub.chars_per_token)
                out = int(payload.get("max_tokens", 1))
                if stub.max_model_len is not None and p_toks + out > stub.max_model_len:
                    self._json(400, {"error": "prompt is longer than the model context"})
                    return
                usage = {
                    "prompt_tokens": p_toks,
                    "completion_tokens": out,
                    "total_tokens": p_toks + out,
                }
                if not payload.get("stream"):
                    body: dict[str, Any] = {"choices": [{"text": "x" * out}]}
                    if stub.send_usage:
                        body["usage"] = usage
                    self._json(200, body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for _ in range(out):
                    chunk = {"choices": [{"text": "x"}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                want = (payload.get("stream_options") or {}).get("include_usage")
                if want and stub.send_usage:
                    last = {"choices": [], "usage": usage}
                    self.wfile.write(f"data: {json.dumps(last)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    # -- the request log --------------------------------------------------------
    def _record(self, method: str, path: str, payload: dict[str, Any] | None) -> None:
        with self._lock:
            self.requests.append({"method": method, "path": path, "payload": payload})

    def completions(self) -> list[dict[str, Any]]:
        """The payloads of the POST /v1/completions requests, in arrival order."""
        with self._lock:
            return [
                r["payload"]
                for r in self.requests
                if r["method"] == "POST" and r["path"] == "/v1/completions"
            ]

    def clear(self) -> None:
        with self._lock:
            self.requests.clear()
            self.max_in_flight = 0


class _NoSleep:
    """Stands in for the `time` module inside the harness: real clock, no waiting."""

    @staticmethod
    def monotonic() -> float:
        return time.monotonic()

    @staticmethod
    def sleep(_s: float) -> None:
        return


TEST_COMMIT = "ab" * 20


def no_git_env() -> dict[str, str]:
    """What a harness needs to name its commit when these tests run from a tree with no .git.

    An export of the repository has no .git, and a kit ships such a tree: the
    commit then comes from COPACK_COMMIT. In a clone, git gives it and nothing
    is set here, because a COPACK_COMMIT that differs from HEAD stops the run.
    """
    from pathlib import Path

    if (Path(__file__).resolve().parents[1] / ".git").exists():
        return {}
    return {"COPACK_COMMIT": TEST_COMMIT, "COPACK_PATCH_SHA": ""}


def run_harness(
    argv: list[str], env: dict[str, str] | None = None, cwd: str | None = None
) -> tuple[int, str]:
    """Run `python3 -m benchmarks.vllm_bench <argv>` in this process, without its sleeps.

    Returns the exit code and what the harness wrote to stderr. The four host
    columns take their fixed test values (COPACK_PROVENANCE_FAKE=1), and the
    other COPACK_ variables of the caller's shell are left out, then `env` on top.
    """
    import contextlib
    import io
    import os
    from unittest import mock

    from benchmarks import vllm_bench

    clean = {k: v for k, v in os.environ.items() if not k.startswith("COPACK_")}
    full_env = {**clean, "COPACK_PROVENANCE_FAKE": "1", **no_git_env(), **(env or {})}
    global last_stdout
    out, err = io.StringIO(), io.StringIO()
    old_cwd = os.getcwd()
    try:
        if cwd is not None:
            os.chdir(cwd)
        # Uncommitted edits in the developer's tree must not decide these tests, so
        # the check of the tree's diff is off here. DirtyDiffTests runs the real
        # check against a repository of its own.
        with mock.patch.object(vllm_bench, "time", _NoSleep), \
                mock.patch.object(vllm_bench, "check_diff_no_leak", lambda diff: None, create=True), \
                mock.patch.dict(os.environ, full_env, clear=True), \
                mock.patch("sys.argv", ["vllm_bench", *argv]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = vllm_bench.main()
    finally:
        os.chdir(old_cwd)
        last_stdout = out.getvalue()
    return rc, err.getvalue()


last_stdout = ""  # what the last run_harness call printed


def request_line(rec: dict[str, Any], normalise: Any = None) -> str:
    """One request as one JSON line: every field as sent, the prompt as length and digest."""
    payload = rec["payload"]
    out: dict[str, Any] = {"method": rec["method"], "path": rec["path"]}
    if payload is not None:
        prompt = payload.get("prompt", "")
        if normalise is not None:
            prompt = normalise(prompt)
        out["fields"] = {k: payload[k] for k in sorted(payload) if k != "prompt"}
        out["prompt_len"] = len(prompt)
        out["prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return json.dumps(out, sort_keys=True)
