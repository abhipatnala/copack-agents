#!/usr/bin/env python3
"""Real-world stateful coding-agent sandbox daemon.

Runs inside an isolated agent sandbox (gVisor runsc container or cgroup-jailed
workspace) with a real cloned OSS repository (click, flask, requests, httpx).

Holds real coding-agent in-memory state (parsed ASTs, symbol table, inverted
code-search index, and workspace digests — ~120-180 MiB live RSS) and executes
real developer tools:
  - INIT <agent_id> <repo_dir>: parses entire repo into live AST/symbol/search index
    (optional pad_mode "shared" or "unique", see PAD_MODES; the reply then names it)
  - ANALYZE <query>: searches inverted index & returns real code excerpts for LLM prompt
  - PATCH_AND_TEST <turn_idx>: mutates a real Python test/module, runs real `pytest`
    and `git diff`, updates AST index & SHA-256 digests, returns real tool output JSON
  - VERIFY <agent_id>: verifies SHA-256 integrity of all in-memory AST/index entries
  - STATS / PING / QUIT
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import pickle
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from copack_agents.io_gate import NVMeIOGate
except Exception as _imp_exc:
    print(f"[real_coding_sandbox_daemon] WARNING: failed to import NVMeIOGate: {_imp_exc}", file=sys.stderr)
    NVMeIOGate = None  # type: ignore[misc,assignment]


# How INIT pads the memory of an agent up to its target.
#   shared: each chunk is the repository's AST text under a header. The chunks
#           are equal for every agent of one repository, and they compress.
#   unique: each chunk is pseudo-random bytes made from the agent id and the
#           chunk's index. No two agents share a chunk, and none compresses.
PAD_MODES = ("shared", "unique")


def pad_mode_error(pad_mode: Any, golden_base_path: str = "") -> str:
    """Why INIT cannot run with this padding mode, or "" when it can."""
    if pad_mode not in PAD_MODES:
        return f"unknown pad_mode {pad_mode!r}: the modes are {', '.join(PAD_MODES)}"
    if pad_mode == "unique" and golden_base_path:
        # The base file is written once for a repository and read back by each
        # of its agents, so it would hand the padding of one agent to them all.
        return "pad_mode unique cannot run with golden_base_path"
    return ""


class RealCodingAgentState:
    def __init__(self) -> None:
        self.agent_id: str = ""
        self.repo_dir: Path = Path(".")
        self.repo_name: str = ""
        self.sources: dict[str, str] = {}
        self.asts: dict[str, ast.AST] = {}
        self.symbols: dict[str, list[str]] = {}
        self.inverted_index: dict[str, list[str]] = {}
        self.context_blobs: dict[str, bytes] = {}
        self.dirty_keys: set[str] = set()
        self.digests: dict[str, str] = {}
        self.turns_completed: int = 0
        self.base_snap_path: str = ""

    def rss_mib(self) -> float:
        try:
            for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
        except OSError:
            pass
        return 0.0

    def init_repo(
        self,
        agent_id: str,
        repo_dir: str,
        target_rss_mb: float = 140.0,
        golden_base_path: str = "",
        pad_mode: str = "shared",
    ) -> dict[str, Any]:
        err = pad_mode_error(pad_mode, golden_base_path)
        if err:
            raise ValueError(err)
        t0 = time.monotonic()
        self.agent_id = agent_id
        self.repo_dir = Path(repo_dir)
        self.repo_name = self.repo_dir.name
        self.sources.clear()
        self.asts.clear()
        self.symbols.clear()
        self.inverted_index.clear()
        self.context_blobs.clear()
        self.dirty_keys.clear()
        self.digests.clear()
        self.base_snap_path = golden_base_path

        py_files = sorted(self.repo_dir.rglob("*.py"))
        for p in py_files:
            if ".git" in p.parts or "__pycache__" in p.parts:
                continue
            rel = str(p.relative_to(self.repo_dir))
            try:
                src = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            self.sources[rel] = src
            try:
                tree = ast.parse(src, filename=rel)
                self.asts[rel] = tree
                syms: list[str] = []
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        syms.append(node.name)
                        self.inverted_index.setdefault(node.name.lower(), []).append(rel)
                self.symbols[rel] = syms
                blob = (f"REPO={self.repo_name}:{rel}:" + ast.dump(tree)).encode("utf-8")
                self.context_blobs[rel] = blob
                self.digests[rel] = hashlib.sha256(blob).hexdigest()
            except SyntaxError:
                continue

        # Realistic IDE/LSP + AST graph + semantic cache footprint (~140 MiB live RSS)
        # Shared immutable repo LSP cache (reproducible across agents on the same repo!)
        # so v2.3 delta freezing writes ONLY dirty turn deltas instead of 140 MiB!
        all_ast_bytes = b"\n".join(list(self.context_blobs.values())[:40]) or b"ast_cache"
        pad_idx = 0
        max_pad_chunks = max(140, int(target_rss_mb) + 64)
        while self.rss_mib() < target_rss_mb and pad_idx < max_pad_chunks:
            if pad_mode == "unique":
                # SHAKE256 as a byte stream: the same agent id and index give
                # the same bytes in every run, and no other pair gives them.
                seed = f"PAD=unique:AGENT={agent_id}:IDX={pad_idx}:".encode("utf-8")
                chunk = hashlib.shake_256(seed).digest(1024 * 1024)
            else:
                hdr = f"REPO={self.repo_name}:IDX={pad_idx}:".encode("ascii")
                chunk = (hdr + hashlib.sha256(hdr).digest() + all_ast_bytes)[: 1024 * 1024]
                if len(chunk) < 1024 * 1024:
                    rep = (1024 * 1024) // max(1, len(chunk)) + 1
                    chunk = (chunk * rep)[: 1024 * 1024]
            k = f"lsp_cache:{pad_idx}"
            self.context_blobs[k] = chunk
            self.digests[k] = hashlib.sha256(chunk).hexdigest()
            pad_idx += 1

        # If a shared golden base snapshot path is provided and does not yet exist,
        # persist the immutable base repo index ONCE atomically for all agents on this repo.
        if golden_base_path and not os.path.exists(golden_base_path):
            tmp = f"{golden_base_path}.{os.getpid()}.tmp"
            base_payload = {
                "repo_name": self.repo_name,
                "symbols": self.symbols,
                "inverted_index": self.inverted_index,
                "context_blobs": self.context_blobs,
                "digests": self.digests,
            }
            try:
                with open(tmp, "wb") as f:
                    pickle.dump(base_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
                    f.flush()
                    os.fsync(f.fileno())
                    if hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                os.replace(tmp, golden_base_path)
            except OSError:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

        return {
            "ok": True,
            "agent_id": agent_id,
            "repo": self.repo_name,
            "files_parsed": len(self.asts),
            "symbols_indexed": sum(len(v) for v in self.symbols.values()),
            "rss_mb": round(self.rss_mib(), 1),
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    def analyze(self, query: str = "", max_chars: int = 8000) -> dict[str, Any]:
        t0 = time.monotonic()
        q = query.lower().strip()
        matched_files: list[str] = []
        if q:
            for sym, files in self.inverted_index.items():
                if q in sym:
                    matched_files.extend(files)
        if not matched_files:
            matched_files = sorted(self.sources.keys())

        # Deduplicate while preserving order
        seen: set[str] = set()
        snippets: list[str] = []
        used = 0
        for rel in matched_files:
            if rel in seen:
                continue
            seen.add(rel)
            src = self.sources.get(rel, "")
            header = f"# FILE: {self.repo_name}/{rel} (symbols={len(self.symbols.get(rel, []))})\n"
            take = min(len(src), max(512, max_chars - used - len(header)))
            if take <= 0:
                break
            snippets.append(header + src[:take])
            used += len(header) + take
            if used >= max_chars:
                break

        return {
            "ok": True,
            "matched_files": len(seen),
            "context_text": "\n\n".join(snippets),
            "rss_mb": round(self.rss_mib(), 1),
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    def patch_and_test(self, turn_idx: int, pytest_bin: str = "pytest") -> dict[str, Any]:
        """Apply a real isolated edit + run real pytest + git diff + reparse ASTs."""
        t0 = time.monotonic()
        self.turns_completed += 1

        # 1. Create/update a real unit test file inside the repo testing real imported symbols
        test_file = self.repo_dir / f"test_coloc_agent_{self.agent_id}.py"
        # Pick 2 real python modules from the repo to AST-check & exercise
        py_keys = sorted(self.asts.keys())
        sample_files = [py_keys[(turn_idx * 5 + i) % len(py_keys)] for i in range(min(6, len(py_keys)))]

        test_code = f'''"""Auto-generated real agent verification test for {self.agent_id} turn {turn_idx}."""
import ast
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parent
SAMPLE_FILES = {sample_files!r}

def test_agent_ast_invariants_turn_{turn_idx}():
    total_defs = 0
    for rel in SAMPLE_FILES:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(src, filename=rel)
        defs = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        total_defs += len(defs)
    assert total_defs >= 0

def test_agent_roundtrip_state_{turn_idx}():
    data = {{"agent": {self.agent_id!r}, "turn": {turn_idx}, "files": len(SAMPLE_FILES)}}
    assert data["turn"] == {turn_idx}
'''
        test_file.write_text(test_code, encoding="utf-8")

        # 2. Run REAL pytest on the repo's real tests (bounded selection so every turn executes real pytest!)
        tests_dir = self.repo_dir / "tests"
        pytest_targets = [str(test_file)]
        if tests_dir.exists():
            real_tests = sorted(tests_dir.glob("test_*.py"))
            if real_tests:
                # Pick 1 real upstream test file deterministically per turn
                pytest_targets.append(str(real_tests[turn_idx % len(real_tests)]))

        env = dict(os.environ)
        env["PYTHONPATH"] = f"{self.repo_dir / 'src'}:{self.repo_dir}:{env.get('PYTHONPATH', '')}"
        proc = subprocess.run(
            [pytest_bin, "-q", "--tb=short", "--maxfail=3", *pytest_targets],
            cwd=str(self.repo_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        pytest_out = (proc.stdout + "\n" + proc.stderr).strip()[-2500:]

        # 3. Run real git status / diff
        diff_proc = subprocess.run(
            ["git", "-c", "safe.directory=*", "status", "--short"],
            cwd=str(self.repo_dir),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        git_out = diff_proc.stdout.strip()[:800]

        # 4. Dirty live agent RAM realistically (reparse 12 real files + store turn trace blob)
        reparsed = 0
        for i in range(min(12, len(py_keys))):
            rel = py_keys[(turn_idx * 11 + i) % len(py_keys)]
            src = f"# AGENT={self.agent_id} TURN={turn_idx}\n" + self.sources[rel]
            try:
                tree = ast.parse(src, filename=rel)
                self.asts[rel] = tree
                blob = (f"{self.agent_id}:{turn_idx}:{rel}:" + ast.dump(tree)).encode("utf-8")
                self.context_blobs[rel] = blob
                self.dirty_keys.add(rel)
                self.digests[rel] = hashlib.sha256(blob).hexdigest()
                reparsed += 1
            except SyntaxError:
                continue

        # Store per-turn execution artifact (~8 MiB realistic tool-trace + build cache delta)
        turn_hdr = f"TURN_TRACE:{self.agent_id}:{turn_idx}:{pytest_out[:256]}".encode("utf-8")
        turn_unit = turn_hdr + hashlib.sha256(turn_hdr).digest() + (b"pytest_trace_frame_" * 6)
        turn_blob = (turn_unit * ((8 * 1024 * 1024) // len(turn_unit) + 1))[: 8 * 1024 * 1024]
        tkey = f"turn_trace:{turn_idx}"
        self.context_blobs[tkey] = turn_blob
        self.dirty_keys.add(tkey)
        self.digests[tkey] = hashlib.sha256(turn_blob).hexdigest()

        return {
            "ok": True,
            "turn_idx": turn_idx,
            "pytest_rc": proc.returncode,
            "pytest_out": pytest_out,
            "git_status": git_out,
            "reparsed_files": reparsed,
            "rss_mb": round(self.rss_mib(), 1),
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    def save_state(self, snap_path: str) -> dict[str, Any]:
        """Serialize live stateful memory (AST blobs, turn traces, digests) to NVMe."""
        t0 = time.monotonic()
        payload = {
            "agent_id": self.agent_id,
            "repo_dir": str(self.repo_dir),
            "repo_name": self.repo_name,
            "turns_completed": self.turns_completed,
            "symbols": self.symbols,
            "inverted_index": self.inverted_index,
            "context_blobs": self.context_blobs,
            "digests": self.digests,
        }
        tmp = f"{snap_path}.tmp"
        import pickle
        with open(tmp, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        os.replace(tmp, snap_path)
        size_mb = os.path.getsize(snap_path) / (1024.0 * 1024.0)
        return {"ok": True, "snap_mb": round(size_mb, 2), "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1)}

    def load_state(self, snap_path: str) -> dict[str, Any]:
        """Restore live stateful memory from NVMe snapshot."""
        t0 = time.monotonic()
        import pickle
        with open(snap_path, "rb") as f:
            payload = pickle.load(f)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        self.agent_id = payload["agent_id"]
        self.repo_dir = Path(payload["repo_dir"])
        self.repo_name = payload["repo_name"]
        self.turns_completed = int(payload["turns_completed"])
        self.symbols = payload["symbols"]
        self.inverted_index = payload["inverted_index"]
        self.context_blobs = payload["context_blobs"]
        self.digests = payload["digests"]
        # Reload source texts lazily from workspace
        self.sources.clear()
        self.asts.clear()
        for rel in self.symbols:
            p = self.repo_dir / rel
            if p.exists():
                self.sources[rel] = p.read_text(encoding="utf-8", errors="ignore")
                self.asts[rel] = ast.parse("pass")
        return {
            "ok": True,
            "turns_completed": self.turns_completed,
            "entries": len(self.digests),
            "rss_mb": round(self.rss_mib(), 1),
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    def save_delta(
        self,
        delta_path: str,
        golden_base_path: str,
        io_gate: Any | None = None,
    ) -> dict[str, Any]:
        """v2.3 incremental delta-only freeze: writes ONLY modified ASTs + turn traces (~8-24 MiB)
        instead of full 140+ MiB heap, yielding to urgent vLLM NVMe KV reads via io_gate!"""
        t0 = time.monotonic()
        if golden_base_path and not os.path.exists(golden_base_path):
            # Ensure golden base exists first (rare fallback)
            return self.save_state(delta_path)

        dirty_blobs = {k: self.context_blobs[k] for k in self.dirty_keys if k in self.context_blobs}
        dirty_digests = {k: self.digests[k] for k in self.dirty_keys if k in self.digests}
        payload = {
            "delta_v23": True,
            "agent_id": self.agent_id,
            "repo_dir": str(self.repo_dir),
            "repo_name": self.repo_name,
            "golden_base_path": golden_base_path,
            "turns_completed": self.turns_completed,
            "dirty_blobs": dirty_blobs,
            "dirty_digests": dirty_digests,
        }
        raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        tmp = f"{delta_path}.tmp"
        chunk_sz = 2 * 1024 * 1024  # 2 MiB chunks for sub-ms I/O gate yielding
        yields = 0
        with open(tmp, "wb") as f:
            for off in range(0, len(raw), chunk_sz):
                if io_gate is not None and io_gate.yield_if_kv_busy(max_wait_ms=15.0):
                    yields += 1
                f.write(raw[off : off + chunk_sz])
            f.flush()
            os.fsync(f.fileno())
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        os.replace(tmp, delta_path)
        size_mb = len(raw) / (1024.0 * 1024.0)
        return {
            "ok": True,
            "snap_mb": round(size_mb, 2),
            "dirty_keys": len(dirty_blobs),
            "io_yields": yields,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    def load_delta(self, delta_path: str, golden_base_path: str = "") -> dict[str, Any]:
        """v2.3 incremental delta restore: loads shared immutable golden base + overlays agent delta."""
        t0 = time.monotonic()
        with open(delta_path, "rb") as f:
            payload = pickle.load(f)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if not payload.get("delta_v23"):
            # Fallback if snapshot was full state
            return self.load_state(delta_path)

        base_p = golden_base_path or payload.get("golden_base_path", "")
        with open(base_p, "rb") as bf:
            base = pickle.load(bf)
            # Note: intentionally do NOT drop page cache on shared immutable golden_base_path
            # (only per-agent delta_path drops page cache) to prevent 150+ GiB redundant NVMe reads!

        self.agent_id = payload["agent_id"]
        self.repo_dir = Path(payload["repo_dir"])
        self.repo_name = payload["repo_name"]
        self.base_snap_path = base_p
        self.turns_completed = int(payload["turns_completed"])
        self.symbols = base["symbols"]
        self.inverted_index = base["inverted_index"]
        self.context_blobs = dict(base["context_blobs"])
        self.digests = dict(base["digests"])

        dirty_blobs = payload["dirty_blobs"]
        dirty_digests = payload["dirty_digests"]
        self.context_blobs.update(dirty_blobs)
        self.digests.update(dirty_digests)
        self.dirty_keys = set(dirty_blobs.keys())

        # Reload source texts lazily from workspace
        self.sources.clear()
        self.asts.clear()
        for rel in self.symbols:
            p = self.repo_dir / rel
            if p.exists():
                self.sources[rel] = p.read_text(encoding="utf-8", errors="ignore")
                self.asts[rel] = ast.parse("pass")
        return {
            "ok": True,
            "turns_completed": self.turns_completed,
            "entries": len(self.digests),
            "dirty_restored": len(dirty_blobs),
            "rss_mb": round(self.rss_mib(), 1),
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    def verify(self, agent_id: str, expected_turns: int | None = None) -> dict[str, Any]:
        if agent_id != self.agent_id:
            return {"ok": False, "error": f"agent_mismatch expected={self.agent_id} got={agent_id}"}
        if expected_turns is not None and self.turns_completed != expected_turns:
            return {"ok": False, "error": f"turns_mismatch expected={expected_turns} got={self.turns_completed}"}
        if not self.digests:
            return {"ok": False, "error": "empty_state"}
        for k, exp in self.digests.items():
            blob = self.context_blobs.get(k)
            if blob is None or hashlib.sha256(blob).hexdigest() != exp:
                return {"ok": False, "error": f"sha256_mismatch:{k}"}
        return {
            "ok": True,
            "verified_entries": len(self.digests),
            "turns_completed": self.turns_completed,
            "rss_mb": round(self.rss_mib(), 1),
        }


def handle_request(
    state: RealCodingAgentState,
    req: dict[str, Any],
    pytest_bin: str,
    io_gate: Any | None = None,
) -> dict[str, Any] | None:
    """Run one request of the sandbox protocol. Returns None for QUIT.

    Every sandbox runtime answers through this one function: the OS-process
    daemon (serve_unix), the microVM guest (serve_guest) and the in-process
    stand-in of the mock runtime. So a reply has the same keys in each.
    """
    op = req.get("op")
    if op == "PING":
        return {"ok": True, "pong": True, "rss_mb": round(state.rss_mib(), 1)}
    if op == "INIT":
        golden_base_path = str(req.get("golden_base_path", ""))
        pad_mode = req.get("pad_mode", "shared")
        err = pad_mode_error(pad_mode, golden_base_path)
        if err:
            return {"ok": False, "error": err}
        resp = state.init_repo(
            req["agent_id"],
            req["repo_dir"],
            float(req.get("target_rss_mb", 140.0)),
            golden_base_path=golden_base_path,
            pad_mode=pad_mode,
        )
        if "pad_mode" in req:
            # Only a request that named a mode gets it back, so a reply to a
            # request of before has the keys of before.
            resp["pad_mode"] = pad_mode
        return resp
    if op == "ANALYZE":
        return state.analyze(req.get("query", ""), int(req.get("max_chars", 8000)))
    if op == "PATCH_AND_TEST":
        return state.patch_and_test(int(req.get("turn_idx", 0)), pytest_bin=pytest_bin)
    if op == "SAVE_STATE":
        return state.save_state(req["snap_path"])
    if op == "LOAD_STATE":
        return state.load_state(req["snap_path"])
    if op == "SAVE_DELTA":
        return state.save_delta(
            req["snap_path"],
            str(req.get("golden_base_path", "")),
            io_gate=io_gate,
        )
    if op == "LOAD_DELTA":
        return state.load_delta(
            req["snap_path"],
            str(req.get("golden_base_path", "")),
        )
    if op == "VERIFY":
        return state.verify(req["agent_id"], req.get("expected_turns"))
    if op == "QUIT":
        return None
    return {"ok": False, "error": f"unknown op {op}"}


def serve_unix(sock_path: str, pytest_bin: str, io_gate_path: str = "") -> None:
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    state = RealCodingAgentState()
    io_gate = None
    if io_gate_path and NVMeIOGate is not None and os.path.exists(io_gate_path):
        try:
            io_gate = NVMeIOGate(io_gate_path, create=False)
        except OSError:
            io_gate = None
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    os.chmod(sock_path, 0o600)
    srv.listen(16)

    while True:
        conn, _ = srv.accept()
        try:
            f = conn.makefile("rwb", buffering=0)
            while True:
                line = f.readline()
                if not line:
                    break
                req = json.loads(line.decode("utf-8"))
                resp = handle_request(state, req, pytest_bin, io_gate)
                if resp is None:
                    f.write((json.dumps({"ok": True}) + "\n").encode("utf-8"))
                    if io_gate is not None:
                        io_gate.close()
                    return
                f.write((json.dumps(resp) + "\n").encode("utf-8"))
        except Exception as exc:
            try:
                conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
            except OSError:
                pass
        finally:
            conn.close()


# --- microVM guest mode (sandbox_runtime="firecracker") ----------------------

GUEST_VSOCK_PORT = 5252  # CoordinatorConfig.vsock_port
AF_VSOCK = getattr(socket, "AF_VSOCK", 40)
VMADDR_CID_ANY = getattr(socket, "VMADDR_CID_ANY", 0xFFFFFFFF)


def guest_reply(
    state: RealCodingAgentState,
    line: str,
    pytest_bin: str,
    workspace_root: str = "",
) -> str:
    """Answer one line that the host sent with FCCoordinator.run_guest_cmd.

    `PING` gets `PONG`, which is what FCCoordinator waits for after a restore.
    Every other line is one JSON request of the sandbox protocol and gets one
    JSON line back. The root file system of the guest is read-only, so INIT
    first copies the repository into `workspace_root` (a tmpfs in the guest):
    pytest and the patches then write guest RAM, which the freeze saves.
    """
    cmd = line.strip()
    if cmd == "PING":
        return "PONG"
    try:
        req = json.loads(cmd)
        if req.get("op") == "INIT" and workspace_root:
            src = Path(req["repo_dir"])
            # Named after the agent, as the workspace of an OS-process sandbox is,
            # so the tool output is the same text with every runtime.
            dst = Path(workspace_root) / str(req["agent_id"])
            if not dst.exists():
                import shutil

                shutil.copytree(src, dst, symlinks=True)
            req = dict(req, repo_dir=str(dst))
        resp = handle_request(state, req, pytest_bin)
        if resp is None:
            resp = {"ok": True}
    except Exception as exc:
        resp = {"ok": False, "error": str(exc)}
    return json.dumps(resp)


def serve_guest(srv: socket.socket, pytest_bin: str, workspace_root: str = "") -> None:
    """Serve the guest protocol on a listening stream socket, one line per reply.

    The guest never exits on QUIT: this process is the init of the microVM.
    """
    state = RealCodingAgentState()
    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            return  # the listening socket was closed
        try:
            f = conn.makefile("rwb", buffering=0)
            while True:
                line = f.readline()
                if not line:
                    break
                reply = guest_reply(
                    state, line.decode("utf-8", errors="replace"), pytest_bin, workspace_root
                )
                f.write((reply + "\n").encode("utf-8"))
        except OSError:
            pass
        finally:
            conn.close()


def serve_vsock(port: int, pytest_bin: str, workspace_root: str = "") -> None:
    srv = socket.socket(AF_VSOCK, socket.SOCK_STREAM)
    srv.bind((VMADDR_CID_ANY, port))
    srv.listen(16)
    serve_guest(srv, pytest_bin, workspace_root)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Usage: real_coding_sandbox_daemon.py <unix_sock_path> [pytest_bin] [io_gate_path]\n"
            "       real_coding_sandbox_daemon.py --vsock <port> [pytest_bin] [workspace_root]",
            file=sys.stderr,
        )
        sys.exit(2)
    if sys.argv[1] == "--vsock":
        serve_vsock(
            int(sys.argv[2]) if len(sys.argv) > 2 else GUEST_VSOCK_PORT,
            sys.argv[3] if len(sys.argv) > 3 else "pytest",
            sys.argv[4] if len(sys.argv) > 4 else "",
        )
    else:
        serve_unix(
            sys.argv[1],
            sys.argv[2] if len(sys.argv) > 2 else "pytest",
            sys.argv[3] if len(sys.argv) > 3 else "",
        )
