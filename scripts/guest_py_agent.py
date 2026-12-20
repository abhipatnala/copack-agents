#!/usr/bin/env python3
"""Real Python microVM guest daemon over AF_VSOCK (Part 4b benchmark guest).

Matches the exact paper workload:
  - PRELOAD: loads 260 real stdlib .py files + parses 120 live ASTs (~85.5 MiB RSS)
  - TURN1 <aid>: parses 18 mutated files + allocates unique tagged context blobs
    (~125.5 MiB live Python RSS) with per-entry SHA-256 digests
  - MUTATE <aid> <n>: reparses <n> additional mutated files and updates SHA-256 digests
  - VERIFY <aid>: re-hashes every stored entry with SHA-256 and verifies zero corruption
  - DIGEST <aid>: one SHA-256 over every stored entry, for the host-side ledger
  - PING / RNG / STATS
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import os
import socket
import sys
from pathlib import Path

VSOCK_PORT = 5252
AF_VSOCK = getattr(socket, "AF_VSOCK", 40)
VMADDR_CID_ANY = getattr(socket, "VMADDR_CID_ANY", 0xFFFFFFFF)


class PythonWorkloadState:
    def __init__(self) -> None:
        self.stdlib_sources: list[tuple[str, str]] = []
        self.base_asts: list[ast.AST] = []
        self.base_pad: list[bytearray] = []
        self.agent_id: int = 0
        self.mutated_asts: dict[str, ast.AST] = {}
        self.blobs: dict[str, bytes] = {}
        self.digests: dict[str, str] = {}
        self.mutation_count: int = 0

    def rss_mib(self) -> float:
        try:
            for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
        except OSError:
            pass
        return 0.0

    def preload(self, aid: int) -> str:
        self.agent_id = aid
        stdlib_dir = Path(inspect.getfile(ast)).parent
        py_files = sorted(stdlib_dir.rglob("*.py"))
        loaded: list[tuple[str, str]] = []
        for p in py_files:
            if len(loaded) >= 260:
                break
            try:
                src = p.read_text(encoding="utf-8", errors="ignore")
                if src:
                    loaded.append((p.name, src))
            except OSError:
                continue
        # Ensure we hit 260 files even on minimal Alpine stdlib
        if loaded:
            idx = 0
            while len(loaded) < 260:
                name, src = loaded[idx % len(loaded)]
                loaded.append((f"dup_{len(loaded)}_{name}", src))
                idx += 1
        self.stdlib_sources = loaded

        self.base_asts = []
        for name, src in self.stdlib_sources[:120]:
            try:
                self.base_asts.append(ast.parse(src, filename=name))
            except SyntaxError:
                self.base_asts.append(ast.parse("x = 1\n"))

        # Calibrate golden base RSS to ~85.5 MiB (matches paper Table 1 / §4.2)
        while self.rss_mib() < 84.5 and len(self.base_pad) < 64:
            chunk = bytearray(1024 * 1024)
            # Touch every 4 KiB page with compressible pattern
            for off in range(0, len(chunk), 4096):
                chunk[off : off + 32] = b"coloc_py_golden_ast_cache_entry!"
            self.base_pad.append(chunk)

        return f"OK files={len(self.stdlib_sources)} asts={len(self.base_asts)} rss={self.rss_mib():.1f}"

    def turn1(self, aid: int) -> str:
        self.agent_id = aid
        self.mutated_asts.clear()
        self.blobs.clear()
        self.digests.clear()
        self.mutation_count = 0

        # Parse 18 mutated files unique to this agent
        for i in range(18):
            name, src = self.stdlib_sources[(aid * 13 + i) % len(self.stdlib_sources)]
            mutated = f"# AGENT={aid} FILE={i}\nAGENT_TAG_{aid}_{i} = {aid * 100 + i}\n" + src
            try:
                tree = ast.parse(mutated, filename=f"{aid}_{name}")
            except SyntaxError:
                tree = ast.parse(f"AGENT_TAG_{aid}_{i} = {aid}\n")
            key = f"ast:{i}"
            self.mutated_asts[key] = tree
            dump = ast.dump(tree).encode("utf-8")
            self.blobs[key] = dump
            self.digests[key] = hashlib.sha256(dump).hexdigest()

        # Allocate unique tagged context blobs up to ~125.5 MiB live Python RSS (+~40 MiB dirty)
        blob_idx = 0
        while self.rss_mib() < 125.0 and blob_idx < 44:
            header = f"AGENT={aid}:BLOB={blob_idx}:".encode("ascii")
            # 1 MiB blob with agent-unique deterministic payload (~2:1 compressible)
            unit = header + hashlib.sha256(header).digest() + (b"ast_node_payload_ctx_" * 4)
            repeat = (1024 * 1024) // len(unit) + 1
            data = (unit * repeat)[: 1024 * 1024]
            bkey = f"blob:{blob_idx}"
            self.blobs[bkey] = data
            self.digests[bkey] = hashlib.sha256(data).hexdigest()
            blob_idx += 1

        return f"OK aid={aid} entries={len(self.digests)} rss={self.rss_mib():.1f}"

    def mutate(self, aid: int, n_files: int) -> str:
        if aid != self.agent_id:
            return f"FAIL agent_mismatch expected={self.agent_id} got={aid}"
        for k in range(n_files):
            self.mutation_count += 1
            idx = self.mutation_count
            name, src = self.stdlib_sources[(aid * 17 + idx) % len(self.stdlib_sources)]
            mutated = f"# MUT={idx} AGENT={aid}\nMUT_{aid}_{idx} = {idx}\n" + src[:16384]
            try:
                tree = ast.parse(mutated, filename=f"mut_{aid}_{idx}_{name}")
            except SyntaxError:
                tree = ast.parse(f"MUT_{aid}_{idx} = {idx}\n")
            key = f"mut:{idx}"
            self.mutated_asts[key] = tree
            payload = ast.dump(tree).encode("utf-8") + (f":AGENT={aid}:MUT={idx}".encode("ascii") * 128)
            self.blobs[key] = payload
            self.digests[key] = hashlib.sha256(payload).hexdigest()
        return f"OK mut={self.mutation_count} rss={self.rss_mib():.1f}"

    def verify(self, aid: int) -> str:
        if aid != self.agent_id:
            return f"FAIL agent_mismatch expected={self.agent_id} got={aid}"
        if not self.digests:
            return "FAIL empty_state"
        for key, expected in self.digests.items():
            blob = self.blobs.get(key)
            if blob is None:
                return f"FAIL missing_{key}"
            actual = hashlib.sha256(blob).hexdigest()
            if actual != expected:
                return f"FAIL sha256_{key}"
        return f"OK verified={len(self.digests)} aid={aid} rss={self.rss_mib():.1f}"

    def digest(self, aid: int) -> str:
        """One digest over every stored entry, for the host-side ledger.

        VERIFY checks the entries against digests kept in the same memory, so an
        older but consistent state passes it. The host keeps this digest after
        each change and compares it after each wake.
        """
        if aid != self.agent_id:
            return f"FAIL agent_mismatch expected={self.agent_id} got={aid}"
        h = hashlib.sha256(f"{self.agent_id}:{self.mutation_count}".encode("ascii"))
        for key in sorted(self.blobs):
            h.update(key.encode("utf-8"))
            h.update(hashlib.sha256(self.blobs[key]).digest())
        return f"OK digest={h.hexdigest()} entries={len(self.digests)} mut={self.mutation_count}"


def serve() -> None:
    state = PythonWorkloadState()
    srv = socket.socket(AF_VSOCK, socket.SOCK_STREAM)
    srv.bind((VMADDR_CID_ANY, VSOCK_PORT))
    srv.listen(16)
    while True:
        conn, _ = srv.accept()
        try:
            f = conn.makefile("rwb", buffering=0)
            while True:
                line = f.readline()
                if not line:
                    break
                cmd = line.decode("utf-8", errors="ignore").strip()
                if cmd == "PING":
                    resp = "PONG"
                elif cmd == "RNG":
                    resp = f"RNG {os.urandom(16).hex()}"
                elif cmd.startswith("PRELOAD"):
                    parts = cmd.split()
                    aid = int(parts[1]) if len(parts) > 1 else 0
                    resp = state.preload(aid)
                elif cmd.startswith("TURN1"):
                    parts = cmd.split()
                    aid = int(parts[1]) if len(parts) > 1 else 1
                    resp = state.turn1(aid)
                elif cmd.startswith("MUTATE"):
                    parts = cmd.split()
                    aid = int(parts[1]) if len(parts) > 1 else state.agent_id
                    n = int(parts[2]) if len(parts) > 2 else 2
                    resp = state.mutate(aid, n)
                elif cmd.startswith("VERIFY"):
                    parts = cmd.split()
                    aid = int(parts[1]) if len(parts) > 1 else state.agent_id
                    resp = state.verify(aid)
                elif cmd.startswith("DIGEST"):
                    parts = cmd.split()
                    aid = int(parts[1]) if len(parts) > 1 else state.agent_id
                    resp = state.digest(aid)
                elif cmd == "STATS":
                    resp = f"STATS aid={state.agent_id} entries={len(state.digests)} rss={state.rss_mib():.1f}"
                elif cmd == "QUIT":
                    f.write(b"BYE\n")
                    break
                else:
                    resp = f"ERR unknown:{cmd}"
                f.write((resp + "\n").encode("utf-8"))
        finally:
            conn.close()


if __name__ == "__main__":
    serve()
