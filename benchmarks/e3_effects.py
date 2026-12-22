"""The host's side of the guest's effect request (E3).

A step of an agent can have an effect outside its VM, such as a tool call that
did something on another system. A snapshot does not hold that effect. When a
VM comes back in an earlier state, the guest does not know that the step was
applied, and asks for it again. This module is the outside system: it applies
each request and keeps a log, so that a run can count the steps that were
applied twice.

The C guest (csrc/memtouch_vsock.c) asks on the connection of the command
`EFFECT <agent> <n|NEXT> [KEY]`, before its reply:

    guest: EFFECT_REQ <agent> <n> <key or ->
    host:  EFFECT_ACK <agent> <n> <effect id>     or     EFFECT_NAK <reason>

The guest keeps the effect id in its memory. For a step whose id it holds it
asks nobody. So the host sees a second request for a step only when the
guest's memory lost the first answer.

`EffectLog` has two modes:

  every   Each request is applied. A second request for the same (agent, n)
          is applied again, and its line says `double`. A request that carries
          an idempotence key is the exception: a key that the log has seen is
          answered with the effect of its first request, and nothing is applied.
  once    Each (agent, n) is applied once. A later request for it is answered
          with the first effect, with or without a key.

The log is a file of JSON lines, one for each request, synced after each line.
One writer owns a log file: it takes an exclusive lock on the file before it
reads it, and a second writer is refused (`LogBusy`). So is a child of
`fork()`, which shares the open file: only the process that opened the log
may apply. A write that is short
or a sync that fails ends the log (`LogBroken`): that request gets no answer,
and every later one is refused, because the counts and the file no longer
agree. Standard library only.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import socket
import threading
import time
from dataclasses import dataclass
from pathlib import Path

MODES = ("every", "once")
# The guest's rule for an agent and an effect id, and a longer one for a key
# (the guest's key is <agent>.<n>).
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,30}")
_KEY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}")
_NUMBER_RE = re.compile(r"0|[1-9][0-9]{0,19}")
_MAX_N = (1 << 64) - 1


class LogBusy(RuntimeError):
    """Another writer holds the log file."""


class LogBroken(OSError):
    """A line did not reach the disk whole. The log takes no more requests."""


@dataclass(frozen=True)
class Applied:
    """The host's answer to one request."""

    effect_id: str
    applied: bool  # False: answered with an earlier effect, nothing was applied
    double: bool  # True: this (agent, n) had been applied before, and was applied again


class EffectLog:
    """The effects that the host applied, by (agent, n), with their log file.

    An existing file is read first, so a new process goes on where the last
    one stopped. A line that is not whole JSON (a write that a crash cut) is
    not a request: `torn_lines` counts such lines, and the next line starts on
    a line of its own. The guest got no answer to a request of a torn line.
    """

    def __init__(self, path: Path, mode: str = "every") -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}: one of {', '.join(MODES)}")
        self.path = Path(path)
        self.mode = mode
        self.requests = 0
        self.torn_lines = 0
        self._ids: dict[tuple[str, int], list[str]] = {}  # the effects applied for a step, in order
        self._keys: dict[str, tuple[str, int, str]] = {}  # key -> (agent, n, effect id)
        self._lock = threading.Lock()
        self._broken: OSError | None = None
        self._pid = os.getpid()  # the one process that may apply
        self._fd = os.open(str(self.path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            # The lock comes before the read, so the counts are those of the whole file.
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise LogBusy(f"{self.path}: another writer holds this effect log") from exc
            if not self._load():
                self._write_whole(b"\n")
            self._sync_folder()
        except BaseException:
            self.close()
            raise

    def _load(self) -> bool:
        """Take in the file's lines. False if the file does not end with a line end."""
        if not self.path.exists():
            return True
        data = self.path.read_bytes()
        for number, raw in enumerate(data.split(b"\n"), start=1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                self.torn_lines += 1
                continue
            try:
                agent, n, key = row["agent"], int(row["n"]), row["key"]
                effect_id, applied = row["effect_id"], bool(row["applied"])
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{self.path}: line {number} is not a line of an effect log") from exc
            self.requests += 1
            if applied:
                self._ids.setdefault((agent, n), []).append(effect_id)
            if key is not None and key not in self._keys:
                self._keys[key] = (agent, n, effect_id)
        return data == b"" or data.endswith(b"\n")

    def _write_whole(self, data: bytes) -> None:
        """Write and sync data, or end the log. A short write is an error, not a retry:
        what reached the file is a torn line, which a reader counts as one."""
        try:
            written = os.write(self._fd, data)
            if written != len(data):
                raise LogBroken(f"{self.path}: {written} of {len(data)} bytes written")
            os.fsync(self._fd)
        except OSError as exc:
            self._broken = exc
            raise

    def _sync_folder(self) -> None:
        fd = os.open(str(self.path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def apply(self, agent: str, n: int, key: str | None = None) -> Applied:
        """Take one request for step n of the agent, log it, and answer it."""
        # A child of fork() shares the open file and its lock, so the lock does not
        # stop it. The test comes before the object's own lock, which a fork can
        # copy in the held state.
        if os.getpid() != self._pid:
            raise LogBusy(f"{self.path}: another process opened this effect log (pid {self._pid})")
        if not isinstance(agent, str) or _NAME_RE.fullmatch(agent) is None:
            raise ValueError(f"bad agent {agent!r}")
        if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= _MAX_N:
            raise ValueError(f"bad step number {n!r}")
        if key is not None and (not isinstance(key, str) or _KEY_RE.fullmatch(key) is None):
            raise ValueError(f"bad idempotence key {key!r}")
        with self._lock:
            if self._broken is not None:
                raise LogBroken(f"{self.path}: the log ended after an earlier write failed") from self._broken
            if self._fd < 0:
                raise LogBroken(f"{self.path}: the log is closed")
            step = (agent, n)
            earlier = self._ids.get(step, [])
            known = self._keys.get(key) if key is not None else None
            if known is not None and known[:2] != step:
                raise ValueError(f"the idempotence key {key!r} belongs to step {known[1]} of {known[0]}")
            seq = self.requests + 1
            if self.mode == "once" and earlier:
                answer = Applied(earlier[0], applied=False, double=False)
            elif known is not None:
                answer = Applied(known[2], applied=False, double=False)
            else:
                answer = Applied(f"e{seq}", applied=True, double=bool(earlier))
            row = {
                "seq": seq, "ts": round(time.time(), 6), "mode": self.mode, "agent": agent, "n": n,
                "key": key, "applied": answer.applied, "double": answer.double, "effect_id": answer.effect_id,
            }
            # The line is on the disk before the guest gets its answer. If it is
            # not, the error goes up and the guest gets no answer.
            self._write_whole((json.dumps(row, sort_keys=True) + "\n").encode("ascii"))
            self.requests = seq
            if answer.applied:
                self._ids.setdefault(step, []).append(answer.effect_id)
            if key is not None and known is None:
                self._keys[key] = (agent, n, answer.effect_id)
            return answer

    def doubles(self) -> list[tuple[str, int, int]]:
        """(agent, n, times applied) of every step that was applied more than once."""
        with self._lock:
            return sorted((agent, n, len(ids)) for (agent, n), ids in self._ids.items() if len(ids) > 1)

    def summary(self) -> dict[str, int]:
        """Counts for a results row. `doubles` counts each application after the first of a step."""
        with self._lock:
            applied = sum(len(ids) for ids in self._ids.values())
            return {
                "requests": self.requests,
                "applied": applied,
                "answered_again": self.requests - applied,
                "steps": len(self._ids),
                "doubles": applied - len(self._ids),
                "torn_lines": self.torn_lines,
            }


def answer_line(line: str, log: EffectLog) -> str | None:
    """The host's answer to one line from the guest, without the line end.

    None for a line that is not a request: that line is the guest's reply to
    the command. A request that the log refuses gets `EFFECT_NAK <reason>`.
    """
    words = line.split(" ")
    if words[0] != "EFFECT_REQ":
        return None
    if len(words) != 4 or _NUMBER_RE.fullmatch(words[2]) is None:
        return "EFFECT_NAK bad_request"
    agent, n, key = words[1], int(words[2]), None if words[3] == "-" else words[3]
    try:
        done = log.apply(agent, n, key)
    except ValueError:
        return "EFFECT_NAK bad_request"
    return f"EFFECT_ACK {agent} {n} {done.effect_id}"


def effect_rpc(vsock_uds: Path, port: int, cmd: str, log: EffectLog, timeout_s: float = 60.0) -> str:
    """Send one command to the guest and return its reply, as `vsock_rpc` does.

    While the guest asks for effects on the connection, apply them with `log`
    and answer. Any command can go this way; only EFFECT makes the guest ask.
    """
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout_s)
    pending = b""

    def read_line() -> str:
        nonlocal pending
        while b"\n" not in pending:
            chunk = sock.recv(4096)
            if not chunk:
                break
            pending += chunk
        raw, _, pending = pending.partition(b"\n")
        return raw.decode("utf-8", errors="replace").strip()

    try:
        sock.connect(str(vsock_uds))
        sock.sendall(f"CONNECT {port}\n".encode("ascii"))
        hdr = read_line()
        if not hdr.startswith("OK"):
            raise RuntimeError(f"vsock CONNECT failed: {hdr!r}")
        sock.sendall(f"{cmd}\n".encode("utf-8"))
        while True:
            line = read_line()
            answer = answer_line(line, log)
            if answer is None:
                return line
            sock.sendall(f"{answer}\n".encode("ascii"))
    finally:
        sock.close()
