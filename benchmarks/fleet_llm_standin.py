"""A stand-in for the LLM server of a fleet run on a host with no GPU.

The fleet harness (benchmarks/messy_real_world_stress.py) talks to an LLM
server over HTTP. On a CPU host that maps sandbox memory there is no such
server. This program takes its place: it serves the calls that the harness
makes, answers each call after the time that the fleet file gives for that
call, and returns the fleet file's token counts. It computes nothing.

    python3 -m benchmarks.fleet_llm_standin --fleet-file fleet.json --port 8000

What it serves (the calls of the harness's client, and nothing the harness
does not make except the stand-in's own counters):

    POST /v1/completions   the stream of vLLM's completions API, or one JSON body
    GET  /version          {"version": "llm-standin-1", "server": "llm_standin"}
    GET  /health           200, empty
    GET  /metrics          the vLLM counter names the harness reads, all 0
                           (with --metrics-counters: test C's lines, with made-up counts)
    GET  /v1/models        the model name
    GET  /standin/stats    the stand-in's own counters (JSON); not a vLLM path

Every answer, an error too, has the HTTP header `server: llm_standin`. A row
writer must copy that name; see "What a row must copy" below.

Time comes from the fleet file only. Each call of an agent needs the key
`llm_ms`: the time from the submit of the call to the end of its answer. The
optional key `llm_ttft_ms` is the time to the first token; without it the
whole answer arrives at `llm_ms`. A fleet file with a call that has no
`llm_ms` is refused at the start. The server never derives a time from token
counts and never guesses.

The clock of a call. A call's clock starts when the kernel last got data on
the call's connection before the server took the connection. The kernel
counts that wait (TCP_INFO, `tcpi_last_data_recv`), so a server that got no
CPU for a time does not start the clock late. The log has the wait of each
call as `wait_ms`. The stand-in takes WAIT_MARGIN_MS off the kernel's number,
because the number is coarse; a wait below the margin is not seen. For a
later request on a kept connection the clock starts when that request is
read. The answer never leaves before the file's time. It leaves later when
the client needs more than the file's time to send its request, or when the
host gives the server no CPU at the file's time.

Lateness is measured, written and held under a limit. Each `call` line of the
log has `late_ms`: the time the answer left after the file's time. `read_ms`
is the time the request took to arrive, and `own_late_ms_*` is the part of
the lateness that is the stand-in's own. A call with `late_ms` above
`--late-limit-ms` (default 100) is counted in `late_calls`. Two runs of one
fleet file with no late call sent each answer within that limit of the same
time.

A run is clean only when every request was a call of the file, no client went
away before its answer, the stop cut no call in flight, and no call was late.
The `end` line of the log and /standin/stats say `clean` and list the causes
in `unclean`. Exit code 0: clean. Exit code 1: a request was refused. Exit
code 3: not clean for another cause (`client_gone`, `cut_by_stop`, `late`).
The exit code does not count calls of the file that the run never made; the
`end` line has them as `calls_unserved`.

Which call a request is: the request names its agent in
`kv_transfer_params.agent_id` (the harness always sends it), and the n-th
request of an agent is that agent's n-th call in the file. The request's
`max_tokens` must equal the call's `output_tokens`. A request that the file
does not hold (an unknown agent, a call past the agent's last, a second call
while one is in flight, another `max_tokens`) gets an HTTP error with a
one-line message, is counted, and uses up no call. A client that sends the
header `x-copack-call-index` gets an error when that index is not the
agent's next call. Without the header, a call that is sent again takes the
agent's next call when the two have equal `output_tokens`; the stand-in
cannot see that. One server serves one run of one fleet file: start a new
server for each run.

Load: one thread, one event loop, no thread and no process per request. A
call costs one timer (two with `llm_ttft_ms`) and one or two writes. The
server needs one open file for each open connection; a start with an
open-file limit below the fleet size plus 64 is refused.

What a row must copy. The stand-in cannot write the harness's row. A row of
a stand-in run says so only when the row writer does this:
  1. `server` = the field `server` of GET /version (`llm_standin`). A real
     vLLM has no such field; only then is the value `vllm`.
  2. `server_version` = the field `version` (`llm-standin-1`).
  3. No row when GET /version gave no answer. The value `unknown` must not
     stand in a row of a run that got answers.
The header `server: llm_standin` of each answer gives the same name a second
time, for a check in the client.

Limits. The stand-in does not model the KV cache, the reuse of a prompt
prefix, the queue between agents, the scheduler, the GPU, or the load of a
real server on the host's CPU, memory and drive. A call's time does not
depend on how many other calls are in flight. `priority` and `cache_salt`
are read and ignored, and not checked. The answer text is filler. Also:
  - The host changes the stand-in's timing: it is one more process on the
    host under test. Give it a core of its own, outside the cgroup that the
    run budgets.
  - No feedback from the sandbox to the LLM: a slow sandbox changes when
    calls reach a real server and so its queue. Here a call's time is fixed,
    and the trace's time already holds the queue and the cache of the
    trace's own server.
  - Without `llm_ttft_ms` in the file, the client's first-token time is the
    whole call time, not a first-token time.
  - Token counts are exact: always `max_tokens` tokens, `finish_reason`
    `length`, one chunk for each token. A real server can stop sooner.
  - No check of the context window: a prompt of any length is accepted.
  - The file check accepts a call above the client's time limit (600 s in
    the harness); such a call ends its agent in the run. It also accepts any
    count of output tokens; memory grows with the largest answer.
  - The time in the harness's row is the client's time, with the cost of the
    harness's own threads in it. The stand-in's log has the server's time.
  - A call counts as served when its bytes are written, also when the client
    never reads them all.
  - An error body has the older flat form ({"object": "error", ...}), not
    the nested form of vLLM 0.35.0. The harness reads no error body.

It binds a loopback address only, and has no authentication: it must not be
reachable from another host. It writes one log file, under the raw folder
(<COPACK_RAW_DIR>/runs/<experiment id>/), never under results/.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import ipaddress
import json
import math
import os
import re
import resource
import signal
import socket
import struct
import sys
import threading
from pathlib import Path
from typing import Any

VERSION = "llm-standin-1"
SERVER = "llm_standin"     # the value for the row's column `server`
FLEET_SCHEMA = "copack-fleet/1"
LATE_LIMIT_MS = 100.0      # an answer that left later than this after the file's time is a late call
# The kernel counts the wait of a connection in clock ticks (10 ms at most).
# The stand-in takes this much off, so that no answer leaves before the file's time.
WAIT_MARGIN_MS = 10.0
SPARE_OPEN_FILES = 64      # the log, the listening socket, and connections for /metrics and /version
EXIT_REFUSED = 1           # a request was refused
EXIT_UNCLEAN = 3           # a client went away, the stop cut a call, or a call was late
LOG_SCHEMA = "copack-llm-standin-log/1"
MAX_AGENTS = 4095          # the size of the phase table
MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_HEADER_LINES = 100
_AGENT_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,32}")
_EXPERIMENT_ID_RE = re.compile(r"(DRY|OLD|E\d\d[a-z]?)")
# The counters of vLLM's /metrics that the harness and the rebalancer read.
# The stand-in has no cache and no queue, so each is 0.
_VLLM_ZERO_METRICS = (
    ("vllm:prefix_cache_queries_total", "counter"),
    ("vllm:prefix_cache_hits_total", "counter"),
    ("vllm:external_prefix_cache_queries_total", "counter"),
    ("vllm:external_prefix_cache_hits_total", "counter"),
    ("vllm:kv_cache_usage_perc", "gauge"),
    ("vllm:num_requests_waiting", "gauge"),
)
# --metrics-counters (test C): the counters that /metrics prints in place of the zeros above.
_COUNTER_NAMES = (
    "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total",
    "vllm:num_preemptions_total", "vllm:request_queue_time_seconds_sum", "vllm:request_queue_time_seconds_count",
    "fs_chunk_hits", "primary_chunk_hits", "fs_read_bytes",
)
STANDIN_CHUNK_BYTES = 2 * 1024 * 1024  # a made-up chunk size for the tier's read bytes
# The two that the readers match by a label as well.
_VLLM_ZERO_LABELLED = (
    ("vllm:num_requests_waiting_by_reason", 'reason="capacity"'),
    ("vllm:num_requests_kv_fetch_by_stage", 'stage="in_progress"'),
)


class FleetError(ValueError):
    """The fleet file cannot drive the stand-in."""


class Call:
    """One LLM call of the fleet file: what the answer holds and when it comes."""

    __slots__ = ("prompt_tokens", "output_tokens", "llm_ms", "ttft_ms", "cached_tokens")

    def __init__(self, prompt_tokens: int, output_tokens: int, llm_ms: float, ttft_ms: float,
                 cached_tokens: int = 0) -> None:
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self.llm_ms = llm_ms
        self.ttft_ms = ttft_ms
        # The file's cached_tokens. Only --cached-tokens and --metrics-counters (test C) use it.
        self.cached_tokens = cached_tokens


def _refuse_constant(name: str) -> Any:
    raise FleetError(f"fleet file: the value {name} is not a number the stand-in can use")


def _number(value: Any, what: str, minimum: float, integer: bool = False) -> None:
    ok_type = isinstance(value, int) if integer else isinstance(value, (int, float))
    try:
        usable = ok_type and not isinstance(value, bool) and math.isfinite(value) and value >= minimum
    except OverflowError:  # an integer that no float can hold
        usable = False
    if not usable:
        kind = "an integer" if integer else "a finite number"
        raise FleetError(f"fleet file: {what} must be {kind} of {minimum:g} or more")


def parse_fleet(raw: bytes) -> tuple[dict[str, list[Call]], dict[str, Any]]:
    """Check the bytes of a fleet file and return the calls of each agent.

    Only the keys that the stand-in uses are checked. The harness has its own
    check of the whole file. Raises FleetError on the first broken rule.
    """
    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=_refuse_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FleetError(f"fleet file is not UTF-8 JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != FLEET_SCHEMA:
        raise FleetError(f"fleet file: schema must be {FLEET_SCHEMA}")
    agents = data.get("agents")
    if not isinstance(agents, list) or not 1 <= len(agents) <= MAX_AGENTS:
        raise FleetError(f"fleet file: agents must hold 1 to {MAX_AGENTS} entries")
    calls_of: dict[str, list[Call]] = {}
    for agent in agents:
        aid = agent.get("agent_id") if isinstance(agent, dict) else None
        if not isinstance(aid, str) or not _AGENT_ID_RE.fullmatch(aid):
            raise FleetError("fleet file: an agent_id must match [A-Za-z0-9_.-]{1,32}")
        if aid in calls_of:
            raise FleetError(f"fleet file: it names the agent {aid} twice")
        calls = agent.get("calls")
        if not isinstance(calls, list) or not calls:
            raise FleetError(f"fleet file: {aid} needs at least one call")
        out: list[Call] = []
        for k, call in enumerate(calls):
            where = f"{aid} call {k}"
            if not isinstance(call, dict):
                raise FleetError(f"fleet file: {where} is not an object")
            _number(call.get("prompt_tokens"), f"{where} prompt_tokens", 0, integer=True)
            _number(call.get("output_tokens"), f"{where} output_tokens", 1, integer=True)
            if "llm_ms" not in call:
                raise FleetError(
                    f"fleet file: {where} has no llm_ms; the stand-in takes each call's time from the file "
                    "and never derives one"
                )
            _number(call["llm_ms"], f"{where} llm_ms", 0)
            ttft = call.get("llm_ttft_ms", call["llm_ms"])
            _number(ttft, f"{where} llm_ttft_ms", 0)
            if ttft > call["llm_ms"]:
                raise FleetError(f"fleet file: {where} llm_ttft_ms is above its llm_ms")
            for name, value in (("llm_ms", call["llm_ms"]), ("llm_ttft_ms", ttft)):
                if round(value, 6) != value:
                    raise FleetError(f"fleet file: {where} {name} has more than 6 decimal places")
            cached = call.get("cached_tokens")
            # Not checked here: the harness checks it, and an E1 run reads no such count.
            cached = cached if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0 else 0
            out.append(Call(call["prompt_tokens"], call["output_tokens"], float(call["llm_ms"]), float(ttft), cached))
        calls_of[aid] = out
    info = {
        "workload_id": data.get("workload_id") if isinstance(data.get("workload_id"), str) else "",
        "workload_sha": hashlib.sha256(raw).hexdigest()[:16],
        "agents": len(calls_of),
        "calls": sum(len(c) for c in calls_of.values()),
    }
    return calls_of, info


def load_fleet_file(path: str | Path) -> tuple[dict[str, list[Call]], dict[str, Any]]:
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise FleetError(f"fleet file cannot be read: {exc.strerror or type(exc).__name__}") from exc
    return parse_fleet(raw)


def check_loopback(host: str) -> str:
    """The stand-in has no authentication, so it binds a loopback address only."""
    if host == "localhost":
        return "127.0.0.1"
    try:
        if ipaddress.ip_address(host).is_loopback:
            return host
    except ValueError:
        pass
    raise ValueError("--host must be a loopback address (127.0.0.1, ::1 or localhost)")


def default_log_path() -> Path:
    """<COPACK_RAW_DIR>/runs/<experiment id>/llm_standin_<pid>.jsonl."""
    experiment_id = os.environ.get("COPACK_EXPERIMENT_ID") or "DRY"
    if not _EXPERIMENT_ID_RE.fullmatch(experiment_id):
        raise ValueError("COPACK_EXPERIMENT_ID must be DRY, OLD or E and two digits with an optional letter")
    root = os.environ.get("COPACK_RAW_DIR") or "raw"
    return Path(root) / "runs" / experiment_id / f"llm_standin_{os.getpid()}.jsonl"


def check_log_path(path: Path) -> Path:
    """The log is a raw file. It must not be in results/ or in any folder named results."""
    resolved = path.resolve()
    if not os.path.realpath(path.parent).strip("/"):
        raise ValueError("the stand-in's log must not be in the root folder")
    forbidden = Path("results").resolve()
    if forbidden in resolved.parents or any(p.name == "results" for p in resolved.parents):
        raise ValueError("the stand-in's log is a raw file: it must not be under a results folder")
    return path


def check_open_files(agents: int, soft: int | None = None) -> None:
    """Each agent can hold one connection open, and each open connection is one open file."""
    if soft is None:
        soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if soft != resource.RLIM_INFINITY and soft < agents + SPARE_OPEN_FILES:
        raise ValueError(
            f"the open-file limit is {soft}; a fleet of {agents} agents needs {agents + SPARE_OPEN_FILES} "
            "(raise it with ulimit -n)"
        )


def _wait_before_accept_ms(writer: asyncio.StreamWriter) -> float:
    """How long ago the kernel last got data on this connection, in ms; 0.0 when it cannot say.

    Linux only: `tcpi_last_data_recv` of TCP_INFO, the u32 at offset 52. On a
    connection with no data yet it counts from the end of the handshake.
    """
    try:
        info = writer.get_extra_info("socket").getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 64)
        return float(struct.unpack_from("I", info, 52)[0])
    except (AttributeError, OSError, struct.error):
        return 0.0


def _http_chunk(data: bytes) -> bytes:
    return b"%x\r\n" % len(data) + data + b"\r\n"


class StandIn:
    """The server's state. One instance serves one run of one fleet file."""

    def __init__(self, calls_of: dict[str, list[Call]], info: dict[str, Any], model: str | None = None,
                 log_path: Path | None = None, late_limit_ms: float = LATE_LIMIT_MS,
                 cached_tokens: bool = False, metrics_counters: bool = False) -> None:
        self.calls_of = calls_of
        self.info = info
        self.model = model
        self.late_limit_ms = late_limit_ms
        # Test C's two options (off in an E1 cell): the usage chunk's cached_tokens, and counters on /metrics.
        self.cached_tokens = cached_tokens
        self.metrics_counters = metrics_counters
        self.counters: dict[str, float] = dict.fromkeys(_COUNTER_NAMES, 0.0)
        self.next_call: dict[str, int] = dict.fromkeys(calls_of, 0)
        self.in_flight: set[str] = set()
        self.errors: dict[str, int] = {}
        self.calls_served = 0
        self.client_gone = 0
        self.calls_cut = 0       # calls in flight when the server was told to stop
        self.late_calls = 0      # calls whose answer left more than the limit after the file's time
        self.wait_ms_max = 0.0   # the longest wait of a connection before the server took it
        self.stopping = False
        self.handlers: set[asyncio.Task[None]] = set()
        self.connections_total = 0
        self.connections_open = 0
        self.connections_open_max = 0
        self.late_ms: list[float] = []
        self.own_late_ms: list[float] = []
        self.loop: asyncio.AbstractEventLoop | None = None
        self.t_start = 0.0
        self._log = None
        self._log_dirty = False
        self._log_timer = False
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = log_path.open("a", encoding="utf-8")

    # --- log (raw folder) ------------------------------------------------------
    def log(self, event: str, **fields: Any) -> None:
        if self._log is None:
            return
        t = round(self.loop.time() - self.t_start, 4) if self.loop is not None else 0.0
        self._log.write(json.dumps({"ev": event, "t": t, **fields}, separators=(",", ":")) + "\n")
        self._log_dirty = True
        if not self._log_timer and self.loop is not None:
            self._log_timer = True
            self.loop.call_later(1.0, self._flush_log)

    def _flush_log(self) -> None:
        self._log_timer = False
        if self._log is not None and self._log_dirty:
            self._log_dirty = False
            self._log.flush()

    def close_log(self) -> None:
        if self._log is not None:
            self.log("end", **self.stats())
            self._log.close()
            self._log = None

    # --- counters ----------------------------------------------------------------
    def unclean(self) -> list[str]:
        """Why this run is not clean. Empty: every answer of the file's calls left, and in time."""
        causes = {"refused": sum(self.errors.values()), "client_gone": self.client_gone,
                  "cut_by_stop": self.calls_cut, "late": self.late_calls}
        return [name for name, count in causes.items() if count]

    def exit_code(self) -> int:
        if self.errors:
            return EXIT_REFUSED
        return EXIT_UNCLEAN if self.unclean() else 0

    def stats(self) -> dict[str, Any]:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        late = sorted(self.late_ms)
        own = sorted(self.own_late_ms)

        def pct(p: float, values: list[float] = late) -> float:
            return round(values[min(len(values) - 1, int(p * len(values)))], 3) if values else 0.0

        unclean = self.unclean()
        return {
            "server": SERVER,
            "version": VERSION,
            "clean": not unclean,
            "unclean": unclean,
            "workload_id": self.info["workload_id"],
            "workload_sha": self.info["workload_sha"],
            "agents": self.info["agents"],
            "calls_in_file": self.info["calls"],
            "calls_served": self.calls_served,
            "calls_in_flight": len(self.in_flight),
            # Calls of the file that no request asked for. Not a cause in `unclean`.
            "calls_unserved": self.info["calls"] - sum(self.next_call.values()),
            "errors_total": sum(self.errors.values()),
            "errors": dict(sorted(self.errors.items())),
            "client_gone": self.client_gone,
            "calls_cut": self.calls_cut,
            "late_limit_ms": self.late_limit_ms,
            "late_calls": self.late_calls,
            "wait_ms_max": round(self.wait_ms_max, 3),
            "connections_total": self.connections_total,
            "connections_open": self.connections_open,
            "connections_open_max": self.connections_open_max,
            "late_ms_p50": pct(0.50),
            "late_ms_p99": pct(0.99),
            "late_ms_max": round(late[-1], 3) if late else 0.0,
            # The part of the lateness that is the stand-in's own: the answer left this long
            # after the later of the file's time and the end of the client's request.
            "own_late_ms_p50": pct(0.50, own),
            "own_late_ms_p99": pct(0.99, own),
            "own_late_ms_max": round(own[-1], 3) if own else 0.0,
            "cpu_user_s": round(usage.ru_utime, 3),
            "cpu_system_s": round(usage.ru_stime, 3),
            "max_rss_mb": round(usage.ru_maxrss / 1024.0, 1),  # ru_maxrss is in KiB on Linux
            "threads": threading.active_count(),
            "uptime_s": round(self.loop.time() - self.t_start, 3) if self.loop is not None else 0.0,
        }

    def count_call(self, call: Call) -> None:
        """--metrics-counters: one served call into the counters of /metrics (made-up, from the file)."""
        if not self.metrics_counters:
            return
        c = self.counters
        new = call.prompt_tokens - min(call.cached_tokens, call.prompt_tokens)
        c["vllm:prefix_cache_queries_total"] += call.prompt_tokens
        c["vllm:prefix_cache_hits_total"] += call.prompt_tokens - new
        c["vllm:external_prefix_cache_queries_total"] += new
        c["vllm:request_queue_time_seconds_sum"] += call.ttft_ms / 1000.0
        c["vllm:request_queue_time_seconds_count"] += 1
        # One chunk of 16 tokens for each 16 cached tokens: the file tier and the CPU tier each get a share.
        c["fs_chunk_hits"] += (call.prompt_tokens - new) // 32
        c["primary_chunk_hits"] += (call.prompt_tokens - new) // 16
        c["fs_read_bytes"] += ((call.prompt_tokens - new) // 32) * STANDIN_CHUNK_BYTES

    def _counter_lines(self) -> list[str]:
        """The lines that a run of test C reads, as vLLM 0.35.0 prints their names, with the counters."""
        m = f'model_name="{self.model or "standin"}",engine="0"'
        c = self.counters
        lines: list[str] = []
        for name in ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
                     "vllm:external_prefix_cache_queries_total", "vllm:external_prefix_cache_hits_total",
                     "vllm:num_preemptions_total"):
            lines += [f"# TYPE {name} counter", f"{name}{{{m}}} {float(c[name])}"]
        lines.append("# TYPE vllm:request_queue_time_seconds histogram")
        lines.append(f"vllm:request_queue_time_seconds_sum{{{m}}} {round(c['vllm:request_queue_time_seconds_sum'], 6)}")
        lines.append(f"vllm:request_queue_time_seconds_count{{{m}}} {float(c['vllm:request_queue_time_seconds_count'])}")
        lines.append("# TYPE vllm:kv_offload_tiering_chunk_hits_total counter")
        lines.append(f'vllm:kv_offload_tiering_chunk_hits_total{{{m},tier="0:primary"}} {float(c["primary_chunk_hits"])}')
        lines.append(f'vllm:kv_offload_tiering_chunk_hits_total{{{m},tier="1:fs"}} {float(c["fs_chunk_hits"])}')
        lines.append("# TYPE vllm:kv_offload_tiering_read_bytes_total counter")
        lines.append(f'vllm:kv_offload_tiering_read_bytes_total{{{m},tier="1:fs"}} {float(c["fs_read_bytes"])}')
        lines.append("# TYPE vllm:num_requests_waiting gauge")
        lines.append(f"vllm:num_requests_waiting{{{m}}} 0.0")
        lines.append("# TYPE vllm:num_requests_running gauge")
        lines.append(f"vllm:num_requests_running{{{m}}} {float(len(self.in_flight))}")
        lines.append("# TYPE vllm:kv_cache_usage_perc gauge")
        share = len(self.in_flight) / max(1, self.info["agents"])
        lines.append(f"vllm:kv_cache_usage_perc{{{m}}} {round(share, 6)}")
        return lines

    def metrics_text(self) -> str:
        if self.metrics_counters:
            return "\n".join(self._counter_lines()) + "\n"
        lines: list[str] = []
        for name, kind in _VLLM_ZERO_METRICS:
            lines.append(f"# TYPE {name} {kind}")
            lines.append(f'{name}{{model_name="{self.model or "standin"}"}} 0.0')
        for name, label in _VLLM_ZERO_LABELLED:
            lines.append(f"# TYPE {name} gauge")
            lines.append(f'{name}{{model_name="{self.model or "standin"}",{label}}} 0.0')
        lines.append("# TYPE vllm:num_requests_running gauge")
        lines.append(f'vllm:num_requests_running{{model_name="{self.model or "standin"}"}} {float(len(self.in_flight))}')
        return "\n".join(lines) + "\n"

    # --- HTTP ----------------------------------------------------------------------
    async def _read_request(self, reader: asyncio.StreamReader) -> tuple[str, str, dict[str, str], bytes] | None:
        """One request, or None when the client closed. Raises ValueError on a bad request."""
        line = await reader.readline()
        if not line:
            return None
        parts = line.decode("latin-1").split()
        if len(parts) != 3 or not parts[2].startswith("HTTP/1."):
            raise ValueError("bad request line")
        headers: dict[str, str] = {}
        for _ in range(MAX_HEADER_LINES):
            raw = await reader.readline()
            if raw in (b"\r\n", b"\n"):
                break
            if not raw:
                return None
            name, sep, value = raw.decode("latin-1").partition(":")
            if not sep:
                raise ValueError("bad header line")
            headers[name.strip().lower()] = value.strip()
        else:
            raise ValueError("too many header lines")
        if "transfer-encoding" in headers:
            raise ValueError("a request body must have a content-length")
        length = int(headers.get("content-length") or 0)
        if not 0 <= length <= MAX_BODY_BYTES:
            raise ValueError("the request body is too large")
        body = await reader.readexactly(length) if length else b""
        headers[":version"] = parts[2]
        return parts[0].upper(), parts[1].split("?", 1)[0], headers, body

    @staticmethod
    def _plain(status: int, reason: str, body: bytes, content_type: str, keep: bool) -> bytes:
        head = (
            f"HTTP/1.1 {status} {reason}\r\nserver: {SERVER}\r\ncontent-type: {content_type}\r\n"
            f"content-length: {len(body)}\r\nconnection: {'keep-alive' if keep else 'close'}\r\n\r\n"
        )
        return head.encode("latin-1") + body

    def _error(self, status: int, kind: str, message: str, keep: bool, agent: str = "") -> bytes:
        """A refused request: one line in the log, one count, vLLM's error body."""
        self.errors[kind] = self.errors.get(kind, 0) + 1
        self.log("error", kind=kind, status=status, agent=str(agent)[:64], msg=message)
        reason = {400: "Bad Request", 404: "Not Found", 409: "Conflict"}.get(status, "Error")
        body = json.dumps({"object": "error", "message": message, "type": kind, "param": None, "code": status})
        return self._plain(status, reason, body.encode("utf-8"), "application/json", keep)

    async def _wait(self, deadline: float, reader: asyncio.StreamReader) -> bool:
        """Wait until `deadline` on the loop's clock. False: the client went away first.

        A client sends nothing while its call is in flight. So a byte or an end
        of stream before the deadline means that the connection is gone.
        """
        assert self.loop is not None
        delay = deadline - self.loop.time()
        if delay <= 0:
            return not reader.at_eof()
        probe = asyncio.ensure_future(reader.read(1))
        try:
            done, _ = await asyncio.wait({probe}, timeout=delay)
        except asyncio.CancelledError:  # the server stops
            probe.cancel()
            raise
        if not done:
            # Let the cancelled read end before anything else reads the stream.
            probe.cancel()
            try:
                await probe
            except asyncio.CancelledError:
                return True
            except (ConnectionError, OSError):
                pass
            return False  # a byte or an end of stream came in at the deadline itself
        probe.exception()  # a reset is the same as an end of stream
        return False

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        assert self.loop is not None
        if self.stopping:
            # Taken at the moment of the stop, after serve() ended the other connections.
            writer.transport.abort()
            return
        # The first request's clock starts when the kernel last got data on the connection,
        # not when this server got the CPU to take the connection.
        wait_ms = max(0.0, _wait_before_accept_ms(writer) - WAIT_MARGIN_MS)
        t_request = self.loop.time() - wait_ms / 1000.0
        self.connections_total += 1
        self.connections_open += 1
        self.connections_open_max = max(self.connections_open_max, self.connections_open)
        task = asyncio.current_task()
        self.handlers.add(task)
        try:
            while True:
                try:
                    request = await self._read_request(reader)
                except (ValueError, asyncio.LimitOverrunError):
                    writer.write(self._error(400, "bad_request", "the request is not HTTP/1.1 that the stand-in reads", False))
                    break
                if request is None:
                    break
                method, path, headers, body = request
                keep = headers.get("connection", "").lower() != "close" and headers[":version"] == "HTTP/1.1"
                if method == "POST" and path == "/v1/completions":
                    plan = self._plan(body, keep, t_request, wait_ms, headers.get("x-copack-call-index"))
                    # The request body can be large. Nothing holds it while the call waits.
                    del request, body
                    if isinstance(plan, bytes):
                        writer.write(plan)  # a refused request
                    elif not await self._serve(reader, writer, plan):
                        break
                elif method == "GET" and path == "/health":
                    writer.write(self._plain(200, "OK", b"", "text/plain", keep))
                elif method == "GET" and path == "/version":
                    version = json.dumps({"version": VERSION, "server": SERVER}).encode()
                    writer.write(self._plain(200, "OK", version, "application/json", keep))
                elif method == "GET" and path == "/metrics":
                    writer.write(self._plain(200, "OK", self.metrics_text().encode(), "text/plain; version=0.0.4; charset=utf-8", keep))
                elif method == "GET" and path == "/v1/models":
                    data = {"object": "list", "data": [{"id": self.model or "standin", "object": "model", "owned_by": "standin"}]}
                    writer.write(self._plain(200, "OK", json.dumps(data).encode(), "application/json", keep))
                elif method == "GET" and path == "/standin/stats":
                    writer.write(self._plain(200, "OK", json.dumps(self.stats()).encode(), "application/json", keep))
                else:
                    writer.write(self._error(404, "unknown_path", f"the stand-in does not serve {method} {path[:80]}", keep))
                await writer.drain()
                if not keep:
                    break
                t_request, wait_ms = -1.0, 0.0  # a later request on this connection: its clock starts when it is read
        except (ConnectionError, asyncio.IncompleteReadError, TimeoutError):
            pass
        except asyncio.CancelledError:
            pass  # the server stops; serve() waits for this handler to end
        finally:
            self.connections_open -= 1
            self.handlers.discard(task)
            try:
                if self.stopping:
                    writer.transport.abort()  # do not wait for a client that does not read
                else:
                    writer.close()
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    def _plan(self, body: bytes, keep: bool, t_request: float, wait_ms: float = 0.0,
              index: str | None = None) -> bytes | tuple[Any, ...]:
        """Match one request with its call in the fleet file.

        Returns the HTTP error for a request that the file does not hold, or
        the small plan of the call. The plan holds no part of the request body.
        """
        assert self.loop is not None
        t0 = t_request if t_request >= 0 else self.loop.time()
        try:
            req = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            req = None
        if not isinstance(req, dict):
            return self._error(400, "bad_request", "the request body is not a JSON object", keep)
        params = req.get("kv_transfer_params")
        agent = params.get("agent_id") if isinstance(params, dict) else None
        if not isinstance(agent, str) or not agent:
            return self._error(400, "unknown_agent", "the request names no agent in kv_transfer_params.agent_id", keep)
        calls = self.calls_of.get(agent)
        if calls is None:
            shown = agent if _AGENT_ID_RE.fullmatch(agent) else "(not an agent id)"
            return self._error(404, "unknown_agent", f"the fleet file has no agent {shown}", keep, agent)
        k = self.next_call[agent]
        if agent in self.in_flight:
            return self._error(409, "call_in_flight", f"agent {agent} sent a call while its call {k - 1} is in flight", keep, agent)
        if index is not None and index != str(k):
            # The client says which of its calls this is. A call sent again, or out of order, is not call k.
            shown = index if index.isdigit() and len(index) <= 9 else "(not a call index)"
            return self._error(409, "call_mismatch", f"the request says it is call {shown} of agent {agent}; "
                               f"the next call of that agent in the fleet file is call {k}", keep, agent)
        if k >= len(calls):
            return self._error(404, "unknown_call", f"agent {agent} has {len(calls)} calls in the fleet file; this would be call {k}", keep, agent)
        call = calls[k]
        max_tokens = req.get("max_tokens")
        if isinstance(max_tokens, bool) or max_tokens != call.output_tokens:
            return self._error(
                409, "call_mismatch",
                f"call {k} of agent {agent} has output_tokens {call.output_tokens} in the fleet file; "
                f"the request has max_tokens {str(max_tokens)[:20]}", keep, agent)
        model = req.get("model") if isinstance(req.get("model"), str) else ""
        if self.model is not None and model != self.model:
            return self._error(404, "unknown_model", f"the stand-in serves the model {self.model}", keep, agent)
        prompt = req.get("prompt")
        prompt_chars = len(prompt) if isinstance(prompt, str) else -1
        stream = req.get("stream") is True
        options = req.get("stream_options")
        with_usage = isinstance(options, dict) and options.get("include_usage") is True
        # The request is the file's call k of this agent. From here on the call is used up.
        self.next_call[agent] = k + 1
        self.in_flight.add(agent)
        # How long the client took to send the whole request. An answer cannot leave before this.
        read_ms = (self.loop.time() - t0) * 1000.0
        return (agent, k, call, model, prompt_chars, stream, with_usage, keep, t0, read_ms, wait_ms)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, plan: tuple[Any, ...]) -> bool:
        """Answer one planned call at the file's time. Returns False when the connection must close."""
        assert self.loop is not None
        agent, k, call, model, prompt_chars, stream, with_usage, keep, t0, read_ms, wait_ms = plan
        n = call.output_tokens
        cid = "cmpl-" + hashlib.sha256(f"{agent}:{k}".encode()).hexdigest()[:32]
        ident = f'"id":"{cid}","object":"text_completion","created":0,"model":{json.dumps(model)}'
        usage = (f'{{"prompt_tokens":{call.prompt_tokens},"total_tokens":{call.prompt_tokens + n},'
                 f'"completion_tokens":{n}}}')
        if self.cached_tokens:
            # As vLLM 0.35.0 with --enable-prompt-tokens-details: the file's count stands for the server's.
            usage = usage[:-1] + f',"prompt_tokens_details":{{"cached_tokens":{call.cached_tokens}}}}}'
        deadline = t0 + call.llm_ms / 1000.0
        first_at = t0 + call.ttft_ms / 1000.0
        try:
            if stream:
                token = (f'data: {{{ident},"choices":[{{"index":0,"text":" tok","logprobs":null,'
                         f'"finish_reason":null,"stop_reason":null}}],"usage":null}}\n\n').encode()
                last = token.replace(b'"finish_reason":null', b'"finish_reason":"length"')
                tail = b""
                if with_usage:
                    tail = f'data: {{{ident},"choices":[],"usage":{usage}}}\n\n'.encode()
                tail += b"data: [DONE]\n\n"
                writer.write((
                    f"HTTP/1.1 200 OK\r\nserver: {SERVER}\r\ncontent-type: text/event-stream; charset=utf-8\r\n"
                    "cache-control: no-cache\r\ntransfer-encoding: chunked\r\n"
                    f"connection: {'keep-alive' if keep else 'close'}\r\n\r\n"
                ).encode("latin-1"))
                rest = n
                if call.ttft_ms < call.llm_ms:
                    if not await self._wait(first_at, reader):
                        return self._gone(agent, k)
                    writer.write(_http_chunk(last if n == 1 else token))
                    rest = n - 1
                if not await self._wait(deadline, reader):
                    return self._gone(agent, k)
                sent = self.loop.time()
                payload = (token * (rest - 1) + last if rest else b"") + tail
                writer.write(_http_chunk(payload) + b"0\r\n\r\n")
            else:
                if not await self._wait(deadline, reader):
                    return self._gone(agent, k)
                sent = self.loop.time()
                text = json.dumps(" tok" * n)
                answer = (f'{{{ident},"choices":[{{"index":0,"text":{text},"logprobs":null,'
                          f'"finish_reason":"length","stop_reason":null}}],"usage":{usage}}}').encode()
                writer.write(self._plain(200, "OK", answer, "application/json", keep))
            late = round((sent - deadline) * 1000.0, 3)  # the log's number decides, so that a reader gets the same count
            self.count_call(call)
            self.calls_served += 1
            self.late_ms.append(late)
            self.late_calls += late > self.late_limit_ms
            self.wait_ms_max = max(self.wait_ms_max, wait_ms)
            self.own_late_ms.append((sent - max(deadline, t0 + read_ms / 1000.0)) * 1000.0)
            self.log("call", agent=agent, call=k, llm_ms=call.llm_ms, ttft_ms=call.ttft_ms,
                     served_ms=round((sent - t0) * 1000.0, 3), late_ms=late, read_ms=round(read_ms, 3),
                     wait_ms=round(wait_ms, 3), prompt_tokens=call.prompt_tokens, output_tokens=n,
                     prompt_chars=prompt_chars, stream=stream)
            return True
        except asyncio.CancelledError:
            # The server was told to stop while this call was in flight: its answer is lost.
            self.calls_cut += 1
            self.log("cut", agent=agent, call=k)
            raise
        finally:
            self.in_flight.discard(agent)

    def _gone(self, agent: str, k: int) -> bool:
        """The client went away before its answer. The call stays used up."""
        self.client_gone += 1
        self.log("gone", agent=agent, call=k)
        return False

    async def serve(self, host: str, port: int, ready: Any = None) -> int:
        """Listen until SIGTERM or SIGINT. Returns the exit code: 0 only for a clean run."""
        self.loop = asyncio.get_running_loop()
        self.t_start = self.loop.time()
        stop = asyncio.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                self.loop.add_signal_handler(sig, stop.set)
            except (NotImplementedError, RuntimeError, ValueError):
                pass  # not the main thread (a test), or a platform without it
        server = await asyncio.start_server(self.handle, host, port, backlog=4096, reuse_address=True)
        bound = server.sockets[0].getsockname()[1]
        self.log("start", schema=LOG_SCHEMA, version=VERSION, port=bound, **self.info)
        print(f"llm stand-in ready host={host} port={bound} agents={self.info['agents']} "
              f"calls={self.info['calls']} version={VERSION} server={SERVER}", flush=True)
        if ready is not None:
            ready(bound, stop)
        try:
            await stop.wait()
        finally:
            server.close()  # no new connection
            # End every open connection. From Python 3.12 on, wait_closed() waits for
            # each of them, so a call in flight or an idle client would hold the stop.
            self.stopping = True
            handlers = list(self.handlers)
            for task in handlers:
                task.cancel()
            await asyncio.gather(*handlers, return_exceptions=True)
            try:
                await asyncio.wait_for(server.wait_closed(), 5.0)
            except asyncio.TimeoutError:
                pass
            self.close_log()
        return self.exit_code()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="A stand-in for the LLM server of a fleet run on a host with no GPU")
    ap.add_argument("--fleet-file", required=True, metavar="PATH",
                    help="The fleet file of the run (schema copack-fleet/1). Every call needs llm_ms.")
    ap.add_argument("--host", default="127.0.0.1", help="A loopback address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="The port to listen on; 0 picks a free one")
    ap.add_argument("--model", default=None,
                    help="The model name to serve. A request for another model is refused. Default: any name.")
    ap.add_argument("--log-file", default=None, metavar="PATH",
                    help="The stand-in's log (default <COPACK_RAW_DIR>/runs/<experiment id>/llm_standin_<pid>.jsonl)")
    ap.add_argument("--late-limit-ms", type=float, default=LATE_LIMIT_MS, metavar="MS",
                    help="An answer that left later than this after the file's time makes the run not clean "
                         f"(default {LATE_LIMIT_MS:g})")
    ap.add_argument("--check", action="store_true", help="Check the fleet file, print its counts and stop")
    # For the tests of test C, which need a server that prints /metrics counts and cached_tokens with
    # no GPU. Both are off by default, so the stand-in of an E1 cell answers without them.
    ap.add_argument("--cached-tokens", action="store_true",
                    help="Test C: the usage chunk also has prompt_tokens_details.cached_tokens, the call's "
                         "cached_tokens of the fleet file")
    ap.add_argument("--metrics-counters", action="store_true",
                    help="Test C: /metrics prints the lines that a C run reads (prefix and external counters, "
                         "queue time, preemptions, the tier lines with tier=\"1:fs\" and \"0:primary\", the "
                         "gauges), with made-up counts that grow with each served call")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        calls_of, info = load_fleet_file(args.fleet_file)
        if args.check:
            print(json.dumps({"ok": True, "version": VERSION, **info}), flush=True)
            return 0
        host = check_loopback(args.host)
        if not 0 <= args.port <= 65535:
            raise ValueError("--port must be 0 to 65535")
        if not (math.isfinite(args.late_limit_ms) and args.late_limit_ms >= 0):
            raise ValueError("--late-limit-ms must be a finite number of 0 or more")
        check_open_files(info["agents"])
        log_path = check_log_path(Path(args.log_file) if args.log_file else default_log_path())
    except ValueError as exc:
        ap.error(str(exc))
    server = StandIn(calls_of, info, model=args.model, log_path=log_path, late_limit_ms=args.late_limit_ms,
                     cached_tokens=args.cached_tokens, metrics_counters=args.metrics_counters)
    # The fleet's objects live as long as the server. Keep them out of the
    # collector's scans, so that a collection cannot delay an answer.
    gc.collect()
    gc.freeze()
    # 0: a clean run. 1: the run asked for something its fleet file does not hold.
    # 3: an answer was lost (a client went away, the stop cut a call) or left too late.
    return asyncio.run(server.serve(host, args.port))


if __name__ == "__main__":
    sys.exit(main())
