"""Live vLLM 0.35.0 GPU Benchmark Suite (Tables 3 & 5 + v2.1 auto_belady validation).

Covers:
  1. Stage 0b: Cold prefill vs GPU hit vs CPU hit vs NVMe hit across 4k/8k/16k/24k
     tokens, reproducing the 2.0 GiB CPU staging-buffer cliff and 6.0 GiB fix.
  2. Live cache_salt isolation verification (cold vs same-salt vs different-salt).
  3. Live T4_real_prompts_n16 (16 agents x 6 turns = 96 real-code turns, i=16):
     Compares LRU/FCFS, ARC/FCFS, High-q/priority, Low-q/FCFS, AND our new
     v2.1 `auto_belady` + aged priority on Qwen2.5-Coder-7B and 14B!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import csv
import datetime
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator

import copack_agents
from copack_agents import leak_check as _leak, provenance as _prov
from copack_agents.config import MODEL_KV_BYTES_PER_TOKEN
from copack_agents.priority_proxy import CacheSaltRegistry, PrioritySchedulerHelper
from copack_agents.vllm_phase_policy import PHASE_ACTING, PHASE_IDLE, PHASE_THINKING

from benchmarks.firecracker.density_stress import detect_block_device, get_block_rw_bytes, percentile
from benchmarks.vllm.workloads import build_real_code_corpus, load_or_generate_trace

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

T4_TRACE = "T4_real_prompts_n16"
T4_AGENTS = 16

# ---------------------------------------------------------------------------
# Results row: the common columns that come first in every row, and the check
# that no value names the benchmark host.
# ---------------------------------------------------------------------------
COMMON_COLUMNS = (
    "schema", "run_id", "experiment_id", "harness", "commit", "dirty", "patch_sha",
    "harness_version", "server", "server_version", "fc_version", "model", "gpu_class",
    "host_class", "instance_type", "kernel", "seed", "hash_seed", "start_utc", "evict",
    "sched", "io_gate", "admit_order", "sandbox_runtime", "offload", "enforce_eager",
    "fleet_n", "workload_id", "workload_sha", "cell_extra",
)
# Every row says what ended its measurement, as the last column. This harness writes a row
# only for a measurement that reached its end: a probe or a replay that fails writes no row
# and stops the run. So the value of a written row is always this one.
END_CAUSE_COLUMN = "end_cause"
END_CAUSE_DONE = "target_reached"
T4_METRICS = (
    "policy", "priority", "makespan_s", "ttft_p50_ms", "ttft_p95_ms", "short_p95_ms",
    "heavy_p95_ms", "heavy_max_ms", "nvme_read_gb", "nvme_write_gb", END_CAUSE_COLUMN,
)
STAGE0B_METRICS = (
    "cpu_buf", "ctx_tokens", "cold_ms", "gpu_hit_ms", "reload_ms", "speedup_vs_cold",
    "nvme_read_mb", END_CAUSE_COLUMN,
)

# The leak rule and the common columns come from the shared modules
# (copack_agents/leak_check.py and copack_agents/provenance.py). This file lists no
# deny pattern. The names below are this harness's names for the shared rule.
LEAK_PATTERNS = tuple(_leak.GENERIC_LEAK_PATTERNS)
PATH_RULE = _leak.PATH_RULE
_FAKE_HOST = {"kernel": "0.0.0-test", "host_class": "test", "instance_type": "test.none", "gpu_class": "none"}
_EXPERIMENT_RE = re.compile(r"DRY|OLD|E\d\d[a-z]?")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_PATCHES: dict[str, str] = {}  # patch_sha -> diff text, for the rows of this process
# shortcut: a fixed cap on a buffer ratio, so that a typing error cannot plan a
# buffer larger than any host. The largest planned ratio is 2.0; raise it if a
# plan needs more.
MAX_SWEEP_RATIO = 16.0
DEFAULT_NVME_MOUNT = "/mnt/nvme"


REPO_ROOT = Path(__file__).resolve().parents[2]


class HarnessError(ValueError):
    """A setting or a server answer that the harness refuses. main() prints it and returns 2."""


@contextlib.contextmanager
def _shared_rule() -> Iterator[None]:
    """An error of a shared module becomes this harness's error, with the same text."""
    try:
        yield
    except (_leak.LeakRuleError, _prov.ProvenanceError) as exc:
        raise HarnessError(_rule_words(str(exc))) from None


def _rule_words(text: str) -> str:
    """The shared module's message with this harness's names for the path rule and the address rule."""
    text = text.replace(f"matches the leak pattern {_leak.PATH_RULE}", "matches the path rule (a value must not hold a path)")
    return text.replace("matches the leak pattern an IPv4 address", "holds an IPv4 address")


def has_address(text: str) -> bool:
    """True if the text holds an address that the shared rule refuses."""
    return (_leak.find_ipv4(text) or _leak.find_ipv6(text)) is not None


def sanitize_text(text: str) -> str:
    """For a message of the harness: an address becomes <ip>, but for the local ones.

    No column of this harness's rows is free text, so no row value goes through
    here. A row value that holds an address is refused (check_no_leak).
    """
    return _leak.mask_addresses(text)


spell_version = _leak.spell_version


def in_results(path: Path, out_p: Path | None = None) -> bool:
    """True if the path lies in a results folder by the shared rule (every link is followed).

    The shared rule refuses a folder named results anywhere on the path, so the
    results folder of the run's own file (`out_p`) counts wherever it is.
    """
    try:
        _prov.check_raw_path(path, REPO_ROOT)
    except _prov.ProvenanceError:
        return True
    return False


def raw_dir(exp: str, out_p: Path | None = None) -> Path:
    """The folder for raw logs of this experiment: <COPACK_RAW_DIR, default raw>/runs/<experiment id>.

    Raw files are not checked against the leak patterns, so the folder is never
    in a results folder. The whole folder is resolved, so a link at any level of
    it counts. A value that is not absolute is taken from the working folder, as
    the run scripts of this harness take it.
    """
    root = Path(os.environ.get("COPACK_RAW_DIR") or "raw")
    folder = root / "runs" / exp
    if in_results(root, out_p) or in_results(folder, out_p):
        raise HarnessError(
            "COPACK_RAW_DIR must not be results/, a folder in it, or a link into it; raw logs are not checked"
        )
    return folder


def check_can_write(folder: Path, what: str) -> None:
    """Stop if the run cannot make or write `folder`. Nothing is made here."""
    above = folder.resolve()
    while not above.exists():
        above = above.parent
    if not above.is_dir() or not os.access(above, os.W_OK | os.X_OK):
        raise HarnessError(f"{what} cannot be written")


def check_file_target(path: Path, option: str, what: str) -> None:
    """Stop if the run cannot write the file `path`: it names a folder, or it or its folder cannot be written."""
    if path.is_dir():
        raise HarnessError(f"{option} names a folder; give it a file")
    check_can_write(path.parent, f"the folder of {what}")
    if path.exists() and not os.access(path, os.W_OK):
        raise HarnessError(f"{what} cannot be written")


def leak_patterns() -> list[Any]:
    """The shared deny patterns, with those of the run-time file. A file that cannot be used stops the run."""
    with _shared_rule():
        return _leak.load_leak_patterns()


def _string_values(name: str, value: Any) -> Iterator[tuple[str, str]]:
    """(name, text) for each string in a value, through nested dicts and lists."""
    if isinstance(value, str):
        yield name, value
    elif isinstance(value, dict):
        for key, val in value.items():
            yield from _string_values(f"{name}.{key}" if name else str(key), val)
    elif isinstance(value, (list, tuple)):
        for val in value:
            yield from _string_values(name, val)


def check_no_leak(row: dict[str, Any], what: str = "column") -> None:
    """Raise if a string value of the row (or of a nested file such as the plan) matches a leak pattern.

    A value that holds an IPv4 address other than 127.0.0.1 and 0.0.0.0 is refused too.
    No value is masked or replaced here.
    """
    # shortcut: only the strings go through the shared rule. This harness still
    # writes sizes in bytes and decimals with more than 6 places, which the shared rule for
    # numbers refuses. Check the numbers too once its columns are in KiB and rounded.
    pats = leak_patterns()
    for name, value in _string_values("", row):
        hit = _leak.find_leak(value, pats)
        if hit is not None:
            raise HarnessError(_rule_words(f"{what} {name} matches the leak pattern {hit}; nothing was written"))


def check_diff_no_leak(diff: str) -> None:
    """Raise if new text of the dirty tree's diff breaks the shared leak rule (added lines and file names)."""
    with _shared_rule():
        _leak.check_diff(diff)


def experiment_id() -> str:
    with _shared_rule():
        return _prov.experiment_id()


def check_pattern_file_setting(exp: str) -> None:
    """A planned experiment must name the file of extra leak patterns. An empty file is a valid answer."""
    with _shared_rule():
        _leak.require_patterns_file(exp)


def enforce_eager() -> int:
    """COPACK_ENFORCE_EAGER as 0 or 1. Unset or empty is the default 1; another value is refused."""
    with _shared_rule():
        return int(_leak.on_off("COPACK_ENFORCE_EAGER", "1"))


def fetch_server_version(base_url: str) -> str:
    """The `version` field of GET /version, or `unknown`."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/version", timeout=10) as resp:
            ver = json.loads(resp.read().decode("utf-8")).get("version")
    except Exception:
        return "unknown"
    # The version is not free text: it is never masked. A version of four numbers
    # is spelled with a hyphen, and any other match refuses the row head.
    return spell_version(ver) if isinstance(ver, str) and ver else "unknown"


def provenance_columns(
    seed: int,
    cell: dict[str, Any],
    *,
    model: str,
    server_version: str,
    repo_dir: Path | None = None,
) -> dict[str, Any]:
    """The common columns for one new row, in order. `cell` holds the cell's factors."""
    # The shared module reads the commit and the patch hash (from git, or from COPACK_COMMIT
    # and COPACK_PATCH_SHA in a tree with no .git), builds the 30 columns and checks them.
    evict = str(cell.get("evict", "none"))
    with _shared_rule():
        state = _prov.source_state(repo_dir or REPO_ROOT)
    if state.diff:
        check_diff_no_leak(state.diff)
        _PATCHES[state.patch_sha] = state.diff
        # The diff is checked above, through this harness's own name for the check.
        state = _prov.SourceState(state.commit, state.patch_sha, "", state.route)
    with _shared_rule():
        return _prov.provenance(
            "vllm_bench", seed,
            {"evict": evict, "sched": str(cell.get("sched", "none")), "offload": 0 if evict == "none" else 1,
             "fleet_n": int(cell.get("fleet_n", 0)), "workload_id": str(cell.get("workload_id", "")),
             "cell_extra": dict(cell.get("cell_extra", {}))},
            server="vllm", server_version=server_version, model=model,
            harness_version=copack_agents.__version__, state=state,
        )


def check_out_header(out_p: Path, fieldnames: list[str]) -> None:
    """Stop if the file exists with another header (old result files have none of these columns)."""
    if not out_p.exists():
        return
    with out_p.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if header != fieldnames:
        raise HarnessError(f"{out_p.name} exists with a different header; give --out-csv a new file")


def append_rows(out_p: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Check every row, then append them all. A dirty run saves its diff beside the file."""
    for row in rows:
        if list(row.keys()) != fieldnames:
            raise HarnessError("row columns differ from the file's columns")
        check_no_leak(row)
    check_out_header(out_p, fieldnames)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not out_p.exists()
    with out_p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_hdr:
            w.writeheader()
        w.writerows(rows)
    for sha in {str(r.get("patch_sha", "")) for r in rows} - {""}:
        patch_p = out_p.parent / f"patch-{sha}.diff"
        if sha in _PATCHES and not patch_p.exists():
            patch_p.write_text(_PATCHES[sha], encoding="utf-8")


def save_unwritten_rows(out_p: Path, fieldnames: list[str], rows: list[dict[str, Any]], reason: str) -> Path:
    """Keep measured rows that the results file did not take, as one JSON file in the raw folder."""
    folder = raw_dir(experiment_id(), out_p)
    folder.mkdir(parents=True, exist_ok=True)
    run_id = str(rows[0].get("run_id", "")) if rows else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):  # the name of the file is never a path
        run_id = f"vllm_bench-{uuid.uuid4().hex[:16]}"
    saved = folder / f"unwritten-{run_id}.json"
    # Once more, directly before the write: a link can have come since the first check.
    if in_results(saved.parent, out_p) or saved.is_symlink():
        raise HarnessError("the raw folder now leads into results/; the measured rows are not written there")
    shas = {str(r.get("patch_sha", "")) for r in rows} - {""}
    body = {
        "schema": "copack-unwritten-rows/1", "out_csv": out_p.name, "reason": reason,
        "fieldnames": fieldnames, "rows": rows,
        "patches": {sha: _PATCHES[sha] for sha in sorted(shas) if sha in _PATCHES},
    }
    saved.write_text(json.dumps(body, indent=2, default=str) + "\n", encoding="utf-8")
    return saved


def write_rows(out_p: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Append measured rows. If the file does not take them, save them in the raw folder and stop.

    The rows of a finished measurement are never lost and never go under results/
    unchecked. No value is masked or replaced: no column of these rows is free
    text. A row that matches a rule only now, or a write that fails with any
    error, sends the rows to the JSON file. The error names the cause (for a
    leak, the column), and the exit code is not 0.
    """
    if END_CAUSE_COLUMN in fieldnames:
        for row in rows:  # these are rows of measurements that reached their end
            row.setdefault(END_CAUSE_COLUMN, END_CAUSE_DONE)
    try:
        append_rows(out_p, fieldnames, rows)
    except Exception as exc:  # any error: the measurement is done and must not be lost
        # The message goes to the console and to a raw file, which are not checked,
        # and it must name the column. So it keeps its words; only addresses go.
        reason = sanitize_text(f"{type(exc).__name__}: {exc}" if not isinstance(exc, HarnessError) else str(exc))
        try:
            saved = save_unwritten_rows(out_p, fieldnames, rows, reason)
        except Exception:
            print(json.dumps({"unwritten_rows": rows}, default=str), file=sys.stderr)
            raise HarnessError(
                f"{reason}. The raw folder cannot be written either; the measured rows are printed above"
            ) from exc
        raise HarnessError(
            f"{reason}. The measured rows are saved as {saved.name} in the raw folder of this experiment"
        ) from exc


def stream_vllm_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    priority: int | None = None,
    cache_salt: str | None = None,
    agent_id: str | None = None,
    io_gate: Any | None = None,
    timeout_s: float = 600.0,
    usage_out: dict[str, Any] | None = None,
) -> tuple[float, float, int]:
    """Stream /v1/completions and return (ttft_ms, total_ms, output_tokens).

    When io_gate is supplied (v2.3), holds active_kv_reads during the prefill/KV-reload
    TTFT window and releases it immediately on first token so background sandbox NVMe
    checkpoints yield only while vLLM is loading KV blocks from SSD.

    When usage_out is supplied, the request asks the server for its token counts
    (stream_options.include_usage) and the server's `usage` object is copied into
    it. Without it the request has no stream_options.
    """
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if priority is not None:
        payload["priority"] = int(priority)
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt
    if agent_id is not None:
        payload["kv_transfer_params"] = {"agent_id": agent_id}
    if usage_out is not None:
        payload["stream_options"] = {"include_usage": True}

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft_ms = 0.0
    toks = 0
    gate_entered = False
    if io_gate is not None:
        io_gate.enter_kv_read()
        gate_entered = True
    try:
        host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
        ctx = (
            _DIRECT_OPENER.open(req, timeout=timeout_s)
            if host in ("127.0.0.1", "localhost", "::1")
            else urllib.request.urlopen(req, timeout=timeout_s)
        )
        with ctx as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                if usage_out is not None:
                    try:
                        chunk = json.loads(body)
                    except json.JSONDecodeError:
                        chunk = {"choices": [body]}
                    if chunk.get("usage"):
                        usage_out.update(chunk["usage"])
                    if not chunk.get("choices"):
                        continue  # the usage chunk carries no token
                if ttft_ms == 0.0:
                    ttft_ms = (time.monotonic() - t0) * 1000.0
                    if gate_entered:
                        io_gate.exit_kv_read()
                        gate_entered = False
                toks += 1
    finally:
        if gate_entered:
            io_gate.exit_kv_read()
    total_ms = (time.monotonic() - t0) * 1000.0
    return ttft_ms or total_ms, total_ms, toks


def run_cache_salt_check(base_url: str, model: str) -> dict[str, Any]:
    prefix, docs = build_real_code_corpus()
    prompt = prefix + "\n".join(docs[:4])[:24000] + "\n# Summarize the module above:\n"
    reg = CacheSaltRegistry()
    salt_a = reg.derive("agent_alpha")
    salt_b = reg.derive("agent_beta")

    cold_ms, _, _ = stream_vllm_completion(base_url, model, prompt, max_tokens=4, cache_salt=salt_a)
    same_ms, _, _ = stream_vllm_completion(base_url, model, prompt, max_tokens=4, cache_salt=salt_a)
    diff_ms, _, _ = stream_vllm_completion(base_url, model, prompt, max_tokens=4, cache_salt=salt_b)
    return {
        "model": model,
        "cold_ms": round(cold_ms, 1),
        "same_salt_ms": round(same_ms, 1),
        "diff_salt_ms": round(diff_ms, 1),
        "isolated": (same_ms < cold_ms * 0.45) and (diff_ms > same_ms * 2.5),
    }


def run_live_t4_eval(
    base_url: str,
    model: str,
    policy_label: str,
    use_priority: bool,
    phase_map_path: str,
    nvme_mount: str,
    corpus_dir: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    trace = load_or_generate_trace(T4_TRACE, seed=seed)
    shared_prefix, docs = build_real_code_corpus(Path(corpus_dir) if corpus_dir else None)
    pri_helper = PrioritySchedulerHelper(
        phase_map_path=Path(phase_map_path),
        priority_enabled=use_priority,
    )
    block_dev = detect_block_device(nvme_mount)
    r_start, w_start = get_block_rw_bytes(block_dev)

    ttfts: list[float] = []
    short_ttfts: list[float] = []
    heavy_ttfts: list[float] = []
    t_run0 = time.monotonic()

    def _run_agent(a: dict[str, Any]) -> None:
        aid = a["agent_id"]
        nid = int(a["numeric_id"])
        is_heavy = (nid % 2 == 1)
        stagger = float(a["stagger_s"])
        if stagger > 0:
            time.sleep(stagger)

        # Build cumulative real-code prompt history for this agent
        history = shared_prefix + f"\n# AGENT_SESSION {aid}\n"
        for t in a["turns"]:
            tidx = int(t["turn_idx"])
            ntoks = int(t["new_tokens"])
            otoks = int(t["output_tokens"])
            tslp = float(t["tool_sleep_s"])
            idle_s = float(t["human_idle_s"])

            # Approximate ~4 chars/token from real Python files
            doc = docs[(nid * 7 + tidx) % len(docs)]
            chunk_chars = max(512, ntoks * 4)
            history += f"\n# TURN {tidx} TOOL_OUTPUT\n" + (doc * 4)[:chunk_chars]

            # Use only observed per-agent tool-duration EWMA (never leak future trace sleep!)
            pri_helper.set_agent_phase(aid, PHASE_THINKING, est_prefill_toks=ntoks, expected_tool_s=None)
            pri = pri_helper.compute_priority(aid, ntoks) if use_priority else None
            ttft_ms, _, _ = stream_vllm_completion(
                base_url, model, history, max_tokens=otoks, priority=pri, agent_id=aid
            )
            pri_helper.observe_ttft(aid, ttft_ms / 1000.0)

            ttfts.append(ttft_ms)
            if is_heavy:
                heavy_ttfts.append(ttft_ms)
            else:
                short_ttfts.append(ttft_ms)

            # Simulate tool execution phase (using observed EWMA, not future sleep oracle)
            pri_helper.set_agent_phase(aid, PHASE_ACTING, est_prefill_toks=ntoks, expected_tool_s=None)
            time.sleep(tslp)
            pri_helper.observe_tool_duration(aid, tslp)

            if idle_s > 0:
                pri_helper.set_agent_phase(aid, PHASE_IDLE)
                time.sleep(idle_s)

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_run_agent, a) for a in trace["agents"]]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    makespan_s = time.monotonic() - t_run0
    r_end, w_end = get_block_rw_bytes(block_dev)
    return {
        "model": model,
        "policy": policy_label,
        "priority": use_priority,
        "makespan_s": round(makespan_s, 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "short_p95_ms": round(percentile(short_ttfts, 95), 1),
        "heavy_p95_ms": round(percentile(heavy_ttfts, 95), 1),
        "heavy_max_ms": round(max(heavy_ttfts) if heavy_ttfts else 0.0, 1),
        "nvme_read_gb": round(max(0, r_end - r_start) / (1024**3), 2),
        "nvme_write_gb": round(max(0, w_end - w_start) / (1024**3), 2),
    }


def run_stage0b_probe(
    base_url: str,
    model: str,
    nvme_mount: str,
    ctx_tokens_list: list[int],
    cpu_gb_label: str = "2.0G",
    *,
    row_head: Callable[[], dict[str, Any]] | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Measure Cold prefill vs GPU hit vs NVMe reload TTFT across context sizes.

    `row_head`, if given, is called at the start of each probe, and its columns
    go in front of the probe's row. `on_row`, if given, gets each row when its
    probe ends, so that a later probe that fails does not lose it.
    """
    prefix, docs = build_real_code_corpus()
    big_corpus = "\n".join(docs * 8)
    block_dev = detect_block_device(nvme_mount)
    rows: list[dict[str, Any]] = []

    for ctx_tok in ctx_tokens_list:
        head = row_head() if row_head is not None else {}
        tag = f"s0b_{uuid.uuid4().hex[:8]}"
        # ~3.6 chars per token for Python code
        prompt = f"# UNIQUE_PROBE {tag}\n" + prefix + big_corpus[: int(ctx_tok * 3.6)] + "\n# Summary:\n"

        # 1. Cold prefill (fills GPU + offloads to CPU + NVMe)
        cold_ms, _, _ = stream_vllm_completion(base_url, model, prompt, max_tokens=4, agent_id="probe_main")
        # 2. Immediate GPU hit
        gpu_ms, _, _ = stream_vllm_completion(base_url, model, prompt, max_tokens=4, agent_id="probe_main")

        # 3. Flush GPU + CPU tiers with unique dummy prompts so target lives ONLY on NVMe
        for f_i in range(10):
            flush_p = f"# FLUSH_{tag}_{f_i}\n" + big_corpus[f_i * 7000 : f_i * 7000 + 64000] + "\n# End:\n"
            stream_vllm_completion(base_url, model, flush_p, max_tokens=2, agent_id=f"flush_{f_i}")
        time.sleep(2.0)  # allow async NVMe store to complete

        # 4. Reload from NVMe (or CPU if buffer held it)
        r0, _ = get_block_rw_bytes(block_dev)
        reload_ms, _, _ = stream_vllm_completion(base_url, model, prompt, max_tokens=4, agent_id="probe_main")
        r1, _ = get_block_rw_bytes(block_dev)
        read_mb = max(0, r1 - r0) / (1024**2)

        row = {
            "model": model,
            "cpu_buf": cpu_gb_label,
            "ctx_tokens": ctx_tok,
            "cold_ms": round(cold_ms, 1),
            "gpu_hit_ms": round(gpu_ms, 1),
            "reload_ms": round(reload_ms, 1),
            "speedup_vs_cold": round(cold_ms / max(0.1, reload_ms), 2),
            "nvme_read_mb": round(read_mb, 1),
        }
        print(json.dumps(row), flush=True)
        rows.append({**head, **row})
        if on_row is not None:
            on_row(rows[-1])
    return rows


# ---------------------------------------------------------------------------
# Staging-buffer sweep. The CPU buffer is a start-up setting of the server, so
# the sweep has two steps. `sweep-plan` asks a running server how many tokens
# each probe prompt has and writes one plan cell per buffer size. The run script
# then starts the server once per cell with that size and calls `sweep`.
# ---------------------------------------------------------------------------
SWEEP_PLAN_SCHEMA = "copack-sweep-plan/1"
SWEEP_METRICS = (
    "cell", "cpu_buf_bytes", "buf_ratio", "ratio_base", "base_tokens", "buf_ratio_actual",
    "ctx_tokens", "prompt_tokens", "kv_bytes_per_token", "block_tokens", "repeat",
    "reload_conc", "conc_idx", "cold_ms", "gpu_hit_ms", "reload_ms", "speedup_vs_cold",
    "nvme_read_mb", "flush_tokens", "storage", END_CAUSE_COLUMN,
)


def sweep_tag(seed: int, *parts: Any) -> str:
    """A probe tag that is the same in every process for the same seed and parts."""
    key = ":".join(str(p) for p in (seed, "sweep", *parts))
    return "sw_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def sweep_prompt(prefix: str, corpus: str, tag: str, n_chars: int) -> str:
    """The stage0b probe prompt, with the corpus part cut to n_chars characters."""
    if n_chars > len(corpus):
        raise HarnessError("the corpus is too short for a probe prompt of this size")
    return f"# UNIQUE_PROBE {tag}\n" + prefix + corpus[:n_chars] + "\n# Summary:\n"


def usage_prompt_tokens(usage: Any) -> int:
    """The prompt size the server counted. There is no fallback to characters."""
    toks = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    if isinstance(toks, bool) or not isinstance(toks, int) or toks <= 0:
        raise HarnessError(
            "the server sent no usage.prompt_tokens. The sweep sizes the buffer in tokens "
            "that the server counted, and it does not estimate them from characters."
        )
    return toks


def measure_prompt_tokens(base_url: str, model: str, prompt: str, timeout_s: float = 600.0) -> int:
    """Send the prompt once (one output token, no stream) and return its size in tokens."""
    payload = {"model": model, "prompt": prompt, "max_tokens": 1, "temperature": 0.0}
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise HarnessError(
            f"the server refused a sizing prompt of {len(prompt)} characters (HTTP {exc.code}); "
            "it may be longer than the model's context"
        ) from exc
    return usage_prompt_tokens(body.get("usage") if isinstance(body, dict) else None)


def size_prompt_to_tokens(
    base_url: str,
    model: str,
    prefix: str,
    corpus: str,
    ctx_tok: int,
    seed: int,
    chars_per_token: float,
    tol_tokens: int,
    max_rounds: int = 6,
) -> tuple[int, int]:
    """Find the corpus length whose probe prompt the server counts as ctx_tok tokens.

    Returns (corpus characters, measured prompt tokens), with the tokens within
    tol_tokens of ctx_tok. Each round sends the whole prompt once.
    """
    fixed = len(sweep_prompt(prefix, corpus, sweep_tag(seed, "plan"), 0))
    n_chars = int(ctx_tok * chars_per_token) - fixed
    for rnd in range(max_rounds):
        if n_chars <= 0:
            raise HarnessError(f"a prompt of {ctx_tok} tokens is shorter than the fixed part of the probe prompt")
        prompt = sweep_prompt(prefix, corpus, sweep_tag(seed, "plan", ctx_tok, rnd), n_chars)
        toks = measure_prompt_tokens(base_url, model, prompt)
        if abs(toks - ctx_tok) <= tol_tokens:
            return n_chars, toks
        n_chars += round((ctx_tok - toks) * len(prompt) / toks)
    raise HarnessError(f"could not size a prompt to {ctx_tok} tokens within {tol_tokens} in {max_rounds} rounds")


def build_sweep_plan(
    base_url: str,
    model: str,
    seed: int,
    ctx_list: list[int],
    ratios: list[float],
    *,
    kv_bytes_per_token: int | None = None,
    block_tokens: int = 256,
    ratio_base: str = "own",
    repeats: int = 3,
    conc_list: list[int] | None = None,
    flush_count: int = 10,
    storage: str = "nvme",
) -> dict[str, Any]:
    """Measure each probe prompt in tokens and turn each ratio into a buffer size.

    A buffer is `ratio` x the KV bytes of one prompt, as a whole number of blocks.
    With ratio_base `own` each context size gets its own buffers. With `largest`
    every buffer is a ratio of the largest prompt and serves all context sizes.
    """
    conc_list = conc_list or [1]
    bpt = check_sweep_plan_inputs(
        model, ctx_list, ratios, kv_bytes_per_token=kv_bytes_per_token, block_tokens=block_tokens,
        ratio_base=ratio_base, repeats=repeats, conc_list=conc_list, flush_count=flush_count, storage=storage,
    )

    prefix, docs = build_real_code_corpus()
    corpus = "\n".join(docs * 8)
    return _measure_sweep_plan(
        base_url, model, seed, ctx_list, ratios, bpt, prefix, corpus, block_tokens=block_tokens,
        ratio_base=ratio_base, repeats=repeats, conc_list=conc_list, flush_count=flush_count, storage=storage,
    )


def check_sweep_plan_inputs(
    model: str,
    ctx_list: list[int],
    ratios: list[float],
    *,
    kv_bytes_per_token: int | None,
    block_tokens: int,
    ratio_base: str,
    repeats: int,
    conc_list: list[int],
    flush_count: int,
    storage: str,
) -> int:
    """Every check of a plan's inputs that needs no server. Returns the KV bytes per token."""
    bpt = kv_bytes_per_token or MODEL_KV_BYTES_PER_TOKEN.get(model)
    if not bpt or bpt <= 0:
        raise HarnessError(f"no KV size per token is known for model {model}; give --kv-bytes-per-token")
    if not ratios or any(not math.isfinite(r) or r <= 0 or r > MAX_SWEEP_RATIO for r in ratios):
        raise HarnessError(f"each buffer ratio must be a number above 0 and at most {MAX_SWEEP_RATIO:g}")
    if not ctx_list or min(ctx_list) <= 0 or block_tokens <= 0:
        raise HarnessError("context sizes and the block size must be above 0")
    if repeats < 1 or min(conc_list) < 1 or flush_count < 0:
        raise HarnessError("repeats and concurrent reloads must be 1 or more")
    # The probe tag holds the context size and the number of concurrent reloads,
    # so a value given twice would send the first group's prompts again.
    if len(set(ctx_list)) != len(ctx_list) or len(set(conc_list)) != len(conc_list):
        raise HarnessError("a context size or a number of concurrent reloads is given twice; give each value once")
    if ratio_base not in ("own", "largest") or not _TOKEN_RE.fullmatch(storage):
        raise HarnessError("the ratio base must be own or largest, and the storage label a lower-case token")
    return bpt


def _measure_sweep_plan(
    base_url: str,
    model: str,
    seed: int,
    ctx_list: list[int],
    ratios: list[float],
    bpt: int,
    prefix: str,
    corpus: str,
    *,
    block_tokens: int,
    ratio_base: str,
    repeats: int,
    conc_list: list[int],
    flush_count: int,
    storage: str,
) -> dict[str, Any]:
    """The part of build_sweep_plan that asks the server: sizes the prompts and makes the cells."""
    # A short prompt first: it gives the characters per token without any risk
    # of a prompt longer than the model's context.
    sample = sweep_prompt(prefix, corpus, sweep_tag(seed, "plan", "sample"), 8000)
    chars_per_token = len(sample) / measure_prompt_tokens(base_url, model, sample)
    prompts: dict[str, dict[str, int]] = {}
    for ctx in sorted(set(ctx_list)):
        n_chars, toks = size_prompt_to_tokens(
            base_url, model, prefix, corpus, ctx, seed, chars_per_token, max(1, block_tokens // 2)
        )
        prompts[str(ctx)] = {"prompt_chars": n_chars, "prompt_tokens": toks}

    block_bytes = block_tokens * bpt
    groups = [(c, [c]) for c in ctx_list] if ratio_base == "own" else [(max(ctx_list), list(ctx_list))]
    cells: list[dict[str, Any]] = []
    for base_ctx, ctxs in groups:
        base_tokens = prompts[str(base_ctx)]["prompt_tokens"]
        ratio_of_blocks: dict[int, float] = {}
        for ratio in ratios:
            n_blocks = int(ratio * base_tokens / block_tokens + 0.5)
            if n_blocks < 1:
                raise HarnessError(
                    f"ratio {ratio} of the {base_tokens}-token prompt is less than one block of "
                    f"{block_tokens} tokens; the smallest ratio for this prompt is "
                    f"{0.5 * block_tokens / base_tokens:.4f}"
                )
            # Two different ratios with one buffer would give two labels for one point.
            if ratio_of_blocks.setdefault(n_blocks, ratio) != ratio:
                raise HarnessError(
                    f"ratios {ratio_of_blocks[n_blocks]} and {ratio} of the {base_tokens}-token prompt both "
                    f"give a buffer of {n_blocks} blocks of {block_tokens} tokens; give ratios that are "
                    "a block or more apart"
                )
            cells.append({
                "cell": len(cells), "ratio": ratio, "base_ctx": base_ctx, "base_tokens": base_tokens,
                "cpu_bytes": n_blocks * block_bytes, "ctx_list": ctxs,
            })
    return {
        "schema": SWEEP_PLAN_SCHEMA, "model": model, "seed": seed,
        "kv_bytes_per_token": bpt, "block_tokens": block_tokens, "block_bytes": block_bytes,
        "ratio_base": ratio_base, "repeats": repeats, "conc": conc_list,
        "flush_count": flush_count, "storage": storage, "prompts": prompts, "cells": cells,
    }


def load_sweep_plan(plan_file: str | None, cell_idx: int | None, model: str, seed: int) -> dict[str, Any]:
    """Read a plan and check that it is for this model, this seed and has the cell."""
    if not plan_file or cell_idx is None:
        raise HarnessError("--mode sweep needs --plan-file and --plan-cell")
    try:
        plan = json.loads(Path(plan_file).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HarnessError("the plan file cannot be read; make it with --mode sweep-plan") from exc
    if not isinstance(plan, dict) or plan.get("schema") != SWEEP_PLAN_SCHEMA:
        raise HarnessError(f"the plan file is not a {SWEEP_PLAN_SCHEMA} plan")
    if plan["model"] != model or plan["seed"] != seed:
        raise HarnessError(
            f"the plan is for model {plan['model']} and seed {plan['seed']}; "
            "run the sweep with the same --model and --seed"
        )
    if not 0 <= cell_idx < len(plan["cells"]):
        raise HarnessError(f"the plan has cells 0 to {len(plan['cells']) - 1}, not {cell_idx}")
    groups = [plan["conc"], *(c["ctx_list"] for c in plan["cells"])]
    if any(len(set(g)) != len(g) for g in groups):
        raise HarnessError(
            "the plan holds a context size or a number of concurrent reloads twice; make it again with --mode sweep-plan"
        )
    return plan


def run_sweep_cell(
    base_url: str,
    model: str,
    nvme_mount: str,
    plan: dict[str, Any],
    cell_idx: int,
    row_head: Callable[[int], dict[str, Any]],
    on_rows: Callable[[list[dict[str, Any]]], None],
) -> None:
    """Probe one plan cell against a server that runs with the cell's buffer size.

    One probe is the stage0b sequence: cold prefill, GPU hit, flush, reload. It
    runs `repeats` times for each context size and each number of concurrent
    reloads, with a new prompt tag each time. With n concurrent reloads, n
    prompts are filled one by one and then reloaded at the same moment. Each
    reloaded prompt gives one row; `row_head(n)` gives its first columns.
    The cold prefill of a probe is its recompute control.
    """
    cell = plan["cells"][cell_idx]
    seed, bpt = int(plan["seed"]), int(plan["kv_bytes_per_token"])
    tol_tokens = max(1, int(plan["block_tokens"]) // 2)  # the tolerance of the plan step
    prefix, docs = build_real_code_corpus()
    corpus = "\n".join(docs * 8)
    block_dev = detect_block_device(nvme_mount)

    for ctx in cell["ctx_list"]:
        n_chars = int(plan["prompts"][str(ctx)]["prompt_chars"])
        plan_tokens = int(plan["prompts"][str(ctx)]["prompt_tokens"])
        for conc in plan["conc"]:
            for rep in range(int(plan["repeats"])):
                heads = [row_head(conc) for _ in range(conc)]  # one run_id per row
                tags = [sweep_tag(seed, cell_idx, ctx, conc, rep, j) for j in range(conc)]
                prompts = [sweep_prompt(prefix, corpus, t, n_chars) for t in tags]
                agents = [f"probe_{j}" for j in range(conc)]

                # 1. Cold prefill of each prompt; the server reports its size in tokens.
                cold_ms, toks = [], []
                for p, aid in zip(prompts, agents):
                    usage: dict[str, Any] = {}
                    ms, _, _ = stream_vllm_completion(base_url, model, p, max_tokens=4, agent_id=aid, usage_out=usage)
                    cold_ms.append(ms)
                    toks.append(usage_prompt_tokens(usage))
                    # The buffer is a ratio of the tokens the plan measured. A server that
                    # counts this prompt otherwise would get another ratio than the row says.
                    if abs(toks[-1] - plan_tokens) > tol_tokens:
                        raise HarnessError(
                            f"a probe of the {ctx}-token prompt has {toks[-1]} tokens, but the plan measured "
                            f"{plan_tokens}; the cell stops, and the group of this probe writes no row. "
                            "Make the plan again against this server"
                        )
                # 2. GPU hit
                gpu_ms = [
                    stream_vllm_completion(base_url, model, p, max_tokens=4, agent_id=aid)[0]
                    for p, aid in zip(prompts, agents)
                ]
                # 3. Flush the GPU and CPU tiers with other prompts
                flush_tokens = 0
                for f_i in range(int(plan["flush_count"])):
                    flush_p = f"# FLUSH_{tags[0]}_{f_i}\n" + corpus[f_i * 7000 : f_i * 7000 + 64000] + "\n# End:\n"
                    usage = {}
                    stream_vllm_completion(
                        base_url, model, flush_p, max_tokens=2, agent_id=f"flush_{f_i}", usage_out=usage
                    )
                    flush_tokens += usage_prompt_tokens(usage)
                time.sleep(2.0)  # allow async NVMe store to complete

                # 4. Reload every prompt at the same moment
                start = threading.Barrier(conc)

                def _reload(j: int) -> float:
                    start.wait()
                    return stream_vllm_completion(base_url, model, prompts[j], max_tokens=4, agent_id=agents[j])[0]

                r0, _ = get_block_rw_bytes(block_dev)
                with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                    reload_ms = list(pool.map(_reload, range(conc)))
                r1, _ = get_block_rw_bytes(block_dev)
                read_mb = max(0, r1 - r0) / (1024**2)  # of the whole group of reloads

                rows = []
                for j in range(conc):
                    row = {
                        "cell": cell_idx,
                        "cpu_buf_bytes": cell["cpu_bytes"],
                        "buf_ratio": cell["ratio"],
                        "ratio_base": plan["ratio_base"],
                        "base_tokens": cell["base_tokens"],
                        "buf_ratio_actual": round(cell["cpu_bytes"] / (toks[j] * bpt), 4),
                        "ctx_tokens": ctx,
                        "prompt_tokens": toks[j],
                        "kv_bytes_per_token": bpt,
                        "block_tokens": plan["block_tokens"],
                        "repeat": rep,
                        "reload_conc": conc,
                        "conc_idx": j,
                        "cold_ms": round(cold_ms[j], 1),
                        "gpu_hit_ms": round(gpu_ms[j], 1),
                        "reload_ms": round(reload_ms[j], 1),
                        "speedup_vs_cold": round(cold_ms[j] / max(0.1, reload_ms[j]), 2),
                        "nvme_read_mb": round(read_mb, 1),
                        "flush_tokens": flush_tokens,
                        "storage": plan["storage"],
                    }
                    print(json.dumps(row), flush=True)
                    rows.append({**heads[j], **row})
                on_rows(rows)


def main() -> int:
    # No short forms of the long options: the run scripts refuse the options they
    # set themselves by their full names.
    ap = argparse.ArgumentParser(description="Live vLLM 0.35.0 benchmark harness", allow_abbrev=False)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=("salt", "t4", "stage0b", "sweep-plan", "sweep"), default="t4")
    ap.add_argument("--policy-label", default="auto_belady_pri")
    ap.add_argument("--cpu-gb-label", default="2.0G")
    ap.add_argument("--ctx-list", nargs="+", type=int, default=[4096, 8192, 16384, 24576])
    ap.add_argument("--priority", action="store_true")
    ap.add_argument("--phase-map", default="/dev/shm/coloc_agent_phases.json")
    ap.add_argument("--nvme-mount", default=None,
                    help=f"the mount that holds the KV files (default {DEFAULT_NVME_MOUNT}). It must name a folder")
    ap.add_argument("--corpus-dir", default=None)
    ap.add_argument("--out-csv", default=None,
                    help="default: results/runs/<experiment id>/vllm_<mode>.csv")
    ap.add_argument("--seed", type=int, default=42, help="run seed (42 is the seed of every older run)")
    ap.add_argument("--evict", default=None,
                    help="the server's eviction policy, for the results row: lru, arc, auto_belady, "
                         "high_queue, low_queue, eta_s or none (default none)")
    ap.add_argument("--cpu-kv-bytes", type=int, default=None,
                    help="the server's CPU KV buffer in bytes, for the results row")
    sw = ap.add_argument_group("staging-buffer sweep (--mode sweep-plan, then --mode sweep per cell)")
    sw.add_argument("--plan-file", default=None, help="plan to write (sweep-plan) or to read (sweep)")
    sw.add_argument("--plan-cell", type=int, default=None, help="sweep: index of the plan cell to probe")
    sw.add_argument("--sweep-ratios", nargs="+", type=float, default=[0.75, 1.0, 1.1, 1.25, 1.5],
                    help="buffer sizes as ratios of one prompt's KV, in tokens the server counted")
    sw.add_argument("--sweep-repeats", type=int, default=3, help="probes per point")
    sw.add_argument("--sweep-conc", nargs="+", type=int, default=[1],
                    help="numbers of prompts to reload at the same moment")
    sw.add_argument("--sweep-ratio-base", choices=("own", "largest"), default="own",
                    help="own: ratios of each context size's prompt. largest: ratios of the largest "
                         "prompt, with one buffer for all context sizes (reload against recompute). "
                         "With largest, the column buf_ratio is the ratio of the largest prompt, and "
                         "buf_ratio_actual is the ratio of the row's own prompt")
    sw.add_argument("--sweep-flush-count", type=int, default=10,
                    help="prompts sent between fill and reload to push the probe out of GPU and CPU")
    sw.add_argument("--sweep-storage", default="nvme", help="label of the KV storage, for the row")
    sw.add_argument("--kv-bytes-per-token", type=int, default=None,
                    help="KV bytes per token of the model, if the harness does not know the model")
    sw.add_argument("--kv-block-tokens", type=int, default=256, help="the server's KV block size in tokens")
    ap.add_argument("--check-only", action="store_true",
                    help="make every check of this call that needs no server, send no request, write "
                         "nothing, and print CHECK OK. The run scripts call it before a server starts")
    args = ap.parse_args()
    try:
        return _run(args)
    except HarnessError as exc:
        print(f"error: {sanitize_text(str(exc))}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    # Checked in every mode, before the first request: the switches, the pattern
    # file, and the free text that goes into a row, a plan or the run's output.
    exp = experiment_id()
    check_pattern_file_setting(exp)
    enforce_eager()
    # The model name and the two labels are not free text: a match refuses the run.
    check_no_leak({"model": args.model, "policy": args.policy_label, "cpu_buf": args.cpu_gb_label})
    raw = raw_dir(exp)
    if min(args.ctx_list) <= 0:
        raise HarnessError("each context size of --ctx-list must be above 0")

    def checked() -> int:
        print(f"CHECK OK {args.mode}")
        return 0

    if args.mode == "salt":
        if args.check_only:
            return checked()
        res = run_cache_salt_check(args.base_url, args.model)
        print(json.dumps(res, indent=2))
        return 0 if res["isolated"] else 1

    if args.mode == "sweep-plan":
        if not args.plan_file:
            raise HarnessError("--mode sweep-plan needs --plan-file")
        if exp != "DRY" and args.sweep_repeats < 3:
            raise HarnessError(f"experiment {exp} needs 3 or more repeats per point, not {args.sweep_repeats}")
        check_file_target(Path(args.plan_file), "--plan-file", "the plan file")
        if args.check_only:
            check_sweep_plan_inputs(
                args.model, args.ctx_list, args.sweep_ratios, kv_bytes_per_token=args.kv_bytes_per_token,
                block_tokens=args.kv_block_tokens, ratio_base=args.sweep_ratio_base, repeats=args.sweep_repeats,
                conc_list=args.sweep_conc, flush_count=args.sweep_flush_count, storage=args.sweep_storage,
            )
            return checked()
        plan = build_sweep_plan(
            args.base_url, args.model, args.seed, args.ctx_list, args.sweep_ratios,
            kv_bytes_per_token=args.kv_bytes_per_token, block_tokens=args.kv_block_tokens,
            ratio_base=args.sweep_ratio_base, repeats=args.sweep_repeats, conc_list=args.sweep_conc,
            flush_count=args.sweep_flush_count, storage=args.sweep_storage,
        )
        check_no_leak(plan, "plan value")
        plan_p = Path(args.plan_file)
        plan_p.parent.mkdir(parents=True, exist_ok=True)
        plan_p.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        # One line per server start, for the run script: CELL <index> <cpu bytes>
        for c in plan["cells"]:
            print(f"CELL {c['cell']} {c['cpu_bytes']}")
        return 0

    # Everything a row needs is checked here, before the first completion request.
    if exp != "DRY" and args.evict is None:
        raise HarnessError("a planned experiment needs --evict, so that the row names the server's policy")
    evict = args.evict or "none"
    # These modes read the disk counters of the mount. A value that the operator
    # gives must name a folder in every run. The default is taken as it is in a
    # DRY or OLD run, and must be there for a planned experiment.
    nvme_given = args.nvme_mount is not None
    args.nvme_mount = args.nvme_mount or DEFAULT_NVME_MOUNT
    if not Path(args.nvme_mount).is_dir() and (nvme_given or exp not in ("DRY", "OLD")):
        raise HarnessError("--nvme-mount must name a folder; there is none at that place")
    out_p = Path(args.out_csv) if args.out_csv else Path("results") / "runs" / exp / f"vllm_{args.mode}.csv"
    if out_p.resolve().parent.name == "results":
        raise HarnessError(
            "--out-csv names a file directly in results/, which holds the old results; "
            "new rows go under results/runs/<experiment id>/"
        )
    check_file_target(out_p, "--out-csv", "the results file")
    raw = raw_dir(exp, out_p)  # once more, now against the results folder of this run's own file
    check_can_write(raw, "the raw folder (COPACK_RAW_DIR)")
    # A check without a server cannot ask for the version. The real run checks it
    # with its first row head, before the first completion request.
    server_version = "unknown" if args.check_only else fetch_server_version(args.base_url)
    extra: dict[str, Any] = {}
    if args.cpu_kv_bytes is not None:
        extra["cpu_kv_gb"] = round(args.cpu_kv_bytes / 1024**3, 4)
    if os.environ.get("COPACK_ACCESS_LOG"):
        extra["access_log"] = Path(os.environ["COPACK_ACCESS_LOG"]).name

    def head(sched: str, fleet_n: int, workload: str, more: dict[str, Any] | None = None) -> dict[str, Any]:
        cell = {"evict": evict, "sched": sched, "fleet_n": fleet_n,
                "workload_id": f"{workload}-n{fleet_n}-s{args.seed}", "cell_extra": {**extra, **(more or {})}}
        return provenance_columns(args.seed, cell, model=args.model, server_version=server_version)

    if args.mode == "sweep" and args.check_only and not args.plan_file:
        # Before the plan exists (the plan step needs a server), the checks of a
        # cell are the header and the row head, with stand-in values for the cell.
        check_out_header(out_p, [*COMMON_COLUMNS, *SWEEP_METRICS])
        head("fcfs", 1, "staging_sweep", {
            "buf_ratio": 1.0, "cpu_kv_gb": 1.0, "ratio_base": args.sweep_ratio_base, "reload_conc": 1,
            "storage": args.sweep_storage,
        })
        return checked()

    if args.mode == "sweep":
        plan = load_sweep_plan(args.plan_file, args.plan_cell, args.model, args.seed)
        cell = plan["cells"][args.plan_cell]
        if exp != "DRY" and int(plan["repeats"]) < 3:
            raise HarnessError(f"experiment {exp} needs 3 or more repeats per point; the plan has {plan['repeats']}")
        if args.cpu_kv_bytes is None:
            raise HarnessError(
                "--mode sweep needs --cpu-kv-bytes, the buffer the server runs with; "
                "without it the row would state the plan's buffer unchecked"
            )
        if args.cpu_kv_bytes != cell["cpu_bytes"]:
            raise HarnessError(
                f"the server runs with {args.cpu_kv_bytes} bytes, but plan cell {args.plan_cell} "
                f"is for {cell['cpu_bytes']} bytes"
            )
        fields = [*COMMON_COLUMNS, *SWEEP_METRICS]
        check_out_header(out_p, fields)

        def sweep_head(conc: int) -> dict[str, Any]:
            return head("fcfs", conc, "staging_sweep", {
                "buf_ratio": cell["ratio"], "cpu_kv_gb": round(cell["cpu_bytes"] / 1024**3, 4),
                "ratio_base": plan["ratio_base"], "reload_conc": conc, "storage": plan["storage"],
            })

        sweep_head(1)
        if args.check_only:
            return checked()
        run_sweep_cell(
            args.base_url, args.model, args.nvme_mount, plan, args.plan_cell,
            sweep_head, lambda rows: write_rows(out_p, fields, rows),
        )
        return 0

    if args.mode == "stage0b":
        fields = [*COMMON_COLUMNS, *STAGE0B_METRICS]
        check_out_header(out_p, fields)
        head("fcfs", 1, "stage0b")
        if args.check_only:
            return checked()
        # Each probe's row is written when the probe ends, so a later probe that
        # fails does not lose it.
        run_stage0b_probe(
            args.base_url, args.model, args.nvme_mount, args.ctx_list, args.cpu_gb_label,
            row_head=lambda: head("fcfs", 1, "stage0b"),
            on_row=lambda row: write_rows(out_p, fields, [row]),
        )
        return 0

    fields = [*COMMON_COLUMNS, *T4_METRICS]
    check_out_header(out_p, fields)
    row_head = head("vft" if args.priority else "fcfs", T4_AGENTS, T4_TRACE)
    if args.check_only:
        return checked()
    res = run_live_t4_eval(
        args.base_url,
        args.model,
        args.policy_label,
        args.priority,
        args.phase_map,
        args.nvme_mount,
        args.corpus_dir,
        args.seed,
    )
    print(json.dumps(res, indent=2))
    write_rows(out_p, fields, [{**row_head, **res}])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
