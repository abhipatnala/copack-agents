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
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

from copack_agents.priority_proxy import CacheSaltRegistry, PrioritySchedulerHelper
from copack_agents.vllm_phase_policy import PHASE_ACTING, PHASE_IDLE, PHASE_THINKING

from .density_stress import detect_block_device, get_block_rw_bytes, percentile
from .workloads import build_real_code_corpus, load_or_generate_trace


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
) -> tuple[float, float, int]:
    """Stream /v1/completions and return (ttft_ms, total_ms, output_tokens).

    When io_gate is supplied (v2.3), holds active_kv_reads during the prefill/KV-reload
    TTFT window and releases it immediately on first token so background sandbox NVMe
    checkpoints yield only while vLLM is loading KV blocks from SSD.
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
) -> dict[str, Any]:
    trace = load_or_generate_trace("T4_real_prompts_n16")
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
) -> list[dict[str, Any]]:
    """Measure Cold prefill vs GPU hit vs NVMe reload TTFT across context sizes."""
    import uuid
    prefix, docs = build_real_code_corpus()
    big_corpus = "\n".join(docs * 8)
    block_dev = detect_block_device(nvme_mount)
    rows: list[dict[str, Any]] = []

    for ctx_tok in ctx_tokens_list:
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
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Live vLLM 0.35.0 benchmark harness")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=("salt", "t4", "stage0b"), default="t4")
    ap.add_argument("--policy-label", default="auto_belady_pri")
    ap.add_argument("--cpu-gb-label", default="2.0G")
    ap.add_argument("--ctx-list", nargs="+", type=int, default=[4096, 8192, 16384, 24576])
    ap.add_argument("--priority", action="store_true")
    ap.add_argument("--phase-map", default="/dev/shm/coloc_agent_phases.json")
    ap.add_argument("--nvme-mount", default="/mnt/nvme")
    ap.add_argument("--corpus-dir", default=None)
    ap.add_argument("--out-csv", default="results/vllm_live.csv")
    args = ap.parse_args()

    if args.mode == "salt":
        res = run_cache_salt_check(args.base_url, args.model)
        print(json.dumps(res, indent=2))
        return 0 if res["isolated"] else 1

    if args.mode == "stage0b":
        rows = run_stage0b_probe(
            args.base_url, args.model, args.nvme_mount, args.ctx_list, args.cpu_gb_label
        )
        out_p = Path(args.out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        write_hdr = not out_p.exists()
        with out_p.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if write_hdr:
                w.writeheader()
            w.writerows(rows)
        return 0

    res = run_live_t4_eval(
        args.base_url,
        args.model,
        args.policy_label,
        args.priority,
        args.phase_map,
        args.nvme_mount,
        args.corpus_dir,
    )
    print(json.dumps(res, indent=2))
    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not out_p.exists()
    with out_p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res.keys()))
        if write_hdr:
            w.writeheader()
        w.writerow(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
