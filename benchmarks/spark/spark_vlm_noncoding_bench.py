"""Paper 2 Experiment E4b / E6: Live Multimodal VLM + Non-Coding Mixed Fleet via `copackd`.

Validates generality beyond 7B text coding agents with ZERO client-framework changes —
every agent sends standard OpenAI `/v1/chat/completions` requests through `copackd`:

  1. GUI / Browser VLM Agents (rolling unique PNG base64 screenshots per turn):
     Verifies multimodal token estimation (no 100-500x base64 distortion) and rolling-prefix
     `warm=False` detection.
  2. Document / Shared-Prefix RAG Research Agents (multi-turn growing chat over a shared
     long context + stable image):
     Verifies true warm prefix reuse, `VLLMAdapter` `kv_transfer_params={"agent_id": ...}`,
     and proactive `DELETE /v1/copack/agents/<id>` -> `PHASE_CLOSED` KV reaping!
  3. Stateless API / Monitoring Agents (never call DELETE):
     Verifies `idle_close_ttl_s` automatic reaping prevents zombie `PHASE_ACTING` accumulation.
  4. Urgent Real-Time `HIGH` QoS Trading / Alert Bursts arriving mid-wave alongside `BATCH`
     background document-summarization jobs:
     Measures `HIGH` vs `NORMAL` vs `BATCH` TTFT & streaming SSE latency end-to-end.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import csv
import json
import struct
import threading
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any

from copack_agents.copackd import CoPackDaemon
from copack_agents.phase_shm import QOS_BATCH, QOS_HIGH, QOS_NORMAL

from benchmarks.firecracker.density_stress import percentile

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _make_valid_png_b64(width: int, height: int, seed_byte: int) -> str:
    """Synthesize a valid uncompressed/zlib PNG in pure Python stdlib (no Pillow required)."""
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0
        # Distinct striped pixel pattern per seed_byte so ViT sees distinct images
        r = (seed_byte * 37 + y) & 0xFF
        g = (seed_byte * 73 + y * 2) & 0xFF
        b = (seed_byte * 113 + y * 3) & 0xFF
        rows.extend(bytes([r, g, b]) * width)
    idat = zlib.compress(bytes(rows), level=1)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def _chat_stream(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    agent_id: str,
    qos: str,
    max_tokens: int = 32,
) -> tuple[float, float, float]:
    """Send streaming /v1/chat/completions and return (user_ttft_ms, gate_wait_ms, total_ms)."""
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-CoPack-Agent-Id": agent_id,
            "X-CoPack-QoS": qos,
        },
        method="POST",
    )
    t0 = time.monotonic()
    first_tok_ms = 0.0
    gate_wait_ms = 0.0
    with _LOCAL_OPENER.open(req, timeout=240.0) as resp:
        gw = resp.headers.get("X-CoPack-Gate-Wait-Ms")
        if gw:
            try:
                gate_wait_ms = float(gw)
            except ValueError:
                gate_wait_ms = 0.0
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                if first_tok_ms == 0.0:
                    first_tok_ms = (time.monotonic() - t0) * 1000.0
    total_ms = (time.monotonic() - t0) * 1000.0
    return (first_tok_ms or total_ms), gate_wait_ms, total_ms


def _delete_agent(base_url: str, agent_id: str) -> None:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/copack/agents/{agent_id}", method="DELETE")
    try:
        with _LOCAL_OPENER.open(req, timeout=10.0) as resp:
            resp.read()
    except Exception:
        pass


def run_vlm_noncoding_eval(
    backend_url: str,
    model: str,
    is_vlm: bool,
    mode: str,  # "direct_vllm" | "copackd_full"
    phase_shm_path: str,
    n_gui: int = 12,
    n_rag: int = 24,
    n_api: int = 16,
    n_high: int = 12,
    n_batch: int = 24,
    max_inflight: int = 16,
) -> dict[str, Any]:
    daemon: CoPackDaemon | None = None
    target_url = backend_url.rstrip("/")
    if mode == "copackd_full":
        daemon = CoPackDaemon(
            backend_url=backend_url,
            backend_type="vllm",
            listen_host="127.0.0.1",
            listen_port=0,
            max_inflight=max_inflight,
            high_qos_reserve=8,
            batch_max_wait_s=20.0,
            cold_max_wait_s=15.0,
            phase_shm_path=phase_shm_path,
            idle_close_ttl_s=4.0,  # fast idle TTL so stateless API agents reap during test
        )
        daemon.start(background=True)
        target_url = daemon.base_url

    # Shared ~3k-tok research corpus text
    shared_doc = ("Financial filing paragraph: quarterly revenue, margin expansion, risk factors, and liquidity notes. " * 180)
    png_cache = {i: _make_valid_png_b64(224, 224, i + 1) for i in range(48)} if is_vlm else {}

    lat_by_role: dict[str, list[float]] = {k: [] for k in ("gui", "rag", "api", "high", "batch")}
    lat_by_qos: dict[str, list[float]] = {QOS_HIGH: [], QOS_NORMAL: [], QOS_BATCH: []}
    gate_waits: list[float] = []
    errors: list[str] = []
    lock = threading.Lock()
    t0 = time.monotonic()

    def _record(role: str, qos: str, ttft: float, gw: float) -> None:
        with lock:
            lat_by_role[role].append(ttft)
            lat_by_qos[qos].append(ttft)
            gate_waits.append(gw)

    def _gui_worker(idx: int) -> None:
        aid = f"gui_browser_{idx:03d}"
        for turn in range(3):
            if is_vlm:
                b64 = png_cache[(idx * 3 + turn) % len(png_cache)]
                content: Any = [
                    {"type": "text", "text": f"Browser step {turn}: describe dominant color and next click."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
                ]
            else:
                content = f"Browser DOM snapshot {idx}:{turn}: " + ("<div>button_submit</div>" * 80)
            msgs = [
                {"role": "system", "content": "You are a web browser automation agent."},
                {"role": "user", "content": content},
            ]
            ttft, gw, _ = _chat_stream(target_url, model, msgs, aid, QOS_NORMAL, max_tokens=24)
            _record("gui", QOS_NORMAL, ttft, gw)
            time.sleep(0.4)
        if daemon is not None:
            _delete_agent(target_url, aid)

    def _rag_worker(idx: int) -> None:
        aid = f"rag_research_{idx:03d}"
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": f"Research analyst session {aid}. Context:\n{shared_doc}"},
        ]
        for turn in range(4):
            msgs.append({"role": "user", "content": f"Question {turn}: summarize section {turn + 1} concisely."})
            ttft, gw, _ = _chat_stream(target_url, model, msgs, aid, QOS_NORMAL, max_tokens=32)
            _record("rag", QOS_NORMAL, ttft, gw)
            msgs.append({"role": "assistant", "content": f"Summary {turn}: revenue and margins improved."})
            time.sleep(0.5)
        if daemon is not None:
            _delete_agent(target_url, aid)

    def _api_worker(idx: int) -> None:
        # Stateless API monitor: sends 1 turn and NEVER calls DELETE (tests idle_close_ttl_s!)
        aid = f"stateless_api_{idx:03d}"
        msgs = [{"role": "user", "content": f"Classify alert #{idx}: latency spike on region us-east-1."}]
        ttft, gw, _ = _chat_stream(target_url, model, msgs, aid, QOS_NORMAL, max_tokens=16)
        _record("api", QOS_NORMAL, ttft, gw)

    def _batch_worker(idx: int) -> None:
        aid = f"batch_summary_{idx:03d}"
        for turn in range(2):
            if is_vlm and turn == 0:
                b64 = png_cache[idx % len(png_cache)]
                content: Any = [
                    {"type": "text", "text": f"Batch archive doc {idx}: {shared_doc[:6000]}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "low"}},
                ]
            else:
                content = f"Batch archive doc {idx} turn {turn}: {shared_doc[:6000]}"
            msgs = [{"role": "user", "content": content}]
            ttft, gw, _ = _chat_stream(target_url, model, msgs, aid, QOS_BATCH, max_tokens=32)
            _record("batch", QOS_BATCH, ttft, gw)
        if daemon is not None:
            _delete_agent(target_url, aid)

    def _high_worker(idx: int) -> None:
        # Arrives mid-wave when BATCH/RAG/GUI saturate the backend!
        time.sleep(0.5 + 0.35 * idx)
        aid = f"rt_trader_{idx:03d}"
        msgs = [
            {"role": "system", "content": "Real-time risk monitor. Respond in 1 sentence."},
            {"role": "user", "content": f"Orderbook tick #{idx}: spread widened 45 bps. Action?"},
        ]
        ttft, gw, _ = _chat_stream(target_url, model, msgs, aid, QOS_HIGH, max_tokens=20)
        _record("high", QOS_HIGH, ttft, gw)
        if daemon is not None:
            _delete_agent(target_url, aid)

    try:
        total_workers = n_gui + n_rag + n_api + n_batch + n_high
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(128, total_workers)) as pool:
            futs = [pool.submit(_batch_worker, i) for i in range(n_batch)]
            futs += [pool.submit(_gui_worker, i) for i in range(n_gui)]
            futs += [pool.submit(_rag_worker, i) for i in range(n_rag)]
            futs += [pool.submit(_api_worker, i) for i in range(n_api)]
            futs += [pool.submit(_high_worker, i) for i in range(n_high)]
            for f in concurrent.futures.as_completed(futs):
                try:
                    f.result()
                except Exception as exc:
                    with lock:
                        errors.append(str(exc)[:160])

        # Wait briefly so idle_close_ttl_s reaps the stateless API agents
        if daemon is not None:
            time.sleep(4.5)
        elapsed_s = time.monotonic() - t0
        st = daemon.status_snapshot() if daemon is not None else {}

        return {
            "mode": mode,
            "model": model,
            "is_vlm": is_vlm,
            "makespan_s": round(elapsed_s, 2),
            "high_p50_ms": round(percentile(lat_by_qos[QOS_HIGH], 50), 1),
            "high_p95_ms": round(percentile(lat_by_qos[QOS_HIGH], 95), 1),
            "normal_p50_ms": round(percentile(lat_by_qos[QOS_NORMAL], 50), 1),
            "normal_p95_ms": round(percentile(lat_by_qos[QOS_NORMAL], 95), 1),
            "batch_p50_ms": round(percentile(lat_by_qos[QOS_BATCH], 50), 1),
            "batch_p95_ms": round(percentile(lat_by_qos[QOS_BATCH], 95), 1),
            "gui_p50_ms": round(percentile(lat_by_role["gui"], 50), 1),
            "rag_p50_ms": round(percentile(lat_by_role["rag"], 50), 1),
            "api_p50_ms": round(percentile(lat_by_role["api"], 50), 1),
            "gate_wait_p95_ms": round(percentile(gate_waits, 95), 1),
            "agents_active_after_ttl": st.get("agents_active", -1),
            "agents_closed_total": st.get("agents_closed", 0),
            "aged_batch_promotions": st.get("pacing_gate", {}).get("aged_batch_promotions", 0),
            "errors": len(errors),
            "first_error": errors[0] if errors else "",
        }
    finally:
        if daemon is not None:
            daemon.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description="Paper 2 E4b: Live VLM + Non-Coding Fleet via copackd")
    ap.add_argument("--backend-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--is-vlm", action="store_true")
    ap.add_argument("--mode", choices=("direct_vllm", "copackd_full"), required=True)
    ap.add_argument("--phase-shm", default="/dev/shm/coloc_phase_table.shm")
    ap.add_argument("--max-inflight", type=int, default=16)
    ap.add_argument("--out-csv", default="/workspace/results/paper2/e4b_vlm_noncoding.csv")
    args = ap.parse_args()

    row = run_vlm_noncoding_eval(
        backend_url=args.backend_url,
        model=args.model,
        is_vlm=args.is_vlm,
        mode=args.mode,
        phase_shm_path=args.phase_shm,
        max_inflight=args.max_inflight,
    )
    print(json.dumps(row, indent=2), flush=True)
    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not out_p.exists()
    with out_p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_hdr:
            w.writeheader()
        w.writerow(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
