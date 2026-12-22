#!/usr/bin/env python3
"""Build the KV reader's trace from a log of LLM requests.

The input is a JSON-lines file with one line for each request: `t_start`
(seconds), `ttft_ms`, and `e2e_ms` and `ok` if the log has them. It gives the
start and the first-token time of each request of the trace. A line with no
`t_start`, and a request that did not end well, are left out.

No log holds the bytes that one request read from the drive. So every request
of the trace reads the same number of 14 MiB blocks, set in one of two ways:

  --read-blocks N        N blocks for each request
  --read-mib-per-s R     the count that brings the trace's mean read rate
                         nearest to R MiB/s (at least 1 block)

The trace starts again after `period_s`: the end of the last request of the
log (its start plus its `e2e_ms`), since the log is of clients that send
their next request when the last one has ended.

    python3 scripts/e3/make_trace.py --requests <log.jsonl> --read-mib-per-s 268.7 \
        --source "<where the log is from>" --out scripts/e3/trace_one_host.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.e3_kv_reader import MIB, TRACE_SCHEMA  # noqa: E402
from benchmarks.kv_sim_server import BLOCK_TOKENS  # noqa: E402
from benchmarks.mem_harness import percentile  # noqa: E402
from benchmarks.workloads import PROFILES  # noqa: E402


def closed_share(holds: list[tuple[float, float]], period_s: float) -> float:
    """The share of the period in which at least one request is before its first token."""
    closed, end = 0.0, 0.0
    for start, stop in sorted(holds):
        start = max(start, end)
        stop = min(stop, period_s)
        if stop > start:
            closed += stop - start
            end = stop
    return closed / period_s


def build(rows: list[dict], block_bytes: int, read_blocks: int = 0, read_mib_per_s: float = 0.0,
          source: str = "", read_rule: str = "") -> tuple[dict, list[dict]]:
    """The header and the request lines of a trace, from the rows of a request log."""
    # A line with no start is not a request (a log can end with a line of totals).
    rows = sorted((r for r in rows if "t_start" in r and r.get("ok", True)), key=lambda r: float(r["t_start"]))
    if len(rows) < 2:
        raise ValueError("the log needs at least 2 requests that ended well")
    t0 = float(rows[0]["t_start"])
    starts = [float(r["t_start"]) - t0 for r in rows]
    ttfts = [float(r["ttft_ms"]) for r in rows]
    if all("e2e_ms" in r for r in rows):
        period = max(s + float(r["e2e_ms"]) / 1000.0 for s, r in zip(starts, rows))
    else:
        period = starts[-1] * len(rows) / (len(rows) - 1)
    if read_blocks <= 0:
        read_blocks = max(1, round(read_mib_per_s * period * MIB / (len(rows) * block_bytes)))
    header = {
        "schema": TRACE_SCHEMA,
        "period_s": round(period, 3),
        "requests": len(rows),
        "req_per_s": round(len(rows) / period, 3),
        "ttft_ms_p50": round(percentile(ttfts, 50), 2),
        "ttft_ms_p95": round(percentile(ttfts, 95), 2),
        "gate_closed_share": round(closed_share([(s, s + t / 1000.0) for s, t in zip(starts, ttfts)], period), 4),
        "read_blocks": read_blocks,
        "block_bytes": block_bytes,
        "set_read_mib_per_s": round(len(rows) * read_blocks * block_bytes / MIB / period, 1),
        "source": source,
        "read_rule": read_rule,
    }
    lines = [{"t_s": round(s, 3), "ttft_ms": round(t, 2), "read_blocks": read_blocks}
             for s, t in zip(starts, ttfts)]
    return header, lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the KV reader's trace from a log of LLM requests.")
    ap.add_argument("--requests", required=True, help="JSON lines with t_start and ttft_ms")
    ap.add_argument("--out", required=True)
    size = ap.add_mutually_exclusive_group(required=True)
    size.add_argument("--read-blocks", type=int, default=0)
    size.add_argument("--read-mib-per-s", type=float, default=0.0)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="qwen25_7b_a100")
    ap.add_argument("--source", default="", help="where the log is from, for the header")
    ap.add_argument("--read-rule", default="", help="where the read size is from, for the header")
    args = ap.parse_args(argv)
    if args.read_blocks < 0 or args.read_mib_per_s < 0 or (args.read_blocks == 0 and args.read_mib_per_s == 0):
        ap.error("the read size must be above 0")
    with open(args.requests, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    block_bytes = BLOCK_TOKENS * PROFILES[args.profile].kv_bytes_per_tok
    header, lines = build(rows, block_bytes, args.read_blocks, args.read_mib_per_s, args.source, args.read_rule)
    with open(args.out, "w", encoding="utf-8") as f:
        for obj in (header, *lines):
            f.write(json.dumps(obj) + "\n")
    print(f"TRACE: {header['requests']} requests in {header['period_s']} s, {header['read_blocks']} block(s) each, "
          f"{header['set_read_mib_per_s']} MiB/s, gate closed {100 * header['gate_closed_share']:.1f}% of the time")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
