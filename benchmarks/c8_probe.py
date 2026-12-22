"""Test C's probe: a few timed calls that show what each tier of a server gives.

    python -m benchmarks.c8_probe --servers <servers file> --prompts <prompts file> --out <probe file>

The lane runs it in the group `driver`, after every server is ready. The run script writes both
input files and copies the output into the cell's folder as `probe.csv`.

The prompts file, schema copack-c8-probe/1:
    {"schema": "copack-c8-probe/1", "start_after_s": S,
     "steps": [{"step": int, "server": int, "case": text, "seed": int, "prompt_chars": int, "max_tokens": int}]}
`case` is one of CASES. The probe waits `start_after_s` once, then sends the steps one after the
other, in the file's order, each to its server of the servers file (schema copack-c8-servers/1). A step's prompt is the
filler text of its seed and size (`probe_prompt`): a step with the seed of an earlier step sends
that prompt again, and a shorter size of one seed is the start of a longer one. The probe sends no
cache_salt and no priority. It names one agent for each server, `c8probe-s<i>`, in
`kv_transfer_params.agent_id`, as the harness names a session.

The output, schema copack-c8-probe-rows/1: one row for each step, the columns PROBE_COLUMNS, types
as the harness's calls.csv. `ok` is 1 when the call ended with no error, its usage chunk arrived and it
gave a token. `ttft_ms` is empty when no token came. `usage_prompt_tokens` and `cached_tokens` are
as the server gave them, and empty when the field is absent: an absent field is not 0.

Exit code 0: every step is ok. 1: the file is written and a step is not ok. 2: an input cannot be
used, and nothing was sent.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from .messy_real_world_stress import (
    CLIENT_TIMEOUT_S,
    _filler_text,
    _is_int,
    append_csv_rows,
    check_csv_header,
    keep_free_text,
    load_c8_servers,
    sanitize_error,
    stream_completion_with_usage,
)

PROMPTS_SCHEMA = "copack-c8-probe/1"
ROWS_SCHEMA = "copack-c8-probe-rows/1"
CASES = ("miss", "gpu_hit", "fill", "cpu_hit", "miss_small_tier")
PROBE_COLUMNS = (
    "schema", "step", "server", "case", "prompt_chars", "ttft_ms", "total_ms",
    "usage_prompt_tokens", "cached_tokens", "ok", "error",
)
STEP_KEYS = ("step", "server", "case", "seed", "prompt_chars", "max_tokens")
AGENT_PREFIX = "c8probe-s"
PROMPT_AGENT = "c8probe"  # the filler text's tag: one text for each seed and size, on every server
MAX_PROMPT_CHARS = 4 * 131072


def check_prompts(data: Any, servers: int) -> tuple[float, list[dict[str, Any]]]:
    """The rules of a prompts file. Returns (start_after_s, steps). Raises ValueError on the first broken rule."""
    where = "the prompts file (--prompts)"
    if not isinstance(data, dict) or set(data) != {"schema", "start_after_s", "steps"} \
            or data["schema"] != PROMPTS_SCHEMA:
        raise ValueError(f"{where} must have exactly schema {PROMPTS_SCHEMA}, start_after_s and steps")
    start = data["start_after_s"]
    if isinstance(start, bool) or not isinstance(start, (int, float)) or not math.isfinite(start) or start < 0:
        raise ValueError(f"{where}: start_after_s must be a number of seconds of 0 or more")
    steps = data["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{where}: steps must hold at least one step")
    seen: set[int] = set()
    for i, st in enumerate(steps):
        if not isinstance(st, dict) or set(st) != set(STEP_KEYS):
            raise ValueError(f"{where}: step {i} must have exactly the keys {', '.join(STEP_KEYS)}")
        if not all(_is_int(st[k]) for k in ("step", "server", "seed", "prompt_chars", "max_tokens")):
            raise ValueError(f"{where}: step {i}: step, server, seed, prompt_chars and max_tokens are whole numbers")
        if st["step"] in seen:
            raise ValueError(f"{where}: two steps have the number {st['step']}")
        seen.add(st["step"])
        if not 0 <= st["server"] < servers:
            raise ValueError(f"{where}: step {st['step']} names server {st['server']}, "
                             f"and the servers file has {servers}")
        if st["case"] not in CASES:
            raise ValueError(f"{where}: step {st['step']} case must be one of {', '.join(CASES)}")
        if st["seed"] < 0 or not 1 <= st["prompt_chars"] <= MAX_PROMPT_CHARS or st["max_tokens"] < 1:
            raise ValueError(f"{where}: step {st['step']} needs a seed of 0 or more, prompt_chars of 1 to "
                             f"{MAX_PROMPT_CHARS} and max_tokens of 1 or more")
    return float(start), steps


def probe_prompt(seed: int, chars: int) -> str:
    """The filler text of one seed and size. The same seed and size give the same text on every server."""
    return _filler_text(seed, PROMPT_AGENT, 0, chars)


def fetch_model(base_url: str) -> str:
    """The id of the first model that the server serves (its models list), or "" when it says none."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/v1/models", timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        model = data["data"][0]["id"]
    except Exception:
        return ""
    return model if isinstance(model, str) else ""


def run_step(step: dict[str, Any], server: dict[str, Any], model: str) -> dict[str, Any]:
    """Send one step's call and return its row."""
    report: dict[str, Any] = {}
    error = ""
    # The text is built before the clock starts: the step's two times hold the call only.
    prompt = probe_prompt(step["seed"], step["prompt_chars"])
    t_send = time.monotonic()
    try:
        if not model:
            raise RuntimeError("the server named no model in its models list")
        stream_completion_with_usage(
            base_url=server["base_url"], model=model, prompt=prompt,
            max_tokens=step["max_tokens"], agent_id=f"{AGENT_PREFIX}{server['server']}",
            timeout_s=float(CLIENT_TIMEOUT_S), report=report,
        )
    except Exception as exc:
        error = sanitize_error(f"{type(exc).__name__}: {exc}")
    t_end = time.monotonic()
    ok = int(not error and "usage_t" in report and report.get("tokens", 0) > 0)
    if not error and not ok:
        error = "no_usage" if "usage_t" not in report else "no token"
    return {
        "schema": ROWS_SCHEMA, "step": step["step"], "server": step["server"], "case": step["case"],
        "prompt_chars": step["prompt_chars"],
        "ttft_ms": round((report["first_token_t"] - t_send) * 1000.0, 1) if "first_token_t" in report else "",
        "total_ms": round((t_end - t_send) * 1000.0, 1),
        "usage_prompt_tokens": report.get("usage_prompt_tokens", ""),
        "cached_tokens": report.get("cached_tokens", ""),
        "ok": ok, "error": error,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Test C's probe: timed calls to the servers of a servers file")
    ap.add_argument("--servers", required=True, metavar="FILE", help="The servers file (copack-c8-servers/1)")
    ap.add_argument("--prompts", required=True, metavar="FILE", help=f"The prompts file ({PROMPTS_SCHEMA})")
    ap.add_argument("--out", required=True, metavar="FILE", help=f"The probe file to write ({ROWS_SCHEMA})")
    ap.add_argument("--model", default="", help="The model to ask for. Default: the first of each server's models list")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    out = Path(args.out)
    try:
        servers = load_c8_servers(args.servers)
        try:
            data = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"the prompts file (--prompts) cannot be read as JSON: {type(exc).__name__}") from exc
        start_after_s, steps = check_prompts(data, len(servers))
        check_csv_header(out, PROBE_COLUMNS)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}; nothing was sent", file=sys.stderr, flush=True)
        return 2
    time.sleep(start_after_s)
    models: dict[int, str] = {}
    rows: list[dict[str, Any]] = []
    out.parent.mkdir(parents=True, exist_ok=True)
    for step in steps:
        server = servers[step["server"]]
        if step["server"] not in models:
            models[step["server"]] = args.model or fetch_model(server["base_url"])
        rows.append(keep_free_text(run_step(step, server, models[step["server"]])))
        # Each row is written when its step ends, so a probe that is stopped keeps the steps it made.
        append_csv_rows(out, rows[-1:], PROBE_COLUMNS)
        print(json.dumps({k: rows[-1][k] for k in ("step", "server", "case", "ttft_ms", "cached_tokens", "ok")}),
              flush=True)
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
