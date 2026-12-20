"""The offline reference of E-KV-4 over the access logs of one launch.

    python3 -m benchmarks.kv_reference ROWS.csv [ROWS.csv ...] --access-logs DIR [--access-logs DIR ...]
        --out results/kv_reference/E11b/kv_reference.csv [--block-tokens 256]

ROWS.csv is a results file of the fleet harness (results/runs/<id>/...csv).
For each row, which is one call, the command finds the call's access log by
the file name that the row gives in `cell_extra` (`access_log=<name>`),
under the `--access-logs` folders, with its side file `<name>.aux.jsonl`.
It writes one line for each call into `--out`, a CSV file:

  - the call's identity, as its row has it;
  - under the order that ran: the requests for a block of the CPU tier
    (`refs`), those that found the block there (`live_hits`, the reuse) and
    those that did not (`live_misses`). These are the log's own counts;
  - on the same sequence under the offline reference of benchmarks.kv_replay
    (`replay_reference`): `reference_hits` and `reference_misses`, and the
    gap in blocks, tokens and bytes.

Every call gets a line. A line whose `status` is not `ok` holds no count:
a call of a stock level (vLLM's own lru and arc write no access log), a log
with no side file, an empty log, a log that is not there. Nothing is ever
filled in. `gap_tokens` is empty without `--block-tokens`, and `gap_bytes`
is empty when the log does not give one block size.

What the numbers are: the reference is the least miss count for this one
recorded sequence under vLLM's rule that blocks which are not retained go
first. It is counted in blocks. It is not a bound for another run, in time
or in bytes (see benchmarks/kv_replay.py). In a live log a `live_miss` is a
block that entered the tier again after it left; the hook cannot tell a
read from the drive from a new store, so it is an upper count of reads.

The file is not a results file of a run. Keep it out of results/runs/,
where every CSV file is read as rows of runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from benchmarks import kv_replay
from copack_agents import leak_check
from copack_agents.access_log import AUX_SUFFIX

SCHEMA = "copack-kv-reference/1"
IDENTITY = ("run_id", "experiment_id", "seed", "evict", "sched", "fleet_n", "workload_id", "workload_sha")
COLUMNS = (
    "schema", *IDENTITY, "block", "access_log", "status", "note", "stream", "capacity_blocks", "block_bytes",
    "refs", "live_hits", "live_misses", "reference_hits", "reference_misses",
    "gap_blocks", "gap_tokens", "gap_bytes",
)
# Every value of `status`. Only `ok` has counts; `no_operation` has refs = 0 and no other count.
STATUSES = (
    "ok", "no_operation", "stock_level", "no_kv_tier", "no_access_log_in_row", "log_not_found",
    "log_found_twice", "no_side_file", "empty_log", "several_segments", "level_differs",
    "mixed_block_sizes", "unreadable_log",
)
STOCK_LEVELS = ("lru", "arc")  # vLLM's own classes: no plugin, so no access log


def cell_extra(text: str) -> dict[str, str]:
    """The pairs of a row's cell_extra column (key=value, with ; between them)."""
    out: dict[str, str] = {}
    for pair in str(text or "").split(";"):
        key, sep, value = pair.partition("=")
        if sep:
            out[key] = value
    return out


def index_logs(folders: list[str]) -> dict[str, list[Path]]:
    """File name -> every main access log of that name under the folders."""
    out: dict[str, list[Path]] = {}
    for folder in folders:
        for root, _dirs, files in os.walk(folder):
            for name in sorted(files):
                if name.endswith(".jsonl") and not name.endswith(AUX_SUFFIX):
                    out.setdefault(name, []).append(Path(root) / name)
    return out


def reference_line(row: dict[str, str], logs: dict[str, list[Path]], block_tokens: int | None) -> dict[str, Any]:
    """The line of one call. Counts are filled in only when the call's log could be replayed."""
    extra = cell_extra(row.get("cell_extra", ""))
    out: dict[str, Any] = {c: "" for c in COLUMNS}
    out.update({"schema": SCHEMA, **{k: row[k] for k in IDENTITY},
                "block": extra.get("block", ""), "access_log": extra.get("access_log", "")})

    def stop(status: str, note: str) -> dict[str, Any]:
        out.update(status=status, note=leak_check.sanitize_error(note))
        return out

    level = row["evict"]
    if level == "none":
        return stop("no_kv_tier", "the server of this call had no KV connector")
    if level in STOCK_LEVELS:
        return stop("stock_level", f"{level} is vLLM's own class; it writes no access log")
    name = extra.get("access_log", "")
    if not name:
        return stop("no_access_log_in_row", "the row's cell_extra names no access log")
    found = logs.get(name, [])
    if not found:
        return stop("log_not_found", "no file of this name is under the access-log folders")
    if len(found) > 1:
        return stop("log_found_twice", f"{len(found)} files of this name are under the access-log folders")
    path = found[0]
    try:
        if path.stat().st_size == 0:
            return stop("empty_log", "the access log has 0 bytes")
        segments = kv_replay.load_log(path)
    except kv_replay.SidecarMissing:
        return stop("no_side_file", f"the side file {name}{AUX_SUFFIX} is not next to the log")
    except kv_replay.MixedBlockSizes:
        return stop("mixed_block_sizes", "the blocks of the log differ in size, so a count in blocks is no reference")
    except (ValueError, KeyError, TypeError, OSError) as exc:  # a JSON error is a ValueError
        return stop("unreadable_log", f"{type(exc).__name__}: {exc}")
    if not segments:
        return stop("empty_log", "the access log has no start line")
    if len(segments) > 1:
        return stop("several_segments", f"the log holds {len(segments)} server starts; which one is this call's is not known")
    seg = segments[0]
    out.update(stream=seg.stream, capacity_blocks=seg.capacity,
               block_bytes="" if seg.block_bytes is None else seg.block_bytes)
    ran = str(seg.aux_head.get("policy") or "")
    if ran != level:
        return stop("level_differs", f"the row says {level} and the log's own start line says {ran or 'nothing'}")
    refs = seg.live_hits + seg.live_misses
    out["refs"] = refs
    if refs == 0:
        return stop("no_operation", "no request asked for a block of the CPU tier")
    try:
        ref = kv_replay.replay_reference(seg)
    except ValueError as exc:
        return stop("unreadable_log", f"ValueError: {exc}")
    gap = kv_replay.gap_to_reference(seg.live_misses, ref.misses, block_tokens, seg.block_bytes)
    out.update(
        status="ok", live_hits=seg.live_hits, live_misses=seg.live_misses,
        reference_hits=ref.hits, reference_misses=ref.misses, gap_blocks=gap["gap_blocks"],
        gap_tokens="" if gap["gap_tokens"] is None else gap["gap_tokens"],
        gap_bytes="" if gap["gap_bytes"] is None else gap["gap_bytes"],
    )
    return out


def read_rows(paths: list[str]) -> list[dict[str, str]]:
    """The rows of the results files. Raises ValueError for a file that is not a results file of the fleet harness."""
    rows: list[dict[str, str]] = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            missing = [c for c in (*IDENTITY, "cell_extra") if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"{Path(path).name} is not a results file of the fleet harness: no column {', '.join(missing)}")
            rows.extend(reader)
    return rows


def write_lines(out_path: Path, lines: list[dict[str, Any]]) -> None:
    """Check every line against the leak rule, then write the file whole or not at all."""
    for line in lines:
        leak_check.check_row(line)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=out_path.name + ".", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
            writer.writeheader()
            writer.writerows(lines)
        os.replace(tmp, out_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rows", nargs="+", help="results file(s) of the fleet harness: one row is one call")
    ap.add_argument("--access-logs", action="append", required=True, metavar="DIR",
                    help="a folder that holds the calls' access logs, at any depth; repeatable")
    ap.add_argument("--out", required=True, metavar="FILE", help="the CSV file to write: one line for each call")
    ap.add_argument("--block-tokens", type=int, default=None,
                    help="tokens in one block (the server's block_size), for the gap in tokens")
    args = ap.parse_args(argv)
    if args.block_tokens is not None and args.block_tokens < 1:
        ap.error("--block-tokens must be 1 or more")
    try:
        for folder in args.access_logs:
            if not os.path.isdir(folder):
                raise ValueError(f"--access-logs {Path(folder).name} is not a folder")
        rows = read_rows(args.rows)
        if not rows:
            raise ValueError("the results files hold no row")
        logs = index_logs(args.access_logs)
        lines = [reference_line(row, logs, args.block_tokens) for row in rows]
        write_lines(Path(args.out), lines)
    except (ValueError, OSError) as exc:
        print(f"kv_reference: {leak_check.sanitize_error(str(exc))}; nothing was written", file=sys.stderr)
        return 2
    counts: dict[str, int] = {}
    for line in lines:
        counts[line["status"]] = counts.get(line["status"], 0) + 1
    print(json.dumps({"calls": len(lines), "status": dict(sorted(counts.items())), "out": Path(args.out).name}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
