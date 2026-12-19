"""Write a slim copy of the trace shards, without `message_metadata`.

    python3 -m benchmarks.trace_replay.slim SRC_DIR DST_DIR [YYYY-MM-DD ...]

The converter and the statistics never read `message_metadata` (the list of
prompt segments of each LLM call). It is most of each shard, so a pass over
the slim copy is many times faster. The layout stays the same
(`date=YYYY-MM-DD/shard-NNNN.jsonl.gz`), and nothing else is changed, so
both tools give the same output from either folder. DST_DIR must be outside
the repository, like the data itself.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

from .trace_io import CLI_ERRORS, TraceError, cli_error_text, iter_file, shard_paths


def slim_copy(src: Path, dst: Path, dates: list[str] | None = None) -> tuple[int, int]:
    """Returns (shards, sessions) written."""
    shards = sessions = 0
    for path in shard_paths(src, dates):
        out = dst / path.parent.name / path.name
        out.parent.mkdir(parents=True, exist_ok=True)
        # mtime=0 and a fixed level: the same input gives the same bytes.
        with open(out, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=6, mtime=0) as gz:
            for session in iter_file(path):
                try:  # allow_nan=False: the copy is strict JSON
                    line = json.dumps(session, separators=(",", ":"), allow_nan=False)
                except ValueError as exc:
                    raise TraceError(
                        f"{path.parent.name}/{path.name}: session {session['session_id']} holds a number that is not finite"
                    ) from exc
                gz.write((line + "\n").encode("utf-8"))
                sessions += 1
        shards += 1
    return shards, sessions


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    try:
        shards, sessions = slim_copy(Path(argv[0]), Path(argv[1]), argv[2:] or None)
    except CLI_ERRORS as exc:  # one line and exit code 2, with no path of the host
        print(f"slim: error: {cli_error_text(exc)}", file=sys.stderr)
        return 2
    if not shards:
        print(f"slim: error: no shards under the folder '{Path(argv[0]).name}'", file=sys.stderr)
        return 2
    print(f"slim copy: {shards} shards, {sessions} sessions")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
