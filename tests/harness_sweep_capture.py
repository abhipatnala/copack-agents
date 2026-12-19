"""Record the requests that benchmarks/vllm_bench.py sends, against the stub server.

Run it once for each commit to compare, then compare the two files:

    python3 tests/harness_sweep_capture.py --repo <checkout A> --out a.jsonl -- --mode t4
    python3 tests/harness_sweep_capture.py --repo <checkout B> --out b.jsonl -- --mode t4
    cmp a.jsonl b.jsonl

The arguments after `--` go to the harness as they are. `--model`, `--base-url`,
`--phase-map` and `--out-csv` are added here, because they name the stub and
scratch files and do not change a request. The file holds one line per request,
sorted, because the T4 agents are threads and their order is not fixed. A probe
tag that df43d56 draws from uuid4 is replaced by a fixed tag before the digest,
and each random cache salt by its arrival number.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from harness_sweep_stub import StubVLLM, request_line  # noqa: E402

UUID_TAG = re.compile(r"s0b_[0-9a-f]{8}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="checkout whose harness is run")
    ap.add_argument("--out", required=True, help="request log to write")
    ap.add_argument("--completions-only", action="store_true", help="leave out the GET requests")
    ap.add_argument("harness_args", nargs="*")
    args = ap.parse_args()

    repo = str(Path(args.repo).resolve())
    out = Path(args.out).resolve()
    sys.path.insert(0, repo)
    os.chdir(repo)
    os.environ.setdefault("COPACK_PROVENANCE_FAKE", "1")
    from benchmarks import vllm_bench  # the harness of that checkout

    stub = StubVLLM()
    base_url = stub.start()
    with tempfile.TemporaryDirectory() as tmp:
        sys.argv = [
            "vllm_bench",
            "--model", "stub-model",
            "--base-url", base_url,
            "--phase-map", str(Path(tmp) / "phases.json"),
            "--out-csv", str(Path(tmp) / "out.csv"),
            *args.harness_args,
        ]
        try:
            rc = vllm_bench.main()
        finally:
            stub.stop()

    recs = stub.requests
    if args.completions_only:
        recs = [r for r in recs if r["method"] == "POST"]
    # A cache salt is an HMAC under a key drawn fresh in each process, so its
    # value differs in every run. Keep which requests share a salt: each salt
    # becomes salt-<n>, numbered in the order the requests arrived.
    salts: dict[str, str] = {}
    for r in recs:
        p = r["payload"]
        if p and "cache_salt" in p:
            p["cache_salt"] = salts.setdefault(p["cache_salt"], f"salt-{len(salts)}")
    lines = sorted(request_line(r, lambda p: UUID_TAG.sub("s0b_00000000", p)) for r in recs)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"harness exit={rc} requests={len(lines)} out={out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
