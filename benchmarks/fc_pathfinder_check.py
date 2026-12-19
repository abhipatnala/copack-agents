"""Check the result rows of a pathfinder run of the firecracker sandbox runtime.

The pathfinder (scripts/run_fc_colo_pathfinder.sh) runs the real-agent harness
with --sandbox-runtime firecracker beside a real vLLM server on one host. This
program reads the rows of that run and says whether they prove the path:

  python3 -m benchmarks.fc_pathfinder_check results/runs/<id>/real_agent_fc_pathfinder.csv

It prints one line per check and ends with `PATHFINDER: PASS` (exit code
0) or `PATHFINDER: FAIL` (exit code 1). Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def _num(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "") or 0)
    except ValueError:
        return 0.0


def check_rows(
    rows: list[dict[str, str]],
    runtime: str = "firecracker",
    need_gpu: bool = True,
    max_vm_procs: int | None = None,
    fits_the_cap: bool = False,
) -> list[tuple[bool | None, str]]:
    """Return (passed, text) for every check. `None` marks a note that is not a check."""
    out: list[tuple[bool | None, str]] = []

    def check(ok: bool, text: str) -> None:
        out.append((bool(ok), text))

    check(len(rows) > 0, f"the file holds {len(rows)} row(s)")
    froze = False
    for i, r in enumerate(rows):
        n, turns = int(_num(r, "n_agents")), int(_num(r, "turns_per_agent"))
        tag = f"row {i + 1} (N={n})"
        check(r.get("sandbox_runtime") == runtime, f"{tag}: sandbox_runtime is {r.get('sandbox_runtime')!r}, wanted {runtime!r}")
        check(r.get("server") == "vllm", f"{tag}: server is {r.get('server')!r}, wanted 'vllm'")
        check(
            r.get("server_version", "") not in ("", "unknown"),
            f"{tag}: the server gave its version ({r.get('server_version')!r})",
        )
        if runtime == "firecracker":
            check(bool(r.get("fc_version")), f"{tag}: Firecracker version is {r.get('fc_version')!r}")
        check(_num(r, "errors") == 0, f"{tag}: {int(_num(r, 'errors'))} error(s) {r.get('first_error', '')!r}")
        check(_num(r, "oom_kills") == 0, f"{tag}: {int(_num(r, 'oom_kills'))} OOM kill(s) in the sandbox cgroup")
        check(
            _num(r, "completed_turns") == n * turns and n > 0,
            f"{tag}: {int(_num(r, 'completed_turns'))} of {n * turns} turns got an LLM reply",
        )
        check(_num(r, "verified_agents") == n, f"{tag}: {int(_num(r, 'verified_agents'))} of {n} sandboxes verified their state")
        check(_num(r, "gen_toks_per_s") > 0, f"{tag}: the server generated {r.get('gen_toks_per_s')} tokens/s")
        check(_num(r, "peak_live_sandboxes") >= 1, f"{tag}: peak of {int(_num(r, 'peak_live_sandboxes'))} live sandboxes")
        check(_num(r, "sb_ram_peak_mb") > 0, f"{tag}: sandbox cgroup peak {r.get('sb_ram_peak_mb')} MiB")
        # A note, not a check. FCCoordinator reserves at most 140 MiB for a VM that
        # it admits, so the size of a live sandbox says how near the cap a burst
        # of wakes can come. On a real host the kernel holds the cap, and a breach
        # shows as an OOM kill above. The mock holds nothing, so there it can show here.
        out.append(
            (
                None,
                f"{tag}: about {_num(r, 'sb_ram_peak_mb') / max(1.0, _num(r, 'peak_live_sandboxes')):.0f} MiB "
                f"per live sandbox at the peak, cap {_num(r, 'sandbox_ram_cap_mb'):g} MiB",
            )
        )
        if need_gpu:
            check(_num(r, "gpu_vram_peak_mb") > 0, f"{tag}: GPU memory peak {r.get('gpu_vram_peak_mb')} MiB")
        if "end_cause" in r:
            check(
                r["end_cause"] == "target_reached",
                f"{tag}: the run ended with end_cause {r['end_cause']!r}, wanted 'target_reached'",
            )
        # A rollback or a failed freeze means that a snapshot was not written as planned.
        for col in ("freeze_failures", "freeze_rollbacks"):
            if r.get(col, "") != "":
                check(_num(r, col) == 0, f"{tag}: {col} is {int(_num(r, col))}")
        # The parent columns are empty when the run had no parent cgroup.
        if r.get("parent_cg_ram_peak_mb", "") != "":
            check(
                _num(r, "parent_cg_ram_peak_mb") >= _num(r, "sb_ram_peak_mb"),
                f"{tag}: parent cgroup peak {r.get('parent_cg_ram_peak_mb')} MiB holds the sandbox peak",
            )
        over_cap = _num(r, "nominal_sb_gb") * 1024.0 > _num(r, "sandbox_ram_cap_mb")
        if over_cap:
            thawed = _num(r, "freezes") > 0 and _num(r, "restores") > 0
            froze = froze or thawed
            check(
                thawed,
                f"{tag}: the fleet is larger than the cap, and {int(_num(r, 'freezes'))} freezes "
                f"and {int(_num(r, 'restores'))} restores ran",
            )
    if fits_the_cap:
        # A first, small step of a run on a new host: its fleet fits the cap on
        # purpose, so it can show no freeze. It is no proof of the freeze path.
        out.append((None, "this run was asked to fit the cap: it does not show freeze and thaw"))
    else:
        check(froze, "at least one row had a fleet larger than the cap, with freezes and restores")
    if max_vm_procs is not None:
        check(max_vm_procs >= 1, f"up to {max_vm_procs} firecracker processes ran on the host during the run")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv_path")
    ap.add_argument("--runtime", default="firecracker", choices=("firecracker", "mock"))
    ap.add_argument("--no-gpu", action="store_true", help="Do not ask for GPU memory use (a dry run)")
    ap.add_argument("--vm-procs-file", default="", help="File with one count of firecracker processes per line")
    ap.add_argument(
        "--fits-the-cap",
        action="store_true",
        help="Every fleet of the run fits the sandbox cap, so no freeze is asked for (a first, small step)",
    )
    args = ap.parse_args(argv)

    with Path(args.csv_path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    max_procs = None
    if args.vm_procs_file:
        counts = [int(x) for x in Path(args.vm_procs_file).read_text(encoding="utf-8").split() if x.isdigit()]
        max_procs = max(counts) if counts else 0
    results = check_rows(
        rows,
        runtime=args.runtime,
        need_gpu=not args.no_gpu,
        max_vm_procs=max_procs,
        fits_the_cap=args.fits_the_cap,
    )
    for ok, text in results:
        print(("note  " if ok is None else "ok    " if ok else "FAIL  ") + text)
    passed = all(ok is not False for ok, _ in results)
    scope = ", no freeze asked for" if args.fits_the_cap else ""
    print(f"PATHFINDER: {'PASS' if passed else 'FAIL'} ({len(rows)} rows, runtime {args.runtime}{scope})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
