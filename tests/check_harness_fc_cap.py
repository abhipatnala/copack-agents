"""A check, not a test: does a small mock fleet stay below its sandbox memory cap?

Run it from the root of the repository:

    python3 tests/check_harness_fc_cap.py [--n 6] [--cap-mb 384] [--runs 3]

It runs the real-agent harness with the mock VM runtime against a stub LLM
endpoint: N agents of 140 MiB, 3 turns each, under a cap that holds two of
them. For each run it prints one line with the peak of the sandbox cgroup and
the cap. It exits with 1 when a peak is above the cap, when an agent did not
verify its state, or when the run had an error. Otherwise it exits with 0.

This file is outside the default test run: its name does not start with
`test_`. The check passes. What it guards is FCCoordinator's admission
(`_reserve_admission`, `_compute_reserve_bytes`): a VM that was thawed comes
back small and grows during its tool, and a tool burst adds to that, so an
admission that counts only the memory in use at that moment can let the peak
pass the cap.

The tool is a stand-in for pytest that takes 0.3 s, so that the tools of the
agents overlap as real ones do. The cap is never raised to make the check pass.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

# absolute(), not resolve(): when this folder is linked into another tree, the
# check must take the code of that tree.
sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
sys.path.insert(0, str(Path(__file__).absolute().parent))

import benchmarks.real_agent_stress as ras  # noqa: E402
from test_harness_fc_support import StubLLM, env, fake_host_env, make_repos, short_tmpdir  # noqa: E402

TOOL_SECONDS = 0.3


def slow_pytest(root: Path) -> str:
    """A program that takes pytest's arguments, waits as a short test run does, and reports a pass."""
    path = root / "slow_pytest"
    path.write_text(f"#!/bin/sh\nsleep {TOOL_SECONDS}\necho '2 passed in {TOOL_SECONDS}s'\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def one_run(n: int, cap_mb: int) -> tuple[dict, str]:
    console = io.StringIO()
    with short_tmpdir() as td, StubLLM() as llm, env(**fake_host_env()):
        repos = make_repos(td / "repos")
        with contextlib.redirect_stdout(console):
            row = ras.run_step_n(
                n_agents=n, turns_per_agent=3, mode="coloc_v24", base_url=llm.base_url,
                model="stub-model", sandbox_ram_mb=cap_mb, repos=repos, work_dir=td / "work",
                phase_map_path=str(td / "p.json"), phase_shm_path=str(td / "p.shm"),
                io_gate_path=str(td / "g.shm"), nvme_mount=str(td), use_priority=True,
                salt_scope="agent", target_rss_mb=140.0, idle_between_turns_s=0.3,
                sandbox_runtime="mock", pytest_bin=slow_pytest(td),
            )
    # The runtime's own counters are in the line that it prints at the end of the step.
    lines = [line for line in console.getvalue().splitlines() if line.startswith("VM manager at the end")]
    if not lines:
        return row, ""
    summary = json.loads(lines[-1].split(": ", 1)[1])
    keys = ("vm_errors", "wake_failures", "wake_guard_holds", "freeze_failures", "freeze_rollbacks", "oom_kills")
    return row, " ".join(f"{k}={summary.get(k)}" for k in keys)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=6, help="agents in the fleet (default 6)")
    ap.add_argument("--cap-mb", type=int, default=384, help="memory cap of the sandbox cgroup in MiB (default 384)")
    ap.add_argument("--runs", type=int, default=3, help="how often to run the fleet (default 3)")
    args = ap.parse_args(argv)
    failed = 0
    for i in range(args.runs):
        row, counters = one_run(args.n, args.cap_mb)
        ok = (
            row["sb_ram_peak_mb"] <= args.cap_mb
            and row["verified_agents"] == args.n
            and row["errors"] == 0
        )
        failed += 0 if ok else 1
        print(
            f"CAP CHECK run={i + 1} n={args.n} cap_mb={args.cap_mb}: sb_ram_peak_mb={row['sb_ram_peak_mb']} "
            f"verified={row['verified_agents']}/{args.n} errors={row['errors']} freezes={row['freezes']} "
            f"restores={row['restores']} peak_live={row['peak_live_sandboxes']} -> {'ok' if ok else 'ABOVE THE CAP' if row['sb_ram_peak_mb'] > args.cap_mb else 'FAILED'}",
            flush=True,
        )
        if counters:
            print(f"CAP CHECK   {counters}", flush=True)
    verdict = "PASS" if not failed else "FAIL"
    print(f"CAP CHECK: {verdict} ({args.runs - failed} of {args.runs} runs at or below {args.cap_mb} MiB)", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
