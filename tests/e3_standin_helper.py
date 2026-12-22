"""Stand-in for bin/merge_diff with the stop before a named step, for the crash driver's tests.

The real helper has this stop too (csrc/merge_diff.c). Its interface: the
variables COPACK_FAULT_STOP_AT (a step name), COPACK_FAULT_STOP_MARKER (a file
that must not exist), COPACK_FAULT_STOP_NTH and COPACK_FAULT_STOP_AGENT. At the
step the helper makes the marker with one JSON line, syncs the file and its
folder, and stops itself with SIGSTOP, with the step not done. The line's stamp
is `mono_ms`: CLOCK_MONOTONIC in ms with 6 decimal places. SIGCONT makes
it go on to its end. SIGKILL ends it there. A marker that exists already means
no stop. A step name that the helper does not know ends it with exit code 2.

This program follows that interface around the real helper, so the state on
the disk at the stop is one that the real helper made:

  - It runs the real helper with COPACK_FAULT_KILL_AT=k and COPACK_FAULT_LOG=1
    for k = 1, 2, ... The real helper dies before its step k and has printed
    the names of its steps up to there.
  - If step k is not the wanted one and the commit's rename is not done yet,
    it drops the uncommitted journal (`--recover`) and tries k + 1.
  - If the rename is done, it walks the steps after the commit with
    `--recover` runs in the same way: a recovery that is killed before a step
    leaves the journal in place, and the next one starts again.
  - At the wanted step it writes the marker and stops. The disk is then as the
    real helper leaves it when it is killed before that step.
  - After SIGCONT it finishes: before the commit, a clean merge from the diff
    (which is still in the slot); after it, a recovery that rolls forward.

With no COPACK_FAULT_STOP_AT it is the real helper (exec). The real helper is
E3_STANDIN_REAL_HELPER, or bin/merge_diff of this tree. With
E3_STANDIN_EXIT_AT_STOP=1 it ends at the step in place of stopping: a helper
that is gone when the driver's signal comes.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REAL = os.environ.get("E3_STANDIN_REAL_HELPER") or str(REPO / "bin" / "merge_diff")

BEFORE_COMMIT = [
    "pwrite target (new page, in place)", "pwrite journal (page image)", "fdatasync target (new pages)",
    "fdatasync target (base image)", "fdatasync gen (old record)", "pwrite journal (page index)",
    "pwrite journal (new bitmap)", "pwrite journal (new vmstate)", "pwrite journal (header)",
    "fdatasync journal", "rename journal (COMMIT)",
]
COMMIT_SYNC = "fsync dir (commit)"
AFTER_COMMIT = [
    "pwrite target (redo page)", "fdatasync target (redo pages)", "pwrite bitmap.tmp", "fdatasync bitmap.tmp",
    "rename bitmap", "pwrite vmstate.tmp", "fdatasync vmstate.tmp", "rename vmstate", "pwrite gen.tmp",
    "fdatasync gen.tmp", "rename gen", "fsync dir (apply)", "fsync bitmap dir (apply)",
    "fsync vmstate dir (apply)", "unlink journal",
]
RECORD_IS_NEW = AFTER_COMMIT[AFTER_COMMIT.index("fsync dir (apply)"):]  # the steps after `rename gen`


def run_real(args: list[str], kill_at: int = 0) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("COPACK_FAULT_")}
    if kill_at:
        env.update(COPACK_FAULT_KILL_AT=str(kill_at), COPACK_FAULT_LOG="1")
    done = subprocess.run([REAL, *args], capture_output=True, text=True, env=env, check=False)
    names = [line.split(" ", 2)[2] for line in done.stderr.splitlines() if line.startswith("FAULTPOINT ")]
    return done, names


def option(args: list[str], name: str) -> str:
    return args[args.index(name) + 1] if name in args else ""


def recover_args(args: list[str]) -> list[str]:
    out = ["--recover", "--target", option(args, "--target"), "--vmstate", option(args, "--vmstate")]
    if option(args, "--bitmap"):
        out += ["--bitmap", option(args, "--bitmap")]
    return out


def finish(done: subprocess.CompletedProcess[str]) -> int:
    try:
        sys.stdout.write(done.stdout)
        sys.stdout.flush()
        sys.stderr.write("\n".join(ln for ln in done.stderr.splitlines() if not ln.startswith("FAULTPOINT ")))
    except OSError:
        pass  # the coordinator that read the report is gone
    return done.returncode


def walk(args: list[str], stop_at: str, nth: int) -> tuple[str, subprocess.CompletedProcess[str] | None]:
    """Bring the disk to the state just before the wanted step. Returns ("stop", None),
    or ("done", the run) when the helper ended without reaching the step."""
    is_recover = "--recover" in args
    rec = args if is_recover else recover_args(args)
    k = 1
    while not is_recover:
        done, names = run_real(args, kill_at=k)
        if done.returncode != -signal.SIGKILL:
            return "done", done
        step = names[k - 1] if len(names) >= k else ""
        if step == stop_at and names.count(stop_at) == nth:
            return "stop", None
        if "rename journal (COMMIT)" in names[:k - 1]:
            break  # the rename is done: from here on only a recovery can walk the steps
        run_real(rec)  # drop the uncommitted journal
        k += 1
    if stop_at in BEFORE_COMMIT and not is_recover:
        return "done", run_real(rec)[0]  # the step was not reached before the commit: no stop
    k = 1
    while True:
        done, names = run_real(rec, kill_at=k)
        if done.returncode != -signal.SIGKILL:
            return "done", done
        if names[k - 1:k] == [stop_at] and names.count(stop_at) == nth:
            return "stop", None
        k += 1


def main() -> int:
    args = sys.argv[1:]
    stop_at = os.environ.get("COPACK_FAULT_STOP_AT", "")
    marker = os.environ.get("COPACK_FAULT_STOP_MARKER", "")
    if not stop_at:
        os.execv(REAL, [REAL, *args])
    if stop_at not in BEFORE_COMMIT + [COMMIT_SYNC] + AFTER_COMMIT or not marker:
        print("COPACK_FAULT_STOP_AT must be one of these, with COPACK_FAULT_STOP_MARKER:\n  "
              + "\n  ".join(BEFORE_COMMIT + [COMMIT_SYNC] + AFTER_COMMIT), file=sys.stderr)
        return 2
    if os.path.exists(marker):
        return finish(run_real(args)[0])  # one stop for each marker path
    nth = int(os.environ.get("COPACK_FAULT_STOP_NTH", "") or 1)
    how, done = walk(args, stop_at, nth)
    if how == "done":
        assert done is not None
        return finish(done)

    from copack_agents.fc_coordinator import read_gen_record, snapshot_gen_path

    record = read_gen_record(snapshot_gen_path(Path(option(args, "--target")))) or {"gen": 0}
    line = {
        "schema": "copack-helper-stop/1", "agent": os.environ.get("COPACK_FAULT_STOP_AGENT", ""),
        "gen": int(record["gen"]) + (0 if stop_at in RECORD_IS_NEW else 1), "step": stop_at, "nth": nth,
        "pid": os.getpid(), "mono_ms": "STAMP", "recover": "--recover" in args,
    }
    # The stamp is CLOCK_MONOTONIC in ms with exactly 6 decimal places, as the helper prints it.
    # E3_STANDIN_CLOCK_AHEAD_MS: a stamp that many ms ahead (a marker that is not the hook's).
    ahead = float(os.environ.get("E3_STANDIN_CLOCK_AHEAD_MS", "") or 0)
    text = json.dumps(line).replace('"STAMP"', f"{time.monotonic_ns() / 1_000_000 + ahead:.6f}")
    fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        os.write(fd, (text + "\n").encode("ascii"))
        os.fsync(fd)
    finally:
        os.close(fd)
    fd = os.open(os.path.dirname(marker) or ".", os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if os.environ.get("E3_STANDIN_EXIT_AT_STOP") == "1":
        return 1
    os.kill(os.getpid(), signal.SIGSTOP)  # waits here, with the step not done, until SIGCONT

    rec = args if "--recover" in args else recover_args(args)
    if stop_at in BEFORE_COMMIT and "--recover" not in args:
        run_real(rec)
        return finish(run_real(args)[0])
    return finish(run_real(rec)[0])


if __name__ == "__main__":
    sys.path.insert(0, str(REPO))
    raise SystemExit(main())
