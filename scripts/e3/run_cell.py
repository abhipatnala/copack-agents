#!/usr/bin/env python3
"""Run one cell of the SSD contention plan: a load on the drive beside one density run.

    python3 scripts/e3/run_cell.py --cell C3 --run 1 --out-dir <folder> \\
        --load-dir <folder on the drive under test> --device <drive, as iostat names it> \\
        -- <the density command>

The cell's load is in scripts/e3/cells.json: none, the KV reader
(benchmarks/e3_kv_reader.py) with one of its gate modes, or fio with the job
file of C2. The plan also names the density run of every cell (workload,
mode, count of VMs, memory limit), the cell's budget of gate waits for a
merge and, for one cell, how a turn touches the heap.

Before anything is made or started the runner refuses:

  - a command that is not the cell's density run: its --workload, --modes,
    --max-vms, --memory-max-mb, --touch or --merge-gate-budget-ms differs from
    the plan's. A command with no --merge-gate-budget-ms runs a budget of 0
    (the helper as coded), and one with no --touch runs scattered touches.
    A shortened name of one of these options is refused too;
  - a cell with no --load-dir, also a cell with no load: the mark of a
    running load is kept in that folder;
  - a start while the load of an earlier cell lives (for every cell), or
    while a holder still enters the gate;
  - a --load-dir that is not on --device (or on a partition of it), for a
    cell with a load;
  - a raw folder in the folder of any run, and a raw folder of this run that
    an earlier try left.

The steps, in this order:

  1. Make the gate file and set it to "no holder".
  2. Start `iostat` for the drive, one report each second. With no report
     within --iostat-first-s the cell does not start.
  3. Start the load and wait until it is ready.
  4. Run the command. The runner watches the load meanwhile: when the load
     dies, the command is ended, because the run cannot count. A cell with a
     time limit ends the command at the limit. To end the command the runner
     sends SIGTERM to the command's own process only, which a density run
     answers with its cleanup and its row, and SIGKILL to its process group
     after --stop-grace-s.
  5. Stop the load and iostat, and remove what this cell's own load left
     when it was killed (a cell removes no mark and no ring file of a load
     that it did not start). This
     step runs at the end of the command, at a time limit, at an error and
     at a stop signal. A stop signal sets a flag and never raises, so no
     signal can cut this step.
  6. Write cell.json: the load's own count, what iostat saw, the gate's
     numbers, and whether the cell counts.

A cell counts when its load reached its set rate by the load's own count,
and iostat shows that amount on the drive, with a report for each second.
A cell with no load counts when iostat has its reports and the command ended
with code 0 and was not cut. What the load did to the freezes is not judged
here: scripts/e3/cell_report.py reads that from the freeze entries.

The files of a run are in <out-dir>/<cell>-run<n>/, which must not exist.
Each of them passes the repository's leak rule before it is written: a JSON
file through `leak_check.check_tree`, each line of iostat.log through the
rule's patterns. cell.json holds the command with its path values replaced.
What cannot pass (the output of the load and of the command, fio's own JSON)
goes to the raw folder: the folder e3 and then <cell>-run<n> below
$COPACK_RAW_DIR, or below the folder raw of <out-dir> when that variable is
not set. The command gets E3_CELL, E3_RUN and E3_CELL_DIR in its environment.

Exit code: 0 when the command ended with 0 (or was stopped at the cell's time
limit) and the cell counts; 3 when the cell does not count; 2 when the cell
did not start; else the command's own code, or 1.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from benchmarks import e3_kv_reader as kr  # noqa: E402
from benchmarks.mem_harness import percentile  # noqa: E402
from copack_agents import leak_check  # noqa: E402
from copack_agents.config import PathsConfig  # noqa: E402
from copack_agents.io_gate import GateReader, NVMeIOGate  # noqa: E402

SCHEMA = "copack-e3-cell/1"
PLAN_SCHEMA = "copack-e3-cells/1"
CELL_FILE = "cell.json"
# The file and the schema of the freeze entries, one line for each freeze
# (`FREEZES_FILE` and `FREEZES_SCHEMA` of benchmarks/mode_copack_loss.py).
FREEZES_FILE = "density-freezes.jsonl"
FREEZES_SCHEMA = "copack-density-freezes/1"
LOAD_PID_FILE = "e3-load.pid"   # in --load-dir while a load of a cell runs
RING_FILE = "kv_odirect_ring.bin"
MIN_FIO_SHARE = 0.95      # fio's writes a second, of its set rate
MIN_DRIVE_SHARE = 0.9     # what iostat shows, of the load's own count
MIN_SECONDS_SHARE = 0.9   # iostat reports, of the seconds of the run
FIO_SETTLE_S = 3.0        # fio's set-up, before the command starts
MIB = 1024 * 1024
RUN_FOLDER = re.compile(r"^.+-run[0-9]+$")  # the name of a run's folder
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
# The name of the first stop signal. The handler only writes here and never
# raises: an exception thrown into the main thread at any point could cut the
# cleanup short, or leave a child that was started and not yet named.
_STOP: list[str] = []


def _on_stop_signal(signum: int, _frame: Any) -> None:
    if not _STOP:
        _STOP.append(signal.Signals(signum).name)


class CellError(RuntimeError):
    """The cell cannot go on. What was started is stopped, and cell.json says why."""


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def now_ms() -> float:
    return kr.mono_ms(time.monotonic_ns())


def load_plan(path: str | Path) -> dict[str, Any]:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan.get("schema") != PLAN_SCHEMA or not isinstance(plan.get("cells"), dict):
        raise ValueError(f"{path} is not a {PLAN_SCHEMA} file")
    return plan


# --- the command, against the plan ---


def option_value(command: list[str], name: str) -> str | None:
    """The value of `name` in a command line, as `name value` or `name=value`. None if it is not there."""
    value = None
    for i, word in enumerate(command):
        if word == name and i + 1 < len(command):
            value = command[i + 1]
        elif word.startswith(name + "="):
            value = word.split("=", 1)[1]
    return value


def _same(got: str, want: Any) -> bool:
    try:
        return float(got) == float(want)
    except (TypeError, ValueError):
        return got == str(want)


def command_refusal(command: list[str], cell: dict[str, Any], plan: dict[str, Any]) -> str:
    """Why the command is not the cell's density run ("" when it is).

    The plan names the workload, the mode, the count of VMs, the memory limit
    and the touch word of every run, and each cell its budget of gate waits
    for a whole merge (and one cell its own touch word). A command with no
    --workload, --memory-max-mb, --touch or --merge-gate-budget-ms runs the
    harness's default: calib_c, 5120, scattered, and a budget of 0 (as coded).
    """
    density = plan.get("density", {})
    wanted = (
        ("--workload", density.get("workload", "calib_c"), "calib_c"),
        ("--modes", density.get("mode", ""), None),
        ("--max-vms", density.get("max_vms", ""), None),
        ("--memory-max-mb", density.get("memory_max_mb", 5120), "5120"),
        ("--touch", cell.get("touch", density.get("touch", "scattered")), "scattered"),
        ("--merge-gate-budget-ms", cell.get("merge_gate_budget_ms", 0), "0"),
    )
    # The harness's parser takes a shortened option name (--touc for --touch). The
    # checks below read whole names, so a shortened name of a checked option is refused.
    for word in command:
        short = word.split("=", 1)[0]
        for name, _want, _default in wanted:
            if len(short) > 2 and short.startswith("--") and short != name and name.startswith(short):
                return f"{short} is a shortened name of {name}: write the option's full name"
    for name, want, default in wanted:
        got = option_value(command, name)
        shown = got if got is not None else f"no such option{f' ({default})' if default else ''}"
        if not _same(got if got is not None else (default or ""), want):
            return f"the cell runs with {name} {want:g}; the command has {shown}" if isinstance(want, (int, float)) \
                else f"the cell runs with {name} {want}; the command has {shown}"
    words = command[command.index("--modes") + 1:] if "--modes" in command else []
    if len(words) > 1 and not words[1].startswith("--"):
        return f"the cell runs one mode, {density.get('mode', '')}; the command names more"
    return ""


def command_for_file(command: list[str], patterns: list[Any]) -> list[str]:
    """The command as cell.json holds it: its option names and its plan values.

    A value that is a path, or that the leak rule refuses, is written as <path>.
    """
    out = []
    for word in command:
        name, eq, value = word.partition("=") if word.startswith("--") else ("", "", word)
        if word.startswith("--") and not eq:
            out.append(word)
        elif "/" in value or leak_check.find_leak(value, patterns):
            out.append(f"{name}{eq}<path>")
        else:
            out.append(word)
    return out


# --- the drive ---


def device_of(path: str | Path) -> str:
    """The sysfs folder of the block device that holds `path` ("" when it has none).

    For a partition the folder lies in the folder of its drive, so the names
    of both are parts of the result.
    """
    probe = Path(path).resolve()
    while not probe.exists():
        probe = probe.parent
    dev = os.stat(probe).st_dev
    real = os.path.realpath(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}")
    return real if os.path.exists(real) else ""


def parse_iostat(text: str, device: str) -> list[dict[str, float]]:
    """The rows of one device in the text of `iostat -dx`, one for each report.

    The columns are taken from the header line of each report, so the order
    and the set of columns may differ between versions. `mono_ms` is the
    clock value in ms that this script wrote before the report (0 if none).
    """
    rows: list[dict[str, float]] = []
    cols: list[str] = []
    mono = 0.0
    for line in text.splitlines():
        if line.startswith("# mono_ms="):
            mono = float(line.split("=", 1)[1])
            continue
        parts = line.split()
        if not parts:
            continue
        if parts[0].rstrip(":") == "Device":
            cols = parts[1:]
        elif cols and parts[0] == device and len(parts) == len(cols) + 1:
            try:
                row = {c: float(v) for c, v in zip(cols, parts[1:])}
            except ValueError:
                continue
            row["mono_ms"] = mono
            rows.append(row)
    return rows


def _mib_per_s(row: dict[str, float], word: str) -> float:
    if f"{word}MB/s" in row:
        return row[f"{word}MB/s"]
    return row.get(f"{word}kB/s", 0.0) / 1024.0


def _stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"mean": None, "p95": None, "max": None}
    return {"mean": round(sum(vals) / len(vals), 3), "p95": round(percentile(vals, 95), 3),
            "max": round(max(vals), 3)}


def iostat_summary(rows: list[dict[str, float]], device: str) -> dict[str, Any]:
    """What the drive did, from one row a second."""
    reads = [_mib_per_s(r, "r") for r in rows]
    writes = [_mib_per_s(r, "w") for r in rows]
    return {
        "device": device,
        "seconds": len(rows),
        "read_mib": round(sum(reads), 1),    # one report is one second
        "write_mib": round(sum(writes), 1),
        "read_mib_per_s": _stats(reads),
        "write_mib_per_s": _stats(writes),
        "util_pct": _stats([r["%util"] for r in rows if "%util" in r]),
    }


class Iostat:
    """`iostat -dxmty <device> 1`, with its reports in a log file.

    Under `stdbuf -oL` when that is on PATH, so that iostat writes each line
    into the pipe when it has it. The first line of iostat names the host and
    is left out. Each other line passes the leak rule's patterns before it
    is written. Before each report this class writes the clock in ms
    (`# mono_ms=`), which is the clock of the freeze entries.
    """

    def __init__(self, command: str, device: str, log_path: Path, patterns: list[Any]) -> None:
        env = {**os.environ, "LC_ALL": "C", "S_TIME_FORMAT": "ISO"}
        argv = [command, "-dxmty", device, "1"]
        if shutil.which("stdbuf"):
            argv = ["stdbuf", "-oL", *argv]
        self.device, self.log_path, self.patterns = device, log_path, patterns
        self.reported = threading.Event()
        self.proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     env=env, start_new_session=True)
        self._thread = threading.Thread(target=self._relay, daemon=True)
        self._thread.start()

    def _relay(self) -> None:
        assert self.proc.stdout is not None
        with open(self.log_path, "w", encoding="utf-8") as log:
            for line in self.proc.stdout:
                first = line.split()[:1]
                if line.startswith("Linux "):
                    continue
                if leak_check.find_leak(line.rstrip("\n"), self.patterns):
                    line = "# a line was left out by the leak rule\n"
                elif first in (["Device"], ["Device:"]):
                    log.write(f"# mono_ms={now_ms()}\n")
                elif first == [self.device]:
                    self.reported.set()
                log.write(line)
                log.flush()

    def stop(self) -> None:
        end_child(self.proc, 10.0)
        self._thread.join(timeout=10.0)


# --- children, the gate and the loads ---


def end_child(proc: subprocess.Popen[Any], grace_s: float) -> str:
    """End a child that this script started in its own process group.

    SIGTERM goes to the child itself only, so that a child with its own
    cleanup (a density run with its helpers and VMs) stays in charge of what
    it started. After the grace SIGKILL goes to the whole group.
    """
    if proc.poll() is not None:
        return f"ended early with code {proc.returncode}"
    try:
        proc.terminate()
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=grace_s)
        return "stopped"
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return "killed"


def wait_until(done: Callable[[], bool], timeout_s: float) -> bool:
    """Poll until `done()`, a stop signal or the timeout. True when `done()`."""
    deadline = time.monotonic() + timeout_s
    while not done():
        if _STOP or time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


def raw_refusal(out_dir: Path, raw_dir: Path) -> str:
    """Why the raw folder cannot be used ("" when it can).

    A run folder holds checked files only, so the raw folder may not lie in
    the folder of any run of `out_dir`, this one or another. And a raw folder
    that exists is one that an earlier try of this run left: its ready mark
    and its fio file could be taken for this run's.
    """
    out, raw = out_dir.resolve(), raw_dir.resolve()
    for folder in (raw, *raw.parents):
        if folder.parent == out and RUN_FOLDER.match(folder.name):
            return (f"the raw folder lies in the run folder {folder.name}: "
                    f"set COPACK_RAW_DIR to a folder outside every run folder")
    if raw_dir.exists():
        return f"the raw folder of this run exists ({raw_dir.name} below e3): an earlier try left it; move it away"
    return ""


def gate_numbers(path: str, reset: bool) -> dict[str, Any]:
    gate = NVMeIOGate(path, create=True)
    try:
        if reset:
            gate.reset()
        return kr.gate_stats_for_file(gate.stats())
    finally:
        gate.close()


def gate_holder_lives(path: str, watch_s: float) -> bool:
    """Whether a process still enters the gate: its count of entries or the
    stamp of its last entry moves within `watch_s`. A count that an earlier
    crash left does not move, and the runner then sets the gate free."""
    try:
        view = GateReader(path)
    except (OSError, ValueError):
        return False
    try:
        first = view.stats()
        deadline = time.monotonic() + watch_s
        while time.monotonic() < deadline and not _STOP:
            time.sleep(0.02)
            now = view.stats()
            if (now["total_kv_reads"], now["last_kv_ns"]) != (first["total_kv_reads"], first["last_kv_ns"]):
                return True
        return False
    finally:
        view.close()


def earlier_load(load_dir: str) -> int:
    """The process id of a load that an earlier cell left running in `load_dir` (0 when none)."""
    try:
        pid = int((Path(load_dir) / LOAD_PID_FILE).read_text(encoding="utf-8"))
        words = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
    except (OSError, ValueError):
        return 0
    return pid if ("e3_kv_reader" in words or "fio" in words) else 0


def fio_summary(path: Path, rate_iops: float) -> dict[str, Any]:
    """fio's own count of its writes, from its JSON output. Only these fields
    go into cell.json: fio's file names its folder and stays in the raw folder."""
    text = path.read_text(encoding="utf-8")
    job = json.loads(text[text.index("{"):])["jobs"][0]
    write = job["write"]
    runtime_s = float(write["runtime"]) / 1000.0
    iops = float(write["total_ios"]) / runtime_s if runtime_s > 0 else 0.0
    reached = iops >= MIN_FIO_SHARE * rate_iops
    return {
        "set_iops": rate_iops,
        "got_iops": round(iops, 2),
        "writes": int(write["total_ios"]),
        "syncs": job.get("sync", {}).get("total_ios"),
        "write_mib": round(float(write["io_bytes"]) / MIB, 1),
        "runtime_s": round(runtime_s, 3),
        "rate_reached": reached,
        "rate_why": f"{iops:.1f} writes a second of {rate_iops:g} set"
                    + ("" if reached else f", below {MIN_FIO_SHARE} of it"),
    }


def judge(kind: str, load: dict[str, Any], drive: dict[str, Any], wall_s: float,
          command_rc: int | None = 0, timed_out: bool = False) -> tuple[bool, str]:
    """Whether the cell counts, and why."""
    if drive["seconds"] + 2 < MIN_SECONDS_SHARE * wall_s:  # the first and the last second may have no report
        return False, f"iostat has {drive['seconds']} reports for {wall_s:.0f} s"
    if kind == "none":
        # An idle run sets the margin of every other cell, so it must be a whole run.
        if command_rc != 0 or timed_out:
            cut = "was cut at the time limit" if timed_out else f"ended with code {command_rc}"
            return False, f"the command {cut}: a run with no load counts only when its command ended with 0"
        return True, "no load in this cell; the command ended with 0"
    summary = load.get("summary")
    if load.get("ended") != "stopped":
        return False, f"the load was not there to the end of the run: {load.get('ended') or 'not started'}"
    count_key = "read_mib_done" if kind == "kv_reader" else "write_mib"
    if not summary or "rate_reached" not in summary or count_key not in summary:
        return False, "the load left no summary"
    if not summary["rate_reached"]:
        return False, f"the load did not reach its set rate: {summary['rate_why']}"
    if kind == "kv_reader" and not summary["direct_io"]:
        return False, "the reads went through the page cache (the file system gave no O_DIRECT)"
    own = summary["read_mib_done"] if kind == "kv_reader" else summary["write_mib"]
    seen = drive["read_mib"] if kind == "kv_reader" else drive["write_mib"]
    word = "read" if kind == "kv_reader" else "written"
    if seen < MIN_DRIVE_SHARE * own:
        return False, f"iostat shows {seen:.0f} MiB {word} on the drive; the load counts {own:.0f} MiB"
    return True, f"the load reached its set rate; iostat shows {seen:.0f} MiB {word}, the load counts {own:.0f} MiB"


def freeze_counts(cell_dir: Path) -> dict[str, Any]:
    """The freeze entries that the command left below the cell's folder, if any."""
    files = sorted(cell_dir.rglob(FREEZES_FILE))
    if not files:
        return {"files": [], "entries": None, "not_committed": None, "other_schema_lines": None}
    lines = [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    entries = [e for e in lines if e.get("schema") == FREEZES_SCHEMA]
    return {"files": [str(f.relative_to(cell_dir)) for f in files], "entries": len(entries),
            "not_committed": sum(1 for e in entries if not e.get("committed")),
            "other_schema_lines": len(lines) - len(entries)}


def start_load(kind: str, cell: dict[str, Any], args: argparse.Namespace, cell_dir: Path, raw_dir: Path,
               max_s: float, log: Any) -> subprocess.Popen[Any] | None:
    """Start the cell's load. The process start is the last step here, so the
    caller has the process's name before anything else can fail."""
    if kind == "none":
        return None
    if kind == "kv_reader":
        argv = [sys.executable, "-m", "benchmarks.e3_kv_reader", "--trace", args.trace,
                "--load-dir", str(Path(args.load_dir) / "e3-kv"), "--out-dir", str(cell_dir),
                "--gate", cell["gate_mode"], "--gate-path", args.gate_path,
                "--ready-file", str(raw_dir / "load.ready"), "--max-s", str(max_s)]
        return subprocess.Popen(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    fio_dir = Path(args.load_dir) / "e3-fio"
    fio_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "E3_FIO_DIR": str(fio_dir), "E3_FIO_RATE_IOPS": str(cell["rate_iops"]),
           "E3_FIO_RUNTIME_S": str(int(max_s))}
    argv = [args.fio, str(REPO / "scripts" / "e3" / cell["job"]), "--output-format=json",
            f"--output={raw_dir / 'fio.json'}"]
    return subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)


def await_load(kind: str, proc: subprocess.Popen[Any], args: argparse.Namespace, raw_dir: Path) -> None:
    """Leave the load's mark for the next cell, and wait until the load is ready."""
    (Path(args.load_dir) / LOAD_PID_FILE).write_text(f"{proc.pid}\n", encoding="utf-8")
    if kind == "kv_reader":
        ready = raw_dir / "load.ready"
        if not wait_until(lambda: ready.exists() or proc.poll() is not None, args.load_ready_s) \
                or proc.poll() is not None:
            raise CellError("the KV reader was not ready; see load.log in the raw folder")
    # fio has no ready mark: it must still run after its set-up.
    elif wait_until(lambda: proc.poll() is not None, FIO_SETTLE_S):
        raise CellError(f"fio ended at once with code {proc.returncode}; see load.log in the raw folder")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run one cell of the SSD contention plan.")
    ap.add_argument("--cell", required=True, help="a cell of the plan, such as C3")
    ap.add_argument("--run", type=int, default=1, help="the number of this run of the cell, from 1")
    ap.add_argument("--out-dir", required=True, help="the run's files go to <out-dir>/<cell>-run<n>/")
    ap.add_argument("--load-dir", default="",
                    help="a folder on the file system of the delta folder, for the load's own files")
    ap.add_argument("--device", required=True,
                    help="the drive under test, as iostat names it (a leading /dev/ is taken off)")
    ap.add_argument("--plan", default=str(REPO / "scripts" / "e3" / "cells.json"))
    ap.add_argument("--trace", default=str(REPO / "scripts" / "e3" / "trace_one_host.jsonl"),
                    help="the KV reader's trace")
    ap.add_argument("--gate-path", default=PathsConfig.io_gate_path, help="the gate file of the coordinator")
    ap.add_argument("--iostat", default="iostat", help="the iostat command")
    ap.add_argument("--fio", default="fio", help="the fio command")
    ap.add_argument("--iostat-first-s", type=float, default=3.0,
                    help="iostat must give its first report for the drive within this time")
    ap.add_argument("--gate-watch-s", type=float, default=3.5,
                    help="how long the runner watches the gate for a holder of an earlier cell before it starts")
    ap.add_argument("--load-ready-s", type=float, default=300.0,
                    help="how long to wait for the load before the command starts")
    ap.add_argument("--stop-grace-s", type=float, default=300.0,
                    help="how long a stopped command has for its cleanup before it is killed")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="after --: the command to run beside the load")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    device = args.device.removeprefix("/dev/")
    try:
        plan = load_plan(args.plan)
        cell = plan["cells"][args.cell]
    except (OSError, ValueError, KeyError) as exc:
        print(f"REFUSED: no cell {args.cell} in the plan: {exc}", flush=True)
        return 2
    kind = cell["load"]
    name = f"{args.cell}-run{args.run}"
    cell_dir = Path(args.out_dir) / name
    raw_dir = Path(os.environ.get("COPACK_RAW_DIR") or Path(args.out_dir) / "raw") / "e3" / name
    _STOP.clear()
    if threading.current_thread() is threading.main_thread():
        for sig in STOP_SIGNALS:
            signal.signal(sig, _on_stop_signal)
    refusal = ""
    if not command:
        refusal = "no command after --"
    elif args.run < 1:
        refusal = "--run must be 1 or more"
    elif command_refusal(command, cell, plan):
        refusal = command_refusal(command, cell, plan)
    elif cell_dir.exists():
        refusal = f"{cell_dir} exists: a run is never written over"
    elif raw_refusal(Path(args.out_dir), raw_dir):
        refusal = raw_refusal(Path(args.out_dir), raw_dir)
    elif shutil.which(args.iostat) is None:
        refusal = f"no {args.iostat} command: a cell needs iostat of the drive"
    elif not args.load_dir:
        # Also a cell with no load: the load folder holds the mark of a load that
        # an earlier cell left running, and an idle run beside it is not idle.
        refusal = "every cell needs --load-dir, the load folder of the cells before it"
    elif earlier_load(args.load_dir):
        refusal = f"a load of an earlier cell still runs (process {earlier_load(args.load_dir)})"
    elif kind == "fio" and shutil.which(args.fio) is None:
        refusal = f"no {args.fio} command"
    elif kind != "none" and device not in Path(device_of(args.load_dir)).parts:
        refusal = (f"--load-dir is not on the drive {device}: its block device is "
                   f"{Path(device_of(args.load_dir)).name or 'unknown'}")
    elif kind == "kv_reader":
        try:
            kr.load_trace(args.trace)
        except (OSError, ValueError, KeyError) as exc:
            refusal = f"the trace cannot be used: {exc}"
    if not refusal and gate_holder_lives(args.gate_path, args.gate_watch_s):
        refusal = "a holder still enters the gate: a load or a client of an earlier run lives"
    if refusal:
        print(f"REFUSED: {refusal}; nothing was started", flush=True)
        return 2
    cell_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)  # new: a folder of an earlier try was refused above
    patterns = leak_check.load_leak_patterns()

    limit = float(cell.get("time_limit_s", 0) or 0)
    load_max_s = (limit or 86400.0 - args.stop_grace_s - 600.0) + args.stop_grace_s + 600.0
    out: dict[str, Any] = {
        "schema": SCHEMA, "cell": args.cell, "run": args.run, "plan": cell, "density": plan.get("density", {}),
        "command": command_for_file(command, patterns),
        "merge_gate_budget_ms": float(cell.get("merge_gate_budget_ms", 0)),
        "start_utc": utc_now(), "start_mono_ms": now_ms(),
        "command_rc": None, "timed_out": False, "stopped_by": "", "error": "", "load_died": False,
        "command_stop_mono_ms": 0,
        "load": {"kind": kind, "ended": "", "summary": None},
    }
    iostat: Iostat | None = None
    load: subprocess.Popen[Any] | None = None
    proc: subprocess.Popen[Any] | None = None
    load_log = open(raw_dir / "load.log", "wb")
    command_log = open(raw_dir / "command.log", "wb")
    t_drive = time.monotonic()
    try:
        out["gate_before"] = gate_numbers(args.gate_path, reset=True)
        iostat = Iostat(args.iostat, device, cell_dir / "iostat.log", patterns)
        t_drive = time.monotonic()
        if not wait_until(iostat.reported.is_set, args.iostat_first_s):
            raise CellError(f"iostat gave no report for {device} within {args.iostat_first_s:g} s: "
                            f"the cell did not start")
        if args.load_dir:
            Path(args.load_dir).mkdir(parents=True, exist_ok=True)
        load = start_load(kind, cell, args, cell_dir, raw_dir, load_max_s, load_log)
        if load is not None:
            await_load(kind, load, args, raw_dir)
        out["load_ready_mono_ms"] = now_ms()
        env = {**os.environ, "E3_CELL": args.cell, "E3_RUN": str(args.run), "E3_CELL_DIR": str(cell_dir)}
        if not _STOP:
            proc = subprocess.Popen(command, stdout=command_log, stderr=subprocess.STDOUT, env=env,
                                    start_new_session=True)
        t_end = time.monotonic() + limit if limit else None
        while proc is not None and proc.poll() is None:
            if _STOP:
                break
            if load is not None and load.poll() is not None:
                out["load_died"] = True  # the run cannot count: the command is not left to run on
                break
            if t_end is not None and time.monotonic() >= t_end:
                out["timed_out"] = True
                break
            time.sleep(0.05)
    except CellError as exc:
        out["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - the load must be stopped and the cell's file written
        out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        # The load never outlives the command. A stop signal only sets a flag,
        # so nothing cuts these steps.
        if proc is not None:
            if proc.poll() is None:
                out["command_stop_mono_ms"] = now_ms()
                end_child(proc, args.stop_grace_s)
            out["command_rc"] = proc.returncode
        out["command_end_mono_ms"] = now_ms()
        if load is not None:
            out["load"]["ended"] = end_child(load, 60.0)
        if iostat is not None:
            iostat.stop()
        wall_s = time.monotonic() - t_drive
        load_log.close()
        command_log.close()
        if load is not None:
            # What this cell's own load left when it was killed: its ring file, and
            # its mark for the next cell. A cell that started no load removes
            # neither: they can be those of a load that another runner left.
            for left in (Path(args.load_dir) / "e3-kv" / RING_FILE, Path(args.load_dir) / LOAD_PID_FILE):
                try:
                    left.unlink()
                except OSError:
                    pass
    out["stopped_by"] = _STOP[0] if _STOP else ""

    gate_after = gate_numbers(args.gate_path, reset=False)
    out["gate_after"] = dict(gate_after)
    if gate_after["active_kv_reads"] > 0:
        # A load that was killed in a hold. The next cell must not meet a held gate.
        out["gate_left_held"] = True
        gate_numbers(args.gate_path, reset=True)
    try:
        if kind == "kv_reader":
            out["load"]["summary"] = json.loads((cell_dir / kr.SUMMARY_FILE).read_text(encoding="utf-8"))
        elif kind == "fio":
            out["load"]["summary"] = fio_summary(raw_dir / "fio.json", float(cell["rate_iops"]))
    except (OSError, ValueError, KeyError, IndexError):
        pass
    try:
        rows = parse_iostat((cell_dir / "iostat.log").read_text(encoding="utf-8"), device)
    except OSError:
        rows = []
    out["iostat"] = iostat_summary(rows, device)
    out["freezes"] = freeze_counts(cell_dir)
    out["end_utc"], out["wall_s"] = utc_now(), round(wall_s, 3)
    out["end_mono_ms"] = now_ms()
    if out["error"] or out["stopped_by"]:
        counts, why = False, out["error"] or f"stopped by {out['stopped_by']}"
    else:
        counts, why = judge(kind, out["load"], out["iostat"], wall_s, out["command_rc"], out["timed_out"])
    out["counts"], out["counts_why"] = counts, why
    with open(cell_dir / CELL_FILE, "w", encoding="utf-8") as f:
        json.dump(kr.checked(out, patterns, CELL_FILE), f, sort_keys=True, indent=1)
        f.write("\n")
    rc = out["command_rc"]
    print(f"CELL {args.cell} run {args.run}: counts={counts} ({why}); command code {rc}"
          f"{', stopped at the time limit' if out['timed_out'] else ''}; files in {cell_dir}", flush=True)
    if out["error"] and proc is None:
        return 2  # the cell did not start
    if out["error"] or out["stopped_by"]:
        return 1
    if not counts:
        return 3
    if rc == 0 or out["timed_out"]:
        return 0
    return rc if rc is not None and rc > 0 else 1  # a command that a signal ended has a negative code


if __name__ == "__main__":
    raise SystemExit(main())
