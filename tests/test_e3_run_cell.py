"""The cell runner of the SSD contention plan (scripts/e3/run_cell.py).

The runner is started as its own process, as a kit starts it. The KV reader
is the real one, on a ring file in a scratch folder, with a light trace
(two 14 MiB reads a second). `iostat` and `fio` are stand-ins: small scripts
that print what the real tools print. The command beside the load is a small
script in place of a density run. What the real fio and the real iostat do is
not tested here. No test has a deadline that a busy host can miss: a wait
ends when the thing waited for is there.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from benchmarks import e3_kv_reader as kr
from copack_agents import leak_check
from copack_agents.io_gate import GateReader, NVMeIOGate

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "scripts" / "e3" / "run_cell.py"

# Prints what `iostat -dxmty <device> 1` prints: a first line with a host name,
# then reports with the rates of the environment. It lives on when its pipe is
# closed, as a process that nobody stops would, and ends by itself after a minute.
IOSTAT = '''
import os, sys, time
device = sys.argv[-2]
if os.environ.get("STANDIN_IOSTAT_PID"):
    with open(os.environ["STANDIN_IOSTAT_PID"], "w") as f:
        f.write(str(os.getpid()))
def say(text):
    try:
        print(text, flush=True)
    except (BrokenPipeError, ValueError):
        pass
say("Linux 6.0.0 (made-up-host) \\t12/21/26 \\t_x86_64_\\t(8 CPU)\\n")
r, w = os.environ.get("STANDIN_R_MIB", "0.00"), os.environ.get("STANDIN_W_MIB", "0.00")
end = time.monotonic() + 60
while time.monotonic() < end:
    time.sleep(float(os.environ.get("STANDIN_PERIOD_S", "0.25")))
    if os.environ.get("STANDIN_IOSTAT_SILENT"):
        continue
    say("2026-12-21T00:00:00+0000")
    say("Device            r/s     rMB/s   rrqm/s  %rrqm r_await rareq-sz     w/s     wMB/s  aqu-sz  %util")
    if os.environ.get("STANDIN_EXTRA_LINE"):
        say(os.environ["STANDIN_EXTRA_LINE"])
    say(f"{device}  10.00 {r} 0.00 0.00 0.10 100.00 5.00 {w} 0.01 12.50")
    say("otherdev 1.00 999.00 0.00 0.00 0.10 100.00 5.00 999.00 0.01 1.00")
    say("")
'''

# Takes fio's command line and variables, runs until SIGTERM, and writes
# fio's JSON with a count of writes at the set rate times STANDIN_FIO_FACTOR.
FIO = '''
import json, os, signal, sys, time
out = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--output=")][0]
folder, rate = os.environ["E3_FIO_DIR"], float(os.environ["E3_FIO_RATE_IOPS"])
runtime = min(60.0, float(os.environ["E3_FIO_RUNTIME_S"]))
with open(os.path.join(os.path.dirname(out), "standin-fio.json"), "w") as f:
    json.dump({"argv": sys.argv[1:], "dir": folder, "rate": rate,
               "runtime": float(os.environ["E3_FIO_RUNTIME_S"]), "pid": os.getpid()}, f)
data = os.path.join(folder, "c2-sync-writes.0.0")
open(data, "wb").close()
stop = []
signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
t0 = time.monotonic()
while not stop and time.monotonic() - t0 < runtime:
    time.sleep(0.02)
elapsed = time.monotonic() - t0
n = int(rate * elapsed * float(os.environ.get("STANDIN_FIO_FACTOR", "1")))
os.unlink(data)
with open(out, "w") as f:
    f.write("fio: terminating on signal 15\\n")
    json.dump({"jobs": [{"jobname": "c2-sync-writes", "sync": {"total_ios": n}, "job options": {"directory": folder},
                         "write": {"io_bytes": n * 131072, "runtime": int(elapsed * 1000), "total_ios": n}}]}, f)
'''

# The command beside the load: <seconds> <exit code> <gate file or ""> [words], then the
# options of a density run, which it does not read. Words: freezes, kill-load,
# ignore-term, helper. Its own notes go to the raw folder.
COMMAND = '''
import json, os, signal, subprocess, sys, time
sys.path.insert(0, os.getcwd())
from copack_agents.io_gate import GateReader
cell = os.environ["E3_CELL_DIR"]
raw = os.path.join(os.environ["COPACK_RAW_DIR"], "e3", os.environ["E3_CELL"] + "-run" + os.environ["E3_RUN"])
ready = os.path.join(raw, "load.ready")
note = {"pid": os.getpid(), "cell": os.environ["E3_CELL"], "run": os.environ["E3_RUN"],
        "load_ready_at_start": os.path.exists(ready), "gate": []}
def save():
    with open(os.path.join(raw, "command-note.json.tmp"), "w") as f:
        json.dump(note, f)
    os.replace(os.path.join(raw, "command-note.json.tmp"), os.path.join(raw, "command-note.json"))
seconds, code = float(sys.argv[1]), int(sys.argv[2])
words = sys.argv[4:]
if "ignore-term" in words:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if "helper" in words:
    # A helper in the command's own process group, as the helpers of a density run are.
    helper = ("import signal, sys, time\\n"
              "signal.signal(signal.SIGTERM, lambda *_: (open(sys.argv[1], 'w').close(), sys.exit(0)))\\n"
              "time.sleep(8)\\n")
    note["helper_pid"] = subprocess.Popen([sys.executable, "-c", helper, os.path.join(raw, "helper-got-term")]).pid
save()
if "freezes" in words:
    folder = os.path.join(cell, "runs", "DRY")
    os.makedirs(folder)
    with open(os.path.join(folder, "density-freezes.jsonl"), "w") as f:
        for seq, committed in ((1, True), (2, False), (3, True)):
            f.write(json.dumps({"schema": "copack-density-freezes/1", "seq": seq, "committed": committed}) + "\\n")
        f.write(json.dumps({"schema": "copack-density-freezes/2", "seq": 4, "committed": False}) + "\\n")
if "kill-load" in words:
    time.sleep(1.0)
    os.kill(int(open(ready).read()), signal.SIGKILL)
view = GateReader(sys.argv[3]) if sys.argv[3] else None
end = time.monotonic() + seconds
while time.monotonic() < end:
    if view is not None:
        note["gate"].append(view.stats()["active_kv_reads"])
    time.sleep(0.01)
save()
sys.exit(code)
'''


def load_runner() -> Any:
    spec = importlib.util.spec_from_file_location("e3_run_cell", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_gone(pid: int, seconds: float = 30.0) -> bool:
    """True when the process has gone. A child of another process can stay for a moment as a zombie."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            if not alive(pid) or Path(f"/proc/{pid}/stat").read_text().split(") ")[-1][0] == "Z":
                return True
        except OSError:
            return True
        time.sleep(0.05)
    return False


def keys_of(obj: Any) -> list[str]:
    if isinstance(obj, dict):
        return [*obj, *(k for v in obj.values() for k in keys_of(v))]
    if isinstance(obj, list):
        return [k for v in obj for k in keys_of(v)]
    return []


class RunnerCase(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.tmp = Path(self.td.name)
        self.rc = load_runner()
        self.out = self.tmp / "out"
        self.raw = self.tmp / "raw"
        self.drive = self.tmp / "drive"
        self.gate = self.tmp / "gate.shm"
        self.iostat_pid = self.tmp / "iostat.pid"
        self.iostat = self.script("iostat", IOSTAT)
        self.fio = self.script("fio", FIO)
        self.command = self.tmp / "command.py"
        self.command.write_text(COMMAND, encoding="utf-8")
        self.trace = self.tmp / "trace.jsonl"
        self.write_trace(ttft_ms=30.0)
        # The drive of the scratch folder, as the runner finds it ("" on a file system with no drive).
        self.device = Path(self.rc.device_of(self.tmp)).name

    def script(self, name: str, text: str) -> Path:
        """A stand-in command. It is found by its path and can be run."""
        path = self.tmp / "bin" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"#!{sys.executable}\n{text}", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        self.assertTrue(os.access(path, os.X_OK))
        return path

    def write_trace(self, ttft_ms: float) -> None:
        # Two requests a second, one 14 MiB block each: a light load for any disk.
        lines = [{"schema": kr.TRACE_SCHEMA, "period_s": 1.0}]
        lines += [{"t_s": t, "ttft_ms": ttft_ms, "read_blocks": 1} for t in (0.0, 0.5)]
        self.trace.write_text("".join(json.dumps(obj) + "\n" for obj in lines), encoding="utf-8")

    def density_options(self, cell: str, plan: Path | None = None) -> list[str]:
        """The options that the cell's density run has, by the plan."""
        doc = json.loads((plan or REPO / "scripts" / "e3" / "cells.json").read_text(encoding="utf-8"))
        if cell not in doc["cells"]:
            return []
        options = ["--modes", doc["density"]["mode"], "--max-vms", str(doc["density"]["max_vms"])]
        if doc["cells"][cell].get("merge_gate_budget_ms"):
            options += ["--merge-gate-budget-ms", f"{doc['cells'][cell]['merge_gate_budget_ms']:g}"]
        if "touch" in doc["cells"][cell]:
            options += ["--touch", doc["cells"][cell]["touch"]]
        return options

    def argv(self, cell: str, *command: str, plan: Path | None = None, own_options: bool = True,
             **changes: str) -> list[str]:
        options = self.density_options(cell, plan) if own_options and command else []
        args = {"--cell": cell, "--out-dir": str(self.out), "--load-dir": str(self.drive),
                "--device": self.device or "nvme9n1", "--gate-path": str(self.gate), "--iostat": str(self.iostat),
                "--fio": str(self.fio), "--trace": str(self.trace), "--stop-grace-s": "20",
                "--gate-watch-s": "0.2", "--iostat-first-s": "120", "--load-ready-s": "300"}
        if plan:
            args["--plan"] = str(plan)
        args.update({"--" + k.replace("_", "-"): v for k, v in changes.items()})
        return [sys.executable, str(RUNNER), *(w for pair in args.items() for w in pair), "--", *command, *options]

    def env(self, **more: str) -> dict[str, str]:
        return {**os.environ, "STANDIN_R_MIB": "400.00", "STANDIN_W_MIB": "400.00", "COPACK_RAW_DIR": str(self.raw),
                "STANDIN_IOSTAT_PID": str(self.iostat_pid), **more}

    def run_cell(self, cell: str, *command: str, plan: Path | None = None, own_options: bool = True,
                 env: dict[str, str] | None = None, **changes: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(self.argv(cell, *command, plan=plan, own_options=own_options, **changes), cwd=REPO,
                              env=self.env(**(env or {})), capture_output=True, text=True, timeout=600)

    def beside(self, seconds: float, code: int = 0, *words: str, gate: bool = True) -> list[str]:
        return [sys.executable, str(self.command), str(seconds), str(code), str(self.gate) if gate else "", *words]

    def cell_dir(self, cell: str) -> Path:
        return self.out / f"{cell}-run1"

    def raw_dir(self, cell: str) -> Path:
        return self.raw / "e3" / f"{cell}-run1"

    def cell_file(self, cell: str) -> dict[str, Any]:
        return json.loads((self.cell_dir(cell) / "cell.json").read_text(encoding="utf-8"))

    def note(self, cell: str) -> dict[str, Any]:
        return json.loads((self.raw_dir(cell) / "command-note.json").read_text(encoding="utf-8"))

    def reader_pid(self, cell: str) -> int:
        return int((self.raw_dir(cell) / "load.ready").read_text(encoding="utf-8"))

    def gate_count(self) -> int:
        view = GateReader(self.gate)
        try:
            return view.stats()["active_kv_reads"]
        finally:
            view.close()

    def plan_with(self, cell: str, **changes: Any) -> Path:
        plan = json.loads((REPO / "scripts" / "e3" / "cells.json").read_text(encoding="utf-8"))
        plan["cells"][cell].update(changes)
        path = self.tmp / "plan.json"
        path.write_text(json.dumps(plan), encoding="utf-8")
        return path

    def need_drive(self) -> None:
        """A cell with a load needs a file system on a drive, with O_DIRECT."""
        if not self.device:
            self.skipTest("the scratch file system has no block device")
        try:
            os.close(os.open(self.tmp / "probe", os.O_RDWR | os.O_CREAT | os.O_DIRECT, 0o600))
        except OSError:
            self.skipTest("the scratch file system gives no O_DIRECT")


class NoLoadTest(RunnerCase):
    def test_a_cell_with_no_load_runs_the_command_keeps_the_logs_and_stops_iostat(self) -> None:
        done = self.run_cell("C0", *self.beside(1.5, 0, "freezes"))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("CELL C0 run 1: counts=True", done.stdout)
        cell = self.cell_file("C0")
        self.assertEqual((cell["counts"], cell["counts_why"], cell["command_rc"]),
                         (True, "no load in this cell; the command ended with 0", 0))
        self.assertEqual((cell["load"]["kind"], cell["load"]["ended"]), ("none", ""))
        # The gate was made with no holder before the command, and nothing held it.
        self.assertEqual((cell["gate_before"]["magic_ok"], cell["gate_before"]["active_kv_reads"]), (1, 0))
        note = self.note("C0")
        self.assertEqual((note["cell"], note["run"], set(note["gate"])), ("C0", "1", {0}))
        # iostat of the drive, with this script's clock and no host name. It is stopped at the end.
        log = (self.cell_dir("C0") / "iostat.log").read_text(encoding="utf-8")
        self.assertNotIn("made-up-host", log)
        self.assertGreaterEqual(log.count("# mono_ms="), 2)
        self.assertGreaterEqual(cell["iostat"]["seconds"], 2)
        self.assertEqual(cell["iostat"]["read_mib_per_s"]["max"], 400.0)  # the row of the other device is not taken
        self.assertTrue(wait_gone(int(self.iostat_pid.read_text())), "iostat was left running")
        # The freeze entries that the command left are counted, and a line of another schema is said.
        self.assertEqual(cell["freezes"], {"files": ["runs/DRY/density-freezes.jsonl"], "entries": 3,
                                           "not_committed": 1, "other_schema_lines": 1})
        self.assertLess(cell["start_mono_ms"], cell["command_end_mono_ms"])
        self.assertEqual((cell["merge_gate_budget_ms"], cell["command_stop_mono_ms"]), (250.0, 0))
        # The run folder holds the checked files only. The outputs are in the raw folder.
        self.assertEqual(sorted(p.name for p in self.cell_dir("C0").iterdir()), ["cell.json", "iostat.log", "runs"])
        self.assertTrue((self.raw_dir("C0") / "command.log").exists())

    def test_an_idle_run_whose_command_failed_does_not_count(self) -> None:
        done = self.run_cell("C0", *self.beside(1.0, 7))
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        cell = self.cell_file("C0")
        self.assertEqual((cell["counts"], cell["command_rc"]), (False, 7))
        self.assertIn("the command ended with code 7", cell["counts_why"])

    def test_a_count_that_an_earlier_crash_left_on_the_gate_is_taken_off_at_the_start(self) -> None:
        gate = NVMeIOGate(self.gate, create=True)
        gate.enter_kv_read()  # a holder that died: the count stays and nothing moves
        gate.close()
        self.assertEqual(self.gate_count(), 1)
        done = self.run_cell("C0", *self.beside(1.0))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.cell_file("C0")["gate_before"]["active_kv_reads"], 0)
        self.assertEqual(set(self.note("C0")["gate"]), {0})

    def test_the_cell_does_not_start_while_a_holder_still_enters_the_gate(self) -> None:
        gate = NVMeIOGate(self.gate, create=True)
        self.addCleanup(gate.close)
        stop = threading.Event()

        def hold() -> None:  # a reader of an earlier cell that nobody stopped
            while not stop.wait(0.02):
                if gate.enter_kv_read() > 1:
                    gate.exit_kv_read()

        holder = threading.Thread(target=hold)
        holder.start()
        try:
            done = self.run_cell("C0", *self.beside(1.0), gate_watch_s="5")
        finally:
            stop.set()
            holder.join()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("REFUSED: a holder still enters the gate", done.stdout)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.gate_count(), 1)  # the runner did not set it back under the holder

    def test_a_device_name_with_its_folder_is_taken(self) -> None:
        done = self.run_cell("C0", *self.beside(1.0), device="/dev/" + (self.device or "nvme9n1"))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        cell = self.cell_file("C0")
        self.assertEqual(cell["iostat"]["device"], self.device or "nvme9n1")
        self.assertGreaterEqual(cell["iostat"]["seconds"], 1)

    def test_with_no_report_of_iostat_the_cell_does_not_start(self) -> None:
        done = self.run_cell("C0", *self.beside(30.0), env={"STANDIN_IOSTAT_SILENT": "1"}, iostat_first_s="1")
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        cell = self.cell_file("C0")
        self.assertEqual((cell["counts"], cell["command_rc"]), (False, None))
        self.assertIn("iostat gave no report", cell["error"])
        self.assertFalse((self.raw_dir("C0") / "command-note.json").exists())  # the command never ran
        self.assertTrue(wait_gone(int(self.iostat_pid.read_text())))

    def test_an_error_text_with_a_path_is_in_the_cells_file_without_the_path(self) -> None:
        # A command that cannot be started: the error names its path.
        done = self.run_cell("C0", str(self.tmp / "no-such-program"))
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        cell = self.cell_file("C0")
        self.assertIn("FileNotFoundError", cell["error"])
        self.assertIn("<path>", cell["error"])
        self.assertEqual(cell["counts_why"], cell["error"])
        self.assertNotIn(str(self.tmp), (self.cell_dir("C0") / "cell.json").read_text(encoding="utf-8"))
        leak_check.check_tree(cell)

    def test_a_line_of_iostat_that_the_leak_rule_refuses_is_left_out_of_the_log(self) -> None:
        note = f"warning: the log is in {self.tmp}"  # a line with a path, as a tool can print one
        done = self.run_cell("C0", *self.beside(1.5), env={"STANDIN_EXTRA_LINE": note})
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        log = (self.cell_dir("C0") / "iostat.log").read_text(encoding="utf-8")
        self.assertNotIn(str(self.tmp), log)
        self.assertNotIn("warning", log)
        self.assertGreaterEqual(log.count("# a line was left out by the leak rule"), 1)
        patterns = leak_check.load_leak_patterns()
        self.assertEqual([line for line in log.splitlines() if leak_check.find_leak(line, patterns)], [])
        self.assertGreaterEqual(self.cell_file("C0")["iostat"]["seconds"], 1)  # the reports are still read

    def test_a_raw_folder_that_an_earlier_try_left_is_not_used_again(self) -> None:
        # The operator moved the run folder of a failed try away. Its raw folder is still there,
        # with a ready mark and a log that are not this run's.
        old = self.raw_dir("C0")
        old.mkdir(parents=True)
        (old / "load.ready").write_text("1\n", encoding="utf-8")
        (old / "load.log").write_text("the earlier try\n", encoding="utf-8")
        done = self.run_cell("C0", *self.beside(1.0))
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("REFUSED: the raw folder of this run exists (C0-run1 below e3): an earlier try left it",
                      done.stdout)
        self.assertFalse(self.out.exists())
        self.assertEqual((old / "load.log").read_text(encoding="utf-8"), "the earlier try\n")

    def test_a_raw_folder_below_the_folder_of_another_run_is_refused(self) -> None:
        done = self.run_cell("C0", *self.beside(1.0))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        before = sorted(p.name for p in self.cell_dir("C0").iterdir())
        done = self.run_cell("C0", *self.beside(1.0), run="2",
                             env={"COPACK_RAW_DIR": str(self.cell_dir("C0") / "keep")})
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("the raw folder lies in the run folder C0-run1", done.stdout)
        self.assertEqual(sorted(p.name for p in self.cell_dir("C0").iterdir()), before)
        self.assertFalse((self.out / "C0-run2").exists())

    def test_an_idle_cell_removes_no_mark_and_no_ring_file_that_it_did_not_make(self) -> None:
        # What a load of an earlier cell left when it and its runner were killed: a mark
        # with the number of a process that is gone, and its ring file.
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        ring = self.drive / "e3-kv" / "kv_odirect_ring.bin"
        ring.parent.mkdir(parents=True)
        ring.write_bytes(b"left")
        mark = self.drive / "e3-load.pid"
        mark.write_text(f"{gone.pid}\n", encoding="utf-8")
        done = self.run_cell("C0", *self.beside(1.0))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)  # the load is gone: the idle run is idle
        self.assertEqual((ring.read_bytes(), mark.read_text(encoding="utf-8")), (b"left", f"{gone.pid}\n"))

    def test_an_idle_run_with_too_few_reports_does_not_count(self) -> None:
        done = self.run_cell("C0", *self.beside(8.0), env={"STANDIN_PERIOD_S": "3"})
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        self.assertRegex(self.cell_file("C0")["counts_why"], r"iostat has [0-9]+ reports for")


class StopTest(RunnerCase):
    def test_a_command_that_ignores_the_stop_is_killed_after_the_grace(self) -> None:
        plan = self.plan_with("C0", time_limit_s=1)
        done = self.run_cell("C0", *self.beside(60.0, 0, "ignore-term"), plan=plan, stop_grace_s="1")
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)  # an idle run that was cut does not count
        cell = self.cell_file("C0")
        self.assertEqual((cell["timed_out"], cell["command_rc"]), (True, -signal.SIGKILL))
        self.assertGreater(cell["command_stop_mono_ms"], cell["start_mono_ms"])
        self.assertTrue(wait_gone(self.note("C0")["pid"]))
        self.assertIn("was cut at the time limit", cell["counts_why"])

    def test_the_stop_at_the_time_limit_goes_to_the_command_itself_and_not_to_its_helpers(self) -> None:
        plan = self.plan_with("C0", time_limit_s=1)
        done = self.run_cell("C0", *self.beside(60.0, 0, "helper"), plan=plan)
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        cell = self.cell_file("C0")
        self.assertEqual((cell["timed_out"], cell["command_rc"]), (True, -signal.SIGTERM))
        # The helper in the command's process group got no signal: the command's own cleanup is in charge.
        self.assertFalse((self.raw_dir("C0") / "helper-got-term").exists())
        self.assertTrue(wait_gone(self.note("C0")["helper_pid"]))  # it ends by itself after 8 s

    def test_two_stop_signals_stop_the_command_and_iostat_and_the_cells_file_is_written(self) -> None:
        proc = subprocess.Popen(self.argv("C0", *self.beside(120.0, 0, "ignore-term"), stop_grace_s="3"), cwd=REPO,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=self.env())
        try:
            note_path = self.raw_dir("C0") / "command-note.json"
            while not note_path.exists():
                self.assertIsNone(proc.poll(), "the runner ended before the command started")
                time.sleep(0.05)
            proc.send_signal(signal.SIGTERM)
            time.sleep(1.0)  # the runner now waits for the command, which ignores its stop
            proc.send_signal(signal.SIGINT)
            out, _ = proc.communicate(timeout=300)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.assertEqual(proc.returncode, 1, out)
        self.assertNotIn("Traceback", out)
        cell = self.cell_file("C0")
        self.assertEqual((cell["stopped_by"], cell["counts"], cell["command_rc"]), ("SIGTERM", False, -signal.SIGKILL))
        self.assertTrue(wait_gone(self.note("C0")["pid"]))
        self.assertTrue(wait_gone(int(self.iostat_pid.read_text())))


class ReaderCellTest(RunnerCase):
    def setUp(self) -> None:
        super().setUp()
        self.need_drive()

    def test_the_load_is_ready_before_the_command_and_is_stopped_at_its_end(self) -> None:
        done = self.run_cell("C3", *self.beside(2.5))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        cell = self.cell_file("C3")
        self.assertTrue(cell["counts"], cell["counts_why"])
        self.assertIn("the load reached its set rate", cell["counts_why"])
        note = self.note("C3")
        self.assertTrue(note["load_ready_at_start"])
        # The reader held the gate at times and left it at times, as the trace says.
        self.assertIn(0, note["gate"])
        self.assertGreater(max(note["gate"]), 0)
        # After the run: no reader, no ring file, no mark of a running load, a free gate.
        self.assertFalse(alive(self.reader_pid("C3")))
        self.assertFalse((self.drive / "e3-kv" / "kv_odirect_ring.bin").exists())
        self.assertFalse((self.drive / "e3-load.pid").exists())
        self.assertEqual(self.gate_count(), 0)
        summary = cell["load"]["summary"]
        self.assertEqual((cell["load"]["ended"], summary["stop_cause"], summary["gate_mode"]),
                         ("stopped", "SIGTERM", "around"))
        self.assertGreaterEqual(summary["requests_done"], 3)
        self.assertEqual(summary["read_mib_done"], summary["requests_done"] * 14.0)
        self.assertEqual(cell["gate_after"]["active_kv_reads"], 0)
        self.assertGreater(cell["gate_after"]["total_kv_reads"], 0)
        self.assertLess(cell["load_ready_mono_ms"], cell["command_end_mono_ms"])

    def test_every_file_of_the_run_folder_passes_the_leak_rule_and_holds_no_path_and_no_stamp_in_ns(self) -> None:
        done = self.run_cell("C3", *self.beside(2.0), "--work-dir", str(self.tmp / "work"),
                             f"--out-csv={self.tmp}/out.csv")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        folder = self.cell_dir("C3")
        self.assertEqual(sorted(p.name for p in folder.iterdir()),
                         ["cell.json", "iostat.log", kr.READS_FILE, kr.SUMMARY_FILE])
        cell = json.loads((folder / "cell.json").read_text(encoding="utf-8"))
        docs = [cell, json.loads((folder / kr.SUMMARY_FILE).read_text(encoding="utf-8"))]
        reads = [json.loads(line) for line in (folder / kr.READS_FILE).read_text(encoding="utf-8").splitlines()]
        patterns = leak_check.load_leak_patterns()
        for doc in (*docs, *reads):
            leak_check.check_tree(doc, patterns)  # raises on a value that the rule refuses
        log = (folder / "iostat.log").read_text(encoding="utf-8")
        for line in log.splitlines():
            self.assertIsNone(leak_check.find_leak(line, patterns), line)
        # The command is kept as its option names and its plan values. A path value is replaced.
        words = cell["command"]
        self.assertEqual(words[0], "<path>")  # the path of the program
        self.assertEqual(words[words.index("--work-dir") + 1], "<path>")
        self.assertIn("--out-csv=<path>", words)
        self.assertEqual(words[words.index("--max-vms") + 1], "384")
        self.assertEqual(words[words.index("--merge-gate-budget-ms") + 1], "250")
        text = (folder / "cell.json").read_text(encoding="utf-8") + (folder / kr.SUMMARY_FILE).read_text(encoding="utf-8")
        self.assertNotIn(str(self.tmp), text)
        found = [k for doc in (*docs, *reads) for k in keys_of(doc)]
        self.assertNotIn("gate_path", found)
        self.assertEqual([k for k in found if k.endswith("_ns")], [])
        self.assertNotIn("_ns", log)
        stamps = {k for k in found if k.endswith("_mono_ms")}
        self.assertGreaterEqual(stamps, {"start_mono_ms", "end_mono_ms", "load_ready_mono_ms", "command_end_mono_ms",
                                         "command_stop_mono_ms", "stop_mono_ms", "last_kv_mono_ms", "due_mono_ms",
                                         "gate_enter_mono_ms", "read_end_mono_ms", "gate_exit_mono_ms"})
        # Every stamp is a number of ms with at most 6 decimal places, on one clock.
        rows = self.rc.parse_iostat(log, self.device)
        for value in [cell["start_mono_ms"], cell["end_mono_ms"], *(r["mono_ms"] for r in rows),
                      *(line["gate_enter_mono_ms"] for line in reads)]:
            self.assertEqual(round(value, 6), value)
            self.assertLessEqual(cell["start_mono_ms"], value)
            self.assertLessEqual(value, cell["end_mono_ms"])

    def test_the_load_is_stopped_when_the_command_fails(self) -> None:
        done = self.run_cell("C1", *self.beside(1.5, 7, gate=False))
        self.assertEqual(done.returncode, 7, done.stdout + done.stderr)
        cell = self.cell_file("C1")
        self.assertEqual((cell["command_rc"], cell["load"]["ended"]), (7, "stopped"))
        self.assertFalse(alive(self.reader_pid("C1")))
        # C1: the reads ran and the gate was never entered.
        self.assertEqual((cell["load"]["summary"]["gate_mode"], cell["gate_after"]["total_kv_reads"]), ("none", 0))
        self.assertGreater(cell["load"]["summary"]["requests_done"], 0)

    def test_a_cell_with_a_time_limit_stops_the_command_and_then_the_load(self) -> None:
        plan = self.plan_with("C4", time_limit_s=2)
        done = self.run_cell("C4", *self.beside(60.0), plan=plan)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("stopped at the time limit", done.stdout)
        cell = self.cell_file("C4")
        self.assertEqual((cell["timed_out"], cell["command_rc"], cell["load"]["ended"]),
                         (True, -signal.SIGTERM, "stopped"))
        self.assertTrue(cell["counts"], cell["counts_why"])
        self.assertGreater(cell["command_stop_mono_ms"], cell["load_ready_mono_ms"])
        self.assertFalse(alive(self.note("C4")["pid"]))
        self.assertFalse(alive(self.reader_pid("C4")))
        self.assertEqual(self.gate_count(), 0)

    def test_the_gate_is_held_all_the_time_in_the_cell_that_says_so(self) -> None:
        done = self.run_cell("C4-coded", *self.beside(1.5))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        samples = self.note("C4-coded")["gate"]
        self.assertGreater(len(samples), 5)
        self.assertTrue(all(count >= 1 for count in samples), samples)
        self.assertEqual(self.gate_count(), 0)

    def test_a_stop_signal_to_the_runner_stops_the_command_and_the_load(self) -> None:
        proc = subprocess.Popen(self.argv("C3", *self.beside(120.0)), cwd=REPO, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, env=self.env())
        try:
            note_path = self.raw_dir("C3") / "command-note.json"
            while not note_path.exists():
                self.assertIsNone(proc.poll(), "the runner ended before the command started")
                time.sleep(0.05)
            pids = [self.note("C3")["pid"], self.reader_pid("C3")]
            self.assertTrue(all(alive(pid) for pid in pids))
            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=300)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.assertEqual(proc.returncode, 1, out)
        self.assertTrue(all(wait_gone(pid) for pid in pids))
        cell = self.cell_file("C3")
        self.assertEqual((cell["stopped_by"], cell["counts"], cell["load"]["ended"]), ("SIGTERM", False, "stopped"))
        self.assertEqual(self.gate_count(), 0)

    def test_when_the_load_dies_the_command_is_ended_and_what_the_load_left_is_removed(self) -> None:
        self.write_trace(ttft_ms=30_000.0)  # every request holds the gate for a long time
        done = self.run_cell("C3", *self.beside(120.0, 0, "kill-load"))
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        cell = self.cell_file("C3")
        self.assertFalse(cell["counts"])
        self.assertIn("ended early with code -9", cell["counts_why"])
        # The command was not left to run its 120 s beside a dead load.
        self.assertEqual((cell["load_died"], cell["command_rc"]), (True, -signal.SIGTERM))
        self.assertLess(cell["wall_s"], 100.0)
        self.assertGreater(cell["gate_after"]["active_kv_reads"], 0)  # what the dead reader left
        self.assertTrue(cell["gate_left_held"])
        self.assertEqual(self.gate_count(), 0)  # the next cell meets a free gate
        self.assertFalse((self.drive / "e3-kv" / "kv_odirect_ring.bin").exists())
        self.assertFalse((self.drive / "e3-load.pid").exists())

    def test_reads_that_iostat_does_not_show_do_not_count(self) -> None:
        done = self.run_cell("C3", *self.beside(2.0), env={"STANDIN_R_MIB": "0.00"})
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        cell = self.cell_file("C3")
        self.assertTrue(cell["load"]["summary"]["rate_reached"], cell["load"]["summary"]["rate_why"])
        self.assertFalse(cell["counts"])
        self.assertIn("iostat shows 0 MiB read", cell["counts_why"])

    def test_a_load_folder_on_another_drive_and_a_load_of_an_earlier_cell_are_refused(self) -> None:
        done = self.run_cell("C3", *self.beside(1.0), device="nvme99n9")
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn(f"--load-dir is not on the drive nvme99n9: its block device is {self.device}", done.stdout)
        # A process that looks like a reader of an earlier cell, with its mark in the load folder.
        left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "benchmarks.e3_kv_reader"])
        self.addCleanup(left.wait)
        self.addCleanup(left.kill)
        self.drive.mkdir()
        (self.drive / "e3-load.pid").write_text(f"{left.pid}\n", encoding="utf-8")
        done = self.run_cell("C3", *self.beside(1.0))
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn(f"a load of an earlier cell still runs (process {left.pid})", done.stdout)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.gate.exists())


class LeftBehindTest(RunnerCase):
    """A runner that ended with no cleanup (SIGKILL, out of memory) leaves its load
    running. The next cell must not start beside it, also a cell with no load, and
    must not take away the load's mark, which guards the cell after it."""

    def setUp(self) -> None:
        super().setUp()
        self.need_drive()

    def end_own(self, pid: int) -> None:
        """End a process that this test started: its command line names the test's own folder."""
        try:
            words = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
        except OSError:
            return
        if str(self.tmp) in words:
            os.kill(pid, signal.SIGKILL)

    def leave_a_reader(self, cell: str) -> int:
        """Start the cell's runner, kill the runner alone, and return the reader's process id."""
        runner = subprocess.Popen(self.argv(cell, *self.beside(300.0)), cwd=REPO, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, env=self.env())
        self.addCleanup(runner.wait)
        self.addCleanup(runner.kill)
        note_path = self.raw_dir(cell) / "command-note.json"
        while not note_path.exists():
            self.assertIsNone(runner.poll(), "the runner ended before the command started")
            time.sleep(0.05)
        reader = self.reader_pid(cell)
        for pid in (reader, self.note(cell)["pid"], int(self.iostat_pid.read_text())):
            self.addCleanup(self.end_own, pid)
        runner.kill()
        runner.wait()
        self.assertTrue(alive(reader))
        return reader

    def test_an_idle_cell_does_not_start_beside_a_reader_that_does_not_use_the_gate(self) -> None:
        reader = self.leave_a_reader("C1")  # gate none: the watch of the gate cannot see it
        mark = self.drive / "e3-load.pid"
        ring = self.drive / "e3-kv" / "kv_odirect_ring.bin"
        self.assertEqual(int(mark.read_text(encoding="utf-8")), reader)
        done = self.run_cell("C0", *self.beside(1.0))
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn(f"REFUSED: a load of an earlier cell still runs (process {reader})", done.stdout)
        self.assertFalse(self.cell_dir("C0").exists())
        # The mark and the ring file are still there, so the reader cell after it is refused too.
        self.assertTrue(mark.exists() and ring.exists() and alive(reader))
        done = self.run_cell("C3", *self.beside(1.0))
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("a load of an earlier cell still runs", done.stdout)

    def test_an_idle_cell_does_not_start_or_set_the_gate_free_under_a_holder_with_long_gaps(self) -> None:
        # One request each 700 s that holds the gate for 600 s: its entries are much further
        # apart than the runner's watch of the gate, and the hold outlasts this test on any host.
        lines = [{"schema": kr.TRACE_SCHEMA, "period_s": 700.0}, {"t_s": 0.0, "ttft_ms": 600000.0, "read_blocks": 1}]
        self.trace.write_text("".join(json.dumps(obj) + "\n" for obj in lines), encoding="utf-8")
        reader = self.leave_a_reader("C3")
        while self.gate_count() < 1:
            self.assertTrue(alive(reader))
            time.sleep(0.01)
        done = self.run_cell("C0", *self.beside(1.0))
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn(f"a load of an earlier cell still runs (process {reader})", done.stdout)
        self.assertFalse(self.cell_dir("C0").exists())
        self.assertGreaterEqual(self.gate_count(), 1)  # the gate was not set free under the living holder
        self.assertTrue(alive(reader))


class FioCellTest(RunnerCase):
    def setUp(self) -> None:
        super().setUp()
        if not self.device:
            self.skipTest("the scratch file system has no block device")

    def test_fio_gets_the_job_file_and_its_variables_and_is_stopped_at_the_end(self) -> None:
        done = self.run_cell("C2", *self.beside(1.5))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        cell = self.cell_file("C2")
        self.assertTrue(cell["counts"], cell["counts_why"])
        seen = json.loads((self.raw_dir("C2") / "standin-fio.json").read_text(encoding="utf-8"))
        self.assertEqual(seen["argv"][0], str(REPO / "scripts" / "e3" / "c2_sync_writes.fio"))
        self.assertEqual((seen["dir"], seen["rate"]), (str(self.drive / "e3-fio"), 200.0))
        self.assertGreater(seen["runtime"], 1800)  # fio's own end is after the cell's time limit
        self.assertFalse(alive(seen["pid"]))
        summary = cell["load"]["summary"]
        self.assertEqual((cell["load"]["ended"], summary["set_iops"], summary["rate_reached"]), ("stopped", 200.0, True))
        self.assertAlmostEqual(summary["got_iops"], 200.0, delta=5.0)
        self.assertEqual(summary["syncs"], summary["writes"])
        self.assertEqual(set(self.note("C2")["gate"]), {0})
        # fio's own file names its folder: it is in the raw folder, and the run folder has the runner's fields only.
        self.assertTrue((self.raw_dir("C2") / "fio.json").exists())
        self.assertEqual(sorted(p.name for p in self.cell_dir("C2").iterdir()), ["cell.json", "iostat.log"])
        self.assertNotIn(str(self.tmp), (self.cell_dir("C2") / "cell.json").read_text(encoding="utf-8"))
        leak_check.check_tree(cell)

    def test_fio_below_its_set_rate_does_not_count(self) -> None:
        done = self.run_cell("C2", *self.beside(1.0), env={"STANDIN_FIO_FACTOR": "0.5"})
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        cell = self.cell_file("C2")
        self.assertFalse(cell["counts"])
        self.assertIn("did not reach its set rate", cell["counts_why"])

    def test_the_job_file_writes_with_a_sync_after_each_write_and_takes_three_variables(self) -> None:
        text = (REPO / "scripts" / "e3" / "c2_sync_writes.fio").read_text(encoding="utf-8")
        job = "\n".join(line for line in text.splitlines() if not line.startswith(";"))
        self.assertEqual(sorted(set(re.findall(r"\$\{(\w+)\}", job))),
                         ["E3_FIO_DIR", "E3_FIO_RATE_IOPS", "E3_FIO_RUNTIME_S"])
        for line in ("fdatasync=1", "rw=randwrite", "bs=128k", "direct=0", "time_based=1",
                     "directory=${E3_FIO_DIR}", "rate_iops=${E3_FIO_RATE_IOPS}"):
            self.assertIn(line, job.splitlines())


class RefusalTest(RunnerCase):
    def refused(self, done: subprocess.CompletedProcess[str], reason: str) -> None:
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertIn("REFUSED", done.stdout)
        self.assertIn(reason, done.stdout)
        self.assertIn("nothing was started", done.stdout)

    def test_nothing_starts_without_iostat_a_command_a_known_cell_or_a_new_folder(self) -> None:
        self.refused(self.run_cell("C0", "true", iostat=str(self.tmp / "no-such-iostat")), "needs iostat")
        self.refused(self.run_cell("C0"), "no command")
        done = self.run_cell("C5", "true")
        self.assertEqual(done.returncode, 2)
        self.assertIn("no cell C5", done.stdout)
        # A command that is not the cell's density run: before anything else is looked at.
        self.refused(self.run_cell("C3", "true", own_options=False, iostat=str(self.tmp / "no-such-iostat")),
                     "the cell runs with --modes loss_kill_first; the command has no such option")
        self.refused(self.run_cell("C4-coded", "true", "--modes", "loss_kill_first", "--max-vms", "384",
                                   "--merge-gate-budget-ms", "250", own_options=False),
                     "the cell runs with --merge-gate-budget-ms 0; the command has 250")
        # The raw folder may not lie in the folder of a run, this one or another.
        self.refused(self.run_cell("C0", "true", env={"COPACK_RAW_DIR": str(self.out / "C0-run1" / "raw")}),
                     "the raw folder lies in the run folder C0-run1")
        self.refused(self.run_cell("C0", "true", env={"COPACK_RAW_DIR": str(self.out / "C3-coded-run2" / "keep")}),
                     "the raw folder lies in the run folder C3-coded-run2")
        # Every cell needs the load folder, also one with no load.
        self.refused(self.run_cell("C0", "true", load_dir=""), "every cell needs --load-dir")
        self.assertFalse(self.out.exists())
        self.assertFalse(self.gate.exists())
        self.cell_dir("C0").mkdir(parents=True)
        self.refused(self.run_cell("C0", "true"), "never written over")

    def test_a_trace_that_cannot_be_used_is_refused(self) -> None:
        if not self.device:
            self.skipTest("the scratch file system has no block device")
        self.trace.write_text("{}\n", encoding="utf-8")
        self.refused(self.run_cell("C3", "true"), "the trace cannot be used")
        self.assertFalse(self.out.exists())


class PiecesTest(unittest.TestCase):
    """The parts that read the tools' output, and the plan file."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rc = load_runner()

    def test_iostat_rows_are_read_by_the_names_of_their_columns(self) -> None:
        text = (
            "# mono_ms=123456.789012\n"
            "Device            r/s     rMB/s   w/s     wMB/s  aqu-sz  %util\n"
            "nvme1n1         10.00    100.50  5.00     20.25    0.10  50.00\n"
            "nvme2n1          1.00      9.00  1.00      9.00    0.10   1.00\n"
            "\n"
            "# mono_ms=999999.999999\n"
            "Device:         rrqm/s   r/s    rkB/s    wkB/s  %util\n"
            "nvme1n1           0.00  1.00  2048.00  1024.00  70.00\n"
            "nvme1n1 with a line that is not a report\n"
        )
        rows = self.rc.parse_iostat(text, "nvme1n1")
        # The stamps of the reports give back the 12-digit ns values that they were made from.
        self.assertEqual([(kr.mono_ns(r["mono_ms"]), r["%util"]) for r in rows],
                         [(123_456_789_012, 50.0), (999_999_999_999, 70.0)])
        summary = self.rc.iostat_summary(rows, "nvme1n1")
        self.assertEqual((summary["seconds"], summary["read_mib"], summary["write_mib"]), (2, 102.5, 21.2))
        self.assertEqual(summary["util_pct"], {"mean": 60.0, "p95": 70.0, "max": 70.0})
        self.assertEqual(self.rc.iostat_summary([], "nvme1n1")["read_mib_per_s"]["mean"], None)

    def test_the_verdict_names_what_is_missing(self) -> None:
        drive = {"seconds": 100, "read_mib": 5000.0, "write_mib": 5000.0}
        good = {"rate_reached": True, "rate_why": "", "direct_io": True, "read_mib_done": 4000.0}
        judge = self.rc.judge
        self.assertEqual(judge("none", {}, drive, 100.0), (True, "no load in this cell; the command ended with 0"))
        self.assertIn("ended with code 1", judge("none", {}, drive, 100.0, command_rc=1)[1])
        self.assertIn("cut at the time limit", judge("none", {}, drive, 100.0, command_rc=-15, timed_out=True)[1])
        self.assertEqual(judge("none", {}, {**drive, "seconds": 0}, 100.0), (False, "iostat has 0 reports for 100 s"))
        self.assertTrue(judge("kv_reader", {"ended": "stopped", "summary": good}, drive, 100.0)[0])
        # A cell with a load counts by its load, also when its command was cut at the time limit.
        self.assertTrue(judge("kv_reader", {"ended": "stopped", "summary": good}, drive, 100.0, -15, True)[0])
        for load, why in (
            ({"ended": "", "summary": good}, "not started"),
            ({"ended": "stopped", "summary": None}, "no summary"),
            ({"ended": "stopped", "summary": {"leak_rule": "refused"}}, "no summary"),
            ({"ended": "stopped", "summary": {**good, "rate_reached": False, "rate_why": "too slow"}}, "too slow"),
            ({"ended": "stopped", "summary": {**good, "direct_io": False}}, "page cache"),
            ({"ended": "stopped", "summary": {**good, "read_mib_done": 6000.0}}, "iostat shows 5000 MiB read"),
            # A summary with the count under another key (an older reader's bytes) is no summary.
            ({"ended": "stopped", "summary": {"rate_reached": True, "direct_io": True, "bytes_done": 1}}, "no summary"),
        ):
            self.assertEqual(judge("kv_reader", load, drive, 100.0)[0], False)
            self.assertIn(why, judge("kv_reader", load, drive, 100.0)[1])
        few = judge("kv_reader", {"ended": "stopped", "summary": good}, {**drive, "seconds": 50}, 100.0)
        self.assertEqual(few, (False, "iostat has 50 reports for 100 s"))

    def test_a_readers_count_of_12_digits_in_bytes_passes_the_cells_check_and_the_verdict(self) -> None:
        # 515,800,000,000 bytes: 30 minutes at the plan's rate. On disk it is 491,905.212 MiB.
        count = kr.mib(515_800_000_000)
        self.assertEqual(count, 491905.212)
        summary = {"rate_reached": True, "rate_why": "", "direct_io": True, "read_mib_done": count,
                   "read_mib_due": count}
        cell = {"load": {"kind": "kv_reader", "ended": "stopped", "summary": summary}}
        self.assertIs(kr.checked(cell, leak_check.load_leak_patterns(), "cell.json"), cell)
        drive = {"seconds": 1800, "read_mib": 500000.0, "write_mib": 0.0}
        self.assertEqual(self.rc.judge("kv_reader", cell["load"], drive, 1800.0),
                         (True, "the load reached its set rate; iostat shows 500000 MiB read, the load counts 491905 MiB"))

    def test_the_plan_has_its_fixed_cells(self) -> None:
        plan = self.rc.load_plan(REPO / "scripts" / "e3" / "cells.json")
        cells = plan["cells"]
        self.assertEqual(
            {name: (c["load"], c.get("gate_mode", ""), c["runs"], c["merge_gate_budget_ms"]) for name, c in cells.items()},
            {
                "C0": ("none", "", 3, 250), "C1": ("kv_reader", "none", 1, 250), "C2": ("fio", "", 3, 250),
                # C3: three runs with the budget and one as coded. C4: one of each.
                "C3": ("kv_reader", "around", 3, 250), "C3-coded": ("kv_reader", "around", 1, 0),
                "C4": ("kv_reader", "always", 1, 250), "C4-coded": ("kv_reader", "always", 1, 0),
                "C0-dense": ("none", "", 1, 250),
            })
        self.assertEqual((cells["C4"]["time_limit_s"], cells["C4-coded"]["time_limit_s"]), (360, 360))
        # The one-piece run of C0 is optional, and the first cell to cut.
        optional = {name for name, c in cells.items() if c.get("optional")}
        self.assertEqual(optional, {"C0-dense"})
        self.assertEqual((cells["C0-dense"]["touch"], cells["C0-dense"]["cut"]), ("dense", "the first cell to cut"))
        self.assertEqual(sum(c["runs"] for name, c in cells.items() if name not in optional), 13)
        self.assertTrue((REPO / "scripts" / "e3" / cells["C2"]["job"]).exists())
        self.assertEqual(plan["density"], {"workload": "calib_c", "mode": "loss_kill_first", "max_vms": 384,
                                           "memory_max_mb": 5120, "touch": "scattered"})

    def test_a_command_that_is_not_the_cells_density_run_is_named(self) -> None:
        plan = self.rc.load_plan(REPO / "scripts" / "e3" / "cells.json")
        cells = plan["cells"]
        run = ("python3", "-m", "benchmarks.density_stress", "--modes", "loss_kill_first", "--max-vms", "384")

        def refusal(cell: str, *more: str, base: tuple[str, ...] = run) -> str:
            return self.rc.command_refusal([*base, *more], cells[cell], plan)

        self.assertEqual(refusal("C3", "--merge-gate-budget-ms", "250"), "")
        self.assertEqual(refusal("C3", "--merge-gate-budget-ms=250", "--touch", "scattered", "--workload", "calib_c",
                                 "--memory-max-mb", "5120"), "")
        self.assertEqual(refusal("C3-coded"), "")  # no option is the helper as coded
        self.assertEqual(refusal("C4-coded", "--merge-gate-budget-ms", "0"), "")
        self.assertEqual(refusal("C0-dense", "--merge-gate-budget-ms", "250", "--touch", "dense"), "")
        budget = ("--merge-gate-budget-ms", "250")
        # The harness's parser takes a shortened option name, so one is refused, whatever its value.
        for more, why in (
            (("--touc", "dense"), "--touc is a shortened name of --touch: write the option's full name"),
            (("--touc=scattered",), "--touc is a shortened name of --touch"),
            (("--memory-max", "4096"), "--memory-max is a shortened name of --memory-max-mb"),
            (("--workl", "py314"), "--workl is a shortened name of --workload"),
            (("--max-vm", "64"), "--max-vm is a shortened name of --max-vms"),
            (("--mode", "V2_uffd_noswap"), "--mode is a shortened name of --modes"),
            (("--merge-gate-budget", "0"), "--merge-gate-budget is a shortened name of --merge-gate-budget-ms"),
        ):
            self.assertIn(why, refusal("C0", *budget, *more))
        # Another option of the harness that only starts like a checked one is not refused.
        self.assertEqual(refusal("C0", *budget, "--memory-high-pct", "0", "--max-vms=384", "--track-dirty", "0"), "")
        for cell, more, why in (
            ("C3", (), "the cell runs with --merge-gate-budget-ms 250; the command has no such option (0)"),
            ("C0", ("--merge-gate-budget-ms", "0"), "the command has 0"),
            ("C4", ("--merge-gate-budget-ms", "100"), "the command has 100"),
            ("C3-coded", budget, "the cell runs with --merge-gate-budget-ms 0"),
            ("C3", ("--merge-gate-budget-ms", "soon"), "the command has soon"),
            ("C0-dense", budget, "the cell runs with --touch dense; the command has no such option (scattered)"),
            ("C0", (*budget, "--touch", "dense"), "the cell runs with --touch scattered; the command has dense"),
            ("C0", (*budget, "--workload", "py314"), "the cell runs with --workload calib_c; the command has py314"),
            ("C0", (*budget, "--memory-max-mb", "4096"), "the cell runs with --memory-max-mb 5120; the command has 4096"),
        ):
            self.assertIn(why, refusal(cell, *more))
        head = run[:3]
        for base, why in (
            (head, "the cell runs with --modes loss_kill_first; the command has no such option"),
            ((*head, "--modes", "V2_uffd_noswap", "--max-vms", "384"), "the command has V2_uffd_noswap"),
            ((*head, "--modes", "loss_kill_first", "V2_uffd_noswap", "--max-vms", "384"), "the command names more"),
            ((*head, "--modes", "loss_kill_first"), "the cell runs with --max-vms 384; the command has no such option"),
            ((*head, "--modes", "loss_kill_first", "--max-vms", "1024"), "the command has 1024"),
        ):
            self.assertIn(why, refusal("C0", *budget, base=base))

    def test_the_command_is_kept_without_its_paths(self) -> None:
        patterns = leak_check.load_leak_patterns()
        work = os.path.join(os.sep, "mnt", "nvme", "work")  # paths of a host, put together here
        words = self.rc.command_for_file(
            [os.path.join(os.sep, "usr", "bin", "python3"), "-m", "benchmarks.density_stress", "--max-vms", "384",
             "--work-dir", work, f"--out-csv={work}.csv", "--touch=dense", "--bin-dir", os.path.join(".", "bin")],
            patterns)
        self.assertEqual(words, ["<path>", "-m", "benchmarks.density_stress", "--max-vms", "384", "--work-dir", "<path>",
                                 "--out-csv=<path>", "--touch=dense", "--bin-dir", "<path>"])
        leak_check.check_tree(words, patterns)

    def test_the_name_of_the_freeze_file_is_the_one_of_the_loss_mode(self) -> None:
        source = (REPO / "benchmarks" / "mode_copack_loss.py").read_text(encoding="utf-8")
        found = re.search(r'^FREEZES_FILE = "([^"]+)"', source, re.M)
        if found is None:
            self.skipTest("benchmarks/mode_copack_loss.py names no FREEZES_FILE in this tree")
        self.assertEqual(self.rc.FREEZES_FILE, found.group(1))


if __name__ == "__main__":
    unittest.main()
