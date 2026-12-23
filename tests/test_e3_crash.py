"""The crash driver of E3 (benchmarks/e3_crash.py) on a stand-in VM.

No KVM is needed. The driver's children run the coordinator's own fork, freeze,
merge and wake paths with the real uffd_daemon and the real merge_diff. In
place of Firecracker they start tests/fake_firecracker_marks.py, whose guest
keeps its mark, its mark file and its written pages in guest memory, so that
what a woken guest says is what the freeze committed and the pager gave back.

The helper's stop before a named step is in csrc/merge_diff.c, and
tests/test_merge_stop.py tests it. Here the hooks P2, PC and P3 run with
tests/e3_standin_helper.py, which follows the stop's interface around the real
helper. One test (test_the_real_helper) runs bin/merge_diff itself: a binary
with the stop must give the trials' outcomes, and one without it void trials.

Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
A missing binary is a failure, not a skip.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import BIN, REPO, SCRATCH, require_binaries, short_link  # noqa: E402

from benchmarks import e3_crash as e3  # noqa: E402
from copack_agents import leak_check  # noqa: E402

TESTS = Path(__file__).resolve().parent
FAKE_VM = f"{sys.executable} {TESTS / 'fake_firecracker_marks.py'} --pages 64"
MARKS = ("--standin-coordinator", str(TESTS / "e3_standin_lost_marks.py"))
# The keys of the rows and the state file without lost_period_marks: a run with the
# option off must give exactly these.
KEYS_MARKS_OFF = {
    "trial": ["boot_id_build", "boot_id_wake", "build_s", "cell", "cell_seq", "cgroup_kill", "checks_failed", "commit",
              "commit_reached", "control", "control_ok", "coordinator", "data_kept", "defect", "disk_gen", "disk_redo",
              "disk_redo_tmp", "effects_ahead", "effects_answered_again", "effects_applied", "effects_doubles",
              "effects_doubles_after_no_answer", "effects_doubles_after_rollback", "effects_doubles_other",
              "effects_no_answer", "effects_requests", "exp", "freeze_rollbacks", "gone_mono_ms", "hook", "hook_line",
              "hook_mono_ms", "interrupt_mono_ms", "interrupt_what", "interrupts", "kind", "leftover_after",
              "leftover_after_names", "leftovers_ended", "leftovers_ended_names", "n_frozen", "n_live", "n_recent",
              "order_ok", "orphan", "outcomes", "patch_sha", "policy", "rebooted", "rollback_wakes", "run_id",
              "schema", "slot_left", "snapshots_adopted", "snapshots_set_aside", "started_utc", "step", "target",
              "target_detail", "target_outcome", "trial", "trial_id", "variant", "void", "void_why", "wake_s",
              "wall_s"],
    "agent": ["agent", "check_ok", "detail", "effect_no_answer", "effect_top", "file_agent", "file_bytes", "file_n",
              "flagged", "mark_committed", "mark_ram", "outcome", "retry_reply", "retry_step", "role", "run_id",
              "schema", "snapshot_gen", "sum", "sum_expected", "trial_id", "var_agent", "var_n", "void", "wake_error",
              "wake_ms", "wake_timed_out", "woke"],
    "cell": ["cell", "cell_seq", "checks_failed", "controls", "controls_failed", "counts", "defects", "effects_ahead",
             "effects_doubles", "effects_doubles_after_no_answer", "effects_doubles_after_rollback",
             "effects_doubles_other", "effects_no_answer", "expected", "hook", "kind", "leftover_after_max", "policy",
             "schema", "steps", "trials_planned", "trials_run", "trials_void", "unexpected", "variant", "verdict",
             "void_why"],
    "checks_failed": ["agent_id", "split"],
    "state": ["commit", "done", "exp", "next", "options", "patch_sha", "phase", "phase_boot_id", "plan", "run_id",
              "schema", "stop", "trials", "updated_utc"],
}
# More columns of every run: a run with the marks
# option off has the keys above plus these, and no other.
KEYS_MARKS_OFF["trial"] += ["effects_retry_failed", "effects_torn_lines", "files_fitted", "leftover_unproved", "wake_rc",
                          "standin_boot", "lost_period_marks", "load"]   # lost_period_marks: false with the option off
KEYS_MARKS_OFF["cell"] += ["effects_retry_failed", "effects_torn_lines"]
# In every trial row true or false, and the cell's count of them.
KEYS_MARKS_OFF["trial"] += ["void_defect"]
KEYS_MARKS_OFF["cell"] += ["void_defects"]
P2_TWO = "fdatasync journal|rename journal (COMMIT)"


def tearDownModule() -> None:
    SCRATCH.finish()


class Run:
    """One run of the driver in a scratch folder: `out` is the outside record, `data` the drive under test."""

    def __init__(self, d: Path, short: Path) -> None:
        self.d, self.short = d, short
        self.out, self.data = d / "out", d / "data"
        self.helper = d / "merge_diff_with_stop"
        self.helper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{TESTS / "e3_standin_helper.py"}" "$@"\n')
        self.helper.chmod(0o755)
        # The boot id that the driver reads (--standin-boot-file): a test's reset writes a new one.
        self.boot_file = d / "boot_id"
        self.boot_file.write_text("boot-0\n")
        self.text = ""
        self.run_id = ""

    def remember_run_id(self) -> None:
        """The run's id, read while the state file is still there, for the cleanup."""
        if not self.run_id:
            state = e3.read_json(self.out / e3.STATE_FILE) or e3.read_json(self.out / (e3.STATE_FILE + ".prev")) or {}
            self.run_id = str(state.get("run_id", ""))

    def reboot(self) -> None:
        self.boot_file.write_text(f"boot-{time.monotonic_ns()}\n")

    def command(self, plan: str, *extra: str, frozen: int = 2, live: int = 1, helper: bool = True,
                vm: str = FAKE_VM) -> list[str]:
        cmd = [sys.executable, "-m", "benchmarks.e3_crash", "run", "--out", str(self.out), "--data", str(self.data),
               "--plan", plan, "--frozen", str(frozen), "--live", str(live), "--same-fs-ok",
               "--sockets-dir", str(self.short / "s"), "--slot", str(self.d / "diff.slot"), "--bin-dir", str(BIN),
               "--gate", str(self.d / "gate.shm"), "--standin-vm", vm, "--wake-timeout-s", "60",
               "--hook-timeout-s", "120", "--build-timeout-s", "900",   # long: for a host under load
               "--standin-boot-file", str(self.boot_file), *extra]
        return cmd + (["--standin-helper", str(self.helper)] if helper else [])

    def run(self, plan: str, *extra: str, env: dict[str, str] | None = None, **kw: Any) -> int:
        driver = subprocess.Popen(self.command(plan, *extra, **kw), cwd=str(REPO), stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, env={**os.environ, **(env or {})})
        try:
            self.text = driver.communicate(timeout=1500)[0]
        except subprocess.TimeoutExpired:
            driver.terminate()   # the driver ends its child on SIGTERM
            self.text = driver.communicate(timeout=60)[0]
            raise
        finally:
            self.remember_run_id()
        return driver.returncode

    def resume(self, env: dict[str, str] | None = None) -> int:
        done = subprocess.run([sys.executable, "-m", "benchmarks.e3_crash", "resume", "--out", str(self.out)],
                              cwd=str(REPO), capture_output=True, text=True, timeout=900,
                              env={**os.environ, **(env or {})})
        self.text = done.stdout + done.stderr
        self.remember_run_id()
        return done.returncode

    def rows(self) -> list[dict[str, Any]]:
        return e3.read_lines(self.out / e3.TRIALS_FILE)

    def agents(self, trial_id: str) -> dict[str, dict[str, Any]]:
        return {r["agent"]: r for r in e3.read_lines(self.out / e3.AGENTS_FILE) if r["trial_id"] == trial_id}

    def cells(self) -> list[dict[str, Any]]:
        return e3.read_lines(self.out / e3.CELLS_FILE)

    def ledger(self, trial_id: str, agent: str) -> list[dict[str, Any]]:
        return e3.read_lines(self.out / "trials" / trial_id / "ledger" / f"{agent}.jsonl")

    def child_log(self, trial_id: str) -> str:
        logs = sorted((self.out / e3.HOST_ONLY / "trials" / trial_id).glob("*.log"))
        return "\n".join(p.read_text(errors="replace")[-2000:] for p in logs)


def no_process_of(run: Run) -> list[tuple[int, str]]:
    """Processes that still run in a session of any trial of this run."""
    sids: list[int] = []
    for partial in (run.out / "trials").glob("*/partial.json"):
        sids += json.loads(partial.read_text())["sids"]
    return e3.session_pids(sids)


def tagged_of(run: Run) -> list[tuple[int, str]]:
    """Live processes whose environment holds a tag of this run, in any session."""
    prefix = f"{e3.TAG_VAR}={run.run_id}:".encode()
    found = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                env = Path(f"/proc/{entry}/environ").read_bytes().split(b"\0")
            except OSError:
                continue
            if any(e.startswith(prefix) for e in env) and e3.alive(int(entry)):
                found.append((int(entry), (e3.proc_stat(int(entry)) or ("?", "", 0))[0]))
    return found


def stop_tagged(run: Run, timeout_s: float = 30.0) -> list[tuple[int, str]]:
    """Stop every live process that carries a tag of this run (each one this test's run started),
    and return them once two looks in a row give the same list and every process in it is
    stopped. A process that starts between two looks is stopped by the next one; one that ends
    by itself before it is stopped is in no list. So the list is what the driver's cleanup can
    see: stopped processes, alive, with the tag."""
    last: list[tuple[int, str]] | None = None
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        now = tagged_of(run)
        for pid, _name in now:
            try:
                os.kill(pid, signal.SIGSTOP)
            except ProcessLookupError:
                pass   # it ended by itself between the look and the signal
        time.sleep(0.05)   # the kernel stops each process before its state reads T
        now = [p for p in tagged_of(run) if (e3.proc_stat(p[0]) or ("", "", 0))[1] in ("T", "t")]
        if now == last and len(now) == len(tagged_of(run)):
            return now
        last = now
    raise AssertionError(f"the run's tagged processes did not settle in {timeout_s} s: {last}")


class DriverOnTheStandInVm(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def new_run(self, d: Path, short: Path) -> Run:
        run = Run(d, short)
        self.addCleanup(self.end_processes, run)
        return run

    @staticmethod
    def end_processes(run: Run) -> None:
        """End what the run's trials left, also after the scratch folder is gone. Only a
        process whose environment holds the run's tag (E3_CRASH_TAG=<run id>:...) gets a
        signal: a session number alone could name another user's process."""
        run.remember_run_id()
        if not run.run_id:
            return
        prefix = f"{e3.TAG_VAR}={run.run_id}:".encode()
        for entry in os.listdir("/proc"):
            if entry.isdigit() and int(entry) != os.getpid():
                try:
                    env = Path(f"/proc/{entry}/environ").read_bytes().split(b"\0")
                except OSError:
                    continue
                if any(e.startswith(prefix) for e in env):
                    try:
                        os.kill(int(entry), signal.SIGKILL)
                    except OSError:
                        pass

    def check_row(self, run: Run, row: dict[str, Any]) -> None:
        """What holds for every trial that is not void."""
        tid = row["trial_id"]
        self.assertFalse(row["void"], f"{row['void_why']}\n{run.text}\n{run.child_log(tid)}")
        self.assertIs(row["void_defect"], False, "only a void trial has a void defect")
        self.assertEqual(row["leftover_after"], 0, row["leftover_after_names"])
        # The verdict rests on the trial's files: read again from them alone, it is the row's.
        part, agents = e3.classify_trial(run.out / "trials" / tid)
        self.assertEqual((part["outcomes"], part["target_outcome"], part["defect"]),
                         (row["outcomes"], row["target_outcome"], row["defect"]))
        self.assertEqual(sum(sum(per.values()) for per in row["outcomes"].values()), len(agents))
        if row["kind"] != "none":
            self.assertTrue(row["order_ok"], row)
            if row["kind"] in e3.EXTERNAL_KINDS:
                self.assertTrue(0 < row["hook_mono_ms"] <= row["interrupt_mono_ms"])
                self.assertTrue(row["rebooted"])
            else:
                self.assertTrue(0 < row["hook_mono_ms"] <= row["interrupt_mono_ms"] <= row["gone_mono_ms"])
            self.assertEqual(json.loads(row["hook_line"])["agent"], row["target"])
            self.assertEqual(json.loads(row["hook_line"])["mono_ms"], row["hook_mono_ms"])
            # The ledger's interrupt line is written before the signal goes out.
            sent = [e for e in run.ledger(tid, row["target"]) if e["ev"] == "interrupt" and e["by"] == "driver"]
            self.assertTrue(sent and sent[0]["mono_ms"] <= row["interrupt_mono_ms"], sent)
        self.assertEqual(row.get("standin_boot"), True)
        self.files_fit(run, tid)

    def files_fit(self, run: Run, tid: str) -> None:
        """Every file of the trial and every row keeps the rules for what is written: a stamp is
        in ms under a key that ends in _mono_ms, no decimal has more than 6 places, no number
        has exactly 12 digits, and a row passes the repository's leak rule."""
        for path in sorted((run.out / "trials" / tid).rglob("*.json*")):
            text = path.read_text()
            self.assertNotIn('_ns"', text, path.name)
            self.assertNotRegex(text, leak_check.ACCOUNT_RULE, path.name)
            self.assertNotRegex(text, leak_check.DECIMAL_RULE, path.name)
        rows = [r for name in (e3.TRIALS_FILE, e3.AGENTS_FILE) for r in e3.read_lines(run.out / name)
                if r["trial_id"] == tid] + run.cells()
        for row in rows:
            leak_check.check_tree(row, where="row")
            self.assertFalse([k for k in row if k.endswith("_ns")])
        self.out_passes_the_leak_rule(run)

    def out_passes_the_leak_rule(self, run: Run) -> None:
        """Every JSON file and JSON line under OUT that leaves the host (all but
        OUT/host-only/) passes the whole leak rule; the text table passes it line by line."""
        for path in sorted(run.out.rglob("*")):
            if not path.is_file() or e3.HOST_ONLY in path.relative_to(run.out).parts:
                continue
            self.assertIn(path.suffix, (".json", ".jsonl", ".txt", ".prev"), path.name)
            for n, raw in enumerate(path.read_text().splitlines()):
                try:
                    obj = json.loads(raw) if raw.strip() else None
                except ValueError:
                    obj = None
                if obj is not None:
                    leak_check.check_tree(obj, where=f"{path.name}:{n}")
                else:
                    self.assertIsNone(leak_check.find_leak(raw, leak_check.load_leak_patterns()), f"{path.name}:{n}")

    def test_no_interruption_is_the_control(self) -> None:
        with SCRATCH.case("e3_control") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("none*1")
            self.assertEqual(rc, 0, run.text)
            (row,) = run.rows()
            self.check_row(run, row)
            print(f"RESULT control: target {row['target_outcome']}, outcomes {row['outcomes']}, coordinator "
                  f"{row['coordinator']}, left after the trial {row['leftover_after']}", file=sys.stderr)
            self.assertEqual((row["kind"], row["hook"], row["hook_line"], row["interrupts"]), ("none", "", "", 0))
            self.assertEqual(row["outcomes"], {"target": {"new": 1}, "frozen": {"new": 2}, "live": {"new": 1}})
            self.assertEqual((row["control"], row["control_ok"], row["defect"], row["coordinator"]),
                             (True, True, False, "same"))
            self.assertEqual((row["commit_reached"], row["disk_gen"]), (True, 2))
            self.assertEqual((row["effects_doubles"], row["effects_ahead"]), (0, 0))
            self.assertEqual((row["target"], row["exp"]), ("a004", "DRY"))
            # The outside record is not under the snapshot folders, and each line names its writer.
            ledger = run.ledger(row["trial_id"], "a004")
            self.assertEqual([e["ev"] for e in ledger],
                             ["forked", "mark_sent", "mark_answered", "effect", "sum", "freeze_started",
                              "commit_reached", "mark_sent", "mark_answered", "effect", "sum", "freeze_started",
                              "commit_reached"])
            self.assertEqual({e["by"] for e in ledger}, {"child"})
            self.assertNotIn(run.data, (run.out / "trials").parents)
            (cell,) = run.cells()
            self.assertEqual((cell["verdict"], cell["controls"], cell["controls_failed"]), ("ok", 1, 0))
            self.assertFalse((run.data / "t").exists() and list((run.data / "t").iterdir()), "the trial's data is removed")
            self.assertEqual(no_process_of(run), [])

    def test_k1_kills_the_helper_in_each_try(self) -> None:
        with SCRATCH.case("e3_k1") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # No list of steps is given: the trials of a cell take the default steps in turn, by name.
            n2, n3 = len(e3.DEFAULT_P2_STEPS), len(e3.DEFAULT_P3_STEPS)
            rc = run.run(f"K1.P2*{n2},K1.PC*1,K1.P3*{n3}")
            self.assertEqual(rc, 0, run.text)
            rows = run.rows()
            self.assertEqual(len(rows), n2 + 1 + n3)
            for row in rows:
                self.check_row(run, row)
                print(f"RESULT K1 at {row['hook']} before {row['step']!r}: target {row['target_outcome']}, "
                      f"{row['interrupts']} kill(s), rollbacks {row['freeze_rollbacks']}, flagged wakes "
                      f"{row['rollback_wakes']}, doubles {row['effects_doubles']}", file=sys.stderr)
                self.assertEqual((row["coordinator"], row["policy"], row["leftovers_ended"]), ("same", "", 0))
                self.assertEqual((row["outcomes"]["frozen"], row["outcomes"]["live"]), ({"new": 2}, {"new": 1}))
            # P2: two tries of the merge, a kill in each (two interruptions in one trial), and the loss is reported.
            # Every default step is reached by the target's freeze: none of them gives a void trial.
            self.assertEqual([r["step"] for r in rows[:n2]], list(e3.DEFAULT_P2_STEPS))
            self.assertEqual((n2, n3), (10, 4))
            for row in rows[:n2]:
                self.assertEqual((row["target_outcome"], row["interrupts"], row["commit_reached"]),
                                 ("old_reported", 2, False))
                self.assertEqual((row["freeze_rollbacks"], row["rollback_wakes"], row["disk_gen"]), (1, 1, 1))
                self.assertEqual(json.loads(row["hook_line"])["step"], row["step"])
                # The effect of step 2 is outside the VM: the log is ahead, and the retry applies it again.
                self.assertEqual((row["effects_ahead"], row["effects_doubles"], row["effects_doubles_after_rollback"],
                                  row["effects_doubles_after_no_answer"]), (1, 1, 1, 0))
                events = [(e["ev"], e.get("try")) for e in run.ledger(row["trial_id"], row["target"]) if e["by"] == "driver"]
                self.assertEqual(events, [("hook_seen", 1), ("interrupt", None), ("gone", None),
                                          ("hook_seen", 2), ("interrupt", None), ("gone", None)])
            # PC and P3: one kill, the recovery finds the commit, the freeze counts.
            self.assertEqual([(r["hook"], r["step"], r["target_outcome"], r["interrupts"], r["control"])
                              for r in rows[n2:]],
                             [("PC", e3.STEP_COMMIT_SYNC, "new", 1, False)]
                             + [("P3", step, "new", 1, True) for step in e3.DEFAULT_P3_STEPS])
            self.assertEqual([r["commit_reached"] for r in rows[n2:]], [True] * (1 + n3))
            hooks = [e for e in run.ledger(rows[-1]["trial_id"], rows[-1]["target"]) if e["ev"] == "commit_reached"]
            self.assertEqual([e["how"] for e in hooks], ["freeze_entry", "hook", "freeze_entry"],
                             "at P3 the hook's own line says that the commit was reached, before the kill")
            self.assertEqual([c["verdict"] for c in run.cells()], ["ok", "ok", "ok"])
            self.assertEqual(run.cells()[0]["steps"], dict.fromkeys(e3.DEFAULT_P2_STEPS, 1))

    def test_k2_kills_the_coordinator_only(self) -> None:
        with SCRATCH.case("e3_k2") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("K2.P1.adopt*1,K2.P2.cont.adopt*1,K2.P2.kill.adopt*1,K2.P3.kill.adopt*1,K2.P3.cont.adopt*1,"
                         "K2.PC.kill.adopt*1", "--p2-steps", "fdatasync journal", "--p3-steps", "unlink journal")
            self.assertEqual(rc, 0, run.text)
            rows = run.rows()
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.check_row(run, row)
                print(f"RESULT K2 at {row['hook']} {row['variant']}: target {row['target_outcome']}, orphan "
                      f"{row['orphan']!r}, ended before the new coordinator: {row['leftovers_ended']} "
                      f"{row['leftovers_ended_names']}, adopted {row['snapshots_adopted']}", file=sys.stderr)
                self.assertEqual((row["coordinator"], row["snapshots_adopted"], row["snapshots_set_aside"]), ("new", 4, 0))
                # The live agent's VM and its pager outlive the coordinator: the driver ends them.
                self.assertGreaterEqual(row["leftovers_ended"], 2)
                self.assertIn("uffd_daemon", row["leftovers_ended_names"])
                self.assertEqual((row["outcomes"]["frozen"], row["outcomes"]["live"]), ({"new": 2}, {"old_silent": 1}))
                self.assertEqual(row["rollback_wakes"], 0, "a new coordinator does not know that a freeze was under way")
            self.assertEqual([(r["target_outcome"], r["orphan"], r["commit_reached"]) for r in rows],
                             [("old_silent", "", False), ("new", "continued_ended", True),   # by the orphan
                              ("old_silent", "killed", False), ("new", "killed", True),
                              ("new", "continued_ended", True), ("new", "killed", False)])
            # PC: the rename was done and not synced when the helper was killed. The kernel lived, so it holds.
            self.assertEqual((rows[5]["hook"], rows[5]["step"], rows[5]["disk_redo"]), ("PC", e3.STEP_COMMIT_SYNC, True))
            gap = json.loads(rows[0]["hook_line"])
            self.assertEqual((gap["schema"], gap["hook"], gap["vm_gone"], gap["gen"]), (e3.HOOK_SCHEMA, "P1", True, 2))
            self.assertTrue(0 < gap["exit_mono_ms"] <= gap["mono_ms"])
            self.assertEqual(len(gap["vm_pids"]), 2)
            self.assertEqual([c["verdict"] for c in run.cells()], ["ok"] * 6)
            self.assertEqual(no_process_of(run), [])

    def test_k3_kills_the_group_and_both_policies(self) -> None:
        with SCRATCH.case("e3_k3") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("K3.P1.adopt*1,K3.P2.adopt*1,K3.P3.adopt*1,K3.P2.default*1,K2.P1.default*1,K3.PC.adopt*1",
                         "--p2-steps", "rename journal (COMMIT)")
            self.assertEqual(rc, 0, run.text)
            rows = run.rows()
            self.assertEqual(len(rows), 6)
            self.assertEqual((rows[5]["target_outcome"], rows[5]["commit_reached"], rows[5]["cgroup_kill"]),
                             ("new", False, "no_cgroup"))
            self.check_row(run, rows[5])
            rows = rows[:5]
            for row in rows:
                self.check_row(run, row)
                print(f"RESULT {row['cell']}: target {row['target_outcome']}, outcomes {row['outcomes']}, set aside "
                      f"{row['snapshots_set_aside']}, doubles after a rollback {row['effects_doubles_after_rollback']}",
                      file=sys.stderr)
            for row in rows[:4]:
                self.assertEqual((row["leftovers_ended"], row["cgroup_kill"]), (0, "no_cgroup"),
                                 "the kill of the group left nothing; the stand-in has no cgroup")
            self.assertEqual([r["target_outcome"] for r in rows[:3]], ["old_silent", "old_silent", "new"])
            self.assertEqual([(r["disk_gen"], r["disk_redo"], r["disk_redo_tmp"]) for r in rows[:2]],
                             [(1, False, False), (1, False, True)])
            self.assertEqual((rows[2]["control"], rows[2]["control_ok"], rows[2]["commit_reached"]), (True, True, True))
            for row in rows[:3]:
                self.assertEqual((row["outcomes"]["frozen"], row["outcomes"]["live"]), ({"new": 2}, {"old_silent": 1}))
            # The default policy sets every committed snapshot aside: each agent starts fresh.
            for row in rows[3:]:
                self.assertEqual(row["outcomes"], {"target": {"fresh": 1}, "frozen": {"fresh": 2}, "live": {"fresh": 1}})
                self.assertEqual((row["snapshots_set_aside"], row["snapshots_adopted"], row["defect"]), (4, 0, False))
                self.assertEqual((row["effects_ahead"], row["effects_doubles_after_rollback"]), (4, 4))
            self.assertEqual([c["verdict"] for c in run.cells()], ["ok"] * 6)
            self.assertEqual(no_process_of(run), [])

    def test_the_real_helper(self) -> None:
        """bin/merge_diff itself, with no stand-in around it. While it has no stop, every trial
        with a helper hook is void. Once it has the stop, the same trials give their outcomes."""
        with SCRATCH.case("e3_real_helper") as d, short_link(d) as short:
            # A helper with the stop refuses a step name that it does not know, before any work.
            probe = subprocess.run(
                [str(BIN / "merge_diff"), "--recover", "--target", str(d / "none" / "mem.delta")], capture_output=True,
                text=True, timeout=60,
                env={**os.environ, "COPACK_FAULT_STOP_AT": "no such step", "COPACK_FAULT_STOP_MARKER": "not-used"})
            has_stop = probe.returncode == 2 and "rename journal (COMMIT)" in probe.stderr
            run = self.new_run(d, short)
            rc = run.run("K1.P2*1,K3.P2.adopt*1,K3.P3.adopt*1,K2.P2.cont.adopt*1", "--p2-steps", "fdatasync journal",
                         helper=False)
            self.assertEqual(rc, 0, run.text)
            rows = run.rows()
            print(f"RESULT the real helper, stop built in: {has_stop}: "
                  f"{[(r['cell'], r['void_why'] or r['target_outcome']) for r in rows]}", file=sys.stderr)
            if has_stop:
                for row in rows:
                    self.check_row(run, row)
                self.assertEqual([r["target_outcome"] for r in rows], ["old_reported", "old_silent", "new", "new"])
                self.assertEqual((rows[0]["interrupts"], rows[3]["orphan"]), (2, "continued_ended"))
            else:
                self.assertEqual([(r["void"], r["void_why"], r["outcomes"]) for r in rows],
                                 [(True, "no_hook_line", {})] * 4)
            self.assertEqual([r["leftover_after"] for r in rows], [0] * 4)
            self.assertEqual(no_process_of(run), [])

    def test_a_step_that_is_not_reached_is_a_void_trial(self) -> None:
        with SCRATCH.case("e3_void") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # The step of the File backend: no freeze of this backend reaches it, so no hook line comes.
            rc = run.run("K1.P2*1,K3.P2.adopt*1", "--p2-steps", "fdatasync target (base image)")
            self.assertEqual(rc, e3.EXIT_FINDINGS, f"no trial of a cell counts: the plan does not end with 0\n{run.text}")
            rows = run.rows()
            print(f"RESULT no hook line: {[(r['cell'], r['void'], r['void_why'], r['outcomes']) for r in rows]}",
                  file=sys.stderr)
            self.assertEqual([(r["void"], r["void_why"], r["outcomes"], r["target_outcome"], r["interrupts"])
                              for r in rows], [(True, "no_hook_line", {}, "", 0)] * 2)
            self.assertEqual([r["leftover_after"] for r in rows], [0, 0])
            self.assertEqual([(c["verdict"], c["trials_void"], c["counts"]) for c in run.cells()],
                             [("void", 1, {}), ("void", 1, {})])
            self.assertTrue(all(a["void"] for a in e3.read_lines(run.out / e3.AGENTS_FILE)))
            self.assertEqual(no_process_of(run), [])

    def test_a_helper_that_is_gone_when_the_kill_comes(self) -> None:
        with SCRATCH.case("e3_gone") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("K1.P2*1", "--p2-steps", "fdatasync journal", env={"E3_STANDIN_EXIT_AT_STOP": "1"})
            self.assertEqual(rc, e3.EXIT_FINDINGS, f"the cell's one trial is void\n{run.text}")
            (row,) = run.rows()
            print(f"RESULT helper gone at the kill: void={row['void']} {row['void_why']}, signals {row['interrupts']}",
                  file=sys.stderr)
            self.assertEqual((row["void"], row["void_why"], row["interrupts"], row["outcomes"]),
                             (True, "interrupt_missed", 0, {}))
            self.assertTrue(row["hook_line"], "the hook's line is there; the process was not")
            self.assertEqual(no_process_of(run), [])

    def test_no_bystanders_and_recent_commits(self) -> None:
        with SCRATCH.case("e3_alone") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("K3.P1.adopt*1,K1.P2*1", "--p2-steps", "fdatasync journal", frozen=0, live=0)
            self.assertEqual(rc, 0, run.text)
            rows = run.rows()
            for row in rows:
                self.check_row(run, row)
            print(f"RESULT the target alone: {[(r['cell'], r['outcomes']) for r in rows]}", file=sys.stderr)
            self.assertEqual([r["outcomes"] for r in rows], [{"target": {"old_silent": 1}}, {"target": {"old_reported": 1}}])
            self.assertEqual([r["target"] for r in rows], ["a001", "a001"])
            self.assertEqual(rows[1]["interrupts"], 2, "the driver's kill ended each try, not the coordinator's time limit")
        with SCRATCH.case("e3_recent") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("K3.P3.adopt*1,K2.P1.adopt*1", "--recent", "1", frozen=2, live=0)
            self.assertEqual(rc, 0, run.text)
            rows = run.rows()
            for row in rows:
                self.check_row(run, row)
            print(f"RESULT a fresh commit before the hook, no live agent: {[(r['cell'], r['outcomes']) for r in rows]}",
                  file=sys.stderr)
            self.assertEqual(rows[0]["outcomes"], {"target": {"new": 1}, "frozen": {"new": 1}, "recent": {"new": 1}})
            recent = run.agents(rows[0]["trial_id"])["a002"]
            self.assertEqual((recent["role"], recent["mark_ram"], recent["mark_committed"], recent["var_n"]),
                             ("recent", 2, 2, "2"))
            # K2 with a target that is the only live agent: its VM is gone at P1, so nothing is left to end.
            self.assertEqual((rows[1]["leftovers_ended"], rows[1]["target_outcome"]), (0, "old_silent"))

    def test_sixty_four_frozen_and_eight_live(self) -> None:
        with SCRATCH.case("e3_full") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("K3.P2.adopt*1", "--p2-steps", "fdatasync journal", frozen=64, live=8)
            self.assertEqual(rc, 0, run.text)
            (row,) = run.rows()
            self.check_row(run, row)
            self.assertEqual(row["outcomes"], {"target": {"old_silent": 1}, "frozen": {"new": 64}, "live": {"old_silent": 8}})
            text = (run.out / e3.TABLE_FILE).read_text()
            print("RESULT the cell's table:\n" + text, file=sys.stderr)
            self.assertIn("frozen: new: 64 agents in each of 1 trials", text)
            self.assertIn("live: old, silent: 8 agents in each of 1 trials", text)
            self.assertIn("target: old, silent: 1 of 1 trial(s)", text)
            done = subprocess.run([sys.executable, "-m", "benchmarks.e3_crash", "table", "--out", str(run.out)],
                                  cwd=str(REPO), capture_output=True, text=True, timeout=60)
            self.assertEqual((done.returncode, done.stdout), (0, text))

    # --- the outside record of the effects ---

    def test_a_double_after_no_answer_is_not_a_double_after_a_rollback(self) -> None:
        with SCRATCH.case("e3_noanswer") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # Once, the host's answer for step 2 of the target comes too late for the guest.
            rc = run.run("none*1,K1.P2*1", "--p2-steps", "fdatasync journal",
                         env={"E3_STANDIN_NO_ANSWER": f"a004:2:{d / 'late'}"})
            self.assertEqual(rc, 0, run.text)
            rows = run.rows()
            for row in rows:
                self.check_row(run, row)
                print(f"RESULT {row['cell']}: replies effect_no_answer {row['effects_no_answer']}, doubles "
                      f"{row['effects_doubles']} (after a rollback {row['effects_doubles_after_rollback']}, after "
                      f"no answer {row['effects_doubles_after_no_answer']}, other {row['effects_doubles_other']})",
                      file=sys.stderr)
            keys = ("effects_no_answer", "effects_doubles", "effects_doubles_after_rollback",
                    "effects_doubles_after_no_answer", "effects_doubles_other")
            # No interruption: the one double is the slow host's, and no freeze is blamed for it.
            self.assertEqual([rows[0][k] for k in keys], [1, 1, 0, 1, 0])
            self.assertEqual(rows[0]["target_outcome"], "new")
            replies = [e["reply"] for e in run.ledger(rows[0]["trial_id"], "a004") if e["ev"] == "effect" and e["n"] == 2]
            self.assertEqual((replies[0], replies[1].split()[:3]), (e3.NO_ANSWER, ["OK", "a004", "2"]))
            # The flag file exists now, so the second trial has no late answer: its double is the rollback's.
            self.assertEqual([rows[1][k] for k in keys], [0, 1, 1, 0, 0])
            text = (run.out / e3.TABLE_FILE).read_text()
            self.assertIn("effects applied twice: 1; of these after a rollback: 0; after the guest said "
                          "effect_no_answer (a slow host, no rollback): 1; other: 0; replies effect_no_answer: 1", text)
        with SCRATCH.case("e3_noanswer_both") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("K1.P2*1", "--p2-steps", "fdatasync journal",
                         env={"E3_STANDIN_NO_ANSWER": f"a004:2:{d / 'late'}"})
            self.assertEqual(rc, 0, run.text)
            (row,) = run.rows()
            # Step 2 was applied three times: once more for the late answer, once more for the rollback.
            self.assertEqual([row[k] for k in keys], [1, 2, 1, 1, 0])

    # --- made states: each defect class from a state that has it ---

    def external(self, run: Run, plan: str, *extra: str, env: dict[str, str] | None = None) -> None:
        """Run a plan whose first trial is ended by the stand-in reset, then go on with `resume`."""
        reset = f"K4={sys.executable} {TESTS / 'e3_fake_reset.py'}"
        rc = run.run(plan, "--external", reset, *extra, env=env)
        self.assertEqual(rc, -signal.SIGKILL, f"the stand-in reset ends the driver\n{run.text}")
        self.assertEqual(run.rows(), [], "no row before the entry point ran")
        state = e3.load_state(run.out)
        self.assertEqual((state["phase"], state["next"], state["done"]), ("interrupt_sent", 0, False))
        self.assertEqual(no_process_of(run), [], "the reset left no process of the trial")

    def test_the_entry_point_goes_on_after_a_reset(self) -> None:
        with SCRATCH.case("e3_external") as d, short_link(d) as short:
            run = self.new_run(d, short)
            self.external(run, "K4.P2.adopt*1,none*1", "--p2-steps", "fdatasync journal")
            # The reboot flow names its check after the boot in E3_AFTER_BOOT.
            check = run.out / "reboot" / "after-boot-c01-t0001.json"
            rc = run.resume(env={"E3_AFTER_BOOT": str(check)})
            self.assertEqual(rc, 0, run.text)
            rows = run.rows()
            self.assertEqual((rows[0]["after_boot"], rows[0]["external_rc"]), ("reboot/after-boot-c01-t0001.json", None),
                             "the driver died before the command returned: no code")
            self.assertNotIn("after_boot", rows[1], "a trial of another kind has no such column")
            print(f"RESULT after the stand-in reset and `resume`: {[(r['cell'], r['void'], r['target_outcome']) for r in rows]}"
                  f", interrupt {rows[0]['interrupt_what']!r}, rebooted {rows[0]['rebooted']}", file=sys.stderr)
            self.assertEqual([(r["cell"], r["void"], r["target_outcome"]) for r in rows],
                             [("K4.P2.adopt", False, "old_silent"), ("none", False, "new")])
            first = rows[0]
            self.assertEqual(first["outcomes"], {"target": {"old_silent": 1}, "frozen": {"new": 2}, "live": {"old_silent": 1}})
            self.assertEqual((first["coordinator"], first["interrupt_what"], first["rebooted"], first["leftover_after"]),
                             ("new", "the external command of K4", True, 0), "the stand-in reset gave a new boot")
            self.assertEqual(json.loads(first["hook_line"])["step"], "fdatasync journal")
            events = [e["ev"] for e in run.ledger(first["trial_id"], first["target"]) if e["by"] == "driver"]
            self.assertEqual(events, ["hook_seen", "interrupt"], "both lines were synced before the command ran")
            self.assertTrue(e3.load_state(run.out)["done"])
            self.assertEqual(e3.resume(run.out), 0, "a plan that is done: nothing to do")
            self.assertEqual(len(run.rows()), 2)

    def test_an_external_command_that_does_not_stop_the_host(self) -> None:
        with SCRATCH.case("e3_external_up") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("K5.P1.adopt*1,none*1", "--external", "K5=true", "--external-wait-s", "0.2")
            (row,) = run.rows()
            print(f"RESULT external command that returns: exit {rc}, void={row['void']} {row['void_why']}", file=sys.stderr)
            self.assertEqual((rc, row["void"], row["void_why"], row["leftover_after"]),
                             (5, True, "external_did_not_stop_host", 0))
            self.assertEqual(no_process_of(run), [])

    def test_a_lost_commit_is_a_defect(self) -> None:
        with SCRATCH.case("e3_lost") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # The helper is stopped after its commit and before its first step of the apply. The
            # stand-in reset then takes the committed journal away: the commit did not last.
            self.external(run, "K4.P3.adopt*1,none*1", "--p3-steps", "pwrite target (redo page)",
                          env={"E3_FAKE_RESET_LOSE_COMMIT": "1"})
            rc = run.resume()
            rows = run.rows()
            row = rows[0]
            target = run.agents(row["trial_id"])[row["target"]]
            print(f"RESULT lost commit: exit {rc}, target {row['target_outcome']} ({row['target_detail']}), mark "
                  f"{target['var_n']} of {target['mark_ram']}, committed by the ledger {target['mark_committed']}, "
                  f"kept {row['data_kept']}", file=sys.stderr)
            self.assertEqual((rc, len(rows)), (3, 1), "a defect stops the plan")
            self.assertEqual((row["target_outcome"], row["defect"], row["commit_reached"], row["void"]),
                             ("committed_lost", True, True, False))
            # A trial that counts never says `void_defect`, also when its files show a defect.
            self.assertIs(row["void_defect"], False)
            self.assertEqual((target["var_n"], target["mark_ram"], target["mark_committed"], target["flagged"]),
                             ("1", 2, 2, False))
            self.assertEqual(row["outcomes"]["frozen"], {"new": 2})
            self.assertEqual(row["data_kept"], f"t/{row['trial_id']}")
            self.assertTrue((run.data / row["data_kept"] / "snapshots" / row["target"]).is_dir(), "kept for a look")
            (cell, _) = run.cells()
            self.assertEqual((cell["verdict"], cell["defects"], cell["controls_failed"]), ("fail", 1, 1))
            self.assertIn("committed, then lost (defect)", (run.out / e3.TABLE_FILE).read_text())
            self.assertEqual(run.resume(), 3, "the plan stays stopped")

    def test_a_damaged_page_is_a_mixed_state(self) -> None:
        with SCRATCH.case("e3_mixed") as d, short_link(d) as short:
            run = self.new_run(d, short)
            self.external(run, "K4.P1.adopt*1", env={"E3_FAKE_RESET_DAMAGE_PAGE": "1"})
            rc = run.resume()
            (row,) = run.rows()
            print(f"RESULT damaged page: exit {rc}, target {row['target_outcome']} ({row['target_detail']})", file=sys.stderr)
            self.assertEqual((rc, row["target_outcome"], row["defect"]), (3, "mixed", True))
            self.assertIn("whole-page check failed", row["target_detail"])
            self.assertEqual(run.cells()[0]["verdict"], "fail")

    def test_a_guest_that_does_not_answer_runs_out_of_time(self) -> None:
        with SCRATCH.case("e3_timeout") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("none*1", "--wake-timeout-s", "2", env={"E3_STANDIN_HANG_READMARK": "a001"})
            self.assertEqual(rc, e3.EXIT_FINDINGS, run.text)   # the control failed
            (row,) = run.rows()
            agent = run.agents(row["trial_id"])["a001"]
            print(f"RESULT guest with no answer: {agent['outcome']} ({agent['wake_error']}), outcomes {row['outcomes']}",
                  file=sys.stderr)
            self.assertEqual((agent["outcome"], agent["woke"], agent["wake_timed_out"]), ("wake_timeout", True, True))
            self.assertEqual(row["outcomes"], {"target": {"new": 1}, "frozen": {"new": 1, "wake_timeout": 1}, "live": {"new": 1}})
            self.assertEqual((row["defect"], row["void"], row["leftover_after"]), (False, False, 0))
            (cell,) = run.cells()
            # The control looks at every agent, so a frozen agent that ran out of time fails it.
            self.assertEqual((cell["verdict"], cell["unexpected"], cell["controls_failed"]), ("fail", 1, 1))

    def test_a_process_left_after_a_trial_is_found_and_ended(self) -> None:
        with SCRATCH.case("e3_left") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # Each stand-in VM leaves a process behind that the coordinator does not know.
            vm = f"sh -c 'sleep 300 & exec \"$0\" \"$@\"' {FAKE_VM}"
            rc = run.run("none*1", vm=vm)
            self.assertEqual(rc, e3.EXIT_FINDINGS, run.text)   # done, with a process left
            (row,) = run.rows()
            print(f"RESULT processes left after a trial: {row['leftover_after']} {row['leftover_after_names']}, "
                  f"verdict {run.cells()[0]['verdict']}", file=sys.stderr)
            self.assertGreaterEqual(row["leftover_after"], 5)
            self.assertEqual(row["leftover_after_names"], ["sleep"])
            self.assertEqual((run.cells()[0]["verdict"], run.cells()[0]["leftover_after_max"]), ("fail", row["leftover_after"]))
            self.assertEqual(no_process_of(run), [], "the driver ended them")

    def test_a_tagged_process_that_left_its_session_is_found(self) -> None:
        with SCRATCH.case("e3_c1") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # Each stand-in VM starts a process in a session of its own,
            # which carries the trial's tag and is in no session that the driver's notes name.
            vm = f"sh -c 'setsid sleep 300 & exec \"$0\" \"$@\"' {FAKE_VM}"
            rc = run.run("none*1,K3.P2.adopt*1", "--p2-steps", "fdatasync journal", frozen=1, live=0, vm=vm)
            rows = run.rows()
            alive = tagged_of(run)
            print(f"RESULT a tagged process outside the session: exit {rc}, rows "
                  f"{[(r['cell'], r['leftovers_ended'], r['leftover_after'], r['leftover_after_names'], r['leftover_unproved']) for r in rows]}"
                  f", cells {[(c['cell'], c['verdict']) for c in run.cells()]}; processes with the run's tag still "
                  f"alive: {len(alive)}", file=sys.stderr)
            self.assertEqual((rc, len(rows)), (e3.EXIT_FINDINGS, 2), run.text)
            for row in rows:
                self.assertGreater(row["leftover_after"], 0, row["cell"])
                self.assertEqual((row["leftover_after_names"], row["leftover_unproved"]), (["sleep"], 0))
            self.assertGreater(rows[1]["leftovers_ended"], 0, "K3: those of the build are ended before the wake")
            self.assertEqual([c["verdict"] for c in run.cells()], ["fail", "fail"])
            self.assertEqual(alive, [], "the driver ended every process that carries a tag of the run")
            self.assertEqual(run.resume(), e3.EXIT_FINDINGS, "a plan that is done keeps its code")

    def test_a_void_trial_whose_files_show_a_defect_is_a_finding(self) -> None:
        # The hook's stamp is 1 h ahead, so the interruption is not proved and
        # the trial is void; the stand-in reset takes the committed journal away, so its files show
        # a lost commit. With the stop rule the plan stops with 3; without it the plan ends with 6.
        env = {"E3_FAKE_RESET_LOSE_COMMIT": "1", "E3_STANDIN_CLOCK_AHEAD_MS": "3600000"}
        for name, option, want in (("e3_c2_stop", "--stop-on-defect", (e3.EXIT_DEFECT, 1, False)),
                                   ("e3_c2_go", "--no-stop-on-defect", (e3.EXIT_FINDINGS, 2, True))):
            with SCRATCH.case(name) as d, short_link(d) as short:
                run = self.new_run(d, short)
                self.external(run, "K4.P3.adopt*1,none*1", "--p3-steps", "pwrite target (redo page)", option,
                              "--load", "c2", env=env)
                rc = run.resume()
                rows = run.rows()
                row, cells = rows[0], run.cells()
                agents = run.agents(row["trial_id"])
                text = (run.out / e3.TABLE_FILE).read_text()
                line = "void trials whose files show a defect: 1"
                print(f"RESULT {option}: resume exit {rc}, rows "
                      f"{[(r['cell'], r['void_why'], r['void_defect'], r['defect'], r['outcomes']) for r in rows]}, "
                      f"target's agent row {agents[row['target']]['outcome']!r}, kept {row['data_kept']!r}, cells "
                      f"{[(c['cell'], c['verdict'], c['void_defects']) for c in cells]}, in the table: {line in text}",
                      file=sys.stderr)
                self.assertEqual((rc, len(rows), e3.load_state(run.out)["done"]), want, run.text)
                self.assertEqual((row["void"], row["void_why"], row["void_defect"], row["defect"], row["outcomes"]),
                                 (True, "interrupt_unproved", True, False, {}))
                self.assertEqual((agents[row["target"]]["outcome"], agents[row["target"]]["void"]),
                                 ("committed_lost", True), "the agent rows keep what the files give")
                # The data of a void trial whose files show a defect is kept.
                self.assertEqual(row["data_kept"], f"t/{row['trial_id']}")
                self.assertTrue((run.data / row["data_kept"] / "snapshots" / row["target"]).is_dir())
                self.assertEqual((cells[0]["verdict"], cells[0]["trials_void"], cells[0]["void_defects"],
                                  cells[0]["defects"]), ("void", 1, 1, 0), "a finding of the run, in no count of the cell")
                self.assertIn(line, text)
                # The label of --load is in every row.
                self.assertEqual([r["load"] for r in rows], ["c2"] * len(rows))
                if len(rows) == 2:
                    self.assertEqual((rows[1]["void_defect"], cells[1]["void_defects"], cells[1]["verdict"]),
                                     (False, 0, "ok"))
                # A later `resume` gives the same code, also on a plan that is done.
                self.assertEqual(run.resume(), want[0])
                self.out_passes_the_leak_rule(run)

    def test_a_file_of_the_trial_that_the_fit_must_change(self) -> None:
        # Killed before the row, a file of the trial gets a number of 12 digits; the row's
        # step fits it, so that what leaves the host passes the leak rule.
        with SCRATCH.case("e3_c3") as d, short_link(d) as short:
            run = self.new_run(d, short)
            driver = subprocess.Popen(run.command("none*1", frozen=1, live=0), cwd=str(REPO),
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      env={**os.environ, "E3_TEST_HOLD": "row"})
            self.addCleanup(lambda p=driver: p.poll() is None and p.kill())
            deadline = time.monotonic() + 300
            while (e3.load_state(run.out) or {}).get("phase") != "row" and time.monotonic() < deadline:
                time.sleep(0.01)
            driver.kill()
            driver.wait()
            planted = run.out / "trials" / "c01-t0001" / "planted.json"
            planted.write_text(json.dumps({"stamp": int(TWELVE), "kept": "yes"}) + "\n")
            rc = run.resume()
            (row,) = run.rows()
            got = json.loads(planted.read_text())
            print(f"RESULT a file that the fit must change: resume exit {rc}, files_fitted {row['files_fitted']}, "
                  f"the file now {got}", file=sys.stderr)
            self.assertEqual((rc, row["void"], row["files_fitted"]), (0, False, 1), run.text)
            self.assertEqual(got, {"stamp": leak_check.REDACTED, "kept": "yes"}, "replaced, never dropped")
            self.out_passes_the_leak_rule(run)

    def test_a_wake_child_at_its_time_limit(self) -> None:
        # The wake's child is ended at its time limit (made short for the test), and the row says so.
        with SCRATCH.case("e3_c4") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("K3.P2.adopt*1", "--p2-steps", "fdatasync journal", frozen=1, live=0,
                         env={"E3_TEST_WAKE_LIMIT_S": "0.001"})
            (row,) = run.rows()
            print(f"RESULT the wake's time limit: exit {rc}, wake_rc {row['wake_rc']!r}, outcomes {row['outcomes']}, "
                  f"kept {row['data_kept']!r}, left {row['leftover_after']}", file=sys.stderr)
            self.assertEqual((row["wake_rc"], row["void"], row["defect"]), ("time_limit", False, True), run.text)
            self.assertEqual((rc, row["data_kept"]), (e3.EXIT_DEFECT, f"t/{row['trial_id']}"))
            self.assertEqual(tagged_of(run), [])

    def test_rebooted_says_what_the_host_did(self) -> None:
        # After a reset the new coordinator's child wakes no
        # agent and writes no boot id (no golden file; or it is ended at its time limit). The host
        # did reboot, and the row says so. K5 the same.
        reset = f"{sys.executable} {TESTS / 'e3_fake_reset.py'}"
        for name, kind, at_reset, at_resume, want_rc in (
                ("e3_c8_k4", "K4", {"E3_FAKE_RESET_DROP_GOLDEN": "1"}, {}, 1),
                ("e3_c8_k5", "K5", {"E3_FAKE_RESET_DROP_GOLDEN": "1"}, {}, 1),
                ("e3_c8_limit", "K4", {}, {"E3_TEST_WAKE_LIMIT_S": "0.001"}, "time_limit")):
            with SCRATCH.case(name) as d, short_link(d) as short:
                run = self.new_run(d, short)
                rc = run.run(f"{kind}.P2.adopt*1,none*1", "--external", f"{kind}={reset}", "--no-stop-on-defect",
                             "--p2-steps", "fdatasync journal", env=at_reset)
                self.assertEqual(rc, -signal.SIGKILL, run.text)
                rc = run.resume(env=at_resume)
                rows = run.rows()
                row = rows[0]
                print(f"RESULT {name}: resume exit {rc}, rows "
                      f"{[(r['cell'], r['void'], r['target_outcome'], r['wake_rc'], r['boot_id_wake'] != '', r['rebooted']) for r in rows]}",
                      file=sys.stderr)
                self.assertEqual((rc, len(rows)), (e3.EXIT_FINDINGS, 2), run.text)
                self.assertEqual((row["void"], row["target_outcome"], row["defect"], row["wake_rc"], row["boot_id_wake"]),
                                 (False, "no_wake", True, want_rc, ""), "the wake wrote no boot id")
                self.assertIs(row["rebooted"], True, "the driver read another boot than the build's")
                self.assertIs(rows[1]["rebooted"], False, "a trial in one boot")
                # A second `resume` changes no row.
                self.assertEqual((run.resume(), run.rows()), (e3.EXIT_FINDINGS, rows))
                self.out_passes_the_leak_rule(run)

    def test_every_trial_loads_the_golden_at_the_vsock_path_it_pins(self) -> None:
        # E3's first smoke on a real host: the golden snapshot pins the vsock path of the coordinator
        # that built it, and the stand-in VM refuses a load whose pinned folder is not there, as
        # Firecracker does. The smoke's first cells, one trial each, on one golden: every trial builds.
        with SCRATCH.case("e3_golden_slot") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("none*1,K1.P2*1,K3.P2.adopt*1,none*1", "--p2-steps", "fdatasync journal", frozen=1, live=0)
            rows = run.rows()
            print(f"RESULT golden slot, four trials on one golden: exit {rc}, rows "
                  f"{[(r['cell'], r['void_why'], r['build_s']) for r in rows]}", file=sys.stderr)
            self.assertEqual([(r["cell"], r["void_why"]) for r in rows],
                             [("none", ""), ("K1.P2", ""), ("K3.P2.adopt", ""), ("none", "")], run.text)
            self.assertEqual(rc, 0, run.text)
            self.out_passes_the_leak_rule(run)
            note = e3.read_json(run.data / "golden" / e3.GOLDEN_SLOT_FILE)
            self.assertEqual(note, {"vsock": str(run.data / "work" / "slot" / "vsock.sock")})
            # The driver's log names the pinned path once, cleaned as a row's text is.
            said = [ln for ln in run.text.splitlines() if ln.startswith("golden snapshot:")]
            print(f"RESULT golden slot, the driver's line: {said}", file=sys.stderr)
            pinned = "/".join(["work", "slot", "vsock.sock"])
            self.assertEqual(said, [f"golden snapshot: it pins its vsock at {pinned} in <data>"])
            # A second run on the same --data takes the golden as it is, at the path it pins.
            first = run.out
            run.out = d / "out2"
            rc = run.run("K3.P2.adopt*1,none*1", "--p2-steps", "fdatasync journal", "--keep-data", "always",
                         frozen=1, live=0)
            rows = run.rows()
            print(f"RESULT golden slot, a second run on the same golden, every trial's data kept: exit {rc}, rows "
                  f"{[(r['cell'], r['void_why'], r['data_kept']) for r in rows]}", file=sys.stderr)
            self.assertEqual([(r["void_why"], r["data_kept"]) for r in rows],
                             [("", f"t/{r['trial_id']}") for r in rows], run.text)
            self.assertEqual(rc, 0, run.text)
            # A golden of the earlier layout (no note of its pinned path) is refused before any trial.
            (run.data / "golden" / e3.GOLDEN_SLOT_FILE).rename(d / "note.away")
            run.out = d / "out3"
            rc = run.run("none*1", frozen=0, live=0)
            print(f"RESULT golden slot, a golden with no note of its path: exit {rc}, state file "
                  f"{(run.out / e3.STATE_FILE).exists()}", file=sys.stderr)
            self.assertEqual((rc, (run.out / e3.STATE_FILE).exists()), (e3.EXIT_REFUSED, False), run.text)
            self.assertIn("pins another vsock path", run.text)
            run.out = first

    def test_a_failed_build_keeps_its_reason(self) -> None:
        with SCRATCH.case("e3_build_error") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # A stand-in VM that ends at once: the golden's boot fails in the build's child.
            rc = run.run("none*1", frozen=0, live=0, vm="sh -c 'exit 3'")
            (row,) = run.rows()
            kept = e3.read_json(run.out / "trials" / row["trial_id"] / e3.BUILD_ERROR_FILE)
            print(f"RESULT a failed build: exit {rc}, void {row['void_why']!r}, kept {kept}, driver's line "
                  f"{[ln for ln in run.text.splitlines() if ln.startswith('[c01')]}", file=sys.stderr)
            self.assertEqual(row["void_why"], "build_failed")
            self.assertNotEqual(kept["rc"], 0)
            self.assertTrue(kept["lines"] and "Error" in kept["lines"][-1], kept)
            self.assertIn(f"VOID (build_failed: {kept['lines'][-1]})", run.text)
            self.assertNotIn("build_error", row, "no row field is new")
            self.out_passes_the_leak_rule(run)
        with SCRATCH.case("e3_build_error_load") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # The study's form: the golden boots, and the VM exits 1 at its first snapshot load.
            rc = run.run("none*1", frozen=0, live=0, env={"E3_STANDIN_EXIT_AT_LOAD": "1"})
            (row,) = run.rows()
            kept = e3.read_json(run.out / "trials" / row["trial_id"] / e3.BUILD_ERROR_FILE)
            print(f"RESULT a VM that exits 1 at its first load: exit {rc}, void {row['void_why']!r}, kept {kept}",
                  file=sys.stderr)
            self.assertEqual(row["void_why"], "build_failed")
            # The last line is the exception that ended the child: its type, a colon, its text.
            self.assertNotEqual(kept["rc"], 0, kept)
            self.assertRegex(kept["lines"][-1], r"^[A-Za-z_][\w.]*: \S", kept)
            self.assertIn(f"VOID (build_failed: {kept['lines'][-1]})", run.text)
            self.out_passes_the_leak_rule(run)

    def test_a_boot_id_that_cannot_be_read_is_no_reboot(self) -> None:
        # The boot has three states: same, another, unknown.
        reset = f"{sys.executable} {TESTS / 'e3_fake_reset.py'}"
        # Input (b): it cannot be read from the start. `run` refuses before any trial.
        with SCRATCH.case("e3_d1_start") as d, short_link(d) as short:
            run = self.new_run(d, short)
            os.rename(run.boot_file, d / "boot_id.away")
            rc = run.run("none*1,K2.P2.kill.adopt*1,K3.P2.adopt*1", frozen=1, live=1)
            print(f"RESULT no boot id at the start: exit {rc}, state file {e3.load_state(run.out) is not None}, "
                  f"trial folders {(run.out / 'trials').exists()}", file=sys.stderr)
            self.assertEqual((rc, e3.load_state(run.out), run.rows()), (e3.EXIT_REFUSED, None, []), run.text)
            self.assertIn("boot id cannot be read", run.text)
            self.assertFalse((run.out / "trials").exists(), "no trial was started")
        # Input (a): it cannot be read at `resume`. No reboot is proved, whatever the host did:
        # the trial is void, the plan stops with 5, and a `resume` that can read it again stays 5.
        for name, kind, at_reset in (("e3_d1_k4_up", "K4", {"E3_FAKE_RESET_SAME_BOOT": "1"}),
                                     ("e3_d1_k5_up", "K5", {"E3_FAKE_RESET_SAME_BOOT": "1"}),
                                     ("e3_d1_k4_down", "K4", {})):
            with SCRATCH.case(name) as d, short_link(d) as short:
                run = self.new_run(d, short)
                rc = run.run(f"{kind}.P2.adopt*1,none*1", "--external", f"{kind}={reset}", "--p2-steps",
                             "fdatasync journal", env=at_reset)
                self.assertEqual(rc, -signal.SIGKILL, run.text)
                os.rename(run.boot_file, d / "boot_id.away")
                rc = run.resume()
                rows = run.rows()
                os.rename(d / "boot_id.away", run.boot_file)
                again = run.resume()
                print(f"RESULT {name}, no boot id at resume: exit codes [-9, {rc}, {again}], rows "
                      f"{[(r['cell'], r['void_why'], r['rebooted'], r['order_ok']) for r in rows]}", file=sys.stderr)
                self.assertEqual([(r["void"], r["void_why"], r["rebooted"], r["order_ok"]) for r in rows],
                                 [(True, "external_did_not_stop_host", False, False)], run.text)
                self.assertEqual((rc, again, run.rows()), (e3.EXIT_HOST_UP, e3.EXIT_HOST_UP, rows))
                self.assertEqual(tagged_of(run), [])
                self.out_passes_the_leak_rule(run)

    def test_a_wake_that_ended_well_and_wrote_no_boot_id_proves_no_reset(self) -> None:
        # The joint with the E3 analysis: a K4 or K5 row that counts always has `rebooted` true, and
        # a boot id of the wake whenever the wake's child ended with 0. Here only the wake's child
        # cannot read the boot id: the file is away from the start of the wake until `resume` ends.
        for kind in ("K4", "K5"):
            with SCRATCH.case(f"e3_d6_{kind.lower()}") as d, short_link(d) as short:
                run = self.new_run(d, short)
                rc = run.run(f"{kind}.P2.adopt*1", "--external", f"{kind}={sys.executable} {TESTS / 'e3_fake_reset.py'}",
                             "--p2-steps", "fdatasync journal")
                self.assertEqual(rc, -signal.SIGKILL, run.text)
                resume = subprocess.Popen([sys.executable, "-m", "benchmarks.e3_crash", "resume", "--out", str(run.out)],
                                          cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.addCleanup(lambda p=resume: p.poll() is None and p.kill())
                started = run.out / "trials" / "c01-t0001" / e3.WAKE_STARTED_FILE
                deadline = time.monotonic() + 120
                while not started.exists() and resume.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.001)
                os.rename(run.boot_file, d / "boot_id.away")   # the driver has read it; the wake's child has not
                rc = resume.wait(timeout=600)
                os.rename(d / "boot_id.away", run.boot_file)
                (row,) = run.rows()
                agents = run.agents(row["trial_id"])
                print(f"RESULT {kind}, no boot id for the wake's child only: resume exit {rc}, row ({row['void_why']!r}, "
                      f"order_ok {row['order_ok']}, rebooted {row['rebooted']}, wake_rc {row['wake_rc']}, boot_id_wake "
                      f"{row['boot_id_wake']!r}, outcomes {row['outcomes']}), agent outcomes "
                      f"{sorted({a['outcome'] for a in agents.values()})}, cell {run.cells()[0]['verdict']}", file=sys.stderr)
                self.assertEqual((row["wake_rc"], row["boot_id_wake"]), (0, ""), "the wake ended well and wrote no boot id")
                self.assertEqual((row["void"], row["void_why"], row["order_ok"], row["outcomes"], row["void_defect"]),
                                 (True, "interrupt_unproved", False, {}, False))
                self.assertIs(row["rebooted"], True, "the driver read two boot ids that differ")
                self.assertEqual((rc, run.cells()[0]["verdict"]), (e3.EXIT_FINDINGS, "void"))
                self.out_passes_the_leak_rule(run)

    def test_a_dead_driver_and_a_boot_that_cannot_be_read(self) -> None:
        # A kind that is not external: the driver died at the hook, and `resume` cannot read the
        # boot. The trial is void (`driver_restarted`) and says no reboot. No session number is
        # used, and what carries the trial's tag is still ended and counted. The cell has no
        # trial that counts, so the plan ends with 6, also with the stop rule on (the default).
        with SCRATCH.case("e3_d2") as d, short_link(d) as short:
            run = self.new_run(d, short)
            driver = subprocess.Popen(run.command("K3.P2.adopt*1,none*1", "--p2-steps", "fdatasync journal",
                                                  frozen=1, live=0),
                                      cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      env={**os.environ, "E3_TEST_HOLD": "at_hook"})
            self.addCleanup(lambda p=driver: p.poll() is None and p.kill())
            deadline = time.monotonic() + 300
            while (e3.load_state(run.out) or {}).get("phase") != "at_hook" and time.monotonic() < deadline:
                time.sleep(0.01)
            driver.kill()
            driver.wait()
            run.remember_run_id()
            before = len(stop_tagged(run))   # stopped and alive: what the cleanup can see
            os.rename(run.boot_file, d / "boot_id.away")
            rc = run.resume()
            rows = run.rows()
            print(f"RESULT a dead driver, no boot id at resume: tagged before {before}, resume exit {rc}, rows "
                  f"{[(r['cell'], r['void_why'], r['rebooted'], r['leftovers_ended'], r['leftover_after'], r['leftover_unproved']) for r in rows]}"
                  f", cells {[c['verdict'] for c in run.cells()]}, tagged after {len(tagged_of(run))}", file=sys.stderr)
            self.assertGreater(before, 0)
            self.assertEqual([(r["void"], r["void_why"], r["rebooted"], r["leftover_unproved"]) for r in rows],
                             [(True, "driver_restarted", False, 0), (False, "", False, 0)], run.text)
            self.assertEqual(rows[0]["leftovers_ended"], before, "found by the tag, with no session number")
            self.assertEqual(tagged_of(run), [])
            self.assertEqual(([c["verdict"] for c in run.cells()], rc), (["void", "ok"], e3.EXIT_FINDINGS))
            self.assertEqual(run.resume(), e3.EXIT_FINDINGS)

    def test_a_failed_check_alone_makes_a_void_trial_a_finding(self) -> None:
        # The guest's mark file says another state than
        # its variable (the check `split`), in a void trial with no defect outcome. The trial row
        # keeps the failed check by name; the cell counts no check of a void trial.
        with SCRATCH.case("e3_d4") as d, short_link(d) as short:
            run = self.new_run(d, short)
            self.external(run, "K4.P2.adopt*1,none*1", "--p2-steps", "fdatasync journal",
                          env={"E3_FAKE_RESET_SPLIT_MARK": "1", "E3_STANDIN_CLOCK_AHEAD_MS": "3600000"})
            rc = run.resume()
            (row,) = run.rows()
            agents = run.agents(row["trial_id"])
            target, cell = agents[row["target"]], run.cells()[0]
            print(f"RESULT a failed check alone: resume exit {rc}, row ({row['void_why']!r}, void_defect "
                  f"{row['void_defect']}, defect {row['defect']}, outcomes {row['outcomes']}, checks "
                  f"{row['checks_failed']}), agent outcomes {sorted({a['outcome'] for a in agents.values()})}, target "
                  f"var {target['var_n']} file {target['file_n']}, cell ({cell['verdict']}, checks "
                  f"{cell['checks_failed']}, void_defects {cell['void_defects']})", file=sys.stderr)
            self.assertFalse({a["outcome"] for a in agents.values()} & set(e3.DEFECTS), "no defect outcome")
            self.assertEqual((target["var_n"], target["file_n"]), ("1", "9"))
            self.assertEqual((rc, row["void_why"], row["void_defect"], row["defect"], row["outcomes"]),
                             (e3.EXIT_DEFECT, "interrupt_unproved", True, False, {}), run.text)
            self.assertEqual(row["checks_failed"], {"split": 1, "agent_id": 0}, "by name, with its count")
            self.assertEqual((cell["verdict"], cell["checks_failed"], cell["void_defects"]), ("void", 0, 1))
            self.assertEqual(row["data_kept"], f"t/{row['trial_id']}")

    def test_a_driver_that_died_in_a_build(self) -> None:
        with SCRATCH.case("e3_died") as d, short_link(d) as short:
            run = self.new_run(d, short)
            driver = subprocess.Popen(run.command("none*2"), cwd=str(REPO), stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL)
            partial = run.out / "trials" / "c01-t0001" / "partial.json"
            deadline = time.monotonic() + 60
            while not (e3.read_json(partial) or {}).get("sids") and time.monotonic() < deadline:
                time.sleep(0.005)
            driver.kill()
            driver.wait()
            self.assertEqual(e3.load_state(run.out)["phase"], "build")
            rc = run.resume()
            self.assertEqual(rc, 0, run.text)
            rows = run.rows()
            print(f"RESULT driver killed in a build, then `resume`: "
                  f"{[(r['trial_id'], r['void'], r['void_why'], r['target_outcome']) for r in rows]}", file=sys.stderr)
            self.assertEqual([(r["trial_id"], r["void"], r["void_why"], r["target_outcome"]) for r in rows],
                             [("c01-t0001", True, "driver_restarted", ""), ("c01-t0002", False, "", "new")])
            self.assertEqual(no_process_of(run), [], "the child of the dead driver was ended")

    def test_a_state_file_that_is_cut(self) -> None:
        with SCRATCH.case("e3_cut") as d, short_link(d) as short:
            run = self.new_run(d, short)
            self.assertEqual(run.run("none*2"), 0, run.text)
            state = run.out / e3.STATE_FILE
            whole = state.read_bytes()
            before = json.loads((run.out / (e3.STATE_FILE + ".prev")).read_text())
            self.assertEqual((json.loads(whole)["done"], before["done"]), (True, False), "the copy is the write before")
            # A write that was cut in the middle: half a file under the name, and half a file under the new name.
            state.write_bytes(whole[:len(whole) // 2])
            (run.out / (e3.STATE_FILE + ".tmp")).write_bytes(whole[:len(whole) // 3])
            got = e3.load_state(run.out)
            self.assertEqual((got["done"], got["next"], got["phase"]), (False, before["next"], before["phase"]))
            rc = run.resume()
            self.assertEqual(rc, 0, run.text)
            print(f"RESULT cut state file: resume exit {rc}, rows {len(run.rows())}, done "
                  f"{e3.load_state(run.out)['done']}", file=sys.stderr)
            self.assertEqual(len(run.rows()), 2, "the rows say what is done: no trial ran again")
            self.assertTrue(json.loads(state.read_text())["done"])
            self.assertFalse((run.out / (e3.STATE_FILE + ".tmp")).exists())
            # A cut file never becomes the copy: the copy stays the last whole state.
            prev = run.out / (e3.STATE_FILE + ".prev")
            e3.save_state(run.out, e3.load_state(run.out))
            self.assertTrue(json.loads(prev.read_text())["done"])
            state.write_bytes(whole[:10])
            e3.save_state(run.out, e3.load_state(run.out))
            self.assertTrue(json.loads(prev.read_text())["done"])
            self.assertTrue(json.loads(state.read_text())["done"])
            # Both unreadable: said, with its own exit code.
            for name in (e3.STATE_FILE, e3.STATE_FILE + ".prev"):
                (run.out / name).write_bytes(b"{")
            self.assertEqual(run.resume(), 4)

    def test_the_experiment_id_of_a_real_run(self) -> None:
        from unittest import mock

        from copack_agents import provenance

        # E3's planned id, and the id of its smoke launch, as the kit's lane sets them.
        for exp in ("E62", "E62s"):
            with mock.patch.dict(os.environ, {"COPACK_EXPERIMENT_ID": exp}):
                self.assertEqual(provenance.experiment_id(), exp)
        with SCRATCH.case("e3_exp") as d, short_link(d) as short:
            run = self.new_run(d, short)
            patterns = d / "leak-patterns.txt"
            patterns.write_text("")   # an empty file is valid
            # A planned id with no pattern file, and an id that is not one: nothing starts.
            for env in ({"COPACK_EXPERIMENT_ID": "E62", "COPACK_LEAK_PATTERNS_FILE": ""},
                        {"COPACK_EXPERIMENT_ID": "E6", "COPACK_LEAK_PATTERNS_FILE": str(patterns)}):
                self.assertEqual(run.run("none*1", env=env, frozen=0, live=0), 2, run.text)
                self.assertFalse((run.out / e3.STATE_FILE).exists())
            rc = run.run("none*1", frozen=0, live=0,
                         env={"COPACK_EXPERIMENT_ID": "E62s", "COPACK_LEAK_PATTERNS_FILE": str(patterns)})
            self.assertEqual(rc, 0, run.text)
            (row,) = run.rows()
            print(f"RESULT a run under a planned id: exp {row['exp']}, target {row['target_outcome']}", file=sys.stderr)
            self.assertEqual((row["exp"], e3.load_state(run.out)["exp"], row["target_outcome"]), ("E62s", "E62s", "new"))
            self.files_fit(run, row["trial_id"])

    # --- the report of a lost live period (lost_period_marks) ---

    def test_a_new_coordinator_that_reports_what_a_restart_lost(self) -> None:
        from copack_agents.fc_coordinator import FCCoordinator

        # The tree's coordinator, when it has the setting, and the stand-in.
        for extra in (((),) if e3.takes_lost_period_marks(FCCoordinator) else ()) + (MARKS,):
            with self.subTest(coordinator="stand-in" if extra else "the tree's"):
                self.reports_what_a_restart_lost(extra)

    def reports_what_a_restart_lost(self, extra: tuple[str, ...]) -> None:
        with SCRATCH.case("e3_marks") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("K3.P2.adopt*1,K3.P2.default*1,K2.P1.adopt*1,none*1", "--lost-period-marks", *extra,
                         "--p2-steps", "fdatasync journal")
            self.assertEqual(rc, 0, run.text)
            rows = run.rows()
            for row in rows:
                self.check_row(run, row)
            print(f"RESULT lost_period_marks on, {'the stand-in' if extra else 'the tree' + chr(39) + 's coordinator'}: "
                  f"{[(r['cell'], r['outcomes'], r['restart_losses']) for r in rows]}", file=sys.stderr)
            self.assertTrue(e3.load_state(run.out)["options"]["lost_period_marks"])
            self.assertEqual(rows[0]["outcomes"], {"target": {"old_reported": 1}, "frozen": {"new": 2},
                                                   "live": {"old_reported": 1}})
            self.assertEqual(rows[1]["outcomes"], {"target": {"fresh_reported": 1}, "frozen": {"fresh_reported": 2},
                                                   "live": {"fresh_reported": 1}})
            self.assertEqual(rows[2]["outcomes"]["target"], {"old_reported": 1})
            self.assertEqual(rows[3]["outcomes"], {"target": {"new": 1}, "frozen": {"new": 2}, "live": {"new": 1}})
            self.assertEqual([r["restart_losses"] for r in rows], [2, 4, 2, 0])
            self.assertEqual([r["lost_period_marks"] for r in rows], [True] * 4)
            self.assertEqual([r["checks_failed"]["false_report"] for r in rows], [0] * 4)
            agents = run.agents(rows[0]["trial_id"])
            self.assertEqual((agents["a004"]["restart_loss"], agents["a004"]["restart_loss_gen"],
                              agents["a004"]["snapshot_gen"], agents["a004"]["flagged"]), ("live_period", 1, 1, False))
            self.assertEqual((agents["a001"]["restart_loss"], agents["a001"]["restart_loss_gen"]), (None, None))
            fresh = run.agents(rows[1]["trial_id"])["a004"]
            self.assertEqual((fresh["restart_loss"], fresh["restart_loss_gen"], fresh["snapshot_gen"]), ("all_state", 0, 0))
            # The cells expect the reports, so every cell is as expected.
            self.assertEqual([c["verdict"] for c in run.cells()], ["ok"] * 4)
            self.assertIn("target: fresh, reported: 1 of 1 trial(s)", (run.out / e3.TABLE_FILE).read_text())

    def test_a_report_where_nothing_was_lost_is_a_failed_check(self) -> None:
        with SCRATCH.case("e3_false_report") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # a001 is frozen and committed: nothing of it is lost. The stand-in reports a loss
            # for it, and for a004 the generation after the one that came back.
            rc = run.run("K3.P2.adopt*1", "--lost-period-marks", *MARKS, "--p2-steps", "fdatasync journal",
                         env={"E3_STANDIN_FALSE_REPORT": "a001", "E3_STANDIN_WRONG_GEN": "a004"})
            (row,) = run.rows()
            agents = run.agents(row["trial_id"])
            print(f"RESULT false reports: exit {rc}, checks {row['checks_failed']}, defect {row['defect']}, "
                  f"a001: {agents['a001']['detail']}; a004: {agents['a004']['detail']}", file=sys.stderr)
            self.assertEqual((rc, row["defect"], row["checks_failed"]["false_report"]), (3, True, 2))
            self.assertIn("the new state came back", agents["a001"]["detail"])
            self.assertIn("restart_loss_gen is 2, and generation 1 came back", agents["a004"]["detail"])
            self.assertEqual(run.cells()[0]["verdict"], "fail")

    def test_with_the_option_off_every_row_is_as_before(self) -> None:
        for extra in ((), MARKS):   # the coordinator of the tree, and the stand-in with the setting off
            with SCRATCH.case("e3_marks_off") as d, short_link(d) as short:
                run = self.new_run(d, short)
                rc = run.run("K3.P1.adopt*1", *extra, frozen=1, live=1)
                self.assertEqual(rc, 0, run.text)
                (row,) = run.rows()
                state = e3.load_state(run.out)
                got = {"trial": sorted(row), "agent": sorted(e3.read_lines(run.out / e3.AGENTS_FILE)[0]),
                       "cell": sorted(run.cells()[0]), "checks_failed": sorted(row["checks_failed"]),
                       "state": sorted(state)}
                self.assertEqual(got, {k: sorted(v) for k, v in KEYS_MARKS_OFF.items()}, extra)
                self.assertNotIn("lost_period_marks", state["options"])
                self.assertIs(row["lost_period_marks"], False)
                self.assertEqual(row["load"], "none")
                self.assertNotIn("restart_loss", e3.read_lines(run.out / e3.AGENTS_FILE)[0])
                self.assertEqual(row["outcomes"], {"target": {"old_silent": 1}, "frozen": {"new": 1},
                                                   "live": {"old_silent": 1}})
                self.assertNotIn("restart_loss", (run.out / "trials" / row["trial_id"] / "wake.jsonl").read_text())
        print("RESULT option off: the keys of the trial, agent and cell rows and of the state file are those of "
              "a run without the marks, with the tree's coordinator and with the stand-in", file=sys.stderr)

    def test_the_option_needs_a_coordinator_that_has_it(self) -> None:
        from copack_agents.fc_coordinator import FCCoordinator

        with SCRATCH.case("e3_marks_refused") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("none*1", "--lost-period-marks", frozen=0, live=0)
            if e3.takes_lost_period_marks(FCCoordinator):
                self.assertEqual(rc, 0, run.text)
            else:
                self.assertEqual(rc, 2, run.text)
                self.assertIn("no setting lost_period_marks", run.text)
                self.assertFalse((run.out / e3.STATE_FILE).exists())

    # --- the guest: a broken effect log, a mark whose folder sync failed ---

    def test_a_broken_effect_log_voids_the_trial(self) -> None:
        for where, plan in (("a002:2", "K3.P1.adopt*1"), ("a001:2", "K3.P1.adopt*1")):
            # a002:2 is in the build (the live agent's second period). a001 is frozen with mark 1,
            # so a001:2 is at the wake: the step that it asks for next.
            with SCRATCH.case("e3_log_broken") as d, short_link(d) as short:
                run = self.new_run(d, short)
                rc = run.run(plan, *MARKS, frozen=1, live=1, env={"E3_STANDIN_BREAK_LOG": where})
                self.assertEqual(rc, e3.EXIT_FINDINGS, f"the cell's one trial is void\n{run.text}")
                (row,) = run.rows()
                broken = e3.read_json(run.out / "trials" / row["trial_id"] / e3.BROKEN_LOG_FILE)
                print(f"RESULT effect log broken at {where}: void={row['void']} {row['void_why']}, outcomes "
                      f"{row['outcomes']}, {broken['error']}", file=sys.stderr)
                self.assertEqual((row["void"], row["void_why"], row["outcomes"], row["defect"]),
                                 (True, "effect_log_broken", {}, False))
                self.assertEqual((broken["agent"], row["leftover_after"]), (where.split(":")[0], 0))
                # The file holds a whole line of the request that got no answer; nothing of it counts.
                lines = e3.read_lines(run.out / "trials" / row["trial_id"] / "effects.jsonl")
                self.assertIn((where.split(":")[0], int(where.split(":")[1])), [(r["agent"], r["n"]) for r in lines])
                self.assertEqual(run.cells()[0]["verdict"], "void")
                self.assertEqual(no_process_of(run), [])

    def test_a_mark_whose_folder_sync_failed_is_a_mark(self) -> None:
        with SCRATCH.case("e3_mark_dir_sync") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("none*1", frozen=1, live=0, env={"E3_STANDIN_MARK_DIR_SYNC": "a002:2"})
            self.assertEqual(rc, 0, run.text)
            (row,) = run.rows()
            answered = [e for e in run.ledger(row["trial_id"], "a002") if e["ev"] == "mark_answered"]
            print(f"RESULT ERR mark_dir_sync: replies {[e['reply'] for e in answered]}, target {row['target_outcome']}",
                  file=sys.stderr)
            self.assertEqual([e["reply"] for e in answered], ["OK a002 1", "ERR mark_dir_sync 5"])
            self.assertEqual((row["void"], row["target_outcome"], row["defect"]), (False, "new", False))
            self.assertEqual(run.agents(row["trial_id"])["a002"]["mark_ram"], 2)

    # --- the reset step's exit codes, and its check after the boot ---

    def test_the_exit_code_of_the_external_command(self) -> None:
        with SCRATCH.case("e3_external_rc") as d, short_link(d) as short:
            run = self.new_run(d, short)
            t0 = time.monotonic()
            # 3 and 4: refused, nothing triggered. 5: it waited for the host itself. The driver's own wait is 120 s.
            rc = run.run("K4.P1.adopt*1,K4.P1.adopt*1,K5.P1.adopt*1,none*1", "--external", "K4=exit 3",
                         "--external", "K5=exit 5", "--no-stop-on-defect", frozen=0, live=0)
            wall = time.monotonic() - t0
            rows = run.rows()
            print(f"RESULT external exit codes: exit {rc} after {wall:.1f} s: "
                  f"{[(r['cell'], r.get('external_rc'), r['void_why']) for r in rows]}", file=sys.stderr)
            self.assertEqual(rc, 5, run.text)
            self.assertEqual([(r.get("external_rc"), r["void_why"]) for r in rows],
                             [(3, "external_refused"), (3, "external_refused"), (5, "external_did_not_stop_host")])
            self.assertLess(wall, 100.0, "no wait of 120 s after a refusal, and no second one after code 5")
            self.assertEqual([r["leftover_after"] for r in rows], [0, 0, 0])
            self.assertEqual([r["after_boot"] for r in rows], ["", "", ""])
            self.assertEqual(no_process_of(run), [])

    def test_a_trial_folder_and_its_name_are_synced(self) -> None:
        with SCRATCH.case("e3_dir_sync") as d:
            from unittest import mock

            calls: list[Path] = []
            with mock.patch.object(e3, "sync_dir", side_effect=calls.append):
                e3.make_trial_dir(d / "out" / "trials" / "c01-t0001")
                e3.make_trial_dir(d / "out" / "trials" / "c01-t0002")
                e3.Ledger(d / "out" / "trials" / "c01-t0002" / "ledger", "driver")
            self.assertEqual(calls, [d / "out", d / "out" / "trials", d / "out" / "trials",
                                     d / "out" / "trials" / "c01-t0002"])

    # --- a driver killed at the hook, and in the wake ---

    def test_a_driver_killed_at_the_hook_or_in_the_wake(self) -> None:
        for hold, phase in (("at_hook", "at_hook"), ("wake", "wake")):
            with SCRATCH.case(f"e3_killed_{hold}") as d, short_link(d) as short:
                run = self.new_run(d, short)
                driver = subprocess.Popen(run.command("K3.P2.adopt*1,none*1", "--p2-steps", "fdatasync journal"),
                                          cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                          env={**os.environ, "E3_TEST_HOLD": hold})
                self.addCleanup(lambda p=driver: p.poll() is None and p.kill())
                deadline = time.monotonic() + 300
                notes = run.out / "trials" / "c01-t0001" / "partial.json"
                sids = 2 if hold == "wake" else 1   # the wake's child is in the notes before the hold
                while ((e3.load_state(run.out) or {}).get("phase") != phase
                       or len((e3.read_json(notes) or {}).get("sids", [])) < sids) and time.monotonic() < deadline:
                    time.sleep(0.01)
                partial = e3.read_json(notes)
                left_before = no_process_of(run)
                driver.kill()
                driver.wait()
                self.assertEqual(e3.load_state(run.out)["phase"], phase)
                if hold == "at_hook":
                    # The helper is stopped at its step and the coordinator waits for it.
                    stopped = [pid for pid, _name in left_before if (e3.proc_stat(pid) or ("", "", 0))[1] in "Tt"]
                    self.assertTrue(stopped, left_before)
                else:
                    self.assertEqual(len(partial["sids"]), 2, "the build's child and the wake's child")
                rc = run.resume()
                self.assertEqual(rc, e3.EXIT_FINDINGS, f"the first cell's one trial is void\n{run.text}")
                rows = run.rows()
                print(f"RESULT driver killed {hold}: {len(left_before)} process(es) of the trial left by it, then "
                      f"`resume`: {[(r['trial_id'], r['void_why'], r['target_outcome'], r['leftovers_ended']) for r in rows]}",
                      file=sys.stderr)
                self.assertEqual([(r["void"], r["void_why"], r["outcomes"]) for r in rows[:1]],
                                 [(True, "driver_restarted", {})])
                self.assertGreater(rows[0]["leftovers_ended"], 0, "resume ended what the dead driver left")
                self.assertEqual((rows[1]["void"], rows[1]["target_outcome"]), (False, "new"))
                self.assertEqual(no_process_of(run), [])

    # --- more cases, each with its smallest input ---

    def test_a_committed_state_that_comes_back_fresh_is_lost(self) -> None:
        with SCRATCH.case("e3_m1") as d, short_link(d) as short:
            run = self.new_run(d, short)
            self.external(run, "K4.P2.adopt*1,none*1", "--p2-steps", "fdatasync journal",
                          env={"E3_FAKE_RESET_DROP_AGENT": "a001"})
            rc = run.resume()
            rows = run.rows()
            agent = run.agents(rows[0]["trial_id"])["a001"]
            print(f"RESULT fresh after a commit: resume exit {rc}, outcomes {rows[0]['outcomes']}, a001 {agent['outcome']}: "
                  f"{agent['detail']}", file=sys.stderr)
            self.assertEqual((rc, len(rows), rows[0]["defect"]), (e3.EXIT_DEFECT, 1, True))
            self.assertEqual(rows[0]["outcomes"]["frozen"], {"committed_lost": 1, "new": 1})
            self.assertEqual((agent["mark_committed"], agent["var_agent"]), (1, "-"))
            self.assertEqual(run.cells()[0]["verdict"], "fail")

    def test_the_commit_of_a_continued_orphan_is_in_the_ledger(self) -> None:
        with SCRATCH.case("e3_m2") as d, short_link(d) as short:
            run = self.new_run(d, short)
            rc = run.run("K2.P2.cont.adopt*1,K2.PC.cont.adopt*1", "--p2-steps", "fdatasync journal")
            self.assertEqual(rc, 0, run.text)
            for row in run.rows():
                self.check_row(run, row)
                lines = [(e["n"], e["how"]) for e in run.ledger(row["trial_id"], row["target"])
                         if e["ev"] == "commit_reached"]
                print(f"RESULT {row['cell']}: disk_gen {row['disk_gen']}, commit lines {lines}, target "
                      f"{row['target_outcome']}", file=sys.stderr)
                self.assertEqual(lines, [(1, "freeze_entry"), (2, "orphan")])
                self.assertEqual((row["commit_reached"], row["target_outcome"]), (True, "new"))
        # The same ledger with the old state that came back: a lost commit, not "old, silent".
        lost = e3.classify_agent(AGENT, ledger(commits=(1, 2)), woke("1", S1), policy="adopt")
        self.assertEqual(lost["outcome"], "committed_lost")

    def test_an_interruption_that_is_not_proved_is_void(self) -> None:
        with SCRATCH.case("e3_m3_clock") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # The helper's stamp is 1 h ahead: the hook comes after the signal by the stamps.
            rc = run.run("K3.P2.adopt*1,K1.P2*1,none*1", "--p2-steps", "fdatasync journal", "--no-stop-on-defect",
                         env={"E3_STANDIN_CLOCK_AHEAD_MS": "3600000"})
            rows = run.rows()
            print(f"RESULT clock ahead: exit {rc}, {[(r['cell'], r['void_why'], r['order_ok']) for r in rows]}, "
                  f"cells {[c['verdict'] for c in run.cells()]}", file=sys.stderr)
            self.assertEqual([(r["void"], r["void_why"], r["order_ok"]) for r in rows[:2]],
                             [(True, "interrupt_unproved", False)] * 2)
            self.assertEqual([r["void_defect"] for r in rows], [False] * 3, "nothing in their files is a defect")
            self.assertEqual([c["verdict"] for c in run.cells()], ["void", "void", "ok"])
            # Two cells have no trial that counts, so the plan is not "all fine".
            self.assertEqual(rc, e3.EXIT_FINDINGS, run.text)
            self.assertEqual(run.resume(), e3.EXIT_FINDINGS, "a plan that is done keeps its code")
        with SCRATCH.case("e3_m3_same_boot") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # The command ended the driver, and the host did not go down: no reset is behind the trial.
            self.external(run, "K4.P2.adopt*1,none*1", "--p2-steps", "fdatasync journal",
                          env={"E3_FAKE_RESET_SAME_BOOT": "1"})
            rc = run.resume()
            rows = run.rows()
            print(f"RESULT K4 in the same boot: resume exit {rc}, {[(r['cell'], r['void_why']) for r in rows]}",
                  file=sys.stderr)
            self.assertEqual((rc, [(r["void"], r["void_why"]) for r in rows]),
                             (e3.EXIT_HOST_UP, [(True, "external_did_not_stop_host")]))
            self.assertIs(rows[0]["rebooted"], False, "`resume` in the boot of the build: the host did not reboot")
            self.assertEqual(run.resume(), e3.EXIT_HOST_UP, "a plan that a command stopped stays 5")

    def test_a_wake_that_could_not_run_counts_as_no_wake(self) -> None:
        with SCRATCH.case("e3_m4") as d, short_link(d) as short:
            run = self.new_run(d, short)
            self.external(run, "K4.P2.adopt*1,none*1", "--p2-steps", "fdatasync journal",
                          env={"E3_FAKE_RESET_DROP_GOLDEN": "1"})
            rc = run.resume()
            rows = run.rows()
            row = rows[0]
            print(f"RESULT a wake that could not run: resume exit {rc}, void {row['void']}, outcomes {row['outcomes']}, wake_rc "
                  f"{row['wake_rc']}, kept {row['data_kept']}", file=sys.stderr)
            self.assertEqual((rc, row["void"], row["defect"]), (e3.EXIT_DEFECT, False, True))
            self.assertEqual(row["outcomes"], {"target": {"no_wake": 1}, "frozen": {"no_wake": 2},
                                               "live": {"no_wake": 1}})
            self.assertNotIn(row["wake_rc"], (0, None))
            self.assertEqual(row["data_kept"], f"t/{row['trial_id']}")
            self.assertEqual(run.cells()[0]["verdict"], "fail")

    def test_a_driver_that_dies_around_the_row(self) -> None:
        # (a) Killed after the wake, before the row: resume writes the real row from the files.
        with SCRATCH.case("e3_m5a") as d, short_link(d) as short:
            run = self.new_run(d, short)
            driver = subprocess.Popen(run.command("K3.P2.adopt*1,none*1", "--p2-steps", "fdatasync journal"),
                                      cwd=str(REPO), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      env={**os.environ, "E3_TEST_HOLD": "row"})
            self.addCleanup(lambda p=driver: p.poll() is None and p.kill())
            deadline = time.monotonic() + 300
            while (e3.load_state(run.out) or {}).get("phase") != "row" and time.monotonic() < deadline:
                time.sleep(0.01)
            driver.kill()
            driver.wait()
            rc = run.resume()
            rows = run.rows()
            print(f"RESULT (a): resume exit {rc}, {[(r['trial_id'], r['void_why'], r['target_outcome']) for r in rows]}",
                  file=sys.stderr)
            self.assertEqual(rc, 0, run.text)
            self.assertEqual([(r["void"], r["target_outcome"]) for r in rows], [(False, "old_silent"), (False, "new")])
            self.assertEqual(len(run.agents(rows[0]["trial_id"])), 4)
        with SCRATCH.case("e3_m5bc") as d, short_link(d) as short:
            run = self.new_run(d, short)
            self.assertEqual(run.run("none*3", frozen=1, live=0), 0, run.text)
            raw = json.loads((run.out / e3.STATE_FILE).read_text())
            rows = run.rows()
            # (c) The row of trial 3 is gone and its agent rows are there: resume must not double them.
            (run.out / e3.TRIALS_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
            # (b) Trial 2's row holds a defect, and the state points at it as if the driver died after the row.
            rows[1].update(defect=True, target_outcome="committed_lost")
            (run.out / e3.TRIALS_FILE).write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
            (run.out / e3.STATE_FILE).write_text(json.dumps({**raw, "next": 1, "phase": "idle", "done": False}))
            rc = run.resume()
            print(f"RESULT (b): resume exit {rc}, stop {e3.load_state(run.out)['stop']!r}, rows {len(run.rows())}",
                  file=sys.stderr)
            self.assertEqual((rc, len(run.rows())), (e3.EXIT_DEFECT, 2), "the stop rule of a row that was there")
            (run.out / e3.TRIALS_FILE).write_text("".join(json.dumps(r) + "\n" for r in run.rows()[:1]
                                                          + [{**rows[1], "defect": False, "target_outcome": "new"}]))
            (run.out / e3.STATE_FILE).write_text(json.dumps({**raw, "next": 2, "phase": "row", "done": False}))
            rc = run.resume()
            agents = run.agents("c01-t0003")
            print(f"RESULT (c): resume exit {rc}, rows {[r['trial_id'] for r in run.rows()]}, agent rows of "
                  f"trial 3: {len(agents)} of {sum(1 for r in e3.read_lines(run.out / e3.AGENTS_FILE) if r['trial_id'] == 'c01-t0003')}",
                  file=sys.stderr)
            self.assertEqual(rc, 0, run.text)
            self.assertEqual([r["trial_id"] for r in run.rows()], ["c01-t0001", "c01-t0002", "c01-t0003"])
            self.assertEqual(sum(1 for r in e3.read_lines(run.out / e3.AGENTS_FILE) if r["trial_id"] == "c01-t0003"), 2)
            self.assertFalse(run.rows()[2]["void"], "its wake had finished: the real row")

    def test_a_session_number_is_no_proof(self) -> None:
        with SCRATCH.case("e3_m6") as d, short_link(d) as short:
            run = self.new_run(d, short)
            driver = subprocess.Popen(run.command("none*2", frozen=1, live=0), cwd=str(REPO),
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            notes = run.out / "trials" / "c01-t0001" / "partial.json"
            deadline = time.monotonic() + 60
            while not (e3.read_json(notes) or {}).get("sids") and time.monotonic() < deadline:
                time.sleep(0.005)
            driver.kill()
            driver.wait()
            self.end_processes(run)
            # The trial's session is gone, and its number now names a process of another session
            # (this stands for a pid that is used again).
            other = subprocess.Popen(["sleep", "300"], start_new_session=True)
            self.addCleanup(lambda: (other.kill(), other.wait()))
            partial = e3.read_json(notes)
            e3.write_synced(notes, {**partial, "sids": [other.pid]})
            rc = run.resume()
            rows = run.rows()
            print(f"RESULT a session number: resume exit {rc}, {rows[0]['void_why']}, ended {rows[0]['leftovers_ended']}, the other "
                  f"process is alive: {other.poll() is None}", file=sys.stderr)
            self.assertEqual((rc, rows[0]["leftovers_ended"], other.poll()), (0, 0, None))
        with SCRATCH.case("e3_m6_unproved") as d, short_link(d) as short:
            run = self.new_run(d, short)
            driver = subprocess.Popen(run.command("none*2", frozen=1, live=0), cwd=str(REPO),
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            notes = run.out / "trials" / "c01-t0001" / "partial.json"
            deadline = time.monotonic() + 60
            while not (e3.read_json(notes) or {}).get("sids") and time.monotonic() < deadline:
                time.sleep(0.005)
            driver.kill()
            driver.wait()
            self.end_processes(run)
            # Session 1: its processes are another user's, so their environment cannot be read.
            e3.write_synced(notes, {**e3.read_json(notes), "sids": [1]})
            if not e3.session_pids([1]) or e3.has_tag(e3.session_pids([1])[0][0], "x") is not None:
                self.skipTest("no process of session 1 whose environment this user cannot read")
            rc = run.resume()
            (row,) = run.rows()
            print(f"RESULT unproved: resume exit {rc}, unproved {row['leftover_unproved']}, ended "
                  f"{row['leftovers_ended']}", file=sys.stderr)
            self.assertEqual((rc, row["leftovers_ended"]), (e3.EXIT_UNPROVED, 0))
            self.assertGreater(row["leftover_unproved"], 0)

    def test_the_count_the_lock_and_the_reboot(self) -> None:
        with SCRATCH.case("e3_notes") as d, short_link(d) as short:
            run = self.new_run(d, short)
            self.assertEqual(run.run("none*2", frozen=0, live=0), 0, run.text)
            # A second driver on the same OUT ends with its own code.
            self.assertTrue(e3.take_lock(run.out))
            self.assertEqual(run.resume(), e3.EXIT_LOCKED)
            os.close(e3._LOCK.pop())
            # A row that is gone is found before the plan is done.
            raw = json.loads((run.out / e3.STATE_FILE).read_text())
            (run.out / e3.TRIALS_FILE).write_text(json.dumps(run.rows()[1]) + "\n")
            (run.out / e3.STATE_FILE).write_text(json.dumps({**raw, "next": 2, "done": False}))
            self.assertEqual(run.resume(), e3.EXIT_ROWS)
            self.assertFalse(e3.load_state(run.out)["done"])
        with SCRATCH.case("e3_notes_reboot") as d, short_link(d) as short:
            run = self.new_run(d, short)
            # After a reboot a session number of the earlier boot is no candidate. A process that
            # carries the trial's tag is ended in any boot (on a real host a reboot leaves none).
            driver = subprocess.Popen(run.command("none*1", frozen=1, live=0), cwd=str(REPO),
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.monotonic() + 120
            while not (run.out / "trials" / "c01-t0001" / "built.json").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            driver.kill()
            driver.wait()
            before = no_process_of(run)
            for pid, _name in before:   # they stay as they are, stopped, until the cleanup ends them
                try:
                    os.kill(pid, signal.SIGSTOP)
                except ProcessLookupError:
                    pass   # it ended by itself between the look and the signal
            before = [p for p in before if e3.alive(p[0])]   # those that are there, all stopped now
            # Session 1 in the notes: in the boot of the build its processes, which this user cannot
            # read, would be counted as unproved (test_a_session_number_is_no_proof). After a reboot the number names nothing.
            notes = run.out / "trials" / "c01-t0001" / "partial.json"
            e3.write_synced(notes, {**e3.read_json(notes), "sids": [*e3.read_json(notes)["sids"], 1]})
            run.remember_run_id()
            # All that carries the trial's tag, in the child's session or not, stopped and alive. A
            # helper that started after `before` and ended by itself is not among them: the driver
            # cannot see it, and the count stays an equality.
            tagged = stop_tagged(run)
            run.reboot()
            rc = run.resume()
            rows = run.rows()
            print(f"RESULT after a reboot: {len(before)} process(es) of trial 1, resume exit {rc}, ended "
                  f"{rows[0]['leftovers_ended']}, unproved {rows[0]['leftover_unproved']}, still there "
                  f"{len([p for p in before if e3.alive(p[0])])}", file=sys.stderr)
            self.assertTrue(before)
            self.assertEqual((rows[0]["void_why"], rows[0]["leftovers_ended"], rows[0]["leftover_unproved"]),
                             ("driver_restarted", len(tagged), 0))
            self.assertIs(rows[0]["rebooted"], True, "void before any wake: the row still says what the host did")
            self.assertFalse([pid for pid, _ in before + tagged if e3.alive(pid)], "what carries the trial's tag is ended")
            self.assertEqual(rc, e3.EXIT_FINDINGS, "the plan's one trial is void")

    def test_refused_command_lines(self) -> None:
        with SCRATCH.case("e3_refused") as d, short_link(d) as short:
            run = self.new_run(d, short)
            run.out = run.data / "out"
            self.assertEqual(run.run("none*1"), 2)
            self.assertIn("--out is inside --data", run.text)
            run.out = d / "out"
            self.assertEqual(run.run("K1.P1*1"), 2)
            self.assertIn("at P1 the helper has not started", run.text)
            self.assertFalse((run.out / e3.STATE_FILE).exists(), "a refused plan starts nothing")
            self.assertEqual(run.run("none*1", "--recent", "3"), 2)
            self.assertEqual(run.run("none*1", "--p2-steps", "fsync dir (apply)"), 2)
            # Without --same-fs-ok the outside record must be on another file system than the drive under test.
            cmd = [w for w in run.command("none*1") if w != "--same-fs-ok"]
            done = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 2)
            self.assertIn("on one file system", done.stderr)

    def test_the_stand_in_helper_keeps_the_stops_rules(self) -> None:
        with SCRATCH.case("e3_helper") as d, short_link(d) as short:
            run = self.new_run(d, short)
            env = {**os.environ, "COPACK_FAULT_STOP_AT": "no such step", "COPACK_FAULT_STOP_MARKER": str(d / "m.json")}
            done = subprocess.run([str(run.helper)], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 2)
            self.assertIn("rename journal (COMMIT)", done.stderr)
            env.update(COPACK_FAULT_STOP_AT="fdatasync journal", COPACK_FAULT_STOP_MARKER="")
            self.assertEqual(subprocess.run([str(run.helper)], env=env, capture_output=True, timeout=60).returncode, 2)
            self.assertEqual(sorted(e3.STEPS_BEFORE_COMMIT + (e3.STEP_COMMIT_SYNC,) + e3.STEPS_AFTER_COMMIT),
                             sorted(__import__("e3_standin_helper").BEFORE_COMMIT
                                    + [__import__("e3_standin_helper").COMMIT_SYNC]
                                    + __import__("e3_standin_helper").AFTER_COMMIT))


# --- The verdict from made records: every outcome class, with no VM ----------------------------

S0, S1, S2, S3 = "0" * 16, "1" * 16, "2" * 16, "3" * 16
TWELVE = "1234567890" + "12"   # a number of 12 digits, made from parts so that no line of the file holds one
SUMS = {1: S1, 2: S2, 3: S3}
AGENT = {"agent": "a001", "k": 1, "role": "target"}


def ledger(marks: tuple[int, ...] = (1, 2), commits: tuple[int, ...] = (1,)) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = [{"ev": "forked", "sum": S0}]
    for n in marks:
        lines += [{"ev": "mark_sent", "n": n}, {"ev": "mark_answered", "n": n, "reply": f"OK a001 {n}"},
                  {"ev": "effect", "n": n, "reply": f"OK a001 {n} e{n} asked"}, {"ev": "sum", "n": n, "sum": SUMS[n]}]
        if n in commits:
            lines.append({"ev": "commit_reached", "n": n, "how": "freeze_entry"})
    return lines


def woke(var: str, total: str, *, flagged: bool = False, agent: str = "a001", file: str | None = None,
         check: str | None = None) -> dict[str, Any]:
    held = var if file is None else file
    mark = f"OK {agent} {var} {agent} {held} 7 /run/e3/mark" if var != "-" else "OK - - - - - /run/e3/mark"
    return {"ev": "wake", "agent": "a001", "woke": True, "flagged": flagged, "snapshot_gen": 1, "wake_ms": 1.0,
            "readmark": mark, "check": check or f"OK 16 16 1 {total}", "retry": "OK a001 9 e9 asked"}


class Verdict(unittest.TestCase):
    def outcome(self, obs: dict[str, Any] | None, **kw: Any) -> dict[str, Any]:
        return e3.classify_agent(AGENT, ledger(**kw), obs)

    def test_each_outcome_class(self) -> None:
        cases = [
            ("new", woke("2", S2), {}),
            ("new_flagged", woke("2", S2, flagged=True), {}),
            ("old_reported", woke("1", S1, flagged=True), {}),
            ("old_silent", woke("1", S1), {}),
            ("committed_lost", woke("1", S1), {"commits": (1, 2)}),
            ("committed_lost", woke("1", S1, flagged=True), {"commits": (1, 2)}),
            ("fresh", woke("-", S0), {"commits": ()}),   # nothing was committed: a fresh fork is no loss
            ("too_old", woke("1", S1), {"marks": (1, 2, 3)}),
            ("mixed", woke("2", S1), {}),                       # the mark of one state, the pages of another
            ("mixed", woke("1", "f" * 16), {}),                 # a sum that is no state's
            ("mixed", woke("2", S2, check="FAIL 9"), {}),       # a page with a wrong byte
            ("mixed", woke("-", S1), {}),                       # no mark, and pages that are not the fork's
            ("committed_lost", woke("-", S0), {}),              # state 1 was committed, the fork came back
            ("no_wake", None, {}),                              # the wake's child wrote no line for it
            ("mixed", woke("2", S2, agent="a009"), {}),         # another agent's snapshot
            ("mixed", woke("5", S2), {}),                       # a mark that the ledger never saw
            ("refused", {"ev": "wake", "agent": "a001", "woke": False, "wake_error": "SnapshotIntegrityError: no"}, {}),
            ("wake_timeout", {"ev": "wake", "agent": "a001", "woke": False, "wake_error": "AdmissionTimeoutError: late",
                              "wake_timed_out": True}, {}),
            ("wake_timeout", {"ev": "wake", "agent": "a001", "woke": True, "guest_error": "timeout: timed out",
                              "guest_timed_out": True}, {}),
            ("refused", {"ev": "wake", "agent": "a001", "woke": True, "guest_error": "SnapshotIntegrityError: pager"}, {}),
            ("wake_timeout", {k: v for k, v in {**woke("1", S1), "guest_timed_out": True,
                                                "guest_error": "timeout: timed out"}.items() if k != "check"},
             {}),                                          # the guest timed out at the page check
        ]
        # A wake that never started: no outcome (the trial is void, wake_incomplete).
        self.assertEqual(e3.classify_agent(AGENT, ledger(), None, wake_ran=False)["outcome"], "")
        # Under the default policy a fresh fork is expected also after a commit, and with a
        # report of all state it is fresh_reported; under adopt it is a lost commit.
        self.assertEqual(e3.classify_agent(AGENT, ledger(), woke("-", S0), policy="default")["outcome"], "fresh")
        self.assertEqual(e3.classify_agent(AGENT, ledger(), woke("-", S0), policy="adopt")["outcome"], "committed_lost")
        reported = {**woke("-", S0), "snapshot_gen": 0, "restart_loss": "all_state", "restart_loss_gen": 0}
        self.assertEqual(e3.classify_agent(AGENT, ledger(), reported, True, "default")["outcome"], "fresh_reported")
        self.assertEqual(e3.classify_agent(AGENT, ledger(), reported, True, "adopt")["outcome"], "committed_lost")
        seen = set()
        for want, obs, kw in cases:
            row = self.outcome(obs, **kw)
            self.assertEqual(row["outcome"], want, (obs, kw, row["detail"]))
            seen.add(want)
        # With lost_period_marks: what a new coordinator reports of a restart.
        marked = [
            ("old_reported", False, {**woke("1", S1), "restart_loss": "live_period", "restart_loss_gen": 1}),
            ("old_silent", False, {**woke("1", S1), "restart_loss": None, "restart_loss_gen": None}),
            ("new", True, {**woke("2", S2), "restart_loss": "live_period", "restart_loss_gen": 1}),  # nothing lost
            ("old_reported", True, {**woke("1", S1), "restart_loss": "live_period", "restart_loss_gen": 2}),
            ("old_silent", True, {**woke("1", S1), "restart_loss": "all_state", "restart_loss_gen": 0}),
            ("old_silent", True, {**woke("1", S1), "restart_loss": "lost?", "restart_loss_gen": 1}),
        ]
        for want, false_report, obs in marked:
            row = e3.classify_agent(AGENT, ledger(), obs, marks=True)
            self.assertEqual((row["outcome"], row["false_report"]), (want, false_report), (obs, row["detail"]))
            seen.add(want)
        for want, false_report, obs in [   # under the default policy: a fresh state
            ("fresh_reported", False, {**woke("-", S0), "snapshot_gen": 0, "restart_loss": "all_state",
                                       "restart_loss_gen": 0}),
            ("fresh", True, {**woke("-", S0), "snapshot_gen": 0, "restart_loss": "live_period", "restart_loss_gen": 0}),
        ]:
            row = e3.classify_agent(AGENT, ledger(), obs, marks=True, policy="default")
            self.assertEqual((row["outcome"], row["false_report"]), (want, false_report), (obs, row["detail"]))
            self.assertEqual((row["restart_loss"], row["restart_loss_gen"]), (obs["restart_loss"], obs["restart_loss_gen"]))
            seen.add(want)
        # With the option off, a record's report is not read, and the row has no field of it.
        off = e3.classify_agent(AGENT, ledger(), marked[0][2])
        self.assertEqual(off["outcome"], "old_silent")
        self.assertNotIn("restart_loss", off)
        print(f"RESULT outcome classes reached by made records: {sorted(seen - {''})}", file=sys.stderr)
        self.assertEqual(seen - {""}, set(e3.OUTCOMES), "every class is reached")
        self.assertEqual(set(e3.DEFECTS), {"committed_lost", "too_old", "mixed", "no_wake"})

    def test_a_defect_is_never_an_expected_outcome(self) -> None:
        for kind in e3.OWN_KINDS + e3.EXTERNAL_KINDS:
            for hook in ("",) + e3.HOOKS:
                for variant in ("",) + e3.VARIANTS:
                    for policy in ("", "adopt", "default"):
                        for marks in (False, True):
                            for role, outcomes in e3.expected_outcomes(kind, hook, variant, policy, marks).items():
                                self.assertFalse(set(outcomes) & set(e3.DEFECTS), (kind, hook, variant, policy, role))
        # The lost commit is a defect also where the old state would be the expected outcome.
        self.assertEqual(self.outcome(woke("1", S1), commits=(1, 2))["outcome"], "committed_lost")
        self.assertIn("old_silent", e3.expected_outcomes("K3", "P2", "", "adopt")["target"])

    def test_split_is_a_check_and_not_a_class(self) -> None:
        row = self.outcome(woke("2", S2, file="1"))
        self.assertEqual((row["outcome"], row["split"], row["var_n"], row["file_n"]), ("new", True, "2", "1"))
        self.assertNotIn("split", e3.OUTCOMES)
        self.assertFalse(self.outcome(woke("2", S2))["split"])
        self.assertFalse(self.outcome(woke("-", S0))["split"])

    def test_the_effect_log_ahead_of_the_guest(self) -> None:
        self.assertTrue(self.outcome(woke("1", S1))["effect_ahead"])
        self.assertTrue(self.outcome(woke("-", S0))["effect_ahead"])
        self.assertFalse(self.outcome(woke("2", S2))["effect_ahead"])

    def test_a_time_limit_anywhere_in_the_chain(self) -> None:
        from copack_agents.fc_coordinator import SnapshotIntegrityError

        try:
            try:
                raise subprocess.TimeoutExpired(["merge_diff"], 60.0)
            except subprocess.TimeoutExpired as exc:
                raise SnapshotIntegrityError("snapshot recovery could not finish") from exc
        except SnapshotIntegrityError as outer:
            self.assertTrue(e3.timed_out(outer), "a recovery that waited for a helper's lock")
        self.assertTrue(e3.timed_out(TimeoutError("late")))
        self.assertFalse(e3.timed_out(RuntimeError("refused")))

    def test_a_cut_last_line_is_not_a_line(self) -> None:
        with SCRATCH.case("e3_torn") as d:
            led = e3.Ledger(d / "ledger", "child")
            led.add("a001", "mark_sent", n=1)
            led.add("a001", "mark_answered", n=1, reply="OK a001 1")
            path = d / "ledger" / "a001.jsonl"
            with open(path, "ab") as f:
                f.write(b'{"ev": "commit_reached", "n": 1, "ho')   # the interruption cut this write
            lines = e3.read_lines(path)
            self.assertEqual([e["ev"] for e in lines], ["mark_sent", "mark_answered"])
            self.assertEqual(e3.classify_agent(AGENT, lines, None)["mark_committed"], 0, "half a commit line is no commit")
            self.assertTrue(all(e["by"] == "child" and e["mono_ms"] > 0 for e in lines))

    def test_no_file_holds_a_stamp_of_twelve_digits(self) -> None:
        # A host that is up for 512 s: its monotonic clock in ns has exactly 12 digits, and the
        # leak rule refuses such a number. After a reset of the host every trial is in that window.
        ns = 512_345_678_901
        self.assertRegex(str(ns), leak_check.ACCOUNT_RULE)
        self.assertEqual((e3.ns_to_ms(ns), e3.ns_to_ms(0), e3.ns_to_ms(1)), (512345.678901, 0, 0.000001))
        real = e3.time.monotonic_ns
        self.addCleanup(setattr, e3.time, "monotonic_ns", real)
        e3.time.monotonic_ns = lambda: ns
        with SCRATCH.case("e3_stamps") as d:
            led = e3.Ledger(d / "ledger", "driver")
            led.add("a001", "interrupt", kind="K3", what="SIGKILL", pid=7)
            e3.write_synced(d / "built.json", {"mono_ms": e3.mono_ms(), "agents": 1})
            # A record of the coordinator, which stamps in ns, as it goes into a file of the driver.
            entry = e3.stamps_in_ms({"agent_id": "a001", "kill_mono_ns": ns, "durable_mono_ns": ns + 5,
                                     "exit_mono_ns": 0, "loss_window_ms": 19.26716812345, "committed": True})
            self.assertEqual(entry, {"agent_id": "a001", "kill_mono_ms": 512345.678901,
                                     "durable_mono_ms": 512345.678906, "exit_mono_ms": 0,
                                     "loss_window_ms": 19.267168, "committed": True})
            e3.write_synced(d / "freeze-ended.json", {"committed": True, "error": "", "entry": entry})
            # The helper's marker has its stamp in ms: the driver takes it as it is.
            marker = d / "hook-1.json"
            marker.write_text('{"schema": "copack-helper-stop/1", "agent": "a001", "gen": 2, "step": "fdatasync journal", '
                              '"nth": 1, "pid": 7, "mono_ms": 512345.678901, "recover": false}\n')
            partial: dict[str, Any] = {"void_why": ""}
            driver = e3.Driver(d, {"options": {"standin_vm": "x", "cgroup_name": "c"}})
            line = driver._read_hook(marker, {"hook": "P2", "step": "fdatasync journal"}, partial, led, "a001", 1)
            self.assertEqual((line["pid"], partial["hook_mono_ms"], partial["void_why"]), (7, 512345.678901, ""))
            e3.write_synced(d / "partial.json", {**partial, "t0_mono_ms": e3.mono_ms()})
            seen = 0
            for path in sorted(d.rglob("*.json*")):
                text = path.read_text()
                self.assertNotRegex(text, leak_check.ACCOUNT_RULE, path.name)
                self.assertNotRegex(text, leak_check.DECIMAL_RULE, path.name)
                self.assertNotIn('_ns"', text, path.name)
                self.assertIn("512345.678901", text, path.name)
                for row in e3.read_lines(path):
                    leak_check.check_tree(row, where=path.name)
                    seen += 1
            self.assertEqual(seen, 6, "two ledger lines and four files")

    def test_guest_text_in_a_row_keeps_the_leak_rule(self) -> None:
        # Three made records: a READMARK error with a path, a mark of 12
        # digits, another agent with an at sign. The row holds `?` for a word that is not a
        # name or a number of the guest, and every row passes the rule once fitted.
        cases = [
            ("refused", {**woke("2", S2), "readmark": "ERR open /run/e3/mark failed 2"}),
            ("mixed", woke(TWELVE, S2)),
            ("mixed", woke("2", S2, agent="x@y")),
        ]
        for want, obs in cases:
            row = e3.classify_agent(AGENT, ledger(), obs)
            fitted, _changed = e3.fit_for_upload(row)
            leak_check.check_tree(fitted, where="agent row")
            print(f"RESULT guest text: outcome {row['outcome']}, var {row['var_agent']!r} {row['var_n']!r}, detail "
                  f"{fitted['detail']!r}", file=sys.stderr)
            self.assertEqual(row["outcome"], want, row["detail"])
        self.assertEqual([e3.guest_word(w) for w in ("a001", "17", "-", "x@y", TWELVE, "/run/e3/mark")],
                         ["a001", "17", "-", "?", "?", "?"])
        # A value that the rule refuses is replaced, never dropped.
        fitted, changed = e3.fit_for_upload({"detail": "open " + "/" + "srv/x/y failed", "n": int(TWELVE),
                                             "x": 1.123456789})
        self.assertEqual((set(fitted), changed), ({"detail", "n", "x"}, 3))
        self.assertEqual((fitted["n"], fitted["x"]), (leak_check.REDACTED, 1.123457))

    def test_a_retry_that_failed_and_a_cut_line_are_counted(self) -> None:
        # An agent that went back whose retry did not reach the log, and a cut line of
        # the log; and a double of a step other than the retry's is not "after a rollback".
        with SCRATCH.case("e3_retry_failed") as d:
            log = d / "effects.jsonl"
            line = {"agent": "a001", "n": 1, "effect_id": "e1", "applied": True, "double": False}
            log.write_text(json.dumps(line) + "\n" + json.dumps({**line, "effect_id": "e2", "double": True}) + "\n"
                           + '{"agent": "a001", "n": 2, "eff')
            went_back = {"agent": "a001", "outcome": "old_silent", "retry_step": 2, "retry_reply": "ERR effect_refused",
                         "no_answer_steps": {}, "effect_no_answer": 0}
            counts = e3.effect_counts(log, [went_back])
            self.assertEqual((counts["effects_retry_failed"], counts["effects_torn_lines"], counts["effects_doubles"],
                              counts["effects_doubles_after_rollback"], counts["effects_doubles_other"]), (1, 1, 1, 0, 1))
            plan = e3.expand_plan(e3.parse_plan("K3.P2.adopt*1", set()), ["s"], ["s"])
            cell = e3.cell_rows([trial_row(1, {"target": {"old_silent": 1}}, **counts)], plan)[0]
            self.assertEqual((cell["verdict"], cell["effects_retry_failed"], cell["effects_torn_lines"]),
                             ("unexpected", 1, 1))

    def test_a_failed_check_is_a_defect_of_the_trial(self) -> None:
        # A split (the guest's file and variable differ) fails the trial, not only the cell.
        with SCRATCH.case("e3_split_defect") as d:
            e3.write_synced(d / "trial.json", {"kind": "K3", "hook": "P2", "policy": "adopt", "agents": [AGENT]})
            (d / "ledger").mkdir()
            for line in ledger():
                e3.append_synced(d / "ledger" / "a001.jsonl", line)
            (d / e3.WAKE_STARTED_FILE).write_text("{}\n")
            e3.append_synced(d / "wake.jsonl", woke("1", S1, file="2"))
            e3.append_synced(d / "wake.jsonl", {"ev": "wake_done", "coordinator": "new"})
            part, _agents = e3.classify_trial(d)
            self.assertEqual((part["outcomes"], part["checks_failed"]["split"], part["defect"]),
                             ({"target": {"old_silent": 1}}, 1, True))

    def test_a_control_looks_at_every_agent(self) -> None:
        # A control in which an agent gives new_flagged fails.
        trial = {"kind": "none", "hook": "", "variant": "", "policy": ""}
        good = {"target_outcome": "new", "outcomes": {"target": {"new": 1}, "frozen": {"new": 2}}}
        self.assertTrue(e3.control_passes(trial, good))
        flagged = {**good, "outcomes": {"target": {"new": 1}, "frozen": {"new": 1, "new_flagged": 1}}}
        self.assertFalse(e3.control_passes(trial, flagged))
        self.assertFalse(e3.control_passes(trial, {**good, "target_outcome": "new_flagged"}))
        p3 = {"kind": "K3", "hook": "P3", "variant": "", "policy": "adopt"}
        self.assertTrue(e3.control_passes(p3, {"target_outcome": "new", "outcomes": {
            "target": {"new": 1}, "frozen": {"new": 2}, "live": {"old_silent": 1}}}))
        self.assertFalse(e3.control_passes({**p3, "policy": "default"}, good), "not a control")

    def test_a_time_limit_in_the_implicit_chain(self) -> None:
        # A time limit that is the context of an error, with no `from`.
        try:
            try:
                raise TimeoutError("late")
            except TimeoutError:
                raise RuntimeError("the wake failed")  # noqa: B904 - the implicit chain is the case
        except RuntimeError as exc:
            self.assertTrue(e3.timed_out(exc))
        # A cause set with no context (raised outside an except block).
        err = RuntimeError("the recovery failed")
        err.__cause__ = subprocess.TimeoutExpired(["merge_diff"], 60.0)
        self.assertIsNone(err.__context__)
        self.assertTrue(e3.timed_out(err))

    def test_a_signal_needs_the_trials_session_and_tag(self) -> None:
        # A stopped process of another session, or with no tag of the trial,
        # gets no signal: not as the helper at its hook, not as an orphan, not as a leftover.
        sleeper = subprocess.Popen(["sleep", "60"], start_new_session=True)
        self.addCleanup(lambda: (sleeper.kill(), sleeper.wait()))
        os.kill(sleeper.pid, signal.SIGSTOP)
        time.sleep(0.2)
        with SCRATCH.case("e3_session") as d:
            # The run's id is this test process's own: the search by tag must not meet another checkout's test.
            driver = e3.Driver(d, {"run_id": f"r{os.getpid()}",
                                   "options": {"standin_vm": "x", "cgroup_name": "c", "orphan_wait_s": 1}})
            self.assertTrue(driver._stopped(sleeper.pid, sleeper.pid), "the session alone matches")
            self.assertFalse(driver._stopped(sleeper.pid, sleeper.pid + 1), "another session")
            self.assertFalse(driver._stopped(sleeper.pid, sleeper.pid, driver.tag("c01-t0001")), "no tag")
            partial = {"orphan": "", "interrupts": 0, "interrupt_what": ""}
            led = e3.Ledger(d / "ledger", "driver")
            driver._orphan({"variant": "kill", "trial_id": "c01-t0001"}, sleeper.pid, sleeper.pid, partial, led, "a001")
            self.assertEqual(partial["orphan"], "gone")
            ended, unproved = driver.end_leftovers([sleeper.pid], "c01-t0001")
            self.assertEqual((ended, unproved), ([], []))
            self.assertIsNone(sleeper.poll(), "the process of another trial is alive")
            # A tagged one of the trial is ended.
            tagged = subprocess.Popen(["sleep", "60"], start_new_session=True,
                                      env={**os.environ, e3.TAG_VAR: driver.tag("c01-t0001")})
            time.sleep(0.2)
            ended, _ = driver.end_leftovers([tagged.pid], "c01-t0001")
            self.assertEqual([pid for pid, _ in ended], [tagged.pid])
            self.assertEqual(tagged.wait(timeout=10), -signal.SIGKILL)

    def test_the_tag_is_a_whole_entry_of_the_environment(self) -> None:
        # A tag that starts with the trial's, or the tag as the value of a longer
        # variable, is not the trial's tag.
        tag = e3.trial_tag(f"r{os.getpid()}", "c01-t0001")
        envs = {"its own": ({e3.TAG_VAR: tag}, True), "one digit longer": ({e3.TAG_VAR: tag + "1"}, False),
                "a longer variable": ({"X" + e3.TAG_VAR: tag}, False),
                "in another value": ({"OTHER": f"{e3.TAG_VAR}={tag}"}, False), "none": ({}, False)}
        procs = {}
        for name, (more, _) in envs.items():
            env = {k: v for k, v in os.environ.items() if k != e3.TAG_VAR}
            procs[name] = subprocess.Popen(["sleep", "60"], env={**env, **more}, start_new_session=True)
            self.addCleanup(lambda p=procs[name]: (p.kill(), p.wait()))
        time.sleep(0.2)
        got = {name: e3.has_tag(p.pid, tag) for name, p in procs.items()}
        self.assertEqual(got, {name: want for name, (_, want) in envs.items()})
        found = [pid for pid, _ in e3.tagged_pids(tag)]
        self.assertEqual(found, [procs["its own"].pid], "the search by tag takes only the whole entry")

    def test_a_failed_builds_file_keeps_each_line_whole(self) -> None:
        # A refusal of Firecracker v1.11.0 to load a snapshot, as the coordinator raises it: the chain
        # of Firecracker's own messages, 330 characters. Its cause is after character 170.
        body = ('{"fault_message":"Load snapshot error: Failed to restore from snapshot: Failed to build '
                'microVM from snapshot: Failed to restore MMIO device: Failed to restore devices: '
                'VsockUnixBackend: Error binding to the host-side Unix socket: No such file or directory '
                '(os error 2)"}')
        real = f"RuntimeError: Firecracker PUT /snapshot/load failed (400): {body}"
        root = "/" + "srv"   # no folder of the deny list, so that only the path rule acts

        def under(*parts: str) -> str:   # a path under root, made from parts so that no line holds one
            return "/".join([root, *parts])

        far = ("OSError: the pager could not open " + under("e3", "data", "t", "c02-t0001", "snapshots", "a001",
                                                            "mem.delta")
               + " nor reach " + under("e3", "sock", "c02-t0001", "a001", "vsock.sock") + " while it asked "
               + ".".join(["10", "1", "2", "3"]) + " for its page table; "
               + " ".join(f"step{n} of the rest of the message" for n in range(1, 13)) + " LAST")
        refused = ["RuntimeError: cannot send to a user" + "@" + "example of the run, " + "word " * 40,
                   "RuntimeError: cannot open " + under("e3", "a b", "c") + " and so on, " + "word " * 40]
        word = "E" + "x" * 170 + "Z"
        eio_body = ('{"fault_message":"Load snapshot error: Failed to restore from snapshot: Failed to build '
                    'microVM from snapshot: Failed to read the memory file: Input/output error (os error 5)"}')
        eio = "RuntimeError: Firecracker PUT snapshot_load failed (400): " + eio_body
        eio_raw = "RuntimeError: Firecracker PUT /" + "snapshot/load failed (400): " + eio_body
        eio_path = eio_raw.replace("the memory file", "the memory file " + under("e3", "data", "golden", "mem"))
        self.assertEqual((len(real), len(far) > 400, len(word)), (330, True, 172))
        with SCRATCH.case("e3_build_error_whole") as d:
            (d / "out" / e3.HOST_ONLY / "trials" / "c01-t0001").mkdir(parents=True)
            tdir = d / "out" / "trials" / "c01-t0001"
            e3.make_trial_dir(tdir)
            driver = e3.Driver(d / "out", {"run_id": f"r{os.getpid()}", "options": {
                "standin_vm": "x", "cgroup_name": "c", "data": under("e3", "data"), "sockets_dir": under("e3", "sock")}})
            kept = {}
            for name, line in (("real", real), ("far", far), ("refused 1", refused[0]), ("refused 2", refused[1]),
                               ("word", word), ("eio", eio_raw), ("eio with a path", eio_path)):
                (d / "out" / e3.HOST_ONLY / "trials" / "c01-t0001" / "child-build.log").write_text(
                    "Traceback (most recent call last):\n" + line + "\n")
                driver.keep_build_error(tdir, "c01-t0001", 1)
                got = e3.read_json(tdir / e3.BUILD_ERROR_FILE)
                leak_check.check_tree(got, where=name)
                kept[name] = got["lines"][-1]
            print(f"RESULT a failed build's file, each last line: "
                  f"{ {k: (len(v), v[-60:]) for k, v in kept.items()} }", file=sys.stderr)
        # The real line: whole, with Firecracker's last cause and no path.
        self.assertEqual(kept["real"], f"RuntimeError: Firecracker PUT snapshot_load failed (400): {body}")
        # A fault whose text holds a slash that is no path (S8): kept whole. With a host path in it: refused whole.
        self.assertEqual(kept["eio"], eio)
        self.assertEqual(kept["eio with a path"], leak_check.REDACTED)
        self.assertIn("VsockUnixBackend: Error binding to the host-side Unix socket: No such file or directory "
                      "(os error 2)", kept["real"])
        # A line of more than 400 characters with two paths and an address: whole, and none of them in it.
        self.assertTrue(kept["far"].endswith(" LAST") and len(kept["far"]) > 300, kept["far"])
        self.assertEqual(kept["far"].count("<path>"), 2)
        self.assertIn("<ip>", kept["far"])
        self.assertNotIn("/", kept["far"])
        self.assertNotIn(".".join(["10", "1", "2", "3"]), kept["far"])
        # A line that the rule refuses whole is still the one fixed token.
        self.assertEqual((kept["refused 1"], kept["refused 2"]), (leak_check.REDACTED, leak_check.REDACTED))
        # One unbroken word of more than 160 characters: whole.
        self.assertEqual(kept["word"], word)
        # On a line of 160 characters or less the whole-line rule is the row's rule, step by step.
        opts, out = {"data": under("e3", "data"), "sockets_dir": under("e3", "sock")}, Path(under("e3", "out"))
        # (A line that names a Firecracker API call differs on purpose: the call is named without its slash.)
        for text in (real[40:150], far[:160], refused[0][:160], refused[1][:120], word[:160], "CAP_OK:100/100 ok",
                     "a " + "/" + "tmp" + "/x", "ratio 0.12345678912 of " + under("a", "b"), "line\x00two\nthree"):
            self.assertEqual(e3.clean_whole_text(text, opts, out), e3.clean_text(text, opts, out), text)
        # A row's free text keeps its cut at 160 characters.
        self.assertEqual(len(e3.clean_text(real, opts, out)), leak_check.MAX_FREE_TEXT)

    def test_two_empty_boot_ids_are_not_one_boot(self) -> None:
        self.assertFalse(e3.same_boot("", ""))
        self.assertTrue(e3.same_boot("ab", "ab"))
        self.assertFalse(e3.same_boot("ab", ""))
        # An id that was not read is neither the same boot nor another.
        self.assertEqual([e3.boot_state(a, b) for a, b in (("ab", "ab"), ("ab", "cd"), ("ab", ""), ("", "cd"), ("", ""))],
                         ["same", "another", "unknown", "unknown", "unknown"])

    def test_a_signal_to_a_process_that_just_ended_does_not_end_the_driver(self) -> None:
        # The process ends between the driver's look and its signal.
        from unittest import mock

        ended = subprocess.Popen(["true"])
        ended.wait()
        tag_env = {**os.environ, e3.TAG_VAR: e3.trial_tag(f"r{os.getpid()}", "c01-t0001")}
        with SCRATCH.case("e3_d5") as d:
            driver = e3.Driver(d, {"run_id": f"r{os.getpid()}",
                                   "options": {"standin_vm": "x", "cgroup_name": "c", "orphan_wait_s": 0.2}})
            led = e3.Ledger(d / "ledger", "driver")
            partial: dict[str, Any] = {"void_why": "", "at_hook": True, "interrupts": 0, "interrupt_what": "",
                                       "interrupt_mono_ms": 0}
            sent = driver._signal(ended.pid, signal.SIGKILL, partial, led, "a001", "K1", "SIGKILL to the helper, try 1")
            self.assertEqual((sent, partial["void_why"], partial["at_hook"], partial["interrupts"],
                              partial["interrupt_mono_ms"]), (False, "interrupt_missed", False, 0, 0))
            real_kill = os.kill

            def gone(pid: int, sig: int) -> None:
                raise ProcessLookupError(3, "No such process")

            def gone_at_sigkill(pid: int, sig: int) -> None:
                if sig == signal.SIGKILL:
                    raise ProcessLookupError(3, "No such process")
                real_kill(pid, sig)

            # The orphan's three signals: the kill, the continue, and the kill after the wait.
            for variant, fake, seconds, want in (("kill", gone, "60", "gone"), ("cont", gone, "60", "gone"),
                                                 ("cont", gone_at_sigkill, "1", "continued_killed_after_wait")):
                helper = subprocess.Popen(["sleep", seconds], start_new_session=True, env=tag_env)
                self.addCleanup(lambda p=helper: (p.poll() is None and p.kill(), p.wait()))
                time.sleep(0.2)
                partial = {"orphan": "", "interrupts": 0, "interrupt_what": ""}
                with mock.patch.object(e3.os, "kill", fake):
                    driver._orphan({"variant": variant, "trial_id": "c01-t0001"}, helper.pid, helper.pid, partial,
                                   led, "a001")
                self.assertEqual(partial["orphan"], want, (variant, fake.__name__))

    def test_at_p1_a_child_that_ended_is_no_hook(self) -> None:
        # The P1 line names the child, and the child has ended: no signal, the trial is void.
        child = subprocess.Popen(["true"], start_new_session=True)
        child.wait()
        with SCRATCH.case("e3_c7") as d:
            tdir = d / "t"
            e3.make_trial_dir(tdir)
            (tdir / "built.json").write_text("{}\n")
            line = {"schema": e3.HOOK_SCHEMA, "hook": "P1", "agent": "a001", "gen": 2, "pid": child.pid,
                    "mono_ms": 5.5, "exit_mono_ms": 5.4, "vm_pids": [8, 9], "vm_gone": True}
            (tdir / "hook-1.json").write_text(json.dumps(line) + "\n")
            driver = e3.Driver(d, {"run_id": f"r{os.getpid()}", "options": {
                "standin_vm": "x", "cgroup_name": "c", "build_timeout_s": 1, "hook_timeout_s": 1}})
            partial = {"void_why": "", "hook_line": "", "hook_mono_ms": 0, "at_hook": False, "interrupts": 0,
                       "interrupt_what": "", "interrupt_mono_ms": 0}
            driver._interrupt({"kind": "K3", "hook": "P1", "step": "", "trial_id": "c01-t0001"}, tdir, child,
                              partial, e3.Ledger(tdir / "ledger", "driver"), "a001")
            self.assertEqual((partial["at_hook"], partial["void_why"], partial["interrupts"]),
                             (False, "interrupt_missed", 0))

    def test_a_line_that_does_not_prove_its_hook_is_no_hook_line(self) -> None:
        with SCRATCH.case("e3_hook_proof") as d:
            led = e3.Ledger(d / "ledger", "driver")
            driver = e3.Driver(d, {"options": {"standin_vm": "x", "cgroup_name": "c"}})
            stop = {"schema": e3.HELPER_STOP_SCHEMA, "agent": "a001", "gen": 2, "step": "unlink journal", "nth": 1,
                    "pid": 7, "mono_ms": 5.5, "recover": False}
            gap = {"schema": e3.HOOK_SCHEMA, "hook": "P1", "agent": "a001", "gen": 2, "pid": 7, "mono_ms": 5.5,
                   "exit_mono_ms": 5.4, "vm_pids": [8, 9], "vm_gone": True}
            cases = [
                ("P3", "unlink journal", stop, True),
                ("P3", "pwrite gen.tmp", stop, False),                        # the line of another step
                ("P3", "unlink journal", {**stop, "agent": "a002"}, False),   # of another agent
                ("P3", "unlink journal", {**stop, "recover": True}, False),   # of a recovery run
                ("P3", "unlink journal", {**stop, "schema": "other/1"}, False),
                ("P1", "", gap, True),
                ("P1", "", {**gap, "vm_gone": False}, False),                 # a VM that was not seen gone
                ("P1", "", stop, False),
            ]
            cases += [
                # A marker needs a stamp above 0, the target's generation, the
                # first time of the step, and a pid. A P1 line must be the child's own.
                ("P3", "unlink journal", {**stop, "mono_ms": 0}, False),
                ("P3", "unlink journal", {**stop, "gen": 3}, False),
                ("P3", "unlink journal", {**stop, "nth": 2}, False),
                ("P3", "unlink journal", {**stop, "pid": 0}, False),
                ("P3", "unlink journal", {k: v for k, v in stop.items() if k != "pid"}, False),
                ("P1", "", {**gap, "pid": 8}, False),
            ]
            for n, (hook, step, line, proves) in enumerate(cases):
                path = d / f"hook-{n}.json"
                path.write_text(json.dumps(line) + "\n")
                partial: dict[str, Any] = {"void_why": ""}
                got = driver._read_hook(path, {"hook": hook, "step": step}, partial, led, "a001", 1, 7)
                self.assertEqual((bool(got), partial["void_why"]), (proves, "" if proves else "no_hook_line"), (n, line))
            # Only a line that proves a hook after the commit puts `commit_reached` into the ledger.
            events = [e["ev"] for e in e3.read_lines(d / "ledger" / "a001.jsonl")]
            self.assertEqual(events.count("commit_reached"), 1)
            self.assertEqual(events.count("hook_seen"), len(cases))


def trial_row(seq: int, outcomes: dict[str, dict[str, int]], **more: Any) -> dict[str, Any]:
    row = {"cell_seq": seq, "void": False, "void_why": "", "step": "", "outcomes": outcomes,
           "checks_failed": {"split": 0, "agent_id": 0}, "control": False, "control_ok": False, "leftover_after": 0,
           "effects_ahead": 0, "effects_doubles": 0, "effects_doubles_after_rollback": 0,
           "effects_doubles_after_no_answer": 0, "effects_doubles_other": 0, "effects_no_answer": 0}
    row.update(more)
    return row


class PlanAndTable(unittest.TestCase):
    def test_the_plan(self) -> None:
        cells = e3.parse_plan("none*2, K1.P2*3,K2.P2.cont.adopt*2,K3.P3.default*1,K4.PC.adopt*1", {"K4"})
        self.assertEqual([c["cell"] for c in cells],
                         ["none", "K1.P2", "K2.P2.cont.adopt", "K3.P3.default", "K4.PC.adopt"])
        trials = e3.expand_plan(cells, ["a", "b"], ["c"])
        self.assertEqual([t["trial_id"] for t in trials],
                         ["c01-t0001", "c01-t0002", "c02-t0001", "c02-t0002", "c02-t0003", "c03-t0001", "c03-t0002",
                          "c04-t0001", "c05-t0001"])
        self.assertEqual([t["step"] for t in trials], ["", "", "a", "b", "a", "a", "b", "c", e3.STEP_COMMIT_SYNC],
                         "the trials of a cell take the steps in turn, by name")
        for bad in ("", "K1.P1*1", "K1.P2.adopt*1", "K2.P2.adopt*1", "K2.P1.cont.adopt*1", "K3.P2*1", "K3.P1.kill.adopt*1",
                    "K4.P1.adopt*1", "K9.P1.adopt*1", "none.P1*1", "K3.P1.adopt", "K3.P1.adopt*0", "K3.P1.P2.adopt*1",
                    "K3.P1.adopt*1 K3.P2.adopt*1"):
            with self.assertRaises(e3.PlanError, msg=bad):
                e3.parse_plan(bad, set())
        self.assertEqual([a["role"] for a in e3.agent_list(3, 1, 2)], ["frozen", "frozen", "recent", "live", "live", "target"])
        self.assertEqual(e3.agent_list(0, 0, 0), [{"agent": "a001", "k": 1, "role": "target"}])

    def test_a_control_that_fails_fails_the_cell(self) -> None:
        plan = e3.expand_plan(e3.parse_plan("none*2,K3.P3.adopt*1,K3.P3.default*1,K3.P2.adopt*2", set()), ["s"], ["s"])
        self.assertEqual([e3.is_control(t["kind"], t["hook"], t["policy"]) for t in plan], [True, True, True, False, False, False])
        good = {"target": {"new": 1}, "frozen": {"new": 64}, "live": {"new": 8}}
        rows = [
            trial_row(1, good, control=True, control_ok=True),
            trial_row(1, {**good, "target": {"old_silent": 1}}, control=True, control_ok=False),
            trial_row(2, {"target": {"new": 1}, "frozen": {"new": 64}, "live": {"old_silent": 8}}, control=True, control_ok=True),
            trial_row(4, {"target": {"old_silent": 1}, "frozen": {"new": 63, "refused": 1}, "live": {"old_silent": 8}}),
            trial_row(4, {}, void=True, void_why="no_hook_line"),
        ]
        cells = e3.cell_rows(rows, plan)
        self.assertEqual([c["verdict"] for c in cells], ["fail", "ok", "void", "unexpected"])
        self.assertEqual((cells[0]["controls"], cells[0]["controls_failed"], cells[0]["defects"]), (2, 1, 0),
                         "an old state in a control is no defect class, and still fails the cell")
        self.assertEqual((cells[3]["trials_run"], cells[3]["trials_void"], cells[3]["void_why"], cells[3]["unexpected"]),
                         (2, 1, {"no_hook_line": 1}, 1))
        self.assertEqual(cells[3]["counts"]["target"], {"old_silent": {"agents": 1, "trials": 1, "per_trial_min": 1,
                                                                       "per_trial_max": 1}}, "the void trial counts nowhere")
        text = e3.table_text(cells)
        self.assertIn("frozen: new: 64 agents in each of 2 trials", text)
        self.assertIn("target: old, silent: 1 of 2 trial(s)  [not expected]", text)
        self.assertIn("void: no_hook_line 1", text)
        # A defect, a failed check or a process left after a trial fails a cell too.
        for more in ({"outcomes": {"target": {"mixed": 1}}}, {"checks_failed": {"split": 1, "agent_id": 0}}, {"leftover_after": 2}):
            (cell, *_rest) = e3.cell_rows([trial_row(4, {"target": {"old_silent": 1}}) | more], plan)[3:]
            self.assertEqual(cell["verdict"], "fail", more)

    def test_a_cell_with_no_trial_that_counts_is_a_finding(self) -> None:
        # The plan's exit code is 6 when a cell's verdict is `void`.
        plan = e3.expand_plan(e3.parse_plan("none*2,K3.P2.adopt*2", set()), ["s"], ["s"])
        control = trial_row(1, {"target": {"new": 1}}, control=True, control_ok=True)
        counts = trial_row(2, {"target": {"old_silent": 1}})
        void = trial_row(2, {}, void=True, void_why="interrupt_unproved")
        void_control = trial_row(1, {}, void=True, void_why="build_failed")
        for name, rows, verdicts, code in (
                ("every cell counts", [control, control, counts, counts], ["ok", "ok"], e3.EXIT_DONE),
                ("a void trial beside one that counts", [control, control, counts, void], ["ok", "ok"], e3.EXIT_DONE),
                ("a cell that is all void", [control, control, void, void], ["ok", "void"], e3.EXIT_FINDINGS),
                ("a control cell that is all void", [void_control, void_control, counts, counts], ["void", "ok"],
                 e3.EXIT_FINDINGS)):
            cells = e3.cell_rows(rows, plan)
            self.assertEqual(([c["verdict"] for c in cells], e3.plan_exit(cells)), (verdicts, code), name)


if __name__ == "__main__":
    unittest.main()
