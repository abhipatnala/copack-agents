"""The helper's stop before a named step (COPACK_FAULT_STOP_AT and its three companions).

At the named step merge_diff makes a marker file ("create, fail if it exists"), writes one
JSON line into it, syncs the file and its folder, and stops itself with SIGSTOP. SIGCONT
goes on with the step; SIGKILL ends the helper there, with the step not done. The crash
driver reads the marker and acts. With none of the variables set the helper is as before.

The merges run the real helper on a snapshot of the stand-in VM (tests/crashsafe_support.py),
and a restore by the real pager reads the generation back.
Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
A missing binary is a failure, not a skip.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import (  # noqa: E402
    SCRATCH,
    LimitedTest,
    image,
    lay_out_fork,
    page,
    require_binaries,
    restore,
    write_sparse,
)
from test_freeze_crash_safe import fault_steps, freeze, new_snapshot, vmstate_bytes  # noqa: E402

N = 64
OLD = [(2, [5, 6])]                        # generation 1 of the snapshot
NEW_PAGES = [2, 6, 7]                      # the stopped merge: 6 goes through the journal, 2 and 7 in place
NEW = OLD + [(3, NEW_PAGES)]
MARKER_KEYS = ["schema", "agent", "gen", "step", "nth", "pid", "mono_ms", "recover"]
STOP_VARS = ("COPACK_FAULT_STOP_AT", "COPACK_FAULT_STOP_MARKER", "COPACK_FAULT_STOP_NTH", "COPACK_FAULT_STOP_AGENT")


def tearDownModule() -> None:
    SCRATCH.finish()


def proc_state(pid: int) -> str:
    """The state letter of /proc/<pid>/stat: T is stopped."""
    text = Path(f"/proc/{pid}/stat").read_text()
    return text[text.rindex(")") + 2]


class Merge:
    """A snapshot at generation 1 and the command of the merge to generation 2."""

    def __init__(self, d: Path) -> None:
        self.d = d
        self.coord, self.rec, self.golden, vm0 = new_snapshot(d, N)
        lay_out_fork(self.coord, self.rec, vm0, self.golden)
        freeze(self.coord, self.rec, d, N, 2, [5, 6])          # generation 1
        self.diff, self.vm_new = d / "diff_next", d / "vmstate.next"
        write_sparse(self.diff, N, {i: page(3, i) for i in NEW_PAGES})
        self.vm_new.write_bytes(vmstate_bytes(3))
        self.cmd = self.coord._merge_cmd(self.rec, self.diff, self.vm_new)
        self.marker = d / "marks" / "stop.json"
        self.marker.parent.mkdir()

    def env(self, step: str, **extra: str) -> dict[str, str]:
        base = {k: v for k, v in os.environ.items() if k not in STOP_VARS}
        return {**base, "COPACK_FAULT_STOP_AT": step, "COPACK_FAULT_STOP_MARKER": str(self.marker), **extra}

    def start(self, env: dict[str, str]) -> subprocess.Popen[str]:
        return subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    def wait_stopped(self, p: subprocess.Popen[str], timeout_s: float = 20.0) -> dict[str, Any]:
        """Wait for the marker and for the helper's stop. Returns the marker's line."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if p.poll() is not None:
                raise AssertionError(f"the helper ended with {p.returncode} before a stop: {p.stderr.read()}")
            if self.marker.exists() and proc_state(p.pid) == "T":
                raw = self.marker.read_text()
                self.raw = raw
                return json.loads(raw)
            time.sleep(0.005)
        raise AssertionError("no stop within the time")

    def generation_on_disk(self) -> str:
        """Restore through the coordinator's path (recovery first) and name what came back."""
        mem = restore(self.coord, self.rec, self.golden, N, self.d / "thaw")
        if mem == image(N, 1, NEW):
            return "new"
        if mem == image(N, 1, OLD):
            return "old"
        return "MIXED"

    def files(self) -> dict[str, str]:
        """The SHA-256 of each file of the snapshot. Short values, so that a failed compare
        prints at once (a compare of the files' bytes printed a diff of 256 KiB and more)."""
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(self.rec.snap_dir.iterdir()) if p.is_file()}


class StopAtAStep(LimitedTest):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def stop(self, name: str, step: str, then: str, **extra: str) -> tuple[Merge, dict[str, Any], int, str]:
        """Stop the merge before `step`, then send SIGCONT or SIGKILL. Returns the merge, the
        marker's line, the helper's exit code and the generation that a restore reads."""
        with SCRATCH.case(name) as d:
            m = Merge(d)
            p = m.start(m.env(step, COPACK_FAULT_STOP_AGENT="a0007", **extra))
            try:
                line = m.wait_stopped(p)
                self.assertEqual(line["pid"], p.pid)
                m.redo_at_stop = (Path(str(m.rec.mem_delta_path) + ".redo").exists(),
                                  Path(str(m.rec.mem_delta_path) + ".redo.tmp").exists())
                time.sleep(0.05)
                self.assertEqual(proc_state(p.pid), "T", "it waits")
                os.kill(p.pid, signal.SIGCONT if then == "cont" else signal.SIGKILL)
                out, err = p.communicate(timeout=30)
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=10)
            m.out, m.err = out, err
            m.marker_mode = m.marker.stat().st_mode & 0o777
            on_disk = m.generation_on_disk()
            gen_path = Path(str(m.rec.mem_delta_path) + ".gen")
            m.gen_after = json.loads(gen_path.read_text())["gen"]
            print(f"RESULT stop before {step!r}, then {then}: exit {p.returncode}, journal at the stop "
                  f"(committed, uncommitted) = {m.redo_at_stop}, restore reads the {on_disk} generation; "
                  f"marker {m.raw.strip()}", file=sys.stderr)
            return m, line, p.returncode, on_disk

    def test_a_stop_before_the_commit_then_sigcont_commits(self) -> None:
        m, line, rc, on_disk = self.stop("stop_before_cont", "fdatasync journal", "cont")
        self.assertEqual(list(line), MARKER_KEYS)
        self.assertEqual((line["schema"], line["agent"], line["gen"], line["step"], line["nth"], line["recover"]),
                         ("copack-helper-stop/1", "a0007", 2, "fdatasync journal", 1, False))
        # The stamp: ms with exactly six places, printed from integers.
        self.assertRegex(m.raw, r'"mono_ms": [0-9]+\.[0-9]{6}, ')
        self.assertTrue(m.raw.endswith("}\n") and m.raw.count("\n") == 1)
        ms = float(re.search(r'"mono_ms": ([0-9.]+)', m.raw).group(1))
        self.assertLess(abs(ms - time.monotonic() * 1000.0), 60_000, "on this host's monotonic clock")
        self.assertEqual(m.redo_at_stop, (False, True), "the journal is written and not committed")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(m.out.strip().splitlines()[-1])["gen"], 2)
        self.assertEqual(on_disk, "new")
        self.assertEqual(oct(m.marker_mode), "0o600")

    def test_sigkill_before_the_commit_leaves_the_old_generation(self) -> None:
        _m, line, rc, on_disk = self.stop("stop_before_kill", "rename journal (COMMIT)", "kill")
        self.assertEqual(line["step"], "rename journal (COMMIT)")
        self.assertEqual((rc, on_disk), (-signal.SIGKILL, "old"))

    def test_a_stop_at_step_12_then_sigkill(self) -> None:
        # The rename is done and its folder is not synced. The kernel lives: the new generation.
        m, line, rc, on_disk = self.stop("stop_12_kill", "fsync dir (commit)", "kill")
        self.assertEqual(m.redo_at_stop, (True, False), "committed by the rename")
        self.assertEqual((rc, on_disk), (-signal.SIGKILL, "new"))

    def test_a_stop_after_the_commit_then_sigkill_gives_the_new_one_after_recovery(self) -> None:
        m, line, rc, on_disk = self.stop("stop_after_kill", "pwrite gen.tmp", "kill")
        self.assertEqual(m.redo_at_stop, (True, False))
        self.assertEqual(rc, -signal.SIGKILL)
        self.assertEqual(on_disk, "new", "the recovery of the restore rolled the journal forward")
        self.assertEqual(m.gen_after, 2)

    def test_a_stop_after_the_commit_then_sigcont(self) -> None:
        _m, _line, rc, on_disk = self.stop("stop_after_cont", "unlink journal", "cont")
        self.assertEqual((rc, on_disk), (0, "new"))

    def test_nth_above_1_on_a_step_that_runs_more_than_once(self) -> None:
        # Pages 2 and 7 are two runs of new pages: the in-place write runs twice.
        m, line, rc, on_disk = self.stop("stop_nth", "pwrite target (new page, in place)", "cont",
                                         COPACK_FAULT_STOP_NTH="2")
        self.assertEqual((line["nth"], rc, on_disk), (2, 0, "new"))

    def test_a_stop_and_a_kill_at_the_same_step(self) -> None:
        with SCRATCH.case("stop_kill_at_probe") as d:
            probe = Merge(d)
            steps = fault_steps(probe.cmd)
        n = steps.index("fdatasync journal") + 1
        m, line, rc, on_disk = self.stop("stop_and_kill_at", "fdatasync journal", "cont",
                                         COPACK_FAULT_KILL_AT=str(n))
        # The stop comes first. After SIGCONT the kill of the same step ends the helper.
        self.assertEqual((line["step"], rc, on_disk), ("fdatasync journal", -signal.SIGKILL, "old"))

    def test_a_kill_before_the_stop_makes_no_marker(self) -> None:
        with SCRATCH.case("kill_first") as d:
            m = Merge(d)
            r = subprocess.run(m.cmd, capture_output=True, text=True,
                               env=m.env("fdatasync journal", COPACK_FAULT_KILL_AT="1"), timeout=30)
            self.assertEqual(r.returncode, -signal.SIGKILL)
            self.assertFalse(m.marker.exists())
            self.assertEqual(m.generation_on_disk(), "old")

    def test_a_recovery_run_stops_too(self) -> None:
        with SCRATCH.case("stop_recover") as d:
            m = Merge(d)
            # A merge that dies right after its commit leaves a committed journal.
            steps = fault_steps(Merge(d / "probe").cmd)
            kill_at = steps.index("fsync dir (commit)") + 2
            r = subprocess.run(m.cmd, capture_output=True, text=True,
                               env={**os.environ, "COPACK_FAULT_KILL_AT": str(kill_at)}, timeout=30)
            self.assertEqual(r.returncode, -signal.SIGKILL)
            rec = m.rec
            cmd = [m.coord.merge_bin, "--recover", "--target", str(rec.mem_delta_path), "--vmstate",
                   str(rec.vmstate_path), "--bitmap", str(rec.dirty_bm_path)]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 env=m.env("rename gen"))
            try:
                line = m.wait_stopped(p)
                os.kill(p.pid, signal.SIGCONT)
                out, _err = p.communicate(timeout=30)
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=10)
            print(f"RESULT stop in a recovery run: exit {p.returncode}, marker {m.raw.strip()}", file=sys.stderr)
            self.assertEqual((line["recover"], line["gen"], line["step"]), (True, 2, "rename gen"))
            self.assertEqual((p.returncode, json.loads(out.strip().splitlines()[-1])["recovered"]), (0, "replayed"))
            self.assertEqual(m.generation_on_disk(), "new")


class NoStop(LimitedTest):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def test_a_step_that_the_run_does_not_reach_makes_no_marker(self) -> None:
        with SCRATCH.case("stop_not_reached") as d:
            # The Uffd backend never syncs the base image, and NTH 3 of a step that runs twice is not reached.
            for step, extra in (("fdatasync target (base image)", {}),
                                ("pwrite target (new page, in place)", {"COPACK_FAULT_STOP_NTH": "3"})):
                with self.subTest(step=step, **extra):
                    m = Merge(SCRATCH_SUB(d, step + "".join(extra.values())))
                    r = subprocess.run(m.cmd, capture_output=True, text=True, env=m.env(step, **extra), timeout=30)
                    self.assertEqual(r.returncode, 0, r.stderr)
                    self.assertFalse(m.marker.exists())
                    self.assertEqual(m.generation_on_disk(), "new")

    def test_an_existing_marker_makes_no_stop(self) -> None:
        with SCRATCH.case("stop_marker_exists") as d:
            m = Merge(d)
            m.marker.write_text("an earlier stop\n")
            r = subprocess.run(m.cmd, capture_output=True, text=True, env=m.env("fdatasync journal"), timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(m.marker.read_text(), "an earlier stop\n", "not written over")
            self.assertEqual(r.stderr, "", "no word of it: the marker is an earlier stop's")
            self.assertEqual(m.generation_on_disk(), "new")

    def test_bad_variables_are_refused_before_any_work(self) -> None:
        with SCRATCH.case("stop_refused") as d:
            m = Merge(d)
            before = m.files()
            base = {k: v for k, v in os.environ.items() if k not in STOP_VARS}
            cases = {
                "a bad step name": {"COPACK_FAULT_STOP_AT": "rename journal", "COPACK_FAULT_STOP_MARKER": str(m.marker)},
                "no marker variable": {"COPACK_FAULT_STOP_AT": "fdatasync journal"},
                "an empty marker variable": {"COPACK_FAULT_STOP_AT": "fdatasync journal", "COPACK_FAULT_STOP_MARKER": ""},
                "NTH of 0": {"COPACK_FAULT_STOP_AT": "fdatasync journal", "COPACK_FAULT_STOP_MARKER": str(m.marker),
                             "COPACK_FAULT_STOP_NTH": "0"},
                "NTH of text": {"COPACK_FAULT_STOP_AT": "fdatasync journal", "COPACK_FAULT_STOP_MARKER": str(m.marker),
                                "COPACK_FAULT_STOP_NTH": "two"},
                "NTH of -1": {"COPACK_FAULT_STOP_AT": "fdatasync journal", "COPACK_FAULT_STOP_MARKER": str(m.marker),
                              "COPACK_FAULT_STOP_NTH": "-1"},
                "NTH with a blank": {"COPACK_FAULT_STOP_AT": "fdatasync journal",
                                     "COPACK_FAULT_STOP_MARKER": str(m.marker), "COPACK_FAULT_STOP_NTH": " 1"},
                "an agent with a quote": {"COPACK_FAULT_STOP_AT": "fdatasync journal",
                                          "COPACK_FAULT_STOP_MARKER": str(m.marker), "COPACK_FAULT_STOP_AGENT": 'a"b'},
            }
            for label, env in cases.items():
                with self.subTest(case=label):
                    r = subprocess.run(m.cmd, capture_output=True, text=True, env={**base, **env}, timeout=30)
                    self.assertEqual((r.returncode, r.stdout), (2, ""), r.stderr)
                    self.assertIn("COPACK_FAULT_STOP_", r.stderr)
                    self.assertFalse(m.marker.exists())
                    self.assertEqual(m.files(), before, "nothing was made or changed")
            r = subprocess.run(m.cmd, capture_output=True, text=True, env={**base, **cases["a bad step name"]},
                               timeout=30)
            self.assertIn("  rename journal (COMMIT)\n", r.stderr, "the refusal lists the step names")

    def test_a_marker_path_too_long_for_its_folder_makes_no_marker(self) -> None:
        # A marker path of 1,298 bytes in a folder that exists. The helper's
        # buffer for a folder is 1,200 bytes, so it cannot name the folder to sync it.
        with SCRATCH.case("stop_long") as d:
            m = Merge(d)
            folder = d.joinpath(*["f" * 100] * 12)
            folder.mkdir(parents=True)
            marker = folder / ("m" * (1298 - len(str(folder)) - 1))
            self.assertEqual(len(str(marker)), 1298)
            env = {**m.env("fdatasync journal"), "COPACK_FAULT_STOP_MARKER": str(marker)}
            r = subprocess.run(m.cmd, capture_output=True, text=True, env=env, timeout=30)
            print(f"RESULT marker path of {len(str(marker))} bytes: exit {r.returncode}, marker made "
                  f"{marker.exists()}, stderr {r.stderr.strip()[:90]!r}", file=sys.stderr)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse(marker.exists(), "no stop, so no marker")
            self.assertIn("merge_diff: no stop before fdatasync journal: the folder of the marker", r.stderr)
            self.assertEqual(m.generation_on_disk(), "new")

    def test_a_failure_after_the_marker_is_made_removes_it(self) -> None:
        # The marker's folder can take a new file and cannot be opened for reading (mode
        # 0300), so its sync fails after the marker was made and written.
        if os.geteuid() == 0:
            self.skipTest("root opens a folder of mode 0300")
        with SCRATCH.case("stop_dir_sync_fails") as d:
            m = Merge(d)
            os.chmod(m.marker.parent, 0o300)
            try:
                r = subprocess.run(m.cmd, capture_output=True, text=True, env=m.env("fdatasync journal"),
                                   timeout=30)
                os.chmod(m.marker.parent, 0o700)
                print(f"RESULT the marker's folder cannot be synced: exit {r.returncode}, marker left "
                      f"{m.marker.exists()}, stderr {r.stderr.strip()[-70:]!r}", file=sys.stderr)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertFalse(m.marker.exists(), "made, then removed")
                self.assertIn("could not be written and synced", r.stderr)
                self.assertIn("it was removed", r.stderr)
                self.assertEqual(m.generation_on_disk(), "new")
            finally:
                os.chmod(m.marker.parent, 0o700)

    def test_the_stamp_keeps_its_zeros(self) -> None:
        # A clock fixed at 1,234 s and 5,678 ns. Its fraction of a ms starts
        # with zeros, so a stamp without its padding reads 1234000.5678, not 1234000.005678.
        with SCRATCH.case("stop_fixed_clock") as d:
            so = d / "fixed_clock.so"
            src = d / "fixed_clock.c"
            src.write_text(FIXED_CLOCK_C)
            b = subprocess.run(["cc", "-O1", "-shared", "-fPIC", "-o", str(so), str(src)],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(b.returncode, 0, b.stderr)
            m = Merge(d / "m")
            p = m.start({**m.env("fdatasync journal"), "LD_PRELOAD": str(so)})
            try:
                m.wait_stopped(p)
                os.kill(p.pid, signal.SIGCONT)
                p.communicate(timeout=30)
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=10)
            print(f"RESULT the stamp at a fixed clock of 1234000005678 ns: {m.raw.strip()}", file=sys.stderr)
            self.assertIn('"mono_ms": 1234000.005678,', m.raw)
            self.assertEqual(p.returncode, 0)

    def test_the_coordinators_timeout_kills_a_stopped_helper_and_tries_again(self) -> None:
        with SCRATCH.case("stop_timeout") as d:
            m = Merge(d)
            m.coord.merge_timeout_s = 1.0
            with mock.patch.dict(os.environ, m.env("fdatasync journal")):
                t0 = time.monotonic()
                info = m.coord._merge_and_commit(m.rec, m.diff, m.vm_new)
                took = time.monotonic() - t0
            line = json.loads(m.marker.read_text())
            print(f"RESULT a stopped helper and the coordinator's timeout of 1 s: merge done in {took:.2f} s, "
                  f"generation {info.get('gen')}, retries {m.coord.stats.merge_retries}, marker of pid {line['pid']}",
                  file=sys.stderr)
            # The first run stopped and was killed at the timeout. The second found the marker and ran through.
            self.assertEqual((info.get("gen"), m.coord.stats.merge_retries), (2, 1))
            self.assertGreaterEqual(took, 1.0)
            self.assertEqual(m.generation_on_disk(), "new")


# A test library that fixes CLOCK_MONOTONIC at 1,234 s and 5,678 ns for the helper.
FIXED_CLOCK_C = r"""
#include <time.h>
int clock_gettime(clockid_t clk, struct timespec *ts) {
    (void)clk;
    ts->tv_sec = 1234;
    ts->tv_nsec = 5678;
    return 0;
}
"""


def SCRATCH_SUB(d: Path, step: str) -> Path:
    """A fresh folder for one case inside the test's scratch folder."""
    return d / re.sub(r"[^a-z0-9]+", "_", step)


if __name__ == "__main__":
    unittest.main()
