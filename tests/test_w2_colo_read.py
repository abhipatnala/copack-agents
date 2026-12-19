"""The one-host script under faults: the hard end, the exit code, signals, the copy command and the verdict.

The one-host script runs with
the stand-in lane of test_w2_colo.py. No test starts a VM or a server.
"""

from __future__ import annotations

import datetime as dt
import os
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from test_harness_fc_support import short_tmpdir
from test_w2_colo import ONE_HOST, Host, TestDryRun, oh, tree
from test_w2_colo_replay import make_fleets, replay, runs_env


def end_in(seconds: float) -> str:
    return (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S")


class TestHardEnd(unittest.TestCase):
    """The hard end is the script's own."""

    def test_the_ladder_checks_the_hard_end_at_each_step(self) -> None:
        with short_tmpdir() as td:  # 30 s to the end, and a step's slot is 642 s: no step starts
            host = Host(td)
            code, text = host.main("--seeds", "47", "--end-by", end_in(30))
            self.assertEqual((code, host.runs()), (5, []), text)
            self.assertIn("leaves no slot for ladder step L1", text)
        with short_tmpdir() as td, mock.patch.object(oh, "SLOT_S", 4.0):  # the end comes inside the ladder
            host = Host(td)
            host.scenario(**{name: {"sleep": 2.0} for name, _agents, _reserve in oh.LADDER})
            code, text = host.main("--seeds", "47", "--end-by", end_in(9))
            self.assertEqual(code, 5, text)
            self.assertIn(host.runs(), (["L1"], ["L1", "L2"], ["L1", "L2", "L3"]))  # never the whole ladder
            self.assertIn("leaves no slot for ladder step", text)

    def test_the_second_run_of_a_cell_checks_the_hard_end(self) -> None:
        with short_tmpdir() as td, mock.patch.object(oh, "SLOT_S", 10.0):
            host = Host(td)
            host.scenario(s47_C_a1={"sleep": 6.0, "oom_kills": 1, "end_cause": "oom_kill"})
            code, text = host.main("--seeds", "47", "--no-ladder", "--end-by", end_in(16))
            # Run 1 of C fits before the end. Its second run would end after it, so it does not start.
            self.assertEqual((code, host.runs()), (5, ["s47_J_a1", "s47_C_a1"]), text)
            self.assertIn("leaves no slot for the second run of seed 47 cell C", text)
            self.assertEqual([(r["cell"], r["held_fleet"]) for r in host.rows("E21", "rows")], [("J", "1"), ("C", "0")])

    def test_a_cell_that_runs_longer_than_its_time_limit_is_ended_through_the_lanes_cleanup(self) -> None:
        with short_tmpdir() as td, mock.patch.object(oh, "SLOT_S", 4.0):  # C's limit: 4 s x 1.17 x 1.5
            host = Host(td)
            host.scenario(s47_C_a1={"sleep": 60.0})
            started = time.monotonic()
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertLess(time.monotonic() - started, 40.0)
            # A cell that was cut for time does not run again: the second run would be cut too. The
            # next cell runs, and the exit code says that a cell did not hold.
            self.assertEqual((code, host.runs()), (4, ["s47_J_a1", "s47_C_a1", "s47_I_a1"]), text)
            self.assertIn("SEED 47 CELL C: it was cut for time, so it does not run again.", text)
            # The lane got TERM and did its clean-up: the stand-in says so in a file.
            cleaned = [p for p in tree(td) if p.startswith("kit/cleaned_")]
            self.assertEqual(len(cleaned), 1)
            self.assertTrue(cleaned[0].endswith("s47_C_a1"))
            rows = [r for r in host.rows("E21", "rows") if r["cell"] == "C"]
            self.assertEqual([(r["attempt"], r["held_fleet"], r["exit_code"]) for r in rows], [("1", "0", "143")])
            self.assertIn("it ran longer than its time limit of 7 s; no row; exit code 143", rows[0]["not_held_because"])
            self.assertIn("The lane gets TERM, because it ran longer than its time limit", text)
        # The limit is the slot times the factor, and never past the hard end.
        args = oh.parse_args(["--harness", "real", "--end-by", end_in(100)])
        run = oh.Run(args, [47], {})
        self.assertEqual(run.limit(10.0), 15.0)
        self.assertLessEqual(run.limit(642.0), 100.0)
        self.assertGreater(run.limit(642.0), 90.0)
        with self.assertRaises(SystemExit):
            oh.parse_args(["--harness", "real", "--slot-limit-factor", "0.5"])

    def test_a_lane_that_does_not_end_after_term_stops_the_run(self) -> None:
        with short_tmpdir() as td, mock.patch.object(oh, "SLOT_S", 1.0), mock.patch.object(oh, "LANE_CLEANUP_S", 0.1):
            host = Host(td)
            host.scenario(s47_J_a1={"sleep": 2.5})  # its clean-up takes 0.3 s, and the script waits 0.1 s
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertEqual((code, host.runs()), (6, ["s47_J_a1"]), text)
            self.assertIn("did not end within 0.1 s after TERM. This script ends no process by force", text)
            time.sleep(0.6)  # the stand-in ends by itself


class TestExitCode(unittest.TestCase):
    """Points 2 and 7: the exit code says that the run failed, and a fault that would repeat stops it."""

    def test_no_budgets_or_no_cell_that_held_is_no_clean_end(self) -> None:
        with short_tmpdir() as td:  # J fails for the seed's own reason: the next seed still runs, and the end is 4
            host = Host(td)
            host.scenario(s47_J_a1={"oom_kills": 1, "end_cause": "oom_kill"}, s47_J_a2={"verified_agents": 40})
            code, text = host.main("--seeds", "47,48", "--no-ladder")
            self.assertEqual(code, 4, text)
            self.assertEqual(host.runs(), ["s47_J_a1", "s47_J_a2", "s48_J_a1", "s48_C_a1", "s48_I_a1"])
            self.assertIn("ONE HOST: ended with a fault. Seeds with no budgets: [47].", text)
        with short_tmpdir() as td:  # every run of every cell fails
            host = Host(td)
            host.scenario(a1={"errors": 2, "end_cause": "rpc_timeout"}, a2={"errors": 2, "end_cause": "rpc_timeout"})
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertEqual(code, 4, text)
            self.assertNotIn("ONE HOST: done", text)
        with short_tmpdir() as td:  # a clean run still ends with 0
            host = Host(td)
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertEqual(code, 0, text)
            self.assertIn("ONE HOST: done", text)

    def test_a_fault_that_would_repeat_stops_the_run_at_the_first_seed(self) -> None:
        with short_tmpdir() as td:  # the lane refuses the server's KV line: no row, twice
            host = Host(td)
            host.scenario(J_a1={"exit": 1, "row": False}, J_a2={"exit": 1, "row": False})
            code, text = host.main("--seeds", "47,48,49", "--no-ladder")
            self.assertEqual((code, host.runs()), (4, ["s47_J_a1", "s47_J_a2"]), text)
            self.assertIn("STOPPED: cell J of seed 47 gave no row in two runs (no row; exit code 1). The fault is the "
                          "lane's or the server's and would repeat, so no later seed runs.", text)
        with short_tmpdir() as td:  # J holds, and the working set cannot be computed: the same in every seed
            host = Host(td, tier_offset=4096)
            code, text = host.main("--seeds", "47,48", "--no-ladder")
            self.assertEqual((code, host.runs()), (4, ["s47_J_a1"]), text)
            self.assertIn("gave no budgets and no tier. The fault would repeat, so no later seed runs", text)


class TestSignals(unittest.TestCase):
    """INT or TERM goes to the lane as TERM, the script waits, and the cut cell has its row."""

    def test_a_signal_ends_the_run_through_the_lanes_cleanup(self) -> None:
        for sig, name in ((signal.SIGINT, "2"), (signal.SIGTERM, "15")):
            with short_tmpdir() as td:
                host = Host(td)
                host.scenario(s47_C_a1={"sleep": 60.0})
                proc = subprocess.Popen(
                    [sys.executable, str(ONE_HOST), *host.argv("--seeds", "47", "--no-ladder")],
                    env={**os.environ, **host.env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline and not any(p.startswith("kit/started_") for p in tree(td)):
                    time.sleep(0.1)
                self.assertTrue(any(p.startswith("kit/started_") for p in tree(td)), "cell C did not start")
                proc.send_signal(sig)
                out, _ = proc.communicate(timeout=60)
                self.assertEqual(proc.returncode, 128 + int(name), out)
                # The lane was not killed in its clean-up, the cut cell has its row, and no later call was made.
                self.assertTrue(any(p.startswith("kit/cleaned_") and p.endswith("s47_C_a1") for p in tree(td)), out)
                self.assertEqual(host.runs(), ["s47_J_a1", "s47_C_a1"])
                rows = host.rows("E21", "rows")
                self.assertEqual([(r["cell"], r["held_fleet"]) for r in rows], [("J", "1"), ("C", "0")])
                self.assertIn(f"the run got signal {name}", rows[1]["not_held_because"])
                self.assertIn(f"The lane gets TERM, because the run got signal {name}. Waiting for its clean-up.", out)
                self.assertIn(f"STOPPED: signal {name}", out)


class TestCopy(unittest.TestCase):
    """The command after a row."""

    def copier(self, td: Path, fail_on: str) -> str:
        """A copy command that counts its calls and fails on the calls that `fail_on` names (as 3 or all)."""
        script = td / "copy.py"
        script.write_text(
            "import sys\nfrom pathlib import Path\n"
            f"log = Path({str(td / 'copies.log')!r})\n"
            "n = len(log.read_text().splitlines()) + 1 if log.exists() else 1\n"
            "with log.open('a') as f:\n    f.write(sys.argv[-1] + '\\n')\n"
            f"sys.exit(1 if {fail_on!r} in ('all', str(n)) else 0)\n", encoding="utf-8")
        return f"{sys.executable} {script}"

    def test_a_program_that_is_not_on_the_path_is_refused_in_the_checks(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            before = tree(td)
            code, text = host.main("--seeds", "47", "--after-cell-cmd", "no-such-copy-program-xyz --to bucket")
            self.assertEqual(code, 1, text)
            self.assertIn("starts with 'no-such-copy-program-xyz', which is no program on the path", text)
            self.assertEqual((host.calls(), tree(td)), ([], before))

    def test_a_failed_last_copy_is_tried_again_and_rows_not_copied_are_no_clean_end(self) -> None:
        with short_tmpdir() as td:  # the copy of the last row fails, and the try at the end is good
            host = Host(td)
            code, text = host.main("--seeds", "47", "--no-ladder", "--after-cell-cmd", self.copier(td, "3"))
            self.assertEqual(code, 0, text)
            self.assertEqual(len((td / "copies.log").read_text(encoding="utf-8").splitlines()), 4)  # J, C, I, again
            self.assertIn("WARNING: the command after the row ended with exit code 1", text)
            self.assertNotIn("NOT COPIED", text)
        with short_tmpdir() as td:  # every copy fails: the rows are on the host only, and the exit code says so
            host = Host(td)
            code, text = host.main("--seeds", "47", "--no-ladder", "--after-cell-cmd", self.copier(td, "all"))
            self.assertEqual(code, 7, text)
            self.assertIn("NOT COPIED:", text)
            self.assertEqual(len(host.rows("E21", "rows")), 3)  # no row was lost on the host
        with short_tmpdir() as td:  # a copy that hangs has a time limit, and the run goes on
            host = Host(td)
            started = time.monotonic()
            code, text = host.main("--seeds", "47", "--no-ladder", "--after-cell-timeout", "0.3", "--after-cell-cmd",
                                   f"{sys.executable} -c 'import time; time.sleep(30)'")
            self.assertLess(time.monotonic() - started, 20.0)
            self.assertEqual((code, host.runs()), (7, ["s47_J_a1", "s47_C_a1", "s47_I_a1"]), text)
            self.assertIn("did not end within 0.3 s", text)


class TestVerdict(unittest.TestCase):
    """The verdict reads the failure columns, for both harnesses."""

    REAL = {"end_cause": "target_reached", "n_agents": "8", "turns_per_agent": "3", "completed_turns": "24",
            "verified_agents": "8", "oom_kills": "0", "freeze_rollbacks": "0", "errors": "0",
            "parent_cg_oom_kills": "0", "freeze_failures": "0", "wake_failures": "0"}
    FLEET = {"end_cause": "target_reached", "n_agents": "8", "completed_turns": "24", "verified_agents": "8",
             "oom_kills": "0", "errors": "0", "parent_cg_oom_kills": "0", "freeze_failures": "0", "wake_failures": "0"}

    def test_a_failure_count_above_zero_is_not_held(self) -> None:
        self.assertEqual(oh.held_fleet(self.REAL, 8), (True, ""))
        self.assertEqual(oh.held_fleet_replay(self.FLEET, 8, 0, 24), (True, ""))
        for column, value in (("errors", "3"), ("parent_cg_oom_kills", "2"), ("freeze_failures", "4")):
            held, why = oh.held_fleet({**self.REAL, column: value}, 8)
            self.assertFalse(held, column)
            self.assertIn(f"{column} is {value}", why)
            held, why = oh.held_fleet_replay({**self.FLEET, column: value}, 8, 0, 24)
            self.assertFalse(held, column)
            self.assertIn(value, why)
        # A row of a run with no parent cgroup has empty parent columns. That is no failure.
        self.assertTrue(oh.held_fleet({**self.REAL, "parent_cg_oom_kills": ""}, 8)[0])
        with short_tmpdir() as td:  # in a run: the row says target_reached, and a freeze failed
            host = Host(td)
            host.scenario(s47_C_a1={"freeze_failures": 1})
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertEqual(code, 0, text)
            rows = [r for r in host.rows("E21", "rows") if r["cell"] == "C"]
            self.assertEqual([(r["attempt"], r["held_fleet"], r["end_cause"], r["freeze_failures"]) for r in rows],
                             [("1", "0", "target_reached", "1"), ("2", "1", "target_reached", "")])
            self.assertEqual(rows[0]["not_held_because"], "freeze_failures is 1")


class TestEverySeedIsChecked(unittest.TestCase):
    """What differs from seed to seed is checked for every seed before anything starts."""

    def test_a_later_seeds_file_stops_the_run_in_the_checks(self) -> None:
        with short_tmpdir() as td:  # the real-agent harness, with an option that holds the seed
            host = Host(td)
            code, text = host.main("--seeds", "47,48", "--all-cells-args", "--fleet s{seed}.json",
                                   STANDIN_BAD="s48.json")
            self.assertEqual((code, host.runs()), (1, []), text)
            self.assertIn("the lane's checks refuse cell J of seed 48", text)
            self.assertIn("48", [c["env"]["COPACK_SEED"] for c in host.calls()])
        with short_tmpdir() as td:  # the replay: the lane's checks get the fleet file of each seed
            host = Host(td)
            make_fleets(td)
            name = "ghcp-n48-s44-0601T1400w120f60h600.json"
            code, text = replay(host, td, "--seeds", "42-44", "--no-ladder", STANDIN_BAD=name)
            self.assertEqual((code, list(runs_env(host))), (1, []), text)
            self.assertIn("the lane's checks refuse cell J of seed 44", text)
            checked = {Path(c["env"].get("COPACK_FLEET_FILE", "")).name for c in host.calls()}
            self.assertEqual(checked, {f"ghcp-n48-s{s}-0601T1400w120f60h600.json" for s in (42, 43, 44)})
        with short_tmpdir() as td:  # options with no seed in them are checked once, as before
            host = Host(td)
            code, text = host.main("--seeds", "47,48", "--ladder-only")
            self.assertEqual(code, 0, text)
            self.assertNotIn("48", [c["env"]["COPACK_SEED"] for c in host.calls()])


class TestSmallPoints(unittest.TestCase):
    """The points for "if time is left"."""

    def test_an_offset_in_the_hard_end_is_read_as_that_moment(self) -> None:
        utc = dt.timezone.utc
        for text, want in (("2026-12-19T15:00:00-08:00", dt.datetime(2026, 12, 19, 23, 0, tzinfo=utc)),
                           ("2026-12-19T15:00:00+00:00", dt.datetime(2026, 12, 19, 15, 0, tzinfo=utc)),
                           ("2026-12-19T15:00:00", dt.datetime(2026, 12, 19, 15, 0, tzinfo=utc))):
            self.assertEqual(oh.parse_args(["--harness", "real", "--end-by", text]).end_by, want, text)
        with self.assertRaises(SystemExit):
            oh.parse_args(["--harness", "real", "--end-by", "tomorrow"])

    def test_the_seed_goes_into_the_options_of_one_cell_too(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            code, text = host.main("--seeds", "47", "--no-ladder", "--cell-args", "I=--note s{seed}")
            self.assertEqual(code, 0, text)
            extra = {c["env"]["COPACK_RUN_TAG"].split("_", 2)[2]: c["env"].get("COPACK_HARNESS_EXTRA")
                     for c in host.calls() if c["env"].get("COPACK_CHECKS_ONLY") != "1"}
            self.assertEqual(extra, {"s47_J_a1": None, "s47_C_a1": None, "s47_I_a1": "--note s47"})

    def test_the_dry_run_prints_the_hard_end_the_slots_and_the_command_after_a_row(self) -> None:
        with short_tmpdir() as td:
            res = TestDryRun.dry(self, td, TestDryRun.MADE_UP, "--seeds", "42", "--end-by", "2031-01-02T03:04:05",
                                 "--after-cell-cmd", "true --to bucket")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("HARD END: 2031-01-02T03:04:05+00:00. No ladder step, no cell and no second run of a cell "
                          "starts when its slot would end after it.", res.stdout)
            self.assertIn("SLOTS: a ladder step 642 s; a cell J 642 s, A 642 s, C 751.14 s", res.stdout)
            self.assertIn("AFTER EACH ROW: true --to bucket <rows file>, with a time limit of 120 s.", res.stdout)
            make_fleets(td)
            res = TestDryRun.dry(self, td, TestDryRun.MADE_UP, "--harness", "replay", "--seeds", "42", "--fleet-dir",
                                 str(td / "fleets"), "--fleets-table", str(td / "fleets.built"))
            self.assertIn("HARD END: none given (--end-by).", res.stdout)
            self.assertIn("CLEAN-UP ON THE REPLAY: the fleet harness writes the run record of each step.", res.stdout)


if __name__ == "__main__":
    unittest.main()
