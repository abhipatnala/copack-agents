"""The replay path of the one-host script: the horizon, the exit code, the budgets, the verdict and the cell order.

The one-host script runs with
the stand-in lane of test_w2_colo.py. No test starts a VM or a server.
"""

from __future__ import annotations

import unittest
from unittest import mock

from test_harness_fc_support import short_tmpdir
from test_w2_colo import Host, TestDryRun, oh
from test_w2_colo_replay import PLANNED, TOOL_AGENTS, make_fleets, replay, runs_env


class TestShortFiles(unittest.TestCase):
    """The horizon of the workload id is an option, and a cell cut for time is not run again."""

    def test_the_horizon_picks_the_fleet_file_and_the_slot(self) -> None:
        with short_tmpdir() as td:  # each seed has its file of 600 s and a short twin of 240 s
            host = Host(td)
            make_fleets(td, twins=(240,))
            code, text = replay(host, td, "--seeds", "42", "--no-ladder")
            self.assertEqual(code, 0, text)
            files = {e["COPACK_FLEET_FILE"].rsplit("/", 1)[1] for e in runs_env(host).values()}
            self.assertEqual(files, {"ghcp-n48-s42-0601T1400w120f60h600.json"})  # today's value is the default
            self.assertEqual(host.rows("E21", "rows")[0]["slot_s"], "690.0")
        with short_tmpdir() as td:
            host = Host(td)
            make_fleets(td, twins=(240,))
            code, text = replay(host, td, "--seeds", "42,43", "--no-ladder", "--fleet-horizon-s", "240")
            self.assertEqual(code, 0, text)
            files = [e["COPACK_FLEET_FILE"].rsplit("/", 1)[1] for e in runs_env(host).values()]
            self.assertEqual(set(files), {"ghcp-n48-s42-0601T1400w120f60h240.json", "ghcp-n48-s43-0601T1400w120f60h240.json"})
            # The short file is checked against its own line of the table, and the slot is from its horizon.
            rows = host.rows("E21", "rows")
            self.assertEqual({r["held_fleet"] for r in rows}, {"1"})
            self.assertEqual([r["slot_s"] for r in rows[:3]], ["330.0", "330.0", "370.8"])  # J, A, C: 240 s x factor + 90 s
            self.assertEqual({r["fleet_file"] for r in rows if r["seed"] == "43"}, {"ghcp-n48-s43-0601T1400w120f60h240.json"})
        with short_tmpdir() as td:  # a horizon that the table does not have stops the run in its checks
            host = Host(td)
            make_fleets(td, twins=(240,))
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--fleet-horizon-s", "300")
            self.assertEqual((code, host.calls()), (1, []), text)
            self.assertIn("the fleets table has 0 lines for E-COLO-1 with 48 agents, a horizon of 300 s and seed 42", text)
        with short_tmpdir() as td:  # a twin whose bytes are not the table's is refused, as the long file is
            host = Host(td)
            folder, _table = make_fleets(td, twins=(240,))
            path = folder / "ghcp-n48-s42-0601T1400w120f60h240.json"
            path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--fleet-horizon-s", "240")
            self.assertEqual((code, host.calls()), (1, []), text)
            self.assertIn("has the checksum", text)

    def test_a_line_names_its_fleet_file_by_the_full_workload_id(self) -> None:
        # The twin M of a fleet file: the id of the long file with m9, the same horizon, in the same table.
        long_42, m9_42, m9_43 = (f"ghcp-n48-s{s}-0601T1400w120f60h600{m}" for s, m in ((42, ""), (42, "m9"), (43, "m9")))
        with short_tmpdir() as td:  # the horizon alone finds two lines, and the run stops
            host = Host(td)
            make_fleets(td, first_calls=(9,))
            code, text = replay(host, td, "--seeds", "42", "--no-ladder")
            self.assertEqual((code, host.calls()), (1, []), text)
            self.assertIn("the fleets table has 2 lines for E-COLO-1 with 48 agents, a horizon of 600 s and seed 42", text)
            # A dry run says the same and stops there. It does not end in a traceback.
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--dry-run")
            self.assertEqual((code, host.calls()), (1, []), text)
            self.assertIn("THE DRY RUN STOPS HERE: the fleets table has 2 lines for E-COLO-1", text)
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--dry-run", "--workload-id", m9_42)
            self.assertEqual(code, 0, text)
            self.assertIn(f"{m9_42}.json", text)
        with short_tmpdir() as td:
            host = Host(td)
            _folder, table = make_fleets(td, first_calls=(9,))
            code, text = replay(host, td, "--seeds", "42,43", "--no-ladder", "--workload-id", f"{m9_42},{m9_43}")
            self.assertEqual(code, 0, text)
            files = {e["COPACK_FLEET_FILE"].rsplit("/", 1)[1] for e in runs_env(host).values()}
            self.assertEqual(files, {f"{m9_42}.json", f"{m9_43}.json"})
            rows = host.rows("E21", "rows")
            self.assertEqual({r["held_fleet"] for r in rows}, {"1"})
            self.assertEqual(rows[0]["slot_s"], "690.0")  # the horizon is that of the id's line, and so is the slot
            # The row's workload_sha is the twin's own line of the table, not the long file's.
            sha = {line.split()[9]: line.split()[10][:16] for line in table.read_text(encoding="utf-8").splitlines()[1:]}
            self.assertNotEqual(sha[m9_42], sha[long_42])
            self.assertEqual({r["workload_sha"] for r in rows if r["seed"] == "42"}, {sha[m9_42]})
        with short_tmpdir() as td:  # the long file by its id, when the table has both
            host = Host(td)
            make_fleets(td, first_calls=(9,))
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--workload-id", long_42)
            self.assertEqual(code, 0, text)
            self.assertEqual({e["COPACK_FLEET_FILE"].rsplit("/", 1)[1] for e in runs_env(host).values()}, {f"{long_42}.json"})
        for ids, seeds, why in (
                (f"{m9_42}x", "42", f"the fleets table has 0 lines with the workload id {m9_42}x"),  # not in the table
                (m9_42, "42,43", "--workload-id names 0 fleet files of seed 43"),  # a seed with no id
                (f"{m9_42},{long_42}", "42", "--workload-id names 2 fleet files of seed 42")):  # two ids of one seed
            with short_tmpdir() as td:
                host = Host(td)
                make_fleets(td, first_calls=(9,))
                code, text = replay(host, td, "--seeds", seeds, "--no-ladder", "--workload-id", ids)
                self.assertEqual((code, host.calls()), (1, []), text)
                self.assertIn(why, text)
        with short_tmpdir() as td:  # an id that the table has twice
            host = Host(td)
            _folder, table = make_fleets(td, first_calls=(9,))
            twice = [line for line in table.read_text(encoding="utf-8").splitlines() if f" {m9_42} " in line]
            table.write_text(table.read_text(encoding="utf-8") + twice[0] + "\n", encoding="utf-8")
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--workload-id", m9_42)
            self.assertEqual((code, host.calls()), (1, []), text)
            self.assertIn(f"the fleets table has 2 lines with the workload id {m9_42}", text)

    def test_a_cell_j_that_was_cut_for_time_is_not_run_again_and_stops_the_run(self) -> None:
        with short_tmpdir() as td, mock.patch.object(oh, "SLOT_S", 4.0):
            host = Host(td)
            host.scenario(J_a1={"sleep": 60.0})
            code, text = host.main("--seeds", "47,48", "--no-ladder")
            # One run of J, no second run, and no later seed: the next J would be cut by the same limit.
            self.assertEqual((code, host.runs()), (4, ["s47_J_a1"]), text)
            self.assertIn("SEED 47 CELL J: it was cut for time, so it does not run again.", text)
            self.assertIn("would repeat, so no later seed runs", text)
            # The reason is the time limit, and not the lane or the server.
            self.assertIn("cell J of seed 47 was cut for time", text)
            self.assertIn("The same limit would cut cell J of every seed.", text)


class TestRateLine(unittest.TestCase):
    """A few minutes into a fleet the run prints the server's rate and the cell's time."""

    def test_the_rate_line_gives_the_time_of_the_cell_at_the_servers_rate(self) -> None:
        line = oh.rate_line("s42_J_a1", 180.0, [100.0, 110.0, 114.0], 314825, 4140.0)
        self.assertEqual(line, "RATE s42_J_a1, 180 s into the fleet: 108.0 output tokens a second, the mean of 3 lines "
                               "of the server's log. The fleet file asks for 314825 output tokens: 2915 s at this "
                               "rate. The time limit of this call is 4140 s.")
        late = oh.rate_line("s42_J_a1", 180.0, [108.0], 314825, 1035.0)
        self.assertTrue(late.endswith("The time limit of this call is 1035 s. AT THIS RATE THE CALL IS CUT BEFORE ITS "
                                      "FLEET ENDS."))
        self.assertEqual(oh.rate_line("L1", 180.0, [], None, 963.0),
                         "RATE L1, 180 s into the fleet: the server's log has no rate line yet.")
        self.assertNotIn("asks for", oh.rate_line("L5", 180.0, [50.0], None, 963.0))  # the ladder has no fleet file
        with short_tmpdir() as td:
            log = td / "server.log"
            log.write_text("INFO start\n(APIServer pid=7) INFO [loggers.py:347] Engine 000: Avg prompt throughput: "
                           "3489.7 tokens/s, Avg generation throughput: 15.9 tokens/s, Running: 9 reqs\nINFO x\n"
                           "Engine 000: Avg prompt throughput: 1.0 tokens/s, Avg generation throughput: 86.3 tokens/s,\n",
                           encoding="utf-8")
            self.assertEqual(oh.generation_rates(log), [15.9, 86.3])
            self.assertEqual(oh.generation_rates(td / "none.log"), [])
            folder, _table = make_fleets(td)
            self.assertEqual(oh.fleet_output_tokens(folder / "ghcp-n48-s42-0601T1400w120f60h600.json"), 0)
            self.assertIsNone(oh.fleet_output_tokens(td / "none.json"))

    def test_a_run_prints_the_rate_line_of_a_fleet_that_lasts(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            host.scenario(J_a1={"sleep": 2.0, "rates": [100.0, 110.0, 114.0]})
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--skip-cells", "A,C,D,I,C_tight",
                                "--rate-after-s", "0.5")
            self.assertEqual(code, 0, text)
            self.assertIn("RATE s42_J_a1, 0.5 s into the fleet: 108.0 output tokens a second, the mean of 3 lines of "
                          "the server's log.", text)
            self.assertEqual(text.count("RATE "), 1)  # once, and only for a fleet that lasts so long


class TestExitCode(unittest.TestCase):
    """The exit code is not 0 when the last run of any cell did not hold."""

    def test_one_cell_whose_last_run_did_not_hold_is_no_clean_end(self) -> None:
        with short_tmpdir() as td:  # J holds, C fails twice, I holds
            host = Host(td)
            host.scenario(C_a1={"errors": 2, "end_cause": "rpc_timeout"}, C_a2={"errors": 1, "end_cause": "rpc_timeout"})
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertEqual((code, host.runs()), (4, ["s47_J_a1", "s47_C_a1", "s47_C_a2", "s47_I_a1"]), text)
            self.assertIn("Cells whose last run did not hold: C of seed 47.", text)
            self.assertNotIn("ONE HOST: done", text)
        with short_tmpdir() as td:  # a first run that failed and a second run that held is a clean end
            host = Host(td)
            host.scenario(C_a1={"errors": 2, "end_cause": "rpc_timeout"})
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertEqual(code, 0, text)
            self.assertIn("ONE HOST: done", text)


class TestBudgets(unittest.TestCase):
    """J's peak at its cap stops the run, and a tight budget at or above the main one is left out."""

    def test_a_peak_of_j_at_its_cap_is_no_measure(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            host.scenario(J_a1={"sb_ram_peak_mb": float(oh.J_CAP_MB)})
            code, text = host.main("--seeds", "47,48", "--no-ladder")
            self.assertEqual((code, host.runs()), (4, ["s47_J_a1"]), text)
            self.assertIn(f"J's peak of {oh.J_CAP_MB} MiB is at or above its cap of {oh.J_CAP_MB} MiB", text)
        with short_tmpdir() as td:  # one MiB below the cap is a peak
            host = Host(td)
            host.scenario(J_a1={"sb_ram_peak_mb": float(oh.J_CAP_MB - 1)})
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertEqual(code, 0, text)

    def test_a_tight_budget_at_or_above_the_main_one_is_left_out_with_a_row(self) -> None:
        self.assertEqual(oh.budget_too_small("C_tight", {"main": 3072, "tight": 3071}), "")
        for tight in (3072, 4000):
            self.assertEqual(oh.budget_too_small("C_tight", {"main": 3072, "tight": tight}),
                             f"its tight budget of {tight} MiB is at or above the main budget of 3072 MiB")
        self.assertEqual(oh.budget_too_small("C", {"main": 3072, "tight": 4000}), "")
        with short_tmpdir() as td:  # a peak of 20,000 MiB: the main budget is 3 GiB, and 20% of the peak is 4,000 MiB
            host = Host(td)
            host.scenario(J_a1={"sb_ram_peak_mb": 20000.0})
            code, text = replay(host, td, "--seeds", "42", "--no-ladder")
            self.assertEqual(code, 0, text)
            self.assertEqual(list(runs_env(host)), ["s42_J_a1", "s42_A_a1", "s42_C_a1", "s42_D_a1", "s42_I_a1"])
            left = {r["cell"]: r["not_run_because"] for r in host.rows("E21", "rows", left_out=True)}
            self.assertEqual(left["C_tight"], "its tight budget of 4000 MiB is at or above the main budget of 3072 MiB")


class TestRowAgainstThePlan(unittest.TestCase):
    """What the verdict of a replay row compares, and the column that no harness has."""

    GOOD = {"end_cause": "target_reached", "n_agents": "48", "completed_turns": "96", "verified_agents": "40",
            "errors": "0", "oom_kills": "0", "freeze_rollbacks": "0", "admit_waits": "0", "open_turns": "",
            "unstarted_turns": "", "workload_sha": "32331e81073780fc", "sandbox_mode": "copack"}

    def held(self, row: dict, reference: bool = False) -> tuple[bool, str]:
        return oh.held_fleet_replay(row, 48, 0, PLANNED, reference, TOOL_AGENTS, expect_sha="32331e81073780fc",
                                    expect_mode="dram" if reference else "copack")

    def test_the_row_names_the_fleet_file_and_the_mode_of_the_plan(self) -> None:
        self.assertEqual(self.held(self.GOOD), (True, ""))
        for change, word in (
            ({"workload_sha": "b116ce822b15bb11"}, "the row's workload_sha is b116ce822b15bb11, and the fleet file of "
                                                   "the table has 32331e81073780fc"),
            ({"workload_sha": ""}, "the row's workload_sha is empty"),
            ({"sandbox_mode": "swap_plain"}, "the row's sandbox_mode is swap_plain, and the cell's overlay names copack"),
            ({"sandbox_mode": "custom"}, "the cell's overlay names copack"),
            ({"sandbox_mode": ""}, "the row's sandbox_mode is empty"),
        ):
            ok, why = self.held({**self.GOOD, **change})
            self.assertEqual((ok, why), (False, why))
            self.assertIn(word, why)

    def test_a_cut_call_needs_the_horizon_in_the_row(self) -> None:
        cut = {**self.GOOD, "completed_turns": "90", "open_turns": "4", "unstarted_turns": "2"}
        ok, why = self.held(cut)  # these files have no horizon, so the harness can cut nothing
        self.assertEqual((ok, why), (False, "6 turns are counted as cut, and the row names no horizon"))
        self.assertEqual(self.held({**cut, "horizon_ms": "600000"}), (True, ""))
        self.assertFalse(self.held({**self.GOOD, "completed_turns": "0", "unstarted_turns": "96"})[0])

    def test_an_empty_count_of_waits_in_the_reference_is_not_held(self) -> None:
        j = {**self.GOOD, "sandbox_mode": "dram"}
        self.assertEqual(self.held(j, reference=True), (True, ""))
        ok, why = self.held({**j, "admit_waits": ""}, reference=True)
        self.assertEqual((ok, why), (False, "an empty count of wakes waited in the reference, whose cap must hold none"))
        self.assertTrue(self.held({**self.GOOD, "admit_waits": ""})[0])  # only the reference has the rule

    def test_a_run_whose_row_is_not_the_plans_does_not_hold(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            host.scenario(C_a1={"workload_sha": "0123456789abcdef"}, D_a1={"sandbox_mode": "swap_plain"},
                          J_a1={"admit_waits": ""})
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--skip-cells", "A,I,C_tight")
            self.assertEqual(code, 0, text)
            rows = {(r["cell"], r["attempt"]): r for r in host.rows("E21", "rows")}
            self.assertEqual([(key, r["held_fleet"]) for key, r in rows.items()],
                             [(("J", "1"), "0"), (("J", "2"), "1"), (("C", "1"), "0"), (("C", "2"), "1"),
                              (("D", "1"), "0"), (("D", "2"), "1")])
            self.assertIn("an empty count of wakes waited", rows[("J", "1")]["not_held_because"])
            self.assertIn("the row's workload_sha is 0123456789abcdef", rows[("C", "1")]["not_held_because"])
            self.assertIn("the row's sandbox_mode is swap_plain, and the cell's overlay names copack",
                          rows[("D", "1")]["not_held_because"])

    def test_no_harness_has_a_column_for_failed_wakes(self) -> None:
        self.assertEqual(oh.FAILURE_COLUMNS, ("errors", "parent_cg_oom_kills", "freeze_failures"))
        self.assertNotIn("wake_failures", oh.COPIED)
        self.assertNotIn("wake_failures", oh.ROW_COLUMNS)
        # A wake that fails raises, so it is in errors. A cell of that name changes no verdict.
        self.assertEqual(self.held({**self.GOOD, "wake_failures": "1"}), (True, ""))
        real = {"end_cause": "target_reached", "n_agents": "8", "turns_per_agent": "3", "completed_turns": "24",
                "verified_agents": "8", "oom_kills": "0", "errors": "0", "wake_failures": "1"}
        self.assertEqual(oh.held_fleet(real, 8), (True, ""))
        self.assertFalse(oh.held_fleet({**real, "errors": "1"}, 8)[0])


class TestOrder(unittest.TestCase):
    """An option for the order of cells A and C after J."""

    def test_c_runs_before_a_with_the_option_and_the_row_says_so(self) -> None:
        self.assertEqual(oh.ordered(oh.FULL_CELLS, True)[:4], ("J", "C", "A", "D"))
        self.assertEqual(oh.ordered(oh.FULL_CELLS, False), oh.FULL_CELLS)
        self.assertEqual(oh.ordered(oh.TAIL_CELLS, True), oh.TAIL_CELLS)  # no cell A: nothing to change
        with short_tmpdir() as td:
            host = Host(td)
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--c-before-a")
            self.assertEqual(code, 0, text)
            self.assertEqual(list(runs_env(host)), ["s42_J_a1", "s42_C_a1", "s42_A_a1", "s42_D_a1", "s42_I_a1",
                                                    "s42_C_tight_a1"])
            self.assertEqual({r["c_before_a"] for r in host.rows("E21", "rows")}, {"1"})
            # The rows say in which order the cells ran: C has a place before A.
            order = {r["cell"]: r["cell_order"] for r in host.rows("E21", "rows")}
            self.assertEqual(order, {"J": "1", "C": "2", "A": "3", "D": "4", "I": "5", "C_tight": "6"})
            # The cells are the same cells: only their place changes.
            env = runs_env(host)
            self.assertTrue(env["s42_A_a1"]["COPACK_FC_CONFIG"].endswith("overlay_fleet_swap_plain.json"))
            self.assertTrue(env["s42_C_a1"]["COPACK_FC_CONFIG"].endswith("overlay_fleet_copack.json"))
        with short_tmpdir() as td:
            host = Host(td)
            code, text = replay(host, td, "--seeds", "42", "--no-ladder")
            self.assertEqual(code, 0, text)
            self.assertEqual(list(runs_env(host))[:3], ["s42_J_a1", "s42_A_a1", "s42_C_a1"])
            self.assertEqual({r["c_before_a"] for r in host.rows("E21", "rows")}, {"0"})

    def test_the_rows_say_in_which_order_the_cells_of_a_seed_ran(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            # Cell A does not hold in its first run and runs again. Cell D is left out and does not start.
            host.scenario(s42_A_a1={"end_cause": "rpc_timeout", "exit": 4})
            code, text = replay(host, td, "--seeds", "42,43", "--no-ladder", "--skip-cells", "D")
            self.assertEqual(code, 0, text)
            rows = host.rows("E21", "rows")
            got = [(r["seed"], r["cell"], r["attempt"], r["cell_order"]) for r in rows]
            self.assertEqual(got[:6], [("42", "J", "1", "1"), ("42", "A", "1", "2"), ("42", "A", "2", "2"),
                                       ("42", "C", "1", "3"), ("42", "I", "1", "4"), ("42", "C_tight", "1", "5")])
            self.assertEqual(got[6:8], [("43", "J", "1", "1"), ("43", "A", "1", "2")])  # each seed counts from 1
            # A cell that did not start has a row with no place.
            self.assertEqual({r["cell_order"] for r in host.rows("E21", "rows", left_out=True)}, {""})
            # What the analysis counts: the seeds whose cell C has a place before cell A.
            place = {(r["seed"], r["cell"]): int(r["cell_order"]) for r in rows}
            self.assertEqual([s for s in ("42", "43") if place[(s, "C")] < place[(s, "A")]], [])

    def test_the_dry_run_prints_the_order(self) -> None:
        with short_tmpdir() as td:
            folder, table = make_fleets(td)
            res = TestDryRun.dry(self, td, "seed,cell,sb_ram_peak_mb,kv_working_set_bytes\n42,J,9000,10737418240\n",
                                 "--harness", "replay", "--seeds", "42", "--fleet-dir", str(folder), "--fleets-table",
                                 str(table), "--c-before-a", "--no-ladder")
            self.assertIn("J 690 s, C 792 s, A 690 s, D 792 s", res.stdout)
            self.assertLess(res.stdout.index("=== SEED 42 CELL C ==="), res.stdout.index("=== SEED 42 CELL A ==="))


if __name__ == "__main__":
    unittest.main()
