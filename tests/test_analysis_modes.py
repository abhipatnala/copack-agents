"""Known-answer tests for the row rules of the modes and fleets that follow the first kit.

- A pair of two rows with no fleet file: the same block and seed, and equal,
  non-empty values in the columns that say what each guest does and from what
  image it starts.
- A replay of a trace fleet: the agents to verify are the row's
  ``verify_planned``, not the fleet size.
- Agent-aware swap, the kept-process control, tuned KSM and the one-host
  gate: what makes a row a run of its mode, and what the report says.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import failures, loaders, naming, new_numbers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_k1 import K1, SEEDS, density_row, f  # noqa: E402


class TestPairsWithNoFleetFile(K1):
    """Two E01 cells, 8 and 32 GiB of swap: the re-wake p50 is 40 ms and 20 ms, so the gain is 50%."""

    def setUp(self) -> None:
        super().setUp()
        self.cfg["contrasts"].append({"experiment": "E01", "treatment": {"x_swap_gb": "32"},
                                      "baseline": {"x_swap_gb": "8"}, "metrics": {"wake_p50_ms": "gain"}})

    def rows(self, **odd: object) -> list[dict[str, object]]:
        """``odd``: other columns for the 32 GiB row of seed 45."""
        rows = []
        for s in SEEDS:
            for gb, p50 in ((8, 40.0), (32, 20.0)):
                more = odd if (s, gb) == (45, 32) else {}
                rows.append(density_row("E01", s, mode="S_swap_golden", gb=gb, end_cause="oom_kill", swap_full=1,
                                        oom_kills=1, wake_p50_ms=p50 * f(s), **more))
        return rows

    def test_rows_have_no_fleet_file(self) -> None:
        self.assertEqual({r["workload_sha"] for r in self.rows()}, {""})
        self.assertEqual(new_numbers.NO_FILE_PAIR_COLUMNS, ("workload_id", "workload", "golden_sha"))

    def test_a_pair_with_equal_guest_and_image_is_accepted(self) -> None:
        self.put_swap(self.rows())
        res = self.run_build()
        gain = [c for c in res.contrasts if c.metric == "wake_p50_ms"]
        self.assertEqual(len(gain), 1)
        self.assertTrue(gain[0].name.endswith("WakePFiveZeroGain"), gain[0].name)
        self.assertAlmostEqual(gain[0].value, 50.0, places=4)
        self.assertEqual(self.printed(res)[gain[0].name], "50.0")
        self.assertEqual(len(gain[0].pair_values), 5)

    def test_a_pair_that_differs_in_one_column_is_refused(self) -> None:
        for column, value in (("golden_sha", "0f" * 16), ("workload", "calib_py"), ("workload_id", "calib_c-n32-s42")):
            with self.subTest(column=column):
                self.put_swap(self.rows(**{column: value}))
                with self.assertRaisesRegex(new_numbers.ComparableError,
                                            rf"pair 4/45 have no fleet file and differ in {column} "):
                    self.run_build()

    def test_an_empty_column_is_refused(self) -> None:
        self.put_swap(self.rows(golden_sha=""))
        with self.assertRaisesRegex(new_numbers.ComparableError, "1 run.s. of the contrast have an empty "
                                                                 "workload_sha.*needs a value in each of "
                                                                 "workload_id, workload, golden_sha"):
            self.run_build()

    def test_one_row_with_a_fleet_file_and_one_without_are_no_pair(self) -> None:
        self.put_swap(self.rows(workload_sha="a3f1c0de9b7e2d44"))
        with self.assertRaisesRegex(new_numbers.ComparableError, "have different workload_sha"):
            self.run_build()


class TestVerifyPlanned(unittest.TestCase):
    """A replayed agent with no tool step is never verified: 36 of the 48 agents of a trace fleet are."""

    ROW = {"errors": 0, "oom_kills": 0, "completed_turns": 400, "planned_turns": 400, "fleet_n": 48}

    def why(self, **more: object) -> list[str]:
        return failures.fleet_failure({**self.ROW, **more}, {})

    def test_every_agent_that_was_to_be_verified_is(self) -> None:
        self.assertEqual(self.why(verified_agents=36, verify_planned=36), [])

    def test_one_agent_short_of_the_plan_is_a_failed_run(self) -> None:
        self.assertEqual(self.why(verified_agents=35, verify_planned=36),
                         ["verified_agents=35 of 36 planned (verify_planned)"])

    def test_more_than_the_plan_is_no_good_count_either(self) -> None:
        self.assertEqual(self.why(verified_agents=48, verify_planned=36),
                         ["verified_agents=48 of 36 planned (verify_planned)"])

    def test_every_planned_turn_must_be_answered(self) -> None:
        self.assertEqual(self.why(verified_agents=36, verify_planned=36, completed_turns=399),
                         ["completed_turns=399 of 400"])

    def test_without_the_column_the_rule_is_the_fleet_size(self) -> None:
        self.assertEqual(self.why(verified_agents=36), ["verified_agents=36 of 48"])
        self.assertEqual(self.why(verified_agents=48), [])
        self.assertEqual(self.why(verified_agents=36, verify_planned=""), ["verified_agents=36 of 48"])


class TestModeRows(unittest.TestCase):
    ASWAP = {"mode": "swap_agent", "aswap_row_void": 0, "aswap_reclaim_interrupted": 0, "hook_errors": 0,
             "hook_calls": 40, "aswap_void": 0, "end_cause": "target_reached"}
    HUSK = {"mode": "husk_uffd", "hook_errors": 0, "hook_calls": 40, "husk_parks": 12, "husk_reads": 12,
            "husk_guest_mapped_kib_max": 0, "husk_guest_mem_kib": 688128, "husk_guest_map_kib_min": 688128,
            "husk_guest_page_kib_max": 4, "end_cause": "target_reached"}

    def why(self, row: dict, **more: object) -> list[str]:
        return failures.run_failure("density", {**row, **more}, {})

    def test_a_good_row_of_each_mode_counts(self) -> None:
        self.assertEqual(self.why(self.ASWAP), [])
        self.assertEqual(self.why(self.ASWAP, mode="swap_agent_turn_end"), [])
        self.assertEqual(self.why(self.HUSK), [])
        self.assertEqual(self.why(self.HUSK, husk_guest_mapped_kib_max=64), [])  # the bound itself is within it

    def test_agent_aware_swap_rows_that_do_not_count(self) -> None:
        self.assertEqual(self.why(self.ASWAP, aswap_row_void=1),
                         ["aswap_row_void=1 (the mode's own rules make the row void)"])
        self.assertEqual(self.why(self.ASWAP, aswap_reclaim_interrupted=2),
                         ["aswap_reclaim_interrupted=2 (a reclaim of the mode was interrupted)"])
        self.assertEqual(len(self.why(self.ASWAP, hook_errors=3)), 1)
        self.assertRegex(self.why(self.ASWAP, hook_errors=3)[0], "^hook_errors=3 ")
        self.assertRegex(self.why(self.ASWAP, hook_calls=0)[0], "^hook_calls=0 ")
        row = {k: v for k, v in self.ASWAP.items() if k != "aswap_reclaim_interrupted"}
        self.assertRegex(self.why(row)[0], "^no aswap_reclaim_interrupted value in a row of the mode swap_agent")
        row = {k: v for k, v in self.ASWAP.items() if not k.startswith("hook_")}
        self.assertEqual(len(self.why(row)), 2)  # no hook column at all: the row cannot be judged

    def test_aswap_void_does_not_make_such_a_row_void(self) -> None:
        self.assertEqual(self.why(self.ASWAP, aswap_void=7), [])
        # A row of the earlier form, with no verdict of its own, keeps the earlier rule.
        old = {"mode": "S_swap_golden", "aswap_void": 7, "end_cause": "target_reached"}
        self.assertRegex(self.why(old)[0], "^aswap_void=7 ")

    def test_husk_rows_that_are_not_the_control(self) -> None:
        self.assertEqual(self.why(self.HUSK, husk_parks=0, husk_reads=0),
                         ["husk_parks=0 (the mode parked no VM, so no husk existed)"])
        self.assertEqual(self.why(self.HUSK, husk_guest_mapped_kib_max=65),
                         ["husk_guest_mapped_kib_max=65 (a parked VM kept more than 64 KiB of its guest memory "
                          "mapped, so it is not the control)"])
        self.assertRegex(self.why(self.HUSK, hook_errors=1)[0], "^hook_errors=1 ")
        row = {k: v for k, v in self.HUSK.items() if k != "husk_guest_mapped_kib_max"}
        self.assertRegex(self.why(row)[0], "^no husk_guest_mapped_kib_max value in a row of the mode husk_uffd")
        # Hook calls above 0 alone do not show a husk: the row still needs husk_parks.
        self.assertRegex(self.why({k: v for k, v in self.HUSK.items() if k != "husk_parks"})[0],
                         "^no husk_parks value in a row of the mode husk_uffd")

    def test_the_mapped_size_must_stand_for_every_parked_vm(self) -> None:
        """A mapped size of 0 over no reading says nothing: the stand-in runtime reads no process."""
        self.assertEqual(self.why(self.HUSK, husk_reads=0),
                         ["husk_reads=0 (not every one of the 12 parked VM(s) was read, so the mapped size rests on "
                          "a part of them)"])
        self.assertEqual(self.why(self.HUSK, husk_guest_map_kib_min=4096),
                         ["husk_guest_map_kib_min=4096 (a reading's mappings do not cover the whole guest memory)"])
        self.assertEqual(self.why(self.HUSK, husk_guest_page_kib_max=2048),
                         ["husk_guest_page_kib_max=2048 (the bound of the mapped size is for 4 KiB pages)"])

    def test_a_built_in_mode_is_not_touched(self) -> None:
        self.assertEqual(self.why({"mode": "V2_uffd_noswap", "end_cause": "target_reached"}), [])


class TestModeNotes(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.results = Path(self.tmp.name) / "results"
        self.folder = self.results / "runs" / "E08"
        self.folder.mkdir(parents=True)

    def notes(self, rows: list[dict]) -> list[str]:
        cell = loaders.Cell("E08", (("x_mode", str(rows[0].get("mode", ""))),))
        for i, row in enumerate(rows):
            cell.runs[(str(i + 1), 42 + i, "")] = dict(row, run_id=f"density-run{i}", _file="results/runs/E08/density.jsonl")
        out = new_numbers.NewResult([], [], [])
        new_numbers._mode_notes(out, "E08", {"factors": []}, [cell], self.results)
        return out.notes

    def test_ksm_that_merged_nothing_is_said(self) -> None:
        rows = [{"mode": "tuned_ksm", "tuned_ksm_sharing_max": 0}, {"mode": "tuned_ksm", "tuned_ksm_sharing_max": 5120}]
        self.assertEqual(self.notes(rows), ["E08 the cell: KSM MERGED NOTHING in 1 of 2 run(s) (tuned_ksm_sharing_max "
                                            "is 0): the cell's numbers are not a KSM result"])
        self.assertEqual(self.notes(rows[1:]), [])
        self.assertEqual(self.notes([{"mode": "tuned_all", "tuned_ksm_sharing_max": 0}]), [])

    def test_aswap_void_is_given_for_each_cell(self) -> None:
        rows = [{"mode": "swap_agent", "aswap_void": 0}, {"mode": "swap_agent", "aswap_void": 3}, {"mode": "swap_agent"}]
        self.assertEqual(self.notes(rows), ["E08 the cell: aswap_void of its 3 run(s): 0, 3, no value. It does not "
                                            "make a row void: the kernel can push pages out again at the limit"])

    def test_admission_escapes_of_a_husk_cell_come_from_the_summary_file(self) -> None:
        (self.folder / "density.summary.json").write_text(json.dumps([
            {"run_id": "density-run0", "mode": "husk_uffd", "coordinator_summary": {"admission_escapes": 0}},
            {"run_id": "density-run1", "mode": "husk_uffd", "coordinator_summary": {"admission_escapes": 2}},
        ]), encoding="utf-8")
        rows = [{"mode": "husk_uffd", "husk_dead_wakes": 0}, {"mode": "husk_uffd", "husk_dead_wakes": 1},
                {"mode": "husk_uffd"}, {"mode": "husk_uffd", "husk_admission_escapes": 3}]
        self.assertEqual(self.notes(rows), [
            "E08 the cell: admission_escapes of its 4 run(s), from coordinator_summary in the summary file: 0, 2, "
            "not in a summary file, 3 (from the row's husk_admission_escapes; not in a summary file). With every VM "
            "parked as a husk, a wake can go in above the admission cap. husk_dead_wakes: 0, 1, no value, no value"])

    def test_a_gate_that_was_sampled_slowly_gets_a_note(self) -> None:
        rows = [{"mode": "C", "gate_samples": 1000, "gate_observed_s": 2.0},  # 500 for each second: no note
                {"mode": "C", "gate_samples": 998, "gate_observed_s": 2.0},
                {"mode": "C", "gate_samples": "", "gate_observed_s": ""}]  # a cell with no gate
        self.assertEqual(self.notes(rows), ["E08 the cell: GATE SAMPLED SLOWLY in 1 run(s): fewer than 500 samples "
                                            "for each second of gate_observed_s, so the share of closed time can "
                                            "miss short closed times: density-run1 (499 for each second)"])

    def test_the_gate_share_is_labelled_by_what_it_measures(self) -> None:
        label = naming.COLUMN_MEANING["gate_closed_share_pct"]
        self.assertIn("LLM request waiting for its first token", label)
        self.assertNotIn("I/O", label)


if __name__ == "__main__":
    unittest.main()
