"""The budgets of a cell from the row of its all-in-DRAM reference (mock runtime)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import unittest

import benchmarks.fleet_budgets as budgets

from fleet_vm_support import run_fleet, small_fleet
from test_harness_fc_support import short_tmpdir

N = 4
CAP_MB = 4096
SHA = "0123456789abcdef"


def as_file_row(row: dict, **more) -> dict:
    """A row as the results file holds it: text, with the common columns a budget reads."""
    full = {**row, "workload_sha": SHA, "fleet_n": N, "run_id": "r1",
            "cell_extra": f"client_timeout_s=600;sandbox_ram_mb={CAP_MB}", **more}
    return {k: str(v) for k, v in full.items()}


def write_rows(path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = budgets.main(list(argv))
    return rc, out.getvalue(), err.getvalue()


class TestBudgets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fleet = small_fleet(N, calls=2)
        with short_tmpdir() as td:
            cls.ref, _, _ = run_fleet(td, "d", cls.fleet, {"sandbox_mode": "dram"}, cap_mb=CAP_MB)
            cls.swap, _, _ = run_fleet(
                td, "s", cls.fleet, {"sandbox_mode": "swap_plain", "swap_max_mb": 4096}, cap_mb=CAP_MB
            )

    def test_budgets_are_shares_of_the_reference_peak_and_a_cell_runs_under_them(self) -> None:
        self.assertEqual((self.ref["sandbox_mode"], self.ref["admit_waits"]), ("dram", 0))
        peak = self.ref["sb_ram_peak_mb"]
        got = budgets.budgets_from_reference(as_file_row(self.ref))
        self.assertEqual(got["reference_peak_mb"], peak)
        self.assertEqual(got["budgets_mb"], {"50": int(peak * 0.5), "20": int(peak * 0.2)})
        self.assertEqual((got["workload_sha"], got["fleet_n"]), (SHA, str(N)))
        # The same fleet under the tight budget, in CoPack: the row is clean, and the
        # peak of the frozen fleet is below the reference's.
        with short_tmpdir() as td:
            row, _, _ = run_fleet(
                td, "c", self.fleet, {"sandbox_mode": "copack"}, cap_mb=max(got["budgets_mb"]["50"], 384)
            )
        self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
        self.assertLess(row["sb_ram_peak_mb"], peak)

    def test_the_command_finds_the_one_reference_row_of_the_fleet_file(self) -> None:
        with short_tmpdir() as td:
            path = td / "rows.csv"
            write_rows(path, [as_file_row(self.swap), as_file_row(self.ref),
                              as_file_row(self.ref, workload_sha="f" * 16)])
            rc, out, err = run_cli("--results", str(path), "--workload-sha", SHA)
            self.assertEqual((rc, err), (0, ""))
            self.assertEqual(json.loads(out)["budgets_mb"]["20"], int(self.ref["sb_ram_peak_mb"] * 0.2))
            # Two references of one fleet file: the run id must choose.
            write_rows(path, [as_file_row(self.ref), as_file_row(self.ref, run_id="r2")])
            rc, out, err = run_cli("--results", str(path), "--workload-sha", SHA)
            self.assertEqual((rc, out), (2, ""))
            self.assertIn("2 reference rows", err)
            self.assertEqual(run_cli("--results", str(path), "--workload-sha", SHA, "--run-id", "r2")[0], 0)
            # No reference, and no file.
            self.assertEqual(run_cli("--results", str(path), "--workload-sha", "0" * 16)[0], 2)
            self.assertEqual(run_cli("--results", str(td / "none.csv"), "--workload-sha", SHA)[0], 2)

    def test_a_row_that_is_no_valid_reference_gives_no_budget(self) -> None:
        peak = self.ref["sb_ram_peak_mb"]
        for change, text in (
            ({"sandbox_mode": "swap_plain"}, "not a reference row"),
            ({"sandbox_mode": ""}, "not a reference row"),
            ({"end_cause": "oom_kill"}, "did not hold its fleet"),
            ({"errors": 1}, "errors is 1"),
            ({"completed_turns": 0}, "answered no turn"),
            ({"completed_turns": ""}, "no number in completed_turns"),
            ({"oom_kills": 2}, "oom_kills is 2"),
            ({"admit_waits": 3}, "admit_waits is 3"),
            ({"admit_waits": ""}, "no number in admit_waits"),
            ({"sb_ram_peak_mb": 0}, "measured no memory"),
            ({"sb_ram_peak_mb": "nan"}, "measured no memory"),
            ({"cell_extra": f"sandbox_ram_mb={int(peak)}"}, "reached its cap"),
            ({"sb_ram_peak_mb": 3.0}, "below 1 MiB"),
        ):
            with self.assertRaises(ValueError, msg=str(change)) as ctx:
                budgets.budgets_from_reference(as_file_row(self.ref, **change))
            self.assertIn(text, str(ctx.exception))
        with self.assertRaises(ValueError):
            budgets.budgets_from_reference(as_file_row(self.swap))


if __name__ == "__main__":
    unittest.main()
