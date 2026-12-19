"""Per-command timing rows: commands.csv beside the results file.

One row per sandbox command, keyed by run_id, agent_id, turn and step. The
stub sandbox takes 30 ms to wake and 500 ms per PATCH_AND_TEST, so every time
in the rows below follows from contract 1.2 and those two numbers.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchmarks import messy_real_world_stress as messy
from harness_fleet_stubs import read_csv_rows, run_main

FLEET_PATH = Path(__file__).resolve().parent / "data" / "fleet-example.json"
DELTA = ["--mode", "delta", "--evict", "auto_belady", "--sched", "vft", "--io-gate", "--admit-order", "warm"]


def slow(rec) -> None:
    rec.acquire_ms = 30.0
    rec.op_ms["PATCH_AND_TEST"] = 500.0


class TestCommandRows(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_cmd_") as d:
            r = run_main(messy, Path(d), DELTA + ["--fleet-file", str(FLEET_PATH)], setup=slow)
            assert r["rc"] == 0, (r["error"], r["stderr"])
            cls.result = read_csv_rows(r["out_csv"])[0]
            cls.path = r["out_csv"].parent / "commands.csv"
            cls.header = cls.path.read_text(encoding="utf-8").splitlines()[0].split(",")
            cls.rows = read_csv_rows(cls.path)

    def pick(self, agent: str) -> list[tuple]:
        return [
            (r["turn"], r["step"], r["op"], r["arrival_s"], r["start_s"], r["end_s"], r["wake_ms"],
             r["cmd_ms"], r["since_arrival_ms"], r["ok"])
            for r in self.rows if r["agent_id"] == agent
        ]

    def test_header_and_keys(self) -> None:
        self.assertEqual(tuple(self.header), messy.COMMAND_COLUMNS)
        keys = [(r["run_id"], r["agent_id"], r["turn"], r["step"]) for r in self.rows]
        self.assertEqual(len(keys), len(set(keys)), "run_id, agent_id, turn and step are a key")
        self.assertEqual({r["run_id"] for r in self.rows}, {self.result["run_id"]})
        self.assertEqual({r["schema"] for r in self.rows}, {"copack-commands/1"})

    def test_a000_rows(self) -> None:
        self.assertEqual(self.pick("a000"), [
            ("1", "0", "ANALYZE", "0.2", "0.23", "0.23", "30.0", "0.0", "30.0", "1"),
            # turn 1 holds to 0.23 + 0.42 = 0.65; +0.06 gap, +0.05 call, +0.12 gap: turn 2 at 0.88
            ("2", "0", "PATCH_AND_TEST", "0.88", "0.91", "1.41", "30.0", "500.0", "530.0", "1"),
            ("2", "1", "VERIFY", "0.88", "1.41", "1.41", "30.0", "0.0", "530.0", "1"),
        ])

    def test_sleep_tools_are_one_command_each(self) -> None:
        self.assertEqual(self.pick("a001"), [
            ("1", "0", "SLEEP", "2.64", "2.67", "3.92", "30.0", "1250.0", "1280.0", "1"),
            # the end tool is turn 2, after the two calls; it holds the slot around VERIFY
            ("2", "0", "SLEEP", "4.01", "4.04", "7.04", "30.0", "3000.0", "3030.0", "1"),
            ("2", "1", "VERIFY", "4.01", "4.04", "4.04", "30.0", "0.0", "30.0", "1"),
        ])

    def test_repo_agent_rows(self) -> None:
        self.assertEqual([(r[0], r[1], r[2]) for r in self.pick("mdev_002")], [
            ("0", "0", "ANALYZE"), ("1", "0", "PATCH_AND_TEST"), ("1", "1", "VERIFY"),
        ])

    def test_rows_pass_the_leak_rule(self) -> None:
        for r in self.rows:
            messy.check_row_leaks(r)


class TestCommandRowsGenerated(unittest.TestCase):
    def test_generated_fleet_writes_one_row_per_command(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_cmd_") as d:
            r = run_main(messy, Path(d), DELTA + ["--n-list", "6"])
            self.assertEqual(r["rc"], 0, r["error"])
            rows = read_csv_rows(r["out_csv"].parent / "commands.csv")
        rpc = [e for e in r["rec"].events if e["kind"].startswith("rpc_") and not e["kind"].endswith("_done")]
        self.assertEqual(len(rows), len(rpc))
        self.assertEqual(sorted(r["op"] for r in rows), sorted(e["kind"][4:] for e in rpc))
        profiles = {p.agent_id: p for p in messy.sample_messy_fleet(6, 4, 42)}
        for aid, p in profiles.items():
            turns = sorted({int(r["turn"]) for r in rows if r["agent_id"] == aid})
            self.assertEqual(turns, list(range(p.turns)))
            last = [r["op"] for r in rows if r["agent_id"] == aid and int(r["turn"]) == p.turns - 1]
            self.assertEqual(last[-1], "VERIFY")

    def test_failed_command_is_a_row_with_a_sanitized_error(self) -> None:
        def fail(rec) -> None:
            rec.fail_ops.add("ANALYZE")

        with tempfile.TemporaryDirectory(prefix="hf_cmd_") as d:
            r = run_main(messy, Path(d), DELTA + ["--n-list", "2"], setup=fail)
            rows = read_csv_rows(r["out_csv"].parent / "commands.csv")
        self.assertEqual([(x["op"], x["ok"], x["error"]) for x in rows], [("ANALYZE", "0", "stub failure of ANALYZE")] * 2)

    def test_two_runs_append_to_one_file(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_cmd_") as d:
            out = Path(d) / "r" / "m.csv"
            for _ in range(2):
                r = run_main(messy, Path(d), DELTA + ["--n-list", "2", "--out-csv", str(out)])
                self.assertEqual(r["rc"], 0, r["error"])
            rows = read_csv_rows(out.parent / "commands.csv")
            results = read_csv_rows(out)
        self.assertEqual({x["run_id"] for x in rows}, {x["run_id"] for x in results})
        self.assertEqual(len({x["run_id"] for x in rows}), 2)

    def test_wrong_commands_header_stops_before_the_run(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_cmd_") as d:
            out = Path(d) / "r" / "m.csv"
            out.parent.mkdir()
            (out.parent / "commands.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            r = run_main(messy, Path(d), DELTA + ["--n-list", "2", "--out-csv", str(out)])
            self.assertIsInstance(r["error"], RuntimeError)
            self.assertFalse(out.exists())
            self.assertEqual(r["rec"].events, [])

    def test_dry_run_names_the_commands_file(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_cmd_") as d:
            r = run_main(messy, Path(d), DELTA + ["--dry-run", "--n-list", "2", "--out-csv", "results/runs/DRY/m.csv"])
        self.assertIn('"commands_csv": "results/runs/DRY/commands.csv"', r["stdout"])


if __name__ == "__main__":
    unittest.main()
