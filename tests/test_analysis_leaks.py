"""Tests for the leak rule on every value of a row: nested values, numbers, paths, addresses."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from analysis import schema, synth

DATA = Path(__file__).resolve().parent.parent / "analysis" / "testdata"


def row(**metrics: object) -> dict[str, object]:
    return synth.make_row({"makespan_s": 5.0, **metrics})


class TestValueTypes(unittest.TestCase):
    def read_jsonl(self, r: dict[str, object]) -> list[dict[str, object]]:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rows.jsonl"
            p.write_text(json.dumps(r) + "\n", encoding="utf-8")
            return schema.read_rows(p)

    def test_nested_value_is_refused(self) -> None:
        for value in (["/home/someone/x"], {"cwd": "/home/someone/x"}, [1, 2], {}, True):
            with self.assertRaises(schema.RowError) as cm:
                self.read_jsonl(row(notes=value))
            self.assertIn("column notes must hold a string, a number or null", str(cm.exception))

    def test_patterns_run_on_the_text_of_a_number(self) -> None:
        with self.assertRaises(schema.RowError) as cm:
            self.read_jsonl(row(owner=int("1234" + "5678" + "9012")))  # 12 digits, made here from parts
        self.assertIn("column owner matches the leak pattern", str(cm.exception))
        self.assertEqual(len(self.read_jsonl(row(read_bytes=12345678901, ratio=0.5))), 1)

    def test_null_string_and_number_pass(self) -> None:
        got = self.read_jsonl(row(first_error=None, status="CAP_OK:64/64", n_ok=64))
        self.assertEqual(got[0]["n_ok"], 64)


class TestPathRule(unittest.TestCase):
    def problems(self, value: str) -> list[str]:
        return [p for p in schema.check_row(row(first_error=value)) if "leak pattern" in p]

    def test_any_path_is_refused(self) -> None:
        for value in ("/var/log/run.log", "/root/x", "/opt/tool/bin", "/data/kv", "/workplace/a/b", "~/models/q",
                      "./results/x.csv", "../x", "cwd=/srv/x", "open: /srv/x failed", "see '/srv/x'",
                      'see "/srv/x"', "two words /srv/x"):
            self.assertTrue(self.problems(value), value)

    def test_text_that_is_not_a_path_passes(self) -> None:
        for value in ("Qwen/Qwen2.5-Coder-7B-Instruct", "socket <path> closed", "CAP_OK:64/64", "a/b", "3.0",
                      "DONE:OOM (7 kills) at N=905", "N=9: ALLOC failed: ", "2026-12-18T23:10:00Z"):
            self.assertEqual(self.problems(value), [], value)

    def test_path_in_a_common_column_and_in_cell_extra(self) -> None:
        r = row()
        r["model"] = "/models/qwen"
        self.assertTrue(any("column model" in p for p in schema.check_row(r)))
        r = row()
        r["cell_extra"] = "parent_cgroup=/sys/fs/cgroup/bench"
        self.assertTrue(any("column cell_extra" in p for p in schema.check_row(r)))


class TestAddresses(unittest.TestCase):
    def problems(self, value: str) -> list[str]:
        return [p for p in schema.check_row(row(first_error=value)) if "leak pattern" in p]

    def test_ipv4_address_is_refused(self) -> None:
        for value in ("10.0.12.34", "connect to 192.168.1.20:8000 failed", "172.31.0.9"):
            self.assertTrue(self.problems(value), value)

    def test_addresses_that_name_no_host_pass(self) -> None:
        for value in ("127.0.0.1", "bind 0.0.0.0:8000", "0.35.0", "6.8.0-generic", "1.5"):
            self.assertEqual(self.problems(value), [], value)

    def test_grouped_account_form_is_refused(self) -> None:
        for value in ("1234-5678-9012", "account 1234 5678 9012"):
            self.assertTrue(self.problems(value), value)
        self.assertEqual(self.problems("2026-12-18"), [])


class TestExamplesStillPass(unittest.TestCase):
    def test_contract_examples(self) -> None:
        self.assertEqual(len(schema.read_rows(DATA / "results-example.csv")), 2)
        self.assertEqual(len(schema.read_rows(DATA / "results-example.jsonl")), 2)

    def test_tracked_patterns(self) -> None:
        self.assertEqual(len(schema.LEAK_PATTERNS), 14)  # the tracked list of the shared module
        self.assertIn(schema.PATH_PATTERN, schema.LEAK_PATTERNS)


if __name__ == "__main__":
    unittest.main()
