"""Tests for the results-row validator (interface contract 2 and its leak rule)."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

from analysis import schema

DATA = Path(__file__).resolve().parent.parent / "analysis" / "testdata"


def example_row() -> dict[str, object]:
    """The first row of the contract's JSONL example."""
    line = (DATA / "results-example.jsonl").read_text(encoding="utf-8").splitlines()[0]
    return json.loads(line)


class TestContractExamples(unittest.TestCase):
    def test_example_files_exist(self) -> None:
        # A missing example is a failure, not a skip.
        for name in ("results-example.csv", "results-example.jsonl"):
            self.assertTrue((DATA / name).is_file(), name)

    def test_csv_example_is_accepted(self) -> None:
        rows = schema.read_rows(DATA / "results-example.csv")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["seed"], 42)
        self.assertEqual(rows[1]["_where"], "results-example.csv:3")
        self.assertEqual(schema.unknown_columns(rows[0]), [])

    def test_jsonl_example_is_accepted(self) -> None:
        rows = schema.read_rows(DATA / "results-example.jsonl")
        self.assertEqual([r["harness"] for r in rows], ["kv_sim", "density"])

    def test_each_example_row_has_no_problem(self) -> None:
        for line in (DATA / "results-example.jsonl").read_text(encoding="utf-8").splitlines():
            self.assertEqual(schema.check_row(json.loads(line)), [])


class TestLeakRule(unittest.TestCase):
    HOST_VALUES = {
        "model": "/home/someone/models/qwen",
        "fc_version": "/Users/someone/fc",
        "kernel": "/mnt/build/linux",
        "server_version": "0.35.0 built by someone@build",
        "workload_id": "acct-" + "1234" + "5678" + "9012",  # 12 digits, made here from parts
        "gpu_class": "gpu.node.internal",
    }

    def setUp(self) -> None:
        # The generic rules are tested without the operator's extra patterns.
        self._saved = os.environ.pop(schema.LEAK_PATTERNS_ENV, None)

    def tearDown(self) -> None:
        os.environ.pop(schema.LEAK_PATTERNS_ENV, None)
        if self._saved is not None:
            os.environ[schema.LEAK_PATTERNS_ENV] = self._saved

    def test_host_specific_value_is_refused(self) -> None:
        for column, value in self.HOST_VALUES.items():
            row = example_row()
            row[column] = value
            problems = schema.check_row(row)
            self.assertTrue(any("leak pattern" in p and column in p for p in problems), (column, problems))
            with self.assertRaises(schema.RowError):
                schema.validate_row(row)

    def test_leak_in_a_metric_column_is_refused(self) -> None:
        row = example_row()
        row["first_error"] = "open /tmp/sock failed"
        self.assertTrue(any("first_error" in p for p in schema.check_row(row)))

    def test_file_with_a_leak_is_refused_whole(self) -> None:
        good = (DATA / "results-example.jsonl").read_text(encoding="utf-8").splitlines()
        leaky = json.loads(good[0])
        leaky["kernel"] = "/local/build/linux-6.1"
        leaky["run_id"] = "kv_sim-00000000000000aa"
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rows.jsonl"
            p.write_text("\n".join(good + [json.dumps(leaky)]) + "\n", encoding="utf-8")
            with self.assertRaises(schema.RowError) as cm:
                schema.read_rows(p)
            self.assertIn("rows.jsonl:3", str(cm.exception))

    def test_generic_patterns(self) -> None:
        # The tracked list of the shared module: its forms, the two account rules, the rule on
        # decimal places (which a reader leaves out) and the path rule. Addresses have their own rule.
        self.assertEqual(len(schema.LEAK_PATTERNS), 14)
        self.assertEqual(schema.leak_matches("0.0.0-test"), [])
        self.assertEqual(schema.leak_matches("Qwen/Qwen2.5-Coder-7B-Instruct"), [])

    def test_extra_patterns_come_from_a_file_at_run_time(self) -> None:
        row = example_row()
        row["kernel"] = "6.1.0-zzmarker7.x86_64"
        self.assertEqual(schema.check_row(row), [])  # unset: no extra patterns
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "patterns.txt"
            p.write_text("# made-up marker for this test\n\nzzmarker[0-9]\n", encoding="utf-8")
            os.environ[schema.LEAK_PATTERNS_ENV] = str(p)
            problems = schema.check_row(row)
            self.assertEqual(len(problems), 1, problems)
            self.assertIn("column kernel matches the leak pattern run-time pattern 1", problems[0])
            self.assertNotIn("zzmarker[", problems[0])  # the file's text is not repeated
            with self.assertRaises(schema.RowError):
                schema.validate_row(row)
            self.assertEqual(schema.check_row(example_row()), [])

    def test_extra_patterns_file_that_cannot_run_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            os.environ[schema.LEAK_PATTERNS_ENV] = str(Path(d) / "missing.txt")
            with self.assertRaises(schema.RowError):
                schema.check_row(example_row())
            p = Path(d) / "bad.txt"
            p.write_text("zz[marker\n", encoding="utf-8")
            os.environ[schema.LEAK_PATTERNS_ENV] = str(p)
            with self.assertRaises(schema.RowError):
                schema.check_row(example_row())


class TestFieldRules(unittest.TestCase):
    def assert_problem(self, row: dict[str, object], text: str) -> None:
        problems = schema.check_row(row)
        self.assertTrue(any(text in p for p in problems), problems)

    def test_missing_common_column(self) -> None:
        row = example_row()
        del row["seed"]
        self.assert_problem(row, "missing column seed")

    def test_types(self) -> None:
        row = example_row()
        row["seed"] = "42"
        self.assert_problem(row, "seed must be an integer")
        row = example_row()
        row["dirty"] = True
        self.assert_problem(row, "dirty must be an integer")
        row = example_row()
        row["io_gate"] = 2
        self.assert_problem(row, "io_gate must be 0 or 1")

    def test_enums_and_formats(self) -> None:
        for column, value, text in (
            ("harness", "other", "harness="),
            ("sched", "priority", "sched="),
            ("schema", "copack-results/2", "schema must be"),
            ("commit", "df43d56", "commit must be"),
            ("run_id", "messy-0d2e9b4471aa93b5", "run_id must be"),
            ("experiment_id", "E3", "experiment_id must be"),
            ("start_utc", "2026-12-18 23:20:00", "start_utc must be"),
            ("hash_seed", "17", "hash_seed must be"),
            ("workload_sha", "xyz", "workload_sha must be"),
            ("cell_extra", "b=1;a=2", "keys must be sorted"),
            ("cell_extra", "a=1,2", "cell_extra must be"),
        ):
            row = example_row()
            row[column] = value
            self.assert_problem(row, text)

    def test_cross_field_rules(self) -> None:
        row = example_row()
        row["dirty"] = 1
        self.assert_problem(row, "patch_sha is set exactly when dirty is 1")
        row = example_row()
        row["offload"] = 0
        self.assert_problem(row, "evict must be none when offload is 0")


class TestNearbyInputs(unittest.TestCase):
    def test_unknown_column_is_reported_and_refused_when_strict(self) -> None:
        row = json.loads((DATA / "results-example.jsonl").read_text(encoding="utf-8").splitlines()[1])
        row["brand_new_metric"] = 1.0
        self.assertEqual(schema.check_row(row), [])
        self.assertEqual(schema.unknown_columns(row), ["brand_new_metric"])
        schema.validate_row(row)
        with self.assertRaises(schema.RowError):
            schema.validate_row(row, strict_columns=True)

    def test_bad_column_name_is_refused(self) -> None:
        row = example_row()
        row["Bad Name"] = 1
        self.assertTrue(any("column name" in p for p in schema.check_row(row)))

    def test_csv_header_order_is_checked(self) -> None:
        with (DATA / "results-example.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        rows = [r[1:2] + r[0:1] + r[2:] for r in rows]  # swap the first two columns
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "swapped.csv"
            with p.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)
            with self.assertRaises(schema.RowError):
                schema.read_rows(p)

    def test_short_csv_row_is_refused(self) -> None:
        text = (DATA / "results-example.csv").read_text(encoding="utf-8").splitlines()
        text[1] = text[1].rsplit(",", 3)[0]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "short.csv"
            p.write_text("\n".join(text) + "\n", encoding="utf-8")
            with self.assertRaises(schema.RowError):
                schema.read_rows(p)

    def test_same_run_id_twice_is_refused(self) -> None:
        line = (DATA / "results-example.jsonl").read_text(encoding="utf-8").splitlines()[0]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "twice.jsonl"
            p.write_text(line + "\n" + line + "\n", encoding="utf-8")
            with self.assertRaises(schema.RowError):
                schema.read_rows(p)

    def test_other_file_type_is_refused(self) -> None:
        with self.assertRaises(schema.RowError):
            schema.read_rows(Path("rows.txt"))


if __name__ == "__main__":
    unittest.main()
