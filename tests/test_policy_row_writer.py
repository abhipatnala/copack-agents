"""The matrix's row writer checks every row with the shared leak rule."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmarks.kv_sim_matrix as matrix
from copack_agents.leak_check import (
    LEAK_PATTERNS_FILE_ENV,
    check_row,
    find_leak,
    load_leak_patterns,
    on_off,
    require_patterns_file,
)

from test_policy_lib import TEST_SEED, no_git_env

JOB = {"seed": TEST_SEED, "evict": "lru", "sched": "fcfs"}
_NO_GIT = mock.patch.dict(os.environ, no_git_env())


def setUpModule() -> None:
    _NO_GIT.start()  # the commit of a row in a tree with no .git, for this module's tests only


def tearDownModule() -> None:
    _NO_GIT.stop()


def _env(**kw: str):
    """The environment for one row write: fake host fields unless told otherwise."""
    base = {"COPACK_PROVENANCE_FAKE": "1"}
    base.update(kw)
    ctx = mock.patch.dict(os.environ, base)
    return ctx


class TestPlannedIdNeedsThePatternFile(unittest.TestCase):
    def test_planned_id_without_the_file_is_refused(self) -> None:
        with _env(COPACK_EXPERIMENT_ID="E07"):
            os.environ.pop(LEAK_PATTERNS_FILE_ENV, None)
            with self.assertRaises(ValueError) as ctx:
                matrix.run_cell(JOB)
            self.assertIn(LEAK_PATTERNS_FILE_ENV, str(ctx.exception))

    def test_an_empty_file_is_valid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "patterns.txt"
            empty.write_text("", encoding="utf-8")
            with _env(COPACK_EXPERIMENT_ID="E07b", **{LEAK_PATTERNS_FILE_ENV: str(empty)}):
                row = matrix.run_cell(JOB)
            self.assertEqual(row["experiment_id"], "E07b")

    def test_a_file_that_cannot_be_read_stops_the_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with _env(COPACK_EXPERIMENT_ID="E07", **{LEAK_PATTERNS_FILE_ENV: str(Path(td) / "missing.txt")}):
                with self.assertRaises(ValueError):
                    matrix.run_cell(JOB)

    def test_dry_and_old_ids_need_no_file(self) -> None:
        with _env():
            os.environ.pop(LEAK_PATTERNS_FILE_ENV, None)
            os.environ.pop("COPACK_EXPERIMENT_ID", None)
            self.assertEqual(matrix.run_cell(JOB)["experiment_id"], "DRY")
            require_patterns_file("OLD")
            for planned in ("E00", "E12", "E12a"):
                with self.assertRaises(ValueError):
                    require_patterns_file(planned)

    def test_run_time_pattern_is_named_by_number_not_by_text(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pats = Path(td) / "patterns.txt"
            pats.write_text("# markers\nzzqsite\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                check_row({"model": "model-zzqsite"}, load_leak_patterns(str(pats)))
            self.assertIn("run-time pattern 1", str(ctx.exception))
            self.assertNotIn("zzqsite", str(ctx.exception))


class TestPathRule(unittest.TestCase):
    def test_paths_are_refused(self) -> None:
        pats = load_leak_patterns("")
        for value in ("/opt/models/x", "~/models", "./rel", "../rel", "dir=/data/x", "at: /srv", "a ./b",
                      'path "/x"', "it's '/x'"):
            self.assertIsNotNone(find_leak(value, pats), value)
            with self.assertRaises(ValueError):
                check_row({"cell_extra": value}, pats)

    def test_values_that_are_not_paths_pass(self) -> None:
        pats = load_leak_patterns("")
        for value in ("Qwen/Qwen2.5-Coder-7B-Instruct", "T4_real_prompts_n16-n16-s7", "a/b", "1.5",
                      "clock=virtual;cpu_kv_gb=3.0;shape=base", "kv_sim:lru", "0.0.0-test", "2026-12-19T01:00:00Z"):
            self.assertIsNone(find_leak(value, pats), value)


class TestOnOffVariables(unittest.TestCase):
    def test_only_0_and_1_are_values(self) -> None:
        for bad in ("2", "true", "yes", "on", " 1"):
            with mock.patch.dict(os.environ, {"COPACK_PROVENANCE_FAKE": bad}):
                with self.assertRaises(ValueError):
                    on_off("COPACK_PROVENANCE_FAKE")
                with self.assertRaises(ValueError):
                    matrix.run_cell(JOB)
        with mock.patch.dict(os.environ, {"COPACK_PROVENANCE_FAKE": "1"}):
            self.assertTrue(on_off("COPACK_PROVENANCE_FAKE"))
        with mock.patch.dict(os.environ, {"COPACK_PROVENANCE_FAKE": "0"}):
            self.assertFalse(on_off("COPACK_PROVENANCE_FAKE"))

    def test_unset_takes_the_default(self) -> None:
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("COPACK_ENFORCE_EAGER", None)
            self.assertTrue(on_off("COPACK_ENFORCE_EAGER", "1"))

    def test_the_eager_switch_is_checked_too(self) -> None:
        with _env(COPACK_ENFORCE_EAGER="maybe"):
            with self.assertRaises(ValueError):
                matrix.run_cell(JOB)


class TestIPv4(unittest.TestCase):
    def test_addresses_are_refused(self) -> None:
        pats = load_leak_patterns("")
        for value in ("10.1.2.3", "host 192.168.0.7 up", "url=172.16.5.4:8000", "8.8.8.8"):
            self.assertEqual(find_leak(value, pats), "an IPv4 address", value)
            with self.assertRaises(ValueError):
                check_row({"cell_extra": value}, pats)

    def test_loopback_and_any_pass(self) -> None:
        pats = load_leak_patterns("")
        for value in ("127.0.0.1", "0.0.0.0", "bind=0.0.0.0:8000", "0.0.1", "3.12.11", "0.0.0-test"):
            self.assertIsNone(find_leak(value, pats), value)
        # The shared rule refuses four dotted numbers also as the first four of five.
        self.assertEqual(find_leak("1.2.3.4.5", pats), "an IPv4 address")

    def test_instance_type_with_an_address_stops_the_row(self) -> None:
        with mock.patch.dict(os.environ, {"COPACK_PROVENANCE_FAKE": "0", "COPACK_INSTANCE_TYPE": "10.20.30.40",
                                          "COPACK_HOST_CLASS": "test"}):
            with mock.patch("platform.release", return_value="0.0.0-test"):
                with self.assertRaises(ValueError):
                    matrix.run_cell(JOB)


if __name__ == "__main__":
    unittest.main()
