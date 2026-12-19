"""Trace replay: bad input ends in one line, and a written file is strict JSON.

Every command of benchmarks/trace_replay ends a bad input with exit code 2
and no traceback, and its message holds no path of the host. No test here
makes a network call.
"""

from __future__ import annotations

import copy
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.trace_replay.convert import fleet_bytes
from benchmarks.trace_replay.fleet_check import FleetError, check_fleet
from benchmarks.trace_replay.trace_io import TraceError, iter_file, parse_ts_ms, session_events

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "tests" / "data" / "workload"
SAMPLE = DATA / "sessions-sample.jsonl"
GOLDEN = DATA / "fleet-ghcp-sample-n8-s7.json"
PLAIN = "0024adfda9d7eb4d8a511d559805c43a"
WINDOW = [
    "--window-start", "2026-06-01T00:00:00Z", "--window-s", "86400",
    "--n", "8", "--seed", "7", "--idle-compression", "60",
]


def tool(name: str, *args: str) -> subprocess.CompletedProcess:
    """One command of the package as a new process, so that a traceback would show."""
    return subprocess.run(
        [sys.executable, "-m", f"benchmarks.trace_replay.{name}", *args],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )


def sample_lines() -> list[bytes]:
    return [line for line in SAMPLE.read_bytes().splitlines() if line.strip()]


def plain_session() -> dict:
    return next(s for s in iter_file(SAMPLE) if s["session_id"] == PLAIN)


def strict_loads(text: str) -> dict:
    def refuse(token: str) -> None:
        raise ValueError(f"not strict JSON: {token}")

    return json.loads(text, parse_constant=refuse)


class OneLine(unittest.TestCase):
    def assert_one_line(self, r: subprocess.CompletedProcess, tmp: str, needle: str = "") -> None:
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertNotIn(tmp, r.stderr)  # no path of the host
        self.assertNotIn(str(Path.home()), r.stderr)
        self.assertIn("error: ", r.stderr)
        self.assertIn(needle, r.stderr)


class TestFiniteNumbers(OneLine):
    """A fleet file holds finite numbers only, and the checker refuses the rest."""

    def test_checker_refuses_nan_and_infinity_in_every_number(self) -> None:
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        check_fleet(golden)
        places = {
            "target_rss_mb": lambda f, v: f["agents"][0].update(target_rss_mb=v),
            "arrival_ms": lambda f, v: f["agents"][0].update(arrival_ms=v),
            "gap_ms": lambda f, v: f["agents"][0]["calls"][1].update(gap_ms=v),
            "gap_after_tool_ms": lambda f, v: f["agents"][0]["calls"][1].update(gap_after_tool_ms=v),
            "tool ms": lambda f, v: next(c["tool"] for c in f["agents"][0]["calls"] if c["tool"]).update(ms=v),
            "end.gap_ms": lambda f, v: f["agents"][0]["end"].update(gap_ms=v),
            "chars_per_token": lambda f, v: f["scaling"].update(chars_per_token=v),
            "idle_compression": lambda f, v: f["scaling"].update(idle_compression=v),
        }
        for name, change in places.items():
            for value in (float("inf"), float("nan")):
                with self.subTest(name=name, value=value):
                    fleet = copy.deepcopy(golden)
                    change(fleet, value)
                    with self.assertRaises(FleetError):
                        check_fleet(fleet)
        huge = copy.deepcopy(golden)
        huge["agents"][0]["arrival_ms"] = 10**400  # an integer too large for a float is still a number
        check_fleet(huge)

    def test_fleet_bytes_are_strict_json_or_nothing(self) -> None:
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        self.assertEqual(fleet_bytes(golden), GOLDEN.read_bytes())  # the same bytes as before
        strict_loads(fleet_bytes(golden).decode("utf-8"))
        golden["agents"][0]["target_rss_mb"] = float("inf")
        with self.assertRaises(ValueError):
            fleet_bytes(golden)

    def test_options_that_take_a_number_refuse_a_value_that_is_not_finite(self) -> None:
        cases = [
            ("--target-rss-mb", "inf"), ("--target-rss-mb", "nan"), ("--target-rss-mb", "0"),
            ("--idle-compression", "1e-320"),  # finite, but every compressed gap becomes infinite
            ("--idle-compression", "inf"), ("--idle-compression", "nan"),
            ("--real-op-floor-ms", "nan"), ("--real-op-floor-ms", "inf"), ("--real-op-floor-ms", "-1"),
            ("--horizon-s", "1e400"), ("--horizon-s", "nan"),
            ("--window-s", "nan"), ("--window-s", "inf"), ("--window-s", "-5"),
            ("--n", "0"), ("--n", "-3"), ("--seed", "-1"),
            ("--max-context-tokens", "0"), ("--max-output-tokens", "0"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.json"
            for option, value in cases:
                with self.subTest(option=option, value=value):
                    # argparse keeps the last value of an option that comes twice.
                    r = tool("convert", "--sessions", str(SAMPLE), *WINDOW, option, value, "--out", str(out))
                    self.assert_one_line(r, tmp)
                    self.assertFalse(out.exists())

    def test_a_good_run_writes_strict_json_and_a_strict_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.json"
            r = tool("convert", "--sessions", str(SAMPLE), *WINDOW, "--out", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(out.read_bytes(), GOLDEN.read_bytes())
            strict_loads(out.read_text(encoding="utf-8"))
            strict_loads(r.stdout)


class TestRealDateAndTime(OneLine):
    """A timestamp that is not a real date and time is refused."""

    def test_parser_refuses_what_is_not_a_real_date_and_time(self) -> None:
        bad = [
            "2026-06-31T05:00:00Z", "2026-02-30T05:00:00Z", "2026-06-01T25:00:00Z", "2026-06-01T05:61:00Z",
            "2026-06-01T05:00:60Z", "2026-00-10T05:00:00Z", "2026-06-00T05:00:00Z", "0000-06-01T05:00:00Z",
            "2026-06-01 05:00:00Z", "2026-06-01T05:00:00", "2026-06-01T05:00:00Z\n", "2026-06-01T05:00:00.Z",
            "2026-06-01T05:00:00+00:00", "2026-6-1T5:0:0Z", "+026-06-01T05:00:00Z", "2026-06-01T05:00:00.5 Z",
            "\uff12\uff10\uff12\uff16-06-01T05:00:00Z", "", None, 20260601,
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(TraceError):
                parse_ts_ms(text)
        self.assertEqual(parse_ts_ms("2026-06-30T23:59:59Z"), 30 * 86_400_000.0 - 1000.0)
        self.assertEqual(parse_ts_ms("2028-02-29T00:00:00Z") - parse_ts_ms("2028-02-28T00:00:00Z"), 86_400_000.0)
        self.assertAlmostEqual(parse_ts_ms("2026-06-01T00:00:00.5Z"), 500.0)
        self.assertAlmostEqual(parse_ts_ms("2026-06-01T00:00:00.123456789012Z"), 123.456789)

    def test_every_field_that_holds_a_time_is_checked(self) -> None:
        for where in ("llm_calls", "tool_batches"):
            session = plain_session()
            record = session["turns"][0][where][0]
            record["timestamp"] = "2026-06-31T25:61:00" + record["timestamp"][19:]
            with self.subTest(where=where), self.assertRaisesRegex(TraceError, "timestamp not understood"):
                session_events(session)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.json"
            args = list(WINDOW)
            args[1] = "2026-06-31T00:00:00Z"  # --window-start
            self.assert_one_line(tool("convert", "--sessions", str(SAMPLE), *args, "--out", str(out)),
                                 tmp, "timestamp not understood")
            self.assertFalse(out.exists())


class TestBadLinesAndIds(OneLine):
    def run_with_line(self, bad: bytes, tmp: str) -> subprocess.CompletedProcess:
        lines = sample_lines()
        path = Path(tmp) / "data" / "date=2026-06-01" / "shard-0000.jsonl.gz"
        path.parent.mkdir(parents=True)
        with gzip.open(path, "wb") as fh:
            fh.write(b"\n".join(lines[:2] + [bad] + lines[2:]) + b"\n")
        return tool("convert", "--data", str(Path(tmp) / "data"), *WINDOW, "--out", str(Path(tmp) / "x.json"))

    def test_line_of_nested_brackets_names_its_shard_and_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            r = self.run_with_line(b"[" * 200_000, tmp)
            self.assert_one_line(r, tmp, "date=2026-06-01/shard-0000.jsonl.gz line 3: broken line")
            self.assertFalse((Path(tmp) / "x.json").exists())

    def test_session_id_must_have_the_safe_form(self) -> None:
        for bad_id in ("../../etc/x", "a\nb", "a b", "", "x" * 65, "caf\u00e9", "a/b", "id\n"):
            session = plain_session()
            session["session_id"] = bad_id
            with self.subTest(bad_id=bad_id), tempfile.TemporaryDirectory() as tmp:
                r = self.run_with_line(json.dumps(session).encode("utf-8"), tmp)
                self.assert_one_line(r, tmp, "line 3: the `session_id` is not 1 to 64 characters")
                self.assertFalse((Path(tmp) / "x.json").exists())
        for good_id in ("x" * 64, "A-b_c.9"):
            session = plain_session()
            session["session_id"] = good_id
            with self.subTest(good_id=good_id), tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(self.run_with_line(json.dumps(session).encode("utf-8"), tmp).returncode, 0)

    def test_checker_holds_session_ref_and_ids_to_their_whole_pattern(self) -> None:
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        changes = {
            "session_ref with a path": lambda f: f["agents"][0].update(session_ref="../../etc/x"),
            "session_ref with a newline": lambda f: f["agents"][0].update(session_ref="abc\n"),
            "session_ref of 65 characters": lambda f: f["agents"][0].update(session_ref="x" * 65),
            "workload_id with a newline at the end": lambda f: f.update(workload_id=f["workload_id"] + "\n"),
            "agent_id with a newline at the end": lambda f: f["agents"][0].update(agent_id="t0000\n"),
        }
        for name, change in changes.items():
            with self.subTest(name):
                fleet = copy.deepcopy(golden)
                change(fleet)
                with self.assertRaises(FleetError):
                    check_fleet(fleet)
        golden["agents"][0]["session_ref"] = ""  # the synthetic fleet has no session
        check_fleet(golden)

    def test_very_large_duration_ends_in_one_line(self) -> None:
        session = plain_session()
        session["turns"][0]["tool_batches"][0]["duration_ms"] = 1.7e308
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "huge.jsonl", Path(tmp) / "x.json"
            src.write_text(json.dumps(session) + "\n", encoding="utf-8")
            r = tool("convert", "--sessions", str(src), "--session-ids", PLAIN, "--out", str(out))
            self.assert_one_line(r, tmp, "out of range")
            self.assertFalse(out.exists())
            # In window mode the record is one of many, and the run goes on without it.
            both = Path(tmp) / "both.jsonl"
            both.write_bytes(src.read_bytes().replace(PLAIN.encode(), b"huge") + SAMPLE.read_bytes())
            r = tool("convert", "--sessions", str(both), *WINDOW, "--out", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            strict_loads(out.read_text(encoding="utf-8"))


class TestMissingFilesAndFolders(OneLine):
    """A missing input or a wrong `--out`: one line, found before any data is read."""

    def test_converter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty-data"
            empty.mkdir()
            out = Path(tmp) / "x.json"
            self.assert_one_line(tool("convert", "--data", str(empty), *WINDOW, "--out", str(out)),
                                 tmp, "no shards under the data folder 'empty-data'")
            self.assert_one_line(tool("convert", "--sessions", str(Path(tmp) / "gone.jsonl"), *WINDOW, "--out", str(out)),
                                 tmp, "'gone.jsonl'")
            self.assert_one_line(tool("convert", "--sessions", str(empty), *WINDOW, "--out", str(out)), tmp)
            self.assertFalse(out.exists())

    def test_wrong_out_is_found_before_any_data_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            no_data = str(Path(tmp) / "no-data")  # reading it would be another error
            for name, args in (("convert", ["--data", no_data, *WINDOW]), ("synthetic", ["--n", "4"])):
                with self.subTest(name):
                    r = tool(name, *args, "--out", str(Path(tmp) / "no-folder" / "x.json"))
                    self.assert_one_line(r, tmp, "--out: the folder 'no-folder' does not exist")
                    r = tool(name, *args, "--out", tmp)
                    self.assert_one_line(r, tmp, "is a folder")

    def test_the_other_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gone = str(Path(tmp) / "gone.json")
            not_json = Path(tmp) / "not.json"
            not_json.write_text("[" * 200_000, encoding="utf-8")
            empty = Path(tmp) / "empty-data"
            empty.mkdir()
            cases = {
                "totals, no fleet file": ("totals", ["--fleet", gone, "--sessions", str(SAMPLE)]),
                "totals, fleet file is not JSON": ("totals", ["--fleet", str(not_json), "--sessions", str(SAMPLE)]),
                "totals, no sessions file": ("totals", ["--fleet", str(GOLDEN), "--sessions", gone]),
                "totals, no data": ("totals", ["--fleet", str(GOLDEN), "--data", str(empty)]),
                "stats, no data": ("stats", ["--data", str(empty)]),
                "stats, no fleet file": ("stats", ["--data", str(empty), "--fleet", gone]),
                "slim, no source": ("slim", [str(Path(tmp) / "no-src"), str(Path(tmp) / "dst")]),
                "fleet_check, no file": ("fleet_check", [gone]),
                "synthetic, bad size": ("synthetic", ["--n", "0", "--out", str(Path(tmp) / "s.json")]),
                "synthetic, bad seed": ("synthetic", ["--n", "4", "--seed", "-1", "--out", str(Path(tmp) / "s.json")]),
            }
            for label, (name, args) in cases.items():
                with self.subTest(label):
                    self.assert_one_line(tool(name, *args), tmp)
            r = tool("fleet_check", str(not_json))  # a file that breaks the contract: exit code 1, as before
            self.assertEqual((r.returncode, "Traceback" in r.stderr), (1, False))
            self.assertIn("FAIL not.json: not a JSON file", r.stdout)


class TestTotalsDuplicateIds(OneLine):
    def test_totals_refuses_an_id_that_comes_twice_in_any_order(self) -> None:
        twin = plain_session()
        twin["turns"] = twin["turns"][:1]  # another record with the id of a fleet session
        twin_line = json.dumps(twin).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            for label, lines in (("twin last", sample_lines() + [twin_line]),
                                 ("twin first", [twin_line] + sample_lines())):
                src = Path(tmp) / "twice.jsonl"
                src.write_bytes(b"\n".join(lines) + b"\n")
                with self.subTest(label):
                    r = tool("totals", "--fleet", str(GOLDEN), "--sessions", str(src))
                    self.assert_one_line(r, tmp, PLAIN + " comes twice in the input")
            r = tool("totals", "--fleet", str(GOLDEN), "--sessions", str(SAMPLE))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("8 of 8 agents match", r.stdout)
            # A fleet session that is not in the input: one line, not a KeyError.
            few = Path(tmp) / "few.jsonl"
            few.write_bytes(b"\n".join(line for line in sample_lines() if PLAIN.encode() not in line) + b"\n")
            self.assert_one_line(tool("totals", "--fleet", str(GOLDEN), "--sessions", str(few)), tmp, "are not in the input")


class TestReadmeForBothDays(unittest.TestCase):
    def test_readme_names_the_date_and_gives_both_days(self) -> None:
        text = " ".join((REPO / "benchmarks" / "trace_replay" / "README.md").read_text(encoding="utf-8").split())
        # The statistics command names its day.
        self.assertIn('trace_replay.stats --data "$DATA-slim" --date 2026-06-01 --fleet', text)
        for row in ("| Calls that the cap changes | 77.98% | 77.22% |",
                    "| Prompt token sum that the file keeps | 37.51% | 38.34% |",
                    "| Uncached token sum that the file keeps | 46.81% | 48.18% |",
                    "50,404 of 50,524 usable sessions of 2026-06-01, and 53,880 of 53,987 of 2026-06-02"):
            self.assertIn(row, text)
        self.assertNotIn("By our count, an archive files a session under", text)


if __name__ == "__main__":
    unittest.main()
