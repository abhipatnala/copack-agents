"""Trace replay: edge cases of the converter and of its statistics, one test class for each.

No test here makes a network call. The sessions are the real records of
tests/data/workload/sessions-sample.jsonl (see NOTICE.md beside it).
"""

from __future__ import annotations

import copy
import gzip
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from benchmarks.trace_replay import convert, stats
from benchmarks.trace_replay.convert import ReplayParams, default_workload_id, select_sessions, session_to_agent
from benchmarks.trace_replay.fleet_check import WORKLOAD_RE
from benchmarks.trace_replay.trace_io import TraceError, iter_file, parse_ts_ms, session_events

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "tests" / "data" / "workload"
SAMPLE = DATA / "sessions-sample.jsonl"
GOLDEN = DATA / "fleet-ghcp-sample-n8-s7.json"
NOTICE = DATA / "NOTICE.md"
README = REPO / "benchmarks" / "trace_replay" / "README.md"
ATTRIBUTION = REPO / "benchmarks" / "trace_replay" / "ATTRIBUTION.md"
PLAIN = "0024adfda9d7eb4d8a511d559805c43a"
NO_TOOL = "02d98c0bcc08cbf2da4b4c79f3f7fed1"
DAY_START = parse_ts_ms("2026-06-01T00:00:00Z")
DAY_MS = 86_400_000.0
GOLDEN_WINDOW = [
    "--window-start", "2026-06-01T00:00:00Z", "--window-s", "86400",
    "--n", "8", "--seed", "7", "--idle-compression", "60",
]


def sample_lines() -> list[bytes]:
    return [line for line in SAMPLE.read_bytes().splitlines() if line.strip()]


def load_sample() -> dict[str, dict]:
    return {s["session_id"]: s for s in iter_file(SAMPLE)}


def write_shard(data_dir: Path, date: str, lines: list[bytes]) -> Path:
    path = data_dir / f"date={date}" / "shard-0000.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as fh:
        fh.write(b"\n".join(lines) + b"\n")
    return path


def two_day_data(data_dir: Path) -> None:
    """The sample, with the session PLAIN filed under the next day."""
    lines = sample_lines()
    late = [line for line in lines if PLAIN.encode() in line]
    assert len(late) == 1
    write_shard(data_dir, "2026-06-01", [line for line in lines if line not in late])
    write_shard(data_dir, "2026-06-02", late)


def cli(*args: str) -> subprocess.CompletedProcess:
    """The converter as a new process, so that a traceback would show."""
    return subprocess.run(
        [sys.executable, "-m", "benchmarks.trace_replay.convert", *args],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )


def run_stats(*args: str) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        stats.main(list(args))
    return buf.getvalue()


class TestTwoDays(unittest.TestCase):
    """A session that starts in the window and is filed under the next day."""

    def test_selection_reads_both_days_and_gives_the_same_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            two_day_data(data)
            both, one = Path(tmp) / "both.json", Path(tmp) / "one.json"
            r = cli("--data", str(data), *GOLDEN_WINDOW, "--out", str(both))
            self.assertEqual(r.returncode, 0, r.stderr)
            # The same sessions in two day folders give the bytes of the golden file.
            self.assertEqual(both.read_bytes(), GOLDEN.read_bytes())
            r = cli("--data", str(data), "--date", "2026-06-01", *GOLDEN_WINDOW, "--out", str(one))
            self.assertEqual(r.returncode, 0, r.stderr)
            refs = [a["session_ref"] for a in json.loads(one.read_text(encoding="utf-8"))["agents"]]
            self.assertNotIn(PLAIN, refs)  # with one day the session is lost

    def test_statistics_find_a_fleet_session_under_another_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            two_day_data(data)
            text = run_stats("--data", str(data), "--date", "2026-06-01", "--fleet", str(GOLDEN))
        self.assertIn("- Dates read: 2026-06-01. Shards: 1.", text)
        self.assertIn("- Sessions read: 12.", text)
        self.assertIn("filed under another date (2026-06-02): 1 of 8.", text)

    def test_readme_states_the_population_and_the_day(self) -> None:
        text = " ".join(README.read_text(encoding="utf-8").split())
        for needle in ("uniformly-sampled agentic coding sessions from GitHub Copilot non-enterprise users",
                       "Monday", "2026-06-02", "day of its last event"):
            self.assertIn(needle, text)


class TestDuplicateIds(unittest.TestCase):
    """A session id that comes twice is refused."""

    def test_selection_refuses_a_second_record_with_a_known_id(self) -> None:
        from benchmarks.trace_replay.trace_io import DuplicateSessionError

        sample = load_sample()
        twice = [sample[PLAIN], sample[NO_TOOL], copy.deepcopy(sample[PLAIN])]
        with self.assertRaisesRegex(DuplicateSessionError, PLAIN + " comes twice"):
            select_sessions(twice, DAY_START, DAY_MS, 1, 1, ReplayParams())

    def test_cli_refuses_it_in_both_modes_and_writes_no_file(self) -> None:
        lines = sample_lines()
        with tempfile.TemporaryDirectory() as tmp:
            dup = Path(tmp) / "dup.jsonl"
            dup.write_bytes(b"\n".join(lines + [lines[0]]) + b"\n")
            out = Path(tmp) / "x.json"
            for mode in (GOLDEN_WINDOW, ["--session-ids", NO_TOOL]):
                r = cli("--sessions", str(dup), *mode, "--out", str(out))
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("comes twice in the input", r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertFalse(out.exists())


class TestBadRecords(unittest.TestCase):
    """A bad record raises the converter's own error."""

    def broken(self) -> dict[str, dict]:
        base = load_sample()[PLAIN]
        month, nan, text = (copy.deepcopy(base) for _ in range(3))
        call = month["turns"][0]["llm_calls"][0]
        call["timestamp"] = "2026-13-01" + call["timestamp"][10:]
        nan["turns"][0]["llm_calls"][0]["duration_ms"] = float("nan")
        text["turns"][0]["llm_calls"][0]["tokens"]["prompt"] = "many"
        cases = {"month 13": month, "duration is NaN": nan, "prompt count is text": text}
        for k, session in enumerate(cases.values()):
            session["session_id"] = f"bad{k}"
        return cases

    def test_three_bad_records_raise_trace_error(self) -> None:
        for name, session in self.broken().items():
            with self.subTest(name):
                with self.assertRaises(TraceError):
                    session_events(session)
                with self.assertRaises(TraceError):
                    session_to_agent(session, ReplayParams())

    def test_window_mode_skips_them_and_goes_on(self) -> None:
        sessions = list(self.broken().values()) + [load_sample()[NO_TOOL]]
        picked = select_sessions(sessions, DAY_START, DAY_MS, 1, 1, ReplayParams())
        self.assertEqual([s["session_id"] for _, s in picked], [NO_TOOL])

    def test_infinite_duration_of_a_tool_batch_is_refused(self) -> None:
        session = copy.deepcopy(load_sample()[PLAIN])
        session["turns"][0]["tool_batches"][0]["duration_ms"] = float("inf")
        with self.assertRaisesRegex(TraceError, "not a finite number"):
            session_events(session)

    def test_broken_line_names_its_shard_and_line(self) -> None:
        lines = sample_lines()
        for bad, reason in ((b"\xff\xfe not utf-8", "broken line"), (b'{"session_id": "cut', "broken line"),
                            (b'["a list"]', "not a session record")):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp:
                data = Path(tmp) / "data"
                write_shard(data, "2026-06-01", lines[:2] + [bad] + lines[2:])
                out = Path(tmp) / "x.json"
                r = cli("--data", str(data), *GOLDEN_WINDOW, "--out", str(out))
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("date=2026-06-01/shard-0000.jsonl.gz line 3: " + reason, r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertNotIn(tmp, r.stderr.split("error:", 1)[1])  # the shard, not the host's path
                self.assertFalse(out.exists())


class TestSmallFixes(unittest.TestCase):
    def test_c1_default_id_of_a_long_window_keeps_the_contract_pattern(self) -> None:
        wid = default_workload_id(48, 42, DAY_START, 1_000_000_000.0, ReplayParams(idle_compression=60.0))
        self.assertEqual(wid, "ghcp-n48-s42-0601T0000w1000000f60")
        self.assertRegex(wid, WORKLOAD_RE)
        # The ids of the example fleets do not change.
        self.assertEqual(
            default_workload_id(48, 42, parse_ts_ms("2026-06-01T14:00:00Z"), 120_000.0,
                                ReplayParams(idle_compression=60.0, horizon_ms=600_000.0)),
            "ghcp-n48-s42-0601T1400w120f60h600",
        )

    def test_c1_bad_workload_id_stops_before_any_data_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            no_data = Path(tmp) / "no-such-folder"  # reading it would be another error
            for extra in (["--workload-id", "has/a/slash"], ["--workload-id", "x" * 49],
                          ["--prompt-rule", "scale", "--horizon-s", "99999.5", "--idle-compression", "1.25"]):
                args = [a for a in GOLDEN_WINDOW]
                if extra[0] != "--workload-id":
                    # A default id of more than 48 characters. Each number has at
                    # most 6 significant digits, so the id can hold it.
                    args[args.index("--window-s") + 1] = "86400.1"
                r = cli("--data", str(no_data), *args, *extra, "--out", str(Path(tmp) / "x.json"))
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("does not match the contract's pattern", r.stderr)
                self.assertNotIn("Traceback", r.stderr)

    def test_c2_horizon_must_be_a_finite_number(self) -> None:
        for bad in (float("nan"), float("inf"), 0.0, -1.0):
            with self.assertRaises(ValueError):
                ReplayParams(horizon_ms=bad).validate()
        with self.assertRaises(ValueError):
            ReplayParams(idle_compression=float("nan")).validate()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.json"
            r = cli("--sessions", str(SAMPLE), *GOLDEN_WINDOW, "--horizon-s", "nan", "--out", str(out))
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("horizon_ms must be a finite number above 0", r.stderr)
            self.assertFalse(out.exists())

    def test_c5_summary_prints_the_longest_hold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.json"
            r = cli("--sessions", str(SAMPLE), *GOLDEN_WINDOW, "--out", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            fleet = json.loads(out.read_text(encoding="utf-8"))
        tools = [c["tool"] for a in fleet["agents"] for c in a["calls"]] + [a["end"]["tool"] for a in fleet["agents"]]
        longest = max(t["ms"] for t in tools if t)
        self.assertGreater(longest, 1000.0)
        self.assertEqual(json.loads(r.stdout)["longest_tool_ms"], longest)


class TestWhatTheReplayKeeps(unittest.TestCase):
    """The statistics and the README say what the replay keeps."""

    def test_statistics_print_sums_and_the_distance_of_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            write_shard(data, "2026-06-01", sample_lines())
            text = run_stats("--data", str(data), "--fleet", str(GOLDEN))
        # The test's own sums, from the raw records and from the file.
        sample = load_sample()
        fleet = json.loads(GOLDEN.read_text(encoding="utf-8"))
        got = sum(c["prompt_tokens"] for a in fleet["agents"] for c in a["calls"])
        got_uncached = sum(c["prompt_tokens"] - c["cached_tokens"] for a in fleet["agents"] for c in a["calls"])
        same = same_uncached = 0
        for a in fleet["agents"]:
            for turn in sample[a["session_ref"]]["turns"]:
                for call in turn["llm_calls"]:
                    tok = call.get("tokens") or {}
                    prompt = tok.get("prompt") or 0
                    same += prompt
                    same_uncached += prompt - min(tok.get("cached") or 0, prompt)
        self.assertLess(got, same)
        self.assertIn("Kolmogorov-Smirnov distance of the fleet file itself", text)
        self.assertIn(f"| sum of prompt tokens | {got:,} | {same:,} | {100.0 * got / same:.2f}% |", text)
        self.assertIn(f"| sum of uncached prompt tokens | {got_uncached:,} | {same_uncached:,} "
                      f"| {100.0 * got_uncached / same_uncached:.2f}% |", text)
        self.assertIn("Token sums over all replayed calls", text)
        # Three of the 11 usable sample sessions have a call with no token count.
        self.assertIn("| Usable sessions with a call that is not replayed | 3 | 27.27% |", text)
        self.assertIn("- First calls with `cached` above 0 in the trace:", text)

    def test_readme_table_states_the_rules_that_change_the_trace(self) -> None:
        text = README.read_text(encoding="utf-8")
        for needle in ("77.98%", "37.51%", "46.81%", "37.01%", "`cached_tokens` = 0",
                       "22.89%", "drop out with their time", "only sleep"):
            self.assertIn(needle, text)


class TestLicenceNotice(unittest.TestCase):
    """The licence is visible where the data is."""

    def test_notice_beside_the_data_names_licence_and_count(self) -> None:
        text = NOTICE.read_text(encoding="utf-8")
        for needle in ("CC BY 4.0", "sessions-sample.jsonl", "fleet-ghcp-sample-n8-s7.json",
                       "GitHub Copilot Coding Agent Traces 2026", "Azure/AzurePublicDataset", "arXiv:2608.00101"):
            self.assertIn(needle, text)
        n = len(sample_lines())
        self.assertEqual(n, 13)
        self.assertIn(f"{n} sessions", text)
        self.assertIn(f"{n} sessions", ATTRIBUTION.read_text(encoding="utf-8"))
        self.assertNotIn("a few sessions", ATTRIBUTION.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
