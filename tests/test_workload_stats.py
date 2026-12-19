"""Statistics script and slim copy, on the checked-in sample sessions."""

from __future__ import annotations

import gzip
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from benchmarks.trace_replay import convert, stats
from benchmarks.trace_replay.slim import slim_copy
from benchmarks.trace_replay.stats import ks_distance, quantile
from benchmarks.trace_replay.trace_io import iter_file, iter_sessions, parse_ts_ms

REPO = Path(__file__).resolve().parent.parent
SAMPLE = REPO / "tests" / "data" / "workload" / "sessions-sample.jsonl"
GOLDEN = REPO / "tests" / "data" / "workload" / "fleet-ghcp-sample-n8-s7.json"


def make_data_dir(root: Path) -> Path:
    """The sample as one shard, in the layout of the release."""
    day = root / "date=2026-06-01"
    day.mkdir(parents=True)
    with gzip.open(day / "shard-0000.jsonl.gz", "wb") as fh:
        fh.write(SAMPLE.read_bytes())
    return root


def run_stats(args: list[str]) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert stats.main(args) == 0
    return buf.getvalue()


class TestStatHelpers(unittest.TestCase):
    def test_quantile_is_nearest_rank(self) -> None:
        v = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        self.assertEqual([quantile(v, q) for q in (0.1, 0.5, 0.9, 0.99, 1.0)], [1, 5, 9, 10, 10])
        self.assertEqual(quantile([7], 0.5), 7)

    def test_ks_distance(self) -> None:
        self.assertEqual(ks_distance([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertEqual(ks_distance([1, 2, 3], [4, 5, 6]), 1.0)
        # CDFs 0.5/1.0 against 0.25/0.5/0.75/1.0 at 1, 2, 3, 4: largest gap at 1 and 3.
        self.assertAlmostEqual(ks_distance([1, 3], [1, 2, 3, 4]), 0.25)
        self.assertAlmostEqual(ks_distance([1, 1, 1, 9], [9, 9, 9, 1]), 0.5)

    def test_timestamp_parser(self) -> None:
        self.assertEqual(parse_ts_ms("2026-06-01T00:00:00.000000000Z"), 0.0)
        self.assertEqual(parse_ts_ms("2026-06-01T00:00:01Z"), 1000.0)
        self.assertAlmostEqual(parse_ts_ms("2026-06-01T05:21:39.829000000Z"), 19_299_829.0, places=6)
        self.assertEqual(parse_ts_ms("2026-05-31T23:59:59.500000000Z"), -500.0)


class TestStatsReport(unittest.TestCase):
    def test_report_counts_the_sample_and_is_repeatable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = make_data_dir(Path(tmp) / "data")
            args = ["--data", str(data), "--fleet", str(GOLDEN)]
            text = run_stats(args)
            self.assertEqual(text, run_stats(args))
        self.assertIn("- Sessions read: 13. With usable timing: 12.", text)
        self.assertIn("| Sessions with a negative or missing duration or timestamp (left out) | 1 |", text)
        self.assertIn("| Sessions with no call that can be replayed (left out) | 1 |", text)
        self.assertIn("| Sessions the converter can use | 11 |", text)
        self.assertIn("- Merged tools (2 or more batches): 1. They hold 3 batches", text)
        self.assertIn("## Fleet file `ghcp-n8-s7-0601T0000w86400f60`", text)
        self.assertIn("- Agents: 8. Calls: 59. Idle compression: 60.", text)
        for needle in (str(Path.home()), tmp):
            self.assertNotIn(needle, text)


class TestSlimCopy(unittest.TestCase):
    def test_slim_copy_keeps_the_sessions_and_gives_the_same_fleet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = make_data_dir(Path(tmp) / "src")
            # Put a prompt segment list back, as the release has it.
            shard = src / "date=2026-06-01" / "shard-0000.jsonl.gz"
            sessions = list(iter_file(shard))
            for s in sessions:
                for turn in s["turns"]:
                    for call in turn["llm_calls"]:
                        call["message_metadata"] = [{"type": "System", "role": "system", "sequenceId": 0, "token_len": 1}]
            with gzip.open(shard, "wt", encoding="utf-8") as fh:
                for s in sessions:
                    fh.write(json.dumps(s) + "\n")

            a, b = Path(tmp) / "a", Path(tmp) / "b"
            self.assertEqual(slim_copy(src, a), (1, 13))
            self.assertEqual(slim_copy(src, b), (1, 13))
            name = Path("date=2026-06-01") / "shard-0000.jsonl.gz"
            self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
            self.assertEqual(list(iter_sessions(a)), list(iter_file(SAMPLE)))
            self.assertNotIn("message_metadata", gzip.decompress((a / name).read_bytes()).decode("utf-8"))

            outs = []
            for k, folder in enumerate((src, a)):
                out = Path(tmp) / f"fleet{k}.json"
                with redirect_stdout(io.StringIO()):
                    convert.main(["--data", str(folder), "--window-start", "2026-06-01T00:00:00Z",
                                  "--window-s", "86400", "--n", "8", "--seed", "7",
                                  "--idle-compression", "60", "--out", str(out)])
                outs.append(out.read_bytes())
            self.assertEqual(outs[0], outs[1])
            # One day folder is not the standard two days. So the id and the
            # source name say so, and the agents are those of the golden file.
            made, golden = json.loads(outs[0]), json.loads(GOLDEN.read_bytes())
            self.assertEqual(made["agents"], golden["agents"])
            self.assertRegex(made["workload_id"], "^" + golden["workload_id"] + "-x[0-9a-f]{6}$")
            self.assertTrue(made["source"]["name"].endswith("; dates=2026-06-01"))

    def test_missing_data_folder_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            list(iter_sessions(Path(tmp)))


if __name__ == "__main__":
    unittest.main()
