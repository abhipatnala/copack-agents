"""Trace replay: a call that is longer than its run, and an id that holds the window to the second.

No test here makes a network call. The sessions are the real records of
tests/data/workload/sessions-sample.jsonl (see NOTICE.md beside it).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.trace_replay import fleet_check, fleets
from benchmarks.trace_replay.active import active_curve
from benchmarks.trace_replay.convert import ReplayParams, default_workload_id, session_to_agent
from benchmarks.trace_replay.fleet_check import FleetError, check_fleet
from benchmarks.trace_replay.fleets import ManifestError, parse_manifest
from benchmarks.trace_replay.trace_io import iter_file, parse_ts_ms

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "tests" / "data" / "workload"
SAMPLE = DATA / "sessions-sample.jsonl"
GOLDEN = DATA / "fleet-ghcp-sample-n8-s7.json"
MANIFEST = REPO / "benchmarks" / "trace_replay" / "fleets.manifest"
BUILT = REPO / "benchmarks" / "trace_replay" / "fleets.built"
ONE_CALL = "000b26bdc866ca29e68df09b838b6b7a"  # one call of 44,329.0895 ms that starts at 08:06:45.67
ONE_CALL_MS = 44329.0895
TWO_DAYS = ("2026-06-01", "2026-06-02")
START_MS = parse_ts_ms("2026-06-01T14:00:00Z")
MARK = "llm_over_horizon"


def tool(name: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", f"benchmarks.trace_replay.{name}", *args],
        cwd=REPO, capture_output=True, text=True, timeout=180,
    )


def load_sample() -> dict[str, dict]:
    return {s["session_id"]: s for s in iter_file(SAMPLE)}


def sample_data(root: Path) -> Path:
    """The sample in the release's layout: two day folders, with one session filed under the second day."""
    lines = [line for line in SAMPLE.read_bytes().splitlines() if line.strip()]
    late = [line for line in lines if b"0024adfda9d7eb4d8a511d559805c43a" in line]
    for date, part in (("2026-06-01", [ln for ln in lines if ln not in late]), ("2026-06-02", late)):
        path = root / f"date={date}" / "shard-0000.jsonl.gz"
        path.parent.mkdir(parents=True)
        with gzip.open(path, "wb") as fh:
            fh.write(b"\n".join(part) + b"\n")
    return root


def built_rows(path: Path) -> list[list[str]]:
    return [ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]


class TestMarkInTheConverter(unittest.TestCase):
    """The builder marks each call whose llm_ms is above the horizon, and only with the option."""

    def test_call_longer_than_the_horizon_is_marked_and_keeps_the_trace_time(self) -> None:
        session = load_sample()[ONE_CALL]
        plain, _ = session_to_agent(session, ReplayParams(horizon_ms=10_000.0))
        marked, info = session_to_agent(session, ReplayParams(horizon_ms=10_000.0, mark_over_horizon=True))
        self.assertNotIn(MARK, plain["calls"][0])
        self.assertIs(marked["calls"][0][MARK], True)
        self.assertEqual(marked["calls"][0]["llm_ms"], ONE_CALL_MS)  # the trace's own time, not cut
        self.assertEqual(info["marked_calls"], 1)
        # Without the key the two agents are equal: the mark changes nothing else.
        del marked["calls"][0][MARK]
        self.assertEqual(marked, plain)
        # A horizon at or above the call's time: no mark. The rule is "above".
        for horizon in (ONE_CALL_MS, 50_000.0):
            body, info = session_to_agent(session, ReplayParams(horizon_ms=horizon, mark_over_horizon=True))
            self.assertNotIn(MARK, body["calls"][0])
            self.assertEqual(info["marked_calls"], 0)

    def test_every_sample_session_has_the_mark_where_llm_ms_is_above_the_horizon(self) -> None:
        horizon = 20_000.0
        total = 0
        for sid, session in load_sample().items():
            try:
                body, info = session_to_agent(session, ReplayParams(horizon_ms=horizon, mark_over_horizon=True))
            except ValueError:
                continue  # a session that the converter refuses
            want = [c["llm_ms"] > horizon for c in body["calls"]]
            self.assertEqual([MARK in c for c in body["calls"]], want, sid)
            self.assertEqual(info["marked_calls"], sum(want))
            total += sum(want)
        self.assertGreaterEqual(total, 3)

    def test_option_needs_a_horizon(self) -> None:
        with self.assertRaisesRegex(ValueError, "needs a horizon"):
            ReplayParams(mark_over_horizon=True).validate()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.json"
            r = tool("convert", "--sessions", str(SAMPLE), "--window-start", "2026-06-01T00:00:00Z", "--window-s", "86400",
                     "--n", "8", "--seed", "7", "--mark-over-horizon", "--out", str(out))
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("mark_over_horizon needs a horizon", r.stderr)
            self.assertNotIn("Traceback", r.stderr)
            self.assertFalse(out.exists())


class TestMarkInTheChecker(unittest.TestCase):
    """The checker holds the mark to its rule and counts the marked calls."""

    def marked_golden(self, horizon: float = 10_000.0) -> dict:
        fleet = json.loads(GOLDEN.read_text(encoding="utf-8"))
        fleet["scaling"]["horizon_ms"] = horizon
        for agent in fleet["agents"]:
            for call in agent["calls"]:
                if call["llm_ms"] > horizon:
                    call[MARK] = True
        return fleet

    def test_counts_the_marked_calls(self) -> None:
        fleet = self.marked_golden()
        check_fleet(fleet)
        want = sum(1 for a in fleet["agents"] for c in a["calls"] if c["llm_ms"] > 10_000.0)
        self.assertGreater(want, 5)
        self.assertEqual(fleet_check.marked_calls(fleet), want)
        self.assertEqual(fleet_check.marked_calls(json.loads(GOLDEN.read_text(encoding="utf-8"))), 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "marked.json"
            path.write_text(json.dumps(fleet), encoding="utf-8")
            r = tool("fleet_check", str(path), str(GOLDEN))
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.splitlines()
        self.assertEqual(lines[0], f"OK marked.json: 8 agents, 59 calls, {want} calls longer than the horizon")
        self.assertEqual(lines[1], "OK fleet-ghcp-sample-n8-s7.json: 8 agents, 59 calls")  # no horizon, the old line

    def test_refuses_a_mark_that_breaks_its_rule(self) -> None:
        def first_marked(fleet: dict) -> dict:
            return next(c for a in fleet["agents"] for c in a["calls"] if MARK in c)

        def first_plain(fleet: dict) -> dict:
            return next(c for a in fleet["agents"] for c in a["calls"] if MARK not in c)

        bad = {
            "a mark with no horizon in the file": lambda f: f["scaling"].pop("horizon_ms"),
            "a call above the horizon with no mark": lambda f: first_marked(f).pop(MARK),
            "a mark on a call that is not above the horizon": lambda f: first_plain(f).update({MARK: True}),
            "a mark that is false": lambda f: first_marked(f).update({MARK: False}),
            "a mark that is 1": lambda f: first_marked(f).update({MARK: 1}),
            "a mark that is text": lambda f: first_marked(f).update({MARK: "yes"}),
            "a horizon of 0": lambda f: f["scaling"].update(horizon_ms=0),
            "a horizon below 0": lambda f: f["scaling"].update(horizon_ms=-5.0),
            "a horizon that is NaN": lambda f: f["scaling"].update(horizon_ms=float("nan")),
            "a horizon that is infinite": lambda f: f["scaling"].update(horizon_ms=float("inf")),
            "a horizon that is text": lambda f: f["scaling"].update(horizon_ms="10000"),
            "a horizon that is true": lambda f: f["scaling"].update(horizon_ms=True),
            "a call with no llm_ms in a file with a horizon": lambda f: first_plain(f).pop("llm_ms"),
            "another key in scaling": lambda f: f["scaling"].update(horizon_s=10),
        }
        for name, change in bad.items():
            with self.subTest(name):
                fleet = self.marked_golden()
                change(fleet)
                with self.assertRaises(FleetError):
                    check_fleet(fleet)
        # A horizon above every call: a valid file with 0 marks.
        fleet = self.marked_golden(horizon=1e9)
        check_fleet(fleet)
        self.assertEqual(fleet_check.marked_calls(fleet), 0)


class TestMarkInTheManifest(unittest.TestCase):
    """A line that ends with `mark`: the file has the marks, and the built table gives the count."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = sample_data(self.root / "data")
        self.out = self.root / "out"
        self.out.mkdir()

    def build(self, manifest: str) -> subprocess.CompletedProcess:
        path = self.root / "m.manifest"
        path.write_text(manifest, encoding="utf-8")
        return tool("fleets", "--manifest", str(path), "--data", str(self.data), "--out-dir", str(self.out))

    def test_marked_line_and_the_same_line_without_the_word(self) -> None:
        # A window of 2 s that holds the session ONE_CALL, and a horizon of 10 s.
        window = "2026-06-01T08:06:45Z 2 10 28672 no 1"
        r = self.build(f"T-REAL 1 60 {window}\nT-STANDIN 1 60 {window} mark\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = built_rows(self.out / "fleets.built")
        self.assertEqual([row[9] for row in rows], ["ghcp-n1-s1-0601T080645w2f60h10", "ghcp-n1-s1-0601T080645w2f60h10-mark"])
        # The last three columns: mark, marked_calls, due_after_horizon.
        self.assertEqual([row[16:] for row in rows], [["no", "0", "1"], ["yes", "1", "1"]])
        self.assertEqual(len(rows[0]), 19)
        real, standin = (json.loads((self.out / f"{row[9]}.json").read_text(encoding="utf-8")) for row in rows)
        self.assertEqual([a["session_ref"] for a in standin["agents"]], [ONE_CALL])
        call = standin["agents"][0]["calls"][0]
        self.assertEqual((call[MARK], call["llm_ms"]), (True, ONE_CALL_MS))
        self.assertEqual(standin["scaling"]["horizon_ms"], 10_000.0)
        self.assertTrue(standin["source"]["name"].endswith("; calls_over_horizon=marked"))
        # The line without the word: no mark, no horizon key, and the bytes of the converter without the option.
        self.assertNotIn(MARK, real["agents"][0]["calls"][0])
        self.assertNotIn("horizon_ms", real["scaling"])
        self.assertNotIn("calls_over_horizon", real["source"]["name"])
        one = self.root / "one.json"
        args = ["--data", str(self.data), "--window-start", "2026-06-01T08:06:45Z", "--window-s", "2", "--n", "1",
                "--seed", "1", "--idle-compression", "60", "--horizon-s", "10", "--out", str(one)]
        self.assertEqual(tool("convert", *args).returncode, 0)
        self.assertEqual(one.read_bytes(), (self.out / f"{rows[0][9]}.json").read_bytes())
        self.assertEqual(tool("convert", *args, "--mark-over-horizon").returncode, 0)
        self.assertEqual(one.read_bytes(), (self.out / f"{rows[1][9]}.json").read_bytes())
        self.assertEqual(hashlib.sha256(one.read_bytes()).hexdigest(), rows[1][10])

    def test_bad_tenth_field_and_mark_with_no_horizon(self) -> None:
        line = "T-A 4 60 2026-06-01T00:00:00Z 86400 - 28672 no 1"
        for manifest, needle in (
            (line + " yes", "manifest line 1: after the 9 fields come only the words `mark`, `draw=<horizon_s>` and `calls=<m>`, not 'yes'"),
            (line + " mark mark", "manifest line 1: needs 9 fields"),
            (line + " mark", "manifest line 1: mark_over_horizon needs a horizon"),
        ):
            with self.subTest(manifest=manifest):
                r = self.build(manifest + "\n")
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn(needle, r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertEqual([p.name for p in self.out.iterdir()], [])


class TestIdHoldsTheWindowToTheSecond(unittest.TestCase):
    def setUp(self) -> None:
        self.params = ReplayParams(idle_compression=60.0, horizon_ms=600_000.0)

    def wid(self, start_ms: float, **change) -> str:
        return default_workload_id(48, 42, start_ms, 120_000.0, ReplayParams(**{
            "idle_compression": 60.0, "horizon_ms": 600_000.0, **change}))

    def test_a_window_that_starts_30_s_later_has_another_id(self) -> None:
        self.assertEqual(self.wid(START_MS), "ghcp-n48-s42-0601T1400w120f60h600")  # a whole minute keeps its id
        self.assertEqual(self.wid(START_MS + 30_000.0), "ghcp-n48-s42-0601T140030w120f60h600")
        self.assertEqual(self.wid(START_MS + 1_000.0), "ghcp-n48-s42-0601T140001w120f60h600")
        self.assertEqual(self.wid(START_MS + 60_000.0), "ghcp-n48-s42-0601T1401w120f60h600")
        self.assertEqual(self.wid(parse_ts_ms("2025-06-01T14:00:00Z")), "ghcp-n48-s42-20250601T1400w120f60h600")
        self.assertEqual(self.wid(parse_ts_ms("2027-06-01T14:00:59Z")), "ghcp-n48-s42-20270601T140059w120f60h600")
        self.assertEqual(self.wid(START_MS, mark_over_horizon=True), "ghcp-n48-s42-0601T1400w120f60h600-mark")
        ids = {self.wid(START_MS + s * 1000.0) for s in range(0, 7200, 7)}
        self.assertEqual(len(ids), len(range(0, 7200, 7)))
        for wid in ids | {self.wid(START_MS, mark_over_horizon=True, fit=True)}:
            self.assertIsNone(re.search(r"-[ns]\d", wid[len("ghcp-n48-s42"):]), wid)
            self.assertLessEqual(len(wid), 48)

    def test_what_the_id_cannot_hold_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "window_start must be a whole second"):
            self.wid(START_MS + 500.0)
        with self.assertRaisesRegex(ValueError, "the id cannot hold the idle factor"):
            self.wid(START_MS, idle_compression=60.0000001)
        with self.assertRaisesRegex(ValueError, "the id cannot hold the horizon"):
            self.wid(START_MS, horizon_ms=600_000.0001)
        with self.assertRaisesRegex(ValueError, "the id cannot hold the window"):
            default_workload_id(48, 42, START_MS, 120_000.0001, self.params)
        # Numbers that the id can hold stay as they were.
        self.assertEqual(default_workload_id(48, 42, START_MS, 86_400_100.0, ReplayParams(idle_compression=2.5)),
                         "ghcp-n48-s42-0601T1400w86400.1f2.5")

    def test_two_windows_30_s_apart_are_two_lines_of_one_manifest(self) -> None:
        text = ("T-A 4 60 2026-06-01T14:00:00Z 120 600 28672 no 1\n"
                "T-A 4 60 2026-06-01T14:00:30Z 120 600 28672 no 1\n")
        lines = parse_manifest(text, TWO_DAYS)
        self.assertEqual(len(lines), 2)
        with self.assertRaisesRegex(ManifestError, "manifest line 1: window_start must be a whole second"):
            parse_manifest("T-A 4 60 2026-06-01T14:00:00.5Z 120 600 28672 no 1\n", TWO_DAYS)
        with self.assertRaisesRegex(ManifestError, "manifest line 1: the id cannot hold the idle factor"):
            parse_manifest("T-A 4 60.0000001 2026-06-01T14:00:00Z 120 600 28672 no 1\n", TWO_DAYS)

    def test_two_files_30_s_apart_have_two_ids_and_other_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            made = []
            for start in ("2026-06-01T00:00:00Z", "2026-06-01T00:00:30Z"):
                out = Path(tmp) / f"f{len(made)}.json"
                r = tool("convert", "--sessions", str(SAMPLE), "--window-start", start, "--window-s", "86400",
                         "--n", "8", "--seed", "7", "--idle-compression", "60", "--out", str(out))
                self.assertEqual(r.returncode, 0, r.stderr)
                made.append((json.loads(out.read_text(encoding="utf-8"))["workload_id"], out.read_bytes()))
        self.assertEqual([wid for wid, _ in made], ["ghcp-n8-s7-0601T0000w86400f60", "ghcp-n8-s7-0601T000030w86400f60"])
        self.assertEqual(made[0][1], GOLDEN.read_bytes())
        self.assertNotEqual(made[0][1], made[1][1])


class TestTrackedTable(unittest.TestCase):
    """The tracked table: the 36 lines for a real server are as they were, and the 45 map lines are marked."""

    # SHA-256 over the lines "<workload_id> <sha256>" of the 36 lines without
    # `mark`, in the manifest's order, taken from the table of the commit
    # before the mark existed.
    REAL_SERVER_DIGEST = "398b17f881676586959a07e39adec856a1098768962c0ab06515f2e663a4fa8d"

    def test_real_server_lines_keep_their_ids_and_checksums(self) -> None:
        rows = built_rows(BUILT)[:81]  # the 81 lines that the table had before the short twins
        real = [row for row in rows if row[16] == "no"]
        self.assertEqual(len(real), 36)
        digest = hashlib.sha256("".join(f"{row[9]} {row[10]}\n" for row in real).encode("utf-8")).hexdigest()
        self.assertEqual(digest, self.REAL_SERVER_DIGEST)
        self.assertTrue(all(row[17] == "0" and not row[9].endswith("-mark") for row in real))
        self.assertFalse(any(row[0].startswith("E-MEM-9") for row in real))

    def test_map_lines_are_marked_and_the_table_gives_the_count(self) -> None:
        rows = built_rows(BUILT)
        marked = [row for row in rows[:81] if row[16] == "yes"]
        self.assertEqual(len(marked), 45)
        self.assertEqual({row[0] for row in marked}, {"E-MEM-9", "E-MEM-9-floor"})
        self.assertTrue(all(row[9].endswith("-mark") for row in marked))
        counts = [int(row[17]) for row in marked]
        self.assertEqual((sum(counts), sum(1 for c in counts if c)), (33, 25))  # 33 marked calls, in 25 of the 45 files
        # A marked call is due after the horizon, so the second count holds the first.
        self.assertTrue(all(int(row[18]) >= int(row[17]) for row in marked))
        lines = parse_manifest(MANIFEST.read_text(encoding="utf-8"), TWO_DAYS)
        self.assertEqual([line.mark for line in lines], [row[16] == "yes" for row in rows])


class TestOverlapInPlainWords(unittest.TestCase):
    def test_worth_of_draws_that_share_sessions(self) -> None:
        self.assertEqual(fleets.worth_fleets(5, 0.0), 5.0)  # no shared session: five fleets
        self.assertEqual(fleets.worth_fleets(5, 1.0), 1.0)  # one fleet five times
        self.assertEqual(fleets.worth_fleets(1, 0.5), 1.0)
        self.assertAlmostEqual(fleets.worth_fleets(2, 0.5), 2 / 1.5)

    def test_manifest_notes_say_it_with_the_numbers_of_the_model(self) -> None:
        notes = " ".join(ln.lstrip("# ") for ln in MANIFEST.read_text(encoding="utf-8").splitlines() if ln.startswith("#"))
        notes = " ".join(notes.split())
        for needle in ("Five draws of one window are worth about 1.5 to 2 separate fleets",
                       "They are not separate fleets",
                       "another draw of n sessions from these M sessions of one window of one day",
                       'It does not hold for "five fleets"'):
            self.assertIn(needle, notes)
        # Each row of the notes: seeds, pool, share and worth agree with the model.
        table = {
            "48 agents, capped 10 124 38% 2.25 (five seeds: 1.97)": [(10, 0.383, "2.25"), (5, 0.383, "1.97")],
            "96 agents, capped 5 227 43% 1.83": [(5, 0.432, "1.83")],
            "48 agents, sessions that fit 5 86 57% 1.52": [(5, 0.571, "1.52")],
            "96 agents, sessions that fit 5 161 60% 1.47": [(5, 0.599, "1.47")],
            "256 agents 10 522 49% 1.85": [(10, 0.491, "1.85")],
            "768 agents 5 1363 56% 1.54": [(5, 0.560, "1.54")],
        }
        for row, cases in table.items():
            self.assertIn(row, notes)
            for seeds, share, worth in cases:
                self.assertEqual(f"{fleets.worth_fleets(seeds, share):.2f}", worth, row)


class TestActiveP95(unittest.TestCase):
    def test_curve_has_the_95th_percentile(self) -> None:
        curve = active_curve(json.loads(GOLDEN.read_text(encoding="utf-8")))
        self.assertLessEqual(curve["p90"], curve["p95"])
        self.assertLessEqual(curve["p95"], curve["p99"])


if __name__ == "__main__":
    unittest.main()
