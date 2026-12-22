"""Trace replay: short twins of a fleet file, and what a file asks of a server.

A twin has the sessions of its long file and a shorter horizon. No test
here makes a network call. The sessions are the real records of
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

from benchmarks.trace_replay.convert import ReplayParams, default_workload_id, session_start_ms, session_to_agent
from benchmarks.trace_replay.demand import file_demand
from benchmarks.trace_replay.fleet_check import check_fleet
from benchmarks.trace_replay.fleets import ManifestError, parse_manifest
from benchmarks.trace_replay.trace_io import TraceError, iter_file, parse_ts_ms

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "tests" / "data" / "workload"
SAMPLE = DATA / "sessions-sample.jsonl"
GOLDEN = DATA / "fleet-ghcp-sample-n8-s7.json"
MANIFEST = REPO / "benchmarks" / "trace_replay" / "fleets.manifest"
BUILT = REPO / "benchmarks" / "trace_replay" / "fleets.built"
TWO_DAYS = ("2026-06-01", "2026-06-02")
PLAIN = "0024adfda9d7eb4d8a511d559805c43a"
# A window of the whole day and no cut: the long line of the tests.
LONG = "T-LONG 8 60 2026-06-01T00:00:00Z 86400 86400 28672 no 7"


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
    late = [line for line in lines if PLAIN.encode() in line]
    for date, part in (("2026-06-01", [ln for ln in lines if ln not in late]), ("2026-06-02", late)):
        path = root / f"date={date}" / "shard-0000.jsonl.gz"
        path.parent.mkdir(parents=True)
        with gzip.open(path, "wb") as fh:
            fh.write(b"\n".join(part) + b"\n")
    return root


def built_rows(path: Path) -> list[list[str]]:
    return [ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]


class Build(unittest.TestCase):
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

    def fleet(self, wid: str) -> dict:
        return json.loads((self.out / f"{wid}.json").read_text(encoding="utf-8"))


class TestTwinKeepsTheSessions(Build):
    """A twin: the agents of its long file, each cut at the shorter horizon."""

    def test_twin_has_the_agents_of_the_long_file_and_fewer_calls(self) -> None:
        # The sample's sessions start between 02:00 and 23:00. A horizon of
        # 10 hours is inside that window, so some agents have no call before it.
        twin_line = LONG.replace("T-LONG", "T-TWIN").replace(" 86400 86400 ", " 86400 36000 ") + " draw=86400"
        r = self.build(LONG + "\n" + twin_line + "\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = built_rows(self.out / "fleets.built")
        self.assertEqual([row[9] for row in rows], ["ghcp-n8-s7-0601T0000w86400f60h86400", "ghcp-n8-s7-0601T0000w86400f60h36000d86400"])
        long, twin = self.fleet(rows[0][9]), self.fleet(rows[1][9])
        check_fleet(twin)
        late = 0
        for a, b in zip(twin["agents"], long["agents"], strict=True):
            for key in ("agent_id", "numeric_id", "session_ref", "arrival_ms", "target_rss_mb", "repo_idx"):
                self.assertEqual(a[key], b[key])
            # The twin's calls are the first calls of the long file's agent.
            self.assertGreaterEqual(len(a["calls"]), 1)
            self.assertEqual(a["calls"], b["calls"][: len(a["calls"])])
            if a["arrival_ms"] >= 36_000_000.0:  # the agent arrives after the horizon
                late += 1
                self.assertEqual(len(a["calls"]), 1, "a late agent keeps its first call and no more")
        self.assertGreaterEqual(late, 2)
        self.assertLess(sum(len(a["calls"]) for a in twin["agents"]), sum(len(a["calls"]) for a in long["agents"]))
        self.assertTrue(twin["source"]["name"].endswith("; draw_horizon_s=86400"))
        self.assertIn("horizon_s=36000;", twin["source"]["name"])
        # The same line without `draw=` is a plain horizon: its pool is smaller,
        # because a session with no call before the horizon is no candidate.
        r = self.build(twin_line.replace(" draw=86400", "") + "\n")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("fewer than n=8", r.stderr)

    def test_twin_gives_the_bytes_of_the_converter_and_the_same_bytes_again(self) -> None:
        twin_line = LONG.replace(" 86400 86400 ", " 86400 36000 ") + " draw=86400"
        self.assertEqual(self.build(twin_line + "\n").returncode, 0)
        row = built_rows(self.out / "fleets.built")[0]
        data = (self.out / f"{row[9]}.json").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), row[10])
        one = self.root / "one.json"
        r = tool("convert", "--data", str(self.data), "--window-start", "2026-06-01T00:00:00Z", "--window-s", "86400",
                 "--n", "8", "--seed", "7", "--idle-compression", "60", "--horizon-s", "36000", "--draw-horizon-s", "86400",
                 "--out", str(one))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(one.read_bytes(), data)
        first = (self.out / "fleets.built").read_bytes()
        self.assertEqual(self.build(twin_line + "\n").returncode, 0)
        self.assertEqual((self.out / "fleets.built").read_bytes(), first)

    def test_long_line_keeps_its_bytes_beside_its_twin(self) -> None:
        self.assertEqual(self.build(LONG + "\n").returncode, 0)
        alone = (self.out / "ghcp-n8-s7-0601T0000w86400f60h86400.json").read_bytes()
        twin_line = LONG.replace(" 86400 86400 ", " 86400 36000 ") + " draw=86400"
        self.assertEqual(self.build(LONG + "\n" + twin_line + "\n").returncode, 0)
        self.assertEqual((self.out / "ghcp-n8-s7-0601T0000w86400f60h86400.json").read_bytes(), alone)


class TestTwinCut(unittest.TestCase):
    """The cut of one session: rule 5, and an agent keeps its first call."""

    def test_session_whose_first_call_is_past_the_horizon(self) -> None:
        session = load_sample()[PLAIN]
        whole, _ = session_to_agent(session, ReplayParams())
        # The agent arrives 100 s into the run, and the horizon is 60 s.
        with self.assertRaises(TraceError):  # a plain horizon: no call, so no agent
            session_to_agent(session, ReplayParams(horizon_ms=60_000.0), arrival_ms=100_000.0)
        twin, info = session_to_agent(session, ReplayParams(horizon_ms=60_000.0, draw_horizon_ms=600_000.0), arrival_ms=100_000.0)
        self.assertEqual(twin["calls"], whole["calls"][:1])
        self.assertEqual((twin["end"], info["truncated"]), ({"tool": None, "gap_ms": 0.0}, 1))

    def test_session_with_calls_before_the_horizon_is_cut_as_by_a_plain_horizon(self) -> None:
        session = load_sample()[PLAIN]
        for horizon in (100_000.0, 180_000.0, 1e9):
            with self.subTest(horizon=horizon):
                plain, _ = session_to_agent(session, ReplayParams(horizon_ms=horizon))
                twin, _ = session_to_agent(session, ReplayParams(horizon_ms=horizon, draw_horizon_ms=2e9))
                self.assertEqual(twin, plain)

    def test_twin_needs_a_horizon_below_its_draw_horizon(self) -> None:
        for horizon in (None, 600_000.0, 700_000.0):
            with self.subTest(horizon=horizon), self.assertRaisesRegex(ValueError, "below its draw horizon"):
                ReplayParams(horizon_ms=horizon, draw_horizon_ms=600_000.0).validate()
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(draw=bad), self.assertRaisesRegex(ValueError, "draw_horizon_ms must be a finite number above 0"):
                ReplayParams(horizon_ms=10.0, draw_horizon_ms=bad).validate()
        ReplayParams(horizon_ms=90_000.0, draw_horizon_ms=600_000.0).validate()

    def test_id_names_the_draw_horizon(self) -> None:
        start = parse_ts_ms("2026-06-01T14:00:00Z")
        long = default_workload_id(48, 42, start, 120_000.0, ReplayParams(idle_compression=60.0, horizon_ms=600_000.0))
        twin = default_workload_id(48, 42, start, 120_000.0,
                                   ReplayParams(idle_compression=60.0, horizon_ms=90_000.0, draw_horizon_ms=600_000.0))
        plain = default_workload_id(48, 42, start, 120_000.0, ReplayParams(idle_compression=60.0, horizon_ms=90_000.0))
        self.assertEqual((long, twin, plain), (
            "ghcp-n48-s42-0601T1400w120f60h600", "ghcp-n48-s42-0601T1400w120f60h90d600", "ghcp-n48-s42-0601T1400w120f60h90"))
        self.assertIsNone(re.search(r"-[ns]\d", twin[len("ghcp-n48-s42"):]))


class TestTwinM(Build):
    """Twin M: every agent keeps its first m calls, and all of them if it has fewer."""

    def test_one_session_keeps_its_first_m_calls(self) -> None:
        session = load_sample()[PLAIN]  # 11 calls
        whole, _ = session_to_agent(session, ReplayParams(idle_compression=60.0))
        self.assertEqual(len(whole["calls"]), 11)
        for m in (1, 3, 10):
            with self.subTest(m=m):
                body, info = session_to_agent(session, ReplayParams(idle_compression=60.0, first_calls=m))
                self.assertEqual(body["calls"], whole["calls"][:m])
                self.assertEqual(body["end"], {"tool": None, "gap_ms": 0.0})  # the agent ends after its m-th call
                self.assertEqual((info["calls"], info["agents_cut_by_first_calls"], info["truncated"]), (m, 1, 1))
        for m in (11, 12, 500):  # m calls or fewer: the agent is as without the option
            with self.subTest(m=m):
                body, info = session_to_agent(session, ReplayParams(idle_compression=60.0, first_calls=m))
                self.assertEqual(body, whole)
                self.assertEqual(info["agents_cut_by_first_calls"], 0)

    def test_m_counts_replayed_calls_and_keeps_the_token_rule(self) -> None:
        # Every usable sample session: the calls are a prefix, and the counts of
        # the changed calls are those of the kept calls.
        for sid, session in load_sample().items():
            try:
                whole, _ = session_to_agent(session, ReplayParams())
            except TraceError:
                continue
            body, info = session_to_agent(session, ReplayParams(first_calls=2))
            self.assertEqual(body["calls"], whole["calls"][:2], sid)
            self.assertEqual(info["calls"], min(2, len(whole["calls"])))
            self.assertEqual(body["calls"][0]["cached_tokens"], 0)

    def test_option_must_be_a_whole_number_of_one_or_more(self) -> None:
        for bad in (0, -1, 2.5, True, "3"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "first_calls must be a whole number, 1 or more"):
                ReplayParams(first_calls=bad).validate()
        ReplayParams(first_calls=1).validate()

    def test_built_twin_has_the_agents_of_its_long_file(self) -> None:
        twin_line = LONG.replace("T-LONG", "T-M") + " calls=3"
        r = self.build(LONG + "\n" + twin_line + "\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = built_rows(self.out / "fleets.built")
        self.assertEqual([row[9] for row in rows], ["ghcp-n8-s7-0601T0000w86400f60h86400", "ghcp-n8-s7-0601T0000w86400f60h86400m3"])
        long, twin = self.fleet(rows[0][9]), self.fleet(rows[1][9])
        check_fleet(twin)
        cut = 0
        for a, b in zip(twin["agents"], long["agents"], strict=True):
            if len(b["calls"]) <= 3:
                self.assertEqual(a, b)  # all of its calls, and the same end
            else:
                cut += 1
                self.assertEqual({k: v for k, v in a.items() if k not in ("calls", "end")},
                                 {k: v for k, v in b.items() if k not in ("calls", "end")})
                self.assertEqual(a["calls"], b["calls"][:3])
                self.assertEqual(a["end"], {"tool": None, "gap_ms": 0.0})
        self.assertGreaterEqual(cut, 4)
        self.assertLess(cut, 8)  # an agent with three calls or fewer is not cut
        self.assertEqual(twin["source"]["name"], long["source"]["name"] + "; first_calls=3")
        self.assertEqual(rows[0][13], rows[1][13])  # the same pool
        # The converter with the same options gives the same bytes.
        one = self.root / "one.json"
        r = tool("convert", "--data", str(self.data), "--window-start", "2026-06-01T00:00:00Z", "--window-s", "86400",
                 "--n", "8", "--seed", "7", "--idle-compression", "60", "--horizon-s", "86400", "--first-calls", "3",
                 "--out", str(one))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(one.read_bytes(), (self.out / f"{rows[1][9]}.json").read_bytes())
        self.assertEqual(json.loads(r.stdout)["agents_cut_by_first_calls"], cut)

    def test_fit_twin_draws_from_the_pool_of_the_fit_file(self) -> None:
        # The fit rule reads the whole session, not its first m calls: a session
        # that needs a cut in a later call is no candidate of the twin either.
        fit = "T-FIT 3 60 2026-06-01T00:00:00Z 86400 86400 28672 yes 1"
        r = self.build(fit + "\n" + fit + " calls=1\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        rows = built_rows(self.out / "fleets.built")
        long, twin = self.fleet(rows[0][9]), self.fleet(rows[1][9])
        self.assertEqual([a["session_ref"] for a in twin["agents"]], [a["session_ref"] for a in long["agents"]])
        self.assertEqual(rows[0][13], rows[1][13])
        self.assertTrue(all(len(a["calls"]) == 1 for a in twin["agents"]))
        self.assertEqual(rows[1][9], "ghcp-n3-s1-0601T0000w86400f60h86400m1-fit")

    def test_id_names_m_and_the_manifest_word(self) -> None:
        line = "T-A 4 60 2026-06-01T00:00:00Z 86400 600 28672 no 1"
        parsed = parse_manifest(line + " calls=9\n", TWO_DAYS)[0]
        self.assertEqual((parsed.first_calls, parsed.draw_horizon_ms, parsed.mark), (9, None, False))
        self.assertEqual(default_workload_id(48, 42, parse_ts_ms("2026-06-01T14:00:00Z"), 120_000.0,
                                             ReplayParams(idle_compression=60.0, horizon_ms=600_000.0, first_calls=9)),
                         "ghcp-n48-s42-0601T1400w120f60h600m9")
        self.assertEqual(len(parse_manifest(line + "\n" + line + " calls=9\n" + line + " calls=10\n", TWO_DAYS)), 3)
        bad = {
            " calls=0": "manifest line 1: first_calls must be a whole number, 1 or more",
            " calls=-2": "manifest line 1: first_calls must be a whole number, 1 or more",
            " calls=2.5": "manifest line 1: calls '2.5' is not an integer",
            " calls=": "manifest line 1: calls '' is not an integer",
            " calls=nine": "manifest line 1: calls 'nine' is not an integer",
            " calls=9 calls=9": "manifest line 1: needs 9 fields",
            " calls=9 calls=8": "manifest line 1: after the 9 fields come only",
            " calls": "manifest line 1: after the 9 fields come only",
        }
        for words, needle in bad.items():
            with self.subTest(words=words), self.assertRaisesRegex(ManifestError, re.escape(needle)):
                parse_manifest(line + words + "\n", TWO_DAYS)


class TestTwinInTheManifest(unittest.TestCase):
    def test_words_after_the_nine_fields(self) -> None:
        line = "T-A 4 60 2026-06-01T00:00:00Z 86400 600 28672 no 1"
        both = parse_manifest(line + " draw=1200 mark\n", TWO_DAYS)[0]
        self.assertEqual((both.draw_horizon_ms, both.mark, both.horizon_ms), (1_200_000.0, True, 600_000.0))
        self.assertEqual(parse_manifest(line + " mark draw=1200\n", TWO_DAYS)[0].draw_horizon_ms, 1_200_000.0)
        self.assertIsNone(parse_manifest(line + "\n", TWO_DAYS)[0].draw_horizon_ms)
        bad = {
            " draw=600": "manifest line 1: a twin's horizon must be below its draw horizon",
            " draw=300": "manifest line 1: a twin's horizon must be below its draw horizon",
            " draw=abc": "manifest line 1: draw horizon 'abc' is not a number",
            " draw=inf": "manifest line 1: draw horizon must be a finite number",
            " draw=": "manifest line 1: draw horizon '' is not a number",
            " draw=1200 draw=1200": "manifest line 1: needs 9 fields",
            " draw=1200 draw=900": "manifest line 1: after the 9 fields come only",
            " draw=1200 mark mark": "manifest line 1: needs 9 fields",
            " draw": "manifest line 1: after the 9 fields come only",
        }
        for words, needle in bad.items():
            with self.subTest(words=words), self.assertRaisesRegex(ManifestError, re.escape(needle)):
                parse_manifest(line + words + "\n", TWO_DAYS)
        # A twin with no horizon of its own.
        with self.assertRaisesRegex(ManifestError, "below its draw horizon"):
            parse_manifest(line.replace(" 600 ", " - ") + " draw=1200\n", TWO_DAYS)
        # A twin and its long line are two files, and a twin twice is one id.
        self.assertEqual(len(parse_manifest(line + "\n" + line.replace(" 600 ", " 90 ") + " draw=600\n", TWO_DAYS)), 2)
        twin = line.replace(" 600 ", " 90 ") + " draw=600\n"
        with self.assertRaisesRegex(ManifestError, "manifest line 2: gives the id"):
            parse_manifest(twin + twin, TWO_DAYS)


class TestTrackedTwins(unittest.TestCase):
    """The tracked manifest and table: each twin stands under its long line."""

    def test_each_twin_m_stands_under_its_long_line(self) -> None:
        lines = parse_manifest(MANIFEST.read_text(encoding="utf-8"), TWO_DAYS)
        rows = built_rows(BUILT)
        self.assertEqual(len(lines), len(rows))
        by_id = {row[9]: row for row in rows}
        twins = [(line, row) for line, row in zip(lines, rows) if line.first_calls is not None]
        self.assertEqual(len(twins), 15)  # three families x seeds 42 to 46
        m_of: dict[tuple, set[int]] = {}
        for line, row in twins:
            self.assertEqual(line.experiments.split(",")[0], "twin-M")
            self.assertIn(line.seed, range(42, 47))
            self.assertEqual((line.n, line.draw_horizon_ms, line.mark), (48, None, False))
            long = by_id[row[9].replace(f"m{line.first_calls}", "", 1)]  # the same id without `m<m>`
            self.assertEqual(long[1:9], row[1:9])  # the same fields from n to seed
            self.assertEqual(long[13], row[13])  # the same pool
            self.assertLessEqual(int(row[11]), int(long[11]))  # no more calls than the long file
            m_of.setdefault((line.idle_factor, line.fit), set()).add(line.first_calls)
        # One m for each family, as the rule gives it.
        self.assertEqual(m_of, {(60.0, False): {9}, (60.0, True): {16}, (10.0, False): {9}})

    def test_horizon_twins_are_the_two_test_files_of_seed_42(self) -> None:
        lines = parse_manifest(MANIFEST.read_text(encoding="utf-8"), TWO_DAYS)
        twins = [line for line in lines if line.draw_horizon_ms is not None]
        self.assertEqual([(t.experiments, t.n, t.seed, t.horizon_ms, t.draw_horizon_ms) for t in twins],
                         [("test-S", 48, 42, 90_000.0, 600_000.0), ("test-T", 48, 42, 30_000.0, 600_000.0)])
        # No twin of a 96-agent file.
        self.assertFalse(any(line.n == 96 and (line.first_calls or line.draw_horizon_ms) for line in lines))

    def test_old_rows_stay_and_the_smoke_fleet_is_there(self) -> None:
        rows = built_rows(BUILT)
        # 81 as before, 15 twins M, 2 test files, the smoke fleet, then the 43 files of E1
        self.assertEqual(len(rows), 142)
        # The 81 rows of the table before the twins: the same lines in the same order.
        old = hashlib.sha256("".join(" ".join(row) + "\n" for row in rows[:81]).encode("utf-8")).hexdigest()
        # SHA-256 of the 81 rows of the table at the commit before the twins.
        self.assertEqual(old, "c0a7836a9f1be2546f69a0a6872df38e1933707e1ab096cfa7bc5cb190fc74d6")
        smoke = rows[98]
        self.assertEqual((smoke[0], smoke[1], smoke[5], smoke[9], smoke[16]),
                         ("E-MEM-9-smoke", "16", "180", "ghcp-n16-s42-0601T1400w60f4h180-mark", "yes"))


class TestDemand(unittest.TestCase):
    def test_numbers_of_the_golden_file(self) -> None:
        raw = GOLDEN.read_bytes()
        fleet = json.loads(raw)
        row = file_demand(fleet, hashlib.sha256(raw).hexdigest()[:16])
        calls = [c for a in fleet["agents"] for c in a["calls"]]
        per_agent = sorted(len(a["calls"]) for a in fleet["agents"])
        self.assertEqual(row["calls"], 59)
        self.assertEqual(row["output_tokens"], sum(c["output_tokens"] for c in calls))
        self.assertEqual(row["uncached_prompt_tokens"], sum(c["prompt_tokens"] - c["cached_tokens"] for c in calls))
        self.assertEqual(row["llm_s"], round(sum(c["llm_ms"] for c in calls) / 1000.0))
        self.assertEqual((row["agents"], row["calls_min"], row["calls_max"]), (8, per_agent[0], per_agent[-1]))
        self.assertEqual(row["calls_median"], (per_agent[3] + per_agent[4]) / 2)
        self.assertEqual(row["under3"], sum(1 for n in per_agent if n < 3))
        self.assertLessEqual(row["active_max"], 8)

    def test_command_prints_one_row_for_each_file_and_ends_bad_input_in_one_line(self) -> None:
        r = tool("demand", str(GOLDEN), str(GOLDEN))
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("workload_id sha16 agents calls output_tokens uncached_prompt_tokens llm_s"))
        self.assertTrue(lines[1].startswith("ghcp-n8-s7-0601T0000w86400f60 cc5ad2f816ba2bfc 8 59 "))
        self.assertEqual(len(json.loads(tool("demand", "--json", str(GOLDEN)).stdout)), 1)
        with tempfile.TemporaryDirectory() as tmp:
            for path in (Path(tmp) / "gone.json", SAMPLE):
                r = tool("demand", str(path))
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertNotIn(tmp, r.stderr)

    def test_file_without_call_times_has_no_llm_seconds(self) -> None:
        from benchmarks.trace_replay.synthetic import build_synthetic_fleet

        row = file_demand(build_synthetic_fleet(8, 42))
        self.assertEqual((row["llm_s"], row["active_max"], row["active_mean"]), ("-", "-", "-"))
        self.assertEqual(row["agents"], 8)


if __name__ == "__main__":
    unittest.main()
