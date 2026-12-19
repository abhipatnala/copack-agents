"""Trace replay: fleet files from a manifest, sessions that fit, ids, call times, the active count.

No test here makes a network call. The sessions are the real records of
tests/data/workload/sessions-sample.jsonl (see NOTICE.md beside it).
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import itertools
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.trace_replay.active import active_curve
from benchmarks.trace_replay.convert import ReplayParams, default_workload_id, session_to_agent
from benchmarks.trace_replay.fleet_check import FleetError, check_fleet
from benchmarks.trace_replay.fleets import ManifestError, parse_manifest
from benchmarks.trace_replay.synthetic import build_synthetic_fleet
from benchmarks.trace_replay.trace_io import iter_file, parse_ts_ms

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "tests" / "data" / "workload"
SAMPLE = DATA / "sessions-sample.jsonl"
GOLDEN = DATA / "fleet-ghcp-sample-n8-s7.json"
MANIFEST = REPO / "benchmarks" / "trace_replay" / "fleets.manifest"
BUILT = REPO / "benchmarks" / "trace_replay" / "fleets.built"
PLAIN = "0024adfda9d7eb4d8a511d559805c43a"
OVER_CAP = "0052de3b018b4e4fd973ab0aa121f43b"
TWO_DAYS = ("2026-06-01", "2026-06-02")
DAY = "2026-06-01T00:00:00Z 86400 -"  # window_start, window_s, horizon_s of the test lines
START_MS = parse_ts_ms("2026-06-01T14:00:00Z")


def tool(name: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", f"benchmarks.trace_replay.{name}", *args],
        cwd=REPO, capture_output=True, text=True, timeout=180,
    )


def sample_lines() -> list[bytes]:
    return [line for line in SAMPLE.read_bytes().splitlines() if line.strip()]


def load_sample() -> dict[str, dict]:
    return {s["session_id"]: s for s in iter_file(SAMPLE)}


def two_day_data(root: Path) -> Path:
    """The sample in the release's layout, with the session PLAIN filed under the next day."""
    late = [line for line in sample_lines() if PLAIN.encode() in line]
    for date, lines in (("2026-06-01", [ln for ln in sample_lines() if ln not in late]), ("2026-06-02", late)):
        path = root / f"date={date}" / "shard-0000.jsonl.gz"
        path.parent.mkdir(parents=True)
        with gzip.open(path, "wb") as fh:
            fh.write(b"\n".join(lines) + b"\n")
    return root


def fits(session: dict, context: int = 28672) -> bool:
    """The test's own rule: every call with a token count fits the limits."""
    for turn in session["turns"]:
        for call in turn["llm_calls"]:
            tok = call.get("tokens") or {}
            prompt, completion = tok.get("prompt") or 0, tok.get("completion") or 0
            if prompt > 0 and (completion > 4096 or prompt + max(completion, 1) > context):
                return False
    return True


class Fleets(unittest.TestCase):
    """Runs the build command on the sample, in a temporary folder."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = two_day_data(self.root / "data")
        self.out = self.root / "out"
        self.out.mkdir()

    def build(self, manifest: str, *more: str, out: Path | None = None) -> subprocess.CompletedProcess:
        path = self.root / "m.manifest"
        path.write_text(manifest, encoding="utf-8")
        return tool("fleets", "--manifest", str(path), "--data", str(self.data), "--out-dir", str(out or self.out), *more)

    def assert_one_line(self, r: subprocess.CompletedProcess, needle: str) -> None:
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertNotIn(self.tmp.name, r.stderr)
        self.assertIn(needle, r.stderr)
        self.assertEqual([p.name for p in self.out.iterdir()], [])  # nothing was built


GOOD = f"""# a comment
T-A 4 60 {DAY} 28672 no 1
T-A 4 60 {DAY} 28672 no 2
T-A,T-C 4 60 {DAY} 28672 no 3

T-B 3 60 {DAY} 28672 yes 1
T-B 3 60 {DAY} 131072 yes 1
"""


class TestBuildFromManifest(Fleets):
    def test_every_line_gives_the_bytes_of_the_converter_on_every_run(self) -> None:
        r = self.build(GOOD)
        self.assertEqual(r.returncode, 0, r.stderr)
        table = [ln.split() for ln in (self.out / "fleets.built").read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
        self.assertEqual(len(table), 5)
        self.assertEqual([row[9] for row in table], [
            "ghcp-n4-s1-0601T0000w86400f60", "ghcp-n4-s2-0601T0000w86400f60", "ghcp-n4-s3-0601T0000w86400f60",
            "ghcp-n3-s1-0601T0000w86400f60-fit", "ghcp-n3-s1-0601T0000w86400f60c128k-fit",
        ])
        for row in table:
            names, n, factor, start, window, horizon, context, fit, seed, wid, sha = row[:11]
            data = (self.out / f"{wid}.json").read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha)
            check_fleet(json.loads(data))
            # The same options through convert.py give the same bytes.
            one = self.root / "one.json"
            args = ["--data", str(self.data), "--window-start", start, "--window-s", window, "--n", n, "--seed", seed,
                    "--idle-compression", factor, "--max-context-tokens", context, "--out", str(one)]
            c = tool("convert", *args, *(["--fit"] if fit == "yes" else []))
            self.assertEqual(c.returncode, 0, c.stderr)
            self.assertEqual(one.read_bytes(), data)
            self.assertEqual(json.loads(c.stdout)["workload_id"], wid)
        # A second run, with another hash seed, into another folder: the same table, and --verify passes.
        again = self.root / "again"
        again.mkdir()
        r = self.build(GOOD, "--verify", str(self.out / "fleets.built"), out=again)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((again / "fleets.built").read_bytes(), (self.out / "fleets.built").read_bytes())
        # A table with another checksum is reported with exit code 1.
        wrong = self.root / "wrong.built"
        wrong.write_text((self.out / "fleets.built").read_text(encoding="utf-8").replace(table[0][10], "0" * 64), encoding="utf-8")
        r = self.build(GOOD, "--verify", str(wrong), out=again)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("1 line(s) differ", r.stderr)

    def test_fit_lines_have_no_capped_call(self) -> None:
        self.assertEqual(self.build(GOOD).returncode, 0)
        sample = load_sample()
        for wid, context in (("ghcp-n3-s1-0601T0000w86400f60-fit", 28672), ("ghcp-n3-s1-0601T0000w86400f60c128k-fit", 131072)):
            fleet = json.loads((self.out / f"{wid}.json").read_text(encoding="utf-8"))
            self.assertEqual(fleet["scaling"]["capped_calls"], 0)
            self.assertEqual(fleet["scaling"]["max_context_tokens"], context)
            self.assertIn("; sessions=fit", fleet["source"]["name"])
            for agent in fleet["agents"]:
                self.assertTrue(fits(sample[agent["session_ref"]], context), agent["session_ref"])
        capped = json.loads((self.out / "ghcp-n4-s1-0601T0000w86400f60.json").read_text(encoding="utf-8"))
        self.assertNotIn("sessions=fit", capped["source"]["name"])

    def test_pools_table_counts_what_two_draws_share(self) -> None:
        self.assertEqual(self.build(GOOD).returncode, 0)
        refs = []
        for seed in (1, 2, 3):
            fleet = json.loads((self.out / f"ghcp-n4-s{seed}-0601T0000w86400f60.json").read_text(encoding="utf-8"))
            refs.append({a["session_ref"] for a in fleet["agents"]})
        shared = [len(a & b) for a, b in itertools.combinations(refs, 2)]
        rows = [ln for ln in (self.out / "fleets.pools").read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
        self.assertEqual(len(rows), 3)  # three groups of lines that differ only in the seed
        usable = sum(1 for s in load_sample().values() if any(
            (c.get("tokens") or {}).get("prompt") for t in s["turns"] for c in t["llm_calls"])) - 1  # one has a bad duration
        self.assertEqual(usable, 11)
        # The last column: what the three draws are worth in separate fleets, k / (1 + (k - 1) x share).
        worth = 3 / (1 + 2 * (sum(shared) / 3 / 4))
        want = (f"4 60 2026-06-01T00:00:00Z 86400 - 28672 no | 3 {usable} {usable / 4:.2f} {min(shared)} "
                f"{sum(shared) / 3:.1f} {max(shared)} {sum(shared) / 3 / 4:.3f} {len(set().union(*refs))} {worth:.2f}")
        self.assertEqual(rows[0], want)
        # Draws of 4 from a pool of 11 must share sessions: 3 x 4 is more than 11.
        self.assertGreater(sum(shared), 0)

    def test_out_folder_must_exist_and_be_outside_the_repository(self) -> None:
        r = self.build(GOOD, out=REPO / "results")
        self.assertEqual(r.returncode, 2)
        self.assertIn("inside the repository", r.stderr)
        r = self.build(GOOD, out=self.root / "no-such-folder")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--out-dir: the folder 'no-such-folder' does not exist", r.stderr)
        tracked = subprocess.run(["git", "ls-files", "benchmarks/trace_replay", "results"], cwd=REPO,
                                 capture_output=True, text=True).stdout.split()
        self.assertEqual([p for p in tracked if re.search(r"ghcp-n\d+-s\d+", p)], [])  # no built file is tracked


class TestManifestErrors(Fleets):
    """Each bad line is one line of error that names the manifest line, and nothing is built."""

    def test_nearby_inputs(self) -> None:
        line = f"T-A 4 60 {DAY} 28672 no 1"
        cases = {
            "a seed twice": (line + "\n" + line, "manifest line 2: gives the id ghcp-n4-s1-0601T0000w86400f60 of line 1"),
            "two lines that give one id": (line + "\n" + line.replace("T-A", "T-Z"), "manifest line 2: gives the id"),
            "an idle factor of 0": (line.replace(" 60 ", " 0 "), "manifest line 1: idle_compression must be a finite number above 0"),
            "an idle factor that is not finite": (line.replace(" 60 ", " inf "), "manifest line 1: idle_factor must be a finite number"),
            "a window with fewer sessions than the fleet size": (
                line.replace("T-A 4 ", "T-A 12 "), "manifest line 1: asks for 12 sessions, and its window holds 11 usable sessions"),
            "a fit line with fewer sessions that fit": (
                line.replace("T-A 4 ", "T-A 11 ").replace(" no ", " yes "), "manifest line 1: asks for 11 sessions, and its window holds"),
            "a context limit below the smallest prompt, with fit": (
                line.replace("28672 no", "4200 yes"), "manifest line 1: asks for 4 sessions, and its window holds 0 sessions that fit"),
            "a context limit below the output limit": (line.replace("28672", "100"), "manifest line 1: max_output_tokens must be"),
            "eight fields": (line.rsplit(" ", 1)[0], "manifest line 1: needs 9 fields"),
            "a size of 0": (line.replace("T-A 4 ", "T-A 0 "), "manifest line 1: n must be 1 to 4095"),
            "a size above the phase table": (line.replace("T-A 4 ", "T-A 5000 "), "manifest line 1: n must be 1 to 4095"),
            "a seed below 0": (line[:-1] + "-1", "manifest line 1: seed must be 0 or more"),
            "a window of 0": (line.replace(" 86400 ", " 0 "), "manifest line 1: window_s must be above 0"),
            "a horizon of 0": (line.replace(" - ", " 0 "), "manifest line 1: horizon_ms must be a finite number above 0"),
            "a date that is not real": (line.replace("2026-06-01T", "2026-06-31T"), "manifest line 1: window_start: timestamp not understood"),
            "fit that is not yes or no": (line.replace(" no ", " maybe "), "manifest line 1: fit must be yes or no"),
            "a size that is text": (line.replace("T-A 4 ", "T-A four "), "manifest line 1: n 'four' is not an integer"),
            "an id over 48 characters": (
                "T-A 4 60 2026-06-01T00:00:00Z 86400.1 99999.5 131071 yes 123456789", "does not match the contract's pattern"),
            "no line": ("# only a comment\n", "the manifest names no fleet file"),
        }
        for name, (manifest, needle) in cases.items():
            with self.subTest(name):
                self.assert_one_line(self.build(manifest + "\n"), needle)

    def test_too_few_sessions_is_found_before_any_shard_is_read(self) -> None:
        line = f"T-A 4 60 {DAY} 28672 no 1\n"
        self.assertEqual(self.build(line, "--check-only").returncode, 0)  # this run makes the index
        self.assertTrue((self.data / "sessions.index.tsv").is_file())
        # Each shard now holds bytes that cannot be read, of the same length.
        for shard in self.data.glob("date=*/shard-*.jsonl.gz"):
            shard.write_bytes(b"\x00" * shard.stat().st_size)
        self.assert_one_line(self.build(line.replace("T-A 4 ", "T-A 12 ")), "asks for 12 sessions, and its window holds 11")
        # A good line does read the shards, and so it stops on them.
        r = self.build(line)
        self.assertEqual(r.returncode, 2)
        self.assertIn("shard-0000.jsonl.gz", r.stderr)


class TestTrackedManifest(unittest.TestCase):
    def test_manifest_parses_and_matches_the_tracked_table(self) -> None:
        lines = parse_manifest(MANIFEST.read_text(encoding="utf-8"), TWO_DAYS)
        table = [ln.split() for ln in BUILT.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
        self.assertEqual(len(lines), len(table))
        ids = set()
        for line, row in zip(lines, table):
            self.assertEqual(" ".join(row[:9]), line.text)
            wid = default_workload_id(line.n, line.seed, line.window_start_ms, line.window_ms, line.params(TWO_DAYS))
            self.assertEqual(row[9], wid)
            self.assertRegex(row[10], "^[0-9a-f]{64}$")
            self.assertRegex(wid, rf"^ghcp-n{line.n}-s{line.seed}-")
            ids.add(wid)
            if line.fit:
                self.assertEqual(row[12], "0", f"{wid}: a fit file has 0 capped calls")
        self.assertEqual(len(ids), len(lines))
        # Every experiment has its seeds from 42 up, with no gap.
        seeds: dict[tuple, list[int]] = {}
        for line in lines:
            seeds.setdefault(line.group_key(), []).append(line.seed)
        for group in seeds.values():
            self.assertEqual(group, list(range(42, 42 + len(group))))

    def test_a_manifest_error_names_its_line(self) -> None:
        with self.assertRaisesRegex(ManifestError, "manifest line 3: needs 9 fields"):
            parse_manifest("# c\n\nT-A 4 60\n", TWO_DAYS)


class TestWorkloadIds(unittest.TestCase):
    """Two files that differ in content never share an id."""

    def test_every_option_that_changes_the_content_changes_the_id(self) -> None:
        base = dict(idle_compression=60.0, horizon_ms=600_000.0, dates=TWO_DAYS)
        variants = {
            "default": {},
            "context 131072": {"max_context_tokens": 131072},
            "context 30000": {"max_context_tokens": 30000},
            "fit": {"fit": True},
            "fit, context 131072": {"fit": True, "max_context_tokens": 131072},
            "scale": {"prompt_rule": "scale"},
            "tools only sleep": {"tool_ops": "sleep"},
            "another floor": {"real_op_floor_ms": 1000.0},
            "another memory size": {"target_rss_mb": 200.0},
            "another output limit": {"max_output_tokens": 2048},
            "one day read": {"dates": ("2026-06-01",)},
            "three days read": {"dates": ("2026-06-01", "2026-06-02", "2026-06-03")},
            "tools only sleep, another memory size": {"tool_ops": "sleep", "target_rss_mb": 200.0},
        }
        ids = {name: default_workload_id(48, 42, START_MS, 120_000.0, ReplayParams(**{**base, **change}))
               for name, change in variants.items()}
        self.assertEqual(len(set(ids.values())), len(variants), ids)
        self.assertEqual(ids["default"], "ghcp-n48-s42-0601T1400w120f60h600")  # the id of the first files stays
        self.assertEqual(ids["context 131072"], "ghcp-n48-s42-0601T1400w120f60h600c128k")
        self.assertEqual(ids["context 30000"], "ghcp-n48-s42-0601T1400w120f60h600c30000")
        self.assertEqual(ids["fit, context 131072"], "ghcp-n48-s42-0601T1400w120f60h600c128k-fit")
        self.assertRegex(ids["another memory size"], r"^ghcp-n48-s42-0601T1400w120f60h600-x[0-9a-f]{6}$")
        for name, wid in ids.items():
            with self.subTest(name):
                self.assertRegex(wid, r"^ghcp-n48-s42-[A-Za-z0-9_.]")  # `-n<N>-s<seed>` is first, as it was
                # No later part looks like `-n<digits>` or `-s<digits>`, which the analysis removes.
                self.assertIsNone(re.search(r"-[ns]\d", wid[len("ghcp-n48-s42"):]))
                self.assertLessEqual(len(wid), 48)
        # Files from `--sessions` name no days, and keep the id that they had.
        self.assertEqual(default_workload_id(8, 7, 0.0, 86_400_000.0, ReplayParams(idle_compression=60.0)),
                         json.loads(GOLDEN.read_text(encoding="utf-8"))["workload_id"])

    def test_two_runs_that_differ_in_one_rare_option_give_two_ids_and_say_why(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            made = []
            for extra in ([], ["--target-rss-mb", "200"], ["--tool-ops", "sleep"]):
                out = Path(tmp) / f"f{len(made)}.json"
                r = tool("convert", "--sessions", str(SAMPLE), "--window-start", "2026-06-01T00:00:00Z", "--window-s", "86400",
                         "--n", "8", "--seed", "7", "--idle-compression", "60", *extra, "--out", str(out))
                self.assertEqual(r.returncode, 0, r.stderr)
                made.append(json.loads(out.read_text(encoding="utf-8")))
        self.assertEqual(len({f["workload_id"] for f in made}), 3)
        self.assertEqual(made[1]["agents"][0]["target_rss_mb"], 200.0)
        self.assertIn("tool_ops=sleep", made[2]["source"]["name"])

    def test_named_sessions_are_part_of_the_id(self) -> None:
        start = ["--window-start", "2026-06-01T00:00:00Z"]
        with tempfile.TemporaryDirectory() as tmp:
            ids = []
            for names in (f"{PLAIN},{OVER_CAP}", f"{OVER_CAP},{PLAIN}", f"{PLAIN},02d98c0bcc08cbf2da4b4c79f3f7fed1"):
                out = Path(tmp) / "x.json"
                r = tool("convert", "--sessions", str(SAMPLE), "--session-ids", names, *start, "--out", str(out))
                self.assertEqual(r.returncode, 0, r.stderr)
                ids.append(json.loads(out.read_text(encoding="utf-8"))["workload_id"])
        self.assertEqual(ids[0], ids[1])  # the same two sessions in another order
        self.assertNotEqual(ids[0], ids[2])  # two files of two sessions with one window start
        self.assertRegex(ids[0], r"^ghcp-n2-s42-0601T0000f1-x[0-9a-f]{6}$")


class TestFit(unittest.TestCase):
    def test_named_session_that_does_not_fit_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "x.json"
            r = tool("convert", "--sessions", str(SAMPLE), "--session-ids", f"{PLAIN},{OVER_CAP}", "--fit", "--out", str(out))
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn(f"--fit: 1 named session(s) do not fit the limits, for example {OVER_CAP}", r.stderr)
            self.assertFalse(out.exists())
            r = tool("convert", "--sessions", str(SAMPLE), "--session-ids", PLAIN, "--fit", "--out", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["scaling"]["capped_calls"], 0)

    def test_the_fit_rule_is_about_the_whole_session_also_past_the_horizon(self) -> None:
        from benchmarks.trace_replay.convert import session_start_ms, window_candidates

        sample = load_sample()
        self.assertFalse(fits(sample[OVER_CAP]))
        self.assertTrue(fits(sample[PLAIN]))
        # A session with a call that needs a cut: with a horizon that leaves
        # only its first call, the file would hold no capped call of it. It
        # is still not a candidate, because the rule reads the whole session.
        big = sample["01c58be92a0cb2cffbdb1fdedda60dca"]  # 9 calls, 6 of them over a limit
        start = session_start_ms(big)
        for horizon in (None, 1.0):
            with self.subTest(horizon=horizon):
                taken = window_candidates([big], start, 1000.0, ReplayParams(horizon_ms=horizon))
                fit = window_candidates([big], start, 1000.0, ReplayParams(horizon_ms=horizon, fit=True))
                self.assertEqual((len(taken), len(fit)), (1, 0))
        self.assertEqual(len(window_candidates([sample[PLAIN]], session_start_ms(sample[PLAIN]), 1000.0,
                                               ReplayParams(fit=True))), 1)


class TestCallTimes(unittest.TestCase):
    """`llm_ms`: the trace's time of the call. `llm_ttft_ms`: the trace holds no such time."""

    def test_every_call_has_the_trace_time_and_no_first_token_time(self) -> None:
        sample = load_sample()
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        n = 0
        for agent in golden["agents"]:
            trace = sorted(
                ((parse_ts_ms(c["timestamp"]) - c["duration_ms"], c["duration_ms"])
                 for t in sample[agent["session_ref"]]["turns"] for c in t["llm_calls"] if (c.get("tokens") or {}).get("prompt")),
            )
            self.assertEqual([c["llm_ms"] for c in agent["calls"]], [round(ms, 6) for _, ms in trace])
            for call in agent["calls"]:
                self.assertNotIn("llm_ttft_ms", call)
                n += 1
        self.assertEqual(n, 59)
        # The trace's records have no field for a time to the first token.
        keys = {k for s in sample.values() for t in s["turns"] for c in t["llm_calls"] for k in c}
        self.assertEqual(keys, {"message_id", "timestamp", "duration_ms", "initiator_type", "model", "result", "status_code", "tokens"})

    def test_call_times_are_not_scaled_by_the_idle_factor_or_cut_by_the_horizon(self) -> None:
        session = load_sample()[PLAIN]
        plain = session_to_agent(session, ReplayParams())[0]["calls"]
        fast = session_to_agent(session, ReplayParams(idle_compression=60.0))[0]["calls"]
        cut = session_to_agent(session, ReplayParams(horizon_ms=100_000.0))[0]["calls"]
        self.assertEqual([c["llm_ms"] for c in fast], [c["llm_ms"] for c in plain])
        self.assertEqual([c["llm_ms"] for c in cut], [c["llm_ms"] for c in plain][: len(cut)])
        self.assertNotEqual([c["gap_ms"] for c in fast], [c["gap_ms"] for c in plain])

    def test_checker_holds_the_two_keys_to_their_rules(self) -> None:
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        first = lambda f: f["agents"][0]["calls"][0]  # noqa: E731
        bad = {
            "below 0": {"llm_ms": -1.0}, "NaN": {"llm_ms": float("nan")}, "infinity": {"llm_ms": float("inf")},
            "text": {"llm_ms": "1000"}, "true": {"llm_ms": True}, "seven decimal places": {"llm_ms": 1.2345678},
            "first token above the call": {"llm_ms": 10.0, "llm_ttft_ms": 10.5},
            "first token below 0": {"llm_ms": 10.0, "llm_ttft_ms": -0.5},
            "first token with seven decimal places": {"llm_ms": 10.0, "llm_ttft_ms": 0.1234567},
            "an unknown key": {"llm_ms": 10.0, "llm_first_ms": 1.0},
        }
        for name, change in bad.items():
            with self.subTest(name):
                fleet = copy.deepcopy(golden)
                first(fleet).update(change)
                with self.assertRaises(FleetError):
                    check_fleet(fleet)
        alone = copy.deepcopy(golden)
        del first(alone)["llm_ms"]
        first(alone)["llm_ttft_ms"] = 1.0
        with self.assertRaises(FleetError):  # a first-token time needs the call's time
            check_fleet(alone)
        for good in ({"llm_ms": 0}, {"llm_ms": 12.123456}, {"llm_ms": 10.0, "llm_ttft_ms": 10.0}, {"llm_ms": 10, "llm_ttft_ms": 0}):
            fleet = copy.deepcopy(golden)
            first(fleet).update(good)
            check_fleet(fleet)
        # A file without the keys stays valid: the synthetic fleet has none.
        synthetic = build_synthetic_fleet(8, 42)
        self.assertFalse(any("llm_ms" in c for a in synthetic["agents"] for c in a["calls"]))
        check_fleet(synthetic)


def mini_fleet() -> dict:
    """Two agents by hand. Active: A in [0, 1000], [2000, 2500] (tool), [2500, 3000]; B in [500, 1500]."""
    def call(gap: float, tool_ms: float | None, llm_ms: float, cached: int = 0) -> dict:
        return {"initiator": "user", "gap_ms": gap, "gap_after_tool_ms": 0.0, "prompt_tokens": 100, "cached_tokens": cached,
                "output_tokens": 10, "llm_ms": llm_ms,
                "tool": None if tool_ms is None else {"name": "t", "op": "sleep", "ms": tool_ms, "n_calls": 1}}

    def agent(k: int, arrival: float, calls: list[dict]) -> dict:
        return {"agent_id": f"a{k}", "numeric_id": k, "tier": "simple", "session_ref": "", "prompt_content": "filler",
                "repo_idx": 0, "target_rss_mb": 185.0, "arrival_ms": arrival, "calls": calls,
                "end": {"tool": None, "gap_ms": 0.0}}

    fleet = {
        "schema": "copack-fleet/1", "workload_id": "mini-n2-s0", "seed": 0,
        "source": {"kind": "synthetic", "name": "two agents by hand", "licence": "Apache-2.0"},
        "scaling": {"max_context_tokens": 28672, "chars_per_token": 4.0, "prompt_rule": "none", "idle_compression": 1.0,
                    "capped_calls": 0, "cached_clamped_calls": 0},
        "agents": [agent(1, 0.0, [call(0.0, None, 1000.0), call(1000.0, 500.0, 500.0, 100)]),
                   agent(2, 500.0, [call(0.0, None, 1000.0)])],
    }
    check_fleet(fleet)
    return fleet


class TestActiveCount(unittest.TestCase):
    def test_curve_of_two_agents_by_hand(self) -> None:
        # Counts over time: 1 in [0, 500), 2 in [500, 1000), 1 in [1000, 1500), 0 in [1500, 2000), 1 in [2000, 3000).
        curve = active_curve(mini_fleet(), levels=(0, 1, 2))
        self.assertEqual((curve["agents"], curve["span_s"], curve["max"]), (2, 3.0, 2))
        self.assertEqual(curve["mean"], 1.0)  # (500 + 2 x 500 + 500 + 0 + 1000) / 3000
        self.assertEqual((curve["p50"], curve["p90"], curve["p99"]), (1, 2, 2))
        self.assertEqual(curve["share_of_time_above"], {"0": 0.8333, "1": 0.1667, "2": 0.0})
        self.assertEqual((curve["steps_cut_at_the_end"], curve["calls_without_llm_ms"]), (0, 0))
        # Cut at 1 s: A is active all the time, B for the second half, and B's call is cut.
        cut = active_curve(mini_fleet(), levels=(1,), until_ms=1000.0)
        self.assertEqual((cut["span_s"], cut["max"], cut["mean"], cut["steps_cut_at_the_end"]), (1.0, 2, 1.5, 1))
        self.assertEqual(cut["share_of_time_above"], {"1": 0.5})

    def test_file_with_a_horizon_is_cut_there_and_a_file_without_call_times_needs_one(self) -> None:
        fleet = mini_fleet()
        fleet["source"]["name"] += "; horizon_s=2; other=1"
        self.assertEqual(active_curve(fleet)["span_s"], 2.0)
        self.assertEqual(active_curve(fleet)["mean"], 1.0)  # (500 + 2 x 500 + 500 + 0) / 2000
        synthetic = build_synthetic_fleet(8, 42)
        with self.assertRaisesRegex(ValueError, "give --llm-ms"):
            active_curve(synthetic)
        curve = active_curve(synthetic, llm_ms=5000.0, real_op_ms=2000.0)
        self.assertLessEqual(curve["max"], 8)
        self.assertEqual(curve["calls_without_llm_ms"], sum(len(a["calls"]) for a in synthetic["agents"]))

    def test_command_prints_strict_json_and_ends_bad_input_in_one_line(self) -> None:
        r = tool("active", str(GOLDEN), "--levels", "1,2")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual((len(out), out[0]["agents"], sorted(out[0]["share_of_time_above"])), (1, 8, ["1", "2"]))
        self.assertLessEqual(out[0]["max"], 8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.json"
            self.assertEqual(tool("synthetic", "--n", "8", "--out", str(path)).returncode, 0)
            for args in ([str(path)], [str(GOLDEN), "--llm-ms", "nan"], [str(GOLDEN), "--levels", "a"], [str(Path(tmp) / "gone.json")]):
                r = tool("active", *args)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertNotIn(tmp, r.stderr)


if __name__ == "__main__":
    unittest.main()
