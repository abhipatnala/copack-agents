"""Fleet files of the eight-server experiment (C8), and the token unit of every fleet file.

The tracked tables of C8, the manifest words `cpt=`, `apart=` and `short`,
the check that the C8 files share no session with another draw, and the
token unit (characters of filler text for one token of the file).

No test here makes a network call. The builds run on the real sample
records of tests/data/workload/sessions-sample.jsonl, in temporary folders.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from benchmarks.trace_replay.convert import ReplayParams, default_workload_id
from benchmarks.trace_replay.fleet_apart import main as apart_main
from benchmarks.trace_replay.fleet_check import WORKLOAD_RE
from benchmarks.trace_replay.fleets import ManifestError, parse_manifest
from benchmarks.trace_replay.trace_io import parse_ts_ms
from test_workload_fleets import DAY, TWO_DAYS, two_day_data

REPO = Path(__file__).resolve().parent.parent
TR = REPO / "benchmarks" / "trace_replay"
C_MANIFEST, C_BUILT, C_RETURNS = TR / "fleets_c8.manifest", TR / "fleets_c8.built", TR / "fleets_c8.returns"
C_LINE = "C8 384 1 2026-06-02T14:00:00Z 10800 1200 28672 no 2001 mark sched least=1200 pack=300"


def tool(name: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", f"benchmarks.trace_replay.{name}", *args],
                          cwd=REPO, capture_output=True, text=True, timeout=180)


def rows(path: Path) -> list[list[str]]:
    return [ln.split() for ln in path.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]


class TestTrackedC8(unittest.TestCase):
    """The checks of TestTrackedManifest (test_workload_fleets), for the tables and the seeds of C8."""

    def test_manifest_parses_and_matches_the_tracked_tables(self) -> None:
        lines = parse_manifest(C_MANIFEST.read_text(encoding="utf-8"), TWO_DAYS)
        table, returns = rows(C_BUILT), rows(C_RETURNS)
        self.assertEqual(len(lines), len(table))
        self.assertEqual(len(lines), len(returns))
        ids = set()
        for line, row, ret in zip(lines, table, returns):
            self.assertEqual(len(row), 19)
            self.assertEqual(" ".join(row[:9]), line.text)
            wid = default_workload_id(line.n, line.seed, line.window_start_ms, line.window_ms, line.params(TWO_DAYS))
            self.assertEqual(row[9], wid)
            self.assertRegex(row[10], "^[0-9a-f]{64}$")
            self.assertRegex(wid, rf"^ghcp-n{line.n}-s{line.seed}-0602T1[47]00h1200t1\.52q[0-9a-f]{{5}}-mark$")
            self.assertTrue(WORKLOAD_RE.fullmatch(wid))
            self.assertEqual(ret[:10], row[:10])
            ids.add(wid)
        self.assertEqual(len(ids), len(lines))
        # The seeds: 2001 and 2002 for the two launches, 2003 for a replacement launch, 2000 for the smoke's two files.
        # The first five lines are for 48 sessions a server, the last five for 24.
        self.assertEqual([(ln.experiments, ln.n, ln.seed) for ln in lines], [
            ("C8", 384, 2001), ("C8", 384, 2002), ("C8", 384, 2003), ("C8-smoke", 384, 2000), ("C8-probe", 336, 2000),
            ("C8", 192, 2001), ("C8", 192, 2002), ("C8", 192, 2003), ("C8-smoke", 192, 2000), ("C8-probe", 168, 2000)])

    def test_the_lines_for_24_sessions_a_server(self) -> None:
        lines = parse_manifest(C_MANIFEST.read_text(encoding="utf-8"), TWO_DAYS)
        table = rows(C_BUILT)
        full, cut = lines[:5], lines[5:]
        for big, small, row in zip(full, cut, table[5:]):
            with self.subTest(line=small.text):
                # The same experiment and seed, half the sessions: eight groups of 24, seven in the probe's file.
                self.assertEqual((small.experiments, small.seed, small.n * 2), (big.experiments, big.seed, big.n))
                self.assertEqual((small.n % 24, small.n // 24), (0, 7 if small.experiments == "C8-probe" else 8))
                self.assertEqual(int(row[11]) > 0 and int(row[12]) <= int(row[11]), True)  # calls, capped calls
        # The three C8 files draw in the group of the first five files, after them: they share no session
        # with any file of the first window. Every word but the size is that of the launch's line.
        for big, small in zip(full[:3], cut[:3]):
            self.assertEqual(replace(small, number=big.number, text=big.text, n=big.n, apart_after=big.apart_after), big)
        self.assertEqual([ln.apart_after for ln in cut[:3]], [
            "C:384/2001,384/2002,384/2003,384/2000,336/2000",
            "C:384/2001,384/2002,384/2003,384/2000,336/2000,192/2001",
            "C:384/2001,384/2002,384/2003,384/2000,336/2000,192/2001,192/2002"])
        # The window's pool cannot hold all ten files: after the eight files of the group it has fewer
        # sessions left than the smoke's file of 192 needs.
        pool = int(table[0][13])
        in_group = sum(ln.n for ln in lines if ln.apart == "C")
        self.assertEqual((pool, in_group, pool - in_group), (2574, 2448, 126))
        self.assertLess(pool - in_group, cut[3].n)
        # So the smoke's two files draw from the next three hours, in a group of their own. Only the
        # size, the window and the group differ from the smoke's lines of 384 and 336 sessions.
        day = parse_ts_ms("2026-06-02T00:00:00Z")
        for big, small, row in zip(full[3:], cut[3:], table[8:]):
            with self.subTest(line=small.text):
                self.assertEqual((big.window_start_ms - day, small.window_start_ms - day), (14 * 3_600_000.0, 17 * 3_600_000.0))
                self.assertEqual((big.window_ms, small.window_ms), (10_800_000.0, 10_800_000.0))
                self.assertEqual(replace(small, number=big.number, text=big.text, n=big.n, apart=big.apart,
                                         apart_after=big.apart_after, window_start_ms=big.window_start_ms), big)
                self.assertEqual(row[13], "1758")  # the next window's pool
        self.assertEqual([(ln.apart, ln.apart_after) for ln in cut[3:]],
                         [("C-smoke24", "C-smoke24:"), ("C-smoke24", "C-smoke24:192/2000")])
        self.assertEqual(sum(ln.n for ln in cut[3:]), 360)

    def test_every_line_has_the_pool_and_the_rules_of_the_experiment(self) -> None:
        for number, line in enumerate(parse_manifest(C_MANIFEST.read_text(encoding="utf-8"), TWO_DAYS)):
            with self.subTest(line=line.text):
                # The pool: 14:00 to 17:00. The smoke's two files for 24 sessions a server: 17:00 to 20:00.
                start, group = ("2026-06-02T14:00:00Z", "C") if number < 8 else ("2026-06-02T17:00:00Z", "C-smoke24")
                self.assertEqual(line.text.split()[3:5], [start, "10800"])
                self.assertEqual((line.idle_factor, line.horizon_ms, line.context, line.fit), (1.0, 1_200_000.0, 28672, False))
                self.assertEqual((line.least_ms, line.pack_ms, line.sched, line.mark), (1_200_000.0, 300_000.0, True, True))
                self.assertEqual((line.burst, line.quiet_ms, line.guest, line.draw_horizon_ms, line.first_calls),
                                 (None, None, None, None, None))
                self.assertEqual((line.cpt, line.apart, line.short), (1.52, group, True))
                self.assertEqual(line.params(TWO_DAYS).chars_per_token, 1.52)

    def test_no_c8_line_is_in_the_first_tables(self) -> None:
        for name in ("fleets.manifest", "fleets.built", "fleets.returns"):
            self.assertNotIn("C8", {r[0] for r in rows(TR / name)}, name)


class TestWords(unittest.TestCase):
    def parse(self, text: str, cpt: float | None = None):
        return parse_manifest(text, TWO_DAYS, cpt)

    def test_cpt_at_four_keeps_the_id_and_another_value_changes_it(self) -> None:
        plain, four, other = (self.parse(C_LINE + " short" + w)[0] for w in ("", " cpt=4", " cpt=4.5"))
        wid = [default_workload_id(x.n, x.seed, x.window_start_ms, x.window_ms, x.params(TWO_DAYS))
               for x in (plain, four, other)]
        self.assertEqual(wid[0], wid[1])
        self.assertNotEqual(wid[0], wid[2])
        self.assertEqual(other.params(TWO_DAYS).chars_per_token, 4.5)

    def test_chars_per_token_replaces_cpt_and_needs_the_word(self) -> None:
        line = self.parse(C_LINE + " cpt=4 short", 4.25)[0]
        self.assertEqual(line.cpt, 4.25)
        at4 = self.parse(C_LINE + " cpt=4 short")[0]
        ids = {default_workload_id(x.n, x.seed, x.window_start_ms, x.window_ms, x.params(TWO_DAYS)) for x in (line, at4)}
        self.assertEqual(len(ids), 2)
        with self.assertRaisesRegex(ManifestError, "no line of the manifest has the word cpt="):
            self.parse(C_LINE + " short", 4.25)
        for bad in (0.0, -1.0, float("nan")):
            with self.assertRaisesRegex(ManifestError, "--chars-per-token must be"):
                self.parse(C_LINE + " cpt=4", bad)

    def test_the_long_id_is_refused_and_short_gives_one_of_48_or_fewer(self) -> None:
        with self.assertRaisesRegex(ManifestError, "does not match the contract's pattern"):
            self.parse(C_LINE)
        line = self.parse(C_LINE + " short")[0]
        wid = default_workload_id(line.n, line.seed, line.window_start_ms, line.window_ms, line.params(TWO_DAYS))
        self.assertRegex(wid, r"^ghcp-n384-s2001-0602T1400h1200q[0-9a-f]{5}-mark$")
        unit = self.parse(C_LINE + " short cpt=1.52")[0]
        wid = default_workload_id(unit.n, unit.seed, unit.window_start_ms, unit.window_ms, unit.params(TWO_DAYS))
        self.assertRegex(wid, r"^ghcp-n384-s2001-0602T1400h1200t1\.52q[0-9a-f]{5}-mark$")

    def test_apart_puts_the_earlier_draws_into_the_id(self) -> None:
        text = "\n".join(f"{C_LINE[:-len('2001 mark sched least=1200 pack=300')]}{s} mark sched least=1200 pack=300 "
                         f"apart=C short" for s in (2001, 2002))
        first, second = self.parse(text)
        self.assertEqual((first.apart_after, second.apart_after), ("C:", "C:384/2001"))
        alone = self.parse(text.splitlines()[1].replace(" apart=C", ""))[0]
        ids = {default_workload_id(x.n, x.seed, x.window_start_ms, x.window_ms, x.params(TWO_DAYS))
               for x in (second, alone)}
        self.assertEqual(len(ids), 2)

    def test_refusals(self) -> None:
        cases = {
            C_LINE + " short cpt=0": "cpt must be above 0",
            C_LINE + " short cpt=x": "is not a number",
            C_LINE + " short apart=a/b": "apart must be a name",
            C_LINE + " short short": "needs 9 fields",
            C_LINE + " short apart=C\n" + C_LINE.replace(" 2001 ", " 2002 ").replace("10800", "7200") + " short apart=C":
                "apart=C needs the pool of line 1",
        }
        for text, needle in cases.items():
            with self.subTest(text=text), self.assertRaisesRegex(ManifestError, needle):
                self.parse(text)


class SampleBuild(unittest.TestCase):
    """Runs the build command on the sample records, in a temporary folder."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = two_day_data(self.root / "data")

    def build(self, manifest: str, out: Path, *more: str) -> subprocess.CompletedProcess:
        out.mkdir()
        path = self.root / "m.manifest"
        path.write_text(manifest, encoding="utf-8")
        return tool("fleets", "--manifest", str(path), "--data", str(self.data), "--out-dir", str(out), *more)


class TestApartBuild(SampleBuild):
    """The build of an `apart=` group on the sample records."""

    def test_the_files_of_a_group_share_no_session_and_the_id_check_says_so(self) -> None:
        text = "".join(f"T-G 3 60 {DAY} 28672 no {s} apart=G cpt=4\n" for s in (1, 2, 3))
        out = self.root / "out"
        r = self.build(text, out)
        self.assertEqual(r.returncode, 0, r.stderr)
        table = rows(out / "fleets.built")
        files = [out / f"{row[9]}.json" for row in table]
        refs = [{a["session_ref"] for a in json.loads(p.read_bytes())["agents"]} for p in files]
        self.assertEqual(sum(len(x) for x in refs), 9)
        self.assertEqual(len(set().union(*refs)), 9)
        for p, row in zip(files, table):
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), row[10])
            self.assertEqual(json.loads(p.read_bytes())["scaling"]["chars_per_token"], 4.0)
        # The first line draws as a line without the word: the same sessions.
        plain = self.root / "plain"
        self.assertEqual(self.build(f"T-G 3 60 {DAY} 28672 no 1\n", plain).returncode, 0)
        only = json.loads(next(plain.glob("ghcp-*.json")).read_bytes())
        self.assertEqual({a["session_ref"] for a in only["agents"]}, refs[0])
        # A second build gives the same table; --chars-per-token rebuilds every cpt= line with its value.
        again = self.root / "again"
        self.assertEqual(self.build(text, again, "--verify", str(out / "fleets.built")).returncode, 0)
        other = self.root / "other"
        r = self.build(text, other, "--chars-per-token", "4.5")
        self.assertEqual(r.returncode, 0, r.stderr)
        for row_a, row_b in zip(table, rows(other / "fleets.built")):
            self.assertNotEqual(row_a[9], row_b[9])
            fleet = json.loads((other / f"{row_b[9]}.json").read_bytes())
            self.assertEqual(fleet["scaling"]["chars_per_token"], 4.5)
            self.assertEqual({a["session_ref"] for a in fleet["agents"]},
                             {a["session_ref"] for a in json.loads((out / f"{row_a[9]}.json").read_bytes())["agents"]})
        # The id check: the first file holds the sessions of `plain` (exit code 1), the other two do not (0).
        with contextlib.redirect_stdout(io.StringIO()) as text_out:
            self.assertEqual(apart_main(["--files", *map(str, files), "--against", str(plain)]), 1)
            self.assertEqual(apart_main(["--files", *map(str, files[1:]), "--against", str(plain)]), 0)
        self.assertIn("draw, 3 ids, shared 3", text_out.getvalue())

    def test_a_group_that_asks_for_more_than_the_window_holds_stops_before_any_file(self) -> None:
        text = "".join(f"T-G 5 60 {DAY} 28672 no {s} apart=G\n" for s in (1, 2, 3))
        out = self.root / "out"
        r = self.build(text, out, "--check-only")
        self.assertEqual(r.returncode, 2)
        self.assertIn("manifest line 3: the group apart=G asks for 15 sessions up to this line", r.stderr)
        self.assertEqual(list(out.iterdir()), [])


class TestTokenUnit(SampleBuild):
    """A file for a real model server is built with 1.52 characters of filler text for one token of the file."""

    START_MS = parse_ts_ms("2026-06-01T14:00:00Z")

    def test_the_unit_is_in_the_id_in_clear_and_the_analysis_still_reads_the_id(self) -> None:
        base = dict(idle_compression=60.0, horizon_ms=600_000.0)
        ids = {name: default_workload_id(48, 42, self.START_MS, 120_000.0, ReplayParams(**base, **more))
               for name, more in {
                   "four": {}, "unit": {"chars_per_token": 1.52}, "twin": {"chars_per_token": 1.52, "first_calls": 9},
                   "context": {"chars_per_token": 1.52, "max_context_tokens": 131072},
                   "mark": {"chars_per_token": 1.52, "mark_over_horizon": True},
                   "other unit": {"chars_per_token": 1.561}}.items()}
        self.assertEqual(ids, {
            "four": "ghcp-n48-s42-0601T1400w120f60h600",  # 4 characters a token: the id of the first files
            "unit": "ghcp-n48-s42-0601T1400w120f60h600t1.52",
            "twin": "ghcp-n48-s42-0601T1400w120f60h600m9t1.52",
            "context": "ghcp-n48-s42-0601T1400w120f60h600t1.52c128k",
            "mark": "ghcp-n48-s42-0601T1400w120f60h600t1.52-mark",
            "other unit": "ghcp-n48-s42-0601T1400w120f60h600t1.561",
        })
        # The analysis reads the idle factor and a twin's kept calls from the id, with these two patterns.
        self.assertEqual(re.search(r"w\d+f(\d+)h\d+", ids["mark"]).group(1), "60")
        self.assertEqual(re.search(r"w\d+f\d+h\d+m(\d+)(?=-|$|[a-z])", ids["twin"]).group(1), "9")
        # No part of the new id looks like `-n<digits>` or `-s<digits>`, which the analysis removes.
        self.assertIsNone(re.search(r"-[ns]\d", ids["unit"][len("ghcp-n48-s42"):]))

    def test_the_lines_for_a_real_server_have_the_unit_and_the_other_lines_keep_four(self) -> None:
        # The unit is on the lines of returning agents (E1...) and of the eight-server experiment:
        # their runs send sessions to a real model server. Runs were made on the other 99 files,
        # so those lines keep 4 characters a token, and with it their ids and checksums.
        with_unit = 0
        for manifest, built in ((TR / "fleets.manifest", TR / "fleets.built"), (C_MANIFEST, C_BUILT)):
            lines = parse_manifest(manifest.read_text(encoding="utf-8"), TWO_DAYS)
            table = rows(built)
            self.assertEqual(len(lines), len(table))
            for line, row in zip(lines, table):
                with self.subTest(line=line.text):
                    self.assertLessEqual(len(row[9]), 48)
                    if line.experiments.startswith(("E1", "C8")):
                        with_unit += 1
                        self.assertEqual((line.cpt, line.short, line.sched), (1.52, True, True))
                        self.assertIn("t1.52q", row[9])
                        # The id with 4 characters a token is another one, so the two files cannot be taken for each other.
                        four = default_workload_id(line.n, line.seed, line.window_start_ms, line.window_ms,
                                                   ReplayParams(**{**vars(line.params(TWO_DAYS)), "chars_per_token": 4.0,
                                                                   "short_id": False}))
                        self.assertNotIn("t1.52", four)
                        self.assertNotEqual(four, row[9])
                    else:
                        self.assertEqual((line.cpt, line.short, line.sched), (None, False, False))
                        self.assertEqual(line.params(TWO_DAYS).chars_per_token, 4.0)
                        self.assertIsNone(re.search(r"t\d", row[9][len("ghcp-"):].split("T", 1)[1]))
        self.assertEqual(with_unit, 43 + 10)

    def test_the_unit_changes_no_count_of_the_first_table(self) -> None:
        # Every column of fleets.built but the id and the checksum (calls, capped calls, pool, active
        # count, marked calls, calls due after the horizon): as in the table built with 4 characters a token.
        table = rows(TR / "fleets.built")
        self.assertEqual(len(table), 142)
        digest = hashlib.sha256("".join(" ".join(r[:9] + r[11:]) + "\n" for r in table).encode("utf-8")).hexdigest()
        self.assertEqual(digest, "15bcf30a709adb7cd647198fa5639fef0c3ab34db50879edc0f3c39198573efc")

    def test_a_file_with_the_unit_differs_from_the_file_of_four_in_two_values_only(self) -> None:
        line = f"T-U 4 60 {DAY} 28672 no 1"
        four, unit = self.root / "four", self.root / "unit"
        self.assertEqual(self.build(line + "\n", four).returncode, 0)
        r = self.build(line + " cpt=1.52\n", unit)
        self.assertEqual(r.returncode, 0, r.stderr)
        a = json.loads((four / "ghcp-n4-s1-0601T0000w86400f60.json").read_bytes())
        b = json.loads((unit / "ghcp-n4-s1-0601T0000w86400f60t1.52.json").read_bytes())
        self.assertEqual((a["scaling"]["chars_per_token"], b["scaling"]["chars_per_token"]), (4.0, 1.52))
        b["workload_id"], b["scaling"]["chars_per_token"] = a["workload_id"], 4.0
        self.assertEqual(a, b)  # the sessions, the calls, the token counts and every time
        # The replay sends int(prompt_tokens x unit) characters: at most (context limit - output tokens) x unit.
        for agent in a["agents"]:
            for call in agent["calls"]:
                self.assertLessEqual(int(call["prompt_tokens"] * 1.52), (28672 - call["output_tokens"]) * 1.52)
        # The row of the table: the same counts, another id and checksum.
        row_a, row_b = rows(four / "fleets.built")[0], rows(unit / "fleets.built")[0]
        self.assertEqual(row_a[:9] + row_a[11:], row_b[:9] + row_b[11:])
        self.assertNotEqual(row_a[10], row_b[10])


class TestFleetApart(unittest.TestCase):
    """The check that files share no session: exit code 0 when apart, 1 on a shared id, 2 on input it cannot read."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def fleet(self, name: str, ids: list[str], folder: str = "c") -> Path:
        path = self.root / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        fleet = {"schema": "copack-fleet/1", "agents": [{"session_ref": i} for i in ids]}
        path.write_text(json.dumps(fleet), encoding="utf-8")
        return path

    def run_check(self, files: list[Path], against: list[Path]) -> subprocess.CompletedProcess:
        return tool("fleet_apart", "--files", *map(str, files), "--against", *map(str, against))

    def setup_draws(self) -> tuple[list[Path], Path, Path, Path]:
        files = [self.fleet("c1.json", ["a1", "a2"]), self.fleet("c2.json", ["b1", "b2"])]
        folder = self.root / "other"
        self.fleet("x.json", ["x1", "x2"], "other")
        (folder / "manifest.jsonl").write_text(json.dumps({"file": "y.json", "sessions": ["y1"]}) + "\n" +
                                               json.dumps({"note": "no sessions"}) + "\n", encoding="utf-8")
        ids = self.root / "ids.txt"
        ids.write_text("# id part file\nz1\ttune\ttune0.json\nz2\teval\tevalA0.json\n", encoding="utf-8")
        single = self.fleet("w.json", ["w1"], "single")
        return files, folder, ids, single

    def test_apart_exits_0_and_prints_each_draw(self) -> None:
        files, folder, ids, single = self.setup_draws()
        r = self.run_check(files, [folder, ids, single])
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout.splitlines()
        self.assertIn("apart c1.json c2.json: shared 0", out)
        self.assertIn("against other/x.json: draw, 2 ids, shared 0", out)
        self.assertIn("against other/manifest.jsonl:1: draw, 1 ids, shared 0", out)
        sha = hashlib.sha256(ids.read_bytes()).hexdigest()
        self.assertIn(f"against ids.txt: id list, sha256 {sha}, 2 ids, shared 0", out)
        self.assertEqual(out[-1], "RESULT APART files=2 sessions=4 draws=4 failed_checks=0 shared_ids=0")
        self.assertNotIn(self.tmp.name, r.stdout)

    def test_a_shared_id_exits_1_in_every_kind_of_draw(self) -> None:
        for where in ("fleet", "jsonl", "ids", "files"):
            with self.subTest(where=where):
                self.tmp.cleanup()
                self.tmp = tempfile.TemporaryDirectory()
                self.addCleanup(self.tmp.cleanup)
                self.root = Path(self.tmp.name)
                files, folder, ids, single = self.setup_draws()
                if where == "fleet":
                    self.fleet("x.json", ["x1", "a2"], "other")
                    needle = "against other/x.json: draw, 2 ids, shared 1"
                elif where == "jsonl":
                    (folder / "manifest.jsonl").write_text(json.dumps({"sessions": ["b1"]}) + "\n", encoding="utf-8")
                    needle = "against other/manifest.jsonl:1: draw, 1 ids, shared 1"
                elif where == "ids":
                    ids.write_text("a1 tune tune0.json\n", encoding="utf-8")
                    needle = "shared 1"
                else:
                    self.fleet("c2.json", ["b1", "a1"])
                    needle = "apart c1.json c2.json: shared 1"
                r = self.run_check(files, [folder, ids, single])
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn(needle, r.stdout)
                self.assertTrue(r.stdout.splitlines()[-1].startswith("RESULT SHARED "))

    def test_a_session_twice_in_one_file_exits_1(self) -> None:
        files, folder, ids, single = self.setup_draws()
        self.fleet("c1.json", ["a1", "a1"])
        r = self.run_check(files, [ids])
        self.assertEqual(r.returncode, 1)
        self.assertIn("file c1.json: 2 sessions, 1 twice", r.stdout)

    def test_input_it_cannot_read_exits_2_in_one_line(self) -> None:
        files, folder, ids, single = self.setup_draws()
        bad = self.root / "bad.json"
        bad.write_text("{", encoding="utf-8")
        empty = self.root / "empty"
        empty.mkdir()
        for against, needle in ((bad, "bad.json: not a readable JSON file"), (empty, "holds no fleet file"),
                                (self.root / "gone", "no such file or folder"), (files[0], "is one of --files")):
            with self.subTest(needle=needle):
                r = self.run_check(files, [against])
                self.assertEqual(r.returncode, 2)
                self.assertIn(needle, r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertNotIn(self.tmp.name, r.stderr)


if __name__ == "__main__":
    unittest.main()
