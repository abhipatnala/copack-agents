"""Tests for the score of experiment E2: on rows written by hand, and on the runs of the swap pilot."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from analysis import floor_predict as fp
from analysis import floor_score as fs
from analysis.floor_predict import FloorError

RESULTS = Path(fp.__file__).resolve().parent.parent / "results"

# Two predictions by hand, for 1,024 MiB with k = 2 and d = 8.
#   FLOOR: 512 VMs with 4 GiB of swap in use; bands 488.6 to 520, 1.97 to 2.03 MiB, 3.8 to 4.2 GiB
#   FULL:  307.2 VMs with 2 GiB of swap, all in use; band 290 to 324.4, a swap peak of at least 1.98 GiB
FLOOR = {"cell": "F", "counted": "yes", **fp.predict_cell(1024, 8, 2.0, 8.0)}
FULL = {"cell": "W", "counted": "yes", **fp.predict_cell(1024, 2, 2.0, 8.0)}
AT_FLOOR = {"vms": 504.0, "swap_full": False, "k_mb": 2.01, "swap_gib": 3.9375, "swap_peak_gib": 3.96}
AT_FULL = {"vms": 304.0, "swap_full": True, "k_mb": 2.0, "swap_gib": 1.9, "swap_peak_gib": 2.0}


def run_row(cell: str, launch: str = "f1", **change: str) -> dict[str, str]:
    """A run's row in the columns of the pilot's table of cells: a stop at the floor of FLOOR."""
    row = {"launch": launch, "cell": cell, "status": "DONE:OOM (9 kills) at N=513", "samples": "60", "live_vms_at_stop": "504",
           "swap_full_at_stop": "0", "kernel_per_vm_mb": "2.01", "swap_used_mb": "4032.0", "swap_peak_mb": "4055.0"}
    return {**row, **change}


class TestTheMissRule(unittest.TestCase):
    def test_a_hit_in_every_part(self) -> None:
        self.assertEqual(fs.judge(FLOOR, AT_FLOOR), {"count": "hit", "kind": "hit", "k": "hit", "swap": "hit", "verdict": "hit", "why": ""})
        self.assertEqual(fs.judge(FULL, AT_FULL)["verdict"], "hit")

    def test_each_part_can_miss_alone(self) -> None:
        for change, part, words in (({"vms": 488.0}, "count", "the stop of 488 VMs is outside 488.6 to 520"),
                                    ({"vms": 528.0}, "count", "the stop of 528 VMs is outside"),
                                    ({"swap_full": True}, "kind", "swap was full at the stop, and the prediction is floor"),
                                    ({"k_mb": 2.04}, "k", "k of 2.04 MiB is outside 1.97 to 2.03"),
                                    ({"swap_gib": 4.3}, "swap", "swap in use of 4.30 GiB is outside 3.8 to 4.2")):
            got = fs.judge(FLOOR, {**AT_FLOOR, **change})
            self.assertEqual((got["verdict"], got["why"].startswith(words)), ("miss", True), got["why"])
            self.assertEqual([p for p in ("count", "kind", "k", "swap") if got[p] == "miss"], [part])
        both = fs.judge(FLOOR, {**AT_FLOOR, "vms": 400.0, "k_mb": 2.5})
        self.assertEqual((both["count"], both["k"], both["why"].count("; ")), ("miss", "miss", 1))

    def test_the_ends_of_a_band_are_inside(self) -> None:
        for vms in (488.6, 520.0):
            self.assertEqual(fs.judge(FLOOR, {**AT_FLOOR, "vms": vms})["count"], "hit", vms)
        for k in (1.97, 2.03):
            self.assertEqual(fs.judge(FLOOR, {**AT_FLOOR, "k_mb": k})["k"], "hit", k)

    def test_a_swap_full_cell_reads_the_swaps_peak(self) -> None:
        # The last sample before the kill can be a second old: 1.9 GiB in use, and the peak says 2.0. The peak is read.
        self.assertEqual(fs.judge(FULL, AT_FULL)["swap"], "hit")
        low = fs.judge(FULL, {**AT_FULL, "swap_gib": 2.0, "swap_peak_gib": 1.9})
        self.assertEqual((low["swap"], low["why"]), ("miss", "the swap's peak of 1.90 GiB is under 1.98"))
        # A row with no peak is read by the kernel's line on whether swap was full.
        self.assertEqual(fs.judge(FULL, {**AT_FULL, "swap_peak_gib": None})["verdict"], "hit")
        dry = fs.judge(FULL, {**AT_FULL, "swap_peak_gib": None, "swap_full": False})
        self.assertEqual((dry["kind"], dry["swap"]), ("miss", "miss"))
        self.assertIn("the row has no swap peak", dry["why"])
        # Its band has two equal sides: 17.2 VMs above the stop of 307.2 is inside, as 17.2 below is.
        for vms in (290.0, 324.4):
            self.assertEqual(fs.judge(FULL, {**AT_FULL, "vms": vms})["count"], "hit", vms)
        self.assertEqual(fs.judge(FULL, {**AT_FULL, "vms": 325.0})["count"], "miss")

    def test_what_a_row_says_about_its_stop(self) -> None:
        seen, why = fs.seen_of(run_row("F"))
        self.assertEqual((seen, why), ({"vms": 504.0, "swap_full": False, "k_mb": 2.01, "swap_gib": 3.9375, "swap_peak_gib": 4055.0 / 1024}, ""))
        self.assertIsNone(fs.seen_of(run_row("F", swap_peak_mb=""))[0]["swap_peak_gib"])
        for change, words in (({"status": "DONE:N=592: [Errno 111] Connection refused"}, "the run did not end at an OOM kill"),
                              ({"status": "CAP_OK:16/100"}, "the run did not end at an OOM kill"),
                              ({"samples": "2"}, "fewer than 10 one-second samples"),
                              ({"live_vms_at_stop": ""}, "a number is missing")):
            seen, why = fs.seen_of(run_row("F", **change))
            self.assertIsNone(seen)
            self.assertIn(words, why)


class TestTheScore(unittest.TestCase):
    A = {"cells": [FLOOR, FULL]}
    B = {"launch": "f1", "file_a_sha256": "sha-a",
         "cells": [{"cell": "F", "counted": "yes", **fp.predict_cell(1024, 8, 2.2, 8.0), "gate": "run"},
                   {"cell": "W", "counted": "yes", "gate": "no setup check for this setting"}]}

    def sc(self, files_b: dict[str, dict[str, object]], runs: list[dict[str, str]], started: tuple[str, ...] = ()) -> list[dict[str, object]]:
        """The score against A, whose hash is sha-a; the hash of the file B of a launch is sha-b-<launch>."""
        return fs.score(self.A, "sha-a", files_b, {launch: f"sha-b-{launch}" for launch in files_b}, runs, started)

    def test_one_line_for_each_launch_cell_and_file(self) -> None:
        runs = [run_row("F"), run_row("F", launch="f2", status="DONE:N=10: timed out")]
        lines = self.sc({"f1": self.B}, runs)
        # Each line names the file that its prediction is from, by its SHA-256.
        self.assertEqual([x["prediction_sha256"] for x in lines], ["sha-a", "sha-a", "sha-b-f1", "sha-b-f1", "sha-a", "sha-a"])
        self.assertEqual([(x["launch"], x["cell"], x["file"], x["verdict"]) for x in lines],
                         [("f1", "F", "A", "hit"), ("f1", "W", "A", "not_run"), ("f1", "F", "B", "miss"), ("f1", "W", "B", "not_scored"),
                          ("f2", "F", "A", "no_stop"), ("f2", "W", "A", "not_run")])
        # File B took k = 2.2 from its check: the run's 2.01 MiB is outside 2.167 to 2.233, and 504 VMs is above its band.
        b = lines[2]
        self.assertEqual((b["predicted_k_mb"], b["count"], b["k"], b["stop_vms"], b["stop_kind"]), (2.2, "miss", "miss", 504.0, "swap_not_full"))
        self.assertEqual(lines[3]["why"], "no setup check for this setting")
        self.assertIn("did not end at an OOM kill", lines[4]["why"])

    def test_a_cell_that_file_b_kept_from_running(self) -> None:
        gated = {**self.B, "cells": [{**self.B["cells"][0], "gate": "skip: the swap is 1.0 times what the floor needs, under 1.15"}]}
        lines = self.sc({"f1": gated}, [])
        self.assertEqual([(x["file"], x["cell"], x["verdict"]) for x in lines], [("A", "F", "not_run"), ("A", "W", "not_run"), ("B", "F", "gated")])
        self.assertIn("under 1.15", lines[2]["why"])

    def test_the_smoke_launch_is_never_scored_and_every_launch_that_started_is_in_the_score(self) -> None:
        smoke_b = {**self.B, "launch": "smoke"}
        lines = self.sc({"smoke": smoke_b}, [run_row("F", launch="smoke")], started=("f3",))
        self.assertEqual([(x["launch"], x["cell"], x["file"], x["verdict"]) for x in lines],
                         [("f3", "F", "A", "not_run"), ("f3", "W", "A", "not_run"), ("smoke", "F", "A", "not_scored"),
                          ("smoke", "W", "A", "not_scored"), ("smoke", "F", "B", "not_scored"), ("smoke", "W", "B", "not_scored")])
        self.assertEqual({x["why"] for x in lines if x["launch"] == "smoke"}, {"the smoke launch's rows are never scored"})
        # The smoke launch's stop is in the line, with no verdict on any part of it.
        self.assertEqual((lines[2]["stop_vms"], lines[2].get("count", "")), (504.0, ""))
        # The summary leaves the smoke launch out and names a launch that file A does not plan.
        plan = {**self.A, "launches": {"smoke": {"count": 1, "names": ["smoke"]}, "F": {"count": 1, "names": ["f1"]}, "rules": ["x"]}}
        self.assertEqual(fs.summary(lines, plan, "sha-a", {"smoke": "sha-b-smoke"}),
                         "file A: sha256 sha-a\nfile B of smoke: sha256 sha-b-smoke\nfile A, counted yes: not_run 2\n"
                         "launches that file A does not plan: 'f3'\n")

    def test_two_rows_for_one_cell_or_a_cell_of_no_plan_stop_the_score(self) -> None:
        with self.assertRaisesRegex(FloorError, "a launch runs a cell once"):
            self.sc({}, [run_row("F"), run_row("F")])
        with self.assertRaisesRegex(FloorError, "file A does not have: Q"):
            self.sc({}, [run_row("Q")])

    def test_a_table_with_no_launch_stops_the_score(self) -> None:
        with self.assertRaisesRegex(FloorError, "the table of runs has no launch column"):
            self.sc({}, [{k: v for k, v in run_row("F").items() if k != "launch"}])
        with self.assertRaisesRegex(FloorError, "a row of the cell F has no launch"):
            self.sc({}, [run_row("F", launch="")])

    def test_the_function_checks_each_file_b_itself(self) -> None:
        # Not only the command: a caller of score() gets the same refusals.
        with self.assertRaisesRegex(FloorError, "given for the launch 'f2' is file B of the launch 'f1'"):
            self.sc({"f2": self.B}, [])
        with self.assertRaisesRegex(FloorError, "file B of the launch 'f1' was made from another file A"):
            self.sc({"f1": {**self.B, "file_a_sha256": "sha-other"}}, [])
        with self.assertRaisesRegex(FloorError, "each file B needs its SHA-256"):
            fs.score(self.A, "sha-a", {"f1": self.B}, {}, [])

    def test_a_run_with_no_kill_above_the_band_is_a_miss(self) -> None:
        # FLOOR's band of the count ends at 520 VMs. A run that no OOM kill ended has no stop.
        def line(**change: str) -> dict[str, object]:
            return self.sc({}, [run_row("F", status="CAP_OK:600/600", **change)])[0]
        over = line(live_vms_at_stop="600")
        self.assertEqual((over["verdict"], over["count"], over["kind"], over.get("k", ""), over.get("swap", ""), over["stop_vms"],
                          over["stop_kind"]), ("miss", "miss", "miss", "", "", 600.0, "no_kill"))
        self.assertEqual(over["why"], "the run ended with no OOM kill at 600 live VMs, above the band's upper end of 520")
        self.assertEqual(line(live_vms_at_stop="521")["verdict"], "miss")
        # At or under the band's upper end, nothing shows that the model is wrong: no_stop, which is not a hit.
        for live in ("520", "400"):
            under = line(live_vms_at_stop=live)
            self.assertEqual((under["verdict"], under.get("count", ""), under["stop_kind"]), ("no_stop", "", "no_kill"), live)
            self.assertIn("did not end at an OOM kill", under["why"])
        # A run too short for the sampler, or one with no count, has no number to compare.
        self.assertEqual(line(live_vms_at_stop="600", samples="9")["verdict"], "no_stop")
        self.assertEqual(line(live_vms_at_stop="")["verdict"], "no_stop")
        self.assertEqual(fs.live_without_kill(run_row("F")), None)  # a killed run is read by its stop

    def test_the_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a_text = fp.dump(self.A)
            (t / "a.json").write_text(a_text, encoding="utf-8")
            (t / "b.json").write_text(fp.dump({**self.B, "file_a_sha256": fp.file_sha(a_text)}), encoding="utf-8")
            row = run_row("F")
            (t / "cells.csv").write_text(",".join(row) + "\n" + ",".join(row.values()) + "\n", encoding="utf-8")
            sha_a = hashlib.sha256((t / "a.json").read_bytes()).hexdigest()
            sha_b = hashlib.sha256((t / "b.json").read_bytes()).hexdigest()
            args = ["--file-a", str(t / "a.json"), "--file-a-sha256", sha_a, "--cells", str(t / "cells.csv"),
                    "--out", str(t / "out" / "score.csv")]
            said = io.StringIO()
            with redirect_stdout(said):
                self.assertEqual(fs.main(args + ["--file-b", f"f1={t / 'b.json'}"]), 0)
            self.assertEqual(said.getvalue(), f"file A: sha256 {sha_a}\nfile B of f1: sha256 {sha_b}\n"
                             "file A, counted yes: hit 1, not_run 1\nfile B, counted yes: miss 1, not_scored 1\n")
            self.assertEqual([r["prediction_sha256"] for r in csv.DictReader((t / "out" / "score.csv").read_text(encoding="utf-8").splitlines())],
                             [sha_a, sha_a, sha_b, sha_b])
            # The reader gives the hash of the file A that was pushed: another hash (the later option wins) stops the score.
            for more, words in ((["--file-a-sha256", "0" * 64], "not the one that --file-a-sha256 gives"),
                                (["--file-b", f"f1={t / 'b.json'}", "--file-b", f"f1={t / 'b.json'}"], "two files B for the launch 'f1'")):
                err = io.StringIO()
                with redirect_stderr(err):
                    self.assertEqual(fs.main(args + more), 2)
                self.assertIn(words, err.getvalue())
            # A launch that started and has no row is named, and it is in the score.
            with redirect_stdout(io.StringIO()):
                self.assertEqual(fs.main(args + ["--launch", "f2"]), 0)
            self.assertEqual([(r["launch"], r["verdict"]) for r in csv.DictReader((t / "out" / "score.csv").read_text(encoding="utf-8").splitlines())],
                             [("f1", "hit"), ("f1", "not_run"), ("f2", "not_run"), ("f2", "not_run")])
            with redirect_stdout(io.StringIO()):
                self.assertEqual(fs.main(args + ["--file-b", f"f1={t / 'b.json'}"]), 0)
            got = list(csv.DictReader((t / "out" / "score.csv").read_text(encoding="utf-8").splitlines()))
            self.assertEqual(list(got[0]), fs.COLUMNS)
            self.assertEqual([(r["cell"], r["file"], r["verdict"]) for r in got],
                             [("F", "A", "hit"), ("W", "A", "not_run"), ("F", "B", "miss"), ("W", "B", "not_scored")])
            self.assertEqual((got[0]["predicted_vms"], got[0]["band_low_vms"], got[0]["band_high_vms"], got[0]["stop_vms"], got[0]["swap_gib"]),
                             ("512.0", "488.6", "520.0", "504.0", "3.94"))
            # A file B of another launch, or one made from another file A, stops the score.
            for change, words in (({"launch": "f9"}, "given for the launch 'f1' is file B of the launch 'f9'"),
                                  ({"file_a_sha256": "0" * 64}, "file B of the launch 'f1' was made from another file A")):
                (t / "b.json").write_text(fp.dump({**self.B, "file_a_sha256": fp.file_sha(a_text), **change}), encoding="utf-8")
                err = io.StringIO()
                with redirect_stderr(err):
                    self.assertEqual(fs.main(args + ["--file-b", f"f1={t / 'b.json'}"]), 2)
                self.assertIn(words, err.getvalue())


class TestTheScoreWithTheCommittedFileA(unittest.TestCase):
    """File A plans the launches (smoke; f1, f2, f3; k1, k2): which lines the score has, and which rows it refuses."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.path = RESULTS / "e2" / "prediction-a.json"
        cls.a, cls.sha = json.loads(cls.path.read_bytes()), hashlib.sha256(cls.path.read_bytes()).hexdigest()
        cls.b = fp.file_b(cls.a, cls.sha, {}, {}, "f1")  # a file B of f1 with no setup check: it scores no cell

    def sc(self, runs: list[dict[str, str]], with_b: bool = True, started: tuple[str, ...] = ()) -> list[dict[str, object]]:
        files_b = {"f1": self.b} if with_b else {}
        return fs.score(self.a, self.sha, files_b, {launch: "sha-b" for launch in files_b}, runs, started)

    @staticmethod
    def c0(**change: str) -> dict[str, str]:
        """A run of C0 in f1 that stopped at the floor, as the pilot's run s096_a did."""
        row = {"launch": "f1", "cell": "C0", "status": "DONE:OOM (27 kills) at N=1585", "samples": "156", "live_vms_at_stop": "1576",
               "swap_full_at_stop": "0", "kernel_per_vm_mb": "3.222", "swap_used_mb": "61383.4", "swap_peak_mb": "61447.6"}
        return {**row, **change}

    def test_every_launch_that_file_a_plans_is_in_the_score(self) -> None:
        lines = self.sc([self.c0()])
        count = {launch: sum(1 for x in lines if x["launch"] == launch) for launch in sorted({x["launch"] for x in lines})}
        # f1: 11 cells in file A and in file B. f2, f3: 11 cells of file A. A K launch: the control's cell C0. Smoke: 11.
        self.assertEqual(count, {"f1": 22, "f2": 11, "f3": 11, "k1": 1, "k2": 1, "smoke": 11})
        self.assertEqual({(x["launch"], x["verdict"]) for x in lines if x["launch"] in ("f2", "f3", "k1", "k2")},
                         {("f2", "not_run"), ("f3", "not_run"), ("k1", "not_run"), ("k2", "not_run")})
        self.assertEqual({x["verdict"] for x in lines if x["launch"] == "smoke"}, {"not_scored"})
        self.assertEqual([(x["cell"], x["verdict"]) for x in lines if x["launch"] == "f1" and x["file"] == "A"][:2],
                         [("C0", "hit"), ("H1", "not_run")])
        said = fs.summary(lines, self.a, self.sha, {"f1": "sha-b"})
        self.assertEqual(said.splitlines()[:2], [f"file A: sha256 {self.sha}", "file B of f1: sha256 sha-b"])
        self.assertNotIn("does not plan", said)
        # A launch that started and that file A does not plan: named by the caller, in the score, and flagged.
        more = self.sc([], started=("f4",))
        self.assertEqual(sum(1 for x in more if x["launch"] == "f4"), 11)
        self.assertIn("launches that file A does not plan: 'f4'", fs.summary(more, self.a, self.sha, {"f1": "sha-b"}))

    def test_a_row_of_a_cell_that_its_launch_does_not_plan_stops_the_score(self) -> None:
        # A K launch runs the control's cells, and C0 is the one of them that file A scores: its row stays and needs no file B.
        k = self.sc([self.c0(launch="k1")], with_b=False)
        self.assertEqual([(x["cell"], x["file"], x["verdict"]) for x in k if x["launch"] == "k1"], [("C0", "A", "hit")])
        # A row of H3 under k1, with a stop inside H3's bands: before this guard it was scored and gave a hit.
        h3 = self.c0(launch="k1", cell="H3", live_vms_at_stop="1576", swap_used_mb="24700.0", swap_peak_mb="24710.0")
        with self.assertRaisesRegex(FloorError, "rows of cells that file A does not plan for their launch: H3 in the K launch k1$"):
            self.sc([h3], with_b=False)
        with self.assertRaisesRegex(FloorError, "H1 in the K launch k1, H3 in the K launch k2$"):
            self.sc([self.c0(launch="k1"), {**h3, "launch": "k2"}, self.c0(launch="k1", cell="H1")], with_b=False)
        # The same row in an F launch is H3's own run: a hit.
        f = {x["cell"]: x["verdict"] for x in self.sc([{**h3, "launch": "f1"}]) if x["file"] == "A" and x["launch"] == "f1"}
        self.assertEqual(f["H3"], "hit")
        # From the command: exit code 2, the row is named, and no score is written.
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "cells.csv").write_text(",".join(h3) + "\n" + ",".join(h3.values()) + "\n", encoding="utf-8")
            err = io.StringIO()
            with redirect_stderr(err):
                code = fs.main(["--file-a", str(self.path), "--file-a-sha256", self.sha, "--cells", str(t / "cells.csv"),
                                "--out", str(t / "score.csv")])
            self.assertEqual(code, 2)
            self.assertIn("H3 in the K launch k1", err.getvalue())
            self.assertFalse((t / "score.csv").exists())

    def test_the_score_never_runs_without_the_hash_of_file_a(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # A launch that file A does not plan needs no file B. One byte of C0's band changed makes its run a hit.
            row = self.c0(launch="x9", live_vms_at_stop="1450")  # under C0's band of 1,531.0 to 1,594.6
            (t / "cells.csv").write_text(",".join(row) + "\n" + ",".join(row.values()) + "\n", encoding="utf-8")
            (t / "a2.json").write_text(self.path.read_text(encoding="utf-8").replace("    1531.0,", "    1431.0,", 1), encoding="utf-8")
            tail = ["--cells", str(t / "cells.csv"), "--out", str(t / "score.csv")]
            # With no hash the command does not start: the option is required.
            for file_a in (self.path, t / "a2.json"):
                err = io.StringIO()
                with redirect_stderr(err), self.assertRaises(SystemExit) as stop:
                    fs.main(["--file-a", str(file_a)] + tail)
                self.assertEqual(stop.exception.code, 2)
                self.assertIn("--file-a-sha256", err.getvalue())
                self.assertFalse((t / "score.csv").exists())
            # With the hash of the pushed file A, the changed file is refused and the true one calls the run a miss.
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(fs.main(["--file-a", str(t / "a2.json"), "--file-a-sha256", self.sha] + tail), 2)
            self.assertIn("not the one that --file-a-sha256 gives", err.getvalue())
            said = io.StringIO()
            with redirect_stdout(said):
                self.assertEqual(fs.main(["--file-a", str(self.path), "--file-a-sha256", self.sha] + tail), 0)
            got = list(csv.DictReader((t / "score.csv").read_text(encoding="utf-8").splitlines()))
            self.assertEqual([(r["cell"], r["verdict"]) for r in got if r["launch"] == "x9"][0], ("C0", "miss"))
            self.assertIn("launches that file A does not plan: 'x9'", said.getvalue())
        # From code the hash has no default, and an empty one is refused.
        with self.assertRaises(TypeError):
            fs.score(self.a, files_b={}, b_shas={}, runs=[])  # type: ignore[call-arg]
        with self.assertRaisesRegex(FloorError, "the score needs the SHA-256 of file A"):
            fs.score(self.a, "", {}, {}, [])

    def test_rows_of_an_f_launch_need_its_file_b(self) -> None:
        with self.assertRaisesRegex(FloorError, "rows of an F launch and no file B for it: f1"):
            self.sc([self.c0()], with_b=False)
        with self.assertRaisesRegex(FloorError, "no file B for it: f2, f3"):
            self.sc([self.c0(launch="f3"), self.c0(launch="f2")])

    def test_a_capped_run_of_c0_is_a_miss_and_a_stalled_one_is_not_a_hit(self) -> None:
        # File A says that the floor stops C0 at 1,594.6 VMs at most.
        capped = self.sc([self.c0(status="CAP_OK:2000/2000", live_vms_at_stop="2000.0", samples="100")])[0]
        self.assertEqual((capped["cell"], capped["file"], capped["verdict"], capped["count"], capped["kind"]),
                         ("C0", "A", "miss", "miss", "miss"))
        self.assertEqual(capped["why"], "the run ended with no OOM kill at 2000 live VMs, above the band's upper end of 1594.6")
        stalled = self.sc([self.c0(status="DONE:N=1421: timed out", live_vms_at_stop="1421")])[0]
        self.assertEqual((stalled["verdict"], stalled["stop_vms"], stalled["stop_kind"]), ("no_stop", 1421.0, "no_kill"))
        lines = self.sc([self.c0(status="DONE:N=1421: timed out", live_vms_at_stop="1421")])
        self.assertIn("file A, counted no: no_stop 1, not_run 4", fs.summary(lines, self.a, self.sha, {"f1": "sha-b"}))
        # The frozen rule says both.
        rule = self.a["rule"]
        self.assertIn("no OOM kill and with more live VMs than the upper end of band_vms", rule["miss"][5])
        self.assertIn("never a hit", rule["no_stop"])

    def test_the_command_ties_the_score_to_one_file_a(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            row = self.c0(live_vms_at_stop="1450")  # under C0's band of 1,531.0 to 1,594.6
            (t / "cells.csv").write_text(",".join(row) + "\n" + ",".join(row.values()) + "\n", encoding="utf-8")
            (t / "b.json").write_text(fp.dump(self.b), encoding="utf-8")
            sha_b = hashlib.sha256((t / "b.json").read_bytes()).hexdigest()
            args = ["--cells", str(t / "cells.csv"), "--out", str(t / "score.csv")]
            said = io.StringIO()
            with redirect_stdout(said):
                self.assertEqual(fs.main(args + ["--file-a", str(self.path), "--file-a-sha256", self.sha, "--file-b", f"f1={t / 'b.json'}"]), 0)
            self.assertEqual(said.getvalue().splitlines()[:2], [f"file A: sha256 {self.sha}", f"file B of f1: sha256 {sha_b}"])
            got = list(csv.DictReader((t / "score.csv").read_text(encoding="utf-8").splitlines()))
            self.assertEqual((got[0]["cell"], got[0]["verdict"], got[0]["prediction_sha256"]), ("C0", "miss", self.sha))
            self.assertEqual({r["prediction_sha256"] for r in got}, {self.sha, sha_b})
            # A file A with one byte of C0's band changed would call that run a hit. Each way to read it is refused.
            changed = self.path.read_text(encoding="utf-8").replace("    1531.0,", "    1431.0,", 1)
            self.assertNotEqual(changed, self.path.read_text(encoding="utf-8"))
            (t / "a2.json").write_text(changed, encoding="utf-8")
            sha2 = hashlib.sha256((t / "a2.json").read_bytes()).hexdigest()  # a reader who was given the changed file's hash
            for more, words in ((["--file-a-sha256", self.sha], "not the one that --file-a-sha256 gives"),
                                (["--file-a-sha256", sha2, "--file-b", f"f1={t / 'b.json'}"],
                                 "file B of the launch 'f1' was made from another file A"),
                                (["--file-a-sha256", sha2], "rows of an F launch and no file B for it: f1")):
                err = io.StringIO()
                with redirect_stderr(err):
                    self.assertEqual(fs.main(args + ["--file-a", str(t / "a2.json")] + more), 2)
                self.assertIn(words, err.getvalue())


class TestTheRunsOfTheSwapPilot(unittest.TestCase):
    """File B's rule on the pilot: each run's own rows of 16 and 64 started VMs are its setup check."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tables, _ = fp.read_tables(RESULTS)
        cls.a = json.loads((RESULTS / "e2" / "prediction-a.json").read_text(encoding="utf-8"))
        cls.d = fp.terms_of(cls.tables).d_base
        baseline = [r for r in cls.tables[fp.CELLS] if r["mode"].startswith("S") and not r["extra_args"]
                    and r["status"].startswith("DONE:OOM") and float(r["swap_gib"]) > 0]
        cls.floor = [r for r in baseline if r["swap_full_at_stop"] == "0"]
        cls.full = [r for r in baseline if r["swap_full_at_stop"] == "1"]

    def score_of(self, runs: list[dict[str, str]], kind: str) -> list[dict[str, object]]:
        """File B for these runs, each from its own early rows, and the score of the runs against it."""
        plan = {"rule": self.a["rule"], "cells": [
            {"cell": r["cell"], "counted": "no", "setting": r["cell"], "memory_max_mb": fp.LIMIT_MB, "swap_gib": int(float(r["swap_gib"])),
             "kind": kind, "d_mb": self.d} for r in runs]}
        checks = {r["cell"]: [x for x in self.tables[fp.ROWS] if x["cell"] == r["cell"]] for r in runs}
        b = fp.file_b(plan, "sha", checks, {name: "sha" for name in checks}, "pilot")
        for c in b["cells"]:
            self.assertEqual(c["d_source"], "file A", c["cell"])  # the pilot's rows have no column of anonymous memory
        lines = fs.score(plan, "sha", {"pilot": b}, {"pilot": "sha-b"}, [{**r, "launch": "pilot"} for r in runs])
        return [x for x in lines if x["file"] == "B"]

    def test_the_twelve_runs_at_the_floor_are_hits(self) -> None:
        self.assertEqual(sorted(r["cell"] for r in self.floor),
                         ["s032_r1", "s048_r1", "s064_a", "s064_b", "s064_c", "s064_r1", "s096_a", "s096_b", "s096_c", "s096_r1",
                          "s128_a", "s128_r1"])
        self.assertEqual({r["fd_limit"] for r in self.floor}, {"65536", "1048576"})
        lines = self.score_of(self.floor, "floor")
        self.assertEqual(len(lines), 12)
        for x in lines:
            self.assertEqual((x["verdict"], x["count"], x["kind"], x["k"], x["swap"], x["predicted_kind"]),
                             ("hit", "hit", "hit", "hit", "hit", "floor"), f"{x['cell']}: {x['why']}")
        # Each stop is at 0.979 to 0.998 of the floor from the run's own early rows.
        share = [x["stop_vms"] / x["predicted_vms"] for x in lines]
        self.assertEqual((round(min(share), 3), round(max(share), 3)), (0.979, 0.998))
        self.assertEqual(sorted({x["predicted_vms"] for x in lines}), [457.5, 457.6, 1586.6, 1587.6])

    def test_the_six_runs_that_stopped_on_full_swap_are_hits(self) -> None:
        lines = self.score_of(self.full, "swap_full")
        self.assertEqual([(x["cell"], x["verdict"], x["predicted_kind"]) for x in lines],
                         [(r["cell"], "hit", "swap_full") for r in self.full])
        self.assertEqual({x["cell"]: round(x["predicted_vms"]) for x in lines},
                         {"s008_r1": 266, "s008_a": 316, "s032_a": 899, "s032_b": 899, "s032_c": 899, "s048_a": 1287})
        # With 8 GiB the sampler's last value is 94.6% of the swap, and the peak is all of it: the rule reads the peak.
        s008 = next(r for r in self.full if r["cell"] == "s008_a")
        self.assertEqual((round(float(s008["swap_used_mb"]) / 8192, 3), float(s008["swap_peak_mb"]) / 8192), (0.946, 1.0))
        # The runs stopped on both sides of their prediction: s032_a above it, the others below.
        side = {x["cell"]: x["stop_vms"] > x["predicted_vms"] for x in lines}
        self.assertEqual(side, {"s008_r1": False, "s008_a": False, "s032_a": True, "s032_b": False, "s032_c": False, "s048_a": False})
        # A row with no peak is read by the kernel's line, which says that swap was full.
        no_peak = self.score_of([{**s008, "swap_peak_mb": ""}], "swap_full")[0]
        self.assertEqual((no_peak["verdict"], no_peak["swap"], no_peak["swap_peak_gib"]), ("hit", "hit", ""))

    def test_the_gate_on_the_pilots_swap_sizes(self) -> None:
        # 64 GiB is 1.06 times what the floor needs at 65,536 open files: the gate of 1.15 would not have run those three.
        plan = {"rule": self.a["rule"], "cells": [
            {"cell": r["cell"], "counted": "no", "setting": r["cell"], "memory_max_mb": fp.LIMIT_MB, "swap_gib": int(float(r["swap_gib"])),
             "kind": "floor", "d_mb": self.d} for r in self.floor]}
        checks = {r["cell"]: [x for x in self.tables[fp.ROWS] if x["cell"] == r["cell"]] for r in self.floor}
        b = fp.file_b(plan, "sha", checks, {name: "sha" for name in checks}, "pilot")
        skipped = sorted(c["cell"] for c in b["cells"] if c["gate"] != "run")
        self.assertEqual(skipped, ["s064_a", "s064_b", "s064_c"])
        self.assertEqual({c["swap_over_need"] for c in b["cells"] if c["cell"] in skipped}, {1.061})


if __name__ == "__main__":
    unittest.main()
