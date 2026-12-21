"""Tests for the cost model of the swap baseline: on rows written by hand, and on the swap pilot's result files."""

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
from analysis import schema
from analysis.floor_predict import BASE, FloorError, Setting, Terms
from benchmarks import mem_harness

REPO = Path(fp.__file__).resolve().parent.parent
RESULTS = REPO / "results"
FILE_A = RESULTS / "e2" / "prediction-a.json"
DENSE, SPARSE, LARGE = Setting(touch="dense"), Setting(touch_mb=0.5), Setting(guest_mem_mb=2048)

# Terms written by hand: 16 bytes for each slot of the limit, 1 MiB in each page table, 40 MiB to swap.
HAND = Terms(k_rows={4096: 2.0, 65536: 3.0}, k_stop_4096=2.0, k_stop_65536=2.9375, pagetables=1.0, sec_pagetables=1.0, d_base=40.0)


def check_rows(*points: tuple[int, float, float], status: str = "ok", kills: str = "0") -> list[dict[str, str]]:
    """Harness rows: (started VMs, kernel MiB, anonymous MiB) for each."""
    return [{"n_ok": str(n), "live_vms": str(n), "status": status, "oom_kills": kills, "kernel_mb": str(k), "anon_mb": str(a),
             "swap_cur_mb": "0"} for n, k, a in points]


class TestTheModel(unittest.TestCase):
    def test_the_smaller_of_the_two_stops(self) -> None:
        # 1,000 MiB, k = 2, d = 8: the floor is at 500 VMs and needs 4,000 MiB of swap.
        full = fp.stop(1000, 1000, 2, 8)
        self.assertEqual((full["vms"], full["kind"], full["swap_in_use_mb"], full["floor_vms"], full["floor_swap_mb"]),
                         (200.0, "swap_full", 1000, 500.0, 4000.0))
        floor = fp.stop(1000, 9000, 2, 8)
        self.assertEqual((floor["vms"], floor["kind"], floor["swap_in_use_mb"], floor["swap_full_vms"]), (500.0, "floor", 4000.0, 1000.0))
        # With exactly the swap that the floor needs, the floor is the stop.
        self.assertEqual(fp.stop(1000, 4000, 2, 8)["kind"], "floor")
        none = fp.stop(1000, 0, 2, 8)
        self.assertEqual((none["vms"], none["kind"], none["swap_in_use_mb"]), (100.0, "no_swap", 0))

    def test_a_value_that_the_model_cannot_take(self) -> None:
        for args in ((0, 1, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0), (1, -1, 1, 1)):
            with self.assertRaises(FloorError, msg=str(args)):
                fp.stop(*args)

    def test_k_at_another_limit_on_open_files(self) -> None:
        self.assertEqual(fp.k_at_limit(3.0, 65536, 4096, 8.0), 3.0 - 0.46875)
        self.assertEqual(fp.k_at_limit(2.0, 4096, 65536, 16.0), 2.9375)

    def test_the_heap_and_the_touches_are_the_harnesss(self) -> None:
        for guest in (128, 672, 2048):
            self.assertEqual(fp.heap_mb(guest), mem_harness.Shape(guest_mem_mb=guest).heap_mb(), guest)
        self.assertEqual(set(mem_harness.TOUCH_WORDS), {"scattered", "dense"})
        self.assertEqual((BASE.guest_mem_mb, BASE.touch), (mem_harness.Shape().guest_mem_mb, mem_harness.Shape().touch))
        self.assertEqual(BASE.key, "fd65536_touch36.5scattered_guest672")
        self.assertEqual(Setting(fd_limit=2048, touch_mb=12.0).key, "fd2048_touch12scattered_guest672")
        # The first touch and the touch of a re-wake, as the harness sends them, and the guest's two arrays.
        harness = (REPO / "benchmarks" / "density_stress.py").read_text(encoding="utf-8")
        self.assertIn(f'f"TOUCH {fp.REWAKE_TOUCH_MB} ' + "{self.shape.touch_word()} {50000 + idx} 0\"", harness)
        self.assertIn("(idx % 16 == 0)", harness)
        guest = (REPO / "csrc" / "memtouch_vsock.c").read_text(encoding="utf-8")
        for line in ("static uint64_t *g_page_gen = NULL;", "static uint8_t *g_ever_dirty = NULL;", "idx = r % g_num_pages;",
                     "idx = (seed + k) % g_num_pages;"):
            self.assertIn(line, guest)

    def test_what_one_scattered_touch_leaves_dirty_and_reaches(self) -> None:
        # 9,344 draws over 131,072 heap pages, with replacement; and all 256 + 32 pages of the two arrays.
        pages, draws = 131072, 9344
        heap = pages * (1 - (1 - 1 / pages) ** draws)
        dirty, regions = fp.touch_of(BASE, False)
        self.assertAlmostEqual(dirty, (heap + 288) / 256, places=9)
        self.assertAlmostEqual(heap / 256, 35.23, places=2)   # 36.5 MiB of draws leave 35.23 MiB of the heap dirty
        self.assertAlmostEqual(regions, 256.0, places=9)
        # A VM that the ramp woke again has 1,024 draws more.
        again = pages * (1 - (1 - 1 / pages) ** (draws + 1024))
        self.assertAlmostEqual(fp.touch_of(BASE, True)[0], (again + 288) / 256, places=9)
        # Half a MiB is 128 draws: about 101 of the 256 regions, and about 253 after a re-wake.
        self.assertAlmostEqual(fp.touch_of(SPARSE, False)[1], 256 * (1 - (255 / 256) ** 128), places=9)
        self.assertEqual((round(fp.touch_of(SPARSE, False)[1], 1), round(fp.touch_of(SPARSE, True)[1], 1)), (100.9, 253.2))
        # A touch of more than the heap is the heap's count of draws.
        self.assertLess(fp.touch_of(Setting(touch_mb=5000), False)[0], 512 + 288 / 256)
        with self.assertRaisesRegex(FloorError, "unknown touch"):
            fp.touch_of(Setting(touch="zipf"), False)

    def test_what_one_dense_touch_leaves_dirty_and_reaches(self) -> None:
        # One run of 9,344 pages: 18.25 regions and one more; 18.25 + 1 pages of the first array, 2.28 + 1 of the second.
        self.assertEqual(fp.touch_of(DENSE, False), ((9344 + 19.25 + 3.28125) / 256, 19.25))
        # A re-wake is one more run of 1,024 pages: 3 regions, 3 pages and 1.25 pages more.
        self.assertEqual(fp.touch_of(DENSE, True), ((9344 + 1024 + 22.25 + 4.53125) / 256, 22.25))
        self.assertEqual(fp.touch_of(Setting(touch_mb=5000, touch="dense"), False), (512 + 288 / 256, 256))

    def test_the_mean_over_the_vms_at_a_stop(self) -> None:
        for s in (BASE, DENSE, SPARSE, LARGE):
            once, twice, mean = fp.touch_of(s, False), fp.touch_of(s, True), fp.footprint(s)
            for part in (0, 1):
                self.assertAlmostEqual(mean[part], once[part] + (twice[part] - once[part]) / 18, places=9, msg=s.key)
        self.assertEqual(round(fp.footprint(DENSE)[1], 2), 19.42)
        self.assertEqual(round(fp.footprint(SPARSE)[1], 2), 109.34)
        self.assertEqual(round(fp.footprint(LARGE)[1], 1), 944.0)  # every one of the 944 regions of a heap of 1,888 MiB

    def test_the_share_of_vms_that_a_ramp_woke_again(self) -> None:
        self.assertEqual(fp.rewoken_share(0), 0.0)
        self.assertEqual(fp.rewoken_share(15), 0.0)
        self.assertEqual(fp.rewoken_share(16), 0.0625)   # one pick among the 8 older VMs of 16
        # One pick for each 16 launches, from the older half, with repeats: 1 VM in 18 for a long ramp.
        for n in (800, 1232, 1584, 1888):
            self.assertAlmostEqual(fp.rewoken_share(n), fp.REWAKE_SHARE, delta=0.001, msg=str(n))

    def test_the_slope_between_two_rows(self) -> None:
        rows = check_rows((8, 10, 80), (16, 20, 160), (64, 68, 400))
        self.assertEqual(fp.slope(rows, ("kernel_mb",), "x"), 1.0)
        self.assertEqual(fp.slope(rows, ("kernel_mb", "anon_mb"), "x"), 6.0)
        self.assertEqual(fp.check_slopes(rows, "x"), (1.0, 5.0))
        # A row after a kill, or one that is not a ramp row, is not read.
        late = check_rows((16, 20, 160)) + check_rows((64, 999, 999), kills="2") + check_rows((64, 999, 999), status="DONE:OOM")
        with self.assertRaisesRegex(FloorError, "no calm row at 16 and at 64"):
            fp.slope(late, ("kernel_mb",), "x")
        with self.assertRaisesRegex(FloorError, "no number in the column kernel_mb"):
            fp.slope([{**r, "kernel_mb": ""} for r in rows], ("kernel_mb",), "x")
        # A row that does not have all its started VMs alive is not a row after a whole batch.
        with self.assertRaisesRegex(FloorError, "the row of 64 started VMs has 63 live VMs"):
            fp.slope([{**r, "live_vms": "63"} if r["n_ok"] == "64" else r for r in rows], ("kernel_mb",), "x")
        # So is a row of 16 or 64 started VMs with an empty live count, or with no such column.
        for name, change in (("empty", lambda r: {**r, "live_vms": ""}), ("no column", lambda r: {k: v for k, v in r.items() if k != "live_vms"})):
            with self.assertRaisesRegex(FloorError, "the row of 64 started VMs has no live count", msg=name):
                fp.slope([change(r) if r["n_ok"] == "64" else r for r in rows], ("kernel_mb",), "x")
        with self.assertRaisesRegex(FloorError, "the row of 16 started VMs has no live count"):
            fp.slope([{**r, "live_vms": ""} if r["n_ok"] == "16" else r for r in rows], ("kernel_mb",), "x")
        self.assertEqual(fp.slope([{**r, "live_vms": ""} if r["n_ok"] == "8" else r for r in rows], ("kernel_mb",), "x"), 1.0)
        # Rows with no column of anonymous memory give k alone.
        self.assertEqual(fp.check_slopes([{k: v for k, v in r.items() if k != "anon_mb"} for r in rows], "x"), (1.0, None))

    def test_k_and_d_of_a_setting(self) -> None:
        self.assertEqual(HAND.slot_bytes, 16.0)
        self.assertEqual(HAND.k(BASE), 3.0)
        self.assertEqual(HAND.k(Setting(fd_limit=4096)), 2.0)
        self.assertEqual(HAND.k(Setting(fd_limit=2048)), 2.0 - 0.03125)       # no run there: 2,048 slots of 16 bytes less
        self.assertAlmostEqual(HAND.k(Setting(touch_mb=73.0)), 3.0, places=9)  # a scattered touch of 73 MiB reaches every region too
        # Two tables of 4 KiB for each region: a dense touch reaches 19.25 + 3/18 regions, not 256.
        self.assertAlmostEqual(HAND.k(DENSE), 3.0 + 2 * (19.25 + 3 / 18 - 256) / 256, places=9)
        # A guest of 2,048 MiB has 944 regions in its heap, and the touch reaches them all.
        self.assertAlmostEqual(HAND.k(LARGE), 3.0 + 2 * (944 - 256) / 256, delta=0.001)
        self.assertAlmostEqual(HAND.d(BASE), 40.0, places=9)
        self.assertAlmostEqual(HAND.d(DENSE) - HAND.d(BASE), fp.footprint(DENSE)[0] - fp.footprint(BASE)[0], places=9)
        self.assertAlmostEqual(HAND.d(DENSE), 40.25, delta=0.002)
        with self.assertRaisesRegex(FloorError, "unknown touch"):
            HAND.k(Setting(touch="zipf"))

    def test_one_cell_with_its_bands(self) -> None:
        floor = fp.predict_cell(1024, 8, 2.0, 8.0)
        self.assertEqual({k: floor[k] for k in ("vms", "kind", "swap_in_use_gib", "swap_over_need", "band_vms", "band_k_mb", "band_swap_gib")},
                         {"vms": 512.0, "kind": "floor", "swap_in_use_gib": 4.0, "swap_over_need": 2.0, "band_vms": [488.6, 520.0],
                          "band_k_mb": [1.97, 2.03], "band_swap_gib": [3.8, 4.2]})
        self.assertNotIn("swap_min_gib", floor)
        # A swap-full cell: the band has the same width above the stop as below it.
        full = fp.predict_cell(1024, 2, 2.0, 8.0)
        self.assertEqual({k: full[k] for k in ("vms", "kind", "swap_in_use_gib", "swap_over_need", "band_vms", "swap_min_gib")},
                         {"vms": 307.2, "kind": "swap_full", "swap_in_use_gib": 2.0, "swap_over_need": 0.5, "band_vms": [290.0, 324.4],
                          "swap_min_gib": 1.98})
        self.assertNotIn("band_swap_gib", full)

    def test_a_bracket_between_two_readings(self) -> None:
        # The formula says k = 2 (512 VMs), the other reading k = 4 (256 VMs): the bracket ends at the stop for k = 3.
        b = fp.bracket_cell(1024, 8, 2.0, 4.0, 8.0)
        self.assertEqual({k: b[k] for k in ("vms", "kind", "band_vms", "band_k_mb", "band_swap_gib")},
                         {"vms": 512.0, "kind": "floor", "band_vms": [341.3, 520.0], "band_k_mb": [1.97, 3.0], "band_swap_gib": [2.53, 4.2]})
        self.assertIn("no point value", b["bracket"])
        with self.assertRaisesRegex(FloorError, "reaches the floor at both of its ends"):
            fp.bracket_cell(1024, 2, 2.0, 4.0, 8.0)


class TestFileBOnRowsWrittenByHand(unittest.TestCase):
    A = {"rule": dict(fp.RULE), "cells": [
        {"cell": "F", "counted": "yes", "setting": "s1", "memory_max_mb": 1024, "swap_gib": 8, "kind": "floor", "d_mb": 9.0},
        {"cell": "G", "counted": "yes", "setting": "s1", "memory_max_mb": 1024, "swap_gib": 4, "kind": "floor", "d_mb": 9.0},
        {"cell": "W", "counted": "yes", "setting": "s1", "memory_max_mb": 1024, "swap_gib": 2, "kind": "swap_full", "d_mb": 9.0},
        {"cell": "N", "counted": "yes", "setting": "s2", "memory_max_mb": 1024, "swap_gib": 8, "kind": "floor", "d_mb": 9.0}]}
    # 2 MiB of kernel memory and 8 MiB of anonymous memory for each VM.
    CHECK = check_rows((8, 17, 70), (16, 33, 134), (64, 129, 518))

    def test_k_and_d_come_from_the_check_and_the_gate_reads_the_swap(self) -> None:
        b = fp.file_b(self.A, "sha-of-a", {"s1": self.CHECK}, {"s1": "sha-of-check"}, "f1")
        self.assertEqual((b["file"], b["launch"], b["file_a_sha256"], b["checks_sha256"], b["rule"]),
                         ("B", "f1", "sha-of-a", {"s1": "sha-of-check"}, self.A["rule"]))
        by = {c["cell"]: c for c in b["cells"]}
        self.assertEqual({k: by["F"][k] for k in ("k_mb", "d_mb", "d_source", "vms", "kind", "swap_over_need", "gate")},
                         {"k_mb": 2.0, "d_mb": 8.0, "d_source": "harness rows of the setup check", "vms": 512.0, "kind": "floor",
                          "swap_over_need": 2.0, "gate": "run"})
        # 4 GiB is what the floor needs and no more: the gate asks for 1.15 times that.
        self.assertEqual(by["G"]["swap_over_need"], 1.0)
        self.assertRegex(by["G"]["gate"], r"^skip: the swap is 1\.0 times what the floor needs, under 1\.15$")
        # The gate is for the cells that file A sends to the floor.
        self.assertEqual((by["W"]["kind"], by["W"]["gate"]), ("swap_full", "run"))
        self.assertEqual(by["N"], {"cell": "N", "counted": "yes", "setting": "s2", "memory_max_mb": 1024, "swap_gib": 8,
                                   "gate": "no setup check for this setting"})

    def test_a_setup_check_for_no_cell_or_two_for_one_setting_stop_file_b(self) -> None:
        with self.assertRaisesRegex(FloorError, "a setup check for a setting that file A does not have: s9"):
            fp.file_b(self.A, "x", {"s1": self.CHECK, "s9": self.CHECK}, {"s1": "y", "s9": "y"}, "f1")
        with tempfile.TemporaryDirectory() as tmp:
            a_path, check, out = Path(tmp) / "a.json", Path(tmp) / "check.csv", Path(tmp) / "b.json"
            a_path.write_text(fp.dump(self.A), encoding="utf-8")
            header = list(self.CHECK[0])
            check.write_text("\n".join([",".join(header)] + [",".join(r[h] for h in header) for r in self.CHECK]) + "\n", encoding="utf-8")
            head = ["b", "--file-a", str(a_path), "--launch", "f1", "--out", str(out)]
            for more, words in ((["--check", f"s1={check}", "--check", f"s1={check}"], "two setup checks for the setting s1"),
                                (["--check", f"s9={check}"], "a setting that file A does not have: s9")):
                err = io.StringIO()
                with redirect_stderr(err):
                    self.assertEqual(fp.main(head + more), 2)
                self.assertIn(words, err.getvalue())
                self.assertFalse(out.exists())

    def test_rows_with_no_anonymous_memory_take_file_as_d(self) -> None:
        bare = [{k: v for k, v in r.items() if k not in ("anon_mb", "swap_cur_mb")} for r in self.CHECK]
        f = {c["cell"]: c for c in fp.file_b(self.A, "x", {"s1": bare}, {"s1": "y"}, "f1")["cells"]}["F"]
        self.assertEqual((f["d_source"], f["d_mb"], f["k_mb"]), ("file A", 9.0, 2.0))

    def test_the_command_writes_file_b(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a_path, check, out = Path(tmp) / "a.json", Path(tmp) / "check.csv", Path(tmp) / "sub" / "b.json"
            a_path.write_text(fp.dump(self.A), encoding="utf-8")
            header = list(self.CHECK[0])
            check.write_text("\n".join([",".join(header)] + [",".join(r[h] for h in header) for r in self.CHECK]) + "\n", encoding="utf-8")
            said = io.StringIO()
            with redirect_stdout(said):
                code = fp.main(["b", "--file-a", str(a_path), "--launch", "f1", "--check", f"s1={check}", "--out", str(out)])
            self.assertEqual(code, 0)
            b = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(b["file_a_sha256"], hashlib.sha256(a_path.read_bytes()).hexdigest())
            self.assertEqual(b["checks_sha256"], {"s1": hashlib.sha256(check.read_bytes()).hexdigest()})
            self.assertEqual(said.getvalue().splitlines()[0], "F: run")
            self.assertNotIn(tmp, out.read_text(encoding="utf-8"))  # no path of this machine in the file
            err = io.StringIO()
            with redirect_stderr(err):
                missing = Path(tmp) / "no-such.csv"
                self.assertEqual(fp.main(["b", "--file-a", str(a_path), "--launch", "f1", "--check", f"s1={missing}", "--out", str(out)]), 2)
            self.assertIn("floor_predict:", err.getvalue())


class TestTheSwapPilotsFiles(unittest.TestCase):
    """The committed result files of the swap pilot: the first prediction and file A come out of one piece of code."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tables, cls.shas = fp.read_tables(RESULTS)
        cls.terms = fp.terms_of(cls.tables)
        cls.model = {r["key"]: r["value"] for r in cls.tables[fp.MODEL]}
        cls.known = fp.earlier_swaps(RESULTS)
        cls.a = json.loads(FILE_A.read_text(encoding="utf-8"))

    def test_the_first_prediction_is_the_pilots(self) -> None:
        k, d = fp.first_inputs(self.tables)
        self.assertEqual((round(k, 3), d), (3.269, 38.93))
        self.assertEqual(round(k, 3), float(self.model["kernel_mb_per_vm_default_limit_smoke_16vms"]))
        # The table that the pilot wrote before its runs at 65,536 open files: live VMs, what stops them, GiB of swap in use.
        want = {0: (121, "no_swap", 0.0), 8: (315, "swap_full", 8.0), 32: (898, "swap_full", 32.0), 48: (1286, "swap_full", 48.0),
                64: (1566, "floor", 59.5), 96: (1566, "floor", 59.5), 128: (1566, "floor", 59.5)}
        got = {}
        for swap_gib in fp.FIRST_SWAPS_GIB:
            p = fp.stop(fp.LIMIT_MB, swap_gib * 1024, k, d)
            got[swap_gib] = (round(p["vms"]), p["kind"], round(p["swap_in_use_mb"] / 1024, 1))
        self.assertEqual(got, want)
        # The same numbers are in the pilot's model file.
        self.assertEqual((got[64][0], got[8][0], got[32][0]),
                         (float(self.model["floor_live_vms_predicted_default_limit"]), float(self.model["live_vms_predicted_8g"]),
                          float(self.model["live_vms_predicted_32g"])))
        # Its k at 4,096 open files, with 8 bytes for each slot: 2.80 MiB, where the run gave 2.732.
        predicted, seen = fp.first_k_at_4096(self.tables)
        self.assertEqual((round(predicted, 2), seen, round(100 * (seen / predicted - 1), 1)), (2.8, 2.732, -2.4))
        # And at 2,048 the same formula gives the value of the model file, which file A replaces.
        self.assertEqual(round(fp.k_at_limit(k, 65536, 2048, fp.FIRST_SLOT_BYTES), 3), float(self.model["kernel_mb_per_vm_if_limit_2048"]))

    def test_which_rows_of_the_first_prediction_were_blind(self) -> None:
        # Runs before the pilot had stopped with no swap, with 8 GiB and with 32 GiB: at 122, 315 and 897 live VMs.
        self.assertEqual(self.known, {0, 8, 32})
        with open(RESULTS / fp.EARLIER, newline="", encoding="utf-8") as f:
            earlier = {r["mode"]: r["live_vms"] for r in csv.DictReader(f) if r["status"].startswith("DONE:OOM")}
        self.assertEqual(earlier, {"S0_noswap_golden": "122", "S1_swap_8g_golden": "315", "S2_swap_32g_golden": "897"})
        rows = fp.first_prediction(self.tables, self.known)
        # Blind: the stop with 48 GiB and the seven runs at the floor. Not blind: no swap, 8 GiB and 32 GiB.
        self.assertEqual({r["cell"]: r["blind"] for r in rows},
                         {"noswap_a": False, "s008_a": False, "s032_a": False, "s032_b": False, "s032_c": False, "s048_a": True,
                          "s064_a": True, "s064_b": True, "s064_c": True, "s096_a": True, "s096_b": True, "s096_c": True, "s128_a": True})
        self.assertEqual({r["predicted_kind"] for r in rows if r["blind"]}, {"swap_full", "floor"})
        self.assertEqual(sum(1 for r in rows if r["blind"] and r["predicted_kind"] == "floor"), 7)

    def test_the_first_prediction_beside_the_runs_of_the_second_machine(self) -> None:
        rows = fp.first_prediction(self.tables, self.known)
        self.assertEqual([r["cell"] for r in rows], ["noswap_a", "s008_a", "s032_a", "s032_b", "s032_c", "s048_a", "s064_a", "s064_b",
                                                     "s064_c", "s096_a", "s096_b", "s096_c", "s128_a"])
        for r in rows:  # what stopped each run is what the prediction said
            self.assertEqual(r["stop_kind"], r["predicted_kind"], r["cell"])
        pct = {r["cell"]: None if r["error_vms"] is None else round(100 * r["error_vms"], 1) for r in rows}
        self.assertEqual(pct, {"noswap_a": None, "s008_a": -3.6, "s032_a": 0.7, "s032_b": -0.2, "s032_c": -0.2, "s048_a": -0.5,
                               "s064_a": 0.6, "s064_b": 1.1, "s064_c": 0.6, "s096_a": 0.6, "s096_b": 1.1, "s096_c": 1.1, "s128_a": 0.1})
        swap = [round(100 * r["error_swap"], 1) for r in rows if r["error_swap"] is not None]
        self.assertEqual((len(swap), min(swap), max(swap)), (7, 0.2, 0.8))
        text = fp.first_text(self.tables, self.known)
        self.assertIn("the kind of file B", text.splitlines()[0])
        self.assertIn("64\tyes\t1566\tfloor\t59.5\ts064_a\t1576\tfloor\t59.96\t+0.6%\t+0.7%", text)
        self.assertIn("32\tno\t898\tswap_full\t32.0\ts032_a\t904\tswap_full\t31.95\t+0.7%\t", text)
        self.assertIn("0\tno\t121\tno_swap\t0.0\tnoswap_a\t72\tno_swap\t0.00\ttoo few samples\t", text)
        self.assertIn("k at 4,096 open files: predicted 2.80 MiB, measured 2.732 MiB, error -2.4%", text)

    def test_the_terms(self) -> None:
        t = self.terms
        # k from the rows of 16 and 64 started VMs of the run without swap at each limit: 131.1, 154.9 and 537.2 MiB over 48 VMs.
        self.assertEqual(sorted(t.k_rows), [4096, 65536, 1048576])
        for limit, want in ((4096, 131.1 / 48), (65536, 154.9 / 48), (1048576, 537.2 / 48)):
            self.assertAlmostEqual(t.k_rows[limit], want, places=9, msg=str(limit))
        self.assertEqual((t.k_stop_4096, t.k_stop_65536, t.pagetables, t.sec_pagetables), (2.732, 3.222, 1.145, 1.105))
        self.assertEqual(round(t.slot_bytes, 2), 8.36)
        self.assertEqual(round(t.d_base, 2), float(self.model["swappable_mb_per_vm"]))  # the mean slope that the first prediction took
        self.assertAlmostEqual(t.d_fixed, 2.374, delta=0.001)
        # One value for the jailer's default of 2,048: the column at 4,096 less 2,048 slots.
        self.assertEqual(round(t.k(Setting(fd_limit=2048)), 3), 2.716)
        for s, k, d in ((Setting(touch_mb=12.0), 3.2271, 15.576), (Setting(touch_mb=73.0), 3.2271, 71.726), (DENSE, 1.3788, 39.185),
                        (SPARSE, 2.0813, 3.645), (LARGE, 8.6017, 42.889)):
            self.assertAlmostEqual(t.k(s), k, delta=0.0002, msg=s.key)
            self.assertAlmostEqual(t.d(s), d, delta=0.001, msg=s.key)

    def test_file_a_is_what_the_script_writes(self) -> None:
        kit = self.a["kit_archive_sha256"]
        text = fp.dump(fp.file_a(self.tables, self.shas, kit))
        self.assertEqual(FILE_A.read_text(encoding="utf-8"), text, "run: python3 -m analysis.floor_predict a --results results "
                         "--out results/e2/prediction-a.json")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "e2" / "a.json"
            self.assertEqual(fp.main(["a", "--results", str(RESULTS), "--out", str(out)] + (["--kit-archive-sha256", kit] if kit else [])), 0)
            self.assertEqual(out.read_text(encoding="utf-8"), text)
            # The kit's hash is the one field that comes from outside the pilot's files.
            self.assertEqual(fp.main(["a", "--results", str(RESULTS), "--out", str(out), "--kit-archive-sha256", "ab" * 32]), 0)
            with_kit = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(with_kit["kit_archive_sha256"], "ab" * 32)
            self.assertEqual({k: v for k, v in with_kit.items() if k != "kit_archive_sha256"},
                             {k: v for k, v in self.a.items() if k != "kit_archive_sha256"})
            for bad, words in ((["--kit-archive-sha256", "AB" * 32], "not a SHA-256"), (["--results", tmp], "no file aws-pilots/kvm_cells.csv")):
                err = io.StringIO()
                with redirect_stderr(err):
                    self.assertEqual(fp.main(["a", "--results", str(RESULTS), "--out", str(out)] + bad), 2)
                self.assertIn(words, err.getvalue())
        said = io.StringIO()
        with redirect_stdout(said):
            self.assertEqual(fp.main(["first", "--results", str(RESULTS)]), 0)
        self.assertEqual(said.getvalue(), fp.first_text(self.tables, self.known))

    def test_file_a_names_its_inputs_and_holds_no_leak(self) -> None:
        a = self.a
        self.assertEqual(a["inputs_sha256"], {f"results/aws-pilots/{name}": hashlib.sha256((RESULTS / "aws-pilots" / name).read_bytes()).hexdigest()
                                              for name in ("kvm_cells.csv", "kvm_model.csv", "kvm_rows.csv")})
        self.assertEqual(schema.leak_matches(FILE_A.read_text(encoding="utf-8")), [])
        self.assertIn("kernel_mb_per_vm_if_limit_2048", a["replaces"])
        self.assertRegex(a["kit_archive_sha256"], r"^([0-9a-f]{64})?$")

    def test_what_is_frozen_with_file_a(self) -> None:
        a = self.a
        rule = a["rule"]
        self.assertEqual((rule["band_low_share"], rule["band_batch_vms"], rule["band_high_share_swap_full"], rule["k_tolerance"],
                          rule["swap_tolerance"], rule["swap_full_min_share"], rule["gate_swap_over_need"]),
                         (0.97, 8, 1.03, 0.015, 0.05, 0.99, 1.15))
        self.assertEqual(len(rule["miss"]), 6)
        self.assertIn("swap_peak_mb", rule["miss"][4])
        self.assertEqual(rule["miss"][5], "a run that ended with no OOM kill and with more live VMs than the upper end of band_vms: "
                         "a miss on the count and on the kind")
        self.assertIn("It is its own verdict, reported beside the misses, and it is never a hit", rule["no_stop"])
        self.assertIn("all four parts", rule["parts"])
        # What the label of a cell says: "the stop only" names the parts that are new and the part that repeats a measured value.
        self.assertEqual(list(a["counted"]), ["yes", "stop", "coarse", "no"])
        self.assertIn("a hit on the part k repeats a measured value", a["counted"]["stop"])
        self.assertIn("The count, the kind and the swap are new", a["counted"]["stop"])
        self.assertEqual({kind: (v["count"], v["names"]) for kind, v in a["launches"].items() if kind != "rules"},
                         {"smoke": (1, ["smoke"]), "F": (3, ["f1", "f2", "f3"]), "K": (2, ["k1", "k2"])})
        self.assertEqual(a["launches"]["rules"][:2], ["every launch that starts is reported and scored",
                                                      "the smoke launch's rows are never scored"])
        self.assertEqual(a["frozen"], ["the cells and their order", "the bands", "the miss rule", "the launches and their counts",
                                       "the rules of the launches"])
        self.assertEqual([(c["cell"], c.get("mode", "")) for c in a["control"]["cells"]],
                         [("K0", "husk_probe"), ("K1", "husk_uffd"), ("K2", "husk_uffd"), ("K3", "V2_uffd_noswap"),
                          ("K4", "V2_keepalive_noswap"), ("C0", "")])
        self.assertEqual((a["control"]["husk"]["k_mb"], a["control"]["husk"]["band_k_mb"]), (0.9771, [0.8794, 1.0748]))

    def test_the_cells_of_file_a(self) -> None:
        cells = {c["cell"]: c for c in self.a["cells"]}
        self.assertEqual(list(cells), ["C0", "H1", "H3", "H4a", "H4b", "H4b_s128", "H2b", "H6", "X2", "X1", "G1"])
        self.assertEqual(list(cells), [c.name for c in fp.CELL_PLAN])
        # Live VMs at the stop, what stops the cell, GiB of swap in use.
        want = {"C0": (1587, "floor", 60.3), "H1": (1885, "floor", 71.7), "H3": (1587, "floor", 24.1), "H4a": (1380, "swap_full", 96.0),
                "H4b": (1587, "floor", 111.1), "H4b_s128": (1587, "floor", 111.1), "H2b": (1696, "swap_full", 64.0),
                "H6": (793, "floor", 30.2), "X2": (1230, "floor", 4.4), "X1": (1857, "floor", 71.05), "G1": (595, "floor", 24.9)}
        for name, (vms, kind, swap) in want.items():
            c = cells[name]
            self.assertEqual((round(c["vms"]), c["kind"]), (vms, kind), name)
            self.assertAlmostEqual(c["swap_in_use_gib"], swap, delta=0.06, msg=name)
            # Each cell is the model's stop for its own k and d: the code of the first prediction.
            s = Setting(c["fd_limit"], c["touch_mb"], c["touch"], c["guest_mem_mb"])
            p = fp.stop(c["memory_max_mb"], c["swap_gib"] * 1024, self.terms.k(s), self.terms.d(s))
            self.assertEqual((c["vms"], c["kind"]), (round(p["vms"], 1), p["kind"]), name)
        # H1, H2b and H6 take their k from a pilot run at (or next to) their own setting: held out for the stop only.
        self.assertEqual({c["cell"]: c["counted"] for c in cells.values() if c["counted"] != "yes"},
                         {"C0": "no", "H1": "stop", "H2b": "stop", "H6": "stop", "G1": "coarse"})
        self.assertEqual((cells["H2b"]["setting"], cells["H2b"]["k_mb"]), ("fd4096_touch36.5scattered_guest672", 2.7313))
        self.assertEqual((cells["H6"]["setting"], cells["H6"]["k_mb"], cells["H6"]["d_mb"]),
                         (cells["C0"]["setting"], cells["C0"]["k_mb"], cells["C0"]["d_mb"]))
        for name, c in cells.items():
            low, high = c["band_vms"]
            if c["kind"] == "swap_full":
                # Too little swap for the floor, and a band with two equal sides.
                self.assertLessEqual(c["swap_over_need"], 0.9, name)
                self.assertAlmostEqual(c["vms"] - low, high - c["vms"], delta=0.11, msg=name)
            else:
                # Room at the floor: the swap is sized from the prediction. The band ends one batch above the floor.
                self.assertGreaterEqual(c["swap_over_need"], 1.15 if name == "H4b_s128" else 1.3, name)
                self.assertAlmostEqual(high - c["vms"], 8, delta=0.06, msg=name)
        # H1: the model file's old 1,839 VMs is inside the band of the count, and its 2.784 MiB is outside the band of k.
        self.assertEqual((cells["H1"]["band_vms"], cells["H1"]["band_k_mb"]), ([1820.8, 1893.4], [2.6749, 2.7564]))
        self.assertTrue(1820.8 <= 1839 <= 1893.4)
        self.assertGreater(float(self.model["kernel_mb_per_vm_if_limit_2048"]), cells["H1"]["band_k_mb"][1])

    def test_the_two_cells_on_the_touched_regions(self) -> None:
        cells = {c["cell"]: c for c in self.a["cells"]}
        other = {"what": "k does not follow the regions that the touch reaches", "k_mb": 3.2271, "vms": 793.3}
        self.assertEqual([name for name, c in cells.items() if "other_reading" in c], ["X2", "X1"])
        # X2, a scattered touch of half a MiB at half the memory limit: a point value, far from the other reading's 793 (H6).
        x2 = cells["X2"]
        self.assertEqual((x2["memory_max_mb"], x2["touch_mb"], x2["touch"], x2["k_mb"], x2["band_vms"], x2["other_reading"]),
                         (2560, 0.5, "scattered", 2.0813, [1185.1, 1238.0], other))
        self.assertNotIn("bracket", x2)
        self.assertEqual((cells["H6"]["memory_max_mb"], round(cells["H6"]["vms"], 1), cells["H6"]["band_vms"][1]), (2560, 793.3, 801.3))
        # X1, dense touches: a bracket. The stop is at most the formula's and at least the stop for the mean k of the two readings.
        x1 = cells["X1"]
        self.assertIn("no point value", x1["bracket"])
        self.assertEqual((x1["k_mb"], x1["band_k_mb"], x1["band_vms"], x1["other_reading"]),
                         (1.3788, [1.3581, 2.3029], [1111.6, 1864.7], other))
        self.assertAlmostEqual(x1["band_k_mb"][1], (x1["k_mb"] + other["k_mb"]) / 2, delta=0.0001)
        self.assertAlmostEqual(x1["band_vms"][0], 2560 / x1["band_k_mb"][1], delta=0.1)
        self.assertGreater(x1["band_vms"][0], cells["H6"]["band_vms"][1] + 300)
        # No cell at 4,096 open files but the swap-full one, and none with both changes at once.
        self.assertNotIn("H2", cells)
        self.assertNotIn("H5", cells)


if __name__ == "__main__":
    unittest.main()
