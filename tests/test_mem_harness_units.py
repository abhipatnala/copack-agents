"""Sizes in KiB, numbers checked as text, decimals with at most 6 places.

A results file holds no byte count, so a whole number of 12 digits in a
committed file is always a true finding for the leak scan.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from benchmarks import mem_harness as mh
from copack_agents import leak_check
from tests.test_mem_harness_common import D12, MockRun, env

FIX = Path(__file__).resolve().parent / "fixtures" / "mem_harness"
GIB = 1024 ** 3


def whole_12_digit_number(text: str) -> re.Match[str] | None:
    """A whole number of 12 digits in a text, by the shared leak rule and its bounds.
    A number ends where no letter and no digit follows. So 12 digits inside an id of
    hex characters are no number: a run id is `density-` and 16 random hex characters."""
    return re.search(leak_check.ACCOUNT_RULE, text)


def cgroup_with(td: str, **files: str) -> Path:
    cg = Path(td) / "cg"
    shutil.copytree(FIX / "cgroup", cg)
    for name, text in files.items():
        (cg / name.replace("_", ".")).write_text(text, encoding="utf-8")
    return cg


class KibTest(unittest.TestCase):
    def test_swap_limits_of_96_and_128_gib_give_a_sample_the_check_accepts(self) -> None:
        for gib in (96, 128):
            with self.subTest(gib=gib), tempfile.TemporaryDirectory() as td, \
                    env(COPACK_LEAK_PATTERNS_FILE=None):
                self.assertEqual(len(str(gib * GIB)), 12)  # the byte count has 12 digits
                cg = cgroup_with(td, memory_swap_max=f"{gib * GIB}\n")
                sample = mh.sample_cgroup(cg, FIX / "proc")
                self.assertEqual(sample["swap_max"], gib * 1024 * 1024)
                self.assertEqual(sample["size_unit"], "KiB")
                mh.leak_check(sample)
                w = mh.RunsWriter(str(Path(td) / "runs"), "DRY", raw_dir=Path(td) / "raw")
                self.assertTrue(w.append_or_rescue("density-samples.jsonl", sample))
                self.assertEqual(w.rescued, 0)

    def test_every_size_is_whole_kib_and_limits_and_counts_stay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cg = cgroup_with(td, memory_current="5368528897\n", memory_high="max\n")
            s = mh.sample_cgroup(cg, FIX / "proc")
        self.assertEqual(s["memory_current"], 5368528897 // 1024)  # rounded down
        self.assertEqual(s["memory_high"], -1)                      # a limit that is not set
        self.assertEqual(s["zswap_max"], -1)
        self.assertEqual(s["memory_max"], 5120 * 1024)
        self.assertEqual(s["stat"]["kernel"], 5360603136 // 1024)
        self.assertEqual(s["stat"]["sec_pagetables"], 527503360 // 1024)
        self.assertEqual(s["stat"]["pgfault"], 5297372)             # a count stays a count
        self.assertEqual(s["events"]["oom_kill"], 2)
        self.assertEqual(s["host"]["kvm_slabs"]["kvm_vcpu"],
                         {"active_objs": 634, "num_objs": 636, "kb": 636 * 9344 // 1024})
        self.assertEqual(mh.kib(None), None)
        self.assertEqual(mh.kib(1023), 0)
        self.assertEqual(mh.SAMPLES_SCHEMA, "copack-density-samples/2")

    def test_every_field_of_the_fixture_is_a_known_size_or_count(self) -> None:
        s = mh.sample_cgroup(FIX / "cgroup", FIX / "proc")
        self.assertEqual(s["stat_unparsed"], [])
        self.assertEqual(len(s["stat"]), 71)
        sizes = [k for k in s["stat"] if k in mh.MEMSTAT_SIZE_KEYS]
        self.assertEqual(len(sizes), 28)

    def test_an_unknown_memory_stat_key_is_not_written_as_a_size(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cg = cgroup_with(td)
            with (cg / "memory.stat").open("a", encoding="utf-8") as f:
                f.write(f"field_of_a_future_kernel {128 * GIB}\n")  # a byte count of 12 digits
            s = mh.sample_cgroup(cg, FIX / "proc")
        self.assertNotIn("field_of_a_future_kernel", s["stat"])
        self.assertEqual(s["stat_unparsed"], ["field_of_a_future_kernel"])
        row = mh.memstat_row_columns(s)
        self.assertFalse([k for k in row if "future" in k])
        with env(COPACK_LEAK_PATTERNS_FILE=None):
            mh.leak_check(s)  # its 12-digit value is nowhere in the sample

    def test_row_columns_name_their_unit(self) -> None:
        row = mh.memstat_row_columns(mh.sample_cgroup(FIX / "cgroup", FIX / "proc"))
        self.assertEqual(row["memstat_kernel_kb"], 5360603136 // 1024)
        self.assertEqual(row["memstat_pgfault"], 5297372)
        self.assertNotIn("memstat_kernel", row)
        self.assertEqual(row["kvmslab_kvm_vcpu_kb"], 636 * 9344 // 1024)
        self.assertFalse([k for k in row if k.endswith("_bytes")])
        # The CSV's columns stay in MiB, with the values they had.
        cols = mh.memstat_csv_columns(mh.sample_cgroup(FIX / "cgroup", FIX / "proc"))
        self.assertEqual(cols["sec_pagetables_mb"], 503.1)
        self.assertEqual(cols["swap_cur_mb"], round(18578104320 / 1024 ** 2, 1))


class NumberCheckTest(unittest.TestCase):
    def test_a_whole_number_of_12_digits_is_refused_as_a_number_and_as_a_string(self) -> None:
        with env(COPACK_LEAK_PATTERNS_FILE=None):
            self.assertEqual((len(str(96 * GIB)), len(str(128 * GIB))), (12, 12))
            for value in (96 * GIB, str(96 * GIB), float(96 * GIB), -128 * GIB):
                with self.subTest(value=value):
                    with self.assertRaises(ValueError):
                        mh.leak_check({"host": {"x": value}}, where="sample")
            for value in (10307921510, 1030792151040, 100663296, True, None):  # 11 and 13 digits pass
                mh.leak_check({"x": value})
            with tempfile.TemporaryDirectory() as td:
                w = mh.RunsWriter(str(Path(td) / "runs"), "DRY", raw_dir=Path(td) / "raw")
                self.assertFalse(w.append_or_rescue("density-samples.jsonl", {"swap_max": 96 * GIB}))
                self.assertEqual(w.rescued, 1)
                self.assertFalse((Path(td) / "runs" / "DRY" / "density-samples.jsonl").exists())

    def test_a_decimal_with_12_places_is_accepted_after_rounding(self) -> None:
        with tempfile.TemporaryDirectory() as td, env(COPACK_LEAK_PATTERNS_FILE=None):
            w = mh.RunsWriter(str(Path(td) / "runs"), "DRY", raw_dir=Path(td) / "raw")
            long_decimal = float("0." + D12)  # 12 places
            self.assertEqual(len(repr(long_decimal)), 14)
            w.append("x.jsonl", {"v": long_decimal, "nested": {"p": [1 + 1e-12, 2]}})
            line = (Path(td) / "runs" / "DRY" / "x.jsonl").read_text(encoding="utf-8")
            self.assertEqual(json.loads(line), {"v": 0.123457, "nested": {"p": [1.0, 2]}})
            # A written decimal has at most 6 places, so no check has to judge a longer one.
            mh.leak_check({"v": mh.round_decimals(long_decimal)})
            with self.assertRaises(ValueError):
                mh.leak_check(D12 + ".5")
        self.assertEqual(mh.round_decimals({"a": 1.23456789, "b": "1.23456789", "c": 7}),
                         {"a": 1.234568, "b": "1.23456789", "c": 7})


class MockRunUnitsTest(unittest.TestCase):
    def test_the_check_of_a_runs_files_takes_a_number_and_not_a_part_of_an_id(self) -> None:
        # 12 digits between two hex letters, at the start or at the end of a hex id: no number.
        for text in (f"run_id,mode\ndensity-a{D12}bcd,V2_uffd_noswap\n", f'"run_id": "density-{D12}abcd"',
                     f"density-abcd{D12}\n", f"0.{D12}"):
            self.assertIsNone(whole_12_digit_number(text), text)
        # A whole number of 12 digits in a file of a run is still found.
        for text in (f"swap_max,{D12},x\n", f'"swap_max": {D12}}}', f"owner={D12}\n", f"id-{D12}\n", D12):
            self.assertIsNotNone(whole_12_digit_number(text), text)

    def test_no_file_of_a_run_holds_a_12_digit_number(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--verify-sweep", "full", modes=("S_swap_golden", "V2_uffd_noswap"),
                          max_vms=32).run_with_swap(128)
            self.assertEqual(run.rc, 0)
            self.assertEqual(run.raw_files()[0].name.startswith("console-"), True)
            self.assertEqual([p.name for p in run.raw_files() if p.name.startswith("rescued-")], [])
            files = [run.csv_path, run.csv_path.with_suffix(".summary.json"),
                     *sorted((Path(td) / "runs" / "DRY").iterdir())]
            self.assertEqual(len(files), 5)
            for f in files:
                self.assertIsNone(whole_12_digit_number(f.read_text()), f.name)
            for s in run.jsonl("density-samples.jsonl"):
                self.assertEqual((s["schema"], s["size_unit"]), ("copack-density-samples/2", "KiB"))
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual(row["swap_max_mb"], 128 * 1024)


if __name__ == "__main__":
    unittest.main()
