"""The whole memory.stat, the matching /proc/meminfo lines and the KVM slab
caches reach the samples file and the contract row."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from benchmarks import mem_harness as mh
from tests.test_mem_harness_common import MockRun

FIX = Path(__file__).resolve().parent / "fixtures" / "mem_harness"
MIB = 1024 * 1024


def stat_file_fields(path: Path) -> dict[str, int]:
    """Read the fixture with code that shares nothing with the parser under test.
    The kernel's file has sizes in bytes; a sample has them in KiB, rounded down."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, value = line.split(" ")
        out[name] = int(value) // 1024 if name in SIZE_FIELDS else int(value)
    return out


# The fields of the fixture that are sizes, written out here and not taken from the code.
SIZE_FIELDS = (
    "anon file kernel kernel_stack pagetables sec_pagetables percpu sock vmalloc shmem zswap "
    "zswapped file_mapped file_dirty file_writeback swapcached anon_thp file_thp shmem_thp "
    "inactive_anon active_anon inactive_file active_file unevictable slab_reclaimable "
    "slab_unreclaimable slab hugetlb"
).split()


def row_key(name: str) -> str:
    """The contract row's column for a memory.stat field: a size names its unit."""
    return f"memstat_{name}_kb" if name in SIZE_FIELDS else f"memstat_{name}"


class SampleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.want = stat_file_fields(FIX / "cgroup" / "memory.stat")
        self.sample = mh.sample_cgroup(FIX / "cgroup", FIX / "proc")

    def test_sample_carries_every_field_of_the_file(self) -> None:
        self.assertEqual(len(self.want), 71)
        self.assertEqual(self.sample["stat"], self.want)
        self.assertEqual(self.sample["stat_unparsed"], [])
        for name in ("sec_pagetables", "kernel_stack", "percpu", "vmalloc",
                     "slab_reclaimable", "slab_unreclaimable", "pagetables", "kernel"):
            self.assertIn(name, self.sample["stat"])

    def test_row_carries_every_field_of_the_file(self) -> None:
        row = mh.memstat_row_columns(self.sample)
        for name, value in self.want.items():
            self.assertEqual(row[row_key(name)], value, name)
        self.assertEqual(sum(1 for k in row if k.startswith("memstat_")), len(self.want))

    def test_cgroup_limits_and_events(self) -> None:
        s = self.sample
        self.assertEqual(s["cg"], "cgroup")
        self.assertEqual(s["procs"], 463)
        self.assertEqual(s["memory_max"], 5120 * 1024)   # sizes are in KiB
        self.assertEqual(s["memory_high"], -1)
        self.assertEqual(s["swap_max"], 32768 * 1024)
        self.assertEqual(s["zswap_max"], -1)
        self.assertEqual(s["events"]["oom_kill"], 2)
        self.assertEqual(s["swap_events"], {"high": 0, "max": 0, "fail": 0})
        self.assertEqual(s["pressure"]["some"]["avg10"], 9.17)
        self.assertEqual(s["pressure"]["full"]["total"], 4636687.0)
        self.assertRegex(s["t"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")

    def test_host_lines(self) -> None:
        host = self.sample["host"]
        for key in ("PageTables_kb", "SecPageTables_kb", "KernelStack_kb", "Percpu_kb",
                    "VmallocUsed_kb", "Slab_kb", "SReclaimable_kb", "SUnreclaim_kb",
                    "SwapTotal_kb", "SwapFree_kb", "MemAvailable_kb"):
            self.assertIn(key, host["meminfo"])
        self.assertEqual(host["meminfo"]["SecPageTables_kb"], 544312)
        self.assertEqual(host["meminfo"]["HugePages_Total"], 0)
        self.assertNotIn("nr_free_pages", host["vmstat"])
        self.assertEqual(host["vmstat"]["pswpout"], 7212102)
        self.assertEqual(host["kvm_slabs"]["kvm_vcpu"],
                         {"active_objs": 634, "num_objs": 636, "kb": 636 * 9344 // 1024})
        self.assertEqual(sorted(host["kvm_slabs"]),
                         ["kvm_gmem_inode_cache", "kvm_mmu_page_header", "kvm_vcpu", "x86_emulator"])
        row = mh.memstat_row_columns(self.sample)
        self.assertEqual(row["kvmslab_kvm_vcpu_kb"], 636 * 9344 // 1024)
        self.assertEqual(row["meminfo_secpagetables_kb"], 544312)  # the contract's form of SecPageTables_kb

    def test_csv_columns(self) -> None:
        cols = mh.memstat_csv_columns(self.sample)
        self.assertEqual(cols["sec_pagetables_mb"], round(527503360 / MIB, 1))
        self.assertEqual(cols["vmalloc_mb"], round(3889233920 / MIB, 1))
        self.assertEqual(cols["swap_cur_mb"], round(18578104320 / MIB, 1))
        for name in cols:
            self.assertIn(name, mh.DENSITY_NEW_COLUMNS)

    def test_unknown_field_and_bad_line(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cg = Path(td) / "cg"
            shutil.copytree(FIX / "cgroup", cg)
            with (cg / "memory.stat").open("a", encoding="utf-8") as f:
                f.write("field_of_a_future_kernel 4096\nbroken_line not_a_number\nthree part line\n\n")
            s = mh.sample_cgroup(cg, FIX / "proc")
            # A field the harness does not know as a size or a count is named, not written:
            # its unit is not known, and a results file holds no byte count.
            self.assertNotIn("field_of_a_future_kernel", s["stat"])
            self.assertEqual(len(s["stat"]), 71)
            self.assertEqual(s["stat_unparsed"], ["broken_line", "three", "field_of_a_future_kernel"])

    def test_missing_cgroup_gives_an_empty_sample(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            s = mh.sample_cgroup(Path(td) / "none", Path(td) / "none")
            self.assertEqual(s["stat"], {})
            self.assertIsNone(s["memory_current"])
            self.assertEqual(s["procs"], 0)
            self.assertEqual(s["host"], {"meminfo": {}, "vmstat": {}, "kvm_slabs": {}})
            self.assertEqual(mh.memstat_csv_columns(s)["sec_pagetables_mb"], 0.0)


class MockDensitySamplesTest(unittest.TestCase):
    def test_every_sampling_step_writes_the_whole_stat(self) -> None:
        want = stat_file_fields(FIX / "cgroup" / "memory.stat")
        real = mh.sample_cgroup
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mh, "sample_cgroup", lambda _dir: real(FIX / "cgroup", FIX / "proc")):
            run = MockRun(td, max_vms=32).run()
            self.assertEqual(run.rc, 0)
            row = run.jsonl("density.jsonl")[0]
            samples = run.jsonl("density-samples.jsonl")
            # One sample before the first launch, milestones 8, 16, 24, 32, the final
            # row, and one after cleanup (mock: no settle wait, so no after_settle).
            self.assertEqual([s["n_ok"] for s in samples], [0, 8, 16, 24, 32, 32, 32])
            self.assertEqual([s["seq"] for s in samples], list(range(7)))
            self.assertEqual([s["status"] for s in samples],
                             ["before_launch", "ok", "ok", "ok", "ok", "CAP_OK:32/32", "after_cleanup"])
            for s in samples:
                self.assertEqual(s["schema"], "copack-density-samples/2")
                self.assertEqual(s["run_id"], row["run_id"])
                self.assertEqual(s["stat"], want)
                self.assertIn("SecPageTables_kb", s["host"]["meminfo"])
                self.assertIn("kvm_vcpu", s["host"]["kvm_slabs"])
            self.assertEqual(row["samples"], 7)
            for name, value in want.items():
                self.assertEqual(row[row_key(name)], value, name)
            self.assertEqual(row["kvmslab_kvm_vcpu_kb"], 636 * 9344 // 1024)
            self.assertEqual(row["kvmslab_after_kvm_vcpu_kb"], 636 * 9344 // 1024)
            last = run.csv_rows()[-1]
            self.assertEqual(last["sec_pagetables_mb"], "503.1")
            self.assertEqual(last["kernel_stack_mb"], "21.4")

    def test_mock_run_without_a_cgroup_still_samples(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td).run()
            samples = run.jsonl("density-samples.jsonl")
            self.assertEqual(len(samples), 5)
            self.assertEqual(samples[0]["stat"], {})
            self.assertEqual(run.csv_rows()[-1]["sec_pagetables_mb"], "0.0")


if __name__ == "__main__":
    unittest.main()
