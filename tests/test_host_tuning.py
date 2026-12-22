"""The tuned swap settings are applied, read back, and restored (E-MEM-2, E-MEM-2b).

Every test works on a stand-in tree of kernel files in a scratch folder. No
test writes a real kernel file.
"""

from __future__ import annotations

import errno
import json
import os
import signal
import stat as statmod
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from benchmarks import host_tuning as ht
from tests.test_mem_harness_common import MockRun

REPO = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
START = {
    "sys/module/zswap/parameters/enabled": "N",
    "sys/kernel/mm/ksm/run": "0",
    "sys/kernel/mm/ksm/advisor_mode": "none",
    "sys/kernel/mm/ksm/pages_sharing": "0",
    "sys/kernel/mm/lru_gen/enabled": "0x0007",
    "proc/sys/vm/page-cluster": "3",
    "proc/sys/vm/swappiness": "60",
    "cgroup/memory.max": str(5120 * MIB),
    "cgroup/memory.high": "max",
    "cgroup/memory.zswap.max": "max",
    "cgroup/memory.reclaim": "",
    "cgroup/memory.current": "0",
    "cgroup/memory.pressure": "some avg10=0.00 avg60=0.00 avg300=0.00 total=0",
}
# What the cell "all" leaves in the files during the cell.
ALL_ON = {
    "sys/module/zswap/parameters/enabled": "Y",
    "sys/kernel/mm/ksm/run": "1",
    "sys/kernel/mm/ksm/advisor_mode": "scan-time",
    "sys/kernel/mm/lru_gen/enabled": "0",
    "proc/sys/vm/page-cluster": "0",
    "proc/sys/vm/swappiness": "100",
    "cgroup/memory.high": str(4864 * MIB),
    "cgroup/memory.zswap.max": str(1024 * MIB),
}
# The files that each setting changes.
CHANGES = {
    "zswap": {"sys/module/zswap/parameters/enabled": "Y"},  # memory.zswap.max stays "max"
    "zswap_cap": {"sys/module/zswap/parameters/enabled": "Y", "cgroup/memory.zswap.max": str(1024 * MIB)},
    "memhigh": {"cgroup/memory.high": str(4864 * MIB)},
    "zswap_memhigh": {"sys/module/zswap/parameters/enabled": "Y",
                      "cgroup/memory.zswap.max": str(1024 * MIB), "cgroup/memory.high": str(4864 * MIB)},
    "noreadahead": {"proc/sys/vm/page-cluster": "0"},
    "swappiness100": {"proc/sys/vm/swappiness": "100"},
    "ksm": {"sys/kernel/mm/ksm/run": "1", "sys/kernel/mm/ksm/advisor_mode": "scan-time"},
    "nomglru": {"sys/kernel/mm/lru_gen/enabled": "0"},
    "swapdrive": {},
    "all": ALL_ON,
    "reclaim_psi": {},
    "all8": ALL_ON,  # the same files as "all": the swap-drive check writes none
}
# The eight settings that all8 turns on.
EIGHT = ("zswap", "zswap_cap", "memhigh", "zswap_memhigh", "noreadahead", "swappiness100", "ksm", "nomglru")


class Tree:
    """A stand-in for /sys, /proc and one cgroup folder, with two drives."""

    def __init__(self, tmp: str, swap_on_data_drive: bool = False) -> None:
        self.root = Path(tmp) / "tree"
        for rel, text in START.items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + "\n", encoding="utf-8")
        self.data = self.root / "data"
        self.data.mkdir()
        self.swapfile = self.root / "swapfile"
        self.swapfile.write_text("", encoding="utf-8")
        (self.root / "proc" / "swaps").write_text(
            f"Filename\t\t\t\tType\t\tSize\t\tUsed\t\tPriority\n{self.swapfile}  file\t\t100\t\t0\t\t-2\n",
            encoding="utf-8",
        )
        # Drive nvme1n1 holds the data; partition 1 of drive nvme2n1 holds the swap file.
        block = self.root / "sys" / "dev" / "block"
        block.mkdir(parents=True)
        whole = self.root / "sys" / "devices" / "nvme1n1"
        part = self.root / "sys" / "devices" / "nvme2n1" / "nvme2n1p1"
        whole.mkdir(parents=True)
        part.mkdir(parents=True)
        (part / "partition").write_text("1\n", encoding="utf-8")
        (block / "259:1").symlink_to(whole)
        (block / "259:5").symlink_to(part)
        self.devs = {str(self.data): os.makedev(259, 1),
                     str(self.swapfile): os.makedev(259, 1 if swap_on_data_drive else 5)}
        self.journal = Path(tmp) / "journal.json"
        self.merge_calls: list[bool] = []

    def stat(self, path: str) -> SimpleNamespace:
        return SimpleNamespace(st_mode=statmod.S_IFREG, st_dev=self.devs[path], st_rdev=0)

    def merge(self, on: bool) -> str:
        self.merge_calls.append(on)
        return "1" if on else "0"

    def cell(self, setting: str, **kwargs: object) -> ht.TunedCell:
        args: dict[str, object] = dict(
            journal=self.journal, sys_root=self.root / "sys", proc_root=self.root / "proc",
            cgroup_dir=self.root / "cgroup", memory_max_mb=5120, data_dir=self.data,
            merge=self.merge, stat=self.stat,
        )
        args.update(kwargs)
        return ht.TunedCell(setting, **args)  # type: ignore[arg-type]

    def values(self, part: str = "") -> dict[str, str]:
        """Every stand-in kernel file with its text (only sys/ and proc/ with part="host")."""
        out = {}
        for rel in START:
            if part == "host" and rel.startswith("cgroup/"):
                continue
            if (self.root / rel).exists():  # a test may take a file away
                out[rel] = (self.root / rel).read_text(encoding="utf-8").strip()
        return out

    def cli(self, *args: str) -> list[str]:
        return [sys.executable, "-m", "benchmarks.host_tuning", *args,
                "--journal", str(self.journal), "--root", str(self.root)]

    def use_real_stat(self) -> None:
        """For a child process, which uses the real os.stat: name a swap area on
        another filesystem than the scratch folder, and give both filesystems a
        drive in the stand-in tree."""
        other = "/dev/null"
        block = self.root / "sys" / "dev" / "block"
        for path, name in ((str(self.data), "standin_data"), (other, "standin_swap")):
            dev = os.stat(path).st_dev
            drive = self.root / "sys" / "devices" / name
            drive.mkdir()
            link = block / f"{os.major(dev)}:{os.minor(dev)}"
            link.unlink(missing_ok=True)  # the scratch folder's real number may be one of the tree's
            link.symlink_to(drive)
        (self.root / "proc" / "swaps").write_text(f"Filename Type Size Used Priority\n{other} file 100 0 -2\n",
                                                  encoding="utf-8")


class ApplyAndRestoreTest(unittest.TestCase):
    def test_all_is_applied_read_back_into_the_columns_and_restored(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            before = tree.values()
            cell = tree.cell("all")
            cols = cell.set_up()
            self.assertEqual(tree.values(), {**before, **ALL_ON})
            self.assertEqual(
                {k: v for k, v in cols.items() if k not in ("tuned_reclaim_writes", "tuned_reclaim_errors",
                                                             "tuned_reclaim_asked_mb")},
                {"tuned_setting": "all", "tuned_applied": 1, "tuned_restored": 0,
                 "tuned_zswap_enabled": "Y", "tuned_zswap_max": str(1024 * MIB),
                 "tuned_memory_high": str(4864 * MIB), "tuned_page_cluster": "0",
                 "tuned_swappiness": "100", "tuned_ksm_run": "1", "tuned_ksm_advisor": "scan-time",
                 "tuned_lru_gen": "0", "tuned_ksm_merge": "1", "tuned_ksm_sharing_max": 0,
                 "tuned_swap_disk": "nvme2n1", "tuned_data_disk": "nvme1n1"},
            )
            # The journal holds the old values of the host's files, and no cgroup file.
            saved = json.loads(tree.journal.read_text(encoding="utf-8"))
            self.assertEqual(saved["was"], {
                "zswap_enabled": "N", "page_cluster": "3", "swappiness": "60",
                "ksm_run": "0", "ksm_advisor": "none", "lru_gen": "0x0007",
            })
            self.assertEqual(statmod.S_IMODE(tree.journal.stat().st_mode), 0o600)
            end = cell.tear_down()
            self.assertEqual(tree.values(), before)
            self.assertFalse(tree.journal.exists())
            self.assertEqual((end["tuned_restored"], end["tuned_swappiness"]), (1, "100"))
            self.assertEqual(tree.merge_calls, [True, False])
            cell.tear_down()  # a second call does nothing
            self.assertEqual(tree.merge_calls, [True, False])

    def test_each_setting_changes_its_own_files_only(self) -> None:
        self.assertEqual(set(CHANGES), set(ht.SETTINGS))
        for setting, changed in CHANGES.items():
            with self.subTest(setting=setting), tempfile.TemporaryDirectory() as td:
                tree = Tree(td)
                before = tree.values()
                with tree.cell(setting) as cell:
                    self.assertEqual(tree.values(), {**before, **changed})
                    cols = cell.columns()
                    # A knob that the setting leaves alone is in the row as the host has it.
                    for rel, name in (("proc/sys/vm/swappiness", "tuned_swappiness"),
                                      ("proc/sys/vm/page-cluster", "tuned_page_cluster")):
                        self.assertEqual(cols[name], changed.get(rel, before[rel]))
                self.assertEqual(tree.values(), before)
                self.assertFalse(tree.journal.exists())

    def test_all8_is_the_union_of_the_eight_with_the_zswap_cap(self) -> None:
        union: dict[str, set[str]] = {}
        for setting in EIGHT:
            for name, value in ht.SETTINGS[setting]:
                union.setdefault(name, set()).add(value)
        all8 = dict(ht.SETTINGS["all8"])
        self.assertEqual(len(all8), len(ht.SETTINGS["all8"]))  # no part twice
        self.assertEqual(set(all8), set(union))
        # Only memory.zswap.max has two values among the eight; all8 takes the cap.
        self.assertEqual({n: v for n, v in union.items() if len(v) > 1},
                         {"zswap_max": {"max", str(ht.ZSWAP_CAP_MB * MIB)}})
        self.assertEqual(all8["zswap_max"], str(ht.ZSWAP_CAP_MB * MIB))
        for name, values in union.items():
            if name != "zswap_max":
                self.assertEqual({all8[name]}, values, name)
        # It is "all" without the swap-drive check.
        self.assertEqual(ht.SETTINGS["all8"], tuple(p for p in ht.SETTINGS["all"] if p[0] != "swap_drive"))
        self.assertNotIn("swap_drive", all8)
        self.assertNotIn("reclaim", all8)

    def test_all8_is_applied_read_back_and_restored(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            before = tree.values()
            cell = tree.cell("all8")
            cols = cell.set_up()
            self.assertEqual(tree.values(), {**before, **ALL_ON})
            self.assertEqual(
                {k: v for k, v in cols.items() if k.startswith("tuned_") and not k.startswith("tuned_reclaim")},
                {"tuned_setting": "all8", "tuned_applied": 1, "tuned_restored": 0,
                 "tuned_zswap_enabled": "Y", "tuned_zswap_max": str(1024 * MIB),
                 "tuned_memory_high": str(4864 * MIB), "tuned_page_cluster": "0",
                 "tuned_swappiness": "100", "tuned_ksm_run": "1", "tuned_ksm_advisor": "scan-time",
                 "tuned_lru_gen": "0", "tuned_ksm_merge": "1", "tuned_ksm_sharing_max": 0,
                 "tuned_swap_disk": "", "tuned_data_disk": ""},  # no drive check
            )
            saved = json.loads(tree.journal.read_text(encoding="utf-8"))
            self.assertEqual(saved["was"], {
                "zswap_enabled": "N", "page_cluster": "3", "swappiness": "60",
                "ksm_run": "0", "ksm_advisor": "none", "lru_gen": "0x0007",
            })
            end = cell.tear_down()
            self.assertEqual(tree.values(), before)
            self.assertFalse(tree.journal.exists())
            self.assertEqual(end["tuned_restored"], 1)
            self.assertEqual(tree.merge_calls, [True, False])

    def test_all8_runs_with_swap_on_the_data_drive(self) -> None:
        # Unlike "all", all8 keeps swap on the cell's own drive.
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td, swap_on_data_drive=True)
            before = tree.values()
            with tree.cell("all8"):
                self.assertEqual(tree.values(), {**before, **ALL_ON})
            self.assertEqual(tree.values(), before)

    def test_all8_refused_halfway_puts_every_value_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            before = tree.values()
            real_put = ht._put

            def deaf_kernel(path: Path, text: str) -> None:
                if path.name != "enabled" or "lru_gen" not in str(path):  # the last file of all8
                    real_put(path, text)

            with mock.patch.object(ht, "_put", side_effect=deaf_kernel):
                with self.assertRaises(ht.SettingRefused) as caught:
                    tree.cell("all8").set_up()
            self.assertIn("lru_gen", str(caught.exception))
            self.assertEqual(tree.values(), before)  # the seven files written before it are back
            self.assertFalse(tree.journal.exists())
            self.assertEqual(tree.merge_calls, [])  # the process flag comes after the files

    def test_a_refusal_whose_restore_fails_names_what_is_left_changed(self) -> None:
        # Two failures at once: the kernel keeps its old lru_gen (the refusal), and
        # then the old swappiness cannot be written back.
        for setting in ("all", "all8"):
            with self.subTest(setting=setting), tempfile.TemporaryDirectory() as td:
                tree = Tree(td)
                before = tree.values()
                real_put = ht._put

                def two_failures(path: Path, text: str) -> None:
                    if "lru_gen" in str(path):
                        return
                    if path.name == "swappiness" and text == "60":
                        raise OSError(errno.EACCES, os.strerror(errno.EACCES))
                    real_put(path, text)

                with mock.patch.object(ht, "_put", side_effect=two_failures):
                    with self.assertRaises(ht.SettingRefused) as caught:
                        tree.cell(setting).set_up()
                line = str(caught.exception)
                self.assertNotIn("\n", line)
                self.assertIn("lru_gen", line)
                self.assertIn("then could not restore swappiness", line)
                self.assertIn(str(tree.journal), line)
                self.assertTrue(tree.journal.exists())  # kept for the restore command
                self.assertEqual(tree.values(), {**before, "proc/sys/vm/swappiness": "100"})

    def test_the_kernel_text_forms_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "advisor_mode"
            path.write_text("none [scan-time]\n", encoding="utf-8")
            self.assertEqual(ht._text(path), "scan-time")
        self.assertTrue(ht.same("0", "0x0000"))
        self.assertTrue(ht.same("0x0007", "0x0007"))
        self.assertFalse(ht.same("0", "0x0007"))
        self.assertTrue(ht.same("max", "max"))
        self.assertFalse(ht.same("Y", "N"))

    def test_a_dead_cell_is_restored_by_the_next_set_up(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            before = tree.values("host")
            tree.cell("all").set_up()  # this cell never reaches its tear-down
            self.assertTrue(tree.journal.exists())
            nxt = tree.cell("swappiness100")
            nxt.set_up()
            self.assertEqual(tree.values("host"), {**before, "proc/sys/vm/swappiness": "100"})
            nxt.tear_down()
            self.assertEqual(tree.values("host"), before)
            self.assertFalse(tree.journal.exists())

    def test_pressure_loop_runs_during_the_cell_and_stops_after(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            (tree.root / "cgroup" / "memory.current").write_text(f"{512 * MIB}\n", encoding="utf-8")
            cell = tree.cell("reclaim_psi")
            cell.set_up()
            assert cell._reclaimer is not None
            cell._reclaimer.step()  # one step by hand: the loop's own period is 1 s
            cols = cell.tear_down()
            self.assertGreaterEqual(cols["tuned_reclaim_writes"], 1)
            self.assertGreater(cols["tuned_reclaim_asked_mb"], 0.0)
            self.assertFalse(cell._reclaimer._thread.is_alive())  # type: ignore[union-attr]


class RefusalTest(unittest.TestCase):
    def assert_refused(self, tree: Tree, cell: ht.TunedCell, *needles: str) -> str:
        before = tree.values()
        with self.assertRaises(ht.SettingRefused) as caught:
            cell.set_up()
        line = str(caught.exception)
        self.assertNotIn("\n", line)
        for needle in needles:
            self.assertIn(needle, line)
        self.assertEqual(tree.values(), before)  # nothing is left changed
        self.assertFalse(tree.journal.exists())
        self.assertEqual(cell.columns()["tuned_applied"], 0)
        cell.tear_down()  # harmless after a refusal
        return line

    def test_a_missing_kernel_file_refuses_before_any_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            gone = tree.root / "sys" / "kernel" / "mm" / "lru_gen" / "enabled"
            gone.unlink()
            with mock.patch.object(ht, "_put", side_effect=AssertionError("a write")):
                with self.assertRaises(ht.SettingRefused) as caught:
                    tree.cell("all").set_up()
            line = str(caught.exception)
            self.assertNotIn("\n", line)
            self.assertIn(str(gone), line)
            self.assertIn("in the kernel from 6.1", line)
            self.assertFalse(gone.exists())  # the missing file was not made
            self.assertFalse(tree.journal.exists())

    def test_a_value_the_kernel_does_not_keep_is_refused_and_the_rest_restored(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            real_put = ht._put

            def deaf_kernel(path: Path, text: str) -> None:
                if path.name != "swappiness":  # this stand-in kernel keeps its swappiness
                    real_put(path, text)

            with mock.patch.object(ht, "_put", side_effect=deaf_kernel):
                self.assert_refused(tree, tree.cell("all"), "swappiness", "wrote 100, the kernel shows 60")
            self.assertEqual(tree.merge_calls, [])

    @unittest.skipIf(os.geteuid() == 0, "root may write a read-only file")
    def test_a_file_without_the_right_is_refused_and_names_the_right(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            target = tree.root / "proc" / "sys" / "vm" / "page-cluster"
            target.chmod(0o444)
            self.assert_refused(tree, tree.cell("all"), str(target), "Permission denied", "needs root")

    def test_a_refused_process_flag_restores_the_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)

            def old_kernel(on: bool) -> str:
                raise OSError(errno.EINVAL, os.strerror(errno.EINVAL))

            self.assert_refused(tree, tree.cell("ksm", merge=old_kernel), "PR_SET_MEMORY_MERGE", "Invalid argument")

    def test_swap_on_the_data_drive_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td, swap_on_data_drive=True)
            for setting in ("swapdrive", "all"):
                self.assert_refused(tree, tree.cell(setting), "both on nvme1n1")

    def test_no_active_swap_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            (tree.root / "proc" / "swaps").write_text("Filename Type Size Used Priority\n", encoding="utf-8")
            self.assert_refused(tree, tree.cell("swapdrive"), "no swap area is active")

    def test_pressure_loop_needs_its_two_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            (tree.root / "cgroup" / "memory.reclaim").unlink()
            with self.assertRaises(ht.SettingRefused) as caught:
                tree.cell("reclaim_psi").set_up()
            self.assertIn("memory.reclaim", str(caught.exception))

    def test_memory_high_must_be_the_harnesss_own_in_a_real_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            for setting in ("memhigh", "zswap_memhigh", "all"):
                self.assert_refused(tree, tree.cell(setting, expect_high=True),
                                    "memory_high", "it holds max", "--memory-high-pct 95")
            # The harness's --memory-high-pct 95 has written the file before the cell's set-up.
            (tree.root / "cgroup" / "memory.high").write_text(f"{4864 * MIB}\n", encoding="utf-8")
            with tree.cell("all", expect_high=True) as cell:
                self.assertEqual(cell.columns()["tuned_memory_high"], str(4864 * MIB))

    def test_the_share_is_taken_from_the_cgroups_own_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            with tree.cell("memhigh", memory_max_mb=0) as cell:
                self.assertEqual(cell.columns()["tuned_memory_high"], str(4864 * MIB))
            (tree.root / "cgroup" / "memory.max").write_text("max\n", encoding="utf-8")
            self.assert_refused(tree, tree.cell("memhigh", memory_max_mb=0), "no memory cap")

    def test_an_unknown_setting_is_refused_by_name(self) -> None:
        with self.assertRaises(ValueError):
            ht.TunedCell("zram", journal="unused")


class RootsTest(unittest.TestCase):
    """Every path is under a root that the caller gives."""

    def test_every_write_is_inside_the_given_roots(self) -> None:
        for setting in ht.SETTINGS:
            with self.subTest(setting=setting), tempfile.TemporaryDirectory() as td:
                tree = Tree(td)
                seen: list[Path] = []
                real_put = ht._put

                def spy(path: Path, text: str) -> None:
                    seen.append(Path(path))
                    real_put(path, text)

                with mock.patch.object(ht, "_put", side_effect=spy):
                    with tree.cell(setting):
                        pass
                for path in seen:
                    self.assertTrue(path.is_relative_to(tree.root), path)
                self.assertGreaterEqual(len(seen), len(tree.cell(setting).knob_values()))

    def test_a_stand_in_root_does_not_call_the_real_prctl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            with mock.patch.object(ht, "process_merge", side_effect=AssertionError("the real prctl")):
                with tree.cell("ksm", merge=None) as cell:
                    self.assertEqual(cell.columns()["tuned_ksm_merge"], "1")

    def test_a_dry_cell_reads_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cell = ht.TunedCell("all", journal=Path(td) / "j", sys_root=Path(td) / "none",
                                proc_root=Path(td) / "none", dry=True)
            with mock.patch.object(ht, "_put", side_effect=AssertionError("a write")), \
                    mock.patch.object(ht, "_text", side_effect=AssertionError("a read")):
                cols = cell.set_up()
                cell.tear_down()
            self.assertEqual((cols["tuned_setting"], cols["tuned_applied"], cols["tuned_swappiness"]), ("all", 0, ""))
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_the_drive_of_a_path_is_found_in_the_given_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            sys_root = tree.root / "sys"
            self.assertEqual(ht.disk_of(tree.data, sys_root, tree.stat), "nvme1n1")
            self.assertEqual(ht.disk_of(tree.swapfile, sys_root, tree.stat), "nvme2n1")  # a partition's drive
            tree.devs[str(tree.data)] = os.makedev(0, 40)  # a filesystem with no drive
            self.assertEqual(ht.disk_of(tree.data, sys_root, tree.stat), "")
            blk = SimpleNamespace(st_mode=statmod.S_IFBLK, st_dev=os.makedev(0, 6), st_rdev=os.makedev(259, 5))
            self.assertEqual(ht.disk_of("/dev/standin", sys_root, lambda _p: blk), "nvme2n1")


class OneCommandTest(unittest.TestCase):
    """Outcomes 1 and 3 from outside: one command, and a kill."""

    def start(self, tree: Tree, *cmd: str) -> subprocess.Popen[str]:
        tree.use_real_stat()
        proc = subprocess.Popen(
            tree.cli("run", "--setting", "all", "--cgroup-dir", str(tree.root / "cgroup"),
                     "--memory-max-mb", "5120", "--data-dir", str(tree.data)) + list(cmd),
            cwd=str(REPO), stdout=subprocess.PIPE, text=True,
        )
        self.addCleanup(proc.stdout.close)  # type: ignore[union-attr]
        self.addCleanup(proc.kill)
        first = proc.stdout.readline()  # type: ignore[union-attr]
        self.assertTrue(first.startswith("applied {"), first)
        cols = json.loads(first[len("applied "):])
        self.assertEqual((cols["tuned_swap_disk"], cols["tuned_data_disk"]), ("standin_swap", "standin_data"))
        return proc

    def test_sigterm_during_the_cell_restores_every_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            before = tree.values()
            proc = self.start(tree)
            self.assertEqual(tree.values(), {**before, **ALL_ON})
            proc.send_signal(signal.SIGTERM)
            out, _ = proc.communicate(timeout=30)
            self.assertEqual(proc.returncode, 128 + signal.SIGTERM)
            self.assertTrue(out.startswith("restored {"), out)
            self.assertEqual(tree.values(), before)
            self.assertFalse(tree.journal.exists())

    def test_sigkill_leaves_a_journal_that_one_command_restores(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            before = tree.values("host")
            proc = self.start(tree)
            proc.kill()
            proc.wait(timeout=30)
            self.assertNotEqual(tree.values("host"), before)
            self.assertTrue(tree.journal.exists())
            res = subprocess.run(tree.cli("restore"), cwd=str(REPO), capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("swappiness", res.stdout)
            self.assertEqual(tree.values("host"), before)
            self.assertFalse(tree.journal.exists())

    def test_the_command_runs_between_set_up_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            before = tree.values()
            swappiness = tree.root / "proc" / "sys" / "vm" / "swappiness"
            proc = self.start(tree, "--", sys.executable, "-c",
                              f"print('cell sees', open({str(swappiness)!r}).read().strip(), flush=True)")
            out, _ = proc.communicate(timeout=30)
            self.assertEqual(proc.returncode, 0)
            self.assertLess(out.index("cell sees 100"), out.index("restored {"))
            self.assertEqual(tree.values(), before)

    def test_a_refusal_is_one_line_and_starts_no_command(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tree = Tree(td)
            tree.use_real_stat()
            (tree.root / "sys" / "kernel" / "mm" / "ksm" / "run").unlink()
            marker = Path(td) / "started"
            res = subprocess.run(
                tree.cli("run", "--setting", "all", "--cgroup-dir", str(tree.root / "cgroup"),
                         "--memory-max-mb", "5120", "--data-dir", str(tree.data))
                + ["--", sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"],
                cwd=str(REPO), capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 2)
            self.assertEqual(len(res.stdout.splitlines()), 1, res.stdout)
            self.assertTrue(res.stdout.startswith("ERROR: tuned setting 'all' refused:"), res.stdout)
            self.assertFalse(marker.exists())

    def test_list_names_every_setting_and_knob(self) -> None:
        text = ht.describe()
        for name in list(ht.SETTINGS) + list(ht.KNOBS):
            self.assertIn(name, text)


class DefaultRowsTest(unittest.TestCase):
    """With this module loaded, a default mode's rows have no new column."""

    def test_default_mode_rows_have_no_tuned_column(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td).run()
            self.assertEqual(run.rc, 0)
            self.assertEqual([c for c in run.csv_header() if c.startswith("tuned_")], [])
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual([c for c in row if c.startswith("tuned_")], [])
            last = run.csv_rows()[-1]
            self.assertEqual((last["memory_high_mb"], last["zswap_max_mb"], last["reclaim_mode"]),
                             ("0", "-1", "off"))


if __name__ == "__main__":
    unittest.main()
