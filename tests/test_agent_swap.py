"""Tests of the agent-aware swap core. They need no root, no KVM and no swap.

Stand-ins:
  - the cgroup tree is plain folders and files;
  - a VM is a child process with a private file mapping (the child of
    benchmarks.swap_readback_probe);
  - /proc is a folder whose `maps` names the child's real mapping and whose
    `pagemap` is a sparse file. A test marks pages there as swapped. The
    read-back then runs the real process_vm_readv on the real child, and the
    child's real pagemap shows which pages it brought in;
  - a marked page counts as swapped only while the child's real page table
    does not have it, as in the kernel. `self.live = False` turns this off:
    the marked pages then stay in swap whatever the read does.
"""

from __future__ import annotations

import contextlib
import errno
import gc
import io
import os
import signal
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Callable
from unittest import mock

from benchmarks import agent_swap, swap_readback_probe
from benchmarks.agent_swap import PAGE, AgentSwap

REPO = Path(__file__).resolve().parent.parent
PAGES = 64
MIB = 1024 * 1024
KIB_PER_PAGE = PAGE // 1024
SWAPPED = 1 << 62


def rss_bytes() -> int:
    with open("/proc/self/statm", encoding="utf-8") as f:
        return int(f.read().split()[1]) * PAGE


class StandInCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.parent = self.tmp / "cg"
        self.parent.mkdir()
        (self.parent / "cgroup.subtree_control").write_text("", encoding="utf-8")
        (self.parent / "memory.max").write_text("max\n", encoding="utf-8")
        (self.parent / "memory.current").write_text("0\n", encoding="utf-8")
        self.proc = self.tmp / "proc"
        self.backing = self.tmp / "golden.mem"
        self.backing.write_bytes(b"g" * (PAGES * PAGE))
        self.swap = AgentSwap(self.parent, proc_root=self.proc)
        self.live = True
        self.scan = agent_swap.flag_ranges
        patch = mock.patch.object(agent_swap, "flag_ranges", side_effect=self.ranges)
        patch.start()
        self.addCleanup(patch.stop)

    def ranges(self, pid: int, proc_root: Any = "/proc", mask: int = agent_swap.PM_SWAP) -> list[tuple[int, int]]:
        """The scan, with the kernel's rule that a page in the page table is not in swap."""
        out = self.scan(pid, proc_root, mask)
        if not self.live or mask != agent_swap.PM_SWAP or Path(proc_root) != self.proc:
            return out
        try:
            here = {a for lo, hi in self.scan(pid, "/proc", agent_swap.PM_PRESENT) for a in range(lo, hi, PAGE)}
        except OSError:
            return out
        left: list[tuple[int, int]] = []
        for addr in (a for lo, hi in out for a in range(lo, hi, PAGE) if a not in here):
            if left and left[-1][1] == addr:
                left[-1] = (left[-1][0], addr + PAGE)
            else:
                left.append((addr, addr + PAGE))
        return left

    def add_vm(self, name: str, resident: int = 100 * MIB) -> swap_readback_probe.Child:
        child = swap_readback_probe.Child(str(self.backing), PAGES, "file")
        self.addCleanup(child.close)
        cg = self.swap.make_cgroup(name)
        for fname, text in (
            ("cgroup.procs", f"{child.pid}\n"), ("memory.current", f"{resident}\n"),
            ("memory.swap.current", "0\n"), ("memory.reclaim", ""),
            ("memory.stat", "anon 41943040\nfile 8192\nkernel 3350528\npagetables 1048576\npgfault 7\n"),
        ):
            (cg / fname).write_text(text, encoding="utf-8")
        fake = self.proc / str(child.pid)
        fake.mkdir(parents=True)
        end = child.addr + child.length
        (fake / "maps").write_text(f"{child.addr:x}-{end:x} rw-p 00000000 00:00 0 /golden.mem\n", encoding="utf-8")
        (fake / "pagemap").write_bytes(b"")
        return child

    def mark(self, child: swap_readback_probe.Child, pages: range, entry: int = SWAPPED) -> None:
        with (self.proc / str(child.pid) / "pagemap").open("r+b") as f:
            for page in pages:
                f.seek((child.addr // PAGE + page) * 8)
                f.write(struct.pack("<Q", entry))

    def present(self, child: swap_readback_probe.Child) -> set[int]:
        """Pages of the child's mapping that are in its real page table."""
        out: set[int] = set()
        for lo, hi in self.scan(child.pid, "/proc", agent_swap.PM_PRESENT):
            for addr in range(max(lo, child.addr), min(hi, child.addr + child.length), PAGE):
                out.add((addr - child.addr) // PAGE)
        return out

    def cg(self, name: str) -> Path:
        return self.swap.cgroup_dir(name)

    def reclaim_text(self, name: str) -> str:
        return (self.cg(name) / "memory.reclaim").read_text(encoding="utf-8")

    def kernel(self, log: list[tuple[str, int]], hook: Callable[[], None] | None = None) -> Any:
        """Stand-in for the kernel's side of memory.reclaim: the bytes leave
        memory.current of that folder and go to its memory.swap.current."""

        def write(path: Path, text: str) -> None:
            if hook is not None:
                hook()
            folder = Path(path).parent
            want = int(text.split()[0])
            cur = int((folder / "memory.current").read_text(encoding="utf-8"))
            got = min(want, cur)
            (folder / "memory.current").write_text(f"{cur - got}\n", encoding="utf-8")
            swapped = int((folder / "memory.swap.current").read_text(encoding="utf-8"))
            (folder / "memory.swap.current").write_text(f"{swapped + got}\n", encoding="utf-8")
            Path(path).write_text(text, encoding="utf-8")
            log.append((folder.name, want))

        return mock.patch.object(AgentSwap, "_write_reclaim", side_effect=write)


class ReadBackTest(StandInCase):
    def test_swapped_pages_are_read_back(self) -> None:
        child = self.add_vm("a")
        marked = set(range(8, 16)) | set(range(32, 36))
        self.mark(child, range(8, 16))
        self.mark(child, range(32, 36))
        self.assertFalse(marked & self.present(child))
        with mock.patch.object(agent_swap, "read_ranges", wraps=agent_swap.read_ranges) as read:
            rec = self.swap.before_wake("a", child.pid)
        spans = [(child.addr + 8 * PAGE, child.addr + 16 * PAGE), (child.addr + 32 * PAGE, child.addr + 36 * PAGE)]
        read.assert_called_once_with(child.pid, spans, 4)
        want = 12 * KIB_PER_PAGE
        self.assertEqual(
            (rec["status"], rec["ranges"], rec["swap_before_kib"], rec["readback_kib"], rec["unread_kib"], rec["void"]),
            ("ok", 2, want, want, 0, 0),
        )
        self.assertEqual((rec["swap_after_kib"], rec["cgroup"], rec["threads"]), (0, "vm_a", 4))
        self.assertGreaterEqual(rec["wait_ms"], rec["ms"])  # the caller of before_wake waits for all of it
        self.assertLessEqual(marked, self.present(child))
        cols = self.swap.columns()
        self.assertEqual(
            (cols["aswap_readbacks"], cols["aswap_swap_seen_kib"], cols["aswap_readback_kib"],
             cols["aswap_swap_after_kib"], cols["aswap_void"]),
            (1, want, want, 0, 0),
        )

    def test_pages_still_in_swap_after_the_read_are_void(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(8, 16))
        self.live = False
        rec = self.swap.before_wake("a", child.pid)
        want = 8 * KIB_PER_PAGE
        self.assertEqual(
            (rec["status"], rec["void"], rec["readback_kib"], rec["swap_before_kib"], rec["swap_after_kib"]),
            ("still_in_swap", 1, want, want, want),
        )
        self.assertIn("in swap after the read-back", rec["error"])
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_swap_after_kib"], cols["aswap_void"]), (want, 1))

    def test_zero_readback_with_pages_in_swap_is_void(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(8, 16))
        with mock.patch.object(agent_swap, "_vm_read", side_effect=OSError(errno.EPERM, "not permitted")):
            rec = self.swap.before_wake("a", child.pid)
        self.assertEqual((rec["status"], rec["void"], rec["readback_kib"]), ("void_zero_readback", 1, 0))
        self.assertEqual((rec["swap_before_kib"], rec["unread_kib"]), (8 * KIB_PER_PAGE, 8 * KIB_PER_PAGE))
        self.assertIn("EPERM", rec["error"])
        self.assertIn("kernel.yama.ptrace_scope is not set", rec["error"])
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_void"], cols["aswap_unread_kib"]), (1, 8 * KIB_PER_PAGE))

    def test_refused_read_names_the_ptrace_setting(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(8, 16))
        yama = self.proc / "sys" / "kernel" / "yama"
        yama.mkdir(parents=True)
        (yama / "ptrace_scope").write_text("3\n", encoding="utf-8")
        with mock.patch.object(agent_swap, "_vm_read", side_effect=OSError(errno.EPERM, "not permitted")):
            rec = self.swap.before_wake("a", child.pid)
        self.assertIn("kernel.yama.ptrace_scope is 3", rec["error"])
        self.assertEqual(len(rec["error"].splitlines()), 1)

    def test_vm_with_nothing_in_swap(self) -> None:
        child = self.add_vm("a")
        rec = self.swap.before_wake("a", child.pid)
        self.assertEqual(
            (rec["status"], rec["void"], rec["swap_before_kib"], rec["readback_kib"], rec["swap_after_kib"]),
            ("nothing_in_swap", 0, 0, 0, 0),
        )
        self.assertEqual(rec["cgroup_swap_kib"], 0)

    def test_swap_in_the_cgroup_and_none_in_the_page_table(self) -> None:
        child = self.add_vm("a")
        (self.cg("a") / "memory.swap.current").write_text(f"{64 * MIB}\n", encoding="utf-8")
        # No turn end is known for this VM.
        rec = self.swap.before_wake("a", child.pid)
        self.assertEqual((rec["status"], rec["void"], rec["cgroup_swap_kib"], rec["swap_before_kib"]),
                         ("swap_not_found", 1, 64 * 1024, 0))
        self.assertIn("shmem", rec["error"])
        # The turn end moved memory to swap, and the page table shows none of it.
        with self.kernel([]):
            self.assertGreater(self.swap.turn_ended("a", child.pid)["swap_out_kib"], 0)
        rec = self.swap.before_wake("a", child.pid)
        self.assertEqual((rec["status"], rec["void"]), ("swap_not_found", 1))
        # The turn end moved nothing to swap: the swap is an older slot that the kernel kept.
        self.assertEqual(self.swap.turn_ended("a", child.pid)["swap_out_kib"], 0)
        rec = self.swap.before_wake("a", child.pid)
        self.assertEqual((rec["status"], rec["void"]), ("swap_not_found", 0))
        self.assertEqual(self.swap.columns()["aswap_void"], 2)

    def test_pid_of_another_vm_is_void(self) -> None:
        self.add_vm("a")
        b = self.add_vm("b")
        self.mark(b, range(8, 16))
        rec = self.swap.before_wake("a", b.pid)
        self.assertEqual((rec["vm"], rec["status"], rec["void"], rec["readback_kib"]), ("a", "pid_not_in_cgroup", 1, 0))
        self.assertFalse(set(range(8, 16)) & self.present(b))
        self.assertEqual(self.swap.columns()["aswap_void"], 1)

    def test_pid_of_another_process_is_void(self) -> None:
        self.add_vm("a")
        rec = AgentSwap(self.parent).before_wake("a", os.getpid())  # the real /proc: this process is alive
        self.assertEqual((rec["status"], rec["void"]), ("pid_not_in_cgroup", 1))

    def test_pagemap_that_cannot_be_read_is_void(self) -> None:
        child = self.add_vm("a")
        fake = self.proc / str(child.pid)
        os.rename(fake / "pagemap", fake / "pagemap.off")
        rec = self.swap.before_wake("a", child.pid)
        self.assertEqual((rec["status"], rec["void"], rec["swap_before_kib"]), ("pagemap_unreadable", 1, None))
        self.assertIn("ENOENT", rec["error"])
        self.assertEqual(self.swap.columns()["aswap_void"], 1)

    def test_range_unmapped_after_the_scan(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(8, 16))
        self.mark(child, range(32, 36))
        self.assertEqual(child.cmd("unmap 10 2"), "OK")  # a hole inside the first range
        self.assertEqual(child.cmd("unmap 32 4"), "OK")  # the whole second range
        rec = self.swap.before_wake("a", child.pid)
        six = 6 * KIB_PER_PAGE
        self.assertEqual(
            (rec["status"], rec["readback_kib"], rec["unread_kib"], rec["swap_after_kib"], rec["void"]),
            ("partial", six, six, six, 0),
        )
        self.assertIn("EFAULT", rec["error"])
        # The read went on after the hole.
        self.assertLessEqual({8, 9, 12, 13, 14, 15}, self.present(child))

    def test_every_range_unmapped_is_void(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(32, 36))
        child.cmd("unmap 32 4")
        rec = self.swap.before_wake("a", child.pid)
        self.assertEqual((rec["status"], rec["void"]), ("void_zero_readback", 1))
        self.assertIn("EFAULT", rec["error"])

    def test_vm_exits_during_the_cycle(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(8, 16))
        self.assertEqual(self.swap.turn_ended("a", child.pid)["status"], "ok")
        child.close()
        rec = self.swap.before_wake("a", child.pid)  # pages listed, process gone: ESRCH
        self.assertEqual((rec["status"], rec["void"], rec["readback_kib"]), ("vm_gone", 0, 0))
        with mock.patch.object(agent_swap, "flag_ranges", side_effect=ProcessLookupError(errno.ESRCH, "gone")):
            rec = self.swap.before_wake("a", child.pid)  # the process ends between the check and the scan
        self.assertEqual((rec["status"], rec["void"], rec["swap_before_kib"]), ("vm_gone", 0, None))
        # With the real /proc the process folder is gone too.
        real = AgentSwap(self.parent)
        for call in (real.before_wake, real.turn_ended, real.parked):
            rec = call("a", child.pid)
            self.assertEqual((rec["status"], rec.get("void", 0)), ("vm_gone", 0), call.__name__)
        cols = real.columns()
        self.assertEqual((cols["aswap_vm_gone"], cols["aswap_reclaim_writes"], cols["aswap_reclaim_skipped"],
                          cols["aswap_void"]), (3, 0, 0, 0))

    def test_killed_vm_that_is_not_reaped_is_gone(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(8, 16))
        child.proc.kill()  # no wait: the process stays as a zombie
        deadline = time.monotonic() + 10.0
        stat = Path("/proc") / str(child.pid) / "stat"
        while stat.read_text(encoding="utf-8").rpartition(")")[2].split()[0] != "Z":
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)
        real = AgentSwap(self.parent)  # the stand-in cgroup.procs still lists the process
        for call in (real.before_wake, real.turn_ended, real.parked):
            rec = call("a", child.pid)
            self.assertEqual((rec["status"], rec.get("void", 0)), ("vm_gone", 0), call.__name__)
        self.assertEqual(self.reclaim_text("a"), "")
        # The stand-in /proc with a state line: a name with a bracket in it, state Z.
        (self.proc / str(child.pid) / "stat").write_text(f"{child.pid} (fc) vm) Z 1 2 3\n", encoding="utf-8")
        rec = self.swap.before_wake("a", child.pid)
        self.assertEqual((rec["status"], rec["void"], rec["swap_before_kib"]), ("vm_gone", 0, None))

    def test_real_proc_of_a_live_child(self) -> None:
        child = self.add_vm("a")
        with open("/proc/swaps", encoding="utf-8") as f:
            if len(f.read().splitlines()) > 1:
                self.skipTest("the host has swap, so the child's swap state is not known")
        rec = AgentSwap(self.parent).before_wake("a", child.pid)
        self.assertEqual((rec["status"], rec["void"]), ("nothing_in_swap", 0))

    def test_guard_marker_and_page_in_migration_are_not_swap(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(1, 2))                                  # in swap, type hidden from the caller
        self.mark(child, range(2, 3), SWAPPED | 1 << 58)               # a guard-region marker
        self.mark(child, range(3, 4), SWAPPED | 25)                    # a special type: a page in migration
        self.mark(child, range(4, 5), SWAPPED | 3 | 77 << 5)           # in swap area 3, offset 77
        self.mark(child, range(5, 6), 1 << 63 | SWAPPED)               # present
        self.mark(child, range(6, 7), SWAPPED | 23)                    # the last plain swap type
        got = [((lo - child.addr) // PAGE, (hi - child.addr) // PAGE) for lo, hi in self.scan(child.pid, self.proc)]
        self.assertEqual(got, [(1, 2), (4, 5), (6, 7)])
        self.live = False
        rec = self.swap.before_wake("a", child.pid)
        self.assertEqual((rec["ranges"], rec["swap_before_kib"]), (3, 3 * KIB_PER_PAGE))

    def test_ranges_join_across_scan_blocks(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(4, 20))
        with mock.patch.object(agent_swap, "_SCAN_PAGES", 8):
            got = self.scan(child.pid, self.proc)
        self.assertEqual(got, [(child.addr + 4 * PAGE, child.addr + 20 * PAGE)])

    def test_mapping_without_read_permission_is_not_scanned(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(4, 8))
        maps = self.proc / str(child.pid) / "maps"
        maps.write_text(maps.read_text(encoding="utf-8").replace(" rw-p ", " ---p "), encoding="utf-8")
        self.assertEqual(self.scan(child.pid, self.proc), [])

    def test_reads_are_batched_on_threads(self) -> None:
        child = self.add_vm("a")
        calls: list[tuple[int, int, int]] = []
        real_read = agent_swap._vm_read

        def slow_read(pid: int, addr: int, length: int, base: int) -> int:
            calls.append((threading.get_ident(), (addr - child.addr) // PAGE, length // PAGE))
            time.sleep(0.005)
            return real_read(pid, addr, length, base)

        span = [(child.addr, child.addr + 48 * PAGE)]
        with mock.patch.object(agent_swap, "_vm_read", side_effect=slow_read):
            done, unread, err = agent_swap.read_ranges(child.pid, span, threads=3, batch=4 * PAGE)
        self.assertEqual((done, unread, err), (48 * PAGE, 0, 0))
        self.assertEqual(sorted((page, n) for _, page, n in calls), [(page, 4) for page in range(0, 48, 4)])
        self.assertEqual(len({ident for ident, _, _ in calls}), 3)
        self.assertLessEqual(set(range(48)), self.present(child))
        # One thread and one batch: the same bytes.
        self.assertEqual(agent_swap.read_ranges(child.pid, span), (48 * PAGE, 0, 0))

    def test_start_returns_at_once_and_finish_waits_for_the_rest(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(8, 16))
        real_read = agent_swap._vm_read

        def slow_read(pid: int, addr: int, length: int, base: int) -> int:
            time.sleep(0.3)
            return real_read(pid, addr, length, base)

        with mock.patch.object(agent_swap, "_vm_read", side_effect=slow_read):
            t0 = time.monotonic()
            self.assertIsNone(self.swap.start_wake("a", child.pid))
            started_ms = (time.monotonic() - t0) * 1000.0
            time.sleep(0.15)  # the caller does other work, for example it waits for the model
            rec = self.swap.finish_wake("a")
            self.assertLess(started_ms, 100.0)
            self.assertEqual((rec["status"], rec["readback_kib"]), ("ok", 8 * KIB_PER_PAGE))
            self.assertGreaterEqual(rec["ms"], 300.0)
            self.assertLess(rec["wait_ms"], rec["ms"] - 100.0)
            self.assertGreater(rec["wait_ms"], 50.0)
            # A read-back that ended before the VM is needed costs the caller no wait.
            child.cmd("drop")
            self.swap.start_wake("a", child.pid)
            time.sleep(0.6)
            late = self.swap.finish_wake("a")
        self.assertEqual(late["status"], "ok")
        self.assertGreaterEqual(late["ms"], 300.0)
        self.assertLess(late["wait_ms"], 50.0)
        cols = self.swap.columns()
        self.assertAlmostEqual(cols["aswap_readback_ms"], rec["ms"] + late["ms"], places=2)
        self.assertAlmostEqual(cols["aswap_wait_ms"], rec["wait_ms"] + late["wait_ms"], places=2)

    def test_finish_without_a_start_is_void(self) -> None:
        self.add_vm("a")
        rec = self.swap.finish_wake("a")
        self.assertEqual((rec["status"], rec["void"], rec["readback_kib"]), ("not_started", 1, 0))
        self.assertEqual(self.swap.columns()["aswap_void"], 1)

    def test_second_start_does_not_read_twice(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(8, 16))
        self.swap.start_wake("a", child.pid)
        self.swap.start_wake("a", child.pid)
        self.assertEqual(self.swap.finish_wake("a")["status"], "ok")
        self.assertEqual(self.swap.finish_wake("a")["status"], "not_started")
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_readback_kib"], cols["aswap_readbacks"]), (8 * KIB_PER_PAGE, 2))


class RoomTest(StandInCase):
    """Room under the parent's limit is made before the read-back."""

    def idle_vms(self, swap: AgentSwap) -> dict[str, swap_readback_probe.Child]:
        vms = {"a": self.add_vm("a"), "b": self.add_vm("b", 300 * MIB), "c": self.add_vm("c", 100 * MIB),
               "d": self.add_vm("d", 200 * MIB), "e": self.add_vm("e", 400 * MIB)}
        for name in ("c", "b", "d"):  # the order in which the turns end; e is in its turn
            self.assertEqual(swap.turn_ended(name, vms[name].pid)["status"], "ok")
        self.mark(vms["a"], range(8, 20))
        (self.parent / "memory.max").write_text(f"{1000 * MIB}\n", encoding="utf-8")
        (self.parent / "memory.current").write_text(f"{1200 * MIB}\n", encoding="utf-8")
        return vms

    def test_room_comes_from_idle_vms_largest_first(self) -> None:
        vms = self.idle_vms(self.swap)
        log: list[tuple[str, int]] = []
        seen: list[set[int]] = []
        with self.kernel(log, hook=lambda: seen.append(self.present(vms["a"]) & set(range(8, 20)))):
            rec = self.swap.before_wake("a", vms["a"].pid)
        need = 300 * MIB + 12 * PAGE  # 1200 MiB in use, 12 pages to come back, 90% of 1000 MiB allowed
        self.assertEqual(log, [("vm_b", 240 * MIB), ("vm_d", 160 * MIB)])  # 80% of each, until enough left
        self.assertEqual(seen, [set(), set()])  # the room was made before the first page came back
        self.assertEqual(
            (rec["status"], rec["room_need_kib"], rec["room_asked_kib"], rec["room_taken_kib"],
             rec["room_short_kib"], rec["room_victims"], rec["readback_kib"]),
            ("ok", need // 1024, 400 * 1024, 400 * 1024, 0, 2, 12 * KIB_PER_PAGE),
        )
        cols = self.swap.columns()
        self.assertEqual(
            (cols["aswap_room_need_kib"], cols["aswap_room_taken_kib"], cols["aswap_room_victims"],
             cols["aswap_room_short_kib"], cols["aswap_room_order"], cols["aswap_room_pct"]),
            (need // 1024, 400 * 1024, 2, 0, "largest", 90),
        )
        # Every reclaim write is in the totals: three turn ends and two for room.
        self.assertEqual((cols["aswap_reclaim_writes"], cols["aswap_asked_kib"]), (5, (480 + 400) * 1024))

    def test_room_least_recently_used_first(self) -> None:
        swap = AgentSwap(self.parent, proc_root=self.proc, room_order="lru")
        vms = self.idle_vms(swap)
        log: list[tuple[str, int]] = []
        with self.kernel(log):
            rec = swap.before_wake("a", vms["a"].pid)
        need = 300 * MIB + 12 * PAGE
        self.assertEqual(need, 300 * MIB + 12 * PAGE)
        self.assertEqual(log, [("vm_c", 80 * MIB), ("vm_b", 240 * MIB)])
        self.assertEqual((rec["room_victims"], rec["room_short_kib"]), (2, 0))
        self.assertEqual(swap.columns()["aswap_room_order"], "lru")

    def test_room_that_cannot_be_made_is_recorded(self) -> None:
        vms = self.idle_vms(self.swap)
        os.rename(self.cg("b") / "memory.reclaim", self.cg("b") / "memory.reclaim.off")  # b refuses
        vms["d"].close()                                                                 # d is gone
        (self.proc / str(vms["d"].pid)).rename(self.proc / "gone")
        self.swap.start_wake("c", vms["c"].pid)                                          # c is being woken
        self.swap.finish_wake("c")
        rec = self.swap.before_wake("a", vms["a"].pid)
        need = (300 * MIB + 12 * PAGE) // 1024
        self.assertEqual((self.reclaim_text("c"), self.reclaim_text("e")), (f"{80 * MIB} swappiness=100\n", ""))
        self.assertEqual(
            (rec["status"], rec["room_need_kib"], rec["room_taken_kib"], rec["room_short_kib"], rec["room_victims"]),
            ("ok", need, 0, need, 1),
        )
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_reclaim_refused"], cols["aswap_room_short_kib"]), (1, need))

    def test_no_limit_or_no_rule_takes_nothing(self) -> None:
        vms = self.idle_vms(self.swap)
        (self.parent / "memory.max").write_text("max\n", encoding="utf-8")
        log: list[tuple[str, int]] = []
        with self.kernel(log):
            rec = self.swap.before_wake("a", vms["a"].pid)
            self.assertEqual((rec["room_need_kib"], rec["room_victims"], log), (0, 0, []))
            (self.parent / "memory.max").write_text(f"{1000 * MIB}\n", encoding="utf-8")
            vms["a"].cmd("drop")
            off = AgentSwap(self.parent, proc_root=self.proc, room_order="off")
            rec = off.before_wake("a", vms["a"].pid)
        self.assertEqual((rec["status"], rec["room_need_kib"], rec["readback_kib"], log), ("ok", 0, 12 * KIB_PER_PAGE, []))

    def test_read_backs_in_flight_count_against_the_limit(self) -> None:
        a, b = self.add_vm("a"), self.add_vm("b")
        self.mark(a, range(0, 12))
        self.mark(b, range(0, 8))
        (self.parent / "memory.max").write_text(f"{1000 * MIB}\n", encoding="utf-8")
        (self.parent / "memory.current").write_text(f"{900 * MIB - 16 * PAGE}\n", encoding="utf-8")
        real_read = agent_swap._vm_read

        def slow_read(pid: int, addr: int, length: int, base: int) -> int:
            time.sleep(0.3 if pid == a.pid else 0.0)
            return real_read(pid, addr, length, base)

        with mock.patch.object(agent_swap, "_vm_read", side_effect=slow_read):
            self.swap.start_wake("a", a.pid)
            time.sleep(0.1)
            rec_b = self.swap.before_wake("b", b.pid)  # 12 pages of a are in flight: 12 + 8 - 16 are too many
            rec_a = self.swap.finish_wake("a")
        self.assertEqual((rec_a["room_need_kib"], rec_b["room_need_kib"]), (0, 4 * KIB_PER_PAGE))
        b.cmd("drop")
        self.assertEqual(self.swap.before_wake("b", b.pid)["room_need_kib"], 0)  # nothing is in flight now


class PressureTest(StandInCase):
    """A turn end that only marks the VM as idle, and the reclaim under pressure."""

    def idle_vms(self) -> dict[str, swap_readback_probe.Child]:
        vms = {"b": self.add_vm("b", 300 * MIB), "c": self.add_vm("c", 100 * MIB),
               "d": self.add_vm("d", 200 * MIB), "e": self.add_vm("e", 400 * MIB)}
        for name in ("c", "b", "d"):  # e is in its turn
            self.assertEqual(self.swap.turn_idle(name, vms[name].pid)["status"], "ok")
        (self.parent / "memory.max").write_text(f"{1000 * MIB}\n", encoding="utf-8")
        return vms

    def in_use(self, mib: int) -> None:
        (self.parent / "memory.current").write_text(f"{mib * MIB}\n", encoding="utf-8")

    def test_turn_idle_only_marks_the_vm(self) -> None:
        a = self.add_vm("a", resident=100 * MIB + 2048)
        b = self.add_vm("b")
        (self.cg("a") / "memory.swap.current").write_text(f"{3 * MIB}\n", encoding="utf-8")
        rec = self.swap.turn_idle("a", a.pid)
        self.assertEqual(
            (rec["event"], rec["vm"], rec["cycle"], rec["cgroup"], rec["resident_kib"], rec["swap_kib"], rec["status"]),
            ("turn_idle", "a", 1, "vm_a", 100 * 1024 + 2, 3 * 1024, "ok"),
        )
        self.assertEqual(self.reclaim_text("a"), "")
        self.assertEqual(self.swap.turn_idle("a", a.pid)["cycle"], 2)
        self.assertEqual(self.swap.turn_idle("a", b.pid)["status"], "pid_not_in_cgroup")
        b.close()
        self.assertEqual(AgentSwap(self.parent).turn_idle("b", b.pid)["status"], "vm_gone")
        cols = self.swap.columns()
        self.assertEqual(
            (cols["aswap_turn_idle"], cols["aswap_reclaim_writes"], cols["aswap_reclaim_skipped"], cols["aswap_asked_kib"]),
            (2, 0, 1, 0),
        )
        self.assertEqual(self.swap._idle, {"a": (a.pid, 2, 0, False)})

    def test_pressure_takes_80_percent_from_idle_vms_largest_first(self) -> None:
        self.idle_vms()
        log: list[tuple[str, int]] = []
        with self.kernel(log):
            self.in_use(900)  # at 90% of the limit, not past it
            rec = self.swap.pressure_check()
            self.assertEqual((rec["need_kib"], rec["victims"], rec["from"], log), (0, 0, [], []))
            self.in_use(950)
            rec = self.swap.pressure_check()
        self.assertEqual(log, [("vm_b", 240 * MIB)])
        self.assertEqual(
            (rec["event"], rec["limit_kib"], rec["in_use_kib"], rec["need_kib"], rec["asked_kib"], rec["taken_kib"],
             rec["short_kib"], rec["victims"]),
            ("pressure", 1000 * 1024, 950 * 1024, 50 * 1024, 240 * 1024, 240 * 1024, 0, 1),
        )
        self.assertEqual(rec["from"], [{"vm": "b", "asked_kib": 240 * 1024, "taken_kib": 240 * 1024,
                                        "swap_out_kib": 240 * 1024, "status": "ok"}])
        cols = self.swap.columns()
        self.assertEqual(
            (cols["aswap_pressure_checks"], cols["aswap_pressure_events"], cols["aswap_reclaim_writes"],
             cols["aswap_swap_out_kib"], cols["aswap_room_taken_kib"], cols["aswap_room_victims"]),
            (2, 1, 1, 240 * 1024, 240 * 1024, 1),
        )

    def test_a_vm_is_selected_once_after_each_turn_end(self) -> None:
        vms = self.idle_vms()
        self.in_use(950)  # the stand-in parent stays past the limit whatever leaves
        log: list[tuple[str, int]] = []
        with self.kernel(log):
            recs = [self.swap.pressure_check() for _ in range(4)]
            self.assertEqual(log, [("vm_b", 240 * MIB), ("vm_d", 160 * MIB), ("vm_c", 80 * MIB)])
            self.assertEqual([(r["victims"], r["short_kib"]) for r in recs], [(1, 0), (1, 0), (1, 0), (0, 50 * 1024)])
            self.swap.turn_idle("d", vms["d"].pid)  # a new turn of d has ended: 40 MiB are left in it
            self.swap.pressure_check()
        self.assertEqual(log[3:], [("vm_d", 32 * MIB)])

    def test_two_victims_when_the_first_is_not_enough(self) -> None:
        self.idle_vms()
        self.in_use(1200)
        log: list[tuple[str, int]] = []
        with self.kernel(log):
            rec = self.swap.pressure_check()
        self.assertEqual(log, [("vm_b", 240 * MIB), ("vm_d", 160 * MIB)])
        self.assertEqual((rec["need_kib"], rec["taken_kib"], [f["vm"] for f in rec["from"]]),
                         (300 * 1024, 400 * 1024, ["b", "d"]))

    def test_a_refused_pressure_reclaim_is_counted_and_the_next_vm_is_asked(self) -> None:
        self.idle_vms()
        self.in_use(950)
        os.rename(self.cg("b") / "memory.reclaim", self.cg("b") / "memory.reclaim.off")
        rec = self.swap.pressure_check()  # the stand-in files do not change, so nothing leaves
        self.assertEqual([(f["vm"], f["status"], f["taken_kib"]) for f in rec["from"]],
                         [("b", "refused", 0), ("d", "ok", 0), ("c", "ok", 0)])
        self.assertEqual(rec["short_kib"], 50 * 1024)
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_reclaim_refused"], cols["aswap_reclaim_writes"]), (1, 2))

    def test_the_watch_runs_the_rule_by_itself(self) -> None:
        self.idle_vms()
        self.in_use(950)
        log: list[tuple[str, int]] = []
        with self.kernel(log):
            self.swap.watch_pressure(0.01)
            self.swap.watch_pressure(0.01)  # a second start does nothing
            deadline = time.monotonic() + 10.0
            while len(log) < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.swap.stop_watch()
            checks = self.swap.columns()["aswap_pressure_checks"]
            time.sleep(0.05)
        self.assertEqual(log, [("vm_b", 240 * MIB), ("vm_d", 160 * MIB), ("vm_c", 80 * MIB)])
        self.assertIsNone(self.swap._watch)
        self.assertEqual(self.swap.columns()["aswap_pressure_checks"], checks)  # the thread has ended

    def test_a_pass_in_flight_does_not_write_to_a_vm_whose_read_back_started(self) -> None:
        vms = self.idle_vms()
        self.in_use(1500)  # 600 MiB must leave: more than b and d give, so the pass lists c too
        log: list[tuple[str, int]] = []
        order: list[tuple[str, str]] = []

        def first_write_is_in_flight() -> None:
            if not log:  # the pass has made its list and writes to b: now c is needed
                rec = self.swap.before_wake("c", vms["c"].pid)
                order.append(("read_back_of_c", rec["status"]))

        with self.kernel(log, hook=first_write_is_in_flight):
            rec = self.swap.pressure_check()
        self.assertEqual(order, [("read_back_of_c", "nothing_in_swap")])
        self.assertEqual(log, [("vm_b", 240 * MIB), ("vm_d", 160 * MIB)])  # no write to c in its turn
        self.assertEqual(([f["vm"] for f in rec["from"]], rec["short_kib"]), (["b", "d"], 200 * 1024))
        self.assertEqual(self.reclaim_text("c"), "")

    def test_a_read_back_waits_for_a_write_in_flight_on_its_vm(self) -> None:
        a = self.add_vm("a", 300 * MIB)
        self.add_vm("b", 100 * MIB)
        self.swap.turn_idle("a", a.pid)
        self.mark(a, range(0, 8))  # a has 8 pages in swap
        (self.parent / "memory.max").write_text(f"{1000 * MIB}\n", encoding="utf-8")
        self.in_use(950)
        log: list[tuple[str, int]] = []

        def write_to_a_is_in_flight() -> None:
            self.swap.start_wake("a", a.pid)  # a is needed while the kernel still reclaims it
            time.sleep(0.15)
            self.mark(a, range(16, 24))       # the write moves 8 more pages of a to swap

        with self.kernel(log, hook=write_to_a_is_in_flight):
            self.swap.pressure_check()
        rec = self.swap.finish_wake("a")
        self.assertEqual(log, [("vm_a", 240 * MIB)])
        # The scan came after the write: it saw all 16 pages, and all came back.
        self.assertEqual(
            (rec["status"], rec["void"], rec["swap_before_kib"], rec["readback_kib"], rec["swap_after_kib"]),
            ("ok", 0, 16 * KIB_PER_PAGE, 16 * KIB_PER_PAGE, 0),
        )
        self.assertLessEqual(set(range(0, 8)) | set(range(16, 24)), self.present(a))
        self.assertGreaterEqual(rec["rule_wait_ms"], 100.0)
        self.assertLessEqual(rec["rule_wait_ms"], rec["ms"])
        self.assertEqual(self.swap.columns()["aswap_rule_wait_ms"], rec["rule_wait_ms"])
        self.assertEqual(self.swap._writing, set())

    def test_the_wait_for_another_callers_pass_is_recorded(self) -> None:
        vms = self.idle_vms()
        self.in_use(950)
        self.mark(vms["e"], range(0, 8))  # e is in its turn's end: it has pages in swap and is not idle
        log: list[tuple[str, int]] = []

        def pass_is_in_flight() -> None:
            if not log:
                self.swap.start_wake("e", vms["e"].pid)
                time.sleep(0.15)

        with self.kernel(log, hook=pass_is_in_flight):
            self.swap.pressure_check()
            rec = self.swap.finish_wake("e")  # e's own pass of the rule waited for the first one
        self.assertEqual((rec["status"], rec["readback_kib"]), ("ok", 8 * KIB_PER_PAGE))
        self.assertGreaterEqual(rec["rule_wait_ms"], 100.0)
        quick = self.swap.before_wake("b", vms["b"].pid)  # nothing in flight now
        self.assertLess(quick["rule_wait_ms"], 50.0)
        self.assertAlmostEqual(self.swap.columns()["aswap_rule_wait_ms"], rec["rule_wait_ms"] + quick["rule_wait_ms"],
                               places=2)

    def test_an_idle_vm_whose_size_cannot_be_read_is_counted_as_skipped(self) -> None:
        self.idle_vms()
        (self.cg("c") / "memory.current").unlink()
        self.in_use(1500)
        log: list[tuple[str, int]] = []
        with self.kernel(log):
            self.swap.pressure_check()
            self.assertEqual(log, [("vm_b", 240 * MIB), ("vm_d", 160 * MIB)])
            self.assertEqual(self.swap.columns()["aswap_reclaim_skipped"], 1)
            self.swap.pressure_check()  # c is not counted a second time before its next turn end
        self.assertEqual((len(log), self.swap.columns()["aswap_reclaim_skipped"]), (2, 1))

    def test_swap_of_a_vm_that_pressure_selected_must_show_in_the_scan(self) -> None:
        vms = self.idle_vms()
        (self.cg("c") / "memory.swap.current").write_text(f"{8 * MIB}\n", encoding="utf-8")
        # c was only marked as idle: its swap is an older slot.
        rec = self.swap.before_wake("c", vms["c"].pid)
        self.assertEqual((rec["status"], rec["void"]), ("swap_not_found", 0))
        self.in_use(950)
        with self.kernel([]):
            self.swap.pressure_check()  # takes from b
        rec = self.swap.before_wake("b", vms["b"].pid)  # b's memory went to swap, and the scan shows none
        self.assertEqual((rec["status"], rec["void"]), ("swap_not_found", 1))


class ReclaimTest(StandInCase):
    def test_reclaim_goes_to_the_vm_s_own_file(self) -> None:
        a = self.add_vm("a", resident=100 * MIB)
        b = self.add_vm("b", resident=60 * MIB + 4096)
        rec = self.swap.turn_ended("a", a.pid)
        self.assertEqual(self.reclaim_text("a"), f"{80 * MIB} swappiness=100\n")
        self.assertEqual(self.reclaim_text("b"), "")
        self.assertEqual(
            (rec["status"], rec["cycle"], rec["cgroup"], rec["resident_kib"], rec["asked_kib"]),
            ("ok", 1, "vm_a", 100 * 1024, 80 * 1024),
        )
        rec = self.swap.turn_ended("b", b.pid)
        asked = int((60 * MIB + 4096) * 0.8) // 1024
        self.assertEqual(self.reclaim_text("b"), f"{asked * 1024} swappiness=100\n")
        self.assertEqual(rec["asked_kib"], asked)
        self.assertEqual(self.swap.turn_ended("a", a.pid)["cycle"], 2)
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_reclaim_writes"], cols["aswap_asked_kib"]), (3, 160 * 1024 + asked))

    def test_share_and_swappiness_are_settings(self) -> None:
        swap = AgentSwap(self.parent, proc_root=self.proc, reclaim_frac=0.5, swappiness=200)
        a = self.add_vm("a", resident=100 * MIB)
        swap.turn_ended("a", a.pid)
        self.assertEqual(self.reclaim_text("a"), f"{50 * MIB} swappiness=200\n")
        self.assertEqual((swap.columns()["aswap_reclaim_pct"], swap.columns()["aswap_swappiness"]), (50, 200))

    def test_refused_write_is_counted_and_the_run_goes_on(self) -> None:
        a = self.add_vm("a")
        b = self.add_vm("b")
        cg = self.cg("a")
        os.rename(cg / "memory.reclaim", cg / "memory.reclaim.off")
        rec = self.swap.turn_ended("a", a.pid)
        self.assertEqual((rec["status"], rec["reclaimed_kib"]), ("refused", 0))
        self.assertIn("ENOENT", rec["error"])
        self.assertFalse((cg / "memory.reclaim").exists())  # a control file is never created
        self.assertEqual(self.swap.turn_ended("b", b.pid)["status"], "ok")
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_reclaim_refused"], cols["aswap_reclaim_writes"], cols["aswap_reclaim_skipped"]),
                         (1, 1, 0))

    def test_short_reclaim_is_counted_apart(self) -> None:
        a = self.add_vm("a")
        with mock.patch.object(AgentSwap, "_write_reclaim", side_effect=OSError(errno.EAGAIN, "again")):
            rec = self.swap.turn_ended("a", a.pid)
        self.assertEqual(rec["status"], "short")
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_reclaim_short"], cols["aswap_reclaim_refused"], cols["aswap_reclaim_writes"]),
                         (1, 0, 0))

    def test_interrupted_write_is_not_sent_again(self) -> None:
        a = self.add_vm("a")
        path = self.cg("a") / "memory.reclaim"
        path.unlink()
        os.mkfifo(path)
        rd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        self.addCleanup(os.close, rd)
        wr = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        with contextlib.suppress(BlockingIOError):
            while True:
                os.write(wr, b"x" * 4096)  # the pipe is full: the next write waits
        os.close(wr)
        signals: list[int] = []

        def on_alarm(signum: int, frame: Any) -> None:
            signals.append(signum)
            with contextlib.suppress(BlockingIOError):
                while os.read(rd, 1 << 16):  # make room: a write that is sent again now goes through
                    pass

        old = signal.signal(signal.SIGALRM, on_alarm)
        self.addCleanup(signal.signal, signal.SIGALRM, old)
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        self.addCleanup(signal.setitimer, signal.ITIMER_REAL, 0)
        rec = self.swap.turn_ended("a", a.pid)
        self.assertEqual(signals, [signal.SIGALRM])
        self.assertEqual(rec["status"], "interrupted")
        self.assertIn("EINTR", rec["error"])
        left = b""
        with contextlib.suppress(BlockingIOError):
            left = os.read(rd, 1 << 16)
        self.assertEqual(left, b"")  # no second write arrived
        cols = self.swap.columns()
        self.assertEqual(
            (cols["aswap_reclaim_interrupted"], cols["aswap_reclaim_writes"], cols["aswap_reclaim_refused"],
             cols["aswap_reclaim_skipped"]),
            (1, 0, 0, 0),
        )

    def test_reclaimed_and_swapped_sizes_are_measured(self) -> None:
        a = self.add_vm("a", resident=100 * MIB)
        cg = self.cg("a")

        def kernel(path: Path, text: str) -> None:
            (cg / "memory.current").write_text(f"{30 * MIB + 100}\n", encoding="utf-8")
            (cg / "memory.swap.current").write_text(f"{64 * MIB + 2047}\n", encoding="utf-8")

        with mock.patch.object(AgentSwap, "_write_reclaim", side_effect=kernel):
            rec = self.swap.turn_ended("a", a.pid)
        self.assertEqual((rec["reclaimed_kib"], rec["swap_out_kib"]), (70 * 1024 - 1, 64 * 1024 + 1))
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_reclaimed_kib"], cols["aswap_swap_out_kib"]), (70 * 1024 - 1, 64 * 1024 + 1))

    def test_pid_of_another_cgroup_gets_no_reclaim(self) -> None:
        a = self.add_vm("a")
        b = self.add_vm("b")
        rec = self.swap.turn_ended("a", b.pid)
        self.assertEqual(rec["status"], "pid_not_in_cgroup")
        self.assertEqual((self.reclaim_text("a"), self.reclaim_text("b")), ("", ""))
        # A listed id that only starts with the VM's id is another process.
        (self.cg("a") / "cgroup.procs").write_text(f"{a.pid}7\n1{a.pid}\n", encoding="utf-8")
        self.assertEqual(self.swap.turn_ended("a", a.pid)["status"], "pid_not_in_cgroup")
        self.assertEqual(self.swap.before_wake("a", a.pid)["status"], "pid_not_in_cgroup")
        self.assertEqual(self.reclaim_text("a"), "")
        self.assertEqual(self.swap.columns()["aswap_reclaim_skipped"], 2)

    def test_empty_and_unreadable_size_get_no_reclaim(self) -> None:
        a = self.add_vm("a", resident=0)
        self.assertEqual(self.swap.turn_ended("a", a.pid)["status"], "nothing_resident")
        (self.cg("a") / "memory.current").unlink()
        rec = self.swap.turn_ended("a", a.pid)
        self.assertEqual((rec["status"], rec["resident_kib"]), ("no_memory_current", None))
        self.assertIn("memory.current", rec["error"])
        self.assertEqual(self.reclaim_text("a"), "")
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_reclaim_skipped"], cols["aswap_reclaim_writes"]), (2, 0))

    def test_two_vms_at_once(self) -> None:
        vms = {"a": self.add_vm("a", resident=100 * MIB), "b": self.add_vm("b", resident=40 * MIB)}
        self.mark(vms["a"], range(0, 8))
        self.mark(vms["b"], range(16, 20))
        recs: dict[str, list[dict[str, object]]] = {"a": [], "b": []}

        def run(name: str) -> None:
            for _ in range(5):
                recs[name].append(self.swap.turn_ended(name, vms[name].pid))
                vms[name].cmd("drop")  # the stand-in for the kernel's reclaim: the pages leave the page table
                recs[name].append(self.swap.before_wake(name, vms[name].pid))

        threads = [threading.Thread(target=run, args=(name,)) for name in vms]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for name, pages, asked in (("a", 8, 80 * MIB), ("b", 4, 32 * MIB)):
            self.assertEqual([r["vm"] for r in recs[name]], [name] * 10)
            self.assertEqual([r["cycle"] for r in recs[name]], [1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
            self.assertEqual({r["status"] for r in recs[name]}, {"ok"})
            self.assertEqual({r["readback_kib"] for r in recs[name][1::2]}, {pages * KIB_PER_PAGE})
            self.assertEqual(self.reclaim_text(name), f"{asked} swappiness=100\n")
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_reclaim_writes"], cols["aswap_readbacks"], cols["aswap_void"]), (10, 10, 0))
        self.assertEqual(cols["aswap_readback_kib"], 5 * 12 * KIB_PER_PAGE)

    def test_no_memory_is_kept_for_a_cycle(self) -> None:
        child = self.add_vm("a")
        self.mark(child, range(0, PAGES))
        self.live = False  # every cycle reads all 64 pages
        gc.collect()
        gc.disable()  # memory that only a full collection frees counts as kept
        self.addCleanup(gc.enable)
        start = 0
        for cycle in range(1, 10001):
            self.swap.turn_ended("a", child.pid)
            rec = self.swap.before_wake("a", child.pid)
            self.swap.parked("a", child.pid)
            if cycle == 200:
                start = rss_bytes()
            elif cycle % 500 == 0:
                self.assertLess(rss_bytes() - start, 32 * MIB, f"the process grew by cycle {cycle}")
        self.assertEqual((rec["cycle"], rec["readback_kib"]), (10000, PAGES * KIB_PER_PAGE))
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_reclaim_writes"], cols["aswap_readbacks"], cols["aswap_parked"]),
                         (10000, 10000, 10000))
        state = (len(self.swap._cycle), len(self.swap._idle), len(self.swap._wakes), self.swap._inflight)
        self.assertEqual(state, (1, 0, 0, 0))


class InterfaceTest(StandInCase):
    def test_parked_reads_and_writes_nothing(self) -> None:
        a = self.add_vm("a", resident=50 * MIB + 1023)
        rec = self.swap.parked("a", a.pid)
        self.assertEqual(
            (rec["status"], rec["resident_kib"], rec["swap_kib"], rec["anon_kib"], rec["kernel_kib"], rec["pagetables_kib"]),
            ("ok", 50 * 1024, 0, 40960, 3272, 1024),
        )
        self.assertEqual(self.reclaim_text("a"), "")
        self.assertEqual(self.swap.columns()["aswap_parked"], 1)

    def test_sizes_are_whole_kib_and_results_are_untouched(self) -> None:
        def listing() -> list[tuple[str, int, int]]:
            return sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in (REPO / "results").rglob("*"))

        before = listing()
        a = self.add_vm("a", resident=100 * MIB + 777)
        self.mark(a, range(3, 5))
        recs = [self.swap.turn_ended("a", a.pid), self.swap.before_wake("a", a.pid), self.swap.parked("a", a.pid)]
        self.assertEqual([r["event"] for r in recs], ["turn_ended", "before_wake", "parked"])
        sizes = [(k, v) for r in recs for k, v in r.items() if k.endswith("_kib")]
        sizes += [(k, v) for k, v in self.swap.columns().items() if k.endswith("_kib")]
        self.assertGreaterEqual(len(sizes), 28)
        for key, value in sizes:
            self.assertTrue(value is None or type(value) is int, (key, value))
        self.assertEqual(listing(), before)

    def test_row_names_the_gate_and_the_rule(self) -> None:
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_admission"], cols["aswap_room_order"], cols["aswap_room_pct"], cols["aswap_threads"]),
                         (0, "largest", 90, 4))
        self.swap.admission = 1
        self.assertEqual(self.swap.columns()["aswap_admission"], 1)

    def test_make_cgroup(self) -> None:
        path = self.swap.make_cgroup("a0001")
        self.assertEqual(path, self.parent / "vm_a0001")
        self.assertTrue(path.is_dir())
        ctl = self.parent / "cgroup.subtree_control"
        self.assertIn("+memory", ctl.read_text(encoding="utf-8"))
        ctl.write_text("cpu memory pids\n", encoding="utf-8")  # the controller is on: no write
        self.swap.make_cgroup("a0002")
        self.assertEqual(ctl.read_text(encoding="utf-8"), "cpu memory pids\n")
        for bad in ("../x", "a/b", "", ".hid"):
            with self.assertRaises(ValueError):
                self.swap.cgroup_dir(bad)
        with self.assertRaises(OSError):
            AgentSwap(self.tmp / "not_a_cgroup").make_cgroup("a")

    def test_remove_cgroup(self) -> None:
        path = self.swap.make_cgroup("x")
        (path / "cgroup.procs").write_text("4242\n", encoding="utf-8")
        (self.proc / "4242").mkdir(parents=True)
        self.swap.turn_ended("x", 4242)
        self.assertIn("x", self.swap._cycle)
        rec = self.swap.remove_cgroup("x")  # a folder with a file in it stands for a cgroup that holds a process
        self.assertEqual((rec["event"], rec["status"], rec["cgroup"]), ("removed", "refused", "vm_x"))
        self.assertIn("ENOTEMPTY", rec["error"])
        self.assertIn("x", self.swap._cycle)
        (path / "cgroup.procs").unlink()
        self.assertEqual(self.swap.remove_cgroup("x")["status"], "ok")
        self.assertFalse(path.exists())
        self.assertEqual((self.swap._cycle, self.swap._idle), ({}, {}))
        self.assertEqual(self.swap.remove_cgroup("x")["status"], "missing")
        cols = self.swap.columns()
        self.assertEqual((cols["aswap_removed"], cols["aswap_remove_refused"]), (2, 1))

    def test_busy_children(self) -> None:
        self.assertEqual(agent_swap.busy_children(self.parent), [])
        self.add_vm("a")
        empty = self.swap.make_cgroup("b")
        (empty / "cgroup.procs").write_text("\n", encoding="utf-8")
        deep = self.swap.make_cgroup("c") / "inner"
        deep.mkdir()
        (deep / "cgroup.procs").write_text("77\n", encoding="utf-8")
        (self.parent / "cgroup.procs").write_text("1\n", encoding="utf-8")  # the parent itself does not count
        self.assertEqual(agent_swap.busy_children(self.parent), ["vm_a", "vm_c/inner"])
        self.assertEqual(agent_swap.busy_children(self.tmp / "no_such_folder"), [])

    def test_memory_sum(self) -> None:
        self.add_vm("a", resident=100 * MIB)
        self.add_vm("b", resident=50 * MIB + 1024)
        self.swap.make_cgroup("c")  # no memory.current
        (self.parent / "memory.current").write_text(f"{151 * MIB}\n", encoding="utf-8")
        self.assertEqual(self.swap.memory_sum(), {"parent_kib": 151 * 1024, "children_kib": 150 * 1024 + 1,
                                                  "children": 3, "children_unread": 1})

    def test_settings_are_checked(self) -> None:
        for kwargs in ({"reclaim_frac": 0.0}, {"reclaim_frac": 1.5}, {"swappiness": 201}, {"swappiness": -1},
                       {"threads": 0}, {"room_order": "newest"}, {"room_frac": 0.0}, {"room_frac": 1.1}):
            with self.assertRaises(ValueError):
                AgentSwap(self.parent, **kwargs)


class ProbeTest(unittest.TestCase):
    def test_fs_type(self) -> None:
        mounts = "/dev/root / ext4 rw 0 0\ntmpfs /run tmpfs rw 0 0\n/dev/nvme1n1 /data xfs rw 0 0\n"
        self.assertEqual(swap_readback_probe.fs_type("/run", mounts), "tmpfs")
        self.assertEqual(swap_readback_probe.fs_type("/data", mounts), "xfs")
        self.assertEqual(swap_readback_probe.fs_type("/database", mounts), "ext4")

    def test_both_steps_run_to_their_end(self) -> None:
        # On a host without swap the page-out moves nothing, so the answer is "unknown".
        with tempfile.NamedTemporaryFile() as backing:
            backing.truncate(16 * PAGE)
            for kind in ("file", "anon"):
                out = swap_readback_probe.probe_kind(backing.name, 16, kind, settle_s=0.0)
                self.assertEqual((out["kind"], out["pageout"]), (kind, "OK"))
                self.assertGreaterEqual(out["touch_major_faults"], 0)
                self.assertEqual((out["readv_errno"], out["readv_unread_pages"]), (0, 0))
                for key in ("willneed_reads_back", "readv_reads_back"):
                    self.assertIn(out[key], ("unknown", "yes", "no"))
                if out["swapped"] == 0:
                    self.assertEqual(out["willneed_reads_back"], "unknown")

    def test_host_line_names_the_ptrace_setting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            self.assertEqual(
                swap_readback_probe.host_line(proc),
                f"HOST kernel=unknown boot_id=unknown swap_areas=0 kernel.yama.ptrace_scope=not_set "
                f"vm.page-cluster=unknown uid={os.geteuid()}",
            )
            for rel, text in (("sys/kernel/osrelease", "7.0.0-test\n"), ("sys/kernel/yama/ptrace_scope", "1\n"),
                              ("sys/kernel/random/boot_id", "b007-1d\n"),
                              ("sys/vm/page-cluster", "3\n"),
                              ("swaps", "Filename Type Size Used Priority\n/swap/a file 8 0 -2\n/swap/b file 8 0 -3\n")):
                (proc / rel).parent.mkdir(parents=True, exist_ok=True)
                (proc / rel).write_text(text, encoding="utf-8")
            self.assertEqual(
                swap_readback_probe.host_line(proc),
                f"HOST kernel=7.0.0-test boot_id=b007-1d swap_areas=2 kernel.yama.ptrace_scope=1 "
                f"vm.page-cluster=3 uid={os.geteuid()}",
            )

    def test_host_without_swap_gets_two_lines(self) -> None:
        with open("/proc/swaps", encoding="utf-8") as f:
            if len(f.read().splitlines()) > 1:
                self.skipTest("the host has swap")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = swap_readback_probe.main([])
        self.assertEqual(code, 2)
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], swap_readback_probe.host_line())
        self.assertIn(" kernel.yama.ptrace_scope=", lines[0])
        self.assertTrue(lines[1].startswith("NO_SWAP "))


if __name__ == "__main__":
    unittest.main()
