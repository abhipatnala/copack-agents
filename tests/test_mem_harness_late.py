"""--touch-mb and --fc-fd-limit: the size of the first turn's touch, and a
descriptor limit for each VM process of a live baseline alone."""

from __future__ import annotations

import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks import density_stress
from benchmarks import mem_harness as mh
from copack_agents.fc_coordinator import FCCoordinator
from tests import test_mem_harness_pages as c_guest
from tests.test_mem_harness_common import MockRun
from tests.test_mem_harness_d2a import guest_commands
from tests.test_mem_harness_review import mock_paths

OLD_HEADER = density_stress.FIELDNAMES + mh.DENSITY_NEW_COLUMNS
LATE = list(mh.LATE_SHAPE_COLUMNS)
COLS = LATE + [mh.TOUCH_WRITTEN_COLUMN]  # the columns of a run that sets an option, in their order
WORDS_2048 = ["prlimit", "--nofile=2048:2048", "--", "sh", "-c", 'exec "$@" </dev/null', "sh"]
HAS_CC = shutil.which("gcc") is not None or shutil.which("cc") is not None


def setUpModule() -> None:
    c_guest.setUpModule()  # builds the host driver of the C guest's code


def tearDownModule() -> None:
    c_guest.tearDownModule()


def first_turns(seen: list[str]) -> list[list[str]]:
    """The TOUCH commands of first turns: their seed is 10000 + the VM's number."""
    return [c.split() for c in seen if c.startswith("TOUCH ") and 10000 <= int(c.split()[3]) < 50000]


def real_launch(shape: mh.Shape, keep: list[Any] | None = None) -> tuple[list[str], list[str]]:
    """One launch and one re-wake of the real baseline runner, with stand-ins for
    the spawn, Firecracker's API and the guest. Returns the spawn command and the
    guest's commands. `keep` gets the runner."""
    with tempfile.TemporaryDirectory() as td:
        runner = density_stress.UnscheduledBaselineRunner.__new__(density_stress.UnscheduledBaselineRunner)
        runner.mode, runner.workload, runner.paths = "S0_noswap_golden", "calib_c", mock_paths(td)
        runner.guest_mem_mb, runner.use_golden = shape.guest_mem_mb, True
        runner.golden_vmstate, runner.golden_mem = Path(td) / "vmstate", Path(td) / "mem"
        runner.slot_dir, runner.slot_vsock = Path(td) / "slot", Path(td) / "slot" / "v.sock"
        runner.ledger, runner.times = None, mh.StepTimes()
        runner._lock, runner._procs = threading.Lock(), {}
        runner.shape = shape
        runner.cgroup = mock.Mock()
        runner.cgroup.spawn_in_cgroup.return_value = mock.Mock(**{"poll.return_value": None})
        guest: list[str] = []

        def rpc(_vsock: object, _port: int, cmd: str, **_k: object) -> str:
            guest.append(cmd)
            return "OK 2 9344"

        with mock.patch.object(density_stress, "fc_api_request", lambda *a, **k: (204, "")), \
                mock.patch.object(density_stress, "wait_file", lambda *a, **k: None), \
                mock.patch.object(density_stress, "wait_guest_ready", lambda *a, **k: 1.0), \
                mock.patch.object(density_stress, "vsock_rpc", rpc):
            runner.launch_and_init(0)
            runner.rewake_and_verify(0)
        if keep is not None:
            keep.append(runner)
        (cmd,), _kwargs = runner.cgroup.spawn_in_cgroup.call_args
        sock_dir = Path(runner.paths.sockets_dir) / "a0000"
        tail = [str(sock_dir), str(runner.slot_dir), runner.paths.firecracker_bin, str(sock_dir / "api.sock")]
        assert cmd[-4:] == tail, cmd
        return cmd[:-4], guest


# The spawn command of the harness before these options, without its four paths.
OLD_SPAWN = ["unshare", "-m", "--propagation", "private", "--",
             "sh", "-c", 'mount --bind "$1" "$2" && exec "$3" --api-sock "$4"', "_"]


class NoOptionTest(unittest.TestCase):
    """With neither option, the harness writes what it wrote and sends what it sent."""

    def test_the_default_shape_has_no_late_column_and_no_spawn_word(self) -> None:
        self.assertEqual(mh.Shape().late_columns(), {})
        self.assertEqual(mh.Shape().cell_extra(), {})
        self.assertEqual(mh.fc_fd_limit_words(0), [])
        self.assertFalse(set(COLS) & set(OLD_HEADER))
        self.assertEqual((mh.Shape().touch_mb, mh.Shape().fc_fd_limit), (36.5, 0))

    def test_a_run_with_neither_option_has_the_columns_and_commands_it_had(self) -> None:
        for extra in ((), ("--touch-mb", "36.5", "--fc-fd-limit", "0")):  # the defaults, named or not
            seen, patch = guest_commands()
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as td, patch:
                run = MockRun(td, *extra, modes=("S0_noswap_golden", "V2_uffd_noswap")).run()
                self.assertEqual(run.rc, 0, run.stdout[-1500:])
                self.assertEqual(run.csv_header(), OLD_HEADER)
                for row in run.jsonl("density.jsonl"):
                    self.assertFalse(set(COLS) & set(row), sorted(row))
                    self.assertFalse([p for p in row["cell_extra"].split(";") if p.split("=")[0] in COLS])
                for row in run.summary():
                    self.assertFalse(set(COLS) & set(row))
                self.assertEqual({t[1] for t in first_turns(seen)}, {"36.5"})
                self.assertEqual(len(first_turns(seen)), 32)

    def test_the_real_runner_spawns_and_touches_as_before(self) -> None:
        cmd, guest = real_launch(mh.Shape())
        self.assertEqual(cmd, OLD_SPAWN)
        self.assertEqual(guest, ["SET_AGENT 1", "TOUCH 36.5 uniform 10000 0", "VERIFY_DIRTY",
                                 "TOUCH 4.0 uniform 50000 0"])

    def test_the_default_touch_in_a_smaller_heap_still_passes(self) -> None:
        # A guest of 64 MiB has a heap of 32 MiB: its first turn touched the whole heap before, and does now.
        mh.Shape(guest_mem_mb=64).check("calib_c", ["S0_noswap_golden"])

    def test_a_file_from_before_takes_default_rows_and_refuses_a_run_with_an_option(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(MockRun(td, modes=("S0_noswap_golden",)).run().rc, 0)
            with self.assertRaises(ValueError) as caught:
                MockRun(td, "--touch-mb", "12", modes=("S0_noswap_golden",)).run()
            self.assertIn("exists with another header (111 columns, this run has 114)", str(caught.exception))
            again = MockRun(td, modes=("S0_noswap_golden",)).run()
            self.assertEqual((again.rc, again.csv_header(), len(again.csv_rows())), (0, OLD_HEADER, 6))


class TouchSizeTest(unittest.TestCase):
    def test_the_size_reaches_the_guest_in_a_baseline_and_in_a_scheduled_mode(self) -> None:
        for mode in ("S0_noswap_golden", "V2_uffd_noswap"):
            for arg, word in (("0.5", "0.5"), ("12", "12.0"), ("73", "73.0")):
                seen, patch = guest_commands()
                with self.subTest(mode=mode, arg=arg), tempfile.TemporaryDirectory() as td, patch:
                    run = MockRun(td, "--touch-mb", arg, modes=(mode,), max_vms=16).run()
                    self.assertEqual(run.rc, 0, run.stdout[-1500:])
                    firsts = first_turns(seen)
                    self.assertEqual(len(firsts), 16)
                    self.assertEqual({t[1] for t in firsts}, {word})
                    # The change of a re-wake keeps its own size.
                    later = [c.split() for c in seen if c.startswith("TOUCH ") and int(c.split()[3]) >= 50000]
                    self.assertTrue(later)
                    self.assertEqual({t[1] for t in later}, {"4.0"})
                    self.assertEqual(run.csv_rows()[-1]["status"], "CAP_OK:16/16")  # every VM still verifies

    def test_the_size_is_the_hint_that_the_coordinator_gets(self) -> None:
        hints: list[object] = []
        real = FCCoordinator.release_after_turn

        def release(self: FCCoordinator, agent_id: str, *args: object, **kwargs: object) -> object:
            hints.append(kwargs.get("dirty_mb_hint"))
            return real(self, agent_id, *args, **kwargs)  # type: ignore[arg-type]

        for extra, hint in ((("--touch-mb", "0.5"), 0.5), ((), 36.5)):
            hints.clear()
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as td, \
                    mock.patch.object(FCCoordinator, "release_after_turn", release):
                run = MockRun(td, *extra, modes=("V2_uffd_noswap",), max_vms=16).run()
                self.assertEqual(run.rc, 0, run.stdout[-1500:])
                # 16 first turns give the size, and each re-wake gives no hint.
                self.assertEqual([h for h in hints if h is not None], [hint] * 16)
                self.assertIn(None, hints)

    def test_the_real_runner_sends_the_size(self) -> None:
        cmd, guest = real_launch(mh.Shape(touch_mb=0.5, touch="dense"))
        self.assertEqual(cmd, OLD_SPAWN)  # the touch size adds no word to the spawn
        self.assertEqual(guest, ["SET_AGENT 1", "TOUCH 0.5 seq 10000 0", "VERIFY_DIRTY", "TOUCH 4.0 seq 50000 0"])

    def test_the_row_has_the_size_after_every_other_column(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--touch-mb", "0.5", modes=("S0_noswap_golden", "V2_uffd_noswap")).run()
            header = run.csv_header()
            self.assertEqual((header[:-3], header[-3:]), (OLD_HEADER, COLS))
            for r in run.csv_rows():
                # The stand-in runtime has no size written: its guest writes 1/64 of the pages.
                self.assertEqual((r["touch_mb"], r["fc_fd_limit"], r["touch_written_mb"]), ("0.5", "0", ""))
            for row in run.jsonl("density.jsonl"):
                self.assertEqual((row["touch_mb"], row["fc_fd_limit"], row["touch_written_mb"]), (0.5, 0, None))
                named = [p for p in row["cell_extra"].split(";") if p.split("=")[0] in LATE]
                self.assertEqual(named, ["touch_mb=0.5"])  # only what differs is in the cell's name
            for row in run.summary():
                self.assertEqual(row["touch_mb"], 0.5)

    def test_a_size_that_the_guest_would_not_touch_is_refused_before_any_file(self) -> None:
        cases = (
            (("--touch-mb", "0"), "calib_c", "--touch-mb must be from one page"),
            (("--touch-mb", "-1"), "calib_c", "--touch-mb must be from one page"),
            (("--touch-mb", "0.001"), "calib_c", "--touch-mb must be from one page"),  # under one page
            (("--touch-mb", "nan"), "calib_c", "--touch-mb must be from one page"),
            (("--touch-mb", "inf"), "calib_c", "the guest's heap of 512 MiB"),
            (("--touch-mb", "512.5"), "calib_c", "the guest's heap of 512 MiB"),
            (("--touch-mb", "65", "--guest-mem-mb", "128"), "calib_c", "the guest's heap of 64 MiB"),
            (("--touch-mb", "12"), "py314", "--touch-mb is an option of the calib_c guest"),
        )
        for extra, workload, text in cases:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError) as caught:
                    MockRun(td, *extra, modes=("S0_noswap_golden",), workload=workload).run()
                self.assertIn(text, str(caught.exception))
                self.assertEqual(list(Path(td).iterdir()), [])
        with tempfile.TemporaryDirectory() as td, self.assertRaises(SystemExit):
            MockRun(td, "--touch-mb", "many", modes=("S0_noswap_golden",)).run()
        # The two ends that pass: one page (6 places), and the whole heap.
        for shape in (mh.Shape(touch_mb=0.003907), mh.Shape(touch_mb=512.0),
                      mh.Shape(touch_mb=64.0, guest_mem_mb=128)):
            shape.check("calib_c", ["S0_noswap_golden", "V2_uffd_noswap"])


@unittest.skipUnless(HAS_CC, "no C compiler on this host")
class CGuestTouchSizeTest(unittest.TestCase):
    """The guest's own C code, run on the host: what it does with a size."""

    def touched(self, heap_mb: int, size: str, mode: str = "uniform") -> int:
        """Pages that the guest has written after one TOUCH of `size` in a new heap."""
        reply = c_guest.guest(f"ALLOC {heap_mb} 1", f"TOUCH {size} {mode} 10000 0")[-1].split()
        self.assertEqual(reply[:2], ["OK", "2"])
        return int(reply[2])

    def test_half_a_mebibyte_is_128_pages(self) -> None:
        self.assertEqual(self.touched(512, "0.5", "seq"), 128)
        scattered = self.touched(512, "0.5")  # 128 draws over 131,072 pages: a few may repeat
        self.assertTrue(120 <= scattered <= 128, scattered)
        self.assertEqual(self.touched(512, "12.0", "seq"), 12 * 256)  # the text that the harness sends for 12

    def test_what_the_harness_refuses_the_guest_would_take_without_an_error(self) -> None:
        self.assertEqual(self.touched(2, "0"), 0)        # no page: a check of the dirty pages checks none
        self.assertEqual(self.touched(2, "0.001"), 0)    # under half a page
        self.assertEqual(self.touched(2, "600", "seq"), 512)  # above the heap: the heap, not the size


class VmDescriptorLimitTest(unittest.TestCase):
    def test_the_limit_reaches_the_spawn_of_the_real_runner(self) -> None:
        cmd, guest = real_launch(mh.Shape(fc_fd_limit=2048))
        self.assertEqual(cmd, WORDS_2048 + OLD_SPAWN)
        self.assertEqual(guest[1], "TOUCH 36.5 uniform 10000 0")
        self.assertEqual(mh.fc_fd_limit_words(2048), WORDS_2048)
        self.assertEqual(mh.fc_fd_limit_words(65536)[1], "--nofile=65536:65536")

    # What Firecracker v1.11.0 does at its start: dup2(0, limit - 1), then close. The
    # child prints its two limits, whether that call worked, the size of its descriptor
    # table, its process id and what descriptor 0 is.
    CHILD = (
        "import os, resource\n"
        "soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)\n"
        "try:\n"
        "    os.dup2(0, soft - 1)\n"
        "    os.close(soft - 1)\n"
        "    sized, zero = 'sized', os.readlink('/proc/self/fd/0')\n"
        "except OSError:\n"
        "    sized, zero = 'unsized', '-'\n"
        "with open('/proc/self/status') as f:\n"
        "    table = [line.split()[1] for line in f if line.startswith('FDSize:')][0]\n"
        "print(soft, hard, sized, table, os.getpid(), zero)\n"
    )

    def child(self, words: list[str]) -> tuple[list[str], int]:
        """Run CHILD behind `words`, from a parent whose descriptor 0 is closed."""
        proc = subprocess.Popen([*words, sys.executable, "-c", self.CHILD], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, preexec_fn=lambda: os.close(0))
        out, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 0, err)
        return out.split(), proc.pid

    @unittest.skipUnless(shutil.which("prlimit") and Path("/proc/self/status").exists(),
                         "needs prlimit and /proc")
    def test_a_real_process_gets_the_limit_and_an_open_descriptor_0_and_the_harness_keeps_its_own(self) -> None:
        own = resource.getrlimit(resource.RLIMIT_NOFILE)
        if own[1] != resource.RLIM_INFINITY and own[1] < 2048:
            self.skipTest(f"the hard limit of this process is {own[1]}")
        soft, hard, sized, table, pid, zero = self.child(mh.fc_fd_limit_words(2048))[0]
        self.assertEqual((soft, hard, sized, zero), ("2048", "2048", "sized", "/dev/null"))
        self.assertGreaterEqual(int(table), 2048)  # the table holds the limit: what vm_fdsize shows
        # Without the words, the same call fails in a process that starts with descriptor 0
        # closed, and the process has the limit of the harness. (The size of its table is
        # not compared: a kernel may grow the table before it refuses the call.)
        soft0, _hard0, sized0, _table0, _pid0, _zero0 = self.child([])[0]
        self.assertEqual((soft0, sized0), (str(own[0]), "unsized"))
        self.assertEqual(resource.getrlimit(resource.RLIMIT_NOFILE), own)  # the harness's own limit

    @unittest.skipUnless(shutil.which("prlimit") and Path("/proc/self/status").exists(),
                         "needs prlimit and /proc")
    def test_the_words_keep_the_process_id(self) -> None:
        out, pid = self.child(mh.fc_fd_limit_words(256))
        self.assertEqual(int(out[4]), pid)

    def test_the_row_has_the_limit_and_the_harness_keeps_its_own(self) -> None:
        own = resource.getrlimit(resource.RLIMIT_NOFILE)
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--fc-fd-limit", "2048", modes=("S0_noswap_golden", "S0_noswap_unique")).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            header = run.csv_header()
            self.assertEqual((header[:-3], header[-3:]), (OLD_HEADER, COLS))
            for r in run.csv_rows():
                self.assertEqual((r["touch_mb"], r["fc_fd_limit"], r["touch_written_mb"]), ("36.5", "2048", ""))
                self.assertEqual(r["fd_limit"], str(mh.current_fd_limit()))  # the harness's limit, as before
            for row in run.jsonl("density.jsonl"):
                self.assertEqual((row["touch_mb"], row["fc_fd_limit"]), (36.5, 2048))
                named = [p for p in row["cell_extra"].split(";") if p.split("=")[0] in LATE]
                self.assertEqual(named, ["fc_fd_limit=2048"])
        self.assertEqual(resource.getrlimit(resource.RLIMIT_NOFILE), own)

    def test_both_options_in_one_run(self) -> None:
        seen, patch = guest_commands()
        with tempfile.TemporaryDirectory() as td, patch:
            run = MockRun(td, "--touch-mb", "73", "--fc-fd-limit", "4096", modes=("S1_swap_8g_golden",)).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            self.assertEqual({(r["touch_mb"], r["fc_fd_limit"]) for r in run.csv_rows()}, {("73.0", "4096")})
            named = [p for p in run.jsonl("density.jsonl")[0]["cell_extra"].split(";") if p.split("=")[0] in LATE]
            self.assertEqual(sorted(named), ["fc_fd_limit=4096", "touch_mb=73.0"])
            self.assertEqual({t[1] for t in first_turns(seen)}, {"73.0"})

    def test_a_limit_that_cannot_be_set_is_refused_before_any_file(self) -> None:
        cases = (
            (("--fc-fd-limit", "-1"), ("S0_noswap_golden",), "--fc-fd-limit must be 0 or at least 64"),
            (("--fc-fd-limit", "1"), ("S0_noswap_golden",), "--fc-fd-limit must be 0 or at least 64"),
            (("--fc-fd-limit", "63"), ("S0_noswap_golden",), "--fc-fd-limit must be 0 or at least 64"),
            (("--fc-fd-limit", "2048"), ("V2_uffd_noswap",), "which --fc-fd-limit does not reach"),
            (("--fc-fd-limit", "2048"), ("S0_noswap_golden", "V2_file_noswap"), "mode V2_file_noswap"),
        )
        for extra, modes, text in cases:
            with self.subTest(extra=extra, modes=modes), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError) as caught:
                    MockRun(td, *extra, modes=modes).run()
                self.assertIn(text, str(caught.exception))
                self.assertEqual(list(Path(td).iterdir()), [])
        with tempfile.TemporaryDirectory() as td, self.assertRaises(SystemExit):
            MockRun(td, "--fc-fd-limit", "2048.5", modes=("S0_noswap_golden",)).run()  # no whole number
        mh.Shape(fc_fd_limit=64).check("calib_c", ["S0_noswap_golden"])  # the lowest that passes

    def test_the_host_check_of_a_real_run(self) -> None:
        low = mock.patch.object(resource, "getrlimit", lambda _what: (1024, 4096))
        user = mock.patch.object(os, "geteuid", lambda: 1000)
        root = mock.patch.object(os, "geteuid", lambda: 0)
        tool = mock.patch.object(shutil, "which", lambda _name: "/usr/bin/prlimit")
        no_tool = mock.patch.object(shutil, "which", lambda _name: None)
        with low, user, tool:
            mh.check_fc_fd_limit(0)
            mh.check_fc_fd_limit(4096)  # the hard limit itself
            with self.assertRaises(RuntimeError) as caught:
                mh.check_fc_fd_limit(4097)
            self.assertIn("the hard limit is 4096 and only root can raise it", str(caught.exception))
            mh.check_fc_fd_limit(4097, mock=True)  # a mock run starts no process
        with low, root, tool:
            mh.check_fc_fd_limit(65536)
        with low, root, no_tool:
            mh.check_fc_fd_limit(0)
            with self.assertRaises(RuntimeError) as caught:
                mh.check_fc_fd_limit(2048)
            self.assertIn("needs the prlimit tool", str(caught.exception))


class LookFixesTest(unittest.TestCase):
    """The four musts and two notes of the fresh look, each by its smallest input."""

    @unittest.skipUnless(Path("/proc/sys/fs/nr_open").exists(), "needs /proc/sys/fs/nr_open")
    def test_m1_a_limit_above_nr_open_is_refused_for_root_before_any_file(self) -> None:
        nr_open = int(Path("/proc/sys/fs/nr_open").read_text().strip())
        root = mock.patch.object(os, "geteuid", lambda: 0)
        for limit in (nr_open + 1, 2**31, 2**63, 2**64, 10**30):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as td, root:
                with self.assertRaises(RuntimeError) as caught:
                    MockRun(td, "--runtime", "firecracker", "--fc-fd-limit", str(limit),
                            modes=("S0_noswap_golden",)).run()
                self.assertIn(f"is above the kernel's fs.nr_open of {nr_open}", str(caught.exception))
                self.assertEqual(list(Path(td).iterdir()), [])
        with tempfile.TemporaryDirectory() as td, root, mock.patch.object(shutil, "which", lambda _n: "/bin/prlimit"):
            (Path(td) / "sys" / "fs").mkdir(parents=True)
            (Path(td) / "sys" / "fs" / "nr_open").write_text("4096\n", encoding="utf-8")
            mh.check_fc_fd_limit(4096, proc_root=td)  # the kernel's value itself passes
            with self.assertRaises(RuntimeError):
                mh.check_fc_fd_limit(4097, proc_root=td)
            (Path(td) / "sys" / "fs" / "nr_open").write_text("", encoding="utf-8")
            with self.assertRaises(RuntimeError) as caught:
                mh.check_fc_fd_limit(2048, proc_root=td)
            self.assertIn("cannot read the kernel's fs.nr_open", str(caught.exception))

    def test_m2_the_cycled_vms_get_the_size_of_the_row(self) -> None:
        from tests.test_freeze_cycles import CycleRun
        for extra, size in ((("--touch-mb", "12"), "12.0"), ((), "36.5")):
            seen, patch = guest_commands()
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as td, patch:
                run = CycleRun(td, 1, 1, *extra, modes=("V2_uffd_noswap",), max_vms=16, memory_max_mb=5120).run()
                self.assertEqual(run.rc, 0, run.stdout[-1500:])
                firsts = first_turns(seen)
                self.assertEqual(len(firsts), 18, "16 VMs of the ramp and the 2 of the cycle")
                self.assertEqual({t[1] for t in firsts}, {size})
                if extra:
                    self.assertEqual({r["touch_mb"] for r in run.csv_rows()}, {"12.0"})

    def test_m3_the_row_says_the_size_asked_for_and_the_size_written(self) -> None:
        # The look's input: the default size in a heap of 32 MiB, with a late column.
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--fc-fd-limit", "2048", "--guest-mem-mb", "64", modes=("S0_noswap_unique",)).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["touch_mb"], row["touch_written_mb"]), (36.5, None))  # asked; none on the stand-in
        # The real runner keeps the guest's own count of each VM's first turn.
        keep: list[Any] = []
        real_launch(mh.Shape(guest_mem_mb=64, fc_fd_limit=2048), keep)
        self.assertEqual(keep[0].first_pages, {0: 9344})  # the stand-in guest's reply "OK 2 9344"
        self.assertEqual(mh.touch_written_mb([9344], mock=False), 36.5)

    @unittest.skipUnless(HAS_CC, "no C compiler on this host")
    def test_m3_m4_the_size_written_is_what_the_c_guest_wrote(self) -> None:
        def pages(heap_mb: int, cmd: str) -> int:
            reply = c_guest.guest(f"ALLOC {heap_mb} 1", cmd)[-1]
            n = mh.touch_reply_pages(reply)
            assert n is not None, reply
            return n
        # M4: scattered 12 MiB in a heap of 512 MiB has repeats: 3,029 pages, 11.832031 MiB.
        twelve = pages(512, "TOUCH 12.0 uniform 10000 0")
        self.assertEqual(twelve, 3029)
        self.assertEqual(mh.touch_written_mb([twelve], mock=False), 11.832031)
        self.assertEqual(mh.touch_written_mb([pages(512, "TOUCH 12.0 seq 10000 0")], mock=False), 12.0)
        # M3: the default 36.5 in a heap of 32 MiB writes at most the heap.
        small = pages(32, "TOUCH 36.5 uniform 10000 0")
        self.assertLessEqual(mh.touch_written_mb([small], mock=False), 32.0)
        # The mean over VMs, and where there is none.
        self.assertEqual(mh.touch_written_mb([3029, 3072], mock=False), round(6101 / 2 / 256, 6))
        self.assertIsNone(mh.touch_written_mb([], mock=False))
        self.assertIsNone(mh.touch_written_mb([3029], mock=True))
        for reply in ("OK 2", "FAIL 3", "OK aid=1 entries=62 rss=125.0", "OK 2 x", ""):
            self.assertIsNone(mh.touch_reply_pages(reply), reply)

    def test_m4_each_first_turn_reply_reaches_the_column(self) -> None:
        calls: list[tuple[list[int], bool]] = []
        real = mh.touch_written_mb

        def record(pages: list[int], mock_runtime: bool) -> float | None:
            calls.append((list(pages), mock_runtime))
            return real(pages, mock_runtime)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(mh, "touch_written_mb", record):
            run = MockRun(td, "--touch-mb", "12", modes=("V2_uffd_noswap",)).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
        last, was_mock = calls[-1]
        self.assertTrue(was_mock)
        self.assertEqual(len(last), 16)  # one count for each VM's first turn
        self.assertTrue(all(isinstance(n, int) and n > 0 for n in last))

    def test_a_guest_that_is_sent_no_touch_has_no_size(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--fc-fd-limit", "2048", modes=("S0_noswap_golden",), workload="py314").run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["touch_mb"], row["fc_fd_limit"], row["touch_written_mb"]), (None, 2048, None))

    def test_a_size_with_more_than_6_places_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError) as caught:
                MockRun(td, "--touch-mb", "36.4999999", modes=("S0_noswap_golden",)).run()
            self.assertIn("at most 6 decimal places", str(caught.exception))
            self.assertEqual(list(Path(td).iterdir()), [])
        mh.Shape(touch_mb=12.123456).check("calib_c", ["S0_noswap_golden"])

    def test_an_early_exit_names_the_wrapper(self) -> None:
        def launch(shape: mh.Shape) -> str:
            with tempfile.TemporaryDirectory() as td:
                runner = density_stress.UnscheduledBaselineRunner.__new__(density_stress.UnscheduledBaselineRunner)
                runner.mode, runner.workload, runner.paths = "S0_noswap_golden", "calib_c", mock_paths(td)
                runner.use_golden, runner.slot_dir = True, Path(td) / "slot"
                runner.times, runner._lock, runner._procs = mh.StepTimes(), threading.Lock(), {}
                runner.shape, runner.cgroup = shape, mock.Mock()
                runner.cgroup.spawn_in_cgroup.return_value = mock.Mock(pid=7, returncode=1,
                                                                       **{"poll.return_value": 1})
                with self.assertRaises(RuntimeError) as caught:
                    runner.launch_and_init(0)
                return str(caught.exception)
        self.assertIn("exited early (1)", launch(mh.Shape(fc_fd_limit=2048)))
        self.assertIn("that process was the prlimit wrapper", launch(mh.Shape(fc_fd_limit=2048)))
        plain = launch(mh.Shape())
        self.assertIn("exited early (1)", plain)
        self.assertNotIn("prlimit", plain)


if __name__ == "__main__":
    unittest.main()
