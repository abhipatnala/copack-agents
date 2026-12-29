"""The seam for the modes: three hooks of a mode, called by the density harness.

A mode's hooks run when a VM's turn ends, before a VM is used again and when a
VM is parked. The default modes have no hooks, and their rows stay as they were.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import copack_agents
from benchmarks import density_stress
from benchmarks import mem_harness as mh
from benchmarks import mem_modes
from copack_agents.cgroup import CgroupV2Controller
from tests.test_mem_harness_common import MockRun

FIX = Path(__file__).resolve().parent / "fixtures" / "mem_harness"
OLD_ROWS = FIX / "default-modes-rows.json"

# --- The rows of the default modes --------------------------------------------------------

# Values that follow the clock, the host or a random id. They are compared as "~".
# Every other value of a row is compared as the text the file holds.
VOLATILE = frozenset({
    "run_id", "start_utc", "hash_seed", "elapsed_s", "wake_p50_ms", "wake_p95_ms", "wake_max_ms",
    "coord_rss_mb", "uffd_rss_mb", "host_avail_drop_gb", "disk_delta_gb", "ssd_read_gb",
    "ssd_write_gb", "fd_limit", "host_swap_total_mb", "zswap_enabled", "zswap_compressor",
    "lru_gen_enabled", "swappiness", "thp_enabled", "golden_pin_rss_mb", "golden_disk_gb",
    "dev_used_delta_gb", "dev_read_gb", "dev_write_gb", "fork_p50_ms", "fork_p95_ms",
    "thaw_p50_ms", "thaw_p95_ms", "admit_wait_p50_ms", "admit_wait_p95_ms",
    "rewake_verify_p50_ms", "rewake_verify_p95_ms", "freeze_p50_ms", "freeze_p95_ms",
    "ssd_mb_per_freeze", "freeze_mb_s",
})
VOLATILE_PREFIXES = ("tuning_", "kvmslab_", "meminfo_")


def masked(key: str, value: object) -> object:
    if key == "cell_extra":  # only its fd_limit follows the host
        return ";".join("fd_limit=~" if part.startswith("fd_limit=") else part
                        for part in str(value).split(";"))
    return "~" if key in VOLATILE or key.startswith(VOLATILE_PREFIXES) else value


def default_mode_rows(tmp: str) -> dict[str, Any]:
    """One mock run of the six default modes; its CSV rows and contract rows, masked."""
    modes = tuple(density_stress.build_arg_parser().get_default("modes"))
    run = MockRun(tmp, modes=modes, max_vms=16, memory_max_mb=5120).run()
    header = run.csv_header()
    with run.csv_path.open(newline="", encoding="utf-8") as f:
        cells = list(csv.reader(f))[1:]
    return {
        "rc": run.rc,
        "csv_header": header,
        "csv": [[str(masked(k, v)) for k, v in zip(header, row)] for row in cells],
        "rows": [[[k, masked(k, v)] for k, v in row.items()] for row in run.jsonl("density.jsonl")],
    }


def host_columns() -> set[str]:
    """The columns that a contract row gets from this host's kernel: one for each zswap
    parameter, each line of the meminfo file and each KVM slab cache that the kernel has."""
    with tempfile.TemporaryDirectory() as td:
        sample = mh.sample_cgroup(Path(td) / "none")  # no cgroup: only the host's part has names
    names = {f"tuning_{name}" for name in mh.read_tuning()}
    names.update(mh.memstat_row_columns(sample))
    names.update(mh.kvm_slab_columns(sample["host"]["kvm_slabs"], "kvmslab_after"))
    return names


class DefaultModeRowsTest(unittest.TestCase):
    """The fixture holds the rows that the harness wrote before it had the seam."""

    def test_the_rows_of_the_default_modes_are_those_of_the_harness_before_the_seam(self) -> None:
        old = json.loads(OLD_ROWS.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            new = default_mode_rows(td)
        on_this_host = host_columns()
        self.assertEqual(new["rc"], old["rc"])
        self.assertEqual((len(new["csv"]), len(new["rows"])), (18, 6))
        # A later column may follow the old ones. The old ones keep their place and text.
        n_old = len(old["csv_header"])
        self.assertEqual(new["csv_header"][:n_old], old["csv_header"])
        self.assertEqual([",".join(row[:n_old]) for row in new["csv"]],
                         [",".join(row) for row in old["csv"]])
        for new_row, old_row in zip(new["rows"], old["rows"]):
            # The fixture has the kernel's own spelling of a name. A row now has it in lower case.
            # Fixture was captured at v0.0.1; keep verifying live harness_version matches package version.
            old_row = [
                [mh.column_name(k), copack_agents.__version__ if k == "harness_version" else v]
                for k, v in old_row
            ]
            # The fixture is of one kernel. A row has a column from the host only where the
            # kernel has the file or the line, so the fixture's row is compared without the
            # host's columns that this kernel does not have. Every other column stays.
            old_row = [[k, v] for k, v in old_row
                       if k in on_this_host or not k.startswith(VOLATILE_PREFIXES)]
            old_keys = {k for k, _ in old_row}
            kept = [[k, v] for k, v in new_row if k in old_keys]
            self.assertEqual(json.dumps(kept), json.dumps(old_row))

    def test_a_default_mode_has_no_hooks_and_no_hook_columns(self) -> None:
        for mode in density_stress.build_arg_parser().get_default("modes"):
            self.assertIsNone(mh.hooks_for_mode(mode, Path("cg"), "mock"))
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("S0_noswap_golden", "V2_uffd_noswap")).run()
            for row in run.jsonl("density.jsonl"):
                self.assertFalse([k for k in row if k.startswith("hook_") or k == "mode_hooks"])

    def test_a_built_in_mode_gets_no_hooks_from_a_registry_entry_under_its_name(self) -> None:
        made: list[object] = []

        def intruder(parent_cgroup: Path, runtime: str) -> object:
            made.append(Recorder(parent_cgroup, runtime))
            return made[-1]

        # A mode file that writes a built-in name into the registry itself.
        with mock.patch.dict(mh.MODE_HOOKS, {"S0_noswap_golden": intruder, "V2_uffd_noswap": intruder}), \
                tempfile.TemporaryDirectory() as td:
            self.assertIsNone(mh.hooks_for_mode("S0_noswap_golden", Path("cg"), "mock"))
            run = MockRun(td, modes=("S0_noswap_golden", "V2_uffd_noswap"), max_vms=8).run()
            self.assertEqual((run.rc, made), (0, []))
            for row in run.jsonl("density.jsonl"):
                self.assertFalse([k for k in row if k.startswith("hook_") or k == "mode_hooks"])


ROWS_TEST = "test_the_rows_of_the_default_modes_are_those_of_the_harness_before_the_seam"


class RowsOnAnotherKernelTest(unittest.TestCase):
    """The rows test of the default modes on a kernel that has other files than the fixture's."""

    def rows_test(self, change: Any = None, other_kernel: bool = True) -> unittest.TestResult:
        """Run the rows test. `change` gets the first new row, as a list of [name, value]."""
        real_rows, real_tuning = default_mode_rows, mh.read_tuning

        def rows(tmp: str) -> dict[str, Any]:
            new = real_rows(tmp)
            if change is not None:
                change(new["rows"][0])
            return new

        result = unittest.TestResult()
        with tempfile.TemporaryDirectory() as td:
            # A sys folder without three of the fixture's six zswap files, and with a later one.
            zdir = Path(td) / "module" / "zswap" / "parameters"
            zdir.mkdir(parents=True)
            for name in ("compressor", "enabled", "max_pool_percent", "shrinker_enabled"):
                (zdir / name).write_text("Y\n", encoding="utf-8")
            tuning = (lambda: real_tuning(td)) if other_kernel else real_tuning
            with mock.patch.object(mh, "read_tuning", tuning), \
                    mock.patch(f"{__name__}.default_mode_rows", rows):
                DefaultModeRowsTest(ROWS_TEST).run(result)
        self.assertEqual(result.testsRun, 1)
        return result

    def test_the_rows_test_passes_where_the_kernel_has_other_zswap_files(self) -> None:
        result = self.rows_test()
        self.assertTrue(result.wasSuccessful(), result.failures + result.errors)

    def test_a_changed_column_fails_the_rows_test_on_either_kernel(self) -> None:
        def at(row: list[list[Any]], name: str) -> int:
            return [k for k, _ in row].index(name)

        def value(row: list[list[Any]]) -> None:
            row[at(row, "mode")][1] = "another"

        def name(row: list[list[Any]]) -> None:
            row[at(row, "mode")][0] = "mode_name"

        def place(row: list[list[Any]]) -> None:
            i = at(row, "mode")
            row[i], row[i + 1] = row[i + 1], row[i]

        def host_column(row: list[list[Any]]) -> None:  # one that every kernel gives
            del row[at(row, "tuning_swappiness")]

        for change in (value, name, place, host_column):
            for other_kernel in (True, False):
                with self.subTest(change=change.__name__, other_kernel=other_kernel):
                    result = self.rows_test(change, other_kernel)
                    self.assertEqual((len(result.failures), result.errors), (1, []))
                    self.assertIn("json.dumps(kept), json.dumps(old_row)", result.failures[0][1])


class ReadersAgainstTheKernelTest(unittest.TestCase):
    """The rows test takes the host's columns from the harness's readers, so a reader that
    loses a column would pass it. Here the readers' zswap and meminfo columns are compared
    with the kernel's own files of this host, which the test reads itself."""

    def test_the_host_columns_are_those_of_the_kernels_zswap_files_and_meminfo_lines(self) -> None:
        # The two places are joined from their parts, so that no line here holds a path.
        zdir = os.path.join(os.sep, "sys", "module", "zswap", "parameters")
        files = os.listdir(zdir) if os.path.isdir(zdir) else []
        try:
            with open(os.path.join(os.sep, "proc", "meminfo"), encoding="utf-8") as f:
                lines = f.read().splitlines()
        except OSError:
            lines = []
        # A line is "<name>: <number>" or "<name>: <number> <unit>"; the unit kB is in the
        # column's name. A line with no number has no column, and two lines of one name have one.
        found = [re.match(r"([^:]+):\s*-?\d+(?:\s+(\S+).*)?$", line) for line in lines]
        meminfo = {mh.column_name(f"meminfo_{m.group(1)}" + ("_kb" if m.group(2) == "kB" else ""))
                   for m in found if m}
        columns = host_columns()
        self.assertEqual(sorted(c for c in columns if c.startswith("tuning_zswap_")),
                         sorted(f"tuning_zswap_{name}" for name in files))
        self.assertEqual(sorted(c for c in columns if c.startswith("meminfo_")), sorted(meminfo))
        # These three settings have a column on every kernel, with or without their file.
        self.assertLessEqual({"tuning_lru_gen_enabled", "tuning_swappiness", "tuning_thp_enabled"},
                             columns)


# --- The three hooks at their places ----------------------------------------------------------


class Recorder(getattr(mh, "ModeHooks", object)):  # type: ignore[misc]
    """A mode that writes down each hook call. (On a harness with no seam the base
    is `object`, so that each test fails on its own line and not at import.)"""

    name = "recorder"

    def __init__(self, parent_cgroup: Path, runtime: str, fail: str = "") -> None:
        self.parent_cgroup, self.runtime, self.fail = parent_cgroup, runtime, fail
        self.calls: list[tuple[str, str, int, Path]] = []
        self._lock = threading.Lock()

    def _note(self, place: str, vm: mh.VmRef) -> None:
        with self._lock:
            self.calls.append((place, vm.name, vm.pid, vm.cgroup_dir))
        if place == self.fail:
            raise RuntimeError(f"the hook {place} failed for {vm.name} in /srv/mode")

    def turn_ended(self, vm: mh.VmRef) -> None:
        self._note("turn_ended", vm)

    def before_rewake(self, vm: mh.VmRef) -> None:
        self._note("before_rewake", vm)

    def parked(self, vm: mh.VmRef) -> None:
        self._note("parked", vm)

    def columns(self) -> dict[str, object]:
        return {"rec_calls": len(self.calls)}

    def of(self, name: str) -> list[str]:
        return [place for place, vm, _pid, _cg in self.calls if vm == name]


REC = "rec_mode"  # the name under which a test puts its recording mode in the registry


def as_mode(factory: Any, base: str, name: str = REC) -> Any:
    """Put `factory(parent_cgroup, runtime)` in the registry as the mode `name`
    on the built-in mode `base`, for one `with` block."""
    def entry(parent_cgroup: Path, runtime: str) -> Any:
        return factory(parent_cgroup, runtime)

    entry.base = base  # type: ignore[attr-defined]
    return mock.patch.dict(mh.MODE_HOOKS, {name: entry})


def run_with_hooks(td: str, base: str, *extra: str, max_vms: int = 32, fail: str = "",
                   memory_max_mb: int = 5120) -> tuple[MockRun, Recorder]:
    """A mock run of a recording mode on the built-in mode `base`."""
    made: list[Recorder] = []

    def factory(parent_cgroup: Path, runtime: str) -> Recorder:
        made.append(Recorder(parent_cgroup, runtime, fail))
        return made[-1]

    with as_mode(factory, base):
        run = MockRun(td, *extra, modes=(REC,), max_vms=max_vms, memory_max_mb=memory_max_mb).run()
    assert len(made) == 1, f"the harness made {len(made)} hook objects for one mode"
    return run, made[0]


class HookPlacesTest(unittest.TestCase):
    def test_a_live_baseline_calls_each_hook_once_at_its_place(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run, rec = run_with_hooks(td, "S0_noswap_golden", "--verify-sweep", "full")
            self.assertEqual(run.rc, 0)
            row = run.jsonl("density.jsonl")[0]
            rewakes = 2 + 32  # one re-wake at 16 and at 32 launches, then the check of every VM
            self.assertEqual(len(rec.calls), 2 * 32 + 3 * rewakes)
            for i in range(32):
                seq = rec.of(f"a{i:04d}")
                # A launch is one turn: it ends, and the VM is parked. Each later use is
                # "before the re-wake", then the turn's end, then the park, in that order.
                self.assertEqual(seq[:2], ["turn_ended", "parked"], seq)
                rest = seq[2:]
                self.assertEqual(len(rest) % 3, 0, seq)
                for k in range(0, len(rest), 3):
                    self.assertEqual(rest[k:k + 3], ["before_rewake", "turn_ended", "parked"], seq)
            self.assertEqual((row["mode_hooks"], row["hook_calls"], row["hook_errors"]),
                             ("recorder", len(rec.calls), 0))
            self.assertEqual(row["rec_calls"], len(rec.calls))  # the mode's own columns
            self.assertEqual(row["hook_before_rewake_n"], rewakes)
            self.assertEqual(rec.runtime, "mock")

    def test_a_scheduled_mode_calls_the_park_hook_when_the_coordinator_parks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 64 VMs in 512 MiB: the coordinator must park most of them.
            run, rec = run_with_hooks(td, "V2_uffd_noswap", "--verify-sweep", "full", max_vms=64,
                                      memory_max_mb=512)
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            last = run.csv_rows()[-1]
            places = [c[0] for c in rec.calls]
            # One park call for each freeze. The coordinator can park a VM more after
            # the last CSV row and before it is stopped.
            self.assertGreaterEqual(places.count("parked"), int(last["freezes"]))
            self.assertLessEqual(places.count("parked") - int(last["freezes"]), 64)
            self.assertGreater(int(last["freezes"]), 32)
            self.assertEqual(places.count("turn_ended"), 64 + places.count("before_rewake"))
            for i in range(64):
                seq = rec.of(f"a{i:04d}")
                self.assertEqual(seq[0], "turn_ended", seq)
                for a, b in zip(seq, seq[1:]):
                    # Parked only after a turn has ended; used again only through the hook.
                    self.assertIn((a, b), {("turn_ended", "parked"), ("parked", "before_rewake"),
                                           ("turn_ended", "before_rewake"),
                                           ("before_rewake", "turn_ended")}, seq)

    def test_a_dead_vm_is_found_before_the_hook_is_called(self) -> None:
        def kill_one(_coord: object, base: mem_modes.MockBaselineRunner) -> None:
            base.kill(3)

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(density_stress, "_SWEEP_HOOK", kill_one):
            run, rec = run_with_hooks(td, "S0_noswap_golden", "--verify-sweep", "full", max_vms=8)
            self.assertEqual(run.csv_rows()[-1]["sweep_dead"], "1")
            self.assertEqual(rec.of("a0003"), ["turn_ended", "parked"])  # no hook for the dead VM
            self.assertEqual(rec.of("a0004"), ["turn_ended", "parked", "before_rewake",
                                               "turn_ended", "parked"])


class HookErrorTest(unittest.TestCase):
    def test_a_hook_that_raises_is_counted_and_the_row_is_written(self) -> None:
        rewakes = 1 + 16  # one re-wake at 16 launches, then the check of every VM
        for place, n_bad in (("turn_ended", 16 + rewakes), ("before_rewake", rewakes),
                             ("parked", 16 + rewakes)):
            with self.subTest(place=place), tempfile.TemporaryDirectory() as td:
                run, rec = run_with_hooks(td, "S0_noswap_golden", "--verify-sweep", "full",
                                          max_vms=16, fail=place)
                rows = run.jsonl("density.jsonl")
                self.assertEqual(len(rows), 1)
                row = rows[0]
                # The run goes on to its end: the hook's error is not the VM's.
                self.assertEqual((row["end_cause"], row["n_ok"], row["sweep_ok"]),
                                 ("target_reached", 16, 16))
                self.assertEqual(row["hook_errors"], n_bad)
                self.assertEqual(row["hook_calls"], len(rec.calls))
                self.assertIn("RuntimeError", row["hook_first_error"])
                self.assertNotIn("/srv", json.dumps(row))  # the error's text passes the leak rule
                self.assertEqual(run.rc, 0)

    def test_a_hook_error_in_the_coordinators_thread_does_not_fail_the_freeze(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run, rec = run_with_hooks(td, "V2_uffd_noswap", max_vms=64, memory_max_mb=512,
                                      fail="parked")
            last = run.csv_rows()[-1]
            self.assertEqual((last["end_cause"], last["freeze_failures"]), ("target_reached", "0"))
            row = run.jsonl("density.jsonl")[0]
            self.assertGreaterEqual(row["hook_errors"], int(last["freezes"]))
            self.assertGreater(int(last["freezes"]), 0)

    def test_columns_of_a_mode_that_cannot_be_written_are_a_counted_error(self) -> None:
        class BadColumns(Recorder):
            def columns(self) -> dict[str, object]:
                raise OSError("no totals")

        with tempfile.TemporaryDirectory() as td, as_mode(BadColumns, "S0_noswap_golden"):
            run = MockRun(td, modes=(REC,), max_vms=8).run()
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["end_cause"], row["hook_errors"]), ("target_reached", 1))
            self.assertNotIn("rec_calls", row)


# --- What a hook gets: the VM's name, its process id and its cgroup folder ----------------------


class FolderMode(Recorder):
    """A mode that gives each VM its own cgroup folder, as agent-aware swap does."""

    def vm_cgroup(self, name: str) -> Path:
        folder = self.parent_cgroup / f"vm_{name}"
        folder.mkdir()
        (folder / "cgroup.procs").write_text("")
        self.calls.append(("vm_cgroup", name, 0, folder))
        return folder


class VmFolderTest(unittest.TestCase):
    def test_spawn_puts_the_process_in_the_vms_folder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cg = CgroupV2Controller(name="bench_t", memory_max_bytes=2**30)  # never set up
            cg.path = Path(td) / "run"
            vm_dir = cg.path / "vm_a0001"
            vm_dir.mkdir(parents=True)
            (cg.path / "cgroup.procs").write_text("")
            proc = density_stress.spawn_in_cgroup_folder(cg, vm_dir, ["true"])
            proc.wait(timeout=30)
            # The pre-exec step of spawn_in_cgroup() wrote the new process id to the folder's
            # own cgroup.procs (a plain file here), and not to the run's.
            self.assertEqual((vm_dir / "cgroup.procs").read_text(), f"{proc.pid}\n")
            self.assertEqual((cg.path / "cgroup.procs").read_text(), "")
            self.assertEqual(cg.path, Path(td) / "run")  # the run's controller is as it was
            # With no folder the process starts in the run's cgroup, as before.
            proc = density_stress.spawn_in_cgroup_folder(cg, None, ["true"])
            proc.wait(timeout=30)
            self.assertEqual((cg.path / "cgroup.procs").read_text(), f"{proc.pid}\n")

    def test_a_real_launch_makes_the_folder_before_the_spawn_and_gives_the_hooks_the_pid(self) -> None:
        from tests.test_mem_harness_review import mock_paths

        with tempfile.TemporaryDirectory() as td:
            run_cg = Path(td) / "run"
            run_cg.mkdir()
            mode = FolderMode(run_cg, "firecracker")
            runner = density_stress.UnscheduledBaselineRunner.__new__(density_stress.UnscheduledBaselineRunner)
            runner.mode, runner.workload, runner.paths = "S0_noswap_golden", "calib_c", mock_paths(td)
            runner.guest_mem_mb, runner.use_golden = 672, True
            runner.golden_vmstate = runner.golden_mem = Path(td) / "golden"
            runner.slot_dir, runner.slot_vsock = Path(td), Path(td) / "v.sock"
            runner.ledger, runner.times = None, mh.StepTimes()
            runner._lock, runner._procs = threading.Lock(), {}
            runner.cgroup = CgroupV2Controller(name="bench_t", memory_max_bytes=2**30)
            runner.cgroup.path = run_cg
            runner.hooks = mh.HookCalls(mode)
            spawned: list[subprocess.Popen[bytes]] = []
            real_spawn = density_stress.spawn_in_cgroup_folder

            def spawn(cgroup: CgroupV2Controller, folder: Path | None, _cmd: list[str]) -> Any:
                # The folder exists when the process starts. A sleeping process of this
                # test stands in for Firecracker.
                self.assertEqual(folder, run_cg / "vm_a0000")
                self.assertTrue(folder is not None and folder.is_dir())
                spawned.append(real_spawn(cgroup, folder, ["sleep", "60"]))
                return spawned[-1]

            try:
                with mock.patch.object(density_stress, "spawn_in_cgroup_folder", spawn), \
                        mock.patch.object(density_stress, "fc_api_request", lambda *a, **k: (204, "")), \
                        mock.patch.object(density_stress, "wait_file", lambda *a, **k: None), \
                        mock.patch.object(density_stress, "wait_guest_ready", lambda *a, **k: 1.0), \
                        mock.patch.object(density_stress, "vsock_rpc", lambda *a, **k: "OK 2 9344"):
                    runner.launch_and_init(0)
                    runner.rewake_and_verify(0)
                pid = spawned[0].pid
                folder = run_cg / "vm_a0000"
                self.assertEqual(mode.calls, [
                    ("vm_cgroup", "a0000", 0, folder),
                    ("turn_ended", "a0000", pid, folder), ("parked", "a0000", pid, folder),
                    ("before_rewake", "a0000", pid, folder),
                    ("turn_ended", "a0000", pid, folder), ("parked", "a0000", pid, folder),
                ])
                self.assertEqual((folder / "cgroup.procs").read_text(), f"{pid}\n")
                self.assertGreater(pid, 0)
                self.assertEqual(os.readlink(f"/proc/{pid}/exe").rsplit("/", 1)[-1], "sleep")
            finally:
                for proc in spawned:  # this test's own process, through its Popen object
                    proc.kill()
                    proc.wait(timeout=30)

    def test_a_folder_that_cannot_be_made_fails_the_launch_and_not_the_row(self) -> None:
        class NoFolder(Recorder):
            def vm_cgroup(self, name: str) -> Path:
                raise OSError(13, "Permission denied")

        with tempfile.TemporaryDirectory() as td, as_mode(NoFolder, "S0_noswap_golden"):
            run = MockRun(td, modes=(REC,), max_vms=8).run()
            row = run.jsonl("density.jsonl")[0]
            # A VM that cannot get its own cgroup is not started in the run's cgroup
            # instead: that would measure another mode under this mode's name.
            self.assertEqual((row["end_cause"], row["n_ok"]), ("harness_error", 0))
            self.assertEqual(run.rc, 1)

    def test_vm_folders_count_for_the_run_and_go_with_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # A run's cgroup whose VMs are in their own child cgroups: the parent's own
            # cgroup.procs is empty.
            old = root / "bench_base_calib_c_S_swap_1"
            (old / "vm_a0000").mkdir(parents=True)
            (old / "cgroup.procs").write_text("")
            (old / "vm_a0000" / "cgroup.procs").write_text("4242\n4243\n")
            self.assertEqual(mh.procs_in_tree(old), 2)
            self.assertEqual(mh.sample_cgroup(old, FIX / "proc")["procs"], 2)
            self.assertEqual(mh.stale_cgroups(root), (["bench_base_calib_c_S_swap_1"], []))
            with self.assertRaises(RuntimeError) as caught:  # VMs of an earlier run are alive
                mh.clear_stale_cgroups(root, "refuse")
            self.assertIn("still hold processes", str(caught.exception))
            # An empty run cgroup with empty VM folders is removed whole, children first.
            gone = root / "bench_base_calib_c_S_swap_2"
            (gone / "vm_a0000").mkdir(parents=True)
            (gone / "vm_a0001").mkdir()
            (old / "vm_a0000" / "cgroup.procs").unlink()
            (old / "cgroup.procs").unlink()
            self.assertEqual(sorted(mh.clear_stale_cgroups(root, "refuse")),
                             ["bench_base_calib_c_S_swap_1", "bench_base_calib_c_S_swap_2"])
            self.assertEqual(list(root.iterdir()), [])
            # The run's own cleanup uses the same removal.
            mine = root / "run" / "vm_a0000"
            mine.mkdir(parents=True)
            density_stress.remove_cgroup_dir(root / "run")
            self.assertFalse((root / "run").exists())
            # Only folders are removed: a folder with a file in it stays, and so does the file.
            (root / "keep" / "vm").mkdir(parents=True)
            (root / "keep" / "vm" / "data").write_text("x")
            self.assertFalse(mh.remove_cgroup_tree(root / "keep"))
            self.assertEqual((root / "keep" / "vm" / "data").read_text(), "x")

    def test_the_mock_baseline_passes_the_folder_and_pid_0(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cg_root = Path(td) / "cg"
            cg_root.mkdir()

            def factory(parent_cgroup: Path, runtime: str) -> FolderMode:
                made.append(FolderMode(cg_root, runtime))
                return made[-1]

            made: list[FolderMode] = []
            with as_mode(factory, "S0_noswap_golden"):
                run = MockRun(td, modes=(REC,), max_vms=8).run()
            self.assertEqual(run.rc, 0)
            first = [c for c in made[0].calls if c[1] == "a0002"]
            self.assertEqual(first[0], ("vm_cgroup", "a0002", 0, cg_root / "vm_a0002"))
            self.assertEqual(first[1], ("turn_ended", "a0002", 0, cg_root / "vm_a0002"))


# --- The registry: a mode is a class in its own file ---------------------------------------------

# An example mode, as a file benchmarks/mode_demo.py would hold it.
EXAMPLE_MODE = '''
from benchmarks import mem_harness as mh


@mh.register_mode
class DemoSwap(mh.ModeHooks):
    name = "demo_swap"            # --modes demo_swap, and the mode in the rows
    base = "S1_swap_8g_golden"    # the built-in mode it runs on
    log: list = []

    def cell_setup(self): self.log.append(("cell_setup", self.runtime, self.parent_cgroup.name))
    def cell_teardown(self): self.log.append(("cell_teardown",))
    def turn_ended(self, vm): self.log.append(("turn_ended", vm.name, vm.pid, vm.cgroup_dir))
    def before_rewake(self, vm): self.log.append(("before_rewake", vm.name))
    def parked(self, vm): self.log.append(("parked", vm.name))
    def columns(self): return {"demo_calls": len(self.log)}
'''


class ModeFiles:
    """A folder of mode files in place of benchmarks/, for one test."""

    def __init__(self, **files: str) -> None:
        self.files = files

    def __enter__(self) -> Path:
        self.td = tempfile.TemporaryDirectory()
        folder = Path(self.td.name)
        for name, text in self.files.items():
            (folder / f"{name}.py").write_text(text, encoding="utf-8")
        self.patches = [
            mock.patch.object(mh, "MODE_DIRS", [folder]),
            mock.patch.object(mh, "_mode_files_loaded", False),
            mock.patch.dict(mh.MODE_HOOKS),
            mock.patch.dict(mh._mode_file_errors),
            mock.patch.dict(getattr(mh, "_mode_name_clashes", {})),
        ]
        for p in self.patches:
            p.start()
        return folder

    def __exit__(self, *_exc: object) -> None:
        for p in reversed(self.patches):
            p.stop()
        for name in self.files:  # the modules that the test's mode files became
            sys.modules.pop(f"benchmarks.{name}", None)
        self.td.cleanup()


def demo_log() -> list[tuple[Any, ...]]:
    return list(mh.MODE_HOOKS["demo_swap"].log)  # type: ignore[attr-defined]


class RegistryTest(unittest.TestCase):
    def test_a_mode_in_its_own_file_is_found_by_its_name(self) -> None:
        with ModeFiles(mode_demo=EXAMPLE_MODE), tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--verify-sweep", "full", modes=("demo_swap",), max_vms=16).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            self.assertEqual({r["mode"] for r in run.csv_rows()}, {"demo_swap"})
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["mode"], row["mode_hooks"], row["mode_base"]),
                             ("demo_swap", "demo_swap", "S1_swap_8g_golden"))
            self.assertIn("mode=demo_swap;", row["cell_extra"])
            # The cell is the built-in mode's: a live baseline with 8 GiB of swap.
            self.assertEqual((row["swap_max_mb"], row["park_style"], row["end_cause"]),
                             (8192, "live", "target_reached"))
            log = demo_log()
            self.assertEqual(log[0][:2], ("cell_setup", "mock"))  # before the first VM
            self.assertEqual(log[-1], ("cell_teardown",))         # after the last one
            self.assertEqual([e[0] for e in log].count("cell_setup"), 1)
            self.assertEqual(log[1][0], "turn_ended")
            self.assertEqual(row["demo_calls"], len(log))
            self.assertEqual(row["hook_errors"], 0)

    def test_the_built_in_modes_import_no_mode_file(self) -> None:
        with ModeFiles(mode_broken="raise RuntimeError('this file is broken')\n"), \
                tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("S0_noswap_golden", "V2_uffd_noswap"), max_vms=8).run()
            self.assertEqual(run.rc, 0)
            self.assertFalse(mh._mode_files_loaded)

    def test_an_unknown_name_says_what_is_registered_and_what_failed(self) -> None:
        with ModeFiles(mode_demo=EXAMPLE_MODE, mode_broken="raise RuntimeError('this file is broken')\n"), \
                tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError) as caught:
                MockRun(td, modes=("demo_swop",)).run()
            text = str(caught.exception)
            self.assertIn("unknown mode 'demo_swop'", text)
            self.assertIn("registered modes are: demo_swap", text)
            self.assertIn("mode_broken.py could not be imported (RuntimeError: this file is broken)", text)
            self.assertEqual(list(Path(td).iterdir()), [])  # refused before any file
            # The broken file does not stop the good one.
            self.assertEqual(mh.base_mode("demo_swap"), "S1_swap_8g_golden")
            self.assertEqual(mh.swap_mb_for_mode("demo_swap"), 8192)
            self.assertEqual(mh.swap_mb_for_mode("demo_swap", 96), 96 * 1024)
            self.assertEqual(MockRun(td, "--check-only", modes=("demo_swap",)).run().rc, 0)

    def test_a_name_or_a_base_that_cannot_be_used_is_refused_at_registration(self) -> None:
        def cls(name: str, base: str) -> type:
            return type("M", (mh.ModeHooks,), {"name": name, "base": base})

        with ModeFiles():
            for name, base in (("V2_uffd_noswap", "V2_uffd_noswap"), ("a+b", "S0_noswap_golden"),
                               ("9lives", "S0_noswap_golden"), ("none", "S0_noswap_golden"),
                               ("", "S0_noswap_golden"), ("husk", "V2_husk_noswap"),
                               ("husk", ""), ("husk", "demo_swap")):
                with self.subTest(name=name, base=base), self.assertRaises(ValueError):
                    mh.register_mode(cls(name, base))
            first = mh.register_mode(cls("husk", "V2_uffd_noswap"))
            self.assertIs(mh.MODE_HOOKS["husk"], first)
            other = type("Other", (mh.ModeHooks,), {"name": "husk", "base": "V2_file_noswap"})
            with self.assertRaises(ValueError) as caught:
                mh.register_mode(other)
            self.assertIn("registered twice", str(caught.exception))

    def test_a_mode_on_a_scheduled_base(self) -> None:
        text = EXAMPLE_MODE.replace("S1_swap_8g_golden", "V2_fullsnap_noswap").replace("demo_swap", "demo_full")
        with ModeFiles(mode_full=text), tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("demo_full",), max_vms=64).run()
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["mode"], row["park_style"], row["swap_max_mb"], row["end_cause"]),
                             ("demo_full", "fullsnap", 0, "target_reached"))
            places = [e[0] for e in mh.MODE_HOOKS["demo_full"].log]  # type: ignore[attr-defined]
            self.assertGreater(places.count("parked"), 0)
            self.assertEqual((places[0], places[-1]), ("cell_setup", "cell_teardown"))


COORDINATOR_MODE = '''
from benchmarks import mem_harness as mh


@mh.register_mode
class SeesCoordinator(mh.ModeHooks):
    name = "demo_coord"
    base = "V2_uffd_noswap"
    seen: list = []

    def cell_setup(self): self.seen.append(("cell_setup", self.coordinator, None))
    def turn_ended(self, vm): self.seen.append(("turn_ended", self.coordinator, vm.name))
    def parked(self, vm):
        # The coordinator's own record of the parked VM is reachable from the hook.
        rec = self.coordinator._agents[vm.name]
        self.seen.append(("parked", self.coordinator, rec.agent_id))
'''


class CoordinatorFieldTest(unittest.TestCase):
    def test_a_scheduled_mode_gets_the_runs_coordinator(self) -> None:
        made: list[mem_modes.HarnessCoordinator] = []
        real_init = mem_modes.HarnessCoordinator.__init__

        def init(self: mem_modes.HarnessCoordinator, *args: Any, **kwargs: Any) -> None:
            real_init(self, *args, **kwargs)
            made.append(self)

        with ModeFiles(mode_coord=COORDINATOR_MODE), tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mem_modes.HarnessCoordinator, "__init__", init):
            run = MockRun(td, modes=("demo_coord",), max_vms=64).run()  # 512 MiB: VMs are parked
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            seen = list(mh.MODE_HOOKS["demo_coord"].seen)  # type: ignore[attr-defined]
            self.assertEqual(run.jsonl("density.jsonl")[0]["hook_errors"], 0)
        self.assertEqual(len(made), 1)  # the run's one harness coordinator
        self.assertEqual(seen[0][0], "cell_setup")  # set before the first call
        self.assertEqual({id(c) for _place, c, _vm in seen}, {id(made[0])})
        parked = [vm for place, _c, vm in seen if place == "parked"]
        self.assertGreater(len(parked), 0)
        self.assertTrue(all(vm.startswith("a00") for vm in parked))

    def test_a_live_baseline_gets_none(self) -> None:
        with ModeFiles(mode_demo=EXAMPLE_MODE + "    def cell_setup(self): self.log.append(self.coordinator)\n"), \
                tempfile.TemporaryDirectory() as td:
            self.assertEqual(MockRun(td, modes=("demo_swap",), max_vms=8).run().rc, 0)
            self.assertIsNone(demo_log()[0])
        self.assertIsNone(mh.ModeHooks(Path("cg"), "mock").coordinator)

    def test_a_mode_from_a_plain_factory_gets_it_too(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _run, rec = run_with_hooks(td, "V2_uffd_noswap", max_vms=8)
            self.assertIsInstance(rec.coordinator, mem_modes.HarnessCoordinator)
        with tempfile.TemporaryDirectory() as td:
            _run, rec = run_with_hooks(td, "S0_noswap_golden", max_vms=8)
            self.assertIsNone(rec.coordinator)


class CellCallsTest(unittest.TestCase):
    def run_mode(self, td: str, body: str, *extra: str, max_vms: int = 16) -> MockRun:
        text = EXAMPLE_MODE + body
        with ModeFiles(mode_demo=text):
            run = MockRun(td, *extra, modes=("demo_swap", "S0_noswap_golden"), max_vms=max_vms).run()
            self.log = demo_log()
        return run

    def test_a_set_up_that_fails_ends_the_cell_with_a_row_and_the_tear_down_runs(self) -> None:
        body = "    def cell_setup(self):\n        self.log.append(('cell_setup',))\n" \
               "        raise OSError(13, 'Permission denied')\n"
        with tempfile.TemporaryDirectory() as td:
            run = self.run_mode(td, body)
            rows = run.jsonl("density.jsonl")
            self.assertEqual([(r["mode"], r["end_cause"], r["n_ok"]) for r in rows],
                             [("demo_swap", "harness_error", 0), ("S0_noswap_golden", "target_reached", 16)])
            self.assertEqual(self.log, [("cell_setup",), ("cell_teardown",)])  # no VM in between
            self.assertEqual(run.rc, 1)

    def test_a_tear_down_that_fails_is_counted_in_the_row(self) -> None:
        body = "    def cell_teardown(self):\n        raise RuntimeError('cannot put /sys/x back')\n"
        with tempfile.TemporaryDirectory() as td:
            run = self.run_mode(td, body)
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["end_cause"], row["hook_errors"]), ("target_reached", 1))
            self.assertIn("cell_teardown: RuntimeError", row["hook_first_error"])
            self.assertEqual(len(run.jsonl("density.jsonl")), 2)  # the next mode ran

    def test_the_tear_down_runs_when_the_cell_is_stopped_or_fails(self) -> None:
        import signal

        def stop(_coord: object, _base: object) -> None:
            density_stress._on_stop_signal(signal.SIGTERM, None)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(density_stress, "_SWEEP_HOOK", stop):
            run = self.run_mode(td, "")
            self.assertEqual(run.rc, 128 + signal.SIGTERM)
            self.assertEqual([r["status"] for r in run.jsonl("density.jsonl")], ["DONE:stopped by SIGTERM"])
            self.assertEqual((self.log[0][0], self.log[-1]), ("cell_setup", ("cell_teardown",)))

        def boom(self: mem_modes.MockBaselineRunner, idx: int) -> float:
            raise RuntimeError("the launch failed")

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mem_modes.MockBaselineRunner, "launch_and_init", boom):
            run = self.run_mode(td, "", max_vms=8)
            self.assertEqual(run.jsonl("density.jsonl")[0]["end_cause"], "harness_error")
            self.assertEqual(self.log, [("cell_setup", "mock", self.log[0][2]), ("cell_teardown",)])


class BadModeFileTest(unittest.TestCase):
    """What a bad mode file can and cannot do to a run."""

    def test_a_file_that_exits_at_import_is_kept_as_failed(self) -> None:
        with ModeFiles(mode_demo=EXAMPLE_MODE, mode_exit="raise SystemExit(3)\n",
                       mode_quit="import sys\nsys.exit('no')\n"), tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("demo_swap",), max_vms=8).run()  # the exit does not end this run
            self.assertEqual((run.rc, len(run.jsonl("density.jsonl"))), (0, 1))
            with self.assertRaises(ValueError) as caught:
                mh.check_mode("no_such_mode")
            self.assertIn("mode_exit.py could not be imported (SystemExit: 3)", str(caught.exception))
            self.assertIn("mode_quit.py could not be imported (SystemExit: no)", str(caught.exception))

    def test_two_files_with_one_mode_name_stop_the_run(self) -> None:
        other = EXAMPLE_MODE.replace("demo_swap", "demo_other")
        with ModeFiles(mode_a=EXAMPLE_MODE, mode_b=EXAMPLE_MODE, mode_c=other), \
                tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError) as caught:
                MockRun(td, modes=("demo_swap",), max_vms=8).run()
            self.assertIn("mode name 'demo_swap' is registered by two files (mode_a.py and mode_b.py)",
                          str(caught.exception))
            self.assertEqual(list(Path(td).iterdir()), [])  # refused before any file
            with self.assertRaises(ValueError):
                MockRun(td, "--check-only", modes=("S0_noswap_golden", "demo_swap")).run()
            # A mode whose name only one file has still runs, and so does a built-in mode.
            run = MockRun(td, modes=("demo_other", "S0_noswap_golden"), max_vms=8).run()
            self.assertEqual((run.rc, len(run.jsonl("density.jsonl"))), (0, 2))


class CellEdgesTest(unittest.TestCase):
    def test_an_init_that_raises_gives_a_row_and_the_next_mode_runs(self) -> None:
        body = "    def __init__(self, parent_cgroup, runtime):\n        raise RuntimeError('no licence')\n"
        with ModeFiles(mode_demo=EXAMPLE_MODE + body), tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("demo_swap", "S0_noswap_golden"), max_vms=8).run()
            rows = run.jsonl("density.jsonl")
            self.assertEqual([(r["mode"], r["end_cause"], r["n_ok"]) for r in rows],
                             [("demo_swap", "harness_error", 0), ("S0_noswap_golden", "target_reached", 8)])
            self.assertEqual(rows[0]["status"], "DONE:RuntimeError: no licence")
            self.assertEqual(demo_log(), [])  # no object, so no set-up and no tear-down
            self.assertEqual(run.rc, 1)

    def test_the_tear_down_runs_when_the_cleanup_raises(self) -> None:
        def broken(self: mem_modes.MockBaselineRunner) -> None:
            raise RuntimeError("the cleanup failed")

        with ModeFiles(mode_demo=EXAMPLE_MODE), tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mem_modes.MockBaselineRunner, "cleanup", broken):
            with self.assertRaises(RuntimeError) as caught:
                MockRun(td, modes=("demo_swap",), max_vms=8).run()
            self.assertEqual(str(caught.exception), "the cleanup failed")
            log = demo_log()
            # The mode's host settings are put back, though the cell's cleanup failed.
            self.assertEqual((log[0][0], log[-1]), ("cell_setup", ("cell_teardown",)))
            self.assertEqual([e[0] for e in log].count("cell_teardown"), 1)


# A mode whose parked VM keeps a process, on a style that stops the process at a park.
PROCESS_MODE = '''
import subprocess

from benchmarks import mem_harness as mh


@mh.register_mode
class KeepsProcess(mh.ModeHooks):
    name = "demo_process"
    base = "V2_uffd_noswap"
    procs: list = []

    def parked(self, vm):
        rec = self.coordinator._agents[vm.name]
        if rec.fc_proc is None or rec.fc_proc.poll() is not None:
            rec.fc_proc = subprocess.Popen(["sleep", "600"])  # a stand-in for the VM's process
            self.procs.append(rec.fc_proc)
'''


class ParkedWithProcessTest(unittest.TestCase):
    def test_a_wake_waits_at_the_cap_when_every_vm_is_parked_with_a_process(self) -> None:
        from copack_agents.active_set import AdmissionTimeoutError
        from copack_agents.fc_coordinator import FCCoordinator

        seen: dict[str, Any] = {}

        def all_parked(coord: mem_modes.HarnessCoordinator, _base: object) -> None:
            # Park the rest of the fleet the coordinator's own way, so the park hook runs.
            for _ in range(4 * len(coord._agents)):
                if FCCoordinator.live_vm_count(coord) == 0:
                    break
                coord._reclaim_one_victim(emergency=True)
            seen["style"] = coord.style
            seen["running"] = FCCoordinator.live_vm_count(coord)
            seen["counts"] = coord.vm_counts()
            seen["for_admission"] = coord.live_vm_count()
            cap = int(coord.cgroup.memory_max_bytes * coord.cfg.admit_cap_frac)
            # The parked VMs' memory fills the cap. A wake must wait, as with one VM running.
            with mock.patch.object(coord.cgroup, "read_memory_current", lambda: cap):
                try:
                    coord._release_admission(coord._reserve_admission(timeout_s=0.3))
                    seen["wake"] = "went in above the cap"
                except AdmissionTimeoutError:
                    seen["wake"] = "waited"

        with ModeFiles(mode_process=PROCESS_MODE), tempfile.TemporaryDirectory() as td, \
                mock.patch.object(density_stress, "_SWEEP_HOOK", all_parked):
            try:
                run = MockRun(td, modes=("demo_process",), max_vms=16).run()
                row = run.jsonl("density.jsonl")[0]
            finally:
                # The test's own processes, ended by their handles.
                for proc in getattr(mh.MODE_HOOKS.get("demo_process"), "procs", []):
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=10)
        self.assertEqual((run.rc, row["end_cause"], row["hook_errors"]), (0, "target_reached", 0),
                         run.stdout[-1500:])
        self.assertEqual((seen["style"], seen["running"]), ("copack", 0))
        self.assertEqual(seen["counts"], {"live_vms": 0, "frozen_vms": 0, "parked_alive": 16})
        self.assertEqual(seen["wake"], "waited")
        self.assertEqual(seen["for_admission"], 16)


if __name__ == "__main__":
    unittest.main()
