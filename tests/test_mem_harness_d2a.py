"""Shapes of a density cell, the limit of 4,095 agents and the cold-boot path."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from benchmarks import density_stress
from benchmarks import mem_harness as mh
from benchmarks import mem_modes
from copack_agents.cgroup import CgroupSnapshot
from tests.test_mem_harness_common import MockRun


def cheap_baseline(kill_at: int = -1):  # type: ignore[no-untyped-def]
    """Stand-ins for the mock baseline's launch and re-wake that keep no guest
    state, so that a run to 4,095 VMs takes seconds. `kill_at`: the launch of
    that VM finds an OOM kill."""
    def launch(self: mem_modes.MockBaselineRunner, idx: int) -> float:
        with self._lock:
            self._guests[idx] = None  # type: ignore[assignment]
        if idx == kill_at:
            self.cgroup.snapshot = lambda: CgroupSnapshot(oom_kill_events=1)  # type: ignore[method-assign]
        return 0.1

    def rewake(self: mem_modes.MockBaselineRunner, idx: int, mutate: bool = True) -> float:
        self.times.add("rewake_verify", 0.1)
        return 0.1

    return (mock.patch.object(mem_modes.MockBaselineRunner, "launch_and_init", launch),
            mock.patch.object(mem_modes.MockBaselineRunner, "rewake_and_verify", rewake))


class LimitTest(unittest.TestCase):
    def test_a_run_goes_to_4095_agents(self) -> None:
        launch, rewake = cheap_baseline()
        with tempfile.TemporaryDirectory() as td, launch, rewake:
            run = MockRun(td, modes=("S0_noswap_golden",), max_vms=4095).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            rows = run.csv_rows()
            last = rows[-1]
            self.assertEqual((last["n_ok"], last["density"], last["end_cause"], last["status"]),
                             ("4095", "4095", "target_reached", "CAP_OK:100/100"))
            marks = [int(r["n_ok"]) for r in rows[:-1]]
            self.assertEqual(marks, [m for m in mh.MILESTONES])  # a row at each milestone, up to 3,968
            self.assertEqual((marks[-1], marks.count(2048), marks.count(2176)), (3968, 1, 1))
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["fleet_n"], row["n_ok"], row["live_vms"]), (4095, 4095, 4095))

    def test_past_2048_a_run_goes_on_until_something_stops_it(self) -> None:
        launch, rewake = cheap_baseline(kill_at=3001)
        with tempfile.TemporaryDirectory() as td, launch, rewake:
            last = MockRun(td, modes=("S0_noswap_golden",), max_vms=4095).run().csv_rows()[-1]
            # VM 3001 is in the wave of VMs 3000 to 3007: the count that held is 3,000.
            self.assertEqual((last["end_cause"], last["density"]), ("oom_kill", "3000"))
            self.assertTrue(3000 <= int(last["n_ok"]) <= 3008, last["n_ok"])

    def test_4096_agents_are_refused_before_any_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError) as caught:
                MockRun(td, max_vms=4096).run()
            self.assertIn("--max-vms must be 1 to 4095", str(caught.exception))
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_a_scheduled_mode_registers_4095_agents(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # The coordinator takes ids 1 to 4,095. The run itself is stopped at its
            # first wave by a launch that fails, so the test stays short.
            def fail(self: mem_modes.HarnessCoordinator, rec: object) -> None:
                raise RuntimeError("no launch in this test")

            with mock.patch.object(mem_modes.HarnessCoordinator, "_fork_from_golden", fail):
                run = MockRun(td, max_vms=4095).run()
            row = run.jsonl("density.jsonl")[0]
            self.assertEqual((row["fleet_n"], row["n_ok"], row["end_cause"]), (4095, 0, "harness_error"))


SHAPE_KEYS = ("guest_mem_mb", "vcpus", "page_size", "track_dirty", "net_device", "touch")


def guest_commands():  # type: ignore[no-untyped-def]
    """Record every command that reaches a mock guest."""
    seen: list[str] = []
    real = mem_modes.MockGuest.handle

    def handle(self: mem_modes.MockGuest, cmd: str) -> str:
        seen.append(cmd)
        return real(self, cmd)

    return seen, mock.patch.object(mem_modes.MockGuest, "handle", handle)


class ShapeRowTest(unittest.TestCase):
    def test_the_default_shape_is_in_every_row_and_not_in_the_cells_name(self) -> None:
        self.assertEqual(mh.DENSITY_NEW_COLUMNS[-len(mh.SHAPE_COLUMNS):], mh.SHAPE_COLUMNS)
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("S0_noswap_golden", "S0_noswap_unique", "V2_uffd_noswap")).run()
            self.assertEqual(run.csv_header()[-len(mh.SHAPE_COLUMNS):], mh.SHAPE_COLUMNS)
            by_mode = {r["mode"]: r for r in run.csv_rows()}
            # A live baseline's load from the golden snapshot names no tracking, so its
            # VM has none. The coordinator's load asks for it.
            for mode, boot, track in (("S0_noswap_golden", "golden", "0"), ("S0_noswap_unique", "cold", "0"),
                                      ("V2_uffd_noswap", "golden", "1")):
                r = by_mode[mode]
                self.assertEqual([r[k] for k in mh.SHAPE_COLUMNS[:8]],
                                 ["672", "512", "1", "4k", track, "none", "scattered", boot])
            for row in run.jsonl("density.jsonl"):
                keys = [part.split("=")[0] for part in row["cell_extra"].split(";")]
                self.assertFalse(set(keys) & set(SHAPE_KEYS), row["cell_extra"])
                self.assertEqual((row["guest_mem_mb"], row["page_size"], row["hugepages_used"]), (672, "4k", 0))

    def test_the_tracking_column_says_what_the_vm_has(self) -> None:
        # A cold boot has the option's value. A restored VM has what its load names.
        on = mh.Shape(track_dirty=1)
        for shape in (mh.Shape(), on):
            self.assertEqual(shape.columns(cold_boot=True)["track_dirty"], shape.track_dirty)
            self.assertEqual(shape.columns(cold_boot=False)["track_dirty"], 0)  # a live baseline
            self.assertEqual(shape.columns(cold_boot=False, restore_tracks=True)["track_dirty"], 1)
        # The Full-snapshot style loads without tracking when the coordinator can.
        for can, track in ((False, "1"), (True, "0")):
            with self.subTest(can=can), tempfile.TemporaryDirectory() as td, \
                    mock.patch.object(mem_modes, "load_takes_track_keyword", lambda can=can: can):
                run = MockRun(td, modes=("V2_fullsnap_noswap", "V2_uffd_noswap", "S1_swap_8g_golden"),
                              max_vms=8).run()
                self.assertEqual({r["mode"]: r["track_dirty"] for r in run.csv_rows()},
                                 {"V2_fullsnap_noswap": track, "V2_uffd_noswap": "1", "S1_swap_8g_golden": "0"})

    def test_each_option_is_in_the_row(self) -> None:
        cases = (
            ("S0_noswap_golden", ("--guest-mem-mb", "2048"), {"guest_mem_mb": "2048", "guest_heap_mb": "1888"},
             "guest_mem_mb=2048"),
            ("S0_noswap_golden", ("--guest-mem-mb", "128"), {"guest_mem_mb": "128", "guest_heap_mb": "64"},
             "guest_mem_mb=128"),
            ("V2_uffd_noswap", ("--vcpus", "4"), {"vcpus": "4"}, "vcpus=4"),
            ("S0_noswap_golden", ("--touch", "dense"), {"touch": "dense"}, "touch=dense"),
            ("S0_noswap_unique", ("--page-size", "2m"), {"page_size": "2m", "boot": "cold"}, "page_size=2m"),
            ("S0_noswap_unique", ("--page-size", "thp"), {"page_size": "thp", "boot": "cold"}, "page_size=thp"),
            ("S0_noswap_unique", ("--track-dirty", "1"), {"track_dirty": "1", "boot": "cold"}, "track_dirty=1"),
            ("S0_noswap_unique", ("--net-device", "tap"), {"net_device": "tap"}, "net_device=tap"),
        )
        for mode, extra, cols, cell_key in cases:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as td:
                run = MockRun(td, *extra, modes=(mode,), max_vms=8).run()
                self.assertEqual(run.rc, 0, run.stdout[-1500:])
                last = run.csv_rows()[-1]
                self.assertEqual({k: last[k] for k in cols}, cols)
                row = run.jsonl("density.jsonl")[0]
                self.assertIn(cell_key, row["cell_extra"].split(";"))
                # The other options stay out of the cell's name.
                named = [p.split("=")[0] for p in row["cell_extra"].split(";") if p.split("=")[0] in SHAPE_KEYS]
                self.assertEqual(named, [cell_key.split("=")[0]])

    def test_the_descriptor_limit_is_an_option_in_the_row(self) -> None:
        import resource
        saved = resource.getrlimit(resource.RLIMIT_NOFILE)
        try:
            with tempfile.TemporaryDirectory() as td:
                run = MockRun(td, "--fd-limit", "1024", modes=("S0_noswap_golden",), max_vms=8).run()
                self.assertEqual(run.csv_rows()[-1]["fd_limit"], "1024")
                self.assertIn("fd_limit=1024", run.jsonl("density.jsonl")[0]["cell_extra"].split(";"))
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, saved)

    def test_fd_size_is_read_from_the_process_status(self) -> None:
        own = mh.fd_size(os.getpid())
        self.assertIsInstance(own, int)
        self.assertGreaterEqual(own, 64)  # type: ignore[arg-type]
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "7").mkdir()
            (Path(td) / "7" / "status").write_text("Name:\tfirecracker\nFDSize:\t256\nGroups:\t\n", encoding="utf-8")
            self.assertEqual(mh.fd_size(7, td), 256)
            self.assertIsNone(mh.fd_size(8, td))  # the process has gone

    def test_each_milestone_sample_holds_the_fd_size_of_one_vm_process(self) -> None:
        # The mock has no VM process; this test's own process stands in for one.
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(mem_modes.MockBaselineRunner, "one_vm_pid", lambda self: os.getpid()):
            run = MockRun(td, modes=("S0_noswap_golden",), max_vms=24).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            samples = run.jsonl("density-samples.jsonl")
            around = ("before_launch", "after_cleanup", "after_settle")  # samples with no VM of the run
            waves = [s for s in samples if s["status"] not in around]
            self.assertEqual(len(waves), len(run.csv_rows()))  # one for each row: three waves and the end
            self.assertEqual([s.get("vm_fdsize") for s in waves], [mh.fd_size(os.getpid())] * 4)
            self.assertFalse([s["status"] for s in samples if s["status"] in around and "vm_fdsize" in s])
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("S0_noswap_golden",), max_vms=8).run()
            self.assertFalse([s for s in run.jsonl("density-samples.jsonl") if "vm_fdsize" in s])  # no process

    def test_the_real_runner_names_one_live_vm_process(self) -> None:
        runner = density_stress.UnscheduledBaselineRunner.__new__(density_stress.UnscheduledBaselineRunner)
        runner._lock = threading.Lock()
        gone, live = mock.Mock(pid=11, **{"poll.return_value": 0}), mock.Mock(pid=12, **{"poll.return_value": None})
        runner._procs = {}
        self.assertEqual(runner.one_vm_pid(), 0)
        runner._procs = {0: (gone, None), 1: (live, None)}
        self.assertEqual(runner.one_vm_pid(), 12)

    def test_the_touch_pattern_reaches_the_guest(self) -> None:
        for mode in ("S0_noswap_golden", "V2_uffd_noswap"):
            for touch, word, other in (("dense", "seq", "uniform"), ("scattered", "uniform", "seq")):
                seen, patch = guest_commands()
                with self.subTest(mode=mode, touch=touch), tempfile.TemporaryDirectory() as td, patch:
                    MockRun(td, "--touch", touch, modes=(mode,), max_vms=16).run()
                    touches = [c.split() for c in seen if c.startswith("TOUCH ")]
                    self.assertGreaterEqual(len(touches), 17)  # 16 first turns and a re-wake's change
                    self.assertEqual({t[2] for t in touches}, {word})
                    self.assertNotIn(other, {t[2] for t in touches})

    def test_a_shape_that_cannot_run_is_refused_before_any_file(self) -> None:
        cases = (
            (("--page-size", "2m"), ("S0_noswap_golden",), "starts its VMs from a golden snapshot"),
            (("--page-size", "thp"), ("V2_uffd_noswap",), "starts its VMs from a golden snapshot"),
            (("--page-size", "2m"), ("S0_noswap_unique", "S1_swap_8g_golden"), "mode S1_swap_8g_golden"),
            (("--track-dirty", "1"), ("S0_noswap_golden",), "--track-dirty 1"),
            (("--net-device", "tap"), ("V2_file_noswap",), "--net-device tap"),
            (("--guest-mem-mb", "32"), ("S0_noswap_golden",), "--guest-mem-mb must be 64 to 16384"),
            (("--vcpus", "0"), ("S0_noswap_golden",), "--vcpus must be 1 to 32"),
            (("--page-size", "2m", "--guest-mem-mb", "673"), ("S0_noswap_unique",), "even --guest-mem-mb"),
        )
        for extra, modes, text in cases:
            with self.subTest(extra=extra, modes=modes), tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError) as caught:
                    MockRun(td, *extra, modes=modes).run()
                self.assertIn(text, str(caught.exception))
                self.assertEqual(list(Path(td).iterdir()), [])
        with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError) as caught:
            MockRun(td, "--touch", "dense", modes=("S0_noswap_golden",), workload="py314").run()
        self.assertIn("options of the calib_c guest", str(caught.exception))


class GoldenShapeTest(unittest.TestCase):
    """A shape refuses another shape's golden snapshot, by its hash."""

    def golden(self, td: str, suffix: str = "") -> Path:
        return Path(td) / "work" / f"golden_calib_c{suffix}" / "tier_672m"

    def run_shape(self, td: str, vcpus: int) -> MockRun:
        return MockRun(td, "--vcpus", str(vcpus), modes=("S0_noswap_golden",), max_vms=8).run()

    def test_each_shape_has_its_own_snapshot_with_its_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            two = self.run_shape(td, 2)
            one = self.run_shape(td, 1)
            self.assertEqual((two.rc, one.rc), (0, 0))
            rows = one.jsonl("density.jsonl")
            for suffix, row, key in (("_mem672_heap512_vcpu2", rows[0], "mem672_heap512_vcpu2"),
                                     ("", rows[1], "mem672_heap512_vcpu1")):
                record = json.loads((self.golden(td, suffix) / mh.GOLDEN_SHAPE_FILE).read_text())
                self.assertEqual(record, {"shape": key, "golden_sha": row["golden_sha"]})
            self.assertEqual(self.run_shape(td, 2).rc, 0)  # its own snapshot is taken again

    def test_another_shapes_snapshot_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.run_shape(td, 2)
            # The snapshot of the 2-vCPU shape, put where the 4-vCPU shape looks for its own.
            shutil.copytree(self.golden(td, "_mem672_heap512_vcpu2").parent,
                            self.golden(td, "_mem672_heap512_vcpu4").parent)
            with self.assertRaises(ValueError) as caught:
                self.run_shape(td, 4)
            text = str(caught.exception)
            sha = json.loads((self.golden(td, "_mem672_heap512_vcpu2") / mh.GOLDEN_SHAPE_FILE).read_text())["golden_sha"]
            self.assertIn(f"was built for shape mem672_heap512_vcpu2 with hash {sha}", text)
            self.assertIn("this run has shape mem672_heap512_vcpu4", text)
            rows = (Path(td) / "runs" / "DRY" / "density.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 1)  # the refused run launched nothing and wrote no row

    def test_a_snapshot_whose_hash_is_not_the_recorded_one_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.run_shape(td, 2)
            (self.golden(td, "_mem672_heap512_vcpu2") / "mem.golden").write_bytes(b"another build" * 400)
            with self.assertRaises(ValueError) as caught:
                self.run_shape(td, 2)
            self.assertIn("and finds hash", str(caught.exception))

    def test_a_snapshot_with_no_record_is_taken_by_the_default_shape_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.run_shape(td, 1)
            (self.golden(td) / mh.GOLDEN_SHAPE_FILE).unlink()  # a snapshot from before the record
            self.assertEqual(self.run_shape(td, 1).rc, 0)
            self.run_shape(td, 2)
            (self.golden(td, "_mem672_heap512_vcpu2") / mh.GOLDEN_SHAPE_FILE).unlink()
            with self.assertRaises(ValueError) as caught:
                self.run_shape(td, 2)
            self.assertIn("has no shape record", str(caught.exception))

    def test_the_folder_suffix(self) -> None:
        self.assertEqual(mh.Shape().golden_suffix(), "")
        self.assertEqual(mh.Shape(touch="dense", page_size="2m", track_dirty=1, net_device="tap").golden_suffix(), "")
        self.assertEqual(mh.Shape(guest_mem_mb=2048).golden_suffix(), "_mem2048_heap1888_vcpu1")
        self.assertEqual(mh.Shape(guest_mem_mb=128, vcpus=2).golden_suffix(), "_mem128_heap64_vcpu2")


class ColdBootTest(unittest.TestCase):
    """The cold-boot path of the real runner, with a stand-in for Firecracker's API."""

    def boot(self, shape: mh.Shape) -> tuple[list[tuple[str, dict]], list[str]]:
        from tests.test_mem_harness_review import mock_paths

        with tempfile.TemporaryDirectory() as td:
            runner = density_stress.UnscheduledBaselineRunner.__new__(density_stress.UnscheduledBaselineRunner)
            runner.mode, runner.workload, runner.paths = "S0_noswap_unique", "calib_c", mock_paths(td)
            runner.guest_mem_mb, runner.use_golden = shape.guest_mem_mb, False
            runner.golden_vmstate = runner.golden_mem = None
            runner.slot_dir, runner.slot_vsock = Path(td), Path(td) / "v.sock"
            runner.ledger, runner.times = None, mh.StepTimes()
            runner._lock, runner._procs = threading.Lock(), {}
            runner.shape = shape
            runner.cgroup = mock.Mock()
            runner.cgroup.spawn_in_cgroup.return_value = mock.Mock(**{"poll.return_value": None})
            api: list[tuple[str, dict]] = []
            guest: list[str] = []

            def fc_api(_sock: object, _method: str, ep: str, payload: dict, **_k: object) -> tuple[int, str]:
                api.append((ep, payload))
                return 204, ""

            def rpc(_vsock: object, _port: int, cmd: str, **_k: object) -> str:
                guest.append(cmd)
                return "OK 2 9344"

            with mock.patch.object(density_stress, "fc_api_request", fc_api), \
                    mock.patch.object(density_stress, "wait_file", lambda *a, **k: None), \
                    mock.patch.object(density_stress, "wait_guest_ready", lambda *a, **k: 1.0), \
                    mock.patch.object(density_stress, "vsock_rpc", rpc):
                runner.launch_and_init(0)
                runner.rewake_and_verify(0)
        return api, guest

    def test_a_huge_page_vm_boots_cold_with_its_shape(self) -> None:
        api, guest = self.boot(mh.Shape(guest_mem_mb=2048, vcpus=2, page_size="2m", track_dirty=1,
                                        net_device="tap", touch="dense"))
        eps = [ep for ep, _ in api]
        self.assertEqual(eps, ["/boot-source", "/drives/rootfs", "/machine-config",
                               "/network-interfaces/eth0", "/entropy", "/vsock", "/actions"])
        self.assertNotIn("/snapshot/load", eps)  # no golden snapshot: the page size cannot change at a restore
        self.assertEqual(dict(api)["/machine-config"],
                         {"vcpu_count": 2, "mem_size_mib": 2048, "huge_pages": "2M", "track_dirty_pages": True})
        self.assertEqual(dict(api)["/network-interfaces/eth0"], {"iface_id": "eth0", "host_dev_name": "fctap0"})
        self.assertEqual(guest, ["ALLOC 1888 1", "TOUCH 36.5 seq 10000 0", "VERIFY_DIRTY", "TOUCH 4.0 seq 50000 0"])

    def test_the_cold_control_of_4_kib_pages_boots_as_before(self) -> None:
        api, guest = self.boot(mh.Shape())
        self.assertEqual([ep for ep, _ in api],
                         ["/boot-source", "/drives/rootfs", "/machine-config", "/entropy", "/vsock", "/actions"])
        self.assertEqual(dict(api)["/machine-config"], {"vcpu_count": 1, "mem_size_mib": 672})
        self.assertEqual(guest, ["ALLOC 512 1", "TOUCH 36.5 uniform 10000 0", "VERIFY_DIRTY",
                                 "TOUCH 4.0 uniform 50000 0"])

    def test_tracking_on_and_transparent_huge_pages(self) -> None:
        api, _ = self.boot(mh.Shape(page_size="2m"))  # the page-size cell: tracking off
        self.assertEqual(dict(api)["/machine-config"], {"vcpu_count": 1, "mem_size_mib": 672, "huge_pages": "2M"})
        api, _ = self.boot(mh.Shape(page_size="thp"))  # no Firecracker switch: the host's setting
        self.assertEqual(dict(api)["/machine-config"], {"vcpu_count": 1, "mem_size_mib": 672})
        api, _ = self.boot(mh.Shape(track_dirty=1))
        self.assertEqual(dict(api)["/machine-config"],
                         {"vcpu_count": 1, "mem_size_mib": 672, "track_dirty_pages": True})

    def test_the_pool_must_hold_every_vm_before_the_run(self) -> None:
        shape = mh.Shape(page_size="2m")
        info = "HugePages_Total:   {0}\nHugePages_Free:    {0}\nHugepagesize:       {1} kB\n"
        need = 256 * 672 // 2
        mh.check_huge_page_pool(shape, 256, info.format(need, 2048))
        for free, size in ((need - 1, 2048), (0, 2048), (need, 1048576)):
            with self.subTest(free=free, size=size), self.assertRaises(ValueError) as caught:
                mh.check_huge_page_pool(shape, 256, info.format(free, size))
            self.assertIn(f"need {need} free pages of 2 MiB", str(caught.exception))
        mh.check_huge_page_pool(mh.Shape(), 256, "")  # 4 KiB pages need no pool
        mh.check_huge_page_pool(mh.Shape(page_size="thp"), 256, "")

    def test_the_row_shows_whether_huge_pages_were_in_use(self) -> None:
        start = {"HugePages_Free": 90000, "AnonHugePages_kb": 4096, "ShmemHugePages_kb": 0}
        self.assertEqual(mh.huge_page_use(start, {"HugePages_Free": 3984, "AnonHugePages_kb": 4096,
                                                  "ShmemHugePages_kb": 0}),
                         {"hugepages_used": 86016, "thp_kb": 0})
        self.assertEqual(mh.huge_page_use(start, {"HugePages_Free": 90000, "AnonHugePages_kb": 8192,
                                                  "ShmemHugePages_kb": 2048}),
                         {"hugepages_used": 0, "thp_kb": 6144})
        self.assertEqual(mh.huge_page_use(start, start), {"hugepages_used": 0, "thp_kb": 0})  # fell back
        self.assertEqual(mh.huge_page_use({}, {}), {"hugepages_used": 0, "thp_kb": 0})

    def test_the_tap_devices_must_exist(self) -> None:
        shape = mh.Shape(net_device="tap")
        with tempfile.TemporaryDirectory() as td:
            net = Path(td) / "class" / "net"
            net.mkdir(parents=True)
            for i in range(3):
                make_tap(net, f"fctap{i}")
            mh.check_taps(shape, 3, "fctap", td)
            with self.assertRaises(ValueError) as caught:
                mh.check_taps(shape, 4, "fctap", td)
            self.assertIn("1 of 4 tap devices are missing (the first is fctap3, which does not exist)",
                          str(caught.exception))
            with self.assertRaises(ValueError):
                mh.check_taps(shape, 1, "../x", td)
            mh.check_taps(mh.Shape(), 4, "nothing", td)  # no tap: no check

    def test_a_device_of_that_name_that_is_no_tap_does_not_pass(self) -> None:
        shape = mh.Shape(net_device="tap")
        with tempfile.TemporaryDirectory() as td:
            net = Path(td) / "class" / "net"
            net.mkdir(parents=True)
            make_tap(net, "docker1")
            (net / "docker0").mkdir()  # a bridge: a device with this name and no tun_flags
            with self.assertRaises(ValueError) as caught:
                mh.check_taps(shape, 2, "docker", td)
            self.assertIn("1 of 2 tap devices are missing (the first is docker0, which is no tap device)",
                          str(caught.exception))
            make_tap(net, "docker0", "0x1001")  # a tun device: the file is there, the tap bit is not
            with self.assertRaises(ValueError) as caught:
                mh.check_taps(shape, 2, "docker", td)
            self.assertIn("the first is docker0, which is no tap device", str(caught.exception))
            for text in ("", "tap\n", "0x\n"):  # a file that is no flag word
                make_tap(net, "docker0", text)
                self.assertFalse(mh.is_tap(net / "docker0"), text)
            make_tap(net, "docker0")
            mh.check_taps(shape, 2, "docker", td)


def make_tap(net: Path, name: str, flags: str = "0x1002") -> None:
    """A tap device as /sys/class/net shows it: a folder with the file tun_flags,
    whose word has the tap bit (0x2). A tun device has 0x1001."""
    (net / name).mkdir(exist_ok=True)
    (net / name / "tun_flags").write_text(flags + "\n", encoding="utf-8")


SETUP = Path(__file__).resolve().parents[1] / "scripts" / "setup_kvm_vm.sh"
# A metal host with four local drives after the root volume, as lsblk -P prints it.
FOUR_DRIVES = [
    'NAME="nvme0n1" PKNAME="" TYPE="disk" MOUNTPOINT="" MODEL="Amazon Elastic Block Store"',
    'NAME="nvme0n1p1" PKNAME="nvme0n1" TYPE="part" MOUNTPOINT="/" MODEL=""',
    *[f'NAME="nvme{i}n1" PKNAME="" TYPE="disk" MOUNTPOINT="" MODEL="Amazon EC2 NVMe Instance Storage"'
      for i in (3, 1, 4, 2)],
]


def dry_setup(tools: str, mount: str, **env: str) -> subprocess.CompletedProcess[str]:
    """The setup script as a dry run, with a recorded lsblk listing."""
    data = Path(tools) / "lsblk.txt"
    data.write_text("\n".join(FOUR_DRIVES) + "\n", encoding="utf-8")
    lsblk = Path(tools) / "lsblk"
    lsblk.write_text(f'#!/bin/sh\ncat "{data}"\n', encoding="utf-8")
    lsblk.chmod(0o755)
    full = {k: v for k, v in os.environ.items()
            if k not in ("ALLOW_ROOT_DISK", "HUGEPAGES_2M", "TAP_COUNT", "TAP_PREFIX", "TAP_REMOVE", "LOCAL_DRIVES",
                         "SYS_NET_DIR")}
    # The taps step looks at the host's devices: a test gives it an empty folder, or its own.
    full.update(DRY_RUN="1", MOUNT_DIR=mount, LSBLK_BIN=str(lsblk), SYS_NET_DIR=str(Path(tools) / "net"))
    full.update(env)
    return subprocess.run(["bash", str(SETUP)], capture_output=True, text=True, env=full,
                          cwd=str(SETUP.parents[1]), check=False, timeout=120)


def commands(res: subprocess.CompletedProcess[str]) -> list[str]:
    """The commands that a dry run printed, without the "+ " mark."""
    return [line[2:] for line in res.stdout.splitlines() if line.startswith("+ ")]


class SetupDryRunTest(unittest.TestCase):
    def test_the_dry_run_joins_the_local_drives_and_prints_each_command(self) -> None:
        with tempfile.TemporaryDirectory() as tools, tempfile.TemporaryDirectory() as td:
            mnt = str(Path(td) / "nvme")
            res = dry_setup(tools, mnt, SETUP_STEPS="nvme")
            self.assertEqual(res.returncode, 0, res.stderr)
            drives = "/dev/nvme1n1 /dev/nvme2n1 /dev/nvme3n1 /dev/nvme4n1"
            self.assertIn(f"Creating RAID-0 /dev/md0 over 4 local drives: {drives}", res.stdout)
            # Every command that would change the host, in its order, and no other. Before
            # them comes the look at each drive (wipefs --no-act), which writes nothing.
            self.assertEqual(commands(res), [
                *[f"sudo wipefs --no-act {drive}" for drive in drives.split()],
                f"sudo mdadm --create --verbose /dev/md0 --level=0 --raid-devices=4 {drives} --force --run",
                "sudo mkfs.xfs -f -m reflink=1,crc=1 /dev/md0",
                f"sudo mkdir -p {mnt}",
                f"sudo mount -o noatime /dev/md0 {mnt}",
                f"sudo mkdir -p {mnt}/coloc/assets",
                f"sudo chmod 0755 {mnt}",
            ])
            self.assertIn(f"{mnt} would be mounted from /dev/md0", res.stdout)
            self.assertFalse(Path(mnt).exists())  # a dry run makes nothing
            self.assertNotIn("nvme0n1", " ".join(commands(res)))  # the root volume is never taken

    def test_the_pool_of_huge_pages_is_a_step_of_its_own(self) -> None:
        with tempfile.TemporaryDirectory() as tools, tempfile.TemporaryDirectory() as td:
            res = dry_setup(tools, td, SETUP_STEPS="hugepages", HUGEPAGES_2M="86016")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(commands(res), ["sudo sysctl -w vm.nr_hugepages=86016"])
            self.assertEqual(commands(dry_setup(tools, td, SETUP_STEPS="hugepages", HUGEPAGES_2M="0")),
                             ["sudo sysctl -w vm.nr_hugepages=0"])  # the pool is given back
            for bad in ({}, {"HUGEPAGES_2M": "many"}, {"HUGEPAGES_2M": "-1"}, {"HUGEPAGES_2M": "1.5"}):
                with self.subTest(bad=bad):
                    res = dry_setup(tools, td, SETUP_STEPS="hugepages", **bad)
                    self.assertEqual((res.returncode, commands(res)), (2, []))
                    self.assertIn("HUGEPAGES_2M must be a whole number", res.stderr)
            # The step runs only when it is named: the nvme step alone does not touch the pool.
            self.assertNotIn("nr_hugepages", dry_setup(tools, str(Path(td) / "n"), SETUP_STEPS="nvme",
                                                       HUGEPAGES_2M="86016").stdout)

    def test_the_tap_devices_are_a_step_of_their_own(self) -> None:
        with tempfile.TemporaryDirectory() as tools, tempfile.TemporaryDirectory() as td:
            res = dry_setup(tools, td, SETUP_STEPS="taps", TAP_COUNT="2")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(commands(res), [
                "sudo ip tuntap add dev fctap0 mode tap", "sudo ip link set fctap0 up",
                "sudo ip tuntap add dev fctap1 mode tap", "sudo ip link set fctap1 up"])
            net = Path(tools) / "net"
            net.mkdir()
            make_tap(net, "vmtap0")
            make_tap(net, "vmtap1")
            res = dry_setup(tools, td, SETUP_STEPS="taps", TAP_COUNT="2", TAP_REMOVE="1", TAP_PREFIX="vmtap")
            self.assertEqual(commands(res), ["sudo ip link delete vmtap0", "sudo ip link delete vmtap1"])
            # A tap that is not there is not removed: three are asked for, two exist.
            res = dry_setup(tools, td, SETUP_STEPS="taps", TAP_COUNT="3", TAP_REMOVE="1", TAP_PREFIX="vmtap")
            self.assertEqual((res.returncode, commands(res)),
                             (0, ["sudo ip link delete vmtap0", "sudo ip link delete vmtap1"]))
            for bad in ({}, {"TAP_COUNT": "x"}, {"TAP_COUNT": "4096"}, {"TAP_COUNT": "2", "TAP_PREFIX": "../x"},
                        {"TAP_COUNT": "2", "TAP_REMOVE": "yes"}):
                with self.subTest(bad=bad):
                    res = dry_setup(tools, td, SETUP_STEPS="taps", **bad)
                    self.assertEqual((res.returncode, commands(res)), (2, []))

    def test_only_a_tap_is_removed_or_made_over(self) -> None:
        with tempfile.TemporaryDirectory() as tools, tempfile.TemporaryDirectory() as td:
            net = Path(tools) / "net"
            net.mkdir()
            (net / "docker0").mkdir()   # a bridge: a device of that name with no tun_flags
            make_tap(net, "docker1")
            make_tap(net, "docker2", "0x1001")  # a tun device: tun_flags without the tap bit
            # With another prefix the removal names the tap and leaves the bridge and the tun device.
            res = dry_setup(tools, td, SETUP_STEPS="taps", TAP_COUNT="3", TAP_REMOVE="1", TAP_PREFIX="docker")
            self.assertEqual((res.returncode, commands(res)), (0, ["sudo ip link delete docker1"]))
            self.assertIn("docker0 is not a tap device: left as it is", res.stderr)
            self.assertIn("docker2 is not a tap device: left as it is", res.stderr)
            # No tap is made under the name of a device that is no tap, and no command is printed.
            res = dry_setup(tools, td, SETUP_STEPS="taps", TAP_COUNT="2", TAP_PREFIX="docker")
            self.assertEqual((res.returncode, commands(res)), (3, []))
            self.assertIn("docker0 exists and is not a tap device", res.stderr)
            # The script's own default reads the host's devices.
            text = SETUP.read_text(encoding="utf-8")
            self.assertIn('SYS_NET_DIR="${SYS_NET_DIR:-/sys/class/net}"', text)


if __name__ == "__main__":
    unittest.main()
