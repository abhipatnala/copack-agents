"""Sandbox mode snap_full of the fleet runtime, and the File backend for its swap modes.

snap_full parks an idle VM as stock Firecracker does: pause, a Full snapshot,
end the process; and it wakes the VM with a snapshot load on the VM's own
memory file. With swap_file_backend a VM of a swap mode maps the one golden
memory file and has no pager process.

No KVM is needed. Three kinds of test:
  - a fleet file through the harness in the mock runtime;
  - the VM manager's own calls against tests/fake_firecracker.py, which logs
    every API request that it gets;
  - the configuration that each overlay builds, and that an overlay which
    names none of the new words builds what it built before.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import json
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Iterator

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.mem_harness as mh
import benchmarks.mem_modes as mem_modes
from benchmarks import density_stress
from copack_agents.fc_coordinator import FCCoordinator, VMState
from copack_agents.vllm_phase_policy import PHASE_IDLE

from fleet_vm_support import run_fleet, small_fleet
from test_harness_fc_runtime import make_coord, rpc, wait_for
from test_harness_fc_support import env, make_repos, patched, short_tmpdir
from test_resume_vm_keyword import loads_in, requests_in

REPO = Path(__file__).resolve().parents[1]
FAKE = str(Path(__file__).resolve().parent / "fake_firecracker.py")
OVERLAYS = REPO / "scripts" / "one_host"
# The overlay files that the tree had before this mode existed.
OLD_OVERLAYS = (
    "overlay_all_in_dram", "overlay_fleet_copack", "overlay_fleet_dram", "overlay_fleet_reserve_off",
    "overlay_fleet_swap_agent", "overlay_fleet_swap_plain", "overlay_live_swap", "overlay_reserve_off",
)
N = 6
SWAP_MB = 4096
GIB = 1024 ** 3


def build(td: Path, overlay: dict[str, Any], mock: bool = True) -> Any:
    return fcr.build_fc_config(
        mock=mock, cgroup_name="sb", sandbox_ram_mb=1024, work_dir=td, io_gate_path="",
        high_wm_frac=0.72, admit_cap_frac=0.82, overlay=overlay,
    )


def coord_with(td: Path, overlay: dict[str, Any] | None, ram_mb: int = 512) -> Any:
    """A CoLocatedSandboxCoordinator of the mock runtime, built with this overlay."""
    if overlay is None:
        return make_coord(td, ram_mb=ram_mb)
    (td / "cell.json").write_text(json.dumps(overlay), encoding="utf-8")
    with env(COPACK_FC_CONFIG=str(td / "cell.json")):
        return make_coord(td, ram_mb=ram_mb)


def turn(coord: Any, aid: str) -> None:
    slot, _ = coord.acquire_hot(aid, timeout_s=20.0)
    try:
        res = rpc(slot, op="ANALYZE", query="", max_chars=2000)
        assert res.get("ok"), res
    finally:
        coord.release(aid, PHASE_IDLE)


@contextlib.contextmanager
def wakes_recorded() -> Iterator[list[tuple[str, str, bool]]]:
    """Every start of a VM by the VM manager: (its class, fork or thaw, was it inside the runtime's acquire_hot)."""
    seen: list[tuple[str, str, bool]] = []
    inside = threading.local()
    acquire, fork, thaw = fcr.FCSandboxRuntime.acquire_hot, FCCoordinator._fork_from_golden, FCCoordinator._restore_frozen

    def acquire_hot(self: Any, agent_id: str, timeout_s: float | None) -> Any:
        inside.yes = True
        try:
            return acquire(self, agent_id, timeout_s)
        finally:
            inside.yes = False

    def fork_from_golden(self: Any, rec: Any) -> None:
        seen.append((type(self).__name__, "fork", bool(getattr(inside, "yes", False))))
        fork(self, rec)

    def restore_frozen(self: Any, rec: Any, **kw: Any) -> None:
        seen.append((type(self).__name__, "thaw", bool(getattr(inside, "yes", False))))
        thaw(self, rec, **kw)

    with patched(fcr.FCSandboxRuntime, acquire_hot=acquire_hot), patched(
        FCCoordinator, _fork_from_golden=fork_from_golden, _restore_frozen=restore_frozen
    ):
        yield seen


@contextlib.contextmanager
def runtimes_recorded() -> Iterator[list[Any]]:
    """Every FCSandboxRuntime that is made inside the block, in order."""
    made: list[Any] = []
    init = fcr.FCSandboxRuntime.__init__

    def recording(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        made.append(self)

    with patched(fcr.FCSandboxRuntime, __init__=recording):
        yield made


class TestSnapFullInTheMockRuntime(unittest.TestCase):
    def test_the_mode_parks_and_wakes_and_the_harness_calls_it_as_copack(self) -> None:
        fleet = small_fleet(N, calls=3)
        planned = sum(len(a["calls"]) for a in fleet["agents"])
        with short_tmpdir() as td, runtimes_recorded() as made:
            copack, log_c, cmds_c = run_fleet(td, "c", fleet, {"sandbox_mode": "copack"})
            snap, log_s, cmds_s = run_fleet(td, "s", fleet, {"sandbox_mode": "snap_full"})
        extra = made[1].cell_extra()
        for row in (copack, snap):
            self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
            self.assertEqual((row["completed_turns"], row["verified_agents"]), (planned, N))
        self.assertEqual((snap["sandbox_mode"], snap["admission_gated"]), ("snap_full", 1))
        # The cap has room for two sandboxes: idle VMs were parked, and came back.
        self.assertGreater(snap["freezes"], 0)
        self.assertGreater(snap["restores"], 0)
        self.assertLess(snap["peak_live_sandboxes"], N)
        self.assertEqual((extra["fc_backend"], extra["fc_reaper"], extra["first_wake_guard"]), ("file", 1, 1))
        self.assertEqual(made[0].cell_extra()["fc_backend"], "uffd")
        print(f"RESULT snap_full in the mock: freezes={snap['freezes']} restores={snap['restores']} "
              f"peak_live={snap['peak_live_sandboxes']} of {N}; copack: freezes={copack['freezes']} "
              f"restores={copack['restores']}", file=sys.stderr)
        # One fleet file and seed: the harness made the same calls in both modes.
        self.assertEqual(log_c.calls, log_s.calls)
        ops = [sorted((c["agent_id"], c["turn"], c["op"]) for c in cmds) for cmds in (cmds_c, cmds_s)]
        self.assertEqual(ops[0], ops[1])

    def test_every_wake_is_inside_acquire_hot_in_both_modes(self) -> None:
        fleet = small_fleet(N, calls=3)
        with short_tmpdir() as td:
            for mode, manager in (("copack", "FCCoordinator"), ("snap_full", "HarnessCoordinator")):
                with self.subTest(mode=mode), wakes_recorded() as seen:
                    row, log, _ = run_fleet(td, mode, fleet, {"sandbox_mode": mode})
                    self.assertEqual(row["errors"], 0, row["first_error"])
                    kinds = [kind for _, kind, _ in seen]
                    print(f"RESULT {mode}: forks={kinds.count('fork')} thaws={kinds.count('thaw')} "
                          f"manager={sorted({m for m, _, _ in seen})} "
                          f"outside acquire_hot={sum(1 for _, _, ok in seen if not ok)}", file=sys.stderr)
                    self.assertEqual({m for m, _, _ in seen}, {manager})
                    self.assertEqual(kinds.count("fork"), N)
                    self.assertEqual(kinds.count("thaw"), row["restores"])
                    self.assertGreater(kinds.count("thaw"), 0)
                    # The one way in: the runtime's acquire_hot, which the harness calls for each tool.
                    self.assertEqual([ok for _, _, ok in seen], [True] * len(seen))
                    acquires = sum(1 for calls in log.calls.values() for c in calls if c[0] == "acquire_hot")
                    self.assertGreaterEqual(acquires, len(seen))

    def test_a_swap_mode_with_the_file_backend_runs_the_same_fleet(self) -> None:
        fleet = small_fleet(N, calls=2)
        plain = {"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB}
        with short_tmpdir() as td, runtimes_recorded() as made:
            pager, log_p, _ = run_fleet(td, "p", fleet, plain)
            file_row, log_f, _ = run_fleet(td, "f", fleet, {**plain, fcr.SWAP_FILE_BACKEND_KEY: True})
        for row, rt, backend in ((pager, made[0], "uffd"), (file_row, made[1], "file")):
            self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
            self.assertEqual((row["sandbox_mode"], row["admission_gated"]), ("swap_plain", 0))
            self.assertEqual((row["freezes"], row["restores"], row["peak_live_sandboxes"]), (0, 0, N))
            # The row's cell_extra column gets the backend from here.
            self.assertEqual(rt.cell_extra()["fc_backend"], backend)
            self.assertIsInstance(rt.fc, FCCoordinator)
            self.assertNotIsInstance(rt.fc, mem_modes.HarnessCoordinator)
        self.assertEqual(log_p.calls, log_f.calls)


class TestTheRoomCheck(unittest.TestCase):
    def test_a_fleet_whose_memory_files_do_not_fit_is_refused_before_a_vm_starts(self) -> None:
        fleet = small_fleet(3, calls=1)
        need = density_stress._full_snapshot_bytes(True) * 3 + GIB
        with short_tmpdir() as td:
            with patched(mh, free_bytes=lambda path: need - 1), wakes_recorded() as seen:
                with self.assertRaises(mh.DiskFull) as ctx:
                    run_fleet(td, "x", fleet, {"sandbox_mode": "snap_full"})
                self.assertEqual(seen, [], "no VM was started")
                # No other mode asks for the room: the same drive is enough for CoPack.
                row, _, _ = run_fleet(td, "c", fleet, {"sandbox_mode": "copack"})
                self.assertEqual(row["errors"], 0, row["first_error"])
            self.assertIn("sandbox_mode snap_full keeps one full memory file per VM", str(ctx.exception))
            # With exactly the room of the rule the same fleet runs.
            with patched(mh, free_bytes=lambda path: need):
                row, _, _ = run_fleet(td, "y", fleet, {"sandbox_mode": "snap_full"})
            self.assertEqual((row["errors"], row["sandbox_mode"]), (0, "snap_full"), row["first_error"])

    def test_the_preflight_makes_the_same_check_and_makes_nothing(self) -> None:
        ids = [f"dev_{i:04d}" for i in range(5)]
        need = density_stress._full_snapshot_bytes(True) * len(ids) + GIB
        with short_tmpdir() as td:
            (td / "cell.json").write_text(json.dumps({"sandbox_mode": "snap_full"}), encoding="utf-8")
            step = td / "work" / "step"
            with env(COPACK_FC_CONFIG=str(td / "cell.json")):
                with patched(mh, free_bytes=lambda path: need - 1):
                    with self.assertRaises(mh.DiskFull):
                        fcr.preflight_vm_runtime("mock", "coloc_v24", step, 512, ids)
                    fcr.preflight_vm_runtime("mock", "coloc_v24", step, 512, [])  # no fleet file: no count to check
                with patched(mh, free_bytes=lambda path: need):
                    fcr.preflight_vm_runtime("mock", "coloc_v24", step, 512, ids)
                self.assertEqual(fcr.preflight_sandbox_mode("mock", "coloc_v24", step, 512), "snap_full")
            self.assertFalse((td / "work").exists())

    def test_the_size_is_the_density_harness_rule_for_the_guest_of_the_run(self) -> None:
        asked: list[tuple[str, int, bool, str]] = []

        def rule(mode: str, max_vms: int, mock: bool, work_dir: str) -> None:
            asked.append((mode, max_vms, mock, work_dir))

        with patched(density_stress, _check_full_snapshot_room=rule):
            fcr.check_snapshot_room(1472, False, 672, Path("/x"))   # the default guest: one file each
            fcr.check_snapshot_room(1472, False, 1344, Path("/x"))  # a guest of twice the size: twice the room
            fcr.check_snapshot_room(10, False, 512, Path("/x"))     # a smaller guest, rounded up
            fcr.check_snapshot_room(7, True, 672, Path("/x"))       # the mock: its own small file
        self.assertEqual([a[1] for a in asked], [1472, 2944, 8, 7])
        self.assertEqual({a[0] for a in asked}, {"sandbox_mode snap_full"})
        # 1,472 guests of 672 MiB: the rule's own sum.
        self.assertEqual(density_stress._full_snapshot_bytes(False) * 1472 + GIB, 1472 * 672 * 1024 * 1024 + GIB)


class TestTheConfiguration(unittest.TestCase):
    def test_snap_full_takes_the_file_backend_the_reaper_and_no_swap(self) -> None:
        with short_tmpdir() as td:
            cfg = build(td, {"sandbox_mode": "snap_full"})
            self.assertEqual((cfg.backend, cfg.share_golden_file, cfg.drop_shadow_cache), ("file", False, False))
            self.assertEqual(fcr.resolve_sandbox_mode({"sandbox_mode": "snap_full"}, "coloc_v24", 0),
                             ("snap_full", True, True))
            for overlay, text in (
                ({"sandbox_mode": "snap_full", "swap_max_mb": 512}, "needs swap_max_mb of 0"),
                ({"sandbox_mode": "snap_full", "reaper": False}, "sandbox_mode sets reaper"),
            ):
                with self.assertRaises(ValueError) as ctx:
                    fcr.resolve_sandbox_mode(overlay, "coloc_v24", overlay.get("swap_max_mb", 0))
                self.assertIn(text, str(ctx.exception))
            for key, value in (("backend", "uffd"), ("share_golden_file", True), ("drop_shadow_cache", True)):
                with self.assertRaises(ValueError) as ctx:
                    build(td, {"sandbox_mode": "snap_full", key: value})
                self.assertIn(f"sandbox_mode snap_full sets {key}", str(ctx.exception))
            coord = coord_with(td, {"sandbox_mode": "snap_full"})
            try:
                self.assertIs(type(coord._fc.fc), mem_modes.HarnessCoordinator)
                self.assertEqual((coord._fc.fc.style, coord._fc.reaper_enabled, coord._fc.first_wake_guard),
                                 ("fullsnap", True, True))
            finally:
                coord.stop()

    def test_each_swap_mode_can_ask_for_the_file_backend(self) -> None:
        key = fcr.SWAP_FILE_BACKEND_KEY
        with short_tmpdir() as td:
            for mode in ("swap_plain", "swap_tuned", *fcr.AGENT_SWAP_MODES):
                base = {"sandbox_mode": mode, "swap_max_mb": SWAP_MB}
                if mode == "swap_tuned":
                    base["tuned_setting"] = "zswap"
                asked, pager, off = build(td, {**base, key: True}), build(td, base), build(td, {**base, key: False})
                self.assertEqual((asked.backend, asked.share_golden_file, asked.drop_shadow_cache),
                                 ("file", True, False), mode)
                self.assertEqual((pager.backend, pager.share_golden_file, pager.drop_shadow_cache),
                                 ("uffd", False, True), mode)
                self.assertEqual(dataclasses.asdict(off), dataclasses.asdict(pager), mode)
                # Nothing else of the configuration moves with the key.
                a, p = dataclasses.asdict(asked), dataclasses.asdict(pager)
                self.assertEqual({k for k in a if a[k] != p[k]},
                                 {"backend", "share_golden_file", "drop_shadow_cache"}, mode)
            for overlay, text in (
                ({key: True}, "for the swap sandbox modes only"),
                ({"sandbox_mode": "copack", key: True}, "for the swap sandbox modes only"),
                ({"sandbox_mode": "dram", key: True}, "for the swap sandbox modes only"),
                ({"sandbox_mode": "snap_full", key: True}, "for the swap sandbox modes only"),
                ({"swap_max_mb": SWAP_MB, "reaper": False, key: True}, "for the swap sandbox modes only"),
                ({"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB, key: "file"}, "must be true or false"),
                ({"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB, key: True, "backend": "uffd"},
                 f"{key} sets backend"),
                ({"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB, key: True, "drop_shadow_cache": True},
                 f"{key} sets drop_shadow_cache"),
            ):
                with self.assertRaises(ValueError, msg=str(overlay)) as ctx:
                    build(td, overlay)
                self.assertIn(text, str(ctx.exception), overlay)
                self.assertIn(fcr.FC_CONFIG_ENV, str(ctx.exception))

    def test_a_real_host_needs_no_pager_binary_with_the_file_backend(self) -> None:
        with short_tmpdir() as td:
            bin_dir = td / "bin"
            bin_dir.mkdir()
            files = {name: str(td / name) for name in ("firecracker_bin", "kernel_path", "rootfs_path")}
            for path in (*files.values(), bin_dir / "merge_diff", bin_dir / "pagemap_trim"):
                Path(path).write_bytes(b"")
            paths = {**files, "bin_dir": str(bin_dir)}
            swap = {"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB, "paths": paths}
            fcr.require_firecracker_files(build(td, {**swap, fcr.SWAP_FILE_BACKEND_KEY: True}, mock=False))
            fcr.require_firecracker_files(build(td, {"sandbox_mode": "snap_full", "paths": paths}, mock=False))
            with self.assertRaises(fcr.SandboxRuntimeUnavailable) as ctx:
                fcr.require_firecracker_files(build(td, swap, mock=False))
            self.assertIn("uffd_daemon", str(ctx.exception))

    def test_an_overlay_that_names_nothing_new_builds_what_it_built_before(self) -> None:
        with short_tmpdir() as td:
            overlays: list[tuple[str, dict[str, Any] | None]] = [("none", None)]
            for name in OLD_OVERLAYS:
                overlays.append((name, json.loads((OVERLAYS / f"{name}.json").read_text(encoding="utf-8"))))
            for name, overlay in overlays:
                with self.subTest(overlay=name):
                    self.assertNotIn(fcr.SWAP_FILE_BACKEND_KEY, overlay or {})
                    self.assertNotEqual((overlay or {}).get("sandbox_mode"), "snap_full")
                    cfg = build(td, overlay or {})
                    # The pager backend, a private copy of golden for each VM, and CoPack's cache drop.
                    self.assertEqual((cfg.backend, cfg.share_golden_file, cfg.drop_shadow_cache), ("uffd", False, True))
                    coord = coord_with(td, overlay)
                    try:
                        self.assertIs(type(coord._fc.fc), FCCoordinator)
                        self.assertEqual(coord._fc.park_records(), [])
                    finally:
                        coord.stop()

    def test_the_new_overlay_files_name_their_mode_and_backend(self) -> None:
        want = {
            "snap_full": ("snap_full", "file", False, 0),
            "filebackend_swap_plain": ("swap_plain", "file", True, 16384),
            "filebackend_swap_agent": ("swap_agent", "file", True, 16384),
        }
        found = sorted(p.stem for p in OVERLAYS.glob("*.json") if p.stem.startswith(("snap_", "filebackend_")))
        self.assertEqual(found, sorted(want))
        with short_tmpdir() as td:
            for name, (mode, backend, shared, swap_mb) in want.items():
                overlay = json.loads((OVERLAYS / f"{name}.json").read_text(encoding="utf-8"))
                cfg = build(td, overlay)
                self.assertEqual(
                    (overlay["sandbox_mode"], cfg.backend, cfg.share_golden_file, cfg.swap_max_mb),
                    (mode, backend, shared, swap_mb), name,
                )
                self.assertEqual(fcr.resolve_sandbox_mode(overlay, "coloc_v24", cfg.swap_max_mb)[0], mode)


@contextlib.contextmanager
def standin_vms(
    td: Path, overlay: dict[str, Any] | None, n: int, real_pager: bool = False
) -> Iterator[tuple[Any, list[str], Path, Path]]:
    """A coordinator whose VM manager starts tests/fake_firecracker.py in place of Firecracker.

    The coordinator is built in the mock runtime, with the mock's golden
    files. Then its VM manager leaves the mock: from there on its own fork,
    park and wake code runs, and each API request that it sends is in the log.
    Yields (coordinator, agent ids, API log, the mark that a pager start leaves).

    The pager is a program that only leaves the mark, so a VM of the pager
    backend cannot start. With `real_pager` the pager is bin/uffd_daemon, and
    the stand-in VM has the one page of the mock's golden memory file.
    """
    coord = coord_with(td, overlay, ram_mb=1024)
    rt, fc = coord._fc, coord._fc.fc
    repos = make_repos(td / "repos")
    ids = [f"a{i:02d}" for i in range(n)]
    for i, aid in enumerate(ids):
        coord.register(aid, repos[i % len(repos)], 140.0)
    rt._ensure_golden()
    log, mark = td / "api.log", td / "pager.started"
    pager = td / "pager.sh"
    pager.write_text(f"#!/bin/sh\n: > '{mark}'\n", encoding="utf-8")
    pager.chmod(0o755)
    if not real_pager:
        fc.uffd_bin = str(pager)
    pages = "1" if real_pager else "64"

    def spawn(sock_dir: Path, api_sock: Path) -> subprocess.Popen[bytes]:
        return subprocess.Popen([
            sys.executable, FAKE, str(api_sock), str(Path(sock_dir) / "vsock.sock"), str(log), pages,
            str(Path(sock_dir) / "guest.out"), "--dirty", "3:6,7",
        ])

    fc._spawn_firecracker = spawn
    fc.mock_runtime = False
    try:
        yield coord, ids, log, mark
    finally:
        with fc._lock:
            for aid in ids:
                fc._terminate_rec_procs_unlocked(fc._agents[aid])
        fc.mock_runtime = True
        coord.stop()


def park_by_reaper(fc: Any, rec: Any) -> bool:
    """The reaper's park of this VM, as the reaper thread makes it."""
    fc._pick_victim_unlocked = lambda emergency: (rec, "freeze")
    try:
        return fc._reclaim_one_victim(emergency=True)
    finally:
        del fc._pick_victim_unlocked


class TestAgainstTheStandInFirecracker(unittest.TestCase):
    def test_snap_full_parks_with_a_full_snapshot_and_wakes_on_its_own_memory_file(self) -> None:
        with short_tmpdir() as td, standin_vms(td, {"sandbox_mode": "snap_full"}, 1) as (coord, ids, log, mark):
            rt, fc, aid = coord._fc, coord._fc.fc, ids[0]
            rec = fc._agents[aid]
            golden_mem = fc._golden_paths[rec.tier_mb][1]
            turn(coord, aid)                                   # the first wake: a fork from golden
            first_vm = rec.fc_proc
            self.assertEqual((rec.state, fc.stats.forks), (VMState.HOT, 1))

            before = time.monotonic_ns()
            self.assertTrue(park_by_reaper(fc, rec))           # the park
            after = time.monotonic_ns()
            own_mem = rec.snap_dir / "mem.full"
            self.assertEqual(rec.state, VMState.FROZEN)
            self.assertIsNotNone(first_vm.poll(), "the park ended the VM process")
            self.assertTrue(own_mem.exists() and rec.vmstate_path.exists())
            self.assertFalse((rec.snap_dir / "mem.full.new").exists())

            turn(coord, aid)                                   # the wake, through the runtime's acquire_hot
            self.assertEqual((rec.state, fc.stats.restores, rt.freezes, rt.restores), (VMState.HOT, 1, 1, 1))
            self.assertIsNot(rec.fc_proc, first_vm)
            self.assertIsNone(rec.fc_proc.poll(), "a new process runs the VM")
            self.assertEqual(fc.last_wake()["kind"], "thaw")

            calls = requests_in(log)
            self.assertEqual(
                [(m, p) for m, p, _ in calls],
                [("PUT", "/snapshot/load"), ("PATCH", "/vm"), ("PUT", "/snapshot/create"), ("PUT", "/snapshot/load")],
            )
            fork_load, pause, create, wake_load = (body for _, _, body in calls)
            print(f"RESULT snap_full park: {pause} then {create['snapshot_type']} snapshot; wake load: "
                  f"backend={wake_load['mem_backend']['backend_type']} on {Path(wake_load['mem_backend']['backend_path']).name} "
                  f"track_dirty_pages={wake_load['track_dirty_pages']} resume_vm={wake_load['resume_vm']}", file=sys.stderr)
            # To park: pause, then a Full snapshot with a state file and a memory file.
            self.assertEqual(pause, {"state": "Paused"})
            self.assertEqual(create, {"snapshot_type": "Full", "snapshot_path": str(rec.snap_dir / "vmstate.new"),
                                      "mem_file_path": str(rec.snap_dir / "mem.full.new")})
            # To wake: the File backend on the VM's own memory file, no dirty-page tracking, resume.
            self.assertEqual(wake_load, {
                "snapshot_path": str(rec.vmstate_path),
                "mem_backend": {"backend_type": "File", "backend_path": str(own_mem)},
                "track_dirty_pages": False, "resume_vm": True,
            })
            # The first start maps the golden file, with the same backend and no tracking.
            self.assertEqual(fork_load["mem_backend"], {"backend_type": "File", "backend_path": str(golden_mem)})
            self.assertIs(fork_load["track_dirty_pages"], False)
            # No pager at any point.
            self.assertFalse(mark.exists())
            self.assertIsNone(rec.uffd_proc)

            # The park's record: two stamps of the write, and its bytes.
            records = rt.park_records()
            self.assertEqual(len(records), 1)
            t = records[0]
            print(f"RESULT snap_full record: create to synced {(t['synced_mono_ns'] - t['create_mono_ns']) / 1e6:.3f} ms, "
                  f"{t['snapshot_bytes']} bytes, committed={t['committed']}", file=sys.stderr)
            self.assertEqual((t["agent_id"], t["snapshot_type"], t["committed"]), (aid, "Full", True))
            self.assertTrue(
                before <= t["create_mono_ns"] <= t["kill_mono_ns"] <= t["synced_mono_ns"]
                <= t["durable_mono_ns"] <= after
            )
            self.assertEqual(t["snapshot_bytes"], own_mem.stat().st_blocks * 512)
            self.assertGreaterEqual(t["snapshot_bytes"], 2 * 4096)   # the stand-in wrote two pages
            self.assertEqual(fc.stats.diff_bytes_merged, t["snapshot_bytes"])

    def test_a_swap_mode_with_the_file_backend_maps_the_golden_file_and_starts_no_pager(self) -> None:
        overlay = {"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB, fcr.SWAP_FILE_BACKEND_KEY: True}
        with short_tmpdir() as td, standin_vms(td, overlay, 2) as (coord, ids, log, mark):
            rt, fc = coord._fc, coord._fc.fc
            # FCCoordinator with one keyword of the load set: no dirty-page tracking.
            self.assertIs(type(fc), fcr._UntrackedCoordinator)
            self.assertEqual(type(fc).__mro__[1], FCCoordinator)
            for aid in ids:
                turn(coord, aid)
            golden_mem = fc._golden_paths[fc.cfg.guest_mem_mb][1]
            loads = loads_in(log)
            print(f"RESULT swap_plain with the File backend: {len(loads)} loads, backends="
                  f"{sorted({b['mem_backend']['backend_type'] for b in loads})}, memory files="
                  f"{sorted({Path(b['mem_backend']['backend_path']).name for b in loads})}, "
                  f"pager started={mark.exists()}", file=sys.stderr)
            self.assertEqual([(m, p) for m, p, _ in requests_in(log)], [("PUT", "/snapshot/load")] * 2)
            for body in loads:
                self.assertEqual(body["mem_backend"], {"backend_type": "File", "backend_path": str(golden_mem)})
            # Each VM has its own state file and the one memory file.
            self.assertEqual(len({b["snapshot_path"] for b in loads}), 2)
            self.assertFalse(mark.exists(), "no pager process was started")
            for aid in ids:
                rec = fc._agents[aid]
                self.assertIsNone(rec.uffd_proc)
                self.assertFalse(rec.uffd_sock_path.exists())
                self.assertEqual((rec.state, rec.mem_full_path), (VMState.HOT, golden_mem))
            self.assertEqual((fc.live_vm_count(), rt.freezes, rt.reaper_enabled), (2, 0, False))
            self.assertEqual(rt.parks_in_flight(), 0)
            self.assertEqual(rt.park_records(), [])


class TestTheStampsOfAFullSnapshot(unittest.TestCase):
    """_freeze_full with a stand-in for the API: where the two stamps lie, and what a failure leaves."""

    def setUp(self) -> None:
        self._tmp = short_tmpdir()
        self.td = self._tmp.__enter__()
        self.coord = coord_with(self.td, {"sandbox_mode": "snap_full"})
        self.coord.register("a00", make_repos(self.td / "repos")[0], 140.0)
        self.fc = self.coord._fc.fc
        self.rec = self.fc._agents["a00"]
        self.events: list[tuple[str, int]] = []

        def fc_ok(_sock: object, method: str, path: str, body: dict) -> str:
            self.events.append((f"{method} {path}", time.monotonic_ns()))
            if path == "/snapshot/create":
                Path(body["snapshot_path"]).write_bytes(b"VMSTATE")
                Path(body["mem_file_path"]).write_bytes(b"\x01" * 3 * 4096)
            return ""

        self.fc._fc_ok = fc_ok

    def tearDown(self) -> None:
        self.coord.stop()
        self._tmp.__exit__(None, None, None)

    def test_the_stamps_are_the_create_call_and_the_end_of_the_two_syncs(self) -> None:
        sync = mem_modes._fsync_path

        def recording_sync(path: Path, directory: bool = False) -> None:
            sync(path, directory)
            self.events.append((f"synced {Path(path).name}", time.monotonic_ns()))

        with patched(mem_modes, _fsync_path=recording_sync):
            self.fc._freeze_full(self.rec)
        at = dict(self.events)
        self.assertEqual([name for name, _ in self.events],
                         ["PATCH /vm", "PUT /snapshot/create", "synced mem.full.new", "synced vmstate.new",
                          f"synced {self.rec.snap_dir.name}"])
        (t,) = self.coord._fc.park_records()
        # Sent before the create call returns, and after the pause.
        self.assertTrue(at["PATCH /vm"] <= t["create_mono_ns"] <= at["PUT /snapshot/create"])
        # After the second sync, and before the commit's own sync of the folder.
        self.assertTrue(at["synced vmstate.new"] <= t["synced_mono_ns"] <= at[f"synced {self.rec.snap_dir.name}"])
        self.assertTrue(t["create_mono_ns"] <= t["kill_mono_ns"] <= t["synced_mono_ns"] <= t["durable_mono_ns"])
        self.assertEqual((t["committed"], t["durable_exact"], t["snapshot_type"], t["gen"]), (True, True, "Full", 0))
        self.assertEqual(t["snapshot_bytes"], (self.rec.snap_dir / "mem.full").stat().st_blocks * 512)
        self.assertGreaterEqual(t["snapshot_bytes"], 3 * 4096)
        self.assertAlmostEqual(t["loss_window_ms"], (t["durable_mono_ns"] - t["kill_mono_ns"]) / 1e6)
        # The coordinator's own summary of its entries still reads this one.
        row = self.fc.loss_window_summary()
        self.assertEqual((row["freezes_timed"], row["freezes_not_committed"]), (1, 0))

    def test_a_create_call_that_fails_leaves_no_record(self) -> None:
        def failing(_sock: object, method: str, path: str, body: dict) -> str:
            if path == "/snapshot/create":
                raise RuntimeError("stand-in: the create call failed")
            return ""

        self.fc._fc_ok = failing
        with self.assertRaises(RuntimeError):
            self.fc._freeze_full(self.rec)
        self.assertEqual(self.coord._fc.park_records(), [])

    def test_a_sync_that_fails_after_the_kill_leaves_a_record_with_no_commit(self) -> None:
        def full_disk(path: Path, directory: bool = False) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        with patched(mem_modes, _fsync_path=full_disk):
            with self.assertRaises(OSError):
                self.fc._freeze_full(self.rec)
        (t,) = self.coord._fc.park_records()
        self.assertGreater(t["create_mono_ns"], 0)
        self.assertGreaterEqual(t["kill_mono_ns"], t["create_mono_ns"])
        self.assertEqual((t["committed"], t["synced_mono_ns"], t["durable_mono_ns"], t["snapshot_bytes"],
                          t["loss_window_ms"]), (False, 0, 0, 0, None))
        self.assertEqual(self.fc.loss_window_summary()["freezes_not_committed"], 1)


class TestParksInFlight(unittest.TestCase):
    """parks_in_flight: the parks under way, plus 1 for one that the reaper would start; one meaning in every mode."""

    CAP_MB = 400      # the reaper's watermark is 288 MiB and the admission cap 328 MiB
    RSS_MB = 150.0    # one VM fits below the watermark, two do not

    def fleet(self, td: Path, overlay: dict[str, Any], n: int, cap_mb: int) -> tuple[Any, list[str]]:
        coord = coord_with(td, overlay, ram_mb=cap_mb)
        repos = make_repos(td / "repos")
        ids = [f"a{i:02d}" for i in range(n)]
        for i, aid in enumerate(ids):
            coord.register(aid, repos[i % len(repos)], self.RSS_MB)
        return coord, ids

    def test_a_park_that_the_reaper_would_start_and_one_under_way_are_counted(self) -> None:
        for mode in fcr.PARK_MODES:
            with self.subTest(mode=mode), short_tmpdir() as td:
                coord, ids = self.fleet(td, {"sandbox_mode": mode}, 2, self.CAP_MB)
                rt, fc = coord._fc, coord._fc.fc
                parked, go = threading.Event(), threading.Event()
                park = fc._freeze_vm

                def held(rec: Any) -> None:
                    park(rec)       # the VM's memory is gone
                    parked.set()
                    go.wait(10.0)   # and the park has not ended

                fc._freeze_vm = held
                stopped = False
                try:
                    coord.start()
                    limit = fc.cgroup.memory_max_bytes
                    needs = lambda: fc._reaper_needs_reclaim(  # noqa: E731
                        int(limit * fc._current_wm_frac), int(limit * fc.cfg.admit_cap_frac))
                    self.assertEqual(rt.parks_in_flight(), 0, "no VM yet")
                    turn(coord, ids[0])
                    self.assertEqual(rt.parks_in_flight(), 0, "one idle VM below the watermark")
                    self.assertEqual(rt.freezes, 0)
                    turn(coord, ids[1])
                    # Two idle VMs pass the watermark: the reaper has a park to make.
                    waiting = rt.parks_in_flight()
                    self.assertGreaterEqual(waiting, 1)
                    self.assertTrue(parked.wait(10.0), "the reaper parked a VM")
                    # The memory is below the watermark again, and that one park is still under way.
                    self.assertFalse(needs())
                    self.assertEqual(rt.parks_in_flight(), 1)
                    go.set()
                    self.assertTrue(wait_for(lambda: rt.parks_in_flight() == 0), "0 when the park has ended")
                    self.assertEqual((rt.freezes, fc.live_vm_count()), (1, 1))
                    print(f"RESULT parks_in_flight in {mode}: {waiting} while a park was wanted, 1 while it was "
                          f"under way, 0 after it ({rt.freezes} park)", file=sys.stderr)
                    # A wake of the parked VM is no park.
                    turn(coord, ids[0])
                    turn(coord, ids[1])
                    self.assertTrue(wait_for(lambda: rt.parks_in_flight() == 0))
                    # After the step's end it still answers, and raises nothing.
                    stopped = True
                    coord.stop()
                    self.assertIsInstance(rt.parks_in_flight(), int)
                finally:
                    go.set()
                    if not stopped:
                        coord.stop()

    def test_a_park_under_way_and_one_more_wanted_count_as_two(self) -> None:
        with short_tmpdir() as td:
            coord, ids = self.fleet(td, {"sandbox_mode": "snap_full"}, 3, 2 * self.CAP_MB)
            rt, fc = coord._fc, coord._fc.fc
            try:
                rt._ensure_golden()     # no reaper thread: the test makes the reaper's marks itself
                for aid in ids:
                    turn(coord, aid)    # three idle VMs of 150 MiB: below the watermark of 576 MiB
                self.assertEqual(rt.parks_in_flight(), 0)
                rec = fc._agents[ids[0]]
                with fc._lock:
                    rec.busy = True     # as the reaper marks its victim
                self.assertEqual(rt.parks_in_flight(), 1)
                fc.cgroup.set_mock_usage(700 * 1024 * 1024)   # the memory passes the watermark
                self.assertEqual(rt.parks_in_flight(), 2)
                with fc._lock:
                    rec.busy = False
                self.assertEqual(rt.parks_in_flight(), 1)
                # A VM that its agent holds for a tool is no park.
                fc.cgroup.set_mock_usage(450 * 1024 * 1024)
                slot, _ = coord.acquire_hot(ids[1], timeout_s=20.0)
                self.assertEqual(rt.parks_in_flight(), 0)
                coord.release(ids[1], PHASE_IDLE)

                # It raises nothing, also when the reaper's test cannot be read.
                def broken(wm_bytes: int, cap_bytes: int) -> bool:
                    raise OSError("the cgroup is gone")

                fc._reaper_needs_reclaim = broken
                self.assertEqual(rt.parks_in_flight(), 0)
            finally:
                coord.stop()

    def test_a_mode_without_the_reaper_is_always_quiet(self) -> None:
        for overlay, cap_mb in (
            ({"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB}, self.CAP_MB),
            ({"sandbox_mode": "swap_agent", "swap_max_mb": SWAP_MB}, self.CAP_MB),
            ({"sandbox_mode": "dram"}, 4096),
        ):
            with self.subTest(mode=overlay["sandbox_mode"]), short_tmpdir() as td:
                coord, ids = self.fleet(td, overlay, 3, cap_mb)
                rt = coord._fc
                try:
                    coord.start()
                    self.assertEqual(rt.parks_in_flight(), 0)
                    for aid in ids:
                        turn(coord, aid)
                        self.assertEqual(rt.parks_in_flight(), 0)
                    self.assertEqual((rt.freezes, rt.live_count()), (0, 3))
                    if cap_mb == self.CAP_MB:
                        # Above the cap, under swap: still nothing to park.
                        self.assertGreater(rt.cgroup.read_memory_current(), cap_mb * 1024 * 1024)
                finally:
                    coord.stop()


if __name__ == "__main__":
    unittest.main()
