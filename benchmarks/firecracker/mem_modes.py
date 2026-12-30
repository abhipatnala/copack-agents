"""Coordinator wrappers for the memory-density harness.

`HarnessCoordinator` subclasses `FCCoordinator` without changing it. It adds
  - a mock guest that keeps real page content, so the integrity ledger and the
    full sweep can be proved on a host without KVM;
  - per-step timing (fork, thaw, admission wait, freeze), see
    `StepTimes` in benchmarks/mem_harness.py.

It calls these private members of the coordinator: `_fork_from_golden`,
`_restore_frozen`, `_freeze_vm`, `_reserve_admission`, `_agents`, `_lock`,
`stats`. If one is renamed, the wrapper no longer times that step.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Any, Callable

from benchmarks.firecracker import mem_harness as mh
from copack_agents.cgroup import CgroupV2Controller
from copack_agents.config import CoordinatorConfig
from copack_agents.fc_coordinator import AgentPhase, AgentRecord, FCCoordinator, drop_file_page_cache

PAGE = 4096
# shortcut: the mock heap is 32 MiB and a TOUCH writes 1/64 of the pages a real
# one does, so a test's delta files stay small; the real guest has 512 MiB.
MOCK_PAGES = 8192
MOCK_SCALE = 1.0 / 64.0
MOCK_META = "mock_guest.json"


class VMDead(RuntimeError):
    """The VM has no live process (it exited or was killed)."""


class MockGuest:
    """Stand-in for a guest agent. Its pages have real, checkable content.

    A page's content is a function of (agent id, page index, generation), like
    the tagged pages of the C guest. Pages written since the last freeze are in
    RAM; the others are read back from the delta file on a check. The
    generation table is saved with the snapshot, as it is in a real guest: so
    this guest, too, cannot see a rollback to an older snapshot by itself.
    """

    def __init__(self, numeric_id: int, delta_path: Path | None = None) -> None:
        self.numeric_id = numeric_id
        self.gen = 0
        self.entries = 0
        self.mut = 0
        self.page_gen: dict[int, int] = {}
        self.ram_pages: set[int] = set()
        self.delta_path = delta_path

    @staticmethod
    def page_bytes(numeric_id: int, idx: int, gen: int) -> bytes:
        return hashlib.sha256(f"{numeric_id}:{idx}:{gen}".encode("ascii")).digest() * (PAGE // 32)

    def touch(self, mb: float, seed: int) -> None:
        rng = random.Random(seed)
        self.gen += 1
        for _ in range(max(1, int(mb * 256 * MOCK_SCALE))):
            idx = rng.randrange(MOCK_PAGES)
            self.page_gen[idx] = self.gen
            self.ram_pages.add(idx)

    def bad_page(self) -> int:
        """Index of the first page whose content is wrong, or -1."""
        on_disk = sorted(i for i in self.page_gen if i not in self.ram_pages)
        if not on_disk:
            return -1
        if self.delta_path is None or not self.delta_path.exists():
            return on_disk[0]
        with self.delta_path.open("rb") as f:
            for idx in on_disk:
                f.seek(idx * PAGE)
                if f.read(PAGE) != self.page_bytes(self.numeric_id, idx, self.page_gen[idx]):
                    return idx
        return -1

    def digest(self) -> str:
        h = hashlib.sha256(f"{self.numeric_id}:{self.gen}:{self.mut}:{self.entries}".encode("ascii"))
        f = self.delta_path.open("rb") if self.delta_path and self.delta_path.exists() else None
        try:
            for idx in sorted(self.page_gen):
                if idx in self.ram_pages or f is None:
                    h.update(self.page_bytes(self.numeric_id, idx, self.page_gen[idx]))
                else:
                    f.seek(idx * PAGE)
                    h.update(f.read(PAGE))
        finally:
            if f is not None:
                f.close()
        return h.hexdigest()

    def handle(self, cmd: str) -> str:
        """Reply to one guest command, in the wording of the real guests."""
        parts = cmd.split()
        op = parts[0] if parts else ""
        if op == "PING":
            return "PONG"
        if op == "RNG":
            return f"RNG {os.urandom(16).hex()}"
        if op == "SET_AGENT":
            self.numeric_id = int(parts[1])
            return f"OK {self.numeric_id}"
        if op == "TOUCH":
            self.touch(float(parts[1]), int(parts[3]) if len(parts) > 3 else 1)
            return f"OK {self.gen} {len(self.page_gen)}"
        if op == "STATS":
            return f"STATS pages={MOCK_PAGES} ever_dirty={len(self.page_gen)} gen={self.gen} agent={self.numeric_id}"
        if op in ("VERIFY_DIRTY", "VERIFY_ALL") or cmd == "VERIFY":
            bad = self.bad_page()
            if bad >= 0:
                return f"FAIL {bad}"
            checked = MOCK_PAGES if op != "VERIFY_DIRTY" else len(self.page_gen)
            return f"OK {checked} {len(self.page_gen)} {self.numeric_id}"
        # The Python guest's commands carry the agent id.
        aid = int(parts[1]) if len(parts) > 1 else self.numeric_id
        if op == "TURN1":
            self.numeric_id = aid
            self.page_gen.clear()
            self.ram_pages.clear()
            self.mut = 0
            self.touch(40.0, aid)
            self.entries = 62
            return f"OK aid={aid} entries={self.entries} rss=125.0"
        if aid != self.numeric_id:
            return f"FAIL agent_mismatch expected={self.numeric_id} got={aid}"
        if op == "MUTATE":
            n = int(parts[2]) if len(parts) > 2 else 2
            self.touch(0.5 * n, 7919 * aid + self.mut)
            self.mut += n
            self.entries += n
            return f"OK mut={self.mut} rss=125.0"
        if op == "VERIFY":
            bad = self.bad_page()
            if bad >= 0:
                return f"FAIL sha256_page:{bad}"
            return f"OK verified={self.entries} aid={aid} rss=125.0"
        if op == "DIGEST":
            return f"OK digest={self.digest()} entries={self.entries} mut={self.mut}"
        return "OK"

    # --- snapshot of the mock guest: delta pages, dirty bitmap, guest metadata ---

    def save(self, snap_dir: Path, delta_path: Path, bitmap_path: Path) -> int:
        """Write the pages in RAM to the delta file. Returns the bytes written."""
        mode = "r+b" if delta_path.exists() else "w+b"
        with delta_path.open(mode) as f:
            for idx in sorted(self.ram_pages):
                f.seek(idx * PAGE)
                f.write(self.page_bytes(self.numeric_id, idx, self.page_gen[idx]))
        bitmap = bytearray((MOCK_PAGES + 7) // 8)
        for idx in self.page_gen:
            bitmap[idx // 8] |= 1 << (idx % 8)
        bitmap_path.write_bytes(bytes(bitmap))
        meta = {
            "numeric_id": self.numeric_id, "gen": self.gen, "entries": self.entries,
            "mut": self.mut, "page_gen": {str(k): v for k, v in self.page_gen.items()},
        }
        (snap_dir / MOCK_META).write_text(json.dumps(meta), encoding="utf-8")
        written = len(self.ram_pages) * PAGE
        self.ram_pages.clear()
        return written

    @classmethod
    def load(cls, snap_dir: Path, delta_path: Path) -> "MockGuest":
        meta = json.loads((snap_dir / MOCK_META).read_text(encoding="utf-8"))
        guest = cls(int(meta["numeric_id"]), delta_path)
        guest.gen, guest.entries, guest.mut = int(meta["gen"]), int(meta["entries"]), int(meta["mut"])
        guest.page_gen = {int(k): int(v) for k, v in meta["page_gen"].items()}
        return guest


# --- Ways to park an idle VM -------------------------------------------------
#
# copack     the coordinator as it is: Diff snapshot, exit, merge into a layered
#            delta, restore through the uffd pager (or the File backend).
# fullsnap   stock Firecracker: Full snapshot of all guest memory to the
#            VM's own mem.full, exit, restore with the File backend.
# keepalive  an Ambar-style keep-alive delta: pause, Diff snapshot merged
#            into the same layered delta as CoPack, trim the clean file-backed
#            pages, and keep the Firecracker process. Wake is a resume.
# teardown   TenonAgent-style: kill the VM and drop its state. Wake forks
#            a fresh VM from the golden snapshot and runs the turn again.

STYLES = ("copack", "fullsnap", "keepalive", "teardown")


def snapshot_style(mode: str) -> str:
    for style in STYLES[1:]:
        if f"_{style}_" in mode or mode.endswith(f"_{style}"):
            return style
    return "copack"


def mode_backend(mode: str) -> str:
    """Memory backend of a scheduled mode."""
    style = snapshot_style(mode)
    if style in ("fullsnap", "keepalive"):
        return "file"
    if style == "teardown":
        return "uffd"
    return "file" if "file" in mode else "uffd"


def _fsync_path(path: Path, directory: bool = False) -> None:
    fd = os.open(str(path), os.O_RDONLY | (os.O_DIRECTORY if directory else 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load_takes_track_keyword() -> bool:
    """True when the coordinator's snapshot load has the keyword that turns
    KVM dirty-page tracking off."""
    try:
        params = inspect.signature(FCCoordinator._launch_and_load_snapshot).parameters
    except (TypeError, ValueError):
        return False
    return "track_dirty_pages" in params


class HarnessCoordinator(FCCoordinator):
    """`FCCoordinator` with a checkable mock guest, per-step timing and the
    other ways to park an idle VM (`style`, see STYLES)."""

    def __init__(
        self, cfg: CoordinatorConfig, mock_runtime: bool = False, style: str = "copack", **kwargs: Any
    ) -> None:
        if style not in STYLES:
            raise ValueError(f"unknown snapshot style {style!r}")
        if style in ("fullsnap", "keepalive"):
            # Stock behaviour: no CoPack page-cache drop after each turn.
            cfg.drop_shadow_cache = False
        super().__init__(cfg, mock_runtime=mock_runtime, **kwargs)
        self.style = style
        self._guests: dict[str, MockGuest] = {}
        self._tl = threading.local()
        self.times = mh.StepTimes()
        # The harness sets this to hear of each VM that was parked (name, process id,
        # which is 0 when the park stopped the process). It must not raise.
        self.on_parked: Callable[[str, int], None] | None = None
        self.freeze_failures = 0  # freezes that raised (the VM was resumed, rolled back or lost)
        self.cache_drop_failures = 0  # page-cache drops that failed after a whole snapshot
        self.disk_full_error: BaseException | None = None  # the first freeze that met a full disk

    # --- timing ---

    def acquire_hot(self, agent_id: str, timeout_s: float = 60.0) -> tuple[AgentRecord, float]:
        tl = self._tl
        tl.kind, tl.admit_ms, tl.step_ms = "hot", 0.0, 0.0
        rec, wake_ms = super().acquire_hot(agent_id, timeout_s)
        tl.last = {
            "kind": tl.kind, "wake_ms": wake_ms,
            "admit_wait_ms": tl.admit_ms, "step_ms": tl.step_ms,
        }
        if tl.kind != "hot":
            self.times.add("admit_wait", tl.admit_ms)
            self.times.add(tl.kind, tl.step_ms)
        return rec, wake_ms

    def last_wake(self) -> dict[str, Any]:
        """Split of this thread's last `acquire_hot`: kind is hot, fork or thaw."""
        return dict(getattr(self._tl, "last", {"kind": "hot", "wake_ms": 0.0, "admit_wait_ms": 0.0, "step_ms": 0.0}))

    def _reserve_admission(self, timeout_s: float | None) -> int:
        t0 = time.monotonic()
        try:
            return super()._reserve_admission(timeout_s)
        finally:
            self._tl.admit_ms = getattr(self._tl, "admit_ms", 0.0) + (time.monotonic() - t0) * 1000.0

    def _fork_from_golden(self, rec: AgentRecord) -> None:
        t0 = time.monotonic()
        if self.mock_runtime:
            self._guests[rec.agent_id] = MockGuest(rec.numeric_id, rec.mem_delta_path)
            super()._fork_from_golden(rec)
        elif self.style in ("fullsnap", "keepalive"):
            self._fork_shared_golden(rec)
        else:
            super()._fork_from_golden(rec)
        self._tl.kind, self._tl.step_ms = "fork", (time.monotonic() - t0) * 1000.0

    def _restore_frozen(self, rec: AgentRecord) -> None:
        t0 = time.monotonic()
        if self.style == "teardown":
            # Nothing was kept: this "thaw" is a fresh fork, and the caller redoes the turn.
            self._fork_from_golden(rec)
            self._tl.kind, self._tl.step_ms = "thaw", (time.monotonic() - t0) * 1000.0
            return
        if self.mock_runtime:
            if self.style == "keepalive":
                self._mock_vm_rss_bytes[rec.agent_id] = int((45.0 + rec.est_dirty_mb) * mh.MIB)
                self._sync_mock_cgroup()
                with self._lock:
                    self.stats.restores += 1
            else:
                self._guests[rec.agent_id] = MockGuest.load(rec.snap_dir, rec.mem_delta_path)
                super()._restore_frozen(rec)
        elif self.style == "keepalive":
            self._resume_parked(rec)
        elif self.style == "fullsnap":
            # A stock Full snapshot is the VM's own whole file with its vmstate. It
            # has no generation record, so it is loaded without the coordinator's
            # check of one.
            self._launch_and_load_snapshot(rec, self._golden_paths[rec.tier_mb][1])
            with self._lock:
                self.stats.restores += 1
        else:
            super()._restore_frozen(rec)
        self._tl.kind, self._tl.step_ms = "thaw", (time.monotonic() - t0) * 1000.0

    def _freeze_vm(self, rec: AgentRecord) -> None:
        t0 = time.monotonic()
        with self._lock:
            bytes0 = self.stats.diff_bytes_merged
        try:
            if self.mock_runtime:
                self._mock_freeze(rec)
            elif self.style == "fullsnap":
                self._freeze_full(rec)
            elif self.style == "keepalive":
                self._park_keepalive(rec)
            elif self.style == "teardown":
                with self._lock:
                    self._terminate_rec_procs_unlocked(rec)
            else:
                super()._freeze_vm(rec)
        except Exception as exc:
            # The coordinator counts a failed freeze as an error and goes on. The
            # row needs the count, and a full disk must end the run under its name.
            with self._lock:
                self.freeze_failures += 1
                if self.disk_full_error is None and mh.classify_end(exc) == "disk_full":
                    self.disk_full_error = exc
            raise
        with self._lock:
            nbytes = self.stats.diff_bytes_merged - bytes0
        # Freezes are serialised by the diff slot, so the counter delta is this freeze's.
        self.times.add_freeze((time.monotonic() - t0) * 1000.0, nbytes)
        if self.on_parked is not None:
            self.on_parked(rec.agent_id, rec.fc_pid)

    def _pick_victim_unlocked(self, emergency: bool) -> tuple[AgentRecord | None, str]:
        if self.style != "fullsnap":
            rec, action = super()._pick_victim_unlocked(emergency)
            if action == "trim" and self.style != "copack":
                # The File backend's CoPack trim step is not part of the other styles.
                action = "freeze"
            return rec, action
        # The stock snapshot is chosen as CoPack's freeze is. Its park is a
        # freeze too, but the coordinator offers it as a trim (the File
        # backend), and it tests its break-even skip for a freeze only. So the
        # skip is tested here: a VM that thinks for a short time is not parked.
        passed_over: list[AgentRecord] = []
        try:
            while True:
                rec, action = super()._pick_victim_unlocked(emergency)
                if rec is None or action != "trim":
                    return rec, action
                if not (
                    self.cfg.smart_mode and self.cfg.reaper_order != "oldest_idle" and not emergency
                    and rec.phase == AgentPhase.THINKING and rec.expected_idle_s < 0.35
                ):
                    return rec, "freeze"
                self.stats.breakeven_skips += 1
                # The next choice must not offer this VM again. The caller holds
                # the coordinator's lock, so nobody else reads the mark.
                rec.busy = True
                passed_over.append(rec)
        finally:
            for skipped in passed_over:
                skipped.busy = False

    # --- the styles on the mock runtime ---

    def _mock_freeze(self, rec: AgentRecord) -> None:
        guest = self._guests.get(rec.agent_id)
        if self.style == "keepalive":
            # The process stays; only clean pages leave. The guest keeps its state.
            if guest is not None:
                written = guest.save(rec.snap_dir, rec.mem_delta_path, rec.dirty_bm_path)
                guest.ram_pages = set(guest.page_gen)  # still resident in the live process
            else:
                written = 0
            self._mock_vm_rss_bytes[rec.agent_id] = int((8.0 + rec.est_dirty_mb) * mh.MIB)
            self._sync_mock_cgroup()
            with self._lock:
                self.stats.diffs_merged += 1
                self.stats.diff_bytes_merged += int(rec.est_dirty_mb * mh.MIB) if written else 0
            return
        self._guests.pop(rec.agent_id, None)
        if self.style == "teardown":
            self._mock_vm_rss_bytes.pop(rec.agent_id, None)
            self._sync_mock_cgroup()
            return
        if guest is not None:
            guest.save(rec.snap_dir, rec.mem_delta_path, rec.dirty_bm_path)
        if self.style == "fullsnap":
            # A Full snapshot writes all guest memory.
            self._mock_vm_rss_bytes.pop(rec.agent_id, None)
            self._sync_mock_cgroup()
            with self._lock:
                # The VM's memory is gone: so is what admission counted for it, as
                # in the coordinator's own mock freeze and at the kill of a real VM.
                self._drop_reservation_unlocked(rec)
                self.stats.diffs_merged += 1
                self.stats.diff_bytes_merged += rec.tier_mb * 1024 * 1024
            return
        super()._freeze_vm(rec)

    # --- the styles on Firecracker (need KVM) -----------------------------------

    def _fork_shared_golden(self, rec: AgentRecord) -> None:
        """Fork with the File backend straight on the shared golden file (MAP_PRIVATE)."""
        import shutil

        _g_vmstate, g_mem = self._golden_paths[rec.tier_mb]
        shutil.copy2(_g_vmstate, rec.vmstate_path)
        os.chmod(rec.vmstate_path, 0o600)
        if self.style == "keepalive":
            g_size = g_mem.stat().st_size
            with open(rec.mem_delta_path, "wb") as f:
                f.truncate(g_size)
            with open(rec.dirty_bm_path, "wb") as f:
                f.truncate(((g_size + 4095) // 4096 + 7) // 8)
        rec.mem_full_path = g_mem
        rec.has_snapshot = True
        self._launch_and_load_snapshot(rec, g_mem)
        if self.style == "fullsnap":
            # Firecracker holds the golden mapping; later freezes write the VM's own file.
            rec.mem_full_path = rec.snap_dir / "mem.full"
        with self._lock:
            self.stats.forks += 1

    def _launch_and_load_snapshot(self, rec: AgentRecord, g_mem: Path, **kwargs: Any) -> None:
        # The stock Full-snapshot baseline never takes a Diff snapshot, so it loads
        # without dirty-page tracking when the coordinator can do that.
        if self.style == "fullsnap" and load_takes_track_keyword():
            kwargs.setdefault("track_dirty_pages", False)
        super()._launch_and_load_snapshot(rec, g_mem, **kwargs)

    def _resume_or_kill(self, rec: AgentRecord) -> None:
        """After a failure on a paused VM: resume it, so that it is hot again in
        fact. If it cannot be resumed, end it and mark it ERROR. Either way no
        paused VM stays counted as hot."""
        try:
            self._fc_ok(rec.api_sock_path, "PATCH", "/vm", {"state": "Resumed"})
        except Exception:
            with self._lock:
                self._terminate_rec_procs_unlocked(rec)
                rec.state = rec.state.ERROR

    def _freeze_full(self, rec: AgentRecord) -> None:
        """Stock Full snapshot: write all guest memory to a new file, exit, commit.

        Each snapshot that ended its VM leaves one entry in `freeze_timings`,
        also when it did not commit. It has the keys of the coordinator's own
        entries (the order is kill first here too: the process ends before the
        files are synced, and a Full snapshot has no generation, so gen is 0)
        and four more, so that the write can be set against other I/O on the
        same clock (CLOCK_MONOTONIC, ns):
          snapshot_type     "Full"
          create_mono_ns    the create call was sent: Firecracker starts to write
          synced_mono_ns    the memory file and the state file were synced (0 = not reached)
          snapshot_bytes    allocated bytes of the memory file (0 = not committed)
        """
        vmstate_new = rec.snap_dir / "vmstate.new"
        mem_new = rec.snap_dir / "mem.full.new"
        mem_final = rec.snap_dir / "mem.full"
        for p in (vmstate_new, mem_new):
            p.unlink(missing_ok=True)
        self._fc_ok(rec.api_sock_path, "PATCH", "/vm", {"state": "Paused"})
        create_ns = time.monotonic_ns()
        try:
            self._fc_ok(
                rec.api_sock_path, "PUT", "/snapshot/create",
                {"snapshot_type": "Full", "snapshot_path": str(vmstate_new), "mem_file_path": str(mem_new)},
            )
        except Exception:
            for p in (vmstate_new, mem_new):
                p.unlink(missing_ok=True)
            self._resume_or_kill(rec)
            raise
        timing: dict[str, Any] = {
            "agent_id": rec.agent_id, "gen": 0, "order": "kill_first",
            "kill_mono_ns": time.monotonic_ns(), "durable_mono_ns": 0, "durable_exact": False,
            "loss_window_ms": None, "slot_bytes_at_kill": 0, "slot_bytes_at_durable": 0,
            "committed": False, "snapshot_type": "Full",
            "create_mono_ns": create_ns, "synced_mono_ns": 0, "snapshot_bytes": 0,
        }
        try:
            with self._lock:
                self._terminate_rec_procs_unlocked(rec)
                rec.state = rec.state.ERROR  # until the new snapshot is committed
            _fsync_path(mem_new)
            _fsync_path(vmstate_new)
            timing["synced_mono_ns"] = time.monotonic_ns()
            os.replace(mem_new, mem_final)
            os.replace(vmstate_new, rec.vmstate_path)
            _fsync_path(rec.snap_dir, directory=True)
            durable_ns = time.monotonic_ns()
            timing.update(
                durable_mono_ns=durable_ns, durable_exact=True, committed=True,
                loss_window_ms=(durable_ns - timing["kill_mono_ns"]) / 1e6,
                snapshot_bytes=mem_final.stat().st_blocks * 512,
            )
        finally:
            with self._lock:
                self.freeze_timings.append(timing)
        rec.mem_full_path = mem_final
        # Firecracker wrote the file through the page cache, and that cache is charged
        # to the sandbox cgroup. The pages are clean after the fsync, so drop them:
        # they would fill the cap and end the cell on an admission timeout.
        # The snapshot is whole and committed by now, so a drop that fails is
        # counted and the freeze stands.
        dropped = 1
        try:
            drop_file_page_cache(mem_final)
        except OSError:
            dropped = 0
        written = int(timing["snapshot_bytes"])
        with self._lock:
            self.cache_drop_failures += 1 - dropped
            self.stats.shadow_drops += dropped
            self.stats.diffs_merged += 1
            self.stats.diff_bytes_merged += written

    def _keepalive_merge_cmd(self, rec: AgentRecord, diff_slot: Path) -> list[str]:
        # Its own name: the coordinator may have a `_merge_cmd` with other arguments.
        cmd = [self.merge_bin, "--diff", str(diff_slot), "--target", str(rec.mem_delta_path),
               "--bitmap", str(rec.dirty_bm_path)]
        if self.io_gate is not None:
            cmd += ["--io-gate", str(self.io_gate.path)]
        return cmd

    def _park_keepalive(self, rec: AgentRecord) -> None:
        """Pause, write the dirty pages as the same layered delta, trim, keep the process."""
        import subprocess

        diff_slot = Path(self.paths.diff_ring_path)
        with self._diff_slot_lock:
            diff_slot.unlink(missing_ok=True)
            vmstate_new = rec.snap_dir / "vmstate.new"
            vmstate_new.unlink(missing_ok=True)
            self._fc_ok(rec.api_sock_path, "PATCH", "/vm", {"state": "Paused"})
            try:
                self._fc_ok(
                    rec.api_sock_path, "PUT", "/snapshot/create",
                    {"snapshot_type": "Diff", "snapshot_path": str(vmstate_new),
                     "mem_file_path": str(diff_slot)},
                )
                res = subprocess.run(self._keepalive_merge_cmd(rec, diff_slot), capture_output=True,
                                     text=True, check=False, timeout=60.0)
                if res.returncode != 0:
                    raise RuntimeError(f"merge_diff failed ({res.returncode}): {res.stderr}")
                os.replace(vmstate_new, rec.vmstate_path)
            except Exception:
                # The park failed and the caller keeps the VM as hot: make it run again.
                self._resume_or_kill(rec)
                raise
            finally:
                for p in (diff_slot, vmstate_new):
                    p.unlink(missing_ok=True)
        subprocess.run(
            [self.trim_bin, "--pid", str(rec.fc_pid), "--match", str(rec.mem_full_path)],
            capture_output=True, check=False, timeout=15.0,
        )
        try:
            info = json.loads(res.stdout.strip())
        except ValueError:
            info = {}
        with self._lock:
            self.stats.diffs_merged += 1
            self.stats.diff_bytes_merged += int(info.get("merged_bytes", 0))
            self.stats.trims += 1

    def _resume_parked(self, rec: AgentRecord) -> None:
        if rec.fc_proc is None or rec.fc_proc.poll() is not None:
            raise VMDead(f"parked VM {rec.agent_id} has no live process")
        self._fc_ok(rec.api_sock_path, "PATCH", "/vm", {"state": "Resumed"})
        from copack_agents.fc_coordinator import wait_guest_ready

        wait_guest_ready(rec.vsock_path, self.cfg.vsock_port, rec.fc_proc, timeout_s=30.0)
        with self._lock:
            self.stats.restores += 1

    def live_vm_count(self) -> int:
        """VMs with a live process, for the coordinator's admission. A parked VM
        that keeps its process keeps memory too, so it counts here. This stops
        admission from treating a host full of such VMs as empty, and from
        letting a wake in above its cap. It holds in every style: keep-alive
        parks this way, and a mode from a file can do so on any style. Where a
        park stops the process, the added count is 0. Rows use `vm_counts`,
        whose three numbers do not overlap."""
        return super().live_vm_count() + self.parked_alive_count()

    def vm_counts(self) -> dict[str, int]:
        """Three counts that do not overlap: `live_vms` are running, `frozen_vms`
        are parked with no process, `parked_alive` are parked with their process."""
        parked = self.parked_alive_count()
        return {
            "live_vms": super().live_vm_count(),
            "frozen_vms": self.frozen_vm_count() - parked,
            "parked_alive": parked,
        }

    def full_file_bytes_per_vm(self) -> int:
        """Disk space one parked VM needs when the style keeps a full memory file
        per VM (0 for the other styles)."""
        if self.style != "fullsnap":
            return 0
        return MOCK_PAGES * PAGE if self.mock_runtime else self.cfg.guest_mem_mb * 1024 * 1024

    def parked_alive_count(self) -> int:
        """Parked (FROZEN) VMs whose process is still alive: the keep-alive style,
        and a mode from a file that leaves a parked VM its process."""
        with self._lock:
            return sum(
                1 for r in self._agents.values()
                if r.state.value == "FROZEN" and (
                    (r.fc_proc is not None and r.fc_proc.poll() is None)
                    or (self.mock_runtime and self.style == "keepalive")
                )
            )

    # --- mock guest ---

    def run_guest_cmd(self, agent_id: str, cmd: str, timeout_s: float = 60.0) -> str:
        if not self.mock_runtime:
            return super().run_guest_cmd(agent_id, cmd, timeout_s)
        guest = self._guests.get(agent_id)
        if guest is None:
            raise VMDead(f"mock guest {agent_id} is not running")
        reply = guest.handle(cmd)
        # The base mock keeps the VM's resident size from TOUCH commands.
        if cmd.startswith("TOUCH "):
            super().run_guest_cmd(agent_id, cmd, timeout_s)
        elif cmd.startswith("TURN1 "):
            super().run_guest_cmd(agent_id, "TOUCH 40.0", timeout_s)
        elif cmd.startswith("MUTATE "):
            super().run_guest_cmd(agent_id, "TOUCH 4.0", timeout_s)
        return reply

    def destroy_agent(self, agent_id: str) -> None:
        self._guests.pop(agent_id, None)
        super().destroy_agent(agent_id)

class MockBaselineRunner:
    """The unscheduled baseline without Firecracker: every VM stays alive.

    It has the methods of `UnscheduledBaselineRunner` that the density ramp
    calls. It models no memory limit, so it never reports an OOM kill.
    """

    PER_VM_MB = 42.2

    def __init__(self, workload: str, memory_max_mb: int, swap_max_mb: int) -> None:
        self.workload = workload
        self.ledger: mh.IntegrityLedger | None = None
        self.cgroup = CgroupV2Controller(
            name=f"bench_base_mock_{workload}",
            memory_max_bytes=memory_max_mb * 1024 * 1024,
            swap_max_bytes=swap_max_mb * 1024 * 1024,
            mock=True,
        )
        self.times = mh.StepTimes()
        self.hooks = mh.HookCalls()  # the mode's hooks; the harness sets them
        self.shape = mh.Shape()      # the shape of the cell's VMs; the harness sets it
        self.tap_prefix = "fctap"
        self._lock = threading.Lock()
        self._guests: dict[int, MockGuest] = {}

    def _hook(self, place: str, idx: int) -> None:
        # The mock has no Firecracker process, so the hooks get process id 0.
        self.hooks.call(place, f"a{idx:04d}", 0, self.cgroup.path)

    def _rpc(self, idx: int, cmd: str) -> str:
        with self._lock:
            guest = self._guests.get(idx)
        if guest is None:
            raise VMDead(f"Parked VM a{idx:04d} exited unexpectedly")
        return guest.handle(cmd)

    def launch_and_init(self, idx: int) -> float:
        self.hooks.vm_cgroup(f"a{idx:04d}")  # before the VM exists, as before a real spawn
        t0 = time.monotonic()
        with self._lock:
            self._guests[idx] = MockGuest(idx + 1)
            self.cgroup.set_mock_usage(int(len(self._guests) * self.PER_VM_MB * mh.MIB))
        wake_ms = (time.monotonic() - t0) * 1000.0
        self.times.add("fork", wake_ms)
        touch = self.shape.touch_word()
        cmd = (f"TOUCH {self.shape.touch_mb} {touch} {10000 + idx} 0" if self.workload == "calib_c"
               else f"TURN1 {idx + 1}")
        rep = self._rpc(idx, cmd)
        mh.ledger_record(self.ledger, idx, rep, lambda c: self._rpc(idx, c))
        self._hook("turn_ended", idx)
        self._hook("parked", idx)
        return wake_ms

    def rewake_and_verify(self, idx: int, mutate: bool = True) -> float:
        with self._lock:
            alive = idx in self._guests
        if not alive:  # the check for a dead VM comes before the mode's hook
            raise VMDead(f"Parked VM a{idx:04d} exited unexpectedly")
        t0 = time.monotonic()
        self._hook("before_rewake", idx)
        cmd = "VERIFY_DIRTY" if self.workload == "calib_c" else f"VERIFY {idx + 1}"
        rep = self._rpc(idx, cmd)
        if not rep.startswith("OK"):
            raise RuntimeError(f"VERIFY failed for a{idx:04d}: {rep}")
        wake_ms = (time.monotonic() - t0) * 1000.0
        self.times.add("rewake_verify", wake_ms)
        mh.ledger_check(self.ledger, idx, rep, lambda c: self._rpc(idx, c))
        if mutate:
            touch = self.shape.touch_word()
            mcmd = f"TOUCH 4.0 {touch} {50000 + idx} 0" if self.workload == "calib_c" else f"MUTATE {idx + 1} 2"
            rep2 = self._rpc(idx, mcmd)
            mh.ledger_record(self.ledger, idx, rep2, lambda c: self._rpc(idx, c))
        self._hook("turn_ended", idx)
        self._hook("parked", idx)
        return wake_ms

    def vm_counts(self) -> dict[str, int]:
        return {"live_vms": self.count_alive(), "frozen_vms": 0, "parked_alive": 0}

    def one_vm_pid(self) -> int:
        """The mock has no VM process."""
        return 0

    def kill(self, idx: int) -> None:
        """Test hook: the VM's process is gone."""
        with self._lock:
            self._guests.pop(idx, None)

    def count_alive(self) -> int:
        with self._lock:
            return len(self._guests)

    def cleanup(self) -> None:
        with self._lock:
            self._guests.clear()
