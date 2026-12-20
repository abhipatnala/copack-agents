"""Crash-safety tests for the freeze path (merge_diff, uffd_daemon, FCCoordinator).

Rule under test: after a kill of merge_diff or of the coordinator at any point
of a freeze or merge, and after a power loss that drops every write not yet
synced, the next restore returns the last complete snapshot bit for bit, or it
refuses with an error that names the agent. Never a mix of generations, never
silent zeros.

No KVM is needed: the real uffd_daemon serves a fake guest (tests/fake_fc.py).
Build the helpers first: make bin/merge_diff bin/uffd_daemon bin/pagemap_trim
A missing binary is a failure, not a skip.

Optional environment:
  COPACK_BIN_DIR      folder with the helper binaries (default: ./bin)
  COPACK_TEST_TMPDIR  where the scratch folder is made (default: the system tmp)
  COPACK_SWEEP_OUT    write the kill-sweep and power-loss tables to this JSON file
"""
from __future__ import annotations

import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # tests/ helpers, however the file is run

from crashsafe_support import (  # noqa: E402
    BIN,
    PAGE,
    SCRATCH,
    TESTS,
    CrashFS,
    RestoreRefused,
    bits_set,
    build_shim,
    classify,
    copy_sparse,
    counts,
    image,
    lay_out_fork,
    make_coordinator,
    make_empty,
    materialize,
    page,
    punch_hole,
    reconstruct,
    require_binaries,
    restore,
    run_merge,
    short_link,
    thaw,
    write_full,
    write_gate,
    write_sparse,
)

TIER_MB = 672
AGENT = "agent_cs7"
PARTIAL_SAMPLES = 6  # random partial power losses per crash point
RESULTS: dict[str, object] = {}


def tearDownModule() -> None:
    out = os.environ.get("COPACK_SWEEP_OUT")
    if out and RESULTS:
        Path(out).write_text(json.dumps(RESULTS, indent=1) + "\n")
    SCRATCH.finish()


def vmstate_bytes(gen: int) -> bytes:
    return (f"vmstate-of-generation-{gen:04d};".encode() * 300)[:7000 + gen]


def new_snapshot(root: Path, n: int, backend: str = "uffd", **coord_kw):
    """A coordinator over root with one agent laid out as a fresh fork of a gen-1 golden."""
    gdir = root / "golden"
    gdir.mkdir(parents=True, exist_ok=True)
    golden = gdir / "mem.golden"
    vm0 = gdir / "vmstate.golden"
    if not golden.exists():
        write_full(golden, n, 1)
        vm0.write_bytes(vmstate_bytes(0))
    coord = make_coordinator(root, backend=backend, **coord_kw)
    coord.register_golden_snapshot(TIER_MB, vm0, golden)
    rec = coord.register_agent(AGENT, 7, tier_mb=TIER_MB)
    return coord, rec, golden, vm0


def reopen(root: Path, backend: str = "uffd", golden: Path | None = None, vm0: Path | None = None, **coord_kw):
    """A new coordinator over an existing folder: what a restart sees."""
    golden = golden or root / "golden" / "mem.golden"
    vm0 = vm0 or root / "golden" / "vmstate.golden"
    coord = make_coordinator(root, backend=backend, **coord_kw)
    coord.register_golden_snapshot(TIER_MB, vm0, golden)
    rec = coord.register_agent(AGENT, 7, tier_mb=TIER_MB)
    return coord, rec


def freeze(coord, rec, root: Path, n: int, gen: int, pages: list[int]) -> dict:
    """The merge step of a freeze with a synthetic diff: `pages` now hold generation `gen`."""
    diff = Path(coord.paths.diff_ring_path)
    write_sparse(diff, n, {i: page(gen, i) for i in pages})
    vm_new = rec.snap_dir / "vmstate.new"
    vm_new.write_bytes(vmstate_bytes(gen))
    try:
        return coord._merge_and_commit(rec, diff, vm_new)
    finally:
        for p in (diff, vm_new):
            if p.exists():
                p.unlink()


class AuditCases(unittest.TestCase):
    """Two cases that fail on the code before the crash-safety work."""

    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def test_t3_kill_during_64mib_merge(self) -> None:
        n = 16384  # 64 MiB
        with SCRATCH.case("t3") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            delta, bm = rec.mem_delta_path, rec.dirty_bm_path

            write_full(d / "diff_gen2", n, 2)
            rc, info2, err = run_merge(["--diff", str(d / "diff_gen2"), "--target", str(delta), "--bitmap", str(bm)])
            self.assertEqual(rc, 0, err)

            write_full(d / "diff_gen3", n, 3)
            gate = d / "io_gate.shm"
            write_gate(gate, 1)  # held gate: each 2 MiB chunk waits 40 x 2.5 ms, so the kill lands mid-merge
            p = subprocess.Popen([str(BIN / "merge_diff"), "--diff", str(d / "diff_gen3"), "--target", str(delta),
                                  "--bitmap", str(bm), "--io-gate", str(gate)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(1.0)
            p.send_signal(signal.SIGKILL)
            p.wait()
            self.assertEqual(p.returncode, -signal.SIGKILL, "the merge ended before the kill; the test proved nothing")

            coord2, rec2 = reopen(d)
            mem = restore(coord2, rec2, golden, n, d / "thaw")
            c = counts(classify(mem, n))
            print(f"RESULT t3_kill_during_merge: thaw_counts={c} gen2_merge={info2}", file=sys.stderr)
            self.assertIn(c, ({"g2": n}, {"g3": n}),
                          f"TORN snapshot served after a kill during the merge: page generations {c}")

    def test_t4_hole_behind_set_bit(self) -> None:
        n = 64
        with SCRATCH.case("t4") as d:
            snap = d / "snapshots" / AGENT
            snap.mkdir(parents=True)
            golden, delta, bm = d / "mem.golden", snap / "mem.delta", snap / "dirty.bm"
            write_full(golden, n, 1)
            make_empty(delta, n * PAGE)
            b = bytearray((n + 7) // 8)
            b[0] |= 1 << 5  # the bit says "page 5 is in mem.delta", but mem.delta has a hole there
            bm.write_bytes(bytes(b))

            t = thaw(d / "thaw", golden, delta, bm, n)
            lab = classify(t.data, n)
            print(f"RESULT t4_hole_behind_bit: served_all={t.served_all} pages_read={t.pages_read} "
                  f"page5={lab[5]} daemon_rc={t.daemon_rc} stderr={t.daemon_stderr.strip()!r}", file=sys.stderr)
            self.assertNotEqual(lab[5], "zero", "page 5 has a set bit over a hole and was served as zeros")
            self.assertFalse(t.served_all, "the restore must not complete over a hole behind a set bit")
            self.assertNotIn(t.daemon_rc, (0, None), "the pager must stop with a non-zero exit code")
            self.assertIn(AGENT, t.daemon_stderr, "the error must name the agent")
            self.assertEqual(set(lab[:5]), {"g1"}, "pages before the bad one must still be correct")


class CrashSafeFreeze(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    # ---- positive control --------------------------------------------------

    def test_two_generations_then_restore(self) -> None:
        n = 256
        with SCRATCH.case("clean") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            a, b = [3, 4, 5, 100, 200], [4, 150]
            i1 = freeze(coord, rec, d, n, 2, a)
            i2 = freeze(coord, rec, d, n, 3, b)
            self.assertEqual((i1["gen"], i2["gen"]), (1, 2))
            self.assertAlmostEqual(i1["journal_mb"], 0.0)            # nothing to overwrite: no page journaled
            self.assertAlmostEqual(i2["journal_mb"], 4096 / 2**20, places=3)  # page 4 only
            self.assertEqual(bits_set(rec.dirty_bm_path, n), sorted(set(a) | set(b)))
            self.assertFalse(Path(str(rec.mem_delta_path) + ".redo").exists())
            coord2, rec2 = reopen(d)
            mem = restore(coord2, rec2, golden, n, d / "thaw")
            self.assertEqual(mem, image(n, 1, [(2, a), (3, b)]))
            self.assertEqual(rec2.vmstate_path.read_bytes(), vmstate_bytes(3))
            self.assertEqual(rec2.snapshot_gen, 2)

    # ---- kill sweep --------------------------------------------------------

    def _kill_sweep(self, backend: str) -> None:
        n = 96
        old_pages = [1, 2, 3, 10, 11, 40, 41, 42, 90]
        new_pages = [2, 3, 4, 5, 11, 12, 50, 51, 52, 53, 90, 95]  # overwrites and new pages
        old_img = image(n, 1, [(2, old_pages)])
        new_img = image(n, 1, [(2, old_pages), (3, new_pages)])
        old_vm, new_vm = vmstate_bytes(2), vmstate_bytes(3)

        with SCRATCH.case(f"kill_sweep_{backend}") as d:
            tmpl = d / "tmpl"
            coord, rec, golden, vm0 = new_snapshot(tmpl, n, backend)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, tmpl, n, 2, old_pages)
            write_sparse(tmpl / "diff_next", n, {i: page(3, i) for i in new_pages})
            (tmpl / "vmstate.next").write_bytes(new_vm)
            run = d / "run"

            def fresh():
                if run.exists():
                    shutil.rmtree(run)
                copy_sparse(tmpl, run)
                c, r = reopen(run, backend)
                return c, r, c._merge_cmd(r, run / "diff_next", run / "vmstate.next")

            def outcome() -> str:
                c2, r2 = reopen(run, backend)
                try:
                    mem = restore(c2, r2, run / "golden" / "mem.golden", n, run / "thaw")
                except RestoreRefused as exc:
                    self.assertIn(AGENT, str(exc), "a refusal must name the agent")
                    return "refused"
                vm = r2.vmstate_path.read_bytes()
                if mem == old_img and vm == old_vm:
                    return "old"
                if mem == new_img and vm == new_vm:
                    return "new"
                return f"MIXED mem={counts(classify(mem, n))} vmstate_old={vm == old_vm} vmstate_new={vm == new_vm}"

            # Name every durability step of one merge.
            _, _, cmd = fresh()
            full = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "COPACK_FAULT_LOG": "1"})
            self.assertEqual(full.returncode, 0, full.stderr)
            steps = [ln.split(" ", 2)[2] for ln in full.stderr.splitlines() if ln.startswith("FAULTPOINT ")]
            self.assertEqual(outcome(), "new")
            commit = steps.index("rename journal (COMMIT)") + 1  # 1-based number of the commit step
            self.assertGreater(len(steps), commit)

            rows = []
            for i in range(1, len(steps) + 1):
                for torn in (False, True):
                    if torn and not steps[i - 1].startswith("pwrite"):
                        continue
                    _, _, cmd = fresh()
                    env = {**os.environ, "COPACK_FAULT_KILL_AT": str(i), "COPACK_FAULT_TORN": "1" if torn else "0"}
                    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
                    self.assertEqual(p.returncode, -signal.SIGKILL, f"step {i} ({steps[i - 1]}): {p.stderr}")
                    got = outcome()
                    # Killed before the commit rename ran: old generation. After it: new generation.
                    want = "old" if i <= commit else "new"
                    rows.append({"step": i, "name": steps[i - 1], "torn_write": torn, "outcome": got})
                    self.assertEqual(got, want, f"kill before step {i} ({steps[i - 1]}, torn={torn})")

            # A kill during recovery itself: every step of the replay, then a second recovery.
            _, _, cmd = fresh()
            subprocess.run(cmd, capture_output=True, env={**os.environ, "COPACK_FAULT_KILL_AT": str(commit + 1)})
            c2, r2 = reopen(run, backend)
            rcmd = [c2.merge_bin, "--recover", "--target", str(c2._snapshot_target(r2)),
                    "--vmstate", str(r2.vmstate_path)]
            if backend == "uffd":
                rcmd += ["--bitmap", str(r2.dirty_bm_path)]
            crashed = d / "crashed"
            copy_sparse(run, crashed)
            rlog = subprocess.run(rcmd, capture_output=True, text=True, env={**os.environ, "COPACK_FAULT_LOG": "1"})
            self.assertEqual(rlog.returncode, 0, rlog.stderr)
            rsteps = [ln.split(" ", 2)[2] for ln in rlog.stderr.splitlines() if ln.startswith("FAULTPOINT ")]
            rrows = []
            for j in range(1, len(rsteps) + 1):
                shutil.rmtree(run)
                copy_sparse(crashed, run)
                p = subprocess.run(rcmd, capture_output=True, text=True,
                                   env={**os.environ, "COPACK_FAULT_KILL_AT": str(j)})
                self.assertEqual(p.returncode, -signal.SIGKILL, p.stderr)
                got = outcome()
                rrows.append({"step": j, "name": rsteps[j - 1], "outcome": got})
                self.assertEqual(got, "new", f"kill before recovery step {j} ({rsteps[j - 1]})")

            tally: dict[str, int] = {}
            for r in rows + rrows:
                tally[r["outcome"]] = tally.get(r["outcome"], 0) + 1
            RESULTS[f"kill_sweep_{backend}"] = {
                "pages": n, "merge_steps": len(steps), "commit_step": commit,
                "kills_during_merge": len(rows), "kills_during_recovery": len(rrows),
                "outcomes": tally, "merge_rows": rows, "recovery_rows": rrows,
            }
            print(f"RESULT kill_sweep_{backend}: merge_steps={len(steps)} commit_step={commit} "
                  f"kills={len(rows)}+{len(rrows)} outcomes={tally}", file=sys.stderr)
            self.assertEqual(set(tally) - {"old", "new"}, set())

    def test_kill_sweep_uffd_backend(self) -> None:
        self._kill_sweep("uffd")

    def test_kill_sweep_file_backend(self) -> None:
        self._kill_sweep("file")

    def test_sigkill_of_coordinator_at_increasing_delays(self) -> None:
        """SIGKILL the coordinator process (alone, or with its merge_diff child) during a 16 MiB merge."""
        n = 4096  # 16 MiB: half the pages are overwritten (journal), half are new (in place)
        old_pages = list(range(0, n, 2))
        new_pages = list(range(n))
        with SCRATCH.case("coord_kill") as d:
            shared = d / "shared"
            shared.mkdir()
            golden, vm0 = shared / "mem.golden", shared / "vmstate.golden"
            write_full(golden, n, 1)
            vm0.write_bytes(vmstate_bytes(0))
            tmpl = d / "tmpl"
            coord = make_coordinator(tmpl)
            coord.register_golden_snapshot(TIER_MB, vm0, golden)
            rec = coord.register_agent(AGENT, 7, tier_mb=TIER_MB)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, tmpl, n, 2, old_pages)
            write_full(shared / "diff_next", n, 3)
            (shared / "vmstate.next").write_bytes(vmstate_bytes(3))
            old_img = image(n, 1, [(2, old_pages)])
            new_img = image(n, 1, [(3, new_pages)])
            run = d / "run"

            def start():
                if run.exists():
                    shutil.rmtree(run)
                copy_sparse(tmpl, run)
                p = subprocess.Popen(
                    [sys.executable, str(TESTS / "freeze_driver.py"), str(run), str(vm0), str(golden), AGENT,
                     str(shared / "diff_next"), str(shared / "vmstate.next")],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
                self.assertEqual(p.stdout.readline().strip(), "READY")
                return p

            def outcome() -> str:
                last = ""
                for _ in range(40):  # a merge_diff that outlived its coordinator may still hold the delta
                    c2, r2 = reopen(run, golden=golden, vm0=vm0)
                    try:
                        mem = restore(c2, r2, golden, n, run / "thaw")
                    except RestoreRefused as exc:
                        last = str(exc)
                        self.assertIn(AGENT, last, "a refusal must name the agent")
                        time.sleep(0.25)
                        continue
                    vm = r2.vmstate_path.read_bytes()
                    if mem == old_img and vm == vmstate_bytes(2):
                        return "old"
                    if mem == new_img and vm == vmstate_bytes(3):
                        return "new"
                    return f"MIXED mem={counts(classify(mem, n))}"
                return f"refused for 10 s: {last}"

            p = start()  # READY was printed: the merge starts now
            t0 = time.monotonic()
            p.wait()
            merge_s = time.monotonic() - t0
            self.assertEqual(p.returncode, 0)
            p.stdout.close()
            self.assertEqual(outcome(), "new")

            rows = []
            # Fine steps over the first 100 ms (where the commit point lies), then
            # fractions of the whole run, then kills of the coordinator alone.
            plan = [("coordinator and merge_diff", ms / 1000.0 / merge_s) for ms in range(0, 100, 10)] + \
                   [("coordinator and merge_diff", k / 4.0) for k in range(1, 5)] + \
                   [("coordinator only", f) for f in (0.02, 0.05, 0.1, 0.4, 0.7)]
            for who, frac in plan:
                p = start()
                time.sleep(merge_s * frac)
                if who == "coordinator only":
                    p.kill()  # merge_diff lives on as an orphan
                else:
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                p.stdout.close()
                got = outcome()
                rows.append({"killed": who, "delay_ms": round(merge_s * frac * 1000, 1), "outcome": got})
                self.assertIn(got, ("old", "new"), f"kill of {who} after {frac:.0%} of the merge")
            tally: dict[str, int] = {}
            for r in rows:
                tally[r["outcome"]] = tally.get(r["outcome"], 0) + 1
            RESULTS["coordinator_kill_16mib"] = {"merge_ms": round(merge_s * 1000, 1), "outcomes": tally, "rows": rows}
            print(f"RESULT coordinator_kill_16mib: merge_ms={merge_s * 1000:.0f} kills={len(rows)} "
                  f"outcomes={tally}", file=sys.stderr)

    # ---- power loss --------------------------------------------------------

    def test_power_loss_at_every_step(self) -> None:
        """Replay one merge into a model that drops every unsynced write, crash after each step."""
        n = 64
        old_pages = [1, 2, 3, 20, 21, 60]
        new_pages = [2, 3, 4, 21, 22, 40, 41, 63]
        old_img = image(n, 1, [(2, old_pages)])
        new_img = image(n, 1, [(2, old_pages), (3, new_pages)])
        old_vm, new_vm = vmstate_bytes(2), vmstate_bytes(3)
        with SCRATCH.case("power_loss") as d:
            shim = build_shim(d)
            live = d / "live"
            coord, rec, golden, vm0 = new_snapshot(live, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, live, n, 2, old_pages)
            write_sparse(live / "diff_next", n, {i: page(3, i) for i in new_pages})
            (live / "vmstate.next").write_bytes(new_vm)
            snap = rec.snap_dir
            model = CrashFS(snap)  # the state before the merge is durable

            trace = d / "trace.txt"
            cmd = coord._merge_cmd(rec, live / "diff_next", live / "vmstate.next")
            env = {**os.environ, "LD_PRELOAD": str(shim), "COPACK_SHIM_TRACE": str(trace),
                   "COPACK_SHIM_PREFIX": str(snap)}
            p = subprocess.run(cmd, capture_output=True, text=True, env=env)
            self.assertEqual(p.returncode, 0, p.stderr)
            lines = trace.read_text().splitlines()
            self.assertTrue(any(ln.startswith("W ") for ln in lines), "the shim recorded no write")

            def check(files: dict[str, bytes], label: str) -> str:
                """Restore from a crash state. Returns old, new, or refused; fails on a mix."""
                crash = d / "crash"
                if crash.exists():
                    shutil.rmtree(crash)
                materialize(files, snap, crash / "snapshots" / AGENT)
                c2, r2 = reopen(crash, golden=golden, vm0=vm0)
                try:
                    mem = restore(c2, r2, golden, n, crash / "thaw")
                except RestoreRefused as exc:
                    self.assertIn(AGENT, str(exc), "a refusal must name the agent")
                    return "refused"
                vm = r2.vmstate_path.read_bytes()
                # The offline view of the files must agree with what the pager served.
                self.assertEqual(reconstruct(golden, r2.mem_delta_path, r2.dirty_bm_path, n), mem, label)
                if mem == old_img and vm == old_vm:
                    return "old"
                if mem == new_img and vm == new_vm:
                    return "new"
                self.fail(f"{label}: MIXED generations: mem={counts(classify(mem, n))} "
                          f"vmstate_old={vm == old_vm} vmstate_new={vm == new_vm}")

            self.assertEqual(check(model.after_power_loss(), "before the merge"), "old")
            rng = random.Random(20261219)  # fixed seed: the same samples on every run
            rows = []
            names = []
            commit_durable_at = None
            for k, line in enumerate(lines, start=1):
                name = model.apply(line)
                names.append(name)
                if line[0] in "OC":
                    continue  # an open or close changes nothing on disk
                if commit_durable_at is None and name.startswith("fsync dir") and \
                        any(x.startswith("rename mem.delta.redo.tmp") for x in names):
                    commit_durable_at = k
                loss = check(model.after_power_loss(), f"power loss after step {k} ({name})")
                kill = check(model.after_kill(), f"kill after step {k} ({name})")
                # Partial power loss: some unsynced blocks and a prefix of the
                # unsynced name changes reach the disk anyway.
                committed = any(x.startswith("rename mem.delta.redo.tmp") for x in names)
                partial = []
                for s in range(PARTIAL_SAMPLES):
                    got = check(model.after_power_loss_partial(rng), f"partial power loss {s} after step {k} ({name})")
                    partial.append(got)
                    allowed = ("new",) if commit_durable_at else (("old", "new") if committed else ("old",))
                    self.assertIn(got, allowed, f"partial power loss {s} after step {k} ({name})")
                rows.append({"step": k, "name": name, "power_loss": loss, "kill": kill,
                             "partial_power_loss": counts(partial)})
                # A power loss keeps the old generation until the commit rename is synced.
                self.assertEqual(loss, "old" if commit_durable_at is None else "new",
                                 f"power loss after step {k} ({name})")
            self.assertIsNotNone(commit_durable_at)

            # The order rules of a freeze, read from the trace itself.
            def first(pred) -> int:
                return next(i for i, x in enumerate(names) if pred(x))
            data_synced = first(lambda x: x == "fsync mem.delta")
            commit_synced = commit_durable_at - 1
            bitmap_written = first(lambda x: x.startswith("pwrite dirty.bm"))
            self.assertLess(data_synced, commit_synced, "new pages must be synced before the commit")
            self.assertLess(commit_synced, bitmap_written, "the bitmap must not change before the commit is durable")
            unlink_journal = first(lambda x: x == "unlink mem.delta.redo")
            last_rename = max(i for i, x in enumerate(names) if x.startswith("rename"))
            self.assertTrue(any(x.startswith("fsync dir") for x in names[last_rename:unlink_journal]),
                            "the renames must be synced to the directory before the journal goes away")

            tally: dict[str, dict[str, int]] = {"power_loss": {}, "kill": {}, "partial_power_loss": {}}
            for r in rows:
                for key in ("power_loss", "kill"):
                    tally[key][r[key]] = tally[key].get(r[key], 0) + 1
                for out_name, c in r["partial_power_loss"].items():
                    tally["partial_power_loss"][out_name] = tally["partial_power_loss"].get(out_name, 0) + c
            RESULTS["power_loss"] = {"pages": n, "trace_steps": len(lines), "crash_points": len(rows),
                                     "commit_durable_at_step": commit_durable_at, "outcomes": tally, "rows": rows}
            print(f"RESULT power_loss: crash_points={len(rows)} outcomes={tally}", file=sys.stderr)

    # ---- Holes, pending journal, missing bitmap ----------------------------

    def test_pager_refuses_hole_pending_journal_and_missing_bitmap(self) -> None:
        n = 64
        with SCRATCH.case("d3") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5, 6, 30])
            delta, bm = rec.mem_delta_path, rec.dirty_bm_path
            ok = thaw(d / "thaw", golden, delta, bm, n, extra=["--verify-holes"])
            self.assertTrue(ok.served_all, ok.daemon_stderr)
            self.assertEqual(ok.data, image(n, 1, [(2, [5, 6, 30])]))

            punch_hole(delta, 6 * PAGE, PAGE)  # damage: page 6 has a set bit and no data
            # The generation record still matches, so only the pager can catch this.
            coord2, rec2 = reopen(d)
            coord2._prepare_restore(rec2)

            up_front = thaw(d / "thaw", golden, delta, bm, n, extra=["--verify-holes"])
            self.assertEqual((up_front.daemon_rc, up_front.pages_read), (3, 0), up_front.daemon_stderr)
            self.assertIn("page 6", up_front.daemon_stderr)
            self.assertIn(AGENT, up_front.daemon_stderr)

            at_fault = thaw(d / "thaw", golden, delta, bm, n)
            self.assertEqual(at_fault.daemon_rc, 3, at_fault.daemon_stderr)
            self.assertFalse(at_fault.served_all)
            self.assertEqual(at_fault.pages_read, 6, "pages 0-5 are served, page 6 never is")
            self.assertEqual(at_fault.stats.get("error"), "hole_behind_bit")
            self.assertIn(AGENT, at_fault.daemon_stderr)

            # The first restore after a recovery or an adoption always walks the delta.
            rec2.needs_verify = True
            with self.assertRaises(RestoreRefused) as cm:
                restore(coord2, rec2, golden, n, d / "thaw")
            self.assertIn("page 6", str(cm.exception))

        with SCRATCH.case("d3_journal") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5])
            Path(str(rec.mem_delta_path) + ".redo").write_bytes(b"not a journal")
            t = thaw(d / "thaw", golden, rec.mem_delta_path, rec.dirty_bm_path, n)
            self.assertEqual((t.daemon_rc, t.pages_read), (3, 0), t.daemon_stderr)
            self.assertIn("unfinished merge journal", t.daemon_stderr)
            # The coordinator refuses too, and names the agent: the journal is corrupt.
            coord2, rec2 = reopen(d)
            with self.assertRaises(RestoreRefused) as cm:
                restore(coord2, rec2, golden, n, d / "thaw")
            self.assertIn(AGENT, str(cm.exception))
            Path(str(rec.mem_delta_path) + ".redo").unlink()

            rec.dirty_bm_path.rename(rec.dirty_bm_path.with_suffix(".away"))
            t = thaw(d / "thaw", golden, rec.mem_delta_path, rec.dirty_bm_path, n)
            self.assertEqual((t.daemon_rc, t.pages_read), (3, 0), t.daemon_stderr)
            self.assertIn("bitmap", t.daemon_stderr)

    def test_restore_refuses_bitmap_or_vmstate_of_another_generation(self) -> None:
        n = 64
        with SCRATCH.case("mixed_files") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5])
            bm_gen1 = rec.dirty_bm_path.read_bytes()
            vm_gen1 = rec.vmstate_path.read_bytes()
            freeze(coord, rec, d, n, 3, [5, 9])
            for path, stale in ((rec.dirty_bm_path, bm_gen1), (rec.vmstate_path, vm_gen1)):
                good = path.read_bytes()
                path.write_bytes(stale)
                coord2, rec2 = reopen(d)
                with self.assertRaises(RestoreRefused) as cm:
                    restore(coord2, rec2, golden, n, d / "thaw")
                self.assertIn(AGENT, str(cm.exception))
                self.assertIn("generation 2", str(cm.exception))
                path.write_bytes(good)
            coord2, rec2 = reopen(d)
            self.assertEqual(restore(coord2, rec2, golden, n, d / "thaw"), image(n, 1, [(2, [5]), (3, [5, 9])]))

    # ---- A failed merge keeps the agent ------------------------------------

    def test_failed_merge_rolls_back_and_agent_stays_restorable(self) -> None:
        from copack_agents.fc_coordinator import FreezeRolledBackError, VMState

        n = 64
        with SCRATCH.case("d6") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5, 6])
            good_bin = coord.merge_bin
            bad = d / "failing_merge.sh"
            bad.write_text(f'#!/bin/sh\nstat -c %a "{coord.paths.diff_ring_path}" >> "{d}/slot_modes"\n'
                           'echo "disk on fire" >&2\nexit 1\n')
            bad.chmod(0o755)

            # Drive the real _freeze_vm: only the Firecracker API calls are replaced.
            coord.mock_runtime = False
            diff = Path(coord.paths.diff_ring_path)

            def fake_fc_api(api_sock, method, path, body):
                if path == "/snapshot/create":
                    write_sparse(Path(body["mem_file_path"]), n, {i: page(3, i) for i in (6, 7)})
                    os.chmod(body["mem_file_path"], 0o644)  # a loose mode, as a VMM might leave it
                    Path(body["snapshot_path"]).write_bytes(vmstate_bytes(3))
                return ""

            coord._fc_ok = fake_fc_api
            rec.state = VMState.HOT
            coord.merge_bin = str(bad)
            with self.assertRaises(FreezeRolledBackError) as cm:
                coord._freeze_vm(rec)
            self.assertIn(AGENT, str(cm.exception))
            self.assertIn("generation 1", str(cm.exception))
            self.assertIn("disk on fire", str(cm.exception))
            self.assertEqual(rec.state, VMState.FROZEN, "the agent must stay restorable, not ERROR")
            self.assertEqual((rec.rollbacks, coord.stats.freeze_rollbacks, coord.stats.merge_retries), (1, 1, 1))
            self.assertEqual((d / "slot_modes").read_text().split(), ["600", "600"], "diff slot must be owner-only")
            self.assertFalse(diff.exists())
            mem = restore(coord, rec, golden, n, d / "thaw")
            self.assertEqual(mem, image(n, 1, [(2, [5, 6])]), "the last good snapshot, bit for bit")
            self.assertEqual(rec.vmstate_path.read_bytes(), vmstate_bytes(2))

            # The next wake goes through the restore path and reaches the launch.
            launched = []
            coord._launch_and_load_snapshot = lambda r, g: launched.append(r.agent_id)
            got, _ = coord.acquire_hot(AGENT, timeout_s=5.0)
            self.assertEqual((launched, got.state), ([AGENT], VMState.HOT))
            coord.release_after_turn(AGENT)

            # With a working merge the same freeze succeeds and logs its counters.
            coord.merge_bin = good_bin
            coord._freeze_vm(rec)
            self.assertEqual(rec.snapshot_gen, 2)
            self.assertIn("merge_skipped_clean_mb", coord.summary())
            self.assertEqual(coord.stats.merge_journal_bytes, PAGE)  # page 6 was overwritten
            self.assertEqual(restore(coord, rec, golden, n, d / "thaw"), image(n, 1, [(2, [5, 6]), (3, [6, 7])]))

            # A snapshot that cannot be recovered: the wake refuses and names the agent.
            rec.state = VMState.ERROR
            rec.dirty_bm_path.write_bytes(b"\xff" * len(rec.dirty_bm_path.read_bytes()))
            with self.assertRaises(RuntimeError) as cm2:
                coord.acquire_hot(AGENT, timeout_s=5.0)
            self.assertIn(AGENT, str(cm2.exception))
            self.assertFalse(rec.busy)

    # ---- A cold fork never truncates ---------------------------------------

    def test_cold_fork_after_restart_adopts_or_sets_aside_never_truncates(self) -> None:
        from copack_agents.fc_coordinator import SnapshotIntegrityError, VMState

        n = 64
        with SCRATCH.case("d5") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5, 6])
            want = image(n, 1, [(2, [5, 6])])
            delta_before = rec.mem_delta_path.read_bytes()

            def restarted(policy: str):
                c, r = reopen(d, existing_snapshot_policy=policy)
                c.mock_runtime = False
                launched = []
                c._launch_and_load_snapshot = lambda rr, g: launched.append(rr.agent_id)
                self.assertEqual(r.state, VMState.COLD)
                return c, r, launched

            # refuse: error names the agent, nothing changes
            c, r, launched = restarted("refuse")
            with self.assertRaises(SnapshotIntegrityError) as cm:
                c.acquire_hot(AGENT, timeout_s=5.0)
            self.assertIn(AGENT, str(cm.exception))
            self.assertEqual(r.mem_delta_path.read_bytes(), delta_before)

            # adopt (default): the wake restores the committed snapshot
            c, r, launched = restarted("adopt")
            c.acquire_hot(AGENT, timeout_s=5.0)
            self.assertEqual((launched, c.stats.snapshots_adopted, c.stats.forks), ([AGENT], 1, 0))
            self.assertEqual(r.mem_delta_path.read_bytes(), delta_before)
            self.assertEqual(restore(c, r, golden, n, d / "thaw"), want)

            # an explicit destroy gives the snapshot up: the next fork is fresh
            c.destroy_agent(AGENT)
            c.acquire_hot(AGENT, timeout_s=5.0)
            self.assertEqual(c.stats.forks, 1)
            self.assertEqual(bits_set(r.dirty_bm_path, n), [])
            self.assertEqual(restore(c, r, golden, n, d / "thaw"), image(n, 1, []))

        with SCRATCH.case("d5_aside") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5, 6])
            delta_before = rec.mem_delta_path.read_bytes()
            c, r = reopen(d, existing_snapshot_policy="set_aside")
            c.mock_runtime = False
            c._launch_and_load_snapshot = lambda rr, g: None
            c.acquire_hot(AGENT, timeout_s=5.0)
            stale = [p for p in r.snap_dir.iterdir() if p.name.startswith("stale-")]
            self.assertEqual(len(stale), 1)
            self.assertEqual((stale[0] / "mem.delta").read_bytes(), delta_before, "the old delta is kept whole")
            self.assertEqual((c.stats.snapshots_set_aside, c.stats.forks), (1, 1))
            self.assertEqual(bits_set(r.dirty_bm_path, n), [])

            # A golden image rebuilt in place: the old snapshot is not adopted over it.
            c.release_after_turn(AGENT)
            freeze(c, r, d, n, 4, [9])
            write_full(golden, n, 1)  # same bytes, new mtime: a rebuilt golden
            c2, r2 = reopen(d)
            c2.mock_runtime = False
            c2._launch_and_load_snapshot = lambda rr, g: None
            c2.acquire_hot(AGENT, timeout_s=5.0)
            self.assertEqual((c2.stats.snapshots_adopted, c2.stats.snapshots_set_aside, c2.stats.forks), (0, 1, 1))

    # ---- Faults of the pager --------------------------------------------------

    def test_stale_io_gate_does_not_stall_the_merge(self) -> None:
        n = 512  # 2 MiB: one chunk
        with SCRATCH.case("d9") as d:
            write_full(d / "diff", n, 2)  # one extent, one 2 MiB chunk: at most 40 yields of 2.5 ms
            res = {}
            now = time.monotonic_ns()
            for label, last_ns in (("fresh", now), ("stale", max(1, now - 300 * 10**9)), ("unknown", 0)):
                make_empty(d / f"delta.{label}", n * PAGE)
                make_empty(d / f"bm.{label}", (n + 7) // 8)
                gate = d / f"gate.{label}"
                write_gate(gate, 1, last_ns)
                rc, info, err = run_merge(["--diff", str(d / "diff"), "--target", str(d / f"delta.{label}"),
                                           "--bitmap", str(d / f"bm.{label}"), "--io-gate", str(gate)])
                self.assertEqual(rc, 0, err)
                res[label] = info["io_gate_yields"]
            self.assertEqual(res["stale"], 0, "a holder that entered 300 s ago is gone: do not wait for it")
            self.assertGreater(res["fresh"], 0, "a live holder must still be yielded to")
            self.assertGreater(res["unknown"], 0, "no timestamp: same rule as the Python gate, keep yielding")

    def test_pager_read_error_and_uffd_error_exit_nonzero(self) -> None:
        n = 64
        with SCRATCH.case("d11_d12") as d:
            shim = build_shim(d)
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5])
            delta, bm = rec.mem_delta_path, rec.dirty_bm_path

            # Every read of the delta fails with EIO. Page 5 is the first delta page.
            t = thaw(d / "thaw", golden, delta, bm, n,
                     env={"LD_PRELOAD": str(shim), "COPACK_SHIM_EIO_PATH": str(delta)})
            self.assertEqual(t.daemon_rc, 4, t.daemon_stderr)
            self.assertEqual(t.pages_read, 5)
            self.assertEqual(t.stats.get("error"), "read_error")
            self.assertIn(AGENT, t.daemon_stderr)

            # A userfaultfd that poll() reports as POLLERR.
            t = thaw(d / "thaw", golden, delta, bm, n, fake_fc_args=["--blocking"])
            self.assertEqual(t.daemon_rc, 5, t.daemon_stderr)
            self.assertEqual(t.stats.get("error"), "uffd_poll_error")

            # The coordinator turns a dead pager into an error that names the agent.
            class Dead:
                returncode = 4

                def poll(self):
                    return 4

            rec.uffd_proc = Dead()
            (rec.snap_dir / "uffd.stderr").write_text("uffd_daemon: FATAL: read error at page 5 (delta)\n")
            self.assertIn("exit code 4", coord._pager_failure(rec))
            rec.uffd_proc = None


def recover_cmd(coord, rec) -> list[str]:
    cmd = [coord.merge_bin, "--recover", "--target", str(coord._snapshot_target(rec)),
           "--vmstate", str(rec.vmstate_path)]
    if coord.cfg.backend == "uffd":
        cmd += ["--bitmap", str(rec.dirty_bm_path)]
    return cmd


def fault_steps(cmd: list[str]) -> list[str]:
    """Run a merge to its end and return the names of its durability steps."""
    full = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "COPACK_FAULT_LOG": "1"})
    if full.returncode != 0:
        raise AssertionError(f"merge failed: {full.stderr}")
    return [ln.split(" ", 2)[2] for ln in full.stderr.splitlines() if ln.startswith("FAULTPOINT ")]


class _Chain:
    """One agent folder, its power-loss model, and a restore check for any state of the model.

    The model starts from a cold fork that nobody synced: every file of the
    fork is an unsynced name and unsynced blocks. Freezes then run one after
    the other on the same model, so what one freeze leaves unsynced (for
    example the unlink of its journal) is still pending in the next.
    """

    N = 64

    def __init__(self, case: unittest.TestCase, d: Path, backend: str, reflinked: tuple[str, ...] = ()) -> None:
        self.case, self.d, self.backend, self.n = case, d, backend, self.N
        self.shim = build_shim(d)
        self.live = d / "live"
        self.coord, self.rec, self.golden, self.vm0 = new_snapshot(self.live, self.n, backend)
        lay_out_fork(self.coord, self.rec, self.vm0, self.golden)
        self.snap = self.rec.snap_dir
        self.target = self.coord._snapshot_target(self.rec).name
        self.model = CrashFS(self.snap, durable=False, reflinked=reflinked)
        self.layers: list[tuple[int, list[int]]] = []
        self.imgs = {"g0": (image(self.n, 1, []), vmstate_bytes(0))}
        self.rng = random.Random(20261219)  # fixed seed: the same samples on every run
        self.gen = 0
        self.report: dict[str, dict] = {}

    def next_freeze(self, pages: list[int]) -> list[str]:
        """Lay out the inputs of the next freeze and return its merge command."""
        self.gen += 1
        g = self.gen
        self.layers.append((g + 1, pages))  # golden pages carry label 1, generation g carries g + 1
        self.imgs[f"g{g}"] = (image(self.n, 1, list(self.layers)), vmstate_bytes(g))
        write_sparse(self.live / f"diff_{g}", self.n, {i: page(g + 1, i) for i in pages})
        (self.live / f"vmstate.{g}").write_bytes(vmstate_bytes(g))
        return self.coord._merge_cmd(self.rec, self.live / f"diff_{g}", self.live / f"vmstate.{g}")

    def commit_step(self) -> int:
        """1-based number of the commit rename among the fault points of the newest freeze."""
        probe = self.d / "probe"
        copy_sparse(self.live, probe)
        try:
            c, r = reopen(probe, self.backend)
            g = self.gen
            steps = fault_steps(c._merge_cmd(r, probe / f"diff_{g}", probe / f"vmstate.{g}"))
        finally:
            shutil.rmtree(probe)
        return steps.index("rename journal (COMMIT)") + 1

    def check(self, files: dict[str, bytes]) -> str:
        """What a new coordinator gets when it restores from this state of the disk."""
        crash = self.d / "crash"
        if crash.exists():
            shutil.rmtree(crash)
        materialize(files, self.snap, crash / "snapshots" / AGENT)
        c2, r2 = reopen(crash, self.backend, golden=self.golden, vm0=self.vm0)
        r2.needs_verify = True  # as after an adoption: the pager walks every set bit first
        try:
            mem = restore(c2, r2, self.golden, self.n, crash / "thaw")
        except RestoreRefused as exc:
            return "refused" if AGENT in str(exc) else f"refused WITHOUT the agent's name: {exc}"
        vm = r2.vmstate_path.read_bytes()
        for label, (m, v) in self.imgs.items():
            if mem == m and vm == v:
                return label
        return (f"MIXED mem={counts(classify(mem, self.n))} "
                f"vmstate={[label for label, (m, v) in self.imgs.items() if vm == v]}")

    def phase(self, name: str, cmd: list[str], old: str, new: str, extra_env: dict | None = None,
              expect_rc: int = 0, committed_before: bool = False, skip=None, samples: int = 4) -> dict:
        """Trace one command, then crash the model after each of its steps.

        Allowed after a crash: before the commit rename, the old generation
        (or a refusal, when the old generation is the unsynced fork); after
        the rename is synced, the new generation only; in between, either.
        `skip(model, line, committed)` drops trace lines, for negative controls.
        """
        trace = self.d / f"trace_{name}.txt"
        env = {**os.environ, "LD_PRELOAD": str(self.shim), "COPACK_SHIM_TRACE": str(trace),
               "COPACK_SHIM_PREFIX": str(self.snap), **(extra_env or {})}
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        self.case.assertEqual(p.returncode, expect_rc, p.stderr)
        lines = trace.read_text().splitlines()
        committed = durable = committed_before
        before = {old, "refused"} if old == "g0" else {old}
        bad: list[tuple] = []
        tally: dict[str, dict[str, int]] = {}
        steps: list[str] = []
        points = 0
        for k, line in enumerate(lines, start=1):
            if skip is not None and skip(self.model, line, committed):
                continue
            step = self.model.apply(line)
            steps.append(step)
            if line[0] in "OC":
                continue  # an open or a close changes nothing on disk
            points += 1
            if step.startswith(f"rename {self.target}.redo.tmp"):
                committed = True
            elif committed and step.startswith("fsync dir"):
                durable = True
            loose = {new} if durable else (before | {new} if committed else before)
            states = [("strict", self.model.after_power_loss(), {new} if durable else before),
                      ("kill", self.model.after_kill(), {new} if committed else before),
                      ("names_all_data_none", self.model.after_power_loss_partial(self.rng, "all", "none"), loose),
                      ("names_none_data_all", self.model.after_power_loss_partial(self.rng, "none", "all"), loose)]
            states += [("random", self.model.after_power_loss_partial(self.rng), loose) for _ in range(samples)]
            for kind, files, allowed in states:
                got = self.check(files)
                key = got.split(" ")[0]
                tally.setdefault(kind, {})
                tally[kind][key] = tally[kind].get(key, 0) + 1
                if got not in allowed:
                    bad.append((k, step, kind, got))
        res = {"trace_steps": len(lines), "crash_points": points,
               "states": sum(sum(v.values()) for v in tally.values()), "outcomes": tally,
               "not_allowed": len(bad), "first_not_allowed": [list(b) for b in bad[:5]], "steps": steps}
        self.report[name] = res
        self.bad = bad
        print(f"RESULT power_loss_chain {self.backend} {name}: crash_points={points} states={res['states']} "
              f"outcomes={tally} not_allowed={len(bad)}", file=sys.stderr)
        return res


class PowerLossChain(unittest.TestCase):
    """Power loss at every step of a chain of freezes, both backends."""

    P1 = [2, 3, 4, 21, 22, 40, 41, 63]   # first freeze of the VM: generation 0 -> 1
    P2 = [1, 4, 5, 22, 41, 50, 63]       # second freeze, right after the first
    P3 = [0, 5, 22, 60, 62]              # third freeze: killed in its apply step, then recovered

    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    def _chain(self, backend: str) -> None:
        with SCRATCH.case(f"power_chain_{backend}") as d:
            ch = _Chain(self, d, backend)
            results = [ch.phase("1_first_freeze_of_an_unsynced_fork", ch.next_freeze(self.P1), "g0", "g1")]
            self.assertEqual(ch.bad, [], "first freeze")
            results.append(ch.phase("2_second_freeze_right_after", ch.next_freeze(self.P2), "g1", "g2"))
            self.assertEqual(ch.bad, [], "second freeze")
            cmd3 = ch.next_freeze(self.P3)
            kill_at = ch.commit_step() + 3  # commit synced, one journal page applied, then SIGKILL
            results.append(ch.phase("3_third_freeze_killed_in_its_apply_step", cmd3, "g2", "g3",
                                    {"COPACK_FAULT_KILL_AT": str(kill_at)}, expect_rc=-signal.SIGKILL))
            self.assertEqual(ch.bad, [], "third freeze, killed")
            results.append(ch.phase("4_power_loss_during_recovery", recover_cmd(ch.coord, ch.rec), "g3", "g3",
                                    committed_before=True))
            self.assertEqual(ch.bad, [], "recovery")
            self.assertGreater(results[3]["crash_points"], 3, "the recovery must have had work to do")
            if backend == "file":
                # Read from the trace: the base image is synced before the commit.
                steps = results[0]["steps"]
                self.assertLess(steps.index("fsync mem.full"),
                                next(i for i, s in enumerate(steps) if s.startswith("rename mem.full.redo.tmp")))
            RESULTS[f"power_loss_chain_{backend}"] = {
                k: {x: v[x] for x in ("trace_steps", "crash_points", "states", "outcomes", "not_allowed")}
                for k, v in ch.report.items()}

    def test_power_loss_chain_uffd_backend(self) -> None:
        self._chain("uffd")

    def test_power_loss_chain_file_backend(self) -> None:
        self._chain("file")

    def test_power_loss_first_freeze_file_backend_reflinked_fork(self) -> None:
        """The fork's mem.full as a reflink clone: whole or empty after a power loss, never partly written.
        This is the model's rule for a clone. No file system with reflinks was used."""
        with SCRATCH.case("power_reflink") as d:
            ch = _Chain(self, d, "file", reflinked=("mem.full",))
            res = ch.phase("1_first_freeze_of_a_reflinked_fork", ch.next_freeze(self.P1), "g0", "g1", samples=8)
            self.assertEqual(ch.bad, [])
            RESULTS["power_loss_reflink_file"] = {x: res[x] for x in ("crash_points", "states", "outcomes",
                                                                      "not_allowed")}

    def test_power_loss_model_shows_the_old_defects(self) -> None:
        """Negative controls: take the sync of the target before the commit out of the trace.

        File backend: the model must then show the defect, a restore
        that serves zeros where golden pages belong. UFFD backend: the model
        must show a state that is not allowed, and every such state must be a
        refusal (the pager finds the hole behind the set bit), never a mix.
        """
        def drop_target_sync(target: str):
            def skip(model, line: str, committed: bool) -> bool:
                if committed or not line.startswith("S "):
                    return False
                ino = model.fds.get(int(line.split()[1]))
                return not isinstance(ino, tuple) and model._name(ino) == target
            return skip

        with SCRATCH.case("power_control_file") as d:
            ch = _Chain(self, d, "file")
            res = ch.phase("control_no_base_sync", ch.next_freeze(self.P1), "g0", "g1",
                           skip=drop_target_sync("mem.full"))
            zeros = [b for b in ch.bad if b[3].startswith("MIXED") and "'zero'" in b[3]]
            self.assertTrue(zeros, "the model did not show zeros in place of golden pages")
            RESULTS["power_loss_control_file"] = {"not_allowed": res["not_allowed"], "mixed_with_zeros": len(zeros),
                                                  "outcomes": res["outcomes"], "first": list(zeros[0])}
        with SCRATCH.case("power_control_uffd") as d:
            ch = _Chain(self, d, "uffd")
            res = ch.phase("control_no_data_sync", ch.next_freeze(self.P1), "g0", "g1",
                           skip=drop_target_sync("mem.delta"))
            self.assertTrue(ch.bad, "the model did not notice the missing data sync")
            self.assertEqual({b[3] for b in ch.bad}, {"refused"}, "without the data sync the pager must refuse")
            RESULTS["power_loss_control_uffd"] = {"not_allowed": res["not_allowed"], "outcomes": res["outcomes"]}


class ReviewFixes(unittest.TestCase):
    """More cases of the freeze and the restore, and of the first request to a new VM."""

    @classmethod
    def setUpClass(cls) -> None:
        require_binaries("merge_diff", "uffd_daemon", "pagemap_trim")

    # ---- File backend, a target that lost pages -----------------------------

    def test_file_recovery_refuses_a_short_target(self) -> None:
        n = 64
        with SCRATCH.case("m1_short") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n, "file")
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5, 6])
            write_sparse(d / "diff_next", n, {i: page(3, i) for i in (6, 7, 40)})
            (d / "vmstate.next").write_bytes(vmstate_bytes(3))
            cmd = coord._merge_cmd(rec, d / "diff_next", d / "vmstate.next")
            commit = fault_steps(coord._merge_cmd(rec, d / "diff_next", d / "vmstate.next")).index(
                "rename journal (COMMIT)") + 1
            # fault_steps ran that merge to its end. Merge the same pages again, from
            # generation 2, and stop after the commit: the journal is durable, nothing is applied.
            write_sparse(d / "diff_next", n, {i: page(4, i) for i in (6, 7, 40)})
            (d / "vmstate.next").write_bytes(vmstate_bytes(4))
            p = subprocess.run(cmd, capture_output=True, env={**os.environ, "COPACK_FAULT_KILL_AT": str(commit + 2)})
            self.assertEqual(p.returncode, -signal.SIGKILL)
            os.truncate(rec.mem_full_path, n * PAGE // 2)  # the second half of guest memory is gone
            c2, r2 = reopen(d, "file")
            with self.assertRaises(RestoreRefused) as cm:
                mem = restore(c2, r2, golden, n, d / "thaw")
                self.fail(f"a restore served a padded target: {counts(classify(mem, n))}")
            self.assertIn(AGENT, str(cm.exception))
            self.assertIn("shorter", str(cm.exception))
            # A merge refuses it too, and changes nothing.
            os.unlink(str(rec.mem_full_path) + ".redo")
            rc, _, err = run_merge(["--diff", str(d / "diff_next"), "--target", str(rec.mem_full_path)])
            self.assertEqual(rc, 3, err)
            self.assertEqual(rec.mem_full_path.stat().st_size, n * PAGE // 2)

    # ---- The defaults keep the old behaviour --------------------------------

    def test_default_cold_fork_over_an_older_snapshot_forks_fresh(self) -> None:
        n = 64
        with SCRATCH.case("m2_default") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5, 6, 30])
            delta_before = rec.mem_delta_path.read_bytes()
            c2, r2 = reopen(d)  # a second run: default arguments, same folders, same agent id
            self.assertEqual(c2.existing_snapshot_policy, "set_aside")
            c2.mock_runtime = False
            c2._launch_and_load_snapshot = lambda rr, g: None
            c2.acquire_hot(AGENT, timeout_s=5.0)
            self.assertEqual((c2.stats.forks, c2.stats.snapshots_adopted, c2.stats.restores), (1, 0, 0),
                             "a default coordinator must fork fresh from golden, not adopt an older snapshot")
            self.assertEqual(bits_set(r2.dirty_bm_path, n), [])
            self.assertEqual(restore(c2, r2, golden, n, d / "thaw"), image(n, 1, []))
            stale = [p for p in r2.snap_dir.iterdir() if p.name.startswith("stale-")]
            self.assertEqual(len(stale), 1)
            self.assertEqual((stale[0] / "mem.delta").read_bytes(), delta_before, "nothing is truncated")

    # ---- A journal of another generation ------------------------------------

    def test_journal_of_another_generation_is_refused(self) -> None:
        n = 96
        a, b, c3 = [1, 2, 3, 10], [2, 20, 21, 60], [20, 21, 30]
        with SCRATCH.case("s1_stale_journal") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, a)                                  # generation 1
            write_sparse(d / "diff_b", n, {i: page(3, i) for i in b})
            (d / "vmstate.b").write_bytes(vmstate_bytes(3))
            probe = d / "probe"
            probe.mkdir()
            copy_sparse(d / "snapshots", probe / "snapshots")
            copy_sparse(d / "golden", probe / "golden")
            pc, pr = reopen(probe)
            commit = fault_steps(pc._merge_cmd(pr, d / "diff_b", d / "vmstate.b")).index("rename journal (COMMIT)") + 1
            p = subprocess.run(coord._merge_cmd(rec, d / "diff_b", d / "vmstate.b"), capture_output=True,
                               env={**os.environ, "COPACK_FAULT_KILL_AT": str(commit + 2)})
            self.assertEqual(p.returncode, -signal.SIGKILL)
            redo = Path(str(rec.mem_delta_path) + ".redo")
            saved = redo.read_bytes()                                       # the journal of generation 2
            c2, r2 = reopen(d)
            gen2 = image(n, 1, [(2, a), (3, b)])
            self.assertEqual(restore(c2, r2, golden, n, d / "thaw"), gen2)  # rolls generation 2 forward
            freeze(c2, r2, d, n, 4, c3)                                     # generation 3, complete
            gen3 = image(n, 1, [(2, a), (3, b), (4, c3)])
            c3_, r3 = reopen(d)
            self.assertEqual(restore(c3_, r3, golden, n, d / "thaw"), gen3)

            redo.write_bytes(saved)  # the old journal is back, as from a restored copy of the folder
            c4, r4 = reopen(d)
            with self.assertRaises(RestoreRefused) as cm:
                mem = restore(c4, r4, golden, n, d / "thaw")
                self.fail(f"the old journal was replayed over generation 3: {counts(classify(mem, n))}")
            self.assertIn(AGENT, str(cm.exception))
            self.assertIn("commits generation 2 but the snapshot is at generation 3", str(cm.exception))
            # The refusal changed nothing: without the stray journal, generation 3 is whole.
            redo.unlink()
            c5, r5 = reopen(d)
            self.assertEqual(restore(c5, r5, golden, n, d / "thaw"), gen3)
            self.assertEqual(r5.vmstate_path.read_bytes(), vmstate_bytes(4))

    # ---- The truth about a merge --------------------------------------------

    def test_merge_that_finished_without_exit_0_counts_and_is_not_repeated(self) -> None:
        n = 64
        with SCRATCH.case("s2_truth") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5, 6])
            wrapper = d / "merge_then_fail.sh"
            wrapper.write_text(f'#!/bin/sh\necho run >> "{d}/merge_runs"\n"{coord.merge_bin}" "$@"\n'
                               'echo "killed after the journal was unlinked" >&2\nexit 137\n')
            wrapper.chmod(0o755)
            coord.merge_bin = str(wrapper)
            info = freeze(coord, rec, d, n, 3, [6, 7])  # the earlier code raised FreezeRolledBackError here
            self.assertEqual(info.get("gen"), 2)
            self.assertEqual(info.get("recovered"), "completed")
            self.assertEqual(info.get("merged_bytes"), 2 * PAGE)
            self.assertEqual((d / "merge_runs").read_text().split(), ["run"], "the diff must be merged once")
            self.assertEqual((coord.stats.merge_retries, coord.stats.freeze_rollbacks), (0, 0))
            self.assertEqual(json.loads(Path(str(rec.mem_delta_path) + ".gen").read_text())["gen"], 2)
            c2, r2 = reopen(d)
            self.assertEqual(restore(c2, r2, golden, n, d / "thaw"), image(n, 1, [(2, [5, 6]), (3, [6, 7])]))

    def test_overlap_merge_under_a_live_gate_stays_clear_of_the_timeout(self) -> None:
        """64 MiB of overwritten pages under a gate that a live holder never frees, scaled to the
        517 MiB diffs of the uffd micro-benchmark and held against the 60 s merge timeout."""
        n = 16384
        micro_mib, timeout_s = 517.0, 60.0
        with SCRATCH.case("c2_gate") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            self.assertEqual(coord.merge_timeout_s, timeout_s)
            write_full(d / "diff_a", n, 2)
            (d / "vm_a").write_bytes(vmstate_bytes(1))
            p = subprocess.run(coord._merge_cmd(rec, d / "diff_a", d / "vm_a"), capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            write_full(d / "diff_b", n, 3)  # every page overwrites one of generation 1
            (d / "vm_b").write_bytes(vmstate_bytes(2))
            gate = d / "gate.held"
            write_gate(gate, 1, time.monotonic_ns())  # a live holder: the stamp is fresh
            t0 = time.monotonic()
            p = subprocess.run(coord._merge_cmd(rec, d / "diff_b", d / "vm_b") + ["--io-gate", str(gate)],
                               capture_output=True, text=True)
            wall_s = time.monotonic() - t0
            self.assertEqual(p.returncode, 0, p.stderr)
            info = json.loads(p.stdout.strip().splitlines()[-1])
            self.assertEqual(info["journal_mb"], 64.0)
            chunks = 64 // 2
            scaled_s = wall_s * micro_mib / 64.0
            RESULTS["gate_overlap_64mib"] = {"wall_ms": round(wall_s * 1000, 1), "yields": info["io_gate_yields"],
                                             "scaled_to_517mib_s": round(scaled_s, 1), "timeout_s": timeout_s}
            print(f"RESULT gate_overlap_64mib: wall_ms={wall_s * 1000:.0f} io_gate_yields={info['io_gate_yields']} "
                  f"scaled_to_517mib_s={scaled_s:.1f} merge_timeout_s={timeout_s:.0f}", file=sys.stderr)
            self.assertGreater(info["io_gate_yields"], 0, "the merge must still yield to a live holder")
            self.assertLessEqual(info["io_gate_yields"], 40 * chunks,
                                 "one round of yields per 2 MiB chunk, as before the journal existed")
            self.assertLess(scaled_s, 0.75 * timeout_s,
                            f"a {micro_mib:.0f} MiB overlap merge under a live gate would take {scaled_s:.0f} s")

    # ---- A lost state is never silent ----------------------------------------

    def test_rollback_shows_in_the_stats_and_at_the_next_wake(self) -> None:
        from copack_agents.fc_coordinator import VMState

        n = 64
        with SCRATCH.case("s3_rollback") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5, 6])
            bad = d / "failing_merge.sh"
            bad.write_text('#!/bin/sh\necho "disk on fire" >&2\nexit 1\n')
            bad.chmod(0o755)
            coord.mock_runtime = False

            def fake_fc_api(api_sock, method, path, body):
                if path == "/snapshot/create":
                    write_sparse(Path(body["mem_file_path"]), n, {i: page(3, i) for i in (6, 7)})
                    Path(body["snapshot_path"]).write_bytes(vmstate_bytes(3))
                return ""

            coord._fc_ok = fake_fc_api
            coord._launch_and_load_snapshot = lambda r, g: None
            coord._pick_victim_unlocked = lambda emergency: (rec, "freeze")
            rec.state = VMState.HOT
            coord.merge_bin = str(bad)
            # The reaper's path: it catches the failed freeze and only counts an error.
            self.assertFalse(coord._reclaim_one_victim(emergency=True))
            self.assertEqual(rec.state, VMState.FROZEN)
            self.assertEqual(coord.stats.freeze_rollbacks, 1)

            got, _ = coord.acquire_hot(AGENT, timeout_s=5.0)  # no exception: the agent is restorable
            self.assertTrue(getattr(got, "woke_from_rollback", False),
                            "the wake after a rollback must say that the agent is on an older generation")
            self.assertEqual((got.rollbacks, got.snapshot_gen), (1, 1))
            summ = coord.summary()
            self.assertEqual((summ["freeze_rollbacks"], summ["rollback_wakes"], summ["agents_rolled_back"]), (1, 1, 1))
            coord.release_after_turn(AGENT)
            got, _ = coord.acquire_hot(AGENT, timeout_s=5.0)  # still HOT: nothing new was lost
            self.assertFalse(got.woke_from_rollback)
            self.assertEqual(got.rollbacks, 1)
            coord.release_after_turn(AGENT)

    # ---- What the memory harness needs of a new VM ---------------------------

    def _late_vm(self, coord, log: Path, delay_s: float):
        def spawn(sock_dir, api_sock):
            return subprocess.Popen([sys.executable, str(TESTS / "late_listener.py"), str(api_sock),
                                     str(delay_s), str(log)])
        coord._spawn_firecracker = spawn

    def test_first_api_request_waits_for_the_listener(self) -> None:
        import copack_agents.fc_coordinator as fc

        n = 16
        with SCRATCH.case("m2_listener") as d, short_link(d) as short:
            coord, rec, golden, vm0 = new_snapshot(d, n, "file")
            lay_out_fork(coord, rec, vm0, golden)
            coord.mock_runtime = False
            rec.sock_dir = short
            rec.api_sock_path, rec.vsock_path = short / "api.sock", short / "vsock.sock"
            log = d / "requests.log"
            self._late_vm(coord, log, 0.4)  # the socket file exists 0.4 s before anyone listens
            real_wait = fc.wait_guest_ready
            fc.wait_guest_ready = lambda *a, **k: None
            try:
                coord._launch_and_load_snapshot(rec, golden)  # the earlier code raised ConnectionRefusedError here
                coord._terminate_rec_procs_unlocked(rec)
                first = log.read_text().splitlines()
                self.assertEqual(len(first), 1)
                self.assertTrue(first[0].startswith("PUT /snapshot/load "))

                # A VM process that dies before it listens ends the wait at once, with a clear error.
                coord._spawn_firecracker = lambda sock_dir, api_sock: subprocess.Popen(
                    [sys.executable, "-c",
                     "import socket,sys; s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1])", str(api_sock)])
                t0 = time.monotonic()
                with self.assertRaises(RuntimeError) as cm:
                    coord._launch_and_load_snapshot(rec, golden)
                self.assertIn("exited early", str(cm.exception))
                self.assertLess(time.monotonic() - t0, 5.0)
            finally:
                fc.wait_guest_ready = real_wait
                coord._terminate_rec_procs_unlocked(rec)

    def test_snapshot_load_can_turn_dirty_page_tracking_off(self) -> None:
        import copack_agents.fc_coordinator as fc

        with SCRATCH.case("c3_track") as d, short_link(d) as short:
            coord, rec, golden, vm0 = new_snapshot(d, 16, "file")
            lay_out_fork(coord, rec, vm0, golden)
            rec.sock_dir = short
            rec.api_sock_path, rec.vsock_path = short / "api.sock", short / "vsock.sock"
            log = d / "requests.log"
            real_wait = fc.wait_guest_ready
            fc.wait_guest_ready = lambda *a, **k: None
            real_wait_file = fc.wait_file

            def wait_until_listening(path, proc, timeout_s=15.0):
                real_wait_file(path, proc, timeout_s)
                time.sleep(0.3)  # this test is about the request body, not about the listen gap

            fc.wait_file = wait_until_listening
            self._late_vm(coord, log, 0.0)
            try:
                coord._launch_and_load_snapshot(rec, golden)
                coord._terminate_rec_procs_unlocked(rec)
                coord._launch_and_load_snapshot(rec, golden, track_dirty_pages=False)  # the earlier code raised TypeError here
                coord._terminate_rec_procs_unlocked(rec)
                bodies = [json.loads(ln.split(" ", 3)[3]) for ln in log.read_text().splitlines()]
                self.assertEqual([b["track_dirty_pages"] for b in bodies], [True, False],
                                 "the default keeps dirty-page tracking on, the keyword turns it off")
                self.assertTrue(all(b["resume_vm"] is True for b in bodies))
            finally:
                fc.wait_guest_ready, fc.wait_file = real_wait, real_wait_file
                coord._terminate_rec_procs_unlocked(rec)

    def test_stop_removes_its_cgroup_folder_or_says_why(self) -> None:
        with SCRATCH.case("s2_cgroup") as d:
            coord, rec, golden, vm0 = new_snapshot(d, 16)
            cg = d / "cgroupfs" / "bench_test"
            cg.mkdir(parents=True)
            coord.cgroup.path = cg
            coord.cgroup.mock = False  # stop() acts on a real cgroup folder only
            coord.stop()
            self.assertFalse(cg.exists(), "stop() must remove the coordinator's own, empty cgroup folder")
            self.assertTrue(coord.cgroup_removed)
            self.assertEqual(coord.cgroup_cleanup_error, "")

            cg.mkdir()
            (cg / "child").mkdir()  # not empty: the kernel refuses to remove such a cgroup
            coord.cgroup_removed = False
            with self.assertLogs("copack_agents.fc_coordinator", level="WARNING") as logs:
                self.assertFalse(coord._remove_own_cgroup(wait_s=0.2))
            self.assertTrue(cg.exists())
            self.assertIn("could not remove cgroup", coord.cgroup_cleanup_error)
            self.assertIn(str(cg), coord.cgroup_cleanup_error)
            self.assertTrue(any("could not remove cgroup" in m for m in logs.output))
            coord.cgroup.mock = True  # summary() reads cgroup files; this folder has none
            self.assertIn("could not remove cgroup", coord.summary()["cgroup_cleanup_error"])

    def test_freeze_that_fails_after_the_pause_resumes_or_stops_the_vm(self) -> None:
        from copack_agents.fc_coordinator import VMState

        n = 64
        with SCRATCH.case("s7_pause") as d:
            coord, rec, golden, vm0 = new_snapshot(d, n)
            lay_out_fork(coord, rec, vm0, golden)
            freeze(coord, rec, d, n, 2, [5, 6])
            coord.mock_runtime = False
            calls: list[tuple[str, str]] = []
            resume_works = True

            def fake_fc_api(api_sock, method, path, body):
                calls.append((path, str(body.get("state", ""))))
                if path == "/snapshot/create":
                    Path(body["mem_file_path"]).write_bytes(b"partial")
                    raise RuntimeError("Firecracker PUT /snapshot/create failed (400): no space")
                if body.get("state") == "Resumed" and not resume_works:
                    raise RuntimeError("Firecracker PATCH /vm failed (500)")
                return ""

            coord._fc_ok = fake_fc_api
            rec.state = VMState.HOT
            with self.assertRaises(RuntimeError):
                coord._freeze_vm(rec)
            self.assertEqual(calls, [("/vm", "Paused"), ("/snapshot/create", ""), ("/vm", "Resumed")],
                             "a freeze that fails after the pause must resume the VM")
            self.assertEqual(rec.state, VMState.HOT)
            self.assertEqual(coord.stats.freeze_rollbacks, 0)
            self.assertFalse(Path(coord.paths.diff_ring_path).exists(), "the partial diff must not stay in the slot")

            # The VM cannot be resumed either: it is stopped and marked, and the next wake
            # restores the last committed generation and says that state was lost.
            calls.clear()
            resume_works = False
            with self.assertRaises(RuntimeError):
                coord._freeze_vm(rec)
            self.assertEqual(rec.state, VMState.ERROR, "a VM that stays paused must not count as HOT")
            self.assertEqual(coord.stats.freeze_rollbacks, 1)
            coord._launch_and_load_snapshot = lambda r, g: None
            got, _ = coord.acquire_hot(AGENT, timeout_s=5.0)
            self.assertTrue(got.woke_from_rollback)
            self.assertEqual((got.state, got.snapshot_gen), (VMState.HOT, 1))
            coord.release_after_turn(AGENT)


if __name__ == "__main__":
    unittest.main()
