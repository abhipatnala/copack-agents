"""E1's packing cells: the reaper's simple order, set-up 3O, the levels above 1,792 and the packing plans.

No test starts a VM, a server or a cgroup write: the reaper's choice runs on the
mock runtime, and the plans are read from the run script's own functions and
its dry run.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from copack_agents.config import CoordinatorConfig
from copack_agents.fc_coordinator import AgentPhase, VMState

from test_e1_runscript import KNOWN, Host
from test_fleet_vm_snap_full import build, coord_with, turn
from test_harness_fc_support import make_repos, short_tmpdir

REPO = Path(__file__).resolve().parents[1]
COPACK = {"sandbox_mode": "copack", "merge_in_cgroup": True}
OLDEST = {**COPACK, "reaper_order": "oldest_idle"}

# One stand-in VM of a test: (phase, expected idle time in s, s since its last use,
# dirty MiB, freezes inside the thrash window).
Vm = tuple[AgentPhase, float, float, float, int]


def fleet(td: Path, overlay: dict[str, Any], n: int) -> tuple[Any, list[str]]:
    """n stand-in VMs under a limit that they never reach, so only the test asks the reaper."""
    coord = coord_with(td, overlay, ram_mb=4096)
    repos = make_repos(td / "repos")
    ids = [f"a{i:02d}" for i in range(n)]
    for i, aid in enumerate(ids):
        coord.register(aid, repos[i % len(repos)], 150.0)
    return coord, ids


def score_pick(recs: list[Any], cfg: Any, now: float, emergency: bool) -> str | None:
    """The reaper's choice by the phase-aware score, as the coordinator made it before reaper_order."""
    best: tuple[float, str] | None = None
    for rec in recs:
        if rec.busy or rec.state not in (VMState.HOT, VMState.TRIMMED):
            continue
        age = now - rec.last_active_ts
        cooldown = cfg.cooldown_s
        if cfg.smart_mode and rec.recent_freeze_count >= 2 and (now - rec.last_freeze_ts) < cfg.thrash_window_s:
            cooldown = min(4.0, cfg.cooldown_s * (2 ** min(3, rec.recent_freeze_count - 1)))
        if not emergency and age < cooldown:
            continue
        if cfg.smart_mode and not emergency and rec.phase == AgentPhase.THINKING and rec.expected_idle_s < 0.35:
            continue
        mult = 1.0 if rec.phase == AgentPhase.IDLE else 3.0
        score = mult * (max(1.0, rec.est_dirty_mb) / max(0.5, rec.expected_idle_s + age))
        if best is None or score < best[0]:
            best = (score, rec.agent_id)
    return best[1] if best else None


class TestReaperOrder(unittest.TestCase):
    def choice(self, overlay: dict[str, Any], vms: list[Vm], emergency: bool = False,
               reclaim: bool = False, busy: tuple[int, ...] = ()) -> tuple[Any, ...]:
        """(the victim's index, the action, break-even skips) of one choice; with reclaim, the states after one park.

        busy: the indexes of the VMs that are in a command.
        """
        with short_tmpdir() as td:
            coord, ids = fleet(td, overlay, len(vms))
            try:
                coord._fc._ensure_golden()
                fc = coord._fc.fc
                for aid in ids:
                    turn(coord, aid)
                now = time.monotonic()
                with fc._lock:
                    for aid, (phase, idle_s, age_s, dirty_mb, freezes) in zip(ids, vms):
                        rec = fc._agents[aid]
                        rec.phase, rec.expected_idle_s, rec.est_dirty_mb = phase, idle_s, dirty_mb
                        rec.last_active_ts = now - age_s
                        rec.recent_freeze_count, rec.last_freeze_ts = freezes, (now if freezes else 0.0)
                        rec.busy = ids.index(aid) in busy
                    if not reclaim:
                        victim, action = fc._pick_victim_unlocked(emergency)
                        index = ids.index(victim.agent_id) if victim is not None else None
                        return index, action, fc.stats.breakeven_skips
                parked = fc._reclaim_one_victim(emergency=emergency)
                with fc._lock:
                    return parked, [fc._agents[aid].state for aid in ids], fc.stats.freezes
            finally:
                coord.stop()

    def test_the_default_order_is_the_score(self) -> None:
        self.assertEqual(CoordinatorConfig().reaper_order, "score")
        with short_tmpdir() as td:
            self.assertEqual(build(td, COPACK).reaper_order, "score")
            self.assertEqual(build(td, OLDEST).reaper_order, "oldest_idle")
            self.assertTrue(build(td, OLDEST).smart_mode, "the simple order changes the choice and nothing else")

    def test_an_order_that_is_not_known_is_refused(self) -> None:
        for bad in ("oldest", "", "SCORE"):
            cfg = CoordinatorConfig(reaper_order=bad)
            with self.assertRaisesRegex(ValueError, "reaper_order must be one of"):
                cfg.validate()
        with short_tmpdir() as td:
            with self.assertRaisesRegex(ValueError, "reaper_order must be of type str"):
                build(td, {**COPACK, "reaper_order": 1})
        CoordinatorConfig(reaper_order="oldest_idle").validate()

    def test_the_simple_order_parks_the_vm_with_the_longest_time_since_its_last_use(self) -> None:
        # The score takes the idle VM that is small; the busy phase and the 400 MiB make the older VM dear.
        vms = [(AgentPhase.IDLE, 0.0, 5.0, 10.0, 0), (AgentPhase.ACTING, 100.0, 60.0, 400.0, 0),
               (AgentPhase.IDLE, 0.0, 30.0, 185.0, 0)]
        got = {name: self.choice(overlay, vms) for name, overlay in (("score", COPACK), ("oldest_idle", OLDEST))}
        print(f"RESULT the choice of 3 VMs (index, action, skips): {got}", file=sys.stderr)
        self.assertEqual(got["score"], (0, "freeze", 0))
        self.assertEqual(got["oldest_idle"], (1, "freeze", 0))

    def test_the_simple_order_has_no_skip_of_a_short_thinking_pause(self) -> None:
        vms = [(AgentPhase.THINKING, 0.2, 100.0, 40.0, 0)]
        self.assertEqual(self.choice(COPACK, vms), (None, "", 1))
        self.assertEqual(self.choice(OLDEST, vms), (0, "freeze", 0))

    def test_the_simple_order_has_no_back_off_after_repeated_freezes(self) -> None:
        # Three freezes inside the window: the score waits 2 s (0.5 s times 4), the simple order 0.5 s.
        vms = [(AgentPhase.IDLE, 10.0, 1.0, 40.0, 3)]
        self.assertEqual(self.choice(COPACK, vms), (None, "", 0))
        self.assertEqual(self.choice(OLDEST, vms), (0, "freeze", 0))

    def test_the_simple_order_leaves_a_busy_vm_alone(self) -> None:
        # Two VMs, the older one in a command: each order parks the younger. A busy VM alone: none, also in an emergency.
        vms = [(AgentPhase.ACTING, 10.0, 60.0, 40.0, 0), (AgentPhase.IDLE, 10.0, 5.0, 40.0, 0)]
        for overlay in (COPACK, OLDEST):
            self.assertEqual(self.choice(overlay, vms, busy=(0,)), (1, "freeze", 0))
            self.assertEqual(self.choice(overlay, vms[:1], busy=(0,)), (None, "", 0))
            self.assertEqual(self.choice(overlay, vms[:1], emergency=True, busy=(0,)), (None, "", 0))
        self.assertEqual(self.choice(OLDEST, vms), (0, "freeze", 0))  # not busy: the older one

    def test_the_simple_order_keeps_the_cooldown(self) -> None:
        vms = [(AgentPhase.IDLE, 10.0, 0.1, 40.0, 0)]
        for overlay in (COPACK, OLDEST):
            self.assertEqual(self.choice(overlay, vms), (None, "", 0))
            self.assertEqual(self.choice(overlay, vms, emergency=True), (0, "freeze", 0))

    def test_the_simple_order_parks_through_the_same_freeze(self) -> None:
        vms = [(AgentPhase.IDLE, 0.0, 5.0, 10.0, 0), (AgentPhase.ACTING, 100.0, 60.0, 400.0, 0)]
        self.assertEqual(self.choice(COPACK, vms, reclaim=True), (True, [VMState.FROZEN, VMState.HOT], 1))
        self.assertEqual(self.choice(OLDEST, vms, reclaim=True), (True, [VMState.HOT, VMState.FROZEN], 1))

    def test_the_score_chooses_as_it_did_before_the_setting(self) -> None:
        rng = random.Random(42)
        phases = list(AgentPhase)
        with short_tmpdir() as td:
            coord, ids = fleet(td, COPACK, 12)
            try:
                coord._fc._ensure_golden()
                fc = coord._fc.fc
                for aid in ids:
                    turn(coord, aid)
                differ = 0
                for case in range(200):
                    emergency = case % 5 == 0
                    with fc._lock:
                        now = time.monotonic()
                        for aid in ids:
                            rec = fc._agents[aid]
                            rec.phase = rng.choice(phases)
                            rec.expected_idle_s = rng.choice((0.0, 0.2, 0.34, 0.5, 3.0, 40.0))
                            rec.est_dirty_mb = rng.choice((0.5, 10.0, 40.0, 185.0, 400.0))
                            rec.last_active_ts = now - rng.choice((0.1, 0.6, 1.5, 3.0, 5.0, 60.0, 600.0))
                            rec.recent_freeze_count = rng.choice((0, 0, 1, 2, 3, 5))
                            rec.last_freeze_ts = now - rng.choice((0.0, 5.0, 20.0))
                        want = score_pick(list(fc._agents.values()), fc.cfg, now, emergency)
                        with mock.patch("time.monotonic", return_value=now):
                            victim, _ = fc._pick_victim_unlocked(emergency)
                    differ += (victim.agent_id if victim is not None else None) != want
                print(f"RESULT 200 fleets of 12 VMs, the score's choice differs from the rule before the setting: {differ}",
                      file=sys.stderr)
                self.assertEqual(differ, 0)
            finally:
                coord.stop()


def load_one_host() -> Any:
    spec = importlib.util.spec_from_file_location("run_one_host_packing", REPO / "scripts" / "run_one_host.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


oh = load_one_host()
PREDICTED = oh.e1_levels(oh.E1_PREDICTED_KERNEL_MIB)
L0_CHECKSUM = "df84aa23b49a7417"  # L0's order of seed 42, with set-up 3O's ladder cell last
C_CHECKSUM = "c3645b25da45560a"  # C's order of seed 42 at 128, 256, 384 and 512 sessions


def checksum(cells: list[dict]) -> str:
    return hashlib.sha256(oh.e1_order_text(cells).encode()).hexdigest()[:16]


class TestSetUp3O(unittest.TestCase):
    def test_3o_is_set_up_3_with_the_simple_order(self) -> None:
        three, oldest = oh.E1_SETUPS["3"], oh.E1_SETUPS["3O"]
        self.assertEqual({k: oldest[k] for k in ("evict", "gate")}, {k: three[k] for k in ("evict", "gate")})
        self.assertNotIn("env", oldest)
        base = json.loads((oh.OVERLAY_DIR / "overlay_e1_copack.json").read_text())
        got = json.loads((oh.OVERLAY_DIR / f"overlay_{oldest['overlay']}.json").read_text())
        self.assertEqual(got, {**base, "reaper_order": "oldest_idle"})
        with short_tmpdir() as td:
            cfg = build(td, got)
            cfg.validate()
            self.assertEqual(cfg.reaper_order, "oldest_idle")

    def test_3o_parks_on_the_drive_and_is_in_l0s_ladder(self) -> None:
        self.assertIn("3O", oh.E1_FREEZE_SETUPS)
        self.assertEqual(oh.E1_SMOKE_LADDER, ("1", "2", "3", "4", "4C", "5", "4G", "4E", "3O"))
        cells = oh.e1_smoke_plan(42, PREDICTED, oh.E1_SMOKE_LIMIT_MB)
        self.assertEqual([c["setup"] for c in cells if c["kind"] == "ladder" and not c.get("tuned")],
                         list(oh.E1_SMOKE_LADDER))
        self.assertEqual(len(cells), 14)

    def test_3os_ladder_cell_is_the_last_cell_of_l0(self) -> None:
        # A slow L0 leaves out its last cells first: 3O's cell goes before the ramp and every other cell of L0.
        cells = oh.e1_smoke_plan(42, PREDICTED, oh.E1_SMOKE_LIMIT_MB)
        self.assertEqual([(c["group"], c["setup"], c["kind"]) for c in cells[-3:]],
                         [("tuned, soft limit", "1", "ladder"), ("ramp only", "3", "ramp"), ("ladder", "3O", "ladder")])
        self.assertEqual([c["setup"] for c in cells].count("3O"), 1)
        self.assertEqual(cells[-1]["limit_mb"], oh.E1_SMOKE_LIMIT_MB)
        self.assertEqual([c["order"] for c in cells], list(range(1, 15)))
        print(f"RESULT L0's order checksum of seed 42: {checksum(cells)}", file=sys.stderr)
        self.assertEqual(checksum(cells), L0_CHECKSUM)
        # Without 3O's cell, L0's cells are in the order that they had before set-up 3O.
        self.assertEqual(checksum(cells[:-1]), "5756a9ce75af4c6c")


class TestPackingPlans(unittest.TestCase):
    def test_plan_e1_without_an_option_is_as_before(self) -> None:
        # The count of cells and the checksum of the plan of seed 42 with no packing option.
        cells = oh.e1_plan(42, PREDICTED)
        self.assertEqual(len(cells), 48)
        self.assertEqual(checksum(cells), "88cc2c1e84f37ecf")
        self.assertNotIn("3O", {c["setup"] for c in cells})
        args = oh.parse_args(["--plan", "e1", "--harness", "replay"])
        self.assertIsNone(args.packing)

    def test_b2_adds_3o_and_the_fixed_levels_and_drops_the_arms(self) -> None:
        cells = oh.e1_plan(42, PREDICTED, "b2")
        groups = list(dict.fromkeys(c["group"] for c in cells))
        self.assertEqual(groups, ["level 0.50", "level 0.25", "level 0.75", "level 0.12", "bursts", "level 1.10",
                                  "level n2048", "level n2496", "all real"])
        self.assertEqual(len(cells), 9 + 6 * 4 + 12 + 6 + 4)
        for share in oh.E1_LEVEL_SHARES:
            self.assertIn(("3O", PREDICTED[share]), {(c["setup"], c["level"]) for c in cells if c["kind"] == "main"})
        self.assertEqual({c["kind"] for c in cells if c["setup"] == "3O"}, {"main", "burst8", "burst32"})
        self.assertEqual({(c["setup"], c["level"]) for c in cells if c["share"] is None},
                         {(s, n) for s in ("3", "4", "3O") for n in (2048, 2496)})
        self.assertFalse({"4G", "4E"} & {c["setup"] for c in cells})
        # Every cell of the plan with no option, but the arms, is in B2's plan.
        old = {(c["setup"], c["level"], c["kind"]) for c in oh.e1_plan(42, PREDICTED) if c["group"] != "arms"}
        self.assertLessEqual(old, {(c["setup"], c["level"], c["kind"]) for c in cells})

    def test_c_is_one_run_of_four_set_ups_at_four_counts(self) -> None:
        cells = oh.e1_plan(42, PREDICTED, groups=oh.e1_packing_groups())
        self.assertEqual(len(cells), 16)
        self.assertEqual(sorted((c["setup"], c["level"]) for c in cells),
                         sorted((s, n) for s in ("1", "3", "3O", "4") for n in (128, 256, 384, 512)))
        self.assertEqual([c["level"] for c in cells], sorted(c["level"] for c in cells))
        self.assertEqual({oh.level_name(c) for c in cells}, {"n128", "n256", "n384", "n512"})
        self.assertEqual(len({c["level"] for c in cells}), 4)
        args = oh.parse_args(["--plan", "e1-packing", "--harness", "replay"])
        self.assertEqual(args.experiment_id, "E61p")

    def test_no_set_up_2_at_a_fixed_level(self) -> None:
        fixed = oh.e1_plan(42, PREDICTED, "b2") + oh.e1_plan(42, PREDICTED, groups=oh.e1_packing_groups())
        self.assertNotIn("2", {c["setup"] for c in fixed if c["share"] is None})

    def test_the_level_names_of_the_cell_file(self) -> None:
        self.assertEqual([oh.level_name({"share": s, "level": n}) for s, n in
                          ((0.0, 48), (0.5, 672), (1.1, 1472), (None, 2048))], ["real", "0.50", "1.10", "n2048"])

    def test_the_rows_file_of_c_has_the_name_that_the_analysis_reads(self) -> None:
        with short_tmpdir() as td:
            args = oh.parse_args(["--plan", "e1-packing", "--harness", "replay", "--results-dir", str(td)])
            run = oh.E1Run(args, [42], {})
            self.assertRegex(run.rows_file.name, r"^one_host_e1_rows_.*\.csv$")
            self.assertRegex(run.check_file.name, r"^one_host_e1_vm_check_.*\.json$")
            self.assertEqual(run.rows_file.parent.name, "E61p")
            args = oh.parse_args(["--plan", "e1", "--packing", "b2", "--harness", "replay", "--results-dir", str(td)])
            run = oh.E1Run(args, [42], {})
            self.assertRegex(run.rows_file.name, r"^one_host_e1_rows_.*\.csv$")
            self.assertRegex(run.check_file.name, r"^one_host_e1_vm_check_.*\.json$")
            self.assertEqual(run.rows_file.parent.name, "E61")

    def test_the_fixed_levels_have_fleet_files_in_the_table(self) -> None:
        table = oh.read_fleets_table(REPO / "benchmarks" / "trace_replay" / "fleets.built")
        for n in (1792, 2048, 2496):
            for seed in (42, 43, 44):
                line = oh.fleet_of_seed(table, seed, n, experiment="E1")
                self.assertEqual(line["horizon_s"], 1200)
        # C's counts: seed 42 only, the same horizon, so the same slot and cost as a level's cell.
        for n in oh.E1_PACKING_C_LEVELS:
            self.assertEqual(oh.fleet_of_seed(table, 42, n, experiment="E1")["horizon_s"], 1200)
            with self.assertRaisesRegex(ValueError, f"0 lines for E1 with {n} agents"):
                oh.fleet_of_seed(table, 43, n, experiment="E1")

    def test_the_harness_starts_the_top_level(self) -> None:
        import benchmarks.messy_real_world_stress as messy

        self.assertGreaterEqual(messy.MAX_FLEET_THREADS, max(oh.E1_PACKING_LEVELS + oh.E1_PACKING_C_LEVELS))


def add_fleets(h: Host, counts: tuple[int, ...], seed: int = 42) -> None:
    """Stand-in fleet files of E1 at fixed counts, in the folder and the table of a Host, as its own files are."""
    for n in counts:
        wid = f"e1-n{n}-s{seed}"
        path = h.td / "fleets" / f"{wid}.json"
        if path.exists():  # a count that is also a level of the plan
            continue
        agents = [{"agent_id": f"a{i}", "calls": [{"tool": "t", "llm_ms": 1, "output_tokens": 1}]} for i in range(2)]
        data = json.dumps({"schema": "copack-fleet/1", "id": wid, "agents": agents,
                           "source": {"name": "a test; pack_starts_ms=5000.0"},
                           "scaling": {"horizon_ms": 1200000.0}}).encode()
        path.write_bytes(data)
        with h.table.open("a", encoding="utf-8") as f:
            f.write(f"E1 {n} x x x 1200 x x {seed} {wid} {hashlib.sha256(data).hexdigest()}\n")


C = ("--plan", "e1-packing")
B2 = ("--plan", "e1", "--packing", "b2")


class TestPackingFixes(unittest.TestCase):
    """Edges of the packing code, most of them through the run script's stand-in lane."""

    def test_the_files_of_the_fixed_counts_are_checked_before_the_16_vm_check(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)  # the files of A's plan, of L0 and of the 16-VM check: none of a fixed count
            for plan, first, last in ((C, 128, 512), (B2, 2048, 2496)):
                code, text = h.main(*plan)
                self.assertEqual(code, 1, text)
                for n in (first, last):
                    self.assertIn(f"CHECK FAILED: the fleet file of seed 42, main at {n} sessions", text)
                self.assertIn("Nothing was started or stopped.", text)
            # C's files are of seed 42 only: another seed is refused at the start too.
            add_fleets(h, oh.E1_PACKING_C_LEVELS)
            code, text = h.main(*C, "--seeds", "43")
            self.assertEqual(code, 1, text)
            self.assertIn("CHECK FAILED: the fleet file of seed 43, main at 128 sessions", text)
            self.assertEqual(h.calls(checks=True), [], "no call of the lane, so no 16-VM check")
            for plan, first in ((B2, 2048), ((*C, "--seeds", "43"), 128)):
                code, text = h.main(*plan, "--dry-run")
                self.assertEqual(code, 0, text)
                self.assertRegex(text, f"CHECK THAT A REAL RUN WOULD FAIL: the fleet file of seed 4[23], main at {first} "
                                       "sessions")
            # A cell that --skip-setups or --skip-levels leaves out needs no file.
            code, text = h.main(*B2, "--dry-run", "--skip-levels", "n2048,n2496")
            self.assertNotIn("CHECK THAT A REAL RUN WOULD FAIL", text)
            # With the files, the dry run has no such line. A's own cells still wait for the levels.
            add_fleets(h, oh.E1_PACKING_LEVELS)
            for plan in (C, B2, ("--plan", "e1")):
                code, text = h.main(*plan, "--dry-run")
                self.assertEqual(code, 0, text)
                self.assertNotIn("CHECK THAT A REAL RUN WOULD FAIL", text)

    def test_the_fixed_cells_of_a_plan_need_no_level(self) -> None:
        with short_tmpdir() as td:
            def run_of(*plan: str) -> Any:
                return oh.E1Run(oh.parse_args([*plan, "--harness", "replay", "--results-dir", str(td)]), [42], {})

            run = run_of(*C)
            self.assertEqual(run.levels, {})
            for levels in ({}, PREDICTED):  # plan C of a run is the packing cells, with and without the levels
                run.levels = levels
                cells = run.plan_of(42)
                self.assertEqual((len(cells), checksum(cells)), (16, C_CHECKSUM))
                self.assertEqual(run.fixed_cells(42), cells)
            self.assertEqual({(c["setup"], c["level"]) for c in run_of(*B2).fixed_cells(42)},
                             {(s, n) for s in ("3", "4", "3O") for n in (2048, 2496)})
            for plan in ("e1", "e1-smoke", "e1-screen"):
                self.assertEqual(run_of("--plan", plan).fixed_cells(42), [])

    def test_skip_levels_takes_a_fixed_count_by_its_name(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            add_fleets(h, (128,))
            code, text = h.main(*C, *KNOWN, "--skip-setups", "1,3O,4", "--skip-levels", "n256,n384,n512")
            self.assertEqual(code, 0, text)
            rows = h.rows("E61p")
            # The launch's rows are plan C's 16 cells, and a fixed count has no share in its row.
            self.assertEqual(sorted((r["e1_setup"], int(r["e1_level"])) for r in rows),
                             sorted((s, n) for s in oh.E1_PACKING_C_SETUPS for n in oh.E1_PACKING_C_LEVELS))
            self.assertEqual({r["e1_level_share"] for r in rows}, {""})
            ran = [(r["e1_setup"], r["e1_level"]) for r in rows if not r["not_run_because"]]
            self.assertEqual(ran, [("3", "128")])
            self.assertEqual(len(h.calls()), 1)
            for n in (256, 384, 512):
                why = {r["not_run_because"] for r in rows if r["e1_level"] == str(n) and r["e1_setup"] == "3"}
                self.assertEqual(why, {f"--skip-levels names the fixed level n{n}"})
            levels = [json.loads(p.read_text())["level"] for p in (h.results / "E61p").rglob("cell.json")]
            self.assertEqual(levels, ["n128"])

    def test_a_skip_levels_value_that_names_no_level_ends_with_a_reason_and_code_2(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            for plan, value in ((("--plan", "e1"), "n2048"), (("--plan", "e1"), "x"), (("--plan", "e1"), "0.50,2048"),
                                (("--plan", "e1"), "nan"), (("--plan", "e1"), "0.3"), (B2, "n1472"), (B2, "N2048"),
                                (C, "n32"), (C, "n"), (("--plan", "e1-smoke"), "n32"), (("--plan", "e1-screen"), "n672")):
                for dry in ((), ("--dry-run",)):
                    code, text = h.main(*plan, "--skip-levels", value, *dry)
                    self.assertEqual(code, 2, text)
                    self.assertIn(f"--skip-levels: {value.split(',')[-1]} is no level of E1 (0.12, 0.25, 0.50, 0.75, 1.10)",
                                  text)
                    self.assertEqual(len(text.splitlines()), 1, text)
            self.assertIn("no fixed level of this plan (n2048, n2496)", h.main(*B2, "--skip-levels", "n1472")[1])
            self.assertIn("no fixed level of this plan (n128, n256, n384, n512)", h.main(*C, "--skip-levels", "7")[1])
            self.assertEqual(h.calls(checks=True), [])
            names = oh.e1_skip_levels(oh.parse_args([*B2, "--harness", "replay", "--skip-levels", "0.5, n2496,,1.10"]))
            self.assertEqual(names, ({0.5, 1.1, "n2496"}, []))

    def test_disk_full_in_a_cell_of_c_is_void_and_the_collector_is_off(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            add_fleets(h, oh.E1_PACKING_C_LEVELS)
            h.scenario(**{"_3_main_n256": {"end_cause": "disk_full"}})
            code, text = h.main(*C, *KNOWN, "--skip-setups", "1,4", "--skip-levels", "n384,n512")
            self.assertEqual(code, 4, text)
            self.assertEqual({c["env"].get("COPACK_KV_GC") for c in h.calls(checks=True)}, {"off"})
            rows = [r for r in h.rows("E61p") if not r["not_run_because"]]
            void = [(r["e1_setup"], r["e1_level"]) for r in rows if r["void"] == "1"]
            self.assertEqual(void, [("3", "256")])
            self.assertTrue(all(r["kv_gc_asked"] == "off" and r["disk_free_after_pct"] for r in rows))
            cells = {json.loads(p.read_text())["level"] for p in (h.results / "E61p").rglob("cell_void.json")}
            self.assertEqual(cells, {"n256"})

    def test_packing_is_refused_with_every_plan_but_e1(self) -> None:
        with short_tmpdir() as td:
            h = Host(td)
            want = "--packing b2 is an option of --plan e1 only"
            plans = (("--plan", "e1-smoke"), ("--plan", "e1-screen"), C, ())  # (): E-COLO-1
            for plan in plans:
                code, text = h.main(*plan, "--packing", "b2")
                self.assertEqual(code, 1, text)
                self.assertIn(f"CHECK FAILED: {want}", text)
            self.assertEqual(h.calls(checks=True), [])
            for plan in plans:  # a dry run names it too
                self.assertIn(f"CHECK THAT A REAL RUN WOULD FAIL: {want}", h.main(*plan, "--packing", "b2", "--dry-run")[1])
            self.assertNotIn(want, h.main(*B2, "--dry-run")[1])

    def test_the_dry_runs_cost_is_at_the_hosts_price(self) -> None:
        self.assertEqual(oh.E1_USD_AN_HOUR, 7.824)
        with short_tmpdir() as td:
            h = Host(td)
            add_fleets(h, oh.E1_PACKING_C_LEVELS)
            code, text = h.main(*C, "--dry-run")
            self.assertEqual(code, 0, text)
            self.assertIn("COST seed 42: the cells that run take 376.0 min, 49.03 USD at 7.824 USD an hour", text)

    def test_a_fixed_count_has_no_share_in_its_row(self) -> None:
        # An empty share, not 0.00: 0.00 is the share of the level with every session real.
        cell = oh.e1_plan(42, PREDICTED, groups=oh.e1_packing_groups())[0]
        row = oh.e1_row_of(cell, oh.E1_SETUPS[cell["setup"]])
        self.assertEqual((row["e1_level_share"], row["e1_level"]), ("", 128))
        real = next(c for c in oh.e1_plan(42, PREDICTED) if c["share"] == oh.E1_ALL_REAL)
        self.assertEqual(oh.e1_row_of(real, oh.E1_SETUPS[real["setup"]])["e1_level_share"], "0.00")
        half = next(c for c in oh.e1_plan(42, PREDICTED) if c["share"] == 0.5)
        self.assertEqual(oh.e1_row_of(half, oh.E1_SETUPS[half["setup"]])["e1_level_share"], "0.50")


if __name__ == "__main__":
    unittest.main()
