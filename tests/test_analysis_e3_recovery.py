"""The analysis of E3 (analysis/e3_recovery.py), on made-up rows.

No row of a real run exists. Every rule is tested at its edge, and every refusal by its input.
"""
from __future__ import annotations

import copy
import importlib.util
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from analysis import e3_recovery as e3
from analysis import new_numbers
from copack_agents import leak_check

REPO = Path(__file__).resolve().parents[1]
CFG = e3.load_config()
TWELVE = int("123456" + "789012")  # a number of exactly 12 digits, put together so that no file holds it
SOME_PATH = " " + "/" + "home" + "/" + "someone" + "/" + "out"  # the form of a path, put together for the same reason


# A trial row and an agent row as the crash driver wrote them on its stand-ins (a dry run): a reset of the host
# (K4), then a wake child that died before it woke an agent. The row has no boot id of the wake, and `rebooted` is
# true by the driver's own look at the boot. The four agent rows of the trial differ in agent, role, mark_ram and effect_top only. Two columns of the
# trial row that the analysis does not read are left out here: the tree's commit and the text of the hook's line.
NO_WAKE_ROW = (
    '{"after_boot": "", "boot_id_build": "1ae286b8a3db7747", "boot_id_wake": "", "build_s": null, "cell": "K4.P2.adopt", '
    '"cell_seq": 1, "cgroup_kill": "", "checks_failed": {"agent_id": 0, "split": 0}, "commit_reached": false, "control": false, '
    '"control_ok": false, "coordinator": "", "data_kept": "t/c01-t0001", "defect": true, "disk_gen": 1, "disk_redo": false, '
    '"disk_redo_tmp": true, "effects_ahead": 0, "effects_answered_again": 0, "effects_applied": 6, "effects_doubles": 0, '
    '"effects_doubles_after_no_answer": 0, "effects_doubles_after_rollback": 0, "effects_doubles_other": 0, "effects_no_answer": 0, '
    '"effects_requests": 6, "effects_retry_failed": 0, "effects_torn_lines": 0, "exp": "DRY", "external_rc": null, "files_fitted": 0, '
    '"freeze_rollbacks": null, "gone_mono_ms": 0, "hook": "P2", "hook_mono_ms": 752960050.488865, '
    '"interrupt_mono_ms": 752960062.871712, "interrupt_what": "the external command of K4", "interrupts": 1, "kind": "K4", '
    '"leftover_after": 0, "leftover_after_names": [], "leftover_unproved": 0, "leftovers_ended": 0, "leftovers_ended_names": [], '
    '"load": "none", "lost_period_marks": false, "n_frozen": 2, "n_live": 1, "n_recent": 0, "order_ok": true, "orphan": "", '
    '"outcomes": {"frozen": {"no_wake": 2}, "live": {"no_wake": 1}, "target": {"no_wake": 1}}, "patch_sha": "", "policy": "adopt", '
    '"rebooted": true, "rollback_wakes": null, "run_id": "e3crash-113a21326d1c4ae3", "schema": "copack-e3-crash-trial/1", '
    '"slot_left": true, "snapshots_adopted": null, "snapshots_set_aside": null, "standin_boot": true, '
    '"started_utc": "2026-12-21T15:57:41Z", "step": "fdatasync journal", "target": "a004", "target_detail": "no line of a wake", '
    '"target_outcome": "no_wake", "trial": 1, "trial_id": "c01-t0001", "variant": "", "void": false, "void_defect": false, '
    '"void_why": "", "wake_rc": 1, "wake_s": 0.075, "wall_s": null}')
NO_WAKE_AGENT = (
    '{"agent": "a001", "check_ok": false, "detail": "no line of a wake", "effect_no_answer": 0, "effect_top": 1, "file_agent": "", '
    '"file_bytes": "", "file_n": "", "flagged": false, "mark_committed": 1, "mark_ram": 1, "outcome": "no_wake", "retry_reply": "", '
    '"retry_step": null, "role": "frozen", "run_id": "e3crash-113a21326d1c4ae3", "schema": "copack-e3-crash-agent/1", '
    '"snapshot_gen": null, "sum": "", "sum_expected": "", "trial_id": "c01-t0001", "var_agent": "", "var_n": "", "void": false, '
    '"wake_error": "", "wake_ms": null, "wake_timed_out": false, "woke": false}')


def script(name: str):
    spec = importlib.util.spec_from_file_location("e3_" + name, REPO / "scripts" / "e3" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- made-up rows of the load plan ----------------------------------------------------------------------------------

def freeze(window: float | None = 15.0, seq: int = 1, budget: int = 250, **more: object) -> dict:
    """One freeze line. window None: the freeze did not commit."""
    at = 500000.0 + 100.0 * seq
    line = {"schema": e3.FREEZES_SCHEMA, "run_id": "r1", "agent_id": f"agent_{seq}", "gen": 2, "kill_mono_ms": at,
            "durable_mono_ms": at + 20.0 if window is not None else 0, "durable_exact": window is not None,
            "committed": window is not None, "seq": seq, "exit_mono_ms": at + 2.0, "exit_exact": True,
            "exit_window_ms": window, "helper_start_mono_ms": at + 3.0, "gate_budget_ms": budget, "gate_budget_spent": False}
    line.update(more)
    return line


def freezes(windows: list[float | None], budget: int = 250) -> list[dict]:
    return [freeze(w, seq, budget) for seq, w in enumerate(windows, 1)]


def run_folder(root: Path, cell: str, run: int, lines: list[dict], *, sub: str = "", **meta: object) -> Path:
    """One run folder of the runner: cell.json, and the density run's freeze file below it."""
    spec = next(c for c in CFG["window"]["cells"] if c["id"] == cell)
    folder = root / sub / f"{cell}-run{run}"
    (folder / "runs").mkdir(parents=True)
    cell_file = {"schema": e3.RUN_CELL_SCHEMA, "cell": cell, "run": run, "merge_gate_budget_ms": float(spec["budget_ms"]),
                 "counts": True, "counts_why": "made up", "command_rc": 0, "timed_out": False, "command_stop_mono_ms": 0}
    cell_file.update(meta)
    (folder / "cell.json").write_text(json.dumps(cell_file), encoding="utf-8")
    (folder / "runs" / e3.FREEZES_FILE).write_text("".join(json.dumps(ln) + "\n" for ln in lines), encoding="utf-8")
    return folder


def idle_runs(root: Path, medians: tuple[float, ...] = (10.0, 12.0, 14.0), n: int = 20) -> None:
    for run, m in enumerate(medians, 1):
        run_folder(root, "C0", run, freezes([m] * n))


def window_of(root: Path) -> e3.Window:
    runs, ignored = e3.read_load_runs(root, CFG)
    return e3.analyse_window(runs, CFG, ignored)


def cell_of(win: e3.Window, cell: str) -> e3.WindowCell:
    return next(c for c in win.cells if c.spec["id"] == cell)


# --- made-up rows of the crash plan ---------------------------------------------------------------------------------

N_FROZEN, N_RECENT, N_LIVE = 3, 1, 2


def trial_rows(cell: str, number: int, *, target: str = "", frozen: str = "", live: str | list[str] = "", marks: object = False,
               void: str = "", run_id: str = "run1", exp: str = "E62", loss: dict[str, str | None] | None = None,
               flagged: tuple[str, ...] = (), committed: int = 1, load: object = "none", **more: object) -> tuple[dict, list[dict]]:
    """One trial's row and its agents' rows, as the crash driver writes them. `loss`: role -> restart_loss."""
    kind, hook, variant, policy = e3.parse_cell(cell)
    crash = kind not in ("none", "K1")
    frozen = frozen or ("fresh" if policy == "default" else "new")
    lives = live if isinstance(live, list) else [live or ("fresh" if policy == "default" else "old_silent" if crash else "new")] * N_LIVE
    target = target or ("fresh" if policy == "default" else "old_silent" if crash and hook != "P3" else
                        "old_reported" if (kind, hook) == ("K1", "P2") else "new")
    roles = ["frozen"] * (N_FROZEN - N_RECENT) + ["recent"] * N_RECENT + ["live"] * N_LIVE + ["target"]
    gave = [frozen] * N_FROZEN + lives + [target]
    trial_id = f"c01-t{number:04d}"
    agents, outcomes = [], {}
    for k, (role, outcome) in enumerate(zip(roles, gave), 1):
        top = 1 if role in ("frozen", "recent") else 2
        mark = {"new": top, "new_flagged": top, "old_reported": top - 1, "old_silent": top - 1, "committed_lost": top - 1}.get(outcome, 0)
        row = {"schema": e3.AGENT_SCHEMA, "run_id": run_id, "trial_id": trial_id, "void": bool(void), "agent": f"a{k:03d}",
               "role": role, "mark_ram": top, "mark_committed": committed, "outcome": "" if void else outcome,
               "flagged": outcome in ("old_reported", "new_flagged") or role in flagged, "effect_top": top,
               "var_n": str(mark) if mark or outcome.startswith(("new", "old")) else "-"}
        if loss is not None:
            row[e3.RESTART_LOSS] = loss.get(role)
        agents.append(row)
        if not void:
            outcomes.setdefault(role, {})[outcome] = outcomes.get(role, {}).get(outcome, 0) + 1
    back = sum(1 for o in gave if o in e3.WENT_BACK)
    control = e3.is_control(kind, hook, policy)
    row = {"schema": e3.TRIAL_SCHEMA, "run_id": run_id, "exp": exp, "trial_id": trial_id, "cell": cell, "kind": kind, "hook": hook,
           "variant": variant, "policy": policy, "n_frozen": N_FROZEN, "n_recent": N_RECENT, "n_live": N_LIVE, "void": bool(void),
           "void_why": void, "hook_mono_ms": 600000.5, "outcomes": {} if void else outcomes,
           "target_outcome": "" if void else target, "checks_failed": {"split": 0, "agent_id": 0},
           "defect": any(o in e3.DEFECTS for o in gave) and not void, "control": control,
           "control_ok": bool(control and target == "new" and not void), "leftover_after": 0, "rebooted": kind in e3.EXTERNAL_KINDS,
           "effects_ahead": 0 if void else back, "effects_doubles": 0 if void else back,
           "effects_doubles_after_rollback": 0 if void else back, "effects_doubles_after_no_answer": 0,
           "effects_doubles_other": 0, "effects_no_answer": 0, "effects_retry_failed": 0, "effects_torn_lines": 0,
           e3.MARKS_KEY: marks, "load": load, "boot_id_build": "b1b1b1b1b1b1b1b1",
           "boot_id_wake": "b2b2b2b2b2b2b2b2" if kind in e3.EXTERNAL_KINDS else "b1b1b1b1b1b1b1b1", e3.VOID_DEFECT: False,
           e3.WAKE_RC: 0 if crash and not void else None}
    row.update(more)
    return row, agents


def crash_folder(root: Path, made: list[tuple[dict, list[dict]]], sub: str = "crash", cells: list[dict] | None = None,
                 planned: dict[str, int] | None = None) -> Path:
    """The driver's three files. The cell file holds every cell of the rows, each planned as often as it ran, and the
    cells of `planned` (cell: trials planned) on top; `cells` replaces it with the driver's own cell rows."""
    folder = root / sub
    folder.mkdir(parents=True, exist_ok=True)
    if cells is None:
        count: dict[str, int] = {}
        for t, _ in made:
            count[t["cell"]] = count.get(t["cell"], 0) + 1
        for cell, n in (planned or {}).items():
            count[cell] = count.get(cell, 0) + n
        cells = [{"schema": e3.CELL_SCHEMA, "cell": cell, "cell_seq": seq, "trials_planned": n,
                  "trials_run": sum(1 for t, _ in made if t["cell"] == cell)} for seq, (cell, n) in enumerate(count.items(), 1)]
    (folder / e3.CELLS_FILE).write_text("".join(json.dumps(c) + "\n" for c in cells), encoding="utf-8")
    (folder / e3.TRIALS_FILE).write_text("".join(json.dumps(t) + "\n" for t, _ in made), encoding="utf-8")
    (folder / e3.AGENTS_FILE).write_text("".join(json.dumps(a) + "\n" for _, rows in made for a in rows), encoding="utf-8")
    return folder


def plan(*cells: tuple[str, int] | tuple[str, int, dict]) -> list[tuple[dict, list[dict]]]:
    made, number = [], 0
    for cell, count, *more in cells:
        for _ in range(count):
            number += 1
            made.append(trial_rows(cell, number, **(more[0] if more else {})))
    return made


def cells_of(made: list[tuple[dict, list[dict]]]) -> list[e3.OutCell]:
    with tempfile.TemporaryDirectory() as d:
        crash_folder(Path(d), made)
        return e3.analyse_outcomes(e3.read_crash(d))


def macros_of(root: Path) -> dict[str, str]:
    return {n["macro"]: n["printed"] for n in e3.numbers(e3.analyse(root, CFG))}


def build(made: list | None = None, fill=None) -> tuple[int, dict[str, str], str, str]:
    """The command on made-up rows: its exit code, the macros of its numbers file, its report and what it said on a refusal."""
    with tempfile.TemporaryDirectory() as d:
        root, out = Path(d) / "runs", Path(d) / "out"
        root.mkdir()
        if made is not None:
            crash_folder(root, made)
        if fill is not None:
            fill(root)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
            code = e3.main(["--runs", str(root), "--out", str(out)])
        tex = (out / "numbers_e3.tex").read_text(encoding="utf-8") if (out / "numbers_e3.tex").is_file() else ""
        report = (out / "e3_report.txt").read_text(encoding="utf-8") if (out / "e3_report.txt").is_file() else ""
        return code, dict(re.findall(r"^\\newcommand\{\\(\w+)\}\{([^{}]*)\}", tex, flags=re.M)), report, err.getvalue()


def made_up_run(root: Path) -> None:
    """A whole run: every cell of the load plan, and every row of the paper's outcome table."""
    idle_runs(root, n=60)
    run_folder(root, "C1", 1, freezes([16.0] * 60))
    for run in (1, 2, 3):
        run_folder(root, "C2", run, freezes([30.0 + run] * 60))
        run_folder(root, "C3", run, freezes([200.0 + run] * 60))
    run_folder(root, "C3-coded", 1, freezes([900.0] * 60, budget=0))
    run_folder(root, "C4", 1, freezes([270.0] * 30), timed_out=True, command_stop_mono_ms=900000.0)
    run_folder(root, "C4-coded", 1, freezes([None] * 4 + [300.0], budget=0), timed_out=True, command_stop_mono_ms=900000.0)
    run_folder(root, "C0-dense", 1, freezes([8.0] * 60))
    rows = []
    for r in CFG["outcomes"]["rows"]:
        more = {"marks": True, "loss": {"live": "live_period", "target": "live_period"}} if r["marks"] else {}
        if r["cell"] == "K3.P3.adopt":
            more["target"] = "new"
        rows.append((r["cell"], 4, more))
    crash_folder(root, plan(*rows))


# --- the entry ------------------------------------------------------------------------------------------------------

class TestTheEntry(unittest.TestCase):
    def test_the_cells_are_those_of_the_runners_plan(self) -> None:
        planned = json.loads((REPO / "scripts" / "e3" / "cells.json").read_text(encoding="utf-8"))["cells"]
        mine = {c["id"]: c for c in CFG["window"]["cells"]}
        self.assertEqual(list(mine), list(planned))
        for name, cell in planned.items():
            self.assertEqual((mine[name]["load"], mine[name]["budget_ms"], mine[name]["runs"]),
                             (cell["load"], cell["merge_gate_budget_ms"], cell["runs"]))

    def test_the_fixed_names_are_those_of_the_driver_the_runner_and_the_cell_report(self) -> None:
        from benchmarks import e3_crash as driver
        self.assertEqual(e3.KINDS, driver.OWN_KINDS + driver.EXTERNAL_KINDS)
        self.assertEqual((e3.EXTERNAL_KINDS, e3.HOOKS, e3.VARIANTS, e3.POLICIES, e3.ROLES),
                         (driver.EXTERNAL_KINDS, driver.HOOKS, driver.VARIANTS, tuple(driver.POLICIES), driver.ROLES))
        self.assertEqual((e3.OUTCOMES, e3.DEFECTS, e3.WENT_BACK, e3.PRINTED),
                         (driver.OUTCOMES, driver.DEFECTS, driver.WENT_BACK, driver.PRINTED))
        self.assertEqual((e3.PRINTED[e3.NO_WAKE], e3.PRINTED[e3.FRESH_REPORTED]), ("no wake (defect)", "fresh, reported"))
        row = inspect.getsource(driver)  # the keys of a trial row that this module needs are written by the driver
        for key in e3.TRIAL_KEYS + (e3.STANDIN_BOOT, e3.FALSE_REPORT, e3.RESTART_LOSS, e3.LOSS_GEN):
            self.assertIn(f'"{key}"', row, key)
        self.assertEqual((e3.TRIALS_FILE, e3.TRIAL_SCHEMA, e3.AGENTS_FILE, e3.AGENT_SCHEMA),
                         (driver.TRIALS_FILE, driver.TRIAL_SCHEMA, driver.AGENTS_FILE, driver.AGENT_SCHEMA))
        for kind in e3.KINDS:
            for hook in ("",) + e3.HOOKS:
                for policy in ("",) + e3.POLICIES:
                    self.assertEqual(e3.is_control(kind, hook, policy), driver.is_control(kind, hook, policy), (kind, hook, policy))
        report, runner = script("cell_report"), script("run_cell")
        self.assertEqual((e3.FREEZES_FILE, e3.FREEZES_SCHEMA, e3.STOP_STAMPS), (report.FREEZES_FILE, report.FREEZES_SCHEMA, report.STAMPS))
        self.assertEqual(CFG["window"]["min_committed_pct"], 100 * report.MIN_COMMITTED_SHARE)
        self.assertEqual(e3.RUN_CELL_SCHEMA, runner.SCHEMA)

    def test_a_wrong_entry_is_refused(self) -> None:
        def broken(change) -> dict:
            cfg = copy.deepcopy(CFG)
            change(cfg)
            return cfg
        for change in (lambda c: c.pop("sentences"), lambda c: c.update(more=1), lambda c: c["window"].update(idle_cell="C2"),
                       lambda c: c["window"].update(min_idle_runs=1), lambda c: c["window"].update(min_committed_pct=0),
                       lambda c: c["window"]["cells"][1].update(token="Idle"), lambda c: c["window"]["cells"][1].update(token="R2"),
                       lambda c: c["window"]["cells"][1].update(budget_ms=2.5), lambda c: c["sentences"].update(least_count=0),
                       lambda c: c["sentences"].update(least_count_why=""), lambda c: c["outcomes"]["tokens"]["kinds"].pop("K5"),
                       lambda c: c["outcomes"]["rows"].append(dict(c["outcomes"]["rows"][0])),
                       lambda c: c["outcomes"]["rows"][0].update(cell="K9.P1")):
            with self.assertRaises(e3.E3Error):
                e3.check_config(broken(change))

    def test_the_main_build_loads_the_config_and_skips_the_entry(self) -> None:
        cfg = new_numbers.load_config(e3.CONFIG_FILE)
        self.assertNotIn("recovery", cfg.experiments)

    def test_the_least_count_is_in_the_entry_with_its_reason(self) -> None:
        self.assertEqual(CFG["sentences"]["least_count"], 3)
        self.assertIn("proposal", CFG["sentences"]["least_count_why"].lower())


# --- Table 1 --------------------------------------------------------------------------------------------------------

class TestTheWindow(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def report(self) -> str:
        return e3.report(e3.analyse(self.root, CFG))

    def test_a_run_counts_only_if_its_load_reached_its_rate(self) -> None:
        idle_runs(self.root)
        run_folder(self.root, "C2", 1, freezes([30.0] * 20))
        run_folder(self.root, "C2", 2, freezes([99.0] * 20), counts=False, counts_why="the load did not reach its set rate")
        cell = cell_of(window_of(self.root), "C2")
        self.assertEqual(([r.folder for r in cell.counted], cell.freezes, cell.median), (["C2-run1"], 20, 30.0))
        self.assertEqual(macros_of(self.root)["NumRecWinSyncWritesRuns"], "1 of 3")
        self.assertIn("C2-run2 does not count: the load did not reach its set rate", self.report())

    def test_a_run_with_no_load_counts_only_with_code_0_and_no_cut(self) -> None:
        run_folder(self.root, "C0", 1, freezes([10.0] * 20))
        run_folder(self.root, "C0", 2, freezes([12.0] * 20), command_rc=1)
        run_folder(self.root, "C0", 3, freezes([14.0] * 20), timed_out=True)
        run_folder(self.root, "C4", 1, freezes([20.0] * 20), timed_out=True)  # a cell with a load may be cut: its plan cuts it
        win = window_of(self.root)
        self.assertEqual([r.folder for r in cell_of(win, "C0").counted], ["C0-run1"])
        self.assertEqual(len(cell_of(win, "C4").counted), 1)
        self.assertIsNone(win.margin)  # one idle run is no spread

    def test_the_share_that_committed_at_its_edge(self) -> None:
        idle_runs(self.root)
        run_folder(self.root, "C2", 1, freezes([30.0] * 95 + [None] * 5))  # exactly 95%
        run_folder(self.root, "C3", 1, freezes([30.0] * 94 + [None] * 6))  # below
        win = window_of(self.root)
        self.assertEqual((cell_of(win, "C2").state, cell_of(win, "C3").state), ("window", "share"))
        made = macros_of(self.root)
        self.assertEqual((made["NumRecWinSyncWritesNotCommitted"], made["NumRecWinGateAroundNotCommitted"]), ("5 of 100", "6 of 100"))
        self.assertIn("NumRecWinSyncWritesMedianMs", made)
        for suffix in ("MedianMs", "PNineFiveMs", "Timed", "RunsAbove", "MaxMs"):
            self.assertNotIn("NumRecWinGateAround" + suffix, made)

    def test_the_values_of_a_freeze_that_did_not_commit_or_has_no_exact_stamp_are_in_no_window(self) -> None:
        idle_runs(self.root)
        lines = freezes([30.0] * 20) + [freeze(None, 21, exit_window_ms=5000.0, durable_exact=True), freeze(7000.0, 22, exit_exact=False),
                                        freeze(8000.0, 23, durable_exact=False)]
        run_folder(self.root, "C1", 1, lines)
        cell = cell_of(window_of(self.root), "C1")
        self.assertEqual((cell.freezes, cell.not_committed, len(cell.values), max(cell.values), cell.longest), (23, 1, 20, 30.0, 30.0))

    def test_the_least_counts_of_a_median_and_of_a_p95(self) -> None:
        idle_runs(self.root, n=58)
        run_folder(self.root, "C1", 1, freezes([20.0] * 5))
        run_folder(self.root, "C2", 1, freezes([20.0] * 6))
        run_folder(self.root, "C3", 1, freezes([20.0] * 59))
        run_folder(self.root, "C4", 1, freezes([20.0] * 58))
        win = window_of(self.root)
        self.assertEqual((cell_of(win, "C1").median, cell_of(win, "C1").longest), (None, 20.0))  # the longest is a fact at any count
        self.assertEqual((cell_of(win, "C2").median, cell_of(win, "C2").p95), (20.0, None))
        self.assertEqual((cell_of(win, "C3").p95, cell_of(win, "C4").p95), (20.0, None))
        self.assertEqual((len(cell_of(win, "C0").values), cell_of(win, "C0").p95), (174, 14.0))  # the idle cell's three runs are pooled

    def test_a_quantile_is_the_nearest_rank(self) -> None:
        self.assertEqual((e3.quantile([float(v) for v in range(1, 101)], 0.5), e3.quantile([float(v) for v in range(1, 101)], 0.95)), (50.0, 95.0))
        self.assertEqual((e3.quantile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0.5), e3.quantile([300.0, 1.0, 200.0, 2.0, 100.0, 3.0], 0.5)), (3.0, 3.0))
        self.assertEqual((e3.quantile([10.0] * 56 + [5000.0] * 3, 0.95), e3.quantile([10.0] * 57 + [5000.0] * 2, 0.95)), (5000.0, 10.0))
        self.assertEqual((e3.quantile([7.0], 0.5), e3.quantile([7.0], 0.95), e3.quantile([1.0, 9.0], 0.5)), (7.0, 7.0, 1.0))
        report = script("cell_report")
        for values in ([float(v) for v in range(1, 101)], [1.0, 2.0, 3.0, 100.0, 200.0, 300.0], [5.0, 1.0, 4.0]):
            self.assertEqual(e3.quantile(values, 0.5), sorted(values)[-(-len(values) // 2) - 1])
            if len(values) % 2:  # the cell report's rank is the same for an odd count
                self.assertEqual(e3.quantile(values, 0.5), report.percentile(values, 50))

    def test_the_median_the_p95_and_the_longest_are_those_of_the_pooled_freezes(self) -> None:
        idle_runs(self.root)
        run_folder(self.root, "C2", 1, freezes([float(v) for v in range(1, 51)]))
        run_folder(self.root, "C2", 2, freezes([float(v) for v in range(51, 101)]))
        cell = cell_of(window_of(self.root), "C2")
        self.assertEqual((cell.median, cell.p95, cell.longest), (50.0, 95.0, 100.0))  # each is the window of one freeze
        made = macros_of(self.root)
        self.assertEqual([made["NumRecWinSyncWrites" + s] for s in ("MedianMs", "PNineFiveMs", "MaxMs", "Timed")], ["50.0", "95.0", "100", "100"])

    def test_the_margin_is_the_spread_of_the_idle_runs_and_a_run_is_above_only_past_it(self) -> None:
        idle_runs(self.root)  # medians 10, 12, 14: margin 4, so above starts past 18
        run_folder(self.root, "C1", 1, freezes([18.0] * 20))
        run_folder(self.root, "C2", 1, freezes([18.1] * 20))
        run_folder(self.root, "C2", 2, freezes([18.0] * 20))
        run_folder(self.root, "C3", 1, freezes([18.1] * 20))
        run_folder(self.root, "C3", 2, freezes([40.0] * 20))
        run_folder(self.root, "C4", 1, freezes([5.0] * 20))
        win = window_of(self.root)
        self.assertEqual(win.margin, 4.0)
        self.assertEqual({c.spec["id"]: (c.runs_above, c.runs_compared) for c in win.cells if c.runs_compared},
                         {"C1": (0, 1), "C2": (1, 2), "C3": (2, 2), "C4": (0, 1)})
        self.assertIsNone(cell_of(win, "C0").runs_compared)
        made = macros_of(self.root)
        self.assertEqual((made["NumRecWinIdleMarginMs"], made["NumRecWinGateAroundRunsAbove"], made["NumRecWinSyncWritesRunsAbove"]),
                         ("4.0", "2 of 2", "1 of 2"))
        self.assertNotIn("NumRecWinIdleRunsAbove", made)
        self.assertIn("1 of 2 run(s) above the idle cell", self.report())

    def test_fewer_than_two_idle_runs_give_no_margin_and_no_comparison(self) -> None:
        run_folder(self.root, "C0", 1, freezes([10.0] * 20))
        run_folder(self.root, "C2", 1, freezes([90.0] * 20))
        win = window_of(self.root)
        self.assertEqual((win.margin, cell_of(win, "C2").runs_compared, cell_of(win, "C2").median), (None, None, 90.0))
        self.assertIn("No margin", self.report())

    def test_two_idle_runs_are_enough_for_a_margin(self) -> None:
        idle_runs(self.root, medians=(10.0, 13.0))
        run_folder(self.root, "C2", 1, freezes([16.1] * 20))
        win = window_of(self.root)
        self.assertEqual((win.margin, cell_of(win, "C2").runs_above), (3.0, 1))

    def test_a_margin_of_0_compares_nothing(self) -> None:
        idle_runs(self.root, medians=(10.0, 10.0))
        run_folder(self.root, "C2", 1, freezes([10.01] * 6))
        win = window_of(self.root)
        self.assertEqual((win.margin, cell_of(win, "C2").runs_compared, cell_of(win, "C2").median), (0.0, None, 10.01))
        self.assertNotIn("NumRecWinSyncWritesRunsAbove", macros_of(self.root))
        self.assertIn("The margin is 0", self.report())
        self.assertIn("not compared with the idle cell", self.report())

    def test_a_run_too_small_for_a_median_leaves_its_cell_without_a_comparison(self) -> None:
        idle_runs(self.root)
        run_folder(self.root, "C2", 1, freezes([90.0] * 20))
        run_folder(self.root, "C2", 2, freezes([90.0] * 5))
        run_folder(self.root, "C3", 1, freezes([90.0] * 20))
        run_folder(self.root, "C3", 2, freezes([90.0] * 6))  # the least count: this run has a median
        win = window_of(self.root)
        self.assertEqual((cell_of(win, "C2").runs_compared, cell_of(win, "C2").median), (None, 90.0))
        self.assertEqual((cell_of(win, "C3").runs_above, cell_of(win, "C3").runs_compared), (2, 2))

    def test_a_freeze_of_an_idle_cell_that_did_not_commit_stops_the_table(self) -> None:
        for cell, more in (("C0", {}), ("C0", {"counts": False}), ("C0-dense", {})):
            with self.subTest(cell=cell, more=more), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                run_folder(root, "C0", 1, freezes([10.0] * 20))
                run_folder(root, "C0", 2, freezes([12.0] * 20))
                run_folder(root, "C2", 1, freezes([30.0] * 20))
                run_folder(root, cell, 3 if cell == "C0" else 1, freezes([10.0] * 19 + [None]), **more)
                win = window_of(root)
                self.assertEqual((win.stop, win.stop_freezes, {c.state for c in win.cells}), (1, 1, {"stop"}))
                made = macros_of(root)
                self.assertEqual(sorted(m for m in made if m.startswith("NumRecWin")),
                                 ["NumRecWinCutLines", "NumRecWinTableStop", "NumRecWinTableStopEmptyRuns", "NumRecWinTableStopFreezes"])
                self.assertEqual((made["NumRecWinTableStopFreezes"], made["NumRecWinTableStopEmptyRuns"]), ("1", "0"))
                out = root / "out"
                with redirect_stdout(io.StringIO()) as text:
                    self.assertEqual(e3.main(["--runs", str(root), "--out", str(out)]), 4)
                self.assertIn("STOP: 1 freeze(s) of a cell with no load did not commit", text.getvalue())

    def test_a_run_that_counts_and_has_no_freeze_is_named_and_is_no_run_that_counts(self) -> None:
        idle_runs(self.root)
        run_folder(self.root, "C2", 1, freezes([40.0] * 20))
        run_folder(self.root, "C2", 2, [])
        (run_folder(self.root, "C2", 3, []) / "runs" / e3.FREEZES_FILE).unlink()
        win = window_of(self.root)
        cell = cell_of(win, "C2")
        self.assertEqual(([r.folder for r in cell.counted], [r.folder for r in cell.empty], cell.runs_compared, win.stop), (["C2-run1"], ["C2-run2", "C2-run3"], 1, 0))
        made = macros_of(self.root)
        self.assertEqual((made["NumRecWinSyncWritesRuns"], made["NumRecWinSyncWritesEmptyRuns"]), ("1 of 3", "2"))
        self.assertIn("1 of 3 planned run(s) count; C2-run2: no freeze; C2-run3: no freeze", self.report())

    def test_an_idle_run_that_counts_and_has_no_freeze_stops_the_table(self) -> None:
        idle_runs(self.root)
        run_folder(self.root, "C2", 1, freezes([40.0] * 20))
        (self.root / "C0-run3" / "runs" / e3.FREEZES_FILE).write_text("", encoding="utf-8")
        win = window_of(self.root)
        self.assertEqual((win.stop, win.stop_freezes, win.stop_empty, {c.state for c in win.cells}), (1, 0, ["C0-run3"], {"stop"}))
        code, made, report, _ = build(fill=lambda r: shutil.copytree(self.root, r, dirs_exist_ok=True))
        self.assertEqual((code, made["NumRecWinTableStopEmptyRuns"], made["NumRecWinTableStopFreezes"]), (4, "1", "0"))
        self.assertNotIn("NumRecWinIdleRuns", made)
        self.assertIn("STOP: C0-run3: no freeze", report)
        meta = json.loads((self.root / "C0-run3" / "cell.json").read_text(encoding="utf-8"))
        (self.root / "C0-run3" / "cell.json").write_text(json.dumps({**meta, "command_rc": 1}), encoding="utf-8")
        self.assertEqual(window_of(self.root).stop, 0)  # an idle run that does not count is no baseline, and stops nothing

    def test_a_freeze_of_a_cell_with_a_load_that_did_not_commit_is_a_result(self) -> None:
        idle_runs(self.root)
        run_folder(self.root, "C2", 1, freezes([30.0] * 19 + [None]))
        win = window_of(self.root)
        self.assertEqual((win.stop, cell_of(win, "C2").state, cell_of(win, "C2").not_committed), (0, "window", 1))

    def test_the_freezes_that_had_not_ended_before_the_runners_stop_are_left_out(self) -> None:
        run_folder(self.root, "C0", 1, freezes([10.0] * 20))
        run_folder(self.root, "C0", 2, freezes([12.0] * 20))
        lines = freezes([10.0] * 20) + [freeze(None, 21)]  # the last one, not committed: the stop may have ended it
        run_folder(self.root, "C0", 3, lines, counts=False, timed_out=True, command_stop_mono_ms=700000.0)
        late = freezes([20.0] * 20) + [freeze(20.0, 21, durable_mono_ms=700000.0),  # durable at the stop itself: it had ended
                                       freeze(20.0, 22, durable_mono_ms=800000.0), freeze(None, 23)]
        run_folder(self.root, "C4", 1, late, timed_out=True, command_stop_mono_ms=700000.0)
        win = window_of(self.root)
        self.assertEqual(win.stop, 0)
        cell = cell_of(win, "C4")
        self.assertEqual((cell.freezes, cell.not_committed, cell.runs[0].left_out), (21, 0, 2))
        self.assertIn("C4-run1: 2 freeze(s) left out that had not ended before the stop", self.report())
        self.assertIn("C0-run3: 1 freeze(s) left out that had not ended before the stop", self.report())

    def test_runs_as_coded_are_never_pooled_with_runs_under_the_budget(self) -> None:
        idle_runs(self.root)
        run_folder(self.root, "C3", 1, freezes([200.0] * 20))
        run_folder(self.root, "C3-coded", 1, freezes([900.0] * 20, budget=0))
        win = window_of(self.root)
        self.assertEqual((cell_of(win, "C3").median, cell_of(win, "C3-coded").median), (200.0, 900.0))
        made = macros_of(self.root)
        self.assertEqual((made["NumRecWinGateAroundMedianMs"], made["NumRecWinGateAroundCodedMedianMs"]), ("200", "900"))
        for wrong in ({"merge_gate_budget_ms": 0.0}, {"lines": freezes([900.0] * 20, budget=0)},
                      {"lines": [{k: v for k, v in freeze().items() if k != "gate_budget_ms"}]}):
            with self.subTest(wrong=sorted(wrong)), tempfile.TemporaryDirectory() as d:
                idle_runs(Path(d))
                lines = wrong.pop("lines", freezes([200.0] * 20))
                run_folder(Path(d), "C3", 1, lines, **wrong)
                with self.assertRaisesRegex(e3.E3Error, "never pooled"):
                    window_of(Path(d))

    def test_the_counts_are_those_of_the_cell_report(self) -> None:
        idle_runs(self.root)
        run_folder(self.root, "C2", 1, freezes([30.0] * 19 + [None]))
        run_folder(self.root, "C4", 1, freezes([20.0] * 20) + [freeze(None, 21)], timed_out=True, command_stop_mono_ms=700000.0)
        theirs = script("cell_report").build(self.root)
        mine = {r.folder: r for c in window_of(self.root).cells for r in c.runs}
        for r in theirs["runs"] + theirs["runs_as_coded"]:
            self.assertEqual((r["stats"]["freezes"], r["stats"]["not_committed"], r["left_out_at_stop"], r["stats"]["exit_window_ms"]["n"]),
                             (len(mine[r["folder"]].entries), mine[r["folder"]].not_committed, mine[r["folder"]].left_out,
                              len(mine[r["folder"]].values)))
        self.assertEqual(len(mine), 5)

    def test_what_is_not_a_run(self) -> None:
        idle_runs(self.root)
        run_folder(self.root, "C2", 1, freezes([30.0] * 20) + [{"schema": "another/1"}])
        shutil.copytree(self.root / "C2-run1", self.root / "kept-copy")
        shutil.copytree(self.root / "C2-run1", self.root / "C2-run2")  # the name of run 2 with the cell file of run 1
        (self.root / "e1").mkdir()
        (self.root / "e1" / "cell.json").write_text(json.dumps({"schema": "copack-e1-cell/1"}), encoding="utf-8")
        win = window_of(self.root)
        self.assertEqual((win.ignored, cell_of(win, "C2").runs[0].other_schema, cell_of(win, "C2").freezes, len(cell_of(win, "C2").runs)),
                         (["C2-run2", "kept-copy"], 1, 20, 1))
        self.assertIn("IGNORED: kept-copy", self.report())
        self.assertIn("C2-run1: 1 line(s) of another schema not read", self.report())

    def test_a_run_of_another_launch_is_never_pooled(self) -> None:
        idle_runs(self.root, n=60)
        run_folder(self.root, "C0", 4, freezes([30.0] * 60), sub="smoke")
        with self.assertRaisesRegex(e3.E3Error, "the run 4 of C0 is not one of the cell's 3 planned run"):
            window_of(self.root)
        shutil.rmtree(self.root / "smoke")
        run_folder(self.root, "C1", 0, freezes([30.0] * 60))
        with self.assertRaisesRegex(e3.E3Error, "the run 0 of C1 is not one of the cell's 1 planned run"):
            window_of(self.root)
        shutil.rmtree(self.root / "C1-run0")
        shutil.rmtree(self.root / "C0-run3")
        run_folder(self.root, "C0", 3, freezes([30.0] * 60), sub="smoke")  # it stands in for a run that the launch lacks
        with self.assertRaisesRegex(e3.E3Error, "lie in more than one folder \\(smoke, the folder itself\\)"):
            window_of(self.root)
        shutil.rmtree(self.root / "smoke")
        self.assertEqual(len(cell_of(window_of(self.root), "C0").counted), 2)
        with tempfile.TemporaryDirectory() as d:  # one folder below the root is one launch
            idle_runs(Path(d) / "launch")
            self.assertEqual(len(cell_of(window_of(Path(d)), "C0").counted), 3)

    def test_an_unknown_cell_a_run_twice_and_a_cell_file_without_a_key_are_refused(self) -> None:
        idle_runs(self.root)
        run_folder(self.root, "C0", 1, freezes([10.0] * 20), sub="again")
        with self.assertRaisesRegex(e3.E3Error, "is there twice"):
            window_of(self.root)
        shutil.rmtree(self.root / "again")
        folder = run_folder(self.root, "C2", 1, freezes([30.0] * 20))
        meta = json.loads((folder / "cell.json").read_text(encoding="utf-8"))
        (folder / "cell.json").write_text(json.dumps({k: v for k, v in meta.items() if k != "counts"}), encoding="utf-8")
        with self.assertRaisesRegex(e3.E3Error, "no key counts"):
            window_of(self.root)
        shutil.rmtree(folder)
        folder = self.root / "C9-run1"
        folder.mkdir()
        (folder / "cell.json").write_text(json.dumps({**meta, "cell": "C9"}), encoding="utf-8")
        with self.assertRaisesRegex(e3.E3Error, "not a cell of the entry"):
            window_of(self.root)

    def test_a_value_that_is_not_true_or_false_is_refused_and_never_read_as_true(self) -> None:
        cases = (({"counts": "false"}, None, "counts is 'false', not true or false"), ({"counts": 1}, None, "counts is 1, not true"),
                 ({"timed_out": "no"}, None, "timed_out is 'no', not true or false"), ({"command_rc": "0"}, None, "command_rc is '0'"),
                 ({"command_rc": True}, None, "command_rc is True"), ({"run": "1"}, None, "run is '1', not a count"),
                 ({}, {"committed": "false"}, "committed is 'false', not true or false"), ({}, {"durable_exact": 1}, "durable_exact is 1"),
                 ({}, {"exit_exact": None}, "exit_exact is None, not true or false"))
        for meta, line, text in cases:
            with self.subTest(text=text), tempfile.TemporaryDirectory() as d:
                idle_runs(Path(d))
                lines = freezes([40.0] * 20)
                lines[0].update(line or {})
                folder = run_folder(Path(d), "C2", 1, lines)
                if "run" in meta:
                    shutil.rmtree(folder)
                    folder = run_folder(Path(d), "C2", 1, lines)
                    made = json.loads((folder / "cell.json").read_text(encoding="utf-8"))
                    made["run"] = meta["run"]
                    (folder / "cell.json").write_text(json.dumps(made), encoding="utf-8")
                    self.assertEqual(window_of(Path(d)).ignored, ["C2-run1"])  # the text 1 is not the run 1 of the folder's name
                    continue
                made = json.loads((folder / "cell.json").read_text(encoding="utf-8"))
                (folder / "cell.json").write_text(json.dumps({**made, **meta}), encoding="utf-8")
                with self.assertRaisesRegex(e3.E3Error, text):
                    window_of(Path(d))
        with tempfile.TemporaryDirectory() as d:  # a line without the key is refused, and stops nothing by a guess
            idle_runs(Path(d))
            run_folder(Path(d), "C2", 1, [{k: v for k, v in freeze().items() if k != "committed"}])
            with self.assertRaisesRegex(e3.E3Error, "committed is None, not true or false"):
                window_of(Path(d))

    def test_a_window_below_0_and_a_committed_freeze_with_no_window_are_refused(self) -> None:
        for line, text in ((freeze(-5.0), "exit_window_ms is -5.0, below 0"), (freeze(15.0, exit_window_ms=None), "has no exit_window_ms")):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as d:
                idle_runs(Path(d))
                run_folder(Path(d), "C2", 1, freezes([40.0] * 9) + [line])
                with self.assertRaisesRegex(e3.E3Error, text):
                    window_of(Path(d))
        idle_runs(self.root)  # with no exact stamp, a line with no window is taken: it is in no window
        run_folder(self.root, "C2", 1, freezes([40.0] * 9) + [freeze(15.0, 10, exit_window_ms=None, exit_exact=False), freeze(0.0, 11)])
        self.assertEqual((cell_of(window_of(self.root), "C2").freezes, len(cell_of(window_of(self.root), "C2").values)), (11, 10))

    def test_the_text_of_a_cell_file_passes_the_leak_rule_or_the_build_is_refused(self) -> None:
        for why in ("see" + SOME_PATH, f"stamp {TWELVE}", "two\nlines"):
            with self.subTest(why=why[:8]), tempfile.TemporaryDirectory() as d:
                idle_runs(Path(d))
                run_folder(Path(d), "C2", 1, freezes([40.0] * 20), counts=False, counts_why=why)
                with self.assertRaisesRegex(e3.E3Error, "counts_why breaks the leak rule"):
                    window_of(Path(d))
        idle_runs(self.root)
        run_folder(self.root, "C2", 1, freezes([40.0] * 20), counts=False, counts_why=7)
        with self.assertRaisesRegex(e3.E3Error, "counts_why is 7, not a text"):
            window_of(self.root)

    def test_a_cut_last_line_of_a_freeze_file_is_skipped_named_and_counted(self) -> None:
        idle_runs(self.root)
        folder = run_folder(self.root, "C4", 1, freezes([40.0] * 20))
        with (folder / "runs" / e3.FREEZES_FILE).open("a", encoding="utf-8") as fh:
            fh.write('{"schema": "copack-density-fr')
        res = e3.analyse(self.root, CFG)
        cell = cell_of(res.window, "C4")
        self.assertEqual((cell.freezes, cell.runs[0].cut, {n["macro"]: n["printed"] for n in e3.numbers(res)}["NumRecWinCutLines"]), (20, 1, "1"))
        self.assertIn("NOTE: C4-run1: a last line of a freeze file that was cut is skipped", e3.report(res))
        self.assertIn("C4-run1: 1 cut last line(s) skipped", e3.report(res))
        text = (folder / "runs" / e3.FREEZES_FILE).read_text(encoding="utf-8").splitlines()
        (folder / "runs" / e3.FREEZES_FILE).write_text("\n".join(["{cut"] + text[:-1]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(e3.E3Error, "not a JSON line"):  # a cut line that is not the last one
            window_of(self.root)

    def test_the_parts_of_a_freeze_that_the_plan_asked_for(self) -> None:
        idle_runs(self.root)
        lines = [freeze(40.0, seq, scan_ms=10.0 + seq, prepare_sync_ms=20.0, commit_ms=2.5, freeze_wall_ms=300.0, io_gate_yields=4,
                        slot_bytes_at_kill=38273024, loss_window_ms=47.5) for seq in range(1, 8)]
        run_folder(self.root, "C2", 1, lines + [freeze(40.0, 8), freeze(40.0, 9, scan_ms=900.0, exit_exact=False)])
        made = macros_of(self.root)
        self.assertEqual([made["NumRecWinSyncWrites" + s] for s in ("ScanMsMedian", "PrepareSyncMsMedian", "CommitMsMedian", "FreezeMsMedian",
                                                                    "GateWaitsMedian", "SlotMibMedian", "ProcessEndMsMedian")],
                         ["14.0", "20.0", "2.5", "300", "4", "36.50", "7.5"])  # the 4th of the 7 values 11 to 17; 38273024 bytes
        slot = next(n for n in e3.numbers(e3.analyse(self.root, CFG)) if n["macro"] == "NumRecWinSyncWritesSlotMibMedian")
        self.assertEqual((slot["value"], slot["printed"]), ("36.5", "36.50"))  # MiB with two decimals in the CSV's value too
        self.assertIn("MiB that the diff slot held at the kill", slot["what"])
        self.assertNotIn("NumRecWinSyncWritesSlotBytesMedian", made)
        lines = [freeze(40.0, seq, slot_bytes_at_kill=42383400) for seq in range(1, 8)]  # 40.41996 MiB
        run_folder(self.root, "C1", 1, lines)
        self.assertEqual(macros_of(self.root)["NumRecWinReadsSlotMibMedian"], "40.42")
        slot = next(n for n in e3.numbers(e3.analyse(self.root, CFG)) if n["macro"] == "NumRecWinReadsSlotMibMedian")
        self.assertEqual((slot["value"], slot["printed"]), ("40.42", "40.42"))  # the CSV's value is the rounded one
        self.assertNotIn("NumRecWinIdleScanMsMedian", made)  # the idle lines of this run have no such key
        run_folder(self.root, "C3", 1, freezes([40.0] * 9) + [freeze(40.0, 10, scan_ms="12")])
        with self.assertRaisesRegex(e3.E3Error, "scan_ms is '12', not a number"):
            window_of(self.root)


# --- Table 2 --------------------------------------------------------------------------------------------------------

class TestTheOutcomes(unittest.TestCase):
    def test_a_void_trial_counts_nowhere(self) -> None:
        made = plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 2, {"void": "no_hook_line"}), ("K3.P2.adopt", 1, {"void": "interrupt_missed"}),
                    ("K4.P2.adopt", 1, {"void": "external_did_not_stop_host", "rebooted": False}))
        cells = cells_of(made)
        cell = cells[0]
        self.assertEqual((cell.t, cell.void, cell.agents(), cell.verdict), (3, {"no_hook_line": 2, "interrupt_missed": 1}, 18, "ok"))
        self.assertEqual((cells[1].t, cells[1].verdict, cells[1].void), (0, "void", {"external_did_not_stop_host": 1}))
        code, printed, _, _ = build(made)
        self.assertEqual((code, printed["NumRecOutStackKillBeforeCommitAdoptTrials"], printed["NumRecOutStackKillBeforeCommitAdoptVoid"],
                          printed["NumRecOutStackKillBeforeCommitAdoptTargetOldSilent"], printed["NumRecSentInterruptions"],
                          printed["NumRecOutVoidWithDefect"]), (0, "3", "3", "3", "3", "0"))
        self.assertEqual(printed["NumRecOutResetBeforeCommitAdoptVerdict"], "void")
        self.assertNotIn("NumRecOutResetBeforeCommitAdoptTargetNew", printed)

    def test_a_void_trial_that_carries_outcomes_or_a_defect_is_printed_by_itself_and_fails_its_cell(self) -> None:
        def void_with(change) -> list:
            row, agents = trial_rows("K3.P2.adopt", 1, target="mixed")
            row.update(void=True, void_why="interrupt_unproved", control_ok=False)
            for a in agents:
                a["void"] = True
            change(row, agents)
            return [(row, agents)] + plan(("K3.P2.adopt", 3))[1:]
        cases = {"outcomes in its row (mixed 1, new 3, old_silent 2)": lambda r, a: r.update(defect=False),
                 "defect true in its row": lambda r, a: r.update(outcomes={}),
                 "agent rows with mixed": lambda r, a: r.update(outcomes={}, defect=False),
                 "agent rows that do not say void": lambda r, a: (r.update(outcomes={}, defect=False), [x.update(void=False, outcome="new") for x in a])}
        for carries, change in cases.items():
            with self.subTest(carries=carries):
                code, p, report, _ = build(void_with(change))
                self.assertEqual((code, p["NumRecOutStackKillBeforeCommitAdoptVoidWithDefect"], p["NumRecOutVoidWithDefect"],
                                  p["NumRecOutStackKillBeforeCommitAdoptVerdict"], p["NumRecOutFailedCells"], p["NumRecOutFailedCellNames"],
                                  p["NumRecOutStackKillBeforeCommitAdoptTrials"], p["NumRecOutStackKillBeforeCommitAdoptDefectOutcomes"]),
                                 (3, "1", "1", "fail", "1", "K3.P2.adopt", "2", "0"))  # the void trial is still in no count of outcomes
                self.assertIn("VOID WITH A DEFECT: trial c01-t0001 (interrupt_unproved) carries", report)
                self.assertIn(carries, report)
                self.assertIn("FAILED: void trials with a defect: 1", report)
                self.assertNotIn("NumRecSentStackKillDefectBoundPct", p)
        row, agents = trial_rows("K4.P2.adopt", 1, void="external_did_not_stop_host", rebooted=False)
        agents[-1]["outcome"] = "no_wake"  # a cell with no trial that counts fails too
        code, p, report, _ = build([(row, agents)])
        self.assertEqual((code, p["NumRecOutResetBeforeCommitAdoptVerdict"], p["NumRecOutResetBeforeCommitAdoptTrials"]), (3, "fail", "0"))
        self.assertIn("carries agent rows with no_wake", report)
        self.assertIn("the cell's own counts leave the trial out", report)
        code, p, _, _ = build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "interrupt_unproved"})))
        self.assertEqual((code, p["NumRecOutVoidWithDefect"]), (0, "0"))  # a plain void trial: its agents say void and have no outcome
        made = plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "interrupt_unproved"}))
        for a, outcome in zip(made[3][1], ("new", "new", "new", "old_silent", "refused", "old_silent")):
            a["outcome"] = outcome  # as the driver writes them: void, with the outcome that the files give. None is a defect
        code, p, _, _ = build(made)
        self.assertEqual((code, p["NumRecOutVoidWithDefect"], p["NumRecOutStackKillBeforeCommitAdoptTrials"]), (0, "0", "3"))

    def test_agent_rows_with_no_trial_row_are_counted_and_named_with_their_outcomes(self) -> None:
        def cut_trial(defect: bool):
            def fill(root: Path) -> None:
                made = plan(("K3.P2.adopt", 3)) + [trial_rows("K3.P2.adopt", 4, target="mixed" if defect else "")]
                folder = crash_folder(root, made)
                text = (folder / e3.TRIALS_FILE).read_text(encoding="utf-8")
                (folder / e3.TRIALS_FILE).write_text(text[:-40], encoding="utf-8")  # the driver died in the trial's row
            return fill
        code, p, report, _ = build(fill=cut_trial(True))
        self.assertEqual((code, p["NumRecOutTrialsWithNoRow"], p["NumRecOutAgentRowsWithNoTrial"], p["NumRecOutAgentRowsWithNoTrialDefects"],
                          p["NumRecOutStackKillBeforeCommitAdoptTrials"], p["NumRecOutFailedCells"]), (3, "1", "6", "1", "3", "0"))
        self.assertIn("AGENT ROWS WITH NO TRIAL ROW: trial c01-t0004 (crash/e3-crash-agents.jsonl): 6 row(s): mixed 1, new 3, old_silent 2; "
                      "1 with a defect outcome", report)
        self.assertIn("NOTE: crash/e3-crash-trials.jsonl: a last line that was cut is skipped; trials with agent rows and no trial row "
                      "in this folder: c01-t0004", report)
        self.assertNotIn("DefectBoundPct", " ".join(p))
        code, p, report, _ = build(fill=cut_trial(False))
        self.assertEqual((code, p["NumRecOutAgentRowsWithNoTrial"], p["NumRecOutAgentRowsWithNoTrialDefects"]), (0, "6", "0"))
        self.assertIn("6 row(s): new 3, old_silent 3", report)

        def no_row(root: Path) -> None:  # no cut line: the rows of a trial that never got its row, in a file that is whole
            made = plan(("K3.P2.adopt", 3)) + [trial_rows("K3.P2.adopt", 77, target="no_wake")]
            folder = crash_folder(root, made)
            keep = (folder / e3.TRIALS_FILE).read_text(encoding="utf-8").splitlines()
            (folder / e3.TRIALS_FILE).write_text("\n".join(keep[:3]) + "\n", encoding="utf-8")
        code, p, report, _ = build(fill=no_row)
        self.assertEqual((code, p["NumRecOutAgentRowsWithNoTrialDefects"]), (3, "1"))
        self.assertIn("trial c01-t0077", report)
        self.assertNotIn("NOTE:", report)
        code, p, _, _ = build(plan(("K3.P2.adopt", 3)))
        self.assertEqual((code, p["NumRecOutTrialsWithNoRow"], p["NumRecOutAgentRowsWithNoTrial"]), (0, "0", "0"))

        def thirty(outcome: str):  # 30 clean kills, and the rows of a 31st trial that has no trial row
            def fill(root: Path) -> None:
                made = plan(("K3.P2.adopt", 30)) + [trial_rows("K3.P2.adopt", 31, target=outcome)]
                folder = crash_folder(root, made)
                keep = (folder / e3.TRIALS_FILE).read_text(encoding="utf-8").splitlines()
                (folder / e3.TRIALS_FILE).write_text("\n".join(keep[:30]) + "\n", encoding="utf-8")
            return fill
        self.assertNotIn("NumRecSentStackKillDefectBoundPct", build(fill=thirty("mixed"))[1])  # no bound beside a defect of no cell
        self.assertEqual(build(fill=thirty("old_silent"))[1]["NumRecSentStackKillDefectBoundPct"], "9.6")

    def test_the_target_is_counted_in_trials_and_each_other_role_in_agents_of_each_trial(self) -> None:
        made = plan(("K2.P2.cont.adopt", 2, {"target": "new"}), ("K2.P2.cont.adopt", 3),
                    ("K2.P2.cont.adopt", 1, {"live": ["old_silent", "refused"]}))
        cell = cells_of(made)[0]
        self.assertEqual((sum(cell.per_trial("target", "new")), sum(cell.per_trial("target", "old_silent"))), (2, 4))
        self.assertEqual((e3.each_of(cell.per_trial("frozen", "new")), e3.each_of(cell.per_trial("recent", "new")),
                          e3.each_of(cell.per_trial("live", "old_silent")), e3.each_of(cell.per_trial("live", "refused"))),
                         ("2 in each of 6", "1 in each of 6", "1 to 2 in each of 6", "0 to 1 in each of 6"))
        _, printed, report, _ = build(made)
        stem = "NumRecOutCoordKillBeforeCommitContAdopt"
        self.assertEqual((printed[stem + "TargetNew"], printed[stem + "TargetOldSilent"], printed[stem + "LiveOldSilent"],
                          printed[stem + "LiveRefused"], printed[stem + "LiveFresh"], printed[stem + "TargetNotServed"],
                          printed[stem + "LiveOldSilentInEach"], printed[stem + "FrozenNewInEach"], printed[stem + "LiveFreshInEach"]),
                         ("2", "4", "1 to 2 in each of 6", "0 to 1 in each of 6", "0 in each of 6", "0", "1 to 2", "2", "0"))
        self.assertIn("target: old, silent: 4 of 6 trial(s)", report)
        self.assertIn("frozen: new: 2 agents in each of 6 trials", report)
        self.assertIn("live: old, silent: 1 to 2 agents in each of 6 trials", report)

    def test_what_marks_a_cell_as_failed_is_printed_by_itself(self) -> None:
        cases = {
            "agents with a defect outcome": plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"target": "mixed"})),
            "failed checks": plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"checks_failed": {"split": 1, "agent_id": 0}})),
            "controls that did not give new": plan(("K3.P3.adopt", 3), ("K3.P3.adopt", 1, {"target": "old_silent"})),
            "processes left after a trial": plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"leftover_after": 2})),
        }
        cases["processes left after a trial, a void one"] = plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "wake_incomplete",
                                                                                                         "leftover_after": 2}))
        for name, made in cases.items():
            with self.subTest(name=name):
                cell = cells_of(made)[0]
                self.assertEqual((cell.verdict, list(cell.failed_by)), ("fail", [name.split(",")[0]]))
                code, p, report, _ = build(made)
                self.assertEqual((code, p["NumRecOutFailedCells"]), (3, "1"))
                self.assertIn("FAILED: " + name.split(",")[0], report)
                self.assertIn("FAILED CELLS: K3.", report)
        cell = cells_of(cases["agents with a defect outcome"])[0]
        self.assertEqual((cell.defects, cell.defect_outcomes, sum(cell.per_trial("target", "mixed")), sum(cell.per_trial("target", "old_silent")),
                          cell.agents(e3.ROLES, e3.PERIOD_LOST)), (1, 1, 1, 3, 3 * 3 + 2))
        ok = cells_of(plan(("K3.P2.adopt", 4), ("K4.P2.adopt", 2), ("K5.P2.adopt", 2), ("none", 2)))
        self.assertEqual([c.verdict for c in ok], ["ok", "ok", "ok", "ok"])

    def test_a_failed_check_is_counted_among_the_defects_of_the_cell(self) -> None:
        _, p, _, _ = build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"checks_failed": {"split": 2, "agent_id": 0}}),
                                ("K3.P2.adopt", 1, {"target": "too_old"})))
        stem = "NumRecOutStackKillBeforeCommitAdopt"
        self.assertEqual([p[stem + s] for s in ("Defects", "DefectOutcomes", "ChecksFailed", "Verdict")], ["3", "1", "2", "fail"])
        self.assertEqual(p["NumRecSentKillsDefects"], "3")  # counted once

    def test_a_failed_control_is_one_whatever_its_row_says(self) -> None:
        def control(**more) -> list:
            made = plan(("none", 3), ("K3.P2.adopt", 30))
            made[0][0]["outcomes"]["target"] = {"old_silent": 1}
            made[0][1][-1]["outcome"], made[0][1][-1]["var_n"] = "old_silent", "1"
            made[0][0].update(more)
            return made
        for more in ({"control_ok": False}, {"control_ok": True}):  # the target is not new: the row's word does not count
            with self.subTest(more=more):
                code, p, report, _ = build(control(**more))
                self.assertEqual((code, p["NumRecOutControlVerdict"], p["NumRecOutControlControlsFailed"], p["NumRecOutFailedCells"]),
                                 (3, "fail", "1", "1"))
                self.assertIn("FAILED: controls that did not give new: 1", report)
                self.assertNotIn("NumRecSentStackKillDefectBoundPct", p)  # no bound beside a failed control
        for more, text in (({"control": False}, "control is False, and a trial of this cell is a control"),
                           ({"control": "yes"}, "control is 'yes', not true or false"), ({"control_ok": "yes"}, "control_ok is 'yes', not true or false")):
            self.assertIn(text, build(control(**more))[3])
        self.assertIn("control is True, and a trial of this cell is no control", build(plan(("K3.P2.adopt", 3, {"control": True})))[3])
        made = plan(("K3.P3.adopt", 3, {"target": "new"}))
        made[0][0]["control_ok"] = False  # the row says that its control failed: it failed
        self.assertEqual(build(made)[1]["NumRecOutStackKillAfterCommitAdoptControlsFailed"], "1")

    def test_a_failed_cell_with_no_row_in_the_papers_table_is_named(self) -> None:
        code, p, report, _ = build(plan(("K3.P3.default", 4, {"target": "mixed"}), ("K3.P2.adopt", 4)))
        self.assertEqual((code, p["NumRecOutFailedCells"], p["NumRecOutFailedCellNames"], p["NumRecOutCellsNotInTable"]),
                         (3, "1", "K3.P3.default", "1"))
        self.assertEqual(report.count("NOT IN THE PAPER'S TABLE"), 1)
        self.assertLess(report.index("cell K3.P3.default"), report.index("NOT IN THE PAPER'S TABLE"))
        self.assertNotIn("StackKillAfterCommitDefault", (REPO / "paper" / "e3-slots.tex").read_text(encoding="utf-8"))
        table = (REPO / "paper" / "e3-outcomes-table.tex").read_text(encoding="utf-8")
        self.assertEqual(p["NumRecOutFailedCellCauses"], "K3.P3.default: target: mixed 4")
        for suffix in ("FailedCells", "FailedCellCauses", "CellsNotInTable", "VoidWithDefect", "VoidWithDefectCellNames", "BootNotKnown",
                       "AgentRowsWithNoTrialDefects", "LowerBoundCellNames"):
            self.assertIn("\\recv{RecOutAll}{" + suffix + "}", table)
        self.assertIn("\\recifhas{RecWinTable}{TableStop}", (REPO / "paper" / "e3-window-table.tex").read_text(encoding="utf-8"))
        code, p, _, _ = build(plan(("K3.P2.adopt", 4), ("K3.P2.adopt", 4, {"marks": True, "target": "mixed"})))
        self.assertEqual((p["NumRecOutFailedCellNames"], p["NumRecOutCellsNotInTable"]), ("K3.P2.adopt (setting on)", "0"))
        self.assertEqual(build(plan(("K3.P2.adopt", 4)))[1]["NumRecOutFailedCellNames"], "none")

    def test_a_cell_of_the_plan_whose_trials_did_not_all_run_is_named(self) -> None:
        # The input: K4 with an unreadable boot at resume. The driver voids the trial and stops the plan with
        # 5, so the control cell none never runs. Its cell file still names it: planned 1, run 0.
        unread = {"void": "external_did_not_stop_host", "rebooted": False, "boot_id_wake": "", "wake_rc": None}
        code, p, report, err = build(fill=lambda r: crash_folder(r, plan(("K4.P2.adopt", 1, unread)), planned={"none": 1}))
        self.assertEqual((code, err, p["NumRecOutNotRunCellNames"], p["NumRecOutNoResultCellNames"]),
                         (0, "", "none (0 of 1)", "K4.P2.adopt"))  # the exit code stays as it was
        self.assertIn("CELLS OF THE PLAN THAT DID NOT RUN IN FULL (trial rows of planned trials): none (0 of 1)\n"
                      "  crash/e3-crash-cells.jsonl: none: 0 of 1 planned trial(s) have a row\n", report)
        # A plan stopped by a defect: the cell that stopped it ran one of its three trials, the next cell none.
        stopped = plan(("K3.P2.adopt", 2), ("K4.P2.adopt", 1, {"target": "committed_lost"}))
        code, p, report, _ = build(fill=lambda r: crash_folder(r, stopped, planned={"K4.P2.adopt": 2, "K3.P2.default": 3}))
        self.assertEqual((code, p["NumRecOutNotRunCellNames"], p["NumRecOutFailedCells"]), (3, "K3.P2.default (0 of 3), K4.P2.adopt (1 of 3)", "1"))
        # Two folders of one plan, one stopped and one whole: the counts are per folder, and the whole one fills no gap.
        def two(r: Path) -> None:
            crash_folder(r, plan(("K4.P2.adopt", 1, unread)), sub="stopped", planned={"none": 1})
            crash_folder(r, plan(("K4.P2.adopt", 1, {"run_id": "run2"}), ("none", 1, {"run_id": "run2"})), sub="whole")
        code, p, report, _ = build(fill=two)
        self.assertEqual((code, p["NumRecOutNotRunCellNames"]), (0, "none (0 of 1)"))
        self.assertIn("  stopped/e3-crash-cells.jsonl: none: 0 of 1 planned trial(s) have a row\n", report)
        self.assertNotIn("whole/e3-crash-cells.jsonl", report)
        # Two folders that both stopped before none: their gaps are summed, each with its own line.
        def both(r: Path) -> None:
            crash_folder(r, plan(("K4.P2.adopt", 1, unread)), sub="first", planned={"none": 1})
            crash_folder(r, plan(("K4.P2.adopt", 1, {**unread, "run_id": "run2"})), sub="second", planned={"none": 2})
        code, p, report, _ = build(fill=both)
        self.assertEqual((code, p["NumRecOutNotRunCellNames"]), (0, "none (0 of 3)"))
        self.assertIn("  second/e3-crash-cells.jsonl: none: 0 of 2 planned trial(s) have a row\n", report)
        # With the setting on, the name says so; a whole plan names none, and says nothing.
        code, p, _, _ = build(fill=lambda r: crash_folder(r, plan(("K3.P2.adopt", 1, {"marks": True})), planned={"K3.P2.default": 1}))
        self.assertEqual(p["NumRecOutNotRunCellNames"], "K3.P2.default (setting on) (0 of 1)")
        code, p, report, _ = build(plan(("K3.P2.adopt", 3), ("none", 2)))
        self.assertEqual((code, p["NumRecOutNotRunCellNames"]), (0, "none"))
        self.assertNotIn("DID NOT RUN", report)
        self.assertIn("\\recv{RecOutAll}{NotRunCellNames}", (REPO / "paper" / "e3-outcomes-table.tex").read_text(encoding="utf-8"))
        # A trial file with no cell file beside it is refused: the plan is not known, so a cell that never ran has no word.
        def no_cells(r: Path) -> None:
            (crash_folder(r, plan(("K3.P2.adopt", 3))) / e3.CELLS_FILE).unlink()
        code, p, _, err = build(fill=no_cells)
        self.assertEqual((code, p), (2, {}))
        self.assertIn("crash/e3-crash-trials.jsonl: no e3-crash-cells.jsonl beside it. The driver writes it after every trial row", err)
        # The cell file and the trial file must be of one plan.
        for cells, said in (([{"schema": e3.CELL_SCHEMA, "cell": "K3.P2.adopt", "trials_planned": 2}], "has 3 trial rows, and the plan has 2"),
                            ([{"schema": e3.CELL_SCHEMA, "cell": "K3.P3.adopt", "trials_planned": 3}], "the cell K3.P2.adopt is not in the plan"),
                            ([{"schema": e3.CELL_SCHEMA, "cell": "K3.P2.adopt", "trials_planned": "3"}], "trials_planned is '3', not a count"),
                            ([{"schema": e3.CELL_SCHEMA, "cell": "K3.P9.adopt", "trials_planned": 3}], "'P9' is not a hook"),
                            ([{"schema": e3.CELL_SCHEMA, "cell": "K3.P2.adopt"}], "e3-crash-cells.jsonl:1: there is no key trials_planned"),
                            ([{"schema": "copack-e3-crash-cell/0", "cell": "K3.P2.adopt", "trials_planned": 3}], "the schema is 'copack-e3-crash-cell/0'")):
            with self.subTest(said=said):
                code, p, _, err = build(fill=lambda r, c=cells: crash_folder(r, plan(("K3.P2.adopt", 3)), cells=c))
                self.assertEqual((code, p), (2, {}))
                self.assertIn(said, err)
        # A cell that stands twice in a plan (two places in the order) is planned as the sum of both.
        twice = [{"schema": e3.CELL_SCHEMA, "cell": "K3.P2.adopt", "trials_planned": n} for n in (2, 2)]
        self.assertEqual(build(fill=lambda r: crash_folder(r, plan(("K3.P2.adopt", 3)), cells=twice))[1]["NumRecOutNotRunCellNames"],
                         "K3.P2.adopt (3 of 4)")

    def test_a_cell_with_rows_and_no_trial_that_counts_is_named(self) -> None:
        code, p, report, _ = build(plan(("K3.P2.adopt", 3), ("K4.P2.adopt", 2, {"void": "external_did_not_stop_host"}),
                                        ("K5.P2.adopt", 1, {"void": "no_hook_line"}),
                                        ("K3.P2.adopt", 1, {"void": "no_hook_line", "marks": True})))
        self.assertEqual((code, p["NumRecOutNoResultCellNames"], p["NumRecOutFailedCells"], p["NumRecOutResetBeforeCommitAdoptVerdict"]),
                         (0, "K4.P2.adopt, K5.P2.adopt, K3.P2.adopt (setting on)", "0", "void"))  # the exit code stays 0
        self.assertIn("CELLS WITH NO TRIAL THAT COUNTS: K4.P2.adopt, K5.P2.adopt, K3.P2.adopt (setting on)\n", report)
        code, p, report, _ = build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "no_hook_line"})))
        self.assertEqual((code, p["NumRecOutNoResultCellNames"]), (0, "none"))
        self.assertNotIn("CELLS WITH NO TRIAL THAT COUNTS", report)
        self.assertIn("\\recv{RecOutAll}{NoResultCellNames}", (REPO / "paper" / "e3-outcomes-table.tex").read_text(encoding="utf-8"))

    def test_a_trial_that_counts_whose_boot_does_not_fit_its_kind_is_the_row_of_an_old_driver(self) -> None:
        for cell, rebooted in (("K4.P2.adopt", False), ("K5.P2.adopt", False), ("K3.P2.adopt", True), ("none", True)):
            with self.subTest(cell=cell):
                code, p, _, err = build(plan((cell, 3), (cell, 1, {"rebooted": rebooted})))
                self.assertEqual((code, p), (2, {}))
                self.assertIn("its boot does not fit its kind", err)
                self.assertIn("row of an old driver: such a trial is void", err)
        # The same with no boot id of the wake in the row, whatever the wake's child did: the driver's `rebooted` is
        # its own look at the boot, and four resets that the host did not make are not four resets.
        for cell, rebooted in (("K4.P2.adopt", False), ("K5.P2.adopt", False), ("K3.P2.adopt", True), ("K2.P1.adopt", True)):
            for rc in (0, 1, e3.WAKE_LIMIT):
                with self.subTest(cell=cell, wake_rc=rc):
                    code, p, _, err = build(plan((cell, 4, {"rebooted": rebooted, "boot_id_wake": "", "wake_rc": rc})))
                    self.assertEqual((code, p), (2, {}))
                    self.assertIn(f"its boot does not fit its kind (rebooted {rebooted} in {cell[:2]})", err)
        self.assertIn("rebooted is 'yes', not true or false", build(plan(("K4.P2.adopt", 1, {"rebooted": "yes"})))[3])
        code, p, _, _ = build(plan(("K4.P2.adopt", 3), ("K4.P2.adopt", 1, {"void": "external_did_not_stop_host", "rebooted": False})))
        self.assertEqual((code, p["NumRecSentResets"], p["NumRecOutResetBeforeCommitAdoptVoid"]), (0, "3", "1"))
        # A trial that is void before any wake, after a reboot of the host: its row says rebooted true, whatever its kind.
        code, p, _, err = build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "driver_restarted", "rebooted": True,
                                                                             "boot_id_wake": ""})))
        self.assertEqual((code, err, p["NumRecOutStackKillBeforeCommitAdoptVoid"], p["NumRecOutBootNotKnown"]), (0, "", "1", "0"))

    def test_a_reset_whose_wake_ended_well_and_wrote_no_boot_id_proves_no_reset_and_is_refused(self) -> None:
        """A wake's child writes its boot id in its last line. A child that ended with 0 and wrote none could not read the boot."""
        no_id = {"boot_id_wake": "", "rebooted": True}
        for cell in ("K4.P2.adopt", "K5.P2.adopt"):
            for rc, said in ((0, "wake_rc is 0"), (None, "wake_rc is null")):
                with self.subTest(cell=cell, wake_rc=rc):
                    # 30 such trials and three controls: before the rule they gave a bound on the rate of a defect after a reset
                    code, p, _, err = build(plan(("none", 3), (cell, 30, {**no_id, "wake_rc": rc})))
                    self.assertEqual((code, p), (2, {}))
                    self.assertIn(f"the trial counts, its row has no boot id of the wake, and {said}", err)
                    self.assertIn("no reset is proved. Such a trial is void", err)
            # A wake that died part-way wrote no boot id either: the trial is taken, and the agent with no wake fails the cell.
            stem = "NumRecOut" + ("Reset" if cell[:2] == "K4" else "Reboot") + "BeforeCommitAdopt"
            for rc in (1, -9, e3.WAKE_LIMIT):
                with self.subTest(cell=cell, died=rc):
                    code, p, report, err = build(plan((cell, 1, {**no_id, "wake_rc": rc, "live": "no_wake"})))
                    self.assertEqual((code, err, p[stem + "Trials"], p[stem + "BootNotKnown"], p[stem + "Verdict"], p[stem + "FailedBy"]),
                                     (3, "", "1", "1", "fail", "live: no wake"))
                    self.assertIn("BOOT OF THE WAKE NOT KNOWN: 1 trial(s)", report)
            # A void row is not judged on its boot or on its wake.
            code, p, _, err = build(plan((cell, 3), (cell, 1, {**no_id, "void": "external_did_not_stop_host", "wake_rc": 0})))
            self.assertEqual((code, err, p[stem + "Trials"], p[stem + "Void"], p["NumRecOutBootNotKnown"]), (0, "", "3", "1", "0"))
            # With a boot id of the wake, the wake's exit code does not judge the trial.
            self.assertEqual(build(plan((cell, 3, {"wake_rc": 0})))[0], 0)
            for rc in ("0", True, 1.5, "limit", [0], -65, 256, 1 << 40):
                with self.subTest(cell=cell, wake_rc=rc):
                    self.assertIn(f"wake_rc is {rc!r}, not an exit code (-64 to 255), time_limit or null",
                                  build(plan((cell, 3, {"wake_rc": rc})))[3])
            for rc in (-64, 255):  # the ends of the range: a signal, and the largest exit code
                self.assertEqual(build(plan((cell, 3, {"wake_rc": rc})))[0], 0)
            made = plan((cell, 3))
            del made[1][0]["wake_rc"]
            self.assertIn("no key wake_rc", build(made)[3])
        # A kind that is not external needs no wake_rc: its rows have no reset to prove.
        made = plan(("K3.P2.adopt", 3), ("none", 2))
        for row, _ in made:
            del row["wake_rc"]
        self.assertEqual(build(made)[0], 0)
        self.assertEqual(build(plan(("K3.P2.adopt", 3, {"boot_id_wake": "", "wake_rc": 0})))[0], 0)
        # Where the key stands, in a row of any kind and in a void row, its type is checked.
        for cell, more in (("K3.P2.adopt", {}), ("none", {}), ("K1.P2", {}), ("K4.P2.adopt", {"void": "no_hook_line"})):
            for rc in ("x", False, 0.0, 300):
                with self.subTest(cell=cell, more=more, wake_rc=rc):
                    err = build(plan((cell, 3, {**more, "wake_rc": rc})))[3]
                    self.assertIn(f"wake_rc is {rc!r}, not an exit code (-64 to 255), time_limit or null", err)
        # A row of this schema that lacks a key says only what it lacks; a row of another schema says its schema too.
        made = plan(("K4.P2.adopt", 3))
        del made[1][0]["wake_rc"]
        self.assertIn("crash/e3-crash-trials.jsonl:2: there is no key wake_rc\n", build(made)[3])
        made[1][0]["schema"] = "copack-e3-crash-trial/0"
        self.assertIn("the schema is 'copack-e3-crash-trial/0' (this analysis reads copack-e3-crash-trial/1), and there is no key wake_rc",
                      build(made)[3])
        made = plan(("K3.P2.adopt", 3))
        del made[0][1][2]["effect_top"]
        self.assertIn("crash/e3-crash-agents.jsonl:3: there is no key effect_top\n", build(made)[3])

    def test_a_reset_after_which_no_agent_woke_is_taken_and_its_outcomes_judge_the_cell(self) -> None:
        """The row of the driver on its stand-ins: a reset, then a wake child that died. It wrote no boot id of the wake."""
        def no_wake(**more: object) -> list:
            row = {**json.loads(NO_WAKE_ROW), **more}
            agents = [{**json.loads(NO_WAKE_AGENT), "agent": f"a00{k}", "role": role, "mark_ram": top, "effect_top": top}
                      for k, (role, top) in enumerate((("frozen", 1), ("frozen", 1), ("live", 2), ("target", 2)), 1)]
            return [(row, agents)]
        self.assertEqual([json.loads(NO_WAKE_ROW)[k] for k in ("rebooted", "boot_id_wake", "wake_rc")], [True, "", 1])
        for more in ({},  # as the driver wrote it
                     {"wake_rc": "time_limit"}, {"wake_rc": -9},  # the wake's child at its time limit, or ended by a signal
                     {"kind": "K5", "cell": "K5.P2.adopt"}, {"kind": "K5", "cell": "K5.P2.adopt", "wake_rc": "time_limit"},
                     {"kind": "K3", "cell": "K3.P2.adopt", "rebooted": False}):  # a kill whose wake child died
            with self.subTest(more=more):
                code, p, report, err = build(no_wake(**more))
                stem = "NumRecOut" + {"K4": "Reset", "K5": "Reboot", "K3": "StackKill"}[more.get("kind", "K4")] + "BeforeCommitAdopt"
                self.assertEqual((code, err), (3, ""))
                self.assertEqual([p[stem + s] for s in ("Trials", "TargetNoWake", "Verdict", "Defects", "BootNotKnown", "FailedBy")],
                                 ["1", "1", "fail", "4", "1", "target: no wake, frozen: no wake, live: no wake"])
                self.assertEqual((p["NumRecOutBootNotKnown"], p["NumRecOutFailedCells"], p["NumRecExperimentId"]), ("1", "1", "DRY"))
                self.assertIn("BOOT OF THE WAKE NOT KNOWN: 1 trial(s) that count have no boot id of the wake in their row", report)
                self.assertIn("target: no wake (defect): 1 of 1 trial(s)", report)
                self.assertFalse([m for m in p if "DefectBound" in m])
        # The boot must fit the kind, with a boot id of the wake and with none: the older driver's row of this trial
        # said `rebooted` false, and a reset that the host did not make is no reset.
        for more, said in (({"rebooted": False}, "rebooted False in K4"),
                           ({"rebooted": False, "boot_id_wake": "1ae286b8a3db7747"}, "rebooted False in K4"),
                           ({"rebooted": False, "kind": "K5", "cell": "K5.P2.adopt"}, "rebooted False in K5"),
                           ({"kind": "K3", "cell": "K3.P2.adopt"}, "rebooted True in K3"),
                           ({"kind": "K3", "cell": "K3.P2.adopt", "boot_id_wake": "0f0f0f0f0f0f0f0f"}, "rebooted True in K3")):
            with self.subTest(refused=more):
                code, p, _, err = build(no_wake(**more))
                self.assertEqual((code, p), (2, {}))
                self.assertIn(f"its boot does not fit its kind ({said})", err)
        self.assertIn("boot_id_wake is None, not a text", build(no_wake(boot_id_wake=None))[3])
        made = no_wake()
        del made[0][0]["boot_id_wake"]
        self.assertIn("no key boot_id_wake", build(made)[3])
        code, p, report, _ = build(plan(("K4.P2.adopt", 3)))
        self.assertEqual((code, p["NumRecOutResetBeforeCommitAdoptBootNotKnown"], p["NumRecOutBootNotKnown"]), (0, "0", "0"))
        self.assertNotIn("BOOT OF THE WAKE NOT KNOWN", report)

    def test_a_void_trial_whose_row_says_void_defect_or_names_failed_checks_carries_a_defect(self) -> None:
        stem = "NumRecOutStackKillBeforeCommitAdopt"
        for more, carries in (({"void_defect": True}, "void_defect true in its row"),
                              ({"checks_failed": {"split": 1, "agent_id": 0}}, "failed checks in its row (split 1)"),
                              ({"void_defect": True, "checks_failed": {"split": 0, "agent_id": 0, "false_report": 2}},
                               "void_defect true in its row; failed checks in its row (false_report 2)")):
            with self.subTest(carries=carries):
                code, p, report, _ = build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "effect_log_broken", **more})))
                self.assertEqual((code, p[stem + "VoidWithDefect"], p["NumRecOutVoidWithDefect"], p["NumRecOutFailedCells"],
                                  p[stem + "Verdict"], p[stem + "Defects"], p[stem + "DefectOutcomes"], p[stem + "FailedBy"],
                                  p["NumRecOutVoidWithDefectCellNames"], p["NumRecOutFailedCellCauses"]),
                                 (3, "1", "1", "1", "fail", "1", "0", "void trial with a defect", "K3.P2.adopt",
                                  "K3.P2.adopt: void trial with a defect 1"))
                self.assertIn(f"VOID WITH A DEFECT: trial c01-t0004 (effect_log_broken) carries {carries}; the cell's own counts", report)
        for value in ("yes", 1, None, "true"):  # a text is refused and never read as true
            with self.subTest(value=value):
                code, p, _, err = build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "effect_log_broken", "void_defect": value})))
                self.assertEqual((code, p), (2, {}))
                self.assertIn(f"void_defect is {value!r}, not true or false", err)
        # The row says false and an agent row shows a defect: the agent row is read, and the cell fails.
        made = plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "interrupt_unproved", "void_defect": False}))
        made[3][1][-1]["outcome"] = "committed_lost"
        code, p, report, _ = build(made)
        self.assertEqual((code, p[stem + "VoidWithDefect"], p[stem + "Verdict"]), (3, "1", "fail"))
        self.assertIn("carries agent rows with committed_lost", report)
        self.assertIn("the trial counts and its row says void_defect true", build(plan(("K3.P2.adopt", 3, {"void_defect": True})))[3])
        made = plan(("K3.P2.adopt", 3))
        del made[0][0]["void_defect"]
        self.assertIn("no key void_defect", build(made)[3])  # a trial row of a driver before the key
        code, p, _, _ = build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "interrupt_unproved"})))
        self.assertEqual((code, p[stem + "VoidWithDefect"], p[stem + "Defects"], p[stem + "FailedBy"], p["NumRecOutVoidWithDefectCellNames"]),
                         (0, "0", "0", "none", "none"))

    def test_a_row_that_says_fail_shows_what_failed_it(self) -> None:
        made = plan(("K4.P3.adopt", 1, {"target": "committed_lost"}), ("K3.P2.adopt", 3, {"marks": True, "loss": {}}),
                    ("K3.P2.adopt", 1, {"marks": True, "loss": {}, "live": ["no_wake", "too_old"],
                                        "checks_failed": {"split": 2, "agent_id": 0, "false_report": 1}}),
                    ("none", 2, {"target": "old_silent"}), ("K2.P1.adopt", 2, {"leftover_after": 3}),
                    ("K2.P1.adopt", 1, {"void": "interrupt_unproved", "void_defect": True}), ("K1.P2", 3))
        code, p, report, _ = build(made)
        self.assertEqual(code, 3)
        self.assertEqual([p[f"NumRecOut{cell}FailedBy"] for cell in ("ResetAfterCommitAdopt", "StackKillBeforeCommitAdoptMarks", "Control",
                                                                    "CoordKillGapAdopt", "HelperKillBeforeCommit")],
                         ["target: committed then lost, control not new", "live: too old, live: no wake, check: false report, check: split",
                          "control not new", "processes left, void trial with a defect", "none"])
        # One case for a role in every place: "frozen", as in the paragraph under the table, never "Frozen".
        q = build(plan(("K4.P2.adopt", 1, {"frozen": "no_wake", "target": "no_wake", "live": "no_wake"})))[1]
        self.assertEqual(q["NumRecOutResetBeforeCommitAdoptFailedBy"], "target: no wake, frozen: no wake, recent: no wake, live: no wake")
        self.assertEqual([c for c in (q["NumRecOutResetBeforeCommitAdoptFailedBy"] + q["NumRecOutFailedCellCauses"]) if c.isupper()],
                         ["K", "P"])  # the only capitals are those of the cell's name
        self.assertEqual(p["NumRecOutFailedCellCauses"],
                         "none: control not new 2; K2.P1.adopt: processes left 3, void trial with a defect 1; "
                         "K4.P3.adopt: target: committed then lost 1, control not new 1; "
                         "K3.P2.adopt (setting on): live: too old 1, live: no wake 1, check: false report 1, check: split 2")
        self.assertEqual((p["NumRecOutResetAfterCommitAdoptDefects"], p["NumRecOutCoordKillGapAdoptDefects"],
                          p["NumRecOutStackKillBeforeCommitAdoptMarksDefects"], p["NumRecOutVoidWithDefectCellNames"]),
                         ("1", "1", "5", "K2.P1.adopt"))
        for failed in (c for c in e3.analyse_outcomes(self.crash_of(made)) if c.verdict == "fail"):
            self.assertTrue(failed.causes(), failed.key)  # no failed cell without a cause in words
            self.assertEqual(bool(failed.defects), bool(failed.defect_outcomes or failed.checks_failed or failed.void_defects))
        self.assertIn("the check 'a b' is not a name", build(plan(("K3.P2.adopt", 1, {"checks_failed": {"a b": 1}})))[3])
        table = (REPO / "paper" / "e3-outcomes-table.tex").read_text(encoding="utf-8")
        self.assertIn("\\recw{RecOutResetAfterCommitAdopt}{FailedBy}", table)
        self.assertIn("p{" + e3.WORDS_WIDTH + "}", table)

    @staticmethod
    def crash_of(made: list) -> e3.Crash:
        with tempfile.TemporaryDirectory() as d:
            crash_folder(Path(d), made)
            return e3.read_crash(d)

    def test_the_report_names_what_held_a_bound_back(self) -> None:
        _, p, report, _ = build(plan(("K3.P2.adopt", 30), ("K3.P1.adopt", 1, {"void": "interrupt_unproved"}), ("K4.P2.adopt", 3),
                                     ("K4.P1.adopt", 1, {"void": "external_refused", "rebooted": False}), ("none", 2, {"target": "old_silent"})))
        self.assertFalse([m for m in p if "DefectBound" in m])
        self.assertIn("K3: no bound on the rate of a defect. Held back: the cell K3.P1.adopt is void; a control did not give new in "
                      "the cell none", report)
        self.assertIn("K4: no bound on the rate of a defect. Held back: the cell K4.P1.adopt is void; a control did not give new in "
                      "the cell none; 3 trial(s) have a target that was served, and the rule asks for 30", report)
        _, p, report, _ = build(plan(("K3.P2.adopt", 30), ("K2.P1.adopt", 3, {"target": "mixed"})))
        self.assertEqual(p["NumRecSentStackKillDefectBoundPct"], "9.6")
        self.assertIn("K2: no bound on the rate of a defect. Held back: the cell K2.P1.adopt is failed; 3 trial(s) have a target", report)
        self.assertNotIn("K3: no bound", report)
        self.assertNotIn("K4: no bound", report)  # a kind with no row has no line

    def test_two_void_reasons_or_two_loads_with_one_macro_name_are_refused_and_a_reason_that_is_no_name_is_refused(self) -> None:
        made = plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "no_hook_line"}), ("K3.P1.adopt", 2, {"void": "no__hook_line"}))
        code, p, _, err = build(made)
        self.assertEqual((code, p), (2, {}))
        self.assertIn("the void reasons 'no__hook_line' and 'no_hook_line' give one macro name (NoHookLine)", err)
        self.assertIn("the void reasons 'NoHookLine' and 'no_hook_line' give one macro name",
                      build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "no_hook_line"}), ("K4.P2.adopt", 1, {"void": "NoHookLine"})))[3])
        code, p, report, _ = build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "no_hook_line"}),
                                        ("K3.P2.adopt", 1, {"void": "no_hook_line", "marks": True}), ("K4.P2.adopt", 2, {"void": "no_hook_line"})))
        self.assertEqual((code, p["NumRecOutVoidNoHookLine"], p["NumRecOutVoidNoHookLineMarks"]), (0, "3", "1"))  # one reason is summed
        code, p, _, err = build(plan(("K3.P2.adopt", 2, {"load": "c2"}), ("K3.P2.adopt", 2, {"load": "c_2"})))
        self.assertEqual((code, p), (2, {}))
        self.assertIn("the load labels of the cell K3.P2.adopt 'c2' and 'c_2' give one macro name (CTwo)", err)
        self.assertEqual(build(plan(("K3.P2.adopt", 2, {"load": "c2"}), ("K3.P1.adopt", 2, {"load": "c_2"})))[0], 0)  # in two cells
        for why in ("no-hook-line", "no hook line after 30 s", "", None, "x" * 41, 7):
            with self.subTest(why=why):
                made = plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"void": "x"}))
                made[3][0]["void_why"] = why
                self.assertIn("the void trial's reason is", build(made)[3])
        self.assertIn("the trial counts and carries a void reason", build(plan(("K3.P2.adopt", 3, {"void_why": "interrupt_unproved"})))[3])

    def test_losses_reported_and_silent_by_kind_and_policy(self) -> None:
        made = plan(("K1.P2", 2), ("K1.P2", 1, {"target": "old_silent"}), ("K3.P2.adopt", 2), ("K3.P1.adopt", 1),
                    ("K3.P2.default", 2), ("K4.P2.adopt", 1))
        _, printed, report, _ = build(made)
        self.assertEqual([printed["NumRecLossHelperKill" + s] for s in ("PeriodReported", "PeriodSilent", "StateSilent", "Trials", "ByFlag")],
                         ["2", "1", "0", "3", "2"])
        self.assertEqual([printed["NumRecLossStackKillAdopt" + s] for s in ("PeriodReported", "PeriodSilent", "StateSilent", "Trials")],
                         ["0", "9", "0", "3"])
        self.assertEqual([printed["NumRecLossStackKillDefault" + s] for s in ("PeriodSilent", "StateReported", "StateSilent")], ["0", "0", "12"])
        self.assertEqual(printed["NumRecLossResetAdoptPeriodSilent"], "3")
        self.assertIn("K3 adopt: periods 0 reported, 9 silent; agents 0 reported, 0 silent; in 3 trial(s)", report)

    def test_the_doubles_of_the_effect_log_by_their_cause(self) -> None:
        made = plan(("K3.P2.adopt", 2), ("K3.P2.adopt", 1, {"effects_doubles": 5, "effects_doubles_after_no_answer": 1,
                                                            "effects_doubles_other": 1, "effects_no_answer": 4}))
        _, printed, report, _ = build(made)
        stem = "NumRecOutStackKillBeforeCommitAdopt"
        self.assertEqual([printed[stem + s] for s in ("Doubles", "DoublesAfterRollback", "DoublesAfterNoAnswer", "DoublesOther", "NoAnswer",
                                                      "EffectsAhead")], ["11", "9", "1", "1", "4", "9"])
        self.assertIn("effects applied twice: 11, of these after a rollback 9, after effect_no_answer 1, other 1; replies effect_no_answer: 4", report)
        _, printed, _, _ = build(plan(("K3.P2.adopt", 2), ("K3.P2.adopt", 1, {"effects_doubles_after_rollback": 2, "effects_doubles": 2})))
        # In one of the three trials an agent that went back did not apply its effect twice.
        self.assertEqual((printed["NumRecSentDoubleAfterRepeat"], printed["NumRecSentDoubleAfterRepeatAgents"]), ("2 of 3", "8 of 9"))
        self.assertIn("more effects applied twice after a rollback than agents that went back",
                      build(plan(("K3.P2.adopt", 1, {"effects_doubles_after_rollback": 4})))[3])

    def test_resets_and_clean_reboots_stand_apart_from_the_kills(self) -> None:
        made = plan(("none", 2), ("K1.P2", 3), ("K2.P1.adopt", 2), ("K3.P2.adopt", 4), ("K4.P2.adopt", 3), ("K4.P3.adopt", 1, {"target": "new"}),
                    ("K5.P2.adopt", 2))
        _, printed, report, _ = build(made)
        self.assertEqual([printed["NumRecSent" + s] for s in ("Kills", "Resets", "Reboots", "Interruptions")], ["9", "4", "2", "15"])
        self.assertLess(report.index("Block: kills (K1 to K3). 9 trial(s)"), report.index("Block: resets of the host (K4). 4 trial(s)"))
        self.assertIn("Block: clean reboots (K5). 2 trial(s)", report)
        self.assertIn("Block: no interruption (the control). 2 trial(s)", report)

    def test_the_targets_outcomes_print_by_the_load_beside_the_trials_and_the_rest_is_pooled(self) -> None:
        made = plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 2, {"load": "c2"}), ("K3.P2.adopt", 1, {"load": "c2", "target": "new"}),
                    ("K3.P2.adopt", 1, {"load": "c2", "target": "mixed"}), ("K4.P2.adopt", 3))
        code, p, report, _ = build(made)
        stem = "NumRecOutStackKillBeforeCommitAdopt"
        self.assertEqual([p[stem + s] for s in ("Trials", "Loads", "LoadNoneTrials", "LoadNoneTargetOldSilent", "LoadNoneDefects",
                                                "LoadCTwoTrials", "LoadCTwoTargetOldSilent", "LoadCTwoTargetNew", "LoadCTwoTargetMixed",
                                                "LoadCTwoDefects", "TargetOldSilent", "FrozenNew")],
                         ["7", "2", "3", "3", "0", "4", "2", "1", "1", "1", "5", "2 in each of 7"])
        self.assertEqual((p["NumRecOutResetBeforeCommitAdoptLoads"], p["NumRecOutResetBeforeCommitAdoptLoadNoneTrials"]), ("1", "3"))
        self.assertNotIn("NumRecOutResetBeforeCommitAdoptLoadCTwoTrials", p)
        self.assertIn("target by load, no load: 3 trial(s): old, silent 3; defects and failed checks 0", report)
        self.assertIn("target by load, c2: 4 trial(s): new 1, old, silent 2, mixed (defect) 1; defects and failed checks 1", report)
        self.assertEqual((code, p["NumRecSentInterruptions"], p["NumRecSentWhole"]), (3, "10", "9 of 10"))  # the sentences are pooled
        for load in ("C2", "", "a load", None, 2, "x" * 17):
            self.assertIn("load is", build(plan(("K3.P2.adopt", 1, {"load": load})))[3])
        made = plan(("K3.P2.adopt", 1))
        del made[0][0]["load"]
        self.assertIn("no key load", build(made)[3])  # a trial row of an older driver

    def test_no_row_of_the_driver_is_said(self) -> None:
        code, p, report, _ = build(fill=idle_runs)
        self.assertEqual((code, p["NumRecExperimentId"]), (0, "none"))
        self.assertIn("Table 2. No row of the crash driver is under the folder.", report)

    def test_a_failed_cell_goes_before_a_stopped_table_in_the_exit_code(self) -> None:
        def stopped(root: Path) -> None:
            idle_runs(root)
            run_folder(root, "C0-dense", 1, freezes([10.0] * 19 + [None]))
        self.assertEqual(build(plan(("K3.P2.adopt", 4, {"target": "mixed"})), stopped)[0], 3)
        self.assertEqual(build(plan(("K3.P2.adopt", 4)), stopped)[0], 4)
        self.assertEqual(build(plan(("K3.P2.adopt", 4, {"target": "mixed"})), idle_runs)[0], 3)
        self.assertEqual(build(plan(("K3.P2.adopt", 4)), idle_runs)[0], 0)

    def test_the_agents_of_a_trial_are_distinct_and_one_of_them_is_the_target(self) -> None:
        made = plan(("K3.P2.adopt", 3))
        made[0][1][1] = dict(made[0][1][0])  # the first frozen agent twice, the second not there
        self.assertIn("an agent of the trial has more than one agent row", build(made)[3])
        made = plan(("K3.P2.adopt", 3))
        made[0][1][-1]["role"], made[0][1][-1]["outcome"] = "live", "old_silent"
        made[0][0]["outcomes"] = {"frozen": {"new": 2}, "recent": {"new": 1}, "live": {"old_silent": 3}}
        self.assertIn("do not hold exactly one target", build(made)[3])

    def test_the_counts_are_those_of_the_drivers_cell_table(self) -> None:
        from benchmarks import e3_crash as driver
        made = plan(("none", 2), ("K1.P2", 3), ("K3.P2.adopt", 2), ("K3.P2.adopt", 1, {"target": "mixed"}),
                    ("K3.P2.adopt", 1, {"void": "no_hook_line"}), ("K3.P2.default", 2), ("K4.P2.adopt", 1, {"leftover_after": 1}),
                    ("K3.P2.adopt", 2, {"void": "interrupt_unproved", "void_defect": True}),
                    ("K4.P3.adopt", 1, {"void": "interrupt_unproved", "void_defect": True}), ("K4.P3.adopt", 1, {"void": "no_hook_line"}),
                    # a void trial whose row names a failed check with its count, as the driver keeps it in a void row
                    ("K2.P1.adopt", 2), ("K2.P1.adopt", 1, {"void": "interrupt_unproved", "void_defect": True,
                                                            "checks_failed": {"split": 2, "agent_id": 0}}),
                    ("K5.P2.adopt", 1, {"void": "no_hook_line", "void_defect": True, "checks_failed": {"split": 0, "agent_id": 1}}))
        for _, agents in made[12:15]:
            agents[-1]["outcome"] = "committed_lost"  # as the driver writes a void trial whose files show a defect
        trials = [t for t, _ in made]
        seq = {}
        for t in trials:
            t["cell_seq"] = seq.setdefault(t["cell"], len(seq) + 1)
            t["step"] = ""
        # The plan stopped part-way: a third trial of none and two of K3.P3.default never ran, so they have no row.
        unrun = [{"cell": "none", "cell_seq": seq["none"], "kind": "none", "hook": "", "variant": "", "policy": ""}] + [
            {"cell": "K3.P3.default", "cell_seq": len(seq) + 1, "kind": "K3", "hook": "P3", "variant": "", "policy": "default"}] * 2
        driver_cells = driver.cell_rows(trials, trials + unrun)
        theirs = {c["cell"]: c for c in driver_cells}
        with tempfile.TemporaryDirectory() as d:
            crash_folder(Path(d), made, cells=driver_cells)  # the driver's own cell rows beside the rows
            res = e3.analyse(d, CFG)
        # The mapping of a planned cell that did not run in full: the driver's trials_run below trials_planned is the
        # module's name with the trial rows of the planned trials.
        self.assertEqual([(c, theirs[c]["trials_run"], theirs[c]["trials_planned"]) for c in ("none", "K3.P3.default")],
                         [("none", 2, 3), ("K3.P3.default", 0, 2)])
        self.assertEqual(res.not_run_names(), "K3.P3.default (0 of 2), none (2 of 3)")
        self.assertEqual(sorted(c for c, row in theirs.items() if row["trials_run"] < row["trials_planned"]),
                         sorted(e3.cell_text(key) for key, _, _ in res.not_run))
        mine = {e3.cell_text(c.key): c for c in res.cells}
        self.assertEqual(sorted(mine), sorted(c for c, row in theirs.items() if row["trials_run"]))
        # The mapping of a cell with no trial that counts and a void trial with a defect: the driver's cell says void
        # with void_defects above 0, and this module says fail. K4.P3.adopt has an agent row with a defect, K5.P2.adopt
        # a failed check in the void row.
        for name in ("K4.P3.adopt", "K5.P2.adopt"):
            self.assertEqual((theirs[name]["trials_run"] - theirs[name]["trials_void"], theirs[name]["verdict"], theirs[name]["void_defects"],
                              mine[name].t, mine[name].verdict, len(mine[name].void_defects)), (0, "void", 1, 0, "fail", 1))
        # The failed checks of a void trial are in no count of its cell, on both sides: the void defect holds them.
        self.assertEqual((theirs["K2.P1.adopt"]["checks_failed"], theirs["K2.P1.adopt"]["void_defects"], theirs["K2.P1.adopt"]["verdict"],
                          mine["K2.P1.adopt"].checks_failed, len(mine["K2.P1.adopt"].void_defects), mine["K2.P1.adopt"].verdict),
                         (0, 1, "ok", 0, 1, "fail"))
        self.assertIn("failed checks in its row (split 2)", mine["K2.P1.adopt"].void_defects[0])
        for cell in mine.values():
            row = theirs[e3.cell_text(cell.key)]
            self.assertEqual((cell.t, sum(cell.void.values()), cell.defect_outcomes, cell.checks_failed, cell.controls, cell.controls_failed,
                              cell.leftover, len(cell.void_defects)),
                             (row["trials_run"] - row["trials_void"], row["trials_void"], row["defects"], row["checks_failed"],
                              row["controls"], row["controls_failed"], row["leftover_after_max"], row["void_defects"]))
            # The driver's verdict does not see a void trial whose files show a defect; this module fails the cell for it.
            self.assertEqual(cell.verdict, "fail" if row["void_defects"] else {"unexpected": "ok"}.get(row["verdict"], row["verdict"]))
            for role, per in row["counts"].items():
                for outcome, n in per.items():
                    self.assertEqual((sum(cell.per_trial(role, outcome)), min(cell.per_trial(role, outcome)), max(cell.per_trial(role, outcome))),
                                     (n["agents"], n["per_trial_min"], n["per_trial_max"]))
            for key in e3.EFFECT_KEYS + e3.BOUND_KEYS:
                self.assertEqual(cell.total(key), row[key])


# --- the setting that reports a lost live period --------------------------------------------------------------------

class TestTheSetting(unittest.TestCase):
    ON = {"marks": True, "loss": {"live": "live_period", "target": "live_period"}}
    FALSE = {"split": 0, "agent_id": 0, "false_report": 1}

    def test_every_trial_row_says_whether_the_setting_is_on(self) -> None:
        cell = cells_of(plan(("K3.P2.adopt", 3)))[0]
        self.assertEqual((cell.key[4], cell.agents(e3.ROLES, ("old_silent",)), cell.agents(e3.ROLES, ("old_reported",))), (False, 9, 0))
        made = plan(("K3.P2.adopt", 3))
        del made[0][0][e3.MARKS_KEY]
        self.assertIn("no key lost_period_marks", build(made)[3])

    def test_an_old_state_with_a_restart_report_counts_as_reported(self) -> None:
        cell = cells_of(plan(("K3.P2.adopt", 3, self.ON)))[0]
        self.assertEqual((cell.key[4], cell.agents(e3.ROLES, ("old_silent",)), cell.agents(e3.ROLES, ("old_reported",)),
                          sum(cell.per_trial("target", "old_reported"))), (True, 0, 9, 3))
        self.assertEqual({a["how"] for t in cell.trials for a in t.agents if a["outcome"] == "old_reported"}, {"mark"})
        told = cells_of(plan(("K3.P2.adopt", 3, {**self.ON, "target": "old_reported", "live": "old_reported"})))[0]
        self.assertEqual(told.agents(e3.ROLES, ("old_reported",)), 9)  # the driver may say it itself

    def test_a_fresh_agent_with_a_report_and_the_outcome_key(self) -> None:
        all_state = {r: "all_state" for r in e3.ROLES}
        cell = cells_of(plan(("K3.P2.default", 3, {"marks": True, "loss": all_state})))[0]
        self.assertEqual((cell.agents(e3.ROLES, ("fresh",)), cell.agents(e3.ROLES, (e3.FRESH_REPORTED,))), (0, 18))
        keyed = cells_of(plan(("K3.P2.default", 3, {"marks": True, "loss": all_state, "target": e3.FRESH_REPORTED,
                                                    "frozen": e3.FRESH_REPORTED, "live": e3.FRESH_REPORTED})))[0]
        self.assertEqual(keyed.agents(e3.ROLES, (e3.FRESH_REPORTED,)), 18)
        silent = cells_of(plan(("K3.P2.default", 3, {"marks": True, "loss": {}})))[0]
        self.assertEqual((silent.agents(e3.ROLES, ("fresh",)), silent.agents(e3.ROLES, (e3.FRESH_REPORTED,))), (18, 0))
        self.assertIn("the outcome is fresh_reported, and the row has no restart_loss",
                      build(plan(("K3.P2.default", 3, {"marks": True, "loss": {}, "target": e3.FRESH_REPORTED})))[3])

    def test_a_false_report_fails_the_cell_or_the_rows_are_refused(self) -> None:
        cases = (("a report where nothing was lost", "K3.P3.adopt", {"target": "new", "loss": {"target": "live_period"}}, "TargetNew"),
                 ("a report where nothing was lost", "K3.P3.adopt", {"target": "new", "loss": {"target": "all_state"}}, "TargetNew"),
                 ("live_period on a fresh state", "K3.P2.default", {"loss": {"target": "live_period"}}, "TargetFresh"),
                 ("all_state on an old state", "K3.P2.adopt", {"loss": {"target": "all_state"}}, "TargetOldSilent"),
                 ("a kind that is not one of live_period, all_state", "K3.P2.adopt", {"loss": {"target": "some"}}, "TargetOldSilent"))
        for why, cell, more, counted in cases:
            with self.subTest(why=why, cell=cell):
                code, p, _, err = build(plan((cell, 3, {"marks": True, **more})))
                self.assertEqual((code, p), (2, {}))
                self.assertIn(f"is a false report ({why}), and the trial's row counts no failed check false_report; the rows do not agree", err)
                code, p, report, _ = build(plan((cell, 3, {"marks": True, "checks_failed": self.FALSE, **more})))
                stem = "NumRecOut" + e3.cell_token(CFG, (*e3.parse_cell(cell), True))
                self.assertEqual((code, p[stem + "Verdict"], p[stem + "ChecksFailed"], p[stem + counted], p[stem + "TargetNewFlagged"],
                                  p[stem + "TargetOldReported"], p[stem + "TargetFreshReported"]), (3, "fail", "3", "3", "0", "0", "0"))
                self.assertIn("FAILED: failed checks: 3", report)  # counted under the driver's outcome, and never as a reported loss

    def test_a_report_with_the_wrong_generation_is_a_false_report(self) -> None:
        def gens(gen: object, back: object = 1, loss: str = "live_period", cell: str = "K3.P2.adopt") -> list:
            made = plan((cell, 3, {"marks": True, "loss": {"target": loss}}))
            for _, agents in made:
                agents[-1].update(restart_loss_gen=gen, snapshot_gen=back)
            return made
        self.assertEqual(build(gens(1))[1]["NumRecOutStackKillBeforeCommitAdoptMarksTargetOldReported"], "3")
        self.assertIn("a generation that is not the one that came back", build(gens(2))[3])
        self.assertEqual(build(gens(0, loss="all_state", cell="K3.P2.default"))[1]["NumRecOutStackKillBeforeCommitDefaultMarksTargetFreshReported"], "3")
        self.assertIn("a generation that is not the one that came back", build(gens(1, loss="all_state", cell="K3.P2.default"))[3])
        self.assertIn("restart_loss_gen is '1', not a count", build(gens("1"))[3])
        self.assertEqual(build(gens(7, back=None))[0], 0)  # no generation of the wake in the row: nothing to compare with

    def test_a_loss_reported_by_the_rollback_flag_and_one_by_the_mark_are_told_apart(self) -> None:
        made = plan(("K1.P2", 3, {"marks": True, "loss": {}}), ("K3.P2.adopt", 3, self.ON))
        _, printed, _, _ = build(made)
        self.assertEqual((printed["NumRecLossHelperKillMarksByFlag"], printed["NumRecLossHelperKillMarksByMark"],
                          printed["NumRecLossStackKillAdoptMarksByFlag"], printed["NumRecLossStackKillAdoptMarksByMark"]), ("3", "0", "0", "9"))

    def test_cells_with_the_setting_on_are_printed_apart_from_cells_with_it_off(self) -> None:
        made = plan(("K3.P2.adopt", 4), ("K3.P2.adopt", 3, self.ON), ("K3.P2.adopt", 2, {"marks": False}),
                    ("K3.P2.adopt", 1, {"marks": True, "void": "no_hook_line"}))
        cells = cells_of(made)
        self.assertEqual([(c.key[4], c.t) for c in cells], [(False, 6), (True, 3)])
        _, printed, report, _ = build(made)
        self.assertEqual(printed["NumRecOutVoidNoHookLineMarks"], "1")
        self.assertNotIn("NumRecOutVoidNoHookLine", printed)
        self.assertEqual((printed["NumRecOutStackKillBeforeCommitAdoptTrials"], printed["NumRecOutStackKillBeforeCommitAdoptMarksTrials"],
                          printed["NumRecSentCrashLossReported"], printed["NumRecSentCrashLossReportedMarks"],
                          printed["NumRecSentCrashLossReportedAgents"], printed["NumRecSentCrashLossReportedAgentsMarks"],
                          printed["NumRecSentInterruptions"], printed["NumRecSentInterruptionsMarks"]),
                         ("6", "3", "0 of 6", "3 of 3", "0 of 18", "9 of 9", "6", "3"))
        self.assertIn("cells with the setting off.", report)
        self.assertIn("cells with the setting on that reports a lost live period (never pooled with the others).", report)

    def test_a_report_in_a_row_with_the_setting_off_and_a_wrong_value_are_refused(self) -> None:
        for more, text in (({"loss": {"target": "live_period"}}, "does not say that the setting is on"),
                           ({"marks": False, "loss": {"target": "all_state"}}, "does not say that the setting is on"),
                           ({"policy_": 0, "target": e3.FRESH_REPORTED}, "does not say that the setting is on"),
                           ({"marks": "true"}, "lost_period_marks is 'true', not true or false"), ({"target": "gone"}, "is not one of new")):
            with self.subTest(more=more):
                cell = "K3.P2.default" if "policy_" in more else "K3.P2.adopt"
                self.assertIn(text, build(plan((cell, 1, {k: v for k, v in more.items() if k != "policy_"})))[3])


# --- the names of the driver's rows ---------------------------------------------------------------------------------

class TestTheNamesOfTheDriver(unittest.TestCase):
    def test_an_agent_with_no_wake_is_a_defect_under_every_policy_and_a_row_of_its_own(self) -> None:
        for cell, stem in (("K3.P2.adopt", "NumRecOutStackKillBeforeCommitAdopt"), ("K3.P2.default", "NumRecOutStackKillBeforeCommitDefault")):
            with self.subTest(cell=cell):
                code, p, report, _ = build(plan((cell, 3), (cell, 1, {"target": "no_wake", "live": ["no_wake", "refused"]})))
                self.assertEqual(code, 3)
                self.assertEqual([p[stem + s] for s in ("TargetNoWake", "TargetNotServed", "TargetRefused", "Defects", "LiveNoWake",
                                                        "LiveRefused", "Verdict")],
                                 ["1", "0", "0", "2", "0 to 1 in each of 4", "0 to 1 in each of 4", "fail"])
                self.assertIn("target: no wake (defect): 1 of 4 trial(s)", report)
                self.assertIn("live: no wake (defect): 0 to 1 agents in each of 4 trials", report)
                self.assertIn("live: refused: 0 to 1 agents in each of 4 trials", report)
                self.assertEqual((p["NumRecSentNotServed"], p["NumRecSentNotServedAgents"], p["NumRecSentKillsDefects"]), ("1 of 4", "1 of 24", "2"))
        _, p, _, _ = build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"target": "no_wake", "live": ["no_wake", "refused"]})))
        # It is no refused wake; it is not one whole generation; it gave no answer to compare.
        self.assertEqual((p["NumRecSentWhole"], p["NumRecSentWholeAgents"], p["NumRecSentFileAgrees"], p["NumRecSentFileAgreesAgents"]),
                         ("3 of 4", "21 of 23", "4 of 4", "21 of 21"))
        self.assertIn("\\recv{RecOutStackKillBeforeCommitAdopt}{TargetNoWake}", (REPO / "paper" / "e3-outcomes-table.tex").read_text("utf-8"))

    def test_a_fresh_agent_with_a_committed_state_under_another_policy_than_default_is_an_old_drivers_row(self) -> None:
        old = "row of an old driver: such an agent is committed_lost"
        self.assertRegex(build(plan(("K3.P2.adopt", 1, {"frozen": "fresh"})))[3], "a001 has the outcome fresh with a committed state.*" + old)
        self.assertIn(old, build(plan(("K4.P2.adopt", 1, {"target": "fresh"})))[3])
        self.assertIn(old, build(plan(("K1.P2", 1, {"target": "fresh"})))[3])  # no policy is not the default policy
        self.assertIn(old, build(plan(("K3.P2.adopt", 1, {"marks": True, "target": e3.FRESH_REPORTED, "loss": {"target": "all_state"}})))[3])
        cell = cells_of(plan(("K3.P2.adopt", 3, {"target": "fresh", "committed": 0})))[0]  # nothing was committed: fresh is what it is
        self.assertEqual((sum(cell.per_trial("target", "fresh")), cell.verdict), (3, "ok"))
        self.assertEqual(cells_of(plan(("K3.P2.default", 3)))[0].agents(e3.ROLES, ("fresh",)), 18)  # the default policy starts every agent fresh
        cell = cells_of(plan(("K3.P2.adopt", 3, {"target": "committed_lost"})))[0]  # what the driver says now
        self.assertEqual((cell.defects, cell.verdict), (3, "fail"))
        made = plan(("K3.P2.adopt", 1))
        del made[0][1][0]["mark_committed"]
        self.assertIn("no key mark_committed", build(made)[3])
        for value in (None, "1", True, -1):
            self.assertIn("mark_committed is", build(plan(("K3.P2.adopt", 1, {"frozen": "fresh", "committed": value})))[3])

    def test_the_void_reasons_count_nowhere_and_print_with_their_counts_under_the_table(self) -> None:
        code, p, report, _ = build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 2, {"void": "interrupt_unproved"}),
                                        ("K4.P2.adopt", 3), ("K4.P2.adopt", 1, {"void": "external_did_not_stop_host", "rebooted": False}),
                                        ("K4.P1.adopt", 1, {"void": "interrupt_unproved"})))
        self.assertEqual((code, p["NumRecOutVoidInterruptUnproved"], p["NumRecOutVoidExternalDidNotStopHost"], p["NumRecSentInterruptions"],
                          p["NumRecOutResetBeforeCommitAdoptVoid"], p["NumRecSentWhole"]), (0, "3", "1", "6", "1", "6 of 6"))
        self.assertIn("  Void trials, which count nowhere, by reason: external_did_not_stop_host 1, interrupt_unproved 3.", report)
        self.assertIn("    void: interrupt_unproved 2", report)
        self.assertIn("by reason: none.", build(plan(("K3.P2.adopt", 3)))[2])

    def test_a_failed_repeat_or_a_cut_line_makes_the_cells_doubles_a_lower_bound(self) -> None:
        stem = "NumRecOutStackKillBeforeCommitAdopt"
        for key, suffix in (("effects_retry_failed", "EffectsRetryFailed"), ("effects_torn_lines", "EffectsTornLines")):
            with self.subTest(key=key):
                code, p, report, _ = build(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {key: 2}), ("K4.P2.adopt", 3)))
                self.assertEqual([p[stem + s] for s in (suffix, "Doubles", "DoublesAfterRollback", "DoublesAfterNoAnswer", "DoublesOther")],
                                 ["2", "at least 12", "at least 12", "at least 0", "at least 0"])
                self.assertEqual((p["NumRecOutResetBeforeCommitAdoptDoubles"], p["NumRecOutResetBeforeCommitAdopt" + suffix]), ("9", "0"))
                self.assertEqual((code, p["NumRecOutLowerBoundCells"], p["NumRecOutLowerBoundCellNames"], p["NumRecSentDoubleAfterRepeat"],
                                  p["NumRecSentDoubleAfterRepeatAgents"]), (0, "1", "K3.P2.adopt", "at least 7 of 7", "at least 21 of 21"))
                self.assertIn("LOWER BOUND: the doubles of the cell K3.P2.adopt are a lower bound", report)
                self.assertEqual(report.count("LOWER BOUND"), 1)
                self.assertIn("effects applied twice: at least 12, of these after a rollback at least 12", report)
                self.assertIn("the outside effect was applied twice: at least 7 of 7 interruptions (at least 21 of 21 agents)", report)
        _, p, report, _ = build(plan(("K3.P2.adopt", 3)))
        self.assertEqual((p[stem + "Doubles"], p[stem + "EffectsRetryFailed"], p[stem + "EffectsTornLines"], p["NumRecOutLowerBoundCells"],
                          p["NumRecOutLowerBoundCellNames"], p["NumRecSentDoubleAfterRepeat"]), ("9", "0", "0", "0", "none", "3 of 3"))
        self.assertIn("repeats of the step that failed: 0; cut lines of the effect log: 0", report)
        made = plan(("K3.P2.adopt", 1))
        del made[0][0]["effects_torn_lines"]
        self.assertIn("no key effects_torn_lines", build(made)[3])  # a trial row of an old driver
        self.assertIn("effects_retry_failed is -1, not a count", build(plan(("K3.P2.adopt", 1, {"effects_retry_failed": -1})))[3])

    def test_a_stand_in_boot_id_in_a_row_of_a_planned_run_is_refused(self) -> None:
        self.assertRegex(build(plan(("K4.P2.adopt", 2), ("K4.P2.adopt", 1, {"standin_boot": True})))[3],
                         r"e3-crash-trials.jsonl:3: the trial c01-t0003 has a test's stand-in for the boot id \(standin_boot\)")
        self.assertIn("a table of a real run holds none",
                      build(plan(("K4.P2.adopt", 1, {"standin_boot": True, "void": "external_did_not_stop_host", "rebooted": False})))[3])
        self.assertIn("standin_boot is 'true', not true or false", build(plan(("K4.P2.adopt", 1, {"standin_boot": "true", "exp": "DRY"})))[3])
        self.assertEqual(cells_of(plan(("K4.P2.adopt", 3, {"standin_boot": False})))[0].t, 3)
        code, p, report, _ = build(plan(("K4.P2.adopt", 3, {"standin_boot": True, "exp": "DRY"})))
        self.assertEqual((code, p["NumRecOutResetBeforeCommitAdoptTrials"]), (0, "3"))
        self.assertIn("3 trial row(s) with a test's stand-in for the boot id (a dry run)", report)

    def test_a_commit_line_of_an_orphan_in_a_ledger_changes_nothing(self) -> None:
        """The analysis reads the rows only. A ledger with `how` orphan, or with any other line, is not read."""
        with tempfile.TemporaryDirectory() as d:
            folder = crash_folder(Path(d), plan(("K2.P2.cont.adopt", 3, {"target": "new", "commit_reached": True})))
            before = e3.numbers(e3.analyse(d, CFG))
            ledger = folder / "trials" / "c01-t0001" / "ledger"
            ledger.mkdir(parents=True)
            (ledger / "a006.jsonl").write_text(json.dumps({"ev": "commit_reached", "mono_ms": 600100.5, "by": "driver", "n": 2,
                                                           "how": "orphan"}) + "\n" + "{cut", encoding="utf-8")
            self.assertEqual(e3.numbers(e3.analyse(d, CFG)), before)
        self.assertEqual({n["macro"]: n["printed"] for n in before}["NumRecOutCoordKillBeforeCommitContAdoptTargetNew"], "3")


# --- the result sentences -------------------------------------------------------------------------------------------

class TestTheSentences(unittest.TestCase):
    def printed(self, made: list) -> dict[str, str]:
        return build(made)[1]

    def test_a_sentence_prints_when_its_n_is_three_and_not_when_it_is_two(self) -> None:
        two, three = self.printed(plan(("K4.P2.adopt", 2))), self.printed(plan(("K4.P2.adopt", 3)))
        for name in ("Whole", "WholeFresh", "FileAgrees", "ResetFrozenAdopt", "CrashLossReported", "AheadOneStep", "DoubleAfterRepeat", "NotServed"):
            self.assertNotIn("NumRecSent" + name, two)
            self.assertNotIn("NumRecSent" + name + "Agents", two)
            self.assertIn("NumRecSent" + name, three)
            self.assertIn("NumRecSent" + name + "Agents", three)
        self.assertEqual((three["NumRecSentResetFrozenAdopt"], three["NumRecSentResetFrozenAdoptAgents"], two["NumRecSentResets"]),
                         ("3 of 3", "9 of 9", "2"))
        self.assertNotIn("NumRecSentKillFrozenAdopt", three)  # its n is 0

    def test_the_least_count_guards_the_n_that_prints_and_not_the_trials_of_the_group(self) -> None:
        p = self.printed(plan(("K1.P2", 3, {"target": "new"}), ("K4.P2.adopt", 3)))  # three failed merges that lost nothing
        self.assertNotIn("NumRecSentMergeLossReported", p)
        self.assertNotIn("NumRecSentMergeLossReportedAgents", p)
        self.assertIn("NumRecSentWhole", p)
        code, p, report, _ = build(plan(("K3.P2.adopt", 29, {"target": "new", "live": "new"}), ("K3.P2.adopt", 1)))
        for name in ("AheadOneStep", "CrashLossReported", "DoubleAfterRepeat"):  # one trial holds every agent that went back
            self.assertNotIn("NumRecSent" + name, p)
            self.assertNotIn("NumRecSent" + name + "Agents", p)
        self.assertIn("the record outside the VM was one step ahead: does not print (n is 1)", report)
        p = self.printed(plan(("K3.P2.adopt", 30, {"target": "refused", "frozen": "refused", "live": "refused"})))
        for name in ("Whole", "WholeFresh", "FileAgrees"):  # no wake served a state: nothing was judged
            self.assertNotIn("NumRecSent" + name, p)
        self.assertEqual((p["NumRecSentNotServed"], p["NumRecSentNotServedAgents"], p["NumRecSentKillFrozenAdopt"]),
                         ("30 of 30", "180 of 180", "0 of 30"))  # no frozen agent woke on its generation: the rows say that
        for macro, printed in p.items():
            self.assertNotRegex(printed, r" of 0$", macro)

    def test_the_share_of_a_window_cell_prints_with_three_freezes(self) -> None:
        def fill(root: Path) -> None:
            idle_runs(root)
            run_folder(root, "C4-coded", 1, freezes([None, None], budget=0))
            run_folder(root, "C4", 1, freezes([None, None, 30.0]))
        made = build(fill=fill)[1]
        self.assertNotIn("NumRecWinGateAlwaysCodedNotCommitted", made)
        self.assertEqual((made["NumRecWinGateAlwaysNotCommitted"], made["NumRecWinGateAlwaysCodedFreezes"]), ("2 of 3", "2"))

    def test_every_count_of_a_sentence_is_k_of_n_and_never_a_share(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            made_up_run(Path(d))
            made = e3.numbers(e3.analyse(d, CFG))
        pairs = [n for n in made if " of " in n["value"]]
        self.assertGreater(len(pairs), 60)
        for n in pairs:
            self.assertRegex(n["printed"], r"^(at least )?[0-9,]+ of [0-9,]+$", n["macro"])
        for n in made:
            self.assertNotIn("%", n["printed"], n["macro"])
            if n["macro"].startswith("NumRecSent") and not n["macro"].endswith("DefectBoundPct"):
                self.assertRegex(n["printed"], r"^[0-9,]+( of [0-9,]+)?$", n["macro"])

    def test_the_counts_of_each_sentence(self) -> None:
        made = plan(("none", 2), ("K1.P2", 2), ("K1.P2", 1, {"target": "old_silent", "live": ["old_silent", "new"]}),
                    ("K2.P2.kill.adopt", 3), ("K3.P2.adopt", 3, {"live": ["old_silent", "refused"]}), ("K3.P3.adopt", 2, {"target": "new"}),
                    ("K3.P2.default", 3), ("K4.P2.adopt", 3), ("K4.P3.adopt", 1, {"target": "new", "frozen": "refused"}),
                    ("K5.P2.adopt", 3, {"checks_failed": {"split": 1, "agent_id": 0}}))
        p = self.printed(made)

        def both(name: str) -> tuple[str, str]:
            return p["NumRecSent" + name], p["NumRecSent" + name + "Agents"]
        self.assertEqual(p["NumRecSentInterruptions"], "21")
        # The same coordinator or adopt: 18 trials. A refused agent is not judged: 3 in K3 at P2 and 3 in K4 at P3.
        self.assertEqual(both("Whole"), ("18 of 18", "102 of 102"))
        self.assertEqual(both("WholeFresh"), ("0 of 18", "0 of 102"))
        self.assertEqual(both("NotServed"), ("4 of 21", "6 of 126"))
        self.assertEqual(both("FileAgrees"), ("18 of 21", "117 of 120"))  # the three clean reboots have a split each
        self.assertEqual(both("ResetFrozenAdopt"), ("3 of 4", "9 of 12"))  # the frozen agents of the reset at P3 were refused
        self.assertEqual((both("RebootFrozenAdopt"), both("KillFrozenAdopt")), (("3 of 3", "9 of 9"), ("8 of 8", "24 of 24")))
        self.assertEqual(both("DefaultFresh"), ("3 of 3", "18 of 18"))
        # The failed merges: the targets only. The live agent that went back in the third K1 trial is not a target.
        self.assertEqual(both("MergeLossReported"), ("2 of 3", "2 of 3"))
        # K2 3 trials with 3 lost agents; K3 at P2 3 with 2; K3 at P3 2 with 2; default 3 with 6; K4 at P2 3 with 3; K4 at P3 1 with 2.
        self.assertEqual(both("CrashLossReported"), ("0 of 15", "0 of 48"))
        self.assertEqual(both("AheadOneStep"), ("18 of 18", "43 of 43"))  # with K1: 4 agents; without the default cells
        self.assertEqual(both("DoubleAfterRepeat"), ("21 of 21", "61 of 61"))

    def test_a_defect_is_in_the_sentence_as_a_count(self) -> None:
        p = self.printed(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 1, {"target": "too_old"})))
        self.assertEqual((p["NumRecSentWhole"], p["NumRecSentWholeAgents"], p["NumRecSentKillsDefects"]), ("3 of 4", "23 of 24", "1"))

    def test_a_fresh_agent_is_counted_apart_from_one_whole_generation(self) -> None:
        p = self.printed(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 2, {"target": "fresh", "committed": 0}), ("K3.P2.default", 3)))
        self.assertEqual((p["NumRecSentWhole"], p["NumRecSentWholeAgents"], p["NumRecSentWholeFresh"], p["NumRecSentWholeFreshAgents"]),
                         ("3 of 5", "28 of 30", "2 of 5", "2 of 30"))  # the default cell is in neither: it has its own sentence
        self.assertEqual((p["NumRecSentDefaultFresh"], p["NumRecSentInterruptions"]), ("3 of 3", "8"))

    def test_a_clean_reboot_is_a_restart_and_no_crash(self) -> None:
        p = self.printed(plan(("K5.P2.adopt", 3), ("K5.P2.default", 3)))
        self.assertNotIn("NumRecSentCrashLossReported", p)
        self.assertEqual((p["NumRecSentDefaultFresh"], p["NumRecSentRebootFrozenAdopt"], p["NumRecSentReboots"]), ("3 of 3", "3 of 3", "6"))
        self.assertEqual((p["NumRecLossRebootAdoptPeriodSilent"], p["NumRecLossRebootDefaultStateSilent"]), ("9", "18"))

    def test_an_effect_log_two_steps_ahead_is_not_one_step_ahead(self) -> None:
        made = plan(("K3.P2.adopt", 3))
        made[0][1][-1]["effect_top"] = 3  # the target of the first trial: the guest is back at 1
        p = self.printed(made)
        self.assertEqual((p["NumRecSentAheadOneStep"], p["NumRecSentAheadOneStepAgents"]), ("2 of 3", "8 of 9"))
        p = self.printed(plan(("K3.P2.adopt", 3), ("K3.P2.adopt", 2, {"effects_torn_lines": 1})))
        self.assertEqual(p["NumRecSentAheadOneStep"], "3 of 3")  # a trial with a cut line in its effect log is left out

    def test_a_bound_on_the_rate_is_for_one_kind_and_prints_only_where_the_rows_support_it(self) -> None:
        name, trials = "NumRecSentStackKillDefectBoundPct", "NumRecSentStackKillDefectBoundTrials"
        self.assertNotIn(name, self.printed(plan(("K3.P2.adopt", 29))))
        p = self.printed(plan(("K3.P2.adopt", 20), ("K3.P1.adopt", 10)))  # the cells of one kind are pooled
        self.assertEqual((p[name], p[trials]), ("9.6", "30"))
        self.assertEqual(self.printed(plan(("K3.P2.adopt", 100)))[name], "3.0")
        self.assertAlmostEqual(e3.bound_pct(30, 95), 9.5034, places=3)
        code, p, report, _ = build(plan(("K3.P2.adopt", 30)))
        self.assertIn("K3: no defect in 30 trial(s) whose target was served; the rate of a defect in a trial is below 9.6% at 95%", report)
        no_bound = {
            "three kinds of ten trials each": plan(("K1.P2", 10), ("K2.P1.adopt", 10), ("K3.P2.adopt", 10)),
            "a defect outcome": plan(("K3.P2.adopt", 29), ("K3.P2.adopt", 1, {"target": "mixed"})),
            "a failed check": plan(("K3.P2.adopt", 29), ("K3.P2.adopt", 1, {"checks_failed": {"split": 1, "agent_id": 0}})),
            "a process left after a trial": plan(("K3.P2.adopt", 29), ("K3.P2.adopt", 1, {"leftover_after": 1})),
            "a failed cell of the kind beside the 30": plan(("K3.P2.adopt", 30), ("K3.P1.adopt", 3, {"target": "mixed"})),
            "a void cell of the kind beside the 30": plan(("K3.P2.adopt", 30), ("K3.P1.adopt", 1, {"void": "interrupt_unproved"})),
            "a failed control": plan(("K3.P2.adopt", 30), ("none", 3, {"control_ok": False})),
            "a failed cell of the kind with the setting on": plan(("K3.P2.adopt", 30), ("K3.P2.adopt", 3, {"marks": True, "target": "mixed"})),
            "every wake refused": plan(("K3.P2.adopt", 30, {"target": "refused", "frozen": "refused", "live": "refused"})),
            "one target that was not served": plan(("K3.P2.adopt", 29), ("K3.P2.adopt", 1, {"target": "wake_timeout"})),
        }
        for why, made in no_bound.items():
            with self.subTest(why=why):
                self.assertFalse([m for m in self.printed(made) if "DefectBound" in m])
        p = self.printed(plan(("K3.P2.adopt", 30), ("K3.P2.adopt", 1, {"target": "refused"}), ("K4.P2.adopt", 3, {"target": "mixed"}),
                              ("K3.P2.adopt", 300, {"void": "interrupt_unproved"})))
        self.assertEqual((p[name], p[trials]), ("9.6", "30"))  # a failed cell of another kind, a refused target and void trials do not move it
        self.assertFalse([m for m in p if "Kills" in m and "Bound" in m])  # no bound over a block of kinds
        p = self.printed(plan(("K3.P2.adopt", 30), ("K3.P2.adopt", 30, {"marks": True, "loss": {"target": "live_period", "live": "live_period"}})))
        self.assertEqual((p[name], p[name + "Marks"], p[trials + "Marks"]), ("9.6", "9.6", "30"))


# --- refusals -------------------------------------------------------------------------------------------------------

class TestTheRefusals(unittest.TestCase):
    def refused(self, fill, text: str) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "runs"
            root.mkdir()
            fill(root)
            with self.assertRaisesRegex(e3.E3Error, text):
                e3.analyse(root, CFG)
            out = Path(d) / "out"
            with redirect_stderr(io.StringIO()) as err:
                self.assertEqual(e3.main(["--runs", str(root), "--out", str(out)]), 2)
            self.assertIn("STOPPED:", err.getvalue())
            self.assertFalse(out.exists())  # nothing is written

    def test_a_stamp_in_ns_is_refused_in_every_input(self) -> None:
        self.refused(lambda r: run_folder(r, "C0", 1, [freeze(kill_mono_ns=5)]), "kill_mono_ns is in ns")
        self.refused(lambda r: run_folder(r, "C0", 1, freezes([10.0]), start_mono_ns=5), "start_mono_ns is in ns")
        self.refused(lambda r: crash_folder(r, plan(("none", 1, {"hook_mono_ns": 5}))), "hook_mono_ns is in ns")
        self.refused(lambda r: crash_folder(r, [(t, [{**a, "wake_mono_ns": 5} for a in rows]) for t, rows in plan(("none", 1))]),
                     "wake_mono_ns is in ns")
        self.refused(lambda r: run_folder(r, "C0", 1, [freeze(kill_mono_ms=1e11)]), "does not reach 1e11")
        self.refused(lambda r: run_folder(r, "C0", 1, [freeze(kill_mono_ms=-1e12)]), "is not below 0")  # 13 digits, and no stamp
        self.refused(lambda r: run_folder(r, "C0", 1, [freeze(kill_mono_ms=-0.5)]), "is not below 0")
        self.refused(lambda r: run_folder(r, "C0", 1, [freeze(kill_mono_ms="5")]), "kill_mono_ms is not a number")

    def test_a_number_of_exactly_12_digits_is_refused_in_every_input(self) -> None:
        self.refused(lambda r: run_folder(r, "C0", 1, [freeze(slot_bytes_at_kill=TWELVE)]), "exactly 12 digits")
        self.refused(lambda r: run_folder(r, "C0", 1, freezes([10.0]), load={"summary": {"bytes_done": TWELVE + 0.5}}), "exactly 12 digits")
        self.refused(lambda r: crash_folder(r, plan(("none", 1, {"interrupts": [TWELVE]}))), "exactly 12 digits")
        self.refused(lambda r: crash_folder(r, [(t, [{**a, "wake_ms": -TWELVE} for a in rows]) for t, rows in plan(("none", 1))]),
                     "exactly 12 digits")
        self.refused(lambda r: run_folder(r, "C0", 1, [freeze(slot_bytes_at_kill=10 ** 11)]), "exactly 12 digits")  # the least one
        self.refused(lambda r: run_folder(r, "C0", 1, [freeze(slot_bytes_at_kill=10 ** 12 - 1)]), "exactly 12 digits")  # the largest
        with tempfile.TemporaryDirectory() as d:  # 11 and 13 digits pass, and a stamp in ms just under 1e11
            run_folder(Path(d), "C0", 1, [freeze(slot_bytes_at_kill=10 ** 11 - 1), freeze(seq=2, slot_bytes_at_kill=10 ** 12),
                                          freeze(seq=3, end_mono_ms=10 ** 11 - 0.5)])
            self.assertEqual(cell_of(window_of(Path(d)), "C0").freezes, 3)

    def test_lines_that_are_not_json(self) -> None:
        def cut_middle(r: Path) -> None:
            folder = crash_folder(r, plan(("none", 2)))
            text = (folder / e3.TRIALS_FILE).read_text(encoding="utf-8").splitlines()
            (folder / e3.TRIALS_FILE).write_text(text[0][:40] + "\n" + text[1] + "\n", encoding="utf-8")
        self.refused(cut_middle, "not a JSON line")
        self.refused(lambda r: (run_folder(r, "C0", 1, []) / "runs" / e3.FREEZES_FILE).write_text("{cut\n{}\n", encoding="utf-8"),
                     "not a JSON line")
        self.refused(lambda r: (run_folder(r, "C0", 1, []) / "runs" / e3.FREEZES_FILE).write_text("[1]\n", encoding="utf-8"),
                     "not a JSON object")
        self.refused(lambda r: run_folder(r, "C0", 1, [freeze(exit_window_ms="12")]), "exit_window_ms is '12', not a number")
        with tempfile.TemporaryDirectory() as d:  # the driver's last line, cut by an interruption, is skipped and said
            folder = crash_folder(Path(d), plan(("none", 2)))
            with (folder / e3.TRIALS_FILE).open("a", encoding="utf-8") as fh:
                fh.write('{"schema": "copack-e3-crash-tr')
            res = e3.analyse(d, CFG)
            self.assertEqual((res.cells[0].t, len(res.notes)), (2, 1))
            self.assertIn("a last line that was cut is skipped; trials with agent rows and no trial row in this folder: none", e3.report(res))

    def test_rows_that_do_not_fit(self) -> None:
        def changed(change_trial=None, change_agents=None, cells=(("K3.P2.adopt", 2),)):
            def fill(r: Path) -> None:
                made = plan(*cells)
                if change_trial:
                    change_trial(made[-1][0])
                if change_agents:
                    change_agents(made[-1][1])
                crash_folder(r, made)
            return fill
        self.refused(changed(lambda t: t.update(schema="copack-e3-crash-trial/2")), "this analysis reads copack-e3-crash-trial/1")
        self.refused(changed(lambda t: t.pop("leftover_after")), "no key leftover_after")
        self.refused(changed(None, lambda a: a[0].update(schema="x")), "this analysis reads copack-e3-crash-agent/1")
        self.refused(changed(None, lambda a: a.pop()), "5 agent row")
        self.refused(changed(None, lambda a: a[0].update(outcome="old_silent")), "do not give the same outcomes")
        self.refused(changed(None, lambda a: a[0].update(void=True)), "is void, or its role")
        self.refused(changed(None, lambda a: a[0].update(void="no")), "void is 'no', not true or false")
        self.refused(changed(None, lambda a: a[0].update(flagged=None)), "flagged is None, not true or false")
        self.refused(changed(None, lambda a: a[0].update(effect_top="1")), "effect_top is '1', not a count")
        self.refused(changed(lambda t: t.update(policy="")), "every other kind needs one")
        self.refused(changed(lambda t: t.update(hook="adopt")), "it is there twice|do not make a cell")
        self.refused(changed(lambda t: t.update(kind="K7")), "the kind is one of")
        self.refused(changed(lambda t: t.update(leftover_after=-1)), "not a count")
        self.refused(changed(lambda t: t.update(effects_doubles=1.5)), "not a count")
        self.refused(lambda r: crash_folder(r, plan(("none", 1)) + plan(("none", 1))), "is there twice")
        self.refused(lambda r: (crash_folder(r, plan(("none", 1)), sub="one"), crash_folder(r, plan(("none", 1)), sub="two")),
                     "two/e3-crash-trials.jsonl:1: the trial c01-t0001 of the run run1 is there twice")  # one trial in two row files
        self.refused(lambda r: crash_folder(r, plan(("none", 1), ("K1.P2", 1, {"exp": "E62s"}))), "more than one experiment id")
        self.refused(changed(lambda t: t.update(exp="E62s"), cells=(("K3.P2.adopt", 2), ("K3.P2.adopt", 1, {"void": "no_hook_line"}))),
                     "more than one experiment id \\(E62, E62s\\)")  # also the id of a void row
        self.refused(changed(lambda t: t.update(exp="see" + SOME_PATH)), "the experiment id is")
        self.refused(changed(lambda t: t.update(trial_id="a trial")), "the trial id is not a name")
        self.refused(lambda r: (crash_folder(r, plan(("none", 1))) / e3.AGENTS_FILE).unlink(), "no e3-crash-agents.jsonl beside it")

    def test_a_value_of_a_form_that_no_check_names_is_refused_and_gives_no_traceback(self) -> None:
        for change, text in ((lambda t: t.update(leftover_after=None), "leftover_after is None, not a count"),
                             (lambda t: t.update(outcomes=None), "outcomes is not an object"),
                             (lambda t: t.update(outcomes={"target": 1}), "outcomes is not an object"),
                             (lambda t: t.update(outcomes={"target": {"new": "1"}}), "outcomes.target.new is '1', not a count"),
                             (lambda t: t.update(n_frozen="3"), "n_frozen is '3', not a count"),
                             (lambda t: t.update(checks_failed=None), "checks_failed is not an object"),
                             (lambda t: t.update(checks_failed={"split": True}), "checks_failed.split is True, not a count"),
                             (lambda t: t.update(variant=None), "STOPPED"), (lambda t: t.update(defect="no"), "defect is 'no'")):
            for void in ("", "interrupt_unproved"):
                with self.subTest(text=text, void=void):
                    made = plan(("K3.P2.adopt", 2), ("K3.P2.adopt", 1, {"void": void}))
                    change(made[-1][0])
                    code, p, _, err = build(made)
                    self.assertEqual((code, p), (2, {}))
                    self.assertIn(text, err)
        made = plan(("K3.P2.adopt", 3))
        made[0][0]["checks_failed"] = {}  # no check ran: no check failed
        self.assertEqual(build(made)[0], 0)

    def test_a_refused_build_removes_the_files_of_an_earlier_build(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root, out = Path(d) / "runs", Path(d) / "out"
            folder = crash_folder(root, plan(("K3.P2.adopt", 3)))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(e3.main(["--runs", str(root), "--out", str(out)]), 0)
            (out / "another.txt").write_text("not of this build\n", encoding="utf-8")
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["another.txt", "e3_report.txt", "numbers_e3.csv", "numbers_e3.tex"])
            with (folder / e3.TRIALS_FILE).open("a", encoding="utf-8") as fh:
                fh.write("{cut\n{}\n")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(e3.main(["--runs", str(root), "--out", str(out)]), 2)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["another.txt"])

    def test_rows_of_two_launches_with_one_id_are_pooled_by_cell(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            crash_folder(Path(d), plan(("K3.P2.adopt", 2)), sub="first")
            crash_folder(Path(d), plan(("K3.P2.adopt", 2, {"run_id": "run2"})), sub="second")
            res = e3.analyse(d, CFG)
        self.assertEqual(([c.t for c in res.cells], res.exp), ([4], "E62"))

    def test_the_experiment_id_is_in_the_report_in_the_numbers_file_and_in_a_macro(self) -> None:
        for exp, word in (("DRY", " (rows of a dry run, not of a planned launch)"), ("E62", "")):
            with tempfile.TemporaryDirectory() as d:
                crash_folder(Path(d) / "runs", plan(("K3.P2.adopt", 2, {"exp": exp})))
                with redirect_stdout(io.StringIO()) as text:
                    e3.main(["--runs", str(Path(d) / "runs"), "--out", str(Path(d) / "out")])
                tex = (Path(d) / "out" / "numbers_e3.tex").read_text(encoding="utf-8")
            self.assertIn(f"Experiment id of the crash rows: {exp}{word}.", text.getvalue())
            self.assertEqual(tex.splitlines()[2], f"% Experiment id of the crash rows: {exp}")
            self.assertIn(f"\\newcommand{{\\NumRecExperimentId}}{{{exp}}}", tex)


# --- the files ------------------------------------------------------------------------------------------------------

def tex_command(folder: Path, name: str = "tables.tex") -> list[str] | None:
    """How this host runs pdflatex in a folder: its own TeX, or the paper's image. None: neither is there."""
    run = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", name]
    if shutil.which("pdflatex"):
        return run
    image = os.environ.get("PAPER_TEX_IMAGE", "copack-paper-tex")
    if shutil.which("docker") and subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0:
        return ["docker", "run", "--rm", "-u", f"{os.getuid()}:{os.getgid()}", "-v", f"{folder}:/w", "-w", "/w", image, *run]
    return None


def wide_run(root: Path) -> None:
    """A run whose values are the widest that the tables can hold: a lower bound, ranges, a failed cell, large counts."""
    idle_runs(root, medians=(1010.0, 1012.0, 1014.0), n=400)
    for run in (1, 2, 3):
        run_folder(root, "C3", run, freezes([2000.0 + run] * 399 + [None]))
    rows = []
    for r in CFG["outcomes"]["rows"]:
        more = {"marks": True, "loss": {"live": "live_period", "target": "live_period"}} if r["marks"] else {}
        if r["cell"] == "K3.P3.adopt":
            more["target"] = "new"
        rows.append((r["cell"], 99, more))
        rows.append((r["cell"], 1, {**more, "live": ["refused", "refused"], "effects_retry_failed": 1}))
    rows.append(("K3.P3.default", 4, {"target": "mixed"}))
    # Rows of the table that say fail, with many causes: the words of the last column must break into lines.
    rows.append(("K4.P3.adopt", 1, {"target": "committed_lost", "live": ["no_wake", "too_old"], "frozen": "mixed",
                                    "checks_failed": {"split": 2, "agent_id": 1, "false_report": 0}, "leftover_after": 2}))
    rows.append(("K2.P1.adopt", 1, {"void": "interrupt_unproved", "void_defect": True}))
    crash_folder(root, plan(*rows))


class TestTheFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name) / "runs"
        cls.root.mkdir()
        made_up_run(cls.root)
        cls.res = e3.analyse(cls.root, CFG)
        cls.made = e3.numbers(cls.res)
        cls.names = {n["macro"] for n in cls.made}
        cls.files = {name: (REPO / "paper" / name).read_text(encoding="utf-8") for name, _ in e3.PAPER_FILES}
        cls.alias = dict(re.findall(r"^\\kalias\{(\w+)\}\{(\w+)\}$", cls.files["e3-slots.tex"], flags=re.M))

    def test_a_build_writes_the_three_files_and_is_the_same_twice(self) -> None:
        outs = []
        for name in ("a", "b"):
            out = Path(self.tmp.name) / name
            with redirect_stdout(io.StringIO()) as text:
                self.assertEqual(e3.main(["--runs", str(self.root), "--out", str(out)]), 0)
            self.assertIn(f"numbers_e3.tex: {len(self.made)} macros", text.getvalue())
            outs.append({p.name: p.read_text(encoding="utf-8") for p in sorted(out.iterdir())})
            self.assertEqual(text.getvalue().split("numbers_e3.tex:")[0], outs[-1]["e3_report.txt"])
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(sorted(outs[0]), sorted(e3.OUTPUT_FILES))
        self.assertEqual(outs[0]["numbers_e3.csv"].splitlines()[0], ",".join(e3.NUMBERS_COLUMNS))
        self.assertEqual(len(outs[0]["numbers_e3.csv"].splitlines()), len(self.made) + 1)
        self.assertEqual(len(re.findall(r"^\\newcommand\{\\NumRec[A-Za-z]+\}\{[^{}]*\}% src=", outs[0]["numbers_e3.tex"], flags=re.M)), len(self.made))

    def test_every_file_that_the_module_writes_passes_the_leak_rule(self) -> None:
        for fill in (made_up_run, wide_run):
            with tempfile.TemporaryDirectory() as d:
                fill(Path(d) / "runs")
                with redirect_stdout(io.StringIO()):
                    e3.main(["--runs", str(Path(d) / "runs"), "--out", str(Path(d) / "out")])
                for name in e3.OUTPUT_FILES:
                    text = (Path(d) / "out" / name).read_text(encoding="utf-8")
                    leak_check.check_tree(text.splitlines())  # raises on a finding
                    self.assertNotRegex(text, r"\s/\s", name)  # a division is written in words: a slash after a space is the form of a path
        with self.assertRaisesRegex(e3.E3Error, "an output would break the leak rule"):
            res = e3.analyse(self.root, CFG)
            res.crash.notes.append("see" + SOME_PATH)
            e3.outputs(res)

    def test_every_macro_has_letters_only_one_value_and_a_formula(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            wide_run(Path(d))
            void = plan(("K3.P2.adopt", 2, {"void": "no_hook_line"}), ("K3.P2.adopt", 1, {"void": "interrupt_unproved", "void_defect": True}))
            crash_folder(Path(d), void, sub="more")
            for row, _ in void:
                row["run_id"] = "run2"
            crash_folder(Path(d), void, sub="more")
            wide = e3.numbers(e3.analyse(d, CFG))
        for made in (self.made, wide):
            self.assertEqual(len({n["macro"] for n in made}), len(made))
            for n in made:
                self.assertRegex(n["macro"], r"^NumRec[A-Za-z]+$")
                self.assertTrue(n["formula"] and n["what"] and n["cells"] and n["rows"].isdigit(), n["macro"])
                self.assertNotRegex(n["printed"], r"[{}\\%#&$^~]", n["macro"])  # nothing that TeX reads as a command

    def test_the_made_up_run_gives_the_values_of_the_plans_sentences(self) -> None:
        p = {n["macro"]: n["printed"] for n in self.made}
        self.assertEqual([p[m] for m in ("NumRecWinIdleMedianMs", "NumRecWinIdlePNineFiveMs", "NumRecWinSyncWritesMedianMs",
                                         "NumRecWinSyncWritesPNineFiveMs", "NumRecWinGateAroundMedianMs", "NumRecWinGateAroundRunsAbove",
                                         "NumRecWinGateAlwaysCodedNotCommitted", "NumRecWinGateAlwaysNotCommitted", "NumRecWinGateAroundMaxMs")],
                         ["12.0", "14.0", "32.0", "33.0", "202", "3 of 3", "4 of 5", "0 of 30", "203"])
        self.assertNotIn("NumRecWinGateAlwaysCodedMedianMs", p)  # fewer than 95% committed: the share, and no window
        self.assertEqual((p["NumRecSentInterruptions"], p["NumRecSentResets"], p["NumRecSentInterruptionsMarks"]), ("60", "16", "8"))
        # Setting off, 4 trials in each cell of K2 to K4: 9 adopt cells with 3 lost periods, 2 after the commit with 2, and
        # 2 default cells with 6 fresh agents. Each of the 52 trials has a loss.
        self.assertEqual(4 * (9 * 3 + 2 * 2 + 2 * 6), 172)
        self.assertEqual((p["NumRecSentCrashLossReported"], p["NumRecSentCrashLossReportedAgents"], p["NumRecSentCrashLossReportedMarks"],
                          p["NumRecSentCrashLossReportedAgentsMarks"]), ("0 of 52", "0 of 172", "8 of 8", "24 of 24"))
        self.assertEqual((p["NumRecSentResetFrozenAdopt"], p["NumRecSentWhole"], p["NumRecExperimentId"], p["NumRecOutFailedCellNames"]),
                         ("16 of 16", "52 of 52", "E62", "none"))
        self.assertEqual(self.res.exit_code, 0)

    def test_the_tracked_files_are_what_the_command_writes(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(e3.main(["--paper", d]), 0)
            for name, text in e3.PAPER_FILES:
                self.assertEqual(self.files[name], text(CFG))
                self.assertEqual((Path(d) / name).read_text(encoding="utf-8"), self.files[name])

    def test_the_files_hold_names_and_no_value_of_a_run(self) -> None:
        for line in self.files["e3-slots.tex"].splitlines():
            self.assertRegex(line, r"^(%.*|\\kalias\{Rec\w+\}\{NumRec\w+\}|)$")
        labels = {c["label"] for c in CFG["window"]["cells"]} | {r["label"] for r in CFG["outcomes"]["rows"]}
        for name in ("e3-window-table.tex", "e3-outcomes-table.tex"):
            text = self.files[name]
            self.assertNotIn("NumRec", text)
            code = "\n".join(ln for ln in text.splitlines() if not ln.startswith(("%", "\\providecommand")))
            for token in ("95th", "3pt", "p{" + e3.WORDS_WIDTH + "}"):
                code = code.replace(token, "")
            self.assertNotRegex(code, r"[0-9]")  # no digit outside a comment: no value
            for line in code.splitlines():
                if " & " in line and not line.startswith(("Load beside", "Interruption &")):
                    label, *cells = line.removesuffix("\\\\").split(" & ")
                    self.assertIn(label, labels)
                    for cell in cells:
                        self.assertRegex(cell, r"^\\rec[vw]\{Rec\w+\}\{[A-Za-z]+\}$")

    def test_every_macro_is_reached_through_a_slot(self) -> None:
        stems = sorted(self.alias.values(), key=len, reverse=True)
        self.assertNotIn("NumRec", stems)
        self.assertFalse([n for n in self.names if not any(n.startswith(s) for s in stems)])

    def test_every_cell_of_the_two_tables_has_a_macro_for_a_run_with_rows(self) -> None:
        read = [pair for name in ("e3-window-table.tex", "e3-outcomes-table.tex")
                for pair in re.findall(r"\\rec[vw]\{(\w+)\}\{(\w+)\}", self.files[name])]
        self.assertEqual(len(read), 8 * len(e3.WINDOW_COLUMNS) + 2 + 18 * (len(e3.TARGET_COLUMNS) + len(e3.OTHER_COLUMNS)) + 12)
        lacking = sorted({self.alias[slot] + suffix for slot, suffix in read} - self.names)
        # Only what the rules do not let print: the window of the cell whose freezes did not commit, a 95th percentile of
        # 30 values, the comparison of the idle cells with themselves, and the two counts of a stop that is none.
        self.assertEqual(lacking, ["NumRecWinGateAlwaysCodedMaxMs", "NumRecWinGateAlwaysCodedMedianMs", "NumRecWinGateAlwaysCodedPNineFiveMs",
                                   "NumRecWinGateAlwaysCodedRunsAbove", "NumRecWinGateAlwaysCodedTimed", "NumRecWinGateAlwaysPNineFiveMs",
                                   "NumRecWinIdleRunsAbove", "NumRecWinTableStopEmptyRuns", "NumRecWinTableStopFreezes"])

    def test_the_tables_build_in_the_papers_class_and_each_is_at_most_seven_inches_wide(self) -> None:
        main = (REPO / "paper" / "main.tex").read_text(encoding="utf-8")
        helpers = [ln for ln in main.splitlines() if ln.startswith(("\\newcommand{\\kalias}", "\\newcommand{\\kname}"))]
        self.assertEqual(len(helpers), 2)
        self.assertEqual(main.splitlines()[0], "\\documentclass[conference]{IEEEtran}")
        with tempfile.TemporaryDirectory(dir=os.environ.get("E3_TEX_TMP") or None) as d:
            folder = Path(d)
            command = tex_command(folder)
            if command is None:
                self.skipTest("no pdflatex and no TeX image on this host")
            os.chmod(folder, 0o755)
            stopped = Path(d) / "stopped"
            idle_runs(stopped)
            run_folder(stopped, "C0-dense", 1, freezes([10.0] * 19 + [None]))
            wide = Path(d) / "wide"
            wide_run(wide)
            tabulars = [t for name in ("e3-window-table.tex", "e3-outcomes-table.tex")
                        for t in re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}", self.files[name], flags=re.S)]
            self.assertEqual(len(tabulars), 3)
            for name, text in self.files.items():
                (folder / name).write_text(text, encoding="utf-8")
            for i, tabular in enumerate(tabulars):
                (folder / f"tabular{i}.tex").write_text(tabular + "\n", encoding="utf-8")
            cases = (("numbers", e3.render_tex(self.made)), ("none", "% no run\n"), ("wide", e3.render_tex(e3.numbers(e3.analyse(wide, CFG)))),
                     ("stopped", e3.render_tex(e3.numbers(e3.analyse(stopped, CFG)))))
            for case, numbers in cases:
                (folder / "numbers_e3.tex").write_text(numbers, encoding="utf-8")
                (folder / "tables.tex").write_text("\n".join([
                    main.splitlines()[0], *helpers, "\\input{numbers_e3.tex}", "\\input{e3-slots.tex}", "\\newsavebox{\\recbox}", e3.READER, e3.WORDS_READER,
                    "\\begin{document}",
                    *[f"\\sbox{{\\recbox}}{{{e3.SMALL}\n\\input{{tabular{i}.tex}}}}\\typeout{{RECWIDTH {i} \\the\\wd\\recbox}}" for i in range(3)],
                    "\\begin{table*}[t]\\centering\\caption{The window.}\\input{e3-window-table.tex}\\end{table*}",
                    "\\begin{table*}[t]\\centering\\caption{What returns.}\\input{e3-outcomes-table.tex}\\end{table*}",
                    "Text.", "\\end{document}", ""]), encoding="utf-8")
                done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stdout[-3000:])
                widths = {int(i): float(pt) / 72.27 for i, pt in re.findall(r"RECWIDTH (\d) ([0-9.]+)pt", done.stdout)}
                keep = os.environ.get("E3_TEX_KEEP")
                if keep:
                    shutil.copy(folder / "tables.pdf", Path(keep) / f"tables-{case}.pdf")
                    (Path(keep) / f"widths-{case}.txt").write_text("".join(f"tabular {i}: {w:.2f} in\n" for i, w in sorted(widths.items())))
                self.assertEqual(sorted(widths), [0, 1, 2], case)
                for i, inches in widths.items():
                    self.assertLessEqual(inches, 7.0, f"{case}: tabular {i} is {inches:.2f} inches wide")
                self.assertGreater(max(widths.values()), 4.0)
                self.assertNotIn("Overfull \\hbox", done.stdout, case)
                self.assertGreater((folder / "tables.pdf").stat().st_size, 1000)
                (folder / "tables.pdf").unlink()


if __name__ == "__main__":
    unittest.main()
