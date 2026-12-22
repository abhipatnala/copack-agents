"""The four independent switches of the fleet harness, on stubs.

Two things are proved. A call without the new arguments does what df43d56
did: the base commit's module and today's module run the same fleet and
their traces are compared. And each switch changes one thing only.
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import messy_real_world_stress as messy
from harness_fleet_stubs import load_messy_at, prompts_by_agent, run_batch_on, run_main, trace

BASE = "df43d56833c6888fa08ed88415686c9242996a54"
LEGACY = ("unscheduled", "delta_lru_fcfs", "coloc_v22", "coloc_v23", "coloc_v24")


def run_cell(n: int = 6, seed: int = 42, mode: str = "delta", **switches) -> tuple[dict, dict, object]:
    with tempfile.TemporaryDirectory(prefix="hf_sw_") as d:
        cell = messy.resolve_cell(mode, **switches) if switches or mode == "delta" else None
        rec, row = run_batch_on(messy, n, seed, Path(d), mode, cell=cell)
        return trace(rec, Path(d)), row, rec


T = dict(evict="auto_belady", sched="vft", io_gate=True, admit_order="warm")


class TestDefaultsKeepTheBaseBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = load_messy_at(BASE)

    def test_every_old_mode_runs_as_at_the_base_commit(self) -> None:
        for mode in LEGACY:
            for priority in (False, True):
                with self.subTest(mode=mode, priority=priority):
                    with tempfile.TemporaryDirectory(prefix="hf_eq_") as d:
                        rec, row_b = run_batch_on(self.base, 16, 42, Path(d), mode, use_priority=priority)
                        want = trace(rec, Path(d))
                    with tempfile.TemporaryDirectory(prefix="hf_eq_") as d:
                        rec, row_h = run_batch_on(messy, 16, 42, Path(d), mode, use_priority=priority)
                        got = trace(rec, Path(d))
                    self.assertEqual(got["created"], want["created"])
                    self.assertEqual(got["coordinator"], want["coordinator"])
                    self.assertEqual(got["agents"], want["agents"])
                    # The metric columns keep their names and order. New, after them:
                    # end_cause, and the scheduler key's own token and counts.
                    self.assertEqual(
                        list(row_h),
                        [*row_b, "end_cause", "sched", "sched_stamps", "sched_service_reports",
                         "planned_turns", "verify_planned"],
                    )
                    self.assertEqual((row_h["planned_turns"], row_h["verify_planned"]),
                                     (row_h["completed_turns"], 16))
                    self.assertEqual(row_h["sched"], "vft" if priority else "fcfs")
                    self.assertEqual(row_h["end_cause"], "target_reached")
        print(f"{len(LEGACY) * 2} old mode and priority pairs: same trace as df43d56 (N=16)")

    def test_bundles_of_the_old_modes(self) -> None:
        # (io gate, phase table, KV GC, evict label, admit label) as read from df43d56.
        want = {
            "unscheduled": (False, False, False, "lru", "fifo"),
            "delta_lru_fcfs": (False, False, False, "lru", "fifo"),
            "coloc_v22": (False, False, False, "auto_belady", "fifo"),
            "coloc_v23": (True, True, True, "auto_belady", "warm"),
            "coloc_v24": (True, True, True, "auto_belady", "warm"),
        }
        for mode, (gate, shm, gc, evict, admit) in want.items():
            c = messy.resolve_cell(mode)
            self.assertEqual((c.io_gate, c.use_phase_shm, c.use_kv_gc, c.evict, c.admit_order), (gate, shm, gc, evict, admit))
            self.assertEqual(c.coordinator_mode, mode)
            self.assertFalse(c.pass_admit_order)
            self.assertEqual(c.sched, "fcfs")
            self.assertEqual(messy.resolve_cell(mode, priority=True).sched, "vft")

    def test_the_kv_collector_is_an_option_and_without_it_the_cell_is_as_before(self) -> None:
        # --kv-gc off turns the collector off in every cell that had it, on turns it on, and it changes
        # nothing else of the cell. With no option the cell is the one of before the option.
        for mode, evict in (("coloc_v24", None), ("coloc_v22", None), ("delta", "lru"), ("delta", "phase_eta_v1"),
                            ("delta", "none")):
            more = {} if evict is None else {"evict": evict, "sched": "fcfs", "io_gate": False, "admit_order": "fifo"}
            plain = messy.resolve_cell(mode, **more)
            with self.subTest(mode=mode, evict=evict):
                self.assertEqual(messy.resolve_cell(mode, kv_gc=None, **more), plain)
                self.assertEqual(plain.use_kv_gc, mode == "coloc_v24" or evict in ("lru", "phase_eta_v1"))
                for value, on in (("off", False), ("on", True)):
                    self.assertEqual(messy.resolve_cell(mode, kv_gc=value, **more),
                                     dataclasses.replace(plain, use_kv_gc=on))
        with self.assertRaisesRegex(ValueError, "--kv-gc"):
            messy.resolve_cell("coloc_v24", kv_gc="maybe")
        args = messy.build_parser().parse_args(["--mode", "coloc_v24"])
        self.assertIsNone(args.kv_gc)
        self.assertEqual(messy.build_parser().parse_args(["--mode", "coloc_v24", "--kv-gc", "off"]).kv_gc, "off")

    def test_kv_gc_off_makes_no_collector_and_the_rest_of_the_run_is_the_same(self) -> None:
        on, _, _ = run_cell(evict="lru", sched="fcfs", io_gate=False, admit_order="fifo")
        off, _, _ = run_cell(evict="lru", sched="fcfs", io_gate=False, admit_order="fifo", kv_gc="off")
        self.assertEqual((on["created"], off["created"]), (["kv_gc"], []))
        self.assertEqual(off["agents"], on["agents"])


class TestEachSwitchAlone(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.t_trace, cls.t_row, cls.t_rec = run_cell(**T)

    def test_explicit_treatment_equals_old_coloc_v24_with_priority(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_sw_") as d:
            rec, _ = run_batch_on(messy, 6, 42, Path(d), "coloc_v24", use_priority=True)
            old = trace(rec, Path(d))
        new = self.t_trace
        self.assertEqual(new["created"], old["created"])
        self.assertEqual(new["agents"], old["agents"])
        coord_new = dict(new["coordinator"])
        self.assertIs(coord_new.pop("use_smart_admit_order"), True)
        self.assertEqual(
            {k: v for k, v in coord_new.items() if k not in ("cgroup_name", "work_dir")},
            {k: v for k, v in old["coordinator"].items() if k not in ("cgroup_name", "work_dir")},
        )
        self.assertEqual(self.t_row["mode"], "delta")

    def test_stock_bundle_equals_old_control_plus_the_kv_gc(self) -> None:
        stock, _, _ = run_cell(evict="lru", sched="fcfs", io_gate=False, admit_order="fifo")
        with tempfile.TemporaryDirectory(prefix="hf_sw_") as d:
            rec, _ = run_batch_on(messy, 6, 42, Path(d), "delta_lru_fcfs")
            old = trace(rec, Path(d))
        self.assertEqual(stock["agents"], old["agents"])
        # Known, wanted difference: every cell with offload runs the NVMe KV collector.
        self.assertEqual(stock["created"], ["kv_gc"])
        self.assertEqual(old["created"], [])
        self.assertEqual(stock["coordinator"]["mode"], "coloc_v24")
        self.assertIs(stock["coordinator"]["use_smart_admit_order"], False)

    def test_evict_changes_only_the_phase_table(self) -> None:
        for evict, created in (
            ("lru", ["io_gate", "kv_gc"]), ("arc", ["io_gate", "kv_gc"]),
            ("high_queue", ["io_gate", "kv_gc", "phase_shm"]), ("none", ["io_gate"]),
        ):
            with self.subTest(evict=evict):
                tr, _, _ = run_cell(**{**T, "evict": evict})
                self.assertEqual(tr["created"], created)
                self.assertEqual(tr["agents"], self.t_trace["agents"])
                self.assertEqual(tr["coordinator"], self.t_trace["coordinator"])

    def test_sched_changes_only_the_priority(self) -> None:
        def priorities(rec) -> list:
            return [e["priority"] for e in rec.events if e["kind"] == "llm_call"]

        def without_priority(tr: dict) -> dict:
            return {a: [[x for x in item if not (isinstance(x, tuple) and x[0] == "has_priority")] for item in ev]
                    for a, ev in tr["agents"].items()}

        fcfs_tr, _, fcfs = run_cell(**{**T, "sched": "fcfs"})
        srpf_tr, _, srpf = run_cell(**{**T, "sched": "srpf"})
        self.assertTrue(all(p is None for p in priorities(fcfs)))
        self.assertTrue(all(isinstance(p, int) for p in priorities(srpf)))
        self.assertTrue(all(isinstance(p, int) for p in priorities(self.t_rec)))
        # srpf is static: the new-token estimate, with no time in it.
        first = {a: p[0] for a, p in prompts_by_agent(srpf).items()}
        for e in srpf.events:
            if e["kind"] == "llm_call" and e["prompt"] == first[e["agent"]]:
                self.assertEqual(e["priority"], max(256, len(e["prompt"]) // 4))
        for tr in (fcfs_tr, srpf_tr):
            self.assertEqual(tr["created"], self.t_trace["created"])
            self.assertEqual(tr["coordinator"], self.t_trace["coordinator"])
            self.assertEqual(without_priority(tr), without_priority(self.t_trace))

    def test_io_gate_changes_only_the_gate(self) -> None:
        tr, _, rec = run_cell(**{**T, "io_gate": False})
        self.assertEqual(tr["created"], ["kv_gc", "phase_shm"])
        self.assertEqual(tr["coordinator"]["io_gate_path"], "")
        self.assertTrue(self.t_trace["coordinator"]["io_gate_path"].endswith("gate.shm"))
        self.assertTrue(all(not e["io_gate"] for e in rec.events if e["kind"] == "llm_call"))
        self.assertTrue(all(e["io_gate"] for e in self.t_rec.events if e["kind"] == "llm_call"))
        rest = {k: v for k, v in tr["coordinator"].items() if k != "io_gate_path"}
        self.assertEqual(rest, {k: v for k, v in self.t_trace["coordinator"].items() if k != "io_gate_path"})

    def test_admit_order_changes_only_the_coordinator_flag(self) -> None:
        tr, _, _ = run_cell(**{**T, "admit_order": "fifo"})
        self.assertIs(tr["coordinator"]["use_smart_admit_order"], False)
        self.assertIs(self.t_trace["coordinator"]["use_smart_admit_order"], True)
        self.assertEqual(tr["created"], self.t_trace["created"])
        self.assertEqual(tr["agents"], self.t_trace["agents"])


class TestCommandLine(unittest.TestCase):
    def dry(self, *argv: str, **env: str) -> dict:
        with tempfile.TemporaryDirectory(prefix="hf_cli_") as d:
            r = run_main(messy, Path(d), ["--dry-run", "--n-list", "4", *argv], env)
            if r["rc"] == 0:
                r["json"] = json.loads(r["stdout"].strip().splitlines()[-1])
            return r

    def test_dry_run_prints_the_resolved_cell_and_starts_nothing(self) -> None:
        r = self.dry("--mode", "delta", "--evict", "arc", "--sched", "srpf", "--no-io-gate", "--admit-order", "fifo")
        self.assertEqual(r["rc"], 0, r["stderr"])
        cell = r["json"]["cell"]
        self.assertEqual((cell["evict"], cell["sched"], cell["io_gate"], cell["admit_order"]), ("arc", "srpf", False, "fifo"))
        self.assertEqual(r["rec"].events, [])
        self.assertFalse(r["out_csv"].exists())

    def test_unknown_switch_values_are_refused(self) -> None:
        ok = ["--mode", "delta", "--evict", "lru", "--sched", "fcfs", "--io-gate", "--admit-order", "fifo"]
        self.assertEqual(self.dry(*ok)["rc"], 0)
        for flag, bad in (("--evict", "belady"), ("--sched", "edf"), ("--admit-order", "lifo"), ("--mode", "v25")):
            argv = list(ok)
            argv[argv.index(flag) + 1] = bad
            with self.subTest(flag=flag):
                r = self.dry(*argv)
                self.assertEqual(r["rc"], 2)
                self.assertIn("invalid choice", r["stderr"])
        with self.assertRaises(ValueError):
            messy.resolve_cell("delta", evict="belady", sched="fcfs", io_gate=True, admit_order="fifo")

    def test_fleet_size_zero_is_refused(self) -> None:
        for n_list in ("0", "48,0", "-1"):
            with self.subTest(n_list=n_list):
                r = self.dry("--mode", "coloc_v24", "--n-list", n_list)
                self.assertEqual(r["rc"], 2)

    def test_delta_needs_all_four_switches(self) -> None:
        r = self.dry("--mode", "delta", "--evict", "lru", "--sched", "fcfs", "--io-gate")
        self.assertEqual(r["rc"], 2)
        self.assertIn("--mode delta bundles nothing", r["stderr"])

    def test_priority_against_sched_fcfs_is_refused(self) -> None:
        r = self.dry("--mode", "coloc_v24", "--priority", "--sched", "fcfs")
        self.assertEqual(r["rc"], 2)
        self.assertEqual(self.dry("--mode", "coloc_v24", "--priority", "--sched", "vft")["rc"], 0)

    def test_io_gate_bare_flag(self) -> None:
        r = self.dry("--mode", "delta_lru_fcfs", "--io-gate")
        self.assertEqual(r["rc"], 0, r["stderr"])
        self.assertIs(r["json"]["cell"]["io_gate"], True)
        self.assertEqual(r["json"]["io_gate_path"], "/dev/shm/coloc_io_gate.shm")

    def test_io_gate_bare_flag_before_another_option(self) -> None:
        r = self.dry("--mode", "delta_lru_fcfs", "--io-gate", "--seed", "7")
        self.assertEqual(r["rc"], 0, r["stderr"])
        self.assertIs(r["json"]["cell"]["io_gate"], True)
        self.assertEqual(r["json"]["row"]["seed"], 7)

    def test_io_gate_with_a_path_keeps_the_mode_bundle(self) -> None:
        for mode, state in (("delta_lru_fcfs", False), ("coloc_v24", True)):
            r = self.dry("--mode", mode, "--io-gate", "/dev/shm/other_gate.shm")
            self.assertEqual(r["rc"], 0, r["stderr"])
            self.assertIs(r["json"]["cell"]["io_gate"], state)
            self.assertEqual(r["json"]["io_gate_path"], "/dev/shm/other_gate.shm")

    def test_no_io_gate(self) -> None:
        r = self.dry("--mode", "coloc_v24", "--no-io-gate")
        self.assertEqual(r["rc"], 0, r["stderr"])
        self.assertIs(r["json"]["cell"]["io_gate"], False)
        r = self.dry("--mode", "coloc_v24", "--no-io-gate", "--io-gate", "/dev/shm/other_gate.shm")
        self.assertEqual(r["rc"], 0, r["stderr"])
        self.assertIs(r["json"]["cell"]["io_gate"], False)
        self.assertEqual(r["json"]["io_gate_path"], "/dev/shm/other_gate.shm")

    def test_io_gate_and_no_io_gate_together_are_refused(self) -> None:
        r = self.dry("--mode", "coloc_v24", "--io-gate", "--no-io-gate")
        self.assertEqual(r["rc"], 2)
        self.assertIn("contradict", r["stderr"])

    def test_io_gate_word_values_and_two_paths_are_refused(self) -> None:
        self.assertEqual(self.dry("--mode", "coloc_v24", "--io-gate", "on")["rc"], 2)
        self.assertEqual(self.dry("--mode", "coloc_v24", "--io-gate", "/a/g", "--io-gate-path", "/b/g")["rc"], 2)
        r = self.dry("--mode", "coloc_v24", "--io-gate-path", "/dev/shm/g2.shm")
        self.assertEqual(r["json"]["io_gate_path"], "/dev/shm/g2.shm")


if __name__ == "__main__":
    unittest.main()
