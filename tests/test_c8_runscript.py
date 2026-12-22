"""Test C in the one-host run script (--plan c8 and --plan c8-smoke): the plans, the square, the lists, the
refusals and the dry run. No test starts a VM, a server or a cgroup write: the lane is a stand-in of this
file's own (test_c8_runscript_cells.py runs it), or the dry run prints only.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
ONE_HOST = REPO / "scripts" / "run_one_host.py"
GIB = 1024 ** 3


def load_one_host():
    spec = importlib.util.spec_from_file_location("run_one_host_c8", ONE_HOST)
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_one_host_c8"] = module
    spec.loader.exec_module(module)
    return module


oh = load_one_host()

# The eight conditions as (rule, tier_bytes, file_tier). Condition 5 depends on the corrected order.
CONDITIONS = [("phase_eta_v1", 3221225472, 0), ("lru_logged", 3221225472, 0), ("phase_eta_v1", 17179869184, 0),
      ("lru_logged", 17179869184, 0), ("ttl_hold", 17179869184, 0), None, ("phase_eta_v1", 17179869184, 1),
      ("lru_logged", 17179869184, 1)]
SERVER_KEYS = ["server", "gpu", "port", "base_url", "condition", "rule", "tier_bytes", "file_tier", "sessions", "kv_dir",
            "phase_shm", "server_log", "stats_file"]


def build_c8_fleets(td: Path, seeds=(2001, 2002, 2003), horizon_s: float = 1200.0, agents_off: int = 0,
                    groups=(48,)) -> Path:
    """A fleet folder and a table with C's files: C8 for each seed, C8-smoke and C8-probe of seed 2000, for each
    count of sessions a server in `groups`. `agents_off` makes every file hold that many sessions fewer than its
    line says."""
    fleets = td / "fleets"
    fleets.mkdir(exist_ok=True)
    lines = []
    wanted = [w for g in groups for w in [("C8", 8 * g, s) for s in seeds] + [("C8-smoke", 8 * g, 2000),
                                                                              ("C8-probe", 7 * g, 2000)]]
    for exp, n, seed in wanted:
        wid = f"{exp.lower()}-n{n}-s{seed}"
        agents = [{"agent_id": f"{exp.lower()}-a{i:03d}", "calls": [{"tool": "t", "llm_ms": 1, "output_tokens": 1}]}
                  for i in range(n - agents_off)]
        data = json.dumps({"schema": "copack-fleet/1", "id": wid, "agents": agents, "source": {"name": "a test"},
                           "scaling": {"horizon_ms": horizon_s * 1000}}).encode()
        (fleets / f"{wid}.json").write_bytes(data)
        lines.append(f"{exp} {n} x x x {horizon_s:g} x x {seed} {wid} {hashlib.sha256(data).hexdigest()}")
    table = td / "fleets_c8.built"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def run_main(argv: list[str], env: dict | None = None) -> tuple[int, str]:
    out = io.StringIO()
    with mock.patch.dict(os.environ, env or {}), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code = oh.main(argv)
        except SystemExit as exc:  # argparse's refusals
            code = exc.code
    return code, out.getvalue()


def args_of(*more: str):
    return oh.parse_args(["--harness", "replay", "--runtime", "mock", *more])


class TestConditionsAndSquare(unittest.TestCase):
    def test_the_eight_conditions_with_both_corrected_orders(self) -> None:
        for corrected, five in (("think_as_acting", ("think_as_acting", 17179869184, 0)),
                                ("none", ("ttl_hold", 17179869184, 1))):
            got = [(c["rule"], c["tier_bytes"], c["file_tier"]) for c in oh.c8_conditions(corrected)]
            self.assertEqual(got, [five if x is None else x for x in CONDITIONS])
        self.assertEqual(oh.C8_SMALL_TIER, 3 * GIB)
        self.assertEqual(oh.C8_BIG_TIER, 16 * GIB)
        with self.assertRaises(ValueError):
            oh.c8_conditions("lru")

    def test_the_square_uses_two_string_seeded_draws(self) -> None:
        for seed in (2001, 2002, 2003, 7):
            perm, order = oh.c8_square(seed)
            want_perm, want_order = list(range(8)), list(range(8))
            random.Random(f"{seed}:conditions").shuffle(want_perm)
            random.Random(f"{seed}:cells").shuffle(want_order)
            self.assertEqual((perm, order), (want_perm, want_order))
        self.assertNotEqual(oh.c8_square(2001), oh.c8_square(2002))

    def test_the_square_meets_each_group_condition_and_gpu_once(self) -> None:
        for seed in (2001, 2002, 2003, *range(10)):
            for corrected in oh.C8_CORRECTED_ORDERS:
                cells = oh.c8_plan(seed, corrected)
                perm, order = oh.c8_square(seed)
                self.assertEqual([c["cell"] for c in cells], order)
                self.assertEqual([c["order"] for c in cells], list(range(8)))
                self.assertEqual(sorted(c["cell"] for c in cells), list(range(8)))
                servers = [oh.c8_servers(c, "t", 384, Path("raw"), "mock") for c in cells]
                # Each cell holds each condition once.
                for s in servers:
                    self.assertEqual(sorted(x["condition"] for x in s), list(range(8)))
                # Each group (server g, sessions 48g to 48g + 47) meets each condition once, and each condition
                # meets each GPU once.
                for g in range(8):
                    self.assertEqual(sorted(s[g]["condition"] for s in servers), list(range(8)))
                for cond in range(8):
                    self.assertEqual(sorted(x["gpu"] for s in servers for x in s if x["condition"] == cond),
                                     list(range(8)))
                # The rule of the part: in cell c, server g runs condition perm[(g + c) % 8], with its values.
                conds = oh.c8_conditions(corrected)
                for call, s in zip(cells, servers):
                    for x in s:
                        k = perm[(x["server"] + call["cell"]) % 8]
                        self.assertEqual(x["condition"], k)
                        self.assertEqual((x["rule"], x["tier_bytes"], x["file_tier"]),
                                         (conds[k]["rule"], conds[k]["tier_bytes"], conds[k]["file_tier"]))
                        self.assertEqual((x["gpu"], x["sessions"]), (x["server"], 48))

    def test_the_cut_to_24_reads_each_servers_sessions_by_e1s_functions(self) -> None:
        fleet = {"agents": [{"agent_id": f"a{i}"} for i in range(4)]}
        servers = [{"sessions": 2}, {"sessions": 2}]

        def rows(late_s: dict) -> list[dict]:
            return [{"agent_id": a, "step": "0", "sched_s": "10.0", "arrival_s": str(10.0 + late)}
                    for a, late in late_s.items()]

        on_time = rows({"a0": 0.1, "a1": 0.2, "a2": 0.3, "a3": 0.9})
        cut, p95s = oh.c8_cut_24(on_time, fleet, servers)
        self.assertEqual((cut, [round(p, 6) for p in p95s]), (0, [200.0, 900.0]))
        self.assertEqual(oh.c8_cut_24(rows({"a0": 0.1, "a1": 0.2, "a2": 0.3, "a3": 1.5}), fleet, servers)[0], 1)
        # A server whose sessions have no tool command cannot show that it holds: E1's T4 rule fails it too.
        self.assertEqual(oh.c8_cut_24(rows({"a0": 0.1, "a1": 0.2}), fleet, servers)[0], 1)
        self.assertEqual(oh.E1_T4_LATE_P95_MS, 1000.0)


class TestCallsAndLists(unittest.TestCase):
    def test_the_servers_file_and_the_lanes_lists_come_from_one_list(self) -> None:
        for call in oh.c8_plan(2001, "none") + oh.c8_smoke_plan(2000, "think_as_acting"):
            raw = Path("raw") / "runs" / "E64"
            servers = oh.c8_servers(call, "oh_x", oh.c8_lane_n(call), raw, "firecracker")
            self.assertEqual([list(s) for s in servers], [SERVER_KEYS] * len(servers))
            self.assertEqual([s["server"] for s in servers], sorted(s["server"] for s in servers))
            lists = oh.c8_lane_lists(servers)
            for switch, key in (("COPACK_C_GPUS", "gpu"), ("COPACK_C_PORTS", "port"), ("COPACK_C_RULES", "rule"),
                                ("COPACK_C_TIER_BYTES", "tier_bytes"), ("COPACK_C_FILE_TIER", "file_tier"),
                                ("COPACK_C_KV_DIRS", "kv_dir"), ("COPACK_C_PHASE_SHMS", "phase_shm")):
                self.assertEqual(lists[switch].split(","), [str(s[key]) for s in servers])
            for s in servers:
                i = s["server"]
                self.assertEqual((s["gpu"], s["port"], s["base_url"]), (i, 8000 + i, f"http://127.0.0.1:{8000 + i}"))
                self.assertEqual(s["kv_dir"], f"/mnt/nvme/coloc/kvcache/s{i}")
                self.assertEqual(s["phase_shm"], f"/dev/shm/coloc_phase_table_s{i}.shm")
                self.assertEqual(s["server_log"], str(raw / f"vllm_fc_pathfinder_oh_x_n{oh.c8_lane_n(call)}_s{i}.log"))
                self.assertEqual(s["stats_file"], str(raw / f"stats_fc_pathfinder_firecracker_oh_x_s{i}.json"))
            self.assertNotIn("lru", lists["COPACK_C_RULES"].split(","))

    def test_the_smoke_has_its_full_cell_its_restart_step_and_its_probe_steps(self) -> None:
        calls = oh.c8_smoke_plan(2000, "think_as_acting")
        self.assertEqual([(c["kind"], c["step"], c["fleet"], c["sessions"], len(c["servers"])) for c in calls], [
            ("smoke_full", "full", "C8-smoke", 384, 8), ("smoke_restart", "restart", None, 0, 8),
            ("smoke_probe_alone", "probe_alonea", None, 0, 1), ("smoke_probe_alone", "probe_aloneb", None, 0, 1),
            ("smoke_probe_busy", "probe_busy", "C8-probe", 336, 8)])
        self.assertEqual([c["order"] for c in calls], list(range(5)))
        self.assertTrue(all(c["cell"] is None for c in calls))
        full = calls[0]["servers"]
        self.assertEqual([s["condition"] for s in full], list(range(8)))
        self.assertEqual([s["sessions"] for s in calls[1]["servers"]], [0] * 8)
        # The busy probe: the probe's own server has 0 sessions, seven servers have 48.
        busy = calls[4]["servers"]
        self.assertEqual([s["sessions"] for s in busy], [0] + [48] * 7)
        self.assertEqual((busy[0]["rule"], busy[0]["tier_bytes"], busy[0]["file_tier"]), ("lru_logged", 16 * GIB, 0))
        self.assertEqual([dict(s, condition=None) for s in full[1:]], busy[1:])  # the busy servers keep the full layout
        self.assertEqual(calls[2]["servers"], [busy[0]])
        # A probe prompt stays under the servers' 28,672 tokens at the plan's 1.52 characters a token, and the
        # fills pass the GPU cache (293 blocks of 256 tokens) and, in the small-tier call, the 3 GiB tier too.
        tokens = oh.C8_PROBE_CHARS / 1.52
        self.assertLess(tokens + oh.C8_PROBE_MAX_TOKENS, 28672)
        self.assertGreater(oh.C8_PROBE_FILL * tokens, 293 * 256)
        self.assertLess((oh.C8_PROBE_FILL + 1) * tokens, 299520)
        self.assertGreater(oh.C8_PROBE_FILL_SMALL * tokens, 293 * 256 + 219 * 256)
        self.assertEqual(calls[3]["servers"][0]["tier_bytes"], 3 * GIB)  # the tier too small: 3 GiB
        self.assertTrue(all(s["condition"] is None for c in calls[2:] for s in c["servers"]))
        cases = [p["case"] for p in calls[2]["probe"]["steps"]]
        self.assertEqual(cases[:9], ["miss", "gpu_hit", *["fill"] * 6, "cpu_hit"])
        self.assertEqual(len(cases), 9 * oh.C8_PROBE_ROUNDS)
        small = [p["case"] for p in calls[3]["probe"]["steps"]]
        self.assertEqual(small, ["miss", *["fill"] * 10, "miss_small_tier"])
        for c in calls[1:]:
            steps = c["probe"]["steps"]
            self.assertEqual([p["step"] for p in steps], list(range(len(steps))))
            self.assertEqual({list(p) == ["step", "server", "case", "seed", "prompt_chars", "max_tokens"] for p in steps},
                             {True})
        # A hit sends the prompt of its miss again: the same seed and size.
        a = calls[2]["probe"]["steps"]
        self.assertEqual({(p["seed"], p["prompt_chars"]) for p in a if p["case"] in ("miss", "gpu_hit", "cpu_hit")},
                         {(oh.C8_PROBE_SEED + 100 * r, oh.C8_PROBE_CHARS) for r in range(oh.C8_PROBE_ROUNDS)})
        self.assertEqual(calls[4]["probe"]["start_after_s"], oh.C8_PROBE_BUSY_AFTER_S)
        self.assertEqual([oh.c8_lane_n(c) for c in calls], [384, 8, 1, 1, 336])

    def test_the_server_groups_rule(self) -> None:
        servers = [{"tier_bytes": 3 * GIB}, {"tier_bytes": 16 * GIB}]
        self.assertEqual(oh.c8_server_max_mb(5000.0, servers), 2 * (5000 + 1024) + 19 * 1024)
        self.assertEqual(oh.c8_server_max_mb(5000.4, servers), 2 * (5000 + 1024) + 19 * 1024 + 1)

    def test_an_e1_call_does_not_pass_on_a_c_switch_of_the_shell(self) -> None:
        shell = {name: "1" for name in oh.C8_LANE_SWITCHES}
        with mock.patch.dict(os.environ, shell):
            got = oh.lane_environ({"COPACK_E1": "1", "COPACK_RUN_TAG": "t"})
        self.assertEqual([name for name in oh.C8_LANE_SWITCHES if name in got], [])
        self.assertEqual(set(oh.C8_LANE_SWITCHES), {
            "COPACK_C", "COPACK_C_GPUS", "COPACK_C_PORTS", "COPACK_C_RULES", "COPACK_C_TIER_BYTES",
            "COPACK_C_FILE_TIER", "COPACK_C_KV_DIRS", "COPACK_C_PHASE_SHMS", "COPACK_HOLD_RELOAD_S_PER_BLOCK",
            "COPACK_C_OOM_SCORE_ADJ", "COPACK_C_SERVERS_FILE", "COPACK_C_PROBE", "COPACK_C_PROBE_ONLY"})

    def test_the_overlay_keeps_every_vm_live(self) -> None:
        self.assertEqual(json.loads((REPO / "scripts" / "one_host" / "overlay_c8.json").read_text()),
                         {"sandbox_mode": "dram"})


class TestCutAndSecondTier(unittest.TestCase):
    def test_a_cut_to_24_sessions_and_another_second_tier_reach_every_call(self) -> None:
        tier2 = 8 * GIB
        for corrected in oh.C8_CORRECTED_ORDERS:
            conds = oh.c8_conditions(corrected, tier2)
            self.assertEqual([c["tier_bytes"] for c in conds], [3 * GIB] * 2 + [tier2] * 6)
            cells = oh.c8_plan(2001, corrected, 24, tier2)
            self.assertEqual({c["sessions"] for c in cells}, {192})
            self.assertEqual({s["sessions"] for c in cells for s in c["servers"]}, {24})
            self.assertEqual({s["tier_bytes"] for c in cells for s in c["servers"] if s["condition"] >= 2}, {tier2})
            self.assertEqual({s["tier_bytes"] for c in cells for s in c["servers"] if s["condition"] < 2}, {3 * GIB})
            # The square does not depend on the two values.
            self.assertEqual([[s["condition"] for s in c["servers"]] for c in cells],
                             [[s["condition"] for s in c["servers"]] for c in oh.c8_plan(2001, corrected)])
            smoke = oh.c8_smoke_plan(2000, corrected, 24, tier2)
            self.assertEqual([c["sessions"] for c in smoke], [192, 0, 0, 0, 168])
            self.assertEqual([oh.c8_lane_n(c) for c in smoke], [192, 8, 1, 1, 168])
            self.assertEqual([s["sessions"] for s in smoke[4]["servers"]], [0] + [24] * 7)
            # The probe's own server keeps its 16 GiB tier, and its small-tier call 3 GiB.
            self.assertEqual([c["servers"][0]["tier_bytes"] for c in smoke[2:]], [16 * GIB, 3 * GIB, 16 * GIB])
            self.assertEqual([s["tier_bytes"] for s in smoke[0]["servers"]], [c["tier_bytes"] for c in conds])
        # The defaults give the plan as before.
        self.assertEqual(oh.c8_plan(2002, "none", 48, 16 * GIB), oh.c8_plan(2002, "none"))
        self.assertEqual(oh.c8_smoke_plan(2000, "none", 48, 16 * GIB), oh.c8_smoke_plan(2000, "none"))

    def test_the_two_options_take_only_their_values(self) -> None:
        args = args_of("--plan", "c8", "--seeds", "2001", "--corrected-order", "none")
        self.assertEqual((args.group_sessions, args.tier2_gib), (48, 16))
        args = args_of("--plan", "c8-smoke", "--corrected-order", "none", "--group-sessions", "24", "--tier2-gib", "4")
        self.assertEqual((args.group_sessions, args.tier2_gib), (24, 4))
        base = ["--harness", "replay", "--runtime", "mock", "--dry-run"]
        c8 = ["--plan", "c8", "--seeds", "2001", "--corrected-order", "none"]
        for more, words in ((c8 + ["--group-sessions", "32"], "invalid choice"),
                            (c8 + ["--tier2-gib", "3"], "from 4 to 16, got 3"),
                            (c8 + ["--tier2-gib", "17"], "from 4 to 16, got 17"),
                            (c8 + ["--tier2-gib", "8.5"], "invalid int value"),
                            (["--plan", "e1", "--group-sessions", "24"], "--group-sessions is an option of --plan c8"),
                            (["--plan", "e1-packing", "--tier2-gib", "8"], "--tier2-gib is an option of --plan c8")):
            code, text = run_main(base + more)
            self.assertEqual(code, 2, more)
            self.assertIn(words, text, more)

    def test_a_missing_line_of_the_table_is_refused_by_its_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            table = build_c8_fleets(td)  # the files of 48 sessions a server only
            common = ["--harness", "replay", "--runtime", "mock", "--corrected-order", "none", "--fleets-table",
                      str(table), "--fleet-dir", str(td / "fleets"), "--results-dir", str(td / "results"),
                      "--pathfinder", str(ONE_HOST), "--group-sessions", "24"]
            got = oh.C8Run(oh.parse_args(common + ["--plan", "c8", "--seeds", "2001"]), [2001]).own_checks()
            self.assertEqual(got, ["the fleet file of seed 2001, C8 with 192 sessions: the fleets table has 0 lines for "
                                   "C8 with 192 agents, a horizon of 1200 s and seed 2001, and the run needs one. "
                                   "--workload-id names one file by its full id"])
            got = oh.C8Run(oh.parse_args(common + ["--plan", "c8-smoke"]), [2000]).own_checks()
            self.assertEqual([x.split(":")[0] for x in got], ["the fleet file of seed 2000, C8-smoke with 192 sessions",
                                                            "the fleet file of seed 2000, C8-probe with 168 sessions"])
            code, text = run_main(common + ["--plan", "c8", "--seeds", "2001"])
            self.assertEqual(code, 1)
            self.assertIn("CHECK FAILED: the fleet file of seed 2001, C8 with 192 sessions", text)
            self.assertFalse((td / "results").exists())
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            table = build_c8_fleets(td, groups=(48, 24))
            args = oh.parse_args(["--harness", "replay", "--runtime", "mock", "--corrected-order", "none",
                                  "--fleets-table", str(table), "--fleet-dir", str(td / "fleets"), "--results-dir",
                                  str(td / "results"), "--pathfinder", str(ONE_HOST), "--group-sessions", "24",
                                  "--plan", "c8-smoke"])
            self.assertEqual(oh.C8Run(args, [2000]).own_checks(), [])


class TestSmokeCalls(unittest.TestCase):
    def test_the_option_takes_steps_in_the_plans_order_each_once(self) -> None:
        self.assertEqual(oh.C8_SMOKE_STEPS, ("full", "restart", "probe_alonea", "probe_aloneb", "probe_busy"))
        self.assertEqual(oh.c8_smoke_calls(None), oh.C8_SMOKE_STEPS)
        for text in ("full", "full,probe_busy", "restart,probe_aloneb", "probe_busy",
                     "full,restart,probe_alonea,probe_aloneb,probe_busy"):
            self.assertEqual(oh.c8_smoke_calls(text), tuple(text.split(",")))
        for text, words in (("full,cell", "'cell' is no step of the smoke"), ("", "'' is no step of the smoke"),
                            ("full,", "'' is no step of the smoke"), ("full, probe_busy", "' probe_busy' is no step"),
                            ("full,full", "names full more than once"),
                            ("full,probe_busy,full", "names full more than once"),
                            ("probe_busy,full", "is not in the plan's order"),
                            ("full,probe_aloneb,probe_alonea", "is not in the plan's order")):
            with self.assertRaises(ValueError) as caught:
                oh.c8_smoke_calls(text)
            self.assertIn(words, str(caught.exception), text)
        smoke = args_of("--plan", "c8-smoke", "--corrected-order", "none")
        self.assertEqual(smoke.smoke_calls, oh.C8_SMOKE_STEPS)
        smoke = args_of("--plan", "c8-smoke", "--corrected-order", "none", "--smoke-calls", "full,probe_busy")
        self.assertEqual(smoke.smoke_calls, ("full", "probe_busy"))

    def test_a_bad_list_is_refused_before_anything_starts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            table = build_c8_fleets(td)
            lane = td / "lane.sh"
            lane.write_text("touch " + str(td / "lane-ran") + "\n", encoding="utf-8")
            common = ["--harness", "replay", "--runtime", "mock", "--fleets-table",
                      str(table), "--fleet-dir", str(td / "fleets"), "--results-dir", str(td / "results"),
                      "--raw-dir", str(td / "raw"), "--pathfinder", str(lane)]
            smoke = ["--plan", "c8-smoke", "--corrected-order", "none", "--smoke-calls"]
            before = sorted(p.name for p in td.iterdir())
            for more, words in ((smoke + ["full,all"], "'all' is no step of the smoke"),
                                (smoke + ["full,full"], "more than once"),
                                (smoke + ["probe_busy,full"], "not in the plan's order"),
                                (["--plan", "c8", "--seeds", "2001", "--corrected-order", "none", "--smoke-calls", "full"],
                                 "--smoke-calls is an option of --plan c8-smoke only"),
                                (["--plan", "e1-smoke", "--smoke-calls", "full"],
                                 "--smoke-calls is an option of --plan c8-smoke only")):
                code, text = run_main(common + more)
                self.assertEqual(code, 2, more)
                self.assertIn(words, text, more)
            self.assertEqual(sorted(p.name for p in td.iterdir()), before)  # no lane call, no folder

    def test_the_plan_of_a_part_keeps_each_call_and_counts_its_places(self) -> None:
        every = oh.c8_smoke_plan(2000, "none")
        self.assertEqual(oh.c8_smoke_plan(2000, "none", steps=oh.C8_SMOKE_STEPS), every)
        for steps in (("full",), ("full", "probe_busy"), ("restart", "probe_aloneb"), ("probe_busy",)):
            part = oh.c8_smoke_plan(2000, "none", steps=steps)
            self.assertEqual([c["step"] for c in part], list(steps))
            self.assertEqual([c["order"] for c in part], list(range(len(steps))))
            by_step = {c["step"]: c for c in every}
            self.assertEqual([dict(c, order=by_step[c["step"]]["order"]) for c in part], [by_step[s] for s in steps])
        cut = oh.c8_smoke_plan(2000, "think_as_acting", 24, 8 * GIB, ("full", "probe_busy"))
        self.assertEqual([(c["step"], c["sessions"]) for c in cut], [("full", 192), ("probe_busy", 168)])


class TestOptionsAndRefusals(unittest.TestCase):
    def test_the_fleets_tables_default_follows_the_plan_and_an_explicit_table_wins(self) -> None:
        for plan, want in (("c8", "benchmarks/trace_replay/fleets_c8.built"),
                           ("c8-smoke", "benchmarks/trace_replay/fleets_c8.built"),
                           ("e1", "benchmarks/trace_replay/fleets.built"),
                           ("e1-packing", "benchmarks/trace_replay/fleets.built"),
                           ("e_colo_1", "benchmarks/trace_replay/fleets.built")):
            more = ["--plan", plan] + (["--corrected-order", "none"] if plan.startswith("c8") else []) \
                + (["--seeds", "2001"] if plan == "c8" else [])
            args = args_of(*more)
            self.assertEqual((str(args.fleets_table), args.fleets_table_given), (want, False))
            args = args_of(*more, "--fleets-table", "x.built")
            self.assertEqual((str(args.fleets_table), args.fleets_table_given), ("x.built", True))

    def test_the_ids_and_the_seeds(self) -> None:
        self.assertEqual(args_of("--plan", "c8", "--seeds", "2002", "--corrected-order", "none").experiment_id, "E64")
        smoke = args_of("--plan", "c8-smoke", "--corrected-order", "none")
        self.assertEqual((smoke.experiment_id, smoke.seeds), ("E64s", "2000"))
        self.assertEqual(oh.c8_seed_problem("c8", [2003]), "")
        for plan, seeds in (("c8", [2004]), ("c8", [2001, 2002]), ("c8", [42]), ("c8-smoke", [2001])):
            self.assertNotEqual(oh.c8_seed_problem(plan, seeds), "")

    def test_argument_refusals_end_with_exit_code_2(self) -> None:
        base = ["--harness", "replay", "--runtime", "mock", "--dry-run"]
        for more, words in (
                (["--plan", "c8", "--seeds", "2001"], "needs --corrected-order"),
                (["--plan", "c8-smoke"], "needs --corrected-order"),
                (["--plan", "c8", "--corrected-order", "none"], "needs --seeds"),
                (["--plan", "e1", "--corrected-order", "none"], "of --plan c8 and c8-smoke only"),
                (["--plan", "c8", "--corrected-order", "lru", "--seeds", "2001"], "invalid choice"),
                (["--plan", "c8", "--corrected-order", "none", "--seeds", "2004"], "2003 (a replacement launch)"),
                (["--plan", "c8", "--corrected-order", "none", "--seeds", "2001,2002"], "one seed a call"),
                (["--plan", "c8-smoke", "--corrected-order", "none", "--seeds", "2001"], "the seed 2000 only")):
            code, text = run_main(base + more)
            self.assertEqual(code, 2, more)
            self.assertIn(words, text, more)

    def test_the_checks_refuse_what_a_c_run_cannot_take(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            table = build_c8_fleets(td)
            good = ["--plan", "c8", "--seeds", "2001", "--corrected-order", "none", "--fleets-table", str(table),
                    "--fleet-dir", str(td / "fleets"), "--results-dir", str(td / "results"),
                    "--pathfinder", str(ONE_HOST)]

            def checks(*more: str, harness: str = "replay") -> str:
                run = oh.C8Run(oh.parse_args(["--harness", harness, "--runtime", "mock", *good, *more]), [2001])
                return " | ".join(run.own_checks())

            self.assertEqual(checks(), "")
            self.assertIn("is not the id of --plan c8", checks("--experiment-id", "E61"))
            self.assertIn("needs --harness replay", checks(harness="real"))
            self.assertIn("builds no fleet file", checks("--build-fleets", str(td)))
            self.assertIn("the harness's option --kv-gc", checks("--all-cells-args", "--kv-gc on"))
            (td / "results" / "E64").mkdir(parents=True)
            (td / "results" / "E64" / "left.csv").write_text("x\n")
            self.assertIn("a C run writes into a folder of its own. Give another --results-dir or move the files away",
                          checks())
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            table = build_c8_fleets(td)
            args = oh.parse_args(["--harness", "replay", "--runtime", "mock", "--plan", "c8", "--seeds", "2001",
                                  "--corrected-order", "none", "--fleets-table", str(table),
                                  "--results-dir", str(td / "results"), "--pathfinder", str(ONE_HOST)])
            self.assertIn("needs --fleet-dir", " ".join(oh.C8Run(args, [2001]).own_checks()))
            args.fleet_dir = td / "fleets"
            (td / "fleets" / "c8-n384-s2001.json").write_text("{}")
            self.assertIn("has the checksum", " ".join(oh.C8Run(args, [2001]).own_checks()))
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            table = build_c8_fleets(td, agents_off=1)
            args = oh.parse_args(["--harness", "replay", "--runtime", "mock", "--plan", "c8-smoke",
                                  "--corrected-order", "none", "--fleets-table", str(table), "--fleet-dir",
                                  str(td / "fleets"), "--results-dir", str(td / "results"), "--pathfinder", str(ONE_HOST)])
            got = oh.C8Run(args, [2000]).own_checks()
            self.assertEqual(sum("does not hold" in x for x in got), 2)  # C8-smoke and C8-probe
            args.fleets_table = td / "none.built"
            self.assertIn("No such file", " ".join(oh.C8Run(args, [2000]).own_checks()))


class TestOrderOfARealRun(unittest.TestCase):
    def test_a_check_that_fails_makes_nothing_and_folders_come_after_the_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            code, text = run_main(["--harness", "replay", "--runtime", "mock", "--plan", "c8", "--seeds", "2001",
                                   "--corrected-order", "none", "--fleets-table", str(td / "none.built"),
                                   "--fleet-dir", str(td / "fleets"), "--results-dir", str(td / "results"),
                                   "--raw-dir", str(td / "raw"), "--pathfinder", str(ONE_HOST)])
            self.assertEqual(code, 1, text)
            self.assertIn("CHECK FAILED: the fleet file of seed 2001", text)
            self.assertEqual(list(td.iterdir()), [])
        code = ONE_HOST.read_text(encoding="utf-8")
        main = code[code.index("def c8_main("):code.index("def parse_args(")]
        self.assertLess(main.index("own_checks()"), main.index("lane_checks("))
        self.assertLess(main.index('print("CHECKS OK'), main.index(".mkdir("))
        self.assertEqual(code.count("run.run_call("), 1)
        self.assertEqual(code.count("self.write_c8_cell("), 1)
        # Test C makes a folder in four places, with one call in each: the run's folder in c8_main, the lane's raw
        # folder in run_call and in c8_write_servers, and the call's folder in write_c8_cell. run_call runs only
        # from the plan's loop, after the checks, and write_c8_cell only from run_call. c8_write_servers runs from
        # run_call and from check_kinds, which c8_main calls only after the run script's own checks have passed.
        at = code.index("    def run_call(")
        run_call = code[at:code.index("    def watched_call(", at)]
        write = code[code.index("    def write_c8_cell("):code.index("    def left_out_c8(")]
        servers = code[code.index("def c8_write_servers("):code.index("C8_SERVER_PATH_KEYS = ")]
        self.assertEqual(main.count(".mkdir("), 1)
        self.assertEqual(run_call.count(".mkdir("), 1)
        self.assertEqual(write.count(".mkdir("), 1)
        self.assertEqual(servers.count(".mkdir("), 1)
        self.assertEqual(code.count("c8_write_servers("), 3)  # its definition, run_call and check_kinds


class TestDryRun(unittest.TestCase):
    def dry(self, td: Path, *more: str, groups=(48,)) -> tuple[int, str]:
        table = build_c8_fleets(td, groups=groups)
        lane = td / "lane.sh"
        lane.write_text("echo LANE PRINT $COPACK_RUN_TAG\n", encoding="utf-8")
        return run_main(["--harness", "replay", "--runtime", "mock", "--dry-run", "--fleet-dir", str(td / "fleets"),
                         "--results-dir", str(td / "results"), "--raw-dir", str(td / "raw"), "--pathfinder", str(lane),
                         *(() if "--no-table" in more else ("--fleets-table", str(table))),
                         *(m for m in more if m != "--no-table")])

    def test_the_dry_run_of_c8_prints_the_square_the_order_and_each_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            code, text = self.dry(td, "--plan", "c8", "--seeds", "2001", "--corrected-order", "think_as_acting")
            self.assertEqual(code, 0, text)
            self.assertNotIn("CHECK THAT A REAL RUN WOULD FAIL", text)
            perm, order = oh.c8_square(2001)
            self.assertIn(f"perm {perm}", text)
            self.assertIn(f"RUN ORDER seed 2001 from random.Random('2001:cells'): {order}", text)
            for c in range(8):
                self.assertIn(f"SQUARE seed 2001 cell {c}: " + " ".join(f"s{g}:{perm[(g + c) % 8]}" for g in range(8)),
                              text)
            self.assertEqual(text.count("C8 CALL place "), 8)
            self.assertEqual(text.count(" KV folder /mnt/nvme/coloc/kvcache/s"), 64)
            self.assertIn("rule think_as_acting tier 17179869184", text)
            self.assertIn("FLEETS TABLE: " + str(td / "fleets_c8.built") + " (given by --fleets-table)", text)
            self.assertIn("SESSIONS AND TIER 2: 48 sessions a server (--group-sessions), the tier of conditions 2 to 7 "
                          "16 GiB (--tier2-gib)", text)
            self.assertEqual(text.count("LANE PRINT oh_"), 1)  # the lane's print of the first call only
            self.assertEqual(sorted(p.name for p in td.iterdir()), ["fleets", "fleets_c8.built", "lane.sh"])
            code, other = self.dry(td, "--plan", "c8", "--seeds", "2001",
                                   "--corrected-order", "none")
            self.assertEqual(code, 0)
            self.assertNotIn("think_as_acting tier", other)
            self.assertIn("5 ttl_hold tier 17179869184 file tier 1", other)

    def test_the_dry_run_names_the_default_table_and_the_smoke_prints_its_cell_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            code, text = self.dry(td, "--no-table", "--plan", "c8-smoke", "--corrected-order", "none")
            self.assertEqual(code, 0, text)
            self.assertIn("FLEETS TABLE: benchmarks/trace_replay/fleets_c8.built (the default of --plan c8-smoke)",
                          text)
            for step in ("smoke_full step full", "smoke_restart step restart", "smoke_probe_alone step probe_alonea",
                         "smoke_probe_alone step probe_aloneb", "smoke_probe_busy step probe_busy"):
                self.assertIn(step, text)
            self.assertIn("probe: 27 steps on server(s) [0], from 0 s, cases 0:miss:5000:30400 1:gpu_hit:5000:30400", text)
            self.assertIn("probe: 12 steps on server(s) [0], from 0 s, cases 0:miss:5050:30400", text)
            self.assertIn("(no harness: COPACK_C_PROBE_ONLY=1)", text)
            self.assertIn("from 300 s", text)

    def test_the_dry_run_prints_the_time_limit_and_the_smokes_steps(self) -> None:
        limit = ("TIME LIMIT: a call is cut when it runs longer than its slot times 1.5 (--slot-limit-factor). A call "
                 "with no fleet file is cut no earlier than its slot + 705 s, the room for a start of the servers of "
                 "855 s against the planned 150 s: after 1095 s. The hard end comes before both.")
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            code, text = self.dry(td, "--plan", "c8-smoke", "--corrected-order", "none")
            self.assertEqual(code, 0, text)
            self.assertIn(limit, text)
            self.assertIn("SMOKE CALLS: full,restart,probe_alonea,probe_aloneb,probe_busy (--smoke-calls; every step "
                          "of the smoke)", text)
            self.assertIn("a growth of oom_kill above 0 over it", text)
            self.assertIn("in a cell of a launch, a server whose stats file shows another rule than the cell names or "
                          "is missing, or a ttl_hold server whose stats file does not show the constant 0.0225 that "
                          "the lane was given", text)
            code, text = self.dry(td, "--plan", "c8-smoke", "--corrected-order", "none", "--smoke-calls",
                                  "full,probe_busy", "--slot-limit-factor", "3")
            self.assertEqual(code, 0, text)
            self.assertIn("SMOKE CALLS: full,probe_busy (--smoke-calls; the smoke's steps that do not run: restart, "
                          "probe_alonea, probe_aloneb)", text)
            self.assertIn("slot times 3 (--slot-limit-factor)", text)
            self.assertIn("after 1170 s", text)
            self.assertEqual(text.count("C8 CALL place "), 2)
            self.assertIn("C8 CALL place 1 of 2 seed 2000 smoke_probe_busy step probe_busy", text)
            self.assertIn("C8 ORDER seed 2000: 0:full 1:probe_busy", text)
            code, text = self.dry(td, "--plan", "c8", "--seeds", "2002", "--corrected-order", "none")
            self.assertIn(limit, text)
            self.assertNotIn("SMOKE CALLS", text)

    def test_the_dry_run_of_a_cut_prints_both_values_and_the_files_of_192_and_168_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            code, text = self.dry(td, "--plan", "c8-smoke", "--corrected-order", "none", "--group-sessions", "24",
                                  "--tier2-gib", "8", groups=(24,))
            self.assertEqual(code, 0, text)
            self.assertNotIn("CHECK THAT A REAL RUN WOULD FAIL", text)
            self.assertIn("SESSIONS AND TIER 2: 24 sessions a server (--group-sessions), the tier of conditions 2 to 7 "
                          "8 GiB (--tier2-gib)", text)
            self.assertIn("192 sessions fleet c8-smoke-n192-s2000", text)
            self.assertIn("168 sessions fleet c8-probe-n168-s2000", text)
            self.assertIn("condition 7 rule lru_logged tier 8589934592", text)
            self.assertIn("condition 1 rule lru_logged tier 3221225472", text)


if __name__ == "__main__":
    unittest.main()
