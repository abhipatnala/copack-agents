"""Fleet-file replay (contract 1.2) on stubs with virtual time.

tests/data/fleet-example.json is a byte copy of the contract's example
(plan/examples/fleet-example.json). The stubs give every thread its own clock:
`sleep` moves it, a stub tool takes the time the test sets, and an LLM call
takes 50 ms. So the expected order and times below follow from contract 1.2
alone and can be compared exactly.
"""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import messy_real_world_stress as messy
from harness_fleet_stubs import install, make_repos, read_csv_rows, run_main

FLEET_PATH = Path(__file__).resolve().parent / "data" / "fleet-example.json"
FLEET = json.loads(FLEET_PATH.read_text(encoding="utf-8"))
T = dict(evict="auto_belady", sched="vft", io_gate=True, admit_order="warm")
DELTA = ["--mode", "delta", "--evict", "auto_belady", "--sched", "vft", "--io-gate", "--admit-order", "warm"]
LLM_S = 0.05  # the stub's time per LLM call


def replay(fleet: dict, op_ms: dict | None = None, mode: str = "delta", **switches) -> tuple:
    with tempfile.TemporaryDirectory(prefix="hf_replay_") as d:
        tmp = Path(d)
        rec = install(messy)
        rec.op_ms.update(op_ms or {})
        cell = messy.resolve_cell(mode, **{**T, **switches}) if mode == "delta" else messy.resolve_cell(mode)
        row = messy.run_messy_batch(
            total_n=999, mode=mode, base_url="http://stub.invalid", model="stub-model", sandbox_ram_mb=3072,
            repos=make_repos(tmp / "repos"), work_dir=tmp / "work", phase_map_path=str(tmp / "p.json"),
            phase_shm_path=str(tmp / "p.shm"), io_gate_path=str(tmp / "g.shm"), nvme_mount=str(tmp),
            use_priority=False, seed=42, cell=cell, fleet=fleet,
        )
        return rec, row


def steps(rec, agent: str) -> list[tuple]:
    """(kind, time) of one agent, with the detail the contract fixes."""
    out = []
    for e in rec.of(agent):
        k = e["kind"]
        t = round(e["t"], 6)
        if k == "phase":
            out.append(("phase", e["phase"], t))
        elif k == "slot_phase":
            out.append(("slot", e["phase"], t))
        elif k.startswith("rpc_") and not k.endswith("_done"):
            out.append((k[4:], t))
        elif k in ("acquire_hot", "release", "lease_acquire", "lease_release", "destroy_agent", "llm_call"):
            out.append((k, t))
    return out


class TestReplayOrderAndTiming(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rec, cls.row = replay(FLEET)

    def test_example_fleet_passes_the_checks(self) -> None:
        messy.validate_fleet(FLEET)
        self.assertEqual(self.row["n_agents"], 3, "the fleet size is the file's, not total_n")

    def test_a000_filler_calls_and_tools(self) -> None:
        want = [
            ("phase", "THINKING", 0.0), ("llm_call", 0.0),
            # call 1: gap 150, analyze held 420 ms, 60 ms after the tool
            ("phase", "IDLE", 0.05), ("slot", "IDLE", 0.05),
            ("phase", "ACTING", 0.2), ("acquire_hot", 0.2), ("ANALYZE", 0.2), ("release", 0.62),
            ("phase", "IDLE", 0.62), ("phase", "THINKING", 0.68), ("llm_call", 0.68),
            # call 2: gap 120, patch_and_test in the lease held 8.3 s; VERIFY in the last tool hold
            ("phase", "IDLE", 0.73), ("slot", "IDLE", 0.73),
            ("phase", "ACTING", 0.85), ("acquire_hot", 0.85), ("lease_acquire", 0.85), ("PATCH_AND_TEST", 0.85),
            ("lease_release", 0.85), ("VERIFY", 0.85), ("release", 9.15),
            ("phase", "IDLE", 9.15), ("phase", "THINKING", 9.23), ("llm_call", 9.23),
            # call 3: a user turn after 241 s idle, no tool
            ("phase", "IDLE", 9.28), ("slot", "IDLE", 9.28), ("phase", "THINKING", 250.28), ("llm_call", 250.28),
            ("destroy_agent", 250.33), ("phase", "CLOSED", 250.33),
        ]
        self.assertEqual(steps(self.rec, "a000"), want)

    def test_a001_sleep_tools_and_end_tool(self) -> None:
        want = [
            ("phase", "THINKING", 2.5), ("llm_call", 2.5),
            ("phase", "IDLE", 2.55), ("slot", "IDLE", 2.55),
            ("phase", "ACTING", 2.64), ("acquire_hot", 2.64), ("release", 3.89),
            ("phase", "IDLE", 3.89), ("phase", "THINKING", 3.93), ("llm_call", 3.93),
            # end: a 3 s sleep tool, then the session closes
            ("phase", "ACTING", 3.98), ("acquire_hot", 3.98), ("VERIFY", 3.98), ("release", 6.98),
            ("destroy_agent", 6.98), ("phase", "CLOSED", 6.98),
        ]
        self.assertEqual(steps(self.rec, "a001"), want)

    def test_mdev_002_repo_calls_with_real_duration_tools(self) -> None:
        want = [
            ("phase", "ACTING", 3.4), ("acquire_hot", 3.4), ("ANALYZE", 3.4), ("release", 3.4),
            ("phase", "THINKING", 3.4), ("llm_call", 3.4),
            ("phase", "IDLE", 3.45), ("slot", "IDLE", 3.45),
            ("phase", "ACTING", 4.7), ("acquire_hot", 4.7), ("lease_acquire", 4.7), ("PATCH_AND_TEST", 4.7),
            ("lease_release", 4.7), ("VERIFY", 4.7), ("release", 4.7),
            ("phase", "THINKING", 4.7), ("llm_call", 4.7),
            ("destroy_agent", 4.75), ("phase", "CLOSED", 4.75),
        ]
        self.assertEqual(steps(self.rec, "mdev_002"), want)

    def test_est_prefill_and_no_future_values(self) -> None:
        acting = {}
        for agent in ("a000", "a001", "mdev_002"):
            for e in self.rec.of(agent):
                if e["kind"] != "phase":
                    continue
                self.assertIsNone(e.get("expected_tool_s"), "the file's tool time must never reach the table")
                self.assertIsNone(e.get("eta_s"))
                if e["phase"] in ("ACTING", "THINKING"):
                    acting.setdefault((agent, e["phase"]), []).append(e["est_prefill_toks"])
        self.assertEqual(acting[("a000", "ACTING")], [1100, 2300])
        self.assertEqual(acting[("a000", "THINKING")], [12000, 1100, 2300, 400])
        self.assertEqual(acting[("a001", "ACTING")], [3000, 0])
        self.assertEqual(acting[("mdev_002", "ACTING")], [2100, 600])

    def test_observed_tool_durations_are_measured(self) -> None:
        got = {a: [round(e["dur_s"], 6) for e in self.rec.of(a) if e["kind"] == "observe_tool"]
               for a in ("a000", "a001", "mdev_002")}
        self.assertEqual(got, {"a000": [0.42, 8.3], "a001": [1.25, 3.0], "mdev_002": [0.0, 0.0]})

    def test_calls_have_the_files_lengths_and_max_tokens(self) -> None:
        for a in FLEET["agents"]:
            calls = [e for e in self.rec.of(a["agent_id"]) if e["kind"] == "llm_call"]
            self.assertEqual([len(e["prompt"]) for e in calls], [c["prompt_tokens"] * 4 for c in a["calls"]])
            self.assertEqual([e["max_tokens"] for e in calls], [c["output_tokens"] for c in a["calls"]])
            for k, (e, c) in enumerate(zip(calls, a["calls"])):
                if k:
                    n = c["cached_tokens"] * 4
                    self.assertEqual(e["prompt"][:n], calls[k - 1]["prompt"][:n], "the cached part repeats")
                if a["prompt_content"] == "filler":
                    new = e["prompt"][c["cached_tokens"] * 4:]
                    tag = f"\n# AGENT={a['agent_id']} CALL={k}\n"
                    self.assertEqual(new[: len(tag)], tag[: len(new)])
            self.assertTrue(all(isinstance(e["priority"], int) for e in calls))
            self.assertEqual(len({e["cache_salt"] for e in calls}), 1)
        a001 = [e["prompt"] for e in self.rec.of("a001") if e["kind"] == "llm_call"]
        self.assertNotEqual(a001[1][24000:], a001[0][24000:36000], "a shrunk prompt gets new text after the cache")

    def test_repo_prompt_holds_the_real_tool_output(self) -> None:
        calls = [e["prompt"] for e in self.rec.of("mdev_002") if e["kind"] == "llm_call"]
        self.assertIn("# FILE: stub/mdev_002/", calls[0])
        self.assertIn("# --- AGENT=mdev_002 TURN=0/2 (simple) ---", calls[0])
        self.assertIn("PYTEST_RC=0", calls[1])
        self.assertIn("UNIQUE_AGENT_SESSION=mdev_002", calls[0])

    def test_real_token_counts_come_from_usage(self) -> None:
        self.assertEqual(self.row["usage_calls"], 8)
        prompts = [len(e["prompt"]) // 4 for e in self.rec.events if e["kind"] == "llm_call"]
        self.assertEqual(self.row["usage_prompt_tokens"], sum(prompts))
        self.assertEqual(self.row["usage_completion_tokens"], sum(c["output_tokens"] for a in FLEET["agents"] for c in a["calls"]))
        self.assertEqual(self.row["mix_trace"], 2)
        self.assertEqual(self.row["mix_simple"], 1)
        self.assertEqual(self.row["verified_agents"], 3)
        self.assertEqual(self.row["errors"], 0, self.row["first_error"])


class TestReplayEdgeCases(unittest.TestCase):
    def test_tool_longer_than_its_ms_is_not_cut_and_adds_no_wait(self) -> None:
        rec, _ = replay(FLEET, op_ms={"PATCH_AND_TEST": 9000.0})
        rel = [s[-1] for s in steps(rec, "a000") if s[0] == "release"]
        self.assertEqual(rel[1], round(0.85 + 9.0, 6))

    def test_tool_shorter_than_its_ms_holds_the_slot(self) -> None:
        rec, _ = replay(FLEET, op_ms={"ANALYZE": 100.0})
        rel = [s[-1] for s in steps(rec, "a000") if s[0] == "release"]
        self.assertEqual(rel[0], 0.62)
        # A null ms means the real duration: mdev_002's analyze now takes 100 ms.
        rel = [s[-1] for s in steps(rec, "mdev_002") if s[0] == "release"]
        self.assertEqual(rel[0], 3.5)

    def test_fcfs_sends_no_priority_and_srpf_sends_the_new_tokens(self) -> None:
        rec, _ = replay(FLEET, sched="fcfs")
        self.assertTrue(all(e["priority"] is None for e in rec.events if e["kind"] == "llm_call"))
        rec, _ = replay(FLEET, sched="srpf")
        pri = [e["priority"] for e in rec.of("a000") if e["kind"] == "llm_call"]
        self.assertEqual(pri, [12000, 1100, 2300, 400])

    def test_one_agent_with_one_call_and_no_tool(self) -> None:
        fleet = copy.deepcopy(FLEET)
        fleet["agents"] = [fleet["agents"][0]]
        fleet["agents"][0]["calls"] = fleet["agents"][0]["calls"][:1]
        rec, row = replay(fleet)
        self.assertEqual(steps(rec, "a000"), [
            ("phase", "THINKING", 0.0), ("llm_call", 0.0), ("destroy_agent", 0.05), ("phase", "CLOSED", 0.05),
        ])
        self.assertEqual((row["n_agents"], row["verified_agents"], row["errors"]), (1, 0, 0))

    def test_end_gap_idles_before_the_close(self) -> None:
        fleet = copy.deepcopy(FLEET)
        fleet["agents"] = [fleet["agents"][0]]
        fleet["agents"][0]["calls"] = fleet["agents"][0]["calls"][:1]
        fleet["agents"][0]["end"] = {"tool": None, "gap_ms": 5000.0}
        rec, _ = replay(fleet)
        self.assertEqual(steps(rec, "a000")[2:], [
            ("phase", "IDLE", 0.05), ("slot", "IDLE", 0.05), ("destroy_agent", 5.05), ("phase", "CLOSED", 5.05),
        ])

    def test_failed_tool_is_counted_and_others_go_on(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_replay_") as d:
            tmp = Path(d)
            rec = install(messy)
            rec.fail_ops.add("PATCH_AND_TEST")
            row = messy.run_messy_batch(
                total_n=3, mode="delta", base_url="http://stub.invalid", model="m", sandbox_ram_mb=3072,
                repos=make_repos(tmp / "repos"), work_dir=tmp / "work", phase_map_path=str(tmp / "p.json"),
                phase_shm_path=str(tmp / "p.shm"), io_gate_path=str(tmp / "g.shm"), nvme_mount=str(tmp),
                use_priority=False, seed=42, cell=messy.resolve_cell("delta", **T), fleet=FLEET,
            )
        self.assertEqual(row["errors"], 2)
        self.assertEqual(row["verified_agents"], 1)
        self.assertIn("PATCH_AND_TEST failed", row["first_error"])

    def test_bad_fleet_files_are_refused(self) -> None:
        def broken(edit) -> dict:
            f = copy.deepcopy(FLEET)
            edit(f)
            return f

        cases = {
            "agent with no calls": lambda f: f["agents"][0].__setitem__("calls", []),
            "no agents": lambda f: f.__setitem__("agents", []),
            "schema": lambda f: f.__setitem__("schema", "copack-fleet/2"),
            "unknown op": lambda f: f["agents"][0]["calls"][1]["tool"].__setitem__("op", "shell"),
            "sleep without ms": lambda f: f["agents"][1]["end"]["tool"].__setitem__("ms", None),
            "negative gap": lambda f: f["agents"][0]["calls"][1].__setitem__("gap_ms", -1),
            "cached above previous": lambda f: f["agents"][0]["calls"][1].__setitem__("cached_tokens", 13000),
            "call 0 cached": lambda f: f["agents"][0]["calls"][0].__setitem__("cached_tokens", 1),
            "over context": lambda f: f["agents"][1]["calls"][0].__setitem__("output_tokens", 700),
            "duplicate id": lambda f: f["agents"][1].__setitem__("agent_id", "a000"),
            "long id": lambda f: f["agents"][0].__setitem__("agent_id", "a" * 33),
            "zero output": lambda f: f["agents"][0]["calls"][0].__setitem__("output_tokens", 0),
            "bool as number": lambda f: f["agents"][0].__setitem__("arrival_ms", True),
        }
        for name, edit in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    messy.validate_fleet(broken(edit))
        ok = broken(lambda f: f["agents"][0]["calls"][2]["tool"].__setitem__("ms", None))
        messy.validate_fleet(ok)


def synthetic_as_fleet(n: int, seed: int, num_repos: int = 4) -> dict:
    """Today's generated fleet in fleet-file form, by the table of contract 1.3.

    This copy only feeds the test.
    """
    agents = []
    for i, p in enumerate(messy.sample_messy_fleet(n, num_repos, seed)):
        calls = []
        prev = 0
        for t in range(p.turns):
            pt = min(p.max_prompt_chars, p.init_context_chars + (t + 1) * p.delta_chars_per_turn) // 4
            if t == 0:
                tool = {"name": "ANALYZE", "op": "analyze", "ms": None, "n_calls": 1}
            else:
                op = "patch_and_test+analyze" if p.extra_pytest_passes == 2 else "patch_and_test"
                tool = {"name": "PATCH_AND_TEST", "op": op, "ms": None, "n_calls": 1}
            calls.append({
                "initiator": "user" if t == 0 or p.tier == "sleeper" else "agent",
                "gap_ms": 0.0 if t == 0 else p.idle_pause_s * 1000.0,
                "tool": tool, "gap_after_tool_ms": 0.0,
                "prompt_tokens": pt, "cached_tokens": 0 if t == 0 else min(prev, pt),
                "output_tokens": p.max_output_tokens,
            })
            prev = pt
        agents.append({
            "agent_id": p.agent_id, "numeric_id": i + 1, "tier": p.tier, "session_ref": "",
            "prompt_content": "repo", "repo_idx": p.repo_idx, "target_rss_mb": p.target_rss_mb,
            "arrival_ms": p.arrival_delay_s * 1000.0, "calls": calls, "end": {"tool": None, "gap_ms": 0.0},
        })
    return {
        "schema": "copack-fleet/1", "workload_id": f"messy-n{n}-s{seed}", "seed": seed,
        "source": {"kind": "synthetic", "name": "sample_messy_fleet", "licence": "none"},
        "scaling": {"max_context_tokens": 28672, "chars_per_token": 4.0, "prompt_rule": "none",
                    "idle_compression": 1.0, "capped_calls": 0, "cached_clamped_calls": 0},
        "agents": agents,
    }


class TestSyntheticFleetReplay(unittest.TestCase):
    """Today's fleet, replayed from its file form, issues what the generated loop issues."""

    def test_same_operations_order_and_times_as_the_generated_loop(self) -> None:
        fleet = synthetic_as_fleet(16, 42)
        messy.validate_fleet(fleet)
        rec_replay, _ = replay(fleet)
        with tempfile.TemporaryDirectory(prefix="hf_replay_") as d:
            tmp = Path(d)
            rec_gen = install(messy)
            messy.run_messy_batch(
                total_n=16, mode="delta", base_url="http://stub.invalid", model="stub-model", sandbox_ram_mb=3072,
                repos=make_repos(tmp / "repos"), work_dir=tmp / "work", phase_map_path=str(tmp / "p.json"),
                phase_shm_path=str(tmp / "p.shm"), io_gate_path=str(tmp / "g.shm"), nvme_mount=str(tmp),
                use_priority=False, seed=42, cell=messy.resolve_cell("delta", **T),
            )

        def ops(rec, agent):
            keep = ("acquire_hot", "release", "lease_acquire", "lease_release", "destroy_agent")
            out = []
            for e in rec.of(agent):
                k = e["kind"]
                if k in keep or (k.startswith("rpc_") and not k.endswith("_done")):
                    payload = {x: y for x, y in e.get("payload", {}).items() if x != "max_chars"}
                    out.append((k, round(e["t"], 6), json.dumps(payload, sort_keys=True)))
                elif k == "llm_call":
                    out.append((k, round(e["t"], 6), e["max_tokens"]))
            return out

        total = 0
        for a in fleet["agents"]:
            with self.subTest(agent=a["agent_id"]):
                want = ops(rec_gen, a["agent_id"])
                self.assertEqual(ops(rec_replay, a["agent_id"]), want)
                total += len(want)
        print(f"synthetic N=16 fleet: replay and generated loop issue the same {total} "
              "sandbox and LLM events at the same virtual times")


class TestReplayCommandLine(unittest.TestCase):
    def test_main_replays_the_file_and_ignores_n_list(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_replay_") as d:
            r = run_main(messy, Path(d), DELTA + ["--fleet-file", str(FLEET_PATH), "--n-list", "48,96"])
            self.assertIsNone(r["error"], r["error"])
            self.assertEqual(r["rc"], 0, r["stderr"])
            rows = read_csv_rows(r["out_csv"])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["fleet_n"], row["n_agents"]), ("3", "3"))
        self.assertEqual(row["workload_id"], "example-n3-s42")
        self.assertEqual(row["workload_sha"], hashlib.sha256(FLEET_PATH.read_bytes()).hexdigest()[:16])
        self.assertEqual(row["usage_calls"], "8")
        self.assertNotIn(str(FLEET_PATH.parent), "".join(row.values()))

    def test_generated_rows_have_the_same_header_with_empty_replay_columns(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_replay_") as d:
            out = Path(d) / "res" / "both.csv"
            a = run_main(messy, Path(d), DELTA + ["--n-list", "2", "--out-csv", str(out)])
            b = run_main(messy, Path(d), DELTA + ["--fleet-file", str(FLEET_PATH), "--out-csv", str(out)])
            self.assertEqual((a["rc"], b["rc"]), (0, 0), (a["error"], b["error"]))
            rows = read_csv_rows(out)
        self.assertEqual(len(rows), 2)
        self.assertEqual([rows[0][k] for k in messy.REPLAY_COLUMNS], [""] * len(messy.REPLAY_COLUMNS))
        self.assertEqual(rows[1]["mix_trace"], "2")

    def test_bad_or_missing_file_stops_before_the_run(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_replay_") as d:
            bad = Path(d) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            for path in (bad, Path(d) / "absent.json"):
                r = run_main(messy, Path(d), DELTA + ["--fleet-file", str(path)])
                self.assertEqual(r["rc"], 2)
                self.assertEqual(r["rec"].events, [])


if __name__ == "__main__":
    unittest.main()
