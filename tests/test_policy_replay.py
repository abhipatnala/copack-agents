"""Offline replay (benchmarks/kv_replay.py): MIN, LRU, ARC and the phase policies.

Simulator-only: the logs here come from the KV simulator, not from vLLM.
"""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from benchmarks.kv_replay import (
    Op,
    Segment,
    SidecarMissing,
    load_log,
    main as replay_main,
    replay_min,
    replay_online,
    summarize,
)
from copack_agents.access_log import AUX_SUFFIX, BlockAccessLog

from test_policy_lib import run_sim

ONLINE = ("lru", "arc", "auto_belady", "phase_eta_v1", "high_queue", "low_queue", "closed_only")
PHASE_MODES = ("auto_belady", "phase_eta_v1")


def _seg(ops: list[Op], cap: int) -> Segment:
    head = {"ev": "start", "capacity_blocks": cap, "source": "vllm"}
    return Segment(head, {"policy": ""}, ops, [], 0, 0)


def brute_force_min(ops: list[Op], cap: int) -> int:
    """Fewest misses over every choice of what to drop at each store or fetch."""
    best = [10**9]

    def go(i: int, held: frozenset[str], misses: int) -> None:
        if misses >= best[0]:
            return
        if i == len(ops):
            best[0] = misses
            return
        op = ops[i]
        if op.kind == "clear":
            go(i + 1, frozenset(), misses)
        elif op.kind == "remove":
            go(i + 1, held - {op.block}, misses)
        elif op.kind == "demand" and op.block in held:
            go(i + 1, held - {op.block} if op.take else held, misses)
        else:
            m = misses + (1 if op.kind == "demand" else 0)
            if op.kind == "demand" and op.take:
                go(i + 1, held, m)
                return
            full = held | {op.block}
            if len(full) <= cap:
                go(i + 1, full, m)
            # any held block (the new one included) may be dropped
            for v in sorted(full):
                if len(full) - 1 <= cap:
                    go(i + 1, full - {v}, m)

    go(0, frozenset(), 0)
    return best[0]


def random_ops(rng: random.Random, n: int, n_blocks: int) -> list[Op]:
    ops = []
    for _ in range(n):
        b = f"b{rng.randrange(n_blocks)}"
        r = rng.random()
        if r < 0.40:
            ops.append(Op("store", b, "a0"))
        elif r < 0.85:
            ops.append(Op("demand", b, "a0", take=rng.random() < 0.3))
        elif r < 0.97:
            ops.append(Op("remove", b))
        else:
            ops.append(Op("clear"))
    return ops


class TestMinIsOptimal(unittest.TestCase):
    def test_min_equals_brute_force_on_small_logs(self) -> None:
        rng = random.Random(7)
        for trial in range(60):
            cap = rng.randint(1, 3)
            ops = random_ops(rng, rng.randint(1, 11), rng.randint(1, 5))
            got = replay_min(_seg(ops, cap)).misses
            self.assertEqual(got, brute_force_min(ops, cap), f"trial {trial}")

    def test_min_at_or_below_every_policy_on_random_logs(self) -> None:
        rng = random.Random(11)
        for trial in range(200):
            cap = rng.randint(1, 6)
            ops = random_ops(rng, rng.randint(0, 80), rng.randint(1, 12))
            seg = _seg(ops, cap)
            mn = replay_min(seg).misses
            for p in ONLINE:
                self.assertLessEqual(mn, replay_online(seg, p).misses, f"trial {trial} {p}")

    def test_classic_belady_example(self) -> None:
        # Demand paging (every miss brings the block in), capacity 3.
        seq = "7 0 1 2 0 3 0 4 2 3 0 3 2 1 2 0 1 7 0 1".split()
        ops = [Op("demand", b) for b in seq]
        # Textbook MIN, which must keep every fetched page, has 9 faults. This
        # model may drop the fetched block at once (eviction to NVMe is free),
        # which saves one more; the brute force agrees.
        self.assertEqual(replay_min(_seg(ops, 3)).misses, 8)
        self.assertEqual(brute_force_min(ops, 3), 8)
        self.assertEqual(replay_online(_seg(ops, 3), "lru", touch_on_hit=True).misses, 12)


class TestNearbyInputs(unittest.TestCase):
    def test_empty_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "e.jsonl"
            BlockAccessLog(path, "kv_sim", 4).close()
            segs = load_log(path)
            self.assertEqual(len(segs), 1)
            rows = summarize(segs[0], ONLINE)
            for r in rows:
                self.assertEqual((r["refs"], r["misses"], r["miss_ratio"]), (0, 0, 0.0))

    def test_capacity_of_one_block(self) -> None:
        ops = [Op("store", "x"), Op("store", "y"), Op("demand", "x"), Op("demand", "y")]
        seg = _seg(ops, 1)
        self.assertEqual(replay_min(seg).misses, 1)
        self.assertEqual(replay_online(seg, "lru").misses, 2)
        with self.assertRaises(ValueError):
            replay_min(seg, capacity=0)

    def test_sidecar_missing_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.jsonl"
            BlockAccessLog(path, "kv_sim", 4).close()
            Path(str(path) + AUX_SUFFIX).unlink()
            with self.assertRaises(SidecarMissing):
                load_log(path)
            self.assertEqual(replay_main([str(path)]), 2)

    def test_segment_count_mismatch_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "m.jsonl"
            BlockAccessLog(path, "kv_sim", 4).close()
            BlockAccessLog(path, "kv_sim", 4).close()
            aux = Path(str(path) + AUX_SUFFIX)
            aux.write_text(aux.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_log(path)

    def test_agent_that_never_returns(self) -> None:
        """A block of an agent that is never seen again is dropped first by MIN."""
        ops = [Op("store", "x", "a0"), Op("store", "gone", "a9"), Op("store", "y", "a0"),
               Op("demand", "x", "a0"), Op("demand", "y", "a0")]
        self.assertEqual(replay_min(_seg(ops, 2)).misses, 0)
        self.assertEqual(replay_online(_seg(ops, 2), "lru").misses, 1)

    def test_equal_next_use_estimates_fall_back_to_lru_order(self) -> None:
        """Two agents in the same phase with the same estimate: the v0 and v1
        rules order their blocks by LRU."""
        ts = 1000.0
        table = {"a0": {"phase": "ACTING", "ts": 0.0, "expected_tool_s": 3.0, "est_prefill_toks": 512},
                 "a1": {"phase": "ACTING", "ts": 0.0, "expected_tool_s": 3.0, "est_prefill_toks": 512}}
        for mode in PHASE_MODES:
            ops = [Op("phase", t=0.0, agents=table, meta={"priority_enabled": False}),
                   Op("store", "p", "a1", t=1.0), Op("store", "q", "a0", t=1.0),
                   Op("store", "r", "a0", t=1.0)]
            res = replay_online(_seg(ops, 2), mode, clock_base_s=ts)
            self.assertEqual(res.evictions, ["p"], mode)


class TestReplayOfSimulatorRuns(unittest.TestCase):
    """The acceptance check: a replay of a run's own log gives the counts the
    run reported, with both files, and MIN is at or below every policy."""

    def _check(self, policy: str, sched: str, seed: int, **kw) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run.jsonl"
            summ = run_sim(policy, sched, seed, log_path=path, **kw)
            self.assertTrue(Path(str(path) + AUX_SUFFIX).exists())
            (seg,) = load_log(path)
            res = replay_online(seg, policy)
            self.assertEqual(res.hits, summ["cpu_hit_blocks"], f"{policy}+{sched} s{seed}")
            self.assertEqual(res.misses, summ["nvme_hit_blocks"], f"{policy}+{sched} s{seed}")
            self.assertEqual(res.evictions, seg.live_evictions, f"{policy}+{sched} s{seed}")
            rows = summarize(seg, ONLINE)
            mn = next(r for r in rows if r["policy"] == "min")
            for r in rows:
                self.assertLessEqual(mn["misses"], r["misses"], r["policy"])
                self.assertEqual(r["cold"] + r["capacity_misses"] + r["replacement_misses"], r["misses"])

    def test_lru(self) -> None:
        for sched in ("fcfs", "priority"):
            self._check("lru", sched, 7)

    def test_arc(self) -> None:
        for sched in ("fcfs", "priority"):
            self._check("arc", sched, 7)

    def test_v0(self) -> None:
        for sched in ("fcfs", "priority"):
            for seed in (7, 8):
                self._check("auto_belady", sched, seed)

    def test_v1(self) -> None:
        for sched in ("fcfs", "priority"):
            self._check("phase_eta_v1", sched, 7)

    def test_pl2_modes(self) -> None:
        self._check("closed_only", "priority", 7, close_on_exit=True)
        self._check("phase_eta_v1", "fcfs", 8, close_on_exit=True)
        self._check("phase_eta_v1_oracle", "priority", 7, oracle=True)

    def test_static_modes(self) -> None:
        self._check("high_queue", "priority", 7)
        self._check("low_queue", "fcfs", 7)

    def test_cli_prints_one_row_per_policy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run.jsonl"
            run_sim("lru", "fcfs", 7, log_path=path)
            out = Path(td) / "out.txt"
            import contextlib
            import io
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(replay_main([str(path), "--policies", "lru,auto_belady"]), 0)
            out.write_text(buf.getvalue(), encoding="utf-8")
            rows = [json.loads(x) for x in buf.getvalue().splitlines()]
            self.assertEqual([r["policy"] for r in rows], ["min", "lru", "auto_belady"])
            self.assertEqual(rows[1]["misses"], rows[1]["live_misses"])


if __name__ == "__main__":
    unittest.main()
