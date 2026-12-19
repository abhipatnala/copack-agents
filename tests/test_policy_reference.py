"""The offline reference under vLLM's walk rule (benchmarks/kv_replay.py).

vLLM 0.35.0 evicts chunks that are not retained before retained ones. The
reference is MIN under that rule. These tests compare it with a search of
every choice that obeys the rule, on small made-up logs.
"""

from __future__ import annotations

import random
import unittest

from benchmarks.kv_replay import Op, gap_to_reference, replay_min, replay_online, replay_reference, summarize

from test_policy_replay import _seg, brute_force_min, random_ops


def brute_force_walk(ops: list[Op], cap: int) -> int:
    """Fewest misses over every choice of what to drop, when a block that is
    not retained must go before a retained one."""
    best = [10**9]

    def go(i: int, held: frozenset[str], ret: frozenset[str], misses: int) -> None:
        if misses >= best[0]:
            return
        if i == len(ops):
            best[0] = misses
            return
        op = ops[i]
        if op.kind == "clear":
            go(i + 1, frozenset(), frozenset(), misses)
        elif op.kind == "retain":
            go(i + 1, held, ret | {op.block} if op.on else ret - {op.block}, misses)
        elif op.kind == "remove":
            go(i + 1, held - {op.block}, ret, misses)
        elif op.kind == "demand" and op.block in held:
            go(i + 1, held - {op.block} if op.take else held, ret, misses)
        else:
            m = misses + (1 if op.kind == "demand" else 0)
            if op.kind == "demand" and op.take:
                go(i + 1, held, ret, m)
                return
            full = held | {op.block}
            if len(full) <= cap:
                go(i + 1, full, ret, m)
                return
            free = full - ret
            for v in sorted(free if free else full):
                go(i + 1, full - {v}, ret, m)

    go(0, frozenset(), frozenset(), 0)
    return best[0]


def random_ops_with_leases(rng: random.Random, n: int, n_blocks: int) -> list[Op]:
    ops = []
    for op in random_ops(rng, n, n_blocks):
        if rng.random() < 0.25:
            ops.append(Op("retain", f"b{rng.randrange(n_blocks)}", on=rng.random() < 0.6))
        ops.append(op)
    return ops


# A log where taking the furthest next use among the blocks that are not
# retained is one miss above the least count that obeys the walk rule.
# One slot. b1 and b0 are never needed again, so the reference drops the
# lower id, b0, and keeps b1. b1 is then retained and can no longer go, so
# b2 is dropped as it comes in and its demand misses. Dropping b1 first
# leaves a block that may go later, and b2 stays.
ONE_ABOVE: list[Op] = [
    Op("demand", "b1"), Op("store", "b0"), Op("retain", "b1", on=True),
    Op("store", "b3"), Op("store", "b2"), Op("demand", "b2"),
]


class TestReference(unittest.TestCase):
    def test_a_known_best_victim(self) -> None:
        # Two slots hold x and y. w comes in. Next demands: x, then w, then y.
        # MIN drops y (needed last). With y retained, y may not go while a
        # block that is not retained is held, so x or w goes: the reference
        # drops w (needed after x) and misses it later.
        ops = [Op("store", "x"), Op("store", "y"), Op("store", "w"),
               Op("demand", "x"), Op("demand", "w"), Op("demand", "y")]
        self.assertEqual(replay_min(_seg(ops, 2)).evictions, ["y"])
        self.assertEqual(replay_min(_seg(ops, 2)).misses, 1)
        self.assertEqual(replay_reference(_seg(ops, 2)).evictions[0], "y")
        self.assertEqual(replay_reference(_seg(ops, 2)).misses, 1)
        leased = [Op("store", "x"), Op("store", "y"), Op("retain", "y", on=True), *ops[2:]]
        ref = replay_reference(_seg(leased, 2))
        self.assertEqual(ref.evictions[0], "w")
        self.assertEqual(ref.misses, 1)
        self.assertEqual(brute_force_walk(leased, 2), 1)
        # A retained block goes when nothing else is held.
        only = [Op("store", "x"), Op("retain", "x", on=True), Op("store", "y"), Op("retain", "y", on=True),
                Op("retain", "w", on=True), Op("store", "w"), Op("demand", "y"), Op("demand", "w")]
        self.assertEqual(replay_reference(_seg(only, 2)).evictions, ["x"])

    def test_equals_the_search_and_min_with_no_retained_block(self) -> None:
        rng = random.Random(17)
        for trial in range(300):
            cap = rng.randint(1, 3)
            ops = random_ops(rng, rng.randint(1, 11), rng.randint(1, 5))
            got = replay_reference(_seg(ops, cap)).misses
            self.assertEqual(got, brute_force_walk(ops, cap), f"trial {trial}")
            self.assertEqual(got, brute_force_min(ops, cap), f"trial {trial}")
            self.assertEqual(got, replay_min(_seg(ops, cap)).misses, f"trial {trial}")

    def test_never_below_the_search_with_retained_blocks(self) -> None:
        rng = random.Random(19)
        equal = 0
        for trial in range(400):
            cap = rng.randint(1, 3)
            ops = random_ops_with_leases(rng, rng.randint(1, 10), rng.randint(1, 5))
            got = replay_reference(_seg(ops, cap)).misses
            least = brute_force_walk(ops, cap)
            self.assertGreaterEqual(got, least, f"trial {trial}")
            self.assertGreaterEqual(least, replay_min(_seg(ops, cap)).misses, f"trial {trial}")
            equal += int(got == least)
        self.assertGreater(equal, 300)

    def test_with_retained_blocks_the_reference_is_not_always_the_least(self) -> None:
        seg = _seg(ONE_ABOVE, 1)
        self.assertEqual(replay_reference(seg).misses, 2)
        self.assertEqual(brute_force_walk(ONE_ABOVE, 1), 1)
        self.assertEqual(replay_min(seg).misses, 1)

    def test_the_gap_in_blocks_tokens_and_bytes(self) -> None:
        self.assertEqual(
            gap_to_reference(12, 7, 256, 1000),
            {"reference_misses": 7, "gap_blocks": 5, "gap_tokens": 1280, "gap_bytes": 5000},
        )
        self.assertEqual(
            gap_to_reference(12, 7, None, None),
            {"reference_misses": 7, "gap_blocks": 5, "gap_tokens": None, "gap_bytes": None},
        )
        ops = [Op("store", "x"), Op("store", "y"), Op("store", "w"),
               Op("demand", "x"), Op("demand", "w"), Op("demand", "y")]
        rows = {r["policy"]: r for r in summarize(_seg(ops, 2), ["lru"], block_tokens=16)}
        self.assertEqual(rows["min"]["gap_blocks"], 0)
        self.assertEqual(rows["lru"]["gap_blocks"], rows["lru"]["misses"] - 1)
        self.assertEqual(rows["lru"]["gap_tokens"], 16 * rows["lru"]["gap_blocks"])
        self.assertIsNone(rows["lru"]["gap_bytes"])  # this made-up log has no sizes

    def test_an_online_replay_stops_on_a_retain_line(self) -> None:
        ops = [Op("store", "x"), Op("retain", "x", on=True), Op("store", "y")]
        with self.assertRaises(ValueError):
            replay_online(_seg(ops, 1), "lru")


if __name__ == "__main__":
    unittest.main()
