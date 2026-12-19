"""Tests for the next-command slowdown, split into the admission wait and the rest."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from analysis import loaders, slowdown


def cmd(agent: str, turn: int, step: int, since: float, wait: float | None = None, op: str = "ANALYZE") -> dict:
    out = {"schema": "copack-commands/1", "run_id": "messy-0123456789abcdef", "agent_id": agent, "turn": turn,
           "step": step, "op": op, "since_arrival_ms": since, "ok": 1}
    if wait is not None:
        out["admission_wait_ms"] = wait
    return out


# Four commands with a known answer. Reference times 100, 200, 400, 100 ms.
REF = [cmd("a0", 1, 0, 100.0), cmd("a0", 2, 0, 200.0), cmd("a1", 1, 0, 400.0), cmd("a1", 1, 1, 100.0)]
# The cell: times 150, 400, 400, 300 ms, of which 50, 100, 0 and 150 ms are admission wait.
CELL = [cmd("a0", 1, 0, 150.0, 50.0), cmd("a0", 2, 0, 400.0, 100.0), cmd("a1", 1, 0, 400.0, 0.0),
        cmd("a1", 1, 1, 300.0, 150.0)]


def timed(agent: str, turn: int, step: int, arrival_s: float, start_s: float, wake_ms: float, op: str = "ANALYZE") -> dict:
    return dict(cmd(agent, turn, step, 100.0, op=op), arrival_s=arrival_s, start_s=start_s, wake_ms=wake_ms)


class TestHorizonAndLease(unittest.TestCase):
    """A horizon of 3 s. One tool starts at 2.9 s, one at exactly 3.0 s, one at 5.2 s after a held wake."""

    CMDS = [timed("a0", 1, 0, 1.0, 1.25, 50.0), timed("a0", 1, 1, 1.0, 1.4, 50.0),
            timed("a1", 1, 0, 2.5, 2.9, 100.0), timed("a2", 1, 0, 2.0, 3.0, 20.0), timed("a3", 1, 0, 2.8, 5.2, 30.0)]

    def test_a_command_that_starts_at_or_after_the_horizon_is_dropped(self) -> None:
        kept, dropped = slowdown.before_horizon(self.CMDS, 3000.0)
        self.assertEqual(([(c["agent_id"], c["step"]) for c in kept], dropped),
                         ([("a0", 0), ("a0", 1), ("a1", 0)], 2))
        self.assertEqual(slowdown.before_horizon(self.CMDS, 6000.0)[1], 0)
        with self.assertRaises(slowdown.SlowdownError):
            slowdown.before_horizon([cmd("a0", 1, 0, 100.0)], 3000.0)  # no start: it cannot be placed
        with self.assertRaises(slowdown.SlowdownError):
            slowdown.before_horizon(self.CMDS, 0)

    def test_the_lease_wait_of_a_tools_first_command(self) -> None:
        """a0: 1.25 s - 1.0 s is 250 ms, less a wake of 50 ms: 200 ms. Its second command gives no wait."""
        waits = slowdown.lease_waits(self.CMDS)
        self.assertEqual(sorted(waits), [("a0", 1), ("a1", 1), ("a2", 1), ("a3", 1)])
        for tool, want in ((("a0", 1), 200.0), (("a1", 1), 300.0), (("a2", 1), 980.0), (("a3", 1), 2370.0)):
            self.assertAlmostEqual(waits[tool], want, places=6)
        # A replayed sleep is not a command: the first command after it gives the wait.
        held = [timed("a0", 1, 0, 1.0, 1.0, 0.0, op="SLEEP"), timed("a0", 1, 1, 1.0, 1.5, 100.0)]
        self.assertAlmostEqual(slowdown.lease_waits(held)[("a0", 1)], 400.0, places=6)
        with self.assertRaises(slowdown.SlowdownError):
            slowdown.lease_waits([cmd("a0", 1, 0, 100.0)])


class TestSplit(unittest.TestCase):
    def test_known_answer(self) -> None:
        s = slowdown.split(CELL, REF)
        self.assertEqual((s.pairs, s.reference_commands, s.paired_share, s.waited), (4, 4, 1.0, 3))
        # Slowdowns 1.5, 2.0, 1.0, 3.0. Without the wait: 1.0, 1.5, 1.0, 1.5.
        self.assertEqual((s.p50, s.p95), (1.5, 3.0))
        self.assertEqual((s.rest_p50, s.rest_p95), (1.0, 1.5))
        # 1,250 ms against 800 ms; 300 ms of it is admission wait.
        self.assertEqual((s.of_sums, s.wait_part, s.rest_part), (1.5625, 0.375, 1.1875))
        self.assertEqual(s.wait_part + s.rest_part, s.of_sums)

    def test_parts_add_up_pair_by_pair(self) -> None:
        for c, r in zip(CELL, REF):
            one = slowdown.split([c], [r])
            self.assertAlmostEqual(one.wait_part + one.rest_part, one.p95, places=12)
            self.assertAlmostEqual(one.rest_p95, (c["since_arrival_ms"] - c["admission_wait_ms"]) / r["since_arrival_ms"])

    def test_no_wait_gives_no_admission_part(self) -> None:
        cell = [dict(c, admission_wait_ms=0.0) for c in CELL]
        s = slowdown.split(cell, REF)
        self.assertEqual((s.wait_part, s.waited, s.rest_part, s.rest_p95), (0.0, 0, s.of_sums, s.p95))

    def test_a_sleep_and_a_zero_reference_are_in_no_pair(self) -> None:
        ref = REF + [cmd("a0", 3, 0, 60000.0, op="SLEEP")] + [cmd(f"b{i}", 1, 0, 10.0) for i in range(20)] \
            + [cmd("a2", 1, 0, 0.0)]
        cell = CELL + [cmd("a0", 3, 0, 60000.0, 0.0, op="SLEEP")] + [cmd(f"b{i}", 1, 0, 10.0, 0.0) for i in range(20)] \
            + [cmd("a2", 1, 0, 5.0, 0.0)]
        s = slowdown.split(cell, ref)
        self.assertEqual((s.pairs, s.reference_commands), (24, 24))
        self.assertEqual(s.p95, 2.0)  # position ceil(0.95 x 24) = 23 of the sorted ratios: 20 of 1.0, then 1.0, 1.5, 2.0, 3.0

    def test_percentile_is_the_nearest_rank(self) -> None:
        values = [5.0, 1.0, 4.0, 2.0, 3.0]
        self.assertEqual([slowdown.percentile(values, q) for q in (0.2, 0.5, 0.95, 1.0)], [1.0, 3.0, 5.0, 5.0])
        self.assertEqual(slowdown.percentile([7.0], 0.5), 7.0)
        with self.assertRaises(ValueError):
            slowdown.percentile([], 0.5)

    def test_under_ninety_percent_paired_is_void(self) -> None:
        ref = [cmd(f"a{i}", 1, 0, 100.0) for i in range(10)]
        cell = [cmd(f"a{i}", 1, 0, 120.0, 0.0) for i in range(10)]
        self.assertEqual(slowdown.split(cell[:9], ref).pairs, 9)  # 90% is not under 90%
        with self.assertRaises(slowdown.SlowdownError) as cm:
            slowdown.split(cell[:8], ref)
        self.assertIn("8 of the reference's 10 commands have a pair, which is under 90%: the run is void",
                      str(cm.exception))

    def test_cell_without_the_wait_column_cannot_be_split(self) -> None:
        cell = [cmd("a0", 1, 0, 150.0)]
        with self.assertRaises(slowdown.SlowdownError) as cm:
            slowdown.split(cell, REF[:1])
        # The cell's commands hold neither an admission wait nor a wake, so there is no part to take off.
        self.assertIn("has no wake_ms, so the slowdown cannot be split (the file has no admission_wait_ms either)",
                      str(cm.exception))

    def test_bad_commands_are_refused(self) -> None:
        for cell, word in (([cmd("a0", 1, 0, 150.0, 200.0)], "outside 0 to its since_arrival_ms"),
                           ([cmd("a0", 1, 0, 150.0, -1.0)], "outside 0 to its since_arrival_ms"),
                           ([cmd("a0", 1, 0, 150.0, 0.0)] * 2, "is there twice"),
                           ([dict(cmd("a0", 1, 0, 150.0, 0.0), since_arrival_ms="")], "has no since_arrival_ms")):
            with self.assertRaises(slowdown.SlowdownError) as cm:
                slowdown.split(cell, REF[:1])
            self.assertIn(word, str(cm.exception))
        with self.assertRaises(slowdown.SlowdownError):
            slowdown.split(CELL, [cmd("a0", 1, 0, 0.0)])

    def test_failed_command_is_refused_in_the_cell_and_in_the_reference(self) -> None:
        bad_cell = CELL[:3] + [dict(CELL[3], ok=0, since_arrival_ms=5.0, admission_wait_ms=0.0)]  # it failed fast
        with self.assertRaises(slowdown.SlowdownError) as cm:
            slowdown.split(bad_cell, REF)
        self.assertIn("cell: command ('a1', 1, 1) did not succeed (ok=0)", str(cm.exception))
        with self.assertRaises(slowdown.SlowdownError) as cm:
            slowdown.split(CELL, REF[:3] + [dict(REF[3], ok=0)])
        self.assertIn("reference: command ('a1', 1, 1) did not succeed", str(cm.exception))
        no_flag = [{k: v for k, v in c.items() if k != "ok"} for c in CELL]
        with self.assertRaises(slowdown.SlowdownError):
            slowdown.split(no_flag, REF)
        sleep_failed = CELL + [cmd("a0", 9, 0, 60000.0, 0.0, op="SLEEP") | {"ok": 0}]  # a sleep is no command
        self.assertEqual(slowdown.split(sleep_failed, REF).pairs, 4)

    def test_reads_a_commands_file_with_the_wait_column(self) -> None:
        header = "schema,run_id,agent_id,turn,step,op,arrival_s,start_s,end_s,wake_ms,cmd_ms,since_arrival_ms,ok,error"
        with tempfile.TemporaryDirectory() as d:
            ref, cell = Path(d) / "ref" / "commands.csv", Path(d) / "cell" / "commands.csv"
            ref.parent.mkdir()
            cell.parent.mkdir()
            ref.write_text(header + "\ncopack-commands/1,messy-0123456789abcdef,a0,1,0,ANALYZE,0.2,0.2,0.3,0.0,100.0,"
                           "100.0,1,\n", encoding="utf-8")
            cell.write_text(header + ",admission_wait_ms\ncopack-commands/1,messy-fedcba9876543210,a0,1,0,ANALYZE,0.2,"
                            "0.4,0.5,30.0,100.0,300.0,1,,170.0\n", encoding="utf-8")
            s = slowdown.split(loaders.read_commands(cell), loaders.read_commands(ref))
        self.assertEqual((s.p95, s.wait_part, s.rest_part), (3.0, 1.7, 1.3))


class TestOverReplicates(unittest.TestCase):
    def runs(self):
        out = []
        for factor in (1.0, 2.0, 4.0):  # three replicates: the cell's times are 1, 2 and 4 times the base case
            cell = [dict(c, since_arrival_ms=c["since_arrival_ms"] * factor) for c in CELL]
            out.append(slowdown.split(cell, REF))
        return out

    def test_ratios_get_the_geometric_mean_and_parts_the_arithmetic_mean(self) -> None:
        got = slowdown.over_replicates(self.runs())
        self.assertEqual(got["replicates"], 3)
        self.assertAlmostEqual(got["p95"].mean, 6.0, places=9)  # 3, 6 and 12
        self.assertAlmostEqual(got["of_sums"].mean, 3.125, places=9)  # 1.5625 times 1, 2 and 4
        half = 4.302653 * math.log(2.0) / math.sqrt(3)  # the logs are log 3 - log 2, log 3 and log 3 + log 2
        self.assertAlmostEqual(got["p95"].lo, 6.0 * math.exp(-half), places=6)
        self.assertEqual(got["wait_part"], (0.375, 0.375, 0.375))  # the wait did not grow
        rest = [1.5625 * f - 0.375 for f in (1.0, 2.0, 4.0)]
        self.assertAlmostEqual(got["rest_part"][0], sum(rest) / 3, places=12)
        self.assertEqual(got["rest_part"][1:], (rest[0], rest[2]))


class TestCounters(unittest.TestCase):
    ON = [{"admission_reserve": "true", "oom_kills": 0, "reserve_waits": 11, "peak_reserved_mb": 310.5},
          {"admission_reserve": "true", "oom_kills": 0, "reserve_waits": 15, "peak_reserved_mb": 322.0},
          {"admission_reserve": 1, "oom_kills": 0, "reserve_waits": 13, "peak_reserved_mb": 318.0}]
    OFF = [{"admission_reserve": "false", "oom_kills": 2, "reserve_waits": 0, "peak_reserved_mb": 80.0},
           {"admission_reserve": "False", "oom_kills": 0, "reserve_waits": 0, "peak_reserved_mb": 80.0},
           {"admission_reserve": 0, "oom_kills": 5, "reserve_waits": 0, "peak_reserved_mb": 80.0}]

    def test_counts_are_totals_with_their_range(self) -> None:
        on, off = slowdown.counters(self.ON), slowdown.counters(self.OFF)
        self.assertEqual((on["admission_reserve"], on["runs"], on["oom_kills"], on["reserve_waits"],
                          on["peak_reserved_mb"]), (True, 3, (0, 0, 0), (39, 11, 15), 322.0))
        self.assertEqual((off["admission_reserve"], off["oom_kills"], off["reserve_waits"]),
                         (False, (7, 0, 5), (0, 0, 0)))

    def test_rows_that_do_not_say_the_same_or_lack_a_counter_are_refused(self) -> None:
        for rows, word in ((self.ON + self.OFF, "all name the same"),
                           ([{"oom_kills": 0, "reserve_waits": 0, "peak_reserved_mb": 1.0}], "names admission_reserve"),
                           ([{"admission_reserve": "true", "oom_kills": 0, "peak_reserved_mb": 1.0}],
                            "has a number in reserve_waits"),
                           ([{"admission_reserve": "maybe", "oom_kills": 0, "reserve_waits": 0, "peak_reserved_mb": 1.0}],
                            "names admission_reserve")):
            with self.assertRaises(slowdown.SlowdownError) as cm:
                slowdown.counters(rows)
            self.assertIn(word, str(cm.exception))

    def test_table_puts_the_reserve_on_beside_the_reserve_off(self) -> None:
        on = [slowdown.split(CELL, REF)] * 3
        off = [slowdown.split([dict(c, admission_wait_ms=0.0) for c in CELL], REF)] * 3
        table = slowdown.beside({"tight budget, reserve on": (on, self.ON), "tight budget, reserve off": (off, self.OFF)})
        self.assertEqual(table[0], {
            "cell": "tight budget, reserve on", "admission_reserve": "on", "runs": "3", "slowdown_p50": "1.50",
            "slowdown_p95": "3.00", "slowdown_p95_without_wait": "1.50", "admission_part": "0.375",
            "rest_part": "1.188", "oom_kills": "0 (0 to 0)", "reserve_waits": "39 (11 to 15)",
            "peak_reserved_mb": "322"})
        self.assertEqual((table[1]["admission_reserve"], table[1]["admission_part"], table[1]["oom_kills"],
                          table[1]["reserve_waits"], table[1]["slowdown_p95_without_wait"]),
                         ("off", "0.000", "7 (0 to 5)", "0 (0 to 0)", "3.00"))


if __name__ == "__main__":
    unittest.main()
