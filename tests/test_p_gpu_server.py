"""What a row says of the server that ran its cell.

The run script can ask the server for a GPU KV memory size. The row holds
the asked size beside the size that the server printed, and says whether
the two agree within 1%. The printed size is read from this run's server
log and never from the command line.
"""

from __future__ import annotations

import datetime
import os
import tempfile
import time
import unittest
from pathlib import Path

from benchmarks import messy_real_world_stress as messy
from harness_fleet_stubs import parse_dry, read_csv_rows, run_main, run_script_on_stubs, script_text_at

DELTA = ["--mode", "delta", "--evict", "lru", "--sched", "fcfs", "--io-gate", "--admit-order", "warm", "--n-list", "2"]
L4_BYTES = 4305704714  # the L4's KV memory for the 7B model: 4.01 GiB
# The line as vLLM 0.35.0 printed it on the L4.
LINE = "(EngineCore pid=5800) INFO 12-19 02:38:32 [gpu_worker.py:866] Available KV cache memory: %s GiB\n"
CELLS = ("--dry-run", "--cells", "lru.fcfs.gate.warm,phase_eta_v1.vft.gate.warm,none.fcfs.gate.warm", "--n-list", "48")


def utc(seconds_ago: float = 0.0) -> str:
    t = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=seconds_ago)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_srv_")
        self.tmp = Path(self._tmp.name)
        self.runs = 0
        self.started = utc(1.0)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def log(self, text: str, name: str = "server.log") -> str:
        path = self.tmp / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def run_cell(self, *argv: str, started: bool = True, env: dict | None = None, setup=None) -> tuple[dict, dict]:
        self.runs += 1
        extra = ["--server-started-utc", self.started] if started else []
        r = run_main(messy, self.tmp / f"run{self.runs}", DELTA + list(argv) + extra, env, setup=setup)
        self.assertIsNone(r["error"], r["error"])
        self.assertEqual(r["rc"], 0, r["stderr"][-400:])
        rows = read_csv_rows(r["out_csv"])
        self.assertEqual(len(rows), 1)
        return rows[0], r

    def kv(self, row: dict) -> tuple[str, str, str]:
        return row["kv_memory_asked_bytes"], row["kv_memory_log_gib"], row["kv_memory_ok"]


class TestKvMemoryInTheRow(Case):
    def test_printed_size_beside_the_asked_size(self) -> None:
        asked = ["--kv-cache-memory", str(L4_BYTES)]
        row, r = self.run_cell(*asked, "--server-log", self.log("INFO start\n" + LINE % "4.01" + "INFO ready\n"))
        self.assertEqual(self.kv(row), (str(L4_BYTES), "4.01", "1"))
        self.assertNotIn("kv_memory_ok=0", r["stderr"])
        # Within 1% and outside it: 4.05 GiB is 0.997% above the asked size, 4.06 GiB is 1.25% above.
        for printed, ok in (("4.05", "1"), ("4.06", "0"), ("3.97", "1"), ("3.96", "0"), ("3.72", "0"), ("22", "0")):
            row, r = self.run_cell(*asked, "--server-log", self.log(LINE % printed, f"{printed}.log"))
            self.assertEqual(self.kv(row), (str(L4_BYTES), printed if "." in printed else "22.0", ok), printed)
            # The run is not stopped and its row is written. The row and the console say that it is not a good row.
            self.assertEqual(row["end_cause"], "target_reached")
            self.assertEqual("kv_memory_ok=0" in r["stderr"], ok == "0", printed)

    def test_a_log_with_two_servers_lines(self) -> None:
        # The log holds the lines of two server starts: the last start is the server that runs.
        text = LINE % "22.08" + "INFO shutting down\n" + LINE % "4.01"
        row, _ = self.run_cell("--kv-cache-memory", str(L4_BYTES), "--server-log", self.log(text))
        self.assertEqual(self.kv(row), (str(L4_BYTES), "4.01", "1"))
        text = LINE % "4.01" + "INFO shutting down\n" + LINE % "22.08"
        row, _ = self.run_cell("--kv-cache-memory", str(L4_BYTES), "--server-log", self.log(text, "b.log"))
        self.assertEqual(self.kv(row), (str(L4_BYTES), "22.08", "0"))

    def test_what_cannot_be_read_is_empty(self) -> None:
        asked = ["--kv-cache-memory", str(L4_BYTES)]
        good = self.log(LINE % "4.01", "good.log")
        cases = (
            (asked, "a missing log", (str(L4_BYTES), "", "")),
            (asked + ["--server-log", str(self.tmp / "no-such.log")], "a log that is not there", (str(L4_BYTES), "", "")),
            (asked + ["--server-log", self.log("INFO ready\n", "no-line.log")], "a log with no such line", (str(L4_BYTES), "", "")),
            (["--server-log", good], "no size asked for", ("", "4.01", "")),
            ([], "nothing asked and no log", ("", "", "")),
        )
        for argv, what, want in cases:
            row, _ = self.run_cell(*argv)
            self.assertEqual(self.kv(row), want, what)
        # A log of an earlier run, and a run that does not know when its server started.
        stale = self.log(LINE % "4.01", "stale.log")
        old = time.time() - 7200.0
        os.utime(stale, (old, old))
        row, _ = self.run_cell(*asked, "--server-log", stale)
        self.assertEqual(self.kv(row), (str(L4_BYTES), "", ""), "a log of an earlier run")
        row, _ = self.run_cell(*asked, "--server-log", good, started=False)
        self.assertEqual(self.kv(row), (str(L4_BYTES), "", ""), "no start time of the server")

    def test_a_size_with_a_unit_and_a_size_of_0_are_refused(self) -> None:
        for bad in ("4GiB", "4.01", "0", "-1", "4e9", "0x10", " 7"):
            self.runs += 1
            r = run_main(messy, self.tmp / f"run{self.runs}", DELTA + ["--dry-run", "--kv-cache-memory", bad])
            self.assertEqual(r["rc"], 2, bad)
            self.assertIn("a size is a whole number of bytes above 0, with no unit", r["stderr"])


# Lines as vLLM 0.35.0 printed them on the L4, with eager mode on: no graph memory.
START = "(APIServer pid=5560) INFO 12-19 02:38:02 [startup.py:96] non-default args: {'enforce_eager': True}\n"
EAGER = ("(EngineCore pid=5800) INFO 12-19 02:38:34 [gpu_worker.py:1237] Free memory on device (21.83/22.08 GiB) on "
         "startup. Actual usage is 14.46 GiB for consumed memory (weights + non-torch), 0.53 GiB for peak "
         "activation, and %s GiB for CUDAGraph memory.\n")
CAPTURED = "(EngineCore pid=5800) INFO 12-19 02:38:40 [gpu_model_runner.py:1] Graph capturing finished in 12 secs, took 0.35 GiB\n"


class TestRunFacts(Case):
    """Three facts of a run, each from the server's log or the run's files. What cannot be read is empty."""

    def test_cuda_graphs_from_the_servers_log(self) -> None:
        cases = (
            (START + EAGER % "0.0", "0", "eager mode: the graphs took no memory"),
            (START + EAGER % "0.35", "1", "the start line gives the graphs' memory"),
            (START + CAPTURED, "1", "the capture line"),
            (START + "INFO ready\n", "", "a log that says nothing of graphs"),
            # Two servers' lines in one log: the last start is the server that ran.
            (START + EAGER % "0.35" + CAPTURED + START + EAGER % "0.0", "0", "graphs, then a server with none"),
            (START + EAGER % "0.0" + START + EAGER % "0.35", "1", "none, then a server with graphs"),
        )
        for i, (text, want, what) in enumerate(cases):
            row, _ = self.run_cell("--server-log", self.log(text, f"g{i}.log"))
            self.assertEqual(row["cuda_graphs"], want, what)
        row, _ = self.run_cell()
        self.assertEqual(row["cuda_graphs"], "", "a missing log")
        row, _ = self.run_cell("--server-log", str(self.tmp / "no-such.log"))
        self.assertEqual(row["cuda_graphs"], "", "a log that is not there")
        row, _ = self.run_cell("--server-log", self.log(START + EAGER % "0.35", "nostart.log"), started=False)
        self.assertEqual(row["cuda_graphs"], "", "no start time of the server")
        # The harness's own switch does not decide it: the row of an eager cell with no log line is empty.
        row, _ = self.run_cell(env={"COPACK_ENFORCE_EAGER": "0"})
        self.assertEqual((row["enforce_eager"], row["cuda_graphs"]), ("0", ""))

    def test_size_of_the_access_log(self) -> None:
        log = self.tmp / "access.jsonl"
        log.write_text('{"ev": "start"}\n' * 3, encoding="utf-8")
        row, _ = self.run_cell(env={"COPACK_ACCESS_LOG": str(log)})
        self.assertEqual(row["access_log_bytes"], str(log.stat().st_size))
        self.assertEqual(int(row["access_log_bytes"]), 48)
        # A log of 0 bytes is a fact: 0. A log that is not there is no fact: empty.
        empty = self.tmp / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        row, _ = self.run_cell(env={"COPACK_ACCESS_LOG": str(empty)})
        self.assertEqual(row["access_log_bytes"], "0")
        row, _ = self.run_cell(env={"COPACK_ACCESS_LOG": str(self.tmp / "none.jsonl")})
        self.assertEqual(row["access_log_bytes"], "")
        row, _ = self.run_cell()
        self.assertEqual(row["access_log_bytes"], "", "no access log")
        old = time.time() - 7200.0
        os.utime(log, (old, old))
        row, _ = self.run_cell(env={"COPACK_ACCESS_LOG": str(log)})
        self.assertEqual(row["access_log_bytes"], "", "a log of an earlier run")

    def test_phase_table_from_its_file(self) -> None:
        from copack_agents.phase_shm import PhaseMapSHM

        def table(agents: int):
            def setup(rec) -> None:
                # The file that the harness's stand-in table does not write: a real table at the run's path.
                path = self.tmp / f"run{self.runs}" / "phases.shm"
                real = PhaseMapSHM(path, create=True)
                real.reset()
                for i in range(agents):
                    real.set_agent(f"mdev_{i:03d}", "THINKING", ts=float(i))
                real.close()
            return setup

        plugin = ["--evict", "phase_eta_v1"]
        row, _ = self.run_cell(*plugin, setup=table(2))
        self.assertEqual(row["phase_table_published"], "1")
        row, _ = self.run_cell(*plugin, setup=table(0))
        self.assertEqual(row["phase_table_published"], "0", "a table that holds no agent")
        row, _ = self.run_cell(*plugin)
        self.assertEqual(row["phase_table_published"], "", "no table file")

        def not_a_table(rec) -> None:
            path = self.tmp / f"run{self.runs}" / "phases.shm"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("not a table\n", encoding="utf-8")

        row, _ = self.run_cell(*plugin, setup=not_a_table)
        self.assertEqual(row["phase_table_published"], "", "a file that is not a table")
        # A stock cell reads no table, so its row says nothing of one, also when a file is there.
        row, _ = self.run_cell(setup=table(2))
        self.assertEqual(row["phase_table_published"], "")

    def test_the_three_columns_sit_before_end_cause(self) -> None:
        columns = list(messy.result_columns(()))
        at = columns.index("cuda_graphs")
        self.assertEqual(columns[at:at + 3], ["cuda_graphs", "access_log_bytes", "phase_table_published"])
        self.assertLess(at, columns.index("end_cause"))


class TestScriptPassesTheSize(unittest.TestCase):
    def run_script(self, *args: str) -> dict:
        with tempfile.TemporaryDirectory(prefix="hf_srvs_") as d:
            return run_script_on_stubs(script_text_at(), Path(d), args=CELLS + args)

    def test_the_size_takes_the_place_of_the_share(self) -> None:
        plain = parse_dry(self.run_script()["stdout"])
        sized = self.run_script("--kv-cache-memory", str(L4_BYTES))
        self.assertEqual(sized["rc"], 0, sized["stderr"][-400:])
        sized = parse_dry(sized["stdout"])
        self.assertEqual(sorted(plain), sorted(sized))
        for label in plain:
            a, b = plain[label], sized[label]
            # Without the option: the server's share of the device, and no size anywhere.
            self.assertEqual(a["server_argv"][a["server_argv"].index("--gpu-memory-utilization") + 1], "0.86")
            self.assertFalse(any("kv-cache-memory" in x or "kv_cache_memory" in x
                                 for x in a["server_argv"] + a["harness_argv"]), label)
            self.assertIn("gpu_mem_util=0.86", a["harness_argv"])
            # With it: the size in the share's place, at the same position of the server's line.
            self.assertNotIn("--gpu-memory-utilization", b["server_argv"])
            at = a["server_argv"].index("--gpu-memory-utilization")
            self.assertEqual(b["server_argv"][at], f"--kv-cache-memory={L4_BYTES}")
            self.assertEqual(a["server_argv"][:at] + a["server_argv"][at + 2:], b["server_argv"][:at] + b["server_argv"][at + 1:])
            # The harness is told the asked size, and the cell names it in the share's place.
            argv = b["harness_argv"]
            self.assertEqual(argv[argv.index("--kv-cache-memory") + 1], str(L4_BYTES))
            self.assertIn(f"kv_cache_memory={L4_BYTES}", argv)
            self.assertNotIn("gpu_mem_util=0.86", argv)
            self.assertEqual(b["harness-check"], "ok")

    def test_nearby_sizes_are_refused_before_anything_starts(self) -> None:
        for bad in ("4GiB", "4.01", "0", "4e9", "01"):
            out = self.run_script("--kv-cache-memory", bad)
            self.assertEqual(out["rc"], 2, bad)
            self.assertIn(f"bad --kv-cache-memory '{bad}'", out["stderr"])
            self.assertNotIn("server-argv", out["stdout"])
        with tempfile.TemporaryDirectory(prefix="hf_srvs_") as d:
            out = run_script_on_stubs(script_text_at(), Path(d), args=("--dry-run", "--kv-cache-memory", str(L4_BYTES)))
        self.assertEqual(out["rc"], 2)
        self.assertIn("--kv-cache-memory has a meaning only with --cells", out["stderr"])


if __name__ == "__main__":
    unittest.main()
