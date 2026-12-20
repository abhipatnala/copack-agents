"""The eviction levels of E-KV-1b in the fleet harness, and the experiment's command lines.

- `--evict` takes every level that exists, and refuses the oracle level,
  which the harness cannot run.
- The row's level is read back from the server's side: a stock level from the
  server's own log, a plugin level from the plugin's line in the access
  log's side file. A row never claims a read-back that did not happen.
- `--workload-sha` names the hash that the fleet file must have.
- The run script names the size of a KV chunk once for every run with an
  access log, and the plugin writes it into the log.
- The command lines of E-KV-1b: seed s on the fleet file of selection seed s.
"""

from __future__ import annotations

import contextlib
import copy
import datetime
import hashlib
import io
import json
import os
import shlex
import tempfile
import time
import unittest
from pathlib import Path

from benchmarks import e_kv_1b_commands as kv1b
from benchmarks import messy_real_world_stress as messy
from copack_agents.access_log import BlockAccessLog
from harness_fleet_stubs import parse_dry, read_csv_rows, run_main, run_script_on_stubs, script_text_at

FLEET_PATH = Path(__file__).resolve().parent / "data" / "fleet-example.json"
FLEET_SHA = hashlib.sha256(FLEET_PATH.read_bytes()).hexdigest()[:16]
DELTA = ["--mode", "delta", "--sched", "vft", "--io-gate", "--admit-order", "warm"]
STOCK = ("lru", "arc")
PLUGIN = ("lru_logged", "closed_only", "phase_eta_v1", "ttl_hold", "idle_share")
CHUNK = 14680064  # one block of 256 tokens of the 7B model


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_w2_")
        self.tmp = Path(self._tmp.name)
        self.runs = 0

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def main(self, *argv: str, env: dict | None = None) -> dict:
        self.runs += 1
        return run_main(messy, self.tmp / f"run{self.runs}", DELTA + list(argv), env)

    def row(self, *argv: str, env: dict | None = None) -> dict:
        r = self.main(*argv, env=env)
        self.assertIsNone(r["error"], r["error"])
        self.assertEqual(r["rc"], 0, r["stderr"][-400:])
        rows = read_csv_rows(r["out_csv"])
        self.assertEqual(len(rows), 1)
        return rows[0]

    def plugin_log(self, level: str, name: str = "access.jsonl") -> str:
        """An access log as the plugin opens it in the server, with its side file."""
        path = self.tmp / name
        log = BlockAccessLog(path, "vllm", 200, block_bytes=CHUNK, policy=level)
        log._f.close()
        log._aux.close()
        return str(path)

    def server_log(self, text: str, name: str = "server.log") -> str:
        path = self.tmp / name
        path.write_text(text, encoding="utf-8")
        return str(path)


class TestLevels(Case):
    def test_evict_takes_every_level_that_exists(self) -> None:
        for level in STOCK + PLUGIN:
            r = self.main("--dry-run", "--evict", level, "--n-list", "2")
            self.assertEqual(r["rc"], 0, level + r["stderr"][-300:])
            out = json.loads(r["stdout"].splitlines()[-1])
            self.assertEqual(out["row"]["evict"], level)
            # A plugin level reads the phase table; a stock level does not.
            self.assertEqual(out["cell"]["use_phase_shm"], level in PLUGIN, level)
        for level in kv1b.ORDERS:
            self.assertIn(level, messy.EVICT_CHOICES)

    def test_levels_that_cannot_run_are_refused(self) -> None:
        r = self.main("--dry-run", "--evict", "phase_eta_v1_oracle", "--n-list", "2")
        self.assertEqual(r["rc"], 2)
        self.assertIn("phase_eta_v1_oracle cannot run in the fleet harness", r["stderr"])
        self.assertNotIn("phase_eta_v1_oracle", kv1b.ORDERS)
        # The reserve level and a name that is no level.
        for level in ("reuse_est", "idle_frac", "LRU"):
            self.assertEqual(self.main("--dry-run", "--evict", level, "--n-list", "2")["rc"], 2, level)


def utc(seconds_ago: float = 0.0) -> str:
    """A UTC time in the form of the run script and of the access log."""
    t = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=seconds_ago)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


class TestLevelIsReadBack(Case):
    def setUp(self) -> None:
        super().setUp()
        # The run script names the time at which it started the server. Every
        # file that a test of this class makes is younger.
        self.started = utc(1.0)

    def main(self, *argv: str, env: dict | None = None) -> dict:
        return super().main(*argv, "--server-started-utc", self.started, env=env)

    def test_plugin_level_from_the_plugins_own_line(self) -> None:
        for level in PLUGIN:
            log = self.plugin_log(level, f"{level}.jsonl")
            row = self.row("--evict", level, "--n-list", "2", env={"COPACK_ACCESS_LOG": log})
            self.assertEqual((row["evict"], row["evict_source"]), (level, "server"), level)
            self.assertIn(f"access_log={level}.jsonl", row["cell_extra"])
            # The row holds what the server said of its tier: 200 chunks of the named size.
            self.assertEqual((row["kv_capacity_blocks"], row["kv_chunk_bytes"]), ("200", str(CHUNK)), level)
        # The log's first line holds the chunk size that the plugin was given.
        first = json.loads(Path(log).read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual((first["ev"], first["block_bytes"], first["capacity_blocks"]), ("start", CHUNK, 200))
        # A stock cell has no such line, and a row never takes the line of an earlier server.
        row = self.row("--evict", "lru", "--n-list", "2")
        self.assertEqual((row["kv_capacity_blocks"], row["kv_chunk_bytes"]), ("", ""))
        self.runs += 1
        r = run_main(messy, self.tmp / f"run{self.runs}", DELTA + ["--evict", "ttl_hold", "--n-list", "2"],
                     {"COPACK_ACCESS_LOG": log})
        self.assertEqual(read_csv_rows(r["out_csv"])[0]["kv_capacity_blocks"], "", "no start time: nothing is read")

    def test_stock_level_from_the_servers_log(self) -> None:
        forms = (
            "INFO non-default args: {'kv_transfer_config': KVTransferConfig(kv_connector='OffloadingConnector', "
            "kv_connector_extra_config={'spec_name': 'TieringOffloadingSpec', 'eviction_policy': '%s', 'block_size': 256})}",
            'INFO args: --kv-transfer-config {"kv_connector":"OffloadingConnector","kv_connector_extra_config":'
            '{"eviction_policy":"%s","block_size":256}}',
            "INFO argv: ['--kv-transfer-config', '{\\\"kv_connector_extra_config\\\":{\\\"eviction_policy\\\":\\\"%s\\\"}}']",
        )
        for level in STOCK:
            for i, form in enumerate(forms):
                log = self.server_log("INFO vLLM API server\n" + form % level + "\nINFO ready\n", f"{level}{i}.log")
                row = self.row("--evict", level, "--n-list", "2", "--server-log", log)
                self.assertEqual((row["evict"], row["evict_source"]), (level, "server"), form)

    def test_no_word_from_the_server_is_never_a_read_back(self) -> None:
        cases = (
            ("lru", [], None),                                                   # no server log
            ("lru", ["--server-log", self.server_log("INFO ready\n")], None),    # a log that names no policy
            ("arc", ["--server-log", str(self.tmp / "no-such.log")], None),      # a log that is not there
            ("ttl_hold", [], None),                                              # a plugin level with no access log
            ("ttl_hold", [], {"COPACK_ACCESS_LOG": str(self.tmp / "none.jsonl")}),  # a log that the plugin did not open
            ("none", ["--server-log", self.server_log("INFO ready\n", "none.log")], None),
        )
        for level, argv, env in cases:
            row = self.row("--evict", level, "--n-list", "2", *argv, env=env)
            self.assertEqual((row["evict"], row["evict_source"]), (level, "launched"), (level, argv, env))
        self.assertEqual(messy.EVICT_SOURCES, ("server", "launched"))

    def test_another_level_on_the_servers_side_stops_the_run(self) -> None:
        plugin_line = "'eviction_policy': 'VLLMPhaseAwareCachePolicy'"
        cases = (
            # The plugin took another level than the cell's (COPACK_POLICY_MODE wins in the plugin).
            ("ttl_hold", [], {"COPACK_ACCESS_LOG": self.plugin_log("auto_belady", "a.jsonl")},
             "the plugin in the server says that it runs auto_belady"),
            # The server runs a stock class under a plugin cell, and an old access log is still there.
            ("ttl_hold", ["--server-log", self.server_log("'eviction_policy': 'lru'", "s1.log")],
             {"COPACK_ACCESS_LOG": self.plugin_log("ttl_hold", "b.jsonl")}, "the server's log says eviction_policy lru"),
            ("lru", ["--server-log", self.server_log("'eviction_policy': 'arc'", "s2.log")], None,
             "the server's log says eviction_policy arc"),
            ("arc", ["--server-log", self.server_log(plugin_line, "s3.log")], None,
             "the server's log says eviction_policy VLLMPhaseAwareCachePolicy"),
            ("none", ["--server-log", self.server_log("'eviction_policy': 'lru'", "s4.log")], None,
             "the server's log says eviction_policy lru"),
        )
        for level, argv, env, text in cases:
            r = self.main("--evict", level, "--n-list", "2", *argv, env=env)
            self.assertIn(text, str(r["rc"]), (level, r["stderr"][-200:]))
            self.assertIn("the fleet was not started", str(r["rc"]))
            self.assertEqual(r["rec"].events, [], "no agent ran")
            self.assertFalse(r["out_csv"].exists(), "no row")

    def test_the_last_start_line_is_the_running_server(self) -> None:
        # A run again appends to the same files: the last server's word counts.
        self.plugin_log("auto_belady", "again.jsonl")
        log = self.plugin_log("idle_share", "again.jsonl")
        row = self.row("--evict", "idle_share", "--n-list", "2", env={"COPACK_ACCESS_LOG": log})
        self.assertEqual(row["evict_source"], "server")
        text = "'eviction_policy': 'arc'\nrestart\n'eviction_policy': 'lru'\n"
        row = self.row("--evict", "lru", "--n-list", "2", "--server-log", self.server_log(text))
        self.assertEqual(row["evict_source"], "server")

    def test_evict_source_is_a_column_before_end_cause(self) -> None:
        columns = messy.result_columns(())
        self.assertEqual(columns.index("evict_source") + 1, columns.index("end_cause"))


class TestOnlyThisRunsServerCounts(Case):
    """A file of an earlier run never makes a row say that the server named the level."""

    def stale_side_file(self, level: str, name: str, age_s: float = 7200.0) -> str:
        """An access log whose only start line is from an earlier server."""
        path = self.tmp / name
        path.write_text("", encoding="utf-8")
        line = {"t": 0.0, "ev": "start", "after": 1, "schema": "copack-access-aux/1", "start_utc": utc(age_s),
                "source": "vllm", "policy": level, "bytes": "fixed"}
        Path(str(path) + ".aux.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
        return str(path)

    def stale_server_log(self, level: str, name: str) -> str:
        path = self.tmp / name
        path.write_text(f"'eviction_policy': '{level}'\n", encoding="utf-8")
        old = time.time() - 7200.0
        os.utime(path, (old, old))
        return str(path)

    def test_stale_side_file_is_not_the_servers_word(self) -> None:
        started = ["--server-started-utc", utc(1.0)]
        # The same level, two hours old, and no new start line: the new server said nothing.
        row = self.row("--evict", "ttl_hold", "--n-list", "2", *started,
                       env={"COPACK_ACCESS_LOG": self.stale_side_file("ttl_hold", "a.jsonl")})
        self.assertEqual((row["evict"], row["evict_source"]), ("ttl_hold", "launched"))
        # Another level in the old line does not stop this run: it is not this server's line.
        row = self.row("--evict", "ttl_hold", "--n-list", "2", *started,
                       env={"COPACK_ACCESS_LOG": self.stale_side_file("auto_belady", "b.jsonl")})
        self.assertEqual(row["evict_source"], "launched")
        # A start line with no time, or with a time in another form, does not count.
        for bad in (None, "yesterday", 1797600000):
            path = self.tmp / "c.jsonl"
            path.write_text("", encoding="utf-8")
            line = {"ev": "start", "policy": "ttl_hold", "start_utc": bad}
            Path(str(path) + ".aux.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
            row = self.row("--evict", "ttl_hold", "--n-list", "2", *started, env={"COPACK_ACCESS_LOG": str(path)})
            self.assertEqual(row["evict_source"], "launched", bad)

    def test_stale_line_then_this_servers_line(self) -> None:
        log = self.stale_side_file("auto_belady", "d.jsonl")
        with open(log + ".aux.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ev": "start", "policy": "ttl_hold", "start_utc": utc()}) + "\n")
        row = self.row("--evict", "ttl_hold", "--n-list", "2", "--server-started-utc", utc(1.0),
                       env={"COPACK_ACCESS_LOG": log})
        self.assertEqual(row["evict_source"], "server")

    def test_stale_server_log_is_not_the_servers_word(self) -> None:
        started = ["--server-started-utc", utc(1.0)]
        row = self.row("--evict", "lru", "--n-list", "2", *started, "--server-log", self.stale_server_log("lru", "s1.log"))
        self.assertEqual((row["evict"], row["evict_source"]), ("lru", "launched"))
        row = self.row("--evict", "lru", "--n-list", "2", *started, "--server-log", self.stale_server_log("arc", "s2.log"))
        self.assertEqual(row["evict_source"], "launched")
        row = self.row("--evict", "ttl_hold", "--n-list", "2", *started,
                       "--server-log", self.stale_server_log("lru", "s3.log"))
        self.assertEqual(row["evict_source"], "launched")

    def test_without_the_servers_start_time_nothing_is_read_back(self) -> None:
        log = self.plugin_log("ttl_hold")
        row = self.row("--evict", "ttl_hold", "--n-list", "2", env={"COPACK_ACCESS_LOG": log})
        self.assertEqual(row["evict_source"], "launched")
        row = self.row("--evict", "lru", "--n-list", "2", "--server-log", self.server_log("'eviction_policy': 'lru'"))
        self.assertEqual(row["evict_source"], "launched")
        for bad in ("now", "2026-12-19 07:00:00", "AT_SERVER_START"):
            r = self.main("--dry-run", "--evict", "lru", "--n-list", "2", "--server-started-utc", bad)
            self.assertEqual(r["rc"], 2, bad)
            self.assertIn("a time has the form", r["stderr"])


class TestPlannedCounts(Case):
    """The row holds what the fleet was to do, so completed_turns and verified_agents can be judged against it."""

    def test_generated_fleet(self) -> None:
        row = self.row("--evict", "lru", "--n-list", "3")
        self.assertGreater(int(row["planned_turns"]), 3)
        self.assertEqual((row["planned_turns"], row["verify_planned"], row["verified_agents"]),
                         (row["completed_turns"], "3", "3"))

    def test_replayed_fleet_with_an_agent_that_has_no_tool(self) -> None:
        fleet = copy.deepcopy(json.loads(FLEET_PATH.read_text(encoding="utf-8")))
        calls = sum(len(a["calls"]) for a in fleet["agents"])
        row = self.row("--evict", "lru", "--fleet-file", str(FLEET_PATH))
        self.assertEqual((row["planned_turns"], row["completed_turns"]), (str(calls), str(calls)))
        self.assertEqual((row["verify_planned"], row["verified_agents"]), ("3", "3"))
        # Take every tool step out of the first agent: it is then never verified,
        # and the row says that 2 agents were to be verified, not 3.
        for call in fleet["agents"][0]["calls"]:
            call["tool"] = None
        fleet["agents"][0]["end"]["tool"] = None
        path = self.tmp / "no-tool.json"
        path.write_text(json.dumps(fleet), encoding="utf-8")
        row = self.row("--evict", "lru", "--fleet-file", str(path))
        self.assertEqual((row["verify_planned"], row["verified_agents"], row["n_agents"]), ("2", "2", "3"))
        self.assertEqual((row["planned_turns"], row["end_cause"]), (str(calls), "target_reached"))

    def test_failed_agent_shows_in_both_counts(self) -> None:
        self.runs += 1
        r = run_main(messy, self.tmp / f"run{self.runs}", DELTA + ["--evict", "lru", "--fleet-file", str(FLEET_PATH)],
                     setup=lambda rec: rec.fail_ops.add("VERIFY"))
        row = read_csv_rows(r["out_csv"])[0]
        self.assertEqual((row["verify_planned"], row["verified_agents"], row["end_cause"]), ("3", "0", "harness_error"))
        self.assertLessEqual(int(row["completed_turns"]), int(row["planned_turns"]))


class TestExpectedWorkloadSha(Case):
    def test_the_fleet_file_must_have_the_named_hash(self) -> None:
        for dry in (["--dry-run"], []):
            r = self.main("--evict", "lru", "--fleet-file", str(FLEET_PATH), "--workload-sha", FLEET_SHA, *dry)
            self.assertEqual(r["rc"], 0, r["stderr"][-300:])
            other = "0" * 16
            r = self.main("--evict", "lru", "--fleet-file", str(FLEET_PATH), "--workload-sha", other, *dry)
            self.assertEqual(r["rc"], 2)
            self.assertIn(f"the fleet file has workload_sha {FLEET_SHA}, but --workload-sha expects {other}", r["stderr"])
            self.assertEqual(r["rec"].events, [])

    def test_nearby_inputs(self) -> None:
        for argv, text in (
            (["--n-list", "2", "--workload-sha", FLEET_SHA], "--workload-sha needs --fleet-file"),
            (["--fleet-file", str(FLEET_PATH), "--workload-sha", FLEET_SHA.upper()], "16 lower-case hex"),
            (["--fleet-file", str(FLEET_PATH), "--workload-sha", FLEET_SHA[:15]], "16 lower-case hex"),
            (["--fleet-file", str(FLEET_PATH), "--workload-sha", FLEET_SHA + "0"], "16 lower-case hex"),
        ):
            r = self.main("--dry-run", "--evict", "lru", *argv)
            self.assertEqual(r["rc"], 2, argv)
            self.assertIn(text, r["stderr"])

    def test_two_cells_of_a_pair_write_one_workload_sha(self) -> None:
        shas = set()
        for level in ("lru", "phase_eta_v1"):
            row = self.row("--evict", level, "--fleet-file", str(FLEET_PATH), "--workload-sha", FLEET_SHA, "--seed", "42")
            shas.add(row["workload_sha"])
            self.assertEqual(row["end_cause"], "target_reached")
        self.assertEqual(shas, {FLEET_SHA})


class TestCommandLines(Case):
    def test_seed_s_runs_on_the_file_of_selection_seed_s(self) -> None:
        lines = kv1b.command_lines("fleets", "raw/access", files="long")
        self.assertEqual(len(lines), 10)
        table = {}
        for line in kv1b.BUILT.read_text(encoding="utf-8").splitlines():
            f = line.split()
            if f and not f[0].startswith("#"):
                table[f[9]] = f
        seen = []
        for line in lines:
            words = shlex.split(line)
            self.assertEqual(words[:3], ["COPACK_EXPERIMENT_ID=E11b", "bash", "scripts/run_messy_real_world_gpu.sh"])
            opt = dict(zip(words[3::2], words[4::2]))
            self.assertEqual(sorted(opt), ["--access-log-dir", "--block", "--cells", "--fleet-file", "--fleet-sha", "--seeds"])
            # The block is the launch of the seed: 1 for seed 42, 5 for seed 46.
            self.assertEqual(int(opt["--block"]), int(opt["--seeds"]) - 41)
            row = table[Path(opt["--fleet-file"]).stem]
            # The table's line: the experiment, the selection seed, and the hash of the built file.
            self.assertIn("E-KV-1b", row[0].split(","))
            self.assertEqual(row[8], opt["--seeds"])
            self.assertEqual(row[10][:16], opt["--fleet-sha"])
            self.assertEqual(opt["--cells"].split(","), kv1b.cells())
            seen.append((int(opt["--seeds"]), int(row[1])))
        self.assertEqual(seen, [(s, n) for s in (42, 43, 44, 45, 46) for n in (48, 96)])
        self.assertEqual(len(kv1b.cells()), 2 * len(kv1b.ORDERS))
        self.assertEqual(len(set(kv1b.cells())), len(kv1b.cells()))
        self.assertTrue(all(line.endswith(" --dry-run")
                            for line in kv1b.command_lines("f", "a", dry_run=True, files="long")))

    def test_a_table_without_a_seed_is_refused(self) -> None:
        built = self.tmp / "fleets.built"
        kept = [x for x in kv1b.BUILT.read_text(encoding="utf-8").splitlines() if "ghcp-n96-s44-" not in x]
        built.write_text("\n".join(kept) + "\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            kv1b.command_lines("fleets", "raw/access", built=built, files="long")
        self.assertIn("no fleet file of E-KV-1b for seed 44 and size 96", str(ctx.exception))

    def table(self, twins: tuple = kv1b.SEEDS, name: str = "fleets.built") -> Path:
        """A table written by hand, 19 fields a line: for each seed a long row of
        each size, and beside the 48-agent row its twin M for the seeds named."""
        rows = ["# experiments n idle_factor window_start window_s horizon_s context fit seed workload_id sha256 "
                "calls capped_calls pool active_max active_mean mark marked_calls due_after_horizon"]
        for seed in kv1b.SEEDS:
            for size, tags in ((48, "E-KV-1b,E-KV-2"), (96, "E-KV-1b,E-KV-2"), (48, "twin-M,E-KV-1b,E-KV-2")):
                twin = tags.startswith("twin-M")
                if twin and seed not in twins:
                    continue
                workload = f"fleet-n{size}-s{seed}" + ("m9" if twin else "")
                rows.append(f"{tags} {size} 60 0601T1400 120 600 capped no {seed} {workload} "
                            f"{hashlib.sha256(workload.encode()).hexdigest()} 700 0 900 30 15.5 no 0 4")
        path = self.tmp / name
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return path

    def files_of(self, lines: list[str]) -> list[tuple[str, str, str]]:
        """(file name, expected hash, block) of each call."""
        out = []
        for line in lines:
            words = shlex.split(line)
            opt = dict(zip(words[3::2], words[4::2]))
            out.append((Path(opt["--fleet-file"]).stem, opt["--fleet-sha"], opt["--block"]))
        return out

    def test_a_long_row_and_its_twin(self) -> None:
        built = self.table()
        sha = lambda name: hashlib.sha256(name.encode()).hexdigest()[:16]  # noqa: E731
        # No choice named: the builder does not choose between the two files of seed 42 and 48 agents.
        with self.assertRaises(ValueError) as ctx:
            kv1b.command_lines("fleets", "raw/access", built=built)
        self.assertIn("two fleet files of E-KV-1b for seed 42 and size 48", str(ctx.exception))
        self.assertIn("--files long or --files twin-M", str(ctx.exception))
        # The long files: both sizes of each seed, and no twin.
        long = self.files_of(kv1b.command_lines("fleets", "raw/access", built=built, files="long"))
        want = [f"fleet-n{n}-s{s}" for s in kv1b.SEEDS for n in (48, 96)]
        self.assertEqual(long, [(w, sha(w), str(int(w[-2:]) - 41)) for w in want])
        # The twins M: the 48-agent file of each seed, with the twin's own hash, in the launch of its seed.
        lines = kv1b.command_lines("fleets", "raw/access", built=built, files="twin-M")
        want = [f"fleet-n48-s{s}m9" for s in kv1b.SEEDS]
        self.assertEqual(self.files_of(lines), [(w, sha(w), str(s - 41)) for w, s in zip(want, kv1b.SEEDS)])
        for line, other in zip(lines, kv1b.command_lines("fleets", "raw/access", built=built, files="long")[::2]):
            # But for the file and its hash, a twin's call is the call of its long file.
            a, b = shlex.split(line), shlex.split(other)
            self.assertEqual([x for x, y in zip(a, b) if x != y],
                             [a[a.index("--fleet-file") + 1], a[a.index("--fleet-sha") + 1]])
        # E-KV-1d runs on the files of the same choice.
        keys = kv1b.command_lines("fleets", "raw/access", built=built, files="twin-M", experiment="E-KV-1d")
        self.assertEqual(self.files_of(keys), self.files_of(lines))

    def test_a_table_with_no_twin_needs_no_choice(self) -> None:
        built = self.table(twins=())
        lines = kv1b.command_lines("fleets", "raw/access", built=built)
        self.assertEqual(lines, kv1b.command_lines("fleets", "raw/access", built=built, files="long"))
        both = self.table(name="both.built")
        self.assertEqual(lines, kv1b.command_lines("fleets", "raw/access", built=both, files="long"))
        with self.assertRaises(ValueError) as ctx:
            kv1b.command_lines("fleets", "raw/access", built=built, files="twin-M")
        self.assertIn("no twin M", str(ctx.exception))

    def test_tables_and_choices_that_are_refused(self) -> None:
        # A twin for four of the five seeds.
        with self.assertRaises(ValueError) as ctx:
            kv1b.command_lines("fleets", "raw/access", built=self.table(twins=(42, 43, 45, 46)), files="twin-M")
        self.assertIn("no fleet file of E-KV-1b for seed 44 and size 48", str(ctx.exception))
        built = self.table()
        with self.assertRaises(ValueError) as ctx:
            kv1b.command_lines("fleets", "raw/access", built=built, files="short")
        self.assertIn("unknown choice of files 'short'", str(ctx.exception))
        text = built.read_text(encoding="utf-8")
        # The table as it was before the twins: 16 fields.
        old = "\n".join(" ".join(x.split()[:16]) for x in text.splitlines()) + "\n"
        (self.tmp / "old.built").write_text(old, encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            kv1b.command_lines("fleets", "raw/access", built=self.tmp / "old.built", files="long")
        self.assertIn("does not have 19 fields", str(ctx.exception))
        # The same twin twice.
        twin = next(x for x in text.splitlines() if x.startswith("twin-M"))
        (self.tmp / "twice.built").write_text(text + twin + "\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            kv1b.command_lines("fleets", "raw/access", built=self.tmp / "twice.built", files="twin-M")
        self.assertIn("two twin-M lines of E-KV-1b have seed 42 and size 48", str(ctx.exception))

    def test_the_command_on_the_table_of_this_tree(self) -> None:
        def run(*argv: str) -> tuple[int, str, str]:
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = kv1b.main(["--fleets-dir", "fleets", "--access-log-dir", "raw/access", *argv])
            return rc, out.getvalue(), err.getvalue()

        table = {}
        for line in kv1b.BUILT.read_text(encoding="utf-8").splitlines():
            f = line.split()
            if f and not f[0].startswith("#"):
                self.assertEqual(len(f), 19, line[:80])
                table[f[9]] = f
        # The table has a twin M beside each 48-agent file, so the command needs the choice.
        rc, out, err = run()
        self.assertEqual((rc, out), (2, ""))
        self.assertIn("two fleet files of E-KV-1b for seed 42 and size 48", err)
        rc, out, err = run("--files", "twin-M")
        self.assertEqual(rc, 0, err)
        twins = self.files_of(out.splitlines())
        self.assertEqual(len(twins), 5)
        for (name, sha, block), seed in zip(twins, kv1b.SEEDS):
            row = table[name]
            self.assertEqual((row[0].split(",")[0], row[1], row[8], row[10][:16]), ("twin-M", "48", str(seed), sha))
            self.assertEqual(block, str(seed - 41))
            # The twin's name is the long file's name with the count of calls that an agent keeps.
            long_name = name[:name.rindex("m")]
            self.assertIn(long_name, table)
            self.assertNotIn("twin-M", table[long_name][0].split(","))
        rc, out, err = run("--files", "long")
        self.assertEqual(rc, 0, err)
        long = self.files_of(out.splitlines())
        self.assertEqual(len(long), 10)
        self.assertEqual({name for name, _sha, _block in long} & {name for name, _sha, _block in twins}, set())


class TestScriptRunsACommandLine(unittest.TestCase):
    """One generated call through the real script and the real argument parser of the harness, as a dry run."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="hf_w2s_")
        cls.tmp = Path(cls._tmp.name)
        # A small fleet file under a name of the table, and a table that names its hash.
        fleet = copy.deepcopy(json.loads(FLEET_PATH.read_text(encoding="utf-8")))
        cls.rows = []
        (cls.tmp / "fleets").mkdir()
        for line in kv1b.BUILT.read_text(encoding="utf-8").splitlines():
            f = line.split()
            if not f or f[0].startswith("#") or "E-KV-1b" not in f[0].split(","):
                continue
            fleet["workload_id"] = f[9]
            path = cls.tmp / "fleets" / f"{f[9]}.json"
            path.write_text(json.dumps(fleet), encoding="utf-8")
            f[10] = hashlib.sha256(path.read_bytes()).hexdigest()
            cls.rows.append(" ".join(f))
        cls.built = cls.tmp / "fleets.built"
        cls.built.write_text("\n".join(cls.rows) + "\n", encoding="utf-8")
        (cls.tmp / "patterns").write_text("", encoding="utf-8")
        cls.env = {"COPACK_LEAK_PATTERNS_FILE": str(cls.tmp / "patterns")}
        cls.line = kv1b.command_lines(str(cls.tmp / "fleets"), "raw/access", dry_run=True, built=cls.built,
                                      files="long")[0]
        cls.out = cls.script(cls.line)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    @classmethod
    def script(cls, line: str, **env: str) -> dict:
        words = shlex.split(line)
        name, _, value = words[0].partition("=")
        with tempfile.TemporaryDirectory(prefix="hf_w2r_") as d:
            return run_script_on_stubs(script_text_at(), Path(d), args=tuple(words[3:]), env={**cls.env, name: value, **env})

    def test_every_cell_passes_the_check_and_starts_nothing(self) -> None:
        out = self.out
        self.assertEqual(out["rc"], 0, out["stderr"][-600:])
        dry = parse_dry(out["stdout"])
        workload = self.rows[0].split()[9]
        self.assertEqual(sorted(dry), sorted(f"{c}_{workload}_s42" for c in kv1b.cells()))
        self.assertEqual((out["servers"], out["harness"]), ([], []), "a dry run starts no server and no fleet")
        sha = self.rows[0].split()[10][:16]
        chunks = set()
        for label, entry in dry.items():
            level = label.split(".")[0]
            self.assertEqual(entry["harness-check"], "ok", label)
            argv = entry["harness_argv"]
            self.assertEqual(argv[argv.index("--evict") + 1], level)
            self.assertEqual(argv[argv.index("--workload-sha") + 1], sha)
            self.assertEqual(argv[argv.index("--server-log") + 1], f"raw/runs/E11b/vllm_server_{label}.log")
            self.assertIn("block=1", argv, "the launch of seed 42")
            self.assertIn("COPACK_EXPERIMENT_ID=E11b", argv)
            # The server's side: the class, the level and the chunk size.
            cfg = json.loads(entry["server_argv"][entry["server_argv"].index("--kv-transfer-config") + 1])
            policy = cfg["kv_connector_extra_config"]["eviction_policy"]
            if level in STOCK:
                self.assertEqual(policy, level)
            else:
                self.assertEqual((policy, entry["server_env"]["COLOC_POLICY_MODE"]),
                                 ("VLLMPhaseAwareCachePolicy", level))
            self.assertEqual(entry["server_env"]["COPACK_ACCESS_LOG"], f"raw/access/access_{label}.jsonl")
            chunks.add(entry["server_env"]["COPACK_KV_CHUNK_BYTES"])
            self.assertIn(f"COPACK_KV_CHUNK_BYTES={CHUNK}", argv)
        self.assertEqual(chunks, {str(CHUNK)}, "one chunk size for every run of the call")

    def test_no_two_calls_name_one_file(self) -> None:
        # The two fleet sizes of seed 42, and the E-KV-1d call of seed 42 and 48 agents.
        main = kv1b.command_lines(str(self.tmp / "fleets"), "raw/access", dry_run=True, built=self.built,
                                  files="long")[:2]
        keys = kv1b.command_lines(str(self.tmp / "fleets"), "raw/access", dry_run=True, built=self.built,
                                  experiment="E-KV-1d", files="long")[:1]
        names: dict[str, list[str]] = {}
        runs = 0
        for line in main + keys:
            out = self.out if line == self.line else self.script(line)
            self.assertEqual(out["rc"], 0, out["stderr"][-400:])
            for label, entry in parse_dry(out["stdout"]).items():
                runs += 1
                files = [entry["server-log"], entry["server_env"]["COPACK_ACCESS_LOG"],
                         entry["server_env"]["COLOC_POLICY_STATS_OUT"], f"harness_{label}.log"]
                self.assertEqual(len(files), len(set(files)))
                for path in files:
                    # The bare name, as when the files of two machines are put into one folder.
                    names.setdefault(path.rsplit("/", 1)[-1], []).append(label)
        self.assertEqual(runs, 2 * len(kv1b.cells()) + len(kv1b.cells("E-KV-1d")))
        shared = {name: labels for name, labels in names.items() if len(labels) > 1}
        self.assertEqual(shared, {})
        self.assertEqual(len(names), 4 * runs)

    def test_a_twin_runs_under_names_of_its_own(self) -> None:
        # The twin M of seed 42 through the script: its runs pass the check, with the
        # twin's hash, and no file of theirs has the name of a file of the long call.
        twins = kv1b.command_lines(str(self.tmp / "fleets"), "raw/access", dry_run=True, built=self.built,
                                   files="twin-M")
        self.assertEqual(len(twins), 5)
        out = self.script(twins[0])
        self.assertEqual(out["rc"], 0, out["stderr"][-600:])
        self.assertEqual((out["servers"], out["harness"]), ([], []))
        twin, long = parse_dry(out["stdout"]), parse_dry(self.out["stdout"])
        row = next(r.split() for r in self.rows if r.startswith("twin-M") and r.split()[8] == "42")
        self.assertEqual(row[9], self.rows[0].split()[9] + "m9")
        self.assertEqual(sorted(twin), sorted(f"{c}_{row[9]}_s42" for c in kv1b.cells()))

        def names(dry: dict) -> set[str]:
            return {path.rsplit("/", 1)[-1] for label, e in dry.items() for path in (
                e["server-log"], e["server_env"]["COPACK_ACCESS_LOG"], e["server_env"]["COLOC_POLICY_STATS_OUT"],
                f"harness_{label}.log")}

        self.assertEqual(len(names(twin)), 4 * len(kv1b.cells()))
        self.assertEqual(names(twin) & names(long), set())
        for label, entry in twin.items():
            argv = entry["harness_argv"]
            self.assertEqual(entry["harness-check"], "ok", label)
            self.assertEqual(argv[argv.index("--workload-sha") + 1], row[10][:16], label)
            self.assertIn("block=1", argv)

    def test_real_run_makes_its_folder_and_starts_files_of_its_own(self) -> None:
        args = ("--cells", "ttl_hold.vft.gate.warm,lru.fcfs.gate.warm", "--fleet-file", str(FLEET_PATH),
                "--access-log-dir", "raw/access")
        tag = "fleet-example_s42"
        with tempfile.TemporaryDirectory(prefix="hf_w2f_") as d:
            work = Path(d) / "repo"
            first = run_script_on_stubs(script_text_at(), Path(d), args=args)
            self.assertEqual(first["rc"], 0, first["stderr"][-400:])
            # The script made the folder that the plugin's access log needs.
            self.assertTrue((work / "raw" / "access").is_dir())
            self.assertEqual(len(first["servers"]), 2)
            logs = [f for f in first["files"] if "vllm_server_" in f]
            self.assertEqual(logs, [f"raw/runs/DRY/vllm_server_lru.fcfs.gate.warm_{tag}.log",
                                    f"raw/runs/DRY/vllm_server_ttl_hold.vft.gate.warm_{tag}.log"])
            # What an earlier server and its plugin left behind.
            (work / logs[0]).write_text("'eviction_policy': 'lru'\n", encoding="utf-8")
            (work / "raw" / "access" / f"access_ttl_hold.vft.gate.warm_{tag}.jsonl.aux.jsonl").write_text(
                "an earlier run\n", encoding="utf-8")
            # The harness is told when each server started, in the form it reads.
            for call in first["harness"]:
                at = call["argv"][call["argv"].index("--server-started-utc") + 1]
                self.assertRegex(at, r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
                messy._utc_seconds(at)
            second = run_script_on_stubs(script_text_at(), Path(d), args=args)
            self.assertEqual(second["rc"], 0, second["stderr"][-400:])
            # The same call again in the same folder: every file of the second run has a new name.
            for call, cell in zip(second["harness"], ("ttl_hold.vft.gate.warm", "lru.fcfs.gate.warm")):
                argv = call["argv"]
                self.assertEqual(argv[argv.index("--server-log") + 1],
                                 f"raw/runs/DRY/vllm_server_{cell}_{tag}.r2.log")
                self.assertIn(f"COPACK_ACCESS_LOG=raw/access/access_{cell}_{tag}.r2.jsonl", argv)
            for server, cell in zip(second["servers"], ("ttl_hold.vft.gate.warm", "lru.fcfs.gate.warm")):
                self.assertEqual(server["env"]["COLOC_POLICY_STATS_OUT"],
                                 f"raw/runs/DRY/stats_messy_{cell}_{tag}.r2.json")
            # Nothing was appended to the first run's files, and none was deleted.
            self.assertEqual((work / logs[0]).read_text(encoding="utf-8"), "'eviction_policy': 'lru'\n")
            self.assertEqual(sorted(set(first["files"]) - set(second["files"])), [])
            removed = [a for c in second["calls"] if c["name"] in ("sudo", "rm") for a in c["argv"] if "stats_messy" in a]
            self.assertTrue(removed and all(".r2." in a for a in removed), removed)

    def test_another_fleet_file_stops_the_call_before_a_server_starts(self) -> None:
        wrong = self.line.replace("--fleet-sha " + self.rows[0].split()[10][:16], "--fleet-sha " + "0" * 16)
        self.assertNotEqual(wrong, self.line)
        out = self.script(wrong)
        self.assertNotEqual(out["rc"], 0)
        self.assertIn("but --workload-sha expects 0000000000000000", out["stderr"])
        self.assertIn("the harness refused run", out["stderr"])
        self.assertNotIn("server-argv", out["stdout"])

    def test_chunk_size_and_fleet_sha_options(self) -> None:
        cells = ("--dry-run", "--cells", "ttl_hold.vft.gate.warm,lru.fcfs.gate.warm", "--n-list", "48")
        with tempfile.TemporaryDirectory(prefix="hf_w2c_") as d:
            def run(*args: str, **env: str) -> dict:
                return run_script_on_stubs(script_text_at(), Path(d), args=cells + args, env=env)

            # No access log: no chunk size, so the server's environment is the one of before.
            plain = parse_dry(run()["stdout"])
            self.assertTrue(all("COPACK_KV_CHUNK_BYTES" not in e["server_env"] for e in plain.values()))
            # The operator's value, once for every run.
            given = parse_dry(run("--access-log-dir", "raw/a", COPACK_KV_CHUNK_BYTES="29360128")["stdout"])
            self.assertEqual({e["server_env"]["COPACK_KV_CHUNK_BYTES"] for e in given.values()}, {"29360128"})
            for bad in ("0", "abc", "1.5", "-4", " 7"):
                out = run("--access-log-dir", "raw/a", COPACK_KV_CHUNK_BYTES=bad)
                self.assertEqual(out["rc"], 2, bad)
                self.assertIn("COPACK_KV_CHUNK_BYTES must be a whole number of bytes above 0", out["stderr"])
            for args, text in (
                (("--fleet-sha", FLEET_SHA), "--fleet-sha needs --fleet-file"),
                (("--fleet-file", str(FLEET_PATH), "--fleet-sha", "xyz"), "expected 16 lower-case hex characters"),
            ):
                out = run(*args)
                self.assertEqual(out["rc"], 2, args)
                self.assertIn(text, out["stderr"])


if __name__ == "__main__":
    unittest.main()
