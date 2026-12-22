"""Test C across its parts: the run script, the lane, the fleet harness, the eviction plugin, the analysis and the
fleet tables, each with the names and values that another part reads.

Nothing here starts a GPU server, a VM or a cgroup write. The lane runs in its print mode, the harness on its stand-in
servers and stub sandboxes, and the plugin on its stand-in base. A run of the run script uses the stand-in lane of
tests/test_c8_runscript_cells.py.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_c8_runscript import CONDITIONS, oh  # noqa: E402
from test_c8_runscript_cells import Host  # noqa: E402

from analysis import c8_order as co  # noqa: E402
from benchmarks import messy_real_world_stress as harness  # noqa: E402
from copack_agents import vllm_phase_policy as plugin  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LANE = REPO / "scripts" / "run_fc_colo_pathfinder.sh"
C8_CONFIG = REPO / "analysis" / "contrasts_c8.json"
GROUPS = (48, 24)


def every_call(group: int, tier2: int = oh.C8_BIG_TIER):
    """Every call of both plans: each seed of a launch and the smoke's seed, with both corrected orders."""
    for corrected in oh.C8_CORRECTED_ORDERS:
        for seed in oh.C8_SEEDS:
            for call in oh.c8_plan(seed, corrected, group, tier2):
                yield "c8", seed, corrected, call
        for call in oh.c8_smoke_plan(oh.C8_SMOKE_SEED, corrected, group, tier2):
            yield "c8-smoke", oh.C8_SMOKE_SEED, corrected, call


class TestServersFileAndTheHarnessCheck(unittest.TestCase):
    """The run script writes a servers file for each call, and the harness checks it with the plugin's rule names."""

    def test_the_harness_takes_its_rule_names_from_the_plugin(self) -> None:
        self.assertIs(harness.PLUGIN_EVICT_MODES, plugin.VALID_MODES)
        for corrected in oh.C8_CORRECTED_ORDERS:
            for cond in oh.c8_conditions(corrected):
                self.assertIn(cond["rule"], plugin.VALID_MODES, corrected)
        self.assertIn(oh.C8_PROBE_SERVER["rule"], plugin.VALID_MODES)

    def test_every_servers_file_of_both_plans_passes_the_harness_check(self) -> None:
        checked = with_corrected = 0
        for group in GROUPS:
            for tier2 in (oh.C8_BIG_TIER, 8 * oh.GIB, 4 * oh.GIB):
                for plan, seed, corrected, call in every_call(group, tier2):
                    tag = f"oh_x_s{seed}_{call['step']}"
                    servers = oh.c8_servers(call, tag, oh.c8_lane_n(call), Path("raw/runs/E64"), "firecracker")
                    where = f"{plan} seed {seed} {corrected} {call['step']} group {group} tier {tier2}"
                    with self.subTest(where):
                        got = harness.check_c8_servers({"schema": oh.C8_SERVERS_SCHEMA, "servers": servers},
                                                       call["sessions"] if call["fleet"] else None)
                        self.assertEqual(len(got), len(servers))
                    checked += 1
                    with_corrected += any(s["rule"] == "think_as_acting" for s in servers)
        self.assertEqual(oh.C8_SERVERS_SCHEMA, harness.C8_SERVERS_SCHEMA)
        # 2 groups x 3 tiers x 2 orders x (3 launches of 8 cells + 5 smoke calls)
        self.assertEqual(checked, 2 * 3 * 2 * (3 * 8 + 5))
        self.assertGreater(with_corrected, 0)


class TestTheConstantOfTtlHold(unittest.TestCase):
    """ttl_hold's constant: the run script gives it to the lane, the lane to each server, the plugin takes it, and
    the analysis checks the stats file against its own copy."""

    def test_the_run_script_and_the_analysis_have_one_value(self) -> None:
        cfg = co.load_config(C8_CONFIG)
        self.assertEqual(float(oh.C8_HOLD_RELOAD_S_PER_BLOCK), cfg["hold_reload_s_per_block"])
        self.assertIsInstance(cfg["hold_reload_s_per_block"], float)

    def test_a_server_environment_as_the_lane_sets_it_makes_the_plugin_take_the_rule_and_the_constant(self) -> None:
        from test_policy_hold_env import start_plugin

        text = LANE.read_text(encoding="utf-8")
        start = text.index('"CUDA_VISIBLE_DEVICES=${C8_GPUS[$i]}"')
        names = re.findall(r'"(COPACK_[A-Z_]+)=', text[start:text.index("vllm serve", start)])
        for name in ("COPACK_POLICY_MODE", "COPACK_PHASE_SHM_PATH", "COPACK_POLICY_STATS_OUT",
                     "COPACK_HOLD_RELOAD_S_PER_BLOCK"):
            self.assertIn(name, names)
        with tempfile.TemporaryDirectory() as td:
            for rule in ("think_as_acting", "ttl_hold"):
                out = Path(td) / f"stats_{rule}.json"
                pol = start_plugin(td, rule, COPACK_POLICY_STATS_OUT=str(out),
                                   COPACK_HOLD_RELOAD_S_PER_BLOCK=oh.C8_HOLD_RELOAD_S_PER_BLOCK)
                self.assertEqual(pol._core.mode, rule)
                self.assertEqual(pol._core.rules.hold_reload_s_per_block, float(oh.C8_HOLD_RELOAD_S_PER_BLOCK))
                stats = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(stats["mode"], rule)
                if rule == "ttl_hold":
                    self.assertEqual(stats["hold_reload_s_per_block"], float(oh.C8_HOLD_RELOAD_S_PER_BLOCK))


def plugin_stats(td: Path, name: str, rule: str, *, stale: bool, agent: str, calls: int = 2,
                 hold: str | None = oh.C8_HOLD_RELOAD_S_PER_BLOCK) -> Path:
    """A stats file that the plugin writes on its stand-in base: `calls` eviction calls of one block each, under a
    phase table that is stale or fresh, of blocks of the session `agent` (one that the table holds or not)."""
    from benchmarks.vllm_standin import StandInChunk, StandInReq
    from copack_agents.phase_shm import PhaseMapSHM
    from test_policy_hold_env import start_plugin

    shm_path, out = td / f"{name}.shm", td / f"stats_fc_pathfinder_mock_{name}.json"
    shm = PhaseMapSHM(shm_path, create=True)
    try:
        env = {"COPACK_PHASE_SHM_PATH": str(shm_path), "COPACK_POLICY_STATS_OUT": str(out)}
        if hold is not None:
            env["COPACK_HOLD_RELOAD_S_PER_BLOCK"] = hold
        pol = start_plugin(str(td), rule, **env)
        shm.set_agent("known", "THINKING", time.monotonic())
        pol._core.stale_after_s = -1.0 if stale else 1.0e9
        for i in range(calls):
            pol.insert(b"k%d" % i, StandInChunk(i), StandInReq(agent, f"r{i}"))
            pol.evict(1, set())
    finally:
        shm.close()
    return out


def analysis_server(stats_path: Path, rule: str, index: int = 0) -> co.Server:
    """The analysis's server-cell with the stats file as the analysis loads it (an object, or nothing)."""
    stats = co.read_json(stats_path, "a test") if stats_path.is_file() else None
    return co.Server(index, 4, rule, 17179869184, 0, 48, {}, {}, {}, stats if isinstance(stats, dict) else None)


class TestTheStatsFile(unittest.TestCase):
    """A stats file that the plugin writes, as the analysis and the run script read it."""

    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.dir = Path(self.td.name)
        self.cfg = co.load_config(C8_CONFIG)

    def tearDown(self) -> None:
        self.td.cleanup()

    def test_a_stale_table_and_a_session_that_the_table_lacks_give_the_two_shares(self) -> None:
        stale = plugin_stats(self.dir, "stale", "phase_eta_v1", stale=True, agent="known", calls=3)
        unknown = plugin_stats(self.dir, "unknown", "phase_eta_v1", stale=False, agent="nobody", calls=3)
        fresh = plugin_stats(self.dir, "fresh", "phase_eta_v1", stale=False, agent="known", calls=3)
        got = {name: co.table_shares(analysis_server(p, "phase_eta_v1"))
               for name, p in (("stale", stale), ("unknown", unknown), ("fresh", fresh))}
        for name, sh in got.items():
            self.assertEqual(sh.not_read, "", name)
        self.assertEqual((got["stale"].stale, got["stale"].unknown), (100.0, 0.0))
        self.assertEqual((got["unknown"].stale, got["unknown"].unknown), (0.0, 100.0))
        self.assertEqual((got["fresh"].stale, got["fresh"].unknown), (0.0, 0.0))
        for key in co.STATS_KEYS + ("mode", "evict_calls", "evict_ns_total"):
            self.assertIn(key, json.loads(stale.read_text(encoding="utf-8")), key)

    def test_a_file_written_at_the_first_eviction_call_shows_its_count(self) -> None:
        one = plugin_stats(self.dir, "one", "phase_eta_v1", stale=True, agent="known", calls=1)
        stats = json.loads(one.read_text(encoding="utf-8"))
        self.assertEqual((stats["evictions"], stats["evicted_stale_table"]), (1, 1))
        self.assertFalse(co.table_shares(analysis_server(one, "phase_eta_v1")).zero)

    def test_the_run_script_and_the_analysis_make_the_same_cells_void(self) -> None:
        cases = []  # (what, the rule that the plugin ran, the rule that the cell names, the constant given)
        for rule in ("phase_eta_v1", "lru_logged", "ttl_hold", "think_as_acting"):
            cases.append((f"{rule} as named", rule, rule, oh.C8_HOLD_RELOAD_S_PER_BLOCK))
        cases += [("another rule", "phase_eta_v1", "ttl_hold", oh.C8_HOLD_RELOAD_S_PER_BLOCK),
                  ("another rule", "ttl_hold", "think_as_acting", oh.C8_HOLD_RELOAD_S_PER_BLOCK),
                  ("ttl_hold with the plugin's default constant", "ttl_hold", "ttl_hold", None),
                  ("ttl_hold with another constant", "ttl_hold", "ttl_hold", "1.44"),
                  ("no stats file", None, "phase_eta_v1", oh.C8_HOLD_RELOAD_S_PER_BLOCK)]
        voids = 0
        for k, (what, ran, named, hold) in enumerate(cases):
            with self.subTest(what, ran=ran, named=named):
                path = self.dir / f"stats_fc_pathfinder_mock_case{k}.json"
                if ran is not None:
                    path = plugin_stats(self.dir, f"case{k}", ran, stale=False, agent="known", hold=hold)
                server = {"server": 0, "rule": named, "stats_file": str(path)}
                by_run_script = oh.c8_other_rules([server], self.dir)
                by_analysis = co.policy_fault(analysis_server(path, named), self.cfg)
                self.assertEqual(bool(by_run_script), bool(by_analysis), (by_run_script, by_analysis))
                self.assertEqual(bool(by_run_script), ran != named or hold != oh.C8_HOLD_RELOAD_S_PER_BLOCK
                                 and named == "ttl_hold", by_run_script)
                voids += bool(by_run_script)
        self.assertEqual(voids, 5)

    def test_the_stats_reason_makes_the_call_void(self) -> None:
        why = oh.c8_void({"end_cause": "target_reached", "kv_gc_on": 0, "kv_gc_files_deleted": 0,
                          "sandbox_mode": oh.C8_SANDBOX_MODE}, 0, False, harness=True, expect_sha="",
                         other_rule=["s0 has no stats file that can be read"])
        self.assertTrue(any("s0 has no stats file that can be read" in w for w in why), why)


class TestTheTmpFileOfAStatsWrite(unittest.TestCase):
    """The plugin writes <path>.tmp and moves it into place. No reader takes the .tmp for a stats file or a KV file."""

    def test_the_run_script_reads_the_stats_file_by_its_exact_name(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td)
            good = plugin_stats(raw, "s0", "ttl_hold", stale=False, agent="known")
            other = plugin_stats(raw, "other", "lru_logged", stale=False, agent="known")
            other.rename(good.parent / (good.name + ".tmp"))  # a .tmp beside the file, with another rule
            server = {"server": 0, "rule": "ttl_hold", "stats_file": str(good)}
            self.assertEqual(oh.c8_other_rules([server], raw), [])
            good.unlink()  # only the .tmp is left
            self.assertEqual(oh.c8_other_rules([server], raw), ["s0 has no stats file that can be read"])

    def test_the_analysis_reads_the_stats_file_by_its_exact_name(self) -> None:
        self.assertEqual(co.STATS_FILE, "policy_stats_s{}.json")
        source = (REPO / "analysis" / "c8_order.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        globs = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr in ("glob", "rglob", "iterdir", "listdir", "scandir")]
        for call in globs:  # every scan of a folder takes only the two cell file names
            seg = ast.get_source_segment(source, call) or ""
            self.assertNotIn("stats", seg, seg)

    def test_no_stats_file_is_inside_a_kv_folder(self) -> None:
        self.raw_dir = oh.parse_args(["--harness", "replay", "--runtime", "mock", "--plan", "c8", "--seeds", "2001",
                                      "--corrected-order", "none"]).raw_dir
        for group in GROUPS:
            for _plan, seed, _corrected, call in every_call(group):
                # The run script's own raw folder, made absolute, as the lane sees it from the repository's root.
                raw = (REPO / self.raw_dir / "runs" / "E64").resolve()
                servers = oh.c8_servers(call, f"t{seed}", oh.c8_lane_n(call), raw, "firecracker")
                for s in servers:
                    stats = Path(s["stats_file"])
                    for k in servers:
                        self.assertNotIn(Path(k["kv_dir"]), stats.parents)
                        self.assertNotIn(Path(k["kv_dir"]), Path(str(stats) + ".tmp").parents)


class TestTheDefaultFleetsTable(unittest.TestCase):
    """Plans c8 and c8-smoke read the fleets line's own table fleets_c8.built by default."""

    def test_the_default_is_the_c_table_and_e1_keeps_its_own(self) -> None:
        for plan in ("c8", "c8-smoke"):
            args = oh.parse_args(["--harness", "replay", "--runtime", "mock", "--plan", plan, "--seeds",
                                  "2001" if plan == "c8" else "2000", "--corrected-order", "none"])
            self.assertEqual(args.fleets_table, oh.C8_FLEETS_TABLE, plan)
        for plan in ("e1", "e1-smoke", "e1-packing"):
            args = oh.parse_args(["--harness", "replay", "--runtime", "mock", "--plan", plan])
            self.assertEqual(args.fleets_table, oh.E1_FLEETS_TABLE, plan)

    def test_every_call_finds_its_one_line_in_the_tracked_table(self) -> None:
        table = oh.read_fleets_table(REPO / oh.C8_FLEETS_TABLE)
        seen = set()
        for group in GROUPS:
            for _plan, seed, corrected, call in every_call(group):
                if not call["fleet"]:
                    continue
                line = oh.fleet_of_seed(table, call["seed"], call["sessions"], experiment=call["fleet"],
                                        horizon_s=call["horizon_s"])
                self.assertEqual((line["n"], line["seed"]), (call["sessions"], seed))
                self.assertRegex(line["sha256"], r"^[0-9a-f]{64}$")
                seen.add((call["fleet"], call["sessions"], seed))
        # C8 for three seeds, the smoke's file and the busy probe's file, at 48 and at 24 sessions a server
        self.assertEqual(seen, {(e, n * g, s) for g in GROUPS for e, n, s in
                                [("C8", 8, 2001), ("C8", 8, 2002), ("C8", 8, 2003), ("C8-smoke", 8, 2000),
                                 ("C8-probe", 7, 2000)]})


class TestTheLaneTakesEachCallOfTheRunScript(unittest.TestCase):
    """Each lane call that the run script builds for a C run is one that the lane takes, and the lane starts one
    vllm serve for each GPU with no data-parallel option."""

    def calls_of(self, group: int, *plan: str) -> list[dict]:
        with tempfile.TemporaryDirectory() as tmp:
            h = Host(Path(tmp), groups=(group,))
            code, text = h.main(*plan, "--group-sessions", str(group))
            self.assertIn(code, (0, 1, 3, 4), text[-2000:])
            calls = h.calls()
            for c in calls:  # the servers file and the probe's prompts are read by the lane's checks
                c["files"] = {k: Path(v).read_text(encoding="utf-8") for k, v in c["env"].items()
                              if k in ("COPACK_C_SERVERS_FILE", "COPACK_C_PROBE", "COPACK_FLEET_FILE")}
            return calls

    def lane_print(self, call: dict, td: Path) -> subprocess.CompletedProcess:
        env = dict(call["env"])
        for key, text in call["files"].items():
            path = td / Path(env[key]).name
            path.write_text(text, encoding="utf-8")
            env[key] = str(path)
        full = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", **env, "COPACK_PRINT_ONLY": "1"}
        return subprocess.run(["bash", str(LANE), *call["args"]], cwd=td, env=full, capture_output=True, text=True,
                              timeout=120)

    def check_calls(self, calls: list[dict], group: int) -> int:
        from test_c8_lane import harness_commands, opt, server_commands

        servers_seen = 0
        for k, call in enumerate(calls):
            with tempfile.TemporaryDirectory() as tmp, self.subTest(k=k, tag=call["env"].get("COPACK_RUN_TAG")):
                out = self.lane_print(call, Path(tmp))
                self.assertEqual(out.returncode, 0, out.stderr[-1500:])
                doc = json.loads(call["files"]["COPACK_C_SERVERS_FILE"])
                serve = server_commands(out.stdout)
                self.assertEqual(len(serve), len(doc["servers"]))
                gpus = []
                for argv, s in zip(serve, doc["servers"]):
                    self.assertFalse([w for w in argv if "data-parallel" in w or w.startswith("--dp")], argv)
                    env = dict(w.split("=", 1) for w in argv if "=" in w and not w.startswith("-"))
                    gpus.append(env.get("CUDA_VISIBLE_DEVICES"))
                    self.assertEqual(env.get("COPACK_POLICY_MODE"), s["rule"])
                    self.assertEqual(opt(argv, "--port"), str(s["port"]))
                self.assertEqual(gpus, [str(s["gpu"]) for s in doc["servers"]])
                self.assertEqual(len(set(gpus)), len(gpus))
                servers_seen += len(serve)
                runs = harness_commands(out.stdout)
                if call["env"].get("COPACK_C_PROBE_ONLY") == "1":
                    self.assertEqual(runs, [])
                else:
                    self.assertTrue(runs)
                    self.assertEqual(opt(runs[-1], "--c8-servers"), str(Path(tmp) / Path(
                        call["env"]["COPACK_C_SERVERS_FILE"]).name))
                    self.assertEqual(sum(s["sessions"] for s in doc["servers"]), int(call["args"][1]))
        return servers_seen

    def test_a_launch_and_the_smoke_at_48_and_24_sessions_a_server(self) -> None:
        for group in GROUPS:
            launch = self.calls_of(group, "--plan", "c8", "--seeds", "2001", "--corrected-order", "think_as_acting")
            smoke = self.calls_of(group, "--plan", "c8-smoke", "--corrected-order", "none")
            self.assertEqual((len(launch), len(smoke)), (8, 5))
            self.assertEqual(self.check_calls(launch, group), 64)
            self.assertEqual(self.check_calls(smoke, group), 8 + 8 + 1 + 1 + 8)


HARNESS_HORIZON_MS = 3000.0  # the horizon of the small fleet files of the harness run below


BLOCK_TOKENS = 16  # the block of the analysis's could; the config's block_tokens (a test below holds the two together)
OPEN_LLM_MS, OPEN_TTFT_MS = 30000.0, 60.0  # a call that a stand-in answers with a first token and then nothing


def small_fleets(td: Path, group: int, seeds: tuple[int, ...] = (2001,)) -> Path:
    """Fleet files that the harness can replay in a few seconds, in a table of the run script's form. Each line
    keeps C's horizon of 1,200 s, so the run script finds it; the file itself ends at HARNESS_HORIZON_MS.

    Each call's cached_tokens is a whole number of blocks. The harness makes the call's prefix from it, so the
    analysis's could of the call is that count, and a server that reports at most that count has got at most could.
    """
    import hashlib

    from fleet_llm_standin_support import make_fleet

    fleets = td / "fleets"
    fleets.mkdir(exist_ok=True)
    lines = []
    for exp, n, seed in [("C8", 8 * group, s) for s in seeds] + [("C8-smoke", 8 * group, 2000),
                                                                ("C8-probe", 7 * group, 2000)]:
        wid = f"{exp.lower()}-n{n}-s{seed}"
        # Four calls a session: one call of a server that is open at the horizon is then a small share of the
        # server's prompt characters, also at 24 sessions a server. The stand-in counts a call on /metrics at the
        # call's end, so an open call's prompt is in the harness's characters and not in the server's counter.
        fleet = make_fleet(n, calls=4, seed=seed, llm_ms=(20.0, 60.0), arrival_span_ms=300.0)
        fleet["id"] = wid
        fleet["scaling"]["horizon_ms"] = HARNESS_HORIZON_MS
        for agent in fleet["agents"]:
            for call in agent["calls"]:
                call["cached_tokens"] = call["cached_tokens"] // BLOCK_TOKENS * BLOCK_TOKENS
        data = json.dumps(fleet).encode()
        (fleets / f"{wid}.json").write_bytes(data)
        lines.append(f"{exp} {n} x x x {oh.C8_HORIZON_S:g} x x {seed} {wid} {hashlib.sha256(data).hexdigest()}")
    table = td / "fleets_c8_small.built"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def standin_fleet(fleet: dict, server: dict, first: int) -> dict:
    """The fleet file of one stand-in server: what that server answers. The harness reads the whole file.

    The server reports a made-up share of each call's cached_tokens, by its condition: condition k reports
    (16 - k) sixteenths (a server with no condition, all of it). So got is at most could on every server, and two
    conditions of a contrast have other miss shares. The last call of the server's first session gets a first token
    and no end before the horizon, whatever time the whole file gives it: that call is open with a token.
    """
    import copy

    mine = copy.deepcopy(fleet)
    keep = 16 - (server["condition"] or 0)
    for agent in mine["agents"]:
        for call in agent["calls"]:
            call["cached_tokens"] = call["cached_tokens"] * keep // 16
    if server["sessions"]:
        mine["agents"][first]["calls"][-1].update(llm_ms=OPEN_LLM_MS, llm_ttft_ms=OPEN_TTFT_MS)
    return mine


class HarnessLane:
    """The stand-in lane of the run script's tests for the lane's own files (stats, times, memory, probe rows),
    and the real fleet harness for its files: its row, commands.csv, parks.jsonl, calls.csv, servers.csv and
    metrics.csv, in the harness's own form. The harness runs on eight stand-in servers and the stub sandboxes.
    Each stand-in server answers from its own copy of the fleet file (standin_fleet).

    Two values of the row come from parts that the stand-ins replace, and are set to what those parts give. The
    row's sandbox_mode is the VM runtime's value, which the stub sandboxes do not give: it is the overlay's mode, the
    one value that the VM runtime gives for that overlay. The row's server is the name that the server gives: the
    stand-in gives llm_standin, and a vLLM server gives vllm.
    """

    C8_ARGS = ["--mode", "delta", "--evict", "per_server", "--sched", "fcfs", "--no-io-gate", "--admit-order", "fifo",
               "--kv-gc", "off", "--wake-limit-s", "30"]

    def __init__(self, host: Host) -> None:
        import harness_fleet_stubs  # noqa: F401  (the stubs that run_main installs)
        from fleet_llm_standin_support import fresh_harness

        self.host = host
        self.harness = fresh_harness()
        self.calls = 0
        self.runs: list[dict] = []
        host.scenario(_n={"row": False})  # every tag has "_n": the stand-in lane writes no harness file

    def run_harness(self, env: dict, td: Path) -> dict:
        import csv

        import harness_fleet_stubs as stubs
        from fleet_llm_standin_support import REAL_NAMES, Server

        doc = json.loads(Path(env["COPACK_C_SERVERS_FILE"]).read_text(encoding="utf-8"))
        fleet = Path(env["COPACK_FLEET_FILE"])
        whole = json.loads(fleet.read_text(encoding="utf-8"))
        standins, first = [], 0
        for s in doc["servers"]:
            own = td / f"fleet_s{s['server']}.json"
            own.write_text(json.dumps(standin_fleet(whole, s, first)), encoding="utf-8")
            first += s["sessions"]
            standins.append(Server(own, td / f"standin_s{s['server']}.jsonl",
                                   extra=("--cached-tokens", "--metrics-counters")))
        try:
            for s, st in zip(doc["servers"], standins):
                i = s["server"]
                s.update(port=st.port, base_url=st.url, kv_dir=str(td / "kv" / f"s{i}"),
                         phase_shm=str(td / "shm" / f"t{i}.shm"), server_log=str(td / "logs" / f"s{i}.log"))
            (td / "shm").mkdir(parents=True, exist_ok=True)
            servers = td / "c8_servers.json"
            servers.write_text(json.dumps(doc), encoding="utf-8")
            out_csv = (self.host.results / env["COPACK_EXPERIMENT_ID"]
                       / f"fleet_fc_lane_mock_{env['COPACK_RUN_TAG']}.csv")
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            real = {name: getattr(self.harness, name) for name in REAL_NAMES}

            def setup(_rec) -> None:
                for name in REAL_NAMES:
                    setattr(self.harness, name, real[name])
                from copack_agents.phase_shm import PhaseMapSHM
                self.harness.PhaseMapSHM = PhaseMapSHM

            try:
                # The lane gives the harness the run's planned id, and a planned id needs a file of leak patterns.
                patterns = td / "leak-patterns.txt"
                patterns.write_text("a-name-that-no-file-holds\n", encoding="utf-8")
                result = stubs.run_main(self.harness, td, self.C8_ARGS + [
                    "--fleet-file", str(fleet), "--c8-servers", str(servers), "--base-url", standins[0].url,
                    "--out-csv", str(out_csv), "--seed", env["COPACK_SEED"]], setup=setup,
                    env={"COPACK_EXPERIMENT_ID": env["COPACK_EXPERIMENT_ID"], "COPACK_LEAK_PATTERNS_FILE": str(patterns),
                         "PYTHONHASHSEED": "0",  # the lane exports PYTHONHASHSEED=0 for its harness
                         # The row's host is this host, as on a real launch; the stubs' fake host would drop the row.
                         "COPACK_PROVENANCE_FAKE": None})  # the lane's default host class is "unknown"
            finally:
                for name in REAL_NAMES:
                    setattr(self.harness, name, real[name])
        finally:
            for st in standins:
                st.stop()
        with out_csv.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            head, rows = reader.fieldnames, list(reader)
        overlay = json.loads(Path(env["COPACK_FC_CONFIG"]).read_text(encoding="utf-8"))
        for r in rows:
            r["sandbox_mode"] = overlay["sandbox_mode"]
            if r.get("server") == "llm_standin":  # the stand-in names itself; a vLLM server gives "vllm"
                r["server"] = "vllm"
        if "sandbox_mode" not in head:  # the VM runtime's columns come with its row; the stubs give none
            head = [*head, "sandbox_mode"]
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=head)
            w.writeheader()
            w.writerows(rows)
        return result

    def start_lane(self, run, env: dict, agents: int, limit_s: float):
        code, cut = self.real_start(run, env, agents, limit_s)
        if code == 0 and env.get("COPACK_C_PROBE_ONLY") != "1" and env.get("COPACK_FLEET_FILE"):
            self.calls += 1
            td = self.host.td / "harness" / f"call{self.calls}"
            td.mkdir(parents=True)
            result = self.run_harness(env, td)
            self.runs.append({"tag": env["COPACK_RUN_TAG"], "rc": result["rc"], "error": result["error"],
                              "stderr": result["stderr"][-1500:]})
        return code, cut

    def main(self, *more: str) -> tuple[int, str]:
        from unittest import mock

        self.real_start = oh.C8Run.start_lane
        lane = self

        def start_lane(run, env, agents, limit_s):
            return lane.start_lane(run, env, agents, limit_s)

        with mock.patch.object(oh.C8Run, "start_lane", start_lane):
            return self.host.main(*more)


def run_reader(module: str, runs: Path, out: Path, *more: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", "-m", module, "--runs", str(runs), "--out", str(out), *more],
                          cwd=REPO, capture_output=True, text=True, timeout=300)


class TestTheReadersOnFoldersOfTheRunScriptWithTheHarnessFiles(unittest.TestCase):
    """The smoke's report and the launch's build run on cell folders that the run script wrote from a run of the
    real harness. On the stand-in lane's own harness files, which are not in the harness's form, both stop."""

    def run_plan(self, group: int, *plan: str, seeds: tuple[int, ...] = (2001,)) -> tuple[Path, Host, HarnessLane, int, str]:
        """One call of the run script for the smoke, or one for each seed of a launch, into one results folder."""
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        h = Host(tmp, groups=(group,))
        h.table = small_fleets(tmp, group, seeds)
        lane = HarnessLane(h)
        code, text = 0, ""
        self.runs_root = tmp / "runs"  # the folder that a reader gets: each call of the run script has its own below
        for seed in seeds if plan[1] == "c8" else (None,):
            more = () if seed is None else ("--seeds", str(seed))
            h.results = self.runs_root / ("smoke" if seed is None else f"launch-{seed}")
            one, out = lane.main(*plan, *more, "--group-sessions", str(group))
            code, text = max(code, one), text + out
        return tmp, h, lane, code, text

    def check_cells(self, lane: HarnessLane) -> list[dict]:
        import csv

        found = [(p.parent, json.loads(p.read_text(encoding="utf-8")))
                 for p in sorted(self.runs_root.rglob(oh.C8_CELL_FILE))]
        self.assertEqual(sorted(self.runs_root.rglob(oh.C8_CELL_VOID_FILE)), [])
        self.assertTrue(lane.runs)
        for r in lane.runs:
            self.assertIsNone(r["error"], r)
        harness_cells = [m for _folder, m in found if m["kind"] in ("cell", "smoke_full")]
        for folder, meta in found:
            if meta["kind"] not in ("cell", "smoke_full"):
                continue
            self.assertEqual((meta["void"], meta["void_because"]), (0, ""), meta["run_tag"])
            self.assertEqual(folder.name, meta["run_tag"])
            for key in ("calls", "servers", "metrics"):
                with (folder / meta["files"][key]).open(encoding="utf-8") as f:
                    head = f.readline().strip().split(",")
                want = {"calls": harness.C8_CALL_COLUMNS, "servers": harness.C8_SERVER_COLUMNS,
                        "metrics": harness.C8_METRICS_COLUMNS}[key]
                self.assertEqual(head, list(want), key)
            # Each server's stats file is in the cell's folder under the name that the analysis reads.
            for s in meta["servers"]:
                self.assertTrue((folder / co.STATS_FILE.format(s["server"])).is_file(), (meta["run_tag"], s["server"]))
            # The harness wrote the states that the analysis takes, and the run has a call open with a token: the
            # last call of each server's first session.
            with (folder / meta["files"]["calls"]).open(newline="", encoding="utf-8") as f:
                states = [r["state"] for r in csv.DictReader(f)]
            self.assertLessEqual(set(states), set(co.STATES), meta["run_tag"])
            self.assertEqual(states.count("open_token"), sum(1 for s in meta["servers"] if s["sessions"]),
                             meta["run_tag"])
            self.assertEqual(set(states), {"answered", "open_token"}, meta["run_tag"])
        return harness_cells

    def test_the_harness_and_the_analysis_have_one_set_of_states_and_sample_columns(self) -> None:
        self.assertEqual(harness.C8_STATES, co.STATES)
        self.assertLessEqual(set(co.SAMPLE_METRICS), set(harness.C8_METRICS_COLUMNS))
        self.assertEqual(co.load_config(C8_CONFIG)["block_tokens"], BLOCK_TOKENS)

    def failing_lines_on_the_stand_ins(self, corrected: str, group: int) -> set[str]:
        """The stop lines of the smoke's report that fail on this file's stand-ins, each for a value that the
        stand-in lane does not write: its stats files have no count evicted_unknown (the two share lines of every
        server whose rule reads the phase table), its host has no KV folder to measure (the empty-folder line of
        every server with no file tier, and the disk line), and its probe gives every step one time (the ratio)."""
        full = next(c for c in oh.c8_smoke_plan(oh.C8_SMOKE_SEED, corrected, group) if c["kind"] == "smoke_full")
        out = {"disk cell", "probe_ratio cell"}
        for s in full["servers"]:
            if s["rule"] != co.NO_TABLE_RULE:
                out |= {f"stale_share s{s['server']}", f"unknown_share s{s['server']}"}
            if not s["file_tier"]:
                out.add(f"empty_folders s{s['server']}")
        return out

    def test_the_smoke_report_at_48_and_24_sessions_a_server(self) -> None:
        for group in GROUPS:
            with self.subTest(group=group):
                tmp, h, lane, code, text = self.run_plan(group, "--plan", "c8-smoke", "--corrected-order",
                                                         "think_as_acting")
                self.assertIn(code, (0, 4), text[-3000:])
                self.assertEqual(len(lane.runs), 2)  # the full cell and the busy probe run the harness
                self.assertEqual(len(self.check_cells(lane)), 1)
                out = run_reader("analysis.c8_smoke", self.runs_root, tmp / "report")
                self.assertNotIn("STOPPED", out.stderr)
                report = (tmp / "report" / "c8_smoke_report.txt").read_text(encoding="utf-8")
                self.assertEqual(out.stdout, report)
                lines = report.splitlines()
                # The lines that fail are those of the stand-in lane, and no other: a line that the harness's files
                # or a server's stats file would fail is not among them.
                fails = {ln.split(":")[0] for ln in lines if ln.endswith(": fails")}
                want = self.failing_lines_on_the_stand_ins("think_as_acting", group)
                self.assertEqual(fails - {"smoke cell"}, want, report)
                self.assertEqual(lines[-1].split(":")[0], "smoke cell")
                self.assertIn(f"{len(want)} stop lines fail", lines[-1])
                self.assertEqual(out.returncode, 1)
                # Every server ran its rule, by its stats file in the cell's folder, and the corrected order loads.
                policy = [ln for ln in lines if ln.startswith("policy s")]
                self.assertEqual(len(policy), 7, report)  # the full cell's servers but the corrected order's
                self.assertTrue(all(ln.endswith(": holds") for ln in policy), policy)
                self.assertEqual([ln for ln in lines if ln.startswith("corrected_order s")],
                                 ["corrected_order s5: loads"])
                # The harness's files hold what the report reads: each of these lines is there for all eight
                # servers of the full cell, and holds.
                for key in ("got_le_could", "r", "measure_sum", "measure_gap", "counters_grew", "metrics_present",
                            "lost_sessions", "token_unit"):
                    got = [ln for ln in lines if ln.startswith(f"{key} s")]
                    self.assertEqual(len(got), 8, key)
                    self.assertTrue(all(ln.endswith(": holds") for ln in got), got)

    def test_the_launch_build_at_48_and_24_sessions_a_server(self) -> None:
        # Two launches at 48 sessions a server give 16 pairs for each contrast, so the tested contrasts have a
        # verdict. One launch at 24 gives 8, below the least count of pairs in a test.
        for group, seeds in ((48, (2001, 2002)), (24, (2001,))):
            with self.subTest(group=group):
                tmp, h, lane, code, text = self.run_plan(group, "--plan", "c8", "--corrected-order", "think_as_acting",
                                                         seeds=seeds)
                self.assertEqual(code, 0, text[-3000:])
                self.assertEqual(len(lane.runs), 8 * len(seeds))
                self.assertEqual(len(self.check_cells(lane)), 8 * len(seeds))
                out = run_reader("analysis.c8_order", self.runs_root, tmp / "build")
                cfg = json.loads(C8_CONFIG.read_text(encoding="utf-8"))
                with_prediction = all(str(group) in (c.get("predictions") or {})
                                      for c in cfg["order"]["contrasts"] if c["tested"])
                if not with_prediction:
                    # The config has a prediction for each count of sessions only once it was fixed before the
                    # smoke of that count. Without it the build reads every cell and stops at the verdict.
                    self.assertEqual(out.returncode, 2, out.stderr[-2000:])
                    self.assertIn(f"ran {group} sessions for each server", out.stderr)
                    for c in cfg["order"]["contrasts"]:
                        if c["tested"]:
                            c["predictions"][str(group)] = c["predictions"]["48"]
                    own = tmp / "contrasts_c8.json"
                    own.write_text(json.dumps(cfg), encoding="utf-8")
                    out = run_reader("analysis.c8_order", self.runs_root, tmp / "build", "--config", str(own))
                self.assertEqual(out.returncode, 0, out.stderr[-2000:])
                report = (tmp / "build" / "c8_report.txt").read_text(encoding="utf-8")
                lines = report.splitlines()
                pairs = 8 * len(seeds)
                self.assertIn(f"Cells read: {pairs}; void cell files: 0.", lines[0])
                self.assertIn("Cells that are void: 0.", lines)
                for seed in seeds:
                    self.assertIn(f"  launch {seed}: 8 cells read, 0 void files", lines)
                # No pair is void: every server-cell has its stats file with its rule, calls in the analysis's
                # states, and got at most could. The stand-ins' made-up shares give every pair a ratio.
                self.assertEqual([ln for ln in lines if ": void: " in ln], [], report)
                valid = [ln for ln in lines if ln.startswith("  valid pairs ")]
                contrasts = [c for c in cfg["order"]["contrasts"]
                             if c.get("corrected_order") in (None, "think_as_acting")]
                self.assertEqual(len(valid), len(contrasts), report)
                for ln in valid:
                    self.assertTrue(ln.startswith(f"  valid pairs {pairs} of {pairs}; median ratio "), ln)
                    self.assertNotIn("median ratio none", ln)
                verdicts = [ln.rsplit("verdict: ", 1)[1] for ln in lines if "verdict: " in ln]
                tested = [c for c in contrasts if c["tested"]]
                self.assertEqual(len(verdicts), len(tested), report)
                if pairs >= cfg["order"]["least_pairs"]:
                    self.assertNotIn("not tested", verdicts, report)
                else:
                    self.assertEqual(set(verdicts), {"not tested"}, report)

    def test_on_the_stand_in_lanes_own_harness_files_both_stop(self) -> None:
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        h = Host(tmp)
        code, text = h.main("--plan", "c8", "--seeds", "2001", "--corrected-order", "none")
        self.assertEqual(code, 0, text[-2000:])
        out = run_reader("analysis.c8_order", h.results / "E64", tmp / "build")
        self.assertEqual(out.returncode, 2)
        self.assertIn("STOPPED", out.stderr)
        self.assertIn("servers.csv", out.stderr)


class TestTheMainBuildBesideARunOfTestC(unittest.TestCase):
    """A run of test C under results/runs/ beside the main build's results. The loader reads each harness row once,
    from the experiment's folder, and no file of a cell folder. The build stops E64 and E64s alone, since its config
    names neither, and every other output is the one that it writes with no run of test C."""

    OUTPUTS = 12

    @classmethod
    def setUpClass(cls) -> None:
        cls.td = tempfile.TemporaryDirectory()
        tmp = Path(cls.td.name)
        res = tmp / "res"
        res.mkdir()
        for entry in (REPO / "results").iterdir():  # the tracked results, linked; the runs folder is the C run's
            (res / entry.name).symlink_to(entry)
        cls.res, cls.tags = res, {}
        for plan in (("--plan", "c8", "--seeds", "2001", "--corrected-order", "think_as_acting"),
                     ("--plan", "c8-smoke", "--corrected-order", "none")):
            run = tmp / plan[1]
            run.mkdir()
            h = Host(run, groups=(24,))
            h.table = small_fleets(run, 24)
            h.results = res / "runs"
            lane = HarnessLane(h)
            # One cell of the launch is void: its lane call ends with exit code 1 and runs no harness.
            h.scenario(_c8_03_={"row": False, "exit": 1}, _n={"row": False})
            code, text = lane.main(*plan, "--group-sessions", "24")
            cls.tags[plan[1]] = (code, text, h.cells("E64" if plan[1] == "c8" else "E64s"), lane.runs)
        cls.ids = REPO / "plan" / "experiment-ids.csv"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.td.cleanup()

    def build(self, results: Path, out: Path) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-B", "-m", "analysis", "--results", str(results), "--out", str(out),
                               "--config", "analysis/contrasts.json", "--experiment-ids", str(self.ids)],
                              cwd=REPO, capture_output=True, text=True, timeout=600)

    def test_the_runs_wrote_a_void_cell_and_harness_rows(self) -> None:
        code, text, cells, runs = self.tags["c8"]
        self.assertEqual(code, 4, text[-2000:])  # a launch with a void cell ends with exit code 4
        self.assertIn("ended with 1 void call(s): 03", text)
        self.assertEqual(sorted(m["void"] for m in cells.values()), [0] * 7 + [1])
        self.assertEqual(len(runs), 7)
        code, text, cells, runs = self.tags["c8-smoke"]
        self.assertEqual(len(runs), 2)

    def test_the_ids_of_test_c_are_in_the_plans_table(self) -> None:
        from analysis import loaders

        table = loaders.read_experiment_ids(self.ids)
        self.assertEqual(table.get("E64"), "E-ORDER-1")
        self.assertEqual(table.get("E64s"), "E-ORDER-1s")
        self.assertEqual(set(oh.C8_EXPERIMENT_IDS.values()), {"E64", "E64s"})

    def test_the_main_build_reads_each_harness_row_once_from_the_experiments_folder(self) -> None:
        from analysis import loaders

        ids = loaders.read_experiment_ids(self.ids)
        # The harness rows of one launch differ in the run id alone: they have one row key (experiment, cell, block,
        # seed, trace seed). A load that keeps no twin stops the launch's folder on the second row.
        plain = loaders.load_new(self.res, experiment_ids=ids, keep_going=True)
        print(f"\nthe loader's stops with no twin kept: {plain.stopped}", file=sys.stderr)
        self.assertEqual(sorted(plain.stopped), ["E64"])
        self.assertIn("DuplicateRowError: two rows have the same experiment, cell, block, seed and trace seed",
                      plain.stopped["E64"])
        # The main build keeps twins, as below: then no file of a run of test C stops the load.
        new = loaders.load_new(self.res, experiment_ids=ids, keep_going=True, keep_twins=True)
        print(f"the loader's stops as the main build loads: {new.stopped}", file=sys.stderr)
        self.assertEqual(new.stopped, {})
        launch = [c for (e, _k), c in new.cells.items() if e == "E64"]
        self.assertEqual(len(launch), 1)
        self.assertEqual(len(launch[0].runs) + sum(len(t) for t in launch[0].twins.values()), 7)
        cell_files = [p for p in (self.res / "runs").rglob("*") if p.suffix in (".csv", ".jsonl")
                      and ((p.parent / oh.C8_CELL_FILE).is_file() or (p.parent / oh.C8_CELL_VOID_FILE).is_file())]
        self.assertTrue(cell_files)
        read = {str(r["_file"]) for c in new.cells.values() for r in c.runs.values()}
        self.assertFalse([p for p in cell_files if any(str(p).endswith(f) for f in read)])
        files: dict[str, set] = {}
        every_row = []
        for (exp, _key), cell in new.cells.items():
            for row in [*cell.runs.values(), *(r for t in cell.twins.values() for r in t)]:
                every_row.append((exp, row["_file"], row["run_id"]))
                files.setdefault(exp, set()).add(row["_file"])
        c_rows = [r for r in every_row if r[0] in ("E64", "E64s")]
        self.assertEqual(len(c_rows), len({r[2] for r in c_rows}))  # each harness row once
        print(f"\ndropped: {new.dropped}; notes of test C: {[n for n in new.notes if 'E64' in n]}", file=sys.stderr)
        for exp in ("E64", "E64s"):
            for rel in files.get(exp, set()):
                self.assertEqual(Path(rel).parent.name, exp, rel)  # never a file of a cell folder
                self.assertTrue(Path(rel).name.startswith("fleet_fc_lane_"), rel)
        harness_rows = {exp: len(files.get(exp, ())) for exp in ("E64", "E64s")}
        self.assertEqual(harness_rows, {"E64": 7, "E64s": 2})
        cells = {exp: sum(1 for (e, _k) in new.cells if e == exp) for exp in ("E64", "E64s")}
        print(f"\nthe main build's cells of test C: {cells}; harness rows read: {harness_rows}", file=sys.stderr)

    def test_the_main_builds_outputs_are_those_without_a_run_of_test_c(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            alone, beside = Path(td) / "alone", Path(td) / "beside"
            a = self.build(REPO / "results", alone)
            b = self.build(self.res, beside)
            self.assertEqual(a.returncode, 0, a.stderr[-2000:])
            # The main build's config names neither id of test C, so it stops both experiments, and only them, with
            # one reason, and ends with exit code 2. A run of test C is read from its own folder by its own two
            # readers.
            self.assertEqual(b.returncode, 2, (b.stdout + b.stderr)[-3000:])
            report = (beside / "build_report.txt").read_text(encoding="utf-8")
            lines = report.splitlines()
            self.assertIn("STOPPED experiments (no number of them is built, and the others are):", lines)
            first = lines.index("STOPPED experiments (no number of them is built, and the others are):") + 1
            stops = []
            for ln in lines[first:]:
                if not ln.startswith("- "):
                    break
                stops.append(ln)
            print(f"\nthe main build's stops beside a run of test C: {stops}", file=sys.stderr)
            self.assertEqual([ln.split(":")[0] for ln in stops], ["- E64", "- E64s"])
            for ln in stops:
                self.assertIn("ConfigError", ln)
            got = sorted(p.relative_to(beside).as_posix() for p in beside.rglob("*") if p.is_file())
            want = sorted(p.relative_to(alone).as_posix() for p in alone.rglob("*") if p.is_file())
            self.assertEqual(got, want)
            self.assertEqual(len(want), self.OUTPUTS)
            differ = [n for n in want if (alone / n).read_bytes() != (beside / n).read_bytes()]
            print(f"\nthe main build's outputs: {len(want)}; that differ with a run of test C beside: {differ}",
                  file=sys.stderr)
            # The report names the two stops; the numbers, tables and figures are those of the build alone.
            self.assertEqual(differ, ["build_report.txt"])


if __name__ == "__main__":
    unittest.main()
