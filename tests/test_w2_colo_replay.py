"""The one-host run on the replay: one switch picks the harness, and the lane starts the fleet harness.

No test starts a VM, a server or a cgroup write. The lane script runs in its
dry run only. The one-host script runs with the stand-in lane of
test_w2_colo.py. One test replays a small fleet in the fleet harness's mock
runtime, to read the columns of a real row.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from fleet_vm_support import run_fleet, small_fleet
from test_harness_fc_support import env, short_tmpdir
from test_w2_colo import L4_KV, PATHFINDER, REPO, Host, TestDryRun, block, code_of, oh, run_bash, tree

GIB = 1024 ** 3
PLANNED = 96  # 48 agents with 2 calls each
TOOL_AGENTS = 40  # 8 of the 48 agents have no tool


def make_fleets(td: Path, seeds=(42, 43, 44, 45, 46), horizon_s: int = 600, twins=(),
                first_calls=()) -> tuple[Path, Path]:
    """A folder of small fleet files and a table with their lines, in the form of fleets.built.

    `twins` names more horizons: each gives a twin of every file, with another id and other bytes.
    `first_calls` names cuts by calls: each gives a twin with the long file's horizon and `m<cut>` in its id.
    """
    folder = td / "fleets"
    folder.mkdir()
    lines = ["# experiments n idle_factor window_start window_s horizon_s context fit seed workload_id sha256 calls"]
    names = [(s, h, f"ghcp-n48-s{s}-0601T1400w120f60h{h}") for s in seeds for h in (horizon_s, *twins)]
    names += [(s, horizon_s, f"ghcp-n48-s{s}-0601T1400w120f60h{horizon_s}m{m}") for s in seeds for m in first_calls]
    for seed, horizon_s, name in names:
        # As in the real files: some agents have no tool, so they start no sandbox and are not verified.
        fleet = {"schema": "copack-fleet/1", "workload_id": name, "seed": seed,
                 "agents": [{"agent_id": f"dev_{i:04d}", "calls": [{"tool": {"op": "analyze"} if i < TOOL_AGENTS else None},
                                                                  {"tool": None}],
                             "end": {"tool": None}} for i in range(48)]}
        text = json.dumps(fleet)
        (folder / f"{name}.json").write_text(text, encoding="utf-8")
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        lines.append(f"E-KV-1b,E-COLO-1 48 60 2026-06-01T14:00:00Z 120 {horizon_s} 28672 no {seed} {name} {sha} 96")
        lines.append(f"E-WL-3b 48 10 2026-06-01T14:00:00Z 120 {horizon_s} 28672 no {seed} other-{seed} {sha} 96")
    table = td / "fleets.built"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder, table


def replay(host: Host, td: Path, *more: str, **env: str) -> tuple[int, str]:
    folder, table = (td / "fleets", td / "fleets.built") if (td / "fleets").exists() else make_fleets(td)
    return host.main("--harness", "replay", "--fleet-dir", str(folder), "--fleets-table", str(table), *more, **env)


def runs_env(host: Host) -> dict[str, dict]:
    return {c["env"]["COPACK_RUN_TAG"].split("_", 2)[2]: c["env"] for c in host.calls()
            if c["env"].get("COPACK_CHECKS_ONLY") != "1"}


def lane_dry(td: Path, *args: str, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(PATHFINDER), *args], cwd=td, capture_output=True, text=True, check=False,
                          env={**os.environ, "COPACK_PRINT_ONLY": "1", "COPACK_RUN_TAG": "t", **env})


class TestSwitch(unittest.TestCase):
    """Outcomes 1 and 4: one switch picks the harness, and the real-agent harness stays as it was."""

    def test_the_lane_starts_the_fleet_harness_only_behind_the_switch(self) -> None:
        with short_tmpdir() as td:
            real = lane_dry(td, "mock", "2,6")
            self.assertEqual(real.returncode, 0, real.stderr)
            # The default is the real-agent harness, and naming it changes nothing.
            self.assertEqual(lane_dry(td, "mock", "2,6", COPACK_HARNESS="real").stdout, real.stdout)
            self.assertIn("-m benchmarks.real_agent_stress", real.stdout)
            self.assertNotIn("messy_real_world_stress", real.stdout)
            self.assertNotIn("fleet-preflight", real.stdout)
            self.assertIn("--turns 3 --sandbox-ram-mb 3072 --target-rss-mb 140 --idle-s 1.5", real.stdout)
            self.assertIn("--mode coloc_v24 --no-active-gate --salt-scope agent --sandbox-runtime mock", real.stdout)
            self.assertIn("--n-list 2\\,6 --preflight", real.stdout)
            self.assertIn("fc_pathfinder_check", real.stdout)
            self.assertIn("real_agent_fc_pathfinder_mock_t.csv", real.stdout)

            fleet = lane_dry(td, "firecracker", "48", COPACK_HARNESS="replay", COPACK_FLEET_FILE="/fleets/f.json",
                             COPACK_SB_CAP_MB="1800", COPACK_EVICT="lru", COPACK_SCHED="fcfs", COPACK_IO_GATE="0",
                             COPACK_SEED="43", COPACK_KV_CACHE_MEMORY=str(L4_KV))
            self.assertEqual(fleet.returncode, 0, fleet.stderr)
            text = fleet.stdout
            self.assertNotIn("real_agent_stress", text)
            self.assertNotIn("fc_pathfinder_check", text)  # the one-host script judges a replay
            record = f"{td}/raw/runs/DRY/run-record_t.txt"
            command = ("-u -m benchmarks.messy_real_world_stress --model Qwen/Qwen2.5-Coder-7B-Instruct --mode delta "
                       "--salt-scope agent --sandbox-runtime firecracker --seed 43 --evict lru --sched fcfs "
                       "--no-io-gate --admit-order none --sandbox-ram-mb 1800 --work-dir /mnt/nvme/coloc_messy_stress "
                       f"--run-record {record} "
                       "--out-csv results/runs/DRY/fleet_fc_lane_firecracker_t.csv --fleet-file /fleets/f.json")
            # The same checks before anything starts: the fleet harness's own option, as for the real-agent harness.
            self.assertIn("DRY checks of part 1, in order: /dev/kvm and the files of the firecracker runtime", text)
            self.assertEqual(text.count(command + " --n-list 48 --preflight"), 1)
            # The fleet: the same command, with this run's server log and the time of the server's start.
            self.assertEqual(text.count(f"{command} --server-log {td}/raw/runs/DRY/vllm_fc_pathfinder_t_n48.log "
                                        "--server-started-utc "), 1)
            self.assertEqual(text.count(" --n-list 48\n"), 1)
            # The clean-up after the fleet takes the record that the fleet harness wrote.
            self.assertIn(f"-m benchmarks.fc_host_guard cleanup --record {record} --parent copack_colo --work-root "
                          "/mnt/nvme/coloc_messy_stress", text)
            # The server and the cgroup writes are the lane's, as for the real-agent harness.
            self.assertIn(f"--kv-cache-memory={L4_KV} --scheduling-policy fcfs", text)
            self.assertEqual(text.count("DRY cgroup write: "), 3)
            self.assertIn("--work-root /mnt/nvme/coloc_messy_stress", text)
            on = lane_dry(td, "mock", "8", COPACK_HARNESS="replay").stdout
            self.assertIn("--sched vft --io-gate --admit-order none", on)
            self.assertNotIn("--fleet-file", on)  # the ladder: the fleet harness makes the fleet itself
            for env in ({"COPACK_HARNESS": "fleet"}, {"COPACK_IO_GATE": "0"}, {"COPACK_FLEET_FILE": "/f.json"},
                        {"COPACK_HARNESS": "replay", "COPACK_IO_GATE": "off"}):
                res = lane_dry(td, "mock", "2", **env)
                self.assertEqual(res.returncode, 2, env)
                self.assertIn("COPACK_", res.stderr)
            self.assertEqual(tree(td), [])

    def test_the_replay_checks_run_in_part_one_and_the_real_lines_are_as_they_were(self) -> None:
        code = code_of(PATHFINDER)
        # One line of checks for both harnesses, after the leftover checks and before anything is made.
        self.assertEqual(code.count('\n"${HARNESS[@]}" --n-list "$N_LIST" --preflight\n'), 1)
        checks = code.index('\n"${HARNESS[@]}" --n-list "$N_LIST" --preflight\n')
        self.assertLess(code.index('if [[ -d "$CG" ]]; then'), checks)  # after the leftover checks
        self.assertLess(checks, code.index('if [[ "$CHECKS_ONLY" == "1" ]]; then'))
        self.assertLess(checks, code.index('mkdir -p "$KV_DIR"'))
        # Both harnesses write the run record that the lane's clean-up reads.
        self.assertEqual(code.count('--work-dir "$WORK_DIR" --run-record "$RUN_RECORD"'), 2)
        # The clean-up, the print of it, and the line of the dry run with the checks.
        self.assertEqual(code.count('cleanup --record "$RUN_RECORD" --parent "$COPACK_PARENT_CGROUP" --work-root "$WORK_DIR"'), 3)
        # The lines of the real-agent harness, as at the commit before the switch.
        for line in (
            'HARNESS=(sudo env "${COPACK_ENV[@]}" "$PY" -u -m benchmarks.real_agent_stress',
            '  --model "$MODEL" --mode "$MODE" --no-active-gate --salt-scope agent',
            '  --turns 3 --sandbox-ram-mb "$SB_CAP_MB" --target-rss-mb 140 --idle-s 1.5',
            '  --work-dir "$WORK_DIR" --run-record "$RUN_RECORD"',
            '"${HARNESS[@]}" --n-list "$N_LIST" --preflight',
            "LAST_END=\"$(tail -n 1 \"$OUT_CSV\" 2>/dev/null | awk -F, '{print $NF}' | tr -d '\\r')\"",
        ):
            self.assertIn(line, code)

    def test_each_cell_of_the_replay_is_the_fleet_harness_on_the_seeds_fleet_file(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            code, text = replay(host, td, "--seeds", "43")
            self.assertEqual(code, 0, text)
            fleet_file = str(td / "fleets" / "ghcp-n48-s43-0601T1400w120f60h600.json")
            checks = [c for c in host.calls() if c["env"].get("COPACK_CHECKS_ONLY") == "1"]
            # The same checks, before anything: one for the ladder and one for each cell that runs.
            self.assertEqual(host.calls()[:len(checks)], checks)
            self.assertEqual(len(checks), 1 + 6)
            self.assertTrue(all(c["env"]["COPACK_HARNESS"] == "replay" for c in host.calls()))
            self.assertEqual(sum(c["env"].get("COPACK_FLEET_FILE") == fleet_file for c in checks), 6)
            env = runs_env(host)
            self.assertEqual(list(env), ["L1", "L2", "L3", "L5", "s43_J_a1", "s43_A_a1", "s43_C_a1", "s43_D_a1",
                                         "s43_I_a1", "s43_C_tight_a1"])
            for step in ("L1", "L2", "L3", "L5"):  # the ladder: the fleet harness makes its fleet
                self.assertNotIn("COPACK_FLEET_FILE", env[step])
                self.assertTrue(env[step]["COPACK_FC_CONFIG"].endswith("overlay_fleet_copack.json"))
            want = {  # cell: overlay, policy level, scheduler, gate, budget
                "J": ("fleet_dram", "phase_eta_v1", "priority", "1", str(oh.J_CAP_MB)),
                "A": ("fleet_swap_plain", "lru", "fcfs", "0", "3072"),
                "C": ("fleet_copack", "phase_eta_v1", "priority", "1", "3072"),
                "D": ("fleet_copack", "phase_eta_v1", "priority", "0", "3072"),
                "I": ("fleet_copack", "lru", "priority", "1", "3072"),
                "C_tight": ("fleet_copack", "phase_eta_v1", "priority", "1", "1800"),
            }
            for name, (overlay, evict, sched, gate, cap) in want.items():
                e = env[f"s43_{name}_a1"]
                self.assertEqual((e["COPACK_MODE"], e["COPACK_FLEET_FILE"], e["COPACK_SEED"]), ("delta", fleet_file, "43"))
                self.assertTrue(e["COPACK_FC_CONFIG"].endswith(f"overlay_{overlay}.json"), name)
                self.assertEqual((e["COPACK_EVICT"], e["COPACK_SCHED"], e["COPACK_IO_GATE"], e["COPACK_SB_CAP_MB"]),
                                 (evict, sched, gate, cap), name)
                self.assertEqual(e["COPACK_KV_CACHE_MEMORY"], str(L4_KV))
            self.assertEqual(env["s43_C_a1"]["COPACK_CPU_KV_BYTES"], "3215856763")  # the tier from J, as before
            for name in oh.REPLAY_OVERLAYS.values():
                overlay = json.loads((REPO / "scripts" / "one_host" / f"overlay_{name}.json").read_text("utf-8"))
                self.assertIn(overlay["sandbox_mode"], ("copack", "dram", "swap_plain", "swap_agent"))
            rows = host.rows("E21", "rows")
            self.assertEqual([(r["cell"], r["harness"], r["fleet_file"], r["planned_turns"], r["held_fleet"]) for r in rows],
                             [(c, "replay", Path(fleet_file).name, str(PLANNED), "1") for c in want])
            self.assertEqual({(r["planned_tool_agents"], r["verified_agents"]) for r in rows}, {(str(TOOL_AGENTS),) * 2})
            self.assertEqual([r["sandbox_mode"] for r in rows], ["dram", "swap_plain", "copack", "copack", "copack", "copack"])
            self.assertTrue(all(r["harness_rows"].startswith("fleet_fc_lane_firecracker_oh_") for r in rows))

    def test_a_wrong_or_missing_fleet_file_stops_the_run_before_any_call(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            folder, table = make_fleets(td)
            cases = (
                (["--fleet-dir", str(folder), "--fleets-table", str(table), "--seeds", "47"],
                 "the fleets table has 0 lines for E-COLO-1 with 48 agents, a horizon of 600 s and seed 47"),
                (["--fleets-table", str(table), "--seeds", "42"], "--harness replay needs --fleet-dir"),
                (["--fleet-dir", str(td), "--fleets-table", str(table), "--seeds", "42"], "the fleet file of seed 42"),
                (["--fleet-dir", str(folder), "--fleets-table", str(td / "none"), "--seeds", "42"], "the fleet file of seed 42"),
            )
            for more, word in cases:
                before = tree(td)
                code, text = host.main("--harness", "replay", *more)
                self.assertEqual(code, 1, text)
                self.assertIn(word, text)
                self.assertEqual((host.calls(), tree(td)), ([], before), more)
            path = folder / "ghcp-n48-s42-0601T1400w120f60h600.json"
            path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")  # one more byte
            code, text = replay(host, td, "--seeds", "42")
            self.assertEqual((code, host.calls()), (1, []), text)
            self.assertIn("has the checksum", text)
            # The real-agent harness needs no fleet file, and takes none.
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertEqual(code, 0, text)
            self.assertTrue(all("COPACK_FLEET_FILE" not in c["env"] and c["env"]["COPACK_HARNESS"] == "real"
                                for c in host.calls()))


class TestReplayDryRun(unittest.TestCase):
    """The dry run prints the fleet harness's command for the ladder and for all nine cells."""

    MADE_UP = (
        "seed,cell,sb_ram_peak_mb,kv_working_set_bytes,end_cause,n_agents,completed_turns,verified_agents,errors,"
        "oom_kills\n"
        "42,L1,,,target_reached,2,6,2,0,0\n"
        "42,J,9000,10737418240,target_reached,48,96,48,0,0\n"
    )

    def test_dry_run_prints_the_command_of_the_ladder_and_of_all_nine_cells(self) -> None:
        with short_tmpdir() as td:
            folder, table = make_fleets(td)
            before = [p for p in tree(td)]
            res = TestDryRun.dry(self, td, self.MADE_UP, "--harness", "replay", "--seeds", "42", "--fleet-dir",
                                 str(folder), "--fleets-table", str(table), "--launch-hours", "3.83")
            text = res.stdout
            self.assertEqual(res.returncode, 0, res.stderr + text[-1500:])
            self.assertFalse((td / "started.txt").exists())
            self.assertEqual([p for p in tree(td) if not p.startswith("bin") and p != "made-up.csv"], before)
            fleet_file = folder / "ghcp-n48-s42-0601T1400w120f60h600.json"
            # The ladder: four steps run, on fleets that the harness makes. The two reserve-off steps are left out.
            for name, agents in (("L1", 2), ("L2", 8), ("L3", 8), ("L5", 32)):
                section = TestDryRun.call(text, f"=== LADDER {name}:")
                self.assertEqual(section.count("-m benchmarks.messy_real_world_stress"), 2, name)
                self.assertIn(f"--admit-order none --sandbox-ram-mb 3072 --work-dir /mnt/nvme/coloc_messy_stress", section)
                self.assertIn(f" --n-list {agents}\n", section)
                self.assertNotIn("--fleet-file", section)
            for name in ("L4", "L6"):
                section = TestDryRun.call(text, f"=== LADDER {name}:")
                self.assertIn("NOT RUN: the replay leaves the cell with the admission reserve off out by default "
                              "(--replay-ready runs it)", section)
                self.assertNotIn("messy_real_world_stress", section)
            # All nine cells: the fleet harness on the seed's fleet file, with the cell's mode and budget.
            want = {"J": ("overlay_fleet_dram.json", str(oh.J_CAP_MB), "--io-gate"),
                    "A": ("overlay_fleet_swap_plain.json", "3072", "--no-io-gate"),
                    "C": ("overlay_fleet_copack.json", "3072", "--io-gate"),
                    "D": ("overlay_fleet_copack.json", "3072", "--no-io-gate"),
                    "I": ("overlay_fleet_copack.json", "3072", "--io-gate"),
                    "K2": ("overlay_fleet_swap_agent.json", "3072", "--io-gate"),
                    "C_tight": ("overlay_fleet_copack.json", "1800", "--io-gate"),
                    "K2_tight": ("overlay_fleet_swap_agent.json", "1800", "--io-gate"),
                    "C_tight_reserve_off": ("overlay_fleet_reserve_off.json", "1800", "--io-gate")}
            self.assertEqual(tuple(want), oh.FULL_CELLS)
            for name, (overlay, cap, gate) in want.items():
                heading = "=== SEED 42: cell J first" if name == "J" else f"=== SEED 42 CELL {name} ==="
                section = TestDryRun.call(text, heading)
                self.assertEqual(section.count("-m benchmarks.messy_real_world_stress"), 2, name)
                self.assertIn(f"--mode delta --salt-scope agent --sandbox-runtime firecracker --seed 42", section)
                self.assertIn(f"{gate} --admit-order none --sandbox-ram-mb {cap} ", section)
                self.assertIn(f"--fleet-file {fleet_file} --n-list 48 --preflight\n", section)
                self.assertIn(f"--fleet-file {fleet_file} --server-log ", section)  # the fleet, with the server's log
                self.assertIn(f"--kv-cache-memory {L4_KV} --n-list 48\n", section)
                self.assertIn(overlay, section)
                self.assertEqual("NOT RUN:" in section, name in oh.REPLAY_LEFT_OUT, name)
            self.assertIn("NOT RUN: the replay leaves agent-aware swap in the fleet runtime out by default "
                          "(--replay-ready runs it). The rows file gets a row that says so.",
                          TestDryRun.call(text, "=== SEED 42 CELL K2 ==="))
            self.assertNotIn("real_agent_stress", text)
            # The slot of each cell, from the file's horizon, and what a launch holds.
            self.assertIn("horizon 600 s. A slot is the horizon times the cell's factor plus 90 s: J 690 s, A 690 s, "
                          "C 792 s, D 792 s, I 792 s, C_tight 1110 s. The 6 cells of this seed take 4866 s (1.35 h).",
                          text)
            self.assertIn("COMPUTED launch of 3.83 h (13788 s): it holds 6 of the 6 cells of seeds 42", text)


class TestReplayRows(unittest.TestCase):
    """Outcomes 3 and 5: the verdict of a replay row, and a row for each cell that is left out."""

    GOOD = {"end_cause": "target_reached", "n_agents": "48", "completed_turns": "96", "verified_agents": "48",
            "errors": "0", "oom_kills": "0", "freeze_rollbacks": "0", "admit_waits": "0", "open_turns": "",
            "unstarted_turns": ""}

    def test_no_row_holds_its_fleet_with_a_failed_agent_an_open_turn_or_a_kill(self) -> None:
        held = oh.held_fleet_replay
        self.assertEqual(held(self.GOOD, 48, 0, PLANNED), (True, ""))
        for change, word in (
            ({"errors": "1"}, "1 failed agents or turns"),  # an agent failed, and the row still says target_reached
            ({"errors": ""}, "failed agents or turns"),
            ({"completed_turns": "95"}, "95 turns answered and 0 cut at the horizon, of 96 planned"),
            ({"completed_turns": ""}, "of 96 planned"),
            ({"oom_kills": "1"}, "1 OOM kills"),
            ({"end_cause": "oom_kill", "oom_kills": "2"}, "end_cause oom_kill"),
            ({"end_cause": "rpc_timeout", "errors": "3"}, "end_cause rpc_timeout"),
            ({"verified_agents": "47"}, "47 agents verified of 48"),
            ({"freeze_rollbacks": "1"}, "1 rollbacks"),
            ({"n_agents": "40", "verified_agents": "40"}, "the row has 40 agents, asked 48"),
        ):
            ok, why = held({**self.GOOD, **change}, 48, 0, PLANNED)
            self.assertFalse(ok, change)
            self.assertIn(word, why)
        self.assertEqual(held(self.GOOD, 48, 1, PLANNED), (False, "exit code 1"))
        self.assertEqual(held(None, 48, 1, PLANNED), (False, "no row; exit code 1"))
        # A turn that the file's horizon cut is not a failed turn: the row counts it apart.
        cut = {**self.GOOD, "completed_turns": "90", "open_turns": "4", "unstarted_turns": "2", "horizon_ms": "600000"}
        self.assertEqual(held(cut, 48, 0, PLANNED), (True, ""))
        self.assertFalse(held({**cut, "open_turns": "3"}, 48, 0, PLANNED)[0])
        # An agent of a fleet file with no tool starts no sandbox, so the harness verifies only the others.
        # (Seed 45 of the real files: 40 of 48 agents have a tool, and a good run verifies 40.)
        forty = {**self.GOOD, "verified_agents": "40"}
        self.assertEqual(held(forty, 48, 0, PLANNED, False, TOOL_AGENTS), (True, ""))
        self.assertEqual(held(forty, 48, 0, PLANNED)[1], "40 agents verified of 48")  # with no count from a file
        ok, why = held({**self.GOOD, "verified_agents": "39"}, 48, 0, PLANNED, False, TOOL_AGENTS)
        self.assertEqual((ok, why), (False, "39 agents verified of the 40 that have a tool"))
        self.assertFalse(held(self.GOOD, 48, 0, PLANNED, False, TOOL_AGENTS)[0])
        # The reference must hold no wake. A fleet that the harness made has no planned count.
        self.assertIn("1 wakes waited in the reference", held({**self.GOOD, "admit_waits": "1"}, 48, 0, PLANNED, True)[1])
        self.assertTrue(held({**self.GOOD, "admit_waits": "1"}, 48, 0, PLANNED)[0])
        self.assertTrue(held({**self.GOOD, "completed_turns": "7"}, 48, 0, None)[0])
        self.assertFalse(held({**self.GOOD, "completed_turns": "7", "errors": "1"}, 48, 0, None)[0])

    def test_the_rule_reads_the_columns_of_a_real_row_of_the_fleet_harness(self) -> None:
        fleet = small_fleet(6, calls=3)
        planned = sum(len(a["calls"]) for a in fleet["agents"])
        with short_tmpdir() as td:
            copack, _, _ = run_fleet(td, "c", fleet, {"sandbox_mode": "copack"})
            dram, _, _ = run_fleet(td, "d", fleet, {"sandbox_mode": "dram"}, cap_mb=4096)
        for row, reference in ((copack, False), (dram, True)):
            for column in ("end_cause", "n_agents", "completed_turns", "verified_agents", "errors", "oom_kills",
                           "freeze_rollbacks", "admit_waits", "sandbox_mode", "sb_ram_peak_mb", "ttft_p95_ms"):
                self.assertIn(column, row)
            text = {k: str(v) for k, v in row.items()}  # as the row is in its file
            self.assertEqual(oh.held_fleet_replay(text, 6, 0, planned, reference), (True, ""), row["first_error"])
            self.assertFalse(oh.held_fleet_replay(text, 6, 0, planned + 1, reference)[0])
            self.assertFalse(oh.held_fleet_replay({**text, "errors": "1"}, 6, 0, planned, reference)[0])
        for column in ("workload_id", "sandbox_mode", "admit_waits", "open_turns"):
            self.assertIn(column, oh.COPIED)

    def test_a_cell_that_did_not_hold_runs_again_and_a_cell_left_out_has_its_row(self) -> None:
        with short_tmpdir() as td:
            host = Host(td)
            host.scenario(s42_C_a1={"completed_turns": PLANNED - 1},  # says target_reached, one turn has no answer
                          s42_D_a1={"errors": 1}, s42_D_a2={"oom_kills": 1, "end_cause": "oom_kill"})
            code, text = replay(host, td, "--seeds", "42", "--skip-cells", "A")
            self.assertEqual(code, 4, text)  # the last run of cell D did not hold
            rows = host.rows("E21", "rows")
            self.assertEqual([(r["cell"], r["attempt"], r["held_fleet"]) for r in rows],
                             [("J", "1", "1"), ("C", "1", "0"), ("C", "2", "1"), ("D", "1", "0"), ("D", "2", "0"),
                              ("I", "1", "1"), ("C_tight", "1", "1")])
            why = {(r["cell"], r["attempt"]): r["not_held_because"] for r in rows}
            self.assertEqual(why[("C", "1")], "95 turns answered and 0 cut at the horizon, of 96 planned")
            self.assertEqual(why[("D", "1")], "1 failed agents or turns")
            self.assertIn("1 OOM kills", why[("D", "2")])
            # The gate's file of the lane has no row here, so the gate columns are empty and not 0.
            self.assertEqual({r["gate_closed_share_pct"] for r in rows}, {""})
            # Each cell that does not run has its row, with the reason. No lane call was made for it.
            left = host.rows("E21", "rows", left_out=True)
            self.assertEqual([(r["cell"], r["seed"], r["held_fleet"], r["harness"]) for r in left],
                             [("A", "42", "", "replay"), ("K2", "42", "", "replay"), ("K2_tight", "42", "", "replay"),
                              ("C_tight_reserve_off", "42", "", "replay")])
            reasons = {r["cell"]: r["not_run_because"] for r in left}
            self.assertEqual(reasons["A"], "--skip-cells names it")
            self.assertEqual(reasons["K2"], oh.REPLAY_LEFT_OUT["K2"])
            self.assertEqual(reasons["K2_tight"], "the replay leaves agent-aware swap in the fleet runtime out by default "
                                                  "(--replay-ready runs it)")
            self.assertEqual(reasons["C_tight_reserve_off"], "the replay leaves the cell with the admission reserve off "
                                                             "out by default (--replay-ready runs it)")
            ladder_left = host.rows("DRY", "ladder", left_out=True)
            self.assertEqual([(r["cell"], r["not_run_because"]) for r in ladder_left],
                             [("L4", oh.REPLAY_LEFT_OUT["C_tight_reserve_off"]), ("L6", oh.REPLAY_LEFT_OUT["C_tight_reserve_off"])])
            self.assertEqual([r["cell"] for r in host.rows("DRY", "ladder")], ["L1", "L2", "L3", "L5"])
            self.assertFalse(any(tag.startswith(("L4", "L6", "s42_K2", "s42_A", "s42_C_tight_reserve")) for tag in runs_env(host)))
            self.assertIn("NOT RUN: seed 42 cell K2: the replay leaves agent-aware swap in the fleet runtime out", text)
        with short_tmpdir() as td:  # the day a cell can run: one option, and for K2 the probe's line too
            host = Host(td)
            probe = td / "probe.log"
            probe.write_text(oh.PROBE_LINE + "\n", encoding="utf-8")
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--replay-ready", "K2,K2_tight",
                                "--aswap-probe-log", str(probe), "--skip-cells", "A,D,I,C_tight")
            self.assertEqual((code, list(runs_env(host))), (0, ["s42_J_a1", "s42_C_a1", "s42_K2_a1", "s42_K2_tight_a1"]), text)
            self.assertTrue(runs_env(host)["s42_K2_a1"]["COPACK_FC_CONFIG"].endswith("overlay_fleet_swap_agent.json"))
            self.assertEqual([r["cell"] for r in host.rows("E21", "rows", left_out=True)],
                             ["A", "D", "I", "C_tight", "C_tight_reserve_off"])
        with short_tmpdir() as td:  # the real-agent harness: a cell that the probe leaves out has its row too
            host = Host(td)
            code, text = host.main("--seeds", "47", "--no-ladder")
            self.assertEqual(code, 0, text)
            self.assertEqual([(r["cell"], r["harness"]) for r in host.rows("E21", "rows", left_out=True)], [("K2", "real")])


class TestSlot(unittest.TestCase):
    """The time of one slot on the replay comes from the file's horizon, and --end-by rests on it."""

    def test_the_slot_of_a_replay_cell_is_from_the_horizon(self) -> None:
        slot = oh.slot_seconds
        self.assertEqual([slot(oh.cell_of(c, "replay"), "replay", 600.0) for c in oh.FULL_CELLS],
                         [690.0, 690.0, 792.0, 792.0, 792.0, 690.0, 1110.0, 690.0, 1110.0])
        self.assertEqual(slot(oh.cell_of("C", "replay"), "replay", 1200.0), 1494.0)
        # The real-agent harness keeps its slot of 642 s.
        self.assertEqual([slot(oh.cell_of(c, "real"), "real", None) for c in ("J", "C", "C_tight")],
                         [642.0, 642.0 * 1.17, 642.0 * 1.7])
        self.assertEqual(oh.cell_of("C", "real"), oh.CELLS["C"])
        # The planned launch of 3.83 h and one seed: all nine cells, or the six that run today.
        launch = 3.83 * 3600
        nine = [slot(oh.cell_of(c, "replay"), "replay", 600.0) for c in oh.FULL_CELLS]
        six = [s for c, s in zip(oh.FULL_CELLS, nine) if c not in oh.REPLAY_LEFT_OUT]
        self.assertEqual((sum(nine), oh.cells_that_fit(launch, nine)), (7356.0, 9))
        self.assertEqual((sum(six), oh.cells_that_fit(launch, six)), (4866.0, 6))
        self.assertEqual(oh.cells_that_fit(launch, six * 4), 17)  # seeds 42 to 45, six cells each
        self.assertEqual(oh.cells_that_fit(689.0, nine), 0)
        self.assertEqual(oh.cells_that_fit(690.0 + 690.0 + 791.0, nine), 2)

    def test_the_table_gives_the_file_and_the_horizon_of_a_seed(self) -> None:
        table = oh.read_fleets_table(REPO / "benchmarks" / "trace_replay" / "fleets.built")
        # By the id: the built table has a twin M beside the long file of seeds 42 to 46, with the
        # same horizon. This test holds on the table with those lines and on the table without them.
        for seed in range(42, 52):
            wid = f"ghcp-n48-s{seed}-0601T1400w120f60h600"
            line = oh.fleet_by_id(table, [wid], seed, 48)
            self.assertEqual((line["workload_id"], line["horizon_s"], len(line["sha256"])), (wid, 600.0, 64))
        self.assertEqual(oh.fleet_of_seed(table, 47, 48)["workload_id"], "ghcp-n48-s47-0601T1400w120f60h600")
        self.assertEqual(oh.fleet_of_seed(table, 42, 96)["horizon_s"], 1200.0)
        for seed, agents in ((52, 48), (47, 96), (42, 256)):
            with self.assertRaises(ValueError):
                oh.fleet_of_seed(table, seed, agents)

    def test_end_by_rests_on_the_slot_of_the_replay(self) -> None:
        def end_in(seconds: int) -> str:
            return (oh.dt.datetime.now(oh.dt.timezone.utc) + oh.dt.timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S")

        with short_tmpdir() as td:  # 660 s to the end: a slot of the replay is 690 s, so no cell starts
            host = Host(td)
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--end-by", end_in(660))
            self.assertEqual((code, list(runs_env(host))), (5, []), text)
        with short_tmpdir() as td:  # the same end with the real-agent harness: its slot is 642 s
            host = Host(td)
            code, text = host.main("--seeds", "47", "--no-ladder", "--end-by", end_in(660))
            self.assertEqual((code, list(runs_env(host))), (5, ["s47_J_a1"]), text)
        with short_tmpdir() as td:  # a fleet file with a horizon of 300 s: J and A fit, C does not
            host = Host(td)
            make_fleets(td, horizon_s=300)
            code, text = replay(host, td, "--seeds", "42", "--no-ladder", "--fleet-horizon-s", "300", "--end-by",
                                end_in(420))
            self.assertEqual((code, list(runs_env(host))), (5, ["s42_J_a1", "s42_A_a1"]), text)
            self.assertEqual([r["slot_s"] for r in host.rows("E21", "rows")], ["390.0", "390.0"])


class TestRunRecord(unittest.TestCase):
    """The lane's clean-up after a fleet run that was killed: the fleet harness's record names what is left."""

    def test_the_leftover_of_a_killed_fleet_run_is_cleaned_by_the_record(self) -> None:
        cleanup = block(PATHFINDER.read_text(encoding="utf-8"), "remove_this_size() {", "\n}\n")
        with short_tmpdir() as td:
            # The record of a real run of the fleet harness (mock runtime) inside the lane's parent cgroup.
            record = td / "record.txt"
            with env(COPACK_PARENT_CGROUP="copack_colo"):
                row, _, _ = run_fleet(td, "a", small_fleet(3, calls=1), {"sandbox_mode": "copack"},
                                      run_record=str(record))
            self.assertEqual(row["errors"], 0, row["first_error"])
            names = dict(line.split(" ", 1) for line in record.read_text(encoding="utf-8").splitlines())
            self.assertRegex(names["cgroup"], r"^copack_colo/messy_delta_n3_[0-9]+$")
            work_root, cg, shm, kv = td / "a" / "work", td / "cg", td / "shm", td / "kv"
            shm.mkdir()
            kv.mkdir()

            def killed_run() -> None:
                """What a kill in the middle of the fleet leaves: the fleet's cgroup with a child for each
                VM, its work folder, and the lane's own server cgroup below the parent."""
                for child in ("vm_dev_0000", "vm_dev_0001"):
                    (cg / names["cgroup"] / child).mkdir(parents=True, exist_ok=True)
                (cg / "copack_colo" / "llm").mkdir(parents=True, exist_ok=True)
                (work_root / "messy_delta_n3" / "fc").mkdir(parents=True, exist_ok=True)

            def lane_cleanup(run_record: Path) -> subprocess.CompletedProcess:
                """The lane's own clean-up lines, with the guard on the test's cgroup tree."""
                head = (
                    'sudo() { "$@"; }\n'
                    f'GUARD=(env PYTHONPATH="{REPO}" COPACK_CGROUP_ROOT="{cg}" "{sys.executable}" -m benchmarks.fc_host_guard)\n'
                    f'PARENT_MADE=1\nCOPACK_PARENT_CGROUP=copack_colo\nWORK_DIR="{work_root}"\nKV_DIR="{kv}"\n'
                    f'RUN_RECORD="{run_record}"\n'
                )
                return run_bash(head + cleanup.replace("/dev/shm/", f"{shm}/") + "remove_this_size\n")

            # With no record, as before the fleet harness wrote one: the fleet's cgroup stays, and the lane stops.
            killed_run()
            res = lane_cleanup(td / "no-record.txt")
            self.assertEqual(res.returncode, 1, res.stdout)
            self.assertIn("which this run did not record; left alone", res.stderr)
            self.assertTrue((cg / names["cgroup"] / "vm_dev_0000").is_dir())
            # With the record: the leftover of the killed run is gone, and so is the parent.
            killed_run()
            res = lane_cleanup(record)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("CLEANUP: OK", res.stdout)
            self.assertFalse((cg / "copack_colo").exists())
            self.assertFalse((work_root / "messy_delta_n3").exists())
            self.assertTrue(work_root.is_dir())  # only the step's folder went

    def test_the_overlays_of_the_cells_name_modes_that_the_runtime_takes(self) -> None:
        import benchmarks.fc_sandbox_runtime as fcr

        def overlay(name: str) -> dict:
            return json.loads((REPO / "scripts" / "one_host" / f"overlay_{name}.json").read_text(encoding="utf-8"))

        for name, mode in (("fleet_copack", "copack"), ("fleet_dram", "dram"), ("fleet_swap_plain", "swap_plain"),
                           ("fleet_swap_agent", "swap_agent")):
            got = fcr.resolve_sandbox_mode(overlay(name), "coloc_v24", int(overlay(name).get("swap_max_mb", 0)))
            self.assertEqual(got[0], mode)
        # The coordinator has the key of the reserve-off overlay. The replay leaves the cell
        # out by default, and its reason does not say that the key is missing.
        self.assertIn("admission_reserve", {f.name for f in fcr.dataclasses.fields(fcr.CoordinatorConfig)})
        self.assertIs(overlay("fleet_reserve_off")["admission_reserve"], False)
        self.assertNotIn("no key", oh.REPLAY_LEFT_OUT["C_tight_reserve_off"])


if __name__ == "__main__":
    unittest.main()
