"""Built fleet files of the trace replay through the harness, in the mock runtime.

The files are build output and are not tracked. COPACK_BUILT_FLEETS names
their folder; without it these tests are skipped, and the skip names the
variable. Each file is checked against its SHA-256 in the tracked table
benchmarks/trace_replay/fleets.built before it runs.

A real file lasts 10 to 50 minutes. The test cuts each run with the harness's
own horizon rule: the copy that runs has scaling.horizon_ms set to
COPACK_FLEET_CUT_S seconds (default 30). Nothing else of the file changes.

The default cut is a round time on purpose. In these files most first calls
end on a whole second of the file's clock, and 7 first calls of the 48-agent
file end at 30 s. The stand-in serves such an answer at the horizon while the
harness has closed the call, so the run has fewer clients gone than open turns.
"""

from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path

import benchmarks.fleet_run_verdict as verdict
import benchmarks.messy_real_world_stress as messy

from test_fleet_vm_outcome import one_run
from test_harness_fc_support import short_tmpdir

FLEETS_ENV = "COPACK_BUILT_FLEETS"
CUT_ENV = "COPACK_FLEET_CUT_S"
BUILT_TABLE = Path(messy.__file__).resolve().parent / "trace_replay" / "fleets.built"
# One file of the co-location cells (no horizon in the file) and one floor file of the map.
FILE_48 = "ghcp-n48-s42-0601T1400w120f60h600"
# The floor file. The table of today names the map's files with `-mark` at the
# end; an older table names them without it.
_FLOOR = "ghcp-n768-s42-0601T1400w1500f4h3000"
FILE_768 = _FLOOR + "-mark" if f" {_FLOOR}-mark " in BUILT_TABLE.read_text(encoding="utf-8") else _FLOOR
CAP_MB = 16384
SWAP_MB = 98304  # the map's swap size
MODES = (
    ("copack", {"sandbox_mode": "copack"}, 1),
    ("swap_plain", {"sandbox_mode": "swap_plain", "swap_max_mb": SWAP_MB}, 0),
    ("swap_agent", {"sandbox_mode": "swap_agent", "swap_max_mb": SWAP_MB}, 0),
)


def built_line(workload_id: str) -> dict[str, str]:
    """The line of the tracked table for one file: its SHA-256 and its horizon."""
    for line in BUILT_TABLE.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) > 10 and fields[9] == workload_id:
            return {"n": fields[1], "horizon_s": fields[5], "sha256": fields[10]}
    raise AssertionError(f"{workload_id} is not in {BUILT_TABLE.name}")


@unittest.skipUnless(
    os.environ.get(FLEETS_ENV),
    f"{FLEETS_ENV} is not set: it names the folder of the built fleet files (benchmarks/trace_replay/fleets.py)",
)
class TestBuiltFleetFiles(unittest.TestCase):
    def replay(self, workload_id: str) -> None:
        cut_ms = float(os.environ.get(CUT_ENV, "30")) * 1000.0
        raw = (Path(os.environ[FLEETS_ENV]) / f"{workload_id}.json").read_bytes()
        line = built_line(workload_id)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), line["sha256"], "not the built file of the table")
        fleet = json.loads(raw.decode("utf-8"))
        messy.validate_fleet(fleet)
        n = len(fleet["agents"])
        self.assertEqual(str(n), line["n"])
        # The file's own horizon, when it has one, is the table's; the run is cut sooner.
        own_ms = fleet["scaling"].get("horizon_ms", float(line["horizon_s"]) * 1000.0)
        self.assertEqual(own_ms, float(line["horizon_s"]) * 1000.0)
        self.assertLess(cut_ms, own_ms)
        fleet["scaling"]["horizon_ms"] = cut_ms
        calls = {(a["agent_id"], k): c for a in fleet["agents"] for k, c in enumerate(a["calls"])}
        tools = {a["agent_id"]: len(a["calls"]) + 1 for a in fleet["agents"]}

        with short_tmpdir() as td:
            for mode, overlay, gated in MODES:
                with self.subTest(mode=mode):
                    run = one_run(td, mode, fleet, overlay, CAP_MB)
                    row, end = run["row"], run["end"]
                    print(
                        f"REAL FILE {workload_id} mode={mode} agents={n} cut_s={cut_ms / 1000.0:g} "
                        f"completed={row['completed_turns']} open={row['open_turns']} "
                        f"unstarted={row['unstarted_turns']} commands={len(run['commands'])} "
                        f"send_late_ms p50={row['send_late_p50_ms']} p99={row['send_late_p99_ms']} "
                        f"max={row['send_late_max_ms']} wake_p50_ms={row['wake_p50_ms']} "
                        f"standin_exit={run['rc']} unclean={end.get('unclean')} client_gone={end.get('client_gone')} "
                        f"served={end.get('calls_served')} late_ms_max={end.get('late_ms_max')}",
                        flush=True,
                    )
                    # No failed turn: the cut is the horizon's, counted and not an error.
                    self.assertEqual((row["errors"], row["end_cause"]), (0, "target_reached"), row["first_error"])
                    self.assertEqual((row["sandbox_mode"], row["admission_gated"]), (mode, gated))
                    self.assertEqual((row["n_agents"], row["horizon_ms"]), (n, cut_ms))
                    # Every call of the file is answered, open at the cut, or not sent.
                    self.assertEqual(
                        row["completed_turns"] + row["open_turns"] + row["unstarted_turns"], len(calls)
                    )
                    self.assertGreater(row["completed_turns"], 0)
                    # Every command that ran has a row, worked, and is a step of the file.
                    self.assertGreater(len(run["commands"]), 0)
                    self.assertEqual({c["ok"] for c in run["commands"]}, {1})
                    for c in run["commands"]:
                        self.assertLess(c["turn"], tools[c["agent_id"]])
                    # What the stand-in served for a call is the file's time and size.
                    for key, served in run["served"].items():
                        self.assertEqual(served, (calls[key]["llm_ms"], calls[key]["output_tokens"]), key)
                    self.assertGreaterEqual(len(run["served"]), row["completed_turns"])
                    self.assertLessEqual(len(run["served"]), row["completed_turns"] + row["open_turns"])
                    # The stand-in's side is clean but for the calls that the cut closed.
                    clean, why = verdict.standin_verdict(run["rc"], end, row["open_turns"])
                    self.assertTrue(clean, why)

    def test_a_file_of_48_agents_runs_in_three_modes(self) -> None:
        self.replay(FILE_48)

    def test_a_floor_file_of_768_agents_runs_in_three_modes(self) -> None:
        self.replay(FILE_768)


class TestTheTable(unittest.TestCase):
    def test_the_two_files_are_in_the_tracked_table(self) -> None:
        self.assertEqual((built_line(FILE_48)["n"], built_line(FILE_48)["horizon_s"]), ("48", "600"))
        self.assertEqual((built_line(FILE_768)["n"], built_line(FILE_768)["horizon_s"]), ("768", "3000"))
        self.assertRegex(built_line(FILE_768)["sha256"], r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
