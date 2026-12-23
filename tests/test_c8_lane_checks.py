"""Test C's checks before its first cell: the run script's own check path (its own checks, then the lane's part 1 for
each kind of call) with the real lane script and the real harness, for the smoke's five calls and for the first cell
of a launch.

The lane's part 1 gives the harness the call's servers file (--c8-servers), and the harness reads it in its checks.
So the run script writes each kind's servers file before the lane's checks, with the bytes that the call writes.

Stand-ins, for what this host does not have (a GPU host with vLLM, a venv under /mnt/nvme, cgroup v2, root):
  - a copy of the lane script in which /mnt/nvme is a folder of the test, and the file whose SwapTotal it reads is a
    file of the test with SwapTotal 0 (a C cell runs with no swap);
  - in that folder, the venv's python3 (this interpreter, with a module vllm whose version is 0.35.0) and an empty
    activate, and the two files of the cache drop;
  - nvidia-smi, which prints one GPU line, and sudo, which runs its words as this user;
  - a cgroup root with the file cgroup.controllers (COPACK_CGROUP_ROOT, which the host guard reads).
The runtime is the tests' mock, so the lane checks no firecracker files. Every other step of part 1 is the lane's own
and the harness's own: the swap, the ports, the vLLM version, the host guard, the offload files, the KV folder, the
parent cgroup, prlimit and fstrim, and the harness's --preflight with the fleet file and the servers file.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_c8_joint import small_fleets  # noqa: E402
from test_c8_runscript import oh  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LANE = REPO / "scripts" / "run_fc_colo_pathfinder.sh"
MEMINFO_LINE = "C8_MEMINFO=/proc/meminfo"


def stand_in(td: Path) -> tuple[Path, dict]:
    """The stand-ins of the module docstring, under td. Returns the lane copy and the environment to add."""
    nvme = td / "nvme"
    lane_text = LANE.read_text(encoding="utf-8")
    if lane_text.count(MEMINFO_LINE) != 1:
        raise AssertionError(f"the lane has no one line {MEMINFO_LINE}")
    (td / "meminfo").write_text("MemTotal: 401408000 kB\nSwapTotal: 0 kB\n", encoding="utf-8")
    lane = td / "lane.sh"
    # Only the venv moves: the KV folders, the work folder and the image keep the machine's paths, which the run
    # script names too.
    lane.write_text(lane_text.replace(MEMINFO_LINE, f"C8_MEMINFO={td / 'meminfo'}")
                    .replace("/mnt/nvme/venv/", f"{nvme}/venv/"), encoding="utf-8")
    venv = nvme / "venv"
    (venv / "stub" / "vllm").mkdir(parents=True)
    (venv / "stub" / "vllm" / "__init__.py").write_text("__version__ = '0.35.0'\n", encoding="utf-8")
    (venv / "bin").mkdir()
    (venv / "bin" / "activate").write_text("", encoding="utf-8")
    exe = {"python3": f'#!/bin/sh\nPYTHONPATH="${{PYTHONPATH:+$PYTHONPATH:}}{venv / "stub"}" exec {sys.executable} '
                      '-B "$@"\n'}
    bins = td / "bin"
    bins.mkdir()
    exe_bins = {"nvidia-smi": "#!/bin/sh\necho 'Tesla T4, 15360 MiB'\n", "sudo": '#!/bin/sh\nexec "$@"\n'}
    for folder, files in ((venv / "bin", exe), (bins, exe_bins)):
        for name, text in files.items():
            path = folder / name
            path.write_text(text, encoding="utf-8")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
    assets = nvme / "coloc" / "assets"
    assets.mkdir(parents=True)
    for name in ("vmlinux", "rootfs_agent.ext4"):  # the files of the cache drop of an E1 cell
        (assets / name).write_text("", encoding="utf-8")
    cgroup = td / "cgroup"
    cgroup.mkdir()
    (cgroup / "cgroup.controllers").write_text("cpuset cpu io memory pids\n", encoding="utf-8")
    (td / "leak-patterns.txt").write_text("", encoding="utf-8")
    path = f"{bins}{os.pathsep}{os.environ['PATH']}"
    for name in ("sudo", "nvidia-smi"):
        if shutil.which(name, path=path) != str(bins / name):
            raise AssertionError(f"the stand-in {name} is not the one on the path")
    return lane, {"PATH": path, "COPACK_CGROUP_ROOT": str(cgroup), "COPACK_LEAK_PATTERNS_FILE": str(td / "leak-patterns.txt"),
                  "PYTHONDONTWRITEBYTECODE": "1"}


class TestTheLanesChecksOfTestC(unittest.TestCase):
    def setUp(self) -> None:
        self.td = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="c8chk_")))
        self.lane, env = stand_in(self.td)
        self.enterContext(mock.patch.dict(os.environ, env))
        self.enterContext(contextlib.chdir(REPO))  # the lane runs from the repository's root, as the node runs it
        self.table = small_fleets(self.td, 48, (2001,))

    def argv(self, *plan: str) -> list[str]:
        td = self.td
        return ["--harness", "replay", "--runtime", "mock", "--pathfinder", str(self.lane), "--results-dir",
                str(td / "results"), "--raw-dir", str(td / "raw"), "--fleets-table", str(self.table), "--fleet-dir",
                str(td / "fleets"), "--cgroup-root", str(td / "cgroup"), "--drive-mount", str(td / "nvme"),
                "--shm-mount", "/dev/shm", *plan]

    def check_path(self, *plan: str) -> tuple[list[str], list[tuple[str, dict, int]], object]:
        """The run script's own check path, as c8_main runs it before its first call."""
        args = oh.parse_args(self.argv(*plan))
        run = oh.C8Run(args, oh.parse_seeds(args.seeds))
        bad = run.own_checks()
        self.assertEqual(bad, [])
        kinds = run.check_kinds()
        self.outputs = []
        real = oh.call_lane

        def call_lane(*a, **k):
            res = real(*a, **k)
            self.outputs.append(res.stdout or "")
            return res

        with mock.patch.object(oh, "call_lane", call_lane):
            bad = oh.lane_checks(args, kinds)
        return bad, kinds, run

    def assert_the_lane_ran_part_1(self, kinds) -> None:
        """Each call ran the lane's part 1 to its end, and every call with a harness ran the harness's checks."""
        self.assertEqual(len(self.outputs), len(kinds))
        for (label, env, _n), out in zip(kinds, self.outputs):
            self.assertIn("vLLM version: 0.35.0", out, label)
            self.assertIn("HOST CHECK: OK", out, label)
            self.assertIn("CHECKS OK: every check of part 1 has passed", out, label)
            self.assertEqual("PREFLIGHT OK" in out, env.get("COPACK_C_PROBE_ONLY") != "1", (label, out[-1500:]))

    def assert_written_as_the_call_writes(self, run, kinds) -> None:
        calls = run.plan_of(run.seeds[0])
        calls = calls if run.smoke else calls[:1]
        self.assertEqual(len(calls), len(kinds))
        for call, (_label, env, _n) in zip(calls, kinds):
            path = Path(env["COPACK_C_SERVERS_FILE"])
            _env, servers = run.call_env(call, run.fleet_of_call(call) if call["fleet"] else None)
            self.assertEqual(path.read_text(encoding="utf-8"),
                             json.dumps({"schema": oh.C8_SERVERS_SCHEMA, "servers": servers}, indent=1) + "\n")
        self.assertEqual(run.check_files, [Path(env["COPACK_C_SERVERS_FILE"]) for _l, env, _n in kinds])

    def test_the_smokes_five_calls_pass_the_lanes_checks(self) -> None:
        bad, kinds, run = self.check_path("--plan", "c8-smoke", "--corrected-order", "think_as_acting")
        self.assertEqual([label for label, _e, _n in kinds],
                         ["the smoke_full call full", "the smoke_restart call restart",
                          "the smoke_probe_alone call probe_alonea", "the smoke_probe_alone call probe_aloneb",
                          "the smoke_probe_busy call probe_busy"])
        self.assertEqual(bad, [])
        self.assert_the_lane_ran_part_1(kinds)
        self.assertEqual(sum("PREFLIGHT OK" in out for out in self.outputs), 2)  # full and probe_busy run the harness
        self.assert_written_as_the_call_writes(run, kinds)
        # Nothing else is made before the first call: the raw folder holds the five servers files only.
        self.assertEqual(sorted(p.name for p in (self.td / "raw").rglob("*") if p.is_file()),
                         sorted(Path(env["COPACK_C_SERVERS_FILE"]).name for _l, env, _n in kinds))
        self.assertFalse((self.td / "results").exists())

    def test_the_first_cell_of_a_launch_passes_the_lanes_checks(self) -> None:
        bad, kinds, run = self.check_path("--plan", "c8", "--seeds", "2001", "--corrected-order", "think_as_acting")
        self.assertEqual([label for label, _e, _n in kinds], ["the cell call 00"])
        self.assertEqual(bad, [])
        self.assert_the_lane_ran_part_1(kinds)
        self.assert_written_as_the_call_writes(run, kinds)

    def test_a_lane_refusal_names_the_servers_files_that_were_made(self) -> None:
        (self.td / "nvme" / "venv" / "stub" / "vllm" / "__init__.py").write_text("__version__ = '0.34.0'\n",
                                                                                encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = oh.main(self.argv("--plan", "c8", "--seeds", "2001", "--corrected-order", "none"))
        text = out.getvalue()
        self.assertEqual(code, 1, text)
        self.assertIn("vLLM is 0.34.0, and the run needs 0.35.0", text)
        made = sorted(p for p in (self.td / "raw").rglob("*") if p.is_file())
        self.assertEqual(len(made), 1)
        self.assertIn(f"Nothing was started, stopped or removed. Made before the checks: the servers files {made[0]}",
                      text)
        self.assertNotIn("Nothing was made", text)
        self.assertFalse((self.td / "results").exists())


if __name__ == "__main__":
    unittest.main()
