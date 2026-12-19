"""The sweep and rvr steps of scripts/run_vllm_part2.sh, run against the stub server.

The test runs the script's own argument parsing and run_sweep function. The
server start (start_vllm) is a stand-in that records the buffer size it was
given; bench() is the script's own and runs the real harness against the stub.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness_sweep_contract import check_common, read_csv  # noqa: E402
from harness_sweep_stub import StubVLLM, no_git_env  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "run_vllm_part2.sh"


def part(text: str, start: str, end: str) -> str:
    return text[text.index(start):text.index(end)]


def files_and_folders(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


class SweepScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stub = StubVLLM(chars_per_token=3.2, max_model_len=28672)
        self.url = self.stub.start()
        self.addCleanup(self.stub.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        (self.tmp / "kvdisk").mkdir()  # kv_root must name a folder

    def run_script(self, args: list[str], env: dict[str, str] | None = None,
                   extra: str = "") -> subprocess.CompletedProcess[str]:
        text = SCRIPT.read_text(encoding="utf-8")
        prog = "\n".join([
            # The script's own settings, switches and argument checks.
            part(text, "set -euo pipefail", "VENV_ACTIVATE=/mnt/nvme/venv/bin/activate"),
            'KV_DIR="$KV_ROOT/coloc/kvcache"',
            # The script's own bench(), run_sweep() and run_steps().
            part(text, "# Every harness call goes through here", "# Checks first"),
            # Stand-ins for the server start and stop. The start is recorded in the real phase only.
            'start_vllm() { CUR_CPU_BYTES="$2"; CUR_EVICT="$3"; '
            'if [[ "$3" == VLLMPhaseAwareCachePolicy ]]; then CUR_EVICT="$4"; fi; '
            'if [[ "${PHASE:-run}" == run ]]; then echo "START $1 $2 $3 $6" >> starts.txt; fi; }',
            'cleanup_vllm() { echo CLEANUP >> starts.txt; }',
            # The harness talks to the stub; the rest of bench() is the script's own.
            'eval "$(declare -f bench | sed "s|vllm_bench |vllm_bench --base-url $STUB_URL |")"',
            extra,
            # The script's own two phases: checks, then the real run with the exit trap.
            text[text.index("# Checks first"):],
        ])
        full_env = {**{k: v for k, v in os.environ.items() if not k.startswith("COPACK_")},
                    "STUB_URL": self.url, "PYTHONPATH": str(REPO), "COPACK_PROVENANCE_FAKE": "1", **no_git_env(),
                    **(env or {})}
        return subprocess.run(["bash", "-c", prog, "run_vllm_part2.sh", *args], cwd=self.tmp, env=full_env,
                              capture_output=True, text=True, timeout=600)

    def test_sweep_starts_one_server_per_cell_with_the_planned_size(self) -> None:
        res = self.run_script(["sweep", "kv_root=kvdisk", "model=stub-model",
                               "--kv-bytes-per-token", "196608", "--ctx-list", "4096",
                               "--sweep-ratios", "0.75", "1.25", "--sweep-repeats", "1",
                               "--sweep-flush-count", "1"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("STAGING-BUFFER SWEEP COMPLETE", res.stdout)
        self.assertNotIn("NOT_REACHED", res.stdout)
        starts = (self.tmp / "starts.txt").read_text(encoding="utf-8").splitlines()
        # The console output of the plan step is a raw log: under raw/, not under results/.
        plan_txt = (self.tmp / "raw/runs/DRY/staging_sweep_plan.txt").read_text(encoding="utf-8")
        # Under results/ are the plan and the rows (and the diff of a tree with uncommitted lines).
        self.assertEqual(sorted(p.name for p in (self.tmp / "results/runs/DRY").iterdir()
                                if not p.name.startswith("patch-")),
                         ["staging_sweep_plan.json", "vllm_staging_sweep.csv"])
        cells = [ln.split() for ln in plan_txt.splitlines() if ln.startswith("CELL ")]
        self.assertEqual(len(cells), 2)
        # The check phase starts no server; the exit trap of the real run stops the last one.
        self.assertEqual(starts, ["START stub-model 2147483648 lru 0.72"]
                         + [f"START stub-model {c[2]} lru 0.72" for c in cells] + ["CLEANUP"])
        self.assertEqual(res.stdout.count("CHECK OK"), 2)
        self.assertLess(res.stdout.index("CHECK OK sweep"), res.stdout.index("CELL 0"))
        _, rows = read_csv(self.tmp / "results/runs/DRY/vllm_staging_sweep.csv")
        self.assertEqual(len(rows), 2)
        for row, cell in zip(rows, cells):
            self.assertEqual(check_common(row), [])
            self.assertEqual((row["cpu_buf_bytes"], row["cell"], row["evict"]), (cell[2], cell[1], "lru"))
            self.assertEqual(row["seed"], 42)

    def test_rvr_uses_one_buffer_of_twice_the_largest_prompt(self) -> None:
        res = self.run_script(["rvr", "kv_root=kvdisk", "model=stub-model", "--kv-bytes-per-token", "196608",
                               "--ctx-list", "4096", "8192", "--sweep-repeats", "1", "--sweep-flush-count", "1"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("RELOAD AGAINST RECOMPUTE PROBE COMPLETE", res.stdout)
        _, rows = read_csv(self.tmp / "results/runs/DRY/vllm_reload_vs_recompute.csv")
        self.assertEqual([r["ctx_tokens"] for r in rows], ["4096", "8192"])
        self.assertEqual({r["buf_ratio"] for r in rows}, {"2.0"})
        self.assertEqual({r["ratio_base"] for r in rows}, {"largest"})

    def test_unknown_step_or_setting_stops_before_any_server_start(self) -> None:
        for args, text in ((["swep"], "unknown step"), (["sweep", "kvroot=x"], "unknown setting")):
            res = self.run_script(args)
            self.assertEqual(res.returncode, 2)
            self.assertIn(text, res.stderr)
            self.assertFalse((self.tmp / "starts.txt").exists())

    def test_no_step_is_the_suite_as_before(self) -> None:
        # A dry run: the checks of the suite's 11 harness calls, and no server start.
        res = self.run_script([], {"COPACK_DRY_RUN": "1"})
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.stdout.count("CHECK OK t4"), 8)
        self.assertEqual(res.stdout.count("CHECK OK stage0b"), 2)
        self.assertEqual(res.stdout.count("CHECK OK salt"), 1)
        self.assertIn("DRY RUN COMPLETE", res.stdout)
        self.assertFalse((self.tmp / "starts.txt").exists())
        self.assertEqual(files_and_folders(self.tmp), ["kvdisk"])

    def test_a_check_that_does_not_say_what_it_checked_fails_the_check_phase(self) -> None:
        # A harness call that exits 0 without its CHECK OK line (a help text, or the line
        # of another mode) has not checked the plan. The stand-in python3 does just that.
        args = ["sweep", "kv_root=kvdisk", "model=stub-model", "--kv-bytes-per-token", "196608"]
        for said in ("usage: vllm_bench [-h]", "CHECK OK salt", "CHECK OK sweep-plan and more", ""):
            for dry in ("1", "0"):
                res = self.run_script(args, {"COPACK_DRY_RUN": dry}, extra=f'python3() {{ echo "{said}"; return 0; }}')
                self.assertEqual(res.returncode, 2, (said, res.stdout))
                self.assertIn("the harness did not check its sweep-plan call", res.stderr)
                self.assertNotIn("DRY RUN COMPLETE", res.stdout)
                self.assertEqual(files_and_folders(self.tmp), ["kvdisk"])

    def test_a_failed_check_stops_a_real_run_before_any_server_start(self) -> None:
        for args, text in ((["sweep", "kv_root=kvdisk", "model=stub-model", "--ctx-list", "4096", "4096",
                             "--kv-bytes-per-token", "196608"], "given twice"),
                           (["sweep", "kv_root=kvdisk", "model=stub-model"], "--kv-bytes-per-token")):
            res = self.run_script(args)
            self.assertEqual(res.returncode, 2, res.stderr)
            self.assertIn(text, res.stderr)
            self.assertEqual(self.stub.requests, [])
            # No start, and no stop either: the exit trap is not set before the checks pass.
            self.assertEqual(files_and_folders(self.tmp), ["kvdisk"])


if __name__ == "__main__":
    unittest.main()
