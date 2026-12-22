"""The GPU KV memory that a vLLM 0.35.0 server prints, as the lane's check and the harness's row read it.

vLLM 0.35.0 prints one of two lines in determine_available_memory (vllm/v1/worker/gpu_worker.py of its wheel):
  - with --kv-cache-memory (kv_cache_memory_bytes), the message of :767-779, logged at :779, and it returns at :780;
  - without the flag, "Available KV cache memory: %s GiB" at :866-868, after its memory profiling.
Both sizes are format_gib(b) = f"{round(b / GiB_bytes, 2)}" (vllm/utils/mem_utils.py:31-32), GiB_bytes = 1 << 30
(vllm/utils/mem_constants.py:18). Every E1 call and every server of test C runs with the flag, so the first line is
the one that a launch's server prints.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_w2_colo import L4_KV, L4_LINE, block, run_bash  # noqa: E402

from benchmarks import messy_real_world_stress as harness  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LANE = REPO / "scripts" / "run_fc_colo_pathfinder.sh"
GIB = 1 << 30
PREFIX = "(EngineCore pid=5800) INFO 12-22 21:00:00 [gpu_worker.py:779] "


def format_gib(b: int) -> str:
    """vllm/utils/mem_utils.py:31-32 of the wheel."""
    return f"{round(b / GIB, 2)}"


def flag_line(free_bytes: int, kv_bytes: int) -> str:
    """The message of vllm/v1/worker/gpu_worker.py:767-778 of the wheel, word for word, as logger.info prints it."""
    msg = (
        f"Initial free memory {format_gib(free_bytes)} "
        f"GiB, reserved {format_gib(kv_bytes)} GiB memory for "
        "KV Cache as specified by kv_cache_memory_bytes config and "
        "skipped memory profiling. This does not respect the "
        "gpu_memory_utilization config. Only use kv_cache_memory_bytes "
        "config when you want manual control of KV cache memory "
        "size. If OOM'ed, check the difference of initial free "
        "memory between the current run and the previous run "
        "where kv_cache_memory_bytes is suggested and update it "
        "correspondingly."
    )
    return PREFIX + msg + "\n"


FREE = 14_582_000_000  # the free memory of a GPU at the start: any size; the check reads only the reserved size
FLAG_LINE = flag_line(FREE, L4_KV)
# The old reader: the profiling line only.
OLD_RE = re.compile(r"Available KV cache memory: ([0-9]+(?:\.[0-9]+)?) GiB")


class TestTheTwoLines(unittest.TestCase):
    def test_the_asked_bytes_pass_the_one_percent_rule_through_the_printed_gib(self) -> None:
        self.assertEqual(L4_KV, 4_305_704_714)
        self.assertEqual(format_gib(L4_KV), "4.01")
        printed = float(format_gib(L4_KV)) * GIB
        self.assertLessEqual(abs(printed - L4_KV), 0.01 * L4_KV)
        # round() to two decimals moves a size by at most 0.005 GiB, which is below 1% for any size above 0.5 GiB.
        self.assertLess(0.005 * GIB, 0.01 * 0.5 * GIB + 1)
        self.assertIn("reserved 4.01 GiB memory for KV Cache as specified by kv_cache_memory_bytes", FLAG_LINE)

    def test_the_old_reader_finds_no_size_in_the_line_of_a_server_with_the_flag(self) -> None:
        self.assertEqual(OLD_RE.findall(FLAG_LINE), [])

    def test_the_harness_reads_both_lines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "server.log"
            for text, gib in ((FLAG_LINE, 4.01), (L4_LINE, 4.01), (flag_line(FREE, 3 * GIB), 3.0),
                              (L4_LINE + flag_line(FREE, 3 * GIB), 3.0), (flag_line(FREE, 3 * GIB) + L4_LINE, 4.01)):
                log.write_text("INFO start\n" + text + "INFO ready\n", encoding="utf-8")
                got = harness.read_kv_memory(str(log), os.stat(log).st_mtime - 1, L4_KV)
                self.assertEqual(got["kv_memory_log_gib"], gib, text)
                self.assertEqual(got["kv_memory_ok"], int(gib == 4.01), text)
            log.write_text("INFO start\nINFO ready\n", encoding="utf-8")
            self.assertEqual(harness.read_kv_memory(str(log), os.stat(log).st_mtime - 1, L4_KV)["kv_memory_ok"], "")

    def test_the_lanes_check_of_an_e1_server_reads_both_lines(self) -> None:
        check = block(LANE.read_text(encoding="utf-8"), "# The GPU KV memory: the server's own log line against the flag.",
                      "# End of the KV memory check.")
        with tempfile.TemporaryDirectory() as td:
            log, out = Path(td) / "server.log", Path(td) / "kv.txt"
            for text, ok in ((FLAG_LINE, True), (L4_LINE, True), (flag_line(FREE, 3 * GIB), False),
                             (flag_line(FREE, int(L4_KV * 1.012)), False), (flag_line(FREE, int(L4_KV * 1.008)), True)):
                log.write_text("INFO start\n" + text + "INFO ready\n", encoding="utf-8")
                if out.exists():
                    out.unlink()
                res = run_bash(check + "echo passed\n", KV_MEM=str(L4_KV), SERVER_LOG=str(log), KV_MEM_OUT=str(out))
                self.assertEqual(res.returncode == 0, ok, text + res.stderr)
                if ok:  # the lane writes the printed GiB to its kv_memory file, as before
                    self.assertRegex(out.read_text(encoding="utf-8"), r"^4\.0[0-9]\n$")
                    self.assertIn("in its log line, " + str(L4_KV) + " bytes asked for: within 1%.", res.stdout)
                else:
                    self.assertIn(f"the flag asked for {L4_KV} bytes. That is not within 1%. Stopping.", res.stderr)

    def test_the_lane_reads_the_same_two_lines_for_an_e1_server_and_for_each_server_of_test_c(self) -> None:
        text = LANE.read_text(encoding="utf-8")
        pattern = ("grep -o -E 'Available KV cache memory: [0-9.]+ GiB|reserved [0-9.]+ GiB memory for KV Cache as "
                   "specified by kv_cache_memory_bytes'")
        self.assertEqual(text.count(pattern), 2)
        self.assertIn('gib="$(' + pattern + ' "${C8_LOGS[$i]}"', text)
        self.assertIn('KV_GIB="$(' + pattern + ' "$SERVER_LOG"', text)
        self.assertNotIn("awk '{print $5}'", text)  # the old reader's word count of the profiling line
        # One pipeline for both, whose number is the GiB of the last of the two lines.
        line = flag_line(FREE, 3 * GIB) + L4_LINE + FLAG_LINE
        res = subprocess.run(["bash", "-c", pattern + ' "$1" | tail -n 1 | grep -o -E \'[0-9.]+\' | head -n 1', "x",
                              "/dev/stdin"], input=line, capture_output=True, text=True, check=False)
        self.assertEqual(res.stdout, "4.01\n", res.stderr)


if __name__ == "__main__":
    unittest.main()
