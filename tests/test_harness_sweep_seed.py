"""The run seed (contract 4d) in benchmarks/vllm_bench.py and its two run scripts."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness_sweep_stub import StubVLLM, request_line, run_harness  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = [REPO / "scripts" / "run_vllm_suite.sh", REPO / "scripts" / "run_vllm_part2.sh"]


def t4_requests(extra: list[str]) -> list[str]:
    stub = StubVLLM()
    base_url = stub.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            rc, _ = run_harness([
                "--model", "stub-model", "--base-url", base_url, "--mode", "t4",
                "--phase-map", str(Path(tmp) / "phases.json"),
                "--out-csv", str(Path(tmp) / "t4.csv"), *extra,
            ])
    finally:
        stub.stop()
    assert rc == 0, rc
    return sorted(request_line(r) for r in stub.requests if r["method"] == "POST")


class SeedTests(unittest.TestCase):
    def test_default_seed_is_42_and_the_stream_repeats(self) -> None:
        default = t4_requests([])
        self.assertEqual(len(default), 96)
        self.assertEqual(default, t4_requests(["--seed", "42"]))

    def test_another_seed_changes_the_trace(self) -> None:
        self.assertNotEqual(t4_requests(["--seed", "7"]), t4_requests(["--seed", "42"]))


class ScriptSeedTests(unittest.TestCase):
    def test_scripts_parse(self) -> None:
        for script in SCRIPTS:
            subprocess.run(["bash", "-n", str(script)], check=True)

    def test_scripts_set_the_seed_and_the_hash_seed(self) -> None:
        for script in SCRIPTS:
            text = script.read_text(encoding="utf-8")
            lines = text.splitlines()
            self.assertIn('SEED="${COPACK_SEED:-42}"', lines, script.name)
            self.assertIn("export PYTHONHASHSEED=0", lines, script.name)
            # The hash seed is set before the server or the harness can start.
            self.assertLess(lines.index("export PYTHONHASHSEED=0"), lines.index("start_vllm() {"))
            # Each harness call is in bench(), and bench() passes the seed.
            calls = [ln for ln in lines if re.search(r"benchmarks\.vllm_bench", ln)]
            self.assertEqual(len(calls), 1, script.name)
            self.assertIn('--seed "$SEED"', calls[0], script.name)


if __name__ == "__main__":
    unittest.main()
