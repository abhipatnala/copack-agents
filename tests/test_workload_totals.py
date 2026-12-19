"""The totals check: a fleet file against its source sessions."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from benchmarks.trace_replay import convert, totals

REPO = Path(__file__).resolve().parent.parent
SAMPLE = REPO / "tests" / "data" / "workload" / "sessions-sample.jsonl"
GOLDEN = REPO / "tests" / "data" / "workload" / "fleet-ghcp-sample-n8-s7.json"


def run_totals(fleet: Path) -> tuple[int, str]:
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(io.StringIO()):
        code = totals.main(["--fleet", str(fleet), "--sessions", str(SAMPLE)])
    return code, out.getvalue()


class TestTotalsTool(unittest.TestCase):
    def test_golden_file_matches_its_sessions(self) -> None:
        code, text = run_totals(GOLDEN)
        self.assertEqual(code, 0, text)
        self.assertIn("8 of 8 agents match", text)
        # The plain session: 11 calls, no cap. Sums as in the raw record.
        self.assertIn("prompt tokens: trace 209,926; each call at most 28,672 - output (0 calls capped) -> 209,926 | file 209,926", text)
        # The session over the cap: 6 calls of about 135,000 tokens each.
        self.assertIn("prompt tokens: trace 817,743; each call at most 28,672 - output (6 calls capped) -> 170,899 | file 170,899", text)

    def test_a_changed_file_is_reported(self) -> None:
        changes = {
            "prompt tokens": lambda a: a["calls"][0].update(prompt_tokens=a["calls"][0]["prompt_tokens"] - 1),
            "idle time": lambda a: a["calls"][1].update(gap_ms=a["calls"][1]["gap_ms"] + 5.0),
            "tool time": lambda a: a["calls"][1]["tool"].update(ms=a["calls"][1]["tool"]["ms"] + 5.0),
            "calls": lambda a: a["calls"].pop(),
        }
        for label, change in changes.items():
            fleet = json.loads(GOLDEN.read_text(encoding="utf-8"))
            change(fleet["agents"][0])
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "fleet.json"
                path.write_text(json.dumps(fleet), encoding="utf-8")
                code, text = run_totals(path)
            self.assertEqual(code, 1, label)
            self.assertIn("7 of 8 agents match", text)
            self.assertRegex(text, rf"agent t0000 .* MISMATCH: .*{label}")

    def test_a_file_with_a_horizon_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fleet.json"
            with redirect_stdout(io.StringIO()):
                convert.main(["--sessions", str(SAMPLE), "--window-start", "2026-06-01T00:00:00Z",
                              "--window-s", "86400", "--n", "8", "--seed", "7",
                              "--horizon-s", "86400", "--out", str(path)])
            self.assertEqual(run_totals(path)[0], 2)


if __name__ == "__main__":
    unittest.main()
