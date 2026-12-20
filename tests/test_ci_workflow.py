""".github/workflows/ci.yml: the compile step and the comment on the checkout depth.

The compile step is run here as a shell script, in a folder made for the test.
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CI = REPO / ".github" / "workflows" / "ci.yml"
COMPILE_STEP = "Compile-check all Python modules"
FOLDERS = ("copack_agents", "benchmarks", "analysis", "tests")


def step_script(workflow: str, name: str) -> str:
    """The `run:` text of the step with this name, for a one-line value and for a `|` block."""
    lines = workflow.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == f"- name: {name}")
    indent = len(lines[start]) - len(lines[start].lstrip())
    body = []
    for line in lines[start + 1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        body.append(line)
    at = next(i for i, line in enumerate(body) if line.strip().startswith("run:"))
    value = body[at].strip()[len("run:"):].strip()
    if value != "|":
        return value + "\n"
    block = body[at + 1:]
    depth = min(len(line) - len(line.lstrip()) for line in block if line.strip())
    return "".join(line[depth:] + "\n" for line in block)


class CiWorkflowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.text = CI.read_text(encoding="utf-8")

    def run_compile_step(self, missing: str | None) -> subprocess.CompletedProcess[str]:
        script = step_script(self.text, COMPILE_STEP)
        with tempfile.TemporaryDirectory() as tmp:
            for folder in FOLDERS:
                if folder != missing:
                    (Path(tmp) / folder).mkdir()
                    (Path(tmp) / folder / "ok.py").write_text("x = 1\n", encoding="utf-8")
            # The workflow runs a step with `bash -e`.
            return subprocess.run(["bash", "-e", "-c", script], cwd=tmp, capture_output=True, text=True, timeout=120)

    def test_compile_step_names_the_four_folders(self) -> None:
        script = step_script(self.text, COMPILE_STEP)
        self.assertIn("python3 -m compileall -q " + " ".join(FOLDERS), script)

    def test_compile_step_passes_when_every_folder_is_there(self) -> None:
        r = self.run_compile_step(None)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_compile_step_fails_when_a_folder_is_missing(self) -> None:
        for folder in FOLDERS:
            with self.subTest(missing=folder):
                r = self.run_compile_step(folder)
                self.assertNotEqual(r.returncode, 0, r.stdout)
                self.assertIn(f"missing folder: {folder}", r.stderr)

    def test_fetch_depth_comment_gives_the_reason_that_holds(self) -> None:
        lines = self.text.splitlines()
        at = next(i for i, line in enumerate(lines) if line.strip() == "fetch-depth: 0")
        comment = lines[at - 1].strip()
        self.assertTrue(comment.startswith("#"), comment)
        self.assertIn("commit id", comment)
        self.assertNotIn("git show", comment)
        self.assertNotIn("Tests read", comment)


if __name__ == "__main__":
    unittest.main()
