"""CgroupV2Controller.spawn_in_cgroup: the doc text says who checks the path of a raw log."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from copack_agents.cgroup import CgroupV2Controller

REPO = Path(__file__).resolve().parent.parent


class RawLogDocTextTest(unittest.TestCase):
    def test_doc_text_names_who_checks_the_path(self) -> None:
        doc = " ".join((CgroupV2Controller.spawn_in_cgroup.__doc__ or "").split())
        self.assertIn("This function does not check where the file is", doc)
        self.assertIn("The caller takes the path from the raw-folder helper, which refuses results/", doc)
        self.assertIn("copack_check_raw_dir", doc)
        # The helper that the doc text names is in the repo.
        helper = (REPO / "scripts" / "copack_env.sh").read_text(encoding="utf-8")
        self.assertIn("copack_check_raw_dir() {", helper)

    def test_raw_log_still_takes_any_path(self) -> None:
        # The function stays as it is: the rule is the caller's.
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "results" / "x.log"
            log.parent.mkdir()
            proc = CgroupV2Controller("cg", 1 << 30, mock=True).spawn_in_cgroup(["true"], raw_log=log)
            self.assertEqual(proc.wait(timeout=30), 0)
            self.assertTrue(log.exists())


if __name__ == "__main__":
    unittest.main()
