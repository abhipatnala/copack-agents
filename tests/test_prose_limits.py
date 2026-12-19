"""README.md and docs/REPLICATION_GUIDE.md: three sentences that state a limit."""

from __future__ import annotations

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def sentence_with(text: str, words: str) -> str:
    """The sentence of ``text`` that holds ``words``. A sentence ends with a full stop and a space."""
    found = [s for line in text.splitlines() for s in line.split(". ") if words in s]
    if len(found) != 1:
        raise AssertionError(f"{len(found)} sentences hold {words!r}")
    return found[0]


class ProseTest(unittest.TestCase):
    def test_readme_disk_share_is_of_the_drive(self) -> None:
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        self.assertIn("disk usage peaked at `23.9%` of the drive", sentence_with(readme, "23.9%"))

    def test_readme_cut_in_bound_states_its_two_limits(self) -> None:
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        sentence = sentence_with(readme, "bounded to `50 s`")
        self.assertIn("limits who may go ahead, not how long a request waits", sentence)
        self.assertIn("holds only when one helper stamps every request once", sentence)

    def test_guide_says_that_a_fleet_run_owns_its_host(self) -> None:
        guide = (REPO / "docs" / "REPLICATION_GUIDE.md").read_text(encoding="utf-8")
        section = guide[guide.index("### 4.5 "):guide.index("## 5. ")]
        sentence = sentence_with(section, "owns its host")
        self.assertIn("stops every vLLM server on the host", sentence)
        self.assertIn("empties the KV folder", sentence)
        self.assertIn("one experiment on a host at a time", sentence)


if __name__ == "__main__":
    unittest.main()
