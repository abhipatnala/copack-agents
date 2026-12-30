"""CHANGELOG.md: check that the static deadline-key limit sentence stays explicit."""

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
    def test_release_notes_cut_in_bound_states_its_two_limits(self) -> None:
        changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
        sentence = sentence_with(changelog, "bounded to `50 s`")
        self.assertIn("limits who may go ahead, not how long a request waits", sentence)
        self.assertIn("holds only when one helper stamps every request once", sentence)


if __name__ == "__main__":
    unittest.main()
