"""Read by pytest only. The suite's own runner is unittest (`make check`), which does not read this file.

unittest runs the functions of unittest.addModuleCleanup when the tests of one
file are over. pytest does not run them. The stubs of the fleet harness tests
(harness_fleet_stubs.install) put the harness module back with such a
clean-up, so a run under pytest must run them too. Without this file, a test
of the real harness that pytest runs after a stub test runs on the stubs.
"""

from __future__ import annotations

import unittest
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True, scope="module")
def _unittest_module_cleanups() -> Iterator[None]:
    yield
    unittest.case.doModuleCleanups()
