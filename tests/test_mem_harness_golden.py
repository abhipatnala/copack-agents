"""The golden file's page cache is read and held by the harness, outside the sandbox cgroup."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchmarks import mem_harness as mh
from tests.test_mem_harness_common import MockRun


class GoldenPinTest(unittest.TestCase):
    def test_pin_maps_and_reports_the_whole_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            g = Path(td) / "mem.golden"
            g.write_bytes(b"\x01" * (8 * 1024 * 1024))
            pin = mh.GoldenPin(g)
            try:
                self.assertEqual(pin.size, 8 * 1024 * 1024)
                self.assertEqual(pin.rss_mb(), 8.0)
            finally:
                pin.close()

    def test_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            g = Path(td) / "mem.golden"
            g.write_bytes(b"")
            pin = mh.GoldenPin(g)
            self.assertEqual(pin.rss_mb(), 0.0)
            pin.close()

    def test_rss_reads_only_the_pinned_file(self) -> None:
        smaps = (
            "7f0000000000-7f0000800000 r--s 00000000 00:2a 11 /data/golden/mem.golden\n"
            "Size:               8192 kB\nRss:                6144 kB\n"
            "7f0000800000-7f0000900000 r--p 00000000 00:2a 12 /data/other\n"
            "Rss:                1024 kB\n"
        )
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "self").mkdir()
            (Path(td) / "self" / "smaps").write_text(smaps)
            pin = mh.GoldenPin.__new__(mh.GoldenPin)
            pin.path = Path("/data/golden/mem.golden")
            self.assertEqual(pin.rss_mb(proc_root=td), 6.0)

    def test_mock_run_records_where_the_cache_is_charged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            last = MockRun(td, "--golden-cache", "host").run().csv_rows()[-1]
            self.assertEqual(last["golden_cache"], "host")
            # The mock golden file is one 4 KiB page.
            self.assertEqual(last["golden_pin_rss_mb"], "0.0")
            self.assertTrue(float(last["golden_pin_rss_mb"]) >= 0.0)


if __name__ == "__main__":
    unittest.main()
