"""The stats file at the plugin's start.

With the access log off, the stats file of COPACK_POLICY_STATS_OUT is the one
file on a server's side that names the level it took. The plugin writes it
once when the server builds it, with the mode and counts of 0, then at the
first eviction call that returns victims, and then at every 25th such call.
So a server that never evicts leaves a file too, and 0 evictions in the file
means that no eviction call returned victims. Each write goes to `<path>.tmp` and is moved
into place, so a write that is cut short leaves the file of the write before.
The tests build the plugin against the stand-in base; vLLM is not run.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from benchmarks.vllm_standin import StandInChunk, StandInReq

from test_policy_hold_env import HOLD_RELOAD_ENV, start_plugin

# The stats keys of the base, and the two new keys (one of them only for ttl_hold).
BASE_KEYS = {"mode", "inserts", "touches", "evictions", "evicted_closed", "evicted_idle", "evicted_unknown",
             "evicted_thinking", "evicted_acting", "evicted_shared", "phase_reloads",
             "evict_calls", "evict_ns_total", "evict_ns_max", "evict_ns_last"}


class TestTheFileAtTheStart(unittest.TestCase):
    def test_the_build_writes_the_mode_and_zero_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for mode in ("phase_eta_v1", "lru_logged", "think_as_acting", "ttl_hold", "closed_only"):
                out = Path(td) / f"stats-{mode}.json"
                start_plugin(td, mode, COPACK_POLICY_STATS_OUT=str(out))
                stats = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(stats["mode"], mode)
                want = BASE_KEYS | {"evicted_stale_table"} | ({"hold_reload_s_per_block"} if mode == "ttl_hold" else set())
                self.assertEqual(set(stats), want, mode)
                for key in want - {"mode", "hold_reload_s_per_block"}:
                    self.assertEqual(stats[key], 0, f"{mode} {key}")

    def test_the_old_name_of_the_variable_works_too(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats.json"
            start_plugin(td, "lru_logged", COLOC_POLICY_STATS_OUT=str(out))
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["mode"], "lru_logged")

    def test_the_ttl_hold_file_names_the_constant_at_the_start(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats.json"
            start_plugin(td, "ttl_hold", COPACK_POLICY_STATS_OUT=str(out), **{HOLD_RELOAD_ENV: "0.0225"})
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["hold_reload_s_per_block"], 0.0225)

    def test_no_variable_writes_no_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            start_plugin(td, "phase_eta_v1")
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_a_start_that_fails_writes_no_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats.json"
            for env in ({"COPACK_POLICY_MODE": "no_such_level"}, {HOLD_RELOAD_ENV: "0"}):
                mode = env.pop("COPACK_POLICY_MODE", "ttl_hold")
                with self.assertRaises(ValueError):
                    start_plugin(td, mode, COPACK_POLICY_STATS_OUT=str(out), **env)
                self.assertFalse(out.exists(), env)

    def test_a_folder_that_cannot_be_written_does_not_stop_the_start(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pol = start_plugin(td, "phase_eta_v1", COPACK_POLICY_STATS_OUT=str(Path(td) / "no" / "such" / "s.json"))
            self.assertEqual(pol._core.mode, "phase_eta_v1")

    def test_the_file_is_written_at_the_first_call_and_at_each_25th_and_not_between(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats.json"
            pol = start_plugin(td, "phase_eta_v1", COPACK_POLICY_STATS_OUT=str(out))
            req = StandInReq("a0", "r")
            for i in range(50):
                pol.insert(b"k%d" % i, StandInChunk(i), req)
                self.assertEqual(len(pol.evict(1, set())), 1)
                stats = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(stats["evictions"], 1 if i < 24 else 25 if i < 49 else 50, i)
            self.assertEqual(stats["inserts"], 0)  # the plugin's own books do not count inserts
            self.assertEqual(stats["evict_calls"], 50)
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["stats.json"])  # no .tmp stays


class TestTheFirstEvictionCall(unittest.TestCase):
    """A server can stop before its 25th eviction call, and nothing is
    written at a stop. The write at the first call that returns victims makes
    0 evictions in the file mean that no call returned any."""

    LEVELS = ("phase_eta_v1", "ttl_hold", "think_as_acting", "lru_logged", "closed_only")

    def _calls(self, pol: Any, calls: int, blocks: int = 4, first: int = 0) -> list[Any]:
        """`calls` eviction calls of `blocks` blocks each; returns the victims."""
        req = StandInReq("a0", "r")
        victims: list[Any] = []
        for c in range(first, first + calls):
            for b in range(blocks):
                pol.insert(b"k%d-%d" % (c, b), StandInChunk(c * blocks + b), req)
            victims.extend(key for key, _ in pol.evict(blocks, set()))
        return victims

    def test_a_server_with_1_24_and_25_calls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for mode in self.LEVELS:
                for calls, in_file in ((1, 4), (24, 4), (25, 100)):
                    out = Path(td) / f"stats-{mode}-{calls}.json"
                    pol = start_plugin(td, mode, COPACK_POLICY_STATS_OUT=str(out))
                    self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["evictions"], 0)
                    self._calls(pol, 1)
                    after_first = json.loads(out.read_text(encoding="utf-8"))
                    self.assertEqual(after_first["evictions"], 4, f"{mode} {calls}")
                    # The write comes after the timer: the file holds the whole time of the first call.
                    self.assertEqual((after_first["evict_calls"], after_first["evict_ns_total"]),
                                     (1, pol._core.timing["evict_ns_total"]), mode)
                    self._calls(pol, calls - 1, first=1)
                    stats = json.loads(out.read_text(encoding="utf-8"))
                    self.assertEqual(pol._core.stats["evictions"], 4 * calls, f"{mode} {calls}")
                    self.assertEqual(stats["evictions"], in_file, f"{mode} {calls}")
                    self.assertGreater(stats["evictions"], 0, f"{mode} {calls}")

    def test_a_call_that_returns_no_victims_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats.json"
            pol = start_plugin(td, "phase_eta_v1", COPACK_POLICY_STATS_OUT=str(out))
            at_start = out.read_text(encoding="utf-8")
            self.assertIsNone(pol.evict(1, set()))  # nothing to evict
            self.assertEqual(pol.evict(0, set()), [])
            pol.insert(b"held", StandInChunk(0), StandInReq("a0", "r"))
            self.assertIsNone(pol.evict(1, {b"held"}))  # the one block is protected
            self.assertEqual(pol._core.timing["evict_calls"], 2)
            self.assertEqual(out.read_text(encoding="utf-8"), at_start)
            self.assertEqual(json.loads(at_start)["evictions"], 0)
            # The first call that does return a victim writes, whatever came before it.
            self.assertEqual(len(pol.evict(1, set())), 1)
            stats = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual((stats["evictions"], stats["evict_calls"]), (1, 3))

    def test_no_stats_path_writes_no_file_at_any_call(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pol = start_plugin(td, "phase_eta_v1")
            self.assertEqual(len(self._calls(pol, 26)), 104)
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_a_first_write_that_fails_does_not_harm_the_call(self) -> None:
        """The file then keeps the counts of the start until the write of
        the 25th call: a failed write is not tried again before that."""
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats.json"
            pol = start_plugin(td, "phase_eta_v1", COPACK_POLICY_STATS_OUT=str(out))
            with mock.patch("os.replace", side_effect=OSError("no move")):
                self.assertEqual(len(self._calls(pol, 1)), 4)
            self.assertEqual(pol._core.stats["evictions"], 4)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["evictions"], 0)
            self._calls(pol, 23, first=1)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["evictions"], 0)
            self._calls(pol, 1, first=24)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["evictions"], 100)
            # A folder that cannot be written: every call still returns its victims.
            lost = start_plugin(td, "phase_eta_v1", COPACK_POLICY_STATS_OUT=str(Path(td) / "no" / "such" / "s.json"))
            self.assertEqual(len(self._calls(lost, 26)), 104)

    def test_the_stats_file_changes_no_victim_and_no_count(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for mode in self.LEVELS:
                env = {"COPACK_POLICY_STATS_OUT": str(Path(td) / f"stats-{mode}.json")}
                with_file, without = start_plugin(td, mode, **env), start_plugin(td, mode)
                for pol in (with_file, without):
                    pol._core.set_phases_direct({"a0": "IDLE", "a1": "CLOSED", "a2": "THINKING"})
                    for i in range(40):
                        pol.insert(b"k%d" % i, StandInChunk(i), StandInReq(f"a{i % 3}", f"r{i}"))
                self.assertEqual([[key for key, _ in with_file.evict(n, set())] for n in (1, 3, 2, 5, 1)],
                                 [[key for key, _ in without.evict(n, set())] for n in (1, 3, 2, 5, 1)], mode)
                self.assertEqual(with_file._core.stats, without._core.stats, mode)
                self.assertEqual(with_file._core.table_stats, without._core.table_stats, mode)


class TestAWriteThatIsCutShort(unittest.TestCase):
    def _evict_25(self, pol: Any) -> None:
        req = StandInReq("a0", "r")
        for i in range(25):
            pol.insert(b"k%d" % i, StandInChunk(i), req)
            self.assertEqual(len(pol.evict(1, set())), 1)

    def test_a_write_that_stops_half_way_leaves_the_file_of_the_write_before(self) -> None:
        """The stand-in for a server killed in a write: the write puts half
        of its text on the disk and stops. The stats file is still the whole
        file of the start, and the eviction call that wrote is not harmed."""
        def half(path: Path, text: str, encoding: str = "utf-8") -> int:
            with open(path, "w", encoding=encoding) as fh:
                fh.write(text[: len(text) // 2])
            raise OSError("cut short")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats.json"
            pol = start_plugin(td, "phase_eta_v1", COPACK_POLICY_STATS_OUT=str(out))
            at_start = out.read_text(encoding="utf-8")
            with mock.patch.object(Path, "write_text", autospec=True, side_effect=half):
                self._evict_25(pol)
            self.assertEqual(pol._core.stats["evictions"], 25)
            self.assertEqual(out.read_text(encoding="utf-8"), at_start)
            self.assertEqual(json.loads(at_start)["evictions"], 0)
            # The half-written text is beside the file, not in it.
            half_text = (Path(td) / "stats.json.tmp").read_text(encoding="utf-8")
            self.assertTrue(0 < len(half_text) < len(at_start))

    def test_a_move_that_fails_leaves_the_file_of_the_write_before(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats.json"
            pol = start_plugin(td, "phase_eta_v1", COPACK_POLICY_STATS_OUT=str(out))
            at_start = out.read_text(encoding="utf-8")
            with mock.patch("os.replace", side_effect=OSError("no move")):
                self._evict_25(pol)
            self.assertEqual(out.read_text(encoding="utf-8"), at_start)
            # The next write that can move puts the new counts in place.
            self._evict_25(pol)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["evictions"], 50)


if __name__ == "__main__":
    unittest.main()
