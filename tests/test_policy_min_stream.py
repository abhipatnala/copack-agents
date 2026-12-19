"""The replay says what its MIN is, names its stream and checks block sizes."""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import benchmarks.kv_replay as kv_replay
from benchmarks.kv_replay import MixedBlockSizes, load_log, replay_min, summarize
from copack_agents.access_log import ACCESS_LOG_ENV, AUX_SUFFIX, BlockAccessLog

from test_policy_access_log import _Req, load_plugin_with_fake_vllm
from test_policy_lib import TEST_SEED, read_jsonl, run_sim


def _write_log(path: Path, sizes: list[int]) -> None:
    """A vLLM-style log: store x, y, z (capacity 2), then demand x and y."""
    log = BlockAccessLog(path, "vllm", 2)
    for block, nbytes in zip("xyz", sizes):
        log.insert(block, agent="a0", nbytes=nbytes)
    log.hit("x", agent="a0", nbytes=sizes[0])
    log.hit("y", agent="a0", nbytes=sizes[1])
    log.close()


class TestWhatMinIs(unittest.TestCase):
    def test_docstring_states_the_three_limits(self) -> None:
        doc = " ".join((kv_replay.__doc__ or "").split())
        for phrase in (
            "least number of misses",
            "ONE recorded stream",
            "same size",
            "Not a bound in bytes",
            "Not a bound in time",
            "Not a bound for another run",
        ):
            self.assertIn(phrase, doc)

    def test_rows_name_the_stream_and_the_unit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run.jsonl"
            run_sim("lru", "fcfs", TEST_SEED, log_path=path)
            (seg,) = load_log(path)
            self.assertEqual(seg.stream, "kv_sim:lru")
            self.assertEqual((seg.sizes, seg.block_bytes), ("uniform", 256 * 56 * 1024))
            for row in summarize(seg, ["lru"]):
                self.assertEqual(row["stream"], "kv_sim:lru")
                self.assertEqual(row["unit"], "block_misses")
                self.assertEqual(row["sizes"], "uniform")



class TestBlockSizes(unittest.TestCase):
    def test_sizes_that_differ_stop_the_replay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mixed.jsonl"
            _write_log(path, [2000, 1000, 1000])
            with self.assertRaises(MixedBlockSizes):
                load_log(path)
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(kv_replay.main([str(path)]), 3)
            self.assertIn("differ in size", err.getvalue())

    def test_sizes_that_differ_warn_when_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mixed.jsonl"
            _write_log(path, [2000, 1000, 1000])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                (seg,) = load_log(path, allow_mixed_sizes=True)
            self.assertEqual(len(caught), 1)
            self.assertIn("not an optimum", str(caught[0].message))
            self.assertEqual((seg.sizes, seg.block_bytes), ("mixed", None))

    def test_known_and_unknown_sizes_together_stop_the_replay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "partly.jsonl"
            _write_log(path, [1000, 0, 1000])
            with self.assertRaises(MixedBlockSizes):
                load_log(path)

    def test_unknown_sizes_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "unknown.jsonl"
            _write_log(path, [0, 0, 0])
            (seg,) = load_log(path)
            self.assertEqual((seg.sizes, seg.block_bytes), ("unknown", None))
            self.assertEqual(replay_min(seg).misses, 0)
            err, out = io.StringIO(), io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
                self.assertEqual(kv_replay.main([str(path), "--policies", "lru"]), 0)
            self.assertIn("block sizes are not known", err.getvalue())
            self.assertIn('"sizes": "unknown"', out.getvalue())

    def test_one_size_is_uniform(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "one.jsonl"
            _write_log(path, [1000, 1000, 1000])
            (seg,) = load_log(path)
            self.assertEqual((seg.sizes, seg.block_bytes), ("uniform", 1000))


class TestHookWritesTheSize(unittest.TestCase):
    """Against the stand-in base class: vLLM's chunk type was not read."""

    def _plugin(self, td: str, log: Path, chunk_bytes: str | None = "4096"):
        mod, Chunk = load_plugin_with_fake_vllm()
        env = {ACCESS_LOG_ENV: str(log), "COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json")}
        if chunk_bytes is not None:
            env["COPACK_KV_CHUNK_BYTES"] = chunk_bytes
        with mock.patch.dict(os.environ, env):
            if chunk_bytes is None:
                os.environ.pop("COPACK_KV_CHUNK_BYTES", None)
            return mod.VLLMPhaseAwareCachePolicy(2), Chunk

    def test_size_written_when_the_chunk_has_one(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "v.jsonl"
            pol, Chunk = self._plugin(td, log)
            for k in (1, 2):
                ch = Chunk()
                ch.nbytes = 4096
                pol.insert(("k", k), ch, _Req("a000", "r1"))
            pol.on_request_access([("k", 1)], _Req("a000", "r2"))
            pol.evict(1, set())
            pol._alog.close()
            self.assertEqual([e["bytes"] for e in read_jsonl(log)[1:]], [4096, 4096, 4096, 4096])
            (seg,) = load_log(log)
            self.assertEqual((seg.sizes, seg.block_bytes), ("uniform", 4096))

    def test_a_run_with_a_log_and_no_chunk_size_does_not_start(self) -> None:
        for unset in (None, "", "  "):
            with tempfile.TemporaryDirectory() as td:
                log = Path(td) / "v.jsonl"
                with self.assertRaises(ValueError) as caught:
                    self._plugin(td, log, chunk_bytes=unset)
                self.assertIn("COPACK_KV_CHUNK_BYTES", str(caught.exception))
                self.assertFalse(log.exists())  # nothing was written

    def test_a_run_with_no_log_needs_no_chunk_size(self) -> None:
        mod, _ = load_plugin_with_fake_vllm()
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json")}):
                os.environ.pop(ACCESS_LOG_ENV, None)
                os.environ.pop("COPACK_KV_CHUNK_BYTES", None)
                self.assertIsNone(mod.VLLMPhaseAwareCachePolicy(2)._alog)

    def test_an_old_log_with_no_size_still_reads_as_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "v.jsonl"
            alog = BlockAccessLog(log, "vllm", 2, block_bytes=0, policy="closed_only")
            alog.insert("k1", agent="a000", req="r1")
            alog.evict("k1")
            alog.close()
            self.assertEqual([e["bytes"] for e in read_jsonl(log)[1:]], [0, 0])
            aux_head = read_jsonl(str(log) + AUX_SUFFIX)[0]
            self.assertEqual(aux_head["bytes"], "per_line_0_is_unknown")
            (seg,) = load_log(log)
            self.assertEqual(seg.sizes, "unknown")

    def test_simulator_log_says_fixed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s.jsonl"
            run_sim("lru", "fcfs", TEST_SEED, log_path=path)
            self.assertEqual(read_jsonl(str(path) + AUX_SUFFIX)[0]["bytes"], "fixed")


if __name__ == "__main__":
    unittest.main()
