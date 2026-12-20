"""The plugin against a stand-in built from the source of vLLM 0.35.0.

The source was read from the wheel, without installing or importing vLLM
(`benchmarks/vllm_standin.py` lists what the stand-in keeps and what it
leaves out). These tests cover the points where the first stand-in of the
tests differed from the source: the manager builds the policy with a
keyword, a chunk is not evictable until its store completes, `retained` is
a read-only property, and a chunk has no size.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from benchmarks.kv_replay import load_log
from benchmarks.vllm_standin import StandInChunk, StandInReq, load_plugin_module
from copack_agents.access_log import ACCESS_LOG_ENV, AUX_SUFFIX

from test_policy_lib import read_jsonl


def _plugin(td: str, mode: str = "closed_only", log: Path | None = None, capacity: int = 8,
            chunk_bytes: str | None = None):
    mod = load_plugin_module()
    env = {"COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json"), "COPACK_POLICY_MODE": mode}
    if log is not None:
        env[ACCESS_LOG_ENV] = str(log)
    if chunk_bytes is not None:
        env["COPACK_KV_CHUNK_BYTES"] = chunk_bytes
    with mock.patch.dict(os.environ, env):
        if log is None:
            os.environ.pop(ACCESS_LOG_ENV, None)
        if chunk_bytes is None:
            os.environ.pop("COPACK_KV_CHUNK_BYTES", None)
        return mod, mod.VLLMPhaseAwareCachePolicy(cache_capacity=capacity)  # keyword, as cpu/manager.py:90


class TestPluginOnSourceShapedBase(unittest.TestCase):
    def test_plugin_extends_the_stand_in_and_takes_the_keyword(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mod, pol = _plugin(td)
            self.assertTrue(mod._HAS_VLLM_035_LRU)
            self.assertEqual(pol.cache_capacity, 8)
            self.assertEqual(pol._core.mode, "closed_only")

    def test_a_chunk_is_not_evictable_until_its_store_completes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, pol = _plugin(td)
            pol.insert(b"k1", StandInChunk(0, ready=False), StandInReq("a0", "r1"))
            pol.insert(b"k2", StandInChunk(1, ready=False), StandInReq("a0", "r1"))
            self.assertIsNone(pol.evict(1, set()))  # both stores are in flight
            self.assertEqual(sorted(pol.chunks), [b"k1", b"k2"])  # None means no change
            pol.chunks[b"k2"].ref_cnt = 0
            pol.mark_evictable(b"k2")
            self.assertEqual([k for k, _ in pol.evict(1, set())], [b"k2"])
            self.assertIsNone(pol.evict(1, set()))

    def test_a_pinned_chunk_is_not_evicted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, pol = _plugin(td)
            for i, k in enumerate((b"k1", b"k2")):
                pol.insert(k, StandInChunk(i), StandInReq("a0", "r1"))
            pol.mark_non_evictable(b"k1")  # a load pins it (cpu/manager.py:275)
            pol.chunks[b"k1"].ref_cnt = 1
            self.assertEqual([k for k, _ in pol.evict(1, set())], [b"k2"])
            self.assertIsNone(pol.evict(1, set()))

    def test_retained_chunks_go_after_unretained_ones(self) -> None:
        """Retention outranks the phase: a retained block of a CLOSED agent
        goes after an unretained block of a live agent."""
        with tempfile.TemporaryDirectory() as td:
            _, pol = _plugin(td)
            pol._core.set_phases_direct({"gone": "CLOSED", "live": "THINKING"})
            pol.insert(b"closed-retained", StandInChunk(0), StandInReq("gone", "r1"))
            pol.insert(b"live", StandInChunk(1), StandInReq("live", "r2"))
            pol.insert(b"closed", StandInChunk(2), StandInReq("gone", "r1"))
            pol.chunks[b"closed-retained"].lease_cnt = 1
            pol.on_retention_changed(b"closed-retained", True)
            got = [k for k, _ in pol.evict(3, set())]
            self.assertEqual(got, [b"closed", b"live", b"closed-retained"])

    def test_protected_keys_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, pol = _plugin(td)
            for i, k in enumerate((b"k1", b"k2", b"k3")):
                pol.insert(k, StandInChunk(i), StandInReq("a0", "r1"))
            self.assertEqual([k for k, _ in pol.evict(1, {b"k1"})], [b"k2"])
            self.assertIsNone(pol.evict(2, {b"k1"}))
            self.assertEqual(sorted(pol.chunks), [b"k1", b"k3"])

    def test_a_key_that_is_never_stored_leaves_no_owner_entry(self) -> None:
        """The manager reports a request's keys before it allocates chunks,
        and a store can fail after that (cpu/manager.py:360-431). The plugin
        must keep no owner for a key that is not in the tier."""
        with tempfile.TemporaryDirectory() as td:
            _, pol = _plugin(td)
            req = StandInReq("a0", "r1")
            pol.insert(b"in-tier", StandInChunk(0), req)
            for i in range(500):
                key = b"offered-%d" % i
                pol.on_request_access(iter([key, b"in-tier"]), StandInReq("a1", "r2"))
                pol.on_request_finished([[key], [b"in-tier"]], set(), set(), StandInReq("a1", "r2"))
            self.assertEqual(sorted(pol._core._owners), [b"in-tier"])
            self.assertEqual(pol._core._owners[b"in-tier"], {"a0", "a1"})
            # A key gets its owner when it is stored.
            pol.insert(b"offered-0", StandInChunk(1), StandInReq("a1", "r2"))
            self.assertEqual(pol._core._owners[b"offered-0"], {"a1"})

    def test_a_chunk_has_no_size_so_the_run_script_must_give_it(self) -> None:
        """ChunkStatus has ref_cnt, lease_cnt, chunk_id and three time and
        use fields, and no size (cpu/policies/base.py:25-63). A run that
        asks for the access log and gives no size does not start."""
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "v.jsonl"
            with self.assertRaises(ValueError) as caught:
                _plugin(td, log=log)
            self.assertIn("COPACK_KV_CHUNK_BYTES", str(caught.exception))
            self.assertFalse(log.exists())
            mod, pol = _plugin(td, log=log, chunk_bytes="14680064")
            self.assertEqual(mod._chunk_nbytes(StandInChunk(0)), 0)
            pol.insert(b"\x01\x02", StandInChunk(0), StandInReq("a0", "r1"))
            pol.on_request_access([b"\x01\x02", b"\x09"], StandInReq("a0", "r2"))
            pol.evict(1, set())
            pol._alog.close()
            lines = read_jsonl(log)
            self.assertEqual(lines[0]["block_bytes"], 14680064)
            self.assertEqual([(e["ev"], e["bytes"]) for e in lines[1:]],
                             [("insert", 14680064), ("hit", 14680064), ("evict", 14680064)])
            self.assertEqual(read_jsonl(str(log) + AUX_SUFFIX)[0]["bytes"], "fixed")
            (seg,) = load_log(log)
            self.assertEqual((seg.sizes, seg.block_bytes), ("uniform", 14680064))


if __name__ == "__main__":
    unittest.main()
