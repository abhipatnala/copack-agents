"""Block access log (schema copack-access-log/1) and its sidecar. Simulator-only: no GPU run here."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import benchmarks.kv_sim_server as srvmod
import copack_agents.vllm_phase_policy as real_policy_mod
from benchmarks.workloads import PROFILES
from copack_agents.access_log import ACCESS_LOG_ENV, AUX_SUFFIX, BlockAccessLog, block_id_for_key
from copack_agents.leak_check import LEAK_PATTERNS_FILE_ENV

from test_policy_lib import check_main_log, read_jsonl, run_sim

GOLDEN = Path(__file__).resolve().parent / "test_policy_golden_df43d56.jsonl"


class TestHookOffByDefault(unittest.TestCase):
    def test_no_file_and_no_log_object_when_unset(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ACCESS_LOG_ENV, None)
            self.assertIsNone(BlockAccessLog.from_env("kv_sim", 4))
            with tempfile.TemporaryDirectory() as td:
                srv = srvmod.CalibratedNVMeKVServer(
                    profile=PROFILES["qwen25_7b_a100"], cpu_kv_gb=3.0, nvme_dir=td, mock_io=True)
                self.assertIsNone(srv._alog)
                srv.run_turn("a000", 4096, 1024, 8)
                srv.close()
                self.assertEqual(os.listdir(td), [])

    def test_default_run_matches_df43d56_summary(self) -> None:
        """The summaries in the data file were made by running this same
        driver against a checkout of df43d56 (seed 7, 5 policies x 2
        schedulers). With the hook off the branch must give the same rows."""
        rows = read_jsonl(GOLDEN)
        self.assertEqual(len(rows), 10)
        for want in rows:
            got = run_sim(want["policy"], want["sched"], want["seed"])
            got = {"policy": want["policy"], "sched": want["sched"], "seed": want["seed"], **got}
            self.assertEqual(got, want, f"{want['policy']}+{want['sched']}")

    def test_log_on_gives_the_same_summary(self) -> None:
        """Turning the log on must not change what the simulator does."""
        rows = {(r["policy"], r["sched"]): r for r in read_jsonl(GOLDEN)}
        with tempfile.TemporaryDirectory() as td:
            for pol in ("lru", "arc", "auto_belady"):
                for sch in ("fcfs", "priority"):
                    got = run_sim(pol, sch, 7, log_path=Path(td) / f"{pol}-{sch}.jsonl")
                    want = {k: v for k, v in rows[(pol, sch)].items() if k not in ("policy", "sched", "seed")}
                    self.assertEqual(got, want, f"{pol}+{sch}")


class TestSimulatorLog(unittest.TestCase):
    def _run(self, policy: str, sched: str = "priority", seed: int = 7, **kw):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        path = Path(td.name) / "access.jsonl"
        summ = run_sim(policy, sched, seed, log_path=path, **kw)
        return summ, read_jsonl(path), read_jsonl(str(path) + AUX_SUFFIX)

    def test_lines_follow_the_contract_and_counts_match(self) -> None:
        for pol in ("lru", "arc", "auto_belady"):
            summ, main, aux = self._run(pol)
            c = check_main_log(main)
            self.assertEqual(main[0]["source"], "kv_sim")
            self.assertEqual(main[0]["capacity_blocks"], 219)
            self.assertEqual(main[0]["block_bytes"], 256 * 56 * 1024)
            # A reload line is a live miss, except where the sidecar marks it
            # as a store from the GPU tier (the simulator's ARC only: it can
            # evict a block that is also in the GPU tier).
            stores = sum(1 for a in aux if a["ev"] == "store")
            if pol != "arc":
                self.assertEqual(stores, 0, pol)
            self.assertEqual(c["hit_cpu"], summ["cpu_hit_blocks"], pol)
            self.assertEqual(c["reload"] - stores, summ["nvme_hit_blocks"], pol)
            for a in aux:
                self.assertIn("after", a)
            self.assertEqual(c["hit_gpu"], summ["gpu_hit_blocks"], pol)
            self.assertGreater(c["evict"], 0)
            self.assertEqual(aux[0]["schema"], "copack-access-aux/1")
            self.assertEqual(aux[0]["policy"], pol)

    def test_sidecar_has_remove_and_phase_lines(self) -> None:
        summ, main, aux = self._run("lru")
        removes = [a for a in aux if a["ev"] == "remove"]
        phases = [a for a in aux if a["ev"] == "phase"]
        # Exclusive CPU tier: every CPU hit and every reload takes the block out.
        self.assertEqual(len(removes), summ["cpu_hit_blocks"] + summ["nvme_hit_blocks"])
        self.assertGreater(len(phases), 96)  # at least one per turn
        seen = set()
        last_t = 0.0
        for a in aux[1:]:
            self.assertGreaterEqual(a["t"], last_t)
            last_t = a["t"]
            if a["ev"] == "phase":
                for aid, ent in a["agents"].items():
                    seen.add(aid)
                    self.assertIn(ent["phase"], ("THINKING", "ACTING", "IDLE", "CLOSED"))
        self.assertEqual(len(seen), 16)
        first_meta = next(a["meta"] for a in phases if a["meta"])
        self.assertIn("priority_enabled", first_meta)

    def test_arc_keeps_the_block_on_a_cpu_hit(self) -> None:
        """The simulator's ARC has no remove, so the sidecar has a remove
        line for a reload only."""
        summ, _, aux = self._run("arc")
        removes = [a for a in aux if a["ev"] == "remove"]
        self.assertEqual(len(removes), summ["nvme_hit_blocks"])

    def test_env_variable_turns_the_hook_on(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "env.jsonl"
            with mock.patch.dict(os.environ, {ACCESS_LOG_ENV: str(path)}):
                summ = run_sim("lru", "fcfs", 8)
            c = check_main_log(read_jsonl(path))
            self.assertEqual(c["reload"], summ["nvme_hit_blocks"])
            self.assertTrue(Path(str(path) + AUX_SUFFIX).exists())

    def test_two_segments_in_one_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "two.jsonl"
            run_sim("lru", "fcfs", 7, log_path=path)
            run_sim("lru", "fcfs", 8, log_path=path)
            lines = read_jsonl(path)
            starts = [i for i, e in enumerate(lines) if e["ev"] == "start"]
            self.assertEqual(len(starts), 2)
            check_main_log(lines[: starts[1]])
            check_main_log(lines[starts[1]:])

    def test_capacity_of_one_block(self) -> None:
        summ, main, _ = self._run("lru", cpu_kv_gb=0.001)
        self.assertEqual(main[0]["capacity_blocks"], 1)
        c = check_main_log(main)
        self.assertEqual(c["reload"], summ["nvme_hit_blocks"])


class TestWriterRules(unittest.TestCase):
    def test_insert_after_evict_is_written_as_reload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "w.jsonl"
            log = BlockAccessLog(path, "vllm", 2)
            log.insert("b1", agent="a0", req="r1")
            log.evict("b1")
            log.insert("b1", agent="a0", req="r2")
            log.insert("b1", agent="a0", req="r3")
            log.close()
            evs = [(e["ev"], e["tier"]) for e in read_jsonl(path)[1:]]
            self.assertEqual(evs, [("insert", "gpu"), ("evict", "cpu"), ("reload", "nvme"), ("insert", "gpu")])

    def test_time_never_goes_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "w.jsonl"
            log = BlockAccessLog(path, "vllm", 2)
            log.insert("b1", now=log._t0 + 5.0)
            log.insert("b2", now=log._t0 + 1.0)
            log.close()
            ts = [e["t"] for e in read_jsonl(path)]
            self.assertEqual(ts, sorted(ts))

    def test_leak_rule_with_a_made_up_marker(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pats = Path(td) / "patterns.txt"
            pats.write_text("# site markers\nzzqsite\n", encoding="utf-8")
            path = Path(td) / "w.jsonl"
            with mock.patch.dict(os.environ, {LEAK_PATTERNS_FILE_ENV: str(pats)}):
                log = BlockAccessLog(path, "vllm", 2)
            with self.assertRaises(ValueError):
                log.insert("b1", agent="agent-zzqsite-1")
            with self.assertRaises(ValueError):
                log.insert("zzqsite:3", agent="a0")
            with self.assertRaises(ValueError):
                log.phases({"zzqsite": {"phase": "IDLE", "ts": 1.0}})
            with self.assertRaises(ValueError):
                log.insert("b1", agent="/home/someone")  # generic pattern
            log.insert("b2", agent="a0", req="cmpl-zzqsite")  # a request id is blanked
            log.close()
            lines = read_jsonl(path)
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[1]["req"], "")
            text = path.read_text(encoding="utf-8") + Path(str(path) + AUX_SUFFIX).read_text(encoding="utf-8")
            self.assertNotIn("zzqsite", text)
            self.assertNotIn("/home/", text)

    def test_files_hold_no_path_of_this_host(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "a.jsonl"
            run_sim("auto_belady", "priority", 7, log_path=path)
            text = path.read_text(encoding="utf-8") + Path(str(path) + AUX_SUFFIX).read_text(encoding="utf-8")
            for needle in (td, str(Path.home()), os.uname().nodename, os.uname().release):
                self.assertNotIn(needle, text)


def _fake_vllm_modules() -> dict[str, types.ModuleType]:
    """A stand-in for vLLM's LRUCachePolicy with the hooks the plugin uses."""

    class Chunk:
        def __init__(self) -> None:
            self.ref_cnt = 0
            self.retained = False

    class LRUCachePolicy:
        def __init__(self, cache_capacity: int) -> None:
            self.cache_capacity = cache_capacity
            self.chunks: dict = {}
            self._ranks: dict = {}
            self._n = 0

        def insert(self, key, chunk, req_context) -> None:
            self._n += 1
            self.chunks[key] = chunk
            self._ranks[key] = self._n

        def remove(self, key) -> None:
            self.chunks.pop(key, None)
            self._ranks.pop(key, None)

        def on_request_access(self, keys, req_context) -> None:
            for k in keys:
                if k in self._ranks:
                    self._n += 1
                    self._ranks[k] = self._n

        def on_request_finished(self, key_groups, insertion_only_keys, reused_keys, req_context) -> None:
            return None

        def clear(self) -> None:
            self.chunks.clear()
            self._ranks.clear()

        def _iter_evictable(self):
            for k, r in sorted(self._ranks.items(), key=lambda kv: kv[1]):
                yield r, k

        def _unindex(self, key) -> None:
            return None

    mods: dict[str, types.ModuleType] = {}
    names = ["vllm", "vllm.v1", "vllm.v1.kv_offload", "vllm.v1.kv_offload.cpu",
             "vllm.v1.kv_offload.cpu.policies", "vllm.v1.kv_offload.cpu.policies.lru"]
    for n in names:
        mods[n] = types.ModuleType(n)
    mods[names[-1]].LRUCachePolicy = LRUCachePolicy  # type: ignore[attr-defined]
    mods[names[-1]].Chunk = Chunk  # type: ignore[attr-defined]
    return mods


def load_plugin_with_fake_vllm():
    """Load a second copy of the policy module against the stand-in base."""
    mods = _fake_vllm_modules()
    name = "copack_agents.vllm_phase_policy_fakebase"
    with mock.patch.dict(sys.modules, mods):
        spec = importlib.util.spec_from_file_location(name, real_policy_mod.__file__)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # dataclasses look the module up by name
        spec.loader.exec_module(mod)
    return mod, mods["vllm.v1.kv_offload.cpu.policies.lru"].Chunk


class _Req:
    def __init__(self, agent: str, req_id: str) -> None:
        self.kv_transfer_params = {"agent_id": agent}
        self.req_id = req_id


class TestVLLMHookAgainstStandIn(unittest.TestCase):
    """The plugin's hook, with a stand-in base class. vLLM is not installed
    here, so this shows the hook's own logic and not vLLM's call order."""

    def test_plugin_writes_both_files(self) -> None:
        mod, Chunk = load_plugin_with_fake_vllm()
        self.assertTrue(mod._HAS_VLLM_035_LRU)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v.jsonl"
            with mock.patch.dict(os.environ, {ACCESS_LOG_ENV: str(path), "COPACK_KV_CHUNK_BYTES": "4096",
                                              "COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json")}):
                pol = mod.VLLMPhaseAwareCachePolicy(2)
            a0, a1 = _Req("a000", "cmpl-1"), _Req("a001", "cmpl-2")
            pol.insert(("k", 1), Chunk(), a0)
            pol.insert(("k", 2), Chunk(), a0)
            pol.on_request_access(iter([("k", 1), ("k", 9)]), a0)  # k9 is not in the tier
            victims = pol.evict(1, set())
            self.assertEqual(len(victims), 1)
            vkey = victims[0][0]
            pol.insert(("k", 3), Chunk(), a1)
            pol.insert(vkey, Chunk(), a1)  # comes back from NVMe
            pol.remove(("k", 3))
            pol.remove(("k", 77))  # not in the tier: no line
            pol.clear()
            pol._alog.close()
            main = read_jsonl(path)
            aux = read_jsonl(str(path) + AUX_SUFFIX)
            check_main_log(main)
            self.assertEqual(main[0]["source"], "vllm")
            self.assertEqual(main[0]["capacity_blocks"], 2)
            evs = [(e["ev"], e["tier"], e["block"], e["agent"], e["req"]) for e in main[1:]]
            b = block_id_for_key
            self.assertEqual(evs, [
                ("insert", "gpu", b(("k", 1)), "a000", "cmpl-1"),
                ("insert", "gpu", b(("k", 2)), "a000", "cmpl-1"),
                ("hit", "cpu", b(("k", 1)), "a000", "cmpl-1"),
                ("evict", "cpu", b(vkey), "", ""),
                ("insert", "gpu", b(("k", 3)), "a001", "cmpl-2"),
                ("reload", "nvme", b(vkey), "a001", "cmpl-2"),
            ])
            self.assertRegex(b(("k", 1)), r"^[0-9a-f]{16}$")
            self.assertEqual([a["ev"] for a in aux[1:]], ["remove", "clear"])
            self.assertEqual(aux[1]["block"], b(("k", 3)))

    def test_plugin_hook_is_off_without_the_variable(self) -> None:
        mod, Chunk = load_plugin_with_fake_vllm()
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"COPACK_PHASE_MAP_PATH": str(Path(td) / "none.json")}):
                os.environ.pop(ACCESS_LOG_ENV, None)
                pol = mod.VLLMPhaseAwareCachePolicy(2)
            self.assertIsNone(pol._alog)
            pol.insert(("k", 1), Chunk(), _Req("a000", "cmpl-1"))
            self.assertEqual(len(pol.evict(1, set())), 1)
            self.assertEqual(os.listdir(td), [])


if __name__ == "__main__":
    unittest.main()
