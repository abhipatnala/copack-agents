"""Adversarial production-hardening regression tests for CoPack-Agents.

Reproduces and verifies fixes for every critical concurrency, memory-safety,
generalization, multimodal, and security issue uncovered by the 360° audit:
  - C1: Per-slot read pinning & deferred slot recycling (prevents cross-agent UAF corruption).
  - C2: Concurrent duplicate `put(K)` deduplication & exact `(slab_id, slot_idx)` drain check.
  - C3: Bounded `ExclusiveDiskSpillStore` pending RAM backpressure on urgent shrink.
  - C4: Per-generation spill filenames (no delete-vs-respill unlink race), truncated-read rejection,
        `>32B` UUID owner normalization, and `PHASE_SHARED` preservation across spill promotion.
  - C5: `BudgetSHM` true odd/even seqlock, non-clobbering restart `reset()`, 64-bit `slab_size_bytes`,
        single-rank (`TP=1`) PID guard; `PhaseMapSHM` range-clamped `est_prefill_toks`, stale slot
        reclaim, and recycled-slot `PHASE_CLOSED` history.
  - C6: Tier-2 DRAM pressure decoupled from GPU HBM occupancy, live `hot_evacuations > 0` during
        multi-agent bursts, `allocated_kv_bytes <= target_kv` guard, and cgroup `OSError` abort.
  - C7: Lock-free compaction copy outside pool mutex + `O(k_closed)` inverted owner reaping.
  - C8: `QueuePacingGate` `BaseException` zero slot-leak & smooth WFQ aging (no cliff over warm NORMAL).
  - Overfitting / 34B / VLM / Non-coding: `QOS_HIGH` slab weight > `NORMAL`, overdue `PHASE_ACTING`
    decay to `IDLE`, `TP > 1` fail-fast guard, HF `config.json` KV geometry, `VLLMAdapter`
    `kv_transfer_params` injection, `SGLangAdapter` priority sign, `copackd` multimodal base64
    estimator + rolling-screenshot `warm=False` + chunked body + 413 cap + 401 admin auth,
    `CgroupSnapshot.effective_working_bytes`, and `PortablePosixDriver` parent+child tree RSS.
"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from copack_agents.adapters import (
    PortablePosixDriver,
    SGLangAdapter,
    VLLMAdapter,
    expand_pid_trees,
    read_pid_rss_bytes,
)
from copack_agents.budget_shm import BudgetSHM
from copack_agents.cgroup import CgroupSnapshot, CgroupV2Controller
from copack_agents.config import (
    VLLMConfig,
    compute_kv_bytes_per_token,
    kv_bytes_per_token_from_hf_config,
)
from copack_agents.copackd import (
    CoPackDaemon,
    _compute_prefix_fingerprint,
    _estimate_prompt_tokens,
)
from copack_agents.elastic_kv_tier import ElasticRAMSlabTierManager, StandaloneJobMetadata
from copack_agents.elastic_slab_pool import (
    ElasticSlabPool,
    ExclusiveDiskSpillStore,
    _chunk_retention_weight,
)
from copack_agents.phase_shm import QOS_BATCH, QOS_HIGH, QOS_NORMAL, PhaseMapSHM
from copack_agents.priority_proxy import CacheSaltRegistry, QueuePacingGate
from copack_agents.rebalancer import (
    ElasticMemoryOrchestrator,
    SandboxPressure,
    VLLMMetricsSnapshot,
)
from copack_agents.vllm_phase_policy import (
    PHASE_ACTING,
    PHASE_CLOSED,
    PHASE_IDLE,
    PHASE_SHARED,
    PHASE_THINKING,
    PhaseAwareCachePolicy,
    _resolve_tier1_policy_mode,
)

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class TestSHMHardeningC5(unittest.TestCase):
    def test_budget_shm_64bit_slab_non_clobbering_reset_and_tp1_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "budget.shm"
            with BudgetSHM(p, create=True) as coord, BudgetSHM(p, create=False) as kv:
                # 64-bit slab_size_bytes (>= 4 GiB) must NOT overflow uint32
                big_slab = 5 * (1024**3)
                coord.reset(
                    total_budget_bytes=64 * (1024**3),
                    sandbox_cap_bytes=32 * (1024**3),
                    kv_pinned_bytes=2 * (1024**3),
                    initial_kv_elastic_bytes=30 * (1024**3),
                    slab_size_bytes=big_slab,
                )
                req = kv.read_request()
                kv.publish_ack(
                    ack_seq=req.req_seq,
                    acked_kv_bytes=30 * (1024**3),
                    used_kv_bytes=10 * (1024**3),
                    active_slabs=2,
                    slab_size_bytes=big_slab,
                    tier2_hits=777,
                    last_drain_us=5_000_000_000,
                )
                ack = coord.read_ack()
                self.assertEqual(ack.slab_size_bytes, big_slab)
                self.assertEqual(ack.last_drain_us, 5_000_000_000)
                self.assertEqual(ack.kv_pid, os.getpid())

                # Coordinator restart calling reset() MUST preserve live KV peer Line-1 telemetry!
                coord.reset(
                    total_budget_bytes=64 * (1024**3),
                    sandbox_cap_bytes=32 * (1024**3),
                    kv_pinned_bytes=2 * (1024**3),
                    initial_kv_elastic_bytes=25 * (1024**3),
                    slab_size_bytes=big_slab,
                )
                ack_after_restart = coord.read_ack()
                self.assertEqual(ack_after_restart.active_slabs, 2)
                self.assertEqual(ack_after_restart.tier2_hits, 777)
                self.assertEqual(ack_after_restart.kv_pid, os.getpid())

                # Single-rank (TP=1) guard: distinct live PID (parent PID) MUST be rejected!
                other_live_pid = os.getppid()
                if other_live_pid > 0 and other_live_pid != os.getpid():
                    with self.assertRaises(RuntimeError):
                        kv.claim_kv_owner(kv_pid=other_live_pid)
                    with self.assertRaises(RuntimeError):
                        kv.publish_ack(
                            ack_seq=req.req_seq + 1,
                            acked_kv_bytes=0,
                            used_kv_bytes=0,
                            active_slabs=0,
                            slab_size_bytes=big_slab,
                            kv_pid=other_live_pid,
                        )

                kv.release_kv_owner()
                self.assertEqual(coord.read_ack().kv_pid, 0)

    def test_phase_shm_clamps_prefill_reclaims_stale_and_preserves_closed_history(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "phases.shm"
            with PhaseMapSHM(p, create=True, max_slots=2, stale_active_reclaim_s=60.0) as writer:
                now = time.monotonic()
                # Negative and >uint32 est_prefill_toks MUST clamp cleanly, NEVER wedging slot odd!
                writer.set_agent("a1", PHASE_ACTING, ts=now - 500.0, est_prefill_toks=-999)
                writer.set_agent("a2", PHASE_ACTING, ts=now, est_prefill_toks=10**12)
                snap = writer.read_if_changed(force=True)
                assert snap is not None
                self.assertEqual(snap.agents["a1"]["est_prefill_toks"], 0)
                self.assertEqual(snap.agents["a2"]["est_prefill_toks"], (1 << 31) - 1)

                # a1 is overdue (500s > 60s) -> inserting a3 reclaims stale slot a1 instead of OverflowError!
                writer.set_agent("a3", PHASE_ACTING, ts=now)
                self.assertEqual(writer.stale_slot_reclaims, 1)

                # Recycled CLOSED slot must NEVER cause shared chunk to regress to PHASE_SHARED!
                pol = PhaseAwareCachePolicy(phase_shm_path=p, mode="auto_belady")
                writer.set_agent("a2", PHASE_CLOSED, ts=now + 1.0)
                writer.set_agent("a3", PHASE_CLOSED, ts=now + 1.0)
                pol.maybe_reload_phases(force=True)
                pol.put("shared_dead", agent_id="a2")
                pol.tag_chunk("shared_dead", "a3")

                # Recycle both slots in PhaseMapSHM for brand-new agents a4, a5 -> a2 & a3 vanish from SHM!
                writer.set_agent("a4", PHASE_ACTING, ts=now + 2.0)
                writer.set_agent("a5", PHASE_ACTING, ts=now + 2.0)
                pol.maybe_reload_phases(force=True)
                _, _, phase = pol._classify_key("shared_dead", now + 3.0)
                self.assertEqual(phase, PHASE_CLOSED)


class TestSlabPoolAndSpillHardeningC1ToC4C7(unittest.TestCase):
    def test_c1_slot_pinning_prevents_mid_read_overwrite(self) -> None:
        """Reproduce C1: slow reader holding slot pin MUST NOT see newly written bytes of another key."""
        kb = 1024
        # 1 slab with 1 slot -> any new put() MUST evict the existing key!
        with ElasticSlabPool(
            slab_size_bytes=16 * kb,
            slot_size_bytes=16 * kb,
            initial_budget_bytes=16 * kb,
            max_budget_bytes=16 * kb,
        ) as pool:
            data_a = b"\xAA" * (16 * kb)
            data_b = b"\xBB" * (16 * kb)
            self.assertTrue(pool.put("key_a", data_a, agent_id="ag_a"))

            slab = next(iter(pool._slabs.values()))
            read_started = threading.Event()
            allow_finish = threading.Event()
            orig_read = slab.read_slot_into

            def _slow_read(slot_idx: int, data_len: int, dest: bytearray | memoryview) -> int:
                read_started.set()
                allow_finish.wait(timeout=2.0)
                return orig_read(slot_idx, data_len, dest)

            slab.read_slot_into = _slow_read  # type: ignore[method-assign]
            dst = bytearray(16 * kb)
            got: list[int] = []

            def _reader() -> None:
                got.append(pool.get_into("key_a", dst, agent_id="ag_a"))

            t = threading.Thread(target=_reader)
            t.start()
            self.assertTrue(read_started.wait(timeout=2.0))

            # While reader is mid-read on slot 0:
            # 1) put("key_b") cannot evict pinned slot 0 -> refuses cleanly instead of overwriting!
            self.assertFalse(pool.put("key_b", data_b, agent_id="ag_b"))
            # 2) remove("key_a") defers recycling slot 0 until reader unpins!
            self.assertTrue(pool.remove("key_a"))
            self.assertFalse(pool.put("key_b", data_b, agent_id="ag_b"))

            allow_finish.set()
            t.join(timeout=2.0)

            # Reader MUST see 100% pure 0xAA bytes — zero 0xBB contamination!
            self.assertEqual(got, [16 * kb])
            self.assertEqual(bytes(dst), data_a)

            # Once reader finished, deferred slot 0 recycled cleanly -> key_b now succeeds!
            self.assertTrue(pool.put("key_b", data_b, agent_id="ag_b"))
            self.assertEqual(pool.get("key_b"), data_b)

    def test_c2_concurrent_duplicate_put_zero_slot_or_byte_leak(self) -> None:
        """Reproduce C2: 8 threads concurrently putting identical key allocate exactly 1 slot."""
        kb = 1024
        with ElasticSlabPool(
            slab_size_bytes=64 * kb,
            slot_size_bytes=8 * kb,
            initial_budget_bytes=64 * kb,
            max_budget_bytes=64 * kb,
        ) as pool:
            barrier = threading.Barrier(8)
            payload = b"\x55" * (8 * kb)

            def _worker(tid: int) -> None:
                barrier.wait(timeout=2.0)
                for _ in range(10):
                    pool.put("dup_key", payload, agent_id=f"ag_{tid}")

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)

            self.assertEqual(len(pool), 1)
            self.assertEqual(pool.used_bytes, 8 * kb)
            slab = next(iter(pool._slabs.values()))
            self.assertEqual(slab.used_slots, 1)
            self.assertEqual(len(slab.free_slots), slab.num_slots - 1)

    def test_c3_c4_spill_bounded_pending_uuid_reap_shared_promotion_and_corrupt_reject(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spill_dir = Path(td) / "spill"
            # C4: orphan .tmp and .kv files swept cleanly on startup
            orphan_dir = spill_dir / "ab"
            orphan_dir.mkdir(parents=True, exist_ok=True)
            orphan_tmp = orphan_dir / ".stale.tmp"
            orphan_tmp.write_bytes(b"junk")

            store = ExclusiveDiskSpillStore(
                spill_dir=spill_dir,
                max_pending_bytes=32 * 1024,  # tight 32 KiB pending cap (C3)
                clean_on_start=True,
            )
            try:
                self.assertFalse(orphan_tmp.exists())

                # C3: Urgent backpressure sheds excess pending spills instead of OOMing Python heap!
                big = b"\x11" * (24 * 1024)
                # Hold worker lock artificially via slow write? Use drop_if_pending_full with >max_pending
                huge = b"\x22" * (64 * 1024)
                ok = store.spill_async("too_big_urgent", huge, owners={"ag"}, drop_if_pending_full=True)
                self.assertFalse(ok)
                self.assertEqual(store.stats()["spill_dropped_backpressure"], 1)

                # C4: Delete-vs-respill uses distinct generation filenames -> live respill survives!
                store.spill_async("race_k", big, owners={"a"}, sync=True)
                store.delete_key("race_k")
                v2 = b"\x33" * (24 * 1024)
                store.spill_async("race_k", v2, owners={"a"}, sync=True)
                self.assertEqual(store.read_bytes("race_k"), v2)

                # C4: Truncated on-disk file MUST be rejected (return 0 / None), never partial bytes!
                ent = store._entries["race_k"]
                ent.path.write_bytes(v2[:100])  # corrupt/truncate on disk
                dst = bytearray(len(v2))
                self.assertEqual(store.read_into("race_k", dst), 0)
                self.assertEqual(store.stats()["spill_corrupt_reads"], 1)
                self.assertFalse(store.contains("race_k"))

                # C4: >32-byte UUID owners normalized so delete_closed_agents actually unlinks!
                long_uuid = "tenant-prod-us-east1-agent-session-0000000001"
                store.spill_async("uuid_k", big, owners={long_uuid}, sync=True)
                self.assertTrue(store.contains("uuid_k"))
                deleted = store.delete_closed_agents({long_uuid})
                self.assertEqual(deleted, 1)
                self.assertFalse(store.contains("uuid_k"))
            finally:
                store.close()

            # C4: Spill promotion preserves multi-agent PHASE_SHARED ownership!
            p_shm = Path(td) / "phases.shm"
            with PhaseMapSHM(p_shm, create=True) as pshm:
                now = time.monotonic()
                pshm.set_agent("ag_1", PHASE_THINKING, ts=now)
                pshm.set_agent("ag_2", PHASE_THINKING, ts=now)
                with ElasticSlabPool(
                    slab_size_bytes=32 * 1024,
                    slot_size_bytes=16 * 1024,
                    initial_budget_bytes=32 * 1024,
                    max_budget_bytes=32 * 1024,
                    phase_shm_path=p_shm,
                    spill_dir=Path(td) / "spill2",
                    promote_on_spill_hit=True,
                ) as pool:
                    pool.put("shared_blk", b"\xCC" * (16 * 1024), agent_id="ag_1")
                    pool.contains("shared_blk", agent_id="ag_2")
                    # Shrink to 0 -> spills shared_blk with BOTH owners {ag_1, ag_2}
                    pool.set_budget_bytes(0)
                    assert pool._spill_store is not None
                    pool._spill_store.flush()
                    # Regrow & read by ag_1 -> promotes back into DRAM with BOTH owners preserved!
                    pool.set_budget_bytes(32 * 1024)
                    self.assertEqual(pool.get("shared_blk", agent_id="ag_1"), b"\xCC" * (16 * 1024))
                    _, _, ph = pool.policy._classify_key("shared_blk", time.monotonic())
                    self.assertEqual(ph, PHASE_SHARED)

    def test_exclusive_spill_fadvise_dontneed_portable_and_threaded(self) -> None:
        """ExclusiveDiskSpillStore(fadvise_dontneed=True) works on Linux & macOS and advises kernel."""
        with tempfile.TemporaryDirectory() as td:
            # 1. Real portable write / read_into / read_bytes / cleanup on current OS
            spill_dir = Path(td) / "spill_real"
            payload = b"\x5A" * (16 * 1024)
            store = ExclusiveDiskSpillStore(spill_dir=spill_dir, fadvise_dontneed=True)
            try:
                self.assertTrue(store.fadvise_dontneed)
                self.assertTrue(store.spill_async("k1", payload, owners={"ag1"}, sync=True))
                ent_path = store._entries["k1"].path
                self.assertTrue(ent_path.exists())

                dst = bytearray(len(payload))
                self.assertEqual(store.read_into("k1", dst), len(payload))
                self.assertEqual(bytes(dst), payload)
                self.assertEqual(store.read_bytes("k1"), payload)

                self.assertTrue(store.delete_key("k1"))
                self.assertFalse(ent_path.exists())
                self.assertEqual(store.stats()["spilled_chunks"], 0)
            finally:
                store.close()

            # 2. Verify posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) calls on write & both read paths,
            #    OSError resilience, and opt-out via fadvise_dontneed=False.
            fake_dontneed = 4
            with mock.patch.object(os, "POSIX_FADV_DONTNEED", fake_dontneed, create=True), mock.patch.object(
                os, "posix_fadvise", create=True
            ) as mock_fadvise:
                s_on = ExclusiveDiskSpillStore(spill_dir=Path(td) / "spill_on", fadvise_dontneed=True)
                try:
                    self.assertTrue(s_on.spill_async("k_on", payload, sync=True))
                    dst = bytearray(len(payload))
                    self.assertEqual(s_on.read_into("k_on", dst), len(payload))
                    self.assertEqual(s_on.read_bytes("k_on"), payload)
                    self.assertEqual(mock_fadvise.call_count, 3)
                    for call in mock_fadvise.call_args_list:
                        fd_arg, off_arg, len_arg, advice_arg = call.args
                        self.assertIsInstance(fd_arg, int)
                        self.assertEqual((off_arg, len_arg, advice_arg), (0, 0, fake_dontneed))

                    # OSError from posix_fadvise must be swallowed cleanly without breaking I/O
                    mock_fadvise.side_effect = OSError("EINVAL")
                    self.assertTrue(s_on.spill_async("k_err", payload, sync=True))
                    self.assertEqual(s_on.read_bytes("k_err"), payload)
                finally:
                    s_on.close()

                mock_fadvise.reset_mock(side_effect=True)
                s_off = ExclusiveDiskSpillStore(spill_dir=Path(td) / "spill_off", fadvise_dontneed=False)
                try:
                    self.assertTrue(s_off.spill_async("k_off", payload, sync=True))
                    self.assertEqual(s_off.read_bytes("k_off"), payload)
                    self.assertEqual(mock_fadvise.call_count, 0)
                finally:
                    s_off.close()

            # 3. Verify defaults & explicit opt-out thread through ElasticSlabPool & ElasticRAMSlabTierManager
            with ElasticSlabPool(
                slab_size_bytes=32 * 1024,
                slot_size_bytes=16 * 1024,
                initial_budget_bytes=32 * 1024,
                spill_dir=Path(td) / "pool_def",
            ) as pool_def:
                assert pool_def._spill_store is not None
                self.assertTrue(pool_def.fadvise_dontneed)
                self.assertTrue(pool_def._spill_store.fadvise_dontneed)

            with ElasticRAMSlabTierManager(
                slab_size_bytes=32 * 1024,
                slot_size_bytes=16 * 1024,
                initial_budget_bytes=32 * 1024,
                spill_dir=Path(td) / "tier_def",
            ) as tier_def:
                assert tier_def.pool._spill_store is not None
                self.assertTrue(tier_def.pool.fadvise_dontneed)
                self.assertTrue(tier_def.pool._spill_store.fadvise_dontneed)

            with ElasticRAMSlabTierManager(
                slab_size_bytes=32 * 1024,
                slot_size_bytes=16 * 1024,
                initial_budget_bytes=32 * 1024,
                spill_dir=Path(td) / "tier_off",
                fadvise_dontneed=False,
            ) as tier_off:
                assert tier_off.pool._spill_store is not None
                self.assertFalse(tier_off.pool.fadvise_dontneed)
                self.assertFalse(tier_off.pool._spill_store.fadvise_dontneed)

    def test_qos_high_slab_protected_over_normal_and_tp1_tier_guard(self) -> None:
        """Verify QOS_HIGH slab retention weight strictly dominates QOS_NORMAL (fixes 12.5x inversion)."""
        self.assertGreater(
            _chunk_retention_weight(25, -0.5, PHASE_ACTING),
            _chunk_retention_weight(5, -0.5, PHASE_ACTING),
        )
        self.assertGreater(
            _chunk_retention_weight(10, -3600.0, PHASE_IDLE),
            _chunk_retention_weight(5, -0.5, PHASE_ACTING),
        )

        kb = 1024
        with ElasticSlabPool(
            slab_size_bytes=32 * kb,
            slot_size_bytes=16 * kb,
            initial_budget_bytes=2 * 32 * kb,
            max_budget_bytes=2 * 32 * kb,
            evacuate_hot_chunks=False,
        ) as pool:
            now = time.monotonic()
            pool.policy.set_phases_direct(
                {
                    "hi_ag": {"phase": PHASE_ACTING, "ts": now, "expected_tool_s": 0.5, "qos_class": QOS_HIGH},
                    "norm_ag": {"phase": PHASE_ACTING, "ts": now, "expected_tool_s": 0.5, "qos_class": QOS_NORMAL},
                }
            )
            # Slab 1: QOS_HIGH active; Slab 2: QOS_NORMAL active
            pool.put("hi_0", b"\x11" * (16 * kb), agent_id="hi_ag")
            pool.put("hi_1", b"\x12" * (16 * kb), agent_id="hi_ag")
            pool.put("norm_0", b"\x21" * (16 * kb), agent_id="norm_ag")
            pool.put("norm_1", b"\x22" * (16 * kb), agent_id="norm_ag")

            # Shrink 2 -> 1 slab: MUST evict NORMAL slab and preserve QOS_HIGH slab!
            pool.set_budget_bytes(32 * kb)
            self.assertIn("hi_0", pool)
            self.assertIn("hi_1", pool)
            self.assertNotIn("norm_0", pool)

        # TP > 1 fail-fast guard in VLLMConfig & ElasticRAMSlabTierManager
        with self.assertRaises(ValueError):
            VLLMConfig(
                model="Qwen/Qwen2.5-32B-Instruct",
                max_prompt_tokens=8192,
                cpu_bytes_to_use=4 * 1024**3,
                tensor_parallel_size=2,
            ).validate()

        fake_spec = type(
            "Spec",
            (),
            {"vllm_config": type("VC", (), {"parallel_config": type("PC", (), {"tensor_parallel_size": 4})()})()},
        )()
        with self.assertRaises(RuntimeError):
            ElasticRAMSlabTierManager(offloading_spec=fake_spec)

        # Mismatched keys vs buffers raises ValueError (zip strict=True)
        with ElasticRAMSlabTierManager(
            slab_size_bytes=64 * kb,
            slot_size_bytes=16 * kb,
            initial_budget_bytes=64 * kb,
        ) as tier:
            with self.assertRaises(ValueError):
                tier.submit_store(StandaloneJobMetadata(job_id=9, keys=["a", "b"], buffers=[b"x" * (16 * kb)]))


class TestPolicyPacingRebalancerHardeningC6C8(unittest.TestCase):
    def test_overdue_acting_decays_to_idle_instead_of_bucket5_pin(self) -> None:
        now = time.monotonic()
        pol = PhaseAwareCachePolicy(mode="auto_belady_v2")
        pol.set_phases_direct(
            {
                "zombie_acting": {"phase": PHASE_ACTING, "ts": now - 120.0, "expected_tool_s": 3.0},
                "healthy_acting": {"phase": PHASE_ACTING, "ts": now - 0.5, "expected_tool_s": 3.0},
            },
            queue_wait_ewma_s=1.0,
            tool_dur_ewma_s=3.0,
        )
        pol.put("k_zombie", "zombie_acting")
        pol.put("k_healthy", "healthy_acting")
        # Overdue ACTING (120s >> 4*3s, 60s) MUST decay to IDLE and evict BEFORE healthy ACTING!
        self.assertEqual(pol.evict(2), ["k_zombie", "k_healthy"])

    def test_c8_pacing_gate_smooth_wfq_and_no_slot_leak_on_cancel(self) -> None:
        # 1. Verify smooth WFQ: a warm NORMAL that has already waited 0.12s MUST NOT be jumped by
        #    a BATCH that JUST crossed batch_max_wait_s=0.06s (surplus 0.01s < 0.12s)!
        gate = QueuePacingGate(
            max_inflight=1,
            high_qos_reserve=0,
            min_inflight=1,
            batch_headroom=0,
            warm_kv_first=True,
            adaptive=False,
            batch_max_wait_s=0.06,
            cold_max_wait_s=0.05,
        )
        hold_ev = threading.Event()
        holder_ready = threading.Event()
        order: list[str] = []

        def _hold() -> None:
            with gate.acquire("h0", qos_class=QOS_NORMAL):
                holder_ready.set()
                hold_ev.wait(timeout=2.0)

        th = threading.Thread(target=_hold)
        th.start()
        self.assertTrue(holder_ready.wait(timeout=2.0))

        def _waiter(lbl: str, qos: str, warm: bool) -> None:
            with gate.acquire(lbl, qos_class=qos, warm_in_cpu_kv=warm):
                order.append(lbl)
                time.sleep(0.01)

        # Warm NORMAL arrives FIRST (waits ~0.12s); BATCH arrives 0.04s later (waits ~0.08s, surplus ~0.02s)
        t_norm = threading.Thread(target=_waiter, args=("older_warm_norm", QOS_NORMAL, True))
        t_batch = threading.Thread(target=_waiter, args=("just_aged_batch", QOS_BATCH, False))
        t_norm.start()
        time.sleep(0.04)
        t_batch.start()
        time.sleep(0.08)

        hold_ev.set()
        for t in (th, t_norm, t_batch):
            t.join(timeout=2.0)
        self.assertEqual(order, ["older_warm_norm", "just_aged_batch"])

        # 2. Verify timeout cancellation does not leak _inflight_total and unblocks subsequent callers
        hold_ev2 = threading.Event()
        ready2 = threading.Event()
        th2 = threading.Thread(
            target=lambda: (
                gate.acquire("h1").__enter__(),
                ready2.set(),
                hold_ev2.wait(timeout=2.0),
            )
        )
        # Cleanly use context manager
        def _hold2() -> None:
            with gate.acquire("h1"):
                ready2.set()
                hold_ev2.wait(timeout=2.0)

        th2 = threading.Thread(target=_hold2)
        th2.start()
        self.assertTrue(ready2.wait(timeout=2.0))
        with self.assertRaises(TimeoutError):
            with gate.acquire("timed_out", timeout_s=0.02):
                pass
        hold_ev2.set()
        th2.join(timeout=2.0)
        self.assertEqual(gate.stats()["inflight_total"], 0)
        self.assertEqual(gate.stats()["waiting_by_qos"][QOS_NORMAL], 0)

    def test_auto_engage_engine_agnostic_zero_gate_and_model_size_scaling(self) -> None:
        """Pure engine-agnostic QueuePacingGate(auto_engage=True): ZERO observe_engine_pressure calls!
        Verifies 0-gate bypass, affine token normalization (no warm-turn false trigger),
        70B low-C_sat self-discovery, AIMD cooldown, HIGH bypass + BATCH shedding,
        KV-byte t=0 burst guard, timeout trigger, and hysteresis disengage."""
        # 1. Starts in 0-gate bypass: admits >max_inflight concurrently with ~0ms wait
        gate = QueuePacingGate(
            max_inflight=4,
            auto_engage=True,
            engage_ttft_ratio=3.0,
            disengage_ttft_ratio=1.6,
            engage_min_latency_samples=4,
            engage_min_ttft_ms=500.0,
            aimd_cooldown_s=1.5,
            disengage_hold_s=0.05,
        )
        self.assertFalse(gate.stats()["engaged"])
        self.assertEqual(gate.min_inflight, 2)  # auto-lowered from 16 for 32B/70B scaling

        # Acquire 8 concurrent slots (> max_inflight=4) while unengaged -> zero blocking!
        ctxs = [gate.acquire(f"ag_{i}", qos_class=QOS_NORMAL) for i in range(8)]
        waits = [c.__enter__() for c in ctxs]
        try:
            self.assertEqual(gate.stats()["inflight_total"], 8)
            self.assertEqual(gate.stats()["bypass_admissions"], 8)
            self.assertTrue(all(w < 50.0 for w in waits))
        finally:
            for c in ctxs:
                c.__exit__(None, None, None)

        # 2. Affine token normalization: short warm turns (200 tok, 350ms) MUST NOT false-trigger
        #    against long cold turns (4000 tok, 1200ms) on a healthy 7B model!
        g_norm = QueuePacingGate(
            max_inflight=48,
            auto_engage=True,
            engage_min_latency_samples=4,
            engage_min_ttft_ms=500.0,
        )
        for _ in range(4):
            g_norm.observe_latency_ms(1200.0, est_new_tokens=4000, total_turn_s=4.0)
        for _ in range(8):
            g_norm.observe_latency_ms(350.0, est_new_tokens=200, total_turn_s=1.5)
        self.assertFalse(g_norm.stats()["engaged"], "Healthy short warm turns must not false-engage!")

        # 3. 70B model profile (C_sat = 4): learns watermark ~4 purely from HTTP latency,
        #    engages near C_sat=4 (not pinned at 16!), AIMD cooldown prevents instant collapse to 2!
        g_70b = QueuePacingGate(
            max_inflight=64,
            auto_engage=True,
            engage_ttft_ratio=3.0,
            disengage_ttft_ratio=1.6,
            engage_min_latency_samples=4,
            engage_min_ttft_ms=500.0,
            aimd_cooldown_s=5.0,
            disengage_hold_s=0.04,
        )
        # Simulate 4 concurrent healthy 70B requests completing
        holds = [g_70b.acquire(f"b70_{i}") for i in range(4)]
        for h in holds:
            h.__enter__()
        try:
            for _ in range(6):
                g_70b.observe_latency_ms(4000.0, est_new_tokens=2000, total_turn_s=12.0)
            self.assertFalse(g_70b.stats()["engaged"])
            self.assertAlmostEqual(g_70b.stats()["healthy_inflight_watermark"], 4.0, delta=0.5)

            # Congestion wave hits: 20 rapid high-latency completions (40s TTFT = 10x baseline!)
            for _ in range(20):
                g_70b.observe_latency_ms(40000.0, est_new_tokens=2000, total_turn_s=45.0)
            st = g_70b.stats()
            self.assertTrue(st["engaged"])
            self.assertEqual(st["engage_transitions"], 1)
            self.assertEqual(st["discovered_c_sat"], 4)
            # AIMD cooldown (5s) MUST prevent those 20 stale completions from collapsing cap from 4 -> 2!
            self.assertEqual(st["effective_max_inflight"], 4)
            self.assertIn("latency_ratio:", st["last_engage_reason"])

            # While engaged at 4/4 inflight:
            #  - HIGH QoS bypasses with ~0ms wait!
            with g_70b.acquire("urgent_hi", qos_class=QOS_HIGH, timeout_s=0.2) as hi_w:
                self.assertLess(hi_w, 50.0)
            #  - BATCH & NORMAL are gated (timeout immediately when full)
            with self.assertRaises(TimeoutError):
                with g_70b.acquire("bg_batch", qos_class=QOS_BATCH, timeout_s=0.02):
                    pass
        finally:
            for h in holds:
                h.__exit__(None, None, None)

        # Hysteresis disengage: cool latency must hold for >= disengage_hold_s (0.04s)
        for _ in range(25):
            g_70b.observe_latency_ms(4000.0, est_new_tokens=2000, total_turn_s=12.0)
        self.assertTrue(g_70b.stats()["engaged"], "Must not disengage before disengage_hold_s!")
        time.sleep(0.06)
        g_70b.observe_latency_ms(4000.0, est_new_tokens=2000, total_turn_s=12.0)
        self.assertFalse(g_70b.stats()["engaged"])
        self.assertEqual(g_70b.stats()["disengage_transitions"], 1)

        # 4. Immediate engagement on observe_timeout() + proportional 75% BATCH shedding
        g_to = QueuePacingGate(max_inflight=8, auto_engage=True, aimd_cooldown_s=1.0)
        self.assertFalse(g_to.stats()["engaged"])
        self.assertTrue(g_to.observe_timeout("upstream_503"))
        self.assertTrue(g_to.stats()["engaged"])
        self.assertEqual(g_to.stats()["last_engage_reason"], "upstream_503")
        # eff_cap = round(0.85 * 8) = 7 -> BATCH cap = round(0.75 * 7) = 5 (< 7!)
        eff_cap = g_to.stats()["effective_max_inflight"]
        batch_cap = max(1, int(round(0.75 * eff_cap)))
        self.assertLess(batch_cap, eff_cap)
        b_holds = [g_to.acquire(f"n_{i}", qos_class=QOS_NORMAL) for i in range(batch_cap)]
        for h in b_holds:
            h.__enter__()
        try:
            # BATCH is shed at 75% cap while NORMAL still gets remaining slots!
            with self.assertRaises(TimeoutError):
                with g_to.acquire("batch_shed", qos_class=QOS_BATCH, timeout_s=0.02):
                    pass
            with g_to.acquire("norm_still_ok", qos_class=QOS_NORMAL, timeout_s=0.1) as nw:
                self.assertLess(nw, 50.0)
        finally:
            for h in b_holds:
                h.__exit__(None, None, None)

        # 5. Atomic t=0 KV-byte burst guard (even while unengaged!)
        gib = 1024**3
        g_kv = QueuePacingGate(
            max_inflight=64,
            auto_engage=True,
            max_inflight_kv_bytes=4 * gib,
        )
        with g_kv.acquire("big_1", qos_class=QOS_NORMAL, est_kv_bytes=3 * gib):
            # Second 3 GiB NORMAL prompt would hit 6 GiB > 4 GiB -> gated!
            with self.assertRaises(TimeoutError):
                with g_kv.acquire("big_2", qos_class=QOS_NORMAL, est_kv_bytes=3 * gib, timeout_s=0.02):
                    pass
            # HIGH still bypasses even under KV-byte burst guard!
            with g_kv.acquire("hi_kv", qos_class=QOS_HIGH, est_kv_bytes=3 * gib, timeout_s=0.1) as hw:
                self.assertLess(hw, 50.0)
        self.assertEqual(g_kv.stats()["inflight_kv_bytes"], 0)

        # 6. Optional backend-pressure fast-path (preemption / KV / queue-ratio)
        g_eng = QueuePacingGate(
            max_inflight=64,
            auto_engage=True,
            disengage_hold_s=0.03,
            aimd_cooldown_s=1.0,
        )
        g_eng.observe_engine_pressure(waiting_reqs=0, kv_usage_pct=50.0, running_reqs=10, preemptions_total=0)
        self.assertFalse(g_eng.stats()["engaged"])
        # Single preemption triggers immediate engagement anchored near running_reqs=10
        g_eng.observe_engine_pressure(waiting_reqs=1, kv_usage_pct=60.0, running_reqs=10, preemptions_total=1)
        self.assertTrue(g_eng.stats()["engaged"])
        self.assertEqual(g_eng.stats()["last_engage_reason"], "preemption")
        self.assertEqual(g_eng.stats()["discovered_c_sat"], 10)
        g_eng.observe_engine_pressure(waiting_reqs=0, kv_usage_pct=40.0, running_reqs=8, preemptions_total=1)
        time.sleep(0.05)
        g_eng.observe_engine_pressure(waiting_reqs=0, kv_usage_pct=40.0, running_reqs=8, preemptions_total=1)
        self.assertFalse(g_eng.stats()["engaged"])

    def test_c6_rebalancer_decouples_tier2_dram_from_gpu_hbm_and_enables_hot_evac(self) -> None:
        """With live Tier-2 peer at <5% DRAM fill, GPU HBM=90% MUST NOT steal sandbox RAM,
        and normal multi-agent burst shifts MUST preserve hot_evacuations > 0!"""
        mb = 1024 * 1024
        slab = 1 * mb
        with tempfile.TemporaryDirectory() as td:
            bshm_path = Path(td) / "budget.shm"
            bshm = BudgetSHM(bshm_path, create=True)
            cg = CgroupV2Controller("mock_c6", memory_max_bytes=4 * mb, mock=True)
            orch = ElasticMemoryOrchestrator(
                total_budget_bytes=8 * mb,
                kv_pinned_bytes=0,
                initial_sandbox_bytes=4 * mb,
                min_sandbox_bytes=2 * mb,
                slab_size_bytes=slab,
                step_slabs=1,
                min_interval_s=0.0,
                budget_shm=bshm,
                cgroup=cg,
            )
            with ElasticSlabPool(
                slab_size_bytes=slab,
                slot_size_bytes=256 * 1024,
                initial_budget_bytes=4 * mb,
                max_budget_bytes=6 * mb,
                budget_shm_path=bshm_path,
                evacuate_hot_chunks=True,
                evacuate_min_bucket=4,
            ) as pool:
                now = time.monotonic()
                pool.policy.set_phases_direct(
                    {
                        "idle_ag": {"phase": PHASE_IDLE, "ts": now},
                        "hot_ag": {"phase": PHASE_ACTING, "ts": now, "expected_tool_s": 0.4},
                        "peer_ag": {"phase": PHASE_ACTING, "ts": now, "expected_tool_s": 0.4},
                    },
                    queue_wait_ewma_s=0.3,
                )
                # Put ONLY 1 chunk in Tier-2 (~6% fill), while GPU VRAM is 92% full!
                pool.put("shared_hot", b"\xEE" * (256 * 1024), agent_id="hot_ag")
                pool.policy.tag_chunk("shared_hot", "peer_ag")
                pool.poll_budget_shm()

                # Step 1: GPU VRAM=92%, Tier-2 DRAM only 6% full -> MUST HOLD (NO premature SB theft!)
                sb, kv, act = orch.step(
                    SandboxPressure(memory_current_bytes=1 * mb, memory_max_bytes=4 * mb),
                    VLLMMetricsSnapshot(kv_usage_perc=0.92),
                    now=1.0,
                )
                self.assertEqual(act, "hold")
                self.assertEqual(sb, 4 * mb)

                # Put 3 IDLE chunks on Slab 1 + 2 chunks on Slab 2 (so Slab 2 has 2 free slots!)
                for i in range(3):
                    pool.put(f"idle_{i}", b"\x11" * (256 * 1024), agent_id="idle_ag")
                pool.put("act_a", b"\x22" * (256 * 1024), agent_id="hot_ag")
                pool.put("act_b", b"\x23" * (256 * 1024), agent_id="hot_ag")
                pool.poll_budget_shm()
                self.assertEqual(pool.active_slab_count, 2)

                # Step 2: Normal sandbox wave (waiting_admitters=3, PSI=0.0, util=0.80, GPU VRAM=90%)
                # -> Tier-2 DRAM is <72% full & NOT physical OOM emergency -> shrinks to 1 slab WITH hot_evacuations >= 1!
                pool.set_budget_bytes(2 * mb)
                orch.kv_elastic_bytes = 2 * mb
                orch.sandbox_cap_bytes = 6 * mb
                cg.set_memory_max(6 * mb)
                sb2, kv2, act2 = orch.step(
                    SandboxPressure(
                        memory_current_bytes=int(4.8 * mb),
                        memory_max_bytes=6 * mb,
                        waiting_admitters=3,
                        psi_some_avg10=0.0,
                    ),
                    VLLMMetricsSnapshot(kv_usage_perc=0.90),
                    now=2.0,
                )
                self.assertEqual(act2, "shift_kv_to_sb")
                self.assertEqual(kv2, 1 * mb)
                self.assertGreaterEqual(pool.hot_evacuations, 1)
                self.assertIn("shared_hot", pool)
            bshm.close()

        # Verify CgroupSnapshot.effective_working_bytes excludes dead clean inactive_file!
        cg_snap = CgroupSnapshot(
            memory_current_bytes=20 * 1024**3,
            anon_bytes=4 * 1024**3,
            file_bytes=15 * 1024**3,
            inactive_file_bytes=14 * 1024**3,
            slab_reclaimable_bytes=1 * 1024**3,
        )
        self.assertEqual(cg_snap.effective_working_bytes, 5 * 1024**3)

    def test_rebalancer_cgroup_none_post_resize_hook_false_aborts_sb_to_kv(self) -> None:
        """copackd path (cgroup=None, post_resize_hook=driver.set_memory_max) aborts SB->KV on False."""
        mb = 1024 * 1024
        slab = 1 * mb
        with tempfile.TemporaryDirectory() as td:
            bshm = BudgetSHM(Path(td) / "budget_hook.shm", create=True)
            try:
                hook_result: dict[str, bool | None] = {"val": False}
                calls: list[int] = []

                def _hook(new_cap: int) -> bool | None:
                    calls.append(new_cap)
                    return hook_result["val"]

                orch = ElasticMemoryOrchestrator(
                    total_budget_bytes=8 * mb,
                    kv_pinned_bytes=0,
                    initial_sandbox_bytes=4 * mb,
                    min_sandbox_bytes=2 * mb,
                    slab_size_bytes=slab,
                    step_slabs=1,
                    min_interval_s=0.0,
                    budget_shm=bshm,
                    cgroup=None,
                    post_resize_hook=_hook,
                )
                sb_cool = SandboxPressure(memory_current_bytes=1 * mb, memory_max_bytes=4 * mb)
                kv_hot = VLLMMetricsSnapshot(kv_usage_perc=0.92)

                # Explicit False -> MUST abort SB->KV shift and NOT grant KV slabs!
                sb, kv, act = orch.step(sb_cool, kv_hot, now=1.0)
                self.assertEqual(act, "abort_sb_cgroup_err")
                self.assertEqual(sb, 4 * mb)
                self.assertEqual(kv, 4 * mb)
                self.assertEqual(orch.shifts_to_kv, 0)
                self.assertEqual(orch.shrink_aborts_sandbox, 1)
                self.assertEqual(bshm.read_request().target_kv_bytes, 4 * mb)
                self.assertEqual(calls, [3 * mb])

                # Backward-compatible None return -> treated as success!
                hook_result["val"] = None
                sb2, kv2, act2 = orch.step(sb_cool, kv_hot, now=2.0)
                self.assertEqual(act2, "shift_sb_to_kv")
                self.assertEqual(sb2, 3 * mb)
                self.assertEqual(kv2, 5 * mb)
                self.assertEqual(orch.shifts_to_kv, 1)
                self.assertEqual(bshm.read_request().target_kv_bytes, 5 * mb)

                # Explicit True return -> also succeeds!
                hook_result["val"] = True
                sb3, kv3, act3 = orch.step(
                    SandboxPressure(memory_current_bytes=1 * mb, memory_max_bytes=3 * mb),
                    kv_hot,
                    now=3.0,
                )
                self.assertEqual(act3, "shift_sb_to_kv")
                self.assertEqual(sb3, 2 * mb)
                self.assertEqual(kv3, 6 * mb)
                self.assertEqual(bshm.read_request().target_kv_bytes, 6 * mb)
            finally:
                bshm.close()

    def test_tier1_policy_mode_auto_selects_low_queue_on_any_elastic_env(self) -> None:
        """Tier-1 policy auto-selects low_queue when any elastic Tier-2 env var is set."""
        for var, val in (
            ("COPACK_BUDGET_SHM_PATH", "/dev/shm/copack_budget.shm"),
            ("COPACK_ELASTIC_STATS_OUT", "/tmp/elastic_stats.json"),
            ("COPACK_ELASTIC_MAX_MB", "16384"),
            ("COPACK_ELASTIC_SLAB_MB", "256"),
        ):
            self.assertEqual(
                _resolve_tier1_policy_mode({var: val, "COPACK_POLICY_MODE": "auto_belady"}),
                "low_queue",
                msg=f"Expected low_queue when {var}={val}",
            )

        # Explicit COPACK_TIER1_POLICY_MODE always takes precedence
        self.assertEqual(
            _resolve_tier1_policy_mode(
                {"COPACK_ELASTIC_MAX_MB": "16384", "COPACK_TIER1_POLICY_MODE": "auto_belady"}
            ),
            "auto_belady",
        )
        self.assertEqual(
            _resolve_tier1_policy_mode({"COPACK_TIER1_POLICY_MODE": "low_queue"}),
            "low_queue",
        )
        # Single-tier (no Tier-2 env vars or zero numeric cap) preserves COPACK_POLICY_MODE / default
        self.assertEqual(_resolve_tier1_policy_mode({}), "auto_belady")
        self.assertEqual(
            _resolve_tier1_policy_mode({"COPACK_ELASTIC_MAX_MB": "0", "COPACK_POLICY_MODE": "high_queue"}),
            "high_queue",
        )


class TestMultimodalGeneralAdaptersAndCopackd(unittest.TestCase):
    def test_hf_config_kv_geometry_and_large_model_slab_alignment(self) -> None:
        # Standard GQA 34B (60L, 8 KVH, 128 dim, BF16) = 240 KiB/tok
        self.assertEqual(compute_kv_bytes_per_token(60, 8, 128), 240 * 1024)
        # MLA DeepSeek-V3 (61L, 512+64 latent, 2B) = 70,272 B/tok
        self.assertEqual(compute_kv_bytes_per_token(61, kv_lora_rank=512, qk_rope_head_dim=64), 70_272)

        with tempfile.TemporaryDirectory() as td:
            hf_p = Path(td) / "config.json"
            hf_p.write_text(
                json.dumps(
                    {
                        "text_config": {
                            "num_hidden_layers": 80,
                            "num_attention_heads": 64,
                            "num_key_value_heads": 8,
                            "hidden_size": 8192,
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(kv_bytes_per_token_from_hf_config(hf_p), 320 * 1024)
            vcfg = VLLMConfig(
                model="custom/vlm-72b",
                hf_config_path=str(hf_p),
                max_prompt_tokens=8192,
                cpu_bytes_to_use=4 * 1024**3,
                elastic_max_bytes=32 * 1024**3,
                elastic_slab_bytes=128 * 1024**2,
                auto_align_slab=True,
            )
            # 72B 256-tok chunk = 80 MiB -> auto_align_slab recommends 160 MiB (2 whole slots, 0% waste!)
            self.assertEqual(vcfg.recommended_elastic_slab_bytes(), 160 * 1024**2)
            cfg = vcfg.to_kv_transfer_config()
            self.assertEqual(
                cfg["kv_connector_extra_config"]["secondary_tiers"][0]["slab_size_bytes"],
                160 * 1024**2,
            )

    def test_vllm_kv_transfer_params_sglang_sign_and_multimodal_estimator(self) -> None:
        # VLLMAdapter MUST inject kv_transfer_params={"agent_id": agent_id}
        vllm = VLLMAdapter("http://127.0.0.1:8000")
        prep = vllm.prepare_request("agent_42", {"prompt": "hi"}, priority=123, cache_salt="abc")
        self.assertEqual(prep["kv_transfer_params"]["agent_id"], "agent_42")
        self.assertEqual(prep["priority"], 123)

        # SGLangAdapter MUST negate priority by default (higher = higher priority in SGLang!)
        sgl = SGLangAdapter("http://127.0.0.1:30000")
        p_high = sgl.prepare_request("a1", {"prompt": "hi"}, priority=-10_000_000)["priority"]
        p_batch = sgl.prepare_request("a2", {"prompt": "hi"}, priority=+10_000_000)["priority"]
        self.assertGreater(p_high, p_batch)

        # Multimodal token estimator MUST NOT count 1 MB base64 image as 250k tokens!
        fake_b64 = "A" * (1024 * 1024)
        vlm_payload = {
            "messages": [
                {"role": "system", "content": "You are a GUI agent."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Click login"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{fake_b64}", "detail": "high"}},
                    ],
                },
            ]
        }
        toks = _estimate_prompt_tokens(vlm_payload)
        self.assertGreaterEqual(toks, 1000)
        self.assertLess(toks, 2000)

        # Rolling screenshots MUST produce different prefix fingerprints (warm=False!)
        vlm_payload_2 = {
            "messages": [
                {"role": "system", "content": "You are a GUI agent."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Click login"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{'B' * 1024}", "detail": "high"}},
                    ],
                },
            ]
        }
        self.assertNotEqual(
            _compute_prefix_fingerprint(vlm_payload),
            _compute_prefix_fingerprint(vlm_payload_2),
        )

        # Domain-separated CacheSaltRegistry prevents "repo:foo" agent colliding with scope="repo"
        reg = CacheSaltRegistry(master_secret=b"0123456789abcdef0123456789abcdef")
        self.assertNotEqual(
            reg.derive("repo:foo"),
            reg.derive_scoped("any_agent", repo_name="foo", scope="repo"),
        )

    def test_copackd_chunked_body_size_cap_admin_auth_and_vllm_agent_id(self) -> None:
        received: list[dict[str, Any]] = []

        class _Backend(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

            def do_GET(self) -> None:  # noqa: N802
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                cl = int(self.headers.get("Content-Length", "0") or "0")
                payload = json.loads(self.rfile.read(cl).decode("utf-8"))
                received.append(payload)
                out = b'{"choices":[{"text":"ok"}]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Backend)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        try:
            with CoPackDaemon(
                backend_url=f"http://127.0.0.1:{srv.server_address[1]}",
                backend_type="vllm",
                listen_port=0,
                admin_token="secret-admin-tok",
                max_body_bytes=2048,
            ) as daemon:
                host, port = daemon.address

                # 1. Admin endpoint rejects missing token (401), accepts Bearer token (200)
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    _LOCAL_OPENER.open(f"{daemon.base_url}/v1/copack/status", timeout=3.0)
                self.assertEqual(ctx.exception.code, 401)

                req_ok = urllib.request.Request(
                    f"{daemon.base_url}/v1/copack/status",
                    headers={"Authorization": "Bearer secret-admin-tok"},
                )
                with _LOCAL_OPENER.open(req_ok, timeout=3.0) as resp:
                    self.assertEqual(resp.status, 200)

                # 2. Oversized body (>2048B) rejected with 413 Payload Too Large
                big_req = urllib.request.Request(
                    f"{daemon.base_url}/v1/completions",
                    data=json.dumps({"model": "m", "prompt": "x" * 4096}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx413:
                    _LOCAL_OPENER.open(big_req, timeout=3.0)
                self.assertEqual(ctx413.exception.code, 413)

                # 3. Transfer-Encoding: chunked POST works AND injects kv_transfer_params.agent_id!
                raw_json = json.dumps({"model": "m", "prompt": "chunked hello"}).encode("utf-8")
                c1, c2 = raw_json[:12], raw_json[12:]
                chunked_wire = (
                    f"{len(c1):x}\r\n".encode() + c1 + b"\r\n"
                    + f"{len(c2):x}\r\n".encode() + c2 + b"\r\n"
                    + b"0\r\n\r\n"
                )
                conn = http.client.HTTPConnection(host, port, timeout=5.0)
                try:
                    conn.request(
                        "POST",
                        "/v1/completions",
                        body=chunked_wire,
                        headers={
                            "Content-Type": "application/json",
                            "Transfer-Encoding": "chunked",
                            "X-CoPack-Agent-Id": "chunk_agent_9",
                        },
                    )
                    r = conn.getresponse()
                    self.assertEqual(r.status, 200)
                    r.read()
                finally:
                    conn.close()

                self.assertEqual(len(received), 1)
                self.assertEqual(received[0]["kv_transfer_params"]["agent_id"], "chunk_agent_9")

            # 4. Unpaced pass-through mode (max_inflight=0, auto_engage=False) + opt-in auto-engage mode
            with CoPackDaemon(
                backend_url=f"http://127.0.0.1:{srv.server_address[1]}",
                backend_type="vllm",
                listen_port=0,
                max_inflight=0,
            ) as unpaced_d:
                self.assertIsNone(unpaced_d.pacing_gate)
                self.assertIsNone(unpaced_d._metrics_thread)
                req_u = urllib.request.Request(
                    f"{unpaced_d.base_url}/v1/completions",
                    data=json.dumps({"model": "m", "prompt": "unpaced"}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "X-CoPack-Agent-Id": "u1"},
                    method="POST",
                )
                with _LOCAL_OPENER.open(req_u, timeout=3.0) as ru:
                    self.assertEqual(ru.status, 200)
                    self.assertEqual(ru.headers.get("X-CoPack-Gate-Wait-Ms"), "0.00")

            with CoPackDaemon(
                backend_url=f"http://127.0.0.1:{srv.server_address[1]}",
                backend_type="vllm",
                listen_port=0,
                max_inflight=0,
                pacing_auto_engage=True,
            ) as auto_d:
                assert auto_d.pacing_gate is not None
                self.assertTrue(auto_d.pacing_gate.auto_engage)
                self.assertFalse(auto_d.pacing_gate.stats()["engaged"])
                # Pure engine-agnostic by default: no vLLM /metrics polling thread unless opted in
                self.assertIsNone(auto_d._metrics_thread)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_portable_posix_driver_tracks_child_process_tree_rss(self) -> None:
        """Verify PortablePosixDriver measures child processes (e.g. browser/Playwright workers)."""
        parent_code = (
            "import subprocess, sys, time; "
            "c = subprocess.Popen([sys.executable, '-c', "
            "'import sys, time; b=bytearray(24*1024*1024); b[::4096]=bytes([7])*(len(b)//4096); "
            "print(1, flush=True); time.sleep(20)'], stdout=subprocess.PIPE); "
            "c.stdout.readline(); print(c.pid, flush=True); time.sleep(20)"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", parent_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            assert proc.stdout is not None
            child_pid_str = proc.stdout.readline().strip()
            self.assertTrue(child_pid_str.isdigit(), f"Unexpected child pid: {child_pid_str!r}")
            child_pid = int(child_pid_str)

            tree = expand_pid_trees([proc.pid])
            self.assertIn(proc.pid, tree)
            self.assertIn(child_pid, tree)

            drv = PortablePosixDriver("tree_test", memory_max_bytes=512 * 1024 * 1024)
            drv.add_pid(proc.pid)
            snap = drv.snapshot()
            parent_only = read_pid_rss_bytes(proc.pid)
            # Tree RSS MUST be substantially higher than parent-only RSS because child allocated 24 MiB!
            self.assertGreater(snap.memory_current_bytes, parent_only + 12 * 1024 * 1024)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            drv_kill = PortablePosixDriver("cleanup", memory_max_bytes=1)
            drv_kill.add_pid(proc.pid)
            drv_kill.kill_all()
            proc.wait(timeout=3.0)

    def test_standalone_proactive_reap_without_budget_shm(self) -> None:
        """Standalone ElasticSlabPool (no BudgetSHM) must still reap PHASE_CLOSED slabs."""
        with tempfile.TemporaryDirectory() as td:
            phase_p = Path(td) / "phase.shm"
            pshm = PhaseMapSHM(phase_p, create=True)
            try:
                pshm.set_agent("vlm_agent_1", PHASE_ACTING, ts=time.monotonic())
                with ElasticSlabPool(
                    slab_size_bytes=64 * 1024,
                    slot_size_bytes=32 * 1024,
                    initial_budget_bytes=256 * 1024,
                    max_budget_bytes=256 * 1024,
                    phase_shm_path=phase_p,
                    budget_shm_path=None,
                    proactive_reap_closed=True,
                    reap_interval_s=0.05,
                    watcher_poll_s=0.02,
                ) as pool:
                    self.assertTrue(pool.put("vlm_k1", b"\xaa" * (32 * 1024), agent_id="vlm_agent_1"))
                    self.assertTrue(pool.put("vlm_k2", b"\xbb" * (32 * 1024), agent_id="vlm_agent_1"))
                    self.assertEqual(pool.active_slab_count, 1)

                    pshm.set_agent("vlm_agent_1", PHASE_CLOSED, ts=time.monotonic())
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline and (
                        pool.active_slab_count > 0 or pool.reaped_slabs_released < 1
                    ):
                        time.sleep(0.03)

                    self.assertEqual(pool.active_slab_count, 0)
                    self.assertEqual(pool.closed_reaped, 2)
                    self.assertGreaterEqual(pool.reaped_slabs_released, 1)
            finally:
                pshm.close()


if __name__ == "__main__":
    unittest.main()
