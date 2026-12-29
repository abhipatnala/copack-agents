"""Comprehensive tests for merged Milestone 2+3 platform-agnostic features.

Covers all 5 pillars:
  1. Proactive CLOSED-agent KV reaping & best-fit sparse-slab compaction (+ OS munmap).
  2. QoS priority classes (HIGH/NORMAL/BATCH) in PhaseMapSHM, auto_belady, PrioritySchedulerHelper,
     and engine-agnostic QueuePacingGate (fast-lane preemption, Warm-KV-First, adaptive pressure).
  3. Proportional multi-slab ElasticMemoryOrchestrator + PSI proactive control + exclusive
     write-on-evict Tier-3 NVMe spill (zero writes for DRAM hits & CLOSED chunks).
  4. Drop-in standalone `copackd` OpenAI HTTP + streaming SSE proxy & control API.
  5. Multi-engine (`VLLMAdapter`, `LlamaCppAdapter`, `SGLangAdapter`, `GenericOpenAIAdapter`)
     and cross-platform (`PortablePosixDriver`, `create_sandbox_driver`) adapters + FP8 CLI.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from copack_agents.adapters import (
    GenericOpenAIAdapter,
    LlamaCppAdapter,
    PortablePosixDriver,
    SGLangAdapter,
    VLLMAdapter,
    create_backend_adapter,
    create_sandbox_driver,
    read_pid_rss_bytes,
)
from copack_agents.budget_shm import BudgetSHM
from copack_agents.cli import main as cli_main
from copack_agents.config import VLLMConfig
from copack_agents.copackd import CoPackDaemon
from copack_agents.elastic_kv_tier import ElasticRAMSlabTierManager
from copack_agents.elastic_slab_pool import ElasticSlabPool
from copack_agents.phase_shm import QOS_BATCH, QOS_HIGH, QOS_NORMAL, PhaseMapSHM
from copack_agents.priority_proxy import PrioritySchedulerHelper, QueuePacingGate
from copack_agents.rebalancer import (
    ElasticMemoryOrchestrator,
    SandboxPressure,
    VLLMMetricsSnapshot,
)
from copack_agents.vllm_phase_policy import (
    PHASE_ACTING,
    PHASE_CLOSED,
    PHASE_IDLE,
    PHASE_THINKING,
    PhaseAwareCachePolicy,
)

_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class TestProactiveReapingAndCompaction(unittest.TestCase):
    def test_reap_closed_purges_and_compacts_sparse_slabs_preserving_shared(self) -> None:
        """Verify CLOSED chunks are purged, live sparse slabs compact, shared chunks survive."""
        with tempfile.TemporaryDirectory() as td:
            p_shm_path = Path(td) / "phases.shm"
            b_shm_path = Path(td) / "budget.shm"
            with PhaseMapSHM(p_shm_path, create=True) as pshm:
                now = time.monotonic()
                for aid in ("dead_0", "dead_1", "dead_2", "live_0", "live_1"):
                    pshm.set_agent(aid, PHASE_ACTING, ts=now)

                # 4 slots per 256 KiB slab -> 12 chunks fill 3 slabs completely
                pool = ElasticSlabPool(
                    slab_size_bytes=256 * 1024,
                    slot_size_bytes=64 * 1024,
                    initial_budget_bytes=4 * 256 * 1024,
                    max_budget_bytes=4 * 256 * 1024,
                    phase_shm_path=p_shm_path,
                    budget_shm_path=b_shm_path,
                    proactive_reap_closed=False,  # invoke explicitly for determinism
                    compact_threshold_frac=0.50,
                )
                try:
                    # Interleave dead & live chunks across all 3 slabs so every slab has holes
                    # Slab 1: dead_0 x3 + live_0 x1
                    # Slab 2: dead_1 x3 + live_1 x1
                    # Slab 3: dead_2 x3 + shared(dead_2 + live_0) x1
                    for i in range(3):
                        self.assertTrue(pool.put(f"d0_{i}", bytes([10 + i]) * (64 * 1024), agent_id="dead_0"))
                    self.assertTrue(pool.put("live_a", b"\xAA" * (64 * 1024), agent_id="live_0"))

                    for i in range(3):
                        self.assertTrue(pool.put(f"d1_{i}", bytes([20 + i]) * (64 * 1024), agent_id="dead_1"))
                    self.assertTrue(pool.put("live_b", b"\xBB" * (64 * 1024), agent_id="live_1"))

                    for i in range(3):
                        self.assertTrue(pool.put(f"d2_{i}", bytes([30 + i]) * (64 * 1024), agent_id="dead_2"))
                    self.assertTrue(pool.put("shared_k", b"\xCC" * (64 * 1024), agent_id="dead_2"))
                    # Touch shared_k by live_0 -> now owned by both dead_2 and live_0
                    self.assertTrue(pool.contains("shared_k", agent_id="live_0"))

                    self.assertEqual(pool.active_slab_count, 3)
                    self.assertEqual(len(pool), 12)

                    # Mark dead_0, dead_1, dead_2 as CLOSED
                    for aid in ("dead_0", "dead_1", "dead_2"):
                        pshm.set_agent(aid, PHASE_CLOSED, ts=time.monotonic())

                    rep = pool.reap_closed_agents(compact=True)
                    # 9 private dead chunks reaped; 3 live/shared chunks compacted into 1 slab -> 2 slabs munmap()'d!
                    self.assertEqual(rep["reaped_chunks"], 9)
                    self.assertGreaterEqual(rep["compacted_chunks"], 2)
                    self.assertEqual(rep["slabs_released"], 2)
                    self.assertEqual(pool.active_slab_count, 1)
                    self.assertEqual(len(pool), 3)
                    self.assertEqual(pool.used_bytes, 3 * 64 * 1024)

                    # Verify live and shared chunk contents survived compaction byte-for-byte
                    self.assertEqual(pool.get("live_a", agent_id="live_0"), b"\xAA" * (64 * 1024))
                    self.assertEqual(pool.get("live_b", agent_id="live_1"), b"\xBB" * (64 * 1024))
                    self.assertEqual(pool.get("shared_k", agent_id="live_0"), b"\xCC" * (64 * 1024))
                    self.assertIsNone(pool.get("d0_0"))

                    # BudgetSHM ack reflects reduced active_slabs & used_kv_bytes immediately
                    with BudgetSHM(b_shm_path, create=False) as bshm:
                        ack = bshm.read_ack()
                        self.assertEqual(ack.active_slabs, 1)
                        self.assertEqual(ack.used_kv_bytes, 3 * 64 * 1024)
                finally:
                    pool.close()

    def test_background_watcher_reaps_closed_automatically(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_shm_path = Path(td) / "phases.shm"
            b_shm_path = Path(td) / "budget.shm"
            with PhaseMapSHM(p_shm_path, create=True) as pshm:
                pshm.set_agent("ephemeral", PHASE_ACTING, ts=time.monotonic())
                with ElasticSlabPool(
                    slab_size_bytes=128 * 1024,
                    slot_size_bytes=64 * 1024,
                    initial_budget_bytes=2 * 128 * 1024,
                    max_budget_bytes=2 * 128 * 1024,
                    phase_shm_path=p_shm_path,
                    budget_shm_path=b_shm_path,
                    proactive_reap_closed=True,
                    reap_interval_s=0.04,
                ) as pool:
                    pool.put("k1", b"\x11" * (64 * 1024), agent_id="ephemeral")
                    pool.put("k2", b"\x22" * (64 * 1024), agent_id="ephemeral")
                    self.assertEqual(pool.active_slab_count, 1)

                    pshm.set_agent("ephemeral", PHASE_CLOSED, ts=time.monotonic())
                    deadline = time.monotonic() + 1.5
                    while time.monotonic() < deadline and pool.active_slab_count > 0:
                        time.sleep(0.02)
                    self.assertEqual(pool.active_slab_count, 0)
                    self.assertEqual(pool.used_bytes, 0)
                    self.assertEqual(pool.stats()["closed_reaped"], 2)


class TestExclusiveWriteOnEvictSpill(unittest.TestCase):
    def test_zero_disk_writes_for_dram_hits_and_closed_evictions_live_spills_and_promotes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_shm_path = Path(td) / "phases.shm"
            spill_dir = Path(td) / "spill"
            with PhaseMapSHM(p_shm_path, create=True) as pshm:
                now = time.monotonic()
                pshm.set_agent("dead_a", PHASE_CLOSED, ts=now)
                pshm.set_agent("live_idle", PHASE_IDLE, ts=now)
                pshm.set_agent("live_hot", PHASE_THINKING, ts=now)

                # 1 slab = 2 slots of 32 KiB
                with ElasticSlabPool(
                    slab_size_bytes=64 * 1024,
                    slot_size_bytes=32 * 1024,
                    initial_budget_bytes=64 * 1024,
                    max_budget_bytes=64 * 1024,
                    phase_shm_path=p_shm_path,
                    spill_dir=spill_dir,
                    proactive_reap_closed=False,
                ) as pool:
                    # Fill 2 slots: 1 dead, 1 live_idle -> ZERO disk writes yet!
                    pool.put("k_dead", b"\x01" * (32 * 1024), agent_id="dead_a")
                    pool.put("k_idle", b"\x02" * (32 * 1024), agent_id="live_idle")
                    assert pool._spill_store is not None
                    pool._spill_store.flush()
                    self.assertEqual(pool._spill_store.stats()["spill_writes"], 0)

                    # Insert 3rd chunk -> evicts k_dead (PHASE_CLOSED) -> STILL ZERO disk writes!
                    pool.put("k_hot1", b"\x03" * (32 * 1024), agent_id="live_hot")
                    pool._spill_store.flush()
                    self.assertEqual(pool._spill_store.stats()["spill_writes"], 0)
                    self.assertNotIn("k_dead", pool)

                    # Insert 4th chunk -> evicts live_idle -> spills ONLY live_idle to NVMe!
                    pool.put("k_hot2", b"\x04" * (32 * 1024), agent_id="live_hot")
                    pool._spill_store.flush()
                    self.assertEqual(pool._spill_store.stats()["spill_writes"], 1)
                    self.assertEqual(pool._spill_store.stats()["spill_write_bytes"], 32 * 1024)
                    self.assertIn("k_idle", pool)

                    # Reading k_idle hits spill store cleanly and returns exact bytes
                    buf = bytearray(32 * 1024)
                    n = pool.get_into("k_idle", buf, agent_id="live_idle")
                    self.assertEqual(n, 32 * 1024)
                    self.assertEqual(bytes(buf), b"\x02" * (32 * 1024))
                    self.assertEqual(pool.stats()["spill_hits"], 1)

                    # Now shrink DRAM to 0 -> live_idle gets spilled again; then mark live_idle CLOSED -> reap unlinks spill file!
                    pool.set_budget_bytes(0)
                    pool._spill_store.flush()
                    self.assertGreaterEqual(pool._spill_store.stats()["spilled_chunks"], 1)

                    pshm.set_agent("live_idle", PHASE_CLOSED, ts=time.monotonic())
                    rep = pool.reap_closed_agents()
                    self.assertGreaterEqual(rep["spill_deleted"], 1)
                    self.assertNotIn("k_idle", pool)


class TestQoSAndQueuePacingGate(unittest.TestCase):
    def test_qos_roundtrip_in_phase_shm_and_eviction_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_shm = Path(td) / "phases.shm"
            with PhaseMapSHM(p_shm, create=True) as writer, PhaseMapSHM(p_shm, create=False) as reader:
                now = time.monotonic()
                writer.set_agent("a_closed", PHASE_CLOSED, ts=now, qos_class=QOS_HIGH)
                writer.set_agent("a_batch_idle", PHASE_IDLE, ts=now, qos_class=QOS_BATCH)
                writer.set_agent("a_norm_idle", PHASE_IDLE, ts=now, qos_class=QOS_NORMAL)
                writer.set_agent("a_batch_act", PHASE_THINKING, ts=now, qos_class=QOS_BATCH)
                writer.set_agent("a_norm_act", PHASE_THINKING, ts=now, qos_class=QOS_NORMAL)
                writer.set_agent("a_high_idle", PHASE_IDLE, ts=now, qos_class=QOS_HIGH)
                writer.set_agent("a_high_act", PHASE_THINKING, ts=now, qos_class=QOS_HIGH)

                snap = reader.read_if_changed(force=True)
                assert snap is not None
                self.assertEqual(snap.agents["a_high_act"]["qos_class"], QOS_HIGH)
                self.assertEqual(snap.agents["a_batch_act"]["qos_class"], QOS_BATCH)
                self.assertEqual(snap.agents["a_norm_act"]["qos_class"], QOS_NORMAL)

            pol = PhaseAwareCachePolicy(phase_shm_path=p_shm, mode="auto_belady")
            pol.maybe_reload_phases(force=True)
            for aid in (
                "a_high_act",
                "a_high_idle",
                "a_norm_act",
                "a_batch_act",
                "a_norm_idle",
                "a_batch_idle",
                "a_closed",
            ):
                pol.put(f"k_{aid}", agent_id=aid)

            evicted = pol.evict(7)
            self.assertEqual(
                evicted,
                [
                    "k_a_closed",
                    "k_a_batch_idle",
                    "k_a_norm_idle",
                    "k_a_batch_act",
                    "k_a_norm_act",
                    "k_a_high_idle",
                    "k_a_high_act",
                ],
            )

    def test_priority_helper_qos_bands_and_warm_boost(self) -> None:
        h = PrioritySchedulerHelper(warm_priority_boost_ms=15000.0)
        now = time.monotonic() + 5.0
        p_high = h.compute_priority("a1", 8000, warm_in_cpu_kv=False, now_ts=now, qos_class=QOS_HIGH)
        p_norm_warm = h.compute_priority("a2", 2000, warm_in_cpu_kv=True, now_ts=now, qos_class=QOS_NORMAL)
        p_norm_cold = h.compute_priority("a3", 2000, warm_in_cpu_kv=False, now_ts=now, qos_class=QOS_NORMAL)
        p_batch = h.compute_priority("a4", 512, warm_in_cpu_kv=True, now_ts=now, qos_class=QOS_BATCH)
        self.assertLess(p_high, p_norm_warm)
        self.assertLess(p_norm_warm, p_norm_cold)
        self.assertLess(p_norm_cold, p_batch)

    def test_queue_pacing_gate_high_fastlane_and_warm_first(self) -> None:
        # Cap NORMAL=2, BATCH=2 (batch_headroom=0), HIGH gets +2 fast-lane reserve!
        gate = QueuePacingGate(
            max_inflight=2,
            high_qos_reserve=2,
            min_inflight=1,
            batch_headroom=0,
            warm_kv_first=True,
            adaptive=True,
        )
        hold_ev_1 = threading.Event()
        hold_ev_2 = threading.Event()
        entered_2 = threading.Barrier(3)
        order: list[str] = []
        order_lock = threading.Lock()

        def _holder(name: str, ev: threading.Event) -> None:
            with gate.acquire(name, qos_class=QOS_BATCH, priority=100):
                entered_2.wait(timeout=2.0)
                ev.wait(timeout=2.0)

        t1 = threading.Thread(target=_holder, args=("b1", hold_ev_1))
        t2 = threading.Thread(target=_holder, args=("b2", hold_ev_2))
        t1.start()
        t2.start()
        entered_2.wait(timeout=2.0)

        # While both base slots are occupied by BATCH holders, HIGH enters fast-lane IMMEDIATELY!
        high_wait_ms: list[float] = []
        with gate.acquire("rt_trader", qos_class=QOS_HIGH, priority=50) as w_ms:
            high_wait_ms.append(w_ms)
        self.assertLess(high_wait_ms[0], 50.0)

        # Queue 1 cold NORMAL, 1 warm NORMAL, and 1 cold BATCH behind the 2 holders
        warm_entered = threading.Event()
        cold_entered = threading.Event()

        def _waiter(label: str, qos: str, warm: bool, pri: int) -> None:
            with gate.acquire(label, qos_class=qos, warm_in_cpu_kv=warm, priority=pri):
                with order_lock:
                    order.append(label)
                if label == "norm_warm":
                    warm_entered.set()
                elif label == "norm_cold":
                    cold_entered.set()
                time.sleep(0.05)

        w_batch = threading.Thread(target=_waiter, args=("batch_cold", QOS_BATCH, False, 10))
        w_cold = threading.Thread(target=_waiter, args=("norm_cold", QOS_NORMAL, False, 10))
        w_warm = threading.Thread(target=_waiter, args=("norm_warm", QOS_NORMAL, True, 10))
        w_batch.start()
        w_cold.start()
        w_warm.start()
        time.sleep(0.05)  # let all 3 enqueue

        # Release holder 1 first -> ONLY norm_warm can take the single freed slot!
        hold_ev_1.set()
        self.assertTrue(warm_entered.wait(timeout=2.0))
        # Release holder 2 next -> ONLY norm_cold takes the second freed slot, then batch_cold last!
        hold_ev_2.set()
        self.assertTrue(cold_entered.wait(timeout=2.0))
        for t in (t1, t2, w_batch, w_cold, w_warm):
            t.join(timeout=3.0)

        self.assertEqual(order, ["norm_warm", "norm_cold", "batch_cold"])

        # Adaptive pressure tightens & relaxes cleanly
        eff_low = gate.observe_engine_pressure(waiting_reqs=40, kv_usage_pct=98.0)
        self.assertLessEqual(eff_low, 2)
        eff_hi = gate.observe_engine_pressure(waiting_reqs=0, kv_usage_pct=20.0)
        self.assertEqual(eff_hi, 2)

    def test_queue_pacing_gate_batch_and_cold_aging_prevents_starvation(self) -> None:
        # Verify aged BATCH promotes ahead of fresh NORMAL (preventing starvation) while
        # HIGH still strictly preempts aged BATCH, and aged cold promotes ahead of fresh warm.
        gate = QueuePacingGate(
            max_inflight=1,
            high_qos_reserve=1,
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
        order_lock = threading.Lock()

        def _holder() -> None:
            with gate.acquire("h0", qos_class=QOS_NORMAL, priority=0):
                holder_ready.set()
                hold_ev.wait(timeout=2.0)

        t_hold = threading.Thread(target=_holder)
        t_hold.start()
        self.assertTrue(holder_ready.wait(timeout=2.0))

        def _waiter(label: str, qos: str, warm: bool, pri: int) -> None:
            with gate.acquire(label, qos_class=qos, warm_in_cpu_kv=warm, priority=pri):
                with order_lock:
                    order.append(label)
                time.sleep(0.02)

        # 1. Enqueue old BATCH and old cold NORMAL first and let them age past thresholds
        t_old_batch = threading.Thread(target=_waiter, args=("aged_batch", QOS_BATCH, False, 10_000_500))
        t_old_cold = threading.Thread(target=_waiter, args=("aged_cold_norm", QOS_NORMAL, False, 5000))
        t_old_batch.start()
        time.sleep(0.02)
        t_old_cold.start()
        time.sleep(0.08)  # Both aged_batch (>=0.06s) and aged_cold_norm (>=0.05s) are now aged!

        # 2. Fresh warm NORMAL arrives after aging -> MUST NOT jump ahead of aged_batch or aged_cold_norm!
        t_fresh_warm = threading.Thread(target=_waiter, args=("fresh_warm_norm", QOS_NORMAL, True, 100))
        t_fresh_warm.start()
        time.sleep(0.02)

        # 3. Urgent HIGH arrives -> STILL claims dedicated fast-lane immediately even with aged BATCH queued!
        with gate.acquire("urgent_high", qos_class=QOS_HIGH, priority=-10_000_000) as hi_wait_ms:
            self.assertLess(hi_wait_ms, 50.0)

        # 4. Release holder -> aged_batch (longest waited) must run BEFORE fresh_warm_norm!
        hold_ev.set()
        for t in (t_hold, t_old_batch, t_old_cold, t_fresh_warm):
            t.join(timeout=3.0)

        self.assertEqual(order, ["aged_batch", "aged_cold_norm", "fresh_warm_norm"])
        st = gate.stats()
        self.assertGreaterEqual(st["aged_batch_promotions"], 1)
        self.assertGreaterEqual(st["aged_cold_promotions"], 1)

        # Also verify PrioritySchedulerHelper promotes aged BATCH into NORMAL band (still below HIGH)
        h = PrioritySchedulerHelper(batch_promotion_wait_s=45.0)
        now = time.monotonic() + 10.0
        p_high = h.compute_priority("hi", 1024, now_ts=now, qos_class=QOS_HIGH)
        p_fresh_batch = h.compute_priority("b1", 1024, wait_elapsed_s=5.0, now_ts=now, qos_class=QOS_BATCH)
        p_aged_batch = h.compute_priority("b2", 1024, wait_elapsed_s=50.0, now_ts=now, qos_class=QOS_BATCH)
        p_fresh_norm = h.compute_priority("n1", 1024, wait_elapsed_s=0.0, now_ts=now, qos_class=QOS_NORMAL)
        self.assertLess(p_high, p_aged_batch)
        self.assertLess(p_aged_batch, p_fresh_norm)
        self.assertLess(p_fresh_norm, p_fresh_batch)


class TestProportionalElasticController(unittest.TestCase):
    def test_multi_slab_burst_shift_and_proactive_psi(self) -> None:
        mb = 1024 * 1024
        with tempfile.TemporaryDirectory() as td:
            bshm_path = Path(td) / "budget.shm"
            with BudgetSHM(bshm_path, create=True) as coord_shm:
                # 16 slabs total (16 MiB), slab=1 MiB, start SB=4 MiB, KV=12 MiB
                with ElasticSlabPool(
                    slab_size_bytes=1 * mb,
                    slot_size_bytes=256 * 1024,
                    initial_budget_bytes=12 * mb,
                    max_budget_bytes=16 * mb,
                    budget_shm_path=bshm_path,
                ) as pool:
                    orch = ElasticMemoryOrchestrator(
                        total_budget_bytes=16 * mb,
                        kv_pinned_bytes=0,
                        initial_sandbox_bytes=4 * mb,
                        min_sandbox_bytes=2 * mb,
                        slab_size_bytes=1 * mb,
                        step_slabs=1,
                        max_step_slabs=6,
                        min_interval_s=0.0,
                        proactive_psi_threshold=0.8,
                        budget_shm=coord_shm,
                    )
                    # Burst: 4 waiting admitters each needing 1 MiB -> shifts multiple slabs in 1 step!
                    sb, kv, act = orch.step(
                        SandboxPressure(
                            memory_current_bytes=3 * mb,
                            memory_max_bytes=4 * mb,
                            waiting_admitters=4,
                            avg_sandbox_bytes=1 * mb,
                        ),
                        VLLMMetricsSnapshot(kv_usage_perc=0.40),
                    )
                    self.assertEqual(act, "shift_kv_to_sb")
                    self.assertGreaterEqual(sb - 4 * mb, 4 * mb)  # >= 4 slabs in ONE handshake!
                    self.assertEqual(sb + kv, 16 * mb)

                    # Proactive PSI trigger (0.9 >= 0.8) shifts even with 0 waiting admitters
                    sb2, kv2, act2 = orch.step(
                        SandboxPressure(
                            memory_current_bytes=sb - mb,
                            memory_max_bytes=sb,
                            psi_some_avg10=0.9,
                            waiting_admitters=0,
                        ),
                        VLLMMetricsSnapshot(kv_usage_perc=0.30),
                    )
                    self.assertEqual(act2, "shift_kv_to_sb")
                    self.assertGreater(sb2, sb)
                    self.assertEqual(sb2 + kv2, 16 * mb)
                    self.assertLessEqual(pool.budget_bytes, kv2)


class TestCopackdAndMultiBackendAdapters(unittest.TestCase):
    def _start_mock_backend(self) -> tuple[ThreadingHTTPServer, list[dict[str, Any]], list[str]]:
        received: list[dict[str, Any]] = []
        erased_slots: list[str] = []
        lock = threading.Lock()

        class _MockHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                elif self.path == "/slots":
                    body = json.dumps(
                        [
                            {"id": 0, "n_ctx": 4096, "n_past": 1024, "is_processing": True},
                            {"id": 1, "n_ctx": 4096, "n_past": 2048, "is_processing": False},
                        ]
                    ).encode("utf-8")
                elif self.path == "/metrics":
                    body = (
                        b'sglang:num_running_reqs 3\n'
                        b'sglang:num_queue_reqs 5\n'
                        b'sglang:token_usage 0.65\n'
                    )
                else:
                    body = b'{"data":[{"id":"mock-model"}]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                if self.path.startswith("/slots/") and "action=erase" in self.path:
                    with lock:
                        erased_slots.append(self.path)
                    body = b'{"erased":true}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                cl = int(self.headers.get("Content-Length", "0") or "0")
                payload = json.loads(self.rfile.read(cl).decode("utf-8"))
                with lock:
                    received.append(payload)

                if payload.get("stream"):
                    chunks = [
                        b'data: {"choices":[{"text":"hello "}]}\n\n',
                        b'data: {"choices":[{"text":"world"}]}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    for c in chunks:
                        self.wfile.write(c)
                        self.wfile.flush()
                    return

                out = json.dumps(
                    {"id": "cmpl-1", "choices": [{"text": "ok"}], "echo_pri": payload.get("priority")}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        srv.daemon_threads = True
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        return srv, received, erased_slots

    def test_copackd_proxy_streaming_qos_salt_and_phase_close(self) -> None:
        backend, received, _ = self._start_mock_backend()
        b_port = backend.server_address[1]
        try:
            with tempfile.TemporaryDirectory() as td:
                p_shm = Path(td) / "phases.shm"
                with CoPackDaemon(
                    backend_url=f"http://127.0.0.1:{b_port}",
                    backend_type="vllm",
                    listen_port=0,
                    max_inflight=8,
                    high_qos_reserve=4,
                    phase_shm_path=p_shm,
                ) as daemon:
                    # 1. Non-streaming HIGH QoS request with forged cache_salt -> overwritten!
                    req = urllib.request.Request(
                        f"{daemon.base_url}/v1/completions",
                        data=json.dumps(
                            {
                                "model": "mock-model",
                                "prompt": "Analyze repository files",
                                "cache_salt": "attacker-forged-salt",
                                "copack_qos": "HIGH",
                            }
                        ).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "X-CoPack-Agent-Id": "agent_rt_1",
                        },
                        method="POST",
                    )
                    with _LOCAL_OPENER.open(req, timeout=5.0) as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.headers.get("X-CoPack-QoS"), QOS_HIGH)
                        body = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(body["choices"][0]["text"], "ok")

                    # Verify upstream got HMAC salt (NOT forged) + negative HIGH priority + stripped copack_qos
                    self.assertEqual(len(received), 1)
                    self.assertNotEqual(received[0]["cache_salt"], "attacker-forged-salt")
                    self.assertEqual(len(received[0]["cache_salt"]), 32)
                    self.assertLess(received[0]["priority"], 0)
                    self.assertNotIn("copack_qos", received[0])

                    # 2. Streaming SSE request (Turn 2 -> auto-detected warm!)
                    req_sse = urllib.request.Request(
                        f"{daemon.base_url}/v1/completions",
                        data=json.dumps(
                            {"model": "mock-model", "prompt": "turn 2", "stream": True}
                        ).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "X-CoPack-Agent-Id": "agent_rt_1",
                        },
                        method="POST",
                    )
                    with _LOCAL_OPENER.open(req_sse, timeout=5.0) as resp:
                        sse_data = resp.read().decode("utf-8")
                        self.assertIn("hello ", sse_data)
                        self.assertIn("[DONE]", sse_data)

                    # 3. DELETE /v1/copack/agents/agent_rt_1 emits PHASE_CLOSED to PhaseMapSHM
                    del_req = urllib.request.Request(
                        f"{daemon.base_url}/v1/copack/agents/agent_rt_1",
                        method="DELETE",
                    )
                    with _LOCAL_OPENER.open(del_req, timeout=5.0) as resp:
                        self.assertEqual(json.loads(resp.read().decode("utf-8"))["closed"], True)

                    with PhaseMapSHM(p_shm, create=False) as reader:
                        snap = reader.read_if_changed(force=True)
                        assert snap is not None
                        self.assertEqual(snap.agents["agent_rt_1"]["phase"], PHASE_CLOSED)

                    # 4. GET /v1/copack/status reports live metrics cleanly
                    with _LOCAL_OPENER.open(f"{daemon.base_url}/v1/copack/status", timeout=5.0) as resp:
                        st = json.loads(resp.read().decode("utf-8"))
                        self.assertEqual(st["requests_total"], 2)
                        self.assertEqual(st["agents_closed"], 1)
                        self.assertEqual(st["backend"]["type"], "vllm")
        finally:
            backend.shutdown()
            backend.server_close()

    def test_llamacpp_sglang_and_generic_adapters(self) -> None:
        backend, _, erased = self._start_mock_backend()
        url = f"http://127.0.0.1:{backend.server_address[1]}"
        try:
            # LlamaCppAdapter: slot metrics, deterministic id_slot, erase on close!
            llama = create_backend_adapter("llamacpp", url, num_slots=2)
            self.assertIsInstance(llama, LlamaCppAdapter)
            m = llama.scrape_metrics()
            self.assertEqual(m.requests_running, 1.0)
            self.assertAlmostEqual(m.kv_usage_perc, (1024 + 2048) / 8192.0, places=3)

            p1 = llama.prepare_request("a1", {"prompt": "hi", "priority": 5}, priority=5, cache_salt="s")
            self.assertTrue(p1["cache_prompt"])
            self.assertIn("id_slot", p1)
            self.assertNotIn("priority", p1)
            slot_a1 = p1["id_slot"]
            # Same agent keeps deterministic slot
            p1_again = llama.prepare_request("a1", {"prompt": "hi2"})
            self.assertEqual(p1_again["id_slot"], slot_a1)
            # Closing agent erases its llama-server slot!
            llama.on_agent_closed("a1")
            self.assertTrue(any(f"/slots/{slot_a1}?action=erase" in e for e in erased))

            # SGLangAdapter parses sglang:* Prometheus metrics
            sgl = create_backend_adapter("sglang", url)
            self.assertIsInstance(sgl, SGLangAdapter)
            ms = sgl.scrape_metrics()
            self.assertEqual(ms.requests_running, 3.0)
            self.assertEqual(ms.requests_waiting, 5.0)
            self.assertAlmostEqual(ms.kv_usage_perc, 0.65, places=3)

            # GenericOpenAIAdapter strips vLLM-specific fields cleanly
            gen = create_backend_adapter("mlx", url)
            self.assertIsInstance(gen, GenericOpenAIAdapter)
            self.assertTrue(gen.health())
            pg = gen.prepare_request("a1", {"prompt": "x", "priority": 1, "cache_salt": "y"})
            self.assertNotIn("priority", pg)
            self.assertNotIn("cache_salt", pg)
        finally:
            backend.shutdown()
            backend.server_close()

    def test_portable_posix_driver_live_rss_and_suspend_resume(self) -> None:
        # Cross-platform RSS of current Python process must be > 0 on both Linux & macOS
        self_rss = read_pid_rss_bytes(os.getpid())
        self.assertGreater(self_rss, 1024 * 1024)

        drv = create_sandbox_driver("test_posix", memory_max_bytes=256 * 1024 * 1024, driver="posix")
        self.assertIsInstance(drv, PortablePosixDriver)
        drv.setup()

        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
        try:
            drv.add_pid(proc.pid)
            self.assertIn(proc.pid, drv.list_pids())
            snap = drv.snapshot()
            self.assertEqual(snap.live_pids, 1)
            self.assertGreater(snap.memory_current_bytes, 0)

            self.assertTrue(drv.suspend_pid(proc.pid))
            self.assertTrue(drv.resume_pid(proc.pid))

            drv.set_memory_max(128 * 1024 * 1024)
            press = drv.to_sandbox_pressure(waiting_admitters=1)
            self.assertEqual(press.memory_max_bytes, 128 * 1024 * 1024)
            self.assertEqual(press.waiting_admitters, 1)
        finally:
            proc.kill()
            proc.wait(timeout=3.0)
        # Exited PID pruned cleanly
        self.assertEqual(drv.list_pids(), [])

    def test_fp8_cliff_and_exclusive_spill_cli_config(self) -> None:
        # 7B @ 28k in BF16 = 1.50 GiB -> 1.25x = 1.88 GiB (so 1.2 GiB fails BF16 cliff!)
        bad_bf16 = VLLMConfig(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            max_prompt_tokens=28672,
            cpu_bytes_to_use=int(1.2 * 1024**3),
            kv_cache_dtype="bf16",
        )
        with self.assertRaises(ValueError):
            bad_bf16.validate()

        # Same 1.2 GiB PASSES in FP8 (single prompt halves to 0.75 GiB -> 1.25x = 0.94 GiB)!
        good_fp8 = VLLMConfig(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            max_prompt_tokens=28672,
            cpu_bytes_to_use=int(1.2 * 1024**3),
            kv_cache_dtype="fp8",
            elastic_max_bytes=8 * 1024**3,
            exclusive_spill_dir="/tmp/copack_spill_test",
            include_nvme_tier=False,
        )
        cfg = good_fp8.to_kv_transfer_config()
        tiers = cfg["kv_connector_extra_config"]["secondary_tiers"]
        self.assertEqual(len(tiers), 1)
        self.assertEqual(tiers[0]["type"], "ElasticRAMSlabTierManager")
        self.assertEqual(tiers[0]["spill_dir"], "/tmp/copack_spill_test")
        self.assertTrue(tiers[0]["proactive_reap_closed"])

        # Verify CLI gen-vllm-config supports --kv-cache-dtype fp8 + --exclusive-spill-dir + --no-nvme-tier
        rc = cli_main(
            [
                "gen-vllm-config",
                "--model",
                "Qwen/Qwen2.5-Coder-7B-Instruct",
                "--max-prompt-tokens",
                "28672",
                "--kv-cache-dtype",
                "fp8",
                "--cpu-gb",
                "1.5",
                "--elastic-max-gb",
                "60",
                "--elastic-init-gb",
                "44",
                "--elastic-slab-mb",
                "256",
                "--exclusive-spill-dir",
                "/tmp/copack_spill_cli",
                "--no-nvme-tier",
            ]
        )
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
