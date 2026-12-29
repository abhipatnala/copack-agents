"""Unit, concurrency, OS-RSS, and two-phase handshake tests for Milestone 2 Elastic RAM Sharing."""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from benchmarks.elastic_ram_bench import run_local_comparison
from copack_agents.budget_shm import BudgetSHM
from copack_agents.cgroup import CgroupV2Controller, read_proc_vmrss_bytes
from copack_agents.config import CoordinatorConfig, PathsConfig, VLLMConfig
from copack_agents.elastic_kv_tier import (
    ElasticRAMSlabTierManager,
    StandaloneJobMetadata,
    StandaloneLookupResult,
)
from copack_agents.elastic_slab_pool import ElasticSlabPool
from copack_agents.fc_coordinator import AgentPhase, FCCoordinator
from copack_agents.phase_shm import PhaseMapSHM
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
)


def _live_process_resident_bytes() -> int | None:
    """Return current live physical resident bytes (Linux VmRSS or macOS phys_footprint)."""
    if platform.system() == "Linux":
        b = read_proc_vmrss_bytes(os.getpid())
        return b if b > 0 else None
    if platform.system() == "Darwin":
        try:
            # macOS proc_pid_rusage(pid, RUSAGE_INFO_V2=2, &rusage_info_v2)
            # ri_phys_footprint is uint64 at byte offset 72 in struct rusage_info_v2.
            lib = ctypes.CDLL(ctypes.util.find_library("System") or "/usr/lib/libSystem.B.dylib")
            buf = (ctypes.c_uint64 * 64)()
            rc = lib.proc_pid_rusage(os.getpid(), 2, ctypes.byref(buf))
            if rc == 0:
                return int(buf[9])  # offset 9 * 8 = 72 -> ri_phys_footprint
        except Exception:
            return None
    return None


class TestBudgetSHM(unittest.TestCase):
    def test_roundtrip_and_async_ack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "budget.shm"
            with BudgetSHM(p, create=True) as coord, BudgetSHM(p, create=False) as kv:
                coord.reset(
                    total_budget_bytes=8 * 1024**3,
                    sandbox_cap_bytes=4 * 1024**3,
                    kv_pinned_bytes=1 * 1024**3,
                    initial_kv_elastic_bytes=3 * 1024**3,
                    slab_size_bytes=128 * 1024**2,
                )
                req = kv.read_request()
                self.assertTrue(req.magic_ok)
                self.assertTrue(req.active)
                self.assertGreaterEqual(req.req_seq, 2)  # monotonic across init + reset
                self.assertEqual(req.target_kv_bytes, 3 * 1024**3)
                self.assertEqual(req.sandbox_cap_bytes, 4 * 1024**3)

                seq = coord.publish_request(target_kv_bytes=2 * 1024**3, urgent=True)
                self.assertEqual(seq, req.req_seq + 1)
                req2 = kv.read_request()
                self.assertTrue(req2.drain_urgent)
                self.assertEqual(req2.target_kv_bytes, 2 * 1024**3)

                # Async acknowledgement from peer thread
                def _peer_ack() -> None:
                    time.sleep(0.02)
                    kv.publish_ack(
                        ack_seq=seq,
                        acked_kv_bytes=2 * 1024**3,
                        used_kv_bytes=512 * 1024**2,
                        active_slabs=16,
                        slab_size_bytes=128 * 1024**2,
                        tier2_hits=100,
                        tier2_misses=10,
                        tier2_evictions=5,
                        last_drain_us=1200,
                    )

                t = threading.Thread(target=_peer_ack)
                t.start()
                ok, ack = coord.wait_for_ack(seq, timeout_s=1.0)
                t.join()
                self.assertTrue(ok)
                self.assertEqual(ack.ack_seq, seq)
                self.assertEqual(ack.acked_kv_bytes, 2 * 1024**3)
                self.assertEqual(ack.active_slabs, 16)
                self.assertEqual(ack.tier2_hits, 100)

                # Timeout returns False cleanly without blocking forever
                seq3 = coord.publish_request(target_kv_bytes=1 * 1024**3)
                ok3, _ = coord.wait_for_ack(seq3, timeout_s=0.03)
                self.assertFalse(ok3)


class TestElasticSlabPool(unittest.TestCase):
    def test_os_mmap_rss_grows_and_reclaims_on_munmap(self) -> None:
        """Verify real OS physical memory grows on slab allocation and drops on shrink."""
        slab_mb = 16
        n_slabs = 8  # 128 MiB total
        mb = 1024 * 1024
        chunk_bytes = 1 * mb
        payload = bytes((i % 251 for i in range(chunk_bytes)))

        rss_before = _live_process_resident_bytes()
        with ElasticSlabPool(
            slab_size_bytes=slab_mb * mb,
            slot_size_bytes=chunk_bytes,
            initial_budget_bytes=n_slabs * slab_mb * mb,
            max_budget_bytes=n_slabs * slab_mb * mb,
        ) as pool:
            for i in range(n_slabs * slab_mb):
                ok = pool.put(f"k_{i}", payload, agent_id=f"a_{i % 4}")
                self.assertTrue(ok)

            self.assertEqual(pool.active_slab_count, n_slabs)
            self.assertEqual(pool.allocated_bytes, n_slabs * slab_mb * mb)

            # Spot-check byte-exact zero-copy read_into
            out = bytearray(chunk_bytes)
            n_read = pool.get_into("k_42", out, agent_id="a_2")
            self.assertEqual(n_read, chunk_bytes)
            self.assertEqual(bytes(out), payload)

            rss_peak = _live_process_resident_bytes()

            # Shrink all the way to 0 -> munmap() all 8 slabs
            new_b = pool.set_budget_bytes(0)
            self.assertEqual(new_b, 0)
            self.assertEqual(pool.active_slab_count, 0)
            self.assertEqual(pool.allocated_bytes, 0)
            self.assertEqual(len(pool), 0)
            self.assertEqual(pool.slab_releases, n_slabs)

            rss_after = _live_process_resident_bytes()
            if rss_before is not None and rss_peak is not None and rss_after is not None:
                gained_mb = (rss_peak - rss_before) / float(mb)
                freed_mb = (rss_peak - rss_after) / float(mb)
                self.assertGreater(gained_mb, 80.0, f"Expected >=80 MiB RSS growth, got {gained_mb:.1f} MiB")
                self.assertGreater(freed_mb, 80.0, f"Expected >=80 MiB OS RSS reclaim, got {freed_mb:.1f} MiB")

    def test_phase_aware_victim_slab_and_hot_evacuation(self) -> None:
        """CLOSED slabs drain before ACTIVE/SHARED; hot SHARED chunks evacuate to survivor slabs."""
        kb = 1024
        slab_sz = 64 * kb
        slot_sz = 16 * kb  # 4 slots per slab

        with ElasticSlabPool(
            slab_size_bytes=slab_sz,
            slot_size_bytes=slot_sz,
            initial_budget_bytes=3 * slab_sz,
            max_budget_bytes=3 * slab_sz,
            evacuate_hot_chunks=True,
            evacuate_min_bucket=4,
        ) as pool:
            now = time.monotonic()
            pool.policy.set_phases_direct(
                {
                    "closed_ag": {"phase": PHASE_CLOSED, "ts": now},
                    "idle_ag": {"phase": PHASE_IDLE, "ts": now},
                    "hot_ag": {"phase": PHASE_ACTING, "ts": now, "expected_tool_s": 0.4},
                    "peer_ag": {"phase": PHASE_ACTING, "ts": now, "expected_tool_s": 0.4},
                },
                queue_wait_ewma_s=0.3,
            )

            # Fill Slab 1 with CLOSED agent (4 slots)
            for i in range(4):
                pool.put(f"closed_{i}", bytes([10 + i]) * slot_sz, agent_id="closed_ag")

            # Fill Slab 2 with 3 IDLE + 1 hot SHARED chunk (4 slots)
            for i in range(3):
                pool.put(f"idle_{i}", bytes([20 + i]) * slot_sz, agent_id="idle_ag")
            hot_payload = bytes([0xFE]) * slot_sz
            pool.put("shared_hot", hot_payload, agent_id="hot_ag")
            pool.policy.tag_chunk("shared_hot", "peer_ag")

            # Fill Slab 3 with 2 hot ACTING chunks (leaving 2 free slots for evacuation!)
            for i in range(2):
                pool.put(f"act_{i}", bytes([30 + i]) * slot_sz, agent_id="hot_ag")

            self.assertEqual(pool.active_slab_count, 3)

            # Shrink 3 -> 2 slabs: MUST pick Slab 1 (CLOSED) first!
            pool.set_budget_bytes(2 * slab_sz)
            self.assertEqual(pool.active_slab_count, 2)
            self.assertNotIn("closed_0", pool)
            self.assertIn("shared_hot", pool)
            self.assertIn("act_0", pool)

            # Shrink 2 -> 1 slab: MUST drop Slab 2 (3 IDLE + 1 SHARED) AND evacuate `shared_hot`
            # into Slab 3's free slot without losing its bytes!
            pool.set_budget_bytes(1 * slab_sz)
            self.assertEqual(pool.active_slab_count, 1)
            self.assertGreaterEqual(pool.hot_evacuations, 1)
            self.assertIn("shared_hot", pool)
            self.assertEqual(pool.get("shared_hot"), hot_payload)
            self.assertIn("act_0", pool)
            self.assertNotIn("idle_0", pool)

    def test_concurrent_rw_and_rapid_resize_storm(self) -> None:
        """Stress multi-threaded puts/gets/removes concurrently with rapid shrink/grow storms."""
        kb = 1024
        slab_sz = 64 * kb
        slot_sz = 8 * kb
        errors: list[str] = []
        stop = threading.Event()

        with ElasticSlabPool(
            slab_size_bytes=slab_sz,
            slot_size_bytes=slot_sz,
            initial_budget_bytes=4 * slab_sz,
            max_budget_bytes=8 * slab_sz,
        ) as pool:
            payloads = {i: bytes([i % 251]) * slot_sz for i in range(64)}

            def _worker(tid: int) -> None:
                dst = bytearray(slot_sz)
                idx = tid
                while not stop.is_set():
                    k = idx % 64
                    key = f"k_{k}"
                    try:
                        pool.put(key, payloads[k], agent_id=f"ag_{tid}")
                        n = pool.get_into(key, dst, agent_id=f"ag_{tid}")
                        if n > 0:
                            if n != slot_sz or dst[0] != (k % 251) or dst[-1] != (k % 251):
                                errors.append(f"Corrupted payload for {key}: n={n} b0={dst[0]}")
                        if idx % 11 == 0:
                            pool.remove(key)
                    except Exception as exc:
                        errors.append(f"Worker {tid} error: {exc!r}")
                    idx += 1

            threads = [threading.Thread(target=_worker, args=(t,)) for t in range(6)]
            for t in threads:
                t.start()

            # Rapidly oscillate slab budget across 0, 1, 2, 4, 8 slabs
            for step in range(80):
                n_slabs = (step * 3) % 9
                pool.set_budget_bytes(n_slabs * slab_sz, urgent=(step % 5 == 0))
                self.assertLessEqual(pool.active_slab_count, n_slabs)

            stop.set()
            for t in threads:
                t.join(timeout=5.0)

            self.assertEqual(errors, [])
            pool.set_budget_bytes(0)
            self.assertEqual(pool.active_slab_count, 0)


class TestElasticTierAndOrchestrator(unittest.TestCase):
    def test_vllm_tier2_adapter_store_load_and_parent_ctx_views(self) -> None:
        """Verify SecondaryTierManager contract with both direct buffers and SharedOffloadRegion page_ids."""
        kb = 1024
        slab_sz = 64 * kb
        slot_sz = 16 * kb

        class _MockParentCtx:
            def __init__(self, n_pages: int, page_bytes: int) -> None:
                self.kv_view = bytearray(n_pages * page_bytes)
                self.page_size_bytes = page_bytes

        class _MockSpec:
            def __init__(self, keys: list[str], page_ids: list[int]) -> None:
                self.keys = keys
                self.page_ids = page_ids

        class _MockJob:
            def __init__(self, job_id: int, spec: _MockSpec, req_context: object = None) -> None:
                self.job_id = job_id
                self.spec = spec
                self.req_context = req_context

        with tempfile.TemporaryDirectory() as td:
            bshm_path = Path(td) / "budget.shm"
            bshm = BudgetSHM(bshm_path, create=True)
            bshm.reset(
                total_budget_bytes=4 * slab_sz,
                sandbox_cap_bytes=2 * slab_sz,
                kv_pinned_bytes=0,
                initial_kv_elastic_bytes=2 * slab_sz,
                slab_size_bytes=slab_sz,
            )

            pctx = _MockParentCtx(n_pages=4, page_bytes=slot_sz)
            # Fill host page 0 & page 1 with distinct patterns
            pctx.kv_view[0:slot_sz] = bytes([0x33]) * slot_sz
            pctx.kv_view[slot_sz : 2 * slot_sz] = bytes([0x77]) * slot_sz

            with ElasticRAMSlabTierManager(
                parent_ctx=pctx,
                slab_size_bytes=slab_sz,
                slot_size_bytes=slot_sz,
                initial_budget_bytes=2 * slab_sz,
                max_budget_bytes=4 * slab_sz,
                budget_shm_path=bshm_path,
                n_workers=2,
            ) as tier:
                self.assertEqual(tier.lookup("blk_a"), StandaloneLookupResult.MISS)

                # Store via ParentContext page_ids (vLLM SharedOffloadRegion pattern)
                req_ctx = type("Req", (), {"kv_transfer_params": {"agent_id": "ag_1"}})()
                tier.submit_store(_MockJob(1, _MockSpec(["blk_a", "blk_b"], [0, 1]), req_ctx))
                tier.drain_jobs()
                finished = tier.get_finished_jobs()
                self.assertEqual(len(finished), 1)
                self.assertTrue(finished[0].success)

                self.assertEqual(tier.lookup("blk_a", req_ctx), StandaloneLookupResult.HIT)
                self.assertEqual(tier.lookup("blk_b", req_ctx), StandaloneLookupResult.HIT)

                # Promote back into clean host pages 2 & 3
                tier.submit_load(_MockJob(2, _MockSpec(["blk_a", "blk_b"], [2, 3]), req_ctx))
                tier.drain_jobs()
                fin2 = tier.get_finished_jobs()
                self.assertEqual(len(fin2), 1)
                self.assertTrue(fin2[0].success)
                self.assertEqual(bytes(pctx.kv_view[2 * slot_sz : 3 * slot_sz]), bytes([0x33]) * slot_sz)
                self.assertEqual(bytes(pctx.kv_view[3 * slot_sz : 4 * slot_sz]), bytes([0x77]) * slot_sz)

                # Also verify exact vLLM 0.35.0 primary_kv_view + TransferJob(chunk_ids=...) contract
                raw_primary = bytearray(4 * slot_sz)
                raw_primary[0:slot_sz] = bytes([0xAA]) * slot_sz
                raw_primary[slot_sz : 2 * slot_sz] = bytes([0xBB]) * slot_sz
                primary_2d = memoryview(raw_primary).cast("B", shape=(4, slot_sz))
                with ElasticRAMSlabTierManager(
                    primary_kv_view=primary_2d,
                    slab_size_bytes=slab_sz,
                    initial_budget_bytes=2 * slab_sz,
                    max_budget_bytes=4 * slab_sz,
                    n_workers=2,
                ) as vllm_tier:
                    vllm_tier.submit_store(
                        StandaloneJobMetadata(job_id=10, keys=["v0", "v1"], chunk_ids=[0, 1], req_context=req_ctx)
                    )
                    vllm_tier.drain_jobs()
                    res_s = vllm_tier.get_finished_jobs()
                    self.assertEqual(len(res_s), 1)
                    self.assertTrue(res_s[0].success)
                    self.assertEqual(res_s[0].transfer_bytes, 2 * slot_sz)

                    vllm_tier.submit_load(
                        StandaloneJobMetadata(job_id=11, keys=["v0", "v1"], chunk_ids=[2, 3], is_promotion=True, req_context=req_ctx)
                    )
                    vllm_tier.drain_jobs()
                    res_l = vllm_tier.get_finished_jobs()
                    self.assertEqual(len(res_l), 1)
                    self.assertTrue(res_l[0].success)
                    self.assertEqual(bytes(raw_primary[2 * slot_sz : 3 * slot_sz]), bytes([0xAA]) * slot_sz)
                    self.assertEqual(bytes(raw_primary[3 * slot_sz : 4 * slot_sz]), bytes([0xBB]) * slot_sz)

                # Also verify StandaloneJobMetadata direct buffers
                direct_buf = bytearray(slot_sz)
                tier.submit_load(StandaloneJobMetadata(job_id=3, keys=["blk_a"], buffers=[direct_buf]))
                tier.drain_jobs()
                self.assertEqual(bytes(direct_buf), bytes([0x33]) * slot_sz)

                # Verify background BudgetSHM watcher shrinks & acks in < 500 ms
                seq = bshm.publish_request(target_kv_bytes=0, urgent=True)
                ok, ack = bshm.wait_for_ack(seq, timeout_s=1.0)
                self.assertTrue(ok)
                self.assertEqual(ack.acked_kv_bytes, 0)
                self.assertEqual(ack.active_slabs, 0)
                self.assertEqual(tier.lookup("blk_a"), StandaloneLookupResult.MISS)
            bshm.close()

    def test_two_phase_orchestrator_conservation_and_abort_safety(self) -> None:
        """Verify shrink-before-grow ordering, busy-sandbox abort, and KV-timeout rollback."""
        mb = 1024 * 1024
        slab = 1 * mb
        events: list[str] = []

        with tempfile.TemporaryDirectory() as td:
            bshm_path = Path(td) / "budget.shm"
            bshm = BudgetSHM(bshm_path, create=True)
            cg = CgroupV2Controller("mock_el", memory_max_bytes=4 * mb, swap_max_bytes=0, mock=True)

            allow_shrink = {"ok": False}

            def _pre_shrink(target_sb: int) -> bool:
                events.append(f"pre_shrink:{target_sb // mb}")
                return allow_shrink["ok"]

            def _post_resize(new_sb: int) -> None:
                events.append(f"post_resize:{new_sb // mb}")

            orch = ElasticMemoryOrchestrator(
                total_budget_bytes=8 * mb,
                kv_pinned_bytes=1 * mb,
                initial_sandbox_bytes=4 * mb,
                min_sandbox_bytes=2 * mb,
                min_kv_elastic_bytes=1 * mb,
                slab_size_bytes=slab,
                step_slabs=1,
                min_interval_s=0.0,
                shrink_ack_timeout_s=0.08,
                budget_shm=bshm,
                cgroup=cg,
                pre_shrink_hook=_pre_shrink,
                post_resize_hook=_post_resize,
            )

            # 1. KV hot + sandbox busy -> pre_shrink returns False -> abort safely!
            sb_cool = SandboxPressure(memory_current_bytes=1 * mb, memory_max_bytes=4 * mb)
            kv_hot = VLLMMetricsSnapshot(kv_usage_perc=0.92)
            sb_cap, kv_el, act = orch.step(sb_cool, kv_hot, now=1.0)
            self.assertEqual(act, "abort_sb_busy")
            self.assertEqual(sb_cap, 4 * mb)
            self.assertEqual(kv_el, 3 * mb)
            self.assertEqual(orch.shrink_aborts_sandbox, 1)

            # 2. Allow sandbox shrink -> Sandbox -> KV succeeds (shrink sandbox BEFORE growing KV!)
            allow_shrink["ok"] = True
            sb_cap, kv_el, act = orch.step(sb_cool, kv_hot, now=2.0)
            self.assertEqual(act, "shift_sb_to_kv")
            self.assertEqual(sb_cap, 3 * mb)
            self.assertEqual(kv_el, 4 * mb)
            self.assertEqual(cg.memory_max_bytes, 3 * mb)
            self.assertEqual(bshm.read_request().target_kv_bytes, 4 * mb)
            self.assertEqual(events[-2:], ["pre_shrink:3", "post_resize:3"])

            # 3. Sandbox urgent + NO KV peer attached -> wait_for_ack times out -> NEVER oversubscribe!
            sb_urgent = SandboxPressure(
                memory_current_bytes=3 * mb,
                memory_max_bytes=3 * mb,
                waiting_admitters=3,
                psi_some_avg10=6.0,
            )
            sb_cap, kv_el, act = orch.step(sb_urgent, VLLMMetricsSnapshot(kv_usage_perc=0.2), now=3.0)
            self.assertEqual(act, "abort_kv_timeout")
            self.assertEqual(sb_cap, 3 * mb)
            self.assertEqual(kv_el, 4 * mb)
            self.assertEqual(orch.shrink_timeouts_kv, 1)

            # 4. Attach real ElasticSlabPool watching BudgetSHM -> KV -> Sandbox succeeds after munmap()!
            with ElasticSlabPool(
                slab_size_bytes=slab,
                slot_size_bytes=256 * 1024,
                initial_budget_bytes=4 * mb,
                max_budget_bytes=5 * mb,
                budget_shm_path=bshm_path,
                watcher_poll_s=0.005,
            ) as pool:
                for i in range(16):
                    pool.put(f"blk_{i}", bytes([i]) * (256 * 1024), agent_id="ag_0")
                self.assertEqual(pool.active_slab_count, 4)

                sb_cap, kv_el, act = orch.step(sb_urgent, VLLMMetricsSnapshot(kv_usage_perc=0.2), now=4.0)
                self.assertEqual(act, "shift_kv_to_sb")
                self.assertEqual(sb_cap, 4 * mb)
                self.assertEqual(kv_el, 3 * mb)
                self.assertEqual(cg.memory_max_bytes, 4 * mb)
                self.assertLessEqual(pool.active_slab_count, 3)
                # Verify strict conservation invariant
                self.assertEqual(sb_cap + 1 * mb + kv_el, 8 * mb)
            bshm.close()

    def test_fc_coordinator_prepare_shrink_and_orchestrator_integration(self) -> None:
        """Verify FCCoordinator freezes idle VMs cleanly when orchestrator shifts RAM to KV."""
        mb = 1024 * 1024
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            cfg = CoordinatorConfig(
                backend="uffd",
                memory_max_mb=512,
                swap_max_mb=0,
                paths=PathsConfig(
                    work_dir=str(tdir / "work"),
                    snapshots_dir=str(tdir / "snaps"),
                    sockets_dir=str(tdir / "socks"),
                    logs_dir=str(tdir / "logs"),
                    golden_dir=str(tdir / "golden"),
                    kv_dir=str(tdir / "kv"),
                    diff_ring_path=str(tdir / "diff.slot"),
                    io_gate_path=str(tdir / "io.shm"),
                    phase_map_path=str(tdir / "phases.json"),
                ),
            )
            coord = FCCoordinator(cfg, mock_runtime=True)
            coord.build_golden_snapshot(tier_mb=256)
            for i in range(4):
                coord.register_agent(f"vm_{i}", i, tier_mb=256)
                coord.acquire_hot(f"vm_{i}")
                coord.run_guest_cmd(f"vm_{i}", "TOUCH 55")
                coord.release_after_turn(f"vm_{i}", next_phase=AgentPhase.IDLE)

            # 4 live VMs x 100 MiB = 400 MiB inside 512 MiB cap
            self.assertEqual(coord.live_vm_count(), 4)
            self.assertEqual(coord.cgroup.read_memory_current(), 400 * mb)

            # Shrink sandbox cap to 256 MiB -> prepare_shrink_to must freeze idle VMs until <= 0.88 * 256 = 225 MiB
            ok = coord.prepare_shrink_to(256 * mb, timeout_s=2.0)
            self.assertTrue(ok)
            self.assertLessEqual(coord.cgroup.read_memory_current(), int(256 * mb * 0.88))
            self.assertGreaterEqual(coord.stats.freezes, 2)

            coord.apply_memory_cap(256 * mb)
            self.assertEqual(coord.cgroup.memory_max_bytes, 256 * mb)
            snap = coord.pressure_snapshot()
            self.assertEqual(snap["memory_max_bytes"], 256 * mb)
            coord.stop()

    def test_cli_gen_vllm_config_with_elastic_tier(self) -> None:
        """Verify CLI emits ElasticRAMSlabTierManager ahead of fs tier while keeping cliff guard."""
        cmd_ok = [
            sys.executable,
            "-m",
            "copack_agents.cli",
            "gen-vllm-config",
            "--model",
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            "--max-prompt-tokens",
            "24576",
            "--cpu-gb",
            "2.0",
            "--elastic-max-gb",
            "8.0",
            "--elastic-init-gb",
            "2.0",
            "--elastic-slab-mb",
            "256",
        ]
        res = subprocess.run(cmd_ok, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        cfg = json.loads(res.stdout)
        tiers = cfg["kv_connector_extra_config"]["secondary_tiers"]
        self.assertEqual(len(tiers), 2)
        self.assertEqual(tiers[0]["type"], "ElasticRAMSlabTierManager")
        self.assertEqual(tiers[0]["module_path"], "copack_agents.elastic_kv_tier")
        self.assertEqual(tiers[0]["slab_size_bytes"], 256 * 1024 * 1024)
        self.assertEqual(tiers[1]["type"], "fs")

        # Undersized Tier-1 buffer MUST still be rejected even with elastic tier enabled
        vcfg = VLLMConfig(
            model="Qwen/Qwen2.5-Coder-14B-Instruct-AWQ",
            max_prompt_tokens=24576,
            cpu_bytes_to_use=int(2.0 * 1024**3),
            elastic_max_bytes=int(8.0 * 1024**3),
        )
        with self.assertRaises(ValueError):
            vcfg.to_kv_transfer_config()

    def test_end_to_end_local_elastic_beats_static_split(self) -> None:
        """Under identical total RAM, elastic slab swapper beats static 50/50 split on both KV & sandboxes."""
        rep = run_local_comparison(total_mb=512, pinned_mb=64, slab_mb=32, chunk_kb=512)
        static = rep["static_split"]
        elastic = rep["copack_elastic"]

        self.assertLessEqual(elastic["max_invariant_sum_mb"], 512.01)
        self.assertGreater(elastic["orchestrator"]["shifts_to_kv"], 0)
        self.assertGreater(elastic["orchestrator"]["shifts_to_sandbox"], 0)
        self.assertGreater(elastic["kv_dram_hit_pct"], static["kv_dram_hit_pct"])
        self.assertLess(elastic["nvme_spills"], static["nvme_spills"])
        self.assertLess(elastic["sandbox_stalls"], static["sandbox_stalls"])


if __name__ == "__main__":
    unittest.main()
