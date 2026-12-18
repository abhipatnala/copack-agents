"""Comprehensive unit tests for coloc-agent-sandbox (Coloco v0.0.1)."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path

from benchmarks.kv_sim_server import CalibratedNVMeKVServer
from benchmarks.workloads import PROFILES, generate_trace
from coloc_sandbox.cli import main as cli_main
from coloc_sandbox.config import (
    CoordinatorConfig,
    PathsConfig,
    VLLMConfig,
    load_config,
    save_config,
)
from coloc_sandbox.fc_coordinator import AgentPhase, FCCoordinator, VMState
from coloc_sandbox.io_gate import COLOC_IO_GATE_MAGIC, COLOC_IO_GATE_SIZE, NVMeIOGate
from coloc_sandbox.priority_proxy import CacheSaltRegistry, PrioritySchedulerHelper
from coloc_sandbox.vllm_phase_policy import (
    ARCCachePolicy,
    PHASE_ACTING,
    PHASE_IDLE,
    PHASE_THINKING,
    PhaseAwareCachePolicy,
)


class TestConfigAndCliffValidator(unittest.TestCase):
    def test_vllm_staging_cliff_rejected(self) -> None:
        # 14B @ 24k = 4.5 GiB KV -> 2.0 GiB CPU buffer must fail validation!
        bad = VLLMConfig(
            model="Qwen/Qwen2.5-Coder-14B-Instruct",
            max_prompt_tokens=24576,
            cpu_bytes_to_use=int(2.0 * 1024**3),
        )
        with self.assertRaises(ValueError) as ctx:
            bad.validate()
        self.assertIn("staging-buffer cliff", str(ctx.exception))

        # 6.0 GiB CPU buffer passes (> 1.25 * 4.5 = 5.625 GiB)
        good = VLLMConfig(
            model="Qwen/Qwen2.5-Coder-14B-Instruct-AWQ",
            max_prompt_tokens=24576,
            cpu_bytes_to_use=int(6.0 * 1024**3),
        )
        cfg_json = good.to_kv_transfer_config("/dev/shm/phases.json")
        self.assertEqual(cfg_json["kv_connector"], "OffloadingConnector")
        self.assertEqual(cfg_json["kv_connector_extra_config"]["spec_name"], "TieringOffloadingSpec")
        self.assertNotIn("phase_map_path_hint", cfg_json["kv_connector_extra_config"])
        self.assertNotIn("policy_mode_hint", cfg_json["kv_connector_extra_config"])

    def test_coordinator_config_roundtrip_and_smart_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            cfg = CoordinatorConfig(
                backend="uffd",
                smart_mode=True,
                paths=PathsConfig(
                    work_dir=td,
                    snapshots_dir=f"{td}/s",
                    sockets_dir=f"{td}/k",
                    logs_dir=f"{td}/l",
                    golden_dir=f"{td}/g",
                    kv_dir=f"{td}/kv",
                    diff_ring_path=f"{td}/diff.slot",
                    io_gate_path=f"{td}/gate.shm",
                    phase_map_path=f"{td}/phases.json",
                ),
            )
            save_config(cfg, p)
            loaded = load_config(p)
            self.assertTrue(loaded.smart_mode)
            self.assertTrue(loaded.adaptive_watermark)
            self.assertTrue(loaded.merge_in_cgroup)
            self.assertFalse(loaded.merge_direct_io)
            self.assertEqual(loaded.uffd_cluster_kb, 32)
            self.assertTrue(loaded.uffd_prefetch_hot)

    def test_symlink_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            real = Path(td) / "real.json"
            real.write_text("{}", encoding="utf-8")
            link = Path(td) / "link.json"
            link.symlink_to(real)
            with self.assertRaises(ValueError):
                load_config(link)


class TestNVMeIOGate(unittest.TestCase):
    def test_64_byte_shm_layout_and_nesting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gate_path = Path(td) / "io_gate.shm"
            with NVMeIOGate(gate_path) as gate:
                self.assertEqual(gate_path.stat().st_size, COLOC_IO_GATE_SIZE)
                self.assertEqual(gate.active_reads(), 0)
                with gate.kv_read():
                    self.assertEqual(gate.active_reads(), 1)
                    with gate.kv_read():
                        self.assertEqual(gate.active_reads(), 2)
                    self.assertEqual(gate.active_reads(), 1)
                self.assertEqual(gate.active_reads(), 0)
                st = gate.stats()
                self.assertEqual(st["magic_ok"], 1)
                self.assertEqual(st["total_kv_reads"], 2)
                # Verify binary header matches C struct offsets
                raw = gate_path.read_bytes()
                magic, active, version, total = struct.unpack_from("<QiiQ", raw, 0)
                self.assertEqual(magic, COLOC_IO_GATE_MAGIC)
                self.assertEqual(active, 0)
                self.assertEqual(version, 2)
                self.assertEqual(total, 2)


class TestPhaseAwareCachePolicy(unittest.TestCase):
    def test_high_queue_vs_low_queue_inversion(self) -> None:
        phases = {
            "a_idle": PHASE_IDLE,
            "a_think": PHASE_THINKING,
            "a_act": PHASE_ACTING,
        }

        # High-queue (14B regime): IDLE < UNKNOWN < THINKING < ACTING < SHARED
        pol_hi = PhaseAwareCachePolicy(mode="high_queue")
        pol_hi.set_phases_direct(phases)
        pol_hi.put("k_shared", "a_idle")
        pol_hi.touch("k_shared", "a_act")  # >= 2 owners -> SHARED!
        pol_hi.put("k_act", "a_act")
        pol_hi.put("k_think", "a_think")
        pol_hi.put("k_unk", "a_unknown")
        pol_hi.put("k_idle", "a_idle")

        order_hi = pol_hi.evict(5)
        self.assertEqual(order_hi, ["k_idle", "k_unk", "k_think", "k_act", "k_shared"])

        # Low-queue (7B regime): IDLE < UNKNOWN < ACTING < THINKING < SHARED
        pol_lo = PhaseAwareCachePolicy(mode="low_queue")
        pol_lo.set_phases_direct(phases)
        pol_lo.put("k_shared", "a_idle")
        pol_lo.touch("k_shared", "a_think")
        pol_lo.put("k_think", "a_think")
        pol_lo.put("k_act", "a_act")
        pol_lo.put("k_unk", "a_unknown")
        pol_lo.put("k_idle", "a_idle")

        order_lo = pol_lo.evict(5)
        self.assertEqual(order_lo, ["k_idle", "k_unk", "k_act", "k_think", "k_shared"])

    def test_auto_belady_automatically_inverts_across_regimes(self) -> None:
        now = time.monotonic()

        # Regime 1: 7B short queue (queue_wait=0.6s << tool_dur=3.5s, FCFS)
        pol_7b = PhaseAwareCachePolicy(mode="auto_belady")
        pol_7b.set_phases_direct(
            {
                "a_think": {"phase": PHASE_THINKING, "ts": now, "est_prefill_toks": 1024},
                "a_act": {"phase": PHASE_ACTING, "ts": now, "expected_tool_s": 3.5, "est_prefill_toks": 1024},
                "a_idle": {"phase": PHASE_IDLE, "ts": now},
            },
            queue_wait_ewma_s=0.6,
            tool_dur_ewma_s=3.5,
            priority_enabled=False,
        )
        pol_7b.put("k_think", "a_think")
        pol_7b.put("k_act", "a_act")
        pol_7b.put("k_idle", "a_idle")
        # Must evict IDLE first, then ACTING (ETA ~4.1s), keeping THINKING (ETA ~0.6s)!
        self.assertEqual(pol_7b.evict(3), ["k_idle", "k_act", "k_think"])

        # Regime 2: 14B heavy queue with priority (queue_wait=18s, heavy thinking vs short acting)
        pol_14b = PhaseAwareCachePolicy(mode="auto_belady")
        pol_14b.set_phases_direct(
            {
                "a_think_heavy": {"phase": PHASE_THINKING, "ts": now, "est_prefill_toks": 4096},
                "a_act_short": {"phase": PHASE_ACTING, "ts": now, "expected_tool_s": 0.8, "est_prefill_toks": 512},
                "a_idle": {"phase": PHASE_IDLE, "ts": now},
            },
            queue_wait_ewma_s=18.0,
            tool_dur_ewma_s=1.0,
            priority_enabled=True,
        )
        pol_14b.put("k_act", "a_act_short")
        pol_14b.put("k_think", "a_think_heavy")
        pol_14b.put("k_idle", "a_idle")
        # Must evict IDLE first, then heavy THINKING (ETA ~18s), keeping short ACTING (ETA ~3.5s)!
        self.assertEqual(pol_14b.evict(3), ["k_idle", "k_think", "k_act"])

    def test_atomic_json_phase_reload_and_lease_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pmap = Path(td) / "phases.json"
            helper = PrioritySchedulerHelper(phase_map_path=pmap)
            helper.set_agent_phase("a1", PHASE_IDLE)
            helper.set_agent_phase("a2", PHASE_ACTING)

            pol = PhaseAwareCachePolicy(phase_map_path=pmap, mode="high_queue", reload_min_interval_s=0.0)
            pol.put("k1", "a1")
            pol.put("k2", "a2")
            pol.acquire_lease("k1")
            # k1 is leased so k2 must be evicted instead!
            self.assertEqual(pol.evict(1), ["k2"])
            pol.release_lease("k1")
            self.assertEqual(pol.evict(1), ["k1"])

    def test_arc_baseline(self) -> None:
        arc = ARCCachePolicy(capacity=3)
        for k in ("a", "b", "c"):
            hit, _ = arc.access(k)
            self.assertFalse(hit)
        hit, _ = arc.access("a")
        self.assertTrue(hit)
        hit, ev = arc.access("d")
        self.assertFalse(hit)
        self.assertIsNotNone(ev)


class TestPriorityAndCacheSalt(unittest.TestCase):
    def test_hmac_cache_salt_overwrites_spoofed_value(self) -> None:
        reg = CacheSaltRegistry(master_secret=b"unit-test-secret-32-bytes-long!!")
        s1 = reg.derive("agent_1")
        s2 = reg.derive("agent_2")
        self.assertEqual(len(s1), 32)  # 128-bit hex
        self.assertNotEqual(s1, s2)
        req = reg.inject_into_request("agent_1", {"prompt": "hi", "cache_salt": "spoofed_by_attacker"})
        self.assertEqual(req["cache_salt"], s1)

    def test_srpf_with_anti_starvation_aging(self) -> None:
        helper = PrioritySchedulerHelper()
        t0 = helper._epoch_ts
        p_short = helper.compute_priority("short", new_prefill_tokens=512, warm_in_cpu_kv=True, now_ts=t0)
        p_heavy_fresh = helper.compute_priority(
            "heavy", new_prefill_tokens=4096, warm_in_cpu_kv=False, wait_elapsed_s=0.0, now_ts=t0
        )
        p_heavy_aged = helper.compute_priority(
            "heavy", new_prefill_tokens=4096, warm_in_cpu_kv=False, wait_elapsed_s=15.0, now_ts=t0
        )
        # Lower integer = higher priority in vLLM
        self.assertLess(p_short, p_heavy_fresh)
        # Aging prevents heavy agent starvation
        self.assertLess(p_heavy_aged, p_short)

    def test_vft_zero_starvation_in_static_priority_queue(self) -> None:
        helper = PrioritySchedulerHelper()
        t0 = helper._epoch_ts
        # Heavy Turn-0 request enters vLLM's static priority queue at t0
        p_complex_t0 = helper.compute_priority(
            "complex_0", new_prefill_tokens=11500, warm_in_cpu_kv=False, now_ts=t0
        )
        # Early short warm turn (t0 + 5s) still jumps ahead and drains fast
        p_simple_early = helper.compute_priority(
            "simple_early", new_prefill_tokens=500, warm_in_cpu_kv=True, now_ts=t0 + 5.0
        )
        self.assertLess(p_simple_early, p_complex_t0)
        # Later short warm turn (t0 + 26s) CANNOT cut in front of waiting Complex Turn-0!
        p_simple_late = helper.compute_priority(
            "simple_late", new_prefill_tokens=500, warm_in_cpu_kv=True, now_ts=t0 + 26.0
        )
        self.assertGreater(p_simple_late, p_complex_t0)


class TestMockCoordinatorDensityAndLifecycle(unittest.TestCase):
    def test_zero_swap_density_reaping_and_busy_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = PathsConfig(
                work_dir=td,
                snapshots_dir=f"{td}/snaps",
                sockets_dir=f"{td}/socks",
                logs_dir=f"{td}/logs",
                golden_dir=f"{td}/golden",
                kv_dir=f"{td}/kv",
                diff_ring_path=f"{td}/diff.slot",
                io_gate_path=f"{td}/gate.shm",
                phase_map_path=f"{td}/phases.json",
            )
            cfg = CoordinatorConfig(
                backend="uffd",
                memory_max_mb=512,
                swap_max_mb=0,
                high_wm_frac=0.65,
                admit_cap_frac=0.90,
                cooldown_s=0.0,
                smart_mode=True,
                paths=paths,
            )
            coord = FCCoordinator(cfg, mock_runtime=True)
            coord.build_golden_snapshot(672)
            coord.start()
            try:
                # Launch 24 mock VMs (~81 MiB each = ~1.9 GiB nominal) inside 512 MiB cap!
                for i in range(24):
                    aid = f"a{i:03d}"
                    coord.register_agent(aid, i + 1, tier_mb=672)
                    rec, _ = coord.acquire_hot(aid, timeout_s=5.0)
                    self.assertTrue(rec.busy)
                    self.assertEqual(rec.state, VMState.HOT)
                    rep = coord.run_guest_cmd(aid, "TOUCH 36.5 uniform 42 0")
                    self.assertTrue(rep.startswith("OK"))
                    coord.release_after_turn(aid, AgentPhase.IDLE, expected_idle_s=60.0)

                # Wait briefly for background reaper to drain below watermark
                time.sleep(0.15)
                summ = coord.summary()
                self.assertEqual(summ["errors"], 0)
                self.assertEqual(summ["oom_kills"], 0)
                self.assertGreater(summ["freezes"], 10)
                self.assertLessEqual(summ["ram_cur_mb"], 512.0)

                # Re-wake oldest VM (must restore from FROZEN cleanly)
                rec0, _ = coord.acquire_hot("a000", timeout_s=5.0)
                self.assertEqual(rec0.state, VMState.HOT)
                vrep = coord.run_guest_cmd("a000", "VERIFY_DIRTY")
                self.assertTrue(vrep.startswith("OK"))
                coord.release_after_turn("a000", AgentPhase.IDLE)
                self.assertGreaterEqual(coord.stats.restores, 1)
            finally:
                coord.stop()

    def test_workloads_and_calibrated_kv_sim(self) -> None:
        for name in (
            "T1_adversarial_n24",
            "T2_coding_locality_n24",
            "T3_sparse_desktop_n64",
            "T3_sparse_desktop_n100",
            "T4_real_prompts_n16",
            "T5_hetero_burst_n24",
        ):
            tr = generate_trace(name)
            self.assertGreater(tr["num_agents"], 0)
            self.assertGreater(tr["total_turns"], 0)

        with tempfile.TemporaryDirectory() as td:
            srv = CalibratedNVMeKVServer(
                profile=PROFILES["qwen25_7b_a100"],
                cpu_kv_gb=0.5,
                nvme_dir=td,
                policy="auto_belady",
                sched="priority",
                mock_io=True,
            )
            try:
                res1 = srv.run_turn("a0", prompt_tokens=4096, new_tokens=512, output_tokens=16)
                res2 = srv.run_turn("a0", prompt_tokens=4608, new_tokens=512, output_tokens=16)
                self.assertGreater(res1.ttft_ms, 0)
                self.assertGreater(res2.gpu_hit_blocks + res2.cpu_hit_blocks, 0)
            finally:
                srv.close()

    def test_cli_gen_vllm_config_and_validate(self) -> None:
        rc_bad = cli_main([
            "gen-vllm-config",
            "--model", "Qwen/Qwen2.5-Coder-14B-Instruct",
            "--max-prompt-tokens", "24576",
            "--cpu-gb", "2.0",
        ])
        self.assertEqual(rc_bad, 2)

        rc_ok = cli_main([
            "gen-vllm-config",
            "--model", "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ",
            "--max-prompt-tokens", "24576",
            "--cpu-gb", "6.0",
        ])
        self.assertEqual(rc_ok, 0)


class TestV23Upgrades(unittest.TestCase):
    def test_phase_map_shm_lockfree_and_policy_reload(self) -> None:
        from coloc_sandbox.phase_shm import PhaseMapSHM

        with tempfile.TemporaryDirectory() as td:
            shm_p = Path(td) / "phase_table.shm"
            writer = PhaseMapSHM(shm_p, create=True, mode=0o644)
            try:
                pri = PrioritySchedulerHelper(phase_shm=writer, priority_enabled=True)
                pri.set_agent_phase("dev_001", PHASE_ACTING, est_prefill_toks=2048, expected_tool_s=2.0)
                pri.set_agent_phase("dev_002", PHASE_IDLE, est_prefill_toks=1024)

                pol = PhaseAwareCachePolicy(phase_shm_path=shm_p, mode="auto_belady")
                self.assertTrue(pol.maybe_reload_phases(force=True))
                pol.put("k_act", agent_id="dev_001")
                pol.put("k_idle", agent_id="dev_002")
                victims = pol.select_victims(count=1)
                self.assertEqual(victims, ["k_idle"])
                self.assertEqual(pol.stats["evicted_unknown"], 0)
                self.assertEqual(pol.stats["evicted_idle"], 1)
                # Subsequent check without change returns False (O(1) seq check)
                self.assertFalse(pol.maybe_reload_phases())
            finally:
                writer.close()

    def test_io_gate_yield_if_kv_busy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            gate = NVMeIOGate(Path(td) / "gate.shm", create=True, mode=0o600)
            try:
                self.assertFalse(gate.yield_if_kv_busy(max_wait_ms=5.0))
                gate.enter_kv_read()
                self.assertTrue(gate.yield_if_kv_busy(max_wait_ms=5.0))
                gate.exit_kv_read()
                self.assertEqual(gate.stats()["total_yields"], 1)
            finally:
                gate.close()

    def test_split_phase_memory_budget_observed_rss_and_psi(self) -> None:
        from coloc_sandbox.active_set import SplitPhaseMemoryBudget

        b = SplitPhaseMemoryBudget(
            memory_max_bytes=3072 * 1024 * 1024,
            base_admit_frac=0.84,
            max_admit_frac=0.90,
            min_admit_frac=0.78,
        )
        # Uses observed per-agent VmRSS (not preset benchmark size!)
        r_small = b.base_reserve_bytes(80 * 1024 * 1024)
        r_big = b.base_reserve_bytes(240 * 1024 * 1024)
        self.assertLess(r_small, 95 * 1024 * 1024)
        self.assertGreater(r_big, 250 * 1024 * 1024)
        # PSI dynamic headroom: expands when quiet, backs off under pressure
        self.assertGreater(b.observe_psi(0.0), 0.84)
        self.assertLess(b.observe_psi(5.0), 0.84)

    def test_phase_closed_authoritative_destroy_evicts_before_idle(self) -> None:
        from coloc_sandbox.phase_shm import PhaseMapSHM
        from coloc_sandbox.vllm_phase_policy import PHASE_CLOSED

        with tempfile.TemporaryDirectory() as td:
            shm_p = Path(td) / "phase_closed.shm"
            writer = PhaseMapSHM(shm_p, create=True, mode=0o644)
            try:
                pri = PrioritySchedulerHelper(phase_shm=writer, priority_enabled=True)
                pri.set_agent_phase("alive_idle", PHASE_IDLE)
                pri.set_agent_phase("destroyed_sb", PHASE_CLOSED)
                pol = PhaseAwareCachePolicy(phase_shm_path=shm_p, mode="auto_belady")
                pol.maybe_reload_phases(force=True)
                pol.put("k_idle", agent_id="alive_idle")
                pol.put("k_closed", agent_id="destroyed_sb")
                victims = pol.select_victims(count=1)
                self.assertEqual(victims, ["k_closed"])
                self.assertEqual(pol.stats["evicted_closed"], 1)
                self.assertEqual(pol.stats["evicted_idle"], 0)
            finally:
                writer.close()

    def test_nvme_kv_gc_and_unified_memory_rebalancer(self) -> None:
        from coloc_sandbox.nvme_kv_gc import NVMeKVGarbageCollector
        from coloc_sandbox.rebalancer import UnifiedMemoryRebalancer

        with tempfile.TemporaryDirectory() as td:
            kv_dir = Path(td) / "kvcache"
            kv_dir.mkdir()
            old_f = kv_dir / "old.kv"
            new_f = kv_dir / "new.kv"
            old_f.write_bytes(b"x" * 2048)
            new_f.write_bytes(b"y" * 2048)
            old_ts = time.time() - 300.0
            os.utime(old_f, (old_ts, old_ts))

            gc = NVMeKVGarbageCollector(
                kv_dir=kv_dir,
                mount_path=td,
                high_watermark_pct=99.9,
                max_kv_dir_bytes=3000,
                min_file_age_s=60.0,
            )
            reclaimed = gc.sweep_once()
            self.assertEqual(reclaimed, 2048)
            self.assertFalse(old_f.exists())
            self.assertTrue(new_f.exists())

            # Unified memory rebalancer shifts RAM cleanly and respects safety floors
            reb = UnifiedMemoryRebalancer(
                total_budget_bytes=8 * 1024**3,
                initial_sandbox_bytes=4 * 1024**3,
                min_sandbox_bytes=2 * 1024**3,
                min_kv_bytes=3 * 1024**3,
                step_bytes=256 * 1024**2,
                min_interval_s=0.0,
            )
            sb1, kv1 = reb.step(sandbox_wake_p50_ms=3200.0, sandbox_psi_avg10=4.0, kv_usage_pct=50.0)
            self.assertEqual(sb1, 4 * 1024**3 + 256 * 1024**2)
            self.assertEqual(kv1, 4 * 1024**3 - 256 * 1024**2)
            sb2, kv2 = reb.step(sandbox_wake_p50_ms=500.0, sandbox_psi_avg10=0.0, kv_usage_pct=90.0)
            self.assertEqual(sb2, 4 * 1024**3)
            self.assertEqual(kv2, 4 * 1024**3)

    def test_hard_admission_never_bypasses_cap(self) -> None:
        from coloc_sandbox.active_set import AdmissionTimeoutError

        with tempfile.TemporaryDirectory() as td:
            cfg = CoordinatorConfig(
                cgroup_name="test_hard_admit",
                memory_max_mb=512,
                swap_max_mb=0,
                high_wm_frac=0.60,
                admit_cap_frac=0.80,
                inflight_reserve_mb=60,
                smart_mode=False,
                enable_io_gate=False,
                paths=PathsConfig(
                    work_dir=td,
                    snapshots_dir=f"{td}/snaps",
                    sockets_dir=f"{td}/socks",
                    logs_dir=f"{td}/logs",
                    golden_dir=f"{td}/golden",
                ),
            )
            coord = FCCoordinator(cfg, mock_runtime=True)
            coord.register_agent("a0", 1)
            coord.register_agent("a1", 2)
            # Occupy RAM above admit_cap with a BUSY hot VM (reaper cannot freeze BUSY!)
            coord._agents["a0"].state = VMState.HOT
            coord._agents["a0"].busy = True
            coord.cgroup.set_mock_usage(450 * 1024 * 1024)
            with self.assertRaises(AdmissionTimeoutError):
                coord._reserve_admission(timeout_s=0.08)

    def test_repo_scoped_salt_and_delta_sandbox_checkpoint(self) -> None:
        from benchmarks.real_coding_sandbox_daemon import RealCodingAgentState

        reg = CacheSaltRegistry()
        self.assertEqual(
            reg.derive_scoped("dev_001", "click", scope="repo"),
            reg.derive_scoped("dev_002", "click", scope="repo"),
        )
        self.assertNotEqual(
            reg.derive_scoped("dev_001", "click", scope="repo"),
            reg.derive_scoped("dev_001", "flask", scope="repo"),
        )

        # Verify incremental SAVE_DELTA / LOAD_DELTA restores 100% SHA-256 across turns
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "mini_repo"
            repo.mkdir()
            (repo / "mod.py").write_text("def hello(x):\n    return x + 1\n", encoding="utf-8")
            golden_p = str(Path(td) / "golden_mini.bin")
            delta_p = str(Path(td) / "dev_001.delta.bin")

            st = RealCodingAgentState()
            init_r = st.init_repo("dev_001", str(repo), target_rss_mb=2.0, golden_base_path=golden_p)
            self.assertTrue(init_r["ok"])
            self.assertTrue(Path(golden_p).exists())

            # Dirty 1 key and save delta
            st.turns_completed = 2
            st.context_blobs["turn_trace:1"] = b"trace_data_v23" * 100
            st.dirty_keys.add("turn_trace:1")
            st.digests["turn_trace:1"] = __import__("hashlib").sha256(st.context_blobs["turn_trace:1"]).hexdigest()
            sv = st.save_delta(delta_p, golden_p)
            self.assertTrue(sv["ok"])
            self.assertEqual(sv["dirty_keys"], 1)

            st2 = RealCodingAgentState()
            ld = st2.load_delta(delta_p, golden_p)
            self.assertTrue(ld["ok"])
            vr = st2.verify("dev_001", expected_turns=2)
            self.assertTrue(vr["ok"])


class TestPathARegressions(unittest.TestCase):
    def test_package_version_is_0_0_1(self) -> None:
        import coloc_sandbox

        self.assertEqual(coloc_sandbox.__version__, "0.0.1")

    def test_vllm_policy_stub_raises_without_vllm(self) -> None:
        from coloc_sandbox.vllm_phase_policy import _HAS_VLLM_035_LRU, VLLMPhaseAwareCachePolicy

        if not _HAS_VLLM_035_LRU:
            with self.assertRaises(ImportError):
                VLLMPhaseAwareCachePolicy(1024)

    def test_phase_shared_prunes_closed_owners(self) -> None:
        from coloc_sandbox.vllm_phase_policy import PHASE_CLOSED

        pol = PhaseAwareCachePolicy(mode="high_queue")
        pol.put("k_shared", "a1")
        pol.touch("k_shared", "a2")
        pol.put("k_act", "a_live")

        # Both owners active -> k_shared is SHARED (protected over ACTING)
        pol.set_phases_direct({"a1": PHASE_IDLE, "a2": PHASE_IDLE, "a_live": PHASE_ACTING})
        self.assertEqual(pol.evict(1), ["k_act"])

        # Put k_act back; once a2 is CLOSED, k_shared has only 1 active owner (a1=IDLE) -> evicts before ACTING!
        pol.put("k_act", "a_live")
        pol.set_phases_direct({"a1": PHASE_IDLE, "a2": PHASE_CLOSED, "a_live": PHASE_ACTING})
        self.assertEqual(pol.evict(1), ["k_shared"])
        self.assertEqual(pol.stats["evicted_idle"], 1)

        # If BOTH owners are CLOSED, block is classified CLOSED and evicts before IDLE!
        pol.put("k_both_closed", "c1")
        pol.touch("k_both_closed", "c2")
        pol.put("k_other_idle", "alive_idle")
        pol.set_phases_direct({"c1": PHASE_CLOSED, "c2": PHASE_CLOSED, "alive_idle": PHASE_IDLE})
        self.assertEqual(pol.evict(1), ["k_both_closed"])
        self.assertEqual(pol.stats["evicted_closed"], 1)

    def test_phase_shm_long_ids_and_slot_recycling(self) -> None:
        from coloc_sandbox.phase_shm import PhaseMapSHM
        from coloc_sandbox.vllm_phase_policy import PHASE_CLOSED

        prefix = "tenant-prod-us-east1-agent-session-"  # 35 bytes (>32 byte fixed slot)
        id_a = prefix + "0001"
        id_b = prefix + "0002"
        id_c = prefix + "0003"
        id_d = prefix + "0004"

        with tempfile.TemporaryDirectory() as td:
            shm_p = Path(td) / "small.shm"
            writer = PhaseMapSHM(shm_p, create=True, mode=0o600, max_slots=3)
            try:
                now = time.monotonic()
                writer.set_agent(id_a, PHASE_ACTING, ts=now)
                writer.set_agent(id_b, PHASE_IDLE, ts=now + 1)
                writer.set_agent(id_c, PHASE_ACTING, ts=now + 2)

                # Long IDs with shared 35-byte prefix must NOT collide!
                pol = PhaseAwareCachePolicy(phase_shm_path=shm_p, mode="high_queue")
                pol.maybe_reload_phases(force=True)
                pol.put("ka", id_a)
                pol.put("kb", id_b)
                self.assertEqual(pol.evict(1), ["kb"])
                self.assertEqual(pol.stats["evicted_idle"], 1)

                # Mark id_b CLOSED -> id_d cleanly recycles id_b's slot without clobbering ACTING slots!
                writer.set_agent(id_b, PHASE_CLOSED, ts=now + 3)
                writer.set_agent(id_d, PHASE_ACTING, ts=now + 4)
                snap = writer.read_if_changed(force=True)
                self.assertIsNotNone(snap)
                assert snap is not None
                self.assertEqual(len(snap.agents), 3)

                # All 3 slots are now ACTING -> inserting a 4th raises OverflowError instead of silent clobber!
                with self.assertRaises(OverflowError):
                    writer.set_agent("active_overflow_agent", PHASE_ACTING, ts=now + 5)
            finally:
                writer.close()

    def test_rebalancer_prometheus_ratio_and_pre_shrink_hook(self) -> None:
        from coloc_sandbox.rebalancer import UnifiedMemoryRebalancer, VLLMMetricsSnapshot

        blocked = UnifiedMemoryRebalancer(
            total_budget_bytes=8 * 1024**3,
            initial_sandbox_bytes=4 * 1024**3,
            min_sandbox_bytes=2 * 1024**3,
            min_kv_bytes=3 * 1024**3,
            step_bytes=256 * 1024**2,
            min_interval_s=0.0,
            pre_shrink_hook=lambda _target: False,
        )
        # Raw vLLM Prometheus ratio 0.90 (= 90%) triggers shrink attempt, blocked by pre_shrink_hook
        sb_stay, _ = blocked.step_from_metrics(
            sandbox_wake_p50_ms=400.0,
            sandbox_psi_avg10=0.0,
            metrics=VLLMMetricsSnapshot(kv_usage_perc=0.90),
        )
        self.assertEqual(sb_stay, 4 * 1024**3)
        self.assertEqual(blocked.shifts_to_kv, 0)

        # When pre_shrink_hook succeeds (or is None), raw ratio 0.90 shrinks sandbox budget properly
        allowed = UnifiedMemoryRebalancer(
            total_budget_bytes=8 * 1024**3,
            initial_sandbox_bytes=4 * 1024**3,
            min_sandbox_bytes=2 * 1024**3,
            min_kv_bytes=3 * 1024**3,
            step_bytes=256 * 1024**2,
            min_interval_s=0.0,
            pre_shrink_hook=lambda _target: True,
        )
        sb_shrunk, kv_grown = allowed.step_from_metrics(
            sandbox_wake_p50_ms=400.0,
            sandbox_psi_avg10=0.0,
            metrics=VLLMMetricsSnapshot(kv_usage_perc=0.90),
        )
        self.assertEqual(sb_shrunk, 4 * 1024**3 - 256 * 1024**2)
        self.assertEqual(kv_grown, 4 * 1024**3 + 256 * 1024**2)
        self.assertEqual(allowed.shifts_to_kv, 1)

    def test_fc_coordinator_destroy_agent_emits_phase_closed(self) -> None:
        from coloc_sandbox.phase_shm import PhaseMapSHM

        with tempfile.TemporaryDirectory() as td:
            shm_p = Path(td) / "fc_phase.shm"
            shm = PhaseMapSHM(shm_p, create=True, mode=0o600)
            cfg = CoordinatorConfig(
                backend="uffd",
                memory_max_mb=512,
                swap_max_mb=0,
                enable_io_gate=False,
                paths=PathsConfig(
                    work_dir=td,
                    snapshots_dir=f"{td}/snaps",
                    sockets_dir=f"{td}/socks",
                    logs_dir=f"{td}/logs",
                    golden_dir=f"{td}/golden",
                ),
            )
            coord = FCCoordinator(cfg, phase_shm=shm, mock_runtime=True)
            try:
                coord.build_golden_snapshot(672)
                coord.register_agent("agent_z", 1, tier_mb=672)
                coord.acquire_hot("agent_z", timeout_s=5.0)
                coord.destroy_agent("agent_z")
                self.assertEqual(coord._agents["agent_z"].phase, AgentPhase.CLOSED)
                self.assertEqual(coord.live_vm_count(), 0)
                snap = shm.read_if_changed(force=True)
                self.assertIsNotNone(snap)
                assert snap is not None
                self.assertEqual(snap.agents["agent_z"]["phase"], "CLOSED")
            finally:
                coord.stop()
                shm.close()


if __name__ == "__main__":
    unittest.main()
