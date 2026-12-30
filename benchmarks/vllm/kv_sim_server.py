"""Calibrated NVMe KV-Cache Server executing real 14 MiB O_DIRECT I/O on shared NVMe.

Used alongside Firecracker on KVM VMs to reproduce exact shared-NVMe contention
and prefill/decode timings from a fixed profile (`workloads.PROFILES`). The repo
holds no data that compares these timings with a live vLLM run.
Supports LRU, ARC and every PhaseAwareCachePolicy mode for the CPU KV tier, plus
FCFS and the deadline priority of `PrioritySchedulerHelper` for the GPU queue.
The GPU is one serial prefill slot: no batching and no preemption.
"""

from __future__ import annotations

import heapq
import mmap
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from copack_agents.access_log import BlockAccessLog, access_log_path_from_env
from copack_agents.io_gate import NVMeIOGate
from copack_agents.priority_proxy import PrioritySchedulerHelper
from copack_agents.vllm_phase_policy import ARCCachePolicy, PhaseAwareCachePolicy

from benchmarks.vllm.workloads import ModelComputeProfile


BLOCK_TOKENS = 256


@dataclass
class KVRequestResult:
    ttft_ms: float
    decode_ms: float
    total_ms: float
    gpu_hit_blocks: int
    cpu_hit_blocks: int
    nvme_hit_blocks: int
    cold_blocks: int
    nvme_read_bytes: int
    nvme_write_bytes: int


class CalibratedNVMeKVServer:
    """Thread-safe calibrated KV tier executing real O_DIRECT NVMe reads & writes."""

    def __init__(
        self,
        profile: ModelComputeProfile,
        cpu_kv_gb: float,
        nvme_dir: str | Path,
        policy: str = "auto_belady",  # "lru" | "arc" | "high_queue" | "low_queue" | "auto_belady"
        sched: str = "priority",      # "fcfs" | "priority"
        exclusive_cpu: bool = True,
        io_gate: NVMeIOGate | None = None,
        mock_io: bool = False,
        access_log: str | Path | None = None,
        publish_deadline: bool = False,
        v1_params: Any = None,
    ) -> None:
        """`access_log`: path of the block access log. None (the default) reads
        COPACK_ACCESS_LOG; if that is unset too, the hook is off and the
        server runs as it did before the hook existed.

        `publish_deadline`: under priority scheduling, publish each request's
        deadline into the phase table. Off by default.
        `v1_params`: constants for the phase_eta_v1 modes (None: defaults)."""
        self.publish_deadline = publish_deadline
        self.profile = profile
        self.cpu_kv_bytes = int(cpu_kv_gb * (1024**3))
        self.gpu_kv_bytes = int(profile.gpu_kv_gb * (1024**3))
        self.nvme_dir = Path(nvme_dir)
        self.nvme_dir.mkdir(parents=True, exist_ok=True)
        self.policy_name = policy
        self.sched = sched
        self.exclusive_cpu = exclusive_cpu
        self.io_gate = io_gate
        self.mock_io = mock_io

        self.block_bytes = BLOCK_TOKENS * profile.kv_bytes_per_tok  # 14 MiB on 7B!
        self.gpu_cap_blocks = max(1, self.gpu_kv_bytes // self.block_bytes)
        self.cpu_cap_blocks = max(1, self.cpu_kv_bytes // self.block_bytes)

        self._lock = threading.Lock()
        self._gpu_lru: OrderedDict[str, str] = OrderedDict()  # block_key -> agent_id
        self._nvme_blocks: set[str] = set()

        if policy == "arc":
            self._arc = ARCCachePolicy(self.cpu_cap_blocks)
            self._phase_pol = None
            self._cpu_lru = None
        elif policy == "lru":
            self._cpu_lru: OrderedDict[str, None] | None = OrderedDict()
            self._arc = None
            self._phase_pol = None
        else:
            self._phase_pol: PhaseAwareCachePolicy | None = PhaseAwareCachePolicy(
                mode=policy, v1_params=v1_params
            )
            self._arc = None
            self._cpu_lru = None

        self.pri_helper = PrioritySchedulerHelper(priority_enabled=(sched == "priority"))

        # Block access log (off by default). The simulator writes its own block
        # keys, and one request id per run_turn call.
        log_path = access_log if access_log is not None else access_log_path_from_env()
        self._alog: BlockAccessLog | None = (
            BlockAccessLog(
                log_path, "kv_sim", self.cpu_cap_blocks, block_bytes=self.block_bytes, policy=policy
            )
            if log_path
            else None
        )

        # Single-GPU execution queue (supports priority ordering with aging!)
        self._gpu_cond = threading.Condition()
        self._gpu_busy = False
        self._gpu_heap: list[tuple[int, int, threading.Event]] = []
        self._seq = 0

        # Pre-allocate aligned O_DIRECT I/O file backing pool on NVMe (up to 4 GiB ring)
        self._ring_slots = 256
        self._ring_path = self.nvme_dir / "kv_odirect_ring.bin"
        self._io_fd = -1
        self._use_direct = False
        if not mock_io:
            flags = os.O_RDWR | os.O_CREAT
            if hasattr(os, "O_DIRECT"):
                try:
                    self._io_fd = os.open(str(self._ring_path), flags | os.O_DIRECT, 0o600)
                    self._use_direct = True
                except OSError:
                    self._io_fd = os.open(str(self._ring_path), flags, 0o600)
            else:
                self._io_fd = os.open(str(self._ring_path), flags, 0o600)
            os.ftruncate(self._io_fd, self._ring_slots * self.block_bytes)
            # Pre-allocate blocks sparsely / zero write one aligned buffer
            self._write_buf = mmap.mmap(-1, self.block_bytes)
            self._write_buf[0:8] = b"COLOCKV2"
        else:
            self._write_buf = None

        # Totals
        self.total_gpu_hits = 0
        self.total_cpu_hits = 0
        self.total_nvme_hits = 0
        self.total_cold_blocks = 0
        self.total_nvme_read_bytes = 0
        self.total_nvme_write_bytes = 0

    def set_agent_phase(
        self,
        agent_id: str,
        phase: str,
        est_prefill_toks: int = 1024,
        expected_tool_s: float = 3.0,
        eta_s: float | None = None,
    ) -> None:
        """`eta_s`: a time to the agent's next GPU use, for the oracle mode
        (default None: none published)."""
        if self._alog is None:
            self._push_phase(agent_id, phase, est_prefill_toks, expected_tool_s, eta_s)
            return
        # With the access log on, a phase change and an eviction never
        # interleave, so the sidecar's order is the order the policy saw.
        with self._lock:
            self._push_phase(agent_id, phase, est_prefill_toks, expected_tool_s, eta_s)

    def _push_phase(
        self,
        agent_id: str,
        phase: str,
        est_prefill_toks: int,
        expected_tool_s: float | None,
        eta_s: float | None = None,
    ) -> None:
        self.pri_helper.set_agent_phase(
            agent_id, phase, est_prefill_toks=est_prefill_toks,
            expected_tool_s=expected_tool_s, eta_s=eta_s, flush=False
        )
        self._sync_phase_table()

    def _sync_phase_table(self) -> None:
        if self._phase_pol is None and self._alog is None:
            return
        payload = self.pri_helper.snapshot_phase_payload()
        meta = payload["_meta"]
        if self._phase_pol is not None:
            self._phase_pol.set_phases_direct(
                payload["agents"],
                queue_wait_ewma_s=meta["queue_wait_ewma_s"],
                tool_dur_ewma_s=meta["tool_dur_ewma_s"],
                priority_enabled=meta["priority_enabled"],
            )
        if self._alog is not None:
            self._alog.phases(
                payload["agents"],
                queue_wait_ewma_s=meta["queue_wait_ewma_s"],
                tool_dur_ewma_s=meta["tool_dur_ewma_s"],
                priority_enabled=meta["priority_enabled"],
            )

    def _cpu_contains(self, key: str) -> bool:
        if self._cpu_lru is not None:
            return key in self._cpu_lru
        if self._arc is not None:
            return key in self._arc
        assert self._phase_pol is not None
        return key in self._phase_pol

    def _cpu_insert(self, key: str, agent_id: str, req: str = "") -> None:
        # One clock value for the log line and for the policy's scoring. It is
        # None with the log off, and the policy then reads the clock itself.
        alog = self._alog
        now = time.monotonic() if alog is not None else None
        if alog is not None:
            alog.insert(key, agent=agent_id, req=req, now=now, store=True)
        victims: list[str] = []
        if self._cpu_lru is not None:
            self._cpu_lru[key] = None
            self._cpu_lru.move_to_end(key)
            while len(self._cpu_lru) > self.cpu_cap_blocks:
                ev, _ = self._cpu_lru.popitem(last=False)
                victims.append(ev)
        elif self._arc is not None:
            _, ev = self._arc.access(key)
            if ev is not None:
                victims.append(str(ev))
        else:
            assert self._phase_pol is not None
            self._phase_pol.put(key, agent_id=agent_id)
            if len(self._phase_pol) > self.cpu_cap_blocks:
                for ev in self._phase_pol.evict(len(self._phase_pol) - self.cpu_cap_blocks, now=now):
                    victims.append(str(ev))
        for ev in victims:
            self._nvme_blocks.add(ev)
            if alog is not None:
                alog.evict(ev, req=req, now=now)

    def _cpu_remove(self, key: str) -> bool:
        """Drop `key` from the CPU tier. Returns False if the tier keeps it
        (the ARC baseline has no remove)."""
        if self._cpu_lru is not None:
            self._cpu_lru.pop(key, None)
            return True
        if self._phase_pol is not None:
            self._phase_pol.remove(key)
            return True
        return False

    def _do_odirect_io(self, n_blocks: int, is_write: bool) -> int:
        if n_blocks <= 0:
            return 0
        total_b = n_blocks * self.block_bytes
        if self.mock_io or self._io_fd < 0:
            # Calibrated NVMe fallback for macOS unit testing (~2.8 GiB/s R, 1.55 GiB/s W)
            bw = (1.55 if is_write else 2.80) * (1024**3)
            time.sleep(min(0.05, total_b / bw))
            return total_b

        buf = mmap.mmap(-1, self.block_bytes)
        try:
            if is_write:
                buf[0:8] = b"COLOCW02"
                for i in range(n_blocks):
                    off = (i % self._ring_slots) * self.block_bytes
                    os.pwrite(self._io_fd, buf, off)
            else:
                # Signal NVMe I/O gate so background merge_diff / uffd prefetch yield!
                ctx = self.io_gate.kv_read() if self.io_gate is not None else _nullctx()
                with ctx:
                    for i in range(n_blocks):
                        off = (i % self._ring_slots) * self.block_bytes
                        nread = os.preadv(self._io_fd, [buf], off)
                        _ = nread
        finally:
            buf.close()
        return total_b

    def run_turn(
        self,
        agent_id: str,
        prompt_tokens: int,
        new_tokens: int,
        output_tokens: int,
    ) -> KVRequestResult:
        t0 = time.monotonic()
        self.set_agent_phase(agent_id, "THINKING", est_prefill_toks=new_tokens)

        n_shared = 8  # 2,048-token shared system prompt
        n_total = max(n_shared + 1, prompt_tokens // BLOCK_TOKENS)
        block_keys = [f"shared:{i}" for i in range(n_shared)] + [
            f"{agent_id}:{i}" for i in range(n_shared, n_total)
        ]

        # Check warm CPU cache affinity before entering GPU priority queue
        with self._lock:
            warm_cpu = any(self._cpu_contains(k) for k in block_keys[n_shared:])
        if self.sched == "priority" and self.publish_deadline:
            pri = self.pri_helper.compute_priority(
                agent_id, new_tokens, warm_in_cpu_kv=warm_cpu, publish_deadline=True
            )
            with self._lock:
                self._sync_phase_table()
        elif self.sched == "priority":
            pri = self.pri_helper.compute_priority(agent_id, new_tokens, warm_in_cpu_kv=warm_cpu)
        else:
            pri = 0

        # Acquire single-GPU queue slot
        ev = threading.Event()
        must_wait = False
        alog = self._alog
        with self._gpu_cond:
            self._seq += 1
            req = f"r{self._seq:06d}"
            if not self._gpu_busy and not self._gpu_heap:
                self._gpu_busy = True
            else:
                heapq.heappush(self._gpu_heap, (pri, self._seq, ev))
                must_wait = True
        if must_wait:
            ev.wait()

        try:
            gpu_h = cpu_h = nvme_h = cold = 0
            with self._lock:
                now_log = time.monotonic() if alog is not None else None
                for k in block_keys:
                    if k in self._gpu_lru:
                        self._gpu_lru.move_to_end(k)
                        gpu_h += 1
                        if alog is not None:
                            alog.hit(k, agent=agent_id, req=req, tier="gpu", now=now_log)
                    elif self._cpu_contains(k):
                        cpu_h += 1
                        if alog is not None:
                            alog.hit(k, agent=agent_id, req=req, now=now_log)
                        if self.exclusive_cpu:
                            if self._cpu_remove(k) and alog is not None:
                                alog.remove(k, now=now_log)
                        elif self._phase_pol is not None:
                            self._phase_pol.touch(k, agent_id=agent_id)
                    elif k in self._nvme_blocks:
                        nvme_h += 1
                        if alog is not None:
                            # A live miss. The block goes from NVMe to the GPU
                            # tier and does not stay in the CPU tier.
                            alog.reload(k, agent=agent_id, req=req, now=now_log)
                            alog.remove(k, now=now_log)
                    else:
                        cold += 1

            # 1. Execute REAL O_DIRECT NVMe reads for NVMe-tier hits
            nvme_read_b = self._do_odirect_io(nvme_h, is_write=False)

            # 2. PCIe CPU->GPU transfer + cold prefill compute time
            transfer_mb = ((cpu_h + nvme_h) * self.block_bytes) / (1024.0 * 1024.0)
            pcie_s = (transfer_mb * self.profile.pcie_ms_per_mib) / 1000.0
            prefill_toks = max(new_tokens, cold * BLOCK_TOKENS)
            prefill_s = (prefill_toks * self.profile.prefill_ms_per_tok) / 1000.0
            if pcie_s + prefill_s > 0:
                time.sleep(pcie_s + prefill_s)

            ttft_ms = (time.monotonic() - t0) * 1000.0
            self.pri_helper.observe_ttft(agent_id, ttft_ms / 1000.0)

            # 3. Promote blocks into GPU KV tier; evict GPU victims into CPU/NVMe
            evicted_to_nvme = 0
            with self._lock:
                for k in block_keys:
                    self._gpu_lru[k] = agent_id
                    self._gpu_lru.move_to_end(k)
                    if k not in self._nvme_blocks:
                        # Append-only KV persistence to NVMe (same as vLLM TieringOffloadingSpec)
                        self._nvme_blocks.add(k)
                        evicted_to_nvme += 1

                while len(self._gpu_lru) > self.gpu_cap_blocks:
                    ev_k, ev_aid = self._gpu_lru.popitem(last=False)
                    self._cpu_insert(ev_k, ev_aid, req)

                self.total_gpu_hits += gpu_h
                self.total_cpu_hits += cpu_h
                self.total_nvme_hits += nvme_h
                self.total_cold_blocks += cold

            # Execute REAL O_DIRECT NVMe writes for newly persisted append-only KV blocks
            nvme_write_b = self._do_odirect_io(evicted_to_nvme, is_write=True)
            with self._lock:
                self.total_nvme_read_bytes += nvme_read_b
                self.total_nvme_write_bytes += nvme_write_b
        finally:
            with self._gpu_cond:
                if self._gpu_heap:
                    _, _, nxt = heapq.heappop(self._gpu_heap)
                    nxt.set()
                else:
                    self._gpu_busy = False

        # Continuous-batching decode runs concurrently across active requests
        decode_s = output_tokens / max(1.0, self.profile.decode_toks_per_sec)
        if decode_s > 0:
            time.sleep(decode_s)

        total_ms = (time.monotonic() - t0) * 1000.0
        return KVRequestResult(
            ttft_ms=ttft_ms,
            decode_ms=decode_s * 1000.0,
            total_ms=total_ms,
            gpu_hit_blocks=gpu_h,
            cpu_hit_blocks=cpu_h,
            nvme_hit_blocks=nvme_h,
            cold_blocks=cold,
            nvme_read_bytes=nvme_read_b,
            nvme_write_bytes=nvme_write_b,
        )

    def close(self) -> None:
        if self._alog is not None:
            self._alog.close()
            self._alog = None
        if self._write_buf is not None:
            self._write_buf.close()
            self._write_buf = None
        if self._io_fd >= 0:
            os.close(self._io_fd)
            self._io_fd = -1
        try:
            self._ring_path.unlink(missing_ok=True)
        except OSError:
            pass


class _nullctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None
