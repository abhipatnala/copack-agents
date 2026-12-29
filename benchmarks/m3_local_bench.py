"""Local Platform-Agnostic Verification Benchmark for Merged Milestone 2 + Milestone 3.

Runs 100% locally on macOS (Apple Silicon) or Linux with zero GPU / cloud cost and
uses REAL OS primitives (real disk writes, real mmap/munmap slabs, real child processes
measured via `PortablePosixDriver`, real HTTP/SSE `copackd` proxy) — ZERO fake counters
and ZERO oracle hints:

  Experiment A — Real OS mmap/munmap Slab Pool & Real Disk Spill:
    M2 (Lazy Eviction + Real Inclusive Disk Write-Through) vs.
    M2+M3 (Proactive CLOSED Reaping + Best-Fit Compaction + Exclusive Write-on-Evict Spill)
    under a tight DRAM budget forcing real overflow evictions to disk.

  Experiment B — End-to-End `copackd` HTTP/SSE Proxy + `QueuePacingGate`:
    Unpaced FIFO vs. CoPack `copackd` (unaged vs. smooth WFQ aging) under a saturated
    rate-limited local mock server (`N = 68`: 8 HIGH + 40 NORMAL + 20 BATCH).

  Experiment C — Proportional Multi-Slab Elastic Controller + Real Child Processes:
    Single-slab M2 stepping vs. Proportional Multi-Slab M3 stepping driven by real child
    processes allocating physical RAM measured via `PortablePosixDriver.snapshot()`.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from copack_agents.adapters import PortablePosixDriver
from copack_agents.budget_shm import BudgetSHM
from copack_agents.copackd import CoPackDaemon
from copack_agents.elastic_slab_pool import ElasticSlabPool
from copack_agents.phase_shm import QOS_BATCH, QOS_HIGH, QOS_NORMAL, PhaseMapSHM
from copack_agents.rebalancer import ElasticMemoryOrchestrator, SandboxPressure, VLLMMetricsSnapshot
from copack_agents.vllm_phase_policy import PHASE_CLOSED, PHASE_THINKING

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int((p / 100.0) * (len(s) - 1)))]


def run_exp_a_reap_and_exclusive_spill() -> dict[str, Any]:
    """Compare M2 Lazy+Real Inclusive Disk Writes vs M2+M3 Reap+Compaction+Exclusive Spill."""
    mb = 1024 * 1024
    slab_mb = 4
    slot_kb = 256  # 16 slots per 4 MiB slab
    chunk = b"\x5A" * (slot_kb * 1024)
    n_agents = 48
    chunks_per_agent = 4  # 48 * 4 = 192 chunks = 48 MiB total

    results: dict[str, Any] = {}
    for label, proactive, exclusive in (
        ("m2_lazy_inclusive", False, False),
        ("m3_reap_exclusive", True, True),
    ):
        with tempfile.TemporaryDirectory(prefix=f"copack_expa_{label}_") as td:
            tdir = Path(td)
            p_shm = tdir / "phases.shm"
            b_shm = tdir / "budget.shm"
            spill_dir = tdir / "spill"
            inclusive_dir = tdir / "inclusive_fs"
            if not exclusive:
                inclusive_dir.mkdir(parents=True, exist_ok=True)
            inclusive_bytes_written = 0

            with PhaseMapSHM(p_shm, create=True) as pshm:
                now = time.monotonic()
                for i in range(n_agents):
                    pshm.set_agent(f"a_{i:03d}", PHASE_THINKING, ts=now)

                # Tight 24 MiB DRAM (6 slabs) vs 48 MiB total workload so BOTH modes
                # experience real DRAM overflow & real disk writes!
                with ElasticSlabPool(
                    slab_size_bytes=slab_mb * mb,
                    slot_size_bytes=slot_kb * 1024,
                    initial_budget_bytes=6 * slab_mb * mb,
                    max_budget_bytes=8 * slab_mb * mb,
                    phase_shm_path=p_shm,
                    budget_shm_path=b_shm,
                    proactive_reap_closed=False,
                    compact_threshold_frac=0.60,
                    spill_dir=spill_dir if exclusive else None,
                ) as pool:
                    for c in range(chunks_per_agent):
                        for i in range(n_agents):
                            aid = f"a_{i:03d}"
                            pool.put((aid, c), chunk, agent_id=aid)
                            if not exclusive:
                                # Real inclusive write-through to filesystem (no fake counter!)
                                fpath = inclusive_dir / f"{aid}_{c}.kv"
                                fpath.write_bytes(chunk)
                                inclusive_bytes_written += fpath.stat().st_size
                        if c == 2:
                            # First 36 agents finish after chunk 2 (post-overflow!)
                            for i in range(36):
                                pshm.set_agent(f"a_{i:03d}", PHASE_CLOSED, ts=time.monotonic())
                            if proactive:
                                pool.reap_closed_agents(compact=True)

                    # End of workload: 40 of 48 agents CLOSED, 8 Complex agents remain live
                    for i in range(40):
                        pshm.set_agent(f"a_{i:03d}", PHASE_CLOSED, ts=time.monotonic())
                    if pool._spill_store is not None:
                        pool._spill_store.flush()
                    reap_rep = pool.reap_closed_agents(compact=True) if proactive else {}

                    live_hits = 0
                    live_total = 0
                    for i in range(40, n_agents):
                        aid = f"a_{i:03d}"
                        for c in range(chunks_per_agent):
                            live_total += 1
                            if pool.get((aid, c), agent_id=aid) is not None:
                                live_hits += 1

                    if pool._spill_store is not None:
                        pool._spill_store.flush()
                    st = pool.stats()
                    spill_st = st.get("spill_stats", {})
                    disk_write_mb = (
                        spill_st.get("spill_write_bytes", 0) / float(mb)
                        if exclusive
                        else inclusive_bytes_written / float(mb)
                    )
                    results[label] = {
                        "final_active_slabs": st["active_slabs"],
                        "final_allocated_dram_mb": round(st["allocated_bytes"] / float(mb), 2),
                        "final_used_kv_mb": round(st["used_bytes"] / float(mb), 2),
                        "closed_reaped": st["closed_reaped"],
                        "compaction_moves": st["compaction_moves"],
                        "reaped_slabs_released": st["reaped_slabs_released"],
                        "disk_write_mb": round(disk_write_mb, 2),
                        "spill_writes": spill_st.get("spill_writes", 0),
                        "spill_deleted_closed": spill_st.get("spill_deleted_closed", 0),
                        "live_agent_hit_rate_pct": round(100.0 * live_hits / max(1, live_total), 1),
                        "reap_summary": reap_rep,
                    }
    return results


def run_exp_b_copackd_qos_pacing() -> dict[str, Any]:
    """Compare Unpaced FIFO vs CoPack `copackd` QoS Fast-Lane & smooth WFQ aging on mock engine."""
    gpu_sem = threading.Semaphore(4)

    class _RateLimitedEngine(BaseHTTPRequestHandler):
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
            with gpu_sem:
                time.sleep(0.04)
            out = json.dumps({"choices": [{"text": "ok"}], "pri": payload.get("priority")}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    class _HighBacklogEngine(ThreadingHTTPServer):
        request_queue_size = 512
        daemon_threads = True

    engine = _HighBacklogEngine(("127.0.0.1", 0), _RateLimitedEngine)
    t_eng = threading.Thread(target=engine.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t_eng.start()
    engine_url = f"http://127.0.0.1:{engine.server_address[1]}"

    out: dict[str, Any] = {}
    try:
        for mode in ("unpaced_fifo", "copackd_no_batch_aging", "copackd_with_smooth_aging"):
            daemon: CoPackDaemon | None = None
            target_url = engine_url
            if mode == "copackd_no_batch_aging":
                daemon = CoPackDaemon(
                    backend_url=engine_url,
                    backend_type="vllm",
                    listen_port=0,
                    max_inflight=4,
                    high_qos_reserve=4,
                    batch_max_wait_s=0.0,
                    cold_max_wait_s=0.0,
                )
                daemon.start(background=True)
                target_url = daemon.base_url
            elif mode == "copackd_with_smooth_aging":
                daemon = CoPackDaemon(
                    backend_url=engine_url,
                    backend_type="vllm",
                    listen_port=0,
                    max_inflight=4,
                    high_qos_reserve=4,
                    batch_max_wait_s=0.20,
                    cold_max_wait_s=0.15,
                )
                daemon.start(background=True)
                target_url = daemon.base_url

            try:
                high_lat_ms: list[float] = []
                norm_lat_ms: list[float] = []
                batch_lat_ms: list[float] = []
                lock = threading.Lock()
                t0 = time.monotonic()

                def _call(idx: int, qos: str, delay_s: float) -> None:
                    if delay_s > 0:
                        time.sleep(delay_s)
                    req_t0 = time.monotonic()
                    req = urllib.request.Request(
                        f"{target_url}/v1/completions",
                        data=json.dumps({"model": "local-mock", "prompt": f"task {idx}"}).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "X-CoPack-Agent-Id": f"agent_{qos}_{idx}",
                            "X-CoPack-QoS": qos,
                        },
                        method="POST",
                    )
                    with _DIRECT_OPENER.open(req, timeout=15.0) as resp:
                        resp.read()
                    dt_ms = (time.monotonic() - req_t0) * 1000.0
                    with lock:
                        if qos == QOS_HIGH:
                            high_lat_ms.append(dt_ms)
                        elif qos == QOS_NORMAL:
                            norm_lat_ms.append(dt_ms)
                        else:
                            batch_lat_ms.append(dt_ms)

                with concurrent.futures.ThreadPoolExecutor(max_workers=72) as pool:
                    futs = [pool.submit(_call, i, QOS_BATCH, 0.0) for i in range(20)]
                    futs += [pool.submit(_call, i, QOS_NORMAL, 0.01 + 0.011 * i) for i in range(40)]
                    futs += [pool.submit(_call, i, QOS_HIGH, 0.04 + 0.05 * i) for i in range(8)]
                    for f in futs:
                        f.result()
                elapsed_s = time.monotonic() - t0
                gate_st = daemon.pacing_gate.stats() if daemon is not None else {}
                out[mode] = {
                    "note": "synthetic_40ms_mock_engine",
                    "makespan_s": round(elapsed_s, 3),
                    "high_qos_p50_ms": round(_pct(high_lat_ms, 50), 1),
                    "high_qos_p95_ms": round(_pct(high_lat_ms, 95), 1),
                    "normal_p95_ms": round(_pct(norm_lat_ms, 95), 1),
                    "batch_p50_ms": round(_pct(batch_lat_ms, 50), 1),
                    "batch_p95_ms": round(_pct(batch_lat_ms, 95), 1),
                    "aged_batch_promotions": gate_st.get("aged_batch_promotions", 0),
                }
            finally:
                if daemon is not None:
                    daemon.stop()
    finally:
        engine.shutdown()
        engine.server_close()

    return out


def run_exp_c_proportional_and_posix_driver() -> dict[str, Any]:
    """Compare single-slab M2 vs proportional M3 driven by REAL child processes on PortablePosixDriver."""
    mb = 1024 * 1024
    out: dict[str, Any] = {}
    # Spawn 3 real child processes each faulting ~24 MiB of dirty anonymous RAM (~72 MiB total)
    child_code = (
        "import sys, time; "
        "b = bytearray(24 * 1024 * 1024); "
        "b[::4096] = bytes([1]) * (len(b) // 4096); "
        "sys.stdout.write('READY\\n'); sys.stdout.flush(); "
        "time.sleep(30)"
    )
    procs: list[subprocess.Popen[str]] = []
    try:
        for _ in range(3):
            p = subprocess.Popen(
                [sys.executable, "-c", child_code],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            assert p.stdout is not None
            p.stdout.readline()
            procs.append(p)

        for label, max_step in (("m2_single_slab", 1), ("m3_proportional_8slab", 8)):
            with tempfile.TemporaryDirectory() as td:
                bshm = BudgetSHM(Path(td) / "budget.shm", create=True)
                drv = PortablePosixDriver("bench_posix", memory_max_bytes=48 * mb)
                for p in procs:
                    drv.add_pid(p.pid)
                snap0 = drv.snapshot()
                measured_mb = snap0.memory_current_bytes / float(mb)

                # Total 192 MiB: start SB=48 MiB (< measured ~72-95 MiB real RSS -> real overage!),
                # KV=144 MiB in 8 MiB slabs; target SB >= 1.25 * measured RSS!
                slab_mb = 8
                target_sb_bytes = int(snap0.memory_current_bytes * 1.25)
                with ElasticSlabPool(
                    slab_size_bytes=slab_mb * mb,
                    slot_size_bytes=512 * 1024,
                    initial_budget_bytes=144 * mb,
                    max_budget_bytes=192 * mb,
                    budget_shm_path=Path(td) / "budget.shm",
                ) as pool:
                    orch = ElasticMemoryOrchestrator(
                        total_budget_bytes=192 * mb,
                        kv_pinned_bytes=0,
                        initial_sandbox_bytes=48 * mb,
                        min_sandbox_bytes=32 * mb,
                        slab_size_bytes=slab_mb * mb,
                        step_slabs=1,
                        max_step_slabs=max_step,
                        min_interval_s=0.0,
                        budget_shm=bshm,
                        post_resize_hook=drv.set_memory_max,
                    )
                    shifts = 0
                    sb = 48 * mb
                    while sb < target_sb_bytes and shifts < 16:
                        # Real driver pressure (no synthetic avg_sandbox_bytes oracle!)
                        press = drv.to_sandbox_pressure(waiting_admitters=2)
                        sb, _, act = orch.step(press, VLLMMetricsSnapshot())
                        if act == "shift_kv_to_sb":
                            shifts += 1
                        else:
                            break
                    out[label] = {
                        "measured_child_tree_rss_mb": round(measured_mb, 1),
                        "live_child_roots": snap0.live_pids,
                        "handshakes_to_clear_burst": shifts,
                        "final_sb_cap_mb": round(sb / float(mb), 1),
                        "final_kv_budget_mb": round(pool.budget_bytes / float(mb), 1),
                        "driver": drv.driver_name,
                        "driver_cap_mb": round(drv.memory_max_bytes / float(mb), 1),
                    }
                bshm.close()
    finally:
        for p in procs:
            if p.stdout is not None:
                p.stdout.close()
            p.kill()
            p.wait(timeout=3.0)
    return out


def main() -> int:
    report = {
        "exp_a_reap_compaction_and_exclusive_spill": run_exp_a_reap_and_exclusive_spill(),
        "exp_b_copackd_qos_pacing": run_exp_b_copackd_qos_pacing(),
        "exp_c_proportional_controller_and_posix_driver": run_exp_c_proportional_and_posix_driver(),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
