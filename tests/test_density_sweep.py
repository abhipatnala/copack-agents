"""Pure-stdlib unit tests for the Zero-Confounder Active-Agent Density Sweep harness."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import shlex
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from typing import Any, Iterator

from benchmarks import spark_density_sweep as sds


class _FakeClock:
    """Deterministic monotonic clock for exact deadline math testing."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, delta_s: float) -> None:
        self.now += float(delta_s)


class _FakePacingGate:
    """Minimal pacing gate stub supporting simulated gate wait or gate timeout."""

    def __init__(
        self,
        clock: _FakeClock,
        wait_s: float = 0.0,
        raise_timeout: bool = False,
    ) -> None:
        self.clock = clock
        self.wait_s = float(wait_s)
        self.raise_timeout = raise_timeout
        self.acquire_calls: list[dict[str, Any]] = []
        self.released = 0

    @contextlib.contextmanager
    def acquire(
        self,
        agent_id: str,
        qos_class: str = "NORMAL",
        warm_in_cpu_kv: bool = False,
        priority: int = 0,
        timeout_s: float | None = None,
    ) -> Iterator[float]:
        self.acquire_calls.append(
            {
                "agent_id": agent_id,
                "qos_class": qos_class,
                "warm_in_cpu_kv": warm_in_cpu_kv,
                "priority": priority,
                "timeout_s": timeout_s,
            }
        )
        self.clock.advance(self.wait_s)
        if self.raise_timeout or (timeout_s is not None and self.wait_s > timeout_s):
            raise TimeoutError(f"QueuePacingGate timeout after {timeout_s}s")
        try:
            yield self.wait_s * 1000.0
        finally:
            self.released += 1


class TestUnifiedE2EDeadline(unittest.TestCase):
    def test_default_deadline_is_60s(self) -> None:
        self.assertEqual(sds.DEFAULT_E2E_DEADLINE_S, 60.0)
        args = sds.build_parser().parse_args(["--config-label", "stock_vllm"])
        self.assertEqual(args.e2e_deadline_s, 60.0)
        self.assertEqual(args.pacing_batch_max_wait_s, 25.0)
        self.assertEqual(args.pacing_cold_max_wait_s, 15.0)
        self.assertEqual(args.n_list, "32,64,96,128,192,256")

    def test_paced_request_within_60s_deadline_passes_exact_remaining_s(self) -> None:
        clk = _FakeClock(500.0)
        gate = _FakePacingGate(clk, wait_s=12.5)
        seen_remaining: list[float] = []
        seen_admitted_wait: list[float] = []

        def backend(remaining_s: float) -> tuple[float, float, int]:
            seen_remaining.append(remaining_s)
            clk.advance(4.2)  # engine ttft=1.5s, total=4.2s
            return 1500.0, 4200.0, 64

        res = sds.execute_with_unified_e2e_deadline(
            e2e_deadline_s=60.0,
            call_backend=backend,
            pacing_gate=gate,
            agent_id="mdev_001",
            qos_class="HIGH",
            warm_in_cpu_kv=True,
            priority=7,
            clock=clk,
            on_gate_admitted=seen_admitted_wait.append,
        )

        self.assertEqual(len(seen_remaining), 1)
        self.assertAlmostEqual(seen_remaining[0], 47.5, places=6)
        self.assertEqual(len(seen_admitted_wait), 1)
        self.assertAlmostEqual(seen_admitted_wait[0], 12.5, places=6)
        self.assertAlmostEqual(res.gate_wait_ms, 12500.0, places=3)
        self.assertAlmostEqual(res.engine_ttft_ms, 1500.0, places=3)
        self.assertAlmostEqual(res.user_ttft_ms, 14000.0, places=3)
        self.assertAlmostEqual(res.total_e2e_ms, 16700.0, places=3)
        self.assertEqual(res.gen_toks, 64)
        self.assertEqual(gate.released, 1)
        self.assertEqual(gate.acquire_calls[0]["timeout_s"], 60.0)

    def test_gate_wait_exceeding_deadline_rejects_before_calling_backend(self) -> None:
        for wait_s in (59.5, 59.8, 60.0, 75.0):
            with self.subTest(wait_s=wait_s):
                clk = _FakeClock(100.0)
                gate = _FakePacingGate(clk, wait_s=wait_s)
                backend_called = False

                def backend(_remaining_s: float) -> tuple[float, float, int]:
                    nonlocal backend_called
                    backend_called = True
                    return 10.0, 20.0, 1

                with self.assertRaises(TimeoutError) as ctx:
                    sds.execute_with_unified_e2e_deadline(
                        e2e_deadline_s=60.0,
                        call_backend=backend,
                        pacing_gate=gate,
                        clock=clk,
                    )
                self.assertIn("e2e_deadline_exceeded_in_gate", str(ctx.exception))
                self.assertFalse(backend_called, "Backend must NOT be called when remaining_s <= 0.5s")

    def test_gate_acquire_timeout_error_rejects_before_calling_backend(self) -> None:
        clk = _FakeClock(100.0)
        gate = _FakePacingGate(clk, wait_s=60.0, raise_timeout=True)
        backend_called = False

        def backend(_remaining_s: float) -> tuple[float, float, int]:
            nonlocal backend_called
            backend_called = True
            return 10.0, 20.0, 1

        with self.assertRaises(TimeoutError) as ctx:
            sds.execute_with_unified_e2e_deadline(
                e2e_deadline_s=60.0,
                call_backend=backend,
                pacing_gate=gate,
                clock=clk,
            )
        self.assertIn("e2e_deadline_exceeded_in_gate", str(ctx.exception))
        self.assertFalse(backend_called)

    def test_gate_plus_engine_ttft_exceeding_60s_fails_post_check(self) -> None:
        clk = _FakeClock(200.0)
        gate = _FakePacingGate(clk, wait_s=35.0)

        def backend(remaining_s: float) -> tuple[float, float, int]:
            self.assertAlmostEqual(remaining_s, 25.0, places=6)
            clk.advance(26.0)
            return 26000.0, 26500.0, 16

        with self.assertRaises(TimeoutError) as ctx:
            sds.execute_with_unified_e2e_deadline(
                e2e_deadline_s=60.0,
                call_backend=backend,
                pacing_gate=gate,
                clock=clk,
            )
        self.assertIn("e2e_deadline_exceeded_ttft", str(ctx.exception))
        self.assertEqual(gate.released, 1)

    def test_gate_plus_decode_total_exceeding_60s_fails_even_if_ttft_under_60s(self) -> None:
        clk = _FakeClock(300.0)
        gate = _FakePacingGate(clk, wait_s=20.0)

        def backend(remaining_s: float) -> tuple[float, float, int]:
            self.assertAlmostEqual(remaining_s, 40.0, places=6)
            # First token arrives at 25s (user_ttft=45s <= 60s), but streaming decode finishes at 42s (total=62s > 60s)
            clk.advance(42.0)
            return 25000.0, 42000.0, 128

        with self.assertRaises(TimeoutError) as ctx:
            sds.execute_with_unified_e2e_deadline(
                e2e_deadline_s=60.0,
                call_backend=backend,
                pacing_gate=gate,
                clock=clk,
            )
        self.assertIn("e2e_deadline_exceeded_total", str(ctx.exception))
        self.assertEqual(gate.released, 1)

    def test_unpaced_enforces_identical_60s_deadline_and_normalizes_urlerror_timeout(self) -> None:
        clk = _FakeClock(400.0)
        seen_remaining: list[float] = []

        def backend_ok(remaining_s: float) -> tuple[float, float, int]:
            seen_remaining.append(remaining_s)
            clk.advance(5.0)
            return 1200.0, 5000.0, 32

        res = sds.execute_with_unified_e2e_deadline(
            e2e_deadline_s=60.0,
            call_backend=backend_ok,
            pacing_gate=None,
            clock=clk,
        )
        self.assertAlmostEqual(seen_remaining[0], 60.0, places=6)
        self.assertEqual(res.gate_wait_ms, 0.0)
        self.assertEqual(res.user_ttft_ms, 1200.0)

        def backend_url_timeout(_remaining_s: float) -> tuple[float, float, int]:
            raise urllib.error.URLError(TimeoutError("timed out"))

        with self.assertRaises(TimeoutError) as ctx:
            sds.execute_with_unified_e2e_deadline(
                e2e_deadline_s=60.0,
                call_backend=backend_url_timeout,
                pacing_gate=None,
                clock=clk,
            )
        self.assertTrue(sds.is_deadline_timeout(ctx.exception))

    def test_real_wall_clock_blocking_gate_enforces_deadline(self) -> None:
        """Exercises real time.monotonic() and thread wakeup when gate wait eats deadline."""
        gate_release = threading.Event()

        class _BlockingGate:
            @contextlib.contextmanager
            def acquire(self, **_kwargs: Any) -> Iterator[float]:
                t0 = time.monotonic()
                gate_release.wait(timeout=0.25)
                yield (time.monotonic() - t0) * 1000.0

        backend_called = False

        def backend(_remaining_s: float) -> tuple[float, float, int]:
            nonlocal backend_called
            backend_called = True
            return 1.0, 2.0, 1

        # Deadline 0.6s with min_remaining_s=0.5s: 0.15s wait leaves 0.45s <= 0.5s -> immediate gate failure!
        timer = threading.Timer(0.15, gate_release.set)
        timer.start()
        try:
            with self.assertRaises(TimeoutError) as ctx:
                sds.execute_with_unified_e2e_deadline(
                    e2e_deadline_s=0.60,
                    call_backend=backend,
                    pacing_gate=_BlockingGate(),
                    min_remaining_s=0.50,
                )
        finally:
            timer.cancel()
        self.assertIn("e2e_deadline_exceeded_in_gate", str(ctx.exception))
        self.assertFalse(backend_called)


class TestPostTurnVerifyOrdering(unittest.TestCase):
    def test_verify_runs_strictly_after_final_llm_turn(self) -> None:
        events: list[str] = []

        def tool(t: int) -> str:
            events.append(f"tool:{t}")
            return f"out:{t}"

        def llm(t: int, _tool_out: str) -> sds.UnifiedRequestResult:
            events.append(f"llm:{t}")
            return sds.UnifiedRequestResult(100.0, 100.0, 0.0, 200.0, 16)

        def idle(t: int) -> None:
            events.append(f"idle:{t}")

        def verify() -> None:
            events.append("verify")

        def cleanup() -> None:
            events.append("cleanup")

        out = sds.run_agent_turns_with_post_verify(
            num_turns=3,
            run_tool_turn=tool,
            run_llm_turn=llm,
            run_idle_pause=idle,
            run_final_verify=verify,
            cleanup=cleanup,
        )
        self.assertEqual(len(out), 3)
        self.assertEqual(
            events,
            ["tool:0", "llm:0", "idle:0", "tool:1", "llm:1", "idle:1", "tool:2", "llm:2", "verify", "cleanup"],
        )

    def test_final_llm_timeout_skips_verify_and_runs_cleanup(self) -> None:
        """Fixes the Paper 2 500+15=515 ordering bug: timed-out final turn NEVER counts as verified."""
        events: list[str] = []

        def tool(t: int) -> str:
            events.append(f"tool:{t}")
            return "ok"

        def llm(t: int, _tool_out: str) -> sds.UnifiedRequestResult:
            events.append(f"llm:{t}")
            if t == 1:
                raise TimeoutError("e2e_deadline_exceeded_in_gate")
            return sds.UnifiedRequestResult(100.0, 100.0, 0.0, 200.0, 16)

        def verify() -> None:
            events.append("verify")

        def cleanup() -> None:
            events.append("cleanup")

        with self.assertRaises(TimeoutError):
            sds.run_agent_turns_with_post_verify(
                num_turns=2,
                run_tool_turn=tool,
                run_llm_turn=llm,
                run_final_verify=verify,
                cleanup=cleanup,
            )

        self.assertNotIn("verify", events)
        self.assertEqual(events, ["tool:0", "llm:0", "tool:1", "llm:1", "cleanup"])


class TestSloFlagsAndNMaxSummary(unittest.TestCase):
    def test_tiered_slo_5s_15s_30s_and_zero_err_flags(self) -> None:
        # Passes all 4 flags at exact boundaries
        f_pass = sds.compute_slo_flags(
            high_user_p95_ms=5000.0,
            user_ttft_p95_ms=15000.0,
            errors=0,
            deadline_timeouts=0,
            oom_kills=0,
        )
        self.assertEqual(
            f_pass,
            {
                "sla_high_5s_pass": True,
                "sla_user_15s_pass": True,
                "sla_user_30s_pass": True,
                "zero_err_pass": True,
            },
        )

        # Passes high_5s and user_30s, misses user_15s
        f_mid = sds.compute_slo_flags(
            high_user_p95_ms=4200.0,
            user_ttft_p95_ms=22500.0,
            errors=0,
            deadline_timeouts=0,
            oom_kills=0,
        )
        self.assertTrue(f_mid["sla_high_5s_pass"])
        self.assertFalse(f_mid["sla_user_15s_pass"])
        self.assertTrue(f_mid["sla_user_30s_pass"])
        self.assertTrue(f_mid["zero_err_pass"])

        # Fails all latency SLOs + non-zero deadline timeout
        f_fail = sds.compute_slo_flags(
            high_user_p95_ms=5000.1,
            user_ttft_p95_ms=30000.1,
            errors=1,
            deadline_timeouts=1,
            oom_kills=0,
        )
        self.assertEqual(
            f_fail,
            {
                "sla_high_5s_pass": False,
                "sla_user_15s_pass": False,
                "sla_user_30s_pass": False,
                "zero_err_pass": False,
            },
        )

        # OOM kill alone fails zero_err_pass
        f_oom = sds.compute_slo_flags(
            high_user_p95_ms=1000.0,
            user_ttft_p95_ms=2000.0,
            errors=0,
            deadline_timeouts=0,
            oom_kills=1,
        )
        self.assertFalse(f_oom["zero_err_pass"])

        # Empty samples never vacuously pass latency SLOs
        f_empty = sds.compute_slo_flags(
            high_user_p95_ms=0.0,
            user_ttft_p95_ms=0.0,
            errors=0,
            deadline_timeouts=0,
            oom_kills=0,
            has_user_samples=False,
            has_high_samples=False,
        )
        self.assertFalse(f_empty["sla_high_5s_pass"])
        self.assertFalse(f_empty["sla_user_15s_pass"])
        self.assertFalse(f_empty["sla_user_30s_pass"])

    def _make_row(
        self,
        *,
        config_label: str,
        n_agents: int,
        arrival_rate_per_s: float = 0.0,
        high_p95: float,
        user_p95: float,
        errors: int = 0,
        timeouts: int = 0,
        oom_kills: int = 0,
    ) -> dict[str, Any]:
        flags = sds.compute_slo_flags(
            high_user_p95_ms=high_p95,
            user_ttft_p95_ms=user_p95,
            errors=errors,
            deadline_timeouts=timeouts,
            oom_kills=oom_kills,
        )
        return {
            "config_label": config_label,
            "n_agents": n_agents,
            "arrival_rate_per_s": arrival_rate_per_s,
            "high_user_p95_ms": high_p95,
            "user_ttft_p95_ms": user_p95,
            "verified_agents": n_agents - errors,
            "errors": errors,
            "deadline_timeouts": timeouts,
            "oom_kills": oom_kills,
            **flags,
        }

    def test_closed_wave_n_max_summary_and_stop_on_fail(self) -> None:
        rows = [
            self._make_row(config_label="copack_v2_elastic", n_agents=32, high_p95=1200, user_p95=4500),
            self._make_row(config_label="copack_v2_elastic", n_agents=64, high_p95=2400, user_p95=11000),
            self._make_row(config_label="copack_v2_elastic", n_agents=96, high_p95=4100, user_p95=21000),
            self._make_row(
                config_label="copack_v2_elastic",
                n_agents=128,
                high_p95=4800,
                user_p95=28500,
                errors=3,
                timeouts=3,
            ),  # error_rate = 3/128 = 2.34% <= 5%
            self._make_row(
                config_label="copack_v2_elastic",
                n_agents=192,
                high_p95=6200,
                user_p95=44000,
                errors=15,
                timeouts=15,
            ),  # error_rate = 15/192 = 7.81% > 5% -> collapse!
        ]

        stop_128, _ = sds.should_stop_sweep(rows[3], max_error_rate=0.05)
        stop_192, reason_192 = sds.should_stop_sweep(rows[4], max_error_rate=0.05)
        self.assertFalse(stop_128)
        self.assertTrue(stop_192)
        self.assertIn("error_rate=", reason_192)

        summary = sds.compute_n_max_summary(rows, max_error_rate=0.05)
        self.assertEqual(summary["sweep_kind"], "closed_wave")
        self.assertEqual(summary["n_max"], 128)
        self.assertEqual(summary["n_max_zero_err"], 96)
        self.assertEqual(summary["n_max_sla_high_5s"], 96)
        self.assertEqual(summary["n_max_sla_user_15s"], 64)
        self.assertEqual(summary["n_max_sla_user_30s"], 96)
        self.assertEqual(summary["first_fail_n"], 192)

    def test_oom_triggers_stop_and_caps_n_max(self) -> None:
        rows = [
            self._make_row(config_label="stock_vllm", n_agents=32, high_p95=2000, user_p95=8000),
            self._make_row(config_label="stock_vllm", n_agents=64, high_p95=3000, user_p95=12000, oom_kills=1),
        ]
        stop, reason = sds.should_stop_sweep(rows[1], max_error_rate=0.05)
        self.assertTrue(stop)
        self.assertEqual(reason, "oom_kills=1")

        summary = sds.compute_n_max_summary(rows, max_error_rate=0.05)
        self.assertEqual(summary["n_max"], 32)
        self.assertEqual(summary["first_fail_n"], 64)
        self.assertEqual(summary["first_fail_reason"], "oom_kills=1")

    def test_poisson_rate_sweep_points_and_rate_max_summary(self) -> None:
        pts = sds.build_sweep_points(rate_list="0.5,1.0,1.5,2.0", n_agents=192)
        self.assertEqual(pts, [(192, 0.5), (192, 1.0), (192, 1.5), (192, 2.0)])

        closed_pts = sds.build_sweep_points(n_list="32,64,96,128")
        self.assertEqual(closed_pts, [(32, 0.0), (64, 0.0), (96, 0.0), (128, 0.0)])

        rows = [
            self._make_row(
                config_label="copack_v2_elastic", n_agents=192, arrival_rate_per_s=0.5, high_p95=1800, user_p95=6200
            ),
            self._make_row(
                config_label="copack_v2_elastic", n_agents=192, arrival_rate_per_s=1.0, high_p95=3100, user_p95=13500
            ),
            self._make_row(
                config_label="copack_v2_elastic", n_agents=192, arrival_rate_per_s=1.5, high_p95=4500, user_p95=24000
            ),
            self._make_row(
                config_label="copack_v2_elastic",
                n_agents=192,
                arrival_rate_per_s=2.0,
                high_p95=8000,
                user_p95=52000,
                errors=18,
                timeouts=18,
            ),
        ]
        summary = sds.compute_n_max_summary(rows, max_error_rate=0.05)
        self.assertEqual(summary["sweep_kind"], "poisson")
        self.assertEqual(summary["rate_max"], 1.5)
        self.assertEqual(summary["rate_max_zero_err"], 1.5)
        self.assertEqual(summary["rate_max_sla_high_5s"], 1.5)
        self.assertEqual(summary["rate_max_sla_user_15s"], 1.0)
        self.assertEqual(summary["rate_max_sla_user_30s"], 1.5)
        self.assertEqual(summary["first_fail_rate"], 2.0)

    def test_csv_roundtrip_and_multi_config_summary(self) -> None:
        raw_rows = [
            self._make_row(config_label="stock_vllm", n_agents=32, high_p95=4500, user_p95=12000),
            self._make_row(
                config_label="stock_vllm", n_agents=64, high_p95=18000, user_p95=41000, errors=8, timeouts=8
            ),
            self._make_row(config_label="copack_v2_elastic", n_agents=32, high_p95=1200, user_p95=5000),
            self._make_row(config_label="copack_v2_elastic", n_agents=64, high_p95=2100, user_p95=9800),
            self._make_row(config_label="copack_v2_elastic", n_agents=96, high_p95=3600, user_p95=14900),
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(sds.FIELDNAMES), extrasaction="ignore")
        writer.writeheader()
        for r in raw_rows:
            writer.writerow({k: r.get(k, 0) for k in sds.FIELDNAMES})
        buf.seek(0)
        loaded = list(csv.DictReader(buf))

        by_cfg = sds.compute_n_max_by_config(loaded, max_error_rate=0.05)
        self.assertEqual(list(by_cfg.keys()), ["stock_vllm", "copack_v2_elastic"])
        self.assertEqual(by_cfg["stock_vllm"]["n_max"], 32)
        self.assertEqual(by_cfg["copack_v2_elastic"]["n_max"], 96)
        self.assertEqual(by_cfg["copack_v2_elastic"]["n_max_sla_user_15s"], 96)

    def test_required_csv_columns_present_and_no_legacy_sla_60s(self) -> None:
        required = {
            "config_label",
            "n_agents",
            "arrival_rate_per_s",
            "seed",
            "host_pool_gb",
            "e2e_deadline_s",
            "pacing_enabled",
            "elastic_enabled",
            "fadvise_enabled",
            "verified_agents",
            "deadline_timeouts",
            "oom_kills",
            "errors",
            "makespan_s",
            "gen_toks_per_s",
            "user_ttft_p50_ms",
            "user_ttft_p95_ms",
            "user_ttft_max_ms",
            "engine_ttft_p50_ms",
            "engine_ttft_p95_ms",
            "gate_wait_p50_ms",
            "gate_wait_p95_ms",
            "high_user_p50_ms",
            "high_user_p95_ms",
            "normal_user_p95_ms",
            "batch_user_p95_ms",
            "nvme_read_gb",
            "nvme_write_gb",
            "logical_spill_read_gb",
            "logical_spill_write_gb",
            "tier2_dram_read_gb",
            "tier3_fs_read_gb",
            "freezes",
            "restores",
            "shifts_to_kv",
            "shifts_to_sb",
            "reaped_slabs_released",
            "slab_releases",
            "gpu_util_avg_pct",
            "sla_high_5s_pass",
            "sla_user_15s_pass",
            "sla_user_30s_pass",
            "zero_err_pass",
        }
        self.assertTrue(required.issubset(set(sds.FIELDNAMES)))
        self.assertNotIn("sla_60s_pass", sds.FIELDNAMES)

    def test_read_elastic_stats_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = sds.read_elastic_stats_json(Path(td) / "missing.json")
            self.assertEqual(missing["spill_read_bytes"], 0)
            self.assertEqual(missing["slab_releases"], 0)

            p = Path(td) / "elastic_stats_test.json"
            p.write_text(
                json.dumps(
                    {
                        "reaped_slabs_released": 47,
                        "slab_releases": 51,
                        "spill_stats": {
                            "spill_read_bytes": 16522412032,
                            "spill_write_bytes": 16529752064,
                        },
                    }
                ),
                encoding="utf-8",
            )
            parsed = sds.read_elastic_stats_json(p)
            self.assertEqual(parsed["reaped_slabs_released"], 47)
            self.assertEqual(parsed["slab_releases"], 51)
            self.assertEqual(parsed["spill_read_bytes"], 16522412032)
            self.assertEqual(parsed["spill_write_bytes"], 16529752064)


class TestSparkSweepScriptDryRun(unittest.TestCase):
    def _parse_dry_run(self, extra_args: list[str]) -> dict[str, dict[str, Any]]:
        repo_root = Path(__file__).resolve().parents[1]
        script = repo_root / "scripts" / "spark" / "run_density_sweep_spark.sh"
        self.assertTrue(script.exists())

        dry = subprocess.run(
            ["bash", str(script), "--dry-run", *extra_args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dry.returncode, 0, msg=dry.stderr)

        dry_lines = [line[len("DRY-RUN:"):].strip() for line in dry.stdout.splitlines() if line.startswith("DRY-RUN:")]
        parser = sds.build_parser()
        ctl_script = (repo_root / "scripts" / "spark" / "spark_vllm_ctl.py").read_text(encoding="utf-8")

        parsed_by_block: dict[str, dict[str, Any]] = {"closed": {}, "poisson": {}}
        for line in dry_lines:
            argv = shlex.split(line)
            idx = argv.index("benchmarks.spark_density_sweep")
            args = parser.parse_args(argv[idx + 1 :])
            block = "poisson" if args.rate_list else "closed"
            parsed_by_block[block][args.config_label] = args

            # Verify every flag inside --vllm-start-cmd exists in scripts/spark_vllm_ctl.py
            vllm_argv = shlex.split(
                args.vllm_start_cmd.format(run_id="smoke", stats_dir="/tmp/stats", n=32, rate=0.5)
            )
            self.assertIn("start", vllm_argv)
            for tok in vllm_argv:
                if tok.startswith("--"):
                    self.assertIn(f'"{tok}"', ctl_script, msg=f"Unknown spark_vllm_ctl.py flag: {tok}")

            # Universal matched-pool + 60s SLO invariants across all runs
            self.assertEqual(args.host_pool_gb, 32.0)
            self.assertEqual(args.e2e_deadline_s, 60.0)
            self.assertEqual(args.seed, 42)
            self.assertTrue(args.stop_on_fail)
            self.assertEqual(args.sandbox_ram_mb, 16384)
            if block == "closed":
                self.assertEqual(args.n_list, "32,64,96,128,192,256")
            else:
                self.assertEqual(args.rate_list, "0.5,1.0,1.5,2.0")
                self.assertEqual(args.n_agents, 192)
        return parsed_by_block

    def test_script_syntax_and_dry_run_all_six_configs(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        script = repo_root / "scripts" / "spark" / "run_density_sweep_spark.sh"
        syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(syn.returncode, 0, msg=syn.stderr)

        parsed_by_block = self._parse_dry_run([])
        expected_cfgs = {
            "stock_vllm",
            "stock_vllm_paced",
            "static_50_50_paced",
            "copack_v2_elastic",
            "copack_v2_elastic_unpaced",
            "copack_v2_elastic_autopace",
        }
        self.assertEqual(set(parsed_by_block["closed"].keys()), expected_cfgs)
        self.assertEqual(set(parsed_by_block["poisson"].keys()), expected_cfgs)

        # Verify exact matched 32 GiB configuration invariants
        for blk in ("closed", "poisson"):
            cfgs = parsed_by_block[blk]
            self.assertEqual(cfgs["stock_vllm"].pacing_max_inflight, 0)
            self.assertFalse(cfgs["stock_vllm"].priority)
            self.assertEqual(cfgs["stock_vllm"].elastic_total_ram_mb, 0)

            self.assertEqual(cfgs["stock_vllm_paced"].pacing_max_inflight, 48)
            self.assertEqual(cfgs["stock_vllm_paced"].pacing_batch_max_wait_s, 25.0)
            self.assertEqual(cfgs["stock_vllm_paced"].pacing_cold_max_wait_s, 15.0)
            self.assertFalse(cfgs["stock_vllm_paced"].priority)

            self.assertEqual(cfgs["static_50_50_paced"].pacing_max_inflight, 48)
            self.assertTrue(cfgs["static_50_50_paced"].priority)
            self.assertEqual(cfgs["static_50_50_paced"].elastic_total_ram_mb, 0)
            self.assertIn("--no-proactive-reap", cfgs["static_50_50_paced"].vllm_start_cmd)
            self.assertIn("--elastic-max-gb 12.0", cfgs["static_50_50_paced"].vllm_start_cmd)

            copack = cfgs["copack_v2_elastic"]
            self.assertEqual(copack.pacing_max_inflight, 48)
            self.assertTrue(copack.priority)
            self.assertTrue(copack.fadvise_enabled)
            self.assertEqual(copack.elastic_total_ram_mb, 32768)
            self.assertEqual(copack.elastic_kv_pinned_mb, 4096)
            self.assertEqual(copack.elastic_min_sb_mb, 6144)
            self.assertIn("--use-budget-shm", copack.vllm_start_cmd)
            self.assertIn("--elastic-max-gb 22.0", copack.vllm_start_cmd)
            self.assertIn("--exclusive-spill-dir /workspace/kvcache_spill", copack.vllm_start_cmd)
            self.assertIn("--no-nvme-tier", copack.vllm_start_cmd)
            self.assertNotIn("--no-proactive-reap", copack.vllm_start_cmd)

            # 5th condition: pure elastic RAM without pacing (identical to copack_v2_elastic except max_inflight=0)
            unpaced = cfgs["copack_v2_elastic_unpaced"]
            self.assertEqual(unpaced.pacing_max_inflight, 0)
            self.assertEqual(unpaced.mode, "coloc_v24")
            self.assertTrue(unpaced.priority)
            self.assertTrue(unpaced.fadvise_enabled)
            self.assertEqual(unpaced.elastic_total_ram_mb, 32768)
            self.assertEqual(unpaced.elastic_kv_pinned_mb, 4096)
            self.assertEqual(unpaced.elastic_min_sb_mb, 6144)
            self.assertEqual(unpaced.elastic_slab_mb, 256)
            self.assertEqual(unpaced.elastic_max_step_slabs, 8)
            self.assertEqual(unpaced.vllm_start_cmd, copack.vllm_start_cmd)
            self.assertFalse(unpaced.pacing_auto_engage)

            # 6th condition: self-engaging engine-agnostic elastic pacing
            autopace = cfgs["copack_v2_elastic_autopace"]
            self.assertEqual(autopace.pacing_max_inflight, 48)
            self.assertTrue(autopace.pacing_auto_engage)
            self.assertFalse(autopace.pacing_use_engine_metrics)
            self.assertEqual(autopace.mode, "coloc_v24")
            self.assertTrue(autopace.priority)
            self.assertTrue(autopace.fadvise_enabled)
            self.assertEqual(autopace.elastic_total_ram_mb, 32768)
            self.assertEqual(autopace.vllm_start_cmd, copack.vllm_start_cmd)

    def test_only_flag_filters_single_condition_and_rejects_unknown(self) -> None:
        parsed_only = self._parse_dry_run(["--only", "copack_v2_elastic_unpaced"])
        self.assertEqual(set(parsed_only["closed"].keys()), {"copack_v2_elastic_unpaced"})
        self.assertEqual(set(parsed_only["poisson"].keys()), {"copack_v2_elastic_unpaced"})

        # Appends to the exact same CSVs & summary JSON as the full sweep
        self.assertTrue(parsed_only["closed"]["copack_v2_elastic_unpaced"].out_csv.endswith("density_sweep_closed_32g.csv"))
        self.assertTrue(parsed_only["poisson"]["copack_v2_elastic_unpaced"].out_csv.endswith("density_sweep_poisson_32g.csv"))
        self.assertTrue(parsed_only["closed"]["copack_v2_elastic_unpaced"].summary_json.endswith("density_sweep_summary.json"))
        self.assertEqual(parsed_only["closed"]["copack_v2_elastic_unpaced"].pacing_max_inflight, 0)
        self.assertEqual(parsed_only["poisson"]["copack_v2_elastic_unpaced"].pacing_max_inflight, 0)

        parsed_auto = self._parse_dry_run(["--only", "copack_v2_elastic_autopace"])
        self.assertEqual(set(parsed_auto["closed"].keys()), {"copack_v2_elastic_autopace"})
        self.assertEqual(set(parsed_auto["poisson"].keys()), {"copack_v2_elastic_autopace"})
        self.assertTrue(parsed_auto["closed"]["copack_v2_elastic_autopace"].pacing_auto_engage)
        self.assertTrue(parsed_auto["poisson"]["copack_v2_elastic_autopace"].pacing_auto_engage)

        repo_root = Path(__file__).resolve().parents[1]
        script = repo_root / "scripts" / "spark" / "run_density_sweep_spark.sh"
        bad = subprocess.run(
            ["bash", str(script), "--only", "nonexistent_config", "--dry-run"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("ERROR: --only", bad.stderr)


if __name__ == "__main__":
    unittest.main()
