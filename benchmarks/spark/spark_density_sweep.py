"""Zero-Confounder Active-Agent Density & Arrival-Rate Sweep Harness for DGX Spark.

Eliminates every methodological confounder identified in the Paper 2 evaluation audit:
  1. Strict Unified End-to-End Request Deadline (`--e2e-deadline-s`, default 60.0s):
     - Records `t_req_start = time.monotonic()` BEFORE `pacing_gate.acquire()` for
       EVERY configuration (unpaced and paced alike).
     - Computes `gate_wait_s = time.monotonic() - t_req_start` and
       `remaining_s = e2e_deadline_s - gate_wait_s`.
     - If `remaining_s <= 0.5`, immediately fails with
       `TimeoutError("e2e_deadline_exceeded_in_gate")` WITHOUT calling vLLM.
     - Passes `timeout_s=remaining_s` to `stream_vllm_completion(...)` and verifies
       post-completion that BOTH `user_ttft_ms / 1000.0 <= e2e_deadline_s` AND
       `total_e2e_s <= e2e_deadline_s`.
  2. Post-Final-Turn `VERIFY`:
     - Runs sandbox `VERIFY` strictly AFTER the agent's final LLM turn completes,
       eliminating the `verified + errors > n_agents` ordering quirk and guaranteeing
       `verified_agents + errors == n_agents` with `deadline_timeouts <= errors`.
  3. Matched Controls & Tiered Production SLOs:
     - Evaluates matched host RAM pools across `stock_vllm`, `stock_vllm_paced`,
       `static_50_50_paced`, and `copack_v2_elastic` on both ascending closed-wave
       density (`--n-list`) and open-loop Poisson arrival-rate (`--rate-list`) sweeps.
     - Reports physical block-device I/O (`dm-2`/`nvme`), logical `ExclusiveDiskSpillStore`
       read/write bytes, Tier-2 DRAM read bytes, Tier-3 `fs` read bytes, slab releases,
       and tiered SLO pass flags (`sla_high_5s_pass`, `sla_user_15s_pass`,
       `sla_user_30s_pass`, `zero_err_pass`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import inspect
import json
import random
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_E2E_DEADLINE_S = 60.0
DEFAULT_MIN_REMAINING_S = 0.5
DEFAULT_MAX_ERROR_RATE = 0.05

SLA_HIGH_5S_MS = 5000.0
SLA_USER_15S_MS = 15000.0
SLA_USER_30S_MS = 30000.0

GIB = float(1024 ** 3)

# QoS string constants (mirrored from copack_agents.phase_shm for pure-stdlib helpers)
_QOS_HIGH = "HIGH"
_QOS_NORMAL = "NORMAL"
_QOS_BATCH = "BATCH"

FIELDNAMES: tuple[str, ...] = (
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
)


@dataclass(frozen=True)
class UnifiedRequestResult:
    """Verified end-to-end latency breakdown for a single LLM turn."""

    user_ttft_ms: float
    engine_ttft_ms: float
    gate_wait_ms: float
    total_e2e_ms: float
    gen_toks: int


def is_deadline_timeout(exc: BaseException) -> bool:
    """Return True if `exc` represents an end-to-end or socket deadline timeout."""
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, TimeoutError):
            return True
        if reason is not None and "timed out" in str(reason).lower():
            return True
    msg = str(exc).lower()
    return "e2e_deadline_exceeded" in msg or "timed out" in msg


def execute_with_unified_e2e_deadline(
    *,
    e2e_deadline_s: float,
    call_backend: Callable[[float], tuple[float, float, int]],
    pacing_gate: Any | None = None,
    agent_id: str = "",
    qos_class: str = _QOS_NORMAL,
    warm_in_cpu_kv: bool = False,
    priority: int = 0,
    min_remaining_s: float = DEFAULT_MIN_REMAINING_S,
    clock: Callable[[], float] = time.monotonic,
    on_gate_admitted: Callable[[float], None] | None = None,
) -> UnifiedRequestResult:
    """Execute one LLM request under a strict unified end-to-end deadline.

    For BOTH paced and unpaced configurations:
      1. Captures `t_req_start = clock()` BEFORE `pacing_gate.acquire(...)`.
      2. After gate acquisition, computes `gate_wait_s = clock() - t_req_start`
         and `remaining_s = e2e_deadline_s - gate_wait_s`.
      3. If `remaining_s <= min_remaining_s` (default 0.5s), raises
         `TimeoutError("e2e_deadline_exceeded_in_gate")` without calling backend.
      4. Passes `remaining_s` as `timeout_s` to `call_backend(remaining_s)`.
      5. Post-completion verifies BOTH:
           - `user_ttft_ms / 1000.0 <= e2e_deadline_s`
           - `max(clock() - t_req_start, gate_wait_s + eng_total_ms / 1000.0) <= e2e_deadline_s`
    """
    if e2e_deadline_s <= 0.0:
        raise ValueError(f"e2e_deadline_s must be > 0, got {e2e_deadline_s}")
    if min_remaining_s < 0.0:
        raise ValueError(f"min_remaining_s must be >= 0, got {min_remaining_s}")

    t_req_start = clock()

    def _invoke_backend_checked(gate_wait_s: float) -> tuple[float, float, int]:
        remaining_s = e2e_deadline_s - gate_wait_s
        if remaining_s <= min_remaining_s:
            raise TimeoutError("e2e_deadline_exceeded_in_gate")
        if on_gate_admitted is not None:
            on_gate_admitted(gate_wait_s)
        try:
            return call_backend(remaining_s)
        except Exception as exc:
            if is_deadline_timeout(exc):
                raise TimeoutError(f"e2e_deadline_exceeded_backend: {exc}") from exc
            raise

    if pacing_gate is not None:
        try:
            gate_ctx = pacing_gate.acquire(
                agent_id=agent_id,
                qos_class=qos_class,
                warm_in_cpu_kv=warm_in_cpu_kv,
                priority=priority,
                timeout_s=e2e_deadline_s,
            )
            with gate_ctx:
                gate_wait_s = max(0.0, clock() - t_req_start)
                eng_ttft_ms, eng_total_ms, gen_toks = _invoke_backend_checked(gate_wait_s)
        except TimeoutError as exc:
            if "e2e_deadline_exceeded" in str(exc):
                raise
            raise TimeoutError("e2e_deadline_exceeded_in_gate") from exc
    else:
        gate_wait_s = max(0.0, clock() - t_req_start)
        eng_ttft_ms, eng_total_ms, gen_toks = _invoke_backend_checked(gate_wait_s)

    t_done = clock()
    gate_wait_ms = gate_wait_s * 1000.0
    eng_ttft_f = max(0.0, float(eng_ttft_ms))
    eng_total_f = max(eng_ttft_f, float(eng_total_ms))
    user_ttft_ms = gate_wait_ms + eng_ttft_f
    wall_e2e_s = max(0.0, t_done - t_req_start)
    reported_e2e_s = gate_wait_s + (eng_total_f / 1000.0)
    total_e2e_s = max(wall_e2e_s, reported_e2e_s)

    if (user_ttft_ms / 1000.0) > e2e_deadline_s:
        raise TimeoutError(
            f"e2e_deadline_exceeded_ttft ({user_ttft_ms / 1000.0:.3f}s > {e2e_deadline_s:.3f}s)"
        )
    if total_e2e_s > e2e_deadline_s:
        raise TimeoutError(
            f"e2e_deadline_exceeded_total ({total_e2e_s:.3f}s > {e2e_deadline_s:.3f}s)"
        )

    return UnifiedRequestResult(
        user_ttft_ms=user_ttft_ms,
        engine_ttft_ms=eng_ttft_f,
        gate_wait_ms=gate_wait_ms,
        total_e2e_ms=total_e2e_s * 1000.0,
        gen_toks=int(gen_toks),
    )


def run_agent_turns_with_post_verify(
    *,
    num_turns: int,
    run_tool_turn: Callable[[int], Any],
    run_llm_turn: Callable[[int, Any], UnifiedRequestResult],
    run_idle_pause: Callable[[int], None] | None = None,
    run_final_verify: Callable[[], None],
    cleanup: Callable[[], None],
) -> list[UnifiedRequestResult]:
    """Run all `(tool -> llm -> idle)` turns and execute `VERIFY` strictly AFTER the final LLM turn.

    Guarantees:
      - `run_final_verify()` is NEVER called if any turn (including the final LLM turn) raises.
      - `cleanup()` ALWAYS runs in `finally:` so failed/timed-out agents release sandboxes and
        publish `PHASE_CLOSED` immediately.
    """
    results: list[UnifiedRequestResult] = []
    try:
        for t in range(num_turns):
            tool_out = run_tool_turn(t)
            llm_res = run_llm_turn(t, tool_out)
            results.append(llm_res)
            if t < num_turns - 1 and run_idle_pause is not None:
                run_idle_pause(t)
        run_final_verify()
        return results
    finally:
        cleanup()


def compute_slo_flags(
    *,
    high_user_p95_ms: float,
    user_ttft_p95_ms: float,
    errors: int,
    deadline_timeouts: int,
    oom_kills: int,
    has_user_samples: bool = True,
    has_high_samples: bool = True,
) -> dict[str, bool]:
    """Compute tiered production SLO pass flags."""
    return {
        "sla_high_5s_pass": bool(has_high_samples and float(high_user_p95_ms) <= SLA_HIGH_5S_MS),
        "sla_user_15s_pass": bool(has_user_samples and float(user_ttft_p95_ms) <= SLA_USER_15S_MS),
        "sla_user_30s_pass": bool(has_user_samples and float(user_ttft_p95_ms) <= SLA_USER_30S_MS),
        "zero_err_pass": bool(int(errors) == 0 and int(deadline_timeouts) == 0 and int(oom_kills) == 0),
    }


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val).strip().lower() in ("1", "true", "yes")


def row_error_rate(row: dict[str, Any]) -> float:
    n_agents = max(1, int(row.get("n_agents", 0)))
    errors = max(0, int(row.get("errors", 0)))
    return errors / float(n_agents)


def should_stop_sweep(
    row: dict[str, Any],
    max_error_rate: float = DEFAULT_MAX_ERROR_RATE,
) -> tuple[bool, str]:
    """Return `(should_stop, reason)` when a sweep point hits OOM or exceeds `max_error_rate`."""
    oom = int(row.get("oom_kills", 0))
    if oom > 0:
        return True, f"oom_kills={oom}"
    err_rate = row_error_rate(row)
    if err_rate > max_error_rate:
        return True, f"error_rate={err_rate:.4f} > {max_error_rate:.4f}"
    return False, ""


def compute_n_max_summary(
    rows: Sequence[dict[str, Any]],
    max_error_rate: float = DEFAULT_MAX_ERROR_RATE,
) -> dict[str, Any]:
    """Compute exact `N_max` (closed-wave) and `rate_max` (Poisson) capacity summary for one config."""
    if not rows:
        return {
            "config_label": "",
            "sweep_kind": "closed_wave",
            "max_error_rate": max_error_rate,
            "points_evaluated": 0,
            "n_max": 0,
            "n_max_zero_err": 0,
            "n_max_sla_high_5s": 0,
            "n_max_sla_user_15s": 0,
            "n_max_sla_user_30s": 0,
            "rate_max": 0.0,
            "rate_max_zero_err": 0.0,
            "rate_max_sla_high_5s": 0.0,
            "rate_max_sla_user_15s": 0.0,
            "rate_max_sla_user_30s": 0.0,
            "first_fail_n": None,
            "first_fail_rate": None,
            "first_fail_reason": "",
        }

    config_label = str(rows[0].get("config_label", ""))
    is_poisson = any(float(r.get("arrival_rate_per_s", 0.0)) > 0.0 for r in rows)
    sweep_kind = "poisson" if is_poisson else "closed_wave"

    ordered = sorted(
        rows,
        key=(
            (lambda r: (float(r.get("arrival_rate_per_s", 0.0)), int(r.get("n_agents", 0))))
            if is_poisson
            else (lambda r: (int(r.get("n_agents", 0)), float(r.get("arrival_rate_per_s", 0.0))))
        ),
    )

    n_max = 0
    n_max_zero_err = 0
    n_max_sla_high_5s = 0
    n_max_sla_user_15s = 0
    n_max_sla_user_30s = 0

    rate_max = 0.0
    rate_max_zero_err = 0.0
    rate_max_sla_high_5s = 0.0
    rate_max_sla_user_15s = 0.0
    rate_max_sla_user_30s = 0.0

    first_fail_n: int | None = None
    first_fail_rate: float | None = None
    first_fail_reason = ""
    hit_collapse = False

    for r in ordered:
        n = int(r.get("n_agents", 0))
        rate = float(r.get("arrival_rate_per_s", 0.0))
        failed, reason = should_stop_sweep(r, max_error_rate=max_error_rate)
        if failed:
            if not hit_collapse:
                hit_collapse = True
                first_fail_n = n
                first_fail_rate = rate if is_poisson else None
                first_fail_reason = reason
            continue

        if hit_collapse:
            continue

        n_max = max(n_max, n)
        if is_poisson:
            rate_max = max(rate_max, rate)

        zero_err = _as_bool(r.get("zero_err_pass", False))
        sla_h5 = _as_bool(r.get("sla_high_5s_pass", False))
        sla_u15 = _as_bool(r.get("sla_user_15s_pass", False))
        sla_u30 = _as_bool(r.get("sla_user_30s_pass", False))

        if zero_err:
            n_max_zero_err = max(n_max_zero_err, n)
            if is_poisson:
                rate_max_zero_err = max(rate_max_zero_err, rate)
            if sla_h5:
                n_max_sla_high_5s = max(n_max_sla_high_5s, n)
                if is_poisson:
                    rate_max_sla_high_5s = max(rate_max_sla_high_5s, rate)
            if sla_u15:
                n_max_sla_user_15s = max(n_max_sla_user_15s, n)
                if is_poisson:
                    rate_max_sla_user_15s = max(rate_max_sla_user_15s, rate)
            if sla_u30:
                n_max_sla_user_30s = max(n_max_sla_user_30s, n)
                if is_poisson:
                    rate_max_sla_user_30s = max(rate_max_sla_user_30s, rate)

    return {
        "config_label": config_label,
        "sweep_kind": sweep_kind,
        "max_error_rate": max_error_rate,
        "points_evaluated": len(ordered),
        "n_max": n_max,
        "n_max_zero_err": n_max_zero_err,
        "n_max_sla_high_5s": n_max_sla_high_5s,
        "n_max_sla_user_15s": n_max_sla_user_15s,
        "n_max_sla_user_30s": n_max_sla_user_30s,
        "rate_max": round(rate_max, 4),
        "rate_max_zero_err": round(rate_max_zero_err, 4),
        "rate_max_sla_high_5s": round(rate_max_sla_high_5s, 4),
        "rate_max_sla_user_15s": round(rate_max_sla_user_15s, 4),
        "rate_max_sla_user_30s": round(rate_max_sla_user_30s, 4),
        "first_fail_n": first_fail_n,
        "first_fail_rate": first_fail_rate,
        "first_fail_reason": first_fail_reason,
    }


def compute_n_max_by_config(
    rows: Sequence[dict[str, Any]],
    max_error_rate: float = DEFAULT_MAX_ERROR_RATE,
) -> dict[str, dict[str, Any]]:
    """Group sweep rows by `config_label` and compute capacity summaries for each."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        lbl = str(row.get("config_label", ""))
        grouped.setdefault(lbl, []).append(row)
    return {
        lbl: compute_n_max_summary(cfg_rows, max_error_rate=max_error_rate)
        for lbl, cfg_rows in grouped.items()
    }


def read_elastic_stats_json(path: str | Path | None) -> dict[str, int]:
    """Read logical spill byte counters & slab release counts from `elastic_stats_*.json`."""
    zeros = {
        "spill_read_bytes": 0,
        "spill_write_bytes": 0,
        "reaped_slabs_released": 0,
        "slab_releases": 0,
    }
    if not path:
        return zeros
    p = Path(path)
    if not p.exists():
        return zeros
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return zeros
        spill = data.get("spill_stats")
        if not isinstance(spill, dict):
            spill = {}
        return {
            "spill_read_bytes": max(0, int(spill.get("spill_read_bytes", 0) or 0)),
            "spill_write_bytes": max(0, int(spill.get("spill_write_bytes", 0) or 0)),
            "reaped_slabs_released": max(0, int(data.get("reaped_slabs_released", 0) or 0)),
            "slab_releases": max(0, int(data.get("slab_releases", 0) or 0)),
        }
    except (OSError, ValueError, TypeError):
        return zeros


def build_sweep_points(
    *,
    n_list: str = "32,64,96,128,192,256",
    rate_list: str = "",
    n_agents: int = 192,
    arrival_rate: float = 0.0,
) -> list[tuple[int, float]]:
    """Build ordered `(n_agents, arrival_rate_per_s)` sweep points for closed-wave or Poisson runs."""
    if rate_list.strip():
        if n_agents <= 0:
            raise ValueError(f"n_agents must be > 0 for --rate-list sweeps, got {n_agents}")
        rates = [float(x.strip()) for x in rate_list.split(",") if x.strip()]
        if not rates or any(r <= 0.0 for r in rates):
            raise ValueError(f"--rate-list must contain positive floats, got {rate_list!r}")
        return [(int(n_agents), r) for r in rates]

    if arrival_rate < 0.0:
        raise ValueError(f"arrival_rate must be >= 0, got {arrival_rate}")
    ns = [int(x.strip()) for x in n_list.split(",") if x.strip()]
    if not ns or any(n <= 0 for n in ns):
        raise ValueError(f"--n-list must contain positive integers, got {n_list!r}")
    return [(n, float(arrival_rate)) for n in ns]


def _deterministic_agent_rng(seed: int, agent_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{agent_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _format_run_id(config_label: str, n_agents: int, arrival_rate_per_s: float) -> str:
    if arrival_rate_per_s > 0.0:
        rate_tag = f"{arrival_rate_per_s:.3g}".replace(".", "p")
        return f"{config_label}_r{rate_tag}_n{n_agents}"
    return f"{config_label}_n{n_agents}"


def _append_csv_row(out_path: Path, row: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_hdr = not out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(FIELDNAMES), extrasaction="ignore")
        if write_hdr:
            writer.writeheader()
        writer.writerow(row)


def _load_runtime_deps() -> dict[str, Any]:
    """Import real sandbox, messy fleet, telemetry, and CoPack runtime dependencies."""
    from benchmarks.density_stress import detect_block_device, get_block_rw_bytes, percentile
    from benchmarks.messy_real_world_stress import (
        _build_unique_repo_dossier,
        sample_messy_fleet,
        scrape_vllm_kv_metrics,
    )
    from benchmarks.real_agent_stress import (
        CoLocatedSandboxCoordinator,
        GpuTelemetrySampler,
        unix_json_rpc,
    )
    from benchmarks.vllm_bench import stream_vllm_completion
    from copack_agents.budget_shm import BudgetSHM
    from copack_agents.phase_shm import QOS_BATCH, QOS_HIGH, QOS_NORMAL, PhaseMapSHM
    from copack_agents.priority_proxy import (
        CacheSaltRegistry,
        PrioritySchedulerHelper,
        QueuePacingGate,
    )
    from copack_agents.rebalancer import (
        ElasticMemoryOrchestrator,
        SandboxPressure,
        scrape_vllm_metrics,
    )
    from copack_agents.vllm_phase_policy import (
        PHASE_ACTING,
        PHASE_CLOSED,
        PHASE_IDLE,
        PHASE_THINKING,
    )

    return {
        "detect_block_device": detect_block_device,
        "get_block_rw_bytes": get_block_rw_bytes,
        "percentile": percentile,
        "_build_unique_repo_dossier": _build_unique_repo_dossier,
        "sample_messy_fleet": sample_messy_fleet,
        "scrape_vllm_kv_metrics": scrape_vllm_kv_metrics,
        "CoLocatedSandboxCoordinator": CoLocatedSandboxCoordinator,
        "GpuTelemetrySampler": GpuTelemetrySampler,
        "unix_json_rpc": unix_json_rpc,
        "stream_vllm_completion": stream_vllm_completion,
        "BudgetSHM": BudgetSHM,
        "PhaseMapSHM": PhaseMapSHM,
        "QOS_HIGH": QOS_HIGH,
        "QOS_NORMAL": QOS_NORMAL,
        "QOS_BATCH": QOS_BATCH,
        "CacheSaltRegistry": CacheSaltRegistry,
        "PrioritySchedulerHelper": PrioritySchedulerHelper,
        "QueuePacingGate": QueuePacingGate,
        "ElasticMemoryOrchestrator": ElasticMemoryOrchestrator,
        "SandboxPressure": SandboxPressure,
        "scrape_vllm_metrics": scrape_vllm_metrics,
        "PHASE_ACTING": PHASE_ACTING,
        "PHASE_CLOSED": PHASE_CLOSED,
        "PHASE_IDLE": PHASE_IDLE,
        "PHASE_THINKING": PHASE_THINKING,
    }


def _sample_fleet_compat(
    sample_fn: Any,
    total_n: int,
    num_repos: int,
    seed: int,
    arrival_rate_per_s: float,
) -> list[Any]:
    sig = inspect.signature(sample_fn)
    if "arrival_rate_per_s" in sig.parameters:
        return list(
            sample_fn(
                total_n=total_n,
                num_repos=num_repos,
                seed=seed,
                arrival_rate_per_s=arrival_rate_per_s,
            )
        )
    profiles = list(sample_fn(total_n=total_n, num_repos=num_repos, seed=seed))
    if arrival_rate_per_s > 0.0:
        rng = random.Random(seed + 7919)
        t_acc = 0.0
        rewritten = []
        for prof in profiles:
            t_acc += rng.expovariate(arrival_rate_per_s)
            rewritten.append(replace(prof, arrival_delay_s=round(t_acc, 2)))
        return rewritten
    return profiles


def run_density_point(
    *,
    config_label: str,
    n_agents: int,
    mode: str,
    base_url: str,
    model: str,
    repos: list[Path],
    work_dir: Path,
    nvme_mount: str,
    host_pool_gb: float,
    sandbox_ram_mb: int,
    e2e_deadline_s: float = DEFAULT_E2E_DEADLINE_S,
    seed: int = 42,
    arrival_rate_per_s: float = 0.0,
    salt_scope: str = "agent",
    use_priority: bool = False,
    pacing_max_inflight: int = 0,
    pacing_auto_engage: bool = False,
    pacing_use_engine_metrics: bool = False,
    pacing_high_qos_reserve: int = 12,
    pacing_batch_max_wait_s: float = 25.0,
    pacing_cold_max_wait_s: float = 15.0,
    high_qos_frac: float = 0.10,
    batch_qos_frac: float = 0.20,
    elastic_total_ram_mb: int = 0,
    elastic_kv_pinned_mb: int = 4096,
    elastic_min_sb_mb: int = 6144,
    elastic_slab_mb: int = 256,
    elastic_max_step_slabs: int = 8,
    fadvise_enabled: bool = False,
    phase_shm_path: str = "/dev/shm/coloc_phase_table.shm",
    budget_shm_path: str = "/dev/shm/copack_budget.shm",
    elastic_stats_json: str | Path | None = None,
    elastic_trace_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one matched zero-confounder `(config_label, n_agents, arrival_rate)` point."""
    deps = _load_runtime_deps()
    detect_block_device = deps["detect_block_device"]
    get_block_rw_bytes = deps["get_block_rw_bytes"]
    percentile = deps["percentile"]
    _build_unique_repo_dossier = deps["_build_unique_repo_dossier"]
    sample_messy_fleet = deps["sample_messy_fleet"]
    scrape_vllm_kv_metrics = deps["scrape_vllm_kv_metrics"]
    CoLocatedSandboxCoordinator = deps["CoLocatedSandboxCoordinator"]
    GpuTelemetrySampler = deps["GpuTelemetrySampler"]
    unix_json_rpc = deps["unix_json_rpc"]
    stream_vllm_completion = deps["stream_vllm_completion"]
    BudgetSHM = deps["BudgetSHM"]
    PhaseMapSHM = deps["PhaseMapSHM"]
    QOS_HIGH = deps["QOS_HIGH"]
    QOS_NORMAL = deps["QOS_NORMAL"]
    QOS_BATCH = deps["QOS_BATCH"]
    CacheSaltRegistry = deps["CacheSaltRegistry"]
    PrioritySchedulerHelper = deps["PrioritySchedulerHelper"]
    QueuePacingGate = deps["QueuePacingGate"]
    ElasticMemoryOrchestrator = deps["ElasticMemoryOrchestrator"]
    SandboxPressure = deps["SandboxPressure"]
    scrape_vllm_metrics = deps["scrape_vllm_metrics"]
    PHASE_ACTING = deps["PHASE_ACTING"]
    PHASE_CLOSED = deps["PHASE_CLOSED"]
    PHASE_IDLE = deps["PHASE_IDLE"]
    PHASE_THINKING = deps["PHASE_THINKING"]

    profiles = _sample_fleet_compat(
        sample_messy_fleet,
        total_n=n_agents,
        num_repos=len(repos),
        seed=seed,
        arrival_rate_per_s=arrival_rate_per_s,
    )

    # Identical deterministic QoS class split across all configurations
    qos_rng = random.Random(seed + 1009)
    agent_qos: dict[str, str] = {}
    for prof in profiles:
        u = qos_rng.random()
        if high_qos_frac > 0.0 and u < high_qos_frac:
            agent_qos[prof.agent_id] = QOS_HIGH
        elif batch_qos_frac > 0.0 and u >= (1.0 - batch_qos_frac):
            agent_qos[prof.agent_id] = QOS_BATCH
        else:
            agent_qos[prof.agent_id] = QOS_NORMAL

    daemon_script = Path(__file__).resolve().parents[1] / "vllm" / "real_coding_sandbox_daemon.py"
    python_bin = sys.executable
    pytest_bin = str(Path(sys.executable).parent / "pytest")
    if not Path(pytest_bin).exists():
        pytest_bin = shutil.which("pytest") or "pytest"

    is_copack_mode = mode in ("coloc_v23", "coloc_v24")
    pacing_enabled = pacing_max_inflight > 0
    elastic_enabled = elastic_total_ram_mb > 0 and bool(budget_shm_path)

    phase_shm: Any | None = None
    if is_copack_mode:
        phase_shm = PhaseMapSHM(phase_shm_path, create=True, mode=0o644)
        phase_shm.reset()

    run_tag = _format_run_id(config_label, n_agents, arrival_rate_per_s)
    run_work_dir = work_dir / f"ds_{run_tag}"
    cg_name = f"ds_{run_tag}_{int(time.time())}"
    coord = CoLocatedSandboxCoordinator(
        mode=mode,
        cgroup_name=cg_name,
        sandbox_ram_mb=sandbox_ram_mb,
        work_dir=run_work_dir,
        daemon_script=daemon_script,
        python_bin=python_bin,
        pytest_bin=pytest_bin,
        io_gate_path="",
    )

    pri_init_params = inspect.signature(PrioritySchedulerHelper).parameters
    pri_init_kwargs: dict[str, Any] = {
        "phase_map_path": None,
        "phase_shm": phase_shm,
        "priority_enabled": use_priority,
    }
    if "batch_promotion_wait_s" in pri_init_params:
        pri_init_kwargs["batch_promotion_wait_s"] = pacing_batch_max_wait_s
    pri_helper = PrioritySchedulerHelper(**pri_init_kwargs)
    pacing_gate: Any | None = (
        QueuePacingGate(
            max_inflight=pacing_max_inflight,
            high_qos_reserve=pacing_high_qos_reserve,
            warm_kv_first=True,
            adaptive=True,
            batch_max_wait_s=pacing_batch_max_wait_s,
            cold_max_wait_s=pacing_cold_max_wait_s,
            auto_engage=pacing_auto_engage,
        )
        if pacing_enabled
        else None
    )
    salt_reg = CacheSaltRegistry()

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as reg_pool:
        reg_futs = [
            reg_pool.submit(coord.register, p.agent_id, repos[p.repo_idx], p.target_rss_mb)
            for p in profiles
        ]
        for fut in reg_futs:
            fut.result()

    coord.start()

    budget_shm: Any | None = None
    elastic_orch: Any | None = None
    if elastic_enabled:
        mb = 1024 * 1024
        budget_shm = BudgetSHM(budget_shm_path, create=True, mode=0o660)

        def _sb_pressure() -> Any:
            p = coord.pressure_snapshot()
            return SandboxPressure(
                memory_current_bytes=int(p["memory_current_bytes"]),
                memory_max_bytes=int(p["memory_max_bytes"]),
                inflight_bytes=int(p["inflight_bytes"]),
                psi_some_avg10=float(p["psi_some_avg10"]),
                psi_full_avg10=float(p.get("psi_full_avg10", 0.0)),
                waiting_admitters=int(p["waiting_admitters"]),
                live_count=int(p["live_count"]),
                freezes_total=int(p["freezes_total"]),
                wake_p50_ms=float(p.get("wake_p50_ms", 0.0)),
                avg_sandbox_bytes=int(p.get("avg_sandbox_bytes", 0)) or None,
            )

        elastic_orch = ElasticMemoryOrchestrator(
            total_budget_bytes=elastic_total_ram_mb * mb,
            kv_pinned_bytes=elastic_kv_pinned_mb * mb,
            initial_sandbox_bytes=sandbox_ram_mb * mb,
            min_sandbox_bytes=elastic_min_sb_mb * mb,
            min_kv_elastic_bytes=0,
            slab_size_bytes=elastic_slab_mb * mb,
            step_slabs=1,
            max_step_slabs=max(1, elastic_max_step_slabs),
            min_interval_s=2.0,
            shrink_ack_timeout_s=2.0,
            budget_shm=budget_shm,
            cgroup=coord.cgroup,
            pre_shrink_hook=coord.prepare_shrink_to,
            post_resize_hook=coord.apply_memory_cap,
            sandbox_pressure_fn=_sb_pressure,
            vllm_base_url=base_url,
            pacing_gate=(
                pacing_gate
                if (pacing_gate is not None and ((not pacing_auto_engage) or pacing_use_engine_metrics))
                else None
            ),
        )
        elastic_orch.start(poll_interval_s=0.5)

    block_dev = detect_block_device(nvme_mount)
    r0, w0 = get_block_rw_bytes(block_dev)
    kv0 = scrape_vllm_kv_metrics(base_url)
    es0 = read_elastic_stats_json(elastic_stats_json)
    gpu_sampler = GpuTelemetrySampler(interval_s=0.5)
    gpu_sampler.start()
    t_run0 = time.monotonic()

    lock = threading.Lock()
    all_user_ttfts: list[float] = []
    all_engine_ttfts: list[float] = []
    all_gate_waits: list[float] = []
    qos_user_ttfts: dict[str, list[float]] = {QOS_HIGH: [], QOS_NORMAL: [], QOS_BATCH: []}
    total_gen_toks = 0
    verified_ok = 0
    deadline_timeouts = 0
    errors = 0

    tuner_stop = threading.Event()

    def _tuner_loop() -> None:
        while not tuner_stop.is_set():
            tuner_stop.wait(0.5)
            if tuner_stop.is_set():
                break
            m = scrape_vllm_metrics(base_url, timeout_s=1.0)
            # Feed identical adaptive engine pressure to QueuePacingGate when enabled
            # (skipped in default auto_engage mode so pacing runs 100% engine-agnostically from HTTP streams)
            if (
                pacing_gate is not None
                and elastic_orch is None
                and ((not pacing_auto_engage) or pacing_use_engine_metrics)
            ):
                pacing_gate.observe_engine_pressure(
                    waiting_reqs=m.requests_waiting,
                    kv_usage_pct=m.kv_usage_pct,
                    kv_usage_is_ratio=False,
                    running_reqs=m.requests_running,
                    preemptions_total=m.preemptions_total,
                )
            if phase_shm is not None:
                gu = gpu_sampler.recent_gpu_util_avg(window=6)
                phase_shm.update_meta(
                    queue_wait_ewma_s=pri_helper._queue_wait_ewma_s,
                    tool_dur_ewma_s=pri_helper._tool_dur_ewma_s,
                    priority_enabled=use_priority,
                    active_set_cap=n_agents,
                    gpu_util_pct=gu,
                )

    tuner_thread = threading.Thread(target=_tuner_loop, daemon=True)
    tuner_thread.start()

    # Check optional PrioritySchedulerHelper kwargs across merged branches cleanly
    _set_phase_params = inspect.signature(pri_helper.set_agent_phase).parameters
    _compute_pri_params = inspect.signature(pri_helper.compute_priority).parameters
    _observe_ttft_params = inspect.signature(pri_helper.observe_ttft).parameters

    def _set_phase(aid: str, phase: str, **kwargs: Any) -> None:
        filtered = {k: v for k, v in kwargs.items() if k in _set_phase_params}
        pri_helper.set_agent_phase(aid, phase, **filtered)

    def _compute_pri(aid: str, est_toks: int, **kwargs: Any) -> int | None:
        if not use_priority:
            return None
        filtered = {k: v for k, v in kwargs.items() if k in _compute_pri_params}
        return pri_helper.compute_priority(aid, est_toks, **filtered)

    def _observe_ttft(aid: str, ttft_s: float, prompt_tokens: int) -> None:
        if "prompt_tokens" in _observe_ttft_params:
            pri_helper.observe_ttft(aid, ttft_s, prompt_tokens=prompt_tokens)
        else:
            pri_helper.observe_ttft(aid, ttft_s)

    def _run_agent(prof: Any) -> None:
        nonlocal total_gen_toks, verified_ok
        aid = prof.agent_id
        qos = agent_qos.get(aid, QOS_NORMAL)
        repo_path = repos[prof.repo_idx]
        agent_rng = _deterministic_agent_rng(seed, aid)
        salt = salt_reg.derive_scoped(aid, repo_name=repo_path.name, scope=salt_scope)

        if prof.arrival_delay_s > 0.0:
            time.sleep(prof.arrival_delay_s)

        history = _build_unique_repo_dossier(repo_path, aid, prof.init_context_chars, agent_rng)

        def _do_tool_turn(t: int) -> str:
            _set_phase(
                aid,
                PHASE_ACTING,
                est_prefill_toks=max(512, prof.delta_chars_per_turn // 4),
                expected_tool_s=None,
                qos_class=qos,
            )
            slot, _ = coord.acquire_hot(aid, timeout_s=None)
            t_tool0 = time.monotonic()
            try:
                if t == 0:
                    an = unix_json_rpc(
                        slot.sock_path,
                        {"op": "ANALYZE", "query": "", "max_chars": prof.delta_chars_per_turn},
                    )
                    if not an.get("ok"):
                        raise RuntimeError(f"ANALYZE failed: {an}")
                    tool_text = an["context_text"]
                else:
                    coord.acquire_tool_burst_lease()
                    try:
                        pt = unix_json_rpc(slot.sock_path, {"op": "PATCH_AND_TEST", "turn_idx": t})
                        if not pt.get("ok"):
                            raise RuntimeError(f"PATCH_AND_TEST failed: {pt}")
                        tool_text = (
                            f"PYTEST_RC={pt['pytest_rc']}\n"
                            f"GIT_STATUS:\n{pt['git_status']}\n"
                            f"PYTEST_OUT:\n{pt['pytest_out']}\n"
                        )
                        if prof.extra_pytest_passes > 1:
                            an2 = unix_json_rpc(
                                slot.sock_path,
                                {"op": "ANALYZE", "query": f"t{t}", "max_chars": prof.delta_chars_per_turn},
                            )
                            if an2.get("ok"):
                                tool_text += "\n" + an2["context_text"][: prof.delta_chars_per_turn]
                    finally:
                        coord.release_tool_burst_lease()
            finally:
                coord.release(aid, PHASE_THINKING)
            tool_ms = (time.monotonic() - t_tool0) * 1000.0
            pri_helper.observe_tool_duration(aid, tool_ms / 1000.0)
            return tool_text

        def _do_llm_turn(t: int, tool_text: str) -> UnifiedRequestResult:
            nonlocal history, total_gen_toks
            turn_addition = (
                f"\n# --- AGENT={aid} TURN={t}/{prof.turns} ({prof.tier}) ---\n"
                f"{tool_text[: prof.delta_chars_per_turn]}\n# Analysis & next patch:\n"
            )
            if len(history) + len(turn_addition) <= prof.max_prompt_chars:
                history += turn_addition
            else:
                room = max(512, prof.max_prompt_chars - len(history))
                if room > 600:
                    history += turn_addition[:room]

            est_new_toks = max(256, (len(history) if t == 0 else len(turn_addition)) // 4)
            t_think0 = time.monotonic()
            _set_phase(aid, PHASE_THINKING, est_prefill_toks=est_new_toks, qos_class=qos)
            base_pri = _compute_pri(
                aid,
                est_new_toks,
                warm_in_cpu_kv=(t > 0),
                now_ts=t_think0,
                qos_class=qos,
            )
            eff_pri_holder: list[int | None] = [base_pri]

            def _on_admitted(gate_wait_s: float) -> None:
                if use_priority:
                    eff_pri_holder[0] = _compute_pri(
                        aid,
                        est_new_toks,
                        warm_in_cpu_kv=(t > 0),
                        wait_elapsed_s=gate_wait_s,
                        now_ts=t_think0,
                        qos_class=qos,
                    )

            def _backend_call(remaining_s: float) -> tuple[float, float, int]:
                return stream_vllm_completion(
                    base_url=base_url,
                    model=model,
                    prompt=history,
                    max_tokens=prof.max_output_tokens,
                    priority=eff_pri_holder[0],
                    cache_salt=salt,
                    agent_id=aid,
                    io_gate=None,
                    timeout_s=remaining_s,
                )

            try:
                req_res = execute_with_unified_e2e_deadline(
                    e2e_deadline_s=e2e_deadline_s,
                    call_backend=_backend_call,
                    pacing_gate=pacing_gate,
                    agent_id=aid,
                    qos_class=qos,
                    warm_in_cpu_kv=(t > 0),
                    priority=base_pri if base_pri is not None else 0,
                    min_remaining_s=DEFAULT_MIN_REMAINING_S,
                    on_gate_admitted=_on_admitted,
                )
            except TimeoutError:
                if pacing_gate is not None and pacing_auto_engage:
                    pacing_gate.observe_timeout("e2e_deadline_timeout")
                raise

            _observe_ttft(aid, req_res.engine_ttft_ms / 1000.0, prompt_tokens=est_new_toks)
            if pacing_gate is not None and pacing_auto_engage:
                pacing_gate.observe_latency_ms(
                    req_res.engine_ttft_ms,
                    est_new_tokens=est_new_toks,
                    total_turn_s=req_res.total_e2e_ms / 1000.0,
                )
            with lock:
                all_user_ttfts.append(req_res.user_ttft_ms)
                all_engine_ttfts.append(req_res.engine_ttft_ms)
                all_gate_waits.append(req_res.gate_wait_ms)
                qos_user_ttfts[qos].append(req_res.user_ttft_ms)
                total_gen_toks += req_res.gen_toks
            return req_res

        def _do_idle_pause(_t: int) -> None:
            if prof.idle_pause_s > 0.0:
                _set_phase(aid, PHASE_IDLE, qos_class=qos)
                with coord._lock:
                    coord._slots[aid].phase = PHASE_IDLE
                time.sleep(prof.idle_pause_s)

        def _do_final_verify() -> None:
            nonlocal verified_ok
            slot, _ = coord.acquire_hot(aid, timeout_s=None)
            try:
                vr = unix_json_rpc(
                    slot.sock_path,
                    {"op": "VERIFY", "agent_id": aid, "expected_turns": prof.turns - 1},
                )
                if not vr.get("ok"):
                    raise RuntimeError(f"VERIFY failed: {vr}")
            finally:
                coord.release(aid, PHASE_CLOSED)
            with lock:
                verified_ok += 1

        def _cleanup_agent() -> None:
            try:
                coord.destroy_agent(aid)
            finally:
                _set_phase(aid, PHASE_CLOSED, qos_class=qos)

        run_agent_turns_with_post_verify(
            num_turns=prof.turns,
            run_tool_turn=_do_tool_turn,
            run_llm_turn=_do_llm_turn,
            run_idle_pause=_do_idle_pause,
            run_final_verify=_do_final_verify,
            cleanup=_cleanup_agent,
        )

    try:
        logged_non_timeout_errs = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, n_agents)) as pool:
            futs = [pool.submit(_run_agent, p) for p in profiles]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    fut.result()
                except Exception as exc:
                    with lock:
                        errors += 1
                        if is_deadline_timeout(exc):
                            deadline_timeouts += 1
                        elif logged_non_timeout_errs < 3:
                            logged_non_timeout_errs += 1
                            print(
                                f"[density-sweep] agent error ({config_label} N={n_agents}): {exc!r}",
                                flush=True,
                            )

        elapsed_s = time.monotonic() - t_run0
        tuner_stop.set()
        tuner_thread.join(timeout=2.0)

        if elastic_orch is not None:
            elastic_orch.stop()
            if elastic_trace_csv:
                elastic_orch.export_trace_csv(elastic_trace_csv)

        # Allow one background CLOSED-reap flush cycle before reading elastic_stats JSON
        if elastic_stats_json and Path(elastic_stats_json).exists():
            time.sleep(0.75)

        gpu_stats = gpu_sampler.stop_and_summarize()
        cg = coord.cgroup.snapshot()
        r1, w1 = get_block_rw_bytes(block_dev)
        kv1 = scrape_vllm_kv_metrics(base_url)
        es1 = read_elastic_stats_json(elastic_stats_json)

        user_p50 = round(percentile(all_user_ttfts, 50), 1)
        user_p95 = round(percentile(all_user_ttfts, 95), 1)
        user_max = round(max(all_user_ttfts) if all_user_ttfts else 0.0, 1)
        eng_p50 = round(percentile(all_engine_ttfts, 50), 1)
        eng_p95 = round(percentile(all_engine_ttfts, 95), 1)
        gate_p50 = round(percentile(all_gate_waits, 50), 1)
        gate_p95 = round(percentile(all_gate_waits, 95), 1)
        high_p50 = round(percentile(qos_user_ttfts[QOS_HIGH], 50), 1)
        high_p95 = round(percentile(qos_user_ttfts[QOS_HIGH], 95), 1)
        normal_p95 = round(percentile(qos_user_ttfts[QOS_NORMAL], 95), 1)
        batch_p95 = round(percentile(qos_user_ttfts[QOS_BATCH], 95), 1)

        slo_flags = compute_slo_flags(
            high_user_p95_ms=high_p95,
            user_ttft_p95_ms=user_p95,
            errors=errors,
            deadline_timeouts=deadline_timeouts,
            oom_kills=cg.oom_kill_events,
            has_user_samples=bool(all_user_ttfts),
            has_high_samples=bool(qos_user_ttfts[QOS_HIGH]),
        )

        row: dict[str, Any] = {
            "config_label": config_label,
            "n_agents": n_agents,
            "arrival_rate_per_s": round(float(arrival_rate_per_s), 4),
            "seed": seed,
            "host_pool_gb": round(float(host_pool_gb), 2),
            "e2e_deadline_s": round(float(e2e_deadline_s), 2),
            "pacing_enabled": pacing_enabled,
            "elastic_enabled": elastic_enabled,
            "fadvise_enabled": bool(fadvise_enabled),
            "verified_agents": verified_ok,
            "deadline_timeouts": deadline_timeouts,
            "oom_kills": cg.oom_kill_events,
            "errors": errors,
            "makespan_s": round(elapsed_s, 2),
            "gen_toks_per_s": round(total_gen_toks / max(0.1, elapsed_s), 1),
            "user_ttft_p50_ms": user_p50,
            "user_ttft_p95_ms": user_p95,
            "user_ttft_max_ms": user_max,
            "engine_ttft_p50_ms": eng_p50,
            "engine_ttft_p95_ms": eng_p95,
            "gate_wait_p50_ms": gate_p50,
            "gate_wait_p95_ms": gate_p95,
            "high_user_p50_ms": high_p50,
            "high_user_p95_ms": high_p95,
            "normal_user_p95_ms": normal_p95,
            "batch_user_p95_ms": batch_p95,
            "nvme_read_gb": round(max(0, r1 - r0) / GIB, 3),
            "nvme_write_gb": round(max(0, w1 - w0) / GIB, 3),
            "logical_spill_read_gb": round(max(0, es1["spill_read_bytes"] - es0["spill_read_bytes"]) / GIB, 3),
            "logical_spill_write_gb": round(max(0, es1["spill_write_bytes"] - es0["spill_write_bytes"]) / GIB, 3),
            "tier2_dram_read_gb": round(
                max(0.0, kv1.get("tier2_dram_read_bytes", 0.0) - kv0.get("tier2_dram_read_bytes", 0.0)) / GIB,
                3,
            ),
            "tier3_fs_read_gb": round(
                max(0.0, kv1.get("tier3_fs_read_bytes", 0.0) - kv0.get("tier3_fs_read_bytes", 0.0)) / GIB,
                3,
            ),
            "freezes": coord.freezes,
            "restores": coord.restores,
            "shifts_to_kv": elastic_orch.shifts_to_kv if elastic_orch is not None else 0,
            "shifts_to_sb": elastic_orch.shifts_to_sandbox if elastic_orch is not None else 0,
            "reaped_slabs_released": max(0, es1["reaped_slabs_released"] - es0["reaped_slabs_released"]),
            "slab_releases": max(0, es1["slab_releases"] - es0["slab_releases"]),
            "gpu_util_avg_pct": round(float(gpu_stats.get("gpu_util_avg_pct", 0.0)), 1),
            **slo_flags,
        }
        if pacing_gate is not None:
            pstats = pacing_gate.stats()
            point_tag = f"{config_label}_n{n_agents}_r{arrival_rate_per_s:g}"
            print(
                f"[density-sweep] pacing_gate({point_tag}): "
                f"auto_engage={pstats['auto_engage']} engaged={pstats['engaged']} "
                f"eff_max={pstats['effective_max_inflight']} c_sat={pstats['discovered_c_sat']} "
                f"wm={pstats['healthy_inflight_watermark']} bypass={pstats['bypass_admissions']} "
                f"engages={pstats['engage_transitions']} disengages={pstats['disengage_transitions']} "
                f"reason={pstats['last_engage_reason']!r}",
                flush=True,
            )
            if elastic_stats_json is not None:
                try:
                    p_dir = Path(elastic_stats_json).parent
                    p_dir.mkdir(parents=True, exist_ok=True)
                    (p_dir / f"pacing_{point_tag}.json").write_text(
                        json.dumps(pstats, indent=2), encoding="utf-8"
                    )
                except OSError:
                    pass
        return row
    finally:
        tuner_stop.set()
        tuner_thread.join(timeout=2.0)
        if elastic_orch is not None:
            elastic_orch.stop()
        if budget_shm is not None:
            budget_shm.close()
        gpu_sampler.stop_and_summarize()
        coord.stop()
        if phase_shm is not None:
            phase_shm.close()
        shutil.rmtree(run_work_dir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Zero-Confounder Active-Agent Density & Arrival-Rate Sweep Harness (DGX Spark)"
    )
    ap.add_argument("--config-label", required=True, help="Condition name (e.g. stock_vllm, copack_v2_elastic)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--mode", choices=("delta_lru_fcfs", "coloc_v24"), default="delta_lru_fcfs")
    ap.add_argument("--host-pool-gb", type=float, default=32.0, help="Matched total host RAM pool in GiB")
    ap.add_argument("--sandbox-ram-mb", type=int, default=16384)
    ap.add_argument(
        "--e2e-deadline-s",
        type=float,
        default=DEFAULT_E2E_DEADLINE_S,
        help="Strict unified end-to-end request deadline (gate_wait + engine_ttft + decode <= deadline)",
    )
    ap.add_argument("--n-list", default="32,64,96,128,192,256", help="Ascending closed-wave fleet sizes")
    ap.add_argument(
        "--rate-list",
        default="",
        help="Ascending open-loop Poisson arrival rates in agents/s (e.g. 0.5,1.0,1.5,2.0)",
    )
    ap.add_argument("--n-agents", type=int, default=192, help="Fixed fleet size N for --rate-list Poisson sweeps")
    ap.add_argument("--arrival-rate", type=float, default=0.0, help="Single arrival rate for --n-list sweeps")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--salt-scope", choices=("agent", "repo"), default="agent")
    ap.add_argument("--priority", action="store_true")
    ap.add_argument("--pacing-max-inflight", type=int, default=0)
    ap.add_argument(
        "--pacing-auto-engage",
        action="store_true",
        help="Start in 0-gate bypass and self-engage pacing only on observed degradation (engine-agnostic by default)",
    )
    ap.add_argument(
        "--pacing-use-engine-metrics",
        action="store_true",
        help="Also feed backend /metrics queue/KV/preemption fast-path into auto-engage pacing gate",
    )
    ap.add_argument("--pacing-high-qos-reserve", type=int, default=12)
    ap.add_argument("--pacing-batch-max-wait-s", type=float, default=25.0)
    ap.add_argument("--pacing-cold-max-wait-s", type=float, default=15.0)
    ap.add_argument("--high-qos-frac", type=float, default=0.10)
    ap.add_argument("--batch-qos-frac", type=float, default=0.20)
    ap.add_argument("--elastic-total-ram-mb", type=int, default=0)
    ap.add_argument("--elastic-kv-pinned-mb", type=int, default=4096)
    ap.add_argument("--elastic-min-sb-mb", type=int, default=6144)
    ap.add_argument("--elastic-slab-mb", type=int, default=256)
    ap.add_argument("--elastic-max-step-slabs", type=int, default=8)
    ap.add_argument("--fadvise-enabled", action="store_true")
    ap.add_argument("--phase-shm", default="/dev/shm/coloc_phase_table.shm")
    ap.add_argument("--budget-shm", default="/dev/shm/copack_budget.shm")
    ap.add_argument("--repos-dir", default="/workspace/repos")
    ap.add_argument("--work-dir", default="/workspace/coloc_density_sweep")
    ap.add_argument("--nvme-mount", default="/workspace")
    ap.add_argument("--stats-dir", default="", help="Directory containing elastic_stats_<run_id>.json")
    ap.add_argument("--elastic-stats-json", default="", help="Explicit elastic_stats JSON path")
    ap.add_argument("--elastic-trace-dir", default="", help="Directory to save per-point elastic trace CSVs")
    ap.add_argument(
        "--vllm-start-cmd",
        default="",
        help="Optional command template run before each point for fresh cold-start vLLM ({run_id}, {stats_dir}, {n}, {rate})",
    )
    ap.add_argument("--stop-on-fail", action="store_true", help="Stop ascending sweep on OOM or error_rate > --max-error-rate")
    ap.add_argument("--max-error-rate", type=float, default=DEFAULT_MAX_ERROR_RATE)
    ap.add_argument("--out-csv", default="/workspace/results/density_sweep/density_sweep.csv")
    ap.add_argument("--summary-json", default="", help="Optional path to write N_max/rate_max summary JSON")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    points = build_sweep_points(
        n_list=args.n_list,
        rate_list=args.rate_list,
        n_agents=args.n_agents,
        arrival_rate=args.arrival_rate,
    )

    repos_root = Path(args.repos_dir)
    repos = sorted([p for p in repos_root.iterdir() if p.is_dir() and not p.name.startswith(".")])
    if not repos:
        raise SystemExit(f"No cloned OSS repos found in {repos_root}")

    out_csv = Path(args.out_csv)
    rows: list[dict[str, Any]] = []

    for n_agents, rate in points:
        run_id = _format_run_id(args.config_label, n_agents, rate)
        stats_json_path: str = args.elastic_stats_json
        if not stats_json_path and args.stats_dir:
            stats_json_path = str(Path(args.stats_dir) / f"elastic_stats_{run_id}.json")
        trace_csv_path = ""
        if args.elastic_trace_dir and args.elastic_total_ram_mb > 0:
            trace_csv_path = str(Path(args.elastic_trace_dir) / f"trace_{run_id}.csv")

        if args.vllm_start_cmd:
            formatted = args.vllm_start_cmd.format(
                run_id=run_id,
                stats_dir=args.stats_dir or "/workspace/results/density_sweep/stats",
                n=n_agents,
                rate=rate,
            )
            cmd_argv = shlex.split(formatted)
            print(f"[density-sweep] Cold-starting vLLM for {run_id}: {' '.join(cmd_argv)}", flush=True)
            subprocess.run(cmd_argv, check=True)

        print(
            f"\n=== DENSITY SWEEP: config={args.config_label} N={n_agents} rate={rate}/s "
            f"deadline={args.e2e_deadline_s}s pool={args.host_pool_gb}G ===",
            flush=True,
        )
        row = run_density_point(
            config_label=args.config_label,
            n_agents=n_agents,
            mode=args.mode,
            base_url=args.base_url,
            model=args.model,
            repos=repos,
            work_dir=Path(args.work_dir),
            nvme_mount=args.nvme_mount,
            host_pool_gb=args.host_pool_gb,
            sandbox_ram_mb=args.sandbox_ram_mb,
            e2e_deadline_s=args.e2e_deadline_s,
            seed=args.seed,
            arrival_rate_per_s=rate,
            salt_scope=args.salt_scope,
            use_priority=args.priority,
            pacing_max_inflight=args.pacing_max_inflight,
            pacing_auto_engage=args.pacing_auto_engage,
            pacing_use_engine_metrics=args.pacing_use_engine_metrics,
            pacing_high_qos_reserve=args.pacing_high_qos_reserve,
            pacing_batch_max_wait_s=args.pacing_batch_max_wait_s,
            pacing_cold_max_wait_s=args.pacing_cold_max_wait_s,
            high_qos_frac=args.high_qos_frac,
            batch_qos_frac=args.batch_qos_frac,
            elastic_total_ram_mb=args.elastic_total_ram_mb,
            elastic_kv_pinned_mb=args.elastic_kv_pinned_mb,
            elastic_min_sb_mb=args.elastic_min_sb_mb,
            elastic_slab_mb=args.elastic_slab_mb,
            elastic_max_step_slabs=args.elastic_max_step_slabs,
            fadvise_enabled=args.fadvise_enabled,
            phase_shm_path=args.phase_shm,
            budget_shm_path=args.budget_shm,
            elastic_stats_json=stats_json_path,
            elastic_trace_csv=trace_csv_path,
        )
        rows.append(row)
        _append_csv_row(out_csv, row)
        print(json.dumps(row, indent=2), flush=True)

        if args.stop_on_fail:
            failed, reason = should_stop_sweep(row, max_error_rate=args.max_error_rate)
            if failed:
                print(
                    f"[density-sweep] Stopping ascending sweep for {args.config_label} at "
                    f"N={n_agents} rate={rate}/s ({reason})",
                    flush=True,
                )
                break

    summary = compute_n_max_summary(rows, max_error_rate=args.max_error_rate)
    print(f"\n=== CAPACITY SUMMARY ({args.config_label}) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    if args.summary_json:
        sp = Path(args.summary_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        existing: dict[str, Any] = {}
        if sp.exists():
            try:
                loaded = json.loads(sp.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, ValueError):
                existing = {}
        key = f"{args.config_label}:{summary['sweep_kind']}"
        existing[key] = summary
        sp.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
