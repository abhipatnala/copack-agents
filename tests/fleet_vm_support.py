"""Helpers for the tests of the fleet runtime's sandbox modes.

One small fleet file, and one replay of it by the fleet harness with the mock
VM runtime. The harness's loop and its calls on the coordinator are its own.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import benchmarks.messy_real_world_stress as messy

from test_harness_fc_support import (
    CallLog,
    StubLLM,
    env,
    fake_host_env,
    fake_pytest,
    make_repos,
    patched,
    recording_coordinator,
    recording_rpc,
)

SMALL_CAP_MB = 384  # room for two sandboxes of 140 MiB below the admission cap


def small_fleet(
    n: int,
    calls: int = 2,
    seed: int = 7,
    gap_ms: float = 20.0,
    llm_ms: float = 5.0,
    arrival_step_ms: float = 4.0,
    rss_mb: float = 140.0,
) -> dict[str, Any]:
    """A fleet file of `n` agents with `calls` calls each, a tool before every call."""
    agents = []
    for i in range(n):
        prev = 0
        agent_calls = []
        for k in range(calls):
            tokens = 64 + 16 * k
            agent_calls.append({
                "initiator": "user" if k == 0 else "agent",
                "gap_ms": 0.0 if k == 0 else gap_ms,
                "tool": {"op": "analyze" if k == 0 else "patch_and_test", "ms": None, "n_calls": 1},
                "gap_after_tool_ms": 0.0,
                "prompt_tokens": tokens, "cached_tokens": prev, "output_tokens": 8,
                "llm_ms": llm_ms,
            })
            prev = tokens
        agents.append({
            "agent_id": f"dev_{i:04d}", "numeric_id": i + 1, "tier": "simple", "session_ref": "",
            "prompt_content": "filler", "repo_idx": i, "target_rss_mb": rss_mb,
            "arrival_ms": arrival_step_ms * i, "calls": agent_calls,
            "end": {"tool": None, "gap_ms": 0.0},
        })
    return {
        "schema": "copack-fleet/1", "workload_id": f"vm-n{n}-s{seed}", "seed": seed,
        "source": {"kind": "synthetic", "name": "small_fleet", "licence": "none"},
        "scaling": {"max_context_tokens": 4096, "chars_per_token": 4.0, "prompt_rule": "none",
                    "idle_compression": 1.0, "capped_calls": 0, "cached_clamped_calls": 0},
        "agents": agents,
    }


def run_fleet(
    td: Path,
    name: str,
    fleet: dict[str, Any],
    overlay: dict[str, Any] | None = None,
    cap_mb: int = SMALL_CAP_MB,
    base_url: str | None = None,
    fail_agent: str = "",
    tool_s: float = 0.0,
    **batch: Any,
) -> tuple[dict[str, Any], CallLog, list[dict[str, Any]]]:
    """Replay `fleet` in the mock runtime. Returns (row, call log, command rows).

    `overlay` is the content of the COPACK_FC_CONFIG file of the run. With no
    `base_url` a stub LLM answers every call at once. Every PATCH_AND_TEST of
    `fail_agent` fails. Every PATCH_AND_TEST takes `tool_s` seconds more.
    """
    run = td / name
    repos = make_repos(run / "repos")
    log = CallLog()
    commands: list[dict[str, Any]] = []
    variables = fake_host_env()
    if overlay is not None:
        run.mkdir(parents=True, exist_ok=True)
        (run / "cell.json").write_text(json.dumps(overlay), encoding="utf-8")
        variables["COPACK_FC_CONFIG"] = str(run / "cell.json")
    rpc = recording_rpc(log)

    def failing_rpc(sock_path: Path, payload: dict[str, Any], timeout_s: float = 90.0) -> dict[str, Any]:
        if fail_agent and Path(sock_path).stem == fail_agent and payload.get("op") == "PATCH_AND_TEST":
            return {"ok": False, "error": "made to fail by the test"}
        if tool_s and payload.get("op") == "PATCH_AND_TEST":
            time.sleep(tool_s)
        return rpc(sock_path, payload, timeout_s)

    with StubLLM() as llm, env(**variables), patched(
        messy,
        CoLocatedSandboxCoordinator=recording_coordinator(log, None, fake_pytest(run)),
        unix_json_rpc=failing_rpc,
    ):
        row = messy.run_messy_batch(
            total_n=len(fleet["agents"]),
            mode="delta",
            base_url=base_url or llm.base_url,
            model="stub-model",
            sandbox_ram_mb=cap_mb,
            repos=repos,
            work_dir=run / "work",
            phase_map_path=str(run / "phases.json"),
            phase_shm_path=str(run / "phases.shm"),
            io_gate_path=str(run / "gate.shm"),
            nvme_mount=str(run),
            use_priority=False,
            seed=int(fleet["seed"]),
            cell=messy.resolve_cell(
                "delta", evict="none", sched="fcfs", io_gate=False, sandbox_runtime="mock"
            ),
            fleet=fleet,
            command_log=commands,
            **batch,
        )
    return row, log, commands
