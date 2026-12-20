"""Helpers shared by the tests/test_policy_*.py files. It holds no test cases."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import benchmarks.kv_sim_server as srvmod
from benchmarks.kv_sim_drive import run_fleet
from benchmarks.workloads import PROFILES, generate_trace

# Rows that a test builds carry fixed host fields, never this host's own.
os.environ.setdefault("COPACK_PROVENANCE_FAKE", "1")

MAIN_KEYS = {"t", "req", "agent", "block", "tier", "ev", "bytes"}
ALLOWED = {"insert": {"gpu", "none"}, "hit": {"gpu", "cpu"}, "evict": {"cpu"}, "reload": {"nvme"}}
BLOCK_RE = re.compile(r"^[A-Za-z0-9:_.-]{1,64}$")
# The three sets of evaluation seeds: 42 to 51, 200 to 209 (the 23 fixed cells
# of the policy study) and 400 to 409 (the table with the rebuilt published rules).
HELD_OUT_SEEDS = frozenset(range(42, 52)) | frozenset(range(200, 210)) | frozenset(range(400, 410))
TEST_SEED = 7


def no_git_env() -> dict[str, str]:
    """What a row needs to name its commit when these tests run from a tree with no .git.

    An export of the repository has no .git, and a kit ships such a tree: the
    commit then comes from COPACK_COMMIT. In a clone git gives it and nothing
    is set, because a COPACK_COMMIT that differs from HEAD stops the row. A
    test module sets these for its own tests only (setUpModule, tearDownModule).
    """
    if (Path(__file__).resolve().parents[1] / ".git").exists():
        return {}
    return {"COPACK_COMMIT": "ab" * 20, "COPACK_PATCH_SHA": ""}


def run_sim(
    policy: str,
    sched: str,
    seed: int,
    log_path: str | Path | None = None,
    trace_name: str = "T4_real_prompts_n16",
    cpu_kv_gb: float = 3.0,
    trace: dict[str, Any] | None = None,
    **kw: Any,
) -> dict[str, Any]:
    """One virtual-time simulator run. Extra keywords go to the server or the driver.

    A test may not run a held-out seed: the numbers the paper uses come from
    seeds that no test and no tuning run has touched.
    """
    if seed in HELD_OUT_SEEDS:
        raise ValueError(f"seed {seed} is held out for evaluation; a test may not run it")
    drive_kw = {k: kw.pop(k) for k in ("close_on_exit", "oracle") if k in kw}
    tr = trace if trace is not None else generate_trace(trace_name, seed=seed)
    with tempfile.TemporaryDirectory() as td:
        def mk() -> Any:
            return srvmod.CalibratedNVMeKVServer(
                profile=PROFILES["qwen25_7b_a100"], cpu_kv_gb=cpu_kv_gb, nvme_dir=td,
                policy=policy, sched=sched, mock_io=True, access_log=log_path, **kw)
        return run_fleet(mk, tr, virtual=True, server_module=srvmod, **drive_kw)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def check_main_log(lines: list[dict[str, Any]]) -> dict[str, int]:
    """Check one segment against the access log's schema and return event counts.

    There is no capacity
    check: the main file has no line for a block that leaves the tier
    without being a victim (those lines are in the sidecar).
    """
    head = lines[0]
    assert head["ev"] == "start" and head["schema"] == "copack-access-log/1" and head["t"] == 0.0
    for k in ("start_utc", "source", "tier_logged", "capacity_blocks", "block_bytes"):
        assert k in head, k
    assert head["tier_logged"] == "cpu" and head["tier"] == "none" and head["bytes"] == 0
    counts = {"insert": 0, "hit_cpu": 0, "hit_gpu": 0, "evict": 0, "reload": 0}
    in_cpu: set[str] = set()
    evicted: set[str] = set()
    last_t = 0.0
    for i, e in enumerate(lines[1:], 2):
        assert set(e) == MAIN_KEYS, f"line {i}: keys {sorted(e)}"
        assert e["ev"] in ALLOWED and e["tier"] in ALLOWED[e["ev"]], f"line {i}: {e['ev']} {e['tier']}"
        assert e["t"] >= last_t and isinstance(e["bytes"], int) and e["bytes"] >= 0, f"line {i}: order"
        assert BLOCK_RE.match(e["block"]), f"line {i}: block id"
        assert isinstance(e["req"], str) and isinstance(e["agent"], str)
        b, last_t = e["block"], e["t"]
        if e["ev"] == "insert":
            assert b not in evicted, f"line {i}: an insert after an evict is a reload"
            counts["insert"] += 1
        elif e["ev"] == "reload":
            assert b in evicted, f"line {i}: reload of a block that was not evicted"
            counts["reload"] += 1
        elif e["ev"] == "evict":
            assert b in in_cpu, f"line {i}: evict of a block that is not in the tier"
            counts["evict"] += 1
        elif e["tier"] == "cpu":
            assert b in in_cpu, f"line {i}: cpu hit of a block that is not in the tier"
            counts["hit_cpu"] += 1
        else:
            counts["hit_gpu"] += 1
        if e["ev"] in ("insert", "reload"):
            in_cpu.add(b)
            evicted.discard(b)
        if e["ev"] == "evict":
            in_cpu.discard(b)
            evicted.add(b)
    return counts
