"""The rules for the common columns of a results row, as checks for the tests.

A CSV row comes in as strings. `typed_row` turns the integer columns back into
integers, and `check_common` returns the list of rules the row breaks.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

COMMON = [
    ("schema", str), ("run_id", str), ("experiment_id", str), ("harness", str),
    ("commit", str), ("dirty", int), ("patch_sha", str), ("harness_version", str),
    ("server", str), ("server_version", str), ("fc_version", str), ("model", str),
    ("gpu_class", str), ("host_class", str), ("instance_type", str), ("kernel", str),
    ("seed", int), ("hash_seed", str), ("start_utc", str),
    ("evict", str), ("sched", str), ("io_gate", int), ("admit_order", str),
    ("sandbox_runtime", str), ("offload", int), ("enforce_eager", int),
    ("fleet_n", int), ("workload_id", str), ("workload_sha", str), ("cell_extra", str),
]
COMMON_NAMES = [name for name, _ in COMMON]
ENUMS = {
    "harness": {"messy", "vllm_bench", "real_agent", "density", "fc_micro", "fc_e2e", "kv_sim"},
    "server": {"vllm", "kv_sim", "none"},
    "sched": {"fcfs", "srpf", "vft", "none"},
    "admit_order": {"fifo", "warm", "none"},
    "sandbox_runtime": {"process", "firecracker", "mock", "none"},
}
FLAGS = {"dirty", "io_gate", "offload", "enforce_eager"}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Header and typed rows of a results file."""
    with path.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        header = list(rd.fieldnames or [])
        rows = [typed_row(r) for r in rd]
    return header, rows


def typed_row(row: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = dict(row)
    for name, typ in COMMON:
        if typ is int:
            out[name] = int(row[name])
    return out


def check_common(row: dict[str, Any]) -> list[str]:
    bad: list[str] = []
    if list(row.keys())[: len(COMMON_NAMES)] != COMMON_NAMES:
        return ["the common columns must come first, in the contract order"]
    for name in COMMON_NAMES:
        v = row[name]
        if name in ENUMS and v not in ENUMS[name]:
            bad.append(f"{name}={v}")
        if name in FLAGS and v not in (0, 1):
            bad.append(f"{name} must be 0 or 1")
    if row["schema"] != "copack-results/1" or not re.match(r"^[0-9a-f]{40}$", row["commit"]):
        bad.append("schema or commit")
    if not re.match(r"^" + re.escape(row["harness"]) + r"-[0-9a-f]{16}$", row["run_id"]):
        bad.append("run_id is <harness>-<16 hex>")
    for sha in ("patch_sha", "workload_sha"):
        if not re.match(r"^([0-9a-f]{16})?$", row[sha]):
            bad.append(f"{sha} is empty or 16 hex")
    if not re.match(r"^[A-Za-z0-9_.-]{1,48}$", row["workload_id"]) or row["fleet_n"] < 0:
        bad.append("workload_id or fleet_n")
    if not re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", row["start_utc"]):
        bad.append("start_utc")
    if not re.match(r"^(DRY|OLD|E\d\d[a-z]?)$", row["experiment_id"]):
        bad.append("experiment_id")
    if not re.match(r"^[a-z0-9_]+$", row["evict"]) or row["hash_seed"] not in ("0", "random"):
        bad.append("evict or hash_seed")
    if (row["dirty"] == 1) != bool(row["patch_sha"]):
        bad.append("patch_sha is set exactly when dirty is 1")
    if row["offload"] == 0 and row["evict"] != "none":
        bad.append("evict must be none when offload is 0")
    if row["cell_extra"] and not re.match(r"^[a-z0-9_]+=[^;=,]+(;[a-z0-9_]+=[^;=,]+)*$", row["cell_extra"]):
        bad.append("cell_extra")
    keys = [kv.split("=")[0] for kv in row["cell_extra"].split(";") if kv]
    if keys != sorted(keys):
        bad.append("cell_extra keys must be sorted")
    return bad
