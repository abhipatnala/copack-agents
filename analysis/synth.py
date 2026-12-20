"""Make contract rows with invented values, for tests and for a dry run of the build.

Nothing here reads the host. Every value is given by the caller or fixed.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from . import schema

COMMIT = "df43d56833c6888fa08ed88415686c9242996a54"

_BASE: dict[str, object] = {
    "schema": schema.SCHEMA, "run_id": "", "experiment_id": "E03", "harness": "messy", "commit": COMMIT,
    "dirty": 0, "patch_sha": "", "harness_version": "0.0.1", "server": "vllm", "server_version": "0.35.0",
    "fc_version": "", "model": "Qwen/Qwen2.5-Coder-7B-Instruct", "gpu_class": "L4-24GB",
    "host_class": "cloud-vm", "instance_type": "g6.4xlarge", "kernel": "6.8.0-generic", "seed": 42,
    "hash_seed": "0", "start_utc": "2026-12-20T08:00:00Z", "evict": "lru", "sched": "fcfs", "io_gate": 1,
    "admit_order": "warm", "sandbox_runtime": "process", "offload": 1, "enforce_eager": 1, "fleet_n": 48,
    "workload_id": "", "workload_sha": "a3f1c0de9b7e2d44", "cell_extra": "cpu_kv_gb=3.0",
}


def make_row(metrics: dict[str, object], **common: object) -> dict[str, object]:
    """One valid row. ``common`` overrides common columns. The run id is a hash of the row."""
    row = dict(_BASE)
    row.update(common)
    if not row["workload_id"]:
        row["workload_id"] = f"synth-n{row['fleet_n']}-s{row['seed']}"
    row.update(metrics)
    row.setdefault(schema.END_CAUSE_COLUMN, "target_reached")  # a run that cannot be judged stops the build
    if not row["run_id"]:
        digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        row["run_id"] = f"{row['harness']}-{digest}"
    return row


def plan_of(rows: list[dict[str, object]]) -> dict[str, list]:
    """The config's ``replicates`` that invented rows fill: their seeds, and their trace seeds and blocks."""
    extras = [dict(kv.split("=", 1) for kv in str(r["cell_extra"]).split(";") if kv) for r in rows]
    plan: dict[str, list] = {"seeds": sorted({int(r["seed"]) for r in rows})}  # type: ignore[call-overload]
    for key, name in (("trace_seed", "trace_seeds"), ("block", "blocks")):
        values = sorted({e[key] for e in extras if key in e})
        if values:
            plan[name] = values
    return plan


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows of one harness as a contract CSV (common columns first)."""
    names = list(schema.COMMON_NAMES)
    for row in rows:
        names += [k for k in row if k not in names]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=names, restval="")
        w.writeheader()
        w.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
