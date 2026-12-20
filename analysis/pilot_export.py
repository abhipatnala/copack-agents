"""Make the result files of the AWS pilots (``results/aws-pilots/``) from the pilots' raw folders.

    python -m analysis.pilot_export --bench <folder of the pilots> --out results/aws-pilots

The raw folders are not in the repository: they hold logs with names of
hosts and of an account. This command copies the measured values out of
them into small tables, one or more for each pilot, and nothing else:

- ``kvm/`` (the swap sizes, the run without swap, the descriptor limits and
  CoPack's runs of 1,024 and 2,048 VMs on ``c5d.metal``): ``tables/tables.json``
  and ``tables/all_rows.csv`` of the pilot's own analysis, ``tables/model.json``,
  and ``sysinfo.json`` of each of its three machines.
- ``metal/raw/l2/`` (the one-host pilot on ``g4dn.metal``): the four results
  files of the density harness, the load lines of ``timeline.log``, the first
  line of ``vllm_server.log``, and the monitor table of ``l2_analysis.md``.
- ``gpuq/raw/l4/stage0b_rows.csv`` (the reload sweep on ``g6.8xlarge``).
- ``gpuq/raw/<launch>/q1_rows.csv`` and ``q1_control/q1.json``, ``q1_punch/q1.json``
  of the launches ``l4`` and ``g7fleet`` (the probe of a hole punched into
  the server's CPU tier).
- ``lambda/raw/summary.json`` and ``e5_microvms.jsonl``, ``e5_paced.jsonl``
  (the resumes of Lambda MicroVMs).

A value is copied as the raw file has it. No value is changed or filled
in: an empty cell means that the raw file has no such value. Two values are
put into another unit, and the code says where: the size of the swap file
(bytes to GiB) and the Lambda summary's floats (four decimals). Every
row names its run, the host type, the kernel and Firecracker versions, the
harness's commit, the date, and the count of runs that it stands for, where
the raw files record them. No row holds an instance id, an account, a
bucket, a host name, an address, a user name or a path of the machine that
this command ran on: every value passes the leak rule of the rows
(``schema.leak_matches``) and a rule of its own (no 12 digits in a row, no
absolute path), or the command stops and names the file and the column,
never the value.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from . import schema

KVM_CELL_COLUMNS = (
    "pilot", "cell", "machine", "batch", "fd_limit", "mode", "swap_gib", "tuned", "extra_args", "max_vms",
    "start_utc", "end_utc", "status", "cause", "limit_state", "n_ok", "live_after_run", "elapsed_s", "samples",
    "live_vms_at_stop", "oom_kill_seen_by_sampler", "memory_current_mb", "swap_used_mb", "swap_peak_mb",
    "swap_max_mb", "swap_full_at_stop", "memory_high_mb", "zswap_enabled",
    "kernel_mb", "pagetables_mb", "sec_pagetables_mb", "slab_unreclaimable_mb", "slab_reclaimable_mb",
    "kernel_stack_mb", "percpu_mb", "vmalloc_mb", "kernel_other_mb", "anon_mb", "file_mb", "shmem_mb",
    "kernel_per_vm_mb", "pagetables_per_vm_mb", "sec_pagetables_per_vm_mb", "slab_unreclaimable_per_vm_mb",
    "slab_reclaimable_per_vm_mb", "kernel_stack_per_vm_mb", "percpu_per_vm_mb", "vmalloc_per_vm_mb",
    "kernel_other_per_vm_mb", "anon_per_vm_mb",
    "ramp_samples", "slope_kernel_mb", "slope_pagetables_mb", "slope_sec_pagetables_mb",
    "slope_slab_unreclaimable_mb", "slope_slab_reclaimable_mb", "slope_kernel_stack_mb", "slope_percpu_mb",
    "slope_vmalloc_mb", "slope_anon_plus_swap_mb",
    "oom_kills", "kernel_oom_kill_lines", "wake_p50_ms", "wake_p95_ms", "disk_delta_gb",
    # The pilot's own slope of kernel memory over the frozen count alone. The live count is not
    # constant in its rows, so it moves with the choice of rows: no number of the paper reads it.
    # The fit that holds the live count fixed is in kvm_copack_fit.csv.
    "copack_slope_over_frozen_alone_mb", "copack_rows_used", "copack_frozen_lo", "copack_frozen_hi",
    "copack_steady_samples", "copack_steady_procs_mean", "copack_steady_kernel_mb",
    "host_type", "kernel", "firecracker_version", "commit", "patch_sha256", "runs",
)
KVM_ROW_COLUMNS = (
    "pilot", "cell", "row", "workload", "mode", "n_ok", "status", "live_vms", "ram_cur_mb", "ram_peak_mb",
    "swap_peak_mb", "kernel_mb", "pagetables_mb", "slab_mb", "shmem_mb", "oom_kills", "disk_delta_gb",
    "ssd_read_gb", "ssd_write_gb", "wake_p50_ms", "wake_p95_ms", "wake_max_ms", "elapsed_s", "coord_rss_mb",
    "uffd_rss_mb", "host_avail_drop_gb",
)
STOP_FIELDS = ("kernel", "pagetables", "sec_pagetables", "slab_unreclaimable", "slab_reclaimable", "kernel_stack",
               "percpu", "vmalloc", "kernel_other", "anon", "file", "shmem")
PER_VM_FIELDS = STOP_FIELDS[:10]
SLOPE_FIELDS = ("kernel", "pagetables", "sec_pagetables", "slab_unreclaimable", "slab_reclaimable", "kernel_stack",
                "percpu", "vmalloc", "anon_plus_swap")
HOST_KEYS = ("instance_type", "kernel", "os", "guest_kernel", "firecracker_version", "commit", "cpus",
             "mem_total_kb", "cgroup_fs", "ksm_run", "lru_gen_enabled", "thp_enabled", "thp_defrag", "nvme_models")
HOST_SYSCTL = ("vm.swappiness", "vm.page-cluster", "vm.overcommit_memory", "vm.max_map_count", "vm.min_free_kbytes",
               "vm.watermark_scale_factor", "fs.file-max")
HOST_ZSWAP = ("enabled", "compressor", "max_pool_percent", "accept_threshold_percent", "shrinker_enabled")
DENSITY_COLUMNS = KVM_ROW_COLUMNS[3:]
ONE_HOST_RUNS = (("alone_64", "density_alone_64"), ("alone_256", "density_alone_256"),
                 ("with_vllm_64", "density_with_vllm_64"), ("with_vllm_256", "density_with_vllm_256"))
LOAD_COLUMNS = ("n", "ok", "errors", "wall_s", "req_per_s", "ttft_p50_ms", "ttft_p95_ms", "e2e_p50_ms", "e2e_p95_ms")
LAMBDA_PARTS = ("resume", "resume_api", "suspend", "run")
LAMBDA_STATS = ("median", "p95", "min", "max")
_DIGITS = re.compile(r"\d{12}")
_PATH = re.compile(r"(?<![\w.])/[A-Za-z][\w.-]*/")  # an absolute path with a folder in it


class ExportError(ValueError):
    """A raw file is not what this command reads, or a value may not leave the raw folder."""


FIT_MIN_STARTED = 128
KVM_FIT_COLUMNS = ("pilot", "cell", "machine", "fd_limit", "fit", "rows_rule", "rows_used", "n_ok_first", "n_ok_last", "live_min",
                   "live_max", "frozen_min", "frozen_max", "kernel_mb_per_live_vm", "kernel_mb_per_frozen_vm", "constant_mb",
                   "slab_mb_per_frozen_vm", "pagetables_mb_per_frozen_vm", "runs")


def fit_two(x1: list[float], x2: list[float], y: list[float]) -> tuple[float, float, float]:
    """Least squares of ``y = a * x1 + b * x2 + c``: the two coefficients and the constant.

    The normal equations on centred values, solved by hand. Fewer than four
    points, or two regressors that move together (no spread of their own),
    give no fit and stop the export.
    """
    n = len(y)
    if n < 4 or len(x1) != n or len(x2) != n:
        raise ExportError(f"a fit of two coefficients and a constant needs 4 points or more, and has {n}")
    m1, m2, my = sum(x1) / n, sum(x2) / n, sum(y) / n
    s11 = sum((a - m1) ** 2 for a in x1)
    s22 = sum((b - m2) ** 2 for b in x2)
    s12 = sum((a - m1) * (b - m2) for a, b in zip(x1, x2))
    s1y = sum((a - m1) * (v - my) for a, v in zip(x1, y))
    s2y = sum((b - m2) * (v - my) for b, v in zip(x2, y))
    det = s11 * s22 - s12 * s12
    if s11 <= 0 or s22 <= 0 or det <= 1e-9 * s11 * s22:
        raise ExportError("the two counts of a fit move together or do not move, so they cannot be told apart")
    a = (s1y * s22 - s2y * s12) / det
    b = (s2y * s11 - s1y * s12) / det
    return a, b, my - a * m1 - b * m2


def _check(file: str, rows: list[dict[str, object]]) -> None:
    """Every value against the leak rule. The message names the file, the row and the column, never the value."""
    for n, row in enumerate(rows, 2):
        for column, value in row.items():
            text = "" if value is None else str(value)
            if schema.leak_matches(text) or _DIGITS.search(text) or _PATH.search(text):
                raise ExportError(f"{file}:{n}: column {column} holds a value that may not leave the raw folder "
                                  "(a leak pattern, 12 digits in a row, or a path)")


def _write(out: Path, file: str, columns: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    _check(file, rows)
    with (out / file).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({c: "" if row.get(c) is None else row.get(c) for c in columns})


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise ExportError(f"the raw file {path.name} is not in {path.parent.name}/")
    return json.loads(path.read_text(encoding="utf-8"))


def _kvm(bench: Path, out: Path) -> None:
    tables = _read_json(bench / "kvm" / "tables" / "tables.json")
    cells = []
    for name, d in tables.items():
        stop, slope = d.get("stop") or {}, d.get("slope_mb_per_vm") or {}
        fields, per_vm = stop.get("fields_mb") or {}, stop.get("per_vm_mb") or {}
        steady, frozen = d.get("copack_steady") or {}, d.get("copack_frozen_range") or [None, None]
        row: dict[str, object] = {
            "pilot": "kvm", "cell": name, "machine": d["machine"], "batch": d["batch"], "fd_limit": d["fd_limit"],
            "mode": d["mode"], "swap_gib": d.get("swap_cap_gib"), "tuned": int(bool(d.get("tuned"))),
            "extra_args": d.get("extra_args"), "max_vms": d.get("max_vms"), "start_utc": d.get("start_utc"),
            "end_utc": d.get("end_utc"), "status": d.get("status"), "cause": d.get("cause"),
            "limit_state": d.get("limit_state"), "n_ok": d.get("n_ok"), "live_after_run": d.get("live_final_row"),
            "elapsed_s": d.get("elapsed_s"), "samples": d.get("samples"), "live_vms_at_stop": stop.get("procs_pre"),
            "oom_kill_seen_by_sampler": None if "oom_kill_seen_by_sampler" not in d else int(d["oom_kill_seen_by_sampler"]),
            "memory_current_mb": stop.get("memory_current_mb"), "swap_used_mb": stop.get("swap_current_mb_pre"),
            "swap_peak_mb": stop.get("swap_peak_mb"), "swap_max_mb": stop.get("swap_max_mb"),
            "swap_full_at_stop": None if "swap_full_at_stop" not in d else int(d["swap_full_at_stop"]),
            "memory_high_mb": stop.get("memory_high_mb"), "zswap_enabled": d.get("zswap_enabled"),
            "ramp_samples": d.get("ramp_samples"), "oom_kills": d.get("oom_kills_row"),
            "kernel_oom_kill_lines": d.get("kernel_oom_kill_lines"), "wake_p50_ms": d.get("wake_p50_ms"),
            "wake_p95_ms": d.get("wake_p95_ms"), "disk_delta_gb": d.get("disk_delta_gb"),
            "copack_slope_over_frozen_alone_mb": d.get("copack_kernel_mb_per_frozen_vm"),
            "copack_rows_used": d.get("copack_rows_used"), "copack_frozen_lo": frozen[0], "copack_frozen_hi": frozen[1],
            "copack_steady_samples": steady.get("samples"), "copack_steady_procs_mean": steady.get("procs_mean"),
            "copack_steady_kernel_mb": (steady.get("fields_mb_mean") or {}).get("kernel"),
            "host_type": d.get("instance_type"), "kernel": d.get("kernel"),
            "firecracker_version": d.get("firecracker_version"), "commit": d.get("commit"),
            "patch_sha256": d.get("patch_sha256"), "runs": 1,
        }
        row.update({f"{f}_mb": fields.get(f) for f in STOP_FIELDS})
        row.update({f"{f}_per_vm_mb": per_vm.get(f) for f in PER_VM_FIELDS})
        row.update({f"slope_{f}_mb": slope.get(f) for f in SLOPE_FIELDS})
        cells.append(row)
    _write(out, "kvm_cells.csv", KVM_CELL_COLUMNS, cells)

    with (bench / "kvm" / "tables" / "all_rows.csv").open(newline="", encoding="utf-8") as fh:
        raw = list(csv.DictReader(fh))
    rows, seen = [], {}
    for r in raw:
        seen[r["cell_id"]] = seen.get(r["cell_id"], 0) + 1
        rows.append({"pilot": "kvm", "cell": r["cell_id"], "row": seen[r["cell_id"]], **{c: r[c] for c in DENSITY_COLUMNS}})
    _write(out, "kvm_rows.csv", KVM_ROW_COLUMNS, rows)

    # CoPack's kernel memory for each live and for each frozen VM: one fit for each run, on the
    # harness's rows with the status ok from FIT_MIN_STARTED started VMs on. Before that count no VM is frozen
    # for long, and the last row of a run is after the end check, with fewer live VMs.
    fits = []
    for name, d in tables.items():
        if "copack_kernel_mb_per_frozen_vm" not in d:
            continue
        used = [r for r in raw if r["cell_id"] == name and r["status"] == "ok" and int(r["n_ok"]) >= FIT_MIN_STARTED]
        live = [float(r["live_vms"]) for r in used]
        frozen = [float(r["n_ok"]) - float(r["live_vms"]) for r in used]
        per_live, per_frozen, constant = fit_two(live, frozen, [float(r["kernel_mb"]) for r in used])
        # The same fit on two parts of kernel memory that the harness's rows have: slab (reclaimable
        # and unreclaimable together) and the page tables. They say where the growth is.
        slab = fit_two(live, frozen, [float(r["slab_mb"]) for r in used])[1]
        tables_part = fit_two(live, frozen, [float(r["pagetables_mb"]) for r in used])[1]
        fits.append({
            "pilot": "kvm", "cell": name, "machine": d["machine"], "fd_limit": d["fd_limit"],
            "fit": "kernel_mb = per_live * live_vms + per_frozen * (n_ok - live_vms) + constant, least squares",
            "rows_rule": f"rows of kvm_rows.csv with status ok and n_ok >= {FIT_MIN_STARTED}", "rows_used": len(used),
            "n_ok_first": used[0]["n_ok"], "n_ok_last": used[-1]["n_ok"], "live_min": min(live), "live_max": max(live),
            "frozen_min": min(frozen), "frozen_max": max(frozen), "kernel_mb_per_live_vm": format(per_live, ".6g"),
            "kernel_mb_per_frozen_vm": format(per_frozen, ".6g"), "constant_mb": format(constant, ".6g"),
            "slab_mb_per_frozen_vm": format(slab, ".6g"), "pagetables_mb_per_frozen_vm": format(tables_part, ".6g"), "runs": 1})
    _write(out, "kvm_copack_fit.csv", KVM_FIT_COLUMNS, fits)

    hosts = []
    for machine, path in (("m1", bench / "kvm" / "raw" / "sysinfo.json"), ("m2", bench / "kvm" / "raw" / "m2" / "sysinfo.json"),
                          ("m3", bench / "kvm" / "raw" / "m3" / "sysinfo.json")):
        info = _read_json(path)
        pairs = [(k, info.get(k)) for k in HOST_KEYS]
        pairs += [(k, (info.get("sysctl") or {}).get(k)) for k in HOST_SYSCTL]
        pairs += [(f"zswap.{k}", (info.get("zswap") or {}).get(k)) for k in HOST_ZSWAP]
        # The swap device: its kind, and its size in whole GiB (the raw line has bytes).
        swap = str(info.get("swap_devices") or "").splitlines()
        if len(swap) == 2:
            name, kind, size = swap[1].split()[:3]
            # 1: the swap file is on the data mount, the file system that also holds the snapshots.
            pairs += [("swap.kind", kind), ("swap.size_gib", round(int(size) / 2 ** 30, 2)),
                      ("swap.on_data_mount", int(name.startswith("/mnt/nvme/")))]
        raid = " ".join(str(info.get("raid") or "").split())
        pairs += [("data_mount.raid", raid.split(" : ")[1].split(" nvme")[0] if " : " in raid else ""),
                  ("data_mount.raid_members", raid.count("nvme")),
                  ("data_mount.filesystem", "xfs" if info.get("xfs") else "")]
        hosts += [{"pilot": "kvm", "machine": machine, "key": k, "value": " ".join(str(v).split()) if v is not None else ""}
                  for k, v in pairs]
    _write(out, "kvm_hosts.csv", ("pilot", "machine", "key", "value"), hosts)

    model = _read_json(bench / "kvm" / "tables" / "model.json")
    lines = [{"pilot": "kvm", "kind": "a model's prediction, not a measurement", "key": k,
              "value": " ".join(map(str, v)) if isinstance(v, list) else v} for k, v in model.items()]
    _write(out, "kvm_model.csv", ("pilot", "kind", "key", "value"), lines)


def _one_host(bench: Path, out: Path) -> None:
    folder = bench / "metal" / "raw" / "l2"
    timeline = (folder / "timeline.log").read_text(encoding="utf-8").splitlines()

    def after(word: str) -> str:
        found = [line.split(word, 1)[1].strip() for line in timeline if f" {word}" in line]
        if len(found) != 1:
            raise ExportError(f"timeline.log of the one-host pilot has {len(found)} lines with {word}")
        return found[0]

    stack = (folder / "gpu_stack.txt").read_text(encoding="utf-8").split()
    common = {"pilot": "one_host", "host_type": after("INSTANCE_TYPE"), "kernel": after("USERDATA_START kernel="),
              "firecracker_version": json.loads(after("FC_OK"))["fc_version"], "vllm_version": stack[0],
              "commit": after("CODE_OK repo="), "date_utc": timeline[0][:10], "runs": 1}
    extra = tuple(k for k in common if k != "pilot")
    rows = []
    for run, stem in ONE_HOST_RUNS:
        with (folder / f"{stem}.csv").open(newline="", encoding="utf-8") as fh:
            for n, r in enumerate(csv.DictReader(fh), 1):
                rows.append({**common, "run": run, "row": n, **{c: r[c] for c in DENSITY_COLUMNS}})
    _write(out, "one_host_vms.csv", ("pilot", "run", "row", *DENSITY_COLUMNS, *extra), rows)

    loads = []
    for line in timeline:
        m = re.search(r" LOAD_(\w+) seed=(\d+) (\{.*\})$", line)
        if m:
            d = json.loads(m.group(3))
            loads.append({**common, "phase": m.group(1), "seed": m.group(2), "end_utc": line.split()[0],
                          **{c: d[c] for c in LOAD_COLUMNS}})
    if not loads:
        raise ExportError("timeline.log of the one-host pilot has no load line")
    _write(out, "one_host_llm.csv", ("pilot", "phase", "seed", "end_utc", *LOAD_COLUMNS, *extra), loads)

    # The settings of the server, from the first line of its log: the command's KV transfer config.
    first = (folder / "vllm_server.log").read_text(encoding="utf-8").splitlines()[0]
    m = re.search(r"--kv-transfer-config (\{.*\})", first)
    if not m:
        raise ExportError("the first line of vllm_server.log does not hold the KV transfer config")
    config = json.loads(m.group(1))
    spec = config.get("kv_connector_extra_config") or {}
    tiers = spec.get("secondary_tiers") or []
    facts = [("kv_connector", config.get("kv_connector")), ("kv_spec", spec.get("spec_name")),
             ("eviction_policy", spec.get("eviction_policy")), ("cpu_tier_bytes", spec.get("cpu_bytes_to_use")),
             ("block_size_tokens", spec.get("block_size")), ("secondary_tier_kind", tiers[0].get("type") if tiers else ""),
             ("secondary_tier_on_data_mount", int(str(tiers[0].get("root_dir", "")).startswith("/mnt/nvme")) if tiers else ""),
             ("gpus_on_host", re.search(r"GPU_OK count=(\d+)", "\n".join(timeline)).group(1)),  # type: ignore[union-attr]
             ("gpu", re.search(r"GPU_OK count=\d+ ([^,]+),", "\n".join(timeline)).group(1)),  # type: ignore[union-attr]
             ("dmesg_oom_or_xid_lines", after("DMESG_OOM_XID lines="))]
    model = re.search(r"non-default args: \{.*?'model': '([^']+)'", (folder / "vllm_server.log").read_text(encoding="utf-8"))
    facts.append(("model", model.group(1) if model else ""))
    # The closed-loop streams of the load beside the VMs: the distinct workers of its request file.
    workers = {json.loads(line)["worker"] for line in (folder / "vllm_with_density.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip() and "worker" in line}
    facts.append(("streams_beside_the_vms", len(workers)))
    # The host monitors by window, from the pilot's own analysis file (5 s samples).
    text = (folder.parent / "l2_analysis.md").read_text(encoding="utf-8")
    part = text.split("## host monitors per window", 1)
    if len(part) != 2:
        raise ExportError("l2_analysis.md has no table of the host monitors")
    table = [[c.strip() for c in line.strip().strip("|").split("|")] for line in part[1].splitlines() if line.startswith("|")]
    head = [re.sub(r"[^a-z0-9]+", "_", h.lower()).strip("_") for h in table[0]]
    for cells in table[2:]:
        window = re.sub(r"[^a-z0-9]+", "_", cells[0].lower()).strip("_")
        facts += [(f"monitor.{window}.{h}", v) for h, v in zip(head[1:], cells[1:])]
    _write(out, "one_host_host.csv", ("pilot", "key", "value", *extra),
           [{**common, "key": k, "value": v} for k, v in facts])


def _reload(bench: Path, out: Path) -> None:
    with (bench / "gpuq" / "raw" / "l4" / "stage0b_rows.csv").open(newline="", encoding="utf-8") as fh:
        raw = list(csv.DictReader(fh))
    versions = (bench / "gpuq" / "raw" / "l4" / "versions.txt").read_text(encoding="utf-8")
    kernel = re.search(r"^kernel (\S+)$", versions, re.M)
    rows = []
    for r in raw:
        tier = re.match(r"([0-9.]+)G", r["cpu_buf"])
        rows.append({"pilot": "reload", "tier_gib": tier.group(1) if tier else "", **r,
                     "host_type": r["instance_type"], "kernel": kernel.group(1) if kernel else "", "runs": 1})
    columns = ("pilot", "tier_gib", "cpu_buf", "ctx_tokens", "cold_ms", "gpu_hit_ms", "reload_ms", "speedup_vs_cold",
               "nvme_read_mb", "model", "vllm_version", "torch_version", "gpu", "driver", "host_type", "kernel", "commit",
               "run_date_utc", "runs")
    _write(out, "reload_sweep.csv", columns, rows)


PUNCH_SNAPSHOT_COLUMNS = (
    "run", "snapshot", "VmRSS_kB", "RssShmem_kB", "VmLck_kB", "VmPin_kB", "tier_Locked_kB", "tier_Rss_kB", "tier_mappings",
    "tier_VmFlags", "tier_files_allocated_bytes", "sys_Shmem_kB", "sys_MemFree_kB", "sys_MemAvailable_kB", "sys_Mlocked_kB",
    "sys_Unevictable_kB", "gpu_mem", "commit", "vllm_version", "torch_version", "gpu", "driver", "instance_type", "run_date_utc")
PUNCH_PHASES = (("warm", "warm"), ("fill1", "fill_pass1"), ("fill2", "fill_pass2"))
PUNCH_CALL = ("rc", "errno", "ms", "file_offset", "length", "mapping_bytes", "segment_allocated_before", "segment_allocated_after")


def _hole_punch(bench: Path, out: Path) -> None:
    """The probe of a hole punched into the server's CPU tier: a control run and a run with the punch.

    Two launches ran it: ``l4`` (the L4 GPU of the reload sweep) and
    ``g7fleet`` (a second GPU type). ``hole_punch_snapshots.csv`` is the
    probe's own table of memory snapshots (``q1_rows.csv``), with the launch
    in front. ``hole_punch_runs.csv`` has one row for each run and phase
    from ``q1.json``: the requests, the tokens that the GPU cache and the
    offload tier answered, the count of prompts whose second pass gave the
    same text as the first, and the punch call's own numbers.
    """
    snapshots, runs = [], []
    for launch in ("l4", "g7fleet"):
        folder = bench / "gpuq" / "raw" / launch
        with (folder / "q1_rows.csv").open(newline="", encoding="utf-8") as fh:
            raw = list(csv.DictReader(fh))
        snapshots += [{"pilot": "hole_punch", "launch": launch, **{c: r[c] for c in PUNCH_SNAPSHOT_COLUMNS}, "runs": 1} for r in raw]
        common = {"pilot": "hole_punch", "launch": launch, "host_type": raw[0]["instance_type"], "gpu": raw[0]["gpu"],
                  "vllm_version": raw[0]["vllm_version"], "commit": raw[0]["commit"], "date_utc": raw[0]["run_date_utc"], "runs": 1}
        for run in ("q1_control", "q1_punch"):
            d = _read_json(folder / run / "q1.json")
            same = d.get("fill_same_text") or []
            punch = d.get("punch") or {}
            for key, phase in PUNCH_PHASES:
                rows, delta = d[key]["rows"], d[key]["metrics_delta"]
                runs.append({
                    **common, "run": run, "phase": phase, "punch_requested": int(bool(d.get("punch_requested"))),
                    "requests": len(rows), "answered": sum(1 for r in rows if r.get("ok")),
                    "tokens_queried": delta.get("prefix_queries"), "gpu_cache_hit_tokens": delta.get("prefix_hits"),
                    "offload_tier_hit_tokens": delta.get("ext_hits"),
                    # Of the prompts of the second fill pass: those whose text is the first pass's text.
                    "prompts": len(same) if phase == "fill_pass2" else None,
                    "same_text_as_first_pass": sum(1 for x in same if x) if phase == "fill_pass2" else None,
                    "health_after_punch": d.get("post_health") if phase == "warm" else None,
                    "health_at_end": d.get("end_health") if phase == "fill_pass2" else None,
                    **{f"punch_{k}": punch.get(k) if phase == "warm" else None for k in PUNCH_CALL}})
    _write(out, "hole_punch_snapshots.csv", ("pilot", "launch", *PUNCH_SNAPSHOT_COLUMNS, "runs"), snapshots)
    columns = ("pilot", "launch", "run", "phase", "punch_requested", "requests", "answered", "tokens_queried",
               "gpu_cache_hit_tokens", "offload_tier_hit_tokens", "prompts", "same_text_as_first_pass", "health_after_punch",
               "health_at_end", *(f"punch_{k}" for k in PUNCH_CALL), "host_type", "gpu", "vllm_version", "commit", "date_utc", "runs")
    _write(out, "hole_punch_runs.csv", columns, runs)


def _lambda(bench: Path, out: Path) -> None:
    folder = bench / "lambda" / "raw"
    summary = _read_json(folder / "summary.json")
    dates = {}
    for part, file in (("e5", "e5_microvms.jsonl"), ("e5_paced", "e5_paced.jsonl")):
        days = sorted({json.loads(line)["t_start_utc"][:10] for line in (folder / file).read_text(encoding="utf-8").splitlines()
                       if line.strip()})
        dates[part] = " ".join(days)
    rows = []
    for part in ("e5", "e5_paced"):
        for cell, d in summary[part].items():
            heap, _, gap = cell.partition("/")
            row = {"pilot": "lambda", "part": part, "heap_mib": heap, "gap_s": gap or 10, "resumes": d["n"], "ok": d["ok"],
                   "intact": d.get("intact"), "checked": d.get("checked"), "errors": len(d.get("errors") or []),
                   "date_utc": dates[part], "runs": d["n"]}
            for name in LAMBDA_PARTS:
                # The summary's values are binary floats of numbers with one or two decimals
                # (629.3499999999999): four decimals take the noise off and change no value.
                row.update({f"{name}_{s}_ms": None if (d.get(name) or {}).get(s) is None else round(d[name][s], 4)
                            for s in LAMBDA_STATS})
            rows.append(row)
    columns = ("pilot", "part", "heap_mib", "gap_s", "resumes", "ok", "intact", "checked", "errors",
               *(f"{name}_{s}_ms" for name in LAMBDA_PARTS for s in LAMBDA_STATS), "date_utc", "runs")
    _write(out, "lambda_resumes.csv", columns, rows)


def export(bench: Path | str, out: Path | str) -> list[str]:
    """Write every result file of the pilots into ``out``. Returns the files' names."""
    bench, out = Path(bench), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _kvm(bench, out)
    _one_host(bench, out)
    _reload(bench, out)
    _hole_punch(bench, out)
    _lambda(bench, out)
    return sorted(p.name for p in out.glob("*.csv"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench", required=True, help="the folder that holds the pilots' raw folders (kvm, metal, gpuq, lambda)")
    ap.add_argument("--out", default="results/aws-pilots", help="the folder of the result files")
    args = ap.parse_args(argv)
    try:
        files = export(args.bench, args.out)
    except (ExportError, OSError, KeyError, json.JSONDecodeError) as e:
        print(f"pilot_export: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(f"{len(files)} files in {args.out}: {', '.join(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
