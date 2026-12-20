"""The places where two parts of the tree meet: the coordinator's admission reserve and the harnesses."""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from analysis import loaders as analysis_loaders, schema as analysis_schema
from benchmarks import density_stress, mem_harness as mh, mem_modes
from benchmarks import kv_sim_matrix, messy_real_world_stress as messy, vllm_bench
from benchmarks import real_agent_provenance as real_agent_rows, real_agent_stress
from copack_agents.config import CoordinatorConfig, PathsConfig
from copack_agents.fc_coordinator import FCCoordinator
from tests.test_mem_harness_common import MockRun
from tests.harness_sweep_stub import StubVLLM, no_git_env, run_harness
from tests.test_mem_harness_second import FakeFirecracker

KVM_SETUP = Path(__file__).resolve().parents[1] / "scripts" / "setup_kvm_vm.sh"


class ReserveConfigTest(unittest.TestCase):
    """The config holds the three settings of the admission reserve, and the coordinator reads them."""

    def coordinator(self, td: str, **settings: object) -> FCCoordinator:
        paths = PathsConfig(
            work_dir=f"{td}/w", snapshots_dir=f"{td}/w/snapshots", sockets_dir=f"{td}/w/sockets",
            logs_dir=f"{td}/w/logs", golden_dir=f"{td}/w/golden", kv_dir=f"{td}/w/kv",
            diff_ring_path=f"{td}/diff.slot", io_gate_path=f"{td}/gate.shm", phase_map_path=f"{td}/phases.json",
        )
        cfg = CoordinatorConfig(cgroup_name="bench_t", memory_max_mb=1024, enable_io_gate=False, paths=paths,
                                **settings)  # type: ignore[arg-type]
        coord = FCCoordinator(cfg, mock_runtime=True)
        self.addCleanup(coord.stop)
        return coord

    def test_defaults(self) -> None:
        cfg = CoordinatorConfig()
        self.assertEqual((cfg.admission_reserve, cfg.admission_burst_mb, cfg.fresh_vm_mb), (True, 16.0, 0.0))
        self.assertIsInstance(cfg.fresh_vm_mb, float)

    def test_the_coordinator_takes_the_declared_size_from_the_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord = self.coordinator(td, fresh_vm_mb=300.0, admission_burst_mb=24.0)
            self.assertEqual((coord.fresh_vm_mb, coord.admission_burst_mb, coord.admission_reserve),
                             (300.0, 24.0, True))
            summary = coord.summary()
            self.assertEqual(summary["fresh_vm_mb"], 300.0)
            self.assertEqual((summary["admission_escapes"], summary["margin_overruns"]), (0, 0))

    def test_the_reserve_can_be_set_off_in_the_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertIs(self.coordinator(td, admission_reserve=False).admission_reserve, False)

    def test_a_keyword_wins_over_the_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = CoordinatorConfig(cgroup_name="bench_t", memory_max_mb=1024, enable_io_gate=False,
                                    fresh_vm_mb=300.0, paths=PathsConfig(work_dir=f"{td}/w"))
            coord = FCCoordinator(cfg, mock_runtime=True, fresh_vm_mb=120.0)
            self.addCleanup(coord.stop)
            self.assertEqual(coord.fresh_vm_mb, 120.0)


class DensityRowCountersTest(unittest.TestCase):
    """A density row copies the two counters of the reserve, next to the peak and the OOM kills."""

    def test_the_two_counters_follow_the_failure_counts_in_every_row(self) -> None:
        counters = ["admission_escapes", "margin_overruns"]
        # They follow cache_drop_failures, where they were added. Later columns come after them.
        at = mh.DENSITY_NEW_COLUMNS.index("cache_drop_failures") + 1
        self.assertEqual(mh.DENSITY_NEW_COLUMNS[at:at + 2], counters)
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("V2_uffd_noswap", "S0_noswap_golden")).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            header = run.csv_header()
            at = header.index("cache_drop_failures") + 1
            self.assertEqual(header[at:at + 2], counters)
            rows = run.csv_rows()
            # The re-wake times of each window are in the harness's own CSV: a count in every
            # row, and the three times in each row whose window had a re-wake (empty without one).
            times = ("rewake_win_p50_ms", "rewake_win_p95_ms", "rewake_win_max_ms")
            for name in ("rewake_win_n", *times):
                self.assertIn(name, header)
            for row in rows:
                n = int(row["rewake_win_n"])
                for name in times:
                    if n:
                        self.assertGreaterEqual(float(row[name]), 0.0, name)
                    else:
                        self.assertEqual(row[name], "", name)
            self.assertTrue(any(int(row["rewake_win_n"]) for row in rows), "no window with a re-wake")
            self.assertEqual({row["mode"] for row in rows}, {"V2_uffd_noswap", "S0_noswap_golden"})
            for row in rows:  # each sampling step of a scheduled mode and of an unscheduled baseline
                self.assertEqual((row["admission_escapes"], row["margin_overruns"]), ("0", "0"))
                self.assertNotEqual(row["ram_peak_mb"], "")
                self.assertNotEqual(row["oom_kills"], "")
            contract = [json.loads(line) for line in
                        (run.runs_dir / "DRY" / "density.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(contract), 2)  # one contract row for each mode
            for row in contract:
                self.assertEqual((row["admission_escapes"], row["margin_overruns"]), (0, 0))


class MemoryHarnessFreshVmTest(unittest.TestCase):
    """The memory harness's CoPack style gives the declared size of a fresh VM to the coordinator."""

    def test_the_size_for_each_style(self) -> None:
        ctx = mh.RunContext()
        self.assertEqual(density_stress.fresh_vm_mb_for("copack", ctx, False, 672), 672.0)
        self.assertEqual(density_stress.fresh_vm_mb_for("copack", ctx, True, 672),
                         mem_modes.MOCK_PAGES * mem_modes.PAGE / (1024.0 * 1024.0))
        for style in ("fullsnap", "keepalive", "teardown"):
            self.assertEqual(density_stress.fresh_vm_mb_for(style, ctx, False, 672), 0.0)
        self.assertEqual(density_stress.fresh_vm_mb_for("copack", mh.RunContext(fresh_vm_mb=148.0), False, 672), 148.0)
        self.assertEqual(density_stress.fresh_vm_mb_for("copack", mh.RunContext(fresh_vm_mb=0.0), False, 672), 0.0)

    def summaries(self, run: MockRun) -> list[dict[str, object]]:
        entries = json.loads(run.csv_path.with_suffix(".summary.json").read_text(encoding="utf-8"))
        return [e["coordinator_summary"] for e in entries if e.get("coordinator_summary")]

    def test_a_copack_run_reaches_the_coordinator_with_the_size(self) -> None:
        mock_mb = mem_modes.MOCK_PAGES * mem_modes.PAGE / (1024.0 * 1024.0)
        for extra, want in (((), mock_mb), (("--fresh-vm-mb", "12.5"), 12.5), (("--fresh-vm-mb", "0"), 0.0)):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as td:
                run = MockRun(td, *extra).run()
                self.assertEqual(run.rc, 0, run.stdout[-1500:])
                got = self.summaries(run)
                self.assertEqual([s["fresh_vm_mb"] for s in got], [want])
                self.assertIs(got[0]["admission_reserve"], True)
                self.assertEqual(run.csv_rows()[-1]["end_cause"], "target_reached")

    def test_a_baseline_style_gives_no_size(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("V2_keepalive_noswap",), memory_max_mb=4096).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            self.assertEqual([s["fresh_vm_mb"] for s in self.summaries(run)], [0.0])


class BaselineStylesWithTheReserveTest(unittest.TestCase):
    """The three baseline styles run with the reserve on, and a parked VM holds no reservation."""

    def test_a_parked_vm_of_each_baseline_style_leaves_nothing_reserved(self) -> None:
        for style, backend in (("fullsnap", "file"), ("keepalive", "file"), ("teardown", "uffd")):
            with self.subTest(style=style), tempfile.TemporaryDirectory() as td:
                fc = FakeFirecracker(self, td, style, backend)
                self.assertIs(fc.coord.admission_reserve, True)
                with fc:
                    for park in (1, 2):
                        fc.turn()
                        fc.freeze(self)
                        self.assertEqual(fc.coord.reserved_bytes(), 0, f"after park {park}")
                        self.assertEqual(fc.coord.summary()["reserved_mb"], 0, f"after park {park}")
                    self.assertEqual(fc.coord.stats.errors, 0)
                    self.assertEqual(fc.coord.stats.reserve_waits, 0)


class AnalysisReadsTheHarnessRowsTest(unittest.TestCase):
    """The analysis reads the rows and the side file that the memory harness and the sweep harness write."""

    def test_density_rows_and_samples_of_a_mock_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, modes=("V2_uffd_noswap", "S0_noswap_golden")).run()
            self.assertEqual(run.rc, 0, run.stdout[-1500:])
            rows = analysis_schema.read_rows(run.runs_dir / "DRY" / "density.jsonl")
            self.assertEqual(len(rows), 2)
            for row in rows:  # read_rows checked each row and would have refused the file
                self.assertEqual(row["end_cause"], "target_reached")
                self.assertIn(row["end_cause"], analysis_schema.END_CAUSES)
                self.assertEqual((int(row["admission_escapes"]), int(row["margin_overruns"])), (0, 0))  # type: ignore[call-overload]
                names = [name for name in row if not name.startswith("_")]
                self.assertEqual([name for name in names if not re.fullmatch(r"[a-z][a-z0-9_]*", name)], [])
                self.assertIn("meminfo_memtotal_kb", names)
                self.assertIn("meminfo_active_anon_kb", names)
            samples = analysis_loaders.read_density_samples(run.runs_dir / "DRY" / "density-samples.jsonl")
            # The harness writes sizes in KiB (schema 2), and the loader knows the unit of that schema.
            self.assertEqual({s["size_unit"] for s in samples}, {"KiB"})
            self.assertEqual(analysis_loaders.DENSITY_SAMPLES_UNIT[mh.SAMPLES_SCHEMA], 1024)
            self.assertEqual({s["schema"] for s in samples}, {mh.SAMPLES_SCHEMA})
            self.assertEqual({str(s["run_id"]) for s in samples}, {str(r["run_id"]) for r in rows})

    def test_a_fit_is_in_bytes_and_samples_in_bytes_and_in_kib_are_not_mixed(self) -> None:
        kib = [{"schema": mh.SAMPLES_SCHEMA, "run_id": "r", "size_unit": "KiB", "live_vms": n,
                "stat": {"kernel": 3 * 2**10 * n}} for n in (1, 2, 3)]
        pilot = [{"run_id": "r", "procs": n, "stat": {"kernel": 3 * 2**20 * n}} for n in (1, 2, 3)]
        # 3 MiB for each VM in both files: the KiB of the harness's file become bytes.
        self.assertEqual(round(analysis_loaders.per_vm_fit(kib)[0]), 3 * 2**20)
        self.assertEqual(round(analysis_loaders.per_vm_fit(pilot)[0]), 3 * 2**20)
        with self.assertRaises(ValueError):
            analysis_loaders.per_vm_fit(kib + pilot)

    def test_sweep_rows_of_a_stub_run(self) -> None:
        stub = StubVLLM()
        base_url = stub.start()
        self.addCleanup(stub.stop)
        with tempfile.TemporaryDirectory() as td:
            for mode, extra in (("stage0b", ["--ctx-list", "4096", "8192"]), ("t4", ["--policy-label", "lru_fcfs"])):
                with self.subTest(mode=mode):
                    out = Path(td) / f"{mode}.csv"
                    rc, err = run_harness(["--model", "stub-model", "--base-url", base_url, "--mode", mode,
                                           "--phase-map", str(Path(td) / "phases.json"), "--out-csv", str(out),
                                           *extra], cwd=td)
                    self.assertEqual(rc, 0, err)
                    rows = analysis_schema.read_rows(out)
                    self.assertTrue(rows)
                    for row in rows:  # read_rows checked each row and would have refused the file
                        self.assertEqual(row["end_cause"], "target_reached")
                        self.assertIn(row["end_cause"], analysis_schema.END_CAUSES)


class ExperimentIdTableTest(unittest.TestCase):
    """The id table of the plan holds every experiment that the analysis config names."""

    REPO = Path(__file__).resolve().parents[1]

    def table(self) -> list[dict[str, str]]:
        with (self.REPO / "plan" / "experiment-ids.csv").open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_the_table_is_well_formed(self) -> None:
        rows = self.table()
        ids = [r["experiment_id"] for r in rows]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len({r["plan_name"] for r in rows}), len(rows))
        for r in rows:
            self.assertRegex(r["experiment_id"], r"^E[0-9][0-9][a-z]?$")
            self.assertRegex(r["plan_name"], r"^E-[A-Z]+-[0-9]+[a-z]?$")
            self.assertTrue(r["title"])
        for new in ("E02c", "E04b", "E05b", "E07b", "E08", "E09", "E10", "E11d", "E19", "E22", "E23", "E43", "E50"):
            self.assertIn(new, ids)

    def test_every_experiment_of_the_analysis_config_is_in_the_table(self) -> None:
        config = json.loads((self.REPO / "analysis" / "contrasts.json").read_text(encoding="utf-8"))
        named = set(re.findall(r'"(E[0-9][0-9][a-z]?)"', json.dumps(config)))
        self.assertTrue(named)
        # An entry that takes all its rows from another id (cells_from with moved) has no rows of
        # its own name: no results file carries that name, so the plan's table does not list it.
        no_rows = {name for name, spec in config["experiments"].items()
                   if spec.get("cells_from") and all(item.get("moved") for item in spec["cells_from"])}
        self.assertEqual(sorted(no_rows), ["E02s", "E06s", "E11e", "E12s"])
        ids = {r["experiment_id"] for r in self.table()}
        self.assertEqual(sorted(named - no_rows - ids), [])
        for name in sorted(no_rows):  # the id whose rows such an entry reads is in the table
            for item in config["experiments"][name]["cells_from"]:
                self.assertIn(item["from"], ids, name)

    def test_the_make_target_gives_the_config_and_the_table_to_the_analysis(self) -> None:
        text = (self.REPO / "Makefile").read_text(encoding="utf-8")
        self.assertIn("--config analysis/contrasts.json --experiment-ids plan/experiment-ids.csv", text)


class KvmSetupDriveSearchTest(unittest.TestCase):
    """scripts/setup_kvm_vm.sh never formats a drive that holds something, and never mounts over files.

    lsblk is a recorded listing (LSBLK_BIN). sudo is a stand-in that records its call and changes
    nothing: `wipefs` answers from a file, and every other call returns 0.
    """

    ROOT = ['NAME="nvme0n1" PKNAME="" TYPE="disk" FSTYPE="" PTTYPE="gpt" MOUNTPOINT="" MODEL="Elastic Block Store"',
            'NAME="nvme0n1p1" PKNAME="nvme0n1" TYPE="part" FSTYPE="ext4" PTTYPE="gpt" MOUNTPOINT="/" MODEL=""']
    LOCAL = "NVMe Instance Storage"
    SUDO = """#!/usr/bin/env bash
echo "sudo $*" >> "$STUB_DATA/calls"
if [[ "$1" == wipefs ]]; then
  f="$STUB_DATA/probe_$(basename "${@: -1}")"; [[ -f "$f" ]] || exit 1; cat "$f"
fi
exit 0
"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.top = Path(self._tmp.name)
        self.bin, self.data, self.mnt = self.top / "bin", self.top / "data", self.top / "mnt"
        self.bin.mkdir()
        self.data.mkdir()
        sudo = self.bin / "sudo"
        sudo.write_text(self.SUDO, encoding="utf-8")
        sudo.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}", STUB_DATA=str(self.data),
                        MOUNT_DIR=str(self.mnt), SETUP_STEPS="nvme")
        for name in ("ALLOW_ROOT_DISK", "LOCAL_DRIVES", "LOCAL_MODEL_RE", "DRY_RUN"):
            self.env.pop(name, None)
        # The stand-in must be the program that the script finds, or a real sudo would run.
        found = subprocess.run(["bash", "-c", "command -v sudo"], env=self.env, capture_output=True, text=True)
        self.assertEqual(found.stdout.strip(), str(sudo))
        self.assertTrue(os.access(sudo, os.X_OK))

    def drive(self, name: str, fstype: str = "", pttype: str = "") -> str:
        return (f'NAME="{name}" PKNAME="" TYPE="disk" FSTYPE="{fstype}" PTTYPE="{pttype}" MOUNTPOINT="" '
                f'MODEL="{self.LOCAL}"')

    def run_step(self, drives: list[str], dry: bool = True, **env: str) -> subprocess.CompletedProcess[str]:
        listing = self.data / "listing.txt"
        listing.write_text("\n".join([*self.ROOT, *drives]) + "\n", encoding="utf-8")
        lsblk = self.bin / "lsblk-recorded"
        lsblk.write_text(f'#!/bin/sh\ncat "{listing}"\n', encoding="utf-8")
        lsblk.chmod(0o755)
        (self.data / "calls").unlink(missing_ok=True)
        full = {**self.env, "LSBLK_BIN": str(lsblk), "DRY_RUN": "1" if dry else "0", **env}
        return subprocess.run(["bash", str(KVM_SETUP)], capture_output=True, text=True, env=full,
                              cwd=str(KVM_SETUP.parents[1]), timeout=120)

    def calls(self) -> list[str]:
        p = self.data / "calls"
        return p.read_text(encoding="utf-8").splitlines() if p.exists() else []

    def test_a_drive_that_holds_a_signature_and_has_no_mount_is_not_chosen(self) -> None:
        held = {"a file system": ("ext4", ""), "a file system of another kind": ("xfs", ""), "swap": ("swap", ""),
                "an LVM member": ("LVM2_member", ""), "a RAID member": ("linux_raid_member", ""),
                "a partition table with no partition": ("", "gpt"), "a pool member": ("zfs_member", "")}
        for what, (fstype, pttype) in held.items():
            with self.subTest(drive=what):
                for dry in (True, False):
                    res = self.run_step([self.drive("nvme1n1", fstype, pttype)], dry=dry)
                    self.assertEqual(res.returncode, 3, res.stdout + res.stderr)
                    self.assertIn("no free local drive", res.stderr)
                    self.assertIn("Local drives in use: /dev/nvme1n1", res.stderr)
                    self.assertEqual(self.calls(), [])
                    self.assertFalse(self.mnt.exists())
        # One drive is free and one is held: only the free one is used.
        res = self.run_step([self.drive("nvme1n1", "ext4"), self.drive("nvme2n1")])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Local drive for", res.stdout)
        self.assertNotIn("nvme1n1", res.stdout.split("=== 2.")[1])

    def test_a_dry_run_prints_the_probe_before_the_format(self) -> None:
        res = self.run_step([self.drive("nvme1n1")])
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = res.stdout.splitlines()
        probe = lines.index("+ sudo wipefs --no-act /dev/nvme1n1")
        made = next(i for i, ln in enumerate(lines) if ln.startswith("+ sudo mkfs."))
        self.assertLess(probe, made)
        self.assertEqual(self.calls(), [])  # a dry run calls nothing

    def test_a_signature_that_lsblk_did_not_report_stops_the_step(self) -> None:
        (self.data / "probe_nvme1n1").write_text("0x438 ext4 [filesystem]\n", encoding="utf-8")
        res = self.run_step([self.drive("nvme1n1")], dry=False)
        self.assertEqual(res.returncode, 3, res.stdout + res.stderr)
        self.assertIn("/dev/nvme1n1 holds a signature that lsblk did not report. Nothing was changed.", res.stderr)
        self.assertEqual(self.calls(), ["sudo wipefs --no-act /dev/nvme1n1"])
        (self.data / "probe_nvme1n1").unlink()  # no answer at all: the probe fails
        res = self.run_step([self.drive("nvme1n1")], dry=False)
        self.assertEqual(res.returncode, 3, res.stdout + res.stderr)
        self.assertIn("wipefs cannot read /dev/nvme1n1", res.stderr)
        self.assertEqual(self.calls(), ["sudo wipefs --no-act /dev/nvme1n1"])

    def test_an_empty_drive_is_probed_and_then_formatted(self) -> None:
        (self.data / "probe_nvme1n1").write_text("", encoding="utf-8")
        self.run_step([self.drive("nvme1n1")], dry=False)
        calls = self.calls()
        self.assertEqual(calls[0], "sudo wipefs --no-act /dev/nvme1n1")
        self.assertTrue(calls[1].startswith("sudo mkfs."), calls)
        self.assertTrue(calls[1].endswith(" /dev/nvme1n1"), calls)

    def test_a_mount_folder_that_holds_files_stops_the_step(self) -> None:
        (self.mnt / "coloc").mkdir(parents=True)
        (self.mnt / "coloc" / "kept.txt").write_text("from an earlier run\n", encoding="utf-8")
        for dry in (True, False):
            res = self.run_step([self.drive("nvme1n1")], dry=dry)
            self.assertEqual(res.returncode, 3, res.stdout + res.stderr)
            self.assertIn("holds files and is not a mount point. Nothing was changed.", res.stderr)
            self.assertEqual(self.calls(), [])
            self.assertNotIn("+ sudo mkfs.", res.stdout)


class EndCauseOfEveryHarnessTest(unittest.TestCase):
    """Every harness writes an end_cause, and each value it can write is of the contract's closed list."""

    def test_the_end_causes_of_each_harness_are_of_the_closed_list(self) -> None:
        closed = set(analysis_schema.END_CAUSES)
        self.assertEqual(set(mh.END_CAUSES), closed)                   # memory
        self.assertEqual(set(messy.END_CAUSES), closed)                # fleet
        self.assertLessEqual(set(real_agent_stress.END_CAUSES), closed)  # real agents and microVMs
        self.assertIn(vllm_bench.END_CAUSE_DONE, closed)               # KV buffer sweep
        self.assertIn(kv_sim_matrix.END_CAUSE, closed)                 # simulator matrix

    def test_each_harness_has_the_column(self) -> None:
        self.assertIn("end_cause", mh.DENSITY_NEW_COLUMNS)
        self.assertIn("end_cause", messy.METRIC_COLUMNS)
        self.assertEqual(real_agent_stress.row_columns()[-1], "end_cause")
        for columns in (vllm_bench.T4_METRICS, vllm_bench.STAGE0B_METRICS, vllm_bench.SWEEP_METRICS):
            self.assertEqual(columns[-1], "end_cause")

    def test_a_row_of_the_simulator_matrix_ends_with_its_end_cause(self) -> None:
        with mock.patch.dict(os.environ, {"COPACK_PROVENANCE_FAKE": "1", **no_git_env()}):
            row = kv_sim_matrix.run_cell({"seed": 7, "evict": "lru", "sched": "fcfs"})
        self.assertEqual((list(row)[-1], row["end_cause"]), ("end_cause", "target_reached"))
        self.assertEqual(list(row)[:30], list(real_agent_rows.COMMON_COLUMNS))


class WritersWithoutACloneTest(unittest.TestCase):
    """Each writer names its commit from COPACK_COMMIT and COPACK_PATCH_SHA when its tree has no .git."""

    def test_each_writer_takes_the_commit_from_the_environment(self) -> None:
        commit, sha = "cd" * 20, "0123456789abcdef"
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td).resolve()  # a folder with no .git; the ceiling keeps git from a clone above it
            env = {"COPACK_COMMIT": commit, "COPACK_PATCH_SHA": sha, "COPACK_PROVENANCE_FAKE": "1",
                   "COPACK_EXPERIMENT_ID": "DRY", "GIT_CEILING_DIRECTORIES": str(tree.parent)}
            # The fleet harness's test stubs put their own git_state into the module and keep the
            # harness's function under this name. This test reads the harness's function.
            fleet_git_state = getattr(messy, "_hf_real_git_state", messy.git_state)
            with mock.patch.dict(os.environ, env):
                got = {
                    "memory": mh.source_state(tree),
                    "fleet": fleet_git_state(tree),
                    "sweep": vllm_bench.provenance_columns(1, {}, model="m", server_version="1", repo_dir=tree),
                    "real agents": real_agent_rows.provenance("real_agent", 1, {}, repo_dir=tree),
                }
                with mock.patch.object(kv_sim_matrix, "REPO", tree):
                    got["simulator"] = kv_sim_matrix.provenance(7, {"evict": "lru", "sched": "fcfs"})
                # With no commit in the environment each writer stops and names the variable.
                del os.environ["COPACK_COMMIT"]
                for name, call in (("memory", lambda: mh.source_state(tree)), ("fleet", lambda: fleet_git_state(tree))):
                    with self.assertRaises((ValueError, RuntimeError), msg=name) as ctx:
                        call()
                    self.assertIn("COPACK_COMMIT", str(ctx.exception), name)
        self.assertEqual(sorted(got), ["fleet", "memory", "real agents", "simulator", "sweep"])
        for name, state in got.items():
            with self.subTest(writer=name):
                if name == "memory":
                    state = {"commit": state.commit, "dirty": state.dirty, "patch_sha": state.patch_sha}
                self.assertEqual((state["commit"], state["dirty"], state["patch_sha"]), (commit, 1, sha))


if __name__ == "__main__":
    unittest.main()
