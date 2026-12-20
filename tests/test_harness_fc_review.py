"""Edge cases of the firecracker runtime of the real-agent harness.

All run in mock: no microVM, no LLM server, no cgroup file. Nothing here ends
a process by name: the one signal goes to this test's own child.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.real_agent_provenance as prov
import benchmarks.real_agent_stress as ras
from copack_agents.vllm_phase_policy import PHASE_THINKING

from test_harness_fc_runtime import make_coord
from test_harness_fc_support import (
    StubLLM,
    env,
    fake_host_env,
    fake_pytest,
    main_env,
    make_repos,
    patched,
    short_tmpdir,
)

# The repository that holds the code under test (not this file's folder: a
# check of these tests against older code links the tests into another tree).
REPO = Path(ras.__file__).resolve().parents[1]


def main_argv(td: Path, base_url: str, *extra: str, runtime: str = "mock", n_list: str = "2") -> list[str]:
    return [
        "--base-url", base_url, "--model", "stub-model", "--server", "none",
        "--mode", "coloc_v24", "--priority", "--sandbox-runtime", runtime,
        "--n-list", n_list, "--turns", "2", "--idle-s", "0.05", "--sandbox-ram-mb", "384",
        "--repos-dir", str(td / "repos"), "--work-dir", str(td / "work"),
        "--phase-map", str(td / "p.json"), "--phase-shm", str(td / "p.shm"),
        "--io-gate", str(td / "g.shm"), "--nvme-mount", str(td),
        "--pytest-bin", fake_pytest(td), "--out-csv", str(td / "results" / "rows.csv"),
        *extra,
    ]


def must_not_run(**kwargs: object) -> dict:
    raise AssertionError("a step started, but the check must stop the run before that")


def fake_step(errors: int = 0, causes: tuple[str, ...] = (), **over: object):
    """A stand-in for run_step_n: the columns of a finished cell, with no fleet."""

    def run(**kw):
        metrics = dict.fromkeys(ras.METRIC_COLUMNS, 0)
        metrics.update(
            mode=kw["mode"], n_agents=kw["n_agents"], turns_per_agent=kw["turns_per_agent"],
            # A finished cell: every turn answered and every agent verified, but for the failed ones.
            completed_turns=(kw["n_agents"] - errors) * kw["turns_per_agent"],
            verified_agents=kw["n_agents"] - errors,
            first_error="", errors=errors, **over,
        )
        metrics.update(dict.fromkeys(ras.PARENT_CGROUP_COLUMNS, ""))
        metrics.update(dict.fromkeys(ras.RUNTIME_COLUMNS, ""))
        kw["run_info"].update(
            start_utc="", cell_extra={}, fc_version="", fc_config="", fc_config_text="",
            error_causes=list(causes),
        )
        return metrics

    return run


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


class TestOverlay(unittest.TestCase):
    def test_m1_paths_under_any_folder_and_the_copy_holds_tokens(self) -> None:
        with short_tmpdir() as td:
            cell = td / "cell.json"
            cell.write_text(
                json.dumps({
                    "swap_max_mb": 2048,
                    "paths": {"kernel_path": "/mnt/nvme/coloc/assets/vmlinux", "rootfs_path": "/opt/copack/agent.ext4"},
                }),
                encoding="utf-8",
            )
            sha = hashlib.sha256(cell.read_bytes()).hexdigest()[:16]
            with env(COPACK_FC_CONFIG=str(cell)):
                coord = make_coord(td)
            try:
                # The run gets the operator's paths, and the id is the hash of the file's bytes.
                self.assertEqual(coord._fc.cfg.paths.kernel_path, "/mnt/nvme/coloc/assets/vmlinux")
                self.assertEqual(coord._fc.cfg.paths.rootfs_path, "/opt/copack/agent.ext4")
                self.assertEqual(coord.fc_config_sha, sha)
                name = coord.save_fc_config_copy(td / "results")
            finally:
                coord.stop()
            copy = (td / "results" / name).read_text(encoding="utf-8")
            self.assertEqual(name, f"fc-config-{sha}.json")
            self.assertEqual(
                json.loads(copy),
                {"swap_max_mb": 2048, "paths": {"kernel_path": "<path>", "rootfs_path": "<path>"}},
            )
            self.assertNotIn("/", copy)
            self.assertIsNone(prov.find_leak(copy))

    def test_s2_whole_number_field_takes_an_integer_only(self) -> None:
        with short_tmpdir() as td:
            for bad in (16384.5, 16384.0, True, "16384"):
                with self.assertRaises(ValueError, msg=repr(bad)) as ctx:
                    self._build(td, {"swap_max_mb": bad})
                self.assertIn("swap_max_mb must be of type int", str(ctx.exception))
            self.assertEqual(self._build(td, {"swap_max_mb": 16384}).swap_max_mb, 16384)
            # A fraction field still takes a whole number.
            self.assertEqual(self._build(td, {"cooldown_s": 2}).cooldown_s, 2.0)

    def test_c1_key_given_twice_and_bad_json_name_the_variable(self) -> None:
        with short_tmpdir() as td:
            twice = td / "twice.json"
            twice.write_text('{"swap_max_mb": 1, "swap_max_mb": 2}', encoding="utf-8")
            nested = td / "nested.json"
            nested.write_text('{"paths": {"kernel_path": "a", "kernel_path": "b"}}', encoding="utf-8")
            broken = td / "broken.json"
            broken.write_text("{swap_max_mb: 1}", encoding="utf-8")
            for path, word in ((twice, "twice"), (nested, "twice"), (broken, "not JSON")):
                with env(COPACK_FC_CONFIG=str(path)), self.assertRaises(ValueError) as ctx:
                    fcr.load_fc_overlay()
                self.assertIn(fcr.FC_CONFIG_ENV, str(ctx.exception), path.name)
                self.assertIn(word, str(ctx.exception), path.name)

    @staticmethod
    def _build(td: Path, overlay: dict):
        return fcr.build_fc_config(
            mock=True, cgroup_name="c", sandbox_ram_mb=512, work_dir=td / "w", io_gate_path="",
            high_wm_frac=0.72, admit_cap_frac=0.82, overlay=overlay,
        )


class TestLeakRule(unittest.TestCase):
    def test_s1_free_text_that_still_matches_becomes_the_token(self) -> None:
        with env(**fake_host_env()):
            decorator = "PATCH_AND_TEST failed: {'ok': False, 'error': \"@pytest.fixture 'app' not found\"}"
            self.assertEqual(prov.sanitize_error(decorator), "<redacted>")
            twelve = "1234" + "5678" + "9012"  # built from parts: no file holds 12 digits in a row
            self.assertEqual(prov.sanitize_error(f"account {twelve} is over quota"), "<redacted>")
            # A path and an address are taken out, and the rest of the message stays.
            self.assertEqual(
                prov.sanitize_error("cannot open /srv/data/x.py from 10.1.2.3, see ./notes"),
                "cannot open <path> from <ip>, see <path>",
            )
            self.assertEqual(prov.sanitize_error("no reply from 127.0.0.1"), "no reply from 127.0.0.1")
            for text in (decorator, "see /srv/x", "k=/opt/x ~/y ../z"):
                row = prov.provenance("real_agent", 1, {}, repo_dir=REPO)
                row["first_error"] = prov.sanitize_error(text)
                prov.check_row(row)  # the row of the cell is kept

    def test_an_error_names_a_pattern_by_its_place_and_not_by_its_text(self) -> None:
        # A pattern of the site's file tells where the code ran.
        with short_tmpdir() as td:
            site = td / "patterns.txt"
            site.write_text("# the site's own markers\nqq-site-[0-9]+\nzz-lab\n", encoding="utf-8")
            with env(COPACK_LEAK_PATTERNS_FILE=str(site)):
                for value, name in (
                    ("built at zz-lab", "run-time pattern 2"),
                    ("host qq-site-7", "run-time pattern 1"),
                    ("see ./x", prov.PATH_RULE),  # the shared module names a tracked rule by its expression
                    ("someone@example", "the leak pattern"),
                ):
                    with self.assertRaises(ValueError) as ctx:
                        prov.check_row({"host_class": value})
                    text = str(ctx.exception)
                    self.assertIn(name, text)
                    self.assertIn("host_class", text)
                    for secret in ("zz-lab", "qq-site", value):
                        self.assertNotIn(secret, text)

    def test_s10a_path_rule_in_the_row_check(self) -> None:
        for value in ("./run/x", "../x", "~/x", "see ./x", "k=/opt/x", "/opt/copack/x", "a: /x", "'/x'"):
            with self.assertRaises(ValueError, msg=value):
                prov.check_row({"model": value})
        for value in ("Qwen/Qwen2.5-Coder-7B-Instruct", "copack-results/1", "<path>", "a/b", "1/2"):
            prov.check_row({"model": value})

    def test_s10a_diff_is_checked_on_added_lines_only(self) -> None:
        header = "diff --git a/benchmarks/x.py b/benchmarks/x.py\n--- a/benchmarks/x.py\n+++ b/benchmarks/x.py\n"
        ok = header + "@@ -1,2 +1,2 @@\n open('/srv/old')\n-x = '/srv/gone'\n+x = 1\n"
        prov.check_diff(ok)
        with self.assertRaises(ValueError) as ctx:
            prov.check_diff(header + "@@ -1 +1,2 @@\n+y = 2\n+x = '/srv/new'\n")
        self.assertIn("line 6 of the dirty tree's diff", str(ctx.exception))
        # The patch file is not written when the check fails.
        with short_tmpdir() as td, env(**fake_host_env()), \
                patched(prov, git_diff=lambda repo_dir: header + "+x = '/srv/new'\n"):
            with self.assertRaises(ValueError):
                prov.save_patch(td, REPO)
            self.assertEqual(list(td.iterdir()), [])
        with short_tmpdir() as td, env(**fake_host_env()), patched(prov, git_diff=lambda repo_dir: ok):
            name = prov.save_patch(td, REPO)
            self.assertEqual((td / name).read_text(encoding="utf-8"), ok)

    def test_s10c_switches_take_0_or_1(self) -> None:
        for name in ("COPACK_ENFORCE_EAGER", "COPACK_PROVENANCE_FAKE"):
            for bad in ("true", "yes", "2", " 1"):
                with env(**fake_host_env()), env(**{name: bad}), self.assertRaises(ValueError) as ctx:
                    prov.provenance("real_agent", 1, {}, server="vllm", repo_dir=REPO)
                self.assertIn(f"{name} must be 0 or 1", str(ctx.exception))
        with env(**fake_host_env(), COPACK_ENFORCE_EAGER=""):
            row = prov.provenance("real_agent", 1, {}, server="vllm", repo_dir=REPO)
            self.assertEqual(row["enforce_eager"], 1)
        with env(**fake_host_env(), COPACK_ENFORCE_EAGER="0"):
            row = prov.provenance("real_agent", 1, {}, server="vllm", repo_dir=REPO)
            self.assertEqual(row["enforce_eager"], 0)


class TestPreflight(unittest.TestCase):
    """Every check that can stop a cell runs before a step, and needs no server."""

    def _refused(self, td: Path, word: str, *extra: str, runtime: str = "mock", **variables: str) -> None:
        dead = "http://127.0.0.1:9"  # nothing listens there: a check must not need the server
        with main_env(td), env(**variables), patched(ras, run_step_n=must_not_run):
            for flag in ((), ("--preflight",)):
                with self.assertRaises((ValueError, RuntimeError), msg=f"{word} {flag}") as ctx:
                    ras.main(main_argv(td, dead, *extra, *flag, runtime=runtime))
                self.assertIn(word, str(ctx.exception))
        self.assertFalse((td / "work").exists(), "the check made a work folder")
        self.assertFalse((td / "raw").exists(), "the check made the raw folder")

    def test_each_check_stops_the_run_before_a_step(self) -> None:
        with short_tmpdir() as td:
            make_repos(td / "repos")
            # A results file with another header.
            out = td / "results" / "rows.csv"
            out.parent.mkdir()
            out.write_text("schema,run_id\ncopack-results/1,x\n", encoding="utf-8")
            self._refused(td, "another header")
            out.unlink()
            # A work folder whose path is too long for the sockets.
            self._refused(td, "at most 107", "--work-dir", str(td / ("w" * 90)))
            # A planned experiment id without the pattern file.
            self._refused(td, "COPACK_LEAK_PATTERNS_FILE", COPACK_EXPERIMENT_ID="E07", COPACK_LEAK_PATTERNS_FILE="")
            self._refused(td, "COPACK_EXPERIMENT_ID", COPACK_EXPERIMENT_ID="lab-run")
            # An on-off variable with another value than 0 or 1.
            self._refused(td, "must be 0 or 1", COPACK_ENFORCE_EAGER="true")
            # A wrong overlay.
            bad = td / "bad.json"
            bad.write_text('{"swap_gb": 16}', encoding="utf-8")
            self._refused(td, "unknown key", COPACK_FC_CONFIG=str(bad))
            # A block that is no launch number.
            self._refused(td, "1 or more", "--block", "-1")
            self._refused(td, "COPACK_BLOCK", COPACK_BLOCK="zone-a")
            # The raw folder inside the results folder.
            self._refused(td, "COPACK_RAW_DIR", COPACK_RAW_DIR=str(td / "results" / "raw"))

    def test_s10a_an_added_line_with_a_path_stops_the_run(self) -> None:
        with short_tmpdir() as td:
            make_repos(td / "repos")
            diff = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n+p = '/srv/data'\n"
            with main_env(td), patched(ras, git_diff=lambda repo_dir: diff, run_step_n=must_not_run):
                with self.assertRaises(ValueError) as ctx:
                    ras.main(main_argv(td, "http://127.0.0.1:9"))
            self.assertIn("line 4 of the dirty tree's diff", str(ctx.exception))

    def test_preflight_needs_no_server_and_makes_no_sandbox(self) -> None:
        with short_tmpdir() as td:
            make_repos(td / "repos")
            empty = td / "patterns.txt"
            empty.write_text("# none\n", encoding="utf-8")
            argv = main_argv(td, "http://127.0.0.1:9", "--preflight", n_list="2,8")
            argv[argv.index("--server") + 1] = "vllm"
            with main_env(td), env(COPACK_EXPERIMENT_ID="E07", COPACK_LEAK_PATTERNS_FILE=str(empty)):
                with patched(ras, run_step_n=must_not_run):
                    self.assertEqual(ras.main(argv), 0)
            # A check makes no folder: not for the work, the results or the raw logs.
            self.assertEqual(sorted(p.name for p in td.iterdir()), ["fake_pytest", "patterns.txt", "repos"])

    def test_c7_m2_firecracker_needs_cgroup_v2_and_no_running_firecracker(self) -> None:
        import benchmarks.fc_host_guard as guard

        with short_tmpdir() as td:
            make_repos(td / "repos")
            kvm = td / "kvm"
            kvm.write_text("", encoding="utf-8")
            v1, v2, proc = td / "cg1", td / "cg2", td / "proc"
            v1.mkdir()
            v2.mkdir()
            (v2 / "cgroup.controllers").write_text("cpu memory pids\n", encoding="utf-8")
            (proc / "4242").mkdir(parents=True)
            (proc / "4242" / "comm").write_text("firecracker\n", encoding="utf-8")
            (proc / "4243").mkdir()
            (proc / "4243" / "comm").write_text("python3\n", encoding="utf-8")
            with patched(fcr, KVM_DEVICE=str(kvm)):
                with patched(guard, CGROUP_ROOT=str(v1), PROC_DIR=str(td)):
                    self._refused(td, "cgroup v2 is not mounted", runtime="firecracker")
                with patched(guard, CGROUP_ROOT=str(v2), PROC_DIR=str(proc)):
                    self._refused(td, "1 firecracker process(es) already run", runtime="firecracker")


class TestRow(unittest.TestCase):
    def test_s3_s10d_c5_columns_and_cell_extra_of_a_mock_row(self) -> None:
        with short_tmpdir() as td, StubLLM() as llm, main_env(td):
            make_repos(td / "repos")
            console = io.StringIO()
            with contextlib.redirect_stdout(console):
                self.assertEqual(ras.main(main_argv(td, llm.base_url, "--block", "2")), 0)
            # One line per step with what the operator reads before a larger step.
            self.assertRegex(
                console.getvalue(),
                r"(?m)^STEP N=2: sb_ram_peak_mb=[0-9.]+ cap_mb=384 oom_kills=0 wake_failures=0 "
                r"wake_guard_holds=[0-9]+ errors=0 end_cause=target_reached$",
            )
            header, rows = read_rows(td / "results" / "rows.csv")
            self.assertEqual(header, ras.row_columns())
            row = rows[0]
            extra = dict(kv.split("=") for kv in row["cell_extra"].split(";"))
            self.assertEqual(
                sorted(extra),
                ["block", "fc_backend", "fc_reaper", "first_wake_guard", "guest_mem_mb", "idle_s",
                 "parent_cgroup", "salt_scope", "sandbox_ram_mb", "swap_gb", "target_rss_mb", "turns"],
            )
            self.assertEqual((extra["block"], extra["parent_cgroup"], extra["first_wake_guard"]), ("2", "0", "1"))
            # The runtime columns of a VM runtime hold counts, and the parent columns are empty.
            self.assertEqual(
                ras.RUNTIME_COLUMNS[:4],
                ("freeze_failures", "freeze_rollbacks", "admission_escapes", "margin_overruns"),
            )
            self.assertEqual([row[c] for c in ras.RUNTIME_COLUMNS[:2]], ["0", "0"])
            self.assertEqual((row["sandbox_mode"], row["admission_gated"]), ("copack", "1"))
            self.assertEqual({row[c] for c in ras.PARENT_CGROUP_COLUMNS}, {""})
            self.assertEqual((row["admit_order"], row["end_cause"]), ("none", "target_reached"))

    def test_same_header_for_the_process_runtime_and_with_a_parent(self) -> None:
        # Interface 2 and runtime_columns(): the names are known before the run.
        with short_tmpdir() as td:
            from test_harness_fc_support import process_cgroup_root

            with process_cgroup_root(td / "cg"):
                proc = make_coord(td / "p", "process")
            try:
                self.assertEqual(tuple(proc.runtime_columns()), ras.RUNTIME_COLUMNS)
                self.assertEqual(set(proc.runtime_columns().values()), {""})
                self.assertEqual(tuple(proc.parent_cgroup_columns()), ras.PARENT_CGROUP_COLUMNS)
                self.assertEqual(proc.cell_extra()["parent_cgroup"], 0)
            finally:
                proc.stop()
            with env(COPACK_PARENT_CGROUP="copack_lane0"):
                vm = make_coord(td / "m", "mock")
            try:
                self.assertEqual(tuple(vm.runtime_columns()), ras.RUNTIME_COLUMNS)
                self.assertEqual(tuple(vm.parent_cgroup_columns()), ras.PARENT_CGROUP_COLUMNS)
                self.assertEqual(vm.cell_extra()["parent_cgroup"], 1)
                # A failed freeze and a rollback reach the columns.
                vm._fc.fc.stats.errors = 3
                vm._fc.fc.stats.freeze_rollbacks = 2
                vm._fc._wake_failures = 1
                cols = vm.runtime_columns()
                self.assertEqual(
                    [cols[c] for c in ras.RUNTIME_COLUMNS[:4]], [2, 2, 0, 0],
                )
            finally:
                vm.stop()

    @staticmethod
    def _names_before_a_run(method_name: str) -> tuple[str, ...]:
        """How a harness asks the class for its column names when no coordinator exists yet."""

        class NoCoordinator:
            def __getattr__(self, name: str) -> None:
                return None

        fn = getattr(ras.CoLocatedSandboxCoordinator, method_name)
        try:
            cols = fn()
        except TypeError:
            cols = fn(NoCoordinator())
        return tuple(dict(cols))

    def _names_after_a_run(self, method_name: str) -> tuple[str, ...]:
        """The keys of the same method on a coordinator that ran VMs inside a parent cgroup."""
        with short_tmpdir() as td, env(COPACK_PARENT_CGROUP="copack_lane0"):
            repo = make_repos(td / "repos")[0]
            coord = make_coord(td, "mock")
            try:
                coord.register("a00", repo, 140.0)
                coord.start()
                coord.acquire_hot("a00", timeout_s=30.0)
                coord.release("a00", PHASE_THINKING)
                cols = getattr(coord, method_name)()
                # The columns of the swap class and of the tuned settings are empty in a
                # mode that does not use them.
                self.assertNotIn(
                    "", [cols[k] for k in cols if k not in ras.ASWAP_COLUMNS and not k.startswith("tuned_")],
                    f"{method_name} of a real run has an empty value",
                )
                return tuple(cols)
            finally:
                coord.stop()

    def test_runtime_columns_names_its_keys_before_a_coordinator_exists(self) -> None:
        before = self._names_before_a_run("runtime_columns")
        self.assertEqual(before, ras.RUNTIME_COLUMNS)
        self.assertEqual(before, self._names_after_a_run("runtime_columns"))

    def test_parent_cgroup_columns_names_its_keys_before_a_coordinator_exists(self) -> None:
        before = self._names_before_a_run("parent_cgroup_columns")
        self.assertEqual(before, ras.PARENT_CGROUP_COLUMNS)
        self.assertEqual(before, self._names_after_a_run("parent_cgroup_columns"))

    def test_s10d_block_comes_from_the_argument_or_the_variable(self) -> None:
        self.assertEqual(ras.block_number(0), 0)
        self.assertEqual(ras.block_number(4), 4)
        with env(COPACK_BLOCK="3"):
            self.assertEqual(ras.block_number(0), 3)
            self.assertEqual(ras.block_number(4), 4)  # the argument wins
        for bad in ("0", "-1", "1.5", "zone-a"):
            with env(COPACK_BLOCK=bad), self.assertRaises(ValueError, msg=bad):
                ras.block_number(0)

    def test_s10e_end_cause_names_what_stopped_the_ramp(self) -> None:
        base = {"oom_kills": 0, "errors": 0, "ttft_p95_ms": 10.0, "makespan_s": 5.0}

        def cause(n: int = 10, causes: tuple[str, ...] = (), **over: float) -> str:
            return ras.cell_end_cause({**base, **over}, n, 90000.0, 900.0, list(causes))[0]

        self.assertEqual(cause(), "target_reached")
        self.assertEqual(cause(errors=1, causes=("rpc_timeout",)), "rpc_timeout")
        self.assertEqual(cause(oom_kills=1, errors=2), "oom_kill")
        self.assertEqual(cause(errors=4, causes=("admission_timeout",) * 3 + ("harness_error",)), "admission_timeout")
        self.assertEqual(cause(errors=4, causes=("rpc_timeout",) * 4), "rpc_timeout")
        self.assertEqual(cause(errors=4), "harness_error")
        self.assertEqual(cause(ttft_p95_ms=90000.0), "ttft_limit")
        self.assertEqual(cause(makespan_s=900.0), "step_timeout")
        from copack_agents.active_set import AdmissionTimeoutError

        self.assertEqual(ras.error_end_cause(AdmissionTimeoutError("x")), "admission_timeout")
        self.assertEqual(ras.error_end_cause(TimeoutError("x")), "rpc_timeout")
        self.assertEqual(ras.error_end_cause(RuntimeError("x")), "harness_error")
        self.assertIn("harness_error", ras.END_CAUSES)

    def test_s10e_harness_error_gives_an_exit_code_that_is_not_0(self) -> None:
        with short_tmpdir() as td, main_env(td):
            make_repos(td / "repos")
            argv = main_argv(td, "http://127.0.0.1:9", n_list="2,4")
            with patched(ras, run_step_n=fake_step(errors=2, causes=("harness_error",) * 2)):
                self.assertEqual(ras.main(argv), ras.EXIT_HARNESS_ERROR)
            _, rows = read_rows(td / "results" / "rows.csv")
            # The ramp stops at the first size, and the row says why.
            self.assertEqual([(r["fleet_n"], r["end_cause"]) for r in rows], [("2", "harness_error")])
            (td / "results" / "rows.csv").unlink()
            with patched(ras, run_step_n=fake_step(makespan_s=901.0)):
                self.assertEqual(ras.main(argv), 0)
            _, rows = read_rows(td / "results" / "rows.csv")
            self.assertEqual([(r["fleet_n"], r["end_cause"]) for r in rows], [("2", "step_timeout")])

    def test_s1_a_refused_row_is_kept_in_the_raw_folder(self) -> None:
        with short_tmpdir() as td, main_env(td):
            make_repos(td / "repos")
            # `mode` is no free text, so a match there refuses the row. It is not replaced.
            argv = main_argv(td, "http://127.0.0.1:9", n_list="2,4")
            real_step = fake_step()

            def leaky_step(**kw):
                metrics = real_step(**kw)
                if kw["n_agents"] == 2:
                    metrics["gpu_power_avg_w"] = "user@host"
                return metrics

            with patched(ras, run_step_n=leaky_step):
                self.assertEqual(ras.main(argv), ras.EXIT_ROW_REFUSED)
            kept = sorted((td / "raw" / "runs" / "DRY").glob("refused-row-*.json"))
            self.assertEqual(len(kept), 1)
            saved = json.loads(kept[0].read_text(encoding="utf-8"))
            self.assertEqual(saved["row"]["fleet_n"], 2)
            self.assertEqual(saved["row"]["gpu_power_avg_w"], "user@host")
            self.assertIn("gpu_power_avg_w", saved["reason"])
            # The next size still gets its row, and nothing of the refused row is in the results.
            _, rows = read_rows(td / "results" / "rows.csv")
            self.assertEqual([r["fleet_n"] for r in rows], ["4"])
            self.assertNotIn("user@host", (td / "results" / "rows.csv").read_text(encoding="utf-8"))

    def test_raw_folder_default_is_outside_results(self) -> None:
        with env(COPACK_RAW_DIR=""):
            raw = prov.raw_dir_for(REPO / "results" / "runs" / "DRY" / "x.csv", "DRY")
        self.assertEqual(raw, REPO / "raw" / "runs" / "DRY")
        for inside in (REPO / "results", REPO / "results" / "runs" / "DRY" / "raw"):
            with env(COPACK_RAW_DIR=str(inside)), self.assertRaises(ValueError):
                prov.raw_dir_for(REPO / "results" / "runs" / "DRY" / "x.csv", "DRY")

    def test_s9_a_vm_runtime_refuses_an_admit_order(self) -> None:
        with short_tmpdir() as td:
            for value in (True, False):
                coord = None
                try:
                    with self.assertRaises(ValueError, msg=str(value)) as ctx:
                        coord = make_coord(td, "mock", use_smart_admit_order=value)
                    self.assertIn("admit order", str(ctx.exception))
                finally:
                    if coord is not None:
                        coord.stop()
            self.assertFalse((td / "work").exists(), "the refusal came after the work folder was made")


class TestCleanup(unittest.TestCase):
    def test_m2_golden_is_built_again_and_old_snapshots_are_gone(self) -> None:
        with short_tmpdir() as td:
            repo = make_repos(td / "repos")[0]
            first = make_coord(td)
            tier = first._fc.cfg.guest_mem_mb
            first.stop()
            # What a killed run leaves in the same work folder.
            golden = td / "work" / "fc" / "golden" / f"tier_{tier}m"
            golden.mkdir(parents=True, exist_ok=True)
            (golden / "vmstate").write_bytes(b"STALE-FROM-A-KILLED-RUN")
            (golden / "mem.golden").write_bytes(b"STALE")
            old_snap = td / "work" / "fc" / "snapshots" / "a00"
            old_snap.mkdir(parents=True, exist_ok=True)
            (old_snap / "vmstate").write_bytes(b"STALE-AGENT")

            coord = make_coord(td)
            try:
                coord.register("a00", repo, 140.0)
                coord.start()
                self.assertNotEqual((golden / "vmstate").read_bytes(), b"STALE-FROM-A-KILLED-RUN")
                self.assertFalse((old_snap / "vmstate").exists() and (old_snap / "vmstate").read_bytes() == b"STALE-AGENT")
            finally:
                coord.stop()

    def test_m2_a_failure_before_the_fleet_leaves_nothing(self) -> None:
        with short_tmpdir() as td, StubLLM() as llm, env(**fake_host_env()):
            repos = make_repos(td / "repos")
            fds_before = len(os.listdir("/proc/self/fd"))
            with mock.patch.object(
                fcr.FCCoordinator, "build_golden_snapshot", side_effect=RuntimeError("the golden VM did not boot")
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    ras.run_step_n(
                        n_agents=4, turns_per_agent=2, mode="coloc_v24", base_url=llm.base_url,
                        model="stub-model", sandbox_ram_mb=384, repos=repos, work_dir=td / "work",
                        phase_map_path=str(td / "p.json"), phase_shm_path=str(td / "p.shm"),
                        io_gate_path=str(td / "g.shm"), nvme_mount=str(td), use_priority=True,
                        salt_scope="agent", target_rss_mb=140.0, idle_between_turns_s=0.05,
                        sandbox_runtime="mock", pytest_bin=fake_pytest(td),
                    )
            self.assertIn("golden VM did not boot", str(ctx.exception))
            time.sleep(0.3)  # a served socket's thread ends after its socket is closed
            left = [t.name for t in threading.enumerate() if t.name.startswith("fc-rpc-")]
            self.assertEqual(left, [])
            self.assertEqual(sorted(p.name for p in (td / "work").iterdir()), [])
            self.assertLessEqual(len(os.listdir("/proc/self/fd")), fds_before)

    def test_m2_sigterm_and_sighup_end_the_harness_through_its_cleanup(self) -> None:
        # The harness's own entry point, with the tree taken as clean for the check of added lines.
        entry = (
            "import sys\n"
            "import benchmarks.real_agent_provenance as p\n"
            "import benchmarks.real_agent_stress as r\n"
            "p.git_diff = r.git_diff = lambda repo_dir: ''\n"
            "sys.argv = ['real_agent_stress', *sys.argv[1:]]\n"
            "r.cli()\n"
        )
        for sig in (signal.SIGTERM, signal.SIGHUP):
            with short_tmpdir() as td, StubLLM() as llm:
                make_repos(td / "repos")
                record = td / "run-record.txt"
                argv = main_argv(td, llm.base_url, "--run-record", str(record), n_list="6")
                argv[argv.index("--turns") + 1] = "8"
                argv[argv.index("--idle-s") + 1] = "0.5"
                out = td / "console.txt"
                child_env = dict(os.environ, **fake_host_env(), PYTHONPATH=str(REPO), COPACK_RAW_DIR=str(td / "raw"))
                with out.open("w", encoding="utf-8") as console:
                    child = subprocess.Popen(
                        [sys.executable, "-u", "-c", entry, *argv],
                        cwd=str(REPO), env=child_env, stdout=console, stderr=subprocess.STDOUT,
                    )
                    try:
                        deadline = time.monotonic() + 30.0
                        while "=== Real-Agent" not in out.read_text(encoding="utf-8") and time.monotonic() < deadline:
                            self.assertIsNone(child.poll(), out.read_text(encoding="utf-8"))
                            time.sleep(0.05)
                        time.sleep(1.5)  # the fleet is in the middle of its turns
                        self.assertIsNone(child.poll(), out.read_text(encoding="utf-8"))
                        child.send_signal(sig)  # this test's own child, by its handle
                        code = child.wait(timeout=30.0)
                    finally:
                        if child.poll() is None:
                            child.kill()
                            child.wait(timeout=10.0)
                text = out.read_text(encoding="utf-8")
                self.assertEqual(code, 128 + sig, text)
                self.assertIn(f"INTERRUPTED by signal {int(sig)}", text)
                # Nothing of the step is left, and the record names what the step made.
                self.assertEqual(sorted(p.name for p in (td / "work").iterdir()), [], text)
                kinds = [line.split(" ", 1)[0] for line in record.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(kinds, ["cgroup", "work_dir"])
                self.assertFalse((td / "results" / "rows.csv").exists())

    def test_run_record_names_the_diff_slot_of_a_firecracker_step(self) -> None:
        with short_tmpdir() as td:
            record = td / "r.txt"
            ras.record_run_names(str(record), {"cgroup": "copack_colo/real_agent_x", "work_dir": "/w/run_x_n8"})
            ras.record_run_names(str(record), {"diff_slot": fcr.diff_slot_path("copack_colo/real_agent_x")})
            self.assertEqual(
                record.read_text(encoding="utf-8").splitlines(),
                ["cgroup copack_colo/real_agent_x", "work_dir /w/run_x_n8",
                 "diff_slot /dev/shm/copack_copack_colo_real_agent_x_diff.slot"],
            )
            cfg = fcr.build_fc_config(
                mock=False, cgroup_name="copack_colo/real_agent_x", sandbox_ram_mb=512, work_dir=td / "w",
                io_gate_path="", high_wm_frac=0.72, admit_cap_frac=0.82, overlay={},
            )
            self.assertEqual(cfg.paths.diff_ring_path, fcr.diff_slot_path("copack_colo/real_agent_x"))

    def test_s5_stop_waits_until_the_cgroup_is_empty(self) -> None:
        with short_tmpdir() as td:
            events = td / "cgroup.events"
            events.write_text("populated 1\nfrozen 0\n", encoding="utf-8")
            self.assertFalse(ras.wait_cgroup_empty(td, timeout_s=0.15))
            threading.Timer(0.1, lambda: events.write_text("populated 0\nfrozen 0\n", encoding="utf-8")).start()
            t0 = time.monotonic()
            self.assertTrue(ras.wait_cgroup_empty(td, timeout_s=3.0))
            self.assertLess(time.monotonic() - t0, 1.0)
            self.assertTrue(ras.wait_cgroup_empty(td / "absent", timeout_s=3.0))

    def test_s7_a_long_work_folder_is_refused_with_the_limit(self) -> None:
        with short_tmpdir() as td:
            from test_harness_fc_support import process_cgroup_root

            long_dir = td / ("w" * 90)
            for runtime in ("mock", "process"):
                coord = None
                try:
                    with process_cgroup_root(td / "cg"), self.assertRaises(ValueError, msg=runtime) as ctx:
                        coord = ras.CoLocatedSandboxCoordinator(
                            mode="coloc_v24", cgroup_name="hfc_test", sandbox_ram_mb=512,
                            work_dir=long_dir, daemon_script=Path("x"), python_bin=sys.executable,
                            pytest_bin=fake_pytest(td), sandbox_runtime=runtime,
                        )
                        coord.register("dev_000", make_repos(td / runtime)[0], 140.0)
                    self.assertIn("at most 107", str(ctx.exception))
                finally:
                    if coord is not None:
                        coord.stop()


class TestFirstWakeGuard(unittest.TestCase):
    """A burst of first wakes must not pass the memory cap."""

    CAP_MB = 384

    def _burst(self, td: Path, guard: bool | None, k: int = 4) -> tuple[float, int, dict]:
        repo = make_repos(td / "repos")[0]
        variables = {}
        if guard is not None:
            overlay = td / "o.json"
            overlay.write_text(json.dumps({"first_wake_guard": guard}), encoding="utf-8")
            variables["COPACK_FC_CONFIG"] = str(overlay)
        with env(**variables):
            coord = make_coord(td, "mock", ram_mb=self.CAP_MB)
        errors: list[str] = []
        # A VM gets its agent state some time after it was admitted. The pause
        # makes the four starts overlap on every machine, fast or slow.
        real_call = fcr._MockGuest.call

        def slow_init(guest, slot, req, timeout_s):
            if req.get("op") == "INIT":
                time.sleep(0.2)
            return real_call(guest, slot, req, timeout_s)

        patcher = mock.patch.object(fcr._MockGuest, "call", slow_init)
        patcher.start()
        self.addCleanup(patcher.stop)
        try:
            ids = [f"a{i:02d}" for i in range(k)]
            for aid in ids:
                coord.register(aid, repo, 140.0)
            coord.start()
            gate = threading.Barrier(k)

            def wake(aid: str) -> None:
                try:
                    gate.wait()
                    coord.acquire_hot(aid, timeout_s=30.0)
                    coord.release(aid, PHASE_THINKING)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{type(exc).__name__}: {exc}")

            threads = [threading.Thread(target=wake, args=(aid,)) for aid in ids]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=60.0)
            self.assertEqual(errors, [])
            for aid in ids:
                self.assertTrue(coord._slots[aid].has_run_turn, aid)
            return coord.cgroup.snapshot().memory_peak_mb, coord._fc.counters()["wake_guard_holds"], coord.cell_extra()
        finally:
            coord.stop()

    def test_s4_a_burst_of_first_wakes_stays_below_the_cap(self) -> None:
        with short_tmpdir() as td:
            peak, holds, extra = self._burst(td, None)  # the default
        self.assertLessEqual(peak, self.CAP_MB)
        self.assertGreater(holds, 0)
        self.assertEqual(extra["first_wake_guard"], 1)

    def test_s4_the_guard_can_be_switched_off_and_the_row_says_so(self) -> None:
        # With the switch off the guard holds nothing, the burst still finishes,
        # and cell_extra records the 0. Whether the burst then passes the cap
        # depends on the VM manager's own admission, so it is not asserted here.
        with short_tmpdir() as td:
            _peak, holds, extra = self._burst(td, False)
        self.assertEqual(holds, 0)
        self.assertEqual(extra["first_wake_guard"], 0)


if __name__ == "__main__":
    unittest.main()
