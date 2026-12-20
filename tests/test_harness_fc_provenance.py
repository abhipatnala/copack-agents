"""Common result columns, the leak check, the seed and the run-script switches."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import benchmarks.real_agent_provenance as prov
import benchmarks.real_agent_stress as ras

from test_harness_fc_support import (
    DF43D56_METRIC_COLUMNS,
    StubLLM,
    env,
    fake_host_env,
    fake_pytest,
    make_repos,
    short_tmpdir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_SCRIPTS = (
    "scripts/run_v24_true_concurrent_gpu.sh",
    "scripts/setup_real_agents_gpu.sh",
    "scripts/run_fc_colo_pathfinder.sh",
)

# The 30 common columns of the contract, written out here so that a change of
# the module's list cannot pass unseen.
CONTRACT_COLUMNS = (
    "schema run_id experiment_id harness commit dirty patch_sha harness_version server "
    "server_version fc_version model gpu_class host_class instance_type kernel seed hash_seed "
    "start_utc evict sched io_gate admit_order sandbox_runtime offload enforce_eager fleet_n "
    "workload_id workload_sha cell_extra"
).split()


def common(**cell):
    return prov.provenance("real_agent", 42, cell, server="vllm", model="m", repo_dir=REPO_ROOT)


class TestCommonColumns(unittest.TestCase):
    def test_thirty_columns_in_contract_order(self) -> None:
        self.assertEqual(len(CONTRACT_COLUMNS), 30)
        self.assertEqual(list(prov.COMMON_COLUMNS), CONTRACT_COLUMNS)
        with env(**fake_host_env()):
            row = common(evict="lru", offload=1, sched="fcfs", sandbox_runtime="mock", fleet_n=8,
                         cell_extra={"swap_gb": 0, "sandbox_ram_mb": 3072})
        self.assertEqual(list(row), CONTRACT_COLUMNS)
        self.assertEqual(row["schema"], "copack-results/1")
        self.assertRegex(row["run_id"], r"^real_agent-[0-9a-f]{16}$")
        self.assertRegex(row["commit"], r"^[0-9a-f]{40}$")
        self.assertRegex(row["start_utc"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(row["experiment_id"], "DRY")
        self.assertEqual((row["seed"], row["hash_seed"]), (42, "0"))
        self.assertEqual(row["cell_extra"], "sandbox_ram_mb=3072;swap_gb=0")
        self.assertEqual((row["dirty"] == 1), bool(row["patch_sha"]))
        # The fake switch: no value of this host is in the row.
        self.assertEqual(
            (row["kernel"], row["host_class"], row["instance_type"], row["gpu_class"]),
            ("0.0.0-test", "test", "test.none", "none"),
        )

    @staticmethod
    def _empty_patterns_file(folder: Path) -> Path:
        path = folder / "patterns.txt"
        path.write_text("", encoding="utf-8")  # an empty file is a valid patterns file
        return path

    def test_labels_come_from_the_environment_only(self) -> None:
        # fake_host_env() first: it names the commit in a tree with no .git. The labels are the real ones.
        # A planned id needs a patterns file. The test names its own, so that it needs none of the host.
        with short_tmpdir() as td, env(**fake_host_env()), \
                env(COPACK_PROVENANCE_FAKE="0", COPACK_HOST_CLASS="aws-metal", COPACK_INSTANCE_TYPE="g7.metal",
                    COPACK_GPU_CLASS="L4-24GB", COPACK_EXPERIMENT_ID="E07a",
                    COPACK_LEAK_PATTERNS_FILE=str(self._empty_patterns_file(td))):
            real_release = prov.platform.release
            prov.platform.release = lambda: "6.8.0-generic"
            try:
                row = common()
            finally:
                prov.platform.release = real_release
        self.assertEqual(
            (row["host_class"], row["instance_type"], row["gpu_class"], row["experiment_id"], row["kernel"]),
            ("aws-metal", "g7.metal", "L4-24GB", "E07a", "6.8.0-generic"),
        )

    def test_enforce_eager_column(self) -> None:
        with env(**fake_host_env()):
            with env(COPACK_ENFORCE_EAGER="0"):
                self.assertEqual(common()["enforce_eager"], 0)
            with env(COPACK_ENFORCE_EAGER="1"):
                self.assertEqual(common()["enforce_eager"], 1)
                row = prov.provenance("real_agent", 1, {}, server="none", repo_dir=REPO_ROOT)
                self.assertEqual(row["enforce_eager"], 0)

    def test_no_clone_is_a_clear_error(self) -> None:
        # The ceiling keeps git from finding a clone above the temporary directory.
        with short_tmpdir() as td, env(**fake_host_env()), env(GIT_CEILING_DIRECTORIES=str(td.resolve().parent)), \
                mock.patch.dict(os.environ):
            os.environ.pop("COPACK_COMMIT", None)  # no clone and no commit from the environment
            with self.assertRaises(RuntimeError) as ctx:
                prov.provenance("real_agent", 1, {}, repo_dir=td.resolve())
            self.assertIn("git could not read the clone", str(ctx.exception))
            self.assertIn("COPACK_COMMIT", str(ctx.exception))
            # A tree with no clone takes the commit from the environment, as a kit's tree does.
            os.environ.update(COPACK_COMMIT="cd" * 20, COPACK_PATCH_SHA="")
            row = prov.provenance("real_agent", 1, {}, repo_dir=td.resolve())
            self.assertEqual((row["commit"], row["dirty"], row["patch_sha"]), ("cd" * 20, 0, ""))

    def test_cell_extra_rules(self) -> None:
        self.assertEqual(prov.format_cell_extra({"b": 1, "a": "x"}), "a=x;b=1")
        for bad in ({"Bad": 1}, {"a": "x;y"}, {"a": "x=y"}, {"a": "1,2"}):
            with self.assertRaises(ValueError):
                prov.format_cell_extra(bad)

    def test_sanitize_error(self) -> None:
        text = prov.sanitize_error("open /home/someone/run/x.sock failed " + "y" * 300)
        self.assertNotIn("/home", text)
        self.assertIn("<path>", text)
        self.assertEqual(len(text), 160)


class TestLeakCheck(unittest.TestCase):
    def test_generic_patterns_refuse_host_values(self) -> None:
        with env(**fake_host_env()):
            # The resource-id and private-host-name shapes have no example here:
            # the commit guard refuses such a string in a tracked file.
            for bad in ("/home/user/x", "/mnt/nvme/y", "node.cluster.internal", "someone@example.org",
                        "1234" + "5678" + "9012"):  # 12 digits, built from parts
                with self.assertRaises(ValueError, msg=bad) as ctx:
                    prov.provenance("real_agent", 1, {}, model=bad, repo_dir=REPO_ROOT)
                self.assertIn("nothing was written", str(ctx.exception))

    def test_site_patterns_come_from_a_file_at_run_time(self) -> None:
        marker = "zzsitemarker7"  # made up for this test
        with short_tmpdir() as td, env(**fake_host_env()):
            row = prov.provenance("real_agent", 1, {}, model=f"model-{marker}", repo_dir=REPO_ROOT)
            self.assertIn(marker, row["model"])  # no file: only the generic patterns apply

            deny = td / "deny.txt"
            deny.write_text(f"# site patterns\n\n{marker}\nkern[0-9]+site\n", encoding="utf-8")
            with env(COPACK_LEAK_PATTERNS_FILE=str(deny)):
                # The shared loader: the tracked list, then one pattern for each pattern line of the file.
                self.assertEqual(len(prov.leak_patterns()), len(prov.LEAK_PATTERNS) + 2)
                with self.assertRaises(ValueError) as ctx:
                    prov.provenance("real_agent", 1, {}, model=f"model-{marker}", repo_dir=REPO_ROOT)
                # The error names the pattern by its place in the file, not by its text.
                self.assertIn("run-time pattern 1", str(ctx.exception))
                self.assertNotIn(marker, str(ctx.exception))
                with self.assertRaises(ValueError):
                    prov.check_row({"kernel": "6.1.0-kern42site"})
                # A number is checked as the text that the file holds.
                prov.check_row({"kernel": "6.1.0-generic", "n": 12345678901, "x": 1702345678.123456})
                # The shared rule refuses a flag: a row holds 1 or 0 in its place.
                with self.assertRaises(ValueError):
                    prov.check_row({"kernel": "6.1.0-generic", "ok": True})
                with self.assertRaises(ValueError):
                    prov.check_row({"kernel": "6.1.0-generic", "n": int("1234" + "5678" + "9012")})
                # A comment line is not a pattern.
                prov.check_row({"model": "site patterns"})

            with env(COPACK_LEAK_PATTERNS_FILE=str(td / "moved.txt")):
                with self.assertRaises(ValueError) as ctx:
                    prov.check_row({"model": "m"})
                self.assertIn("COPACK_LEAK_PATTERNS_FILE", str(ctx.exception))

    def test_tracked_patterns_are_valid(self) -> None:
        self.assertEqual(len(prov.LEAK_PATTERNS), 14)  # the tracked list of the shared module
        for pat in prov.LEAK_PATTERNS:
            re.compile(pat)


class TestCsvWriter(unittest.TestCase):
    def _row(self, **metrics):
        with env(**fake_host_env()):
            return {**common(fleet_n=4), **metrics}

    def test_append_checks_header_and_leaks(self) -> None:
        with short_tmpdir() as td:
            out = td / "runs" / "DRY" / "r.csv"
            prov.append_row(out, self._row(makespan_s=1.5, first_error=""))
            # A row value is one line by the shared rule, so the text holds a comma and quotes only.
            prov.append_row(out, self._row(makespan_s=2.5, first_error="it, \"quoted\" line"))
            with self.assertRaises(ValueError):
                prov.append_row(out, self._row(makespan_s=2.5, first_error="two\nlines"))
            with out.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(list(rows[0])[:30], CONTRACT_COLUMNS)
            self.assertEqual(rows[1]["first_error"], "it, \"quoted\" line")
            before = out.read_bytes()

            with self.assertRaises(ValueError) as ctx:
                prov.append_row(out, self._row(makespan_s=1.0, first_error="", extra_col=1))
            self.assertIn("another header", str(ctx.exception))
            with self.assertRaises(ValueError):
                prov.append_row(out, self._row(makespan_s=1.0, first_error="see /home/u/log"))
            with self.assertRaises(ValueError):
                prov.append_row(out, {"mode": "x", **self._row()})  # common columns not first
            self.assertEqual(out.read_bytes(), before)

            fresh = td / "runs" / "DRY" / "leak.csv"
            with self.assertRaises(ValueError):
                prov.append_row(fresh, self._row(first_error="/tmp/x"))
            self.assertFalse(fresh.exists())

    def test_overlay_copy_is_leak_checked(self) -> None:
        with short_tmpdir() as td:
            self.assertEqual(prov.save_fc_config_copy(td, "", ""), "")
            name = prov.save_fc_config_copy(td / "out", "0123456789abcdef", '{"swap_max_mb": 16384}')
            self.assertEqual(name, "fc-config-0123456789abcdef.json")
            self.assertEqual((td / "out" / name).read_text(), '{"swap_max_mb": 16384}')
            with self.assertRaises(ValueError):
                prov.save_fc_config_copy(td / "out", "ffff456789abcdef", '{"paths": {"kernel_path": "/home/u/k"}}')
            self.assertEqual(len(list((td / "out").iterdir())), 1)


class TestHarnessMain(unittest.TestCase):
    def test_main_writes_rows_with_seed_and_cell(self) -> None:
        from test_harness_fc_support import main_env

        with short_tmpdir() as td, StubLLM() as llm, main_env(td):
            make_repos(td / "repos")
            overlay = td / "cell.json"
            overlay.write_text(json.dumps({"swap_max_mb": 1024, "reaper": True}), encoding="utf-8")
            sha = hashlib.sha256(overlay.read_bytes()).hexdigest()[:16]
            out = td / "results" / "runs" / "DRY" / "real_agent.csv"
            argv = [
                "--base-url", llm.base_url, "--model", "stub-model", "--server", "none",
                "--mode", "coloc_v24", "--priority", "--sandbox-runtime", "mock",
                "--n-list", "2,3", "--turns", "2", "--idle-s", "0.05", "--sandbox-ram-mb", "384",
                "--seed", "7", "--repos-dir", str(td / "repos"), "--work-dir", str(td / "work"),
                "--phase-map", str(td / "p.json"), "--phase-shm", str(td / "p.shm"),
                "--io-gate", str(td / "g.shm"), "--nvme-mount", str(td),
                "--pytest-bin", fake_pytest(td), "--out-csv", str(out),
            ]
            with env(COPACK_FC_CONFIG=str(overlay)):
                self.assertEqual(ras.main(argv), 0)
            with out.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                header = reader.fieldnames
            self.assertEqual(header[:30], CONTRACT_COLUMNS)
            self.assertEqual(
                tuple(header[30:]),
                DF43D56_METRIC_COLUMNS
                + ("ttft_degradation_x", "tool_degradation_x")
                + ras.PARENT_CGROUP_COLUMNS
                + ras.RUNTIME_COLUMNS
                + ("end_cause",),
            )
            self.assertEqual(header, ras.row_columns())
            self.assertEqual([r["end_cause"] for r in rows], ["target_reached"] * 2)
            self.assertEqual([r["fleet_n"] for r in rows], ["2", "3"])
            self.assertNotEqual(rows[0]["run_id"], rows[1]["run_id"])
            for r in rows:
                self.assertEqual((r["harness"], r["seed"], r["hash_seed"]), ("real_agent", "7", "0"))
                self.assertEqual((r["sandbox_runtime"], r["server"], r["enforce_eager"]), ("mock", "none", "0"))
                self.assertEqual((r["evict"], r["sched"], r["io_gate"], r["admit_order"], r["offload"]),
                                 ("auto_belady", "vft", "1", "none", "1"))
                self.assertEqual(r["workload_id"], f"real_agent-n{r['fleet_n']}-s7")
                self.assertEqual(r["kernel"], "0.0.0-test")
                self.assertEqual(r["errors"], "0", r["first_error"])
                extra = dict(kv.split("=") for kv in r["cell_extra"].split(";"))
                self.assertEqual(extra["fc_config"], sha)
                self.assertEqual((extra["sandbox_ram_mb"], extra["swap_gb"]), ("384", "1"))
                self.assertEqual((extra["turns"], extra["salt_scope"], extra["fc_reaper"]), ("2", "agent", "1"))
                self.assertEqual(list(extra), sorted(extra))
            # The overlay copy and, for a dirty tree, the patch are beside the results.
            self.assertEqual(
                json.loads((out.parent / f"fc-config-{sha}.json").read_text()), json.loads(overlay.read_text())
            )
            patches = list(out.parent.glob("patch-*.diff"))
            self.assertEqual(len(patches), int(rows[0]["dirty"]))
            if patches:
                self.assertEqual(patches[0].name, f"patch-{rows[0]['patch_sha']}.diff")

    def test_firecracker_without_kvm_stops_main_before_any_run(self) -> None:
        import benchmarks.fc_sandbox_runtime as fcr
        from test_harness_fc_support import patched

        with short_tmpdir() as td, env(**fake_host_env()), patched(fcr, KVM_DEVICE=str(td / "no-kvm")):
            out = td / "r.csv"
            with self.assertRaises(fcr.SandboxRuntimeUnavailable) as ctx:
                ras.main(["--mode", "coloc_v24", "--sandbox-runtime", "firecracker", "--n-list", "2",
                          "--repos-dir", str(td / "absent"), "--work-dir", str(td / "work"),
                          "--io-gate", str(td / "g.shm"), "--phase-shm", str(td / "p.shm"),
                          "--out-csv", str(out)])
            self.assertIn("KVM", str(ctx.exception))
            self.assertEqual(sorted(p.name for p in td.iterdir()), [])  # nothing was created

    def test_a_refused_label_stops_main_before_any_run(self) -> None:
        with short_tmpdir() as td, env(**fake_host_env()), \
                env(COPACK_PROVENANCE_FAKE="0", COPACK_HOST_CLASS="/home/me"):
            make_repos(td / "repos")
            out = td / "r.csv"
            with self.assertRaises(ValueError):
                ras.main(["--mode", "coloc_v24", "--server", "none", "--sandbox-runtime", "mock",
                          "--n-list", "2", "--repos-dir", str(td / "repos"), "--work-dir", str(td / "work"),
                          "--out-csv", str(out)])
            self.assertFalse(out.exists())
            self.assertFalse((td / "work").exists())


class TestRunScripts(unittest.TestCase):
    def test_scripts_carry_the_seed_hash_seed_and_eager_switch(self) -> None:
        for rel in RUN_SCRIPTS:
            path = REPO_ROOT / rel
            text = path.read_text(encoding="utf-8")
            subprocess.run(["bash", "-n", str(path)], check=True)
            for needed in (
                'SEED="${COPACK_SEED:-42}"',
                "export PYTHONHASHSEED=0",
                'export COPACK_ENFORCE_EAGER="${COPACK_ENFORCE_EAGER:-1}"',
                'EAGER_FLAG="--enforce-eager"',
                '"PYTHONHASHSEED=0"',
                '"COPACK_ENFORCE_EAGER=$COPACK_ENFORCE_EAGER"',
                'sudo env "${COPACK_ENV[@]}"',
                '--seed "$SEED"',
                "results/runs/${COPACK_EXPERIMENT_ID}",
            ):
                self.assertIn(needed, text, f"{rel}: {needed}")
            # The flag reaches vLLM through the switch only, and the hash seed is
            # set before the server starts.
            self.assertNotRegex(text, r"(?m)^\s*--enforce-eager\b", rel)
            self.assertNotIn("sudo PYTHONPATH=", text, rel)
            self.assertLess(text.index("export PYTHONHASHSEED=0"), text.index("vllm serve "), rel)
            serve = text[text.rindex("vllm serve "):]
            self.assertIn("$EAGER_FLAG >", serve[: serve.index("&\n")], rel)

    def test_eager_switch_of_the_scripts(self) -> None:
        # Run the switch lines of each script as they are written.
        for rel in RUN_SCRIPTS:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            start = text.index('export COPACK_ENFORCE_EAGER=')
            block = text[start: text.index("fi\n", start) + 3]
            for value, want in (("", "--enforce-eager"), ("1", "--enforce-eager"), ("0", "")):
                script = (f'COPACK_ENFORCE_EAGER="{value}"\n' if value else "unset COPACK_ENFORCE_EAGER\n")
                script += "set -eu\n" + block + 'printf "%s" "$EAGER_FLAG"\n'
                got = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout
                self.assertEqual(got, want, f"{rel} with COPACK_ENFORCE_EAGER={value!r}")


if __name__ == "__main__":
    unittest.main()
