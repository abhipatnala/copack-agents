"""More edge cases of the firecracker runtime and of its run scripts.

All run in mock, with folders in place of the cgroup tree and the
shared-memory folder.
The scripts are read, and single blocks of them are run with their fixed
paths moved into the test's folder. No script runs as a whole.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import unittest
from pathlib import Path

import benchmarks.fc_sandbox_runtime as fcr
import benchmarks.real_agent_provenance as prov
import benchmarks.real_agent_stress as ras

from test_harness_fc_review import fake_step, main_argv, must_not_run, read_rows
from test_harness_fc_support import StubLLM, env, fake_pytest, main_env, make_repos, patched, short_tmpdir

# The repository that holds the code under test.
REPO = Path(ras.__file__).resolve().parents[1]
PATHFINDER = "scripts/run_fc_colo_pathfinder.sh"
OLDER_SCRIPTS = ("scripts/run_v24_true_concurrent_gpu.sh", "scripts/setup_real_agents_gpu.sh")
ALL_SCRIPTS = (*OLDER_SCRIPTS, PATHFINDER)

# Made-up values, built from parts, so that no file holds an address or an account number.
ADDRESS = ".".join(["10", "2", "3", "4"])
ACCOUNT_12 = "1234" + "5678" + "9012"
ACCOUNT_GROUPED = "-".join(["1234", "5678", "9012"])


def script_text(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def script_code(rel: str) -> str:
    """The script without its comment lines."""
    return "\n".join(line for line in script_text(rel).splitlines() if not line.lstrip().startswith("#"))


def block(text: str, first: str, last: str) -> str:
    """The lines of a script from the one that holds `first` to the one that holds `last`."""
    start = text.rindex("\n", 0, text.index(first)) + 1
    end = text.index("\n", text.index(last, start) + len(last) - 1) + 1
    return text[start:end]


def run_bash(script: str, **variables: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + script],
        capture_output=True, text=True, check=False, env={**os.environ, **variables},
    )


class TestEndCause(unittest.TestCase):
    """A row never says target_reached when an agent failed or was OOM-killed."""

    BASE = {
        "oom_kills": 0, "errors": 0, "ttft_p95_ms": 10.0, "makespan_s": 5.0,
        "turns_per_agent": 3, "completed_turns": 30, "verified_agents": 10,
    }

    def cause(self, n: int = 10, causes: tuple[str, ...] = (), **over: float) -> str:
        value = ras.cell_end_cause({**self.BASE, **over}, n, 90000.0, 900.0, list(causes))[0]
        self.assertIn(value, ras.END_CAUSES)
        return value

    def test_b1_any_failed_agent_or_oom_kill_ends_the_cell(self) -> None:
        self.assertEqual(self.cause(), "target_reached")
        # One failed agent of ten is below the old tolerance of a fifth of the fleet.
        self.assertEqual(self.cause(errors=1, causes=("rpc_timeout",)), "rpc_timeout")
        self.assertEqual(self.cause(errors=1), "harness_error")
        self.assertEqual(self.cause(errors=2, causes=("admission_timeout", "rpc_timeout", "admission_timeout")), "admission_timeout")
        # A cause that is not in the closed list never reaches the row.
        self.assertEqual(self.cause(errors=1, causes=("something else", "target_reached")), "harness_error")
        # Any OOM kill, with or without an error, in a small or a large fleet.
        self.assertEqual(self.cause(oom_kills=1), "oom_kill")
        self.assertEqual(self.cause(n=32, oom_kills=4, errors=2, causes=("rpc_timeout",) * 2), "oom_kill")
        # Every turn of every agent answered and verified, or it is no target_reached.
        self.assertEqual(self.cause(completed_turns=29), "harness_error")
        self.assertEqual(self.cause(verified_agents=9), "harness_error")
        self.assertEqual(self.cause(ttft_p95_ms=90000.0), "ttft_limit")
        self.assertEqual(self.cause(makespan_s=900.0), "step_timeout")

    def test_b1_the_ramp_stops_at_the_first_cell_that_did_not_reach_its_target(self) -> None:
        with short_tmpdir() as td, main_env(td):
            make_repos(td / "repos")
            clean = fake_step()
            one_failed = fake_step(errors=1, causes=("rpc_timeout",))

            def step(**kw):
                return (one_failed if kw["n_agents"] == 20 else clean)(**kw)

            with patched(ras, run_step_n=step):
                self.assertEqual(ras.main(main_argv(td, "http://127.0.0.1:9", n_list="10,20,40")), 0)
            _, rows = read_rows(td / "results" / "rows.csv")
            self.assertEqual(
                [(r["fleet_n"], r["end_cause"]) for r in rows], [("10", "target_reached"), ("20", "rpc_timeout")]
            )

    def test_b1_a_fleet_whose_every_agent_failed_does_not_say_target_reached(self) -> None:
        # Nothing answers at the address, so no turn gets an LLM reply.
        with short_tmpdir() as td, main_env(td):
            make_repos(td / "repos")
            console = io.StringIO()
            with contextlib.redirect_stdout(console):
                code = ras.main(main_argv(td, "http://127.0.0.1:9", n_list="2,4"))
            _, rows = read_rows(td / "results" / "rows.csv")
            self.assertEqual(len(rows), 1, "the ramp went on after a cell with failed agents")
            row = rows[0]
            self.assertEqual((row["errors"], row["completed_turns"]), ("2", "0"))
            self.assertNotEqual(row["end_cause"], "target_reached")
            self.assertIn(row["end_cause"], ras.END_CAUSES)
            self.assertEqual(code, ras.EXIT_HARNESS_ERROR if row["end_cause"] == "harness_error" else 0)
            self.assertIn(f"errors=2 end_cause={row['end_cause']}", console.getvalue())


class TestLeakRule(unittest.TestCase):
    """No address and no account number under results/."""

    def test_b4_row_check_refuses_an_address_and_the_grouped_account_form(self) -> None:
        refused = (
            (ADDRESS, "an IPv4 address"),
            (f"refused by {ADDRESS}.", "an IPv4 address"),  # an address before a full stop
            (f"{ADDRESS}.5", "an IPv4 address"),  # five dotted numbers
            (f"node={ADDRESS}", "an IPv4 address"),
            ("127.0.0.1.5", "an IPv4 address"),
            # The shared module names a tracked rule by its expression.
            (ACCOUNT_GROUPED, prov.GROUPED_ACCOUNT_RULE),
            (ACCOUNT_GROUPED.replace("-", " "), prov.GROUPED_ACCOUNT_RULE),
            (ACCOUNT_12, "[0-9]{12}"),
            (f"owner_{ACCOUNT_12}", "[0-9]{12}"),
        )
        for value, name in refused:
            with self.assertRaises(ValueError, msg=value) as ctx:
                prov.check_row({"host_class": value})
            self.assertIn(name, str(ctx.exception), value)
            self.assertNotIn(value, str(ctx.exception))
        for value in (
            "127.0.0.1", "0.0.0.0", "http 127.0.0.1.", "1-2-3-4", "0.35.0", "6.8.0-1021-generic",
            "2026-12-19T03:11:15Z", f"{ACCOUNT_12}7", "1234-5678",
        ):
            prov.check_row({"host_class": value})
        # The shared rule is stricter in two places: a part above 255 is still an address, and a
        # decimal with more than 6 places is refused in a string.
        for value in ("999.1.2.3", f"0.{ACCOUNT_12}"):
            with self.assertRaises(ValueError, msg=value):
                prov.check_row({"host_class": value})

    def test_b4_free_text_loses_the_address_and_keeps_its_row(self) -> None:
        other = ".".join(["10", "9", "8", "7"])
        self.assertEqual(prov.sanitize_error(f"peer {ADDRESS}, then {other}."), "peer <ip>, then <ip>.")
        self.assertEqual(prov.sanitize_error("no reply from 127.0.0.1."), "no reply from 127.0.0.1.")
        self.assertEqual(prov.sanitize_error(f"account {ACCOUNT_GROUPED} is over quota"), "<redacted>")

    def test_b4_overlay_copy_and_diff_refuse_them_too(self) -> None:
        with short_tmpdir() as td:
            for value in (f"see {ADDRESS}", ACCOUNT_GROUPED):
                cell = td / "cell.json"
                cell.write_text(json.dumps({"backend": value}), encoding="utf-8")
                with env(COPACK_FC_CONFIG=str(cell)), self.assertRaises(ValueError, msg=value) as ctx:
                    fcr.load_fc_overlay()
                self.assertIn("leak pattern", str(ctx.exception))
                with self.assertRaises(ValueError, msg=value):
                    prov.check_diff(f"--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n+note = '{value}'\n")
        prov.check_diff("--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n+host = '127.0.0.1'\n+version = '0.35.0'\n-old = 1\n")


class TestPreflight(unittest.TestCase):
    def _refused(self, td: Path, word: str, *extra: str, **variables: str) -> None:
        fake_pytest(td)  # the test's own stand-in, made before the listing
        before = sorted(p.name for p in td.iterdir())
        with main_env(td), env(**variables), patched(ras, run_step_n=must_not_run):
            for flag in ((), ("--preflight",)):
                with self.assertRaises((ValueError, RuntimeError), msg=f"{word} {flag}") as ctx:
                    ras.main(main_argv(td, "http://127.0.0.1:9", *extra, *flag))
                self.assertIn(word, str(ctx.exception))
        self.assertEqual(sorted(p.name for p in td.iterdir()), before, "the check made something")

    def test_b5_a_given_fleet_list_holds_fleet_sizes_only(self) -> None:
        with short_tmpdir() as td:
            make_repos(td / "repos")
            for bad in ("", ",", " ", "2,,4", "08", "8,", "0", "two", "-4", "4.0"):
                argv_extra = ("--n-list", bad) if not bad.startswith("-") else (f"--n-list={bad}",)
                self._refused(td, "--n-list must hold fleet sizes", *argv_extra)
            self.assertEqual(ras.n_sequence("8, 32", 8, 2048), [8, 32])
            # No list given: the default ramp, as before.
            self.assertEqual(ras.n_sequence(None, 8, 32), [8, 16, 24, 32])

    def test_b7_folders_and_the_pytest_program_are_checked_with_nothing_made(self) -> None:
        with short_tmpdir() as td:
            make_repos(td / "repos")
            a_file = td / "a_file"
            a_file.write_text("x", encoding="utf-8")
            self._refused(td, "the work folder (--work-dir) cannot be made", "--work-dir", str(a_file / "work"))
            self._refused(td, "the raw folder (COPACK_RAW_DIR) cannot be made", COPACK_RAW_DIR=str(a_file / "raw"))
            self._refused(
                td, "the folder of the results file (--out-csv) cannot be made",
                "--out-csv", str(a_file / "results" / "rows.csv"),
            )
            self._refused(td, "the pytest program of the sandboxes is missing", "--pytest-bin", str(td / "absent"))
            locked = td / "locked"
            locked.mkdir()
            locked.chmod(0o500)
            try:
                if not os.access(locked, os.W_OK):  # root can write everywhere
                    self._refused(td, "no write access", "--work-dir", str(locked / "work"))
            finally:
                locked.chmod(0o700)

    def test_b7_process_runtime_with_a_parent_cgroup_needs_cgroup_v2(self) -> None:
        import benchmarks.fc_host_guard as guard

        with short_tmpdir() as td:
            make_repos(td / "repos")
            v1 = td / "cg1"
            v1.mkdir()
            argv = main_argv(td, "http://127.0.0.1:9", "--preflight", runtime="process")
            with main_env(td), env(COPACK_PARENT_CGROUP="copack_colo"), patched(guard, CGROUP_ROOT=str(v1)):
                with patched(ras, run_step_n=must_not_run), self.assertRaises(RuntimeError) as ctx:
                    ras.main(argv)
            self.assertIn("cgroup v2 is not mounted", str(ctx.exception))

    def test_b7_a_refused_row_does_not_stop_the_run_when_the_raw_folder_fails(self) -> None:
        with short_tmpdir() as td, main_env(td):
            make_repos(td / "repos")
            leaky = fake_step(gpu_power_avg_w="user@host")

            def no_raw(*args, **kwargs):
                raise NotADirectoryError(20, "Not a directory")

            console = io.StringIO()
            with patched(ras, run_step_n=leaky, save_refused_row=no_raw), contextlib.redirect_stdout(console):
                self.assertEqual(ras.main(main_argv(td, "http://127.0.0.1:9", n_list="2")), ras.EXIT_ROW_REFUSED)
            self.assertIn("Its only copy is the JSON above this line.", console.getvalue())
            self.assertIn('"gpu_power_avg_w": "user@host"', console.getvalue())

    def test_b2_install_checks_can_wait_for_the_install(self) -> None:
        # The setup script checks everything else first, then installs pytest and the repositories.
        with short_tmpdir() as td:
            argv = main_argv(td, "http://127.0.0.1:9", "--preflight", "--no-install-checks", "--pytest-bin", str(td / "absent"))
            argv[argv.index("--repos-dir") + 1] = str(td / "no-repos-yet")
            before = sorted(p.name for p in td.iterdir())
            with main_env(td), patched(ras, run_step_n=must_not_run):
                self.assertEqual(ras.main(argv), 0)
                # Every other check still runs.
                with env(COPACK_ENFORCE_EAGER="true"), self.assertRaises(ValueError):
                    ras.main(argv)
                # A run itself needs what the install brings.
                argv.remove("--preflight")
                with self.assertRaises(ValueError) as ctx:
                    ras.main(argv)
                self.assertIn("--no-install-checks is for --preflight only", str(ctx.exception))
            self.assertEqual(sorted(p.name for p in td.iterdir()), before)

    def test_overlay_may_not_move_a_folder_of_the_step(self) -> None:
        with short_tmpdir() as td:
            make_repos(td / "repos")
            for key in ("golden_dir", "snapshots_dir", "work_dir", "sockets_dir", "diff_ring_path"):
                cell = td / "cell.json"
                cell.write_text(json.dumps({"paths": {key: str(td / "moved")}}), encoding="utf-8")
                self._refused(td, f"paths.{key} is a folder or a file of the step", COPACK_FC_CONFIG=str(cell))
            cell.write_text(json.dumps({"paths": {"kernel_path": "/opt/x/vmlinux", "bin_dir": "/opt/x/bin"}}), encoding="utf-8")
            with main_env(td), env(COPACK_FC_CONFIG=str(cell)):
                self.assertEqual(ras.main(main_argv(td, "http://127.0.0.1:9", "--preflight")), 0)


class TestHostGuard(unittest.TestCase):
    def test_b8_host_check_refuses_a_diff_slot_of_an_earlier_run(self) -> None:
        import benchmarks.fc_host_guard as guard

        with short_tmpdir() as td:
            shm, cg, proc = td / "shm", td / "cg", td / "proc"
            for p in (shm, cg, proc):
                p.mkdir()
            (cg / "cgroup.controllers").write_text("memory\n", encoding="utf-8")
            (shm / "vllm_offload_1.mmap").write_text("x", encoding="utf-8")
            guard.require_no_diff_slot(str(shm))
            (shm / "copack_copack_colo_real_agent_coloc_v24_n2_1700000002_diff.slot").write_text("x", encoding="utf-8")
            with self.assertRaises(guard.HostNotReady) as ctx:
                guard.require_no_diff_slot(str(shm))
            text = str(ctx.exception)
            self.assertIn("1 diff slot(s) of an earlier run", text)
            for part in ("sudo env PYTHONPATH=", "fc_host_guard cleanup", "--record", "--parent", "--work-root"):
                self.assertIn(part, text)
            out, err = io.StringIO(), io.StringIO()
            with env(COPACK_CGROUP_ROOT=str(cg)), patched(guard, SHM_DIR=str(shm), PROC_DIR=str(proc)):
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    self.assertEqual(guard.main(["host-check"]), 1)
            self.assertIn("HOST-CHECK FAILED: 1 diff slot(s)", err.getvalue())
            self.assertTrue((shm / "copack_copack_colo_real_agent_coloc_v24_n2_1700000002_diff.slot").exists())

    def test_b10_guard_needs_the_work_root_and_the_record_s_own_parent(self) -> None:
        import benchmarks.fc_host_guard as guard

        with short_tmpdir() as td:
            cg, work = td / "cg", td / "work"
            for p in (cg / "copack_colo" / "real_agent_a", cg / "lane_b" / "llm", work / "run_coloc_v24_n8"):
                p.mkdir(parents=True)
            (cg / "lane_b" / "llm" / "cgroup.kill").write_text("", encoding="utf-8")
            record = td / "run-record.txt"
            record.write_text(f"cgroup copack_colo/real_agent_a\nwork_dir {work}/run_coloc_v24_n8\n", encoding="utf-8")

            # Without --work-root no folder goes, and the guard says so.
            problems = guard.cleanup_recorded(record, "copack_colo", cgroup_root=str(cg))
            self.assertTrue((work / "run_coloc_v24_n8").is_dir())
            self.assertEqual(problems, ["record: run_coloc_v24_n8 was left alone, because --work-root was not given"])

            # The record of one lane with the parent of another: nothing is touched.
            out, err = io.StringIO(), io.StringIO()
            (cg / "copack_colo" / "real_agent_a").mkdir()
            with env(COPACK_CGROUP_ROOT=str(cg)), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = guard.main(["cleanup", "--record", str(record), "--parent", "lane_b", "--work-root", str(work)])
            self.assertEqual(code, 1)
            self.assertIn("names no cgroup below the parent lane_b", err.getvalue())
            self.assertEqual((cg / "lane_b" / "llm" / "cgroup.kill").read_text(encoding="utf-8"), "")
            self.assertTrue((cg / "copack_colo" / "real_agent_a").is_dir())
            self.assertTrue((work / "run_coloc_v24_n8").is_dir())

            # With both, the record's own run goes.
            self.assertEqual(guard.cleanup_recorded(record, "copack_colo", cgroup_root=str(cg), work_root=str(work)), [])
            self.assertFalse((work / "run_coloc_v24_n8").exists())


class TestScripts(unittest.TestCase):
    def test_b2_b9_nothing_is_installed_stopped_removed_or_made_before_the_checks(self) -> None:
        for rel in ALL_SCRIPTS:
            subprocess.run(["bash", "-n", str(REPO / rel)], check=True)
            code = script_code(rel)
            last_check = code.rindex("--preflight")
            head = code[:last_check]
            for word in ("pkill", "rm -", "rmdir", "trap ", "exec >", "tee -a", "cgroup.kill"):
                self.assertNotIn(word, head, f"{rel}: '{word}' comes before the last check")
            for word in ("trap ", "exec > >(tee -a", "mkdir -p \"$KV_DIR\" \"$OUT_DIR\" \"$RAW_DIR\""):
                self.assertIn(word, code[last_check:], f"{rel}: '{word}' must come after the last check")
            first_check = code.index("--preflight")
            for word in ("mkdir", "pip install", "git clone"):
                self.assertNotIn(word, code[:first_check], f"{rel}: '{word}' comes before the first check")
        setup = script_code("scripts/setup_real_agents_gpu.sh")
        # The install waits for the checks that need no install, and the full checks follow it.
        self.assertLess(setup.index("--preflight --no-install-checks"), setup.index("pip install"))
        self.assertLess(setup.index("git clone"), setup.rindex("--preflight"))
        self.assertLess(setup.rindex("--preflight"), setup.index("trap cleanup_vllm EXIT"))

    def test_b3_a_leftover_of_another_run_stops_the_pathfinder(self) -> None:
        text = script_text(PATHFINDER)
        code = script_code(PATHFINDER)
        serve = code.index("exec vllm serve ")
        for check in ("compgen -G '/dev/shm/vllm_offload_*.mmap*'", 'find "$KV_DIR" -mindepth 1 -type f -print -quit',
                      "if curl -sf http://127.0.0.1:8000/health", 'if [[ -d "$CG" ]]; then'):
            self.assertLess(code.index(check), code.index("--preflight"), check)
            self.assertLess(code.index(check), serve, check)
        # The script no longer removes a parent cgroup that it did not make.
        self.assertNotIn('sudo rmdir "$CG', code)
        checks = block(text, "CLEANUP_HINT=", '# The harness\'s own checks')
        with short_tmpdir() as td, StubLLM() as llm:
            shm, kv, cg = td / "shm", td / "kv", td / "cg"
            shm.mkdir()
            moved = checks.replace("/dev/shm/", f"{shm}/").replace("http://127.0.0.1:8000/health", "$HEALTH_URL")
            head = (
                f'KV_DIR="{kv}"\nCG="{cg}"\nPY=python3\nRAW_DIR=raw/runs/DRY\nWORK_DIR=/work\n'
                'COPACK_PARENT_CGROUP=copack_colo\n'
            )

            def run(url: str = "http://127.0.0.1:9/health") -> subprocess.CompletedProcess:
                return run_bash(head + moved + "echo passed\n", HEALTH_URL=url)

            res = run()
            self.assertEqual((res.returncode, res.stdout), (0, "passed\n"), res.stderr)
            kv.mkdir()  # an empty KV folder is no leftover
            self.assertEqual(run().returncode, 0)

            (shm / "vllm_offload_otherrun.mmap.0").write_text("x", encoding="utf-8")
            res = run()
            self.assertEqual(res.returncode, 1)
            self.assertIn("An offload file", res.stderr)
            (shm / "vllm_offload_otherrun.mmap.0").unlink()

            (kv / "otherrun").mkdir()
            (kv / "otherrun" / "block-0001.bin").write_text("x", encoding="utf-8")
            res = run()
            self.assertEqual(res.returncode, 1)
            self.assertIn("holds a file", res.stderr)
            (kv / "otherrun" / "block-0001.bin").unlink()

            res = run(f"{llm.base_url}/version")
            self.assertEqual(res.returncode, 1)
            self.assertIn("A server already answers", res.stderr)

            cg.mkdir()  # the hint is the full command
            res = run()
            self.assertEqual(res.returncode, 1)
            self.assertIn("exists already", res.stderr)
            self.assertRegex(
                res.stderr,
                r"sudo env PYTHONPATH=\"\S+\" python3 -m benchmarks\.fc_host_guard cleanup --record <[^>]+> "
                r"--parent copack_colo --work-root /work",
            )
            # None of the planted things was removed.
            self.assertTrue((kv / "otherrun").is_dir() and cg.is_dir())
        for rel in OLDER_SCRIPTS:
            self.assertIn("# A real fleet run owns its host (one experiment per host)", script_text(rel), rel)

    def test_b5_the_pathfinder_refuses_an_odd_fleet_size_before_any_step(self) -> None:
        text = script_text(PATHFINDER)
        check = block(text, 'if [[ ! "$N_LIST" =~', "\nfi")
        self.assertLess(text.index(check), text.index("source "), "the check must come before any step")
        for value, want in (("2,,4", 2), ("08", 2), ("", 2), ("8,", 2), (",8", 2), ("0", 2), ("two", 2), ("8, 32", 2),
                            ("8,32", 0), ("2", 0), ("1024", 0)):
            res = run_bash(check + "echo passed\n", N_LIST=value)
            self.assertEqual(res.returncode, want, f"{value!r}: {res.stderr}")
            if want:
                self.assertIn("must be whole numbers of 1 or more", res.stderr)

    def test_b6_the_pathfinder_notices_that_its_own_server_ended(self) -> None:
        text = script_text(PATHFINDER)
        code = script_code(PATHFINDER)
        ready = code.index('echo "vLLM ready!"')
        fleet = code.index('"${HARNESS[@]}" --n-list "$N" &')
        self.assertLess(ready, code.index('server_alive "after the ready line"'))
        self.assertLess(code.index('server_alive "after the ready line"'), fleet)
        self.assertLess(fleet, code.index('server_alive "after the fleet of N=$N"'))
        self.assertIn('echo "The server did not get ready within 300 s. Stopping.', code)
        fn = block(text, "server_alive() {", "\n}\n")
        gone = subprocess.Popen(["true"])
        gone.wait()
        res = run_bash(fn + 'server_alive "after the ready line"\necho passed\n', VLLM_PID=str(gone.pid))
        self.assertEqual(res.returncode, 1)
        self.assertIn(f"This run's own server (pid {gone.pid}) is not alive after the ready line.", res.stderr)
        res = run_bash(fn + 'server_alive "after the ready line"\necho passed\n', VLLM_PID=str(os.getpid()))
        self.assertEqual((res.returncode, res.stdout), (0, "passed\n"))
        # The ramp of the script has the same one rule as the harness.
        self.assertIn('"$LAST_END" != "target_reached"', code)

    def test_older_scripts_refuse_a_parent_cgroup(self) -> None:
        for rel in OLDER_SCRIPTS:
            text = script_text(rel)
            code = script_code(rel)
            check = block(text, 'if [[ -n "${COPACK_PARENT_CGROUP:-}" ]]; then', "\nfi")
            self.assertLess(code.index("COPACK_PARENT_CGROUP is set"), code.index("--preflight"), rel)
            res = run_bash(check + "echo passed\n", COPACK_PARENT_CGROUP="copack_colo")
            self.assertEqual(res.returncode, 2, rel)
            self.assertIn("scripts/run_fc_colo_pathfinder.sh", res.stderr)
            self.assertNotIn("passed", res.stdout)
            clean_env = {k: v for k, v in os.environ.items() if k != "COPACK_PARENT_CGROUP"}
            res = subprocess.run(["bash", "-c", "set -euo pipefail\n" + check + "echo passed\n"],
                                 capture_output=True, text=True, check=False, env=clean_env)
            self.assertEqual((res.returncode, res.stdout), (0, "passed\n"), rel)
            # The variable is not passed on to the harness.
            self.assertNotIn("COPACK_FC_CONFIG COPACK_PARENT_CGROUP", code, rel)


if __name__ == "__main__":
    unittest.main()
