"""Tests for the host-side guards of a co-located run, and for the run scripts that call them.

The cgroup file system, /proc and the shared-memory folder are folders of the
test. No process is ended, and no file outside the test's folder is removed.
The scripts are read and their switch lines are run. They are not run as a
whole: that needs root, a GPU and a real cgroup file system.
"""

from __future__ import annotations

import contextlib
import io
import subprocess
import unittest
from pathlib import Path

import benchmarks.real_agent_stress as ras

from test_harness_fc_support import env, patched, short_tmpdir

# The repository that holds the code under test (not this file's folder: a
# check of these tests against older code links the tests into another tree).
REPO_ROOT = Path(ras.__file__).resolve().parents[1]
PATHFINDER = "scripts/run_fc_colo_pathfinder.sh"
RUN_SCRIPTS = ("scripts/run_v24_true_concurrent_gpu.sh", "scripts/setup_real_agents_gpu.sh", PATHFINDER)


def guard_module():
    import benchmarks.fc_host_guard as guard

    return guard


def fake_proc(root: Path, procs: dict[int, tuple[int, str]]) -> Path:
    """A folder with <pid>/stat and <pid>/comm, as /proc has them."""
    for pid, (ppid, comm) in procs.items():
        (root / str(pid)).mkdir(parents=True)
        (root / str(pid) / "comm").write_text(comm + "\n", encoding="utf-8")
        (root / str(pid) / "stat").write_text(f"{pid} ({comm}) S {ppid} {pid} {pid} 0 -1\n", encoding="utf-8")
    (root / "self").mkdir()
    return root


class TestCleanupByRecordedName(unittest.TestCase):
    """The clean-up removes only what one run recorded."""

    def _host(self, td: Path) -> dict[str, Path]:
        cg, shm, work, other = td / "cg", td / "shm", td / "work", td / "other"
        for p in (
            cg / "copack_colo" / "llm",
            cg / "copack_colo" / "real_agent_a",
            cg / "copack_colo" / "real_agent_busy",
            cg / "other_lane" / "real_agent_z",
            shm, work / "run_coloc_v24_n8" / "fc", work / "precious", other / "run_coloc_v24_n8",
        ):
            p.mkdir(parents=True)
        # A fake cgroup with a file in it cannot be removed, as a cgroup that still holds a process.
        (cg / "copack_colo" / "real_agent_busy" / "cgroup.kill").write_text("", encoding="utf-8")
        for name in ("copack_copack_colo_real_agent_a_diff.slot", "vllm_offload_1.mmap"):
            (shm / name).write_text("x", encoding="utf-8")
        (other / "copack_x_diff.slot").write_text("x", encoding="utf-8")
        record = td / "run-record.txt"
        record.write_text(
            "cgroup copack_colo/real_agent_a\n"
            "cgroup copack_colo/real_agent_busy\n"
            "cgroup other_lane/real_agent_z\n"
            "cgroup copack_colo/../other_lane\n"
            f"diff_slot {shm}/copack_copack_colo_real_agent_a_diff.slot\n"
            f"diff_slot {shm}/vllm_offload_1.mmap\n"
            f"diff_slot {other}/copack_x_diff.slot\n"
            f"work_dir {work}/run_coloc_v24_n8\n"
            f"work_dir {work}/precious\n"
            f"work_dir {other}/run_coloc_v24_n8\n"
            "something else\n",
            encoding="utf-8",
        )
        return {"cg": cg, "shm": shm, "work": work, "other": other, "record": record}

    def test_m2_only_recorded_names_of_the_right_form_are_removed(self) -> None:
        guard = guard_module()
        with short_tmpdir() as td:
            h = self._host(td)
            problems = guard.cleanup_recorded(
                h["record"], "copack_colo", cgroup_root=str(h["cg"]), shm_dir=str(h["shm"]), work_root=str(h["work"])
            )
            colo = h["cg"] / "copack_colo"
            # Removed: what the run recorded, in the form the harness gives it.
            self.assertFalse((colo / "real_agent_a").exists())
            self.assertFalse((h["shm"] / "copack_copack_colo_real_agent_a_diff.slot").exists())
            self.assertFalse((h["work"] / "run_coloc_v24_n8").exists())
            # Left alone: every other name, also when the record holds it.
            for kept in (
                h["cg"] / "other_lane" / "real_agent_z", colo / "llm", h["shm"] / "vllm_offload_1.mmap",
                h["other"] / "copack_x_diff.slot", h["work"] / "precious", h["other"] / "run_coloc_v24_n8",
            ):
                self.assertTrue(kept.exists(), kept.name)
            # The cgroup that cannot go got its kill, stays, and is reported.
            self.assertEqual((colo / "real_agent_busy" / "cgroup.kill").read_text(encoding="utf-8"), "1\n")
            self.assertTrue((colo / "real_agent_busy").is_dir())
            text = "\n".join(problems)
            self.assertEqual(len(problems), 7, text)
            self.assertIn("cgroup real_agent_busy cannot be removed", text)
            self.assertIn("cgroup other_lane/real_agent_z is not a child of copack_colo", text)
            self.assertIn("vllm_offload_1.mmap is not a diff slot", text)
            self.assertIn("precious is not a step folder", text)

    def test_s5_parent_that_cannot_go_is_reported_and_the_command_fails(self) -> None:
        guard = guard_module()
        with short_tmpdir() as td:
            h = self._host(td)
            out, err = io.StringIO(), io.StringIO()
            argv = ["cleanup", "--record", str(h["record"]), "--parent", "copack_colo", "--work-root", str(h["work"])]
            with env(COPACK_CGROUP_ROOT=str(h["cg"])), patched(guard, SHM_DIR=str(h["shm"])):
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = guard.main(argv)
                self.assertEqual(code, 1)
                self.assertIn("parent cgroup copack_colo still has the child cgroup(s) real_agent_busy", err.getvalue())
                self.assertIn("CLEANUP FAILED", err.getvalue())
                self.assertTrue((h["cg"] / "copack_colo").is_dir())
                # Once the child is gone, the same command removes the parent and the server's child.
                (h["cg"] / "copack_colo" / "real_agent_busy" / "cgroup.kill").unlink()
                h["record"].write_text("cgroup copack_colo/real_agent_busy\n", encoding="utf-8")
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = guard.main(argv)
            self.assertEqual(code, 0, err.getvalue())
            self.assertFalse((h["cg"] / "copack_colo").exists())
            self.assertTrue((h["cg"] / "other_lane" / "real_agent_z").is_dir())
            self.assertIn("CLEANUP: OK", out.getvalue())

    def test_a_missing_record_removes_nothing(self) -> None:
        guard = guard_module()
        with short_tmpdir() as td:
            h = self._host(td)
            self.assertEqual(guard.cleanup_recorded(td / "absent.txt", "copack_colo", cgroup_root=str(h["cg"])), [])
            self.assertTrue((h["cg"] / "copack_colo" / "real_agent_a").is_dir())


class TestServerAndHostChecks(unittest.TestCase):
    def test_s6_a_server_process_outside_the_cgroup_is_found(self) -> None:
        guard = guard_module()
        with short_tmpdir() as td:
            proc = fake_proc(td / "proc", {
                100: (1, "vllm"), 101: (100, "python3"), 102: (101, "VLLM::Engine (x) 1"), 200: (1, "bash"),
            })
            llm = td / "cg" / "llm"
            (llm / "engine").mkdir(parents=True)
            (llm / "cgroup.procs").write_text("100\n101\n", encoding="utf-8")
            with self.assertRaises(guard.HostNotReady) as ctx:
                guard.check_server_in_cgroup(100, llm, proc_dir=str(proc))
            self.assertIn("1 of the 3 processes of the LLM server are outside", str(ctx.exception))
            self.assertIn("first pid 102", str(ctx.exception))
            # A process in a cgroup below the server's cgroup is inside.
            (llm / "engine" / "cgroup.procs").write_text("102\n", encoding="utf-8")
            self.assertEqual(guard.check_server_in_cgroup(100, llm, proc_dir=str(proc)), 3)
            with self.assertRaises(guard.HostNotReady) as ctx:
                guard.check_server_in_cgroup(999, llm, proc_dir=str(proc))
            self.assertIn("is not running", str(ctx.exception))

    def test_c7_m2_host_check(self) -> None:
        guard = guard_module()
        with short_tmpdir() as td:
            v1, v2 = td / "v1", td / "v2"
            v1.mkdir()
            v2.mkdir()
            (v2 / "cgroup.controllers").write_text("cpu memory\n", encoding="utf-8")
            quiet = fake_proc(td / "quiet", {10: (1, "bash"), 11: (10, "firecracker-helper")})
            busy = fake_proc(td / "busy", {10: (1, "bash"), 77: (1, "firecracker"), 78: (1, "firecracker")})
            with self.assertRaises(guard.HostNotReady) as ctx:
                guard.require_cgroup_v2(str(v1))
            self.assertIn("cgroup v2 is not mounted", str(ctx.exception))
            guard.require_cgroup_v2(str(v2))
            guard.require_no_firecracker(str(quiet))
            self.assertEqual(guard.firecracker_pids(str(busy)), [77, 78])
            with self.assertRaises(guard.HostNotReady) as ctx:
                guard.require_no_firecracker(str(busy))
            self.assertIn("2 firecracker process(es) already run", str(ctx.exception))
            self.assertIn("ends no process", str(ctx.exception))
            out, err = io.StringIO(), io.StringIO()
            with env(COPACK_CGROUP_ROOT=str(v1)), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(guard.main(["host-check"]), 1)
            self.assertIn("HOST-CHECK FAILED", err.getvalue())


class TestRunScripts(unittest.TestCase):
    def _text(self, rel: str) -> str:
        path = REPO_ROOT / rel
        subprocess.run(["bash", "-n", str(path)], check=True)
        return path.read_text(encoding="utf-8")

    def test_pathfinder_checks_before_the_server_and_cleans_by_record(self) -> None:
        text = self._text(PATHFINDER)
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        serve = code.index("exec vllm serve ")
        # Every check comes before the server starts.
        for check in ('"${GUARD[@]}" host-check', '"${HARNESS[@]}" --n-list "$N_LIST" --preflight',
                      "import vllm; print(vllm.__version__)", 'if [[ -d "$CG" ]]; then'):
            self.assertIn(check, code)
            self.assertLess(code.index(check), serve, check)
        # The shell joins the server's cgroup and then becomes the server.
        join = code.index('echo "$self" | sudo tee "$CG/llm/cgroup.procs"')
        self.assertLess(code.rindex("(\n", 0, join), join)
        self.assertLess(join, serve)
        self.assertNotIn("\n  ) &", code[join:serve])
        check = code.index('"${GUARD[@]}" server-check --pid "$VLLM_PID"')
        fleet = code.index('"${HARNESS[@]}" --n-list "$N" &')
        self.assertLess(serve, check)
        self.assertLess(check, fleet)
        # One parent cgroup per fleet size, and a parent that stays stops the run.
        loop = code.index('for N in "${SIZES[@]}"; do')
        self.assertLess(loop, code.index('sudo mkdir "$CG"\n'))
        self.assertLess(fleet, code.index("if ! remove_this_size; then"))
        self.assertIn("cannot be removed, so the next fleet size would get its peak. Stopping.", code)
        # Only recorded names are removed, no process is ended by name, and a signal is passed on.
        self.assertIn('cleanup --record "$RUN_RECORD" --parent "$COPACK_PARENT_CGROUP" --work-root "$WORK_DIR"', code)
        self.assertIn('--work-dir "$WORK_DIR" --run-record "$RUN_RECORD"', code)
        self.assertNotIn("pkill", code)
        self.assertNotIn("rm -rf \"$WORK_DIR\"", code)
        self.assertIn("trap on_signal TERM HUP INT", code)
        self.assertIn('sudo kill -TERM "$HARNESS_PID"', code)

    def test_raw_logs_go_to_the_raw_folder(self) -> None:
        for rel in RUN_SCRIPTS:
            text = self._text(rel)
            code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
            self.assertIn('export COPACK_RAW_DIR="${COPACK_RAW_DIR:-$(pwd)/raw}"', code, rel)
            self.assertIn('RAW_DIR="$COPACK_RAW_DIR/runs/${COPACK_EXPERIMENT_ID}"', code, rel)
            self.assertIn('"COPACK_RAW_DIR=$COPACK_RAW_DIR"', code, rel)
            self.assertIn('exec > >(tee -a "$RAW_DIR/console_', code, rel)
            self.assertIn('$EAGER_FLAG > "$SERVER_LOG" 2>&1', code, rel)
            self.assertRegex(code, r'SERVER_LOG="\$RAW_DIR/vllm_', rel)
            # No server log, stats file or console file under results/.
            self.assertNotRegex(code, r">\s*results/", rel)
            self.assertNotRegex(code, r"\$OUT_DIR/(stats|vllm|console|firecracker_procs)", rel)
            self.assertNotIn("results/vllm", code, rel)

    def test_s10c_switches_of_the_scripts_take_0_or_1(self) -> None:
        cases = [(rel, "COPACK_ENFORCE_EAGER", 'export COPACK_ENFORCE_EAGER=') for rel in RUN_SCRIPTS]
        cases.append(("scripts/setup_real_agents_gpu.sh", "SKIP_UNSCHED", 'SKIP_UNSCHED="${SKIP_UNSCHED:-0}"'))
        for rel, name, first_line in cases:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            start = text.index(first_line)
            block = text[start: text.index("fi\n", start) + 3]
            for value, want_code in (("true", 2), ("yes", 2), ("2", 2), ("0", 0), ("1", 0), ("", 0)):
                script = f'export {name}="{value}"\nset -eu\n{block}echo passed\n'
                res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
                self.assertEqual(res.returncode, want_code, f"{rel} {name}={value!r}: {res.stderr}")
                if want_code:
                    self.assertIn(f"{name} must be 0 or 1", res.stderr)
                    self.assertNotIn("passed", res.stdout)

    def test_every_script_runs_the_preflight_before_its_first_server(self) -> None:
        for rel in RUN_SCRIPTS:
            code = "\n".join(
                line for line in self._text(rel).splitlines() if not line.lstrip().startswith("#")
            )
            first_start = min(i for i in (code.find("\nstart_vllm \""), code.find("vllm serve \"$MODEL\" \\\n  --host")) if i >= 0) \
                if rel != PATHFINDER else code.index("exec vllm serve ")
            self.assertIn("--preflight", code, rel)
            self.assertLess(code.rindex("--preflight"), first_start, rel)


if __name__ == "__main__":
    unittest.main()
