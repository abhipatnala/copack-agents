"""scripts/copack_env.sh: the shared checks of the environment for the run scripts."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from copack_agents import provenance

REPO = Path(__file__).resolve().parent.parent
LIB = REPO / "scripts" / "copack_env.sh"
SHOW = (
    'printf "SEED=%s\\nHASH=%s\\nEXP=%s\\nEAGER=%s\\nFAKE=%s\\nRAW=%s\\nRESULTS=%s\\n" "$SEED" "$PYTHONHASHSEED" '
    '"$COPACK_EXPERIMENT_ID" "$COPACK_ENFORCE_EAGER" "$COPACK_PROVENANCE_FAKE" "$RAW_DIR" "$RESULTS_DIR"; '
    'for e in "${COPACK_ENV[@]}"; do printf "ENV[%s]\\n" "$e"; done'
)


class CopackEnvTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        # A stand-in repo folder: the file under test in scripts/, and a results folder.
        self.tmp = Path(os.path.realpath(self._tmp.name)) / "repo"
        (self.tmp / "results").mkdir(parents=True)
        (self.tmp / "scripts").mkdir()
        self.lib = self.tmp / "scripts" / "copack_env.sh"
        shutil.copy(LIB, self.lib)

    def run_init(self, *extra_names: str, cwd: Path | None = None, **values: str) -> subprocess.CompletedProcess[str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("COPACK_") and k != "PYTHONHASHSEED"}
        env.update(values)
        script = f'set -euo pipefail; source "{self.lib}"; copack_env_init {" ".join(extra_names)}; {SHOW}'
        return subprocess.run(["bash", "-c", script], env=env, cwd=cwd or self.tmp, capture_output=True, text=True,
                              timeout=60)

    def stops(self, message: str, **values: str) -> None:
        r = self.run_init(**values)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn(message, r.stderr)
        self.assertEqual(r.stdout, "")

    def test_defaults(self) -> None:
        r = self.run_init()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(
            r.stdout.splitlines(),
            ["SEED=42", "HASH=0", "EXP=DRY", "EAGER=1", "FAKE=0", f"RAW={self.tmp}/raw/runs/DRY",
             f"RESULTS={self.tmp}/results/runs/DRY",
             "ENV[PYTHONHASHSEED=0]", "ENV[COPACK_ENFORCE_EAGER=1]", "ENV[COPACK_EXPERIMENT_ID=DRY]",
             "ENV[COPACK_PROVENANCE_FAKE=0]", "ENV[COPACK_RAW_DIR=raw]"],
        )
        self.assertEqual(r.stderr.count("\n"), 1)
        self.assertIn("COPACK_LEAK_PATTERNS_FILE is not set", r.stderr)

    def test_sourcing_alone_does_nothing(self) -> None:
        r = subprocess.run(["bash", "-c", f'set -euo pipefail; source "{LIB}"; echo "${{COPACK_EXPERIMENT_ID:-unset}}"'],
                           env={"PATH": os.environ["PATH"]}, cwd=self.tmp, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "unset\n", ""))
        self.assertEqual(subprocess.run(["bash", "-n", str(LIB)]).returncode, 0)

    def test_a_switch_holds_0_or_1_and_empty_is_the_default(self) -> None:
        r = self.run_init(COPACK_ENFORCE_EAGER="0", COPACK_PROVENANCE_FAKE="1")
        self.assertIn("EAGER=0\nFAKE=1\n", r.stdout)
        r = self.run_init(COPACK_ENFORCE_EAGER="", COPACK_PROVENANCE_FAKE="")
        self.assertIn("EAGER=1\nFAKE=0\n", r.stdout)
        for bad in ("yes", "true", "2", " 1"):
            with self.subTest(bad=bad):
                self.stops("COPACK_ENFORCE_EAGER must be 0 or 1", COPACK_ENFORCE_EAGER=bad)
                self.stops("COPACK_PROVENANCE_FAKE must be 0 or 1", COPACK_PROVENANCE_FAKE=bad)

    def test_experiment_id_and_seed(self) -> None:
        for bad in ("E1", "e01", "E001", "E01ab", "E-KV-1a", "E01\n", "dry"):
            with self.subTest(bad=bad):
                self.stops("COPACK_EXPERIMENT_ID must be", COPACK_EXPERIMENT_ID=bad)
        for bad in ("-1", "4x", "1.5"):
            with self.subTest(bad=bad):
                self.stops("COPACK_SEED must be", COPACK_SEED=bad)
        r = self.run_init(COPACK_EXPERIMENT_ID="OLD", COPACK_SEED="7")
        self.assertIn("SEED=7\n", r.stdout)
        self.assertIn(f"RESULTS={self.tmp}/results/runs/OLD\n", r.stdout)
        self.assertIn("ENV[COPACK_SEED=7]\n", r.stdout)

    def test_a_planned_id_needs_the_pattern_file(self) -> None:
        self.stops("a planned experiment needs COPACK_LEAK_PATTERNS_FILE", COPACK_EXPERIMENT_ID="E11a")
        self.stops("cannot be read", COPACK_EXPERIMENT_ID="E11a", COPACK_LEAK_PATTERNS_FILE=str(self.tmp / "missing.txt"))
        self.stops("cannot be read", COPACK_LEAK_PATTERNS_FILE=str(self.tmp))  # a folder, with DRY
        empty = self.tmp / "patterns.txt"
        empty.write_text("", encoding="utf-8")
        r = self.run_init(COPACK_EXPERIMENT_ID="E11a", COPACK_LEAK_PATTERNS_FILE=str(empty))
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        self.assertIn(f"RAW={self.tmp}/raw/runs/E11a\nRESULTS={self.tmp}/results/runs/E11a\n", r.stdout)
        self.assertIn(f"ENV[COPACK_LEAK_PATTERNS_FILE={empty}]\n", r.stdout)

    def test_block(self) -> None:
        for bad in ("0", "-1", "1.5", "x", "01"):
            with self.subTest(bad=bad):
                self.stops("COPACK_BLOCK must be an integer of 1 or more", COPACK_BLOCK=bad)
        self.assertIn("ENV[COPACK_BLOCK=3]\n", self.run_init(COPACK_BLOCK="3").stdout)
        self.assertNotIn("COPACK_BLOCK", self.run_init().stdout)
        self.assertEqual(self.run_init(COPACK_BLOCK="").returncode, 0)  # empty means not set

    def test_the_raw_folder_is_never_results_or_inside_it(self) -> None:
        inside = ("results", "results/", "./results", "results/raw", "results/runs/E01/raw", str(self.tmp / "results"),
                  "raw/../results/x")
        for bad in inside:
            with self.subTest(bad=bad):
                self.stops("COPACK_RAW_DIR must not be results/", COPACK_RAW_DIR=bad)
        outside = self.tmp.parent / "raw-out"
        for good, want in (("raw", f"{self.tmp}/raw/runs/DRY"), ("../raw-out", f"{outside}/runs/DRY"),
                           ("results-raw", f"{self.tmp}/results-raw/runs/DRY"), (str(outside), f"{outside}/runs/DRY")):
            with self.subTest(good=good):
                r = self.run_init(COPACK_RAW_DIR=good)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn(f"RAW={want}\n", r.stdout)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["results", "scripts"])  # nothing was made

    def test_a_link_into_results_is_refused(self) -> None:
        (self.tmp / "link").symlink_to(self.tmp / "results")
        self.stops("COPACK_RAW_DIR must not be results/", COPACK_RAW_DIR="link")
        self.stops("COPACK_RAW_DIR must not be results/", COPACK_RAW_DIR=str(self.tmp / "link"))
        # The raw folder itself is fine, but its runs entry is a link into results/.
        (self.tmp / "rawx").mkdir()
        (self.tmp / "rawx" / "runs").symlink_to(self.tmp / "results" / "deep")
        self.stops("COPACK_RAW_DIR must not be results/", COPACK_RAW_DIR="rawx")

    def test_the_check_does_not_depend_on_the_working_folder(self) -> None:
        elsewhere = self.tmp.parent / "elsewhere"
        elsewhere.mkdir()
        r = self.run_init(cwd=elsewhere)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"RAW={self.tmp}/raw/runs/DRY\n", r.stdout)
        for bad in ("results/x", "results"):
            with self.subTest(bad=bad):
                r = self.run_init(cwd=elsewhere, COPACK_RAW_DIR=bad)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertIn("COPACK_RAW_DIR must not be results/", r.stderr)

    def test_a_raw_folder_in_any_results_folder_is_refused(self) -> None:
        elsewhere = self.tmp.parent / "elsewhere"
        (elsewhere / "results").mkdir(parents=True)
        data = self.tmp.parent / "data"
        (data / "raw").mkdir(parents=True)
        linked = self.tmp.parent / "linked"
        linked.mkdir()
        (linked / "results").symlink_to(data)
        for cwd in (elsewhere, self.tmp):
            for bad in (elsewhere / "results" / "raw", elsewhere / "results", self.tmp.parent / "x" / "results" / "y"):
                with self.subTest(cwd=cwd.name, bad=str(bad.relative_to(self.tmp.parent))):
                    r = self.run_init(cwd=cwd, COPACK_RAW_DIR=str(bad))
                    self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                    self.assertIn("COPACK_RAW_DIR must not be results/", r.stderr)
        # results/ of the working folder is a link: a raw folder in its target is refused from there only.
        self.assertEqual(self.run_init(cwd=linked, COPACK_RAW_DIR=str(data / "raw")).returncode, 2)
        r = self.run_init(cwd=self.tmp, COPACK_RAW_DIR=str(data / "raw"))
        self.assertIn(f"RAW={data}/raw/runs/DRY\n", r.stdout)

    def test_the_rows_go_to_results_of_the_repo_from_any_working_folder(self) -> None:
        elsewhere = self.tmp.parent / "elsewhere"
        elsewhere.mkdir()
        r = self.run_init(cwd=elsewhere, COPACK_EXPERIMENT_ID="OLD")
        self.assertIn(f"RESULTS={self.tmp}/results/runs/OLD\n", r.stdout)

    def test_the_repo_folder_is_found_when_the_file_is_sourced(self) -> None:
        other = self.tmp.parent / "other"
        (other / "scripts").mkdir(parents=True)
        (other / "results").mkdir()
        script = (f'set -euo pipefail; cd "{self.tmp}"; source scripts/copack_env.sh; cd "{other}"; '
                  f'copack_env_init; {SHOW}')
        env = {k: v for k, v in os.environ.items() if not k.startswith("COPACK_") and k != "PYTHONHASHSEED"}
        r = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"RAW={self.tmp}/raw/runs/DRY\nRESULTS={self.tmp}/results/runs/DRY\n", r.stdout)

    def test_the_shell_and_python_give_the_same_text(self) -> None:
        outside = self.tmp.parent / "raw-out"
        (self.tmp / "to-out").symlink_to(outside)
        (self.tmp / "to-results").symlink_to(self.tmp / "results")
        elsewhere = self.tmp.parent / "elsewhere"
        (elsewhere / "results").mkdir(parents=True)
        values = ("", "raw", "raw dir", "../raw-out", "to-out", "raw/./a/../b", ".", "./", "/", "//" + str(outside).lstrip("/"),
                  str(outside) + "//x/", "results", "results/../raw", "to-results", "to-results/x",
                  str(elsewhere / "results" / "raw"), "resultsx", "x/Results")
        accepted = 0
        before = os.getcwd()
        try:
            for cwd in (self.tmp, elsewhere):
                os.chdir(cwd)
                for value in values:
                    with self.subTest(cwd=cwd.name, value=value):
                        r = self.run_init(cwd=cwd, COPACK_RAW_DIR=value)
                        shell = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line).get("RAW")
                        try:
                            with mock.patch.dict(os.environ, {"COPACK_RAW_DIR": value, "COPACK_EXPERIMENT_ID": "DRY"}):
                                python = str(provenance.raw_dir(repo_dir=self.tmp))
                        except provenance.ProvenanceError:
                            python = None
                        self.assertEqual(shell, python)
                        self.assertEqual(r.returncode, 0 if python else 2, r.stderr)
                        accepted += python is not None
        finally:
            os.chdir(before)
        self.assertEqual(accepted, 2 * 14)

    def test_the_experiment_id_is_ascii_in_any_locale(self) -> None:
        for locale in ("en_US.utf8", "C.UTF-8", "C"):
            for bad in ("E01\u00e9", "E01\u00df", "E0\u0661", "E\uff10\uff11"):
                with self.subTest(locale=locale, bad=bad):
                    r = self.run_init(COPACK_EXPERIMENT_ID=bad, LC_ALL=locale)
                    self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                    self.assertIn("COPACK_EXPERIMENT_ID must be", r.stderr)
            self.assertEqual(self.run_init(COPACK_EXPERIMENT_ID="E01a", LC_ALL=locale,
                                           COPACK_LEAK_PATTERNS_FILE=str(self.lib)).returncode, 0)

    def test_the_list_for_sudo_holds_every_set_variable_as_one_element(self) -> None:
        r = self.run_init("COPACK_FC_CONFIG", COPACK_HOST_CLASS="bare metal", COPACK_GPU_CLASS="L4-24GB",
                          COPACK_COMMIT="ab" * 20, COPACK_FC_CONFIG="overlay.json", COPACK_UNKNOWN="x")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ENV[COPACK_HOST_CLASS=bare metal]\n", r.stdout)
        self.assertIn("ENV[COPACK_GPU_CLASS=L4-24GB]\n", r.stdout)
        self.assertIn("ENV[COPACK_COMMIT=" + "ab" * 20 + "]\n", r.stdout)
        self.assertIn("ENV[COPACK_FC_CONFIG=overlay.json]\n", r.stdout)
        self.assertNotIn("COPACK_UNKNOWN", r.stdout)
        self.assertNotIn("COPACK_INSTANCE_TYPE", r.stdout)


if __name__ == "__main__":
    unittest.main()
