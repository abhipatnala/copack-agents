"""scripts/e3/reboot/: the reboot flow of E3 for a host reset (K4) and a clean reboot (K5).

Nothing here restarts anything. The machine is a folder (E3_ROOT) with stand-ins for
shutdown, systemd-run, date, mount, findmnt, dmesg, lsblk and systemctl, and with plain files
for /proc. The trigger is a plain file. The repository is a stand-in too: a copy of the two
scripts, a stand-in host setup and a stand-in crash driver. Each stand-in writes one line to
calls.log, so the order of the steps can be read. Commands of the same names on PATH write
other lines, which no test may ever see: the flow calls what changes the host by its full path
under the root.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / "scripts" / "e3" / "reboot"
FLOW = FOLDER / "reboot_flow.py"
BOOT = FOLDER / "boot.sh"
UNITS = ("copack-e3-timer.service", "copack-e3-boot.service")
UUID = "1111-2222-aaaa"
DIGITS = ("1111", "2222", "3333")
# A UUID of the usual form whose three middle groups and whose last group are digits only.
ROOT_UUID = "-".join(("0a1b2c3d", *DIGITS, "1234" * 3))
STATE = "e3-crash-state.json"
FORMATTERS = ("mkfs", "mkfs.xfs", "mkfs.ext4", "wipefs", "mdadm", "mkswap", "xfs_repair",
              "blkdiscard", "sgdisk", "parted", "fdisk", "dd")
ON_PATH = ("sync", "sudo", "shutdown", "systemctl", "systemd-run", "reboot", "mount", "umount")

spec = importlib.util.spec_from_file_location("e3_reboot_flow", FLOW)
flow = importlib.util.module_from_spec(spec)
with mock.patch.object(sys, "dont_write_bytecode", True):
    spec.loader.exec_module(flow)


def stub(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    path.chmod(0o755)
    assert os.access(path, os.X_OK), path


def boot_form(raw: str) -> str:
    """A boot id as the crash driver writes it: 16 hex digits of its SHA-256."""
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class Host:
    """A stand-in for the experiment's machine."""

    def __init__(self, tmp: Path, marked: bool = True, left_s: int = 3630) -> None:
        self.tmp = tmp
        self.root = tmp / "root"
        self.calls = tmp / "calls.log"
        self.state_dir = tmp / "rootvol" / "e3"         # this flow's records
        self.out_dir = tmp / "rootvol" / "out"          # the crash driver's --out
        self.mount_dir = tmp / "mnt" / "nvme"
        self.data_dir = self.mount_dir / "data"         # the crash driver's --data
        self.mounted = tmp / "mounted"
        self.repo = tmp / "repo"
        self.scheduled = self.root / "run" / "systemd" / "shutdown" / "scheduled"
        self.end = int(time.time()) + left_s
        self.out_dir.mkdir(parents=True)
        self.data_dir.mkdir(parents=True)
        self.calls.write_text("", encoding="utf-8")
        (tmp / "mount.mode").write_text("ok\n", encoding="utf-8")
        self.set_now(0)

        etc = self.root / "etc" / "copack-e3"
        etc.mkdir(parents=True)
        (self.root / "etc" / "machine-id").write_text("abc123\n", encoding="utf-8")
        self.marker = etc / "host.marker"
        if marked:
            self.marker.write_text("machine_id=abc123\nrun_id=test\n", encoding="utf-8")
        self.conf = etc / "reboot.env"
        self.settings = {
            "E3_END_EPOCH": str(self.end), "E3_DRIVE_UUID": UUID,
            "E3_MOUNT_DIR": str(self.mount_dir), "E3_REPO_DIR": str(self.repo),
            "E3_STATE_DIR": str(self.state_dir), "E3_OUT_DIR": str(self.out_dir),
            "E3_DATA_DIR": str(self.data_dir), "E3_REPORT_CMD": f"sh {tmp}/report.sh",
            "COPACK_EXPERIMENT_ID": "DRY"}
        self.write_conf()
        proc = self.root / "proc"
        (proc / "sys" / "kernel" / "random").mkdir(parents=True)
        (proc / "uptime").write_text("42.50 100.00\n", encoding="utf-8")
        (proc / "mounts").write_text("/dev/root / ext4 rw,relatime 0 0\n", encoding="utf-8")
        (proc / "sys" / "kernel" / "sysrq").write_text("176\n", encoding="utf-8")
        (proc / "sys" / "kernel" / "random" / "boot_id").write_text("boot-1\n", encoding="utf-8")

        log = f'>> "{self.calls}"'
        stub(self.root / "usr/bin/date", f'cat "{tmp}/now"')
        # shutdown +N writes the schedule file as systemd does: the time in microseconds.
        stub(self.root / "usr/sbin/shutdown",
             f'echo "shutdown $*" {log}\n'
             f'[ -e "{tmp}/shutdown.fail" ] && exit 1\n'
             f'case "$2" in +*)\n'
             f'  [ -e "{tmp}/shutdown.silent" ] && exit 0\n'
             f'  mkdir -p "{self.scheduled.parent}"\n'
             f'  now="$(cat "{tmp}/now")"\n'
             f'  case "$now" in ""|0*|*[!0-9]*) now=1000000000000 ;; esac\n'
             f'  printf "USEC=%s000000\\nWARN_WALL=1\\nMODE=poweroff\\n" '
             f'$(( now / 1000 + ${{2#+}} * 60 )) > "{self.scheduled}" ;;\n'
             f'esac')
        stub(self.root / "usr/bin/systemd-run",
             f'echo "systemd-run $*" {log}\n[ -e "{tmp}/systemd-run.fail" ] && exit 1\nexit 0')
        stub(self.root / "usr/bin/systemctl",
             f'echo "systemctl $*" {log}\n'
             f'if [ -e "{tmp}/systemctl.fail" ] && [ "$2" != "--force" ]; then exit 1; fi')
        stub(self.root / "usr/bin/mount",
             f'echo "mount $*" {log}\n'
             f'case "$(cat "{tmp}/mount.mode")" in\n'
             f'  ok) echo "{UUID}" > "{self.mounted}" ;;\n'
             f'  other) echo "{ROOT_UUID}" > "{self.mounted}" ;;\n'
             f'  fail) echo "mount: $3: wrong fs type, bad superblock" >&2; exit 32 ;;\n'
             f'  absent) exit 0 ;;\n'     # nofail: a drive that is not there gives no error
             f'esac')
        stub(self.root / "usr/bin/findmnt",
             f'if [ -s "{self.mounted}" ]; then echo "$(cat "{self.mounted}") {self.mount_dir}"; '
             f'else echo "root-uuid /"; fi')
        stub(self.root / "usr/bin/dmesg", f'echo "dmesg" {log}\necho "[1.0] XFS: log mount failed"')
        # lsblk -P lists every file system: the root volume's UUID too, which nobody chose.
        (tmp / "lsblk.out").write_text(
            f'NAME="nvme0n1p1" UUID="{ROOT_UUID}" FSTYPE="ext4" SIZE="40G" MOUNTPOINT="/" MODEL=""\n'
            f'NAME="nvme1n1" UUID="{UUID}" FSTYPE="xfs" SIZE="838.2G" MOUNTPOINT="" MODEL="Instance Storage"\n'
            f'NAME="nvme2n1" UUID="" FSTYPE="" SIZE="838.2G" MOUNTPOINT="" MODEL="Instance Storage"\n'
            f'a line of another kind {ROOT_UUID}\n', encoding="utf-8")
        stub(self.root / "usr/bin/lsblk", f'cat "{tmp}/lsblk.out"')
        # The repository that the units start: a copy of the two scripts, a stand-in setup,
        # and the crash driver's entry point, python3 -m benchmarks.e3_crash resume --out OUT.
        here = self.repo / "scripts" / "e3" / "reboot"
        here.mkdir(parents=True)
        self.boot_sh = Path(shutil.copy(BOOT, here))
        self.flow_py = Path(shutil.copy(FLOW, here))
        stub(self.repo / "scripts" / "setup_kvm_vm.sh", f'echo "setup steps=$SETUP_STEPS" {log}')
        (self.repo / "benchmarks").mkdir()
        (self.repo / "benchmarks" / "__init__.py").write_text("", encoding="utf-8")
        (self.repo / "benchmarks" / "e3_crash.py").write_text(
            "import os, sys\n"
            f"with open({str(self.calls)!r}, 'a') as out:\n"
            "    out.write('driver ' + ' '.join(sys.argv[1:]) + ' check=' + os.environ.get('E3_AFTER_BOOT', '') + '\\n')\n"
            f"with open({str(tmp / 'driver-env.log')!r}, 'a') as out:\n"
            "    out.write(repr((os.environ.get('COPACK_EXPERIMENT_ID'), os.environ.get('COPACK_LEAK_PATTERNS_FILE'))) + '\\n')\n",
            encoding="utf-8")
        self.install_units(self.repo)
        stub(tmp / "report.sh", f'echo "report $1" {log}')
        for name in FORMATTERS:
            stub(tmp / "pathbin" / name, f'echo "FORMAT {name} $*" {log}')
        for name in ON_PATH:
            stub(tmp / "pathbin" / name, f'echo "ON-PATH {name} $*" {log}')
        self.env = dict(os.environ, E3_ROOT=str(self.root), PYTHONDONTWRITEBYTECODE="1",
                        PATH=f"{tmp}/pathbin{os.pathsep}{os.environ['PATH']}")
        self.env.pop("E3_TRIAL_DIR", None)

    def install_units(self, repo: Path) -> None:
        """As the kit does it: the two templates with the repository's folder filled in."""
        folder = self.root / "etc" / "systemd" / "system"
        folder.mkdir(parents=True, exist_ok=True)
        for name in UNITS:
            text = (FOLDER / name).read_text(encoding="utf-8")
            (folder / name).write_text(text.replace("__E3_REPO_DIR__", str(repo)), encoding="utf-8")

    def kit_setup(self) -> None:
        """What the kit leaves at setup beside the settings, the marker and the units: the
        drive mounted, and the clock in last-epoch-ms."""
        self.mounted.write_text(UUID + "\n", encoding="utf-8")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / "last-epoch-ms").write_text(f"{int(time.time() * 1000)}\n", encoding="utf-8")

    def write_conf(self) -> None:
        self.conf.write_text("".join(f"{k}={v}\n" for k, v in self.settings.items()), encoding="utf-8")

    def set_now(self, after_s: int) -> int:
        now_ms = (int(time.time()) + after_s) * 1000 + 123
        (self.tmp / "now").write_text(f"{now_ms}\n", encoding="utf-8")    # date +%s%3N
        return now_ms

    def run(self, argv: list[str], **env: str) -> subprocess.CompletedProcess[str]:
        # The stand-in root, always: without it the flow would look at this host.
        assert self.env["E3_ROOT"] == str(self.root) and self.root.is_dir() and str(self.root) != "/"
        return subprocess.run(argv, capture_output=True, text=True, env=dict(self.env, **env), check=False)

    def boot(self, *args: str) -> subprocess.CompletedProcess[str]:
        return self.run(["bash", str(self.boot_sh), *args])

    def flow(self, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        return self.run([sys.executable, str(self.flow_py), *args], **env)

    def reset(self, kind: str, trial_dir: Path, *more: str) -> subprocess.CompletedProcess[str]:
        """As the crash driver calls it: the trial's folder in E3_TRIAL_DIR."""
        return self.flow("reset", "--kind", kind, *more, E3_TRIAL_DIR=str(trial_dir))

    def lines(self) -> list[str]:
        return self.calls.read_text(encoding="utf-8").splitlines()

    def resets(self) -> list[dict]:
        path = self.state_dir / "resets.jsonl"
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    def write_state(self, out_dir: Path | None = None, **keys: object) -> dict:
        """The crash driver's state file, with one trial in its plan."""
        state = {"schema": "copack-e3-crash-state/1", "run_id": "e3crash-00aa11bb22cc33dd", "exp": "DRY",
                 "plan": "K4.P3.adopt*1", "options": {}, "next": 0, "phase": "idle",
                 "phase_boot_id": boot_form("boot-0"), "done": False, "stop": "", "updated_utc": "",
                 "trials": [{"trial_id": "c01-t0001", "cell": "K4.P3.adopt", "cell_seq": 1, "trial": 1,
                             "kind": "K4", "hook": "P3", "step": "unlink journal", "variant": "",
                             "policy": "adopt"}]}
        state.update(keys)
        (out_dir or self.out_dir).mkdir(parents=True, exist_ok=True)
        ((out_dir or self.out_dir) / STATE).write_text(json.dumps(state), encoding="utf-8")
        return state

    def trial(self, kind: str = "K4", phase: str = "interrupt_sent", out_dir: Path | None = None,
              **keys: object) -> Path:
        """A reset trial at its hook, as the driver leaves it: the hook's line, the ledgers,
        partial.json, the state file, and two agents' snapshots on the drive. Returns the
        trial's folder."""
        out_dir = out_dir or self.out_dir
        state = self.write_state(out_dir, phase=phase, **keys)
        state["trials"][0]["kind"] = kind
        (out_dir / STATE).write_text(json.dumps(state), encoding="utf-8")
        trial_dir = out_dir / "trials" / "c01-t0001"
        (trial_dir / "ledger").mkdir(parents=True, exist_ok=True)
        (trial_dir / "hook-1.json").write_text(json.dumps(
            {"schema": "copack-helper-stop/1", "agent": "a003", "gen": 8, "step": "unlink journal"}) + "\n")
        (trial_dir / "partial.json").write_text('{"target": "a003"}\n')
        (trial_dir / "ledger" / "a001.jsonl").write_text('{"ev": "commit_reached", "n": 3}\n')
        (trial_dir / "ledger" / "a003.jsonl").write_text(
            '{"ev": "freeze_started", "n": 8}\n{"ev": "commit_reached", "n": 8, "how": "hook"}\n')
        for agent, gen in (("a001", "3"), ("a003", "7")):
            target = self.data_dir / "snap" / agent / "mem.delta"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x" * 100)
            Path(str(target) + ".gen").write_text(gen + "\n", encoding="utf-8")
        (self.data_dir / "snap" / "a003" / "mem.delta.redo.tmp").write_bytes(b"j" * 10)
        (self.data_dir / "golden").mkdir(exist_ok=True)
        (self.data_dir / "golden" / "mem.golden").write_bytes(b"g")
        return trial_dir


class Case(unittest.TestCase):
    marked = True

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.host = Host(Path(tmp.name), marked=self.marked)

    def tearDown(self) -> None:
        # In every test: nothing made or wiped a file system, nothing synced all file systems,
        # and nothing that changes the host was looked up on PATH.
        bad = [x for x in self.host.lines() if x.startswith(("FORMAT", "ON-PATH"))]
        self.assertEqual(bad, [])

    def stopped(self) -> str:
        path = self.host.state_dir / "STOPPED"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def log(self) -> str:
        path = self.host.state_dir / "reboot.log"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def resumed(self) -> list[str]:
        return [x for x in self.host.lines() if x.startswith("driver")]

    def clear(self) -> None:
        self.host.calls.write_text("", encoding="utf-8")
        (self.host.state_dir / "STOPPED").unlink(missing_ok=True)

    def assert_nothing_triggered(self) -> None:
        self.assertEqual([r for r in self.host.resets() if r["event"] != "not_sent"], [])   # nothing armed
        self.assertFalse((self.host.state_dir / "trigger.standin").exists())
        self.assertFalse((self.host.root / "proc/sysrq-trigger").exists())
        self.assertEqual(self.host.lines(), [])              # no systemctl

    def in_process(self, trial_dir: Path | None = None):
        patch = mock.patch.dict(os.environ, {"E3_ROOT": str(self.host.root)})
        patch.start()
        self.addCleanup(patch.stop)
        cfg = flow.Settings()
        cfg.require()
        return (cfg, *flow.trial_records("K4", trial_dir, cfg)) if trial_dir else cfg


class BootTimerTest(Case):
    def test_the_timer_is_set_before_anything_else(self) -> None:
        self.host.write_state()
        res = self.host.boot()
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = self.host.lines()
        self.assertEqual(lines[0], "shutdown -h +60")       # 3630 s left: 60 whole minutes
        self.assertEqual(lines[1], "setup steps=limits")
        self.assertEqual(lines[2], f"mount -o noatime,nofail UUID={UUID} {self.host.mount_dir}")
        self.assertEqual(lines[3:], ["report boot", f"driver resume --out {self.host.out_dir} "
                                     f"check={sorted(self.host.state_dir.glob('after-boot-*.json'))[0]}",
                                     "report end"])
        self.assertEqual(sum(x.startswith("shutdown") for x in lines), 1)

    def test_the_timer_unit_sets_the_timer_and_nothing_else(self) -> None:
        self.host.write_state()
        res = self.host.boot("timer")
        self.assertEqual((res.returncode, self.host.lines()), (0, ["shutdown -h +60"]), res.stderr)
        res = self.host.boot("--skip-timer")                # an argument that it does not know
        self.assertEqual((res.returncode, self.host.lines()), (2, ["shutdown -h +60"] * 2))

    def test_a_clock_past_the_end_time_powers_off_and_runs_nothing(self) -> None:
        self.host.write_state()
        self.host.set_now(3630 + 100)
        res = self.host.boot()
        self.assertEqual(res.returncode, 1)
        self.assertEqual(self.host.lines(), ["shutdown -h now"])
        self.assertIn("at or past the launch's end: power off now (shutdown -h now)", self.log())

    def test_less_than_a_minute_left_powers_off(self) -> None:
        self.host.set_now(3630 - 59)
        self.host.boot()
        self.assertEqual(self.host.lines(), ["shutdown -h now"])

    def test_power_off_goes_on_to_the_next_way_when_one_fails(self) -> None:
        self.host.set_now(3630 + 100)
        (self.host.tmp / "shutdown.fail").write_text("")
        self.assertEqual(self.host.boot().returncode, 1)
        self.assertEqual(self.host.lines(), ["shutdown -h now", "systemctl poweroff"])
        self.clear()
        (self.host.tmp / "systemctl.fail").write_text("")
        self.assertEqual(self.host.boot().returncode, 1)
        self.assertEqual(self.host.lines(), ["shutdown -h now", "systemctl poweroff",
                                             "systemctl poweroff --force --force"])
        self.clear()
        (self.host.root / "usr/sbin/shutdown").unlink()     # no shutdown program at all
        self.assertEqual(self.host.boot().returncode, 1)
        self.assertEqual(self.host.lines(), ["systemctl poweroff", "systemctl poweroff --force --force"])
        self.assertIn("power off now (systemctl poweroff --force --force)", self.log())

    def test_a_clock_set_back_does_not_move_the_timer_out(self) -> None:
        # The reset step's last line was 600 s after what the clock says now.
        self.host.state_dir.mkdir(parents=True)
        (self.host.state_dir / "last-epoch-ms").write_text(f"{(int(time.time()) + 600) * 1000}\n",
                                                           encoding="utf-8")
        res = self.host.boot()
        self.assertEqual(self.host.lines()[0], "shutdown -h +50", res.stderr)   # 3030 s, not 3630
        self.assertIn("the clock is before last-epoch-ms", self.log())

    def test_every_boot_keeps_the_later_of_the_clock_and_the_last_time(self) -> None:
        # No reset step ran. The first boot writes the time down; then the clock goes 1 h back.
        last = self.host.state_dir / "last-epoch-ms"
        now_ms = self.host.set_now(0)
        self.assertEqual(self.host.boot("timer").returncode, 0)
        self.assertEqual(last.read_text(), f"{now_ms}\n")
        self.host.set_now(-3600)
        self.assertEqual(self.host.boot("timer").returncode, 0)
        self.assertEqual(self.host.lines(), ["shutdown -h +60", "shutdown -h +60"])     # not +120
        self.assertEqual(last.read_text(), f"{now_ms}\n")                               # never back
        later_ms = self.host.set_now(300)
        self.host.boot()                                    # the flow writes it again, synced
        self.assertEqual(self.host.lines()[2], "shutdown -h +55")
        self.assertEqual(last.read_text(), f"{later_ms}\n")
        # A file that is not 13 digits of ms is not believed.
        for text in ("", "soon\n", f"{later_ms // 1000 + 9000}\n", f"{later_ms + 9000000}0\n"):
            with self.subTest(text=text):
                self.host.calls.write_text("", encoding="utf-8")
                last.write_text(text, encoding="utf-8")
                self.host.boot("timer")
                self.assertEqual(self.host.lines(), ["shutdown -h +55"])

    def test_an_end_time_in_the_wrong_form_gives_five_minutes_and_no_plan(self) -> None:
        self.host.write_state()
        self.host.kit_setup()
        self.assertEqual(self.host.flow("verify").stdout.strip(), "VERIFY OK")
        now = int(time.time())
        ends = ["", "soon", "0", "-5", "12 34", "0123", "0123456789", "+" + str(self.host.end),
                str(self.host.end * 1000),                  # the end in ms: 13 digits
                str(self.host.end)[:-1],                    # 9 digits
                "1234" * 3, str(2 ** 63 - 1),               # 12 digits str(2 ** 64 + now + 3630), "9" * 20,
                str(now + 365 * 86400),                     # 10 digits, a year out
                str(now + flow.MAX_AHEAD_S + 300),          # five minutes past 12 hours
                "1e10", "0x6b2b3f4a", str(self.host.end) + ".0", "a[$(touch canary)]"]
        for value in ends:
            with self.subTest(value=value):
                self.clear()
                self.host.settings["E3_END_EPOCH"] = value
                self.host.write_conf()
                res = self.host.boot()
                self.assertEqual(res.returncode, 1)
                self.assertEqual(self.host.lines(), ["shutdown -h +5"])
                self.assertIn("shutdown in 5 minutes, no plan", self.log())
                res = self.host.flow("verify")
                self.assertEqual(res.returncode, 1)
                self.assertIn("VERIFY: E3_END_EPOCH", res.stdout)
        self.assertFalse(Path("canary").exists())
        # The end in digits that are not ASCII: the whole file is refused by both readers.
        self.clear()
        self.host.conf.write_text(self.host.conf.read_text().replace("a[$(touch canary)]", "１２３４５６７８９０"),
                                  encoding="utf-8")
        self.assertEqual(self.host.boot().returncode, 1)
        self.assertEqual(self.host.lines(), ["shutdown -h +5"])
        self.assertEqual(self.host.flow("verify").returncode, flow.EXIT_REFUSED)

    def test_an_end_time_just_under_12_hours_ahead_goes_on(self) -> None:
        self.host.write_state()
        self.host.settings["E3_END_EPOCH"] = str(int(time.time()) + flow.MAX_AHEAD_S - 30)
        self.host.write_conf()
        self.assertEqual(self.host.boot().returncode, 0)
        self.assertEqual(self.host.lines()[0], "shutdown -h +719")
        self.assertEqual(len(self.resumed()), 1)

    def test_an_end_time_in_the_past_fails_verify(self) -> None:
        self.host.mounted.write_text(UUID + "\n", encoding="utf-8")
        self.host.settings["E3_END_EPOCH"] = str(int(time.time()) - 5)
        self.host.write_conf()
        res = self.host.flow("verify")
        self.assertEqual(res.returncode, 1)
        self.assertIn("less than 60 s ahead", res.stdout)

    def test_a_clock_that_cannot_be_read_gives_five_minutes_and_no_plan(self) -> None:
        self.host.write_state()
        for text in ("", "soon\n", f"{int(time.time())}\n", f"{int(time.time())}1234\n", "0123456789012\n"):
            with self.subTest(text=text):
                self.clear()
                (self.host.tmp / "now").write_text(text, encoding="utf-8")
                res = self.host.boot()
                self.assertEqual(res.returncode, 1)
                self.assertEqual(self.host.lines(), ["shutdown -h +5"])
                self.assertIn("the clock cannot be read as 13 digits of ms", self.log())
        self.clear()
        (self.host.root / "usr/bin/date").unlink()          # no date program
        self.assertEqual(self.host.boot().returncode, 1)
        self.assertEqual(self.host.lines(), ["shutdown -h +5"])

    def test_a_blank_after_the_end_time_is_not_part_of_it(self) -> None:
        self.host.settings["E3_END_EPOCH"] = f"{self.host.end} \t"
        self.host.write_conf()
        self.host.boot()
        self.assertEqual(self.host.lines()[:2], ["shutdown -h +60", "setup steps=limits"])

    def test_no_settings_file_gives_five_minutes_and_no_plan(self) -> None:
        self.host.conf.unlink()
        self.host.boot()
        self.assertEqual(self.host.lines(), ["shutdown -h +5"])

    def test_a_shutdown_that_sets_no_timer_gets_a_systemd_timer(self) -> None:
        self.host.write_state()
        second = f"systemd-run --on-active=3600 {self.host.root}/usr/bin/systemctl poweroff"
        (self.host.tmp / "shutdown.silent").write_text("", encoding="utf-8")
        res = self.host.boot()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.host.lines()[:3], ["shutdown -h +60", second, "setup steps=limits"])
        self.assertIn("set no timer for that time: systemd-run instead", self.log())
        # An older schedule that shutdown +N did not replace is not the new timer.
        for usec in (int(time.time()) + 20 * 60, int(time.time()) + 86400, 0):
            with self.subTest(usec=usec):
                self.clear()
                self.host.scheduled.parent.mkdir(parents=True, exist_ok=True)
                self.host.scheduled.write_text(f"USEC={usec}000000\nWARN_WALL=1\nMODE=poweroff\n")
                self.host.boot("timer")
                self.assertEqual(self.host.lines(), ["shutdown -h +60", second])
        # A schedule of another kind (a reboot) is not a power-off.
        self.clear()
        self.host.scheduled.write_text(f"USEC={(int(time.time()) + 3600)}000000\nMODE=reboot\n")
        self.host.boot("timer")
        self.assertEqual(self.host.lines(), ["shutdown -h +60", second])
        # No shutdown program: the systemd timer alone.
        self.clear()
        (self.host.root / "usr/sbin/shutdown").unlink()
        self.assertEqual(self.host.boot("timer").returncode, 0)
        self.assertEqual(self.host.lines(), [second])

    def test_no_timer_of_any_kind_powers_off(self) -> None:
        (self.host.tmp / "shutdown.silent").write_text("", encoding="utf-8")
        (self.host.tmp / "systemd-run.fail").write_text("", encoding="utf-8")
        res = self.host.boot()
        self.assertEqual(res.returncode, 1)
        self.assertEqual([x.split()[0] + " " + x.split()[-1] for x in self.host.lines()],
                         ["shutdown +60", "systemd-run poweroff", "shutdown now"])
        self.assertIn("no shutdown timer could be set: power off now", self.log())

    def test_a_plan_that_was_stopped_stays_stopped_and_the_timer_is_set(self) -> None:
        self.host.write_state()
        self.host.state_dir.mkdir(parents=True)
        (self.host.state_dir / "STOPPED").write_text("an earlier finding\n", encoding="utf-8")
        res = self.host.boot()
        self.assertEqual(res.returncode, flow.EXIT_STOPPED)
        self.assertEqual(self.host.lines(), ["shutdown -h +60", "report boot"])


class NotTheMachineTest(Case):
    marked = False

    def test_boot_does_nothing_without_the_marker(self) -> None:
        for args in ((), ("timer",)):
            res = self.host.boot(*args)
            self.assertEqual(res.returncode, 3)
            self.assertIn("nothing was done", res.stderr)
        self.assertEqual(self.host.lines(), [])
        self.assertFalse(self.host.state_dir.exists())

    def test_boot_does_nothing_with_the_marker_of_another_machine(self) -> None:
        self.host.marker.write_text("machine_id=other\n", encoding="utf-8")
        self.assertEqual(self.host.boot().returncode, 3)
        self.assertEqual(self.host.lines(), [])

    def test_an_empty_machine_id_names_no_machine(self) -> None:
        self.host.marker.write_text("machine_id=\n", encoding="utf-8")
        trial_dir = self.host.trial()
        for text in ("", "\n", "  \n", None):
            with self.subTest(machine_id=text):
                if text is None:
                    (self.host.root / "etc/machine-id").unlink()
                else:
                    (self.host.root / "etc/machine-id").write_text(text, encoding="utf-8")
                self.assertEqual(self.host.boot().returncode, 3)
                res = self.host.reset("K4", trial_dir, "--real", "--wait-s", "0")
                self.assertEqual(res.returncode, flow.EXIT_NOT_THIS_HOST)
                self.assertEqual(self.host.flow("probe", "--real", "--wait-s", "0").returncode,
                                 flow.EXIT_NOT_THIS_HOST)
                self.assert_nothing_triggered()

    def test_the_real_trigger_is_refused_without_the_marker(self) -> None:
        for kind in ("K4", "K5"):
            with self.subTest(kind=kind):
                res = self.host.reset(kind, self.host.trial(kind), "--real", "--wait-s", "0")
                self.assertEqual(res.returncode, flow.EXIT_NOT_THIS_HOST)
                self.assertIn("--real refused", res.stderr)
                self.assert_nothing_triggered()

    def test_the_real_trigger_is_refused_with_the_marker_of_another_machine(self) -> None:
        self.host.marker.write_text("machine_id=abc1234\n", encoding="utf-8")
        res = self.host.reset("K4", self.host.trial(), "--real", "--wait-s", "0")
        self.assertEqual(res.returncode, flow.EXIT_NOT_THIS_HOST)
        self.assert_nothing_triggered()

    def test_the_real_probe_is_refused_without_the_marker(self) -> None:
        res = self.host.flow("probe", "--real", "--wait-s", "0")
        self.assertEqual(res.returncode, flow.EXIT_NOT_THIS_HOST)
        self.assert_nothing_triggered()
        self.assertFalse((self.host.state_dir / "probe.json").exists())

    def test_the_stand_in_trigger_needs_no_marker(self) -> None:
        res = self.host.reset("K4", self.host.trial())
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue((self.host.state_dir / "trigger.standin").exists())

    def test_a_boot_with_a_real_probe_file_fires_nothing_without_the_marker(self) -> None:
        # boot.sh stops an unmarked machine before the flow. When `boot` is called without
        # it, the marker check inside reset() is the only one between a probe.json that
        # says "real" and the trigger.
        self.host.state_dir.mkdir(parents=True)
        (self.host.state_dir / "probe.json").write_text(json.dumps(
            {"real": True, "wait_s": 0, "next": 0, "steps": [], "done": False}), encoding="utf-8")
        res = self.host.flow("boot", "--boot-epoch-ms", str(self.host.set_now(0)))
        self.assertEqual(res.returncode, flow.EXIT_STOPPED, res.stderr)
        self.assertIn("--real refused", self.stopped())
        self.assertFalse((self.host.root / "proc/sysrq-trigger").exists())
        self.assertEqual([x for x in self.host.lines() if x.startswith("systemctl")], [])
        self.assertEqual(self.host.resets(), [])
        self.assertFalse((self.host.state_dir / "armed").exists())
        # reset() itself, with no check of main in front of it.
        cfg = self.in_process()
        for kind in flow.KINDS:
            with self.subTest(kind=kind), self.assertRaises(flow.Refused) as caught:
                flow.reset(kind, "probe", f"probe-{kind}", [cfg.probe], True, 0, cfg)
            self.assertEqual(caught.exception.code, flow.EXIT_NOT_THIS_HOST)
        self.assertFalse((self.host.root / "proc/sysrq-trigger").exists())
        self.assertEqual([x for x in self.host.lines() if x.startswith("systemctl")], [])
        self.assertEqual(self.host.resets(), [])

    def test_verify_names_the_missing_marker(self) -> None:
        self.host.kit_setup()
        res = self.host.flow("verify")
        self.assertEqual(res.stdout.splitlines(), ["VERIFY: no marker file names this machine", "VERIFY FAILED"])
        self.assertEqual(res.returncode, 1)


# The same odd files for both readers. Each is a marker or a settings file as bytes.
ODD_PAIRS = [
    b"machine_id=abc123\n", b"machine_id=abc123", b" machine_id=abc123\n", b"\tmachine_id=abc123\n",
    b"machine_id =abc123\n", b"machine_id= abc123\n", b"machine_id=abc123  \t\n", b"machine_id=abc123\r\n",
    b"machine_id=zzz\nmachine_id=abc123\n", b"machine_id=abc123\nmachine_id=other\n",
    b"machine_id=abc123\nmachine_id=abc123\n", b"xmachine_id=abc123\n", b"machine_idx=abc123\n",
    b"# machine_id=zzz\n\nmachine_id=abc123\n", b"machine_id=abc123\n #c\n", b"#\n", b"", b"\n\n", b"   \n",
    b"machine_id=abc123\n\xff\xfe\n", b"\xff\xfe\nmachine_id=abc123\n", b"machine_id=abc\xc3\xa9\n",
    b"\xef\xbb\xbfmachine_id=abc123\n", b"machine_id=abc\x00123\n", b"machine_id=abc123\n\x00",
    b"export machine_id=abc123\n", b"machine_id\n", b"=x\n", b"1A=x\n", b"a.b=1\n", b"a-b=1\n", b"_a=1\n",
    b"A=1\nB=2\n#x=3\n  \nC=a=b\nD=\n", b"K=\tv\t\n", b"K=a\x0bb\n", b"K=a\rb\n", b"K=a b\tc\n", b"K='q' \"r\" $x `y`\n",
    b"K=v\x7f\n", b"K=" + b"v" * 2_000_000 + b"\n", b"A=1\n\nA=2\n", b"A=1\r\nB=2\r\n", b"A=1\rB=2\n",
    # A comment line hides no byte: the line's bytes are tested before the comment test.
    b"#\x80\n", b"#\x80\nmachine_id=abc123\n", b"# end time \xe2\x80\x94 seconds\nA=1\n", b"A=1\n#\xff",
    b"#\x01\nA=1\n", b"#a\rb\nA=1\n", b"#\x7f\n", b"# a\x0bb\n", b"#\xc3\xa9 \t\r\nA=1\n", b"#\x80#\nA=1\n",
    b"#ok\tfine ~ \t\r\nA=1\n",
]
ODD_IDS = [b"abc123\n", b"abc123", b"abc123\nzzz\n", b"\nabc123\n", b"", b"\n", b"  \n", b"abc123  \r\n",
           b"abc 123\n", b" abc123\n", b"abc\x00123\n", b"abc\xff\n", b"abc123\n\n\n", b"abc123\n  \n",
           b"a" * 64 + b"\n", b"a" * 65 + b"\n", b"AbC-123\n", b"abc_123\n", b"abc123\r\n\r\n"]


class OneGrammarTest(Case):
    """The marker and the settings are read by boot.sh and by reboot_flow.py. A file that one
    of them takes and the other refuses, or reads another way, lets the real trigger fire on
    a machine whose next boot then sets no timer."""

    def bash_reader(self, call: str, files: list[Path]) -> list[str]:
        # The functions of boot.sh as they are: everything above its step 0.
        head = BOOT.read_text(encoding="utf-8").split("# 0. Only the experiment's machine")[0]
        self.assertIn("pairs() {", head)
        self.assertIn("machine_id() {", head)
        script = self.host.tmp / "reader.sh"
        script.write_text(head + '\nfor f in "$@"; do\n' + call + "\ndone\n", encoding="utf-8")
        res = self.host.run(["bash", str(script), *map(str, files)])
        self.assertEqual(res.stderr, "")
        return res.stdout.split("\x1e")[:-1]

    def test_both_readers_read_the_same_pairs_or_both_refuse(self) -> None:
        files = []
        for number, data in enumerate(ODD_PAIRS):
            files.append(self.host.tmp / f"odd-{number:02d}")
            files[-1].write_bytes(data)
        call = ('if pairs "$f"; then printf "ok"; for k in "${!PAIRS[@]}"; do printf "\\x1f%s=%s" "$k" "${PAIRS[$k]}"; done; '
                'else printf "refused"; [[ ${#PAIRS[@]} -eq 0 ]] || printf " but kept"; fi; printf "\\x1e"')
        from_bash = self.bash_reader(call, files)
        self.assertEqual(len(from_bash), len(ODD_PAIRS))
        taken = 0
        for path, data, got in zip(files, ODD_PAIRS, from_bash):
            with self.subTest(data=data[:60]):
                try:
                    pairs = flow.read_pairs(path)
                except flow.Refused:
                    self.assertEqual(got, "refused")
                    continue
                taken += 1
                self.assertEqual(sorted(got.split("\x1f")), sorted(["ok"] + [f"{k}={v}" for k, v in pairs.items()]))
        self.assertEqual(taken, 20)                         # the count of files that are in the grammar
        self.assertEqual(flow.read_pairs(files[-1]), {"A": "1"})
        for path in files[-11:-1]:                          # the comment lines with a byte to hide
            with self.assertRaises(flow.Refused):
                flow.read_pairs(path)
        self.assertEqual(flow.read_pairs(files[6]), {"machine_id": "abc123"})       # blanks at the end
        self.assertEqual(flow.read_pairs(files[32]), {"A": "1", "B": "2", "C": "a=b", "D": ""})

    def test_both_readers_read_the_same_machine_id(self) -> None:
        files = []
        for number, data in enumerate(ODD_IDS):
            files.append(self.host.tmp / f"id-{number:02d}")
            files[-1].write_bytes(data)
        from_bash = self.bash_reader('if id="$(machine_id "$f")"; then printf "ok %s" "$id"; else printf "refused"; fi; '
                                     'printf "\\x1e"', files)
        self.assertEqual(len(from_bash), len(ODD_IDS))
        patch = mock.patch.dict(os.environ, {"E3_ROOT": str(self.host.root)})
        patch.start()
        self.addCleanup(patch.stop)
        got = []
        for path, data, bash in zip(files, ODD_IDS, from_bash):
            with self.subTest(data=data):
                shutil.copy(path, self.host.root / "etc" / "machine-id")
                have = flow.machine_id()
                self.assertEqual(bash, f"ok {have}" if have else "refused")
                got.append(have)
        self.assertEqual([x for x in got if x], ["abc123"] * 5 + ["a" * 64, "AbC-123", "abc123"])

    def test_a_marker_outside_the_grammar_names_no_machine_for_either(self) -> None:
        self.host.mounted.write_text(UUID + "\n", encoding="utf-8")
        trial_dir = self.host.trial()
        for marker in (b" machine_id=abc123\n", b"machine_id =abc123\n", b"machine_id=zzz\nmachine_id=abc123\n",
                       b"machine_id=abc123\nmachine_id=other\n", b"machine_id=abc123\n\xff\n",
                       b"#\x80\nmachine_id=abc123\n", b"# the marker \xe2\x80\x94 one line\nmachine_id=abc123\n"):
            with self.subTest(marker=marker):
                self.host.marker.write_bytes(marker)
                res = self.host.flow("verify")
                self.assertEqual(res.returncode, 1)
                self.assertIn("no marker file names this machine", res.stdout)
                res = self.host.reset("K4", trial_dir, "--real", "--wait-s", "0")
                self.assertEqual((res.returncode, res.stderr.count("Traceback")), (flow.EXIT_NOT_THIS_HOST, 0))
                self.assertEqual(self.host.boot().returncode, 3)
                self.assert_nothing_triggered()
        (self.host.root / "etc/machine-id").write_text("abc123\nzzz\n", encoding="utf-8")
        self.host.marker.write_text("machine_id=abc123\n", encoding="utf-8")
        self.assertEqual(self.host.reset("K4", trial_dir, "--real", "--wait-s", "0").returncode,
                         flow.EXIT_NOT_THIS_HOST)
        self.assertEqual(self.host.boot().returncode, 3)
        self.assert_nothing_triggered()

    def test_settings_outside_the_grammar_are_refused_by_both(self) -> None:
        self.host.write_state()
        good = self.host.conf.read_text()
        texts = (good.replace("E3_STATE_DIR=", " E3_STATE_DIR="),
                 good + f"E3_END_EPOCH={self.host.end - 1800}\n",
                 f"E3_END_EPOCH={self.host.end - 1800}\n" + good,
                 good.replace("E3_OUT_DIR=", "export E3_OUT_DIR="), good + "\xe9\n",
                 "# end time \u2014 seconds\n" + good, good + "#\x01\n")
        for data in (*(text.encode("utf-8") for text in texts), b"#\x80\n" + good.encode("utf-8")):
            with self.subTest(data=data[:20] + b" ... " + data[-40:]):
                self.clear()
                self.host.conf.write_bytes(data)
                self.assertEqual(self.host.boot().returncode, 1)
                self.assertEqual(self.host.lines(), ["shutdown -h +5"])
                # No setting is believed, so the line is in the log of the default folder.
                self.assertIn("the settings file cannot be read",
                              (self.host.root / "var/lib/copack-e3/reboot.log").read_text())
                res = self.host.flow("verify")
                self.assertEqual((res.returncode, res.stderr.count("Traceback")), (flow.EXIT_REFUSED, 0))
                self.assertEqual(self.host.reset("K4", self.host.trial()).returncode, flow.EXIT_REFUSED)
        self.assertEqual(self.host.resets(), [])


class MountTest(Case):
    def finding(self) -> Path:
        found = sorted((self.host.state_dir / "findings").glob("*-mount"))
        self.assertEqual(len(found), 1)
        return found[0]

    def assert_stopped_with_the_kernel_log(self, res: subprocess.CompletedProcess[str]) -> None:
        self.assertEqual(res.returncode, flow.EXIT_STOPPED, res.stderr)
        self.assertIn("is not mounted", self.stopped())
        self.assertIn("XFS: log mount failed", (self.finding() / "kernel.log").read_text())
        # Each line says whether its UUID is the wanted one, and holds no UUID.
        self.assertEqual((self.finding() / "lsblk.txt").read_text().splitlines(), [
            'NAME="nvme0n1p1" UUID_IS="other" FSTYPE="ext4" SIZE="40G" MOUNTPOINT="/" MODEL=""',
            'NAME="nvme1n1" UUID_IS="wanted" FSTYPE="xfs" SIZE="838.2G" MOUNTPOINT="" MODEL="Instance Storage"',
            'NAME="nvme2n1" UUID_IS="none" FSTYPE="" SIZE="838.2G" MOUNTPOINT="" MODEL="Instance Storage"',
            '(a line that is not KEY="value" pairs was left out)',
            'lsblk rc=0'])
        for path in self.host.state_dir.rglob("*"):
            if path.is_file():
                text = path.read_text(encoding="utf-8", errors="replace")
                for uuid in (UUID, ROOT_UUID, "1234" * 3, "-".join(DIGITS)):
                    self.assertNotIn(uuid, text, path.name)
        lines = self.host.lines()
        self.assertEqual(lines[0], "shutdown -h +60")
        self.assertEqual(sum(x.startswith("mount") for x in lines), 1)     # one try, no second way
        self.assertEqual(self.resumed(), [])
        self.assertIn("report stop", lines)

    def test_a_drive_whose_uuid_is_not_found_is_a_finding(self) -> None:
        (self.host.tmp / "mount.mode").write_text("absent\n", encoding="utf-8")
        self.host.trial()
        self.assert_stopped_with_the_kernel_log(self.host.boot())
        self.assertEqual((self.finding() / "mount.txt").read_text(),
                         f"mount rc=0; at {self.host.mount_dir}: no file system of its own\n")

    def test_a_mount_that_fails_is_a_finding(self) -> None:
        (self.host.tmp / "mount.mode").write_text("fail\n", encoding="utf-8")
        self.host.trial()
        self.assert_stopped_with_the_kernel_log(self.host.boot())
        text = (self.finding() / "mount.txt").read_text()
        self.assertEqual(text, "mount: UUID=<wanted>: wrong fs type, bad superblock\n"
                               f"mount rc=32; at {self.host.mount_dir}: no file system of its own\n")

    def test_another_drive_at_the_folder_is_a_finding(self) -> None:
        (self.host.tmp / "mount.mode").write_text("other\n", encoding="utf-8")
        self.host.trial()
        self.assert_stopped_with_the_kernel_log(self.host.boot())
        self.assertEqual((self.finding() / "mount.txt").read_text(),
                         f"mount rc=0; at {self.host.mount_dir}: another file system than the wanted one\n")

    def test_the_drive_at_another_folder_is_not_the_mount(self) -> None:
        # findmnt names the file system that holds the folder. When that is not a mount at
        # the folder itself, the drive is not there, whatever its UUID.
        stub(self.host.root / "usr/bin/findmnt", f'echo "{UUID} /"')
        self.host.trial()
        self.assert_stopped_with_the_kernel_log(self.host.boot())

    def test_a_drive_that_is_mounted_is_not_mounted_again(self) -> None:
        self.host.mounted.write_text(UUID + "\n", encoding="utf-8")
        self.host.write_state()
        self.assertEqual(self.host.boot().returncode, 0)
        self.assertFalse(any(x.startswith("mount") for x in self.host.lines()))
        self.assertEqual(len(self.resumed()), 1)

    def test_a_uuid_or_a_folder_that_could_be_an_option_never_reaches_mount(self) -> None:
        self.host.write_state()
        self.host.mounted.write_text(UUID + "\n", encoding="utf-8")
        cases = (("E3_DRIVE_UUID", "", "E3_DRIVE_UUID"), ("E3_DRIVE_UUID", "x -o remount,rw", "E3_DRIVE_UUID"),
                 ("E3_DRIVE_UUID", "-o", "E3_DRIVE_UUID"), ("E3_DRIVE_UUID", "1111/../2222", "E3_DRIVE_UUID"),
                 # A UUID that reads as an account number in a log: the last group of digits
                 # only, or three groups in a row of digits only.
                 ("E3_DRIVE_UUID", ROOT_UUID, "E3_DRIVE_UUID has a last group of digits only"),
                 ("E3_DRIVE_UUID", "0a1b2c3d-aaaa-bbbb-cccc-" + "1234" * 3, "E3_DRIVE_UUID has a last group"),
                 ("E3_DRIVE_UUID", "-".join(("0a1b2c3d", *DIGITS, "aabbccddeeff")), "E3_DRIVE_UUID has a last group"),
                 ("E3_DRIVE_UUID", "abcd-" + "5678", "E3_DRIVE_UUID has a last group"),
                 ("E3_DRIVE_UUID", "5" * 16, "E3_DRIVE_UUID has a last group"),
                 ("E3_MOUNT_DIR", "--bind", "E3_MOUNT_DIR"), ("E3_MOUNT_DIR", "mnt/nvme", "E3_MOUNT_DIR"),
                 ("E3_MOUNT_DIR", "/tmp/nv me", "E3_MOUNT_DIR"), ("E3_MOUNT_DIR", "/tmp/../etc", "E3_MOUNT_DIR"),
                 ("E3_MOUNT_DIR", "/" + "m" * 5000, "E3_MOUNT_DIR"))
        for key, value, message in cases:
            with self.subTest(key=key, value=value[:30]):
                self.clear()
                self.host.settings.update({"E3_DRIVE_UUID": UUID, "E3_MOUNT_DIR": str(self.host.mount_dir)})
                self.host.settings[key] = value
                self.host.write_conf()
                res = self.host.boot()
                self.assertEqual((res.returncode, res.stderr.count("Traceback")), (flow.EXIT_STOPPED, 0))
                self.assertIn(f"the settings: {message}", self.stopped())
                self.assertEqual(self.host.lines(), ["shutdown -h +60", "report stop"])
                res = self.host.flow("verify")
                self.assertEqual(res.returncode, 1)
                self.assertIn(f"VERIFY: {message}", res.stdout)
                self.assertEqual(self.host.reset("K4", self.host.trial()).returncode, flow.EXIT_REFUSED)

    def test_which_uuids_read_as_a_number(self) -> None:
        a, b, c = DIGITS
        for uuid, refused in (
                (UUID, False), ("0a1b2c3d-1a2b-4c3d-9e8f-00112233aabb", False),
                (f"0a1b2c3d-{a}-{b}-9e8f-00112233aabb", False),       # two groups of digits
                (f"{a}{b}-{a}-{b}-9e8f-00112233aabb", True),          # the first three: refused too
                (f"{a}-abcd", False), ("abcd-" + a, True), (a, True), ("abcd", False),
                (f"0a1b2c3d-{a}-{b}-{c}-00112233aabb", True), (f"{a}-{b}-{c}-abcd", True),
                ("0a1b2c3d-1a2b-4c3d-9e8f-" + "1234" * 3, True), (ROOT_UUID, True)):
            with self.subTest(uuid=uuid):
                self.assertEqual(flow.uuid_reads_as_a_number(uuid), refused)

    def test_the_kits_own_setup_command_runs_after_the_mount(self) -> None:
        self.host.write_state()
        extra = self.host.tmp / "extra.sh"
        stub(extra, f'echo "extra $*" >> "{self.host.calls}"')
        self.host.settings["E3_HOST_SETUP_CMD"] = f"sh {extra} 'one word' $(x) ; &"
        self.host.write_conf()
        self.assertEqual(self.host.boot().returncode, 0)
        self.assertEqual([x.split()[0] for x in self.host.lines()],
                         ["shutdown", "setup", "mount", "extra", "report", "driver", "report"])
        self.assertIn("extra one word $(x) ; &", self.host.lines())      # words, not a shell
        stub(extra, "exit 9")
        self.clear()
        self.assertEqual(self.host.boot().returncode, flow.EXIT_STOPPED)
        self.assertIn("E3_HOST_SETUP_CMD ended with 9", self.stopped())
        self.assertEqual(self.resumed(), [])

    def test_a_host_setup_that_fails_stops_the_plan(self) -> None:
        self.host.write_state()
        stub(self.host.repo / "scripts" / "setup_kvm_vm.sh", "exit 7")
        self.assertEqual(self.host.boot().returncode, flow.EXIT_STOPPED)
        self.assertIn("host setup ended with 7", self.stopped())
        self.assertEqual(self.host.lines(), ["shutdown -h +60", "report stop"])


class ResetStepTest(Case):
    def test_the_records_of_a_trial(self) -> None:
        trial_dir = self.host.trial()
        (self.host.out_dir / (STATE + ".prev")).write_text("{}", encoding="utf-8")
        _cfg, run_id, records, folders = self.in_process(trial_dir)
        self.assertEqual(run_id, "e3crash-00aa11bb22cc33dd")
        self.assertEqual([str(p.relative_to(self.host.out_dir)) for p in records],
                         ["trials/c01-t0001/hook-1.json",                 # the hook's line
                          "trials/c01-t0001/ledger/a001.jsonl",
                          "trials/c01-t0001/ledger/a003.jsonl",           # holds "commit reached"
                          "trials/c01-t0001/partial.json",                # the boot voids a trial without it
                          STATE, STATE + ".prev"])                        # the resume state
        self.assertIn("commit_reached", records[2].read_text())
        self.assertEqual(folders, [self.host.out_dir / "trials"])        # the trial folder's own entry

    def test_the_records_are_synced_before_the_trigger(self) -> None:
        cfg, run_id, records, folders = self.in_process(self.host.trial())
        events: list[tuple[str, str]] = []
        real_fsync = os.fsync

        def fsync(fd: int) -> None:
            events.append(("fsync", os.readlink(f"/proc/self/fd/{fd}")))
            real_fsync(fd)

        def trigger(kind: str, trial: str, real: bool, _cfg: object) -> None:
            events.append(("trigger", kind))

        with mock.patch.object(flow.os, "fsync", fsync), mock.patch.object(flow, "trigger", trigger), \
                mock.patch.object(flow.os, "sync", side_effect=AssertionError("a sync of everything")):
            self.assertEqual(flow.reset("K4", run_id, "c01-t0001", records, False, 0, cfg, folders=folders), 0)
        self.assertEqual(events[-1], ("trigger", "K4"))
        self.assertEqual(sum(e[0] == "trigger" for e in events), 1)
        synced = [e[1] for e in events[:-1]]
        self.assertEqual(len(records), 5)
        for path in records + [cfg.resets]:
            self.assertIn(str(path.resolve()), synced)              # the file
            self.assertIn(str(path.parent.resolve()), synced)       # and its directory
            self.assertLess(synced.index(str(path.resolve())),
                            len(synced) - 1 - synced[::-1].index(str(path.parent.resolve())))
        self.assertIn(str((self.host.out_dir / "trials").resolve()), synced)
        # The mark of this reset: an empty file, synced with its folder before the armed line.
        mark = self.host.state_dir / "armed" / f"{run_id}.c01-t0001.standin"
        self.assertEqual(mark.read_bytes(), b"")
        at = synced.index(str(mark.resolve()))
        self.assertEqual(synced[at + 1], str(mark.parent.resolve()))
        self.assertLess(at, synced.index(str(cfg.resets.resolve())))
        # The armed line, "the last line before", is the last thing synced.
        self.assertEqual(synced[-2:], [str(cfg.resets.resolve()), str(cfg.resets.parent.resolve())])

    def test_a_sync_that_fails_means_no_trigger(self) -> None:
        cfg, run_id, records, folders = self.in_process(self.host.trial())
        real_fsync = os.fsync
        for broken in records + folders:
            def fsync(fd: int, broken: Path = broken) -> None:
                if os.readlink(f"/proc/self/fd/{fd}") == str(broken.resolve()):
                    raise OSError(5, "Input/output error")
                real_fsync(fd)

            with self.subTest(record=broken.name), mock.patch.object(flow.os, "fsync", fsync), \
                    mock.patch.object(flow, "trigger") as trigger:
                with self.assertRaises(flow.Refused):
                    flow.reset("K4", run_id, "c01-t0001", records, False, 0, cfg, folders=folders)
                trigger.assert_not_called()
        self.assert_nothing_triggered()

    def test_a_failed_sync_of_the_armed_line_is_closed_by_a_not_sent_line(self) -> None:
        cfg, run_id, records, folders = self.in_process(self.host.trial())
        real_fsync = os.fsync
        failed = []

        def fsync(fd: int) -> None:     # the first sync of resets.jsonl fails, once
            if os.readlink(f"/proc/self/fd/{fd}") == str(cfg.resets.resolve()) and not failed:
                failed.append(1)
                raise OSError(5, "Input/output error")
            real_fsync(fd)

        with mock.patch.object(flow.os, "fsync", fsync), mock.patch.object(flow, "trigger") as trigger:
            with self.assertRaises(flow.Refused):
                flow.reset("K4", run_id, "c01-t0001", records, True, 0, cfg, folders=folders)
            trigger.assert_not_called()
        rows = self.host.resets()
        self.assertEqual([(r["event"], r["run_id"], r["trial"], r["real"]) for r in rows],
                         [("armed", run_id, "c01-t0001", True), ("not_sent", run_id, "c01-t0001", True)])
        self.assertIsNone(flow.last_armed(cfg))             # the line is closed
        # A boot 16 minutes later does not stop the plan for it.
        self.host.set_now(flow.LATE_S + 60)
        self.assertEqual(self.host.boot().returncode, 0)
        self.assertEqual(self.stopped(), "")
        self.assertEqual([r["event"] for r in self.host.resets()], ["armed", "not_sent"])
        # And the trial can be tried again.
        self.host.trial()
        with mock.patch.object(flow, "trigger") as trigger:
            self.assertEqual(flow.reset("K4", run_id, "c01-t0001", records, True, 0, cfg, folders=folders),
                             flow.EXIT_STILL_UP)
            trigger.assert_called_once()

    def test_the_stand_in_is_the_default_also_on_the_marked_machine(self) -> None:
        res = self.host.reset("K4", self.host.trial())
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertRegex((self.host.state_dir / "trigger.standin").read_text(),
                         r"^K4 c01-t0001 \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z\n$")
        self.assertFalse((self.host.root / "proc/sysrq-trigger").exists())
        armed = self.host.resets()
        self.assertEqual([(r["event"], r["run_id"], r["trial"], r["kind"], r["real"]) for r in armed],
                         [("armed", "e3crash-00aa11bb22cc33dd", "c01-t0001", "K4", False)])
        self.assertEqual(len(armed[0]["records"]), 5)
        self.assertEqual(self.host.lines(), [])
        # The time of the armed line is kept for the next boot's timer, and it never goes back.
        last = self.host.state_dir / "last-epoch-ms"
        self.assertEqual(last.read_text(), f"{armed[0]['epoch_ms']}\n")
        last.write_text(f"{armed[0]['epoch_ms'] + 7_200_000}\n")
        self.assertEqual(self.host.reset("K5", self.host.trial("K5", run_id="e3crash-0000000000000002")).returncode, 0)
        self.assertEqual(last.read_text(), f"{armed[0]['epoch_ms'] + 7_200_000}\n")

    def test_the_trial_folder_can_be_given_as_an_option(self) -> None:
        res = self.host.flow("reset", "--kind", "K5", "--trial-dir", str(self.host.trial("K5")))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.host.resets()[0]["kind"], "K5")

    def test_the_real_reset_with_the_marker_writes_b_after_the_armed_line(self) -> None:
        res = self.host.reset("K4", self.host.trial(), "--real", "--wait-s", "0")
        # The stand-in for /proc/sysrq-trigger is a plain file, so the "host" is still up.
        self.assertEqual(res.returncode, flow.EXIT_STILL_UP, res.stderr)
        self.assertEqual((self.host.root / "proc/sysrq-trigger").read_text(), "b")
        self.assertEqual([(r["event"], r["real"]) for r in self.host.resets()],
                         [("armed", True), ("still_up", True)])
        self.assertFalse((self.host.state_dir / "trigger.standin").exists())
        self.assertEqual(self.host.lines(), [])

    def test_the_real_clean_reboot_with_the_marker_calls_systemctl_by_its_full_path(self) -> None:
        res = self.host.reset("K5", self.host.trial("K5"), "--real", "--wait-s", "0")
        self.assertEqual(res.returncode, flow.EXIT_STILL_UP, res.stderr)
        self.assertEqual(self.host.lines(), ["systemctl reboot"])
        self.assertFalse((self.host.root / "proc/sysrq-trigger").exists())

    def test_a_trigger_that_leaves_the_stand_in_root_is_refused(self) -> None:
        # A stand-in root with a link to the real /proc, or to the real systemctl, would
        # restart this host. The link here goes to a plain file outside the root.
        outside = self.host.tmp / "outside"
        outside.write_text("untouched", encoding="utf-8")
        (self.host.root / "proc" / "sysrq-trigger").symlink_to(outside)
        res = self.host.reset("K4", self.host.trial(), "--real", "--wait-s", "0")
        self.assertEqual(res.returncode, flow.EXIT_REFUSED, res.stderr)
        self.assertIn("resolves outside it", res.stderr)
        self.assertEqual(outside.read_text(), "untouched")
        self.assertEqual(self.host.resets(), [])
        elsewhere = self.host.tmp / "elsewhere"
        stub(elsewhere / "systemctl", f'echo "OUTSIDE systemctl $*" >> "{self.host.calls}"')
        (self.host.root / "usr" / "bin" / "systemctl").unlink()
        (self.host.root / "usr" / "bin" / "systemctl").symlink_to(elsewhere / "systemctl")
        res = self.host.reset("K5", self.host.trial("K5"), "--real", "--wait-s", "0")
        self.assertEqual(res.returncode, flow.EXIT_REFUSED, res.stderr)
        self.assertEqual(self.host.flow("probe", "--real", "--wait-s", "0").returncode, flow.EXIT_REFUSED)
        self.assertEqual(self.host.lines(), [])
        self.assertEqual(outside.read_text(), "untouched")
        self.assertEqual([r for r in self.host.resets() if r["event"] == "armed"], [])

    def test_a_trial_without_its_records_or_its_resume_state_is_not_reset(self) -> None:
        def no_hook(d: Path) -> None:
            (d / "hook-1.json").unlink()

        def no_ledger(d: Path) -> None:
            for path in (d / "ledger").iterdir():
                path.unlink()

        def no_partial(d: Path) -> None:
            (d / "partial.json").unlink()

        def no_state(d: Path) -> None:
            (self.host.out_dir / STATE).unlink()

        def cut_state(d: Path) -> None:
            path = self.host.out_dir / STATE
            path.write_text(path.read_text()[:60], encoding="utf-8")

        cases = [
            (no_hook, "no hook line"), (no_ledger, "no ledger"), (no_partial, "no partial.json"),
            # The driver's resume voids a trial whose partial.json is empty.
            *[(lambda d, text=text: (d / "partial.json").write_text(text), "is not a JSON object with content")
              for text in ("", "{}", "[1]", "null", '"x"', '{"target": ', "\x00")],
            (no_state, "cannot be read"), (cut_state, "cannot be read"),
            (lambda d: self.host.write_state(phase="at_hook"), "the resume state names"),
            (lambda d: self.host.write_state(phase="idle"), "the resume state names"),
            (lambda d: self.host.write_state(phase="interrupt_sent", next=1), "the resume state names"),
            (lambda d: self.host.write_state(phase="interrupt_sent", done=True), "the resume state names"),
            (lambda d: (self.host.out_dir / STATE).write_text("[]"), "cannot be read"),
            (lambda d: self.host.write_state(phase="interrupt_sent", run_id=None), "no run_id"),
            (lambda d: self.host.write_state(phase="interrupt_sent", run_id="a b"), "no run_id"),
            (lambda d: self.host.write_state(phase="interrupt_sent", exp="E62"), "is not COPACK_EXPERIMENT_ID"),
        ]
        for change, message in cases:
            with self.subTest(message=message, change=getattr(change, "__name__", "state")):
                trial_dir = self.host.trial()
                change(trial_dir)
                res = self.host.reset("K4", trial_dir)
                self.assertEqual(res.returncode, flow.EXIT_REFUSED, res.stderr)
                self.assertIn(message, res.stderr)
                self.assert_nothing_triggered()
        # The state names a clean reboot, the command a reset; and another trial's folder.
        res = self.host.reset("K4", self.host.trial("K5"))
        self.assertIn("the resume state names", res.stderr)
        other = self.host.out_dir / "trials" / "c01-t0002"
        (self.host.out_dir / "trials" / "c01-t0001").rename(other)
        self.assertIn("the resume state names", self.host.reset("K5", other).stderr)
        self.assertEqual(self.host.flow("reset", "--kind", "K4").returncode, flow.EXIT_REFUSED)   # no folder
        self.assert_nothing_triggered()

    def test_records_on_the_experiments_drive_are_refused(self) -> None:
        trial_dir = self.host.trial(out_dir=self.host.mount_dir / "out")
        res = self.host.reset("K4", trial_dir)
        self.assertEqual(res.returncode, flow.EXIT_REFUSED)
        self.assertIn("not on the root volume", res.stderr)
        self.assert_nothing_triggered()

    def test_the_flows_own_folder_on_the_experiments_drive_is_refused(self) -> None:
        self.host.settings["E3_STATE_DIR"] = str(self.host.mount_dir / "e3")
        self.host.write_conf()
        res = self.host.reset("K4", self.host.trial())
        self.assertEqual(res.returncode, flow.EXIT_REFUSED)
        self.assertIn("is on the experiment's drive", res.stderr)
        self.assertFalse((self.host.mount_dir / "e3" / "resets.jsonl").exists())
        self.assertFalse((self.host.mount_dir / "e3" / "trigger.standin").exists())
        self.assertEqual(self.host.flow("probe").returncode, flow.EXIT_REFUSED)
        self.assertFalse((self.host.mount_dir / "e3" / "trigger.standin").exists())

    def test_one_trial_of_one_run_is_reset_once(self) -> None:
        trial_dir = self.host.trial()
        self.assertEqual(self.host.reset("K4", trial_dir).returncode, 0)
        res = self.host.reset("K4", trial_dir)
        self.assertEqual(res.returncode, flow.EXIT_REFUSED)
        self.assertIn("armed before", res.stderr)
        self.assertEqual(len((self.host.state_dir / "trigger.standin").read_text().splitlines()), 1)
        # A stand-in line (a dry run on the machine) does not use the trial's one real reset.
        self.assertEqual(self.host.reset("K4", trial_dir, "--real", "--wait-s", "0").returncode,
                         flow.EXIT_STILL_UP)
        res = self.host.reset("K4", trial_dir, "--real", "--wait-s", "0")
        self.assertEqual(res.returncode, flow.EXIT_REFUSED)
        self.assertEqual((self.host.root / "proc/sysrq-trigger").read_text(), "b")       # one write
        self.assertEqual([(r["event"], r["real"]) for r in self.host.resets()],
                         [("armed", False), ("armed", True), ("still_up", True)])

    def test_a_second_run_on_the_machine_starts_its_trial_ids_again(self) -> None:
        # The driver's trial ids start at c01-t0001 in every run, and a run has a new OUT.
        self.assertEqual(self.host.reset("K4", self.host.trial()).returncode, 0)
        second = self.host.tmp / "rootvol" / "out2"
        trial_dir = self.host.trial(out_dir=second, run_id="e3crash-ffee00112233aabb")
        res = self.host.reset("K4", trial_dir)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual([(r["run_id"], r["trial"]) for r in self.host.resets()],
                         [("e3crash-00aa11bb22cc33dd", "c01-t0001"), ("e3crash-ffee00112233aabb", "c01-t0001")])
        self.assertEqual(self.host.reset("K4", trial_dir).returncode, flow.EXIT_REFUSED)

    def test_a_trial_is_reset_once_also_when_resets_jsonl_is_lost(self) -> None:
        # The mark armed/<run_id>.<trial>.<real or standin> holds the rule with no line to read.
        resets = self.host.state_dir / "resets.jsonl"
        sysrq = self.host.root / "proc/sysrq-trigger"

        def gone() -> None:
            resets.unlink()

        def emptied() -> None:
            resets.write_text("", encoding="utf-8")

        def another_run_in_the_line() -> None:
            resets.write_text(resets.read_text().replace("e3crash-", "e3crash-ff"), encoding="utf-8")

        for number, lose in enumerate((gone, emptied, another_run_in_the_line)):
            for more in (("--real", "--wait-s", "0"), ()):
                with self.subTest(lose=lose.__name__, real=bool(more)):
                    run_id = f"e3crash-{number:015x}{len(more)}"
                    trial_dir = self.host.trial(run_id=run_id)
                    first = self.host.reset("K4", trial_dir, *more)
                    self.assertEqual(first.returncode, flow.EXIT_STILL_UP if more else 0, first.stderr)
                    mark = self.host.state_dir / "armed" / f"{run_id}.c01-t0001.{'real' if more else 'standin'}"
                    self.assertEqual(mark.read_bytes(), b"")
                    sysrq.unlink(missing_ok=True)
                    standin = self.host.state_dir / "trigger.standin"
                    before = standin.read_text() if standin.exists() else ""
                    lose()
                    res = self.host.reset("K4", trial_dir, *more)
                    self.assertEqual(res.returncode, flow.EXIT_REFUSED, res.stderr)
                    self.assertIn("was armed before", res.stderr)
                    self.assertFalse(sysrq.exists())
                    self.assertEqual(standin.read_text() if standin.exists() else "", before)
                    self.assertEqual([r for r in self.host.resets() if r.get("run_id") == run_id], [])
        self.assertEqual(self.host.lines(), [])

    def test_of_two_reset_steps_at_one_moment_only_one_goes_on(self) -> None:
        # Both pass the look at the mark; the second one's O_EXCL fails. No not_sent line
        # comes from it: that line would take the first one's armed line back.
        cfg, run_id, records, folders = self.in_process(self.host.trial())
        with mock.patch.object(flow.os.path, "lexists", return_value=False):
            self.assertEqual(flow.reset("K4", run_id, "c01-t0001", records, False, 0, cfg, folders=folders), 0)
            (cfg.resets).unlink()
            with mock.patch.object(flow, "trigger") as trigger, self.assertRaises(flow.Refused) as caught:
                flow.reset("K4", run_id, "c01-t0001", records, False, 0, cfg, folders=folders)
            trigger.assert_not_called()
        self.assertIn("was armed before", str(caught.exception))
        self.assertEqual(self.host.resets(), [])
        self.assertTrue((self.host.state_dir / "armed" / f"{run_id}.c01-t0001.standin").exists())

    def test_a_line_of_resets_jsonl_that_is_not_whole_json_refuses_every_reset(self) -> None:
        # A cut line may be the armed line of any trial, so no trial is reset after it.
        trial_dir = self.host.trial()
        self.host.state_dir.mkdir(parents=True)
        resets = self.host.state_dir / "resets.jsonl"
        whole = b'{"event": "back", "trial": "x", "run_id": "other"}\n'
        for data in (whole + b'{"event": "armed", "run_id": "e3crash-00aa11', b'{"event"\n' + whole,
                     b"[1, 2]\n", b"null\n", b"armed\n", whole + b"\xff\n", whole + b"\x00"):
            for more in ((), ("--real", "--wait-s", "0")):
                with self.subTest(data=data, real=bool(more)):
                    resets.write_bytes(data)
                    res = self.host.reset("K4", trial_dir, *more)
                    self.assertEqual(res.returncode, flow.EXIT_REFUSED, res.stderr)
                    self.assertIn("is not whole JSON", res.stderr)
                    self.assertEqual(resets.read_bytes(), data)
                    self.assertFalse((self.host.state_dir / "trigger.standin").exists())
                    self.assertFalse((self.host.root / "proc/sysrq-trigger").exists())
                    self.assertFalse((self.host.state_dir / "armed").exists())
        self.assertEqual(self.host.lines(), [])
        # Whole lines, with empty lines between them and no newline at the end: it goes on.
        resets.write_bytes(whole + b"\n  \n" + whole.rstrip(b"\n"))
        self.assertEqual(self.host.reset("K4", trial_dir).returncode, 0)
        self.assertEqual(flow.resets_fault(self.host.state_dir / "no-such-file"), "")

    def test_bad_input_is_refused(self) -> None:
        cfg, run_id, records, folders = self.in_process(self.host.trial())
        for kind, run, trial in (("K3", run_id, "t1"), ("b", run_id, "t1"), ("K4", run_id, ""),
                                 ("K4", run_id, "t 1"), ("K4", run_id, "a/b"), ("K4", "", "t1"),
                                 ("K4", "r 1", "t1")):
            with self.subTest(kind=kind, trial=trial, run=run), self.assertRaises(flow.Refused):
                flow.reset(kind, run, trial, records, False, 0, cfg)
        self.assert_nothing_triggered()
        self.assertEqual(self.host.flow("reset", "--kind", "K3").returncode, 2)


class AfterBootTest(Case):
    def check(self) -> dict:
        found = sorted(self.host.state_dir.glob("after-boot-*.json"))
        self.assertEqual(len(found), 1)
        return json.loads(found[0].read_text(encoding="utf-8"))

    def checks(self) -> list[dict]:
        return [json.loads(p.read_text()) for p in sorted(self.host.state_dir.glob("after-boot-*.json"))]

    def arm_real(self, kind: str = "K5") -> None:
        """An armed line of a real reset that is still open, as a host that went down leaves it."""
        self.assertEqual(self.host.reset(kind, self.host.trial(kind)).returncode, 0)
        rows = self.host.resets()
        rows[-1]["real"] = True
        (self.host.state_dir / "resets.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_the_trial_under_way_and_the_drive_before_any_wake(self) -> None:
        trial_dir = self.host.trial()
        drive = sorted(p for p in self.host.data_dir.rglob("*") if p.is_file())
        before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in drive}
        self.assertEqual(self.host.reset("K4", trial_dir).returncode, 0)
        self.host.set_now(200)
        res = self.host.boot()
        self.assertEqual(res.returncode, 0, res.stderr)
        check = self.check()
        self.assertEqual((check["trial"]["trial_id"], check["trial"]["kind"], check["trial"]["phase"]),
                         ("c01-t0001", "K4", "interrupt_sent"))
        self.assertTrue(check["rebooted"])                  # boot-0 at the hook, boot-1 now
        self.assertEqual(check["boot_id"], boot_form("boot-1"))
        self.assertEqual(check["state_read_from"], STATE)
        self.assertEqual(check["hook_lines"], {"hook-1.json": (trial_dir / "hook-1.json").stat().st_size})
        # Every snapshot on the drive, and nothing else (the golden folder is not one).
        self.assertEqual([(Path(d["target"]).parent.name, d["gen"]["text"], d["redo"]["exists"],
                           d["redo_tmp"]["exists"]) for d in check["disk"]],
                         [("a001", "3", False, False), ("a003", "7", False, True)])
        self.assertEqual(check["disk"][1]["redo_tmp"]["bytes"], 10)
        self.assertEqual(check["reset"]["trial"], "c01-t0001")
        # The check reads only.
        self.assertEqual({p: (p.stat().st_mtime_ns, p.read_bytes()) for p in drive}, before)
        self.assertEqual(sorted(p for p in self.host.data_dir.rglob("*") if p.is_file()), drive)
        # The first line after: the time of the reboot, from the armed line to this boot.
        back = self.host.resets()[-1]
        self.assertEqual((back["event"], back["run_id"], back["trial"], back["late"]),
                         ("back", "e3crash-00aa11bb22cc33dd", "c01-t0001", False))
        self.assertAlmostEqual(back["elapsed_ms"], 200_000, delta=10_000)
        self.assertEqual(back["uptime_ms"], 42500.0)
        # The flow passes on to the driver: its entry point, after the check, with the check's path.
        self.assertEqual(len(self.resumed()), 1)
        self.assertRegex(self.resumed()[0], rf"^driver resume --out {re.escape(str(self.host.out_dir))} "
                                            r"check=.*/after-boot-\d{8}T\d{6}Z\.json$")
        self.assertEqual(self.host.lines()[0], "shutdown -h +57")     # 3630 - 200 s = 57 whole minutes

    def test_the_boot_id_is_in_the_drivers_form(self) -> None:
        # The driver writes 16 hex digits of the SHA-256 of the boot id. The same boot: not rebooted.
        raw = "6f2c1a9e-3b7d-4c1e-9a55-" + "1234" * 3       # a last group of 12 decimal digits
        (self.host.root / "proc/sys/kernel/random/boot_id").write_text(raw + "\n", encoding="utf-8")
        self.host.trial(phase="build", phase_boot_id=boot_form(raw))
        self.assertEqual(self.host.boot().returncode, 0)
        check = self.check()
        self.assertIs(check["rebooted"], False)
        self.assertEqual(check["boot_id"], boot_form(raw))
        self.assertRegex(check["boot_id"], r"^[0-9a-f]{16}$")
        for path in self.host.state_dir.rglob("*"):
            if path.is_file():
                self.assertNotIn("1234" * 3, path.read_text(errors="replace"), path.name)
        with mock.patch.dict(os.environ, {"E3_ROOT": str(self.host.root)}):
            self.assertEqual(flow.host_boot_id(), hashlib.sha256(raw.encode()).hexdigest()[:16])
            (self.host.root / "proc/sys/kernel/random/boot_id").unlink()
            self.assertEqual(flow.host_boot_id(), "")

    def test_a_second_boot_with_no_trial_under_way(self) -> None:
        for keys in ({"phase": "idle", "next": 1}, {"phase": "row", "done": True, "next": 1}):
            with self.subTest(keys=keys):
                for path in self.host.state_dir.glob("after-boot-*.json"):
                    path.unlink()
                self.host.calls.write_text("", encoding="utf-8")
                self.host.trial()                            # snapshots are on the drive
                self.host.write_state(**keys)
                res = self.host.boot()
                self.assertEqual(res.returncode, 0, res.stderr)
                check = self.check()
                self.assertIsNone(check["trial"])
                self.assertEqual(check["disk"], [])
                self.assertIsNone(check["reset"])
                self.assertEqual(check["plan_done"], bool(keys.get("done")))
                self.assertEqual(self.host.resets(), [])     # no reset was armed: no "back" line
                self.assertEqual(len(self.resumed()), 1)     # the driver decides what is next

    def test_two_boots_after_one_reset_close_the_armed_line_once(self) -> None:
        self.assertEqual(self.host.reset("K4", self.host.trial()).returncode, 0)
        self.host.set_now(200)
        self.assertEqual(self.host.boot().returncode, 0)
        # A second boot, for any reason, 16 minutes later: the line is closed already.
        self.host.set_now(200 + flow.LATE_S + 60)
        self.assertEqual(self.host.boot().returncode, 0)
        self.assertEqual([r["event"] for r in self.host.resets()], ["armed", "back"])
        self.assertEqual(self.stopped(), "")
        self.assertEqual(len(self.resumed()), 2)
        self.assertEqual([c["reset"] is None for c in self.checks()], [False, True])

    def test_a_boot_that_no_reset_step_asked_for(self) -> None:
        # The host restarted while the driver built a trial: the check names it, and the
        # driver's entry point gives it a void row.
        self.host.trial(phase="build")
        self.assertEqual(self.host.boot().returncode, 0)
        check = self.check()
        self.assertEqual(check["trial"]["phase"], "build")
        self.assertTrue(check["rebooted"])
        self.assertIsNone(check["reset"])
        self.assertEqual(len(check["disk"]), 2)
        self.assertEqual(len(self.resumed()), 1)

    def test_a_state_file_cut_in_the_middle_of_a_write_is_read_from_its_copy(self) -> None:
        self.host.trial()
        path = self.host.out_dir / STATE
        whole = path.read_text()
        (self.host.out_dir / (STATE + ".prev")).write_text(whole, encoding="utf-8")
        path.write_text(whole[: len(whole) // 2], encoding="utf-8")
        self.assertEqual(self.host.boot().returncode, 0)
        check = self.check()
        self.assertEqual(check["state_read_from"], STATE + ".prev")
        self.assertEqual(len(check["state_errors"]), 1)
        self.assertEqual(check["trial"]["trial_id"], "c01-t0001")
        self.assertEqual(len(self.resumed()), 1)
        self.assertEqual(self.stopped(), "")

    def test_a_cut_state_file_with_no_whole_copy_stops_the_plan(self) -> None:
        whole = json.dumps(self.host.write_state(phase="interrupt_sent"))
        cuts = (whole[: len(whole) // 2], "", "[1, 2]", "null", "\x00\x00\x00", "\xff\xfe")
        # The reader, for every pair of a cut file and a cut or missing copy.
        for prev in (None, *cuts):
            for text in cuts:
                with self.subTest(text=text, prev=prev):
                    (self.host.out_dir / STATE).write_text(text, encoding="latin-1")
                    if prev is not None:
                        (self.host.out_dir / (STATE + ".prev")).write_text(prev, encoding="latin-1")
                    state, name, errors = flow.read_state(self.host.out_dir)
                    self.assertEqual((state, name, len(errors)), (None, "", 2))
        # The boot, with no copy and with a cut copy.
        for prev in (None, whole[:40]):
            with self.subTest(boot_with_prev=prev):
                text = whole[: len(whole) // 2]
                (self.host.out_dir / STATE).write_text(text, encoding="utf-8")
                (self.host.out_dir / (STATE + ".prev")).unlink(missing_ok=True)
                if prev is not None:
                    (self.host.out_dir / (STATE + ".prev")).write_text(prev, encoding="utf-8")
                self.clear()
                res = self.host.boot()
                self.assertEqual(res.returncode, flow.EXIT_STOPPED, res.stderr)
                self.assertIn("cannot be read", self.stopped())
                kept = sorted((self.host.state_dir / "findings").glob("*-state-file"))[-1]
                self.assertEqual((kept / STATE).read_text(), text)
                self.assertEqual((kept / (STATE + ".prev")).exists(), prev is not None)
                self.assertEqual(self.resumed(), [])
                self.assertEqual(self.host.lines(), ["shutdown -h +60", "setup steps=limits",
                                                     *([] if prev else [f"mount -o noatime,nofail UUID={UUID} "
                                                                        f"{self.host.mount_dir}"]),
                                                     "report stop"])

    def test_no_state_file_means_no_plan_to_go_on_with(self) -> None:
        res = self.host.boot()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.stopped(), "")
        self.assertEqual(self.resumed(), [])
        self.assertIn("no state file", self.log())
        del self.host.settings["E3_OUT_DIR"]
        self.host.write_conf()
        self.assertEqual(self.host.boot().returncode, 0)
        self.assertEqual(self.resumed(), [])

    def test_a_host_that_is_back_after_more_than_15_minutes_runs_nothing_more(self) -> None:
        self.arm_real()
        self.host.set_now(flow.LATE_S + 60)
        res = self.host.boot()
        self.assertEqual(res.returncode, flow.EXIT_STOPPED, res.stderr)
        self.assertIn(f"past {flow.LATE_S} s", self.stopped())
        self.assertEqual((self.host.resets()[-1]["late"], self.host.resets()[-1]["real"]), (True, True))
        self.assertEqual(len(self.check()["disk"]), 2)       # the drive was still read
        self.assertEqual(self.resumed(), [])
        # The window's end, 3,630 s after the arm, less the boot at LATE_S + 60 s, in whole minutes.
        self.assertEqual(self.host.lines()[0], f"shutdown -h +{(3630 - (flow.LATE_S + 60)) // 60}")

    def test_a_host_back_as_late_as_in_the_first_smoke_goes_on(self) -> None:
        # E3's first smoke: a clean reboot was back in 850.5 s and a reset in 845.7 s. The rule
        # stops the plan only past LATE_S, 1,500 s: a host back in 851 s goes on.
        self.assertEqual(flow.LATE_S, 1500)
        self.arm_real()
        self.host.set_now(851)
        self.assertEqual(self.host.boot().returncode, 0)
        self.assertFalse(self.host.resets()[-1]["late"])
        self.assertEqual(len(self.resumed()), 1)

    def test_a_host_that_is_back_in_14_minutes_goes_on(self) -> None:
        self.arm_real()
        self.host.set_now(flow.LATE_S - 60)
        self.assertEqual(self.host.boot().returncode, 0)
        self.assertFalse(self.host.resets()[-1]["late"])
        self.assertEqual(len(self.resumed()), 1)

    def test_a_stand_in_line_is_never_late(self) -> None:
        # A dry run on the machine leaves a stand-in line. A boot long after it is no finding.
        self.assertEqual(self.host.reset("K5", self.host.trial("K5")).returncode, 0)
        self.host.set_now(flow.LATE_S + 60)
        self.assertEqual(self.host.boot().returncode, 0)
        self.assertEqual(self.stopped(), "")
        back = self.host.resets()[-1]
        self.assertEqual((back["event"], back["late"], back["real"]), ("back", False, False))
        self.assertEqual(len(self.resumed()), 1)

    def driver_env(self) -> list[tuple]:
        path = self.host.tmp / "driver-env.log"
        return [ast.literal_eval(x) for x in path.read_text().splitlines()] if path.exists() else []

    def test_the_runs_id_and_pattern_file_come_back_after_a_reset(self) -> None:
        patterns = self.host.tmp / "rootvol" / "leak-patterns.txt"
        patterns.write_text("", encoding="utf-8")            # an empty file is valid
        self.host.settings.update(COPACK_EXPERIMENT_ID="E62", COPACK_LEAK_PATTERNS_FILE=str(patterns))
        self.host.write_conf()
        self.host.reset("K4", self.host.trial(exp="E62"))
        # What the shell had before the reset is gone; the unit's environment has neither.
        self.host.env.pop("COPACK_EXPERIMENT_ID", None)
        self.host.env["COPACK_LEAK_PATTERNS_FILE"] = str(self.host.tmp / "a-stale-file.txt")
        self.assertEqual(self.host.boot().returncode, 0)
        self.assertEqual(self.driver_env(), [("E62", str(patterns))])
        # The smoke launch's id; and DRY needs no pattern file and passes none on.
        for exp, file, want in (("E62s", str(patterns), ("E62s", str(patterns))), ("DRY", "", ("DRY", None))):
            with self.subTest(exp=exp):
                (self.host.tmp / "driver-env.log").unlink()
                self.host.settings.update(COPACK_EXPERIMENT_ID=exp, COPACK_LEAK_PATTERNS_FILE=file)
                self.host.write_conf()
                self.host.write_state(exp=exp)
                self.assertEqual(self.host.boot().returncode, 0)
                self.assertEqual(self.driver_env(), [want])

    def test_a_run_without_its_id_or_pattern_file_does_not_go_on(self) -> None:
        self.host.write_state()
        cases = (({"COPACK_EXPERIMENT_ID": ""}, "not DRY, OLD"),
                 ({"COPACK_EXPERIMENT_ID": "E3"}, "not DRY, OLD"),
                 ({"COPACK_EXPERIMENT_ID": "e62"}, "not DRY, OLD"),
                 ({"COPACK_EXPERIMENT_ID": "E62", "COPACK_LEAK_PATTERNS_FILE": ""}, "needs COPACK_LEAK"),
                 ({"COPACK_EXPERIMENT_ID": "E62", "COPACK_LEAK_PATTERNS_FILE": "/nonexistent-e3"},
                  "is not a file"))
        for change, message in cases:
            with self.subTest(change=change):
                (self.host.state_dir / "STOPPED").unlink(missing_ok=True)
                self.host.settings.update(change)
                self.host.write_conf()
                self.assertEqual(self.host.boot().returncode, flow.EXIT_STOPPED)
                self.assertIn(message, self.stopped())
                self.assertEqual(self.resumed(), [])
                self.assertIn(message, self.host.flow("verify").stdout)

    def test_the_settings_id_must_be_the_id_that_the_run_started_with(self) -> None:
        # The driver keeps the run's id in the state file (key exp) and refuses another one.
        patterns = self.host.tmp / "rootvol" / "leak-patterns.txt"
        patterns.write_text("", encoding="utf-8")
        for settings, state in (("DRY", {"exp": "E62"}), ("E62", {"exp": "E62s"}), ("E62", {"exp": "DRY"})):
            with self.subTest(settings=settings, state=state):
                self.clear()
                self.host.settings.update(COPACK_EXPERIMENT_ID=settings, COPACK_LEAK_PATTERNS_FILE=str(patterns))
                self.host.write_conf()
                self.host.write_state(**state)
                self.assertEqual(self.host.boot().returncode, flow.EXIT_STOPPED)
                self.assertIn("the run in the state file started as", self.stopped())
                self.assertEqual(self.resumed(), [])
        # A state file of before that key is a DRY run.
        self.clear()
        state = self.host.write_state()
        del state["exp"]
        (self.host.out_dir / STATE).write_text(json.dumps(state))
        self.assertEqual(self.host.boot().returncode, flow.EXIT_STOPPED)
        self.host.settings.update(COPACK_EXPERIMENT_ID="DRY", COPACK_LEAK_PATTERNS_FILE="")
        self.host.write_conf()
        self.clear()
        self.assertEqual(self.host.boot().returncode, 0)
        self.assertEqual(len(self.resumed()), 1)

    def test_an_open_quote_in_a_command_is_found_when_the_settings_are_read(self) -> None:
        self.host.write_state()
        self.host.mounted.write_text(UUID + "\n", encoding="utf-8")
        for key in ("E3_REPORT_CMD", "E3_HOST_SETUP_CMD"):
            with self.subTest(key=key):
                self.clear()
                self.host.settings.pop("E3_HOST_SETUP_CMD", None)
                self.host.settings["E3_REPORT_CMD"] = f"sh {self.host.tmp}/report.sh"
                self.host.settings[key] = "sh -c 'echo hello"
                self.host.write_conf()
                res = self.host.flow("verify")
                self.assertEqual(res.returncode, 1)
                self.assertIn(f"VERIFY: {key} cannot be split into words", res.stdout)
                res = self.host.boot()
                self.assertEqual((res.returncode, res.stderr.count("Traceback")), (flow.EXIT_STOPPED, 0))
                self.assertIn(f"the settings: {key} cannot be split into words", self.stopped())
                self.assertEqual(self.resumed(), [])
                self.assertEqual(self.host.lines(),
                                 ["shutdown -h +60"] + (["report stop"] if key == "E3_HOST_SETUP_CMD" else []))
                res = self.host.reset("K4", self.host.trial())
                self.assertEqual((res.returncode, res.stderr.count("Traceback")), (flow.EXIT_REFUSED, 0))
                self.assertEqual(self.host.resets(), [])

    def test_no_error_in_boot_ends_with_a_traceback(self) -> None:
        self.host.write_state()
        # An armed line with no time in it; a check file's place taken by a folder; a state
        # folder that is a file.
        def armed_without_a_time() -> None:
            self.host.state_dir.mkdir(parents=True, exist_ok=True)
            (self.host.state_dir / "resets.jsonl").write_text('{"event": "armed", "trial": "t", "kind": "K4"}\n')

        def probe_file_cut() -> None:
            (self.host.state_dir / "resets.jsonl").unlink()
            (self.host.state_dir / "probe.json").write_text('{"real": fal')

        for change, message in ((armed_without_a_time, "KeyError"), (probe_file_cut, "JSONDecodeError")):
            with self.subTest(message=message):
                self.clear()
                change()
                res = self.host.boot()
                self.assertEqual((res.returncode, res.stderr.count("Traceback")), (flow.EXIT_STOPPED, 0),
                                 res.stderr)
                self.assertIn(f"the flow ended with {message}", self.stopped())
                self.assertEqual(self.host.lines()[0], "shutdown -h +60")
                self.assertEqual(self.host.lines()[-1], "report stop")
                self.assertEqual(self.resumed(), [])
        # When not even the reason can be written, the flow still ends with its own code.
        shutil.rmtree(self.host.state_dir)
        self.host.state_dir.write_text("a file where the folder should be")
        res = self.host.boot()
        self.assertEqual((res.returncode, res.stderr.count("Traceback")), (flow.EXIT_STOPPED, 0), res.stderr)
        self.assertIn("PLAN STOPPED", res.stderr)

    def test_the_flow_must_run_from_the_repository_of_the_settings(self) -> None:
        # The unit started boot.sh of another tree than E3_REPO_DIR names (here: the real one,
        # on the stand-in root). The host setup and the driver would come from the wrong tree.
        self.host.write_state()
        res = self.host.run(["bash", str(BOOT)])
        self.assertEqual((res.returncode, res.stderr.count("Traceback")), (flow.EXIT_STOPPED, 0), res.stderr)
        self.assertIn("this flow does not run from E3_REPO_DIR", self.stopped())
        self.assertEqual(self.host.lines(), ["shutdown -h +60", "report stop"])

    def test_the_report_has_a_time_limit_and_its_failure_stops_nothing(self) -> None:
        cfg = self.in_process()
        cfg.report_argv = ["sh", "-c", "sleep 30", "report"]
        start = time.monotonic()
        with mock.patch.object(flow, "REPORT_LIMIT_S", 0.5):
            flow.report(cfg, "boot", cfg.log)
        self.assertLess(time.monotonic() - start, 15)
        self.assertIn("report boot rc=error TimeoutExpired", self.log())
        self.assertEqual(flow.REPORT_LIMIT_S, 120)
        cfg.report_argv = [str(self.host.tmp / "no-such-program")]
        flow.report(cfg, "end", cfg.log)
        self.assertIn("report end rc=error FileNotFoundError", self.log())

    def test_write_json_syncs_the_new_name_after_the_rename(self) -> None:
        path = self.host.tmp / "rootvol" / "j" / "x.json"
        events: list[str] = []
        real_fsync, real_replace = os.fsync, os.replace

        def fsync(fd: int) -> None:
            events.append("fsync " + os.readlink(f"/proc/self/fd/{fd}"))
            real_fsync(fd)

        def replace(src: Path, dst: Path) -> None:
            events.append("rename")
            real_replace(src, dst)

        with mock.patch.object(flow.os, "fsync", fsync), mock.patch.object(flow.os, "replace", replace):
            flow.write_json(path, {"a": 1})
        self.assertEqual(events, [f"fsync {path.resolve()}.tmp", "rename", f"fsync {path.resolve()}",
                                  f"fsync {path.parent.resolve()}"])
        self.assertEqual(json.loads(path.read_text()), {"a": 1})

    def test_verify(self) -> None:
        res = self.host.flow("verify")
        self.assertEqual(res.returncode, 1)
        self.assertIn("is not the drive", res.stdout)
        self.assertIn("holds no last-epoch-ms", res.stdout)
        self.host.kit_setup()
        res = self.host.flow("verify")
        self.assertEqual((res.returncode, res.stdout.strip()), (0, "VERIFY OK"), res.stderr)
        # The clock that the kit writes at setup: the first boot's timer counts from it.
        last = self.host.state_dir / "last-epoch-ms"
        for text in ("", "soon\n", f"{int(time.time())}\n", f"{int(time.time() * 1000)}0\n", None):
            with self.subTest(last=text):
                last.unlink() if text is None else last.write_text(text, encoding="utf-8")
                res = self.host.flow("verify")
                self.assertEqual(res.returncode, 1)
                self.assertIn("VERIFY: E3_STATE_DIR holds no last-epoch-ms of 13 digits", res.stdout)
        # A value past the end time: every boot would power the machine off.
        last.write_text(f"{self.host.end * 1000}\n", encoding="utf-8")
        self.assertIn("VERIFY: E3_END_EPOCH is less than 60 s ahead", self.host.flow("verify").stdout)
        self.host.kit_setup()
        self.host.settings["E3_OUT_DIR"] = str(self.host.mount_dir / "out")
        self.host.write_conf()
        self.assertIn("E3_OUT_DIR is on the experiment's drive", self.host.flow("verify").stdout)
        self.assertEqual(self.host.lines(), [])              # it changes nothing

    def test_verify_refuses_a_state_folder_that_does_not_live_through_a_reboot(self) -> None:
        self.host.kit_setup()
        mounts = self.host.root / "proc" / "mounts"
        folder = self.host.state_dir.resolve()              # /proc/mounts names real paths
        for line, kind in ((f"tmpfs {folder.parent} tmpfs rw 0 0\n", "tmpfs"),
                           (f"none {folder} ramfs rw 0 0\n", "ramfs"), (None, "")):
            with self.subTest(kind=kind):
                mounts.write_text(("/dev/root / ext4 rw 0 0\n" + line) if line else "", encoding="utf-8")
                res = self.host.flow("verify")
                self.assertEqual(res.returncode, 1)
                self.assertIn(f"VERIFY: E3_STATE_DIR is on a file system of type '{kind}', not on a disk", res.stdout)
        # A disk mounted below a tmpfs is a disk.
        mounts.write_text(f"/dev/root / ext4 rw 0 0\ntmpfs {self.host.tmp.resolve()} tmpfs rw 0 0\n"
                          f"/dev/sdb1 {folder.parent} xfs rw 0 0\n", encoding="utf-8")
        self.assertEqual(self.host.flow("verify").stdout.strip(), "VERIFY OK")

    def test_verify_checks_the_units_and_the_repository_against_the_settings(self) -> None:
        self.host.kit_setup()
        # The folder goes into the units' ExecStart lines as it is: no '%', '$', quote or
        # backslash, which systemd would read in its own way.
        for value in ("/opt/co%pack", "/opt/$HOME/repo", "/opt/re'po", '/opt/re"po', "/opt/re\\po",
                      "/opt/repo;x", "/opt/re:po", "opt/repo"):
            with self.subTest(repo=value):
                self.host.settings["E3_REPO_DIR"] = value
                self.host.write_conf()
                res = self.host.flow("verify")
                self.assertEqual(res.returncode, 1)
                self.assertIn("VERIFY: E3_REPO_DIR is not set, or is not an absolute path of letters, "
                              "digits, '.', '_', '/' and '-'", res.stdout)
                self.assertEqual(self.host.reset("K4", self.host.trial()).returncode, flow.EXIT_REFUSED)
        self.assertEqual(self.host.resets(), [])
        self.host.settings["E3_REPO_DIR"] = str(self.host.repo)
        self.host.write_conf()
        self.assertRegex(str(self.host.repo), r"^/[A-Za-z0-9._/-]+$")
        folder = self.host.root / "etc" / "systemd" / "system"
        # The templates as they are, with the placeholder still in them.
        for name in UNITS:
            shutil.copy(FOLDER / name, folder / name)
        res = self.host.flow("verify")
        self.assertEqual(res.returncode, 1)
        for name in UNITS:
            self.assertIn(f"VERIFY: the unit {name} is not installed with the line 'ExecStart=/bin/bash "
                          f"{self.host.repo}/scripts/e3/reboot/boot.sh", res.stdout)
        # Units that start another repository; and no units.
        self.host.install_units(Path("/opt/copack/repo"))
        self.assertEqual(self.host.flow("verify").stdout.count("is not installed with the line"), 2)
        for name in UNITS:
            (folder / name).unlink()
        self.assertEqual(self.host.flow("verify").stdout.count("is not installed with the line"), 2)
        self.host.install_units(self.host.repo)
        self.assertEqual(self.host.flow("verify").stdout.strip(), "VERIFY OK")
        # The flow of another tree than the settings name; a repository on the drive; none.
        res = self.host.run([sys.executable, str(FLOW), "verify"])
        self.assertIn("VERIFY: this flow does not run from E3_REPO_DIR", res.stdout)
        self.host.settings["E3_REPO_DIR"] = str(self.host.mount_dir / "repo")
        self.host.write_conf()
        self.assertIn("VERIFY: E3_REPO_DIR is on the experiment's drive", self.host.flow("verify").stdout)
        del self.host.settings["E3_REPO_DIR"]
        self.host.write_conf()
        res = self.host.flow("verify")
        self.assertEqual(res.returncode, 1)
        self.assertIn("VERIFY: E3_REPO_DIR is not set", res.stdout)
        self.assertEqual(self.host.lines(), [])


class ProbeTest(Case):
    def probe(self) -> dict:
        return json.loads((self.host.state_dir / "probe.json").read_text(encoding="utf-8"))

    def test_one_sysrq_write_and_one_clean_reboot_are_timed(self) -> None:
        self.assertEqual(self.host.flow("probe").returncode, 0)
        self.assertEqual([(r["event"], r["run_id"], r["trial"], r["sysrq_mask"]) for r in self.host.resets()],
                         [("armed", "probe", "probe-K4", "176")])
        self.host.set_now(200)
        self.assertEqual(self.host.boot().returncode, 0)
        probe = self.probe()
        self.assertFalse(probe["done"])
        self.assertAlmostEqual(probe["steps"][0]["result"]["elapsed_ms"], 200_000, delta=10_000)
        self.assertFalse(probe["steps"][0]["held_back"])
        self.assertEqual(self.host.resets()[-1]["trial"], "probe-K5")
        self.host.set_now(500)
        self.assertEqual(self.host.boot().returncode, 0)
        probe = self.probe()
        self.assertTrue(probe["done"])
        self.assertEqual([s["kind"] for s in probe["steps"]], ["K4", "K5"])
        self.assertAlmostEqual(probe["steps"][1]["result"]["elapsed_ms"], 500_000, delta=10_000)
        self.assertEqual(probe["steps"][1]["result"]["uptime_ms"], 42500.0)
        self.assertIn("report probe", self.host.lines())
        self.assertEqual(self.host.flow("probe").returncode, flow.EXIT_REFUSED)    # it runs once
        # No driver state in this launch: nothing to go on with, and nothing was stopped.
        self.assertEqual(self.resumed(), [])
        self.assertEqual(self.stopped(), "")
        self.assertEqual([x for x in self.host.lines() if x.startswith("shutdown")],
                         ["shutdown -h +57", "shutdown -h +52"])

    def test_a_sysrq_write_that_is_held_back_is_recorded_with_the_mask(self) -> None:
        # The real trigger on the stand-in root: the write lands in a plain file, the "host"
        # stays up, and the probe goes on to the clean reboot (a fake systemctl).
        res = self.host.flow("probe", "--real", "--wait-s", "0")
        self.assertEqual(res.returncode, 0, res.stderr)
        probe = self.probe()
        self.assertTrue(probe["done"])
        self.assertEqual([(s["kind"], s["held_back"], s["sysrq_mask"]) for s in probe["steps"]],
                         [("K4", True, "176"), ("K5", True, "176")])
        self.assertEqual((self.host.root / "proc/sysrq-trigger").read_text(), "b")
        self.assertEqual(self.host.lines(), ["systemctl reboot", "report probe"])


def ms_values(obj: object, key: str = "") -> list[tuple[str, float]]:
    """Every number under a key that ends in _ms, in a tree of JSON."""
    if isinstance(obj, dict):
        return [pair for k, v in obj.items() for pair in ms_values(v, k)]
    if isinstance(obj, list):
        return [pair for v in obj for pair in ms_values(v, key)]
    if key.endswith("_ms") and isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return [(key, obj)]
    return []


class StampsInMillisecondsTest(Case):
    """A host up 512 s: CLOCK_MONOTONIC in ns is 512,345,678,901, exactly 12 digits, which the
    leak rule refuses as an account number. Every file of the flow must hold ms instead."""

    MONO_NS = 512_345_678_901
    WALL_NS = 1_797_842_314_123_456_789

    def play(self) -> list[Path]:
        """A reset, two boots and the probe, with both clocks fixed. Returns the files written."""
        (self.host.root / "proc" / "uptime").write_text("512.34 900.12\n", encoding="utf-8")
        trial_dir = self.host.trial()
        env = {"E3_ROOT": str(self.host.root), "E3_TRIAL_DIR": str(trial_dir)}
        with mock.patch.dict(os.environ, env), \
                mock.patch("time.monotonic_ns", return_value=self.MONO_NS), \
                mock.patch("time.time_ns", return_value=self.WALL_NS):
            self.assertEqual(flow.main(["reset", "--kind", "K4"]), 0)
            cfg = flow.Settings()
            boot_ms = self.WALL_NS // 1_000_000 + 200_000
            self.assertEqual(flow.boot(boot_ms, cfg), 0)
            self.assertEqual(flow.main(["probe"]), 0)
            self.assertEqual(flow.boot(boot_ms + 100_000, cfg), 0)
        written = sorted(p for p in self.host.state_dir.rglob("*") if p.is_file())
        self.assertIn(self.host.state_dir / "probe.json", written)
        self.assertIn(self.host.state_dir / "last-epoch-ms", written)
        return written

    def test_no_file_of_the_flow_holds_a_12_digit_number_or_7_decimal_places(self) -> None:
        from copack_agents.leak_check import ACCOUNT_RULE, DECIMAL_RULE
        self.assertRegex(str(self.MONO_NS), ACCOUNT_RULE)           # the rule bites on ns
        written = self.play()
        armed = self.host.resets()[0]
        self.assertEqual(armed["line_mono_ms"], 512345.678901)
        self.assertEqual(armed["epoch_ms"], 1_797_842_314_123)
        self.assertEqual(armed["utc"], "2026-12-21T08:38:34.123Z")
        back = [r for r in self.host.resets() if r["event"] == "back"]
        self.assertEqual([(r["elapsed_ms"], r["uptime_ms"]) for r in back],
                         [(200_000, 512340.0), (300_000, 512340.0)])    # the probe was armed at WALL
        check = json.loads(sorted(self.host.state_dir.glob("after-boot-*.json"))[0].read_text())
        self.assertEqual(check["check_mono_ms"], 512345.678901)
        self.assertEqual((self.host.state_dir / "last-epoch-ms").read_text(), "1797842614123\n")
        for path in written:
            text = path.read_text(encoding="utf-8", errors="replace")
            with self.subTest(path=path.name):
                self.assertEqual(re.findall(ACCOUNT_RULE, text), [])
                self.assertEqual(re.findall(DECIMAL_RULE, text), [])
                self.assertNotRegex(text, r'_ns"|"epoch"|"elapsed_s"|"uptime_s"|"mtime"')

    def test_a_number_under_an_ms_key_is_in_ms(self) -> None:
        # A key that ends in _ms with a value in ns passes the test above when the value has
        # 19 digits. A wall clock in ms has 13 digits until the year 2286; a monotonic clock,
        # a duration or an uptime in ms stays below 10**10 for 115 days.
        seen: dict[str, int] = {}
        for path in self.play():
            rows = [json.loads(x) for x in path.read_text().splitlines() if x.startswith(("{", "["))] \
                if path.suffix in (".json", ".jsonl") else []
            for key, value in ms_values(rows):
                seen[key] = seen.get(key, 0) + 1
                with self.subTest(file=path.name, key=key, value=value):
                    if "epoch" in key:
                        self.assertTrue(10 ** 12 <= value < 10 ** 13, value)
                    else:
                        self.assertTrue(0 <= value < 10 ** 10, value)
        self.assertEqual(sorted(seen), ["boot_epoch_ms", "check_mono_ms", "elapsed_ms", "epoch_ms",
                                        "line_mono_ms", "mtime_epoch_ms", "uptime_ms"])
        self.assertGreaterEqual(seen["mtime_epoch_ms"], 5)


class FolderTest(unittest.TestCase):
    def sources(self) -> dict[str, str]:
        return {p.name: p.read_text(encoding="utf-8") for p in FOLDER.iterdir()
                if p.is_file() and p.suffix != ".md"}

    def test_nothing_in_the_folder_makes_or_wipes_a_file_system(self) -> None:
        words = re.compile(r"\b(" + "|".join(re.escape(w) for w in FORMATTERS) + r"|mke2fs|fstrim|truncate)\b")
        sources = self.sources()
        self.assertEqual(sorted(sources), ["boot.sh", "copack-e3-boot.service", "copack-e3-timer.service",
                                           "reboot_flow.py"])
        for name, text in sources.items():
            self.assertEqual(words.findall(text), [], name)

    def test_nothing_in_the_folder_syncs_all_file_systems(self) -> None:
        sources = self.sources()
        self.assertNotIn("os.sync(", sources["reboot_flow.py"])
        self.assertNotRegex(sources["reboot_flow.py"], r"""["']sync["']""")
        self.assertNotRegex(sources["boot.sh"], r"(?m)(^|[;&|(]\s*)sync(\s|$)")

    def test_nothing_in_the_folder_installs_or_starts_a_unit(self) -> None:
        for name in ("boot.sh", "reboot_flow.py"):
            self.assertNotRegex(self.sources()[name], r"daemon-reload|systemctl\W+(enable|start)|\benable\b")

    def unit(self, name: str) -> list[str]:
        return [x for x in self.sources()[name].splitlines() if x and not x.startswith("#")]

    def test_the_two_units_line_by_line(self) -> None:
        # Every line that systemd reads. The timer's unit waits for nothing but the root file
        # system and logind; the flow's unit needs it and comes after it.
        self.assertEqual(self.unit("copack-e3-timer.service"), [
            "[Unit]",
            "Description=CoPack E3: the shutdown timer after a reboot",
            "After=local-fs.target systemd-logind.service",
            "[Service]",
            "Type=oneshot",
            "RemainAfterExit=yes",
            "ExecStart=/bin/bash __E3_REPO_DIR__/scripts/e3/reboot/boot.sh timer",
            "Restart=no",
            "StandardOutput=journal+console",
            "StandardError=journal+console",
            "[Install]",
            "WantedBy=multi-user.target"])
        self.assertEqual(self.unit("copack-e3-boot.service"), [
            "[Unit]",
            "Description=CoPack E3: host setup, drive and plan after a reboot",
            "Requires=copack-e3-timer.service",
            "After=copack-e3-timer.service local-fs.target network-online.target systemd-logind.service",
            "Wants=network-online.target",
            "[Service]",
            "Type=simple",
            "ExecStart=/bin/bash __E3_REPO_DIR__/scripts/e3/reboot/boot.sh",
            "Restart=no",
            "TasksMax=infinity",
            "LimitNOFILE=1048576",
            "StandardOutput=journal+console",
            "StandardError=journal+console",
            "[Install]",
            "WantedBy=multi-user.target"])
        for name in UNITS:
            self.assertNotIn("/opt/copack", self.sources()[name])       # no fixed repository

    def test_the_setup_step_that_a_boot_runs_only_sets_sysctls(self) -> None:
        env = dict(os.environ, DRY_RUN="1", SETUP_STEPS="limits", MOUNT_DIR="/nowhere")
        res = subprocess.run(["bash", str(REPO / "scripts" / "setup_kvm_vm.sh")], capture_output=True,
                             text=True, env=env, cwd=str(REPO), check=False)
        self.assertEqual(res.returncode, 0, res.stderr)
        commands = [x for x in res.stdout.splitlines() if x.startswith("+ ")]
        self.assertEqual(len(commands), 6)
        for line in commands:
            self.assertTrue(line.startswith("+ sudo sysctl -w "), line)
        self.assertIn('SETUP_STEPS="limits"', (FOLDER / "reboot_flow.py").read_text(encoding="utf-8"))


class RootfsTest(unittest.TestCase):
    def test_the_c_guests_root_file_system_has_a_run_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            init = Path(tmp) / "memtouch_vsock"
            stub(init, "exit 0")
            stub(Path(tmp) / "bin" / "mke2fs", f'ls "$5" > "{tmp}/folders.txt"')
            env = dict(os.environ, PATH=f"{tmp}/bin{os.pathsep}{os.environ['PATH']}")
            res = subprocess.run(["bash", str(REPO / "scripts" / "build_c_rootfs.sh"), str(init),
                                  f"{tmp}/out/rootfs.ext4"], capture_output=True, text=True, env=env, check=False)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual((Path(tmp) / "folders.txt").read_text().split(),
                             ["dev", "proc", "run", "sbin", "sys", "tmp"])


if __name__ == "__main__":
    unittest.main()
