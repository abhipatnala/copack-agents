"""scripts/setup_kvm_vm.sh: finding the local drive with no assumed device name,
stopping when there is none, and the tuned-swap step that puts the host back.

lsblk is replaced by a recorded listing (LSBLK_BIN); every run is a dry run.
"""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SETUP = REPO / "scripts" / "setup_kvm_vm.sh"

LOCAL = "Amazon EC2 NVMe Instance Storage"
ROOT_DISK = ['NAME="nvme0n1" PKNAME="" TYPE="disk" MOUNTPOINT="" MODEL="Amazon Elastic Block Store"',
             'NAME="nvme0n1p1" PKNAME="nvme0n1" TYPE="part" MOUNTPOINT="/" MODEL=""',
             'NAME="nvme0n1p15" PKNAME="nvme0n1" TYPE="part" MOUNTPOINT="/boot/efi" MODEL=""',
             'NAME="loop0" PKNAME="" TYPE="loop" MOUNTPOINT="/snap/core22/3177" MODEL=""']
LISTINGS = {
    # A metal host with two free local drives after the root volume nvme0n1.
    "free_two": ROOT_DISK + [
        f'NAME="nvme1n1" PKNAME="" TYPE="disk" MOUNTPOINT="" MODEL="{LOCAL}"',
        f'NAME="nvme2n1" PKNAME="" TYPE="disk" MOUNTPOINT="" MODEL="{LOCAL}"',
    ],
    # A layout met on a bare-metal host: the image
    # had already put both local drives in one volume, mounted elsewhere.
    "metal_lvm": ROOT_DISK + [
        f'NAME="nvme2n1" PKNAME="" TYPE="disk" MOUNTPOINT="" MODEL="{LOCAL}"',
        'NAME="vg.01-lv_ephemeral" PKNAME="nvme2n1" TYPE="lvm" MOUNTPOINT="/opt/dlami/nvme" MODEL=""',
        f'NAME="nvme1n1" PKNAME="" TYPE="disk" MOUNTPOINT="" MODEL="{LOCAL}"',
        'NAME="vg.01-lv_ephemeral" PKNAME="nvme1n1" TYPE="lvm" MOUNTPOINT="/opt/dlami/nvme" MODEL=""',
    ],
    # Only the root volume, and a data volume that is not local storage.
    "root_only": ROOT_DISK + [
        'NAME="nvme1n1" PKNAME="" TYPE="disk" MOUNTPOINT="" MODEL="Amazon Elastic Block Store"',
    ],
    # A host whose root disk is not NVMe and whose local drive is nvme0n1.
    "root_sda": [
        'NAME="sda" PKNAME="" TYPE="disk" MOUNTPOINT="" MODEL="PersistentDisk"',
        'NAME="sda1" PKNAME="sda" TYPE="part" MOUNTPOINT="/" MODEL=""',
        'NAME="nvme0n1" PKNAME="" TYPE="disk" MOUNTPOINT="" MODEL="nvme_card"',
    ],
}


def fake_lsblk(folder: str, listing: str) -> str:
    """A stand-in for lsblk that prints one recorded listing."""
    data = Path(folder) / f"{listing}.txt"
    data.write_text("\n".join(LISTINGS[listing]) + "\n", encoding="utf-8")
    script = Path(folder) / f"lsblk-{listing}"
    script.write_text(f'#!/bin/sh\ncat "{data}"\n', encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


def setup(mount: str, **env: str) -> subprocess.CompletedProcess[str]:
    full = dict(os.environ, DRY_RUN="1", MOUNT_DIR=mount, **env)
    full.pop("ALLOW_ROOT_DISK", None)
    full.update(env)
    return subprocess.run(["bash", str(SETUP)], capture_output=True, text=True, env=full,
                          cwd=str(REPO), check=False)


class LocalDriveTest(unittest.TestCase):
    def test_drives_after_the_root_volume_are_found(self) -> None:
        with tempfile.TemporaryDirectory() as mnt, tempfile.TemporaryDirectory() as tools:
            res = setup(mnt, SETUP_STEPS="nvme", LSBLK_BIN=fake_lsblk(tools, "free_two"))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("over 2 local drives: /dev/nvme1n1 /dev/nvme2n1", res.stdout)
            self.assertIn("+ sudo mdadm --create --verbose /dev/md0 --level=0 --raid-devices=2 "
                          "/dev/nvme1n1 /dev/nvme2n1", res.stdout)
            self.assertIn(f"+ sudo mount -o noatime /dev/md0 {mnt}", res.stdout)
            self.assertIn(f"{mnt} would be mounted from /dev/md0", res.stdout)
            self.assertNotIn("nvme0n1", res.stdout.split("=== 2.")[1].split("WARNING")[0].replace(
                "Local drive", ""))

    def test_no_local_drive_stops_and_makes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as mnt, tempfile.TemporaryDirectory() as tools:
            target = Path(mnt) / "nvme"
            res = setup(str(target), SETUP_STEPS="nvme", LSBLK_BIN=fake_lsblk(tools, "root_only"))
            self.assertEqual(res.returncode, 3)
            self.assertIn("no free local drive", res.stderr)
            self.assertIn("stays off the root disk", res.stderr)
            self.assertNotIn("mkdir", res.stdout)
            self.assertFalse(target.exists())

    def test_drives_in_use_are_named_with_their_mount(self) -> None:
        with tempfile.TemporaryDirectory() as mnt, tempfile.TemporaryDirectory() as tools:
            res = setup(mnt, SETUP_STEPS="nvme", LSBLK_BIN=fake_lsblk(tools, "metal_lvm"))
            self.assertEqual(res.returncode, 3)
            self.assertIn("Local drives in use: /dev/nvme1n1 /dev/nvme2n1", res.stderr)
            self.assertIn("/opt/dlami/nvme", res.stderr)
            self.assertNotIn("mdadm", res.stdout)

    def test_a_local_nvme0_is_used_when_root_is_elsewhere(self) -> None:
        with tempfile.TemporaryDirectory() as mnt, tempfile.TemporaryDirectory() as tools:
            res = setup(mnt, SETUP_STEPS="nvme", LSBLK_BIN=fake_lsblk(tools, "root_sda"))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("Local drive for", res.stdout)
            self.assertIn(f"+ sudo mount -o noatime /dev/nvme0n1 {mnt}", res.stdout)

    def test_named_drives_and_the_root_disk(self) -> None:
        with tempfile.TemporaryDirectory() as mnt, tempfile.TemporaryDirectory() as tools:
            lsblk = fake_lsblk(tools, "root_only")
            res = setup(mnt, SETUP_STEPS="nvme", LSBLK_BIN=lsblk, LOCAL_DRIVES="/dev/nvme1n1")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"+ sudo mount -o noatime /dev/nvme1n1 {mnt}", res.stdout)
            # The disk that holds / is never taken, even when named.
            res = setup(mnt, SETUP_STEPS="nvme", LSBLK_BIN=lsblk, LOCAL_DRIVES="nvme0n1")
            self.assertEqual(res.returncode, 3)

    def test_writing_steps_stop_when_the_folder_is_not_mounted(self) -> None:
        with tempfile.TemporaryDirectory() as mnt:
            for step in ("swap", "build", "fio"):
                res = setup(mnt, SETUP_STEPS=step)
                self.assertEqual(res.returncode, 3, step)
                self.assertIn("is not a mounted file system", res.stderr)
            res = setup(mnt, SETUP_STEPS="swap", ALLOW_ROOT_DISK="1")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("ALLOW_ROOT_DISK=1", res.stderr)


class TunedSwapTest(unittest.TestCase):
    def test_on_saves_and_off_puts_back_what_was_there(self) -> None:
        with tempfile.TemporaryDirectory() as mnt:
            state = Path(mnt) / "tuned.saved"
            on = setup(mnt, SETUP_STEPS="tuned", TUNED_SWAP="1", TUNED_STATE_FILE=str(state))
            self.assertEqual(on.returncode, 0, on.stderr)
            self.assertIn(f"to {state}", on.stdout)
            self.assertIn("+ echo Y | sudo tee /sys/module/zswap/parameters/shrinker_enabled", on.stdout)
            # What a host had before: zswap on, shrinker off, MGLRU with some features.
            state.write_text("/sys/module/zswap/parameters/enabled=Y\n"
                             "/sys/module/zswap/parameters/shrinker_enabled=N\n"
                             "/sys/kernel/mm/lru_gen/enabled=0x0007\n"
                             "/etc/passwd=x\n", encoding="utf-8")
            off = setup(mnt, SETUP_STEPS="tuned", TUNED_SWAP="0", TUNED_STATE_FILE=str(state))
            self.assertEqual(off.returncode, 0, off.stderr)
            self.assertIn("+ echo Y | sudo tee /sys/module/zswap/parameters/enabled", off.stdout)
            self.assertIn("+ echo N | sudo tee /sys/module/zswap/parameters/shrinker_enabled", off.stdout)
            self.assertIn("+ echo 0x0007 | sudo tee /sys/kernel/mm/lru_gen/enabled", off.stdout)
            self.assertNotIn("passwd", off.stdout)
            self.assertIn("skipped an unknown line", off.stderr)
            self.assertIn(f"+ sudo rm -f {state}", off.stdout)

    def test_off_without_saved_settings_changes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as mnt:
            res = setup(mnt, SETUP_STEPS="tuned", TUNED_SWAP="0",
                        TUNED_STATE_FILE=str(Path(mnt) / "none.saved"))
            self.assertEqual(res.returncode, 3)
            self.assertNotIn("sudo tee", res.stdout)


if __name__ == "__main__":
    unittest.main()
