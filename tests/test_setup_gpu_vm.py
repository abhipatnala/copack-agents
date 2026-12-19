"""scripts/setup_gpu_vm.sh: the search for the local drive, and the pinned vLLM version.

The script runs against stand-ins for lsblk, findmnt and mountpoint that answer from files,
so each test can describe one host. Stand-ins for sudo, python3, pip and nvidia-smi record
a call and fail, so a test can show that the script stopped before it changed anything.
With ``sudo_ok`` the sudo stand-in records a call and returns 0, and answers `wipefs` from a
file, so the record shows what a real run would format. Nothing is formatted in any test.

A tree file (``tree_<name>``) holds what lsblk knows about one device: one line for the
device and one for each child, as ``NAME TYPE FSTYPE PTTYPE MOUNTPOINT`` with ``-`` for an
empty value. The lsblk stand-in prints only the columns that the script asks for, and an
empty value as nothing, as the real program does in raw mode.
A probe file (``probe_<name>``) holds what `wipefs --no-act` prints for the device. No probe
file means that wipefs fails.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "setup_gpu_vm.sh"

STUBS = {
    "lsblk": """#!/usr/bin/env bash
cols=""
args=("$@")
for ((i = 0; i < $#; i++)); do
  [[ "${args[i]}" == -o ]] && cols="${args[i + 1]}"
done
case "$1" in
  -s) cat "$STUB_DATA/root_chain" ;;
  -dn) cat "$STUB_DATA/disks" ;;
  -nr) f="$STUB_DATA/tree_$(basename "${@: -1}")"; [[ -f "$f" ]] || exit 32
       awk -v cols="$cols" '
         BEGIN {n = split(cols, want, ","); m = split("NAME,TYPE,FSTYPE,PTTYPE,MOUNTPOINT", all, ",")
                for (i = 1; i <= m; i++) pos[all[i]] = i}
         {line = ""
          for (i = 1; i <= n; i++) {
            if (!(want[i] in pos)) {bad = 1; exit}
            v = $(pos[want[i]]); if (v == "-") v = ""
            line = line (i > 1 ? " " : "") v
          }
          print line}
         END {exit bad ? 64 : 0}' "$f" ;;
  *) exit 64 ;;
esac
""",
    "findmnt": '#!/usr/bin/env bash\ncat "$STUB_DATA/root_src"\n',
    "mountpoint": '#!/usr/bin/env bash\nexit "$(cat "$STUB_DATA/mounted")"\n',
}
RECORDERS = ("sudo", "python3", "pip", "nvidia-smi")
RECORDER = '#!/usr/bin/env bash\necho "$(basename "$0") $*" >> "$STUB_DATA/calls"\nexit 1\n'
# Records the call and returns 0. `wipefs` answers from a probe file. `mount` makes the
# mountpoint stand-in say yes from then on.
SUDO_OK = """#!/usr/bin/env bash
echo "sudo $*" >> "$STUB_DATA/calls"
case "$1" in
  wipefs) f="$STUB_DATA/probe_$(basename "${@: -1}")"; [[ -f "$f" ]] || exit 1; cat "$f" ;;
  mount) echo 0 > "$STUB_DATA/mounted" ;;
esac
exit 0
"""

NET = "Elastic Block Store"
LOCAL = "NVMe Instance Storage"


def free(name: str) -> str:
    return f"{name} disk - - -\n"


# One cloud: the root volume is an NVMe disk too, and each local drive has its own controller.
ROOT_NVME0 = {
    "root_src": "/dev/nvme0n1p1\n",
    "root_chain": "nvme0n1p1 part\nnvme0n1 disk\n",
    "tree_nvme0n1": "nvme0n1 disk - gpt -\nnvme0n1p1 part ext4 gpt /\n",
}
HOST_A = {
    **ROOT_NVME0,
    "disks": f"nvme0n1 disk {NET}\nnvme1n1 disk {LOCAL}\nnvme2n1 disk {LOCAL}\n",
    "tree_nvme1n1": free("nvme1n1"),
    "tree_nvme2n1": free("nvme2n1"),
}
# Another cloud: the root volume is a SCSI disk, and the local drives are namespaces of one controller.
HOST_B = {
    "root_src": "/dev/sda1\n",
    "root_chain": "sda1 part\nsda disk\n",
    "disks": "sda disk PersistentDisk\nnvme0n1 disk nvme_card\nnvme0n2 disk nvme_card\n",
    "tree_nvme0n1": free("nvme0n1"),
    "tree_nvme0n2": free("nvme0n2"),
}
# The root volume and one local drive. A test sets the tree and the probe of nvme1n1.
ONE_DRIVE = {**ROOT_NVME0, "disks": f"nvme0n1 disk {NET}\nnvme1n1 disk {LOCAL}\n"}
IN_A_VOLUME = "{name} disk LVM2_member - -\nvg-lv lvm ext4 - /data\n"
ROOT_ON_ARRAY = {
    "root_src": "/dev/md0\n",
    "root_chain": "md0 raid1\nnvme0n1p2 part\nnvme0n1 disk\nnvme1n1p2 part\nnvme1n1 disk\n",
    "tree_nvme0n1": "nvme0n1 disk - gpt -\nnvme0n1p2 part linux_raid_member gpt -\nmd0 raid1 ext4 - /\n",
    "tree_nvme1n1": "nvme1n1 disk - gpt -\nnvme1n1p2 part linux_raid_member gpt -\nmd0 raid1 ext4 - /\n",
    "tree_md0": "md0 raid1 ext4 - /\n",
}

# What lsblk prints for a drive that holds something. The script must not choose any of them.
HELD = {
    "a mounted file system": "nvme1n1 disk ext4 - /data\n",
    "a file system that is not mounted": "nvme1n1 disk ext4 - -\n",
    "a partition table with no partition (gpt)": "nvme1n1 disk - gpt -\n",
    "a partition table with no partition (dos)": "nvme1n1 disk - dos -\n",
    "an LVM physical volume with no logical volume": "nvme1n1 disk LVM2_member - -\n",
    "an LVM physical volume with a mounted logical volume": "nvme1n1 disk LVM2_member - -\nvg0-data lvm ext4 - /data\n",
    "a RAID member that is not assembled": "nvme1n1 disk linux_raid_member - -\n",
    "a member of a running RAID": "nvme1n1 disk linux_raid_member - -\nmd127 raid0 ext4 - /scratch\n",
    "the second device of a multi-device file system": "nvme1n1 disk btrfs - -\n",
    "a pool member": "nvme1n1 disk zfs_member - -\n",
    "swap that is on": "nvme1n1 disk swap - [SWAP]\n",
    "swap that is off": "nvme1n1 disk swap - -\n",
    "a mounted partition": "nvme1n1 disk - gpt -\nnvme1n1p1 part ext4 gpt /scratch\n",
    "a partition that is not mounted": "nvme1n1 disk - gpt -\nnvme1n1p1 part - gpt -\n",
    "a child with no value at all": "nvme1n1 disk - - -\nnvme1n1p1 part - - -\n",
}
# The states of HELD that the old three-column question (NAME,TYPE,MOUNTPOINT) could not see.
UNSEEN_BEFORE = (
    "a file system that is not mounted",
    "a partition table with no partition (gpt)",
    "a partition table with no partition (dos)",
    "an LVM physical volume with no logical volume",
    "a RAID member that is not assembled",
    "the second device of a multi-device file system",
    "a pool member",
    "swap that is off",
)

# What `wipefs --no-act` prints for a device with a signature. The swap text is the real
# program's answer for a plain file; the others follow its layout.
PROBE_FOUND = {
    "swap": "offset               type\n"
            "----------------------------------------------------------------\n"
            "0xff6                swap   [other]\n"
            "                     UUID:  00000000-0000-4000-8000-000000000001\n",
    "ext4": "offset               type\n"
            "----------------------------------------------------------------\n"
            "0x438                ext4   [filesystem]\n"
            "                     UUID:  00000000-0000-4000-8000-000000000002\n",
    "RAID member": "DEVICE  OFFSET TYPE              UUID                                 LABEL\n"
                   "nvme1n1 0x1000 linux_raid_member 00000000-0000-4000-8000-000000000003 any:0\n",
    "LVM physical volume": "DEVICE  OFFSET TYPE        UUID                                   LABEL\n"
                           "nvme1n1 0x218  LVM2_member 000000-0000-0000-0000-0000-0000-000004\n",
    "partition table": "DEVICE  OFFSET       TYPE UUID LABEL\n"
                       "nvme1n1 0x200        gpt\n"
                       "nvme1n1 0x1bfffffe00 gpt\n"
                       "nvme1n1 0x1fe        PMBR\n",
}

# A fleet of hosts: name -> (files, environment, exit status of --print-disks, drives to use).
# "none" in the last place means the line "local drive(s) to use: none".
FLEET = {
    "LVM data volume on the local drive": (
        {**ONE_DRIVE, "tree_nvme1n1": HELD["an LVM physical volume with a mounted logical volume"]}, {}, 1, "none"),
    "root on LVM on an NVMe partition, one free drive": (
        {"root_src": "/dev/mapper/vg-root\n", "root_chain": "vg-root lvm\nnvme0n1p3 part\nnvme0n1 disk\n",
         "disks": "nvme0n1 disk MZVL2512HCJQ\nnvme1n1 disk MZQL21T9HCJR\n",
         "tree_nvme0n1": "nvme0n1 disk - gpt -\nnvme0n1p1 part vfat gpt /boot/efi\nnvme0n1p3 part LVM2_member gpt -\nvg-root lvm ext4 - /\n",
         "tree_nvme1n1": free("nvme1n1")}, {}, 0, "/dev/nvme1n1"),
    "a mounted partition": ({**ONE_DRIVE, "tree_nvme1n1": HELD["a mounted partition"]}, {}, 1, "none"),
    "a partition that is not mounted": ({**ONE_DRIVE, "tree_nvme1n1": HELD["a partition that is not mounted"]}, {}, 1, "none"),
    "two members of a running RAID": (
        {**ROOT_NVME0, "disks": f"nvme0n1 disk {NET}\nnvme1n1 disk {LOCAL}\nnvme2n1 disk {LOCAL}\n",
         "tree_nvme1n1": HELD["a member of a running RAID"],
         "tree_nvme2n1": "nvme2n1 disk linux_raid_member - -\nmd127 raid0 ext4 - /scratch\n"}, {}, 1, "none"),
    "a RAID member that is not assembled": (
        {**ONE_DRIVE, "tree_nvme1n1": HELD["a RAID member that is not assembled"]}, {}, 1, "none"),
    "root on a RAID of two NVMe partitions, one free drive": (
        {**ROOT_ON_ARRAY, "disks": "nvme0n1 disk Micron_7450\nnvme1n1 disk Micron_7450\nnvme2n1 disk Micron_7450\nmd0 raid1\n",
         "tree_nvme2n1": free("nvme2n1")}, {}, 0, "/dev/nvme2n1"),
    "root on nvme1n1 beside nvme10n1 and nvme11n1": (
        {"root_src": "/dev/nvme1n1p1\n", "root_chain": "nvme1n1p1 part\nnvme1n1 disk\n",
         "disks": f"nvme1n1 disk {LOCAL}\nnvme10n1 disk {LOCAL}\nnvme11n1 disk {LOCAL}\n",
         "tree_nvme1n1": "nvme1n1 disk - gpt -\nnvme1n1p1 part ext4 gpt /\n",
         "tree_nvme10n1": free("nvme10n1"), "tree_nvme11n1": free("nvme11n1")}, {}, 0, "/dev/nvme10n1 /dev/nvme11n1"),
    "root on nvme10n1 beside nvme1n1": (
        {"root_src": "/dev/nvme10n1p1\n", "root_chain": "nvme10n1p1 part\nnvme10n1 disk\n",
         "disks": f"nvme1n1 disk {LOCAL}\nnvme10n1 disk {LOCAL}\n",
         "tree_nvme10n1": "nvme10n1 disk - gpt -\nnvme10n1p1 part ext4 gpt /\n", "tree_nvme1n1": free("nvme1n1")},
        {}, 0, "/dev/nvme1n1"),
    "a network volume with an unknown model that holds data": (
        {**ROOT_NVME0, "disks": "nvme0n1 disk MSFT NVMe Accelerator v1.0\nnvme0n2 disk MSFT NVMe Accelerator v1.0\n",
         "tree_nvme0n2": "nvme0n2 disk xfs - -\n"}, {}, 1, "none"),
    "a network volume with the operator's own pattern": (
        {**ROOT_NVME0, "disks": "nvme0n1 disk MSFT NVMe Accelerator v1.0\nnvme0n2 disk MSFT NVMe Accelerator v1.0\n",
         "tree_nvme0n2": free("nvme0n2")}, {"SKIP_DISK_MODELS": "MSFT NVMe Accelerator"}, 1, "none"),
    "a file system and no mount": (
        {**ONE_DRIVE, "tree_nvme1n1": HELD["a file system that is not mounted"]}, {}, 1, "none"),
    "an empty lsblk answer everywhere": ({"root_src": "/dev/nvme0n1p1\n", "root_chain": "", "disks": ""}, {}, 1, None),
    "an empty disk list": ({**ROOT_NVME0, "disks": ""}, {}, 1, "none"),
    "swap on a whole drive": ({**ONE_DRIVE, "tree_nvme1n1": HELD["swap that is on"]}, {}, 1, "none"),
    "a disk with no model and a model with more spaces": (
        {**ROOT_NVME0, "disks": "nvme0n1 disk \nnvme1n1 disk\nnvme2n1 disk   Wide   Elastic   Block Store   \n",
         "tree_nvme1n1": free("nvme1n1"), "tree_nvme2n1": free("nvme2n1")}, {}, 0, "/dev/nvme1n1"),
    "a disk that lsblk cannot read": (ONE_DRIVE, {}, 1, "none"),
    "an empty model pattern means the default": (
        {**ROOT_NVME0, "disks": f"nvme0n1 disk {NET}\nnvme1n1 disk {NET}\n", "tree_nvme1n1": free("nvme1n1")},
        {"SKIP_DISK_MODELS": ""}, 1, "none"),
    "no drive, with the root disk switch": ({**ROOT_NVME0, "disks": f"nvme0n1 disk {NET}\n"}, {"ALLOW_ROOT_DISK": "1"}, 0, "none"),
    "a named network volume": (
        {**ROOT_NVME0, "disks": f"nvme0n1 disk {NET}\nnvme1n1 disk {NET}\n", "tree_nvme1n1": free("nvme1n1")},
        {"LOCAL_DISKS": "/dev/nvme1n1"}, 0, "/dev/nvme1n1"),
    "a model pattern that matches every model": (
        {**ONE_DRIVE, "tree_nvme1n1": free("nvme1n1")}, {"SKIP_DISK_MODELS": ".*"}, 1, "none"),
}


class SetupGpuVmTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self._new_host()

    def _new_host(self) -> None:
        """An empty host: new stand-ins, no data file, no record of calls."""
        self._n = getattr(self, "_n", 0) + 1
        top = self.root / f"host{self._n}"
        self.bin = top / "bin"
        self.data = top / "data"
        self.bin.mkdir(parents=True)
        self.data.mkdir()
        for name, text in STUBS.items():
            self._write_stub(name, text)
        for name in RECORDERS:
            self._write_stub(name, RECORDER)
        self.env = dict(os.environ)
        for name in ("LOCAL_DISKS", "SKIP_DISK_MODELS", "ALLOW_ROOT_DISK", "VLLM_VERSION"):
            self.env.pop(name, None)
        self.env.update(
            PATH=f"{self.bin}{os.pathsep}{self.env['PATH']}",
            STUB_DATA=str(self.data),
            MOUNT_DIR=str(top / "mnt"),
            REPO_DIR=str(REPO),
        )
        self._check_stubs()

    def _check_stubs(self) -> None:
        # The stand-ins must be the programs that the script finds, and they must be executable.
        names = [*STUBS, *RECORDERS]
        found = subprocess.run(
            ["bash", "-c", "command -v " + " ".join(names)],
            env=self.env, capture_output=True, text=True, check=True,
        ).stdout.split()
        self.assertEqual(found, [str(self.bin / n) for n in names])
        for n in names:
            self.assertTrue(os.access(self.bin / n, os.X_OK), n)

    def _write_stub(self, name: str, text: str) -> None:
        p = self.bin / name
        p.write_text(text, encoding="utf-8")
        p.chmod(p.stat().st_mode | stat.S_IXUSR)

    def run_script(
        self, host: dict[str, str], *args: str, mounted: bool = False, sudo_ok: bool = False,
        folder_exists: bool = False, files_in_folder: bool = False, sudo_stub: str = SUDO_OK, **env: str
    ) -> subprocess.CompletedProcess[str]:
        self._new_host()
        if folder_exists or files_in_folder:
            self.mount_dir().mkdir()
        if files_in_folder:
            (self.mount_dir() / "venv").mkdir()
            (self.mount_dir() / "venv" / "kept.txt").write_text("from a run on the root disk\n", encoding="utf-8")
        if sudo_ok:
            self._write_stub("sudo", sudo_stub)
            self._check_stubs()
        for name, text in host.items():
            (self.data / name).write_text(text, encoding="utf-8")
        (self.data / "mounted").write_text("0\n" if mounted else "1\n", encoding="utf-8")
        return subprocess.run(
            ["bash", str(SCRIPT), *args], env={**self.env, **env}, capture_output=True, text=True, timeout=60,
        )

    def calls(self) -> list[str]:
        p = self.data / "calls"
        return p.read_text(encoding="utf-8").splitlines() if p.exists() else []

    def mount_dir(self) -> Path:
        return Path(self.env["MOUNT_DIR"])

    def assert_nothing_changed(self) -> None:
        self.assertEqual(self.calls(), [])
        self.assertFalse(self.mount_dir().exists())

    def assert_no_write_call(self) -> None:
        """Only the probe ran: no format, no array, no mount, no package, no folder."""
        for call in self.calls():
            self.assertTrue(call.startswith("sudo wipefs --no-act /dev/"), call)
        self.assertFalse(self.mount_dir().exists())

    # --- the search ---------------------------------------------------------------------

    def test_root_volume_on_nvme_and_one_controller_per_drive(self) -> None:
        r = self.run_script(HOST_A, "--print-disks")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("local drive(s) to use: /dev/nvme1n1 /dev/nvme2n1\n", r.stdout)
        self.assertNotIn("nvme0n1", r.stdout)

    def test_scsi_root_volume_and_namespaces_of_one_controller(self) -> None:
        r = self.run_script(HOST_B, "--print-disks")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("local drive(s) to use: /dev/nvme0n1 /dev/nvme0n2\n", r.stdout)

    def test_a_network_volume_is_left_out(self) -> None:
        host = {**HOST_A, "disks": HOST_A["disks"] + f"nvme3n1 disk {NET}\n", "tree_nvme3n1": free("nvme3n1")}
        r = self.run_script(host, "--print-disks")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("local drive(s) to use: /dev/nvme1n1 /dev/nvme2n1\n", r.stdout)
        self.assertIn("network volume(s), left out: /dev/nvme3n1\n", r.stdout)

    def test_drives_joined_into_a_volume_at_boot_stop_the_script(self) -> None:
        host = {**HOST_A, "tree_nvme1n1": IN_A_VOLUME.format(name="nvme1n1"),
                "tree_nvme2n1": IN_A_VOLUME.format(name="nvme2n1")}
        for args in (("--print-disks",), ()):
            with self.subTest(args=args):
                r = self.run_script(host, *args)
                self.assertEqual(r.returncode, 1)
                self.assertIn("in use, not touched: /dev/nvme1n1 /dev/nvme2n1\n", r.stdout)
                self.assertIn("Nothing was changed.", r.stderr)
                self.assertIn("ALLOW_ROOT_DISK=1", r.stderr)
                self.assert_nothing_changed()

    def test_no_local_drive_stops_before_anything_is_changed(self) -> None:
        host = {**HOST_B, "disks": "sda disk PersistentDisk\n"}
        r = self.run_script(host)
        self.assertEqual(r.returncode, 1)
        self.assertIn("No free local drive", r.stderr)
        self.assert_nothing_changed()

    def test_root_disk_only_with_the_switch_and_with_a_warning(self) -> None:
        host = {**HOST_B, "disks": "sda disk PersistentDisk\n"}
        r = self.run_script(host, "--print-disks", ALLOW_ROOT_DISK="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("will be a folder on the root disk", r.stderr)
        for bad in ("yes", "true", "2"):
            with self.subTest(value=bad):
                r = self.run_script(host, "--print-disks", ALLOW_ROOT_DISK=bad)
                self.assertEqual(r.returncode, 2)
                self.assertIn("ALLOW_ROOT_DISK must be 0 or 1", r.stderr)

    def test_named_drives(self) -> None:
        r = self.run_script(HOST_A, "--print-disks", LOCAL_DISKS="/dev/nvme2n1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("local drive(s) to use: /dev/nvme2n1\n", r.stdout)
        r = self.run_script(HOST_A, "--print-disks", LOCAL_DISKS="/dev/nvme0n1")
        self.assertEqual(r.returncode, 2)
        self.assertIn("holds the root file system", r.stderr)
        host = {**HOST_A, "tree_nvme1n1": IN_A_VOLUME.format(name="nvme1n1")}
        r = self.run_script(host, "--print-disks", LOCAL_DISKS="/dev/nvme1n1")
        self.assertEqual(r.returncode, 1)
        self.assertIn("in use, not touched: /dev/nvme1n1\n", r.stdout)
        # In a real run a named drive must be a block device. No such device file exists here.
        r = self.run_script(HOST_A, LOCAL_DISKS="/dev/nvme2n9")
        self.assertEqual(r.returncode, 2)
        self.assertIn("is not a block device", r.stderr)
        self.assert_nothing_changed()

    def test_unknown_root_disk_chooses_nothing(self) -> None:
        host = {**HOST_A, "root_src": "overlay\n", "root_chain": ""}
        for args in (("--print-disks",), ()):
            with self.subTest(args=args):
                r = self.run_script(host, *args, sudo_ok=True)
                self.assertEqual(r.returncode, 1)
                self.assertIn("Cannot tell which disk holds the root file system", r.stderr)
                self.assert_nothing_changed()

    def test_a_mounted_folder_is_left_alone(self) -> None:
        r = self.run_script(HOST_A, "--print-disks", mounted=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("is a mount point already", r.stdout)
        self.assertNotIn("local drive(s) to use", r.stdout)

    def test_unknown_argument(self) -> None:
        r = self.run_script(HOST_A, "--print")
        self.assertEqual(r.returncode, 2)

    def test_vllm_version_is_pinned(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('VLLM_VERSION="${VLLM_VERSION:-0.35.0}"', text)
        self.assertIn('pip install "vllm==$VLLM_VERSION"', text)
        self.assertIsNone(re.search(r"pip install vllm(\s|$)", text, re.M))
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)]).returncode, 0)

    def test_fleet_of_hosts(self) -> None:
        for name, (host, env, status, use) in FLEET.items():
            with self.subTest(host=name):
                r = self.run_script(host, "--print-disks", **env)
                self.assertEqual(r.returncode, status, r.stderr)
                if use is not None:
                    self.assertIn(f"local drive(s) to use: {use}\n", r.stdout)
                self.assert_nothing_changed()
                # A real run: a host with no drive to use stops before its first sudo call.
                if status != 0:
                    r = self.run_script(host, sudo_ok=True, **env)
                    self.assertEqual(r.returncode, status, r.stderr)
                    self.assert_nothing_changed()

    # --- a drive that holds something is never chosen --------------------------------------

    def test_a_drive_that_holds_something_is_not_chosen(self) -> None:
        for state, tree in HELD.items():
            host = {**ONE_DRIVE, "tree_nvme1n1": tree, "probe_nvme1n1": ""}
            for env in ({}, {"LOCAL_DISKS": "/dev/nvme1n1"}):
                with self.subTest(state=state, env=env):
                    r = self.run_script(host, "--print-disks", **env)
                    self.assertEqual(r.returncode, 1, r.stdout)
                    self.assertIn("local drive(s) to use: none\n", r.stdout)
                    self.assertIn("in use, not touched: /dev/nvme1n1\n", r.stdout)
                    self.assert_nothing_changed()
            with self.subTest(state=state, run="real"):
                r = self.run_script(host, sudo_ok=True)
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertIn("Nothing was changed.", r.stderr)
                self.assert_nothing_changed()

    def test_states_that_the_mount_point_alone_does_not_show(self) -> None:
        # Each of these prints one line with no mount point. Only FSTYPE or PTTYPE shows them.
        for state in UNSEEN_BEFORE:
            with self.subTest(state=state):
                lines = HELD[state].splitlines()
                self.assertEqual(len(lines), 1)
                self.assertEqual(lines[0].split()[-1], "-")
                r = self.run_script({**ONE_DRIVE, "tree_nvme1n1": HELD[state], "probe_nvme1n1": ""}, sudo_ok=True)
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertEqual(self.calls(), [])

    def test_a_drive_that_lsblk_cannot_read_is_not_chosen(self) -> None:
        for env in ({}, {"LOCAL_DISKS": "/dev/nvme1n1"}):
            with self.subTest(env=env):
                r = self.run_script({**ONE_DRIVE, "probe_nvme1n1": ""}, "--print-disks", **env)
                self.assertEqual(r.returncode, 1)
                self.assertIn("in use, not touched: /dev/nvme1n1\n", r.stdout)
                self.assert_nothing_changed()
        r = self.run_script({**ONE_DRIVE, "probe_nvme1n1": ""}, sudo_ok=True)
        self.assertEqual(r.returncode, 1)
        self.assert_nothing_changed()

    def test_an_lsblk_without_a_column_counts_every_drive_as_in_use(self) -> None:
        old_lsblk = STUBS["lsblk"].replace("NAME,TYPE,FSTYPE,PTTYPE,MOUNTPOINT", "NAME,TYPE,FSTYPE,MOUNTPOINT")
        self.assertNotEqual(old_lsblk, STUBS["lsblk"])
        host = {**ONE_DRIVE, "tree_nvme1n1": free("nvme1n1"), "probe_nvme1n1": ""}
        r = self.run_script(host, "--print-disks")
        self.assertEqual(r.returncode, 0, r.stderr)
        self._write_stub("lsblk", old_lsblk)
        self._check_stubs()
        r = subprocess.run(["bash", str(SCRIPT), "--print-disks"], env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 1)
        self.assertIn("in use, not touched: /dev/nvme1n1\n", r.stdout)
        self.assert_nothing_changed()

    # --- the probe of the device itself ---------------------------------------------------

    def test_an_empty_drive_is_probed_first_and_then_formatted(self) -> None:
        host = {**ONE_DRIVE, "tree_nvme1n1": free("nvme1n1"), "probe_nvme1n1": ""}
        self.run_script(host, sudo_ok=True)
        calls = self.calls()
        self.assertEqual(calls[0], "sudo wipefs --no-act /dev/nvme1n1")
        self.assertTrue(calls[1].startswith("sudo apt-get"), calls[1])
        self.assertIn("sudo mkfs.ext4 -F /dev/nvme1n1", calls)
        self.assertIn(f"sudo mount -o noatime /dev/nvme1n1 {self.mount_dir()}", calls)
        self.assertEqual([c for c in calls if "mdadm --create" in c], [])

    def test_an_empty_drive_is_looked_at_a_second_time_directly_before_the_format(self) -> None:
        host = {**ONE_DRIVE, "tree_nvme1n1": free("nvme1n1"), "probe_nvme1n1": ""}
        self.run_script(host, sudo_ok=True)
        calls = self.calls()
        probes = [i for i, c in enumerate(calls) if c == "sudo wipefs --no-act /dev/nvme1n1"]
        self.assertEqual(len(probes), 2)
        self.assertEqual(calls[probes[1] + 1], "sudo mkfs.ext4 -F /dev/nvme1n1")
        self.assertTrue(all(c.startswith("sudo apt-get") for c in calls[probes[0] + 1:probes[1]]), calls)

    def test_a_drive_that_gets_a_file_system_during_the_package_install_is_not_formatted(self) -> None:
        # Someone formats the drive, or mounts it, after the first look and before the format.
        changes = {
            "lsblk now shows a mounted file system": 'echo "nvme1n1 disk ext4 - /data" > "$STUB_DATA/tree_nvme1n1"',
            "lsblk now shows a partition": 'printf "nvme1n1 disk - gpt -\\nnvme1n1p1 part - gpt -\\n" > "$STUB_DATA/tree_nvme1n1"',
            "lsblk cannot read the drive any more": 'rm -f "$STUB_DATA/tree_nvme1n1"',
            "only the probe finds the new signature": 'echo "0x438 ext4 [filesystem]" > "$STUB_DATA/probe_nvme1n1"',
            "the probe fails now": 'rm -f "$STUB_DATA/probe_nvme1n1"',
        }
        for what, change in changes.items():
            with self.subTest(change=what):
                stub = SUDO_OK.replace('case "$1" in', f'case "$1 $2" in\n  "apt-get install") {change} ;;\nesac\ncase "$1" in')
                host = {**ONE_DRIVE, "tree_nvme1n1": free("nvme1n1"), "probe_nvme1n1": ""}
                r = self.run_script(host, sudo_ok=True, sudo_stub=stub)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                calls = self.calls()
                self.assertEqual(calls[0], "sudo wipefs --no-act /dev/nvme1n1")
                self.assertTrue(any(c.startswith("sudo apt-get install") for c in calls), calls)
                for word in ("mkfs", "mdadm --create", "sudo mount", "sudo mkdir", "chown"):
                    self.assertEqual([c for c in calls if word in c], [], word)
                self.assertFalse(self.mount_dir().exists())
                self.assertRegex(r.stderr, r"was not formatted|Nothing was changed")

    def test_a_mount_folder_that_holds_files_and_is_no_mount_point_stops_the_script(self) -> None:
        host = {**ONE_DRIVE, "tree_nvme1n1": free("nvme1n1"), "probe_nvme1n1": ""}
        for args in (("--print-disks",), ()):
            with self.subTest(args=args):
                r = self.run_script(host, *args, sudo_ok=True, files_in_folder=True)
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn(f"{self.mount_dir()} holds files and is not a mount point. Nothing was changed.", r.stderr)
                self.assertEqual(self.calls(), [])
                self.assertEqual((self.mount_dir() / "venv" / "kept.txt").read_text(encoding="utf-8"),
                                 "from a run on the root disk\n")
        # An empty folder is no reason to stop, and a folder on the root disk is used as it is.
        r = self.run_script(host, "--print-disks", folder_exists=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = self.run_script({**ROOT_NVME0, "disks": f"nvme0n1 disk {NET}\n"}, "--print-disks", files_in_folder=True,
                            ALLOW_ROOT_DISK="1")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_a_signature_that_lsblk_did_not_report_stops_the_run(self) -> None:
        # lsblk answers from a record that can be empty or old: it says that the drive is free.
        for what, text in PROBE_FOUND.items():
            with self.subTest(signature=what):
                host = {**ONE_DRIVE, "tree_nvme1n1": free("nvme1n1"), "probe_nvme1n1": text}
                r = self.run_script(host, "--print-disks")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assert_nothing_changed()
                r = self.run_script(host, sudo_ok=True)
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertIn("/dev/nvme1n1 holds a signature that lsblk did not report. Nothing was changed.", r.stderr)
                self.assertEqual(self.calls(), ["sudo wipefs --no-act /dev/nvme1n1"])
                self.assert_no_write_call()

    def test_a_probe_that_fails_stops_the_run(self) -> None:
        host = {**ONE_DRIVE, "tree_nvme1n1": free("nvme1n1")}
        for sudo_ok in (True, False):
            with self.subTest(sudo_ok=sudo_ok):
                r = self.run_script(host, sudo_ok=sudo_ok)
                self.assertEqual(r.returncode, 1)
                self.assertIn("wipefs cannot read /dev/nvme1n1", r.stderr)
                self.assertEqual(len(self.calls()), 1)
                self.assert_no_write_call()

    def test_one_drive_of_two_with_a_signature_stops_the_run(self) -> None:
        if os.path.exists("/dev/md0"):
            self.skipTest("this machine has /dev/md0, so the script stops earlier")
        host = {**HOST_A, "probe_nvme1n1": "", "probe_nvme2n1": PROBE_FOUND["ext4"]}
        r = self.run_script(host, sudo_ok=True)
        self.assertEqual(r.returncode, 1)
        self.assertEqual(self.calls(), ["sudo wipefs --no-act /dev/nvme1n1", "sudo wipefs --no-act /dev/nvme2n1"])
        self.assert_no_write_call()

    def test_two_empty_drives_are_joined(self) -> None:
        if os.path.exists("/dev/md0"):
            self.skipTest("this machine has /dev/md0, so the script stops earlier")
        host = {**HOST_A, "probe_nvme1n1": "", "probe_nvme2n1": ""}
        self.run_script(host, sudo_ok=True)
        calls = self.calls()
        self.assertEqual(calls[:2], ["sudo wipefs --no-act /dev/nvme1n1", "sudo wipefs --no-act /dev/nvme2n1"])
        self.assertIn(
            "sudo mdadm --create --verbose /dev/md0 --level=0 --raid-devices=2 /dev/nvme1n1 /dev/nvme2n1 --force --run", calls)
        self.assertIn("sudo mkfs.ext4 -F /dev/md0", calls)
        self.assertEqual([c for c in calls if "mkfs" in c], ["sudo mkfs.ext4 -F /dev/md0"])

    # --- a named drive ----------------------------------------------------------------------

    def test_a_named_partition_of_the_root_disk_is_refused(self) -> None:
        host = {**ROOT_NVME0, "disks": f"nvme0n1 disk {NET}\n", "tree_nvme0n1p15": "nvme0n1p15 part - gpt -\n"}
        r = self.run_script(host, "--print-disks", LOCAL_DISKS="/dev/nvme0n1p15")
        self.assertEqual(r.returncode, 2, r.stdout)
        self.assertIn("LOCAL_DISKS: /dev/nvme0n1p15 is not a whole disk", r.stderr)
        self.assertNotIn("local drive(s) to use", r.stdout)
        self.assert_nothing_changed()

    def test_a_named_device_that_is_not_a_whole_disk_is_refused(self) -> None:
        cases = {
            "/dev/nvme1n1p1": ("tree_nvme1n1p1", "nvme1n1p1 part - gpt -\n"),
            "/dev/mapper/vg0-data": ("tree_vg0-data", "vg0-data lvm - - -\n"),
            "/dev/md127": ("tree_md127", "md127 raid0 - - -\n"),
            "/dev/loop3": ("tree_loop3", "loop3 loop - - -\n"),
        }
        for dev, (file, tree) in cases.items():
            with self.subTest(dev=dev):
                r = self.run_script({**ONE_DRIVE, file: tree}, "--print-disks", LOCAL_DISKS=dev)
                self.assertEqual(r.returncode, 2, r.stdout)
                self.assertIn(f"LOCAL_DISKS: {dev} is not a whole disk", r.stderr)
                self.assert_nothing_changed()

    def test_the_root_disk_named_by_another_path_is_refused(self) -> None:
        # lsblk follows the link and answers with the kernel name of the root disk.
        host = {**ROOT_NVME0, "disks": f"nvme0n1 disk {NET}\n", "tree_nvme-root": ROOT_NVME0["tree_nvme0n1"]}
        r = self.run_script(host, "--print-disks", LOCAL_DISKS="/dev/disk/by-id/nvme-root")
        self.assertEqual(r.returncode, 2, r.stdout)
        self.assertIn("holds the root file system", r.stderr)
        # An empty answer about the root disk does not make it a free drive.
        host = {**ROOT_NVME0, "disks": f"nvme0n1 disk {NET}\n", "tree_nvme-root": free("nvme0n1")}
        r = self.run_script(host, "--print-disks", LOCAL_DISKS="/dev/disk/by-id/nvme-root")
        self.assertEqual(r.returncode, 2, r.stdout)
        self.assertIn("holds the root file system", r.stderr)

    def test_a_drive_named_twice_is_used_once(self) -> None:
        host = {**ONE_DRIVE, "tree_nvme1n1": free("nvme1n1"), "tree_nvme-local": free("nvme1n1")}
        for value in ("/dev/nvme1n1 /dev/nvme1n1", "/dev/nvme1n1 /dev/disk/by-id/nvme-local"):
            with self.subTest(value=value):
                r = self.run_script(host, "--print-disks", LOCAL_DISKS=value)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("local drive(s) to use: /dev/nvme1n1\n", r.stdout)

    # --- the model, the array name, the pattern, the owner ---------------------------------------

    def test_print_disks_shows_the_model_of_each_drive(self) -> None:
        host = {**ROOT_NVME0, "disks": "nvme0n1 disk MSFT NVMe Accelerator v1.0\nnvme0n2 disk MSFT NVMe Accelerator v1.0\nnvme1n1 disk\n",
                "tree_nvme0n2": free("nvme0n2"), "tree_nvme1n1": free("nvme1n1")}
        r = self.run_script(host, "--print-disks")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("local drive(s) to use: /dev/nvme0n2 /dev/nvme1n1\n", r.stdout)
        self.assertIn("  /dev/nvme0n2: model MSFT NVMe Accelerator v1.0\n", r.stdout)
        self.assertIn("  /dev/nvme1n1: model (lsblk gives none)\n", r.stdout)
        r = self.run_script(HOST_A, "--print-disks", LOCAL_DISKS="/dev/nvme2n1")
        self.assertIn(f"  /dev/nvme2n1: model {LOCAL}\n", r.stdout)

    def test_an_array_name_that_exists_stops_the_script(self) -> None:
        host = {**ROOT_ON_ARRAY,
                "disks": "nvme0n1 disk Micron_7450\nnvme1n1 disk Micron_7450\nnvme2n1 disk Micron_7450\nnvme3n1 disk Micron_7450\nmd0 raid1\n",
                "tree_nvme2n1": free("nvme2n1"), "tree_nvme3n1": free("nvme3n1"), "probe_nvme2n1": "", "probe_nvme3n1": ""}
        for args in (("--print-disks",), ()):
            with self.subTest(args=args):
                r = self.run_script(host, *args, sudo_ok=True)
                self.assertEqual(r.returncode, 1, r.stdout)
                self.assertIn("local drive(s) to use: /dev/nvme2n1 /dev/nvme3n1\n", r.stdout)
                self.assertIn("/dev/md0 exists already", r.stderr)
                self.assert_nothing_changed()
        # One named drive needs no array, so the name does not matter.
        r = self.run_script(host, "--print-disks", LOCAL_DISKS="/dev/nvme2n1")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_a_model_pattern_that_is_not_a_regular_expression_stops_the_script(self) -> None:
        host = {**ROOT_NVME0, "disks": f"nvme0n1 disk {NET}\nnvme1n1 disk {NET}\n", "tree_nvme1n1": free("nvme1n1"),
                "probe_nvme1n1": ""}
        for args in (("--print-disks",), ()):
            for pattern in ("Elastic Block Store|(", "[", "a{2,1}"):
                with self.subTest(args=args, pattern=pattern):
                    r = self.run_script(host, *args, sudo_ok=True, SKIP_DISK_MODELS=pattern)
                    self.assertEqual(r.returncode, 2, r.stdout)
                    self.assertIn("SKIP_DISK_MODELS is not a valid regular expression", r.stderr)
                    self.assertEqual(r.stdout, "")
                    self.assert_nothing_changed()

    def _owner(self) -> str:
        user = subprocess.run(["id", "-un"], capture_output=True, text=True, check=True).stdout.strip()
        group = subprocess.run(["id", "-gn"], capture_output=True, text=True, check=True).stdout.strip()
        return f"{user}:{group}"

    def test_owner_of_a_mount_point_from_before_is_not_changed(self) -> None:
        no_drive = {**ROOT_NVME0, "disks": f"nvme0n1 disk {NET}\n"}
        cases = {
            "a mount point from before": ({**ONE_DRIVE, "tree_nvme1n1": free("nvme1n1")}, True, {}),
            "a folder on the root disk from before": (no_drive, False, {"ALLOW_ROOT_DISK": "1"}),
        }
        for name, (host, mounted, env) in cases.items():
            with self.subTest(case=name):
                self.run_script(host, mounted=mounted, sudo_ok=True, folder_exists=True, **env)
                mnt = self.mount_dir()
                chown = [c for c in self.calls() if c.startswith("sudo chown")]
                self.assertEqual(
                    chown, [f"sudo chown {self._owner()} {mnt}/coloc {mnt}/coloc/kvcache {mnt}/hf_cache {mnt}/venv"])
                self.assertEqual([c for c in self.calls() if "wipefs" in c or "mkfs" in c or "mdadm --create" in c], [])
        # A folder on the root disk that this run makes is the script's own folder.
        self.run_script(no_drive, sudo_ok=True, ALLOW_ROOT_DISK="1")
        mnt = self.mount_dir()
        chown = [c for c in self.calls() if c.startswith("sudo chown")]
        self.assertEqual(
            chown, [f"sudo chown {self._owner()} {mnt} {mnt}/coloc {mnt}/coloc/kvcache {mnt}/hf_cache {mnt}/venv"])

    def test_owner_of_a_new_file_system_is_set_for_the_whole_of_it(self) -> None:
        host = {**ONE_DRIVE, "tree_nvme1n1": free("nvme1n1"), "probe_nvme1n1": ""}
        self.run_script(host, sudo_ok=True)
        chown = [c for c in self.calls() if c.startswith("sudo chown")]
        self.assertEqual(chown, [f"sudo chown -R {self._owner()} {self.mount_dir()}"])

    def test_print_disks_makes_no_call_and_no_folder(self) -> None:
        hosts = {"two drives": (HOST_A, {}), "named": (HOST_A, {"LOCAL_DISKS": "/dev/nvme1n1"}),
                 "mounted": (HOST_A, {}), "root switch": ({**ROOT_NVME0, "disks": ""}, {"ALLOW_ROOT_DISK": "1"})}
        for name, (host, env) in hosts.items():
            with self.subTest(host=name):
                r = self.run_script(host, "--print-disks", mounted=(name == "mounted"), sudo_ok=True, **env)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assert_nothing_changed()

    def test_header_comment_states_the_rules_and_the_limits(self) -> None:
        text = SCRIPT.read_text(encoding="utf-8")
        header = text[: text.index("set -euo pipefail")]
        for words in (
            "An empty value means the",
            "Each must be",
            "a whole disk",
            "A drive named twice is used once",
            "stops the script with exit 2",
            "It makes no sudo call",
            "a btrfs subvolume, a ZFS dataset",
            "Only disks named nvme* are searched for",
            "stops when that name exists already",
        ):
            self.assertIn(words, header)


if __name__ == "__main__":
    unittest.main()
