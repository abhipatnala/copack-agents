"""Swap size as an argument, --max-vms up to 2048, swap file sized by argument."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from benchmarks import density_stress
from benchmarks import mem_harness as mh

REPO = Path(__file__).resolve().parents[1]
SETUP = REPO / "scripts" / "setup_kvm_vm.sh"
SIZES_GB = (8, 32, 48, 64, 96, 128)

# The values of the reference commit, copied here so a change shows up as a failure.
OLD_MODES = [
    "S0_noswap_unique", "S0_noswap_golden", "S1_swap_8g_golden",
    "V2_file_noswap", "V2_uffd_noswap", "V2_smart_uffd_noswap",
]
OLD_MILESTONES = (8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)


def dry_run(mount: str, **env: str) -> subprocess.CompletedProcess[str]:
    # The scratch folder is not a mount point; the swap step needs leave to go on.
    full = dict(os.environ, DRY_RUN="1", MOUNT_DIR=mount, **{"ALLOW_ROOT_DISK": "1", **env})
    return subprocess.run(
        ["bash", str(SETUP)], capture_output=True, text=True, env=full, cwd=str(REPO), check=False
    )


class SwapSizeTest(unittest.TestCase):
    def test_argument_gives_the_requested_size(self) -> None:
        for gb in SIZES_GB:
            for mode in ("S_swap_golden", "S1_swap_8g_golden", "S2_swap_32g_golden"):
                self.assertEqual(mh.swap_mb_for_mode(mode, gb), gb * 1024, (mode, gb))

    def test_mode_name_gives_the_size_without_an_argument(self) -> None:
        for gb in SIZES_GB:
            self.assertEqual(mh.swap_mb_for_mode(f"S_swap_{gb}g_golden"), gb * 1024)

    def test_original_modes_keep_their_sizes(self) -> None:
        expect = {
            "S0_noswap_unique": 0, "S3_swap_32g_unique": 32768, "S0_noswap_golden": 0,
            "S1_swap_8g_golden": 8192, "S2_swap_32g_golden": 32768,
            "V2_file_noswap": 0, "V2_uffd_noswap": 0, "V2_smart_uffd_noswap": 0,
        }
        for mode, mb in expect.items():
            self.assertEqual(mh.swap_mb_for_mode(mode), mb, mode)

    def test_noswap_mode_ignores_the_argument(self) -> None:
        self.assertEqual(mh.swap_mb_for_mode("S0_noswap_golden", 96), 0)
        self.assertEqual(mh.swap_mb_for_mode("V2_uffd_noswap", 96), 0)

    def test_swap_size_zero_means_the_mode_name(self) -> None:
        self.assertEqual(mh.swap_mb_for_mode("S1_swap_8g_golden", 0), 8192)
        with self.assertRaises(ValueError):
            mh.swap_mb_for_mode("S_swap_golden", 0)

    def test_negative_size_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            mh.swap_mb_for_mode("S_swap_golden", -1)

    def test_shortfall_allows_the_swap_header_page(self) -> None:
        meminfo = "MemTotal: 1 kB\nSwapTotal:       33554428 kB\n"  # 32 GiB less 4 KiB
        self.assertEqual(mh.swap_shortfall_mb(32768, meminfo), 0.0)
        self.assertGreater(mh.swap_shortfall_mb(49152, meminfo), 16000.0)
        self.assertEqual(mh.swap_shortfall_mb(0, "SwapTotal: 0 kB\n"), 0.0)
        self.assertEqual(mh.swap_shortfall_mb(8192, ""), 8192.0)


class DensityArgsTest(unittest.TestCase):
    def test_defaults_are_those_of_the_reference_commit(self) -> None:
        args = density_stress.build_arg_parser().parse_args([])
        self.assertEqual(args.modes, OLD_MODES)
        self.assertEqual(args.max_vms, 0)
        self.assertEqual(args.swap_gb, 0)
        self.assertEqual(args.concurrency, 8)
        self.assertEqual(args.memory_max_mb, 5120)
        self.assertEqual(args.out_csv, "results/density_stress.csv")

    def test_milestones_start_with_the_old_ones_and_reach_2048(self) -> None:
        self.assertEqual(mh.MILESTONES[: len(OLD_MILESTONES)], OLD_MILESTONES)
        self.assertIn(2048, mh.MILESTONES)
        self.assertEqual(density_stress.MILESTONES, mh.MILESTONES)
        self.assertEqual(sorted(set(mh.MILESTONES)), list(mh.MILESTONES))
        # Up to 2,048 they are as they were; past it, every 128 VMs up to the limit.
        self.assertEqual([m for m in mh.MILESTONES if m > 1024 and m <= 2048], list(range(1152, 2049, 128)))
        self.assertEqual([m for m in mh.MILESTONES if m > 2048], list(range(2176, 3969, 128)))

    def test_max_vms_range(self) -> None:
        self.assertEqual(mh.check_max_vms(1), 1)
        self.assertEqual(mh.check_max_vms(2048), 2048)
        self.assertEqual(mh.check_max_vms(4095), 4095)  # the size of the phase table
        for bad in (0, -1, 4096):
            with self.assertRaises(ValueError):
                mh.check_max_vms(bad)


class SetupDryRunTest(unittest.TestCase):
    def test_swap_step_prints_the_requested_size(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for gb in SIZES_GB:
                res = dry_run(td, SETUP_STEPS="swap", SWAP_GB=str(gb))
                self.assertEqual(res.returncode, 0, res.stderr)
                swapfile = f"{td}/swapfile"
                self.assertIn(f"+ sudo fallocate -l {gb}G {swapfile}", res.stdout)
                self.assertIn(f"+ sudo mkswap {swapfile}", res.stdout)
                self.assertIn(f"+ sudo swapon {swapfile}", res.stdout)
                self.assertFalse(Path(swapfile).exists(), "a dry run must not make the file")

    def test_default_swap_size_is_32(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = dry_run(td, SETUP_STEPS="swap")
            self.assertIn(f"+ sudo fallocate -l 32G {td}/swapfile", res.stdout)

    def test_swap_size_zero_makes_no_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = dry_run(td, SETUP_STEPS="swap", SWAP_GB="0")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertNotIn("fallocate", res.stdout)

    def test_bad_swap_size_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = dry_run(td, SETUP_STEPS="swap", SWAP_GB="96G")
            self.assertEqual(res.returncode, 2)

    def test_existing_file_is_kept_unless_resize_is_asked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            Path(td, "swapfile").write_bytes(b"")
            kept = dry_run(td, SETUP_STEPS="swap", SWAP_GB="96")
            self.assertNotIn("fallocate", kept.stdout)
            self.assertIn("SWAP_RESIZE=1", kept.stdout)
            redo = dry_run(td, SETUP_STEPS="swap", SWAP_GB="96", SWAP_RESIZE="1")
            self.assertIn(f"+ sudo swapoff {td}/swapfile", redo.stdout)
            self.assertIn(f"+ sudo fallocate -l 96G {td}/swapfile", redo.stdout)
            self.assertTrue(Path(td, "swapfile").exists(), "a dry run must not remove the file")

    def test_full_dry_run_changes_nothing_and_prints_every_step(self) -> None:
        from tests.test_mem_harness_setup import fake_lsblk
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as tools:
            res = dry_run(td, SWAP_GB="96", ALLOW_ROOT_DISK="0",
                          LSBLK_BIN=fake_lsblk(tools, "free_two"))
            self.assertEqual(res.returncode, 0, res.stderr)
            for needle in ("apt-get install", "sysctl -w vm.max_map_count=524288",
                           "fallocate -l 96G", "make build", "unittest discover"):
                self.assertIn(needle, res.stdout)
            self.assertNotIn("zswap", res.stdout, "the tuned step runs only when named")
            self.assertEqual(os.listdir(td), [])


if __name__ == "__main__":
    unittest.main()
