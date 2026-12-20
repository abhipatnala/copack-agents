"""Tuned swap (zswap, MGLRU, memory.high), with every setting recorded."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchmarks import mem_harness as mh
from tests.test_mem_harness_common import MockRun

MIB = 1024 * 1024


def fake_sys(root: Path) -> tuple[Path, Path]:
    sys_p, proc_p = root / "sys", root / "proc"
    z = sys_p / "module" / "zswap" / "parameters"
    z.mkdir(parents=True)
    for name, val in (("enabled", "Y"), ("compressor", "zstd"), ("max_pool_percent", "20"),
                      ("shrinker_enabled", "Y"), ("accept_threshold_percent", "90")):
        (z / name).write_text(val + "\n")
    lg = sys_p / "kernel" / "mm" / "lru_gen"
    lg.mkdir(parents=True)
    (lg / "enabled").write_text("0x0007\n")
    thp = sys_p / "kernel" / "mm" / "transparent_hugepage"
    thp.mkdir(parents=True)
    (thp / "enabled").write_text("always [madvise] never\n")
    vm = proc_p / "sys" / "vm"
    vm.mkdir(parents=True)
    (vm / "swappiness").write_text("60\n")
    return sys_p, proc_p


class TuningTest(unittest.TestCase):
    def test_read_tuning_records_every_setting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sys_p, proc_p = fake_sys(Path(td))
            t = mh.read_tuning(sys_p, proc_p)
            self.assertEqual(t, {
                "zswap_accept_threshold_percent": "90", "zswap_compressor": "zstd",
                "zswap_enabled": "Y", "zswap_max_pool_percent": "20", "zswap_shrinker_enabled": "Y",
                "lru_gen_enabled": "0x0007", "swappiness": "60", "thp_enabled": "madvise",
            })

    def test_read_tuning_without_zswap_or_mglru(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            t = mh.read_tuning(Path(td) / "sys", Path(td) / "proc")
            self.assertEqual(t, {"lru_gen_enabled": "", "swappiness": "", "thp_enabled": ""})

    def test_cgroup_tuning_writes_memory_high_and_zswap_max(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cg = Path(td)
            out = mh.apply_cgroup_tuning(cg, 5120, 95.0, 2048)
            self.assertEqual(out, {"memory_high_mb": 4864, "zswap_max_mb": 2048})
            self.assertEqual((cg / "memory.high").read_text(), f"{4864 * MIB}\n")
            self.assertEqual((cg / "memory.zswap.max").read_text(), f"{2048 * MIB}\n")

    def test_cgroup_tuning_defaults_write_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = mh.apply_cgroup_tuning(td, 5120, 0.0, -1)
            self.assertEqual(out, {"memory_high_mb": 0, "zswap_max_mb": -1})
            self.assertEqual(list(Path(td).iterdir()), [])
            mh.apply_cgroup_tuning(td, 5120, 0.0, 0)  # zswap off for the cgroup
            self.assertEqual((Path(td) / "memory.zswap.max").read_text(), "0\n")

    def test_bad_percent_is_refused(self) -> None:
        for bad in (-1.0, 101.0):
            with self.assertRaises(ValueError):
                mh.apply_cgroup_tuning(".", 5120, bad, -1, write=False)

    def test_mock_run_records_the_tuning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = MockRun(td, "--memory-high-pct", "95", "--zswap-max-mb", "1024",
                          modes=("S_swap_golden",), max_vms=16).run_with_swap(96)
            last = run.csv_rows()[-1]
            self.assertEqual(last["memory_high_mb"], str(int(512 * 0.95)))
            self.assertEqual(last["zswap_max_mb"], "1024")
            self.assertEqual(last["swap_max_mb"], str(96 * 1024))
            row = run.jsonl("density.jsonl")[0]
            self.assertIn("mem_high_pct=95.0", row["cell_extra"])
            self.assertIn("swap_gb=96", row["cell_extra"])
            self.assertIn("tuning_swappiness", row)

    def test_default_run_tunes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            last = MockRun(td).run().csv_rows()[-1]
            self.assertEqual((last["memory_high_mb"], last["zswap_max_mb"], last["reclaim_mode"]),
                             ("0", "-1", "off"))
            self.assertEqual((last["golden_cache"], last["golden_pin_rss_mb"]), ("sandbox", "0.0"))

    def test_setup_tuned_step_dry_run(self) -> None:
        import os
        import subprocess
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            # TUNED_SWAP=0 puts the saved settings back: see test_mem_harness_setup.
            for flag, want in (("1", ("Y | sudo tee /sys/module/zswap/parameters/enabled",
                                      "y | sudo tee /sys/kernel/mm/lru_gen/enabled")),):
                res = subprocess.run(
                    ["bash", str(repo / "scripts" / "setup_kvm_vm.sh")], capture_output=True, text=True,
                    env=dict(os.environ, DRY_RUN="1", MOUNT_DIR=td, SETUP_STEPS="tuned", TUNED_SWAP=flag),
                    cwd=str(repo), check=False,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                for line in want:
                    self.assertIn(f"+ echo {line}", res.stdout)


if __name__ == "__main__":
    unittest.main()
