"""--sandbox-runtime, the caller side of contract 4a.

The harness passes the keyword to the coordinator only when the value is not
`process`. So the default call is the call of df43d56, and a coordinator that
does not know the keyword stops the run with TypeError; it never falls back.
"""

from __future__ import annotations

import inspect
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import messy_real_world_stress as messy
from benchmarks.real_agent_stress import CoLocatedSandboxCoordinator as RealCoordinator
from harness_fleet_stubs import (
    harness_signature,
    install,
    make_repos,
    parse_dry,
    read_csv_rows,
    run_batch_on,
    run_main,
    run_script_on_stubs,
    script_text_at,
)

T = dict(evict="auto_belady", sched="vft", io_gate=True, admit_order="warm")
DELTA = ["--mode", "delta", "--evict", "auto_belady", "--sched", "vft", "--io-gate", "--admit-order", "warm"]
DELTA_VM = DELTA[:-1] + ["none"]


class TestVmRuntimeAdmitOrder(unittest.TestCase):
    """A row never names an admit order that the runtime did not apply."""

    def test_vm_runtime_passes_no_order_and_writes_none(self) -> None:
        for runtime in ("firecracker", "mock"):
            for argv in (DELTA_VM, DELTA[:-2], ["--mode", "coloc_v24", "--priority"]):
                with self.subTest(runtime=runtime, argv=argv), tempfile.TemporaryDirectory(prefix="hf_rt_") as d:
                    r = run_main(messy, Path(d), argv + ["--n-list", "2", "--sandbox-runtime", runtime])
                    self.assertEqual(r["rc"], 0, r["stderr"])
                    self.assertEqual(read_csv_rows(r["out_csv"])[0]["admit_order"], "none")
                    self.assertNotIn("use_smart_admit_order", r["rec"].coordinator_kwargs)

    def test_vm_runtime_with_an_order_is_refused_before_the_run(self) -> None:
        for runtime in ("firecracker", "mock"):
            for order in ("warm", "fifo"):
                with self.subTest(runtime=runtime, order=order), tempfile.TemporaryDirectory(prefix="hf_rt_") as d:
                    argv = DELTA[:-1] + [order, "--n-list", "2", "--sandbox-runtime", runtime]
                    r = run_main(messy, Path(d), argv)
                    self.assertEqual(r["rc"], 2)
                    self.assertIn("applies no admit order", r["stderr"])
                    self.assertEqual(r["rec"].events, [])
                    self.assertFalse(r["out_csv"].exists())

    def test_process_runtime_refuses_none(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_rt_") as d:
            r = run_main(messy, Path(d), DELTA_VM + ["--dry-run"])
        self.assertEqual(r["rc"], 2)
        with self.assertRaises(ValueError):
            messy.resolve_cell("delta", **{**T, "admit_order": "none"})

    def test_script_dry_run_refuses_a_vm_cell_with_an_order(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_rt_") as d:
            r = run_script_on_stubs(
                script_text_at(), Path(d),
                args=("--dry-run", "--cells", "default", "--n-list", "48", "--sandbox-runtime", "firecracker"),
            )
        self.assertEqual(r["rc"], 2)
        self.assertIn("applies no admit order", r["stderr"])
        self.assertEqual(r["calls"], [])
        self.assertNotIn("server-argv", r["stdout"])


class TestSandboxRuntime(unittest.TestCase):
    def kwargs_for(self, runtime: str | None) -> dict:
        with tempfile.TemporaryDirectory(prefix="hf_rt_") as d:
            extra = {} if runtime is None else {"sandbox_runtime": runtime}
            if runtime in ("firecracker", "mock"):
                extra["admit_order"] = "none"  # a VM runtime applies no admit order
            cell = messy.resolve_cell("delta", **{**T, **extra})
            rec, _ = run_batch_on(messy, 3, 42, Path(d), "delta", cell=cell)
            return rec.coordinator_kwargs

    def test_process_does_not_name_the_keyword(self) -> None:
        self.assertNotIn("sandbox_runtime", self.kwargs_for(None))
        self.assertNotIn("sandbox_runtime", self.kwargs_for("process"))

    def test_firecracker_and_mock_pass_the_keyword(self) -> None:
        self.assertEqual(self.kwargs_for("firecracker")["sandbox_runtime"], "firecracker")
        self.assertEqual(self.kwargs_for("mock")["sandbox_runtime"], "mock")

    def test_unknown_runtime_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            messy.resolve_cell("delta", **T, sandbox_runtime="docker")
        with tempfile.TemporaryDirectory(prefix="hf_rt_") as d:
            r = run_main(messy, Path(d), DELTA + ["--dry-run", "--sandbox-runtime", "docker"])
        self.assertEqual(r["rc"], 2)
        self.assertIn("invalid choice", r["stderr"])

    def test_runtime_is_in_the_row_and_in_the_dry_run(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_rt_") as d:
            r = run_main(messy, Path(d), DELTA_VM + ["--n-list", "2", "--sandbox-runtime", "mock"])
            self.assertEqual(r["rc"], 0, r["stderr"])
            self.assertEqual(read_csv_rows(r["out_csv"])[0]["sandbox_runtime"], "mock")
            r = run_main(messy, Path(d), DELTA_VM + ["--dry-run", "--n-list", "2", "--sandbox-runtime", "firecracker"])
        d_json = json.loads(r["stdout"].strip().splitlines()[-1])
        self.assertEqual(d_json["cell"]["sandbox_runtime"], "firecracker")
        self.assertEqual(d_json["row"]["sandbox_runtime"], "firecracker")

    def test_a_coordinator_without_the_keyword_stops_with_type_error(self) -> None:
        if "sandbox_runtime" in inspect.signature(RealCoordinator.__init__).parameters:
            # After the Firecracker line is merged the real class takes the keyword;
            # its own tests cover what it does with it.
            return
        with tempfile.TemporaryDirectory(prefix="hf_rt_") as d:
            tmp = Path(d)
            install(messy)
            messy.CoLocatedSandboxCoordinator = RealCoordinator
            cell = messy.resolve_cell("delta", **{**T, "admit_order": "none"}, sandbox_runtime="firecracker")
            with self.assertRaises(TypeError) as ctx:
                messy.run_messy_batch(
                    total_n=2, mode="delta", base_url="http://stub.invalid", model="m", sandbox_ram_mb=256,
                    repos=make_repos(tmp / "repos"), work_dir=tmp / "work", phase_map_path=str(tmp / "p.json"),
                    phase_shm_path=str(tmp / "p.shm"), io_gate_path=str(tmp / "g.shm"), nvme_mount=str(tmp),
                    use_priority=True, seed=42, cell=cell,
                )
            self.assertIn("sandbox_runtime", str(ctx.exception))

    def test_script_passes_the_runtime_only_when_it_is_not_process(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hf_rt_") as d:
            plain = run_script_on_stubs(script_text_at(), Path(d), args=("--dry-run", "--cells", "default", "--n-list", "48"))
            mock = run_script_on_stubs(
                script_text_at(), Path(d),
                args=("--dry-run", "--cells", "auto_belady.vft.gate.none", "--n-list", "48",
                      "--sandbox-runtime", "mock"),
            )
        self.assertEqual((plain["rc"], mock["rc"]), (0, 0), plain["stderr"] + mock["stderr"])
        a = harness_signature(parse_dry(plain["stdout"])["auto_belady.vft.gate.warm_n48_s42"]["harness_argv"])
        b = harness_signature(parse_dry(mock["stdout"])["auto_belady.vft.gate.none_n48_s42"]["harness_argv"])
        self.assertNotIn("harness.sandbox-runtime", a)
        self.assertEqual(b.pop("harness.sandbox-runtime"), "mock")
        # A VM runtime applies no admit order, so its cell names none.
        self.assertEqual((a.pop("harness.admit-order"), b.pop("harness.admit-order")), ("warm", "none"))
        # Each run names its own server log, with the cell's name in it.
        self.assertEqual(
            (Path(a.pop("harness.server-log")).name, Path(b.pop("harness.server-log")).name),
            ("vllm_server_auto_belady.vft.gate.warm_n48_s42.log", "vllm_server_auto_belady.vft.gate.none_n48_s42.log"),
        )
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
