"""One-factor cells of the GPU run script, checked through its dry run.

A cell is <evict>.<sched>.<gate>.<admit>. The tests compare each cell with the
baseline cell part by part: the parts that differ must be exactly the parts
that the changed fields of the cell's name own.
"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from harness_fleet_stubs import (
    harness_signature,
    parse_dry,
    run_script_on_stubs,
    script_text_at,
    server_signature,
)

BASE = "df43d56833c6888fa08ed88415686c9242996a54"
BASELINE = "auto_belady.vft.gate.warm"
KV1 = [f"{e}.{s}.gate.warm" for e in ("lru", "arc", "auto_belady") for s in ("fcfs", "srpf", "vft")]
KV2 = [
    "auto_belady.vft.nogate.warm", "auto_belady.vft.gate.fifo", "none.fcfs.gate.warm",
    "none.vft.gate.warm", "lru.fcfs.nogate.fifo",
]
OTHER = ["high_queue.vft.gate.warm", "low_queue.fcfs.nogate.fifo", "arc.srpf.nogate.warm"]
DRY_FILTER = re.compile(r"^(COLOC_|COPACK_|VLLM_|HF_HOME$|PYTHONPATH$|PYTHONHASHSEED$)")
NEW_ENV = {
    "env.PYTHONHASHSEED", "env.COPACK_ENFORCE_EAGER", "env.COPACK_EXPERIMENT_ID",
    "env.COPACK_HOST_CLASS", "env.COPACK_INSTANCE_TYPE", "env.COPACK_GPU_CLASS", "env.COPACK_RAW_DIR",
}
PLUGIN_STATIC = ("high_queue", "low_queue", "eta_s")


def run(text: str, *args: str, **env: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="hf_cells_") as d:
        return run_script_on_stubs(text, Path(d), args=args, env=env)


def signature(entry: dict, label: str) -> dict:
    sig = {**server_signature(entry["server_argv"], entry["server_env"]), **harness_signature(entry["harness_argv"])}

    def untag(v):
        if isinstance(v, str):
            return v.replace(label, "<tag>")
        if isinstance(v, list):
            return [untag(x) for x in v]
        return v

    return {k: untag(v) for k, v in sig.items()}


def owned_parts(cell: str) -> set[str]:
    """The parts that may differ from the baseline, from the cell's name alone."""
    e, s, g, a = cell.split(".")
    be, bs, bg, ba = BASELINE.split(".")
    parts: set[str] = set()
    if e != be:
        parts |= {"harness.evict", "env.COLOC_POLICY_MODE"}
        if e not in PLUGIN_STATIC:
            # lru, arc and none do not load the plugin, so they read no phase table.
            parts |= {"server.eviction_policy", "server.module_path", "env.COLOC_PHASE_SHM_PATH"}
        if e == "none":
            parts |= {"server.has_connector", "server.connector_rest", "harness.cell_extra"}
    if s != bs:
        parts.add("harness.sched")
        if s == "fcfs":
            parts.add("server.scheduling_policy")  # srpf and vft both use vLLM's priority queue
    if g != bg:
        parts.add("harness.gate")
    if a != ba:
        parts.add("harness.admit-order")
    return parts


class TestDryRunCells(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cells = sorted(set([BASELINE] + KV1 + KV2 + OTHER))
        cls.result = run(script_text_at(), "--dry-run", "--cells", ",".join(cells), "--n-list", "48")
        cls.dry = parse_dry(cls.result["stdout"])
        cls.cells = cells
        cls.base = run(script_text_at(BASE))

    def test_dry_run_starts_and_deletes_nothing(self) -> None:
        self.assertEqual(self.result["rc"], 0, self.result["stderr"])
        self.assertEqual(self.result["calls"], [], "a dry run must not call vllm, sudo, pkill, curl or rm")

    def test_every_cell_is_printed_with_server_and_harness(self) -> None:
        self.assertEqual(len(self.dry), len(self.cells))
        for cell in self.cells:
            entry = self.dry[f"{cell}_n48_s42"]
            self.assertIn("server_argv", entry)
            self.assertIn("harness_argv", entry)
            self.assertTrue(entry["server_env"])

    def test_each_cell_differs_from_the_baseline_in_exactly_its_factor(self) -> None:
        base_label = f"{BASELINE}_n48_s42"
        base_sig = signature(self.dry[base_label], base_label)
        for cell in self.cells:
            label = f"{cell}_n48_s42"
            sig = signature(self.dry[label], label)
            differs = {k for k in set(sig) | set(base_sig) if sig.get(k) != base_sig.get(k)}
            with self.subTest(cell=cell):
                self.assertEqual(differs, owned_parts(cell))
        print(f"dry run: {len(self.cells)} cells, each differs from {BASELINE} in exactly its own parts")

    def test_factor_values_are_the_ones_the_name_says(self) -> None:
        for cell in self.cells:
            e, s, g, a = cell.split(".")
            label = f"{cell}_n48_s42"
            sig = signature(self.dry[label], label)
            with self.subTest(cell=cell):
                self.assertEqual(sig["harness.evict"], e)
                self.assertEqual(sig["harness.sched"], s)
                self.assertEqual(sig["harness.gate"], "--io-gate" if g == "gate" else "--no-io-gate")
                self.assertEqual(sig["harness.admit-order"], a)
                self.assertEqual(sig["harness.mode"], "delta")
                self.assertEqual(sig["server.scheduling_policy"], "fcfs" if s == "fcfs" else "priority")
                self.assertEqual(sig["server.has_connector"], e != "none")
                want = {"lru": "lru", "arc": "arc", "none": None}.get(e, "VLLMPhaseAwareCachePolicy")
                self.assertEqual(sig["server.eviction_policy"], want)
                if want == "VLLMPhaseAwareCachePolicy":
                    self.assertEqual(sig["env.COLOC_POLICY_MODE"], e)
                    self.assertEqual(sig["env.COLOC_PHASE_SHM_PATH"], "/dev/shm/coloc_phase_table.shm")
                else:
                    self.assertEqual(sig["env.COLOC_PHASE_SHM_PATH"], "")
                state = "on" if g == "gate" else "off"
                self.assertEqual(self.dry[label]["io-gate"], f"state={state} path=/dev/shm/coloc_io_gate.shm")

    def test_baseline_cell_starts_the_treatment_server_of_the_base_commit(self) -> None:
        label = f"{BASELINE}_n48_s42"
        entry = self.dry[label]
        ref = self.base["servers"][2]
        self.assertEqual(entry["server_argv"], ["vllm", *ref["argv"]])
        ref_env = {k: v for k, v in ref["env"].items() if DRY_FILTER.match(k)}
        differs = {f"env.{k}" for k in set(ref_env) | set(entry["server_env"])
                   if ref_env.get(k) != entry["server_env"].get(k)}
        # A cell keeps its own policy statistics file, so that no run overwrites another's.
        self.assertLessEqual(differs, NEW_ENV | {"env.COLOC_POLICY_STATS_OUT"})


class TestDefaultDryRun(unittest.TestCase):
    """With no --cells the dry run prints the three servers of df43d56."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.base = run(script_text_at(BASE))
        cls.result = run(script_text_at(), "--dry-run")
        cls.dry = parse_dry(cls.result["stdout"])

    def test_three_stages_with_the_command_lines_of_the_base_commit(self) -> None:
        self.assertEqual(self.result["calls"], [])
        self.assertEqual(list(self.dry), ["unscheduled", "delta_lru_fcfs", "coloc_v24"])
        for entry, ref in zip(self.dry.values(), self.base["servers"]):
            self.assertEqual(entry["server_argv"], ["vllm", *ref["argv"]])

    def test_three_stages_with_the_environment_of_the_base_commit(self) -> None:
        for label, ref in zip(self.dry, self.base["servers"]):
            got = self.dry[label]["server_env"]
            ref_env = {k: v for k, v in ref["env"].items() if DRY_FILTER.match(k)}
            differs = {f"env.{k}" for k in set(ref_env) | set(got) if ref_env.get(k) != got.get(k)}
            # The policy statistics file is a raw file now: same name, in the raw folder.
            self.assertLessEqual(differs, NEW_ENV | {"env.COLOC_POLICY_STATS_OUT"}, label)
            for k in ("COLOC_PHASE_MAP_PATH", "COLOC_PHASE_SHM_PATH", "COLOC_POLICY_MODE"):
                self.assertEqual(got[k], ref["env"][k])
            name = ref["env"]["COLOC_POLICY_STATS_OUT"].rsplit("/", 1)[-1]
            self.assertEqual(got["COLOC_POLICY_STATS_OUT"], f"raw/runs/DRY/{name}")
        print("default dry run: 3 server command lines equal those of df43d56; "
              "the environment differs in the new variables and the statistics folder")


class TestCellRuns(unittest.TestCase):
    """The --cells loop on stand-in commands."""

    def test_fresh_server_for_every_cell_size_and_seed(self) -> None:
        r = run(script_text_at(), "--cells", "default,lru.fcfs.nogate.fifo", "--n-list", "48,96", "--seeds", "42,43")
        self.assertEqual(r["rc"], 0, r["stderr"])
        real = r["harness"]
        checks = r["checks"]
        self.assertEqual(len(r["servers"]), 8)
        self.assertEqual(len(real), 8)
        self.assertEqual(len(checks), 8, "the harness checks each run's switches before its server starts")
        seen = set()
        for c in real:
            sig = harness_signature(c["argv"])
            self.assertNotIn(",", sig["harness.n-list"])
            seen.add((sig["harness.evict"], sig["harness.n-list"], sig["harness.seed"]))
        self.assertEqual(len(seen), 8)
        stats = {c["env"]["COLOC_POLICY_STATS_OUT"] for c in r["servers"]}
        self.assertEqual(len(stats), 8, "each run keeps its own policy statistics file")

    def test_labels_and_guards_cross_sudo(self) -> None:
        r = run(
            script_text_at(), "--cells", "default", "--n-list", "48",
            COPACK_EXPERIMENT_ID="E07a", COPACK_HOST_CLASS="aws-vm", COPACK_INSTANCE_TYPE="g6.4xlarge",
            COPACK_GPU_CLASS="L4-24GB", COPACK_PROVENANCE_FAKE="1", COPACK_LEAK_PATTERNS_FILE="extra.txt",
        )
        self.assertEqual(r["rc"], 0, r["stderr"])
        for c in r["harness"]:
            pre = c["argv"][: c["argv"].index("-u")]
            for want in (
                "PYTHONHASHSEED=0", "COPACK_EXPERIMENT_ID=E07a", "COPACK_HOST_CLASS=aws-vm",
                "COPACK_INSTANCE_TYPE=g6.4xlarge", "COPACK_GPU_CLASS=L4-24GB",
                "COPACK_PROVENANCE_FAKE=1", "COPACK_LEAK_PATTERNS_FILE=extra.txt",
            ):
                self.assertIn(want, pre)
            a = c["argv"]
            self.assertEqual(a[a.index("--out-csv") + 1], "results/runs/E07a/messy_real_world_stress.csv")

    def test_access_log_dir_gives_each_run_its_own_file(self) -> None:
        r = run(script_text_at(), "--cells", "default,lru.fcfs.gate.warm", "--n-list", "48",
                "--access-log-dir", "logs")
        self.assertEqual(r["rc"], 0, r["stderr"])
        names = [c["env"]["COPACK_ACCESS_LOG"] for c in r["servers"]]
        self.assertEqual(names, [
            "logs/access_auto_belady.vft.gate.warm_n48_s42.jsonl",
            "logs/access_lru.fcfs.gate.warm_n48_s42.jsonl",
        ])
        real = [c for c in r["harness"] if "--dry-run" not in c["argv"]]
        for c, name in zip(real, names):
            self.assertIn(f"COPACK_ACCESS_LOG={name}", c["argv"])

    def test_bad_cell_name_stops_before_any_server(self) -> None:
        for bad in ("lru.fcfs", "lru.best.gate.warm", "lru.fcfs.gate.random", "LRU.fcfs.gate.warm"):
            r = run(script_text_at(), "--cells", f"default,{bad}")
            with self.subTest(cell=bad):
                self.assertEqual(r["rc"], 2)
                self.assertEqual(r["servers"], [])
                self.assertEqual(r["harness"], [])

    def test_unknown_argument_and_bad_experiment_id(self) -> None:
        r = run(script_text_at(), "--cell", "default")
        self.assertEqual(r["rc"], 2)
        self.assertEqual(r["calls"], [])
        r = run(script_text_at(), "--dry-run", COPACK_EXPERIMENT_ID="../x")
        self.assertEqual(r["rc"], 2)

    def test_default_run_deletes_no_results_file(self) -> None:
        base = run(script_text_at(BASE))
        head = run(script_text_at())
        def removes(r: dict) -> list[list[str]]:
            return [c["argv"] for c in r["calls"] if c["name"] == "sudo" and c["argv"][:1] == ["rm"]
                    and any("messy_real_world_stress.csv" in a for a in c["argv"])]
        self.assertTrue(removes(base), "the base script deletes the old results file")
        self.assertEqual(removes(head), [])
        for c in head["harness"]:
            a = c["argv"]
            self.assertEqual(a[a.index("--out-csv") + 1], "results/runs/DRY/messy_real_world_stress.csv")


if __name__ == "__main__":
    unittest.main()
