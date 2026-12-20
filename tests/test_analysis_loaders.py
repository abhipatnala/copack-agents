"""Tests for the loaders: old result files, new contract rows and the two side files."""

from __future__ import annotations

import gzip
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from analysis import loaders, schema, synth

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
DATA = REPO / "analysis" / "testdata"


class TestOldResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.old = loaders.load_old(RESULTS)  # a missing file raises, so the tests fail

    def test_row_ids_are_csv_line_numbers(self) -> None:
        self.assertEqual(self.old.ds["dc"].src("V2_uffd_noswap"), "results/density_c_1024.csv:51")
        mx = self.old.ds["mx"]
        self.assertEqual(mx.src(("delta_lru_fcfs", 48), ("coloc_v24", 48)),
                         "results/messy_real_world_stress.csv:3,5")
        self.assertEqual(self.old.ds["st_14b_auto"].src("all"), "results/stats_14b_auto.json")
        self.assertEqual(self.old.ds["fc"].src(("uffd", True)), "results/fc_micro_v2.json:integrity.2")

    def test_values(self) -> None:
        self.assertEqual(self.old.get("dc", "V2_uffd_noswap", "n_ok"), 1024)
        self.assertEqual(self.old.get("mx", ("coloc_v24", 48), "makespan_s"), 493.42)
        self.assertEqual(len(self.old.series["dc"]), 54)

    def test_last_csv_row_of_a_mode_equals_its_summary_row(self) -> None:
        # The audit read the summary files. The macros read the CSV rows. Both must agree.
        differ = []
        for name in ("dc", "dcs", "dp", "dps"):
            for mode, summary in self.old.ds[name + "_sum"].rows.items():
                last = self.old.ds[name].rows[mode]
                for col, value in last.items():
                    a, b = loaders.number(value), loaders.number(summary[col])
                    if (a, b) != (None, None) and a != b or (a is None and str(value) != str(summary[col])):
                        differ.append((name, mode, col, value, summary[col]))
        self.assertEqual(differ, [])

    def test_missing_old_file_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(RESULTS, Path(d) / "results", ignore=shutil.ignore_patterns("vllm_t4_7b.csv", "archive"))
            with self.assertRaises(FileNotFoundError) as cm:
                loaders.load_old(Path(d) / "results")
            self.assertIn("results/vllm_t4_7b.csv", str(cm.exception))


def rows_for(evict: str, sched: str, seeds, base: float, **common) -> list[dict[str, object]]:
    return [synth.make_row({"makespan_s": base + i, "errors": 0, "first_error": ""}, evict=evict, sched=sched,
                           seed=s, **common) for i, s in enumerate(seeds)]


class TestNewRows(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.results = Path(self.tmp.name) / "results"
        self.addCleanup(self.tmp.cleanup)

    def test_no_runs_folder_means_no_rows(self) -> None:
        self.results.mkdir()
        self.assertEqual(loaders.load_new(self.results).cells, {})

    def test_rows_group_into_cells_by_seed(self) -> None:
        rows = rows_for("lru", "fcfs", range(42, 47), 500.0) + rows_for("auto_belady", "vft", range(42, 47), 450.0)
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        new = loaders.load_new(self.results)
        self.assertEqual(new.experiments(), ["E03"])
        cells = new.of("E03")
        self.assertEqual(len(cells), 2)
        self.assertEqual({c.factor("evict") for c in cells}, {"lru", "auto_belady"})
        ab = next(c for c in cells if c.factor("evict") == "auto_belady")
        self.assertEqual({k[1]: v for k, v in ab.values("makespan_s").items()},
                         {42: 450.0, 43: 451.0, 44: 452.0, 45: 453.0, 46: 454.0})
        self.assertEqual(ab.metrics(), ["errors", "makespan_s"])  # first_error holds no number
        self.assertTrue(ab.src(self.results).startswith("results/runs/E03/messy.csv:messy-"))
        self.assertEqual(ab.src(self.results).count(","), 4)

    def test_dry_and_test_host_rows_are_dropped(self) -> None:
        dry = rows_for("lru", "fcfs", [42], 1.0, experiment_id="DRY")
        fake = rows_for("lru", "fcfs", [43], 1.0, host_class="test", instance_type="test.none",
                        kernel="0.0.0-test", gpu_class="none")
        real = rows_for("lru", "fcfs", [44], 1.0)
        synth.write_csv(self.results / "runs" / "DRY" / "messy.csv", dry)
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", fake + real)
        new = loaders.load_new(self.results)
        self.assertEqual(new.dropped, {"DRY row": 1, "host_class is test": 1})
        self.assertEqual([sorted(k[1] for k in c.runs) for c in new.of("E03")], [[44]])

    def test_two_rows_with_the_same_key_are_an_error(self) -> None:
        a = rows_for("lru", "fcfs", [42], 500.0)
        b = rows_for("lru", "fcfs", [42], 501.0)  # same cell and seed, another run
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", a + b)
        with self.assertRaises(loaders.DuplicateRowError) as cm:
            loaders.load_new(self.results)
        self.assertIn(str(a[0]["run_id"]), str(cm.exception))
        self.assertIn(str(b[0]["run_id"]), str(cm.exception))

    def test_same_key_in_two_files_is_an_error(self) -> None:
        synth.write_csv(self.results / "runs" / "E03" / "a.csv", rows_for("lru", "fcfs", [42], 500.0))
        synth.write_jsonl(self.results / "runs" / "E03" / "b.jsonl", rows_for("lru", "fcfs", [42], 501.0))
        with self.assertRaises(loaders.DuplicateRowError):
            loaders.load_new(self.results)

    def test_missing_cell_value_is_left_out(self) -> None:
        rows = rows_for("lru", "fcfs", [42, 43, 44], 500.0)
        rows[1]["makespan_s"] = ""
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        cell = loaders.load_new(self.results).of("E03")[0]
        self.assertEqual({k[1]: v for k, v in cell.values("makespan_s").items()}, {42: 500.0, 44: 502.0})

    def test_unknown_column_is_noted_or_refused(self) -> None:
        rows = rows_for("lru", "fcfs", [42], 500.0)
        rows[0]["brand_new_metric"] = 7
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        new = loaders.load_new(self.results)
        self.assertEqual(len(new.notes), 1)
        self.assertIn("unknown column(s) brand_new_metric", new.notes[0])
        with self.assertRaises(schema.RowError):
            loaders.load_new(self.results, strict_columns=True)

    def test_row_in_the_wrong_experiment_folder_is_refused(self) -> None:
        synth.write_csv(self.results / "runs" / "E04" / "messy.csv", rows_for("lru", "fcfs", [42], 500.0))
        with self.assertRaises(schema.RowError):
            loaders.load_new(self.results)

    def test_nuisance_keys_and_seed_do_not_split_a_cell(self) -> None:
        a = rows_for("lru", "fcfs", [42], 1.0, cell_extra="access_log=a.jsonl;cpu_kv_gb=3.0")
        b = rows_for("lru", "fcfs", [43], 1.0, cell_extra="access_log=b.jsonl;cpu_kv_gb=3.0")
        c = rows_for("lru", "fcfs", [44], 1.0, cell_extra="cpu_kv_gb=6.0")
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", a + b + c)
        cells = loaders.load_new(self.results).of("E03")
        self.assertEqual(sorted(sorted(k[1] for k in c.runs) for c in cells), [[42, 43], [44]])
        self.assertEqual(loaders.workload_family("copilot-n48-s42-v2"), "copilot-n48-v2")


class TestSideFiles(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_commands(self) -> None:
        p = self.dir / "commands.csv"
        p.write_text("schema,run_id,agent_id,turn,step,tool,wall_ms\n"
                     "copack-commands/1,messy-0000000000000001,a1,0,0,analyze,812.5\n"
                     "copack-commands/1,messy-0000000000000001,a1,0,1,patch_and_test,90\n", encoding="utf-8")
        rows = loaders.read_commands(p)
        self.assertEqual(rows[1], {"schema": "copack-commands/1", "run_id": "messy-0000000000000001",
                                   "agent_id": "a1", "turn": 0, "step": 1, "tool": "patch_and_test",
                                   "wall_ms": 90.0})

    def test_commands_bad_files(self) -> None:
        p = self.dir / "commands.csv"
        p.write_text("run_id,agent_id,turn,tool\nr,a,0,x\n", encoding="utf-8")
        with self.assertRaises(schema.RowError):  # no step column
            loaders.read_commands(p)
        s = "copack-commands/1"
        p.write_text(f"schema,run_id,agent_id,turn,step\n{s},r,a,0,0\n{s},r,a,0,0\n", encoding="utf-8")
        with self.assertRaises(schema.RowError) as cm:  # the key twice
            loaders.read_commands(p)
        self.assertIn("twice", str(cm.exception))
        p.write_text(f"schema,run_id,agent_id,turn,step,cwd\n{s},r,a,0,0,/home/someone/repo\n", encoding="utf-8")
        with self.assertRaises(schema.RowError) as cm:  # a leak
            loaders.read_commands(p)
        self.assertIn("leak pattern", str(cm.exception))

    def test_density_samples_plain_and_gzip(self) -> None:
        lines = [json.dumps({"t": "2026-12-18T23:20:51.085Z", "procs": n, "memory_current": 1000 * n,
                             "stat": {"kernel": 3 * 2**20 * n, "pagetables": 2**20 * n}}) for n in (64, 128)]
        plain = self.dir / "density-samples.jsonl"
        plain.write_text("\n".join(lines) + "\n", encoding="utf-8")
        packed = self.dir / "samples.jsonl.gz"
        with gzip.open(packed, "wt", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        with self.assertRaises(schema.RowError):  # no run_id in the file and none given
            loaders.read_density_samples(plain)
        for path in (plain, packed):
            samples = loaders.read_density_samples(path, run_id="density-00000000000000aa")
            self.assertEqual([s["procs"] for s in samples], [64, 128])
            self.assertEqual(samples[0]["run_id"], "density-00000000000000aa")
            self.assertEqual(samples[1]["stat"]["kernel"], 3 * 2**20 * 128)

    def test_density_sample_without_stat_is_refused(self) -> None:
        p = self.dir / "density-samples.jsonl"
        p.write_text(json.dumps({"run_id": "r", "procs": 1}) + "\n", encoding="utf-8")
        with self.assertRaises(schema.RowError):
            loaders.read_density_samples(p)

    def test_commands_example_of_the_fleet_line(self) -> None:
        rows = loaders.read_commands(DATA / "commands-example.csv")
        self.assertEqual(len(rows), 9)
        first = rows[0]
        self.assertEqual((first["schema"], first["agent_id"], first["turn"], first["step"], first["op"], first["ok"]),
                         ("copack-commands/1", "a000", 1, 0, "ANALYZE", 1))
        self.assertEqual(rows[1]["cmd_ms"], 500.0)
        self.assertEqual(rows[1]["error"], "")

    def test_commands_with_another_schema_is_refused(self) -> None:
        text = (DATA / "commands-example.csv").read_text(encoding="utf-8").replace("copack-commands/1", "x/2", 1)
        p = self.dir / "commands.csv"
        p.write_text(text, encoding="utf-8")
        with self.assertRaises(schema.RowError):
            loaders.read_commands(p)

    def test_density_samples_example_of_the_memory_line(self) -> None:
        samples = loaders.read_density_samples(DATA / "density-samples-example.jsonl")
        self.assertEqual(len(samples), 4)
        self.assertEqual({s["run_id"] for s in samples}, {"density-792c8a7041244ee0"})
        self.assertEqual([s["seq"] for s in samples], [0, 1, 2, 3])
        self.assertIsInstance(samples[0]["stat"]["kernel"], int)

    def test_per_vm_slope(self) -> None:
        samples = [{"run_id": "r", "status": "ok", "live_vms": n, "stat": {"kernel": 1000 + 3 * 2**20 * n}}
                   for n in (8, 16, 32, 64)]
        samples.append({"run_id": "r", "status": "after_cleanup", "live_vms": 0, "stat": {"kernel": 5}})
        samples.append({"run_id": "r", "status": "ok", "live_vms": 128, "stat": {"kernel": None}})
        b, used = loaders.per_vm_slope(samples)
        self.assertEqual(used, 4)
        self.assertAlmostEqual(b, 3 * 2**20)
        pilot = [{"run_id": "r", "procs": n, "stat": {"kernel": 2 * n}} for n in (1, 2, 3)]  # no status, no live_vms
        self.assertEqual(loaders.per_vm_slope(pilot), (2.0, 3))
        with self.assertRaises(ValueError):
            loaders.per_vm_slope(samples + [{"run_id": "other", "procs": 1, "stat": {"kernel": 1}}])

    def test_density_sample_with_a_null_stat_and_a_nested_leak(self) -> None:
        p = self.dir / "density-samples.jsonl"
        p.write_text(json.dumps({"run_id": "r", "stat": {"kernel": None}}) + "\n", encoding="utf-8")
        self.assertIsNone(loaders.read_density_samples(p)[0]["stat"]["kernel"])
        p.write_text(json.dumps({"run_id": "r", "stat": {}, "host": {"name": "/home/someone"}}) + "\n",
                     encoding="utf-8")
        with self.assertRaises(schema.RowError):
            loaders.read_density_samples(p)

    def test_side_files_are_not_results_rows(self) -> None:
        results = self.dir / "results"
        synth.write_csv(results / "runs" / "E03" / "messy.csv", rows_for("lru", "fcfs", [42], 500.0))
        (results / "runs" / "E03" / "commands.csv").write_text("run_id,agent_id,turn,step\nr,a,0,0\n",
                                                               encoding="utf-8")
        self.assertEqual(len(loaders.load_new(results).cells), 1)


if __name__ == "__main__":
    unittest.main()
