"""Tests for smaller rules of the build: the text of a figure, rows and files, side files, and column names."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import figures, loaders, macros, naming, new_numbers, schema, synth

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_analysis_macros import CONFIG, fleet_rows  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
PLAN_NAMES = {"E03": "E-MEM-3"}


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.results = self.root / "results"
        self.config_path = self.root / "contrasts.json"
        self.cfg = json.loads(json.dumps(CONFIG))

    def build_new(self, rows) -> new_numbers.NewResult:
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        synth.write_csv(self.results / "runs" / "E03" / "messy.csv", rows)
        return new_numbers.build_new(loaders.load_new(self.results), new_numbers.load_config(self.config_path),
                                     self.results, resamples=300)


class TestFigureText(Base):
    def test_figure_labels_round_as_the_macros_do(self) -> None:
        self.assertEqual(figures.fmt(345.45, 1), "345.5")  # Python's format gives 345.4
        for x, d in ((345.45, 1), (2.675, 2), (0.05, 1), (999.95, 1), (1024.0, 0), (-0.04, 1)):
            self.assertEqual(figures.fmt(x, d), naming.fmt_value(x, d))

    def all_canvases(self):
        old = loaders.load_old(RESULTS)
        yield "fig1", figures.fig1_architecture()
        for fn in (figures.fig2_density, figures.fig3_vllm, figures.fig4_scaling, figures.fig5_fleet):
            for single in (False, True):
                yield f"{fn.__name__} single={single}", fn(old, single=single)
        res = self.build_new(fleet_rows())
        for single in (False, True):
            yield f"contrasts single={single}", figures.fig_contrasts(res.contrasts, single=single,
                                                                       plan_names=PLAN_NAMES)
            yield f"cells single={single}", figures.fig_cells("E03", res.cells, single=single)

    def test_every_text_box_lies_inside_the_page(self) -> None:
        seen = 0
        for name, canvas in self.all_canvases():
            self.assertEqual(canvas.texts_outside_the_page(), [], name)
            self.assertGreater(len(canvas.text_boxes), 5, name)
            seen += 1
        self.assertEqual(seen, 13)

    def test_contrast_labels_are_short_and_come_from_the_config(self) -> None:
        res = self.build_new(fleet_rows())
        self.assertIn("AbVft N=48 makespan_s", [c.label for c in res.contrasts])
        self.cfg["contrasts"][0]["label"] = "CoPack"
        self.cfg["experiments"]["E03"]["metrics"]["makespan_s"]["label"] = "makespan"
        res = self.build_new(fleet_rows())
        self.assertIn("CoPack N=48 makespan", [c.label for c in res.contrasts])
        canvas = figures.fig_contrasts(res.contrasts, single=True, plan_names=PLAN_NAMES)
        texts = [t for *_, t in canvas.text_boxes]
        self.assertIn("CoPack N=48 makespan (n=5)", texts)
        self.assertIn("E03 (E-MEM-3)", texts)

    def test_label_that_cannot_fit_is_an_error(self) -> None:
        self.cfg["contrasts"][0]["label"] = "the combined scheduler bundle with every switch on, against the control"
        res = self.build_new(fleet_rows())
        with self.assertRaises(ValueError) as cm:
            figures.fig_contrasts(res.contrasts, single=True)
        self.assertIn("shorter label", str(cm.exception))


class TestRowsAndFiles(Base):
    def test_empty_results_file_is_an_error_for_a_planned_experiment(self) -> None:
        header = ",".join(schema.COMMON_NAMES) + ",makespan_s\n"
        for name, text in (("empty.jsonl", ""), ("header.csv", header)):
            folder = self.results / "runs" / "E03"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text, encoding="utf-8")
            with self.assertRaises(schema.RowError) as cm:
                loaders.load_new(self.results)
            self.assertIn("holds no row", str(cm.exception))
            (folder / name).unlink()

    def test_empty_results_file_is_a_note_for_dry(self) -> None:
        folder = self.results / "runs" / "DRY"
        folder.mkdir(parents=True)
        (folder / "empty.jsonl").write_text("", encoding="utf-8")
        self.assertEqual(loaders.load_new(self.results).notes, ["results/runs/DRY/empty.jsonl: the results file holds no row"])

    def test_hash_seed_random(self) -> None:
        planned = synth.make_row({"makespan_s": 1.0}, hash_seed="random")
        self.assertTrue(any("hash_seed=random in a planned experiment" in p for p in schema.check_row(planned)))
        dry = synth.make_row({"makespan_s": 1.0}, hash_seed="random", experiment_id="DRY")
        self.assertEqual(schema.check_row(dry), [])
        synth.write_csv(self.results / "runs" / "DRY" / "messy.csv", [dry])
        new = loaders.load_new(self.results)
        self.assertEqual(new.dropped, {"DRY row": 1})
        self.assertEqual(new.notes, ["results/runs/DRY/messy.csv: a dropped DRY row has hash_seed=random"])

    def test_start_utc_is_a_date_that_exists(self) -> None:
        for text in ("2026-13-45T99:99:99Z", "2026-02-30T10:00:00Z", "2026-12-18T24:00:00Z"):
            row = synth.make_row({"makespan_s": 1.0}, start_utc=text)
            self.assertTrue(any("not a date and time that exists" in p for p in schema.check_row(row)), text)
        self.assertEqual(schema.check_row(synth.make_row({"makespan_s": 1.0}, start_utc="2028-02-29T23:59:59Z")), [])

    def test_csv_integers_are_written_in_digits(self) -> None:
        for text in ("1_0", " 7", "007", "-3", "+4", "4.0", ""):
            rows = [synth.make_row({"makespan_s": 1.0})]
            synth.write_csv(self.root / "rows.csv", rows)
            lines = (self.root / "rows.csv").read_text(encoding="utf-8").splitlines()
            cells = lines[1].split(",")
            cells[schema.COMMON_NAMES.index("seed")] = text
            (self.root / "rows.csv").write_text(lines[0] + "\n" + ",".join(cells) + "\n", encoding="utf-8")
            with self.assertRaises(schema.RowError) as cm:
                schema.read_rows(self.root / "rows.csv")
            self.assertIn("seed must be an integer written in digits", str(cm.exception), text)

    def jsonl(self, text: str) -> list[dict[str, object]]:
        p = self.root / "rows.jsonl"
        p.write_text(text + "\n", encoding="utf-8")
        return schema.read_rows(p)

    def test_json_number_is_checked_as_the_text_the_file_holds(self) -> None:
        base = json.dumps(synth.make_row({"makespan_s": 1.5}))
        twelve = "1234" + "5678" + "9012"  # 12 digits, made here from parts
        for number in (twelve, "1.23456789012e11", twelve + ".0"):
            with self.assertRaises(schema.RowError) as cm:
                self.jsonl(base[:-1] + f', "owner": {number}' + "}")
            self.assertIn("column owner matches the leak pattern", str(cm.exception), number)
        row = self.jsonl(base[:-1] + ', "read_bytes": 1.5e9, "n": 12}')[0]
        self.assertEqual((row["read_bytes"], row["n"], row["seed"]), (1.5e9, 12, 42))

    def test_json_nan_and_infinity_are_refused(self) -> None:
        base = json.dumps(synth.make_row({"makespan_s": 1.5}))
        for constant in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(schema.RowError):
                self.jsonl(base[:-1] + f', "ttft_p50_ms": {constant}' + "}")

    def test_redacted_token_is_a_value_and_not_a_leak(self) -> None:
        row = synth.make_row({"makespan_s": 1.0, "first_error": "<redacted>", "errors": 1})
        self.assertEqual(schema.check_row(row), [])
        self.assertEqual(schema.leak_matches("RuntimeError: connect to <ip> failed, see <path>"), [])

    def test_readers_take_no_file_from_a_raw_log_folder(self) -> None:
        raw = self.root / "raw" / "runs" / "E03"
        synth.write_csv(raw / "messy.csv", fleet_rows())
        (raw / "commands.csv").write_text("schema,run_id,agent_id,turn,step\ncopack-commands/1,r,a,0,0\n",
                                          encoding="utf-8")
        (raw / "density-samples.jsonl").write_text(json.dumps({"run_id": "r", "stat": {"kernel": 1}}) + "\n",
                                                   encoding="utf-8")
        for call in (lambda: loaders.load_new(self.root / "raw"), lambda: loaders.load_old(self.root / "raw"),
                     lambda: loaders.read_commands(raw / "commands.csv"),
                     lambda: loaders.read_density_samples(raw / "density-samples.jsonl")):
            with self.assertRaises(schema.RowError) as cm:
                call()
            self.assertIn("raw log folder", str(cm.exception))


class TestSideFiles(Base):
    S = "copack-commands/1"

    def commands(self, text: str):
        p = self.root / "commands.csv"
        p.write_text(text, encoding="utf-8")
        return loaders.read_commands(p)

    def test_commands_needs_its_schema_column(self) -> None:
        with self.assertRaises(schema.RowError) as cm:
            self.commands("run_id,agent_id,turn,step\nr,a,0,0\n")
        self.assertIn("missing column(s) schema", str(cm.exception))

    def test_commands_values(self) -> None:
        head = "schema,run_id,agent_id,turn,step,start_s,end_s,ok\n"
        self.assertEqual(len(self.commands(head + f"{self.S},r,a,0,0,1.0,2.5,1\n")), 1)
        for row, text in ((f"{self.S},r,a,0,0,1.0,2.5,2", "ok must be 0 or 1"),
                          (f"{self.S},r,a,0,0,3.0,2.5,1", "end_s is before start_s"),
                          (f"{self.S},r,a,-1,0,1.0,2.5,1", "turn must not be negative")):
            with self.assertRaises(schema.RowError) as cm:
                self.commands(head + row + "\n")
            self.assertIn(text, str(cm.exception))

    def test_commands_with_a_header_only_is_refused(self) -> None:
        with self.assertRaises(schema.RowError) as cm:
            self.commands("schema,run_id,agent_id,turn,step\n")
        self.assertIn("holds no command", str(cm.exception))

    def test_density_samples_with_nan_or_no_sample_are_refused(self) -> None:
        p = self.root / "density-samples.jsonl"
        p.write_text('{"run_id": "r", "live_vms": 1, "stat": {"kernel": NaN}}\n', encoding="utf-8")
        with self.assertRaises(schema.RowError):
            loaders.read_density_samples(p)
        p.write_text("\n", encoding="utf-8")
        with self.assertRaises(schema.RowError):
            loaders.read_density_samples(p)
        packed = self.root / "samples.jsonl.gz"
        with gzip.open(packed, "wt", encoding="utf-8") as f:
            f.write('{"run_id": "r", "live_vms": 1, "stat": {"kernel": 5}}\n')
        self.assertEqual(len(loaders.read_density_samples(packed)), 1)


class TestColumnNames(Base):
    def rows(self, **extra):
        rows = fleet_rows(sizes=(48,))
        for r in rows:
            r.update({k: v + r["seed"] for k, v in extra.items()})
        return rows

    def test_two_columns_that_give_one_name_are_named_in_the_error(self) -> None:
        metrics = self.cfg["experiments"]["E03"]["metrics"]
        metrics["kv_mb"] = {"scale": "linear"}
        metrics["kv_hi_mb"] = {"scale": "linear"}
        with self.assertRaises(macros.MacroError) as cm:
            self.build_new(self.rows(kv_mb=100.0, kv_hi_mb=200.0))
        self.assertIn("the columns kv_mb and kv_hi_mb give the same macro name NumFleetAbVftNFourEightKvHi",
                      str(cm.exception))
        self.assertIn("Rename one column", str(cm.exception))

    def test_column_whose_name_would_end_in_old_is_named_in_the_error(self) -> None:
        self.cfg["experiments"]["E03"]["metrics"]["kv_old"] = {"scale": "linear"}
        with self.assertRaises(macros.MacroError) as cm:
            self.build_new(self.rows(kv_old=3.0))
        self.assertIn("the column kv_old gives a macro name that ends in Old", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
