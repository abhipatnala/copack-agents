"""Tests for the recompute of the earlier single runs of a live vLLM server, and for the appendix text that prints them."""

from __future__ import annotations

import csv
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from analysis import earlier, earlier_q2

REPO = Path(earlier_q2.__file__).resolve().parent.parent
RESULTS = REPO / "results"
TEXT = REPO / "paper" / "sections" / "earlier-q2.tex"
PICTURE = REPO / "paper" / "figures" / earlier_q2.TIKZ_NAME
# The old files that this part reads, and the one of A2 whose table and plot the subsection holds.
FILES = ("vllm_t4_14b.csv", "vllm_t4_7b.csv", "vllm_stage0b.csv", "vllm_stage0b_14b.csv", "stats_14b_auto.json",
         "stats_14b_hiq.json", "stats_14b_loq.json", "stats_7b_auto.json", "stats_7b_hiq.json", "stats_7b_loq.json")
# The `% src:` lines of the subsection, in its order. A block's lines are what the analysis gives for the block. A line
# of a paragraph stands here byte for byte: the file, and the values that the paragraph repeats from it.
SRC_ORDER = (
    ("block", "A21.14B"), ("block", "A21.7B"), ("block", "A22"),
    ("line", "% src: code:copack_agents/vllm_phase_policy.py :: 25"),
    ("block", "A2"),
    ("line", "% src: results/vllm_stage0b_14b.csv :: 2.0; 0.79; 0.87; 6.0; 2.60; 2.85; 4032"),
    ("block", "A23"),
)


def recompute(results: Path) -> earlier.Earlier:
    """This part, and the reload probes of A2, whose table the subsection holds."""
    out = earlier_q2.recompute(results)
    earlier.reload_sweep(results, out)
    return out


def src_lines_of(out: earlier.Earlier) -> list[str]:
    lines: list[str] = []
    for kind, what in SRC_ORDER:
        lines += earlier_q2.src_lines(out, what) if kind == "block" else [what]
    return lines


def copy_of_the_files(folder: Path) -> Path:
    for name in FILES:
        shutil.copy(RESULTS / name, folder / name)
    return folder


def change(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (path.name, old)
    path.write_text(text.replace(old, new), encoding="utf-8")


class TestTheTextAgainstTheOldFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.out = recompute(RESULTS)
        cls.by_id = {n["id"]: n for n in cls.out.numbers}
        cls.text = TEXT.read_text(encoding="utf-8").splitlines()

    def test_the_src_lines_of_the_text_are_the_lines_of_the_analysis(self) -> None:
        self.assertEqual([line for line in self.text if line.startswith("% src:")], src_lines_of(self.out))
        # A paragraph's line repeats values that a table of its file prints.
        for kind, what in SRC_ORDER:
            if kind == "line" and what.startswith("% src: results/"):
                file, values = what[len("% src: results/"):].split(" :: ")
                self.assertEqual([v for v in values.split("; ") if v not in self.out.printed(file)], [], file)
        # The line that names code: the policy's interval of writes of its counters.
        policy = (REPO / "copack_agents" / "vllm_phase_policy.py").read_text(encoding="utf-8")
        self.assertEqual(policy.count("if self._stats_out and (self._evict_calls % 25 == 0):"), 1)

    def test_the_rows_of_the_tables_are_the_rows_of_the_analysis(self) -> None:
        rows = [line for line in self.text if line.endswith("\\\\") and not line.startswith("\\multicolumn")]
        heads = 6  # two header rows for each of the three tables
        self.assertEqual(len(rows), heads + 10 + 7 + 6)
        for block in ("A21.14B", "A21.7B", "A22", "A2"):
            for row in self.out.rows[block]:
                self.assertEqual(self.text.count(row), 1, row)
        self.assertEqual(self.out.rows["A23"], [])  # the second probe has no row in a table

    def test_values_with_their_fields(self) -> None:
        def printed(ident: str) -> str:
            return self.by_id[ident]["printed"]

        # The sweep: a time to first token is the file's milliseconds over 1,000, and the other fields are the file's own.
        tag = "A21.14B.auto_belady_aged_pri"
        self.assertEqual((printed(f"{tag}.makespan_s"), printed(f"{tag}.ttft_p50_s"), printed(f"{tag}.nvme_read_gb")),
                         ("413.21", "6.95", "145.45"))
        self.assertEqual(self.by_id[f"{tag}.ttft_p50_s"]["where"], "line 6 (auto_belady_aged_pri) ttft_p50_ms / 1000")
        self.assertEqual(self.by_id[f"{tag}.ttft_p50_s"]["raw"], "6954.1")
        # The scheduler of a row is the file's field, and the row's name says the same.
        self.assertEqual(self.by_id["A21.14B.lru_fcfs.scheduler"]["raw"], "False: arrival order")
        self.assertEqual(self.by_id["A21.7B.auto_belady_aged_pri.scheduler"]["raw"], "True: deadline key")
        self.assertEqual([r.split(" & ")[1] for r in self.out.rows["A21.14B"]], ["arrival order"] + ["deadline key"] * 4)
        self.assertEqual([r.split(" & ")[1] for r in self.out.rows["A21.7B"]], ["arrival order"] * 4 + ["deadline key"])
        # The counters: 3,646 + 268 + 118 + 22 + 0 = 4,054 evictions in the file of the 14B model's first mode.
        tag = "A22.14B.auto"
        self.assertEqual([printed(f"{tag}.{k}") for k in ("evictions", "thinking", "acting", "idle", "shared", "unknown")],
                         ["4,054", "3,646", "268", "118", "22", "0"])
        self.assertEqual(self.by_id[f"{tag}.thinking_pct"]["printed"], earlier.NOT_PRINTED)  # no share is printed
        # The second probe: no row read from NVMe.
        self.assertEqual((printed("A23.read_mib"), self.by_id["A23.read_mib"]["raw"]), ("0", "0.0 in 4 rows"))
        # Every new id is of this part's groups, and no printed value sets two rows against each other.
        new = [n for n in earlier_q2.recompute(RESULTS).numbers]
        self.assertEqual({n["id"].split(".")[0] for n in new}, {"A21", "A22", "A23"})
        self.assertEqual(sum(1 for n in new if n["printed"] != earlier.NOT_PRINTED), 123)
        self.assertEqual([n["id"] for n in new if n["printed"] != earlier.NOT_PRINTED and " / " in n["where"]
                          and not n["where"].endswith("_ms / 1000")], [])

    def test_the_tracked_picture_is_the_picture_of_the_analysis(self) -> None:
        picture = earlier_q2.reload_tikz(RESULTS)
        self.assertEqual(PICTURE.read_bytes(), picture.encode("utf-8"))
        self.assertIn("\\reloadseries{2}{2.0}{reload}{a}{8.192/2.1769,16.384/13.4646,24.576/19.9623}", picture)
        code = [line for line in picture.splitlines() if not line.startswith("%")]
        self.assertEqual(sum(line.startswith("\\reloadseries{") for line in code), 4)  # one line for each series
        self.assertEqual([line for line in code if "\\input" in line], [])  # the picture reads no other file
        # The text reads the picture on one line with other words, so the source check does not read its values.
        # The % sign after it takes the line's end away: with it, the picture's line would end in two spaces.
        self.assertEqual(self.text.count("\\centering\\input{figures/earlier-reload.tikz}%"), 1)

    def test_the_files_of_the_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as said:
            self.assertEqual(earlier_q2.main(["--results", str(RESULTS), "--out", tmp]), 0)
            tex = (Path(tmp) / "earlier_q2_rows.tex").read_text(encoding="utf-8")
            picture = (Path(tmp) / earlier_q2.TIKZ_NAME).read_bytes()
            with (Path(tmp) / "numbers_earlier_q2.csv").open(newline="", encoding="utf-8") as fh:
                lines = list(csv.DictReader(fh))
        self.assertIn("123 printed numbers and 70 for context", said.getvalue())
        self.assertEqual(len(lines), 193)
        self.assertEqual(picture, PICTURE.read_bytes())
        self.assertEqual(tex, earlier_q2.render_tex(earlier_q2.recompute(RESULTS)))  # the same files, the same text
        self.assertEqual(len([line for line in tex.splitlines() if line.startswith("% src: results/")]), 2 + 6 + 1)


class TestOnChangedFiles(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.folder = copy_of_the_files(Path(self._tmp.name))
        self.text = [line for line in TEXT.read_text(encoding="utf-8").splitlines() if line.startswith("% src:")]

    def test_a_copy_of_the_files_gives_the_text(self) -> None:
        self.assertEqual(src_lines_of(recompute(self.folder)), self.text)
        self.assertEqual(earlier_q2.reload_tikz(self.folder).encode("utf-8"), PICTURE.read_bytes())

    def test_a_changed_value_is_not_the_text(self) -> None:
        cases = (("vllm_t4_14b.csv", "lru_fcfs,False,512.27", "lru_fcfs,False,512.37"),  # a makespan
                 ("vllm_t4_7b.csv", "119.58,1905.7", "119.58,1915.7"),  # a time to first token
                 ("stats_7b_loq.json", '"evicted_shared": 2', '"evicted_shared": 3'),  # a count, with its sum below
                 ("vllm_stage0b_14b.csv", "16384,10626.9", "16384,10676.9"))  # a cold time of a probe
        for name, old, new in cases:
            with self.subTest(name):
                folder = copy_of_the_files(Path(tempfile.mkdtemp(dir=self.folder)))
                change(folder / name, old, new)
                if name == "stats_7b_loq.json":
                    change(folder / name, '"evictions": 2251', '"evictions": 2252')
                if name == "vllm_stage0b_14b.csv":  # the file's own ratio column goes with its times
                    change(folder / name, "4092.2,2.6,", "4092.2,2.61,")
                self.assertNotEqual(src_lines_of(recompute(folder)), self.text)
        # A reload time alone is in the picture and in the table of A2.
        change(self.folder / "vllm_stage0b_14b.csv", "6010.5,2.85", "6020.5,2.85")
        self.assertNotEqual(earlier_q2.reload_tikz(self.folder).encode("utf-8"), PICTURE.read_bytes())

    def test_a_file_that_the_sweep_did_not_write_stops_the_command(self) -> None:
        def stops(name: str, old: str, new: str, said: str) -> None:
            folder = copy_of_the_files(Path(tempfile.mkdtemp(dir=self.folder)))
            change(folder / name, old, new)
            with self.assertRaises(earlier.EarlierError) as e:
                recompute(folder)
            self.assertIn(said, str(e.exception))

        # A row whose name says arrival order and whose field says priority.
        stops("vllm_t4_14b.csv", "lru_fcfs,False", "lru_fcfs,True",
              "line 2 (lru_fcfs): the row's name and its field priority (True) do not name one scheduler")
        # A row of another eviction order, a second row of one order, and a row less.
        stops("vllm_t4_7b.csv", "arc_fcfs,False", "fifo_fcfs,False", "line 3 (fifo_fcfs): the sweep has one row for each of lru, arc")
        stops("vllm_t4_7b.csv", "arc_fcfs,False", "lru_fcfs,False", "line 3 (lru_fcfs): the sweep has one row for each of lru, arc")
        stops("vllm_t4_14b.csv", "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ,auto_belady_aged_pri,True,413.21,6954.1,115180.2,34617.5,"
              "130824.1,183590.8,145.45,32.36\n", "", "has rows for lru, arc, high_q, low_q only")
        # Another column, another model, another mode, counts that do not add up, and a key more.
        stops("vllm_t4_14b.csv", "makespan_s,ttft_p50_ms", "makespan_s,ttft_p50_s", "does not have rows with the columns model, policy")
        stops("vllm_t4_7b.csv", "Qwen/Qwen2.5-Coder-7B-Instruct,lru_fcfs", "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ,lru_fcfs",
              "is not the 7B model")
        stops("stats_14b_hiq.json", '"mode": "high_queue"', '"mode": "low_queue"',
              "results/stats_14b_hiq.json: the mode is low_queue, and the file's name stands for high_queue")
        stops("stats_14b_auto.json", '"evicted_idle": 118', '"evicted_idle": 119',
              "results/stats_14b_auto.json: the counts by phase add up to 4055, and evictions is 4054")
        stops("stats_7b_auto.json", '"phase_reloads": 78', '"phase_reloads": 78, "evicted_closed": 0', "does not have the keys mode")
        # A row of the second probe that read from NVMe, and a row less.
        stops("vllm_stage0b.csv", "32.84,0.0", "32.84,96.0",
              "line 4 (2.0G, ctx_tokens 16384): nvme_read_mb is 96.0, and the text says that no row read from NVMe")
        stops("vllm_stage0b.csv", "Qwen/Qwen2.5-Coder-7B-Instruct,2.0G,4096,1065.2,100.9,91.6,11.63,0.0\n", "",
              "results/vllm_stage0b.csv has 3 rows, and the text speaks of 4")

    def test_the_picture_needs_two_buffer_sizes_and_the_command_stops_with_code_two(self) -> None:
        folder = copy_of_the_files(Path(tempfile.mkdtemp(dir=self.folder)))
        change(folder / "vllm_stage0b_14b.csv", "6.0G_fixed,24576", "6.0G_fixed,32768")
        with self.assertRaises(earlier.EarlierError) as e:
            earlier_q2.reload_tikz(folder)
        self.assertIn("the plot needs two buffer sizes with the same prompt lengths", str(e.exception))
        (self.folder / "stats_7b_hiq.json").write_text(json.dumps({"mode": "high_queue"}), encoding="utf-8")
        with redirect_stderr(io.StringIO()) as err:
            code = earlier_q2.main(["--results", str(self.folder), "--out", str(self.folder / "out")])
        self.assertEqual((code, (self.folder / "out").exists()), (2, False))
        self.assertIn("STOPPED: results/stats_7b_hiq.json does not have the keys mode, inserts", err.getvalue())
        # No old file at all: the command stops with code 2 and writes nothing.
        with redirect_stderr(io.StringIO()) as err:
            code = earlier_q2.main(["--results", str(self.folder / "none"), "--out", str(self.folder / "out")])
        self.assertEqual((code, (self.folder / "out").exists()), (2, False))
        self.assertIn("STOPPED: results/vllm_t4_14b.csv is not there", err.getvalue())


if __name__ == "__main__":
    unittest.main()
