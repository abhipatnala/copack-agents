"""The offline reference of E-KV-4 over the access logs of one launch.

One command reads the rows of a launch and each call's access log, and
writes one line for each call: the misses and the reuse under the order
that ran, and the same under the offline reference. A call whose log
cannot be replayed gets a line that says why, and no number.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks import kv_reference as ref
from benchmarks import messy_real_world_stress as messy
from copack_agents.access_log import BlockAccessLog
from harness_fleet_stubs import read_csv_rows, run_main

COUNTS = ("refs", "live_hits", "live_misses", "reference_hits", "reference_misses", "gap_blocks", "gap_tokens", "gap_bytes")
CHUNK = 4096

# The small log of the known-answer test: a tier of 2 blocks under LRU.
#   line  event              tier under LRU   the same requests under the reference
#   2     insert A           A                A
#   3     insert B           A B              A B
#   4     insert C           B C  (A leaves)  A C  (B leaves: it is asked for last)
#   6     reload A   miss    C A  (B leaves)  hit
#   8     hit C      hit     A C              hit
#   9     reload B   miss    C B  (A leaves)  miss: B C  (A is not asked for again)
#   11    hit B      hit     C B              hit
#   12    hit C on the GPU tier: no request of the CPU tier
# Under LRU: 4 requests, 2 found, 2 not. The reference: 3 found, 1 not. One
# miss is the least that can be: 3 blocks are asked for and the tier holds 2.
SMALL = (
    ("insert", "A", "cpu"), ("insert", "B", "cpu"), ("insert", "C", "cpu"), ("evict", "A", "cpu"),
    ("reload", "A", "nvme"), ("evict", "B", "cpu"), ("hit", "C", "cpu"),
    ("reload", "B", "nvme"), ("evict", "A", "cpu"), ("hit", "B", "cpu"), ("hit", "C", "gpu"),
)


def main_line(ev: str, block: str, tier: str, nbytes: int, t: float) -> dict:
    return {"t": t, "req": f"r{int(t)}", "agent": "a0", "block": block, "tier": tier, "ev": ev, "bytes": nbytes}


def write_log(path: Path, events=SMALL, *, level: str = "lru_logged", capacity: int = 2, nbytes: int = CHUNK,
              side: tuple = (), side_file: bool = True, append: bool = False) -> Path:
    """An access log written by hand, line by line, with its side file."""
    head = {"t": 0.0, "req": "", "agent": "", "block": "", "tier": "none", "ev": "start", "bytes": 0,
            "schema": "copack-access-log/1", "start_utc": "2026-12-19T09:00:00Z", "source": "vllm",
            "tier_logged": "cpu", "capacity_blocks": capacity, "block_bytes": nbytes}
    lines = [head] + [main_line(ev, block, tier, nbytes, float(i)) for i, (ev, block, tier) in enumerate(events, 1)]
    aux_head = {"t": 0.0, "ev": "start", "after": 1, "schema": "copack-access-aux/1",
                "start_utc": "2026-12-19T09:00:00Z", "source": "vllm", "policy": level,
                "bytes": "fixed" if nbytes else "per_line_0_is_unknown"}
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as f:
        f.write("".join(json.dumps(x) + "\n" for x in lines))
    if side_file:
        with open(str(path) + ".aux.jsonl", mode, encoding="utf-8") as f:
            f.write("".join(json.dumps(x) + "\n" for x in [aux_head, *side]))
    return path


def call_row(n: int, level: str, extra: str) -> dict:
    """The columns of a call's row that the command reads, and one that it does not."""
    return {"run_id": f"run-{n:02d}", "experiment_id": "E11b", "seed": str(n), "evict": level, "sched": "fcfs",
            "fleet_n": "8", "workload_id": "replay-swe-8", "workload_sha": "ab" * 32, "cell_extra": extra,
            "throughput": "1.5"}


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="hf_ref_")
        self.tmp = Path(self._tmp.name)
        self.logs = self.tmp / "raw" / "access"
        self.logs.mkdir(parents=True)
        self.out = self.tmp / "reference" / "kv_reference.csv"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def rows_file(self, rows: list[dict], name: str = "rows.csv", drop: tuple = ()) -> str:
        path = self.tmp / name
        cols = [c for c in rows[0] if c not in drop]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        return str(path)

    def run_ref(self, rows_path: str, *argv: str, logs: Path | None = None) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = ref.main([rows_path, "--access-logs", str(logs or self.logs), "--out", str(self.out), *argv])
        return rc, out.getvalue(), err.getvalue()

    def lines(self, rows: list[dict], *argv: str) -> list[dict]:
        rc, _out, err = self.run_ref(self.rows_file(rows), *argv)
        self.assertEqual(rc, 0, err)
        return read_csv_rows(self.out)


class TestKnownAnswer(Case):
    def test_small_log_written_by_hand(self) -> None:
        write_log(self.logs / "small.jsonl")
        (line,) = self.lines([call_row(1, "lru_logged", "block=3;access_log=small.jsonl")], "--block-tokens", "256")
        self.assertEqual(line["status"], "ok")
        self.assertEqual(line["note"], "")
        self.assertEqual((line["refs"], line["live_hits"], line["live_misses"]), ("4", "2", "2"))
        self.assertEqual((line["reference_hits"], line["reference_misses"]), ("3", "1"))
        self.assertEqual((line["gap_blocks"], line["gap_tokens"], line["gap_bytes"]), ("1", "256", str(CHUNK)))
        self.assertEqual((line["stream"], line["capacity_blocks"], line["block_bytes"]), ("vllm:lru_logged", "2", str(CHUNK)))
        self.assertEqual((line["block"], line["access_log"], line["schema"]), ("3", "small.jsonl", ref.SCHEMA))

    def test_a_gap_with_no_size_stays_empty(self) -> None:
        # No --block-tokens, and a log whose lines give no size: the gap is in blocks only.
        write_log(self.logs / "small.jsonl", nbytes=0)
        (line,) = self.lines([call_row(1, "lru_logged", "access_log=small.jsonl")])
        self.assertEqual((line["status"], line["gap_blocks"]), ("ok", "1"))
        self.assertEqual((line["gap_tokens"], line["gap_bytes"], line["block_bytes"]), ("", "", ""))

    def test_the_side_file_is_read(self) -> None:
        # The side file says that line 6 (reload A) is a store from the GPU tier
        # and no request. Then 3 requests are left: C, B, B. Under LRU the tier is
        # C A after line 6, so B is not found once. The reference lets A go at
        # line 4 and again at line 6, holds B C, and finds all 3.
        side = ({"t": 5.0, "ev": "store", "after": 6, "block": "A"},)
        write_log(self.logs / "small.jsonl", side=side)
        (line,) = self.lines([call_row(1, "lru_logged", "access_log=small.jsonl")])
        self.assertEqual((line["refs"], line["live_hits"], line["live_misses"]), ("3", "2", "1"))
        self.assertEqual((line["reference_hits"], line["reference_misses"], line["gap_blocks"]), ("3", "0", "1"))

    def test_the_log_is_found_at_any_depth(self) -> None:
        write_log(self.logs / "E11b" / "block3" / "small.jsonl")
        (line,) = self.lines([call_row(1, "lru_logged", "access_log=small.jsonl")])
        self.assertEqual((line["status"], line["reference_misses"]), ("ok", "1"))


class TestEveryCallGetsALine(Case):
    def launch(self) -> tuple[list[dict], list[str]]:
        """The rows of one launch and the status that each call must get."""
        logs = self.logs
        write_log(logs / "ok.jsonl")
        write_log(logs / "no_side.jsonl", level="closed_only", side_file=False)
        (logs / "empty.jsonl").write_bytes(b"")
        write_log(logs / "other_level.jsonl", level="idle_share")
        write_log(logs / "two_starts.jsonl", level="ttl_hold")
        write_log(logs / "two_starts.jsonl", level="ttl_hold", append=True)
        write_log(logs / "a" / "twice.jsonl")
        write_log(logs / "b" / "twice.jsonl")
        write_log(logs / "start_only.jsonl", events=(), level="phase_eta_v1")
        write_log(logs / "gpu_only.jsonl", events=(("hit", "A", "gpu"),), level="phase_eta_v1")
        write_log(logs / "mixed.jsonl")
        with open(logs / "mixed.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(main_line("hit", "B", "cpu", CHUNK * 2, 12.0)) + "\n")
        write_log(logs / "broken.jsonl")
        (logs / "broken.jsonl").write_text("this is no JSON line\n", encoding="utf-8")
        write_log(logs / "old_schema.jsonl")
        text = (logs / "old_schema.jsonl").read_text(encoding="utf-8")
        (logs / "old_schema.jsonl").write_text(text.replace("copack-access-log/1", "copack-access-log/0"), encoding="utf-8")
        calls = [
            ("lru_logged", "block=1;access_log=ok.jsonl", "ok"),
            ("lru", "block=1", "stock_level"),
            ("arc", "block=1", "stock_level"),
            ("none", "block=1", "no_kv_tier"),
            ("closed_only", "block=1;access_log=no_side.jsonl", "no_side_file"),
            ("phase_eta_v1", "block=1;access_log=empty.jsonl", "empty_log"),
            ("phase_eta_v1", "block=1;access_log=gone.jsonl", "log_not_found"),
            ("phase_eta_v1", "block=1", "no_access_log_in_row"),
            ("ttl_hold", "block=1;access_log=other_level.jsonl", "level_differs"),
            ("ttl_hold", "block=1;access_log=two_starts.jsonl", "several_segments"),
            ("lru_logged", "block=1;access_log=twice.jsonl", "log_found_twice"),
            ("phase_eta_v1", "block=1;access_log=start_only.jsonl", "no_operation"),
            ("phase_eta_v1", "block=1;access_log=gpu_only.jsonl", "no_operation"),
            ("lru_logged", "block=1;access_log=mixed.jsonl", "mixed_block_sizes"),
            ("lru_logged", "block=1;access_log=broken.jsonl", "unreadable_log"),
            ("lru_logged", "block=1;access_log=old_schema.jsonl", "unreadable_log"),
        ]
        rows = [call_row(n, level, extra) for n, (level, extra, _status) in enumerate(calls, 1)]
        return rows, [status for _level, _extra, status in calls]

    def test_one_line_for_each_call_and_never_a_made_up_number(self) -> None:
        rows, want = self.launch()
        rc, out, err = self.run_ref(self.rows_file(rows), "--block-tokens", "256")
        self.assertEqual(rc, 0, err)
        lines = read_csv_rows(self.out)
        self.assertEqual([x["status"] for x in lines], want)
        # Every status that the command can give is in this launch.
        self.assertEqual(set(want), set(ref.STATUSES))
        for row, line in zip(rows, lines):
            # The call's identity is the row's, value by value.
            self.assertEqual({k: line[k] for k in ref.IDENTITY}, {k: row[k] for k in ref.IDENTITY})
            if line["status"] == "ok":
                continue
            self.assertTrue(line["note"], line["status"])
            # No count where the log could not be replayed. A log with no request says 0 requests and no more.
            counts = {c: line[c] for c in COUNTS}
            refs = "0" if line["status"] == "no_operation" else ""
            self.assertEqual(counts, {**dict.fromkeys(COUNTS, ""), "refs": refs}, line["status"])
        summary = json.loads(out)
        self.assertEqual((summary["calls"], summary["out"]), (len(rows), "kv_reference.csv"))
        self.assertEqual(summary["status"], {s: want.count(s) for s in sorted(set(want))})

    def test_the_file_has_the_named_columns_and_no_path(self) -> None:
        rows, _want = self.launch()
        self.assertEqual(self.run_ref(self.rows_file(rows))[0], 0)
        with open(self.out, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        self.assertEqual(tuple(header), ref.COLUMNS)
        text = self.out.read_text(encoding="utf-8")
        self.assertNotIn(str(self.tmp), text)
        self.assertNotIn(self.tmp.name, text)
        # Nothing else is left next to the file.
        self.assertEqual([p.name for p in self.out.parent.iterdir()], ["kv_reference.csv"])

    def test_two_results_files_and_two_folders(self) -> None:
        write_log(self.logs / "one.jsonl")
        other = self.tmp / "raw2"
        write_log(other / "two.jsonl", level="closed_only")
        a = self.rows_file([call_row(1, "lru_logged", "access_log=one.jsonl")], "a.csv")
        b = self.rows_file([call_row(2, "closed_only", "access_log=two.jsonl")], "b.csv")
        with contextlib.redirect_stdout(io.StringIO()):
            rc = ref.main([a, b, "--access-logs", str(self.logs), "--access-logs", str(other), "--out", str(self.out)])
        self.assertEqual(rc, 0)
        self.assertEqual([(x["run_id"], x["status"]) for x in read_csv_rows(self.out)], [("run-01", "ok"), ("run-02", "ok")])


class TestNothingIsWrittenOnAnError(Case):
    def refused(self, rows_path: str, *argv: str, logs: Path | None = None) -> str:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.out.write_text("the file of an earlier call\n", encoding="utf-8")
        rc, out, err = self.run_ref(rows_path, *argv, logs=logs)
        self.assertEqual((rc, out), (2, ""))
        self.assertIn("nothing was written", err)
        self.assertEqual(self.out.read_text(encoding="utf-8"), "the file of an earlier call\n")
        self.assertEqual([p.name for p in self.out.parent.iterdir()], ["kv_reference.csv"])
        return err

    def test_a_file_that_is_no_results_file(self) -> None:
        rows = [call_row(1, "lru", "block=1")]
        self.assertIn("no column cell_extra", self.refused(self.rows_file(rows, drop=("cell_extra",))))
        self.assertIn("no column evict, workload_sha", self.refused(self.rows_file(rows, drop=("evict", "workload_sha"))))

    def test_no_row_and_no_folder(self) -> None:
        rows = [call_row(1, "lru", "block=1")]
        Path(self.rows_file(rows, "head.csv")).write_text(",".join(rows[0]) + "\n", encoding="utf-8")
        self.assertIn("hold no row", self.refused(str(self.tmp / "head.csv")))
        self.assertIn("is not a folder", self.refused(self.rows_file(rows), logs=self.tmp / "not_there"))
        # The message names no folder of this host.
        self.assertNotIn(self.tmp.name, self.refused(str(self.tmp / "not_there.csv")))

    def test_a_value_that_the_leak_rule_refuses(self) -> None:
        rows = [call_row(1, "lru", "block=1"), call_row(2, "lru", "block=1\x07")]
        self.assertIn("control character", self.refused(self.rows_file(rows)))

    def test_block_tokens_must_be_a_count(self) -> None:
        rows = self.rows_file([call_row(1, "lru", "block=1")])
        for bad in ("0", "-256", "many"):
            with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(io.StringIO()):
                ref.main([rows, "--access-logs", str(self.logs), "--out", str(self.out), "--block-tokens", bad])
            self.assertEqual(stop.exception.code, 2, bad)
            self.assertFalse(self.out.exists(), bad)


class TestOnARowOfTheHarness(Case):
    DELTA = ["--mode", "delta", "--sched", "fcfs", "--io-gate", "--admit-order", "warm", "--n-list", "2"]

    def harness_row(self, name: str, *argv: str, env: dict | None = None) -> tuple[dict, str]:
        r = run_main(messy, self.tmp / name, self.DELTA + list(argv), env)
        self.assertIsNone(r["error"], r["error"])
        self.assertEqual(r["rc"], 0, r["stderr"][-400:])
        (row,) = read_csv_rows(r["out_csv"])
        return row, str(r["out_csv"])

    def test_the_rows_of_two_calls(self) -> None:
        # A plugin level: the server opens the log, and the lines of the small log follow.
        path = self.logs / "access_cell_s1.jsonl"
        log = BlockAccessLog(path, "vllm", 2, block_bytes=CHUNK, policy="lru_logged")
        log._f.close()
        log._aux.close()
        with open(path, "a", encoding="utf-8") as f:
            f.write("".join(json.dumps(main_line(ev, b, tier, CHUNK, float(i))) + "\n" for i, (ev, b, tier) in enumerate(SMALL, 1)))
        row, plugin_csv = self.harness_row("plugin", "--evict", "lru_logged", env={"COPACK_ACCESS_LOG": str(path)})
        self.assertEqual(row["evict"], "lru_logged")
        # A stock level: no access log.
        stock, stock_csv = self.harness_row("stock", "--evict", "lru")
        before = [Path(p).read_bytes() for p in (plugin_csv, stock_csv)]
        with contextlib.redirect_stdout(io.StringIO()):
            rc = ref.main([plugin_csv, stock_csv, "--access-logs", str(self.logs), "--out", str(self.out)])
        self.assertEqual(rc, 0)
        first, second = read_csv_rows(self.out)
        self.assertEqual({k: first[k] for k in ref.IDENTITY}, {k: row[k] for k in ref.IDENTITY})
        self.assertEqual((first["status"], first["access_log"]), ("ok", "access_cell_s1.jsonl"))
        self.assertEqual((first["live_misses"], first["reference_misses"], first["gap_bytes"]), ("2", "1", str(CHUNK)))
        self.assertEqual({k: second[k] for k in ref.IDENTITY}, {k: stock[k] for k in ref.IDENTITY})
        self.assertEqual((second["status"], second["refs"], second["reference_misses"]), ("stock_level", "", ""))
        # The command reads the results files and leaves them as they were.
        self.assertEqual([Path(p).read_bytes() for p in (plugin_csv, stock_csv)], before)


if __name__ == "__main__":
    unittest.main()
