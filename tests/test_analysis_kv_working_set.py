"""Tests for the reuse working set of an access log and the CPU tier a run script takes from it."""

from __future__ import annotations

import ast
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from analysis import kv_working_set as ws

MODULE = Path(ws.__file__)
MIB = 1024 * 1024
GIB = 1024 * MIB
START = {"t": 0.0, "req": "", "agent": "", "block": "", "tier": "none", "ev": "start", "bytes": 0,
         "schema": "copack-access-log/1", "start_utc": "2026-12-18T23:14:30Z", "source": "vllm",
         "tier_logged": "cpu", "capacity_blocks": 2, "block_bytes": MIB}


def line(block: str, ev: str = "hit", tier: str = "cpu", size: int = MIB) -> dict:
    return {"t": 1.0, "req": "r", "agent": "a000", "block": block, "tier": tier, "ev": ev, "bytes": size}


def log(blocks: str, **kw) -> list[dict]:
    """A log of one segment: the first reference to a letter is an insert, a later one a hit in the CPU tier."""
    seen: set[str] = set()
    out = [dict(START)]
    for b in blocks:
        out.append(line(b, "hit" if b in seen else "insert", "cpu" if b in seen else "none", **kw))
        seen.add(b)
    return out


def naive(refs: list[tuple[str, int]]) -> list[int]:
    """The stack distance by the definition: walk back to the last reference and add the different blocks."""
    out = []
    for i, (block, size) in enumerate(refs):
        between: dict[str, int] = {}
        for j in range(i - 1, -1, -1):
            if refs[j][0] == block:
                out.append(sum(between.values()) + size)
                break
            between.setdefault(refs[j][0], refs[j][1])
    return out


class TestStackDistance(unittest.TestCase):
    def test_known_answer(self) -> None:
        # A B C A B D A: each reuse has two other blocks since its last reference, so 3 blocks.
        refs = ws.read_segments(log("ABCABDA"))[0]
        self.assertEqual(ws.stack_distances(refs), [3 * MIB, 3 * MIB, 3 * MIB])
        got = ws.summary(log("ABCABDA"), tier_sizes=[2 * MIB, 3 * MIB, 6 * MIB])
        self.assertEqual((got["references"], got["reuses"], got["working_set_bytes"]), (7, 3, 3 * MIB))
        self.assertEqual([t["served_share"] for t in got["by_tier"]], [0.0, 1.0, 1.0])
        self.assertEqual([t["working_set_over_tier"] for t in got["by_tier"]], [1.5, 1.0, 0.5])

    def test_reuse_at_once_needs_one_block_and_the_share_is_by_reuse(self) -> None:
        distances = ws.stack_distances(ws.read_segments(log("AABA"))[0])
        self.assertEqual(distances, [MIB, 2 * MIB])
        self.assertEqual((ws.served_share(distances, MIB), ws.served_share(distances, 2 * MIB)), (0.5, 1.0))
        self.assertEqual(ws.working_set_bytes(distances), 2 * MIB)

    def test_log_with_no_reuse(self) -> None:
        got = ws.summary(log("ABCD"), tier_sizes=[MIB])
        self.assertEqual((got["reuses"], got["working_set_bytes"], got["by_tier"][0]["served_share"]), (0, 0, None))

    def test_equal_to_the_definition_on_random_logs_with_two_block_sizes(self) -> None:
        for trial in range(20):
            rng = random.Random(f"ws:{trial}")
            size = {f"b{i:02d}": rng.choice((MIB, 2 * MIB)) for i in range(25)}
            refs = [(b, size[b]) for b in (rng.choice(sorted(size)) for _ in range(400))]
            self.assertEqual(ws.stack_distances(refs), naive(refs), trial)


class TestReferenceString(unittest.TestCase):
    def test_only_inserts_cpu_hits_and_reloads_are_references(self) -> None:
        lines = [dict(START), line("A", "insert", "none"), line("B", "insert", "gpu"), line("A", "evict", "cpu"),
                 line("B", "hit", "gpu"),  # a hit in the GPU tier is not a reference to the CPU tier
                 line("A", "reload", "nvme"), line("B", "hit", "cpu")]
        refs = ws.read_segments(lines)[0]
        self.assertEqual([b for b, _ in refs], ["A", "B", "A", "B"])
        self.assertEqual(ws.stack_distances(refs), [2 * MIB, 2 * MIB])

    def test_size_comes_from_the_line_or_from_the_start_line(self) -> None:
        refs = ws.read_segments(log("AB", size=0))[0]
        self.assertEqual(refs, [("A", MIB), ("B", MIB)])
        no_size = [dict(START, block_bytes=0), line("A", "insert", "none", 0)]
        with self.assertRaises(ws.AccessLogError) as cm:
            ws.read_segments(no_size)
        self.assertIn("line 2: the reference has no size", str(cm.exception))

    def test_a_start_line_begins_a_new_segment_with_an_empty_stack(self) -> None:
        lines = log("ABA") + log("AB")  # the A of the second segment is a first reference again
        segments = ws.read_segments(lines)
        self.assertEqual([len(s) for s in segments], [3, 2])
        got = ws.summary(lines)
        self.assertEqual((got["segments"], got["reuses"], got["working_set_bytes"]), (2, 1, 2 * MIB))

    def test_text_lines_and_bad_logs(self) -> None:
        text = [json.dumps(obj) for obj in log("ABA")] + ["", "  "]
        self.assertEqual(ws.summary(text)["working_set_bytes"], 2 * MIB)
        for bad, word in ((["{"], "not a JSON object"), ([json.dumps(line("A"))], "must begin with a start line"),
                          ([json.dumps(dict(START, schema="other/1"))], "must have the schema"),
                          ([json.dumps([1, 2])], "an object with the key ev")):
            with self.assertRaises(ws.AccessLogError) as cm:
                ws.read_segments(bad)
            self.assertIn(word, str(cm.exception))


class TestCpuTier(unittest.TestCase):
    def test_half_of_what_the_gpu_does_not_hold_between_the_limits(self) -> None:
        cases = [  # working set, GPU, tier, binds (all in GiB)
            (20.0, 4.0, 8.0, True),    # half of 16
            (5.0, 3.0, 1.5, True),     # half of 2 is 1; the lower limit lifts it to 1.5, still under 2
            (4.0, 3.0, 1.5, False),    # the lower limit is above the 1 GiB that is left: the tier cannot bind
            (40.0, 0.0, 12.0, True),   # half of 40 is 20; the upper limit
            (2.0, 6.0, 1.5, False),    # the GPU holds all of it
        ]
        for working_set, gpu, tier, binds in cases:
            got = ws.cpu_tier_bytes(int(working_set * GIB), int(gpu * GIB))
            self.assertEqual(got, (int(tier * GIB), binds), (working_set, gpu))
        with self.assertRaises(ValueError):
            ws.cpu_tier_bytes(-1, 0)

    def test_summary_gives_the_tier_of_the_log(self) -> None:
        big = 512 * MIB
        lines = [dict(START, block_bytes=big)] + [line(b, size=0, ev="insert", tier="none") for b in "ABCDEFGHIJKL"] \
            + [line("A", size=0)]  # A comes back after 11 other blocks: 12 blocks of 512 MiB are 6 GiB
        got = ws.summary(lines, gpu_bytes=1 * GIB)
        self.assertEqual(got["working_set_bytes"], 6 * GIB)
        self.assertEqual((got["cpu_tier_bytes"], got["cpu_tier_binds"]), (5 * GIB // 2, True))


class TestStandsAlone(unittest.TestCase):
    def test_imports_the_standard_library_only(self) -> None:
        tree = ast.parse(MODULE.read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "no import from this package")
                names.add((node.module or "").split(".")[0])
        self.assertEqual(names, {"argparse", "json", "sys"})
        self.assertLessEqual(names, set(sys.stdlib_module_names))

    def test_runs_as_a_script_from_another_folder_with_no_site_packages(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "access.jsonl"
            path.write_text("".join(json.dumps(obj) + "\n" for obj in log("ABCABDA")), encoding="utf-8")
            done = subprocess.run([sys.executable, "-I", "-S", str(MODULE), str(path), "--gpu-gib", "0",
                                   "--tier-gib", "1", "24"], cwd=d, capture_output=True, text=True, check=True)
        got = json.loads(done.stdout)
        self.assertEqual((got["working_set_bytes"], got["reuses"], got["cpu_tier_bytes"]), (3 * MIB, 3, 3 * GIB // 2))
        self.assertEqual(got["cpu_tier_binds"], False)  # 3 MiB of working set: the lower limit is far above it
        self.assertEqual([t["tier_bytes"] for t in got["by_tier"]], [GIB, 24 * GIB])

    def test_contract_example(self) -> None:
        # The example of interface contract 3: six references to three blocks of 14 MiB. The
        # second block comes back from the drive after two other blocks, so it needs three.
        block = 14 * MIB
        with (MODULE.parent / "testdata" / "access-log-example.jsonl").open(encoding="utf-8") as f:
            segments = ws.read_segments(f)
        self.assertEqual(len(segments), 1)
        self.assertEqual(ws.stack_distances(segments[0]), [2 * block, 3 * block, 2 * block])
        self.assertEqual(ws.working_set_bytes(ws.stack_distances(segments[0])), 3 * block)


if __name__ == "__main__":
    unittest.main()
