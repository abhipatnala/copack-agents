"""The staging-buffer sweep: buffer sizes as ratios of a prompt the server measured."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import harness_sweep_stub  # noqa: E402
from harness_sweep_contract import COMMON_NAMES, check_common, read_csv  # noqa: E402
from harness_sweep_stub import StubVLLM, request_line, run_harness, stub_prompt_tokens  # noqa: E402

from benchmarks import vllm_bench  # noqa: E402

BPT = 196608  # KV bytes per token given to the harness
BLOCK = 256 * BPT
RATIOS = ["0.75", "1.0", "1.1", "1.25", "1.5"]


class SweepCase(unittest.TestCase):
    chars_per_token = 3.2

    def setUp(self) -> None:
        self.stub = StubVLLM(chars_per_token=self.chars_per_token, max_model_len=28672)
        self.base_url = self.stub.start()
        self.addCleanup(self.stub.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.plan_p = self.tmp / "plan.json"
        self.out_p = self.tmp / "sweep.csv"

    def harness(self, mode: str, extra: list[str], model: str = "stub-model") -> tuple[int, str]:
        argv = ["--model", model, "--base-url", self.base_url, "--mode", mode,
                "--plan-file", str(self.plan_p), "--out-csv", str(self.out_p)]
        return run_harness(argv + extra, cwd=str(self.tmp))

    def make_plan(self, extra: list[str], model: str = "stub-model") -> dict:
        args = extra if model != "stub-model" else ["--kv-bytes-per-token", str(BPT), *extra]
        rc, err = self.harness("sweep-plan", args, model)
        self.assertEqual(rc, 0, err)
        return json.loads(self.plan_p.read_text(encoding="utf-8"))

    def measured(self) -> dict[int, int]:
        """What the stub answered to the last sizing request of each context size."""
        sizing = [p for p in self.stub.completions() if not p.get("stream")]
        toks = [stub_prompt_tokens(p["prompt"], self.stub.chars_per_token) for p in sizing]
        plan = json.loads(self.plan_p.read_text(encoding="utf-8"))
        out = {}
        for ctx, info in plan["prompts"].items():
            self.assertIn(info["prompt_tokens"], toks)
            out[int(ctx)] = info["prompt_tokens"]
        return out


class PlanTests(SweepCase):
    def check_plan(self) -> None:
        plan = self.make_plan(["--ctx-list", "4096", "8192", "16384", "24576", "--sweep-ratios", *RATIOS])
        measured = self.measured()
        self.assertEqual(len(plan["cells"]), 4 * len(RATIOS))
        for ctx, toks in measured.items():
            # The prompt is sized to the context size the cell is named for.
            self.assertLessEqual(abs(toks - ctx), 128)
        for cell in plan["cells"]:
            toks = measured[cell["base_ctx"]]
            self.assertEqual(cell["base_tokens"], toks)
            want = cell["ratio"] * toks * BPT
            self.assertLessEqual(abs(cell["cpu_bytes"] - want), BLOCK)
            self.assertEqual(cell["cpu_bytes"] % BLOCK, 0)
            self.assertEqual(cell["ctx_list"], [cell["base_ctx"]])
        self.assertEqual([c["cell"] for c in plan["cells"]], list(range(len(plan["cells"]))))
        self.assertEqual((plan["repeats"], plan["conc"], plan["ratio_base"]), (3, [1], "own"))

    def test_buffer_sizes_are_the_ratios_of_the_measured_prompt(self) -> None:
        self.check_plan()

    def test_the_run_script_gets_one_line_per_server_start(self) -> None:
        plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "0.75", "1.5"])
        lines = [ln for ln in harness_sweep_stub.last_stdout.splitlines() if ln.startswith("CELL ")]
        self.assertEqual(lines, [f"CELL {c['cell']} {c['cpu_bytes']}" for c in plan["cells"]])
        self.assertEqual(len(lines), 2)

    def test_a_known_model_needs_no_bytes_per_token(self) -> None:
        plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "1.0"],
                              model="Qwen/Qwen2.5-Coder-14B-Instruct-AWQ")
        self.assertEqual(plan["kv_bytes_per_token"], 192 * 1024)

    def test_largest_base_gives_one_buffer_for_all_context_sizes(self) -> None:
        plan = self.make_plan(["--ctx-list", "4096", "8192", "16384", "--sweep-ratios", "0.5", "2.0",
                               "--sweep-ratio-base", "largest", "--sweep-storage", "ebs_gp3"])
        toks = self.measured()[16384]
        self.assertEqual(len(plan["cells"]), 2)
        for cell in plan["cells"]:
            self.assertEqual(cell["ctx_list"], [4096, 8192, 16384])
            self.assertLessEqual(abs(cell["cpu_bytes"] - cell["ratio"] * toks * BPT), BLOCK)
        self.assertEqual(plan["storage"], "ebs_gp3")


class PlanDenseTokensTests(PlanTests):
    """The same checks with a server that counts more tokens for the same text."""
    chars_per_token = 2.7


class PlanSparseTokensTests(PlanTests):
    chars_per_token = 4.6


class PlanFollowsTokensTests(unittest.TestCase):
    def test_buffers_follow_tokens_and_not_characters(self) -> None:
        """Two servers that count differently get different prompts but equal buffers in blocks."""
        chars, blocks = [], []
        for cpt in (2.7, 4.6):
            stub = StubVLLM(chars_per_token=cpt)
            url = stub.start()
            try:
                plan = vllm_bench.build_sweep_plan(url, "m", 42, [8192], [1.25], kv_bytes_per_token=BPT)
            finally:
                stub.stop()
            chars.append(plan["prompts"]["8192"]["prompt_chars"])
            blocks.append(plan["cells"][0]["cpu_bytes"] // BLOCK)
        self.assertGreater(chars[1], chars[0] * 1.5)
        self.assertLessEqual(abs(blocks[0] - blocks[1]), 1)
        self.assertLessEqual(abs(blocks[0] - 40), 1)  # 1.25 x 8192 tokens = 40 blocks of 256


class NearbyPlanInputTests(SweepCase):
    def refused(self, extra: list[str], text: str, max_requests: int | None = None) -> None:
        rc, err = self.harness("sweep-plan", ["--kv-bytes-per-token", str(BPT), *extra])
        self.assertEqual(rc, 2, err)
        self.assertIn(text, err)
        self.assertFalse(self.plan_p.exists())
        if max_requests is not None:
            self.assertLessEqual(len(self.stub.completions()), max_requests)

    def test_one_ratio(self) -> None:
        plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "1.0"])
        self.assertEqual(len(plan["cells"]), 1)
        self.assertLessEqual(abs(plan["cells"][0]["cpu_bytes"] - self.measured()[4096] * BPT), BLOCK)

    def test_the_same_ratio_twice_gives_two_cells(self) -> None:
        plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "1.0", "1.0"])
        self.assertEqual([c["cpu_bytes"] for c in plan["cells"]], [plan["cells"][0]["cpu_bytes"]] * 2)

    def test_ratio_below_the_smallest_block_is_refused(self) -> None:
        self.refused(["--ctx-list", "4096", "--sweep-ratios", "1.0", "0.01"], "less than one block")

    def test_ratio_of_one_block_is_the_smallest_buffer(self) -> None:
        plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "0.0625"])
        self.assertEqual(plan["cells"][0]["cpu_bytes"], BLOCK)

    def test_ratio_that_is_not_above_zero_is_refused_before_any_request(self) -> None:
        for bad in ("0", "-1.0", "nan", "inf"):
            self.refused(["--ctx-list", "4096", "--sweep-ratios", bad], "above 0", max_requests=0)

    def test_server_without_usage_stops_the_plan_at_the_first_answer(self) -> None:
        self.stub.send_usage = False
        self.refused(["--ctx-list", "4096", "8192"], "no usage.prompt_tokens", max_requests=1)

    def test_unknown_model_without_bytes_per_token_is_refused(self) -> None:
        rc, err = self.harness("sweep-plan", ["--ctx-list", "4096"])
        self.assertEqual(rc, 2)
        self.assertIn("--kv-bytes-per-token", err)
        self.assertEqual(self.stub.completions(), [])

    def test_prompt_longer_than_the_model_context_is_refused(self) -> None:
        self.refused(["--ctx-list", "40000"], "refused a sizing prompt")

    def test_context_size_below_the_fixed_prompt_part_is_refused(self) -> None:
        self.refused(["--ctx-list", "512"], "shorter than the fixed part")

    def test_zero_repeats_or_zero_concurrency_is_refused(self) -> None:
        self.refused(["--sweep-repeats", "0"], "1 or more", max_requests=0)
        self.refused(["--sweep-conc", "0"], "1 or more", max_requests=0)

    def test_usage_values_that_are_not_a_token_count(self) -> None:
        for bad in (None, {}, {"prompt_tokens": 0}, {"prompt_tokens": "12"}, {"prompt_tokens": True},
                    {"prompt_tokens": None}, {"completion_tokens": 4}):
            with self.assertRaises(vllm_bench.HarnessError):
                vllm_bench.usage_prompt_tokens(bad)
        self.assertEqual(vllm_bench.usage_prompt_tokens({"prompt_tokens": 12}), 12)


class SweepRowTests(SweepCase):
    def probe(self, cell: int, extra: list[str] | None = None) -> tuple[int, str]:
        extra = extra or []
        if "--cpu-kv-bytes" not in extra:  # a sweep must be told the buffer the server runs with
            plan = json.loads(self.plan_p.read_text(encoding="utf-8"))
            extra = [*extra, "--cpu-kv-bytes", str(plan["cells"][cell]["cpu_bytes"])]
        return self.harness("sweep", ["--plan-cell", str(cell), *extra])

    def cold_tokens(self) -> list[int]:
        """Tokens the stub reported for each cold prefill (the probes that asked for usage)."""
        return [stub_prompt_tokens(p["prompt"], self.stub.chars_per_token)
                for p in self.stub.completions()
                if p.get("stream_options") and p["max_tokens"] == 4]

    def test_each_repeat_of_a_cell_is_one_row_with_an_end_cause(self) -> None:
        plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", RATIOS[0], "--sweep-repeats", "5"])
        cell = plan["cells"][0]
        rc, err = self.probe(cell["cell"], ["--evict", "lru", "--sweep-repeats", "5"])
        self.assertEqual(rc, 0, err)
        header, rows = read_csv(self.out_p)
        self.assertEqual(header[-1], "end_cause")
        self.assertEqual(len(rows), 5)  # the five repeats stay five rows: a repeat is the replicate
        self.assertEqual(len({r["repeat"] for r in rows}), 5)
        self.assertEqual({r["end_cause"] for r in rows}, {"target_reached"})

    def test_each_row_carries_ratio_repeat_seed_and_measured_tokens(self) -> None:
        plan = self.make_plan(["--ctx-list", "4096", "8192", "--sweep-ratios", *RATIOS, "--seed", "7"])
        self.stub.clear()
        for cell in plan["cells"]:
            rc, err = self.probe(cell["cell"], ["--seed", "7", "--evict", "lru",
                                                "--cpu-kv-bytes", str(cell["cpu_bytes"])])
            self.assertEqual(rc, 0, err)
        header, rows = read_csv(self.out_p)
        self.assertEqual(header, COMMON_NAMES + list(vllm_bench.SWEEP_METRICS))
        self.assertEqual(len(rows), len(plan["cells"]) * 3)
        self.assertEqual([int(r["prompt_tokens"]) for r in rows], self.cold_tokens())
        self.assertEqual(len({r["run_id"] for r in rows}), len(rows))
        for i, row in enumerate(rows):
            cell = plan["cells"][i // 3]
            self.assertEqual(check_common(row), [])
            self.assertEqual(row["seed"], 7)
            self.assertEqual(int(row["repeat"]), i % 3)
            self.assertEqual(float(row["buf_ratio"]), cell["ratio"])
            self.assertEqual(int(row["cell"]), cell["cell"])
            self.assertEqual(int(row["cpu_buf_bytes"]), cell["cpu_bytes"])
            toks = int(row["prompt_tokens"])
            # The buffer is the asked ratio of this probe's own measured prompt, within one block.
            self.assertLessEqual(abs(cell["cpu_bytes"] - cell["ratio"] * toks * BPT), BLOCK)
            self.assertEqual(float(row["buf_ratio_actual"]), round(cell["cpu_bytes"] / (toks * BPT), 4))
            self.assertEqual((row["evict"], row["offload"], row["sched"], row["fleet_n"]), ("lru", 1, "fcfs", 1))
            self.assertEqual(row["workload_id"], "staging_sweep-n1-s7")
            self.assertEqual(
                row["cell_extra"],
                f"buf_ratio={cell['ratio']};cpu_kv_gb={round(cell['cpu_bytes'] / 1024**3, 4)};"
                "ratio_base=own;reload_conc=1;storage=nvme",
            )
            self.assertEqual((row["storage"], int(row["reload_conc"]), int(row["conc_idx"])), ("nvme", 1, 0))
            self.assertGreater(int(row["flush_tokens"]), 10 * 15000)

    def test_one_probe_is_fill_hit_flush_reload_with_a_new_tag_each_repeat(self) -> None:
        self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "1.25"])
        self.stub.clear()
        rc, err = self.probe(0)
        self.assertEqual(rc, 0, err)
        reqs = self.stub.completions()
        self.assertEqual(len(reqs), 3 * 13)
        probes = [reqs[i * 13:(i + 1) * 13] for i in range(3)]
        for p in probes:
            self.assertEqual(p[0]["prompt"], p[1]["prompt"])   # fill, then GPU hit
            self.assertEqual(p[0]["prompt"], p[12]["prompt"])  # reload
            self.assertEqual([r["max_tokens"] for r in p], [4, 4] + [2] * 10 + [4])
            self.assertTrue(all(r["prompt"].startswith("# FLUSH_sw_") for r in p[2:12]))
        self.assertEqual(len({p[0]["prompt"] for p in probes}), 3)

    def test_concurrent_reloads_overlap_and_give_one_row_each(self) -> None:
        self.stub.delay_s = 0.02
        self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "1.25", "--sweep-conc", "1", "2", "4",
                        "--sweep-flush-count", "2"])
        self.stub.clear()
        rc, err = self.probe(0)
        self.assertEqual(rc, 0, err)
        self.assertEqual(self.stub.max_in_flight, 4)
        _, rows = read_csv(self.out_p)
        self.assertEqual([(int(r["reload_conc"]), int(r["repeat"]), int(r["conc_idx"])) for r in rows],
                         [(c, rep, j) for c in (1, 2, 4) for rep in range(3) for j in range(c)])
        self.assertEqual([int(r["prompt_tokens"]) for r in rows], self.cold_tokens())
        for row in rows:
            self.assertEqual(check_common(row), [])
            self.assertEqual(row["fleet_n"], int(row["reload_conc"]))
            self.assertIn(f"reload_conc={row['reload_conc']};", row["cell_extra"])
        self.assertEqual(len({r["run_id"] for r in rows}), len(rows))

    def test_largest_base_rows_show_the_real_ratio_of_each_prompt(self) -> None:
        plan = self.make_plan(["--ctx-list", "4096", "8192", "--sweep-ratios", "2.0",
                               "--sweep-ratio-base", "largest", "--sweep-repeats", "1",
                               "--sweep-storage", "ebs_gp3"])
        rc, err = self.probe(0)
        self.assertEqual(rc, 0, err)
        _, rows = read_csv(self.out_p)
        self.assertEqual([int(r["ctx_tokens"]) for r in rows], [4096, 8192])
        self.assertAlmostEqual(float(rows[0]["buf_ratio_actual"]), 4.0, delta=0.15)
        self.assertAlmostEqual(float(rows[1]["buf_ratio_actual"]), 2.0, delta=0.07)
        self.assertEqual({r["buf_ratio"] for r in rows}, {"2.0"})
        self.assertEqual(int(rows[0]["base_tokens"]), plan["cells"][0]["base_tokens"])
        self.assertIn("ratio_base=largest", rows[0]["cell_extra"])
        self.assertIn("storage=ebs_gp3", rows[0]["cell_extra"])

    def test_same_seed_sends_the_same_requests_and_another_seed_does_not(self) -> None:
        streams = []
        for seed in ("42", "42", "9"):
            self.plan_p.unlink(missing_ok=True)
            self.stub.clear()
            self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "1.0", "--seed", seed])
            rc, err = self.probe(0, ["--seed", seed])
            self.assertEqual(rc, 0, err)
            streams.append(sorted(request_line(r) for r in self.stub.requests if r["method"] == "POST"))
        self.assertEqual(streams[0], streams[1])
        self.assertNotEqual(streams[0], streams[2])


class NearbySweepInputTests(SweepCase):
    def setUp(self) -> None:
        super().setUp()
        self.plan = self.make_plan(["--ctx-list", "4096", "--sweep-ratios", "1.0"])
        self.stub.clear()

    def refused(self, extra: list[str], text: str, max_requests: int = 0) -> None:
        rc, err = self.harness("sweep", extra)
        self.assertEqual(rc, 2, err)
        self.assertIn(text, err)
        self.assertLessEqual(len(self.stub.completions()), max_requests)
        self.assertFalse(self.out_p.exists())

    def test_server_without_usage_stops_the_probe_and_writes_no_row(self) -> None:
        self.stub.send_usage = False
        self.refused(["--plan-cell", "0", "--cpu-kv-bytes", str(self.plan["cells"][0]["cpu_bytes"])],
                     "no usage.prompt_tokens", max_requests=1)

    def test_plan_for_another_seed_or_model_is_refused(self) -> None:
        self.refused(["--plan-cell", "0", "--seed", "8"], "same --model and --seed")
        rc, err = run_harness(["--model", "other", "--base-url", self.base_url, "--mode", "sweep",
                               "--plan-file", str(self.plan_p), "--plan-cell", "0",
                               "--out-csv", str(self.out_p)])
        self.assertEqual(rc, 2)
        self.assertIn("same --model and --seed", err)

    def test_cell_outside_the_plan_or_missing_plan_is_refused(self) -> None:
        self.refused(["--plan-cell", "1"], "cells 0 to 0")
        self.refused(["--plan-cell", "-1"], "cells 0 to 0")
        self.refused([], "needs --plan-file and --plan-cell")
        self.plan_p.write_text("{}", encoding="utf-8")
        self.refused(["--plan-cell", "0"], "is not a copack-sweep-plan/1 plan")
        self.plan_p.unlink()
        self.refused(["--plan-cell", "0"], "cannot be read")

    def test_server_with_another_buffer_than_the_cell_is_refused(self) -> None:
        self.refused(["--plan-cell", "0", "--cpu-kv-bytes", str(self.plan["cells"][0]["cpu_bytes"] + BLOCK)],
                     "but plan cell 0 is for")

    def test_stage0b_file_is_not_appended_to(self) -> None:
        rc, _ = run_harness(["--model", "stub-model", "--base-url", self.base_url, "--mode", "stage0b",
                             "--ctx-list", "4096", "--out-csv", str(self.out_p)])
        self.assertEqual(rc, 0)
        before = self.out_p.read_text(encoding="utf-8")
        self.stub.clear()
        rc, err = self.harness("sweep", ["--plan-cell", "0", "--cpu-kv-bytes",
                                         str(self.plan["cells"][0]["cpu_bytes"])])
        self.assertEqual(rc, 2)
        self.assertIn("different header", err)
        self.assertEqual(self.stub.completions(), [])
        self.assertEqual(self.out_p.read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()
