"""Known-answer tests for the numbers of the first kit: rows in the form the harnesses write.

The rows are made here with the columns, the ``cell_extra`` keys and the side
files of the density harness and of the sweep harness, and with values whose
answer is known. They go through the tracked config (``analysis/contrasts.json``).
One test class for each rule:

- the ``meminfo_`` columns are renamed by one rule, and a collision stops;
- a density prints its mean with ``Min`` and ``Max`` and no interval;
- the limit cells of the kernel-memory experiment, by ``fd_limit``, with the
  slope over the milestones of the samples file;
- the sweep: the replicate is the repeat, the cell holds the context size;
- one experiment's stop does not stop the others;
- an excluded row makes room for its replacement with the same key;
- the CoPack run takes ``target_reached`` only, and no rollback;
- a time of 0 in a run with no such event is no value;
- the report lists every planned cell with no row;
- the numbers file holds every value before rounding.
"""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from analysis import build, failures, loaders, new_numbers, schema, synth

CONFIG_FILE = Path(new_numbers.__file__).resolve().parent / "contrasts.json"
SEEDS = (42, 43, 44, 45, 46)
T4 = 2.7764451  # the 97.5% point of Student t with 4 degrees of freedom
EXTRA = ("block={block};concurrency=8;fd_limit={fd};golden_cache=host;mem_high_pct=0.0;mem_max_mb=5120;"
         "mode={mode};page_check=body;reclaim=off;swap_gb={gb};verify_sweep=full;zswap_max_mb=-1")
SWEEP_EXTRA = "buf_ratio={ratio};cpu_kv_gb={gb};ratio_base=own;reload_conc={conc};storage=nvme"


def f(seed: int) -> float:
    """A factor for each seed. Its geometric mean over the five seeds is 1."""
    return math.exp(0.05 * (seed - 44))


def rounded(metrics: dict[str, object]) -> dict[str, object]:
    """Times as a harness writes them: a few decimals. A long run of digits would look like an id to the leak rule."""
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()}


def t_interval(center: float) -> tuple[float, float]:
    """The 95% interval of the geometric mean of ``center * f(seed)`` over the five seeds."""
    logs = [0.05 * (s - 44) for s in SEEDS]
    sd = math.sqrt(sum(x * x for x in logs) / 4)
    half = T4 * sd / math.sqrt(5)
    return center * math.exp(-half), center * math.exp(half)


def density_row(exp: str, seed: int, *, mode: str = "S0_noswap_golden", gb: int = 0, fd: int = 4096,
                block: int | None = None, vms: int = 64, more_extra: str = "", **metrics: object) -> dict[str, object]:
    """One row as the density harness writes it (the columns that the numbers read, and two meminfo columns)."""
    m: dict[str, object] = {
        "workload": "calib_c", "mode": mode, "n_ok": 256, "status": "CAP_OK", "live_vms": 256, "swap_peak_mb": 0.0,
        "kernel_mb": 100.0, "oom_kills": 0, "wake_p50_ms": 10.0, "wake_p95_ms": 40.0, "wake_max_ms": 80.0,
        "fd_limit": fd, "frozen_vms": 0, "peak_live_vms": 256, "swap_full": 0, "block": block or seed - 41,
        "freeze_failures": 0, "freeze_rollbacks": 0, "forks": 8, "thaws": 8, "thaw_p50_ms": 30.0,
        "admit_wait_p50_ms": 0.0, "rewake_verify_p50_ms": 3.0, "freezes": 8, "freeze_p50_ms": 40.0,
        "ssd_mb_per_freeze": 38.0, "samples": 9, "meminfo_MemTotal_kb": 1000, "meminfo_Active(anon)_kb": 5,
        "golden_sha": "b44439b73417fd21ad7facb2586fc6e9",  # the golden snapshot that each VM starts from
    }
    m.update(metrics)
    m.setdefault("density", m["n_ok"])  # the harness's own density: the count that held
    if m["density"] is None:  # a row of a harness that does not write the column
        del m["density"]
    return synth.make_row(
        rounded(m), harness="density", experiment_id=exp, seed=seed, server="none", server_version="", fc_version="1.11.0",
        model="", gpu_class="none", host_class="aws-metal", instance_type="c5d.metal", evict="none", sched="none",
        io_gate=0, admit_order="none", sandbox_runtime="firecracker", offload=0, enforce_eager=0, fleet_n=vms,
        workload_id=f"calib_c-n{vms}-s42", workload_sha="",
        cell_extra=";".join(sorted((EXTRA.format(block=block or seed - 41, fd=fd, mode=mode, gb=gb)
                                    + (";" + more_extra if more_extra else "")).split(";"))))


OWN_HEADER = ["workload", "mode", "n_ok", "status", "live_vms", "oom_kills", "density", "end_cause", "rewake_n",
              "rewake_win_n", "rewake_win_p50_ms", "rewake_win_p95_ms", "rewake_win_max_ms", "run_id"]


def own_lines(row: dict[str, object], windows=((8, 0, ""), (16, 2, 40.0), (24, 3, 80.0)), end=(0, ""),
              kills_from: int | None = None) -> list[dict[str, object]]:
    """The lines of one run in the harness's own CSV: one for each milestone, and the end line.

    ``windows``: for each milestone its count, the re-wakes since the line
    before, and their p95 (empty when there was none). ``end``: the same two
    cells of the end line. ``kills_from``: the first count whose line shows
    an OOM kill; the end line has the row's ``oom_kills``.
    """
    base = {"workload": "calib_c", "mode": row["mode"], "run_id": row["run_id"]}
    lines = [dict(base, n_ok=count, status="ok", live_vms=count, density=count, end_cause="", rewake_win_n=n,
                  oom_kills=1 if kills_from is not None and count >= kills_from else 0, rewake_win_p95_ms=p95)
             for count, n, p95 in windows]
    lines.append(dict(base, n_ok=row["n_ok"], status=row["status"], live_vms=row["live_vms"],
                      density=row.get("density", ""), end_cause=row["end_cause"], oom_kills=row["oom_kills"],
                      rewake_win_n=end[0], rewake_win_p95_ms=end[1]))
    return lines


def samples_of(row: dict[str, object], kib_per_vm: float, lives=(8, 16, 24, 32, 40, 48, 56, 64),
               bump: float = 0.0, fields=None) -> list[dict[str, object]]:
    """The samples of one run, as the harness writes them: sizes in KiB, one ``ok`` sample per milestone.

    ``fields``: other memory.stat fields, each as a function of the live VMs.
    """
    head = {"schema": "copack-density-samples/2", "run_id": row["run_id"], "size_unit": "KiB"}
    out = [dict(head, seq=0, n_ok=0, status="before_launch", live_vms=0, stat={"kernel": 777})]
    for i, live in enumerate(lives, 1):
        kernel = 20000 + kib_per_vm * live + (bump * live * live if i % 2 else 0.0)
        stat = dict({"kernel": kernel}, **{name: fn(live, i) for name, fn in (fields or {}).items()})
        out.append(dict(head, seq=i, n_ok=live, status="ok", live_vms=live, stat=stat))
    out.append(dict(head, seq=len(out), n_ok=lives[-1], status="DONE:target", live_vms=lives[-1],
                    stat={"kernel": 555}))
    return out


def sweep_row(repeat: int, ratio: str, ctx: int, *, conc: int = 1, idx: int = 0, end_cause: bool = True,
              host: tuple[str, str] = ("g6.8xlarge", "L4-24GB"),
              **metrics: object) -> dict[str, object]:
    """One row as the sweep harness writes it. The context size and the repeat are columns."""
    cold = ctx / 8.0 * math.exp(0.03 * (repeat - 2))
    m: dict[str, object] = {
        "cell": 0, "buf_ratio": ratio, "ratio_base": "own", "ctx_tokens": ctx, "prompt_tokens": ctx, "repeat": repeat,
        "reload_conc": conc, "conc_idx": idx, "cold_ms": cold, "gpu_hit_ms": 20.0, "reload_ms": cold / 2.0,
        "speedup_vs_cold": 2.0, "nvme_read_mb": 100.0, "storage": "nvme",
    }
    m.update(metrics)
    row = synth.make_row(
        rounded(m), harness="vllm_bench", experiment_id="E13", seed=42, host_class="aws-gpu", fleet_n=conc,
        instance_type=host[0], gpu_class=host[1],
        model="Qwen/Qwen2.5-Coder-14B-Instruct-AWQ", sandbox_runtime="none", admit_order="none", io_gate=0,
        workload_id=f"staging_sweep-n{conc}-s42", workload_sha="",
        cell_extra=SWEEP_EXTRA.format(ratio=ratio, gb=f"{ctx / 4096 * 0.75 * float(ratio):g}", conc=conc))
    if not end_cause:
        del row["end_cause"]
    return row


class K1(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.results = self.root / "results"
        self.cfg = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))

    def put(self, exp: str, rows, samples=None, name: str = "density.jsonl", own=None) -> None:
        synth.write_jsonl(self.results / "runs" / exp / name, rows)
        if samples is not None:
            synth.write_jsonl(self.results / "runs" / exp / "density-samples.jsonl", samples)
        if own is not None:  # the harness's own CSV: one line for each milestone of each run
            with (self.results / "runs" / exp / "density_own.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=OWN_HEADER, restval="")
                w.writeheader()
                w.writerows(own)

    def put_swap(self, rows, **kw: object) -> None:
        """E01 rows with their milestone lines: the counts at the re-wake bounds are read from them."""
        self.put("E01", rows, own=[line for r in rows for line in own_lines(r, **kw)])

    def put_sweep(self, rows) -> None:
        synth.write_csv(self.results / "runs" / "E13" / "vllm_sweep.csv", rows)

    def config_path(self) -> Path:
        path = self.root / "contrasts.json"
        path.write_text(json.dumps(self.cfg), encoding="utf-8")
        return path

    def run_build(self, keep_going: bool = False, stop_on_missing_cells: bool = False) -> new_numbers.NewResult:
        """``stop_on_missing_cells``: as the command line builds. Most tests make rows for a few cells of an entry."""
        new = loaders.load_new(self.results, keep_twins=True, keep_going=keep_going)
        return new_numbers.build_new(new, new_numbers.load_config(self.config_path()), self.results,
                                     resamples=300, keep_going=keep_going, stop_on_missing_cells=stop_on_missing_cells)

    @staticmethod
    def printed(res: new_numbers.NewResult) -> dict[str, str]:
        return {m.name: m.value for m in res.macros}

    @staticmethod
    def exact(res: new_numbers.NewResult) -> dict[str, float]:
        return {n["macro"]: float(n["value"]) for n in res.numbers}


class TestMeminfoColumns(K1):
    def test_the_rule(self) -> None:
        self.assertEqual(loaders.harness_column_name("meminfo_Active(anon)_kb"), "meminfo_active_anon__kb")
        self.assertEqual(loaders.harness_column_name("meminfo_SecPageTables_kb"), "meminfo_secpagetables_kb")
        self.assertEqual(loaders.harness_column_name("Other(Name)"), "Other(Name)")  # only the meminfo columns

    def test_rows_with_the_harness_names_are_read(self) -> None:
        self.put("E03c", [density_row("E03c", s, mode="V2_keepalive_noswap") for s in SEEDS])
        new = loaders.load_new(self.results)
        row = next(iter(new.of("E03c")[0].runs.values()))
        self.assertEqual((row["meminfo_active_anon__kb"], row["meminfo_memtotal_kb"]), (5, 1000))
        self.assertNotIn("meminfo_Active(anon)_kb", row)
        self.assertEqual(self.printed(self.run_build())["NumDenKeepAliveVms"], "256")

    def test_two_names_that_collide_stop_the_build(self) -> None:
        rows = [density_row("E03c", s, mode="V2_keepalive_noswap", **{"meminfo_Active_anon__kb": 6}) for s in SEEDS]
        self.put("E03c", rows)
        with self.assertRaisesRegex(schema.RowError, r"'meminfo_Active_anon__kb' gets the name "
                                                     r"'meminfo_active_anon__kb', which another column"):
            loaders.load_new(self.results)

    def test_another_column_with_a_capital_is_still_refused(self) -> None:
        self.put("E03c", [density_row("E03c", 42, mode="V2_keepalive_noswap", **{"Kernel(mb)": 1})])
        with self.assertRaisesRegex(schema.RowError, "column name 'Kernel\\(mb\\)' must match"):
            loaders.load_new(self.results)


class TestHarnessFiles(K1):
    """The files that the density harness writes beside its contract rows."""

    def fill(self, own_ids=None) -> list[dict[str, object]]:
        rows = [density_row("E03c", s, mode="V2_keepalive_noswap") for s in SEEDS]
        self.put("E03c", rows)
        folder = self.results / "runs" / "E03c"
        ids = own_ids if own_ids is not None else [str(r["run_id"]) for r in rows]
        (folder / "density.csv").write_text(
            "workload,mode,n_ok,status,live_vms,run_id\n" + "".join(f"calib_c,m,8,ok,8,{i}\n" for i in ids),
            encoding="utf-8")
        (folder / "density.summary.json").write_text("[]", encoding="utf-8")
        (folder / "density-ledger.jsonl").write_text('{"schema": "copack-density-ledger/1"}\n', encoding="utf-8")
        return rows

    def test_the_harness_csv_is_not_read_for_numbers(self) -> None:
        self.fill()
        new = loaders.load_new(self.results)
        self.assertEqual(len(new.of("E03c")[0].runs), 5)
        self.assertIn("results/runs/E03c/density.csv: the density harness's own CSV (5 run(s)); its runs are read "
                      "from the contract rows beside it", new.notes)
        self.assertFalse([n for n in new.notes if "is not read" in n])

    def test_a_run_that_is_only_in_the_harness_csv_stops(self) -> None:
        rows = self.fill()
        self.fill(own_ids=[str(r["run_id"]) for r in rows] + ["density-0a0b0c0d0e0f0a0b"])
        with self.assertRaisesRegex(schema.RowError, "1 run.s. of the density harness's own CSV have no contract "
                                                     "row in a .jsonl file beside it .density-0a0b0c0d0e0f0a0b"):
            loaders.load_new(self.results)


class TestDensityRange(K1):
    """Four hosts reach 2,048 and one stops at 1,200: the mean is 1,878.4, from 1,200 to 2,048."""

    def setUp(self) -> None:
        super().setUp()
        rows = [density_row("E03d", s, mode="V2_teardown_noswap", n_ok=1200 if s == 44 else 2048,
                            end_cause="admission_timeout" if s == 44 else "target_reached") for s in SEEDS]
        self.put("E03d", rows)
        self.res = self.run_build()

    def test_mean_smallest_and_largest(self) -> None:
        got = self.printed(self.res)
        self.assertEqual((got["NumDenTeardownVms"], got["NumDenTeardownVmsMin"], got["NumDenTeardownVmsMax"]),
                         ("1,878", "1,200", "2,048"))
        self.assertAlmostEqual(self.exact(self.res)["NumDenTeardownVms"], 1878.4, places=9)

    def test_no_interval_macro(self) -> None:
        got = self.printed(self.res)
        self.assertNotIn("NumDenTeardownVmsLo", got)
        self.assertNotIn("NumDenTeardownVmsHi", got)
        # A metric with the default spread keeps its interval, and has no Min and Max.
        self.assertIn("NumDenTeardownKernel", got)
        self.assertNotIn("NumDenTeardownKernelMin", got)

    def test_ties_give_three_equal_macros_and_no_note_of_an_interval(self) -> None:
        got = self.printed(self.res)
        self.assertEqual((got["NumDenTeardownFrozenVms"], got["NumDenTeardownFrozenVmsMin"],
                          got["NumDenTeardownFrozenVmsMax"]), ("0", "0", "0"))
        self.assertFalse([n for n in self.res.notes if "frozen_vms" in n and "no interval" in n])


class TestSwapSize(K1):
    """E01: the density per swap size, and the re-wake times with their t interval on the log scale."""

    def setUp(self) -> None:
        super().setUp()
        rows = []
        for s in SEEDS:
            rows.append(density_row("E01", s, gb=0, n_ok=123 + s - 44, live_vms=120, end_cause="oom_kill",
                                    wake_p50_ms=0.0, wake_p95_ms=0.0, wake_max_ms=0.0))
            rows.append(density_row("E01", s, mode="S_swap_golden", gb=32, n_ok=909 + s - 44, live_vms=96,
                                    end_cause="oom_kill", swap_full=1, swap_peak_mb=29000.0 + s, kernel_mb=2900.0,
                                    wake_p50_ms=20.0 * f(s), wake_p95_ms=80.0 * f(s)))
        own = []
        for r in rows:
            if r["mode"] == "S0_noswap_golden":  # no re-wake in any window of the cell with no swap
                own += own_lines(r, windows=((40, 0, ""), (80, 0, "")))
            else:  # the window at 600 has no re-wake; the host of seed 46 is slow at 800
                slow = 1200.0 if r["seed"] == 46 else 400.0
                own += own_lines(r, windows=((300, 2, 50.0), (600, 0, ""), (800, 3, slow), (900, 2, 1500.0)))
        self.put("E01", rows, own=own)
        self.res = self.run_build()
        self.got = self.printed(self.res)
        self.cell = "NumDenSwapSizeSwapGbThreeTwoFdLimitFourZeroNineSix"

    def test_density_and_live_vms(self) -> None:
        self.assertEqual([self.got[self.cell + x] for x in ("Vms", "VmsMin", "VmsMax")], ["909", "907", "911"])
        self.assertEqual([self.got[self.cell + x] for x in ("LiveVms", "LiveVmsMin", "LiveVmsMax")], ["96"] * 3)
        zero = "NumDenSwapSizeSwapGbZeroFdLimitFourZeroNineSix"
        self.assertEqual([self.got[zero + x] for x in ("Vms", "VmsMin", "VmsMax")], ["123", "121", "125"])

    def test_wake_times(self) -> None:
        exact = self.exact(self.res)
        lo, hi = t_interval(20.0)
        self.assertAlmostEqual(exact[self.cell + "WakePFiveZeroMs"], 20.0, places=5)
        self.assertAlmostEqual(exact[self.cell + "WakePFiveZeroMsLo"], lo, places=4)
        self.assertAlmostEqual(exact[self.cell + "WakePFiveZeroMsHi"], hi, places=4)
        self.assertEqual(self.got[self.cell + "WakePFiveZeroMs"], "20.00")
        self.assertAlmostEqual(exact[self.cell + "WakePNineFiveMs"], 80.0, places=5)

    def test_counts_at_the_two_rewake_bounds(self) -> None:
        """At 1 s: 800 on four hosts and 300 on the slow one. At 100 ms: 300 on every host."""
        exact = self.exact(self.res)
        self.assertEqual([self.got[self.cell + x] for x in ("RewakeSecVms", "RewakeSecVmsMin", "RewakeSecVmsMax")],
                         ["700", "300", "800"])
        self.assertAlmostEqual(exact[self.cell + "RewakeSecVms"], (800 * 4 + 300) / 5, places=9)
        self.assertEqual([self.got[self.cell + "RewakeTenthSecVms" + x] for x in ("", "Min", "Max")], ["300"] * 3)
        self.assertNotIn(self.cell + "RewakeSecVmsLo", self.got)
        # The smallest and the median number of re-wakes in a window, for the cell.
        self.assertIn("E01 SwapGbThreeTwoFdLimitFourZeroNineSix: re-wakes in a window that had some: smallest 2, "
                      "median 2 (15 window(s) of 5 run(s); 5 window(s) had none)", self.res.notes)

    def test_a_cell_with_no_rewake_has_no_count_at_a_bound(self) -> None:
        zero = "NumDenSwapSizeSwapGbZeroFdLimitFourZeroNineSix"
        self.assertNotIn(zero + "RewakeSecVms", self.got)
        self.assertEqual(self.got[zero + "RewakeSecVmsSeeds"], "0")
        self.assertIn("E01 SwapGbZeroFdLimitFourZeroNineSix: no window of its 5 run(s) had a re-wake, so the "
                      "counts at the re-wake bounds have no value", self.res.notes)

    def test_swap_peak_and_kernel(self) -> None:
        exact = self.exact(self.res)
        self.assertAlmostEqual(exact[self.cell + "SwapPeak"], 29044.0, places=9)
        self.assertAlmostEqual(exact[self.cell + "Kernel"], 2900.0, places=9)
        # The kernel share of the cap of 5,120 MiB is the macro over the cap.
        self.assertAlmostEqual(100.0 * exact[self.cell + "Kernel"] / 5120.0, 56.640625, places=9)

    def test_counts(self) -> None:
        self.assertEqual((self.got["NumDenSwapSizeBlocks"], self.got["NumDenSwapSizeLeftOut"]), ("5", "0"))
        self.assertEqual(self.got[self.cell + "Seeds"], "5")

    def test_a_wake_time_of_0_with_no_wake_is_no_value(self) -> None:
        zero = "NumDenSwapSizeSwapGbZeroFdLimitFourZeroNineSix"
        self.assertNotIn(zero + "WakePFiveZeroMs", self.got)
        self.assertEqual(self.got[zero + "WakePFiveZeroSeeds"], "0")
        self.assertEqual(self.got[zero + "VmsSeeds"], "5")  # the runs stay good runs
        self.assertIn("E01: 5 run(s) have wake_p50_ms=0 and wake_max_ms=0: the run had no such event, so "
                      "wake_p50_ms has no value in them", self.res.notes)


class TestNoEvent(K1):
    def test_one_run_with_no_wake_leaves_the_others(self) -> None:
        rows = [density_row("E03c", s, mode="V2_keepalive_noswap", wake_p50_ms=0.0 if s == 46 else 10.0,
                            wake_p95_ms=0.0 if s == 46 else 40.0, wake_max_ms=0.0 if s == 46 else 80.0)
                for s in SEEDS]
        self.put("E03c", rows)
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual((got["NumDenKeepAliveWakePFiveZeroMs"], got["NumDenKeepAliveWakePFiveZeroSeeds"]),
                         ("10.00", "4"))
        self.assertEqual(got["NumDenKeepAliveVmsSeeds"], "5")

    def test_a_0_beside_a_wake_is_still_an_error(self) -> None:
        rows = [density_row("E03c", s, mode="V2_keepalive_noswap", wake_p50_ms=0.0 if s == 46 else 10.0)
                for s in SEEDS]
        self.put("E03c", rows)
        with self.assertRaisesRegex(new_numbers.ScaleError, "a log-scale metric needs values above 0"):
            self.run_build()

    def test_a_freeze_time_of_0_with_no_freeze(self) -> None:
        rows = [density_row("E03c", s, mode="V2_keepalive_noswap", freezes=0, freeze_p50_ms=0.0,
                            ssd_mb_per_freeze=0.0) for s in SEEDS]
        self.put("E03c", rows)
        got = self.printed(self.run_build())
        self.assertNotIn("NumDenKeepAliveFreezePFiveZeroMs", got)
        self.assertNotIn("NumDenKeepAliveSsdMbPerFreeze", got)
        self.assertEqual(got["NumDenKeepAliveThawPFiveZeroMs"], "30.00")

    def test_mark_no_event_needs_the_count_column_to_be_0(self) -> None:
        cell = loaders.Cell("E03c", ())
        cell.runs[("1", 42, "")] = {"wake_p50_ms": 0.0, "wake_max_ms": 3.0}
        cell.runs[("2", 43, "")] = {"wake_p50_ms": 0.0}
        spec = {"metrics": {"wake_p50_ms": {"scale": "log", "no_event": "wake_max_ms"}}}
        self.assertEqual(failures.mark_no_event("E03c", spec, [cell]), [])
        self.assertEqual(cell.runs[("1", 42, "")]["wake_p50_ms"], 0.0)


class TestParkMetrics(K1):
    """E03: the counts, the freeze and wake times and the SSD size of a freeze, for each mode."""

    def test_known_values(self) -> None:
        rows = [density_row("E03", s, mode="V2_fullsnap_noswap", n_ok=1277, frozen_vms=1200, peak_live_vms=77,
                            end_cause="disk_full", freeze_p50_ms=400.0 * f(s), thaw_p50_ms=900.0 * f(s),
                            rewake_verify_p50_ms=3.0 * f(s), admit_wait_p50_ms=float(s - 42),
                            ssd_mb_per_freeze=672.0, kernel_mb=180.0 + s - 44) for s in SEEDS]
        self.put("E03", rows)
        res = self.run_build()
        got, exact = self.printed(res), self.exact(res)
        cell = "NumDenStockSnapModeVTwoFullsnapNoswap"
        self.assertEqual([got[cell + x] for x in ("Vms", "FrozenVms", "PeakLiveVms")], ["1,277", "1,200", "77"])
        self.assertAlmostEqual(exact[cell + "FreezePFiveZeroMs"], 400.0, places=5)
        self.assertAlmostEqual(exact[cell + "ThawPFiveZeroMs"], 900.0, places=5)
        self.assertAlmostEqual(exact[cell + "RewakeVerifyPFiveZeroMs"], 3.0, places=5)
        self.assertAlmostEqual(exact[cell + "AdmitWaitPFiveZeroMs"], 2.0, places=9)  # linear: a wait can be 0
        self.assertAlmostEqual(exact[cell + "SsdMbPerFreeze"], 672.0, places=9)
        self.assertAlmostEqual(exact[cell + "Kernel"], 180.0, places=9)
        lo, hi = t_interval(900.0)
        self.assertAlmostEqual(exact[cell + "ThawPFiveZeroMsLo"], lo, places=3)
        self.assertAlmostEqual(exact[cell + "ThawPFiveZeroMsHi"], hi, places=3)
        self.assertEqual(res.missing_cells[:1], ["E03: mode=V2_file_noswap"])


class TestCopackEnds(K1):
    """E04: only a run that reached the target counts, and a rollback fails the run."""

    def rows(self, **bad: object) -> list[dict[str, object]]:
        return [density_row("E04", s, mode=mode, **{"n_ok": 2048, **(bad if s == 44 and mode == "V2_uffd_noswap" else {})})
                for s in SEEDS for mode in ("V2_uffd_noswap", "V2_smart_uffd_noswap")]

    def test_good_runs_build(self) -> None:
        self.put("E04", self.rows())
        got = self.printed(self.run_build())
        self.assertEqual(got["NumDenCopackToModeVTwoUffdNoswapVms"], "2,048")
        self.assertEqual(got["NumDenCopackToModeVTwoSmartUffdNoswapVmsMin"], "2,048")

    def test_an_oom_kill_stops(self) -> None:
        self.put("E04", self.rows(n_ok=1200, end_cause="oom_kill", swap_full=0))
        with self.assertRaisesRegex(failures.FailedRunError, "E04: 1 run.*end_cause=oom_kill"):
            self.run_build()

    def test_every_other_end_of_the_density_rule_stops(self) -> None:
        for bad in ({"end_cause": "admission_timeout"}, {"end_cause": "disk_full"},
                    {"end_cause": "step_timeout", "stall_limit": "memory.max"}):
            with self.subTest(bad=bad):
                self.put("E04", self.rows(**bad))
                with self.assertRaisesRegex(failures.FailedRunError, f"end_cause={bad['end_cause']}"):
                    self.run_build()

    def test_a_rollback_stops(self) -> None:
        self.put("E04", self.rows(freeze_rollbacks=2))
        with self.assertRaisesRegex(failures.FailedRunError, "freeze_rollbacks=2"):
            self.run_build()

    def test_the_density_rule_of_another_experiment_is_as_before(self) -> None:
        rows = [density_row("E03d", s, mode="V2_teardown_noswap", end_cause="step_timeout",
                            stall_limit="memory.max", freeze_rollbacks=3) for s in SEEDS]
        self.put("E03d", rows)
        self.assertEqual(self.printed(self.run_build())["NumDenTeardownVms"], "256")


class TestLimitCells(K1):
    """E06 on the first kit: four descriptor limits, kernel memory per VM as the slope over the milestones."""

    KIB = {1024: 2048.0, 4096: 3072.0, 65536: 3584.0, 1048576: 4096.0}  # 2, 3, 3.5 and 4 MiB per VM

    def fill(self, *, bump: float = 0.0, lives=None, without_samples: bool = False, fields=None) -> None:
        rows, samples = [], []
        for s in SEEDS:
            for fd, kib in self.KIB.items():
                row = density_row("E06", s, fd=fd)
                rows.append(row)
                odd = fd == 4096 and s == 45
                samples += samples_of(row, kib * f(s), bump=bump if odd else 0.0, fields=fields,
                                      **({"lives": lives} if lives and odd else {}))
        self.put("E06", rows, None if without_samples else samples)

    def test_slopes_of_the_other_fields(self) -> None:
        """Five fields beside kernel. A poor fit of one of them gives no number and a note, and no stop."""
        self.fill(fields={
            "pagetables": lambda live, i: 300 + 512.0 * live,  # 0.5 MiB for each VM
            "sec_pagetables": lambda live, i: 0,  # the field is 0 at every milestone: 0 for each VM
            "kernel_stack": lambda live, i: 16.0 * live,  # 16 KiB for each VM
            "slab": lambda live, i: 1000 + live + (4000 if i % 2 else 0),  # no line: R-squared far below 0.95
        })  # percpu is in no sample
        res = self.run_build()
        got, exact = self.printed(res), self.exact(res)
        cell = "NumDenKernelMemFdLimitFourZeroNineSix"
        self.assertAlmostEqual(exact[cell + "PagetablesPerVm"], 0.5, places=9)
        self.assertAlmostEqual(exact[cell + "KernelStackPerVm"], 16 / 1024, places=9)
        self.assertEqual((got[cell + "PagetablesPerVm"], got[cell + "SecPagetablesPerVm"],
                          got[cell + "KernelStackPerVm"]), ("0.500", "0.000", "0.016"))
        self.assertAlmostEqual(exact[cell + "KernelPerVm"], 3.0, places=9)  # the kernel slope is as before
        for name in ("SlabPerVm", "PercpuPerVm"):
            self.assertNotIn(cell + name, got)
            self.assertEqual(got[cell + name + "Seeds"], "0")
        self.assertEqual(len([n for n in res.notes if "below 0.95, so the run has no value for slab_per_vm_mb" in n]),
                         20)
        self.assertEqual(len([n for n in res.notes if "no slope of stat.percpu" in n]), 20)

    def test_only_the_kernel_slope_stops_on_a_poor_fit(self) -> None:
        slopes = self.cfg["experiments"]["E06"]["sample_slopes"]
        self.assertEqual(slopes["kernel_per_vm_mb"], "kernel")
        self.assertEqual({m: v["poor_fit"] for m, v in slopes.items() if m != "kernel_per_vm_mb"},
                         {f"{name}_per_vm_mb": "no value"
                          for name in ("pagetables", "sec_pagetables", "slab", "percpu", "kernel_stack")})

    def test_slope_per_limit(self) -> None:
        self.fill()
        res = self.run_build()
        got, exact = self.printed(res), self.exact(res)
        for fd, token, mib in ((1024, "OneZeroTwoFour", 2.0), (4096, "FourZeroNineSix", 3.0),
                               (65536, "SixFiveFiveThreeSix", 3.5), (1048576, "OneZeroFourEightFiveSevenSix", 4.0)):
            name = f"NumDenKernelMemFdLimit{token}KernelPerVm"
            self.assertAlmostEqual(exact[name], mib, places=9, msg=str(fd))
            lo, hi = t_interval(mib)
            self.assertAlmostEqual(exact[name + "Lo"], lo, places=6)
            self.assertAlmostEqual(exact[name + "Hi"], hi, places=6)
        self.assertEqual(got["NumDenKernelMemFdLimitFourZeroNineSixKernelPerVm"], "3.000")
        self.assertEqual((got["NumDenKernelMemSeeds"], got["NumDenKernelMemBlocks"]), ("5", "5"))
        self.assertEqual([m for m in res.missing_cells if m.startswith("E06:")], [])
        self.assertIn("E06: kernel_per_vm_mb is the slope of stat.kernel over the live VMs of each run's "
                      "milestones, in MiB per VM; 20 run(s), smallest R-squared 1.0000", res.notes)

    def test_fit(self) -> None:
        row = density_row("E06", 42)
        slope, r2, n = loaders.per_vm_fit(samples_of(row, 3072.0))
        self.assertEqual((slope, r2, n), (3072.0 * 1024, 1.0, 8))  # bytes per VM; the two other samples do not count
        self.assertLess(loaders.per_vm_fit(samples_of(row, 10.0, bump=3.0))[1], 0.95)

    def test_a_poor_fit_gives_no_value_and_stops(self) -> None:
        self.fill(bump=30.0)
        with self.assertRaisesRegex(failures.FailedRunError, "E06: 1 run.*no value for kernel_per_vm_mb"):
            self.run_build()

    def test_a_run_with_one_milestone_has_no_slope_and_is_no_failure(self) -> None:
        self.fill(lives=(8,))
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual(got["NumDenKernelMemFdLimitFourZeroNineSixKernelPerVmSeeds"], "4")
        self.assertEqual(got["NumDenKernelMemFdLimitFourZeroNineSixVmsSeeds"], "5")
        self.assertTrue([n for n in res.notes if "no slope of stat.kernel" in n])

    def test_no_samples_file_stops(self) -> None:
        self.fill(without_samples=True)
        with self.assertRaisesRegex(schema.RowError, "results/runs/E06/density-samples.jsonl does not exist"):
            self.run_build()

    def test_one_subfolder_for_each_launch(self) -> None:
        """Five hosts write files of the same names: each launch has its folder, with its own samples file."""
        for s in SEEDS:
            rows = [density_row("E06", s, fd=fd) for fd in self.KIB]
            samples = [x for row, kib in zip(rows, self.KIB.values()) for x in samples_of(row, kib * f(s))]
            self.put(f"E06/launch-{s - 41}", rows, samples)
        res = self.run_build()
        self.assertAlmostEqual(self.exact(res)["NumDenKernelMemFdLimitSixFiveFiveThreeSixKernelPerVm"], 3.5, places=9)
        self.assertEqual(self.printed(res)["NumDenKernelMemSeeds"], "5")
        src = next(n["source"] for n in res.numbers if n["macro"] == "NumDenKernelMemSeeds")
        self.assertEqual(src.count("results/runs/E06/launch-"), 5)

    def test_rows_without_a_shape_key_build(self) -> None:
        self.assertEqual(self.cfg["experiments"]["E06"]["factors"], ["x_fd_limit"])


class TestSweep(K1):
    """E13: the replicate is the repeat, and a cell is a buffer ratio, a context size and the reloads at once."""

    def rows(self, **kw: object) -> list[dict[str, object]]:
        rows = [sweep_row(rep, ratio, ctx, **kw) for rep in range(5) for ratio in ("1.0", "1.1")
                for ctx in (4096, 8192)]
        # One probe of the cell with two reloads at once writes two rows: 1.2 and 1.8 times the single reload.
        rows += [sweep_row(rep, "1.1", 8192, conc=2, idx=idx,
                           reload_ms=8192 / 16.0 * math.exp(0.03 * (rep - 2)) * factor, **kw)
                 for rep in range(5) for idx, factor in ((0, 1.2), (1, 1.8))]
        return rows

    def test_range_over_the_five_repeats(self) -> None:
        self.put_sweep(self.rows())
        res = self.run_build()
        got, exact = self.printed(res), self.exact(res)
        cell = "NumSweepStagingBufRatioOneDotOneCtxTokensEightOneNineTwoReloadConcOne"
        self.assertAlmostEqual(exact[cell + "ColdMs"], 1024.0, places=5)
        self.assertAlmostEqual(exact[cell + "ColdMsMin"], 1024.0 * math.exp(-0.06), places=5)
        self.assertAlmostEqual(exact[cell + "ColdMsMax"], 1024.0 * math.exp(0.06), places=5)
        self.assertAlmostEqual(exact[cell + "ReloadMs"], 512.0, places=5)
        self.assertEqual((got[cell + "SpeedupVsCold"], got[cell + "SpeedupVsColdMin"]), ("2.00", "2.00"))
        self.assertNotIn(cell + "ReloadMsLo", got)
        self.assertEqual(got[cell + "Seeds"], "5")
        small = "NumSweepStagingBufRatioOneDotOneCtxTokensFourZeroNineSixReloadConcOne"
        self.assertAlmostEqual(exact[small + "ColdMs"], 512.0, places=5)  # the context size names the cell
        self.assertNotIn("NumSweepStagingBlocks", got)

    def test_reloads_at_once_are_averaged_inside_a_repeat(self) -> None:
        self.put_sweep(self.rows())
        res = self.run_build()
        cell = "NumSweepStagingBufRatioOneDotOneCtxTokensEightOneNineTwoReloadConcTwo"
        self.assertAlmostEqual(self.exact(res)[cell + "ReloadMs"], 512.0 * math.sqrt(1.2 * 1.8), places=5)
        self.assertEqual((self.printed(res)[cell + "Seeds"], self.printed(res)[cell + "Runs"]), ("5", "10"))

    def test_the_planned_cells_are_those_of_the_kit(self) -> None:
        cells = self.cfg["experiments"]["E13"]["cells"]
        one = [c for c in cells if c["x_reload_conc"] == "1"]
        self.assertEqual((len(cells), len(one)), (40, 28))  # 7 ratios x 4 sizes, and 3 x 2 with 2 and 4 at once
        self.assertEqual(sorted({c["x_buf_ratio"] for c in one}, key=float),
                         ["0.5", "0.75", "1.0", "1.1", "1.25", "1.5", "2.0"])
        self.assertEqual({(c["x_ctx_tokens"], c["x_reload_conc"]) for c in cells if c["x_reload_conc"] != "1"},
                         {(ctx, conc) for ctx in ("16384", "24576") for conc in ("2", "4")})
        self.put_sweep([sweep_row(rep, "2.0", 24576, conc=4, idx=idx) for rep in range(5) for idx in range(4)])
        res = self.run_build()
        self.assertEqual(len([m for m in res.missing_cells if m.startswith("E13")]), 39)
        self.assertNotIn("E13: buf_ratio=2.0, ctx_tokens=24576, reload_conc=4", res.missing_cells)

    def test_rows_from_another_host_type_get_one_line(self) -> None:
        self.put_sweep(self.rows(host=("g6.4xlarge", "L4-24GB")))
        res = self.run_build()
        self.assertIn("E13: OTHER HOST: the plan names instance_type g6.8xlarge, and 30 row(s) have g6.4xlarge",
                      res.notes)
        self.assertIn("NumSweepStagingBufRatioOneDotOneCtxTokensEightOneNineTwoReloadConcOneReloadMs",
                      self.printed(res))
        self.put_sweep(self.rows())
        self.assertFalse([n for n in self.run_build().notes if "OTHER HOST" in n])

    def test_rows_of_two_gpu_types_are_never_one_cell(self) -> None:
        rows = [sweep_row(rep, "1.0", 4096, host=("g6.8xlarge", "L4-24GB") if rep < 3 else ("g6e.2xlarge", "L40S-48GB"))
                for rep in range(5)]
        self.put_sweep(rows)
        new = loaders.load_new(self.results)
        self.assertEqual(sorted(len(c.runs) for c in new.of("E13")), [2, 3])  # two cells, by the GPU class
        with self.assertRaises(ValueError):
            self.run_build()
        res = self.run_build(keep_going=True)
        self.assertIn("E13", res.stopped)
        self.assertFalse([name for name in self.printed(res) if name.startswith("NumSweep")])

    def test_a_missing_repeat_stops(self) -> None:
        self.put_sweep([r for r in self.rows() if not (r["repeat"] == 3 and r["ctx_tokens"] == 4096)])
        with self.assertRaisesRegex(new_numbers.ReplicateError, "E13: 2 planned run.*42:r3"):
            self.run_build()

    def test_rows_without_end_cause_stop_the_sweep_and_not_the_memory_side(self) -> None:
        self.put_sweep(self.rows(end_cause=False))
        self.put("E03d", [density_row("E03d", s, mode="V2_teardown_noswap") for s in SEEDS])
        with self.assertRaisesRegex(failures.FailedRunError, "E13: 30 run.*no end_cause"):
            self.run_build()
        res = self.run_build(keep_going=True)
        self.assertEqual(list(res.stopped), ["E13"])
        self.assertRegex(res.stopped["E13"], "^FailedRunError: E13: 30 run.*no end_cause")
        got = self.printed(res)
        self.assertEqual(got["NumDenTeardownVms"], "256")
        self.assertFalse([name for name in got if name.startswith("NumSweep")])
        self.assertFalse([n for n in res.numbers if n["experiment"] == "E13"])


class TestOneStopDoesNotStopTheOthers(K1):
    def fill(self) -> None:
        self.put("E03d", [density_row("E03d", s, mode="V2_teardown_noswap") for s in SEEDS])
        self.put("E03c", [density_row("E03c", s, mode="V2_keepalive_noswap", end_cause="harness_error")
                          for s in SEEDS])

    def test_the_command_writes_the_good_experiment_and_names_the_stop(self) -> None:
        self.fill()
        out = self.root / "out"
        code = build.main(["--results", str(self.results), "--out", str(out), "--config", str(self.config_path()),
                           "--no-old", "--no-figures", "--resamples", "300"])
        self.assertEqual(code, 2)
        tex = (out / "numbers.tex").read_text(encoding="utf-8")
        self.assertIn("\\NumDenTeardownVms}{256}", tex)
        self.assertNotIn("KeepAlive", tex)
        report = (out / "build_report.txt").read_text(encoding="utf-8")
        self.assertIn("STOPPED experiments (no number of them is built, and the others are):\n"
                      "- E03c: FailedRunError: E03c: 5 run(s) failed", report)

    def test_without_keep_going_the_build_stops_and_writes_nothing(self) -> None:
        self.fill()
        out = self.root / "out"
        with self.assertRaises(failures.FailedRunError):
            build.build(self.results, out, config=self.config_path(), old=False, figs=False, resamples=300)
        self.assertFalse(out.exists())

    def test_a_file_that_breaks_the_contract_stops_its_folder_only(self) -> None:
        self.fill()
        bad = density_row("E04", 42, mode="V2_uffd_noswap")
        bad["kernel"] = "6.8.0-generic " + "-".join(["ip", "10", "0", "0", "1"])  # a host name, built from parts
        self.put("E04", [bad])
        with self.assertRaises(schema.RowError):
            loaders.load_new(self.results)
        new = loaders.load_new(self.results, keep_going=True)
        self.assertEqual(new.experiments(), ["E03c", "E03d"])
        self.assertRegex(new.stopped["E04"], "^RowError: .*leak")
        res = self.run_build(keep_going=True)
        self.assertEqual(sorted(res.stopped), ["E03c", "E04"])
        self.assertIn("E04: mode=V2_uffd_noswap (its rows were not read)", res.missing_cells)


class TestReplacedRun(K1):
    """A failed run stays in the rows, and its replacement from a later launch has the same key."""

    def fill(self) -> tuple[str, str]:
        rows = [density_row("E03d", s, mode="V2_teardown_noswap", n_ok=2048) for s in SEEDS]
        failed = density_row("E03d", 44, mode="V2_teardown_noswap", n_ok=16, end_cause="harness_error",
                             start_utc="2026-12-19T14:00:00Z")
        rows[2] = failed
        again = density_row("E03d", 44, mode="V2_teardown_noswap", n_ok=2040, start_utc="2026-12-19T18:00:00Z")
        self.put("E03d", rows)
        self.put("E03d", [again], name="density-relaunch.jsonl")
        return str(failed["run_id"]), str(again["run_id"])

    def test_two_rows_with_one_key_stop(self) -> None:
        self.fill()
        with self.assertRaisesRegex(loaders.DuplicateRowError, r"E03d: two rows have the same .*\(3/44\).*list "
                                                               "its run id in the config's runs with exclude"):
            self.run_build()
        with self.assertRaises(loaders.DuplicateRowError):  # a plain load still refuses them
            loaders.load_new(self.results)

    def test_the_excluded_row_makes_room(self) -> None:
        failed, again = self.fill()
        self.cfg["experiments"]["E03d"]["runs"] = {failed: {"reason": "the host lost its drive", "action": "exclude"}}
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual((got["NumDenTeardownVms"], got["NumDenTeardownVmsMin"], got["NumDenTeardownVmsMax"]),
                         ("2,046", "2,040", "2,048"))
        self.assertAlmostEqual(self.exact(res)["NumDenTeardownVms"], 2046.4, places=9)
        self.assertEqual((got["NumDenTeardownSeeds"], got["NumDenTeardownLeftOut"], got["NumDenTeardownFailed"]),
                         ("5", "0", "1"))
        note = [n for n in res.notes if failed in n]
        self.assertEqual(len(note), 1)
        self.assertIn(f"is excluded by the config, so run {again} stands in its place (end_cause=harness_error). "
                      "Reason in the config: the host lost its drive", note[0])

    def test_the_order_of_the_files_does_not_matter(self) -> None:
        failed, again = self.fill()
        old = self.results / "runs" / "E03d" / "density-relaunch.jsonl"
        old.rename(old.with_name("a-first.jsonl"))
        self.cfg["experiments"]["E03d"]["runs"] = {failed: {"reason": "the host lost its drive", "action": "exclude"}}
        self.assertEqual(self.printed(self.run_build())["NumDenTeardownVmsMin"], "2,040")

    def test_excluding_the_replacement_too_takes_the_replicate_out(self) -> None:
        failed, again = self.fill()
        self.cfg["experiments"]["E03d"]["runs"] = {
            failed: {"reason": "the host lost its drive", "action": "exclude"},
            again: {"reason": "the relaunch ran another build", "action": "exclude"}}
        got = self.printed(self.run_build())
        self.assertEqual((got["NumDenTeardownSeeds"], got["NumDenTeardownLeftOut"], got["NumDenTeardownFailed"]),
                         ("4", "1", "2"))


class TestRowDensity(K1):
    """The density is the ``density`` column of the run's row (the last line of its cell), never its ``n_ok``."""

    def rows(self, **odd: object) -> list[dict[str, object]]:
        return [density_row("E03c", s, mode="V2_keepalive_noswap", **(odd if s == 44 else {})) for s in SEEDS]

    def test_the_rows_density_is_taken_and_not_n_ok(self) -> None:
        """A kill at the target of 48: the harness sets its density back to 40, the wave before."""
        rows = self.rows(n_ok=48, density=40, end_cause="oom_kill", oom_kills=1, swap_full=0)
        # An earlier line of the cell keeps its own count: the line at 48 still says 48. Only the row counts.
        self.put("E03c", rows, own=[line for r in rows for line in own_lines(r, windows=((40, 0, ""), (48, 0, "")))])
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual((got["NumDenKeepAliveVms"], got["NumDenKeepAliveVmsMin"], got["NumDenKeepAliveVmsMax"]),
                         ("213", "40", "256"))
        self.assertAlmostEqual(self.exact(res)["NumDenKeepAliveVms"], (256 * 4 + 40) / 5, places=9)
        self.assertTrue([n for n in res.notes if "the density is 40, below the row's n_ok of 48 "
                                                 "(end_cause=oom_kill)" in n])

    def test_a_row_without_the_column_stops(self) -> None:
        self.put("E03c", self.rows(density=None))
        with self.assertRaisesRegex(schema.RowError, "the density needs the row's density and oom_kills columns. "
                                                     "n_ok is not the density"):
            self.run_build()

    def test_a_density_above_n_ok_stops(self) -> None:
        self.put("E03c", self.rows(n_ok=40, density=48))
        with self.assertRaisesRegex(schema.RowError, "the row's density of 48 is above its n_ok of 40"):
            self.run_build()

    def test_a_kill_between_the_two_reads_at_the_end(self) -> None:
        """The row says target_reached, oom_kills 1 and density 32 of 32. The wave before the kill is 24."""
        rows = self.rows(n_ok=32, density=32, oom_kills=1)
        own = [line for r in rows for line in own_lines(r, windows=((8, 0, ""), (16, 0, ""), (24, 0, ""), (32, 0, "")))]
        self.put("E03c", rows, own=own)
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual((got["NumDenKeepAliveVms"], got["NumDenKeepAliveVmsMin"]), ("210", "24"))
        self.assertAlmostEqual(self.exact(res)["NumDenKeepAliveVms"], (256 * 4 + 24) / 5, places=9)
        note = [n for n in res.notes if "KILL AT THE END" in n]
        self.assertEqual(len(note), 1)
        self.assertIn(str(rows[2]["run_id"]), note[0])
        self.assertIn("so the row's density of 32 is one wave too high. The density is the last milestone with no "
                      "kill: 24", note[0])

    def test_that_corner_stops_where_the_milestones_cannot_show_the_wave(self) -> None:
        rows = self.rows(n_ok=32, density=32, oom_kills=1)
        self.put("E03c", rows)  # no line of the run in a harness CSV
        with self.assertRaisesRegex(schema.RowError, str(rows[2]["run_id"]) + ".*cannot show the wave of the kill: "
                                                     "no line of the run is in a harness CSV beside the row"):
            self.run_build()
        rows = self.rows(n_ok=8, density=8, oom_kills=1)  # a fleet of one wave: no milestone before the kill
        self.put("E03c", rows, own=[line for r in rows for line in own_lines(r, windows=((8, 0, ""),))])
        with self.assertRaisesRegex(schema.RowError, "no line with no kill stands below the size of 8"):
            self.run_build()

    def test_a_kill_and_then_a_stop_signal_is_a_failed_run(self) -> None:
        """The row says harness_error, oom_kills 1 and density 32 of 32. Its density is in no number."""
        rows = self.rows(n_ok=32, density=32, oom_kills=1, end_cause="harness_error")
        self.put("E03c", rows)
        with self.assertRaisesRegex(failures.FailedRunError, "end_cause=harness_error, oom_kills=1 with "
                                                             "end_cause=harness_error: only a run that ended "
                                                             "oom_kill or target_reached has a density after a kill"):
            self.run_build()
        self.cfg["experiments"]["E03c"]["runs"] = {
            str(rows[2]["run_id"]): {"reason": "stopped by a signal after a kill", "action": "exclude"}}
        got = self.printed(self.run_build())
        self.assertEqual((got["NumDenKeepAliveVmsMin"], got["NumDenKeepAliveSeeds"], got["NumDenKeepAliveLeftOut"],
                          got["NumDenKeepAliveFailed"]), ("256", "4", "1", "1"))

    def test_a_kill_with_another_end_of_the_density_rule_is_a_failed_run_too(self) -> None:
        self.put("E03c", self.rows(oom_kills=2, end_cause="admission_timeout"))
        with self.assertRaisesRegex(failures.FailedRunError, "oom_kills=2 with end_cause=admission_timeout"):
            self.run_build()

    def test_a_run_with_no_kill_keeps_its_density_under_every_valid_end(self) -> None:
        self.put("E03c", self.rows(n_ok=100, density=96, end_cause="admission_timeout"))
        self.assertEqual(self.printed(self.run_build())["NumDenKeepAliveVmsMin"], "96")


class TestRewakeBounds(K1):
    """The count at a bound: the last window with re-wakes within the bound, before the first one above it."""

    def rows(self, **kw: object) -> list[dict[str, object]]:
        base = {"n_ok": 909, "end_cause": "oom_kill", "swap_full": 1, "oom_kills": 1}
        return [density_row("E01", s, mode="S_swap_golden", gb=32, **{**base, **kw}) for s in SEEDS]

    def counts(self, rows, **kw: object) -> tuple[str, str]:
        self.put_swap(rows, **kw)
        got = self.printed(self.run_build())
        cell = "NumDenSwapSizeSwapGbThreeTwoFdLimitFourZeroNineSix"
        return got.get(cell + "RewakeSecVms", "none"), got.get(cell + "RewakeTenthSecVms", "none")

    def test_the_first_window_above_the_bound_gives_0(self) -> None:
        self.assertEqual(self.counts(self.rows(), windows=((300, 2, 150.0), (600, 2, 50.0))), ("600", "0"))

    def test_a_window_with_no_rewake_neither_ends_nor_raises_the_count(self) -> None:
        windows = ((300, 2, 50.0), (400, 0, ""), (500, 1, 90.0), (600, 0, ""), (700, 4, 2000.0), (800, 2, 10.0))
        self.assertEqual(self.counts(self.rows(), windows=windows), ("500", "500"))

    def test_the_end_line_is_a_window_only_when_the_run_reached_its_target(self) -> None:
        stopped = self.counts(self.rows(), windows=((300, 2, 50.0),), end=(64, 90.0))
        self.assertEqual(stopped, ("300", "300"))  # the re-wakes of the end line came during or after the stop
        reached = self.rows(end_cause="target_reached", oom_kills=0, swap_full=0)
        self.assertEqual(self.counts(reached, windows=((300, 2, 50.0),), end=(64, 90.0)), ("909", "909"))

    def test_a_milestone_above_the_runs_density_is_no_window(self) -> None:
        rows = self.rows(density=800)  # the harness set the density back after the milestone at 900 was written
        windows = ((300, 2, 50.0), (800, 2, 60.0), (900, 2, 70.0))
        self.assertEqual(self.counts(rows, windows=windows), ("800", "800"))

    def test_no_milestone_line_stops(self) -> None:
        self.put("E01", self.rows())
        with self.assertRaisesRegex(schema.RowError, "the counts at the re-wake bounds need the run's milestone "
                                                     "lines.*no such file holds a line of the run"):
            self.run_build()

    def test_a_window_with_rewakes_and_no_p95_stops(self) -> None:
        self.put_swap(self.rows(), windows=((300, 2, ""),))
        with self.assertRaisesRegex(schema.RowError, "a window with 2 re-wake.s. has no count or no "
                                                     "rewake_win_p95_ms"):
            self.run_build()


class TestSettledLimit(K1):
    """The descriptor limit that the hosts settle stands once in the config."""

    def cells(self) -> list[dict]:
        return new_numbers.load_config(self.config_path()).experiments["E01"]["cells"]

    def test_one_value_in_one_place(self) -> None:
        self.assertEqual(json.dumps(self.cfg["experiments"]["E01"]).count("4096"), 1)
        self.assertEqual(self.cfg["experiments"]["E01"]["settled"], {"fd_limit": "4096"})
        cells = self.cells()
        self.assertEqual(len(cells), 9)
        self.assertEqual([c["x_fd_limit"] for c in cells], ["4096"] * 7 + ["65536"] * 2)

    def test_another_settled_limit_moves_every_cell(self) -> None:
        self.cfg["experiments"]["E01"]["settled"]["fd_limit"] = "65536"
        cells = self.cells()
        self.assertEqual(len(cells), 7)  # the two cells at 65,536 are two of the seven: no cell runs twice
        self.assertEqual({c["x_fd_limit"] for c in cells}, {"65536"})
        rows = [density_row("E01", s, mode="S_swap_golden", gb=32, fd=65536, end_cause="oom_kill", swap_full=1)
                for s in SEEDS]
        self.put_swap(rows)
        res = self.run_build()
        self.assertEqual(len([m for m in res.missing_cells if m.startswith("E01")]), 6)
        self.assertFalse([n for n in res.notes if "list of planned cells does not name it" in n])

    def test_a_name_that_is_not_settled_and_a_value_that_no_cell_uses(self) -> None:
        self.cfg["experiments"]["E01"]["cells"][0]["x_fd_limit"] = "@lowest"
        with self.assertRaisesRegex(new_numbers.ConfigError, "a planned cell names @lowest"):
            self.cells()
        self.cfg["experiments"]["E01"]["cells"][0]["x_fd_limit"] = "@fd_limit"
        self.cfg["experiments"]["E01"]["settled"]["other"] = "1"
        with self.assertRaisesRegex(new_numbers.ConfigError, r"no planned cell uses the settled value\(s\) \['other'\]"):
            self.cells()


class TestModeHooks(K1):
    """A row of a mode that is not built in counts only with hook_errors at 0 and hook_calls above 0."""

    def rows(self, **bad: object) -> list[dict[str, object]]:
        return [density_row("E03c", s, mode="V2_keepalive_noswap",
                            **{"hook_calls": 33, "hook_errors": 0, **(bad if s == 45 else {})}) for s in SEEDS]

    def test_good_hooks_count(self) -> None:
        self.put("E03c", self.rows())
        self.assertEqual(self.printed(self.run_build())["NumDenKeepAliveSeeds"], "5")

    def test_a_hook_error_is_refused_though_the_run_reached_its_target(self) -> None:
        self.put("E03c", self.rows(hook_errors=33))
        with self.assertRaisesRegex(failures.FailedRunError,
                                    r"E03c: 1 run.*failed \(hook_errors=33 \(a hook of the mode failed"):
            self.run_build()

    def test_no_hook_call_is_refused(self) -> None:
        self.put("E03c", self.rows(hook_calls=0))
        with self.assertRaisesRegex(failures.FailedRunError, r"hook_calls=0 \(no hook of the mode ran"):
            self.run_build()

    def test_one_column_without_the_other_cannot_be_judged(self) -> None:
        self.assertEqual(failures.hook_failure({"hook_errors": 0}),
                         ["no number in hook_calls or in hook_errors, so the build cannot tell whether the mode's "
                          "hooks ran"])
        self.assertEqual(len(failures.hook_failure({"hook_calls": 5, "hook_errors": "many"})), 1)

    def test_a_built_in_row_has_no_hook_column(self) -> None:
        self.assertEqual(failures.hook_failure({"n_ok": 8}), [])
        self.assertEqual(failures.hook_failure({"hook_calls": "", "hook_errors": ""}), [])  # a CSV of both kinds
        self.assertEqual(failures.hook_failure({"hook_calls": 12, "hook_errors": 0}), [])

    def test_the_report_lists_the_refused_row_and_the_excluded_one(self) -> None:
        rows = self.rows(hook_errors=2)
        self.put("E03c", rows)
        self.put("E03d", [density_row("E03d", s, mode="V2_teardown_noswap") for s in SEEDS])
        res = self.run_build(keep_going=True)
        self.assertRegex(res.stopped["E03c"], "run " + str(rows[3]["run_id"]) + r" .*hook_errors=2")
        self.assertEqual(self.printed(res)["NumDenTeardownVms"], "256")
        self.cfg["experiments"]["E03c"]["runs"] = {
            str(rows[3]["run_id"]): {"reason": "two hooks of the mode failed", "action": "exclude"}}
        res = self.run_build()
        got = self.printed(res)
        self.assertEqual((got["NumDenKeepAliveSeeds"], got["NumDenKeepAliveLeftOut"], got["NumDenKeepAliveFailed"]),
                         ("4", "1", "1"))
        self.assertTrue([n for n in res.notes if "is excluded: failed (hook_errors=2" in n])


class TestPlannedCells(K1):
    def test_every_planned_cell_with_no_row_is_listed(self) -> None:
        rows = [density_row("E01", s, mode="S_swap_golden", gb=gb, end_cause="oom_kill", swap_full=1)
                for s in SEEDS for gb in (8, 32)]
        self.put_swap(rows)
        res = self.run_build()
        self.assertEqual([m for m in res.missing_cells if m.startswith("E01")], [
            "E01: swap_gb=0, fd_limit=4096", "E01: swap_gb=48, fd_limit=4096", "E01: swap_gb=64, fd_limit=4096",
            "E01: swap_gb=96, fd_limit=4096", "E01: swap_gb=128, fd_limit=4096", "E01: swap_gb=32, fd_limit=65536",
            "E01: swap_gb=96, fd_limit=65536"])
        # An experiment of the kit with no row at all is listed too, and one without a list is not.
        self.assertIn("E03d: mode=V2_teardown_noswap (the experiment has no row)", res.missing_cells)
        self.assertIn("E06: fd_limit=1048576 (the experiment has no row)", res.missing_cells)
        self.assertFalse([m for m in res.missing_cells if m.startswith("E12")])

    def test_a_cell_outside_the_list_gets_a_note(self) -> None:
        rows = [density_row("E01", s, mode="S_swap_golden", gb=16, end_cause="oom_kill", swap_full=1) for s in SEEDS]
        self.put_swap(rows)
        res = self.run_build()
        self.assertIn("E01 SwapGbOneSixFdLimitFourZeroNineSix: the cell has rows, and the config's list "
                      "of planned cells does not name it", res.notes)

    def test_the_report_and_the_command_say_it(self) -> None:
        self.put("E03d", [density_row("E03d", s, mode="V2_teardown_noswap") for s in SEEDS])
        out = self.root / "out"
        build.build(self.results, out, config=self.config_path(), old=False, figs=False, resamples=300)
        report = (out / "build_report.txt").read_text(encoding="utf-8")
        self.assertIn("Planned cells with no row:\n- E01: swap_gb=0, fd_limit=4096 (the experiment has no row)\n",
                      report)
        self.assertNotIn("- E03d: mode", report)


class TestNumbersFile(K1):
    def test_every_macro_has_its_value_source_and_count(self) -> None:
        rows = [density_row("E03d", s, mode="V2_teardown_noswap", n_ok=1200 if s == 44 else 2048,
                            thaw_p50_ms=30.0 * f(s)) for s in SEEDS]
        self.put("E03d", rows)
        out = self.root / "out"
        summary = build.build(self.results, out, config=self.config_path(), old=False, figs=False, resamples=300)
        with (out / build.NUMBERS_FILE).open(newline="", encoding="utf-8") as fh:
            table = {r["macro"]: r for r in csv.DictReader(fh)}
        self.assertEqual(len(table), summary["new"])
        tex = (out / "numbers.tex").read_text(encoding="utf-8")
        for name, row in table.items():
            self.assertIn(f"\\{name}}}{{{row['printed']}}}", tex)
        mean = table["NumDenTeardownVms"]
        self.assertEqual((mean["experiment"], mean["cell"], mean["metric"], mean["statistic"], mean["printed"],
                          mean["replicates"]), ("E03d", "Teardown", "n_ok", "mean", "1,878", "5"))
        self.assertEqual(float(mean["value"]), 1878.4)  # the value before rounding, exactly
        self.assertEqual(sorted(mean["source"].split(":")[1].split(",")), sorted(str(r["run_id"]) for r in rows))
        self.assertTrue(mean["source"].startswith("results/runs/E03d/density.jsonl:"))
        thaw = table["NumDenTeardownThawPFiveZeroMs"]
        self.assertEqual(thaw["statistic"], "geometric mean")
        self.assertAlmostEqual(float(thaw["value"]), 30.0, places=5)
        self.assertRegex(thaw["value"], r"^\d\.\d{16}e[+-]\d\d$")
        self.assertEqual(table["NumDenTeardownSeeds"]["value"], "5")

    def test_the_cell_figure_is_drawn_with_long_cell_names(self) -> None:
        rows = [density_row("E01", s, mode="S_swap_golden", gb=gb, end_cause="oom_kill", swap_full=1)
                for s in SEEDS for gb in (64, 128)]
        self.put_swap(rows)
        out = self.root / "out"
        summary = build.build(self.results, out, config=self.config_path(), old=False, resamples=300, svg=True,
                              keep_going=True)
        self.assertEqual(summary["not_drawn"], {})
        svg = (out / "figures" / "fig_cells_E01_single.svg").read_text(encoding="utf-8")
        self.assertIn("128 / 4096", svg)  # the factor values, where the name tokens do not fit
        self.assertTrue((out / "figures" / "fig_cells_E01_double.pdf").is_file())

    def test_no_new_row_no_file(self) -> None:
        (self.results / "runs").mkdir(parents=True)
        out = self.root / "out"
        build.build(self.results, out, config=self.config_path(), old=False, figs=False)
        self.assertFalse((out / build.NUMBERS_FILE).exists())


if __name__ == "__main__":
    unittest.main()
