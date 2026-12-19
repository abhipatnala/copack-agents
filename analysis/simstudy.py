"""Build the numbers of the eviction order's simulator study from its result file.

    python -m analysis.simstudy --results results --out <folder>

The result file is ``results/kv-sim-study46/rows.csv``: one row for each run
of the simulator matrix (``benchmarks/kv_sim_matrix.py --cells study46``).
``results/kv-sim-study46/README.md`` names the command that makes the rows.
The simulator's own rows are a JSONL file with more columns. This command
copies the columns of ``RESULT_COLUMNS`` into the result file:

    python -m analysis.simstudy --export rows.jsonl --results results

The build writes ``numbers_sim.tex`` (one ``\\newcommand`` for each macro,
``\\NumSim...``) and ``numbers_sim.csv`` (for each macro its printed and its
unrounded value, the rows that it reads and its formula).

Words of the study, as the code has them:

- A *setting* is a workload (``cell_label``), a size of the CPU tier
  (``cpu_kv_gb``) and a queue order (``sched``: ``fcfs`` is arrival order,
  ``vft`` is the simulator's priority order). The study has 23 pairs of a
  workload and a tier size, so 46 settings.
- *Session ends published* is the column ``setting``: ``B`` means that the
  driver publishes the phase CLOSED for an agent after its last turn, and
  ``A`` means that it does not.
- A *miss* is a block of the CPU tier that a turn reads back from the drive
  (``nvme_hit_blocks``). The simulator reads nothing from a drive: a miss
  costs a fixed time, so a count of misses is no claim on time.
- *Our order* is the level ``phase_eta_v1``. The references are ``lru`` and
  ``closed_only`` (LRU that evicts the blocks of closed sessions first).

Two measures, each for one setting:

- *Fewer misses*: for each seed, (ours - reference) / reference, from the
  two live runs of that seed. The value is the mean over the seeds. Its
  interval is a 95% percentile bootstrap of that mean: ``RESAMPLES`` draws
  with ``random.Random(BOOT_SEED)``, the method of the study's own tables.
  Our order has fewer misses in a setting if the interval is below 0, more
  if it is above 0, and shows no difference if the interval holds 0.
- *Share of the miss gap*: on the stream of the LRU run of a seed, the gap
  is LRU's misses less the least count of misses that an offline replay of
  that stream of equal blocks can reach (``own_stream_min_misses``). The
  share is (LRU's misses - the misses of an order replayed on that same
  stream) / gap, and the value is the mean over the seeds with a gap. It
  is a count of blocks on one run's stream, not a bound in bytes or time.

A setting that lacks a seed of a level, a row with no number, and a result
file that is not there stop the command with exit code 2.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from . import naming, pilot_export

STUDY_DIR, ROWS_FILE = "kv-sim-study46", "rows.csv"
RESULT_COLUMNS = ("study", "cell_label", "trace", "shape", "fleet_n", "cpu_kv_gb", "sched", "setting", "evict", "seed",
                  "nvme_hit_blocks", "own_stream_min_misses", "own_stream_lru_misses", "own_stream_closed_only_misses",
                  "own_stream_phase_eta_v1_misses", "capacity_blocks", "close_on_exit", "publish_deadline", "model", "commit", "dirty")
NUMBERS_COLUMNS = ("macro", "printed", "value", "file", "rows", "row_count", "formula", "what")
OURS, LRU, CLOSED_FIRST = "phase_eta_v1", "lru", "closed_only"
RESAMPLES, BOOT_SEED = 10000, 1
BASE = ("base", "3.0")  # the base setting: the base workload and a CPU tier of 3.0 GiB
ORDERS = (("fcfs", "Arrival", "arrival order"), ("vft", "Priority", "priority order"))
# The three references of the paper's table: the name token, the reference level, the column ``setting``, the words.
REFERENCES = (("EndsLru", LRU, "B", "LRU, session ends published"),
              ("NoEndLru", LRU, "A", "LRU, no session end published"),
              ("EndsClosedFirst", CLOSED_FIRST, "B", "LRU with closed sessions first, session ends published"))
# The study's name of a workload, in words for a sentence.
WORKLOADS = {
    "base": "the base workload", "longtool5": "tool times five times as long", "longtool20": "tool times twenty times as long",
    "burst0": "all agents arriving at once", "waves": "agents arriving in waves", "fleet48": "48 agents",
    "T1": "the trace T1", "T2": "the trace T2", "T5": "the trace T5", "T3n64": "the trace T3 with 64 agents",
    "bimodal": "alternating tool times", "heavytail": "heavy-tailed tool times", "idleshort": "short human waits",
    "idlemix": "mixed human waits"}


class SimError(ValueError):
    """The result file of the simulator study does not give a macro its value."""


def export_rows(jsonl: Path | str, results_dir: Path | str) -> int:
    """Copy the columns of ``RESULT_COLUMNS`` from the simulator's rows into the result file. Returns the count of rows."""
    rows = []
    with Path(jsonl).open(encoding="utf-8") as fh:
        for line in fh:
            raw = json.loads(line)
            extra = dict(part.split("=", 1) for part in str(raw.get("cell_extra", "")).split(";") if "=" in part)
            row = {c: raw.get(c, extra.get(c, "")) for c in RESULT_COLUMNS}
            row["study"] = "study46"
            rows.append(row)
    if not rows:
        raise SimError(f"{jsonl} holds no row")
    rows.sort(key=lambda r: (str(r["cell_label"]), float(r["cpu_kv_gb"]), str(r["sched"]), str(r["setting"]), str(r["evict"]),
                             int(r["seed"])))
    try:
        pilot_export._check(ROWS_FILE, rows)  # the leak rule, 12 digits in a row, a path
    except pilot_export.ExportError as e:
        raise SimError(str(e)) from e
    folder = Path(results_dir) / STUDY_DIR
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ROWS_FILE).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(RESULT_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def read_rows(results_dir: Path | str) -> list[dict[str, str]]:
    path = Path(results_dir) / STUDY_DIR / ROWS_FILE
    if not path.is_file():
        raise SimError(f"the result file results/{STUDY_DIR}/{ROWS_FILE} does not exist")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def interval(xs: list[float]) -> tuple[float, float]:
    """The 95% percentile bootstrap interval of the mean of ``xs``."""
    rng = random.Random(BOOT_SEED)
    k = len(xs)
    means = sorted(sum(rng.choices(xs, k=k)) / k for _ in range(RESAMPLES))
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def _int(row: dict[str, str], column: str) -> int:
    try:
        return int(row[column])
    except (KeyError, ValueError):
        raise SimError(f"a row of {ROWS_FILE} has no whole number in {column} ({row.get('cell_label')}, {row.get('cpu_kv_gb')} GiB, "
                       f"{row.get('sched')}, {row.get('setting')}, {row.get('evict')}, seed {row.get('seed')})") from None


class Study:
    """The rows by setting, level and seed, and the two measures."""

    def __init__(self, rows: list[dict[str, str]]) -> None:
        if not rows:
            raise SimError(f"{ROWS_FILE} holds no row")
        self.by: dict[tuple[str, str, str, str, str], dict[int, dict[str, str]]] = {}
        for r in rows:
            key = (r["cell_label"], r["cpu_kv_gb"], r["sched"], r["setting"], r["evict"])
            seed = _int(r, "seed")
            if seed in self.by.setdefault(key, {}):
                raise SimError(f"{ROWS_FILE} has two rows for {key}, seed {seed}")
            self.by[key][seed] = r
        self.seeds = sorted({s for runs in self.by.values() for s in runs})
        self.settings = sorted({k[:3] for k in self.by}, key=lambda k: (k[0], float(k[1]), k[2]))
        self.rows = len(rows)

    def runs(self, setting: tuple[str, str, str], ends: str, level: str) -> dict[int, dict[str, str]]:
        runs = self.by.get((*setting, ends, level), {})
        if sorted(runs) != self.seeds:
            raise SimError(f"{ROWS_FILE}: the setting {setting} with setting={ends} lacks a seed of the level {level}")
        return runs

    def fewer(self, setting: tuple[str, str, str], ends: str, reference: str) -> tuple[float, float, float]:
        """Ours against a reference in one setting: the mean relative difference in misses, and its interval."""
        ours, ref = self.runs(setting, ends, OURS), self.runs(setting, ends, reference)
        rel = []
        for s in self.seeds:
            a, b = _int(ours[s], "nvme_hit_blocks"), _int(ref[s], "nvme_hit_blocks")
            rel.append((a - b) / b if b else 0.0)
        return sum(rel) / len(rel), *interval(rel)

    def gap_share(self, setting: tuple[str, str, str], ends: str, level: str) -> tuple[float, int]:
        """The share of the miss gap that a level closes on the streams of the LRU runs, and the seeds with a gap."""
        shares = []
        for s, r in sorted(self.runs(setting, ends, LRU).items()):
            lru, least = _int(r, "own_stream_lru_misses"), _int(r, "own_stream_min_misses")
            if lru > least:
                shares.append((lru - _int(r, f"own_stream_{level}_misses")) / (lru - least))
        if not shares:
            raise SimError(f"{ROWS_FILE}: no LRU run of the setting {setting} with setting={ends} has a gap")
        return sum(shares) / len(shares), len(shares)


def names(settings: list[tuple[str, str, str]]) -> str:
    """Settings in words: the workload, the tier size, and the queue order or orders."""
    if not settings:
        return "none"
    by_pair: dict[tuple[str, str], list[str]] = {}
    for label, tier, sched in settings:
        if label not in WORKLOADS:
            raise SimError(f"the workload {label} has no words in WORKLOADS")
        by_pair.setdefault((label, tier), []).append(sched)
    words = dict((s, w) for s, _, w in ORDERS)
    return "; ".join(f"{WORKLOADS[label]} at {float(tier):.1f} GiB ("
                     + ("both queue orders" if len(scheds) == len(ORDERS) else ", ".join(words[s] for s in scheds)) + ")"
                     for (label, tier), scheds in by_pair.items())


def build(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Every macro of the study, in the order of the paper's table."""
    st = Study(rows)
    out: list[dict[str, str]] = []
    file = f"{STUDY_DIR}/{ROWS_FILE}"

    def add(name: str, value: float | str, decimals: int, picked: str, count: int, formula: str, what: str) -> None:
        text = value if isinstance(value, str) else naming.fmt_value(value, decimals)
        out.append({"macro": "NumSim" + name, "printed": text, "value": value if isinstance(value, str) else format(value, ".10g"),
                    "file": file, "rows": picked, "row_count": str(count), "formula": formula, "what": what})

    n_seeds, n_set = len(st.seeds), len(st.settings)
    base_runs = st.runs((*BASE, "fcfs"), "A", LRU)
    add("Settings", n_set, 0, "every row", st.rows, "count of distinct (cell_label, cpu_kv_gb, sched)", "settings of the study")
    add("Pairs", len({s[:2] for s in st.settings}), 0, "every row", st.rows, "count of distinct (cell_label, cpu_kv_gb)",
        "pairs of a workload and a size of the CPU tier")
    add("Seeds", n_seeds, 0, "every row", st.rows, "count of distinct seed", "seeds of each setting")
    add("SeedFirst", st.seeds[0], 0, "every row", st.rows, "min(seed)", "the first seed")
    add("SeedLast", st.seeds[-1], 0, "every row", st.rows, "max(seed)", "the last seed")
    add("Runs", st.rows, 0, "every row", st.rows, "count of rows", "runs of the simulator in the result file")
    add("BaseAgents", _int(base_runs[st.seeds[0]], "fleet_n"), 0, f"cell_label={BASE[0]}; cpu_kv_gb={BASE[1]}; sched=fcfs; setting=A; "
        f"evict={LRU}; seed={st.seeds[0]}", 1, "value(fleet_n)", "agents of the base setting")
    add("BaseTierGib", float(BASE[1]), 1, f"cell_label={BASE[0]}", st.rows, "the base setting's cpu_kv_gb",
        "the CPU tier of the base setting, GiB")
    for token, reference, ends, words in REFERENCES:
        picked = f"setting={ends}; evict in {OURS}|{reference}"
        results = {s: st.fewer(s, ends, reference) for s in st.settings}
        groups = {"Fewer": [s for s, (_, _, hi) in results.items() if hi < 0],
                  "NoDiff": [s for s, (_, lo, hi) in results.items() if lo <= 0 <= hi],
                  "More": [s for s, (_, lo, _) in results.items() if lo > 0]}
        rule = {"Fewer": "the interval is below 0", "NoDiff": "the interval holds 0", "More": "the interval is above 0"}
        n_rows = 2 * n_seeds * n_set
        for group, members in groups.items():
            add(f"{token}{group}", len(members), 0, picked, n_rows,
                f"count of settings where {rule[group]}; the interval is the 95% bootstrap of the mean over the seeds of "
                f"(ours - reference) / reference in nvme_hit_blocks, {RESAMPLES} draws, seed {BOOT_SEED}",
                f"against {words}: settings where our order has {'no difference' if group == 'NoDiff' else group.lower() + ' misses'}")
        for group in ("NoDiff", "More"):
            add(f"{token}{group}Names", names(groups[group]), 0, picked, n_rows, f"the settings of {token}{group}, in words",
                f"against {words}: the settings where our order has {'no difference' if group == 'NoDiff' else 'more misses'}")
        if groups["More"]:
            more = [results[s] for s in groups["More"]]
            add(f"{token}MorePctMin", 100 * min(m for m, _, _ in more), 1, picked, n_rows, "100 * min over those settings of the mean",
                f"against {words}: by how much our order has more misses in those settings, %, the smallest")
            add(f"{token}MorePctMax", 100 * max(m for m, _, _ in more), 1, picked, n_rows, "100 * max over those settings of the mean",
                "the same, the largest")
            add(f"{token}MoreIntervalLowPctMin", 100 * min(lo for _, lo, _ in more), 1, picked, n_rows,
                "100 * min over those settings of the interval's lower end", "the same settings: the smallest lower end of an interval, %")
        for sched, order, order_words in ORDERS:
            mean, lo, hi = results[(*BASE, sched)]
            cell = f"cell_label={BASE[0]}; cpu_kv_gb={BASE[1]}; sched={sched}; {picked}"
            add(f"{token}Base{order}Pct", -100 * mean, 1, cell, 2 * n_seeds,
                "-100 * mean over the seeds of (ours - reference) / reference in nvme_hit_blocks",
                f"against {words}: by how much our order lowered the misses in the base setting under {order_words}, %")
            add(f"{token}Base{order}PctLow", -100 * hi, 1, cell, 2 * n_seeds, "-100 * the upper end of the interval of that mean",
                "the same: the lower end of the 95% bootstrap interval, %")
            add(f"{token}Base{order}PctHigh", -100 * lo, 1, cell, 2 * n_seeds, "-100 * the lower end of the interval of that mean",
                "the same: the upper end of the 95% bootstrap interval, %")
    # The share of the miss gap, on the streams of the LRU runs of the base setting.
    shares = []
    formula = ("100 * mean over the seeds with a gap of (own_stream_lru_misses - own_stream_{level}_misses) / "
               "(own_stream_lru_misses - own_stream_min_misses)")
    for ends, token, words in (("A", "NoEnd", "no session end published"), ("B", "Ends", "session ends published")):
        for sched, order, order_words in ORDERS:
            cell = f"cell_label={BASE[0]}; cpu_kv_gb={BASE[1]}; sched={sched}; setting={ends}; evict={LRU}"
            for level, who, who_words in ((OURS, "", "our order"), (CLOSED_FIRST, "ClosedFirst", "LRU with closed sessions first")):
                share, with_gap = st.gap_share((*BASE, sched), ends, level)
                if level == OURS:
                    shares.append(share)
                add(f"GapShare{who}{token}{order}Pct", 100 * share, 1, cell, with_gap, formula.replace("{level}", level),
                    f"base setting, {words}, {order_words}: the share of the gap between LRU's misses and the offline least count "
                    f"on the LRU run's stream that {who_words} closes on that stream, %")
    add("GapSharePctMin", 100 * min(shares), 0, f"cell_label={BASE[0]}; cpu_kv_gb={BASE[1]}; evict={LRU}", 4 * n_seeds,
        "min of the four GapShare...Pct of our order", "the smallest of those four shares of our order, %")
    add("GapSharePctMax", 100 * max(shares), 0, f"cell_label={BASE[0]}; cpu_kv_gb={BASE[1]}; evict={LRU}", 4 * n_seeds,
        "max of the four GapShare...Pct of our order", "the largest of those four shares of our order, %")
    seen: set[str] = set()
    for n in out:
        if n["macro"] in seen or not n["macro"].isalpha():
            raise SimError(f"{n['macro']}: a macro name has letters only and is used once")
        seen.add(n["macro"])
    return out


def render_tex(numbers: list[dict[str, str]]) -> str:
    head = (f"% Numbers of the simulator study. Made by `python -m analysis.simstudy` from results/{STUDY_DIR}/{ROWS_FILE}.\n"
            "% Do not edit: change the result file, and build again.\n")
    return head + "".join(f"\\newcommand{{\\{n['macro']}}}{{{n['printed']}}}% src=results/{n['file']}\n"
                          for n in sorted(numbers, key=lambda n: n["macro"]))


def write(numbers: list[dict[str, str]], out_dir: Path | str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "numbers_sim.tex").write_text(render_tex(numbers), encoding="utf-8")
    with (out_dir / "numbers_sim.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(NUMBERS_COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(numbers, key=lambda n: n["macro"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results", help=f"the results folder that holds {STUDY_DIR}/")
    ap.add_argument("--out", help="the folder for numbers_sim.tex and numbers_sim.csv")
    ap.add_argument("--export", metavar="JSONL", help="write the result file from the simulator's rows, and build nothing")
    args = ap.parse_args(argv)
    try:
        if args.export:
            print(f"results/{STUDY_DIR}/{ROWS_FILE}: {export_rows(args.export, args.results)} rows")
            return 0
        if not args.out:
            ap.error("--out is needed for a build")
        numbers = build(read_rows(args.results))
    except SimError as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    write(numbers, args.out)
    print(f"numbers_sim.tex: {len(numbers)} macros from results/{STUDY_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
