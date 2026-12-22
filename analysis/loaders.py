"""Loaders: the old result files of df43d56, new contract rows, and two side files.

Old files sit directly in ``results/`` and have no provenance. Each value read
from them keeps the id of its row: the line number for CSV (the header is line
1) and the list index or key for JSON.

New rows sit under ``results/runs/<experiment_id>/`` as CSV or JSONL and pass
``schema.read_rows`` first. ``DRY`` rows and rows with ``host_class`` = ``test``
are dropped (contract 2.3). Rows are then grouped into cells and seeds. Two
rows with the same experiment, cell and seed are an error.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import schema

RAW_DIR_NAME = "raw"


def refuse_raw(path: Path | str) -> None:
    """No number of the paper comes from a raw log folder (``raw/runs/<experiment id>/``).

    Raw logs are not checked against the leak rule and are never committed.
    Every reader of this module takes files under ``results/`` only and
    refuses a path with a folder named ``raw`` in it.
    """
    if RAW_DIR_NAME in Path(path).parts:
        raise schema.RowError(f"{Path(path).name}: the path lies in a raw log folder, and no number of the paper "
                              "comes from raw logs")


# ------------------------------------------------------------------ old files


@dataclass
class OldDataset:
    """One old results file: rows by key, and the row id of each key."""

    file: str  # path inside the repo, such as results/vllm_t4_14b.csv
    rows: dict[object, dict[str, object]]
    ids: dict[object, str]

    def src(self, *keys: object) -> str:
        """``<file>:<rows>`` for the macro comment. No rows means the whole file."""
        ids = [self.ids[k] for k in keys if self.ids[k]]
        return self.file + (":" + ",".join(ids) if ids else "")


def _need(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"old results file is missing: results/{path.name}")
    return path


def _csv_rows(path: Path) -> list[tuple[int, dict[str, str]]]:
    with _need(path).open(newline="", encoding="utf-8") as f:
        return [(n, row) for n, row in enumerate(csv.DictReader(f), 2)]


def _keyed(path: Path, keyf) -> OldDataset:
    rows: dict[object, dict[str, object]] = {}
    ids: dict[object, str] = {}
    for n, row in _csv_rows(path):
        k = keyf(row)
        if k in rows:
            raise ValueError(f"results/{path.name}: lines {ids[k]} and {n} have the same key {k!r}")
        rows[k], ids[k] = dict(row), str(n)
    return OldDataset(f"results/{path.name}", rows, ids)


def _last_per_mode(path: Path) -> OldDataset:
    """Density CSV: one row per milestone. The last row of a mode is its final state."""
    rows: dict[object, dict[str, object]] = {}
    ids: dict[object, str] = {}
    for n, row in _csv_rows(path):
        rows[row["mode"]], ids[row["mode"]] = dict(row), str(n)
    return OldDataset(f"results/{path.name}", rows, ids)


def _json_list(path: Path, keyf, items=None, prefix: str = "") -> OldDataset:
    data = json.loads(_need(path).read_text(encoding="utf-8")) if items is None else items
    rows: dict[object, dict[str, object]] = {}
    ids: dict[object, str] = {}
    for i, row in enumerate(data):
        k = keyf(row)
        if k in rows:
            raise ValueError(f"results/{path.name}: two entries have the key {k!r}")
        rows[k], ids[k] = row, f"{prefix}{i}"
    return OldDataset(f"results/{path.name}", rows, ids)


STATS_FILES = ("14b_auto", "14b_hiq", "14b_loq", "7b_auto", "7b_hiq", "7b_loq", "messy_v24", "stress_v22",
               "4turn_v22", "v24_true_concurrent")


@dataclass
class OldResults:
    """Every old results file the paper's numbers and figures use."""

    ds: dict[str, OldDataset]
    series: dict[str, list[tuple[int, dict[str, str]]]]  # density CSVs, every milestone row

    def get(self, name: str, key: object, column: str) -> float:
        return float(self.ds[name].rows[key][column])  # type: ignore[arg-type]


def load_old(results_dir: Path | str) -> OldResults:
    """Load the result files of df43d56. A missing file is an error."""
    refuse_raw(results_dir)
    r = Path(results_dir)
    ds: dict[str, OldDataset] = {}
    series: dict[str, list[tuple[int, dict[str, str]]]] = {}
    for name, stem in (("dc", "density_c_1024"), ("dcs", "density_c_1024_v22_smart"),
                       ("dp", "density_py"), ("dps", "density_py_v22_smart")):
        ds[name] = _last_per_mode(r / f"{stem}.csv")
        ds[name + "_sum"] = _json_list(r / f"{stem}.summary.json", lambda x: x["mode"])
        series[name] = _csv_rows(r / f"{stem}.csv")
    ds["t14"] = _keyed(r / "vllm_t4_14b.csv", lambda x: x["policy"])
    ds["t7"] = _keyed(r / "vllm_t4_7b.csv", lambda x: x["policy"])
    ds["s14"] = _keyed(r / "vllm_stage0b_14b.csv", lambda x: (x["cpu_buf"], int(x["ctx_tokens"])))
    ds["s7"] = _keyed(r / "vllm_stage0b.csv", lambda x: (x["cpu_buf"], int(x["ctx_tokens"])))
    ds["ra2"] = _keyed(r / "real_agent_stress.csv", lambda x: (x["mode"], int(x["n_agents"])))
    ds["r22"] = _keyed(r / "real_agent_stress_4turn_v22.csv", lambda x: int(x["n_agents"]))
    ds["r24"] = _keyed(r / "real_agent_stress_v24_true_concurrent.csv", lambda x: int(x["n_agents"]))
    ds["mx"] = _keyed(r / "messy_real_world_stress.csv", lambda x: (x["mode"], int(x["n_agents"])))
    ds["e3"] = _keyed(r / "e2e_t3_100.csv", lambda x: x["mode"])
    ds["e5"] = _keyed(r / "e2e_t5.csv", lambda x: x["mode"])
    fc = json.loads(_need(r / "fc_micro_v2.json").read_text(encoding="utf-8"))
    ds["fc"] = _json_list(r / "fc_micro_v2.json", lambda x: (x["backend"], x["smart_mode"]), fc["integrity"],
                          "integrity.")
    ds["fc_rng"] = _json_list(r / "fc_micro_v2.json", lambda x: x["backend"], fc["rng"], "rng.")
    for st in STATS_FILES:
        row = json.loads(_need(r / f"stats_{st}.json").read_text(encoding="utf-8"))
        ds["st_" + st] = OldDataset(f"results/stats_{st}.json", {"all": row}, {"all": ""})
    return OldResults(ds, series)


# ------------------------------------------------------------------ new rows

# Columns that name the cell. The seed is not one of them.
FACTORS = ["harness", "server", "model", "gpu_class", "host_class", "instance_type", "evict", "sched", "io_gate",
           "admit_order", "sandbox_runtime", "offload", "enforce_eager", "fleet_n"]
# cell_extra keys that do not name the cell. access_log is a file name per run (contract 3).
# block says which block of runs a row belongs to (a lane or an instance number): it pairs
# runs, so it is part of a run's key and not of the cell or of a macro name.
# trace_seed is the seed of the replayed trace (the row's seed stays the run seed). Two runs
# with different trace seeds are two draws of one cell, so it pairs runs in the same way.
BLOCK_KEY = "block"
TRACE_SEED_KEY = "trace_seed"
# A row column, not a cell_extra key: the number of a repeat of one probe with one seed (the
# sweep harness). It is part of a run's key, in the place of the trace seed, written r<n>.
REPEAT_COLUMN = "repeat"
CONC_COLUMN = "conc_idx"  # a row column of the sweep harness: the index of a reload among those at once
# The first columns of the CSV that the density harness writes for itself (the 23 columns of
# df43d56 come first). It is not a contract file: its runs are the rows of density.jsonl.
DENSITY_OWN_CSV_HEADER = "workload,mode,n_ok,status,live_vms,"
DENSITY_OWN_SUMMARY_SUFFIX = ".summary.json"
# Row columns of the sweep harness that name the cell. The harness writes the context size as
# a column and not as a cell_extra key. A row with a repeat column gets it as x_ctx_tokens.
SWEEP_CELL_COLUMNS = ("ctx_tokens",)
FAULT_PLAN_COLUMN = "fault_plan"  # the fault plan of a run of the density harness, as text
# The density harness writes one column for each line of the host's meminfo file, under the
# kernel's name: meminfo_Active(anon)_kb. harness_column_name gives each its analysis name.
MEMINFO_PREFIX = "meminfo_"
_NOT_NAME_CHAR = re.compile(r"[^a-z0-9_]")
NUISANCE_EXTRA = {"access_log", BLOCK_KEY, TRACE_SEED_KEY}
_SEED_PART = re.compile(r"-s\d+(?=-|$)")
_SIZE_PART = re.compile(r"-n\d+(?=-|$)")


class DuplicateRowError(ValueError):
    """Two rows have the same experiment, cell and seed."""


def number(value: object) -> float | None:
    """A metric cell as a float. Empty, text, NaN and infinity give None (``schema.as_number``)."""
    return schema.as_number(value)


def workload_family(workload_id: str) -> str:
    """The workload id without its seed part: ``copilot-n48-s42-v2`` gives ``copilot-n48-v2``."""
    return _SEED_PART.sub("", workload_id)


def workload_source(workload_id: str) -> str:
    """The workload id without seed and size: ``copilot-n48-s42-v2`` gives ``copilot-v2``.

    The size is the factor ``fleet_n``, so the cell key does not hold it twice.
    """
    return _SIZE_PART.sub("", workload_family(workload_id))


def cell_extra_dict(text: str) -> dict[str, str]:
    return dict(kv.split("=", 1) for kv in text.split(";") if kv)


def harness_column_name(name: str) -> str:
    """The name a harness column is read under. One fixed rule, for the ``meminfo_`` columns only.

    Lower case, and every character that is not a lower-case letter, a digit
    or ``_`` becomes ``_``: ``meminfo_Active(anon)_kb`` gives
    ``meminfo_active_anon__kb``. Every other column keeps its name. Two
    columns of a row that get one name stop the build (``schema.read_rows``).
    """
    return _NOT_NAME_CHAR.sub("_", name.lower()) if name.startswith(MEMINFO_PREFIX) else name


def cell_key(row: dict[str, object]) -> tuple[tuple[str, str], ...]:
    """The cell of a row as sorted (factor, value) pairs. Rows of one cell differ in seed only."""
    key = [(name, str(row[name])) for name in FACTORS]
    key.append(("workload", workload_source(str(row["workload_id"]))))
    extra = cell_extra_dict(str(row["cell_extra"]))
    if REPEAT_COLUMN in row:  # a row of the sweep harness
        for col in SWEEP_CELL_COLUMNS:
            if col in row and col not in extra:
                x = number(row[col])
                if x is None or x != int(x):
                    raise schema.RowError(f"{row.get('_file', 'row')}: run {row.get('run_id')}: {col} names the "
                                          f"cell and must be a whole number, got {row[col]!r}")
                extra[col] = str(int(x))
    # A run with injected faults names its plan in a column and not in cell_extra, so four
    # runs of a launch that differ in the fault kind alone would be one cell. The kinds of the
    # plan (helper_kill:0-30*20 gives helper_kill) name the cell as the key fault.
    plan = str(row.get(FAULT_PLAN_COLUMN) or "").strip()
    if plan and "fault" not in extra:
        extra["fault"] = "_and_".join(sorted({item.split(":")[0].strip() for item in plan.split(",") if item.strip()}))
    for k, v in sorted(extra.items()):
        if k not in NUISANCE_EXTRA:
            key.append(("x_" + k, v))
    return tuple(key)


RunKey = tuple[str, int, str]  # (block, seed, trace seed); "" for a row without a block or a trace seed


def run_key(row: dict[str, object]) -> RunKey:
    """A run's key inside its cell: its block, its seed and its trace seed. Two cells pair their runs on it."""
    extra = cell_extra_dict(str(row["cell_extra"]))
    draw = extra.get(TRACE_SEED_KEY, "")
    if draw == "" and REPEAT_COLUMN in row:
        # The sweep harness repeats a probe with one seed and numbers the repeats in a column.
        rep = number(row[REPEAT_COLUMN])
        if rep is None or rep < 0 or rep != int(rep):
            raise schema.RowError(f"{row.get('_file', 'row')}: run {row.get('run_id')}: {REPEAT_COLUMN} must be a "
                                  f"whole number of 0 or more, got {row[REPEAT_COLUMN]!r}")
        draw = f"r{int(rep)}"
    block = extra.get(BLOCK_KEY, "")
    if block == "" and CONC_COLUMN in row:
        # A sweep probe with several reloads at once writes one row for each of them. They are
        # sub-runs of one repeat, so they take the place of the block: c<index>.
        idx = number(row[CONC_COLUMN])
        if idx is None or idx < 0 or idx != int(idx):
            raise schema.RowError(f"{row.get('_file', 'row')}: run {row.get('run_id')}: {CONC_COLUMN} must be a "
                                  f"whole number of 0 or more, got {row[CONC_COLUMN]!r}")
        block = f"c{int(idx)}"
    return (block, int(row["seed"]), draw)  # type: ignore[call-overload]


def seed_of(key: RunKey) -> tuple[int, str]:
    """What makes two runs of a cell two different draws: the run seed, and the trace seed or the repeat."""
    return (key[1], key[2])


def draw_label(seed: int, draw: str) -> str:
    """A replicate as text: ``44``, ``44:t7`` with trace seed 7, ``44:r2`` for repeat 2."""
    if draw == "":
        return str(seed)
    return f"{seed}:{draw}" if draw.startswith("r") else f"{seed}:t{draw}"


def run_label(key: RunKey) -> str:
    """``44`` for seed 44, ``2/44`` in block 2, ``44:t7`` with trace seed 7, ``44:r2`` for repeat 2."""
    text = draw_label(key[1], key[2])
    return text if key[0] == "" else f"{key[0]}/{text}"


def run_labels(keys) -> str:
    return "[" + ", ".join(run_label(k) for k in sorted(keys)) + "]"


@dataclass
class Cell:
    experiment_id: str
    key: tuple[tuple[str, str], ...]
    runs: dict[RunKey, dict[str, object]] = field(default_factory=dict)  # run key -> row
    failed: dict[RunKey, dict[str, object]] = field(default_factory=dict)  # runs the config excludes
    # Runs of a replicate in a block that a rerun of the replicate replaced. No number uses them.
    replaced: dict[RunKey, dict[str, object]] = field(default_factory=dict)
    # Good runs that no number uses: their replicate is out of every cell of the experiment.
    left_out: dict[RunKey, dict[str, object]] = field(default_factory=dict)
    # Rows whose key a row of ``runs`` already has (``load_new`` with ``keep_twins``). The build
    # takes out the ones that the config excludes, and stops when two rows of one key are left.
    twins: dict[RunKey, list[dict[str, object]]] = field(default_factory=dict)

    def factor(self, name: str) -> str:
        return dict(self.key)[name]

    def values(self, metric: str) -> dict[RunKey, float]:
        """run key -> value, for the runs whose row has a number in this column."""
        out = {}
        for key in sorted(self.runs):
            x = number(self.runs[key].get(metric))
            if x is not None:
                out[key] = x
        return out

    def metrics(self) -> list[str]:
        names = {k for row in self.runs.values() for k in row
                 if k not in schema.COMMON_NAMES and not k.startswith("_")}
        return sorted(m for m in names if self.values(m))

    def src(self, repo_results: Path, seeds: list[int] | None = None) -> str:
        """``<file>:<run ids>`` when the rows share a file, or files joined with ``+``."""
        by_file: dict[str, list[str]] = {}
        for seed in sorted(self.runs) if seeds is None else seeds:
            row = self.runs[seed]
            by_file.setdefault(str(row["_file"]), []).append(str(row["run_id"]))
        return "+".join(f"{f}:{','.join(ids)}" for f, ids in sorted(by_file.items()))


@dataclass
class NewRows:
    cells: dict[tuple[str, tuple[tuple[str, str], ...]], Cell]
    dropped: dict[str, int]  # reason -> count
    notes: list[str]  # things a reader of the build report must see
    # experiment folder -> why none of its rows is used (``load_new`` with ``keep_going``)
    stopped: dict[str, str] = field(default_factory=dict)

    def experiments(self) -> list[str]:
        return sorted({e for e, _ in self.cells})

    def of(self, experiment_id: str) -> list[Cell]:
        return [c for (e, _), c in sorted(self.cells.items()) if e == experiment_id]


# The cell_extra keys that the harnesses write: those of contract 2.1 and its examples, block,
# the keys of the Firecracker harness (with its config id fc_config), and the keys of the
# sweep harness. A key outside this list still names the
# cell. It gets a note in the build report, so it is never dropped without a word.
# The name of the admission-guard switch is not settled: change it here when it is.
ADMISSION_GUARD_KEY = "admission_guard"
CONTRACT_CELL_EXTRA_KEYS = frozenset({
    # kv_cache_memory: the KV memory size that a cell asked the LLM server for. A cell with the
    # option and one without it are two cells.
    "cpu_kv_gb", "swap_gb", "salt_scope", "sandbox_ram_mb", "access_log", "memory_max_mb", "mode", "mock_io", "kv_cache_memory",
    BLOCK_KEY, "fc_config", "fc_backend", "fc_reaper", "guest_mem_mb", "parent_cgroup", "turns", "target_rss_mb",
    "idle_s", ADMISSION_GUARD_KEY, "buf_ratio", "ratio_base", "reload_conc", "storage",
    # fd_limit is a factor of the memory experiments: the open-file limit changes the kernel
    # memory of each VM. trace_seed pairs runs (see TRACE_SEED_KEY).
    "fd_limit", TRACE_SEED_KEY,
})


# Keys that no contract names and that a harness writes in every row: the settings of the
# density harness's run. They name the cell like every key, and they get no note.
HARNESS_CELL_EXTRA_KEYS = {"density": frozenset({
    "concurrency", "golden_cache", "mem_high_pct", "mem_max_mb", "page_check", "reclaim", "verify_sweep",
    "zswap_max_mb", "snap_cache_drop", "snap_track_dirty"})}


def read_experiment_ids(path: Path | str) -> dict[str, str]:
    """The plan's id table: ``experiment_id`` -> ``plan_name``. Other columns are not read."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if not {"experiment_id", "plan_name"} <= set(rd.fieldnames or []):
            raise schema.RowError(f"{path.name}: the id table needs the columns experiment_id and plan_name")
        table: dict[str, str] = {}
        for n, row in enumerate(rd, 2):
            exp, name = (row["experiment_id"] or "").strip(), (row["plan_name"] or "").strip()
            if not re.fullmatch(r"E\d\d[a-z]?", exp) or not name:
                raise schema.RowError(f"{path.name}:{n}: an id of the form E<nn>[a-z] and a plan name are needed")
            if exp in table:
                raise schema.RowError(f"{path.name}:{n}: the id {exp} is in the table twice")
            table[exp] = name
    return table


def _is_density_own_csv(path: Path) -> bool:
    with path.open(encoding="utf-8") as f:
        return f.readline().startswith(DENSITY_OWN_CSV_HEADER)


def _density_own_run_ids(path: Path, rel: str) -> list[str]:
    """The run ids of the density harness's own CSV. A file of that form with no run_id column is an error."""
    with path.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if "run_id" not in (rd.fieldnames or []):
            raise schema.RowError(f"{rel}: the density harness's own CSV has no run_id column, so its runs "
                                  "cannot be held against the contract rows")
        return sorted({str(r["run_id"]) for r in rd})  # the file has one line for each milestone of a run


def density_own_rows(folder: Path | str) -> dict[str, list[dict[str, str]]]:
    """The lines of the density harness's own CSV files in a folder, by run id, in file order.

    A run has one line for each milestone of its ramp (no ``end_cause``) and
    one line for its end. Every cell is text, as the file holds it.
    """
    refuse_raw(folder)
    out: dict[str, list[dict[str, str]]] = {}
    for path in sorted(Path(folder).glob("*.csv")):
        if not _is_density_own_csv(path):
            continue
        with path.open(newline="", encoding="utf-8") as f:
            for line in csv.DictReader(f):
                if line.get("run_id"):
                    out.setdefault(str(line["run_id"]), []).append(line)
    return out


def load_new(results_dir: Path | str, *, strict_columns: bool = False,
             experiment_ids: dict[str, str] | None = None, keep_twins: bool = False,
             keep_going: bool = False) -> NewRows:
    """Read every ``.csv`` and ``.jsonl`` under ``results/runs/`` and group the rows into cells.

    No ``runs`` folder means no new rows. The side files ``commands.csv`` and
    ``density-samples.jsonl`` are not results rows and are skipped here. With
    ``experiment_ids`` (the plan's id table), a row of a planned experiment
    whose id the table does not hold is refused.

    ``keep_twins``: a second row with the key of another row is kept in
    ``Cell.twins`` and is no error here. The build knows the runs that the
    config excludes, and it decides (``new_numbers.resolve_twins``).
    ``keep_going``: a file that breaks a rule stops its experiment folder
    only. No row of that folder is used, and ``NewRows.stopped`` says why.
    """
    refuse_raw(results_dir)
    runs_dir = Path(results_dir) / "runs"
    out = NewRows({}, {}, [])
    run_ids: dict[object, str] = {}
    if not runs_dir.is_dir():
        return out
    files = sorted(p for p in runs_dir.rglob("*")
                   if p.suffix in (".csv", ".jsonl") and not holds_no_results_row(p))
    # A file that is neither read nor a side file may hold a run (a results file with another
    # suffix, for example), so the report names it.
    for path in sorted(p for p in runs_dir.rglob("*") if p.is_file() and p not in files
                       and not holds_no_results_row(p) and not p.name.endswith(DENSITY_OWN_SUMMARY_SUFFIX)):
        out.notes.append(f"results/{path.relative_to(Path(results_dir)).as_posix()}: the file is not read: it is "
                         "not a .csv or .jsonl results file and not a known side file")
    own_csv: dict[str, list[str]] = {}  # the density harness's own CSV files -> their run ids

    def stop(folder: str, error: Exception) -> None:
        """With keep_going an error stops one experiment folder: its cells leave, and the reason is kept."""
        if not keep_going:
            raise error
        out.stopped.setdefault(folder, f"{type(error).__name__}: {error}")
        for key in [k for k in out.cells if k[0] == folder]:
            del out.cells[key]

    def one_file(path: Path, rel: str, folder: str) -> None:
        if path.suffix == ".csv" and _is_density_own_csv(path):
            own_csv[rel] = _density_own_run_ids(path, rel)
            return
        rows = schema.read_rows(path, strict_columns=strict_columns, rename=harness_column_name)
        if not rows:
            # A file with no row is a run that wrote nothing. Planned experiment: stop. DRY: say so.
            if folder != "DRY":
                raise schema.RowError(f"{rel}: the results file holds no row")
            out.notes.append(f"{rel}: the results file holds no row")
        for row in rows:
            row["_file"] = rel
            where = f"{rel}:{str(row['_where']).rsplit(':', 1)[1]}"
            # One set of run ids for the whole load: a run id is new for each row (contract 2).
            if row["run_id"] in run_ids:
                raise schema.RowError(f"{where}: run_id {row['run_id']} is also in {run_ids[row['run_id']]}")
            run_ids[row["run_id"]] = where
            exp = str(row["experiment_id"])
            if exp != folder:
                raise schema.RowError(f"{where}: experiment_id {exp} is not the folder name {folder}")
            reason = ("DRY row" if exp == "DRY" else "host_class is test" if row["host_class"] == "test"
                      else "OLD row" if exp == "OLD" else "")
            if reason:
                out.dropped[reason] = out.dropped.get(reason, 0) + 1
                if row["hash_seed"] == "random":
                    out.notes.append(f"{rel}: a dropped {exp} row has hash_seed=random")
                continue
            if experiment_ids is not None and exp not in experiment_ids:
                raise schema.RowError(f"{where}: experiment_id {exp} is not in the plan's id table")
            known = CONTRACT_CELL_EXTRA_KEYS | HARNESS_CELL_EXTRA_KEYS.get(str(row["harness"]), frozenset())
            for k in sorted(set(cell_extra_dict(str(row["cell_extra"]))) - known):
                out.notes.append(f"{exp}: cell_extra key {k} is not a contract key; it still names the cell")
            unknown = schema.unknown_columns(row)
            if unknown:  # one note per file, not one per row
                out.notes.append(f"{rel}: unknown column(s) {', '.join(unknown)}")
            key = (exp, cell_key(row))
            cell = out.cells.setdefault(key, Cell(exp, key[1]))
            rk = run_key(row)
            if rk in cell.runs and keep_twins:
                cell.twins.setdefault(rk, []).append(row)
                continue
            if rk in cell.runs:
                other = cell.runs[rk]
                raise DuplicateRowError(
                    f"two rows have the same experiment, cell, block, seed and trace seed ({run_label(rk)}): "
                    f"{other['run_id']} ({other['_file']}) and {row['run_id']} ({rel})"
                )
            cell.runs[rk] = row

    for path in files:
        folder = path.relative_to(runs_dir).parts[0]
        if folder in out.stopped:
            continue
        try:
            one_file(path, "results/" + path.relative_to(Path(results_dir)).as_posix(), folder)
        except (schema.RowError, DuplicateRowError) as e:
            stop(folder, e)
    # The density harness writes each run twice: a contract row in density.jsonl and a line in its
    # own CSV. The CSV is not read for numbers, but a run that is only there would be lost.
    for rel, ids in sorted(own_csv.items()):
        lost = [i for i in ids if i not in run_ids]
        if lost:
            stop(rel.split("/")[2], schema.RowError(
                f"{rel}: {len(lost)} run(s) of the density harness's own CSV have no contract row in a .jsonl "
                f"file beside it ({', '.join(lost[:5])}{', ...' if len(lost) > 5 else ''})"))
            continue
        out.notes.append(f"{rel}: the density harness's own CSV ({len(ids)} run(s)); its runs are read from the "
                         "contract rows beside it")
    for (exp, _), cell in sorted(out.cells.items()):
        commits = {(r["commit"], r["dirty"], r["patch_sha"]) for r in cell.runs.values()}
        if len(commits) > 1:
            out.notes.append(f"{exp}: one cell has rows from {len(commits)} different code states")
        if any(r["dirty"] == 1 for r in cell.runs.values()):
            out.notes.append(f"{exp}: a cell has rows from a dirty tree")
    out.notes = sorted(set(out.notes))
    return out


# ------------------------------------------------------------------ side files

# Files that sit beside a results file and hold no results row. density-ledger.jsonl is the
# memory harness's ledger of the final sweep, one line per VM, keyed by run_id.
SIDE_FILE_NAMES = {"commands.csv", "density-samples.jsonl", "density-ledger.jsonl", "density-cycles.jsonl"}
# Test C's harness writes three more beside commands.csv (calls, server rows and metric samples); analysis/c8_order.py
# reads them from the cell's folder.
SIDE_FILE_NAMES |= {"calls.csv", "servers.csv", "metrics.csv"}
# The one-host script writes a rows file of its own for each run (one_host_rows_<stamp>.csv:
# one row for each call of the harness, with the cell's name, the script's verdict and the
# gate's numbers) and one for its ladder. They are not contract files. The harness's own
# file of each call is, and the rows file names it in the column harness_rows.
ONE_HOST_ROWS_PREFIX, ONE_HOST_LADDER_PREFIX = "one_host_rows_", "one_host_ladder_"
ONE_HOST_FILE_COLUMN = "harness_rows"
# The same script's rows files of test C and of its smoke: no contract files either.
C8_ROWS_PREFIXES = ("one_host_c8_rows_", "one_host_c8_smoke_rows_")


def is_side_file(name: str) -> bool:
    """A file under results/runs that holds no results row of its own."""
    return name in SIDE_FILE_NAMES or (name.endswith(".csv") and name.startswith(
        (ONE_HOST_ROWS_PREFIX, ONE_HOST_LADDER_PREFIX) + C8_ROWS_PREFIXES))


# A cell's folder of test C holds one of these two files. Its .csv and .jsonl files are copies for analysis/c8_order.py
# (the harness's row among them, whose run is read from the experiment's folder) and samples of the host and the probe.
C8_CELL_FOLDER_FILES = ("c8_cell.json", "c8_cell_void.json")


def in_c8_cell_folder(path: Path) -> bool:
    """The file's own folder is a cell's folder of test C: no file of it is read as a results file."""
    return any((path.parent / name).is_file() for name in C8_CELL_FOLDER_FILES)


def holds_no_results_row(path: Path) -> bool:
    """A file under results/runs that the build does not read for rows, and that it knows."""
    return is_side_file(path.name) or (path.suffix in (".csv", ".jsonl") and in_c8_cell_folder(path))


def read_fleet_demand(path: Path | str) -> dict[tuple[str, str], dict[str, float | None]]:
    """What each fleet file holds, by (workload id, first 16 hex digits of its SHA-256).

    The file is the JSON output of the workload line's command
    ``python3 -m benchmarks.trace_replay.demand --json FLEET.json ...``: a
    list with one object for each fleet file. This function keeps
    ``agents`` and ``active_mean``, the mean count of agents in an LLM call
    or a tool at one time, from the file's own call times. The command
    prints that mean as text with two decimals, and as ``-`` for a file
    whose calls have no time: such a file has no value here. A file that
    comes twice, an entry without its keys, or a leak is an error.
    """
    path = Path(path)
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise schema.RowError(f"{path.name}: the fleet demand file cannot be read as JSON ({e})") from e
    if not isinstance(items, list):
        raise schema.RowError(f"{path.name}: the fleet demand file is a JSON list, one object for each fleet file")
    out: dict[tuple[str, str], dict[str, float | None]] = {}
    for n, item in enumerate(items, 1):
        where = f"{path.name}: entry {n}"
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item[k] for k in ("workload_id", "sha16")):
            raise schema.RowError(f"{where}: needs workload_id and sha16 as text")
        _leak_check(where, "workload_id", item["workload_id"])
        agents = number(item.get("agents"))
        if agents is None or agents <= 0 or agents != int(agents):
            raise schema.RowError(f"{where}: agents must be a whole number above 0")
        key = (item["workload_id"], item["sha16"])
        if key in out:
            raise schema.RowError(f"{where}: the file {key[0]} with the hash {key[1]} comes twice")
        out[key] = {"agents": agents, "active_mean": number(item.get("active_mean"))}
    return out


def read_one_host_rows(folder: Path) -> dict[str, dict[str, str]]:
    """The rows of the one-host script in a folder: the harness file's name to the script's row.

    Every cell is text, as written. A harness file that two rows name, or a
    leak, is an error. A row of a cell that did not run names no file and is
    not kept.
    """
    out: dict[str, dict[str, str]] = {}
    for path in sorted(folder.glob(ONE_HOST_ROWS_PREFIX + "*.csv")):
        refuse_raw(path)
        with path.open(newline="", encoding="utf-8") as f:
            for n, raw in enumerate(csv.DictReader(f), 2):
                for name, value in raw.items():
                    if name is None or value is None:
                        raise schema.RowError(f"{path.name}:{n}: the row does not have the header's number of cells")
                    _leak_check(f"{path.name}:{n}", name, value)
                named = (raw.get(ONE_HOST_FILE_COLUMN) or "").strip()
                if not named:
                    continue
                if named in out:
                    raise schema.RowError(f"{path.name}:{n}: {ONE_HOST_FILE_COLUMN} {named} is named by two rows")
                out[named] = dict(raw)
    return out


# The offline reference of a GPU launch (benchmarks/kv_reference.py): one line for each call,
# beside results/runs/ and never under it.
KV_REFERENCE_DIR, KV_REFERENCE_FILE, KV_REFERENCE_SCHEMA = "kv_reference", "kv_reference.csv", "copack-kv-reference/1"
KV_REFERENCE_COUNTS = ("refs", "live_hits", "live_misses", "reference_hits", "reference_misses", "gap_blocks",
                       "gap_tokens", "gap_bytes")
KV_REFERENCE_OK, KV_REFERENCE_NO_OPERATION = "ok", "no_operation"


def read_kv_reference(results_dir: Path | str, exp: str) -> dict[str, dict[str, str]] | None:
    """The lines of ``kv_reference/<exp>/kv_reference.csv`` under the results folder, by run id. No file gives None.

    Every cell is text, as written. The leak rule runs on every value. A
    line of another schema, a run id that two lines have, and a line with
    the status ``ok`` whose gap is not its misses minus the reference's
    misses are errors: the file is then not the command's own.
    """
    path = Path(results_dir) / KV_REFERENCE_DIR / exp / KV_REFERENCE_FILE
    if not path.is_file():
        return None
    refuse_raw(path)
    out: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        lacks = [c for c in ("schema", "run_id", "status", "note", *KV_REFERENCE_COUNTS) if c not in (reader.fieldnames or [])]
        if lacks:
            raise schema.RowError(f"{KV_REFERENCE_DIR}/{exp}/{path.name}: no column {', '.join(lacks)}")
        for n, raw in enumerate(reader, 2):
            where = f"{KV_REFERENCE_DIR}/{exp}/{path.name}:{n}"
            for name, value in raw.items():
                if name is None or value is None:
                    raise schema.RowError(f"{where}: the line does not have the header's number of cells")
                _leak_check(where, name, value)
            if raw["schema"] != KV_REFERENCE_SCHEMA:
                raise schema.RowError(f"{where}: schema {raw['schema']!r}, and this build reads {KV_REFERENCE_SCHEMA}")
            run_id = raw["run_id"].strip()
            if not run_id or run_id in out:
                raise schema.RowError(f"{where}: " + ("no run_id" if not run_id else f"run_id {run_id} is in two lines"))
            if raw["status"] == KV_REFERENCE_OK:
                live, least, gap = (number(raw[c]) for c in ("live_misses", "reference_misses", "gap_blocks"))
                if live is None or least is None or gap is None or number(raw["refs"]) is None or gap != live - least:
                    raise schema.RowError(f"{where}: the status is ok, and gap_blocks is not live_misses minus "
                                          "reference_misses (or a count is not a number)")
            out[run_id] = dict(raw)
    return out


CYCLES_FILE, CYCLES_SCHEMA = "density-cycles.jsonl", "copack-density-cycles/1"


def read_cycle_rows(path: Path | str) -> dict[str, list[dict[str, object]]]:
    """The lines of a ``density-cycles.jsonl`` by run id: one line for each cycle of each cycled VM.

    A line is an object with ``run_id`` and the schema ``CYCLES_SCHEMA``.
    The leak rule runs on every value. A missing file gives no line.
    """
    path = Path(path)
    refuse_raw(path)
    out: dict[str, list[dict[str, object]]] = {}
    if not path.is_file():
        return out
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path.name}:{n}"
        try:
            obj = schema.loads_keeping_number_text(line)
        except ValueError as e:
            raise schema.RowError(f"{where}: not a JSON line ({e})") from None
        if not isinstance(obj, dict) or obj.get("schema") != CYCLES_SCHEMA or not obj.get("run_id"):
            raise schema.RowError(f"{where}: a cycle line is an object with a run_id and the schema {CYCLES_SCHEMA}")
        _leak_check_deep(where, "", obj)
        out.setdefault(str(obj["run_id"]), []).append(obj)
    return out
COMMAND_KEYS = ["run_id", "agent_id", "turn", "step"]
COMMANDS_SCHEMA = "copack-commands/1"
DENSITY_SAMPLES_SCHEMA = "copack-density-samples/1"
# The schema of a samples file -> the bytes in one unit of its sizes. Version 1 holds bytes,
# version 2 holds KiB (the harness's size_unit). A pilot file has no schema and holds bytes.
DENSITY_SAMPLES_UNIT = {DENSITY_SAMPLES_SCHEMA: 1, "copack-density-samples/2": 1024}


def _leak_check(where: str, name: str, value: object) -> None:
    if isinstance(value, str) and schema.leak_matches(value):
        raise schema.RowError(f"{where}: column {name} matches a leak pattern")


def read_commands(path: Path | str) -> list[dict[str, object]]:
    """Read a fleet harness ``commands.csv``: one row per command.

    The key is (``run_id``, ``agent_id``, ``turn``, ``step``). ``turn`` and
    ``step`` become integers. Every other cell that is a number becomes a
    float, and the rest stays text. A repeated key or a leak is an error.
    """
    path = Path(path)
    refuse_raw(path)
    out: list[dict[str, object]] = []
    seen: set[tuple[object, ...]] = set()
    with path.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        missing = [k for k in ["schema"] + COMMAND_KEYS if k not in (rd.fieldnames or [])]
        if missing:
            raise schema.RowError(f"{path.name}: missing column(s) {', '.join(missing)}")
        for n, raw in enumerate(rd, 2):
            where = f"{path.name}:{n}"
            row: dict[str, object] = {}
            for name, value in raw.items():
                if name is None or value is None:
                    raise schema.RowError(f"{where}: the row does not have the header's number of cells")
                _leak_check(where, name, value)
                if name in ("turn", "step", "ok"):
                    try:
                        row[name] = int(value)
                    except ValueError:
                        raise schema.RowError(f"{where}: {name} must be an integer") from None
                elif name == "schema" and value != COMMANDS_SCHEMA:
                    raise schema.RowError(f"{where}: schema must be {COMMANDS_SCHEMA}")
                elif name in ("schema", "run_id", "agent_id", "op", "error"):
                    row[name] = value
                else:
                    x = number(value)
                    row[name] = value if x is None else x
            key = tuple(row[k] for k in COMMAND_KEYS)
            if key in seen:
                raise schema.RowError(f"{where}: the key {key} is in the file twice")
            seen.add(key)
            if "ok" in row and row["ok"] not in (0, 1):
                raise schema.RowError(f"{where}: ok must be 0 or 1")
            start, end = row.get("start_s"), row.get("end_s")
            if isinstance(start, float) and isinstance(end, float) and end < start:
                raise schema.RowError(f"{where}: end_s is before start_s")
            for name in ("turn", "step", "arrival_s", "start_s", "end_s", "wake_ms", "cmd_ms", "since_arrival_ms"):
                if isinstance(row.get(name), (int, float)) and row[name] < 0:  # type: ignore[operator]
                    raise schema.RowError(f"{where}: {name} must not be negative")
            out.append(row)
    if not out:
        raise schema.RowError(f"{path.name}: the file holds no command")
    return out


def read_density_samples(path: Path | str, *, run_id: str | None = None) -> list[dict[str, object]]:
    """Read a memory harness ``density-samples.jsonl`` (or ``.jsonl.gz``).

    One JSON object per sampling step, with the ``memory.stat`` fields as
    numbers under ``stat``. The key is ``run_id``. Pilot files have no
    ``run_id`` field: pass ``run_id`` and it is added to every sample.
    """
    path = Path(path)
    refuse_raw(path)
    opener = gzip.open if path.suffix == ".gz" else open
    out: list[dict[str, object]] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{path.name}:{n}"
            try:
                obj = schema.loads_keeping_number_text(line)  # NaN and Infinity are refused
            except json.JSONDecodeError as e:
                raise schema.RowError(f"{where}: not JSON ({e.msg})") from None
            except ValueError as e:
                raise schema.RowError(f"{where}: {e}") from None
            if not isinstance(obj, dict) or not isinstance(obj.get("stat"), dict):
                raise schema.RowError(f"{where}: a sample is an object with a stat object")
            if "run_id" not in obj:
                if run_id is None:
                    raise schema.RowError(f"{where}: no run_id in the sample and none given")
                obj["run_id"] = run_id
            if "schema" in obj and obj["schema"] not in DENSITY_SAMPLES_UNIT:
                raise schema.RowError(f"{where}: schema must be one of {', '.join(sorted(DENSITY_SAMPLES_UNIT))}")
            _leak_check_deep(where, "", obj)
            for name, value in obj["stat"].items():
                # null: the kernel has no such file (and the mock runtime writes null).
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                    raise schema.RowError(f"{where}: stat.{name} must be a number or null")
            out.append(obj)
    if not out:
        raise schema.RowError(f"{path.name}: the file holds no sample")
    return out


def _leak_check_deep(where: str, path: str, value: object) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _leak_check(where, f"{path}{k}", str(k))
            _leak_check_deep(where, f"{path}{k}.", v)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _leak_check_deep(where, f"{path}{i}.", v)
    else:
        _leak_check(where, path.rstrip("."), value)


def per_vm_slope(samples: list[dict[str, object]], field: str = "kernel") -> tuple[float, int]:
    """Bytes of ``stat.<field>`` per live VM: the least-squares slope over one run's samples.

    The divisor is ``live_vms`` (harness files) or ``procs`` (pilot files, which
    have no ``live_vms``). Only samples with ``status`` = ``ok`` count; pilot
    samples have no status and all count. Returns (slope, samples used).
    """
    from .stats import slope

    pts = _vm_points(samples, field)
    return slope(pts)[0], len(pts)


def _vm_points(samples: list[dict[str, object]], field: str) -> list[tuple[float, float]]:
    """(live VMs, ``stat.<field>``) of one run's samples with ``status`` = ``ok``, in the file's unit."""
    runs = {s["run_id"] for s in samples}
    if len(runs) != 1:
        raise ValueError(f"a slope is over the samples of one run, got {len(runs)} runs")
    pts = []
    for s in samples:
        if s.get("status", "ok") != "ok":
            continue
        x = s.get("live_vms", s.get("procs"))
        y = s["stat"].get(field)  # type: ignore[union-attr]
        if x is None or y is None:
            continue
        pts.append((float(x), float(y)))  # type: ignore[arg-type]
    return pts


def per_vm_fit(samples: list[dict[str, object]], field: str = "kernel") -> tuple[float, float, int]:
    """Bytes of ``stat.<field>`` per live VM, with the fit's R-squared: (slope, R-squared, samples used).

    The points are those of ``per_vm_slope``. The sizes of a version 2 file
    (KiB) are turned into bytes. R-squared is 1 minus the squared residuals
    over the squared distances from the mean. Fewer than two different VM
    counts give no line, and that is a ``ValueError``.
    """
    import math

    from .stats import slope

    units = {DENSITY_SAMPLES_UNIT[str(s.get("schema", DENSITY_SAMPLES_SCHEMA))] for s in samples}
    if len(units) != 1:
        raise ValueError("the samples of one run have one schema")
    unit = units.pop()
    pts = [(x, y * unit) for x, y in _vm_points(samples, field)]
    b, a = slope(pts)
    my = math.fsum(y for _, y in pts) / len(pts)
    total = math.fsum((y - my) ** 2 for _, y in pts)
    rest = math.fsum((y - (a + b * x)) ** 2 for x, y in pts)
    return b, (1.0 if total == 0 else 1.0 - rest / total), len(pts)
