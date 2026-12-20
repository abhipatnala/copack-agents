"""Common result columns, leak check and CSV writer for the real-agent harness.

One row is one run of one cell with one seed and one fleet size. The first 30
columns are the same for every harness and come in the order of COMMON_COLUMNS.
The harness's own metric columns follow.

Leak rule: no row holds a host name, an account or instance id, a user name, an
IP address or a path of the benchmark host. The host labels come only from the
COPACK_ variables that the operator or the run script sets. Before a row is
written, every string in it is matched against LEAK_PATTERNS and against the
extra patterns of the file that COPACK_LEAK_PATTERNS_FILE names. On a match
the writer raises an error and writes nothing.

Standard library only.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from copack_agents import leak_check as _leak, provenance as _prov

RESULTS_SCHEMA = "copack-results/1"

COMMON_COLUMNS = (
    "schema",
    "run_id",
    "experiment_id",
    "harness",
    "commit",
    "dirty",
    "patch_sha",
    "harness_version",
    "server",
    "server_version",
    "fc_version",
    "model",
    "gpu_class",
    "host_class",
    "instance_type",
    "kernel",
    "seed",
    "hash_seed",
    "start_utc",
    "evict",
    "sched",
    "io_gate",
    "admit_order",
    "sandbox_runtime",
    "offload",
    "enforce_eager",
    "fleet_n",
    "workload_id",
    "workload_sha",
    "cell_extra",
)

# The leak rule and the common columns come from the shared modules
# (copack_agents/leak_check.py and copack_agents/provenance.py). This file lists no
# deny pattern. The names below are this harness's names for the shared rule.
LEAK_PATTERNS = tuple(_leak.GENERIC_LEAK_PATTERNS)
LEAK_PATTERNS_FILE_ENV = _leak.LEAK_PATTERNS_FILE_ENV
PATH_RULE = _leak.PATH_RULE
GROUPED_ACCOUNT_RULE = _leak.GROUPED_ACCOUNT_RULE
# What stands in a published file where a path or a refused text was.
PATH_TOKEN = "<path>"
IP_TOKEN = "<ip>"
# Replaces a free text that still matches a pattern after sanitizing. Free text
# only: a label, an id or a model name is never replaced, and a match refuses the row.
REDACTED_TEXT = _leak.REDACTED
REPO_ROOT = Path(__file__).resolve().parents[1]
# On-off switches from the environment. Each takes 0 or 1 and nothing else.
FLAG_VARS = ("COPACK_PROVENANCE_FAKE", "COPACK_ENFORCE_EAGER")
RAW_DIR_ENV = "COPACK_RAW_DIR"
EXPERIMENT_ID_RE = re.compile(r"(DRY|OLD|E\d\d[a-z]?)")  # used with fullmatch
UNPLANNED_IDS = ("DRY", "OLD")

FAKE = {"kernel": "0.0.0-test", "host_class": "test", "instance_type": "test.none", "gpu_class": "none"}

_CELL_KEY_RE = re.compile(r"^[a-z0-9_]+$")


def env_flag(name: str, default: bool) -> bool:
    """An on-off switch: unset or empty gives the default, and any other value must be 0 or 1."""
    return _leak.on_off(name, "1" if default else "0")


def check_experiment_id() -> str:
    """The experiment id of the rows. A planned id needs the site's pattern file.

    DRY and OLD rows are not published as results. Every other id is, so its
    rows must also pass the patterns that only the site knows.
    """
    exp = _prov.experiment_id()
    _leak.require_patterns_file(exp)
    return exp


def leak_patterns() -> list[Any]:
    """The shared deny patterns, with one pattern per line of the site's file.

    A variable that names a file that cannot be read is an error: the check
    must not pass because a file moved.
    """
    return _leak.load_leak_patterns()


def find_leak(text: str, patterns: list[Any] | None = None) -> str | None:
    """Return the name of the first shared rule that `text` breaks, or None."""
    return _leak.find_leak(text, patterns if patterns is not None else leak_patterns())


def check_row(row: dict[str, Any]) -> None:
    """Raise ValueError if a value of the row breaks the shared leak rule.

    A value is a string, a number or None. A number is checked as the text
    that the file holds. A flag, a list or a nested object is refused.
    """
    _leak.check_row(row)


def sanitize_error(text: str) -> str:
    """For free-text columns such as first_error: the shared rule for free text.

    A path becomes <path>, an address other than the local ones <ip>, and the
    text has at most 160 characters. If it still matches a leak pattern after
    that, one fixed token stands in place of the whole text, so that the row
    of a finished cell is kept.
    """
    return _leak.free_text(text)


def check_diff(diff: str) -> None:
    """Raise ValueError if new text of a diff breaks the shared leak rule (added lines and file names)."""
    _leak.check_diff(diff)


def check_header(path: str | Path, fields: list[str]) -> None:
    """Raise ValueError if `path` is a results file with another header than `fields`."""
    out = Path(path)
    if not out.exists() or out.stat().st_size == 0:
        return
    with out.open("r", newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if header != list(fields):
        raise ValueError(
            f"{out.name} has another header ({len(header)} columns, the row has "
            f"{len(fields)}); nothing was written. Use a new file."
        )


def raw_dir_for(out_csv: str | Path, experiment_id: str) -> Path:
    """The folder for raw logs and refused rows: <COPACK_RAW_DIR>/runs/<experiment id>.

    COPACK_RAW_DIR defaults to `raw` at the root of the repository. Raw files
    are not checked against the leak rule, so the folder must not be results/
    or the folder of the results file, or lie inside one of them.
    """
    refused = f"{RAW_DIR_ENV} must not be the results folder or a folder in it"
    raw = Path(os.environ.get(RAW_DIR_ENV) or REPO_ROOT / "raw") / "runs" / experiment_id
    # The shared rule: every link is followed, and a results folder anywhere on the path is refused.
    try:
        resolved = _prov.check_raw_path(raw, REPO_ROOT)
    except _prov.ProvenanceError:
        raise ValueError(refused) from None
    # This harness's own rule: the folder of the results file is a checked folder too, whatever its name.
    out_dir = Path(out_csv).resolve().parent
    if resolved == out_dir or out_dir in resolved.parents:
        raise ValueError(refused)
    return raw


def save_refused_row(raw: str | Path, row: dict[str, Any], reason: str) -> Path:
    """Keep a row that the results file refused, as one JSON file in the raw folder."""
    target = Path(raw) / f"refused-row-{row.get('run_id', uuid.uuid4().hex[:16])}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"reason": reason, "row": row}, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return target


def format_cell_extra(extra: dict[str, Any]) -> str:
    """`key=value` pairs joined with `;`, keys sorted."""
    parts = []
    for key in sorted(extra):
        value = str(extra[key])
        if not _CELL_KEY_RE.match(key):
            raise ValueError(f"cell_extra key {key!r} must match [a-z0-9_]+")
        if any(ch in value for ch in ";=,"):
            raise ValueError(f"cell_extra value of {key} holds one of ; = ,")
        parts.append(f"{key}={value}")
    return ";".join(parts)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def source_state(repo_dir: str | Path) -> Any:
    """The commit, the patch hash and the diff of the tree, from the shared provenance module.

    Git gives them in a clone. A tree with no .git (a kit ships one) takes them
    from COPACK_COMMIT and COPACK_PATCH_SHA. The error is a RuntimeError, as
    this harness's callers expect.
    """
    try:
        return _prov.source_state(repo_dir)
    except _prov.ProvenanceError as exc:
        raise RuntimeError(
            "git could not read the clone that holds the harness, and a result row needs its "
            f"commit: {exc}. If the harness runs under sudo in another user's clone, add the clone "
            "to git's safe.directory for root, or set COPACK_COMMIT and COPACK_PATCH_SHA."
        ) from None


def git_diff(repo_dir: str | Path) -> str:
    return str(source_state(repo_dir).diff)


def _state_with_diff(repo_dir: str | Path) -> Any:
    """The source state, with the diff that `git_diff` gives.

    `git_diff` is this harness's one name for the uncommitted change. A test
    replaces it to take a developer's dirty tree as clean, and the row and the
    saved patch must then agree with it.
    """
    state = source_state(repo_dir)
    diff = git_diff(repo_dir)
    if diff == state.diff:
        return state
    sha = hashlib.sha256(diff.encode("utf-8")).hexdigest()[:16] if diff else ""
    return _prov.SourceState(state.commit, sha, diff, state.route)


def vllm_server_version(base_url: str, timeout_s: float = 3.0) -> str:
    """The `version` field of GET /version, or `unknown`."""
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/version", timeout=timeout_s) as resp:
            ver = json.loads(resp.read().decode("utf-8")).get("version")
        return str(ver) if ver else "unknown"
    except Exception:
        return "unknown"


def provenance(
    harness: str,
    seed: int,
    cell: dict[str, Any],
    *,
    server: str = "none",
    server_version: str = "",
    fc_version: str = "",
    model: str = "",
    repo_dir: str | Path = ".",
    start_utc: str = "",
) -> dict[str, Any]:
    """Return the 30 common columns in order. `cell` holds the cell fields."""
    # The shared module builds and checks the row, from the source state of this tree.
    state = _state_with_diff(repo_dir)
    row = _prov.provenance(
        harness, seed, cell, server=server, server_version=server_version, fc_version=fc_version,
        model=model, state=state, start_utc=start_utc,
    )
    assert tuple(row) == COMMON_COLUMNS
    return row


def save_patch(out_dir: str | Path, repo_dir: str | Path) -> str:
    """Save the diff of a dirty tree as patch-<patch_sha>.diff. Returns the file name or "".

    Raises ValueError, and writes nothing, if new text of the diff breaks the leak rule.
    """
    state = _state_with_diff(repo_dir)
    diff = str(state.diff)
    if not diff:
        return ""
    check_diff(diff)
    sha = str(state.patch_sha)
    target = Path(out_dir) / f"patch-{sha}.diff"
    if not target.exists():
        target.write_text(diff, encoding="utf-8")
    return target.name


def check_fc_config_copy(text: str) -> None:
    """Raise ValueError if a string of the overlay copy matches a leak pattern."""
    patterns = leak_patterns()

    def walk(value: Any, where: str) -> None:
        if isinstance(value, dict):
            for key, sub in value.items():
                walk(key, where)
                walk(sub, f"{where}.{key}" if where else str(key))
        elif isinstance(value, list):
            for sub in value:
                walk(sub, where)
        elif isinstance(value, str) and find_leak(value, patterns) is not None:
            raise ValueError(
                f"the FC config overlay holds a value at {where or 'a key'} that matches a leak "
                "pattern, and a copy of it goes beside the results; nothing was written"
            )

    walk(json.loads(text), "")


def save_fc_config_copy(out_dir: str | Path, sha: str, text: str) -> str:
    """Save the FC config overlay of a run as fc-config-<sha>.json. Returns the file name or "".

    The row's cell_extra names the overlay by `fc_config=<sha>`, the SHA-256 of
    the operator's file. `text` is the copy to publish, in which a fixed token
    stands for every value under `paths`. It is written only after it passes
    the leak check.
    """
    if not sha:
        return ""
    check_fc_config_copy(text)
    target = Path(out_dir) / f"fc-config-{sha}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_text(text, encoding="utf-8")
    return target.name


def append_row(path: str | Path, row: dict[str, Any]) -> None:
    """Append one row to a CSV file. Refuses a leak and a header that differs."""
    check_row(row)
    out = Path(path)
    fields = list(row.keys())
    if tuple(fields[: len(COMMON_COLUMNS)]) != COMMON_COLUMNS:
        raise ValueError("the row does not start with the 30 common columns in order")
    out.parent.mkdir(parents=True, exist_ok=True)
    exists = out.exists() and out.stat().st_size > 0
    check_header(out, fields)
    with out.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow(row)
