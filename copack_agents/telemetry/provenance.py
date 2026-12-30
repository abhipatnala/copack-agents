"""The common columns of a results row, for every benchmark writer.

One row is one run of one cell with one seed and one fleet size. Every writer
puts the same 30 columns first, in the order of ``COMMON_COLUMNS``, and then
its own metric columns. This module builds those 30 columns and checks them
with the leak rule (``leak_check``), so that a host label, a kernel string or
a header that the rule refuses is found before a server or a fleet starts.

Where the values come from:

- The commit and the patch hash come from git in the repo folder. A tree
  that has no ``.git`` (a kit ships one) takes them from ``COPACK_COMMIT``
  and ``COPACK_PATCH_SHA``. A writer refuses to start only when both routes
  fail, or when both exist and differ.
- ``host_class``, ``instance_type`` and ``gpu_class`` come only from the
  environment variables that the operator or the run script sets. No code
  here reads the host name, a metadata service or a home folder.
- With ``COPACK_PROVENANCE_FAKE=1`` the four host fields take fixed test
  values. The analysis drops such rows.
- ``block`` in ``cell_extra`` is the launch number of the machine within the
  experiment. It comes from the harness's own option, or from
  ``COPACK_BLOCK``. It pairs runs and is not a factor of the cell.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import os
import platform
import random
import re
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from copack_agents import __version__
from copack_agents.telemetry import leak_check


def _default_repo_root() -> Path:
    """Return the repository root directory containing the `copack_agents` package."""
    return Path(__file__).resolve().parents[2]

RESULTS_SCHEMA = "copack-results/1"
COMMON_COLUMNS = (
    "schema", "run_id", "experiment_id", "harness", "commit", "dirty", "patch_sha",
    "harness_version", "server", "server_version", "fc_version", "model", "gpu_class",
    "host_class", "instance_type", "kernel", "seed", "hash_seed", "start_utc", "evict",
    "sched", "io_gate", "admit_order", "sandbox_runtime", "offload", "enforce_eager",
    "fleet_n", "workload_id", "workload_sha", "cell_extra",
)
HARNESSES = ("messy", "vllm_bench", "real_agent", "density", "fc_micro", "fc_e2e", "kv_sim")
# llm_standin is the fleet's stand-in for the LLM server, which names itself in
# GET /version. unknown is a server that did not say what it is: such a row is
# not written as vllm.
SERVERS = ("vllm", "kv_sim", "none", "llm_standin", "unknown")
# vft, srpf, aging, attained and vtc are the row tokens of the priority helper's keys
# (copack_agents/priority_proxy.py); vft is its deadline key.
SCHEDS = ("fcfs", "srpf", "vft", "aging", "attained", "vtc", "none")
ADMIT_ORDERS = ("fifo", "warm", "none")
SANDBOX_RUNTIMES = ("process", "firecracker", "mock", "none")
FAKE_HOST = {"kernel": "0.0.0-test", "host_class": "test", "instance_type": "test.none", "gpu_class": "none"}

# Variables of the caller's environment that no git call of this module gets. Each one can
# make git read another repository, work tree, index or object store, or change its diff.
GIT_ENV_DROPPED = (
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_DIFF_OPTS", "GIT_CONFIG_COUNT",
    "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "GIT_CONFIG_PARAMETERS",
)
# The one diff command. Each flag takes one git setting out of the result.
GIT_DIFF_COMMAND = (
    "-c", "core.abbrev=40", "-c", "core.quotepath=true", "diff", "--no-color", "--no-ext-diff",
    "--no-textconv", "--ignore-submodules=none", "--src-prefix=a/", "--dst-prefix=b/", "-U3",
    "--inter-hunk-context=0", "--diff-algorithm=myers", "--no-renames",
)
# The folders whose files are the code of a run. A file there that git does not track and
# does not ignore is a change of the tree.
CODE_FOLDERS = ("copack_agents", "benchmarks", "scripts", "csrc")

_EXPERIMENT_ID = re.compile(r"DRY|OLD|E[0-9][0-9][a-z]?")
_TOKEN = re.compile(r"[a-z0-9_]+")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_PATCH_SHA = re.compile(r"[0-9a-f]{16}")


class ProvenanceError(ValueError):
    """A setting that a results row cannot be built from."""


def experiment_id() -> str:
    """``COPACK_EXPERIMENT_ID``: ``DRY`` (the default), ``OLD``, or ``E``, two digits and an optional letter."""
    exp = os.environ.get("COPACK_EXPERIMENT_ID", "") or "DRY"
    if not _EXPERIMENT_ID.fullmatch(exp):
        raise ProvenanceError("COPACK_EXPERIMENT_ID must be DRY, OLD, or E and two digits with an optional letter")
    return exp


def agent_rng(seed: int, agent_id: str, purpose: str = "") -> random.Random:
    """The random generator of one agent, the same in every process.

    It is seeded from a string, never from ``hash()``, so it does not depend
    on ``PYTHONHASHSEED``. ``purpose`` names a second stream for the same agent.
    """
    return random.Random(f"{seed}:{purpose}:{agent_id}" if purpose else f"{seed}:{agent_id}")


def block_number(option: int | None = None) -> int | None:
    """The block of this run: the harness's own option, or ``COPACK_BLOCK``, or None.

    A block is an integer of 1 or more. The option wins over the variable.
    """
    if option is not None:
        if isinstance(option, bool) or not isinstance(option, int) or option < 1:
            raise ProvenanceError("the block is an integer of 1 or more")
        return option
    text = os.environ.get("COPACK_BLOCK", "")
    if not text:
        return None
    if not re.fullmatch(r"[1-9][0-9]*", text):
        raise ProvenanceError("COPACK_BLOCK must be an integer of 1 or more")
    return int(text)


@dataclass(frozen=True)
class SourceState:
    """The commit and the patch hash of the running tree."""

    commit: str
    patch_sha: str  # first 16 hex of the SHA-256 of the diff against HEAD, "" if clean
    diff: str       # the diff itself, "" if clean or if the tree has no .git
    route: str      # "git" or "env"

    @property
    def dirty(self) -> int:
        return 1 if self.patch_sha else 0


def _untracked_code_files(git: Any) -> list[str]:
    """The files under ``CODE_FOLDERS`` that git does not track and that a tracked rule does not ignore.

    Only the ``.gitignore`` files of the tree count as rules: the operator's own
    exclude file must not hide a code file. A ``.gitignore`` that is itself not
    tracked is listed too, because it could hide its neighbours.
    """
    listed = set(git("ls-files", "--others", "--exclude-per-directory=.gitignore", "-z", "--", *CODE_FOLDERS).split("\0"))
    every = git("ls-files", "--others", "-z", "--", *CODE_FOLDERS).split("\0")
    listed.update(name for name in every if name.rsplit("/", 1)[-1] == ".gitignore")
    return sorted(name for name in listed if name)


def source_state(repo_dir: str | Path | None = None) -> SourceState:
    """The commit and the patch hash, from git or from the environment.

    Route 1 is git in `repo_dir` (default: the folder above this package). It
    counts only when that folder is the top of its own clone. Git runs
    without the caller's git variables, and the diff comes from one fixed
    command. A tracked file marked assume-unchanged or skip-worktree stops
    the run. A code file that git does not track makes the tree dirty, and
    it stops a planned experiment.
    Route 2 is ``COPACK_COMMIT`` and ``COPACK_PATCH_SHA``, which a kit fills
    from its manifest when it ships a tree without ``.git``. An unset or
    empty ``COPACK_PATCH_SHA`` means a clean tree. The call fails only when
    both routes fail, or when both exist and differ.
    """
    repo = str(repo_dir if repo_dir is not None else _default_repo_root())
    env_commit = os.environ.get("COPACK_COMMIT", "")
    env_sha = os.environ.get("COPACK_PATCH_SHA")
    if env_commit and not _COMMIT.fullmatch(env_commit):
        raise ProvenanceError("COPACK_COMMIT is not a commit id of 40 hex digits")
    if env_sha and not _PATCH_SHA.fullmatch(env_sha):
        raise ProvenanceError("COPACK_PATCH_SHA is not 16 hex digits (or empty for a clean tree)")

    # Every git call gets an environment without the variables that send git to another
    # repository, work tree, index or object store, or that change its settings or its diff.
    git_env = {k: v for k, v in os.environ.items() if k not in GIT_ENV_DROPPED}

    def git(*args: str, ok: tuple[int, ...] = (0,)) -> str:
        # safe.directory: the run scripts start a harness with sudo in a clone that another user
        # owns, and git refuses to read such a clone without it. This gives that user nothing
        # new: root already runs the harness code of the same clone.
        # core.fsmonitor=false: no program that the clone's config names is started for a read.
        done = subprocess.run(["git", "-c", "safe.directory=*", "-c", "core.fsmonitor=false", "-C", repo, *args],
                              capture_output=True, env=git_env)
        if done.returncode not in ok:
            raise subprocess.CalledProcessError(done.returncode, "git")
        try:
            return done.stdout.decode("utf-8")
        except UnicodeDecodeError:
            raise ProvenanceError(
                "the uncommitted change of this tree holds text that is not UTF-8, so it cannot be "
                "checked or saved. Commit the change or take it out"
            ) from None

    from_git: SourceState | None = None
    git_error = ""
    try:
        # The git route counts only when the folder is a clone of its own. A tree with no .git
        # that lies inside another clone (a kit unpacked there) must not take that clone's commit.
        top = git("rev-parse", "--show-toplevel").strip()
        if os.path.realpath(top) != os.path.realpath(repo):
            git_error = "the folder is not the top of its own clone"
        else:
            commit = git("rev-parse", "HEAD").strip()
            # A tracked file that git was told not to look at can hold a change that no diff shows.
            hidden = [rec for rec in git("ls-files", "-v", "-z").split("\0") if rec[:1].islower() or rec[:1] == "S"]
            if hidden:
                raise ProvenanceError(
                    f"{len(hidden)} tracked file(s) of this tree are marked assume-unchanged or "
                    "skip-worktree, so a change in them would not show. Take the mark off "
                    "(git update-index --no-assume-unchanged or --no-skip-worktree)"
                )
            # The diff is taken the same way on every host, whatever the operator's git settings
            # say, so that one change gives one patch hash.
            diff = git(*GIT_DIFF_COMMAND, "HEAD")
            # A code file that git does not track is a change too. It is not in the diff against
            # HEAD, so its own diff against nothing is added: its name and its text are then in
            # the patch record, the patch hash depends on them, and the diff check reads them.
            untracked = _untracked_code_files(git)
            for name in untracked:
                diff += git(*GIT_DIFF_COMMAND, "--no-index", "--", "/dev/null", name, ok=(0, 1))
            sha = hashlib.sha256(diff.encode("utf-8")).hexdigest()[:16] if diff else ""
            from_git = SourceState(commit, sha, diff, "git")
            if untracked and leak_check.is_planned_id(experiment_id()):
                raise ProvenanceError(
                    f"{len(untracked)} file(s) under {', '.join(d + '/' for d in CODE_FOLDERS)} "
                    "are not tracked and not ignored. A planned experiment runs only code that is in a "
                    "commit or in the diff of tracked files: commit them or take them out. "
                    # The names are not printed: a name can hold what the leak rule refuses.
                    "This command lists them, from the root of the clone: "
                    f"git ls-files --others --exclude-per-directory=.gitignore -- {' '.join(CODE_FOLDERS)}"
                )
    except (OSError, subprocess.CalledProcessError) as exc:
        # No .git, no git program, or git refuses the clone (for example a clone that another
        # user owns, under sudo). git's own message is not printed: it can hold a path.
        git_error = type(exc).__name__
    if from_git is None:
        if not env_commit:
            raise ProvenanceError(
                f"a results row needs the commit id and found none: git could not give it ({git_error}) "
                "and COPACK_COMMIT is not set. Run from a git clone, or set COPACK_COMMIT and "
                "COPACK_PATCH_SHA (a kit fills them from its manifest)"
            )
        return SourceState(env_commit, env_sha or "", "", "env")
    if env_commit and env_commit != from_git.commit:
        raise ProvenanceError("COPACK_COMMIT and the git HEAD of this tree differ")
    if env_sha is not None and env_sha != from_git.patch_sha:
        raise ProvenanceError("COPACK_PATCH_SHA and the diff of this tree against HEAD differ")
    return from_git


def cell_extra_text(extra: dict[str, Any]) -> str:
    """``key=value`` pairs joined with ``;``, keys in sorted order."""
    for key, val in extra.items():
        if not _TOKEN.fullmatch(str(key)) or str(val) == "" or re.search(r"[;=,]", str(val)):
            raise ProvenanceError(f"cell_extra entry {key} is not a valid key=value pair")
    return ";".join(f"{key}={extra[key]}" for key in sorted(extra))


def new_run_id(harness: str) -> str:
    return f"{harness}-{uuid.uuid4().hex[:16]}"


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _one_of(name: str, value: Any, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise ProvenanceError(f"{name} must be one of {', '.join(allowed)}")
    return str(value)


def provenance(
    harness: str,
    seed: int,
    cell: dict[str, Any],
    *,
    server: str = "none",
    server_version: str = "",
    fc_version: str = "",
    model: str = "",
    harness_version: str | None = None,
    repo_dir: str | Path | None = None,
    state: SourceState | None = None,
    block: int | None = None,
    start_utc: str = "",
) -> dict[str, Any]:
    """The 30 common columns of one new row, in contract order, checked.

    `cell` holds the factors of the cell: ``evict``, ``sched``, ``io_gate``,
    ``admit_order``, ``sandbox_runtime``, ``offload``, ``fleet_n``,
    ``workload_id``, ``workload_sha`` and ``cell_extra`` (a dict). A caller
    that needs the diff of a dirty tree passes its own `state`.
    """
    exp = experiment_id()
    leak_check.require_patterns_file(exp)
    raw_dir(exp, repo_dir)  # a run whose raw logs would go into a results folder builds no row
    src = state if state is not None else source_state(repo_dir)
    if src.diff:
        leak_check.check_diff(src.diff)
    env = os.environ.get
    fake = leak_check.on_off("COPACK_PROVENANCE_FAKE", "0")
    extra = dict(cell.get("cell_extra", {}))
    blk = block_number(block)
    if blk is not None:
        extra["block"] = blk
    evict = str(cell.get("evict", "none"))
    if not _TOKEN.fullmatch(evict):
        raise ProvenanceError("evict must be a token of lower-case letters, digits and _")
    offload = int(bool(cell.get("offload", 0)))
    if offload == 0 and evict != "none":
        raise ProvenanceError("evict must be none when offload is 0")
    row: dict[str, Any] = {
        "schema": RESULTS_SCHEMA,
        "run_id": new_run_id(_one_of("harness", harness, HARNESSES)),
        "experiment_id": exp,
        "harness": harness,
        "commit": src.commit,
        "dirty": src.dirty,
        "patch_sha": src.patch_sha,
        "harness_version": __version__ if harness_version is None else harness_version,
        "server": _one_of("server", server, SERVERS),
        "server_version": server_version,
        "fc_version": fc_version,
        "model": model,
        "gpu_class": FAKE_HOST["gpu_class"] if fake else env("COPACK_GPU_CLASS", "none"),
        "host_class": FAKE_HOST["host_class"] if fake else env("COPACK_HOST_CLASS", "unknown"),
        "instance_type": FAKE_HOST["instance_type"] if fake else env("COPACK_INSTANCE_TYPE", "unknown"),
        # A kernel release can be four numbers and a tag (5.10.0.123-generic). It is spelled as a
        # version, so that it is not refused as an address.
        "kernel": FAKE_HOST["kernel"] if fake else leak_check.spell_version(platform.release()),
        "seed": int(seed),
        "hash_seed": env("PYTHONHASHSEED", "random"),
        "start_utc": start_utc or utc_now(),  # a harness can give the start of its run
        "evict": evict,
        "sched": _one_of("sched", cell.get("sched", "none"), SCHEDS),
        "io_gate": int(bool(cell.get("io_gate", 0))),
        "admit_order": _one_of("admit_order", cell.get("admit_order", "none"), ADMIT_ORDERS),
        "sandbox_runtime": _one_of("sandbox_runtime", cell.get("sandbox_runtime", "none"), SANDBOX_RUNTIMES),
        "offload": offload,
        "enforce_eager": 1 if server == "vllm" and leak_check.on_off("COPACK_ENFORCE_EAGER", "1") else 0,
        "fleet_n": int(cell.get("fleet_n", 0)),
        "workload_id": str(cell.get("workload_id", "")),
        "workload_sha": str(cell.get("workload_sha", "")),
        "cell_extra": cell_extra_text(extra),
    }
    assert tuple(row) == COMMON_COLUMNS
    leak_check.check_row(row)
    return row


def raw_dir(exp: str | None = None, repo_dir: str | Path | None = None) -> Path:
    """The folder for the raw logs of a run: ``<COPACK_RAW_DIR>/runs/<experiment id>``.

    Raw logs (a server log, console output, the output of a VM, a row that was
    refused) are not checked against the leak rule, so this folder is never
    inside a results folder. Three things are refused, each after every link
    on the whole path is followed: a path with a folder named ``results`` in
    it, a path in ``results/`` of the repo, and a path in ``results/`` of the
    working folder. ``COPACK_RAW_DIR`` defaults to ``raw``, and a value that
    is not absolute is taken from the repo folder, not from the working
    folder. The answer is the resolved path, the same text that
    ``copack_check_raw_dir`` of ``scripts/copack_env.sh`` gives (no run
    script sources that file yet). Nothing is
    made here. ``provenance`` calls it, so a run whose raw folder is refused
    builds no row.
    """
    repo = Path(os.path.realpath(repo_dir if repo_dir is not None else _default_repo_root()))
    if exp is None:
        exp = experiment_id()
    elif not _EXPERIMENT_ID.fullmatch(exp):
        raise ProvenanceError("the experiment id must be DRY, OLD, or E and two digits with an optional letter")
    root = Path(os.environ.get("COPACK_RAW_DIR", "") or "raw")
    return check_raw_path((root if root.is_absolute() else repo / root) / "runs" / exp, repo)


def check_raw_path(path: str | Path, repo_dir: str | Path | None = None) -> Path:
    """The resolved form of a path for raw files, or an error when it lies in a results folder.

    The rule of ``raw_dir``, for a harness that builds the path itself: every
    link is followed, and a path is refused when a folder named ``results`` is
    on it, or when it is in ``results/`` of the repo or of the working folder.
    """
    repo = Path(os.path.realpath(repo_dir if repo_dir is not None else _default_repo_root()))
    # One leading slash, as `realpath -m` writes it.
    real = Path(re.sub(r"^/+", "/", os.path.realpath(path)))
    refused = [Path(os.path.realpath(repo / "results"))]
    try:
        refused.append(Path(os.path.realpath(Path.cwd() / "results")))
    except OSError:
        pass  # the working folder is gone, so it has no results folder
    if "results" in real.parts or any(real == r or r in real.parents for r in refused):
        raise ProvenanceError(
            "COPACK_RAW_DIR must not be results/ or a folder in a results folder, also through a link: "
            "raw logs are not checked"
        )
    return real


def check_header(path: str | Path, fieldnames: list[str] | tuple[str, ...]) -> bool:
    """True when the CSV file exists with exactly these columns, False when it does not exist.

    A file with another header stops the run: a writer never appends rows of
    one shape to a file of another.
    """
    p = Path(path)
    if not p.exists():
        return False
    with p.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if header != list(fieldnames):
        raise ProvenanceError(f"{p.name} exists with a different header; give the run a new file")
    return True
