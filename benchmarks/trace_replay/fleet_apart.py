"""Check that fleet files share no session with each other or with any other draw.

    python3 -m benchmarks.trace_replay.fleet_apart --files A.json B.json ... \
        --against FOLDER_OR_FILE [FOLDER_OR_FILE ...]

An experiment whose sessions were used before (to build a model, to tune a
constant, in another experiment) does not test anything new on them. This
check shows that the files of an experiment hold none of those sessions.

`--files` are the experiment's built fleet files. No two of them share a
session (`session_ref`), and no file holds one session twice.

Each `--against` is one of:

- a folder: every `*.json` under it is a fleet file (one draw each), and
  every line of a `*.jsonl` under it that has a list `sessions` is one
  draw (as the simulator's `manifest.jsonl`). Other files are not read.
- a fleet file (`*.json`), or a `*.jsonl` file as above.
- an id list (any other file): the first word of each line that is not
  empty and does not start with `#`. Its SHA-256 is printed, so a list
  can be named by its checksum.

It prints one line for each pair of `--files`, one line for each draw,
and a last line `RESULT APART ...` (exit code 0) or `RESULT SHARED ...`
(exit code 1). A file that cannot be read ends the run with one line and
exit code 2. A draw that is one of `--files` is refused (exit code 2).
Paths are printed from the name of the folder or file given.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

FLEET_SCHEMA = "copack-fleet/1"


class ApartError(ValueError):
    """An input that cannot be read. The message names the file, not the host's path."""


def fleet_ids(path: Path, name: str) -> list[str]:
    """The `session_ref` of each agent of a fleet file, in the file's order."""
    try:
        fleet = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ApartError(f"{name}: not a readable JSON file ({type(exc).__name__})") from None
    if not isinstance(fleet, dict) or fleet.get("schema") != FLEET_SCHEMA or not isinstance(fleet.get("agents"), list):
        raise ApartError(f"{name}: not a fleet file of schema {FLEET_SCHEMA}")
    ids = []
    for agent in fleet["agents"]:
        ref = agent.get("session_ref") if isinstance(agent, dict) else None
        if not isinstance(ref, str) or not ref:
            raise ApartError(f"{name}: an agent with no session_ref")
        ids.append(ref)
    return ids


def jsonl_draws(path: Path, name: str) -> list[tuple[str, set[str]]]:
    """One draw for each line with a list `sessions`."""
    out = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ApartError(f"{name}: cannot be read ({type(exc).__name__})") from None
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ApartError(f"{name}:{number}: not a JSON line") from None
        sessions = row.get("sessions") if isinstance(row, dict) else None
        if sessions is None:
            continue
        if not isinstance(sessions, list) or not all(isinstance(s, str) and s for s in sessions):
            raise ApartError(f"{name}:{number}: sessions is not a list of ids")
        out.append((f"{name}:{number}", set(sessions)))
    return out


def id_list(path: Path, name: str) -> tuple[set[str], str]:
    """The ids of a list (first word of each line), and the SHA-256 of the file's bytes."""
    try:
        data = path.read_bytes()
        text = data.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ApartError(f"{name}: cannot be read as text ({type(exc).__name__})") from None
    ids = {ln.split()[0] for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")}
    if not ids:
        raise ApartError(f"{name}: the id list holds no id")
    return ids, hashlib.sha256(data).hexdigest()


def against_draws(arg: str) -> list[tuple[str, Path | None, set[str], str | None]]:
    """(name, path of a fleet file or None, ids, SHA-256 of an id list or None) for each draw of one --against."""
    path = Path(arg)
    name = path.name or arg
    if path.is_dir():
        out = []
        for p in sorted(path.rglob("*")):
            rel = f"{name}/{p.relative_to(path).as_posix()}"
            if p.is_file() and p.suffix == ".json":
                out.append((rel, p, set(fleet_ids(p, rel)), None))
            elif p.is_file() and p.suffix == ".jsonl":
                out.extend((n, None, ids, None) for n, ids in jsonl_draws(p, rel))
        if not out:
            raise ApartError(f"{name}: the folder holds no fleet file and no draw")
        return out
    if not path.is_file():
        raise ApartError(f"{name}: no such file or folder")
    if path.suffix == ".json":
        return [(name, path, set(fleet_ids(path, name)), None)]
    if path.suffix == ".jsonl":
        draws = jsonl_draws(path, name)
        if not draws:
            raise ApartError(f"{name}: no line with a list sessions")
        return [(n, None, ids, None) for n, ids in draws]
    ids, sha = id_list(path, name)
    return [(name, None, ids, sha)]


def check(files: list[str], against: list[str], out=print) -> int:
    """Print the check's lines. Returns 0 (apart) or 1 (a shared id). Raises ApartError."""
    mine: list[tuple[str, Path, list[str]]] = []
    for arg in files:
        path = Path(arg)
        mine.append((path.name, path.resolve(), fleet_ids(path, path.name)))
    shared_total, bad = 0, 0
    for name, _, ids in mine:
        twice = len(ids) - len(set(ids))
        out(f"file {name}: {len(ids)} sessions, {twice} twice")
        bad += twice > 0
        shared_total += twice
    for (a, _, ia), (b, _, ib) in itertools.combinations(mine, 2):
        shared = len(set(ia) & set(ib))
        out(f"apart {a} {b}: shared {shared}")
        bad += shared > 0
        shared_total += shared
    all_mine = set().union(*(set(ids) for _, _, ids in mine))
    paths = {p for _, p, _ in mine}
    draws = 0
    for arg in against:
        for name, path, ids, sha in against_draws(arg):
            if path is not None and path.resolve() in paths:
                raise ApartError(f"{name}: is one of --files")
            shared = len(all_mine & ids)
            what = f"id list, sha256 {sha}" if sha is not None else "draw"
            out(f"against {name}: {what}, {len(ids)} ids, shared {shared}")
            draws += 1
            bad += shared > 0
            shared_total += shared
    word = "APART" if bad == 0 else "SHARED"
    out(f"RESULT {word} files={len(mine)} sessions={len(all_mine)} draws={draws} "
        f"failed_checks={bad} shared_ids={shared_total}")
    return 0 if bad == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check that fleet files share no session with each other "
                                             "or with any other draw")
    ap.add_argument("--files", nargs="+", required=True, help="the experiment's built fleet files")
    ap.add_argument("--against", nargs="+", required=True,
                    help="folders of fleet files and manifest.jsonl draws, fleet files, or id lists")
    args = ap.parse_args(argv)
    try:
        return check(args.files, args.against)
    except ApartError as exc:  # one line, exit code 2
        ap.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
