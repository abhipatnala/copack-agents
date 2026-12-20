"""The command lines of experiment E-KV-1b (id E11b): eviction order by scheduler on the trace replay.

    python3 -m benchmarks.e_kv_1b_commands --files twin-M --fleets-dir FLEETS --access-log-dir LOGS [--dry-run]
    python3 -m benchmarks.e_kv_1b_commands --files long --experiment E-KV-1d --fleets-dir FLEETS --access-log-dir LOGS

It prints one call of scripts/run_messy_real_world_gpu.sh for each seed and
fleet size. Seed s runs on the fleet file with selection seed s, as
benchmarks/trace_replay/fleets.built names it. Each call gives the script the
workload_sha that its fleet file must have, so two cells of a pair cannot run
on two different files: another file stops the call before a server starts.

The table has two files for a seed and 48 agents: the long file, and its
twin M (the tag twin-M), in which every agent keeps its first calls only.
`--files` names the one to run. With no name the command stops, because it
does not choose between the two. The long files run in both sizes, 10
calls. The twins M run in the sizes that have a twin: 48 agents, 5 calls.

The orders are the eviction levels that the fleet harness can run. The
oracle order (phase_eta_v1_oracle) is not in the list: the harness refuses
it, because it does not publish the true time to an agent's next request.

E-KV-1d (id E11d) runs the other keys of the priority helper under the
paper's order, on the same fleet files. Its arrival-order cell and its
deadline-key cell are the E-KV-1b cells of the same seed.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

EXPERIMENT = "E-KV-1b"
# The experiment id of each list. E-KV-1d runs on the fleet files of E-KV-1b.
EXPERIMENT_IDS = {"E-KV-1b": "E11b", "E-KV-1d": "E11d"}
# vLLM's own LRU, the same order through the plugin (it writes the access
# log), vLLM's own ARC, then the plugin's other levels.
ORDERS = ("lru", "lru_logged", "arc", "closed_only", "phase_eta_v1", "ttl_hold", "idle_share")
SCHEDULERS = ("fcfs", "vft")  # arrival order, and the deadline key
# E-KV-1d: the other keys of the priority helper, under the paper's order.
KEYS_1D = ("srpf", "aging", "attained", "vtc")
ORDER_1D = "phase_eta_v1"
SIZES = (48, 96)
SEEDS = (42, 43, 44, 45, 46)
# The file of a seed and size: the long file, or its twin M, in which every
# agent keeps its first calls only. The table marks a twin M with this tag.
LONG, TWIN = "long", "twin-M"
FILES = (LONG, TWIN)
BUILT = Path(__file__).resolve().parent / "trace_replay" / "fleets.built"
SCRIPT = "scripts/run_messy_real_world_gpu.sh"


def cells(experiment: str = EXPERIMENT) -> list[str]:
    """Every cell of one call, with the I/O gate and the warm admit order.

    E-KV-1b: each order under each scheduler. E-KV-1d: each other key under the paper's order.
    """
    if experiment == "E-KV-1d":
        return [f"{ORDER_1D}.{key}.gate.warm" for key in KEYS_1D]
    return [f"{order}.{sched}.gate.warm" for order in ORDERS for sched in SCHEDULERS]


def block_of(seed: int) -> int:
    """The block of a seed's rows: the number of its launch, 1 for the first seed.

    The analysis takes the launch as the replicate and needs the block in every
    row. A seed that runs again in another launch gets that launch's number.
    """
    return SEEDS.index(seed) + 1


def fleet_files(built: Path = BUILT, files: str | None = None) -> dict[tuple[int, int], tuple[str, str]]:
    """(seed, size) -> (workload_id, workload_sha) of the experiment's fleet files in the table.

    `files` names the file of a seed and size: "long", or "twin-M" for the
    line with the tag twin-M in its first field. With no name, a seed and
    size that has both files stops the call.
    """
    if files is not None and files not in FILES:
        raise ValueError(f"unknown choice of files {files!r}; expected one of {', '.join(FILES)}")
    found: dict[tuple[int, int], dict[str, tuple[str, str]]] = {}
    for line in built.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        tags = fields[0].split(",") if fields else []
        if not fields or fields[0].startswith("#") or EXPERIMENT not in tags:
            continue
        if len(fields) != 19:
            raise ValueError(f"{built.name}: a line of {EXPERIMENT} does not have 19 fields")
        kind = TWIN if TWIN in tags else LONG
        key = (int(fields[8]), int(fields[1]))
        if kind in found.setdefault(key, {}):
            raise ValueError(f"{built.name}: two {kind} lines of {EXPERIMENT} have seed {key[0]} and size {key[1]}")
        found[key][kind] = (fields[9], fields[10][:16])
    out: dict[tuple[int, int], tuple[str, str]] = {}
    for key, kinds in found.items():
        if files is None and len(kinds) > 1:
            raise ValueError(
                f"{built.name} has two fleet files of {EXPERIMENT} for seed {key[0]} and size {key[1]}, "
                f"the long file and its twin M: name one with --files {LONG} or --files {TWIN}"
            )
        if files is None:
            out[key] = next(iter(kinds.values()))
        elif files in kinds:
            out[key] = kinds[files]
    return out


def command_lines(
    fleets_dir: str, access_log_dir: str, dry_run: bool = False, built: Path = BUILT, experiment: str = EXPERIMENT,
    files: str | None = None,
) -> list[str]:
    """One script call for each seed and size, in the order of the launches: seed first.

    The twins M run in the sizes that have a twin. Every other list runs in both sizes.
    """
    if experiment not in EXPERIMENT_IDS:
        raise ValueError(f"unknown experiment {experiment!r}; expected one of {', '.join(EXPERIMENT_IDS)}")
    chosen = fleet_files(built, files)
    sizes = tuple(n for n in SIZES if any(size == n for _seed, size in chosen)) if files == TWIN else SIZES
    if not sizes:
        raise ValueError(f"{built.name} has no twin M of a fleet file of {EXPERIMENT}")
    lines = []
    for seed in SEEDS:
        for size in sizes:
            if (seed, size) not in chosen:
                raise ValueError(f"{built.name} has no fleet file of {EXPERIMENT} for seed {seed} and size {size}")
            workload_id, sha = chosen[(seed, size)]
            argv = [
                "bash", SCRIPT, "--cells", ",".join(cells(experiment)), "--seeds", str(seed),
                "--fleet-file", str(Path(fleets_dir) / f"{workload_id}.json"), "--fleet-sha", sha,
                "--access-log-dir", access_log_dir,
                # The block is the launch, and each seed runs in the launch of its seed.
                "--block", str(block_of(seed)),
            ]
            if dry_run:
                argv.append("--dry-run")
            lines.append(
                f"COPACK_EXPERIMENT_ID={EXPERIMENT_IDS[experiment]} " + " ".join(shlex.quote(a) for a in argv)
            )
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fleets-dir", required=True, help="The folder that holds the built fleet files")
    ap.add_argument("--access-log-dir", required=True, help="The folder for the access log of each run")
    ap.add_argument("--dry-run", action="store_true", help="Print the calls with --dry-run: no server starts")
    ap.add_argument("--experiment", choices=tuple(EXPERIMENT_IDS), default=EXPERIMENT,
                    help="E-KV-1b (default), or E-KV-1d: the other scheduler keys under the paper's order")
    ap.add_argument("--files", choices=FILES, default=None,
                    help="Which file of a seed and size: the long file or its twin M. "
                         "Needed when the table has both for one seed and size")
    args = ap.parse_args(argv)
    try:
        lines = command_lines(args.fleets_dir, args.access_log_dir, args.dry_run, experiment=args.experiment,
                              files=args.files)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
