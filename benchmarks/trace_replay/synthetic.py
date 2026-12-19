"""Today's synthetic fleet as a fleet file (schema copack-fleet/1).

    python3 -m benchmarks.trace_replay.synthetic --n 48 --seed 42 --out fleet.json

The agents come from `sample_messy_fleet` of the fleet benchmark, with no
change to that function. Each profile maps to one agent:

- `agent_id`, `tier`, `repo_idx`, `target_rss_mb`: as in the profile.
  `numeric_id` = index + 1. `prompt_content` = `repo`. `session_ref` = "".
- `arrival_ms` = `arrival_delay_s` x 1000.
- One call per turn. Call t has `prompt_tokens` =
  min(`max_prompt_chars`, `init_context_chars` + (t + 1) x
  `delta_chars_per_turn`) // 4, `cached_tokens` = the previous call's
  `prompt_tokens` (0 for call 0) and `output_tokens` = `max_output_tokens`.
- Call 0 runs `analyze`. Later calls run `patch_and_test`, or
  `patch_and_test+analyze` when `extra_pytest_passes` is 2. `ms` is null:
  the tool takes as long as the real operation takes.
- `gap_ms` = 0 for call 0 and `idle_pause_s` x 1000 for later calls.
  `gap_after_tool_ms` = 0. `end` has no tool and no gap.
- `initiator` = `user` for call 0 and for every call of a `sleeper`, and
  `agent` for the other calls.

The sample depends on the number of repositories the harness finds. The
default is 4, the number the recorded runs used.

Known difference: the harness adds a turn header of about 90 characters to
each turn's prompt. The token counts here do not include it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from benchmarks.messy_real_world_stress import MessyAgentProfile, sample_messy_fleet

from .convert import check_out_path, fleet_bytes, workload_sha
from .fleet_check import check_fleet
from .trace_io import CLI_ERRORS, cli_error_text

MAX_CONTEXT_TOKENS = 28672
CHARS_PER_TOKEN = 4


def profile_to_agent(profile: MessyAgentProfile, index: int) -> dict:
    later_op = "patch_and_test+analyze" if profile.extra_pytest_passes == 2 else "patch_and_test"
    calls = []
    prev_prompt = 0
    for t in range(profile.turns):
        chars = min(profile.max_prompt_chars, profile.init_context_chars + (t + 1) * profile.delta_chars_per_turn)
        prompt = chars // CHARS_PER_TOKEN
        op = "analyze" if t == 0 else later_op
        calls.append({
            "initiator": "user" if (t == 0 or profile.tier == "sleeper") else "agent",
            "gap_ms": 0.0 if t == 0 else round(profile.idle_pause_s * 1000.0, 3),
            "tool": {"name": op.upper(), "op": op, "ms": None, "n_calls": 1},
            "gap_after_tool_ms": 0.0,
            "prompt_tokens": prompt,
            "cached_tokens": prev_prompt,
            "output_tokens": profile.max_output_tokens,
        })
        prev_prompt = prompt
    return {
        "agent_id": profile.agent_id,
        "numeric_id": index + 1,
        "tier": profile.tier,
        "session_ref": "",
        "prompt_content": "repo",
        "repo_idx": profile.repo_idx,
        "target_rss_mb": profile.target_rss_mb,
        "arrival_ms": round(profile.arrival_delay_s * 1000.0, 3),
        "calls": calls,
        "end": {"tool": None, "gap_ms": 0.0},
    }


def build_synthetic_fleet(n: int, seed: int = 42, num_repos: int = 4) -> dict:
    profiles = sample_messy_fleet(total_n=n, num_repos=num_repos, seed=seed)
    fleet = {
        "schema": "copack-fleet/1",
        "workload_id": f"messy-n{n}-s{seed}",
        "seed": seed,
        "source": {
            "kind": "synthetic",
            "name": f"sample_messy_fleet of benchmarks/messy_real_world_stress.py; num_repos={num_repos}",
            "licence": "Apache-2.0",
        },
        "scaling": {
            "max_context_tokens": MAX_CONTEXT_TOKENS,
            "chars_per_token": float(CHARS_PER_TOKEN),
            "prompt_rule": "none",
            "idle_compression": 1.0,
            "capped_calls": 0,
            "cached_clamped_calls": 0,
        },
        "agents": [profile_to_agent(p, i) for i, p in enumerate(profiles)],
    }
    check_fleet(fleet)
    return fleet


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synthetic messy fleet -> fleet file (copack-fleet/1)")
    ap.add_argument("--n", type=int, required=True, help="fleet size, as one value of --n-list")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-repos", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.n < 1 or args.num_repos < 1:
        ap.error("--n and --num-repos must be 1 or more")
    if args.seed < 0:
        ap.error("--seed must be 0 or more")  # the id's `-s<seed>` part holds digits only
    check_out_path(ap, args.out)
    try:
        fleet = build_synthetic_fleet(args.n, args.seed, args.num_repos)
        data = fleet_bytes(fleet)
        Path(args.out).write_bytes(data)
    except CLI_ERRORS as exc:  # one line and exit code 2, as the converter
        ap.error(cli_error_text(exc))
    print(json.dumps({
        "workload_id": fleet["workload_id"],
        "workload_sha": workload_sha(data),
        "bytes": len(data),
        "agents": len(fleet["agents"]),
        "calls": sum(len(a["calls"]) for a in fleet["agents"]),
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
