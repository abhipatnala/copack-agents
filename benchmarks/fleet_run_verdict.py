"""Is the LLM stand-in's side of a fleet run clean?

The stand-in ends with code 0 only when every request was a call of the file,
no client went away, its stop cut no call and no answer was late. A replay
with a horizon closes the calls that are open at the horizon, and the stand-in
sees each of them as a client that went away: it then ends with code 3, as it
does for a late answer. A run script must tell the two apart:

  python3 -m benchmarks.fleet_run_verdict --standin-log LOG --standin-exit 3 --open-turns 2

reads the `end` line of the stand-in's log, prints one JSON line, and ends
with code 0 for a clean run and 3 for any other. A run is clean when the
stand-in ended with code 0, or when it ended with code 3 and its only cause is
`client_gone` with at most the row's open_turns clients gone. A late answer,
a refused request, a call that the stop cut, or more clients gone than open
turns is not clean.

Why "at most" and not "exactly": an answer that leaves at the horizon is
written by the stand-in, which counts the call as served, while the harness
has closed the call and counts it as open. The built fleet files have many
calls that end on a whole second of the file's clock, so a horizon at a round
time meets such calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence


def standin_verdict(exit_code: int, end: dict[str, Any], open_turns: int) -> tuple[bool, str]:
    """(clean, why) from the stand-in's exit code, its `end` line and the row's open_turns."""
    if end.get("ev") != "end":
        return False, "the stand-in's log has no end line"
    unclean = list(end.get("unclean") or [])
    if exit_code == 0 and not unclean:
        return True, "clean"
    gone = end.get("client_gone")
    if (
        exit_code == 3 and unclean == ["client_gone"]
        and isinstance(gone, int) and not isinstance(gone, bool) and 0 < gone <= open_turns
    ):
        return True, f"clean: the {gone} clients that went away are among the {open_turns} calls cut at the horizon"
    if unclean == ["client_gone"]:
        return False, f"{gone} clients went away, and the row has {open_turns} open turns"
    return False, f"exit code {exit_code}, not clean for: {', '.join(unclean) or 'no cause named'}"


def last_line(path: str | Path) -> dict[str, Any]:
    """The last JSON line of the stand-in's log, or {} when there is none."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        end = json.loads(lines[-1]) if lines else {}
    except (OSError, ValueError):
        return {}
    return end if isinstance(end, dict) else {}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verdict on the stand-in's side of a fleet run")
    ap.add_argument("--standin-log", required=True, help="The stand-in's log file of the run")
    ap.add_argument("--standin-exit", required=True, type=int, help="The stand-in's exit code")
    ap.add_argument("--open-turns", type=int, default=0, help="open_turns of the run's row (0 with no horizon)")
    args = ap.parse_args(argv)
    end = last_line(args.standin_log)
    clean, why = standin_verdict(args.standin_exit, end, args.open_turns)
    print(json.dumps({
        "clean": clean, "why": why, "standin_exit": args.standin_exit, "open_turns": args.open_turns,
        "unclean": end.get("unclean", []), "client_gone": end.get("client_gone", ""),
        "late_calls": end.get("late_calls", ""), "calls_cut": end.get("calls_cut", ""),
    }, sort_keys=True))
    return 0 if clean else 3


if __name__ == "__main__":
    sys.exit(main())
