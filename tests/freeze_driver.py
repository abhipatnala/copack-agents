"""A coordinator process that runs one freeze merge, for the kill tests.

Usage: freeze_driver.py ROOT GOLDEN_VMSTATE GOLDEN_MEM AGENT DIFF VMSTATE_NEW

Builds an FCCoordinator over ROOT, registers the agent and runs the merge step
of a freeze (`_merge_and_commit`). The test kills this process, or its whole
process group, at a chosen moment. Prints READY before the merge starts and
the merge report when it ends.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from crashsafe_support import make_coordinator  # noqa: E402

TIER_MB = 672


def main() -> int:
    root, g_vmstate, g_mem, agent, diff, vmstate_new = sys.argv[1:7]
    coord = make_coordinator(Path(root))
    coord.register_golden_snapshot(TIER_MB, g_vmstate, g_mem)
    rec = coord.register_agent(agent, 7, tier_mb=TIER_MB)
    print("READY", flush=True)
    info = coord._merge_and_commit(rec, Path(diff), Path(vmstate_new))
    print(json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
