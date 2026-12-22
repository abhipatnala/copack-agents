"""Stand-in for a reset of the host, as the external command of the crash driver's kind K4.

The driver runs it at the hook, after it has synced what the verdict needs.
It ends every process of the trial (their sessions are in the trial's
partial.json) and then the driver itself, with SIGKILL and with no word to
any of them. What a reset does to the kernel's unsynced writes it does not
model: the files are as a kill leaves them.

A reset gives the host a new boot. The driver of the tests reads its boot id
from the file that --standin-boot-file names; this stand-in writes a new id into
it. With E3_FAKE_RESET_SAME_BOOT=1 it does not: the host "did not go down".

Made states, each chosen by a variable, change the trial's folders after the
processes are gone and before the driver dies:

  E3_FAKE_RESET_LOSE_COMMIT=1    remove the committed journal: the commit that
                                 the hook's line names is then not on the disk
  E3_FAKE_RESET_DAMAGE_PAGE=1    write other bytes over one heap page that the
                                 target's delta holds
  E3_FAKE_RESET_DROP_AGENT=<id>  give that agent's snapshot folder another name:
                                 its committed state is gone
  E3_FAKE_RESET_DROP_GOLDEN=1    give the golden folder another name: the new
                                 coordinator cannot start its wakes
  E3_FAKE_RESET_SPLIT_MARK=1     write state 9 into the guest's mark file (page 1
                                 of the target's delta): the file then says
                                 another state than the guest's variable
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

PAGE = 4096


def main() -> int:
    tdir = Path(os.environ["E3_TRIAL_DIR"])
    out = tdir.parent.parent
    partial = json.loads((tdir / "partial.json").read_text())
    trial = json.loads((tdir / "trial.json").read_text())
    options = json.loads((out / "host-only" / "e3-crash-options.json").read_text())
    sids = set(partial["sids"])
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:   # until none of them is left: the files below must not change under us
        left = []
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    fields = Path(f"/proc/{entry}/stat").read_text().rpartition(")")[2].split()
                    if int(fields[3]) in sids and fields[0] not in ("Z", "X"):
                        left.append(int(entry))
                except (OSError, ValueError, IndexError):
                    pass
        # A reset stops all of them at once. All are stopped first and killed then: a
        # coordinator that sees its helper die before its own signal comes would replay the
        # journal (after the process ids wrap, the helper's is the lower one and is met first).
        for sig in (signal.SIGSTOP, signal.SIGKILL):
            for pid in left:
                try:
                    os.kill(pid, sig)
                except OSError:
                    pass
        if not left:
            break
        time.sleep(0.01)
    target = trial["agents"][-1]["agent"]
    data = Path(options["data"])
    snaps = data / "t" / trial["trial_id"] / "snapshots"
    delta = snaps / target / "mem.delta"
    if os.environ.get("E3_FAKE_RESET_LOSE_COMMIT") == "1":
        Path(str(delta) + ".redo").unlink()
    if os.environ.get("E3_FAKE_RESET_DAMAGE_PAGE") == "1":
        raw = delta.read_bytes()
        idx = next(i for i in range(4, len(raw) // PAGE) if raw[i * PAGE:(i + 1) * PAGE].strip(b"\0"))
        fd = os.open(delta, os.O_WRONLY)
        try:
            os.pwrite(fd, b"\x5a" * PAGE, idx * PAGE)
        finally:
            os.close(fd)
    if os.environ.get("E3_FAKE_RESET_SPLIT_MARK") == "1":
        text = f"{target} 9\n".encode("ascii")
        fd = os.open(delta, os.O_WRONLY)
        try:
            os.pwrite(fd, (len(text).to_bytes(4, "little") + text).ljust(PAGE, b"\0"), PAGE)
        finally:
            os.close(fd)
    drop = os.environ.get("E3_FAKE_RESET_DROP_AGENT", "")
    if drop:
        os.rename(snaps / drop, snaps / f"{drop}.gone")
    if os.environ.get("E3_FAKE_RESET_DROP_GOLDEN") == "1":
        os.rename(data / "golden", data / "golden.gone")
    boot = options.get("standin_boot_file")
    if boot and os.environ.get("E3_FAKE_RESET_SAME_BOOT") != "1":
        Path(boot).write_text(f"boot-after-{time.monotonic_ns()}\n")
    os.kill(int(os.environ["E3_DRIVER_PID"]), signal.SIGKILL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
