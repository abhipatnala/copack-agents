# E3: the reboot flow (K4 host reset, K5 clean reboot)

E3 interrupts a freeze and checks which state each agent wakes with. Two kinds of
interruption restart the host: K4 writes `b` to `/proc/sysrq-trigger` at the hook (a reset
with no sync and no unmount), K5 runs `systemctl reboot` there. This folder is what makes a
plan survive that: the step that sends the reset, and what runs after the boot.

| File | What |
|---|---|
| `reboot_flow.py reset` | The command that the crash driver runs at the hook. It syncs the trial's records on the root volume, then triggers. |
| `copack-e3-timer.service` | Early in every boot, before the network: `boot.sh timer`, the shutdown timer alone. |
| `copack-e3-boot.service` | After the timer's unit and the network: `boot.sh`, the timer once more and then the flow. |
| `boot.sh` | The marker, the shutdown timer, then `reboot_flow.py boot`. |
| `reboot_flow.py boot` | Host setup that a reboot drops, the drive by its UUID, the check before any wake, then the driver's `resume`. |
| `reboot_flow.py probe` | One SysRq write and one clean reboot, each timed over the reboot. For the first paid launch. |
| `reboot_flow.py verify` | Checks the settings, the marker and the installed units. Changes nothing. |

Tests: `tests/test_e3_reboot.py`. They use stand-ins only and restart nothing.

## What must hold

1. Nothing here makes, wipes or repairs a file system. The drive is mounted by its UUID
   with `noatime,nofail` and then checked. A mount that fails after a reset is a finding:
   the kernel log, the mount's own output and a list of the block devices go to the root
   volume, and the plan stops. The drive is not touched again.
2. A reset is sent only after the records are synced on the root volume, each file and
   its directory: every `hook-*.json` of the trial, every ledger of the trial (the target's
   holds the "commit reached" line), `partial.json`, the driver's state file with its
   `.prev`, the folder `OUT/trials`, and the reset's own mark and armed line. There is no
   sync of all file systems, which would also sync the drive under test.
3. The trigger is a stand-in by default: a line in `trigger.standin`. The real SysRq write
   and the real reboot need `--real`, and `--real` is refused (exit 4) unless
   `/etc/copack-e3/host.marker` holds `machine_id=<this machine's /etc/machine-id>`.
   `boot.sh` does nothing at all on a machine without that marker. Under a stand-in root
   (`E3_ROOT`), `--real` is also refused when the trigger's path leaves that root by a link.
4. After a boot the shutdown timer is set before anything else. The end time is
   `E3_END_EPOCH`, exactly 10 digits of seconds. A clock at or past it powers the machine
   off at once. Five minutes and no plan when the settings cannot be read, the end is in
   another form (for example in ms), the end is more than 12 hours ahead, or the clock
   cannot be read as 13 digits of ms.
5. No error in the flow after a boot ends in a traceback: it writes `STOPPED` with the
   reason, reports, and leaves the timer to end the machine.

## One grammar for the marker and the settings

`boot.sh` and `reboot_flow.py` both read `/etc/copack-e3/host.marker` and
`/etc/copack-e3/reboot.env`. They read them the same way, and a test gives both the same
odd files:

- Plain ASCII: printable characters and tab. Any other byte refuses the whole file (so
  bytes that are not UTF-8 do, and a path with a letter outside ASCII does too). This holds
  for a comment line as well: a dash or a quote of another alphabet in a comment refuses
  the file.
- A line is empty, or starts with `#` at column 0, or is `KEY=VALUE`: the key at column 0,
  letters, digits and `_`, no blank before `=`. Blanks at the line's end are dropped.
- Any other line, and a key that is there twice, refuses the whole file.
- `/etc/machine-id` is one line of 1 to 64 letters, digits and `-`. Anything else names no
  machine.

A refused marker names no machine. Refused settings mean 5 minutes and no plan at a boot,
and a refusal (exit 3) for every command. The files are read, never run.

## Settings: `/etc/copack-e3/reboot.env`

Written once at the machine's setup.

| Key | Meaning |
|---|---|
| `E3_END_EPOCH` | Needed. The launch's fixed end in **seconds** since 1970: exactly 10 digits, at most 12 hours ahead. The shutdown timer counts down to it. |
| `E3_DRIVE_UUID` | Needed. The file system UUID of the experiment's drive: hex digits and `-`. Refused: a UUID whose last group is digits only, or that has three groups in a row of digits only (the three middle groups of the usual form). Such a UUID reads as an account number in a log. The kit gives the drive a UUID that passes when it makes the file system. |
| `E3_MOUNT_DIR` | Where it is mounted. Default `/mnt/nvme`. |
| `E3_REPO_DIR` | Needed. The repository, on the root volume. The two units start `boot.sh` from it (below). Letters, digits, `.`, `_`, `/` and `-` only: the value goes into the units' `ExecStart` lines, where systemd reads `%` and `$` in its own way. |
| `E3_STATE_DIR` | This flow's own records, on a disk file system of the root volume. Default `/var/lib/copack-e3`. The kit writes the clock into `last-epoch-ms` there at setup (below). |
| `E3_OUT_DIR` | The crash driver's `--out`, on the root volume. Not set: no plan is resumed. |
| `E3_DATA_DIR` | The crash driver's `--data`, on the drive. Default: the mount folder. |
| `COPACK_EXPERIMENT_ID` | Needed. The run's id, given to the driver's `resume` after every boot: `E62` for E3, `E62s` for its smoke launch, `DRY` on stand-ins. The unit starts with a clean environment, so this file is where the id comes back from. It must have the form of `copack_agents/provenance.py` and be the id that the run started with (the state file's key `exp`), or the plan stops. |
| `COPACK_LEAK_PATTERNS_FILE` | Needed with a planned id (`E..`): the pattern file, which may be empty. It must be a file after the boot, so it lives on the root volume. Not given to the driver with `DRY` or `OLD`. |
| `E3_HOST_SETUP_CMD` | Optional. One more setup command after the mount (for example a `swapon`). |
| `E3_REPORT_CMD` | Optional. Called as `<command> boot\|stop\|probe\|end <path>`, for an upload, with a limit of 120 s. Its failure stops nothing. `end` comes when the driver's `resume` has returned: what ran the plan before the reboot is gone, so this is where the kit takes the rows and ends the machine. |

Every folder is an absolute path with no blank and no `..`. The two commands are split into
words once, when the settings are read, and run with no shell: `$( )`, `;` and `|` are plain
words. An open quote is a fault of the settings. A fault in a value is named by `verify`,
stops the plan at a boot, and refuses a reset.

## The units

Both unit files are templates. At the machine's setup the launch kit:

1. writes the settings and the marker;
2. replaces `__E3_REPO_DIR__` in both files with the value of `E3_REPO_DIR`, and copies them
   to `/etc/systemd/system/`;
3. enables both, without starting them;
4. writes the clock into `$E3_STATE_DIR/last-epoch-ms` (`date -u +%s%3N`: one line, 13
   digits), so that the first boot's timer has a floor too;
5. runs `python3 $E3_REPO_DIR/scripts/e3/reboot/reboot_flow.py verify` and goes on only
   after `VERIFY OK`. `verify` asks for that file, and tests the end time from the later
   of the clock and the file, as a boot does.

`verify` reads the two installed files and refuses when an `ExecStart` line does not name
`boot.sh` of `E3_REPO_DIR`, when the repository is on the experiment's drive (it is mounted
after the units start), or when the flow that runs is not the one under `E3_REPO_DIR`. A
boot stops the plan for the last of these too. Nothing in this folder installs, enables or
starts a unit.

`copack-e3-timer.service` waits for the root file system and `systemd-logind` only, so a
boot that hangs on the network still has its timer. `copack-e3-boot.service` needs it and
starts after it.

## The shutdown timer, step by step

1. The clock is `date -u +%s%3N`, 13 digits. The timer counts from the later of the clock
   and `last-epoch-ms`, the latest time that this machine wrote down. So a clock that a
   reboot sets back cannot move the timer out. `boot.sh` writes that time back at every
   boot, the flow writes it again with a sync, and the reset step writes it before each
   reset. It never goes back. What the node cannot see is how long it was down with a
   clock that came back wrong: the stop outside the node covers that.
2. `shutdown -h +<whole minutes left>`, then a check that
   `/run/systemd/shutdown/scheduled` names a power-off at that time, give or take 2
   minutes. An older schedule that was not replaced does not pass.
3. When `shutdown` is missing, fails, or set nothing:
   `systemd-run --on-active=<seconds> systemctl poweroff`.
4. When that fails too, and whenever the end has come: power off now, by the first of
   these that works: `shutdown -h now`, `systemctl poweroff`,
   `systemctl poweroff --force --force`.

## The reset step

The crash driver gets it as its external command and gives the trial's folder in
`E3_TRIAL_DIR`:

```
python3 -m benchmarks.e3_crash run ... \
  --external "K4=python3 scripts/e3/reboot/reboot_flow.py reset --kind K4 --real" \
  --external "K5=python3 scripts/e3/reboot/reboot_flow.py reset --kind K5 --real"
```

Without `--real` the same command writes the stand-in line and returns 0, for a dry run.

It refuses, with exit 3 and no trigger, when: the trial has no hook line, no ledger, or no
`partial.json` that is a JSON object with content; a line of `resets.jsonl` is not whole
JSON (it may be an armed line that was cut, so it refuses every reset until a person has
looked); the state file does not name this trial with this kind in the phase
`interrupt_sent`, has no `run_id`, or names another run id (`exp`) than the settings; a
record or this flow's folder is on the experiment's drive; a sync fails; or this trial of
this run was armed before in the same way. One real reset for one trial of one run, so a
state that did not move on cannot restart the host at every boot. A second run on the
machine starts its trial ids again, and a stand-in line of a dry run does not use up the
real reset.

The rule is held twice. Before the trigger the step makes a mark, an empty file
`$E3_STATE_DIR/armed/<run_id>.<trial>.<real or standin>`, with `O_EXCL`, and syncs it and
its folder. A mark that is there refuses the reset, also when `resets.jsonl` is gone or
was changed, because no line has to be read. Of two reset steps at one moment only one
makes the mark.

The last thing synced is one line in `resets.jsonl` (`"event": "armed"`, with the run's
id, the trial's id, `real` and its stamps). A sync that fails leaves a `not_sent` line
after it when the file can still be written, and only then is the mark of that call taken
back, so that the trial can be tried again. If the host is still up 120 s after the real
trigger, a `still_up` line follows and the exit code is 5.

## After a boot

1. `boot.sh`: the marker, then the shutdown timer.
2. A `back` line in `resets.jsonl` closes the armed line: `elapsed_ms` is the time of the
   reboot from the last line before to the first line after, `uptime_ms` the part since the
   kernel started. Only the last line of the file can be open, so a second boot adds none.
3. `SETUP_STEPS=limits scripts/setup_kvm_vm.sh` (six sysctls), the mount, `E3_HOST_SETUP_CMD`.
4. The check, `after-boot-<time>.json`: the trial that the state file names as under way
   with its phase, whether the boot changed, the hook files' names, and for every snapshot
   under `E3_DATA_DIR` the generation in `mem.delta.gen` and whether `mem.delta.redo` and
   `mem.delta.redo.tmp` exist. It reads only, and it is written before any wake.
5. `python3 -m benchmarks.e3_crash resume --out $E3_OUT_DIR` from the repository, with the
   check's path in `E3_AFTER_BOOT`. The driver wakes the agents and writes the outcome.

The plan stops (a `STOPPED` file, which also holds for later boots; the timer stays) when
a setting is at fault, the host setup or the mount fails, the state file and its `.prev`
are both cut, the run's id is not the state's, any error ends the flow, or the host came
back more than 25 minutes (`LATE_S`, 1,500 s) after the armed line of a real reset.

## Raw host logs: `findings/` and the setup logs

`$E3_STATE_DIR/findings/` (`kernel.log`, `mount.txt`, `lsblk.txt`, a copy of a state file
that could not be read) and `setup-<time>.log`, `setup-extra-<time>.log` are raw host
logs. They hold what no form check can clean: the kernel log has a run of 12 digits on
most boots, and the other files hold the output of `mount`, of the host setup and of the
kit's own command as it came. They are not results. The row check does not read them, and
nothing here writes them under the driver's `--out`. The kit's lane uploads them as logs,
through its scrub, apart from the results.

What the flow can keep out of them, it does: `mount.txt` and `lsblk.txt` hold no UUID.
The wanted UUID in the output of `mount` is written as `<wanted>`, and each line of
`lsblk.txt` has `UUID_IS="wanted"`, `"other"` or `"none"` in place of the UUID, because
`lsblk` also lists the root volume's UUID, which nobody chose. `STOPPED` and `reboot.log`
name the drive by its folder only.

## Stamps and ids on disk

Every file that this flow writes holds its stamps in milliseconds, never in ns. A
`CLOCK_MONOTONIC` stamp in ns has exactly 12 digits while a host is up 100 to 1,000 s,
which is the window right after a reboot, and the leak rule (`copack_agents/leak_check.py`)
refuses a number of exactly 12 digits and a decimal with more than 6 places.

| Key | What |
|---|---|
| `line_mono_ms`, `check_mono_ms` | `CLOCK_MONOTONIC` as `round(ns / 1000000, 6)`. It starts again at each boot, so it times nothing across a reboot. |
| `epoch_ms`, `boot_epoch_ms`, `mtime_epoch_ms` | The wall clock in ms since 1970 (13 digits). The time of a reboot is taken from these. |
| `utc`, `boot_utc` | The same as UTC text, to the ms. |
| `elapsed_ms`, `uptime_ms` | Durations in ms. |
| `boot_id` | The first 16 hex digits of the SHA-256 of the kernel's boot id, as the crash driver writes `phase_boot_id`. The raw id is never written. |

The hook's line itself is the driver's: the check after a boot keeps only its file name
and size. `last-epoch-ms` holds one number, a wall clock in ms.

## The probe

`reboot_flow.py probe --real` on the experiment's machine: it records `kernel.sysrq`,
writes `b` to `/proc/sysrq-trigger` as root, and after the boot does one `systemctl reboot`.
`probe.json` then holds, for each of the two, the time over the reboot, or `held_back`
when the host was still up 120 s after the trigger.
