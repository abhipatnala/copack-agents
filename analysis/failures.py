"""Failed runs: a failed run never vanishes and never counts as a good run.

Each experiment has a failure rule (``config.FAILURE_RULES``):

- ``fleet``: a run failed when ``errors`` is above 0, ``oom_kills`` is above
  0, ``verified_agents`` is below ``fleet_n``, ``completed_turns`` is below
  the planned turns, or the rollback count is above 0 (its agents lost
  state). The planned turns come from the row's ``planned_turns`` column or
  from the config. The rollback column's name comes from the config
  (``rollback_column``; default ``config.DEFAULT_ROLLBACK_COLUMN``). A row
  that lacks one of the first four columns cannot be judged, and that is an
  error too.
- ``density``: a density run ends by its end reason, and the end reason is
  the result. So no run is a failure by its counts.
- ``none``: no rule by counts. The config must say so.

Every row is judged by its ``end_cause`` (``config.VALID_ENDS``).
``harness_error``, ``sweep_failed`` and ``rpc_timeout`` are a failed run under
every rule: the harness broke, not the system under test, and the config
cannot make them valid. Under ``fleet`` (a latency experiment) anything but
``target_reached`` is a failed run. Under ``density`` the valid ends are the
limits of the system under test: ``target_reached``, ``oom_kill``,
``admission_timeout`` and ``disk_full``, and a stall, which is written as
``step_timeout`` with ``stall_limit`` set to ``memory.max`` or
``memory.high``. A ``step_timeout`` without ``stall_limit`` and a
``ttft_limit`` are failed runs there. An experiment's config can give its
own list of valid ends, with a reason (``end_causes``); the report prints it.
Such an experiment takes the ends of its list only: a stall is then a failed
run. Outside the fleet rule a rollback count above 0 fails a run where the
config names the ``rollback_column``.

A run that cannot be judged stops the build like a failed run: a row with no
``end_cause``; ``end_cause=oom_kill`` with no ``swap_full`` (the limit that
ended the run is not known); under ``fleet``, one of the four count columns
that is there and holds no number, and ``completed_turns`` with no planned
turns. A run that counts as good and has a ``first_error`` gets a note.

A run of the agent-aware swap mode whose read-back is void (``aswap_void``
above 0) is a failed run under every rule (``aswap_failure``).

A failed run stops the build, and so does a run with no value for a metric the
config names. The build goes on only when the tracked config lists the run id
with a reason and an action. ``exclude``: the run leaves every statistic and
is counted in the cell's ``Failed`` macro, and its whole replicate leaves
every cell of the experiment (``new_numbers``). ``keep``: the run stays in
the statistics and its replicate stays in every cell; the report prints the
reason. A run with no value for a named metric cannot be kept.
"""

from __future__ import annotations

import re

from . import schema
from .config import DEFAULT_FAILURE_RULE, DEFAULT_ROLLBACK_COLUMN, VALID_ENDS
from .loaders import Cell, number


class FailedRunError(ValueError):
    """A run failed, or has no value, and the config does not list it with a reason."""


def failure_rule(exp: str, spec: dict, cells: list[Cell]) -> str:
    """The experiment's failure rule: the config's, or the default of its harness."""
    if "failure" in spec:
        return str(spec["failure"])
    harnesses = sorted({c.factor("harness") for c in cells})
    rules = {DEFAULT_FAILURE_RULE.get(h) for h in harnesses}
    if len(rules) != 1 or None in rules:
        raise FailedRunError(f"{exp}: the config must name the failure rule (failure) for harness "
                             f"{', '.join(harnesses)}")
    return str(rules.pop())


def _planned_turns(row: dict[str, object], spec: dict) -> float | None:
    x = number(row.get("planned_turns"))
    if x is not None:
        return x
    turns = spec.get("planned_turns")
    if isinstance(turns, dict):
        turns = turns.get(str(row["fleet_n"]))
    return None if turns is None else float(turns)


def run_failure(rule: str, row: dict[str, object], spec: dict) -> list[str]:
    """Why a run failed under ``rule``. An empty list means the run is good.

    A row with an ``end_cause`` column is judged by it, and by every other
    failure column it has. A row without it is judged by the other failure
    columns alone, and under the fleet rule it must have all of them.
    """
    why: list[str] = [str(x) for x in row.get(BUILD_FAILURE_KEY, ())]  # type: ignore[union-attr]
    cause = row.get(schema.END_CAUSE_COLUMN)
    if rule == "faults":
        # A run with injected faults is read by its fault columns, never by its end: the harness
        # ends target_reached with exit code 0 also when a wake gave a mixed state.
        why += fault_failure(row)
    elif cause is None:
        why.append(f"no {schema.END_CAUSE_COLUMN}, so the failure rule cannot judge the run")
    else:
        valid = spec["end_causes"]["valid"] if "end_causes" in spec else VALID_ENDS[rule]
        # A density run that stalled at a memory limit is a limit of the system under test.
        # An experiment with its own list of valid ends takes those ends only.
        stalled = (rule == "density" and "end_causes" not in spec and cause == "step_timeout"
                   and row.get(schema.STALL_LIMIT_COLUMN) in schema.STALL_LIMITS)
        if cause not in valid and not stalled:
            why.append(f"{schema.END_CAUSE_COLUMN}={cause}")
        # A run that a signal ended (the kit's time limit, exit code 124, or the hard end of the
        # launch) wrote its row with what the host had time for. That count is not the stop of
        # the system under test, and the reason says so in words that no reader takes for one.
        reason = str(row.get(FAILURE_REASON_COLUMN) or "").strip()
        if cause == "harness_error" and reason.startswith(STOPPED_BY):
            count = next((x for x in (number(row.get(c)) for c in ("density", "n_ok")) if x is not None), None)
            at = "an unknown count" if count is None else f"{count:g}"
            why.append(f"{reason}: NOT STOPPED AT {at}. The kit's time limit or the hard end cut the run, so "
                       "the count is what the host had time for and never the stop of the system")
        if cause == "oom_kill" and number(row.get("swap_full")) is None:
            why.append(f"{schema.END_CAUSE_COLUMN}=oom_kill with no swap_full, so the limit that ended the run "
                       "is not known")
    if rule == "fleet":
        why += fleet_failure(row, spec, required=cause is None)
    elif "rollback_column" in spec:
        # Outside the fleet rule a rollback fails a run only where the config names the column
        # (an experiment whose plan voids a run with a rollback).
        column = spec["rollback_column"]
        rollbacks = number(row.get(column))
        if rollbacks is None:
            why.append(f"no {column} value, so the failure rule cannot judge the run")
        elif rollbacks > 0:
            why.append(f"{column}={rollbacks:g}")
    why += aswap_failure(row)
    why += hook_failure(row)
    why += mode_failure(row)
    # On the one host a cell's value prints in every case, and a flag beside it says whether the
    # server's log confirmed the level and the KV memory. So the KV memory does not void a row there.
    # The same holds for a plugin cell with no access log.
    why += server_fact_failure(row, memory_voids="one_host" not in spec)
    why += thp_failure(row)
    # Where the row's density is a number of the experiment: a kill with an end other than
    # oom_kill or target_reached (a stop signal after a kill at the target, for one) leaves the
    # row's density one wave too high, and nothing in the row repairs it.
    kills = number(row.get("oom_kills"))
    if "density_metric" in spec and kills is not None and kills > 0 and cause not in (None, "oom_kill", "target_reached"):
        why.append(f"oom_kills={kills:g} with {schema.END_CAUSE_COLUMN}={cause}: only a run that ended oom_kill "
                   "or target_reached has a density after a kill")
    return why


# Facts of the LLM server that the fleet harness reads from the server's log and writes into
# the row: 1 (seen), 0 (seen not to hold) or empty (the log has no such line). Each applies
# to some cells only. STOCK_ORDERS run without the eviction plugin.
KV_MEMORY_OK, CUDA_GRAPHS, PHASE_TABLE, ACCESS_LOG_BYTES = ("kv_memory_ok", "cuda_graphs", "phase_table_published",
                                                           "access_log_bytes")
KV_MEMORY_KEY = "kv_cache_memory"  # the cell_extra key of a cell that asked the server for a KV memory size
STOCK_ORDERS = ("lru", "none")


def server_facts(row: dict[str, object]) -> dict[str, bool]:
    """Which of the server's facts a row must show, by its cell: column to whether the rule holds for the row.

    A fact is asked only of a row that has its column, so a row of a harness
    that does not write the column is not judged by it.
    """
    from .loaders import cell_extra_dict

    plugin = str(row.get("evict") or "") not in STOCK_ORDERS
    return {KV_MEMORY_OK: KV_MEMORY_OK in row and KV_MEMORY_KEY in cell_extra_dict(str(row.get("cell_extra") or "")),
            CUDA_GRAPHS: CUDA_GRAPHS in row and number(row.get("enforce_eager")) == 0,
            PHASE_TABLE: PHASE_TABLE in row and plugin,
            ACCESS_LOG_BYTES: ACCESS_LOG_BYTES in row and plugin}


def not_confirmed(row: dict[str, object], column: str) -> bool:
    """The row's cell asks for the fact, and the server's log had no line for it: the value is empty."""
    return server_facts(row).get(column, False) and number(row.get(column)) is None


def server_fact_failure(row: dict[str, object], *, memory_voids: bool = True) -> list[str]:
    """Why a row is void by a fact of the LLM server, under every failure rule.

    - ``kv_memory_ok`` 0: the server did not take the KV memory size that
      the cell asked for. This holds for every row that has the column,
      unless ``memory_voids`` is off (the one-host entry, whose cells print
      with a flag in place of a void). The access log's rule below is off
      there too.
    - ``cuda_graphs`` 0 in a cell with graphs (``enforce_eager`` 0), and
      ``phase_table_published`` 0 in a cell of the eviction plugin: the
      factor of the cell did not act.
    - ``access_log_bytes`` empty or 0 in a cell of the plugin: the plugin
      wrote no access log, so it did not run.

    An empty ``kv_memory_ok``, ``cuda_graphs`` or ``phase_table_published``
    keeps the row: no real server log has shown these lines yet, so a
    missing line is "not confirmed", and the build counts such rows.
    """
    why: list[str] = []
    asked = server_facts(row)
    if memory_voids and number(row.get(KV_MEMORY_OK)) == 0:
        why.append(f"{KV_MEMORY_OK}=0 (the server did not take the KV memory size that was asked for)")
    for column, text in ((CUDA_GRAPHS, "the server captured no graphs in a cell with graphs"),
                         (PHASE_TABLE, "the phase table was not published in a cell of the eviction plugin")):
        if asked[column] and number(row.get(column)) == 0:
            why.append(f"{column}=0 ({text})")
    if asked[ACCESS_LOG_BYTES] and memory_voids:
        size = number(row.get(ACCESS_LOG_BYTES))
        if size is None or size <= 0:
            why.append(f"{ACCESS_LOG_BYTES}={'empty' if size is None else format(size, 'g')} (a cell of the eviction "
                       "plugin wrote no access log, so the plugin did not run)")
    return why


BUILD_FAILURE_KEY = "_build_failure"  # reasons that the build itself found for a run (a side file that is short)
# The memory harness ends harness_error with this text when SIGINT, SIGTERM or SIGHUP stopped it.
FAILURE_REASON_COLUMN, STOPPED_BY = "failure_reason", "stopped by "
FAULT_VERDICT_COLUMN = "fault_verdict"


def fault_failure(row: dict[str, object]) -> list[str]:
    """Why the faults of a run cannot be read (the rule ``faults``).

    The harness's verdict is ``no_mixed_state``, ``mixed_state_seen`` or
    ``void: <reason>`` (a fault did not fire, or a cycle with no fault did
    not give the new state). A void run says nothing about a fault, so it
    is a failed run. A mixed state that was seen is a result, and the run
    stays: its counts are the table. A row without the column cannot be
    judged.
    """
    verdict = str(row.get(FAULT_VERDICT_COLUMN) or "").strip()
    if not verdict:
        return [f"no {FAULT_VERDICT_COLUMN}, so the build cannot tell what the faults of the run gave"]
    if verdict.startswith("void"):
        return [f"{FAULT_VERDICT_COLUMN} is {verdict!r}: the faults of the run cannot be read"]
    return []


HOOK_CALLS_COLUMN, HOOK_ERRORS_COLUMN = "hook_calls", "hook_errors"
# The two modes of agent-aware swap, and the columns that say whether a row of them is a run
# of the mode. aswap_row_void is the mode's own verdict (1 with a cause in aswap_row_void_why).
ASWAP_MODES = ("swap_agent", "swap_agent_turn_end")
ASWAP_ROW_VOID_COLUMN, ASWAP_INTERRUPTED_COLUMN = "aswap_row_void", "aswap_reclaim_interrupted"
ASWAP_ROW_VOID_WHY_COLUMN, ASWAP_SUM_CAUSE = "aswap_row_void_why", "children_sum"  # causes joined with ";"
ASWAP_SUM_COLUMNS = ("aswap_sum_bad", "aswap_sum_checks", "aswap_sum_worst_kib")
SANDBOX_MODE_COLUMN = "sandbox_mode"  # the mode of the fleet runtime's sandboxes
# The mode that measures the loss window of a freeze (kill first), and the base that it runs on.
LOSS_MODE, LOSS_BASE = "loss_kill_first", "V2_uffd_noswap"
LOSS_STAMPS_OVER = 2  # timed plus untimed freezes may be this many above freezes plus freeze_failures
LOSS_MIN_SHARE = 0.95  # of the timed freezes: exact stamps, cgroup reads and shmem reads
LOSS_RISE_RATIO = (0.5, 1.5)  # the median rise of the cgroup's shmem as a part of the slot's size
# Wakes at once: the mode is wake<N>_res (the admission reserve on) or wake<N>_nores (off).
BURST_MODE_RE = re.compile(r"^wake(\d+)_(res|nores)$")
BURST_DEAD_COLUMNS = ("burst_dead_woken", "burst_dead_other", "burst_dead_pager")
# The cost of a wake: the mode is wakecost_<path>_h<heap in MiB>, one set of 10 wakes.
COST_MODE_PREFIX, COST_WAKES, COST_PAGER_PATHS = "wakecost_", 10, ("pager", "clustered")
ASWAP_FLEET_ZERO_COLUMNS = ("aswap_reclaim_refused", "aswap_void", "aswap_pressure_errors", "aswap_remove_refused")
IDLE_SIGNAL_ERRORS_COLUMN = "idle_signal_errors"
# The control with the process kept and the guest memory unmapped. husk_parks counts the
# VMs that the mode parked. The mapped column is the largest mapped part of the guest memory
# of a parked VM, over every reading of the cell, in KiB. The bound was fixed before any run.
HUSK_MODE = "husk_uffd"
HUSK_PARKS_COLUMN, HUSK_MAPPED_COLUMN, HUSK_MAPPED_MAX_KIB = "husk_parks", "husk_guest_mapped_kib_max", 64
HUSK_BOUND_COLUMN = "husk_mapped_bound_kib"


# A cell with transparent huge pages counts only when the host's growth of such pages
# (thp_kb) is near the live VMs times the heap. The band: from 10% below VMs x heap, the part
# that the guest's turn touches, to 10% above VMs x guest memory, the most that the cell's own
# VMs can hold in huge pages. thp_kb is host-wide, so the upper edge keeps out a row whose
# growth came from somewhere else. Fixed on 2026-12-19, before any such row existed.
THP_TOLERANCE = 0.10


def thp_failure(row: dict[str, object]) -> list[str]:
    """Why a row of a cell with transparent huge pages (``page_size`` ``thp``) is not such a cell.

    Without the host setting the cell runs on 4 KiB pages and is the cold
    control again. The row counts only when ``thp_kb`` lies in the band of
    ``THP_TOLERANCE``. A row that lacks one of the four columns cannot be
    judged, and that fails it too.
    """
    if str(row.get("page_size") or "") != "thp":
        return []
    thp, vms, heap, guest = (number(row.get(c)) for c in ("thp_kb", "live_vms", "guest_heap_mb", "guest_mem_mb"))
    if None in (thp, vms, heap, guest):
        return ["a row with page_size thp needs thp_kb, live_vms, guest_heap_mb and guest_mem_mb, so that the build "
                "can tell whether the cell ran on transparent huge pages"]
    low, high = (1 - THP_TOLERANCE) * vms * heap * 1024, (1 + THP_TOLERANCE) * vms * guest * 1024  # type: ignore[operator]
    if not low <= thp <= high:  # type: ignore[operator]
        return [f"thp_kb={thp:g} is not near the {vms:g} live VM(s) times the heap of {heap:g} MiB (the band is "
                f"{low:.0f} to {high:.0f} KiB), so the cell did not run on transparent huge pages of its own"]
    return []


def mode_failure(row: dict[str, object]) -> list[str]:
    """Why a row of a mode with its own columns is not a run of that mode, under every failure rule.

    - ``swap_agent`` and ``swap_agent_turn_end``: the row counts only with
      ``aswap_row_void`` 0, ``aswap_reclaim_interrupted`` 0, ``hook_errors``
      0 and ``hook_calls`` above 0. ``aswap_void`` does not make such a row
      void: on a real host the kernel can push pages out again at the limit.
      The report gives it for each cell.
    - ``husk_uffd``: the row counts as the control only with ``hook_errors``
      0, ``husk_parks`` above 0 and at most 64 KiB of guest memory mapped in
      a parked VM. Hook calls above 0 do not show that a husk existed: the
      empty hooks around a turn are counted too. The mapped size stands for
      every parked VM only when ``husk_reads`` equals ``husk_parks``, the
      smallest mapping covers the guest (``husk_guest_map_kib_min`` against
      ``husk_guest_mem_kib``) and the pages are 4 KiB; a row that breaks
      one of these is not judged as the control either.

    A column that is missing or holds no number cannot be judged, and that
    fails the row too. ``hook_failure`` gives the reason for a hook column
    that has a number.
    """
    mode = str(row.get("mode") or "")
    why: list[str] = []

    def need(column: str, good, text: str, said_elsewhere: bool = False) -> None:
        x = number(row.get(column))
        if x is None:
            why.append(f"no {column} value in a row of the mode {mode}, so the build cannot tell whether the run "
                       "is a run of the mode")
        elif not good(x) and not said_elsewhere:
            why.append(f"{column}={x:g} ({text})")

    if mode in ASWAP_MODES:
        void_text = "the mode's own rules make the row void"
        causes = [c.strip() for c in str(row.get(ASWAP_ROW_VOID_WHY_COLUMN) or "").split(";") if c.strip()]
        if causes == [ASWAP_SUM_CAUSE]:
            # The sum check compares the run's memory.current with the sum of the VM folders'
            # values. It is not a snapshot: while few VMs exist, one reclaim between its two
            # reads is larger than its tolerance, so it can void a good row.
            void_text += (f" for {ASWAP_SUM_CAUSE} alone: the sum check failed "
                          + ", ".join(f"{c}={row.get(c) if row.get(c) not in (None, '') else 'no value'}"
                                      for c in ASWAP_SUM_COLUMNS)
                          + "; it reads the run's memory.current and the VM folders' sum in two steps, and a "
                            "reclaim between them can fail it in a good run")
        need(ASWAP_ROW_VOID_COLUMN, lambda x: x == 0, void_text)
        need(ASWAP_INTERRUPTED_COLUMN, lambda x: x == 0, "a reclaim of the mode was interrupted")
    if mode in ASWAP_MODES or mode == HUSK_MODE:
        need(HOOK_ERRORS_COLUMN, lambda x: x == 0, "", said_elsewhere=True)
    if mode in ASWAP_MODES:
        need(HOOK_CALLS_COLUMN, lambda x: x > 0, "", said_elsewhere=True)
    if mode == HUSK_MODE:
        need(HUSK_PARKS_COLUMN, lambda x: x > 0, "the mode parked no VM, so no husk existed")
        # The bound is read from the row (husk_mapped_bound_kib), where the mode writes the one
        # it ran with. A row without the column is held to the ruled bound. A bound above the
        # ruled one is not the control's bound.
        bound = number(row.get(HUSK_BOUND_COLUMN))
        if bound is not None and bound > HUSK_MAPPED_MAX_KIB:
            why.append(f"{HUSK_BOUND_COLUMN}={bound:g} (the bound of the control is {HUSK_MAPPED_MAX_KIB} KiB)")
        bound = HUSK_MAPPED_MAX_KIB if bound is None else min(bound, HUSK_MAPPED_MAX_KIB)
        need(HUSK_MAPPED_COLUMN, lambda x: x <= bound,
             f"a parked VM kept more than {bound:g} KiB of its guest memory mapped, so it is not the control")
        # The mapped column is over the readings that the mode took. The mode's own row rules say
        # when it stands for every parked VM: each park was read, the mappings cover the whole
        # guest, and their pages are 4 KiB (the bound is for that page size).
        parks = number(row.get(HUSK_PARKS_COLUMN))
        if parks is not None:
            need("husk_reads", lambda x: x == parks, f"not every one of the {parks:g} parked VM(s) was read, so "
                 "the mapped size rests on a part of them")
        guest = number(row.get("husk_guest_mem_kib"))
        need("husk_guest_map_kib_min", lambda x: guest is not None and x >= guest,
             "a reading's mappings do not cover the whole guest memory")
        need("husk_guest_page_kib_max", lambda x: x == 4, "the bound of the mapped size is for 4 KiB pages")
    if mode == LOSS_MODE:
        # The loss window of a freeze. On the stand-in runtime the mode writes a row with no
        # window, no slot size and no charge, and the run still ends target_reached. So a row
        # counts only when it shows that the base froze through the coordinator, that almost
        # every stamp is exact, and that the slot was seen and was charged to the sandbox cgroup.
        def text(column: str, want: str, why_not: str) -> None:
            got = str(row.get(column) if row.get(column) is not None else "").strip()
            if got != want:
                why.append(f"{column}={got or 'empty'} ({why_not})")

        text("mode_base", LOSS_BASE, f"the mode must run on {LOSS_BASE}")
        text("freeze_order", "kill_first", "the freezes did not all kill the VM first, or none left a stamp")
        text("slot_charged", "sandbox_cgroup", "the slot is not shown to be counted in the sandbox cgroup, so the run is void")
        text("slot_fs", "tmpfs", "the slot's folder is not on tmpfs")
        need("freezes_timed", lambda x: x > 0, "no freeze left a stamp: the base did not use the coordinator's freeze")
        timed = number(row.get("freezes_timed"))
        # freezes_untimed and freezes_not_committed are 0 in a run with no fault, and this
        # experiment injects none.
        need("freezes_untimed", lambda x: x == 0, "a freeze left no stamp in a run with no fault")
        need("freezes_not_committed", lambda x: x == 0, "a timed freeze has no commit in a run with no fault")
        parts = [number(row.get(c)) for c in ("freezes_timed", "freezes_untimed", "freezes", "freeze_failures")]
        if any(x is None for x in parts):
            why.append("no number in freezes_timed, freezes_untimed, freezes or freeze_failures, so the freezes "
                       "cannot be counted against the stamps")
        else:
            over = parts[0] + parts[1] - parts[2] - parts[3]  # type: ignore[operator]
            if not 0 <= over <= LOSS_STAMPS_OVER:
                why.append(f"freezes_timed + freezes_untimed is {over:+g} against freezes + freeze_failures "
                           f"(a good run has from 0 to {LOSS_STAMPS_OVER} more)")
        if timed:
            for column in ("freezes_in_window", "slot_writers_read", "slot_shmem_reads"):
                need(column, lambda x: x >= LOSS_MIN_SHARE * timed,
                     f"under {LOSS_MIN_SHARE:.0%} of the {timed:g} timed freezes")
        need("loss_window_ms_p50", lambda x: x > 0, "no window was measured")
        for column in ("slot_mb_at_kill_p50", "slot_mb_at_durable_p50"):
            need(column, lambda x: x > 0, "a slot size of 0 means that the size is not known, not that the slot is empty")
        read = number(row.get("slot_writers_read"))
        need("slot_writers_in_sandbox", lambda x: read is not None and x == read,
             "not every VM process that was read was in the sandbox cgroup")
        low, high = LOSS_RISE_RATIO
        need("slot_shmem_rise_ratio_p50", lambda x: low <= x <= high,
             f"the rise of the cgroup's shmem is not from {low:g} to {high:g} times the slot's size")
    burst = BURST_MODE_RE.match(mode)
    if burst:
        # Wakes at once. A cell with the reserve off that ended with a kill is the result of
        # the cell, not a failed run. Every other cell is good only with a valid burst that
        # reached its target and killed no VM and no pager.
        killed = str(row.get(schema.END_CAUSE_COLUMN) or "") == "oom_kill"
        if burst.group(2) == "res" and killed:
            why.append("the cell with the reserve on ended with a kill, so it is not a good cell")
        elif not killed:
            need("burst_valid", lambda x: x == 1, "the burst is not valid")
            for column in BURST_DEAD_COLUMNS:
                need(column, lambda x: x == 0, "a VM or a pager died in the burst")
            cause = str(row.get(schema.END_CAUSE_COLUMN) or "")
            if cause != "target_reached":
                why.append(f"{schema.END_CAUSE_COLUMN}={cause or 'empty'} (a good cell of the burst ends target_reached)")
    if mode.startswith(COST_MODE_PREFIX):
        # The cost of a wake: one set of wakes of one VM. A good set did every planned wake.
        need("cost_valid", lambda x: x == 1, "the set is not valid")
        need("cost_wakes", lambda x: x == COST_WAKES, f"a set has {COST_WAKES} wakes")
        need("cost_wakes_ok", lambda x: x == COST_WAKES, f"not every one of the {COST_WAKES} wakes was done")
        # On a path with a pager, a guest with a dirty heap must page that heap in from the
        # delta at each wake. A wake that read 0 delta pages was not a wake of the dirty set.
        # -1 in the list means that the pager's count was not seen: it is not a 0.
        pages = row.get("cost_pager_delta_pages")
        heap = number(row.get("cost_heap_mb"))
        if str(row.get("cost_path") or "") in COST_PAGER_PATHS and heap is not None and heap > 0:
            if not isinstance(pages, list):
                why.append("no list in cost_pager_delta_pages, so the build cannot tell whether each wake paged "
                           "the dirty set in")
            elif any(p == 0 for p in pages):
                why.append(f"cost_pager_delta_pages is 0 in {sum(1 for p in pages if p == 0)} of {len(pages)} "
                           f"wake(s) with a heap of {heap:g} MiB: such a wake is not a wake of the dirty set")
    # The fleet runtime names its mode in the column sandbox_mode (the row's mode is the fleet
    # harness's). Its end_cause covers none of these: a run in which the mode did nothing, wrote
    # nothing to swap or read nothing back still ends target_reached.
    sandbox = str(row.get(SANDBOX_MODE_COLUMN) or "").strip()
    if sandbox in ASWAP_MODES and mode not in ASWAP_MODES:
        mode = sandbox  # for the text of need()
        acted = "aswap_turn_idle" if sandbox == "swap_agent" else "aswap_reclaim_writes"
        need(acted, lambda x: x > 0, "the mode did nothing at a turn end")
        need("aswap_swap_out_kib", lambda x: x > 0, "the mode put nothing into swap")
        need("aswap_readback_kib", lambda x: x > 0, "no re-wake read anything back from swap")
        for column in ASWAP_FLEET_ZERO_COLUMNS:
            need(column, lambda x: x == 0, "it must be 0 in a row of the fleet runtime")
        # The runtime tells the mode every idle period of an agent. A signal that failed left a
        # VM marked busy or idle wrongly. A row of a head without the column cannot be judged.
        need(IDLE_SIGNAL_ERRORS_COLUMN, lambda x: x == 0, "an idle signal to the mode failed")
        if number(row.get(ASWAP_ROW_VOID_COLUMN)) is not None:
            need(ASWAP_ROW_VOID_COLUMN, lambda x: x == 0, "the mode's own rules make the row void")
    return why


def hook_failure(row: dict[str, object]) -> list[str]:
    """Why a run of a mode that is not built into the density harness does not count, under every rule.

    Such a mode runs through hooks, and its row has the columns
    ``hook_calls`` and ``hook_errors``. A row of a built-in mode has neither
    (or has them empty, in a CSV file that holds both kinds). A mode whose
    hooks all failed still ends ``target_reached``: it ran the harness's
    plain path under the mode's name. So the row counts only with
    ``hook_errors`` at 0 and ``hook_calls`` above 0. A row that has one of
    the two columns and no number in the other cannot be judged.
    """
    have = {c: number(row.get(c)) for c in (HOOK_CALLS_COLUMN, HOOK_ERRORS_COLUMN)
            if row.get(c) is not None and str(row.get(c)).strip()}
    if not have:
        return []
    calls, errors = have.get(HOOK_CALLS_COLUMN), have.get(HOOK_ERRORS_COLUMN)
    if calls is None or errors is None:
        return [f"no number in {HOOK_CALLS_COLUMN} or in {HOOK_ERRORS_COLUMN}, so the build cannot tell whether "
                "the mode's hooks ran"]
    why = []
    if errors > 0:
        why.append(f"{HOOK_ERRORS_COLUMN}={errors:g} (a hook of the mode failed, so the run is not a run of the mode)")
    if calls <= 0:
        why.append(f"{HOOK_CALLS_COLUMN}={calls:g} (no hook of the mode ran, so the run is not a run of the mode)")
    return why


NO_EVENT_KEY = "_no_event"  # a row's metrics that have no value because the run had no such event


def lacking(row: dict[str, object], metrics: list[str]) -> list[str]:
    """The named metrics for which a run has no value, without those of ``mark_no_event``."""
    return [m for m in metrics if number(row.get(m)) is None and m not in row.get(NO_EVENT_KEY, ())]  # type: ignore[operator]


def mark_no_event(exp: str, spec: dict, cells: list[Cell]) -> list[str]:
    """A time of 0 in a run that had no event of the metric's kind is no value, and no error.

    A harness writes 0 for a percentile over an empty list: a wake time of 0
    in a run with no wake. Where the config names the metric's ``no_event``
    column and that column is 0 in the row, a metric value of 0 is taken
    out of the row. The run stays a good run, and the metric's statistic
    uses the runs that have a value. A 0 beside a ``no_event`` column above
    0, or with no such column in the row, is left as it is. Returns one note
    per metric.
    """
    notes: list[str] = []
    for metric, mspec in spec.get("metrics", {}).items():
        if "column" in mspec:
            # A metric that reads a column of another name: the run's value is that column's.
            for cell in cells:
                for row in cell.runs.values():
                    if metric in row and row[metric] is not None and str(row[metric]).strip():
                        raise schema.RowError(f"{exp}: run {row.get('run_id')} has a column {metric}, and the "
                                              f"config reads that metric from the column {mspec['column']}")
                    row[metric] = row.get(mspec["column"])
        if "only" in mspec:
            # A metric of some cells only: a run of another cell has no value for it, by design.
            for cell in cells:
                d = dict(cell.key)
                if any(all((k not in d) if v is None else d.get(k) == str(v) for k, v in want.items())
                       for want in mspec["only"]):
                    continue
                for row in cell.runs.values():
                    row[metric] = None
                    row[NO_EVENT_KEY] = set(row.get(NO_EVENT_KEY, ())) | {metric}  # type: ignore[call-overload]
        column = mspec.get("no_event")
        if column is None:
            continue
        hit = 0
        for cell in cells:
            for row in cell.runs.values():
                if number(row.get(metric)) == 0 and number(row.get(column)) == 0:
                    row[metric] = None
                    row[NO_EVENT_KEY] = set(row.get(NO_EVENT_KEY, ())) | {metric}  # type: ignore[call-overload]
                    hit += 1
        if hit:
            notes.append(f"{exp}: {hit} run(s) have {metric}=0 and {column}=0: the run had no such event, so "
                         f"{metric} has no value in them")
    return notes


def aswap_failure(row: dict[str, object]) -> list[str]:
    """Why a run of the agent-aware swap mode does not count, under every failure rule.

    The mode reads a VM's swapped pages back before a re-wake. A read-back
    is void when pages were in swap and none was read. A run with a void
    read-back measured plain swap under the mode's name, so its numbers must
    not stand in a cell or a contrast without a word: it stops the build
    unless the config lists the run. A row that has columns of the mode and
    no ``aswap_void`` number cannot be judged.
    """
    # A file can hold rows of several modes, so a row of another mode has the columns and no value.
    if not any(str(k).startswith("aswap_") and v is not None and str(v).strip() for k, v in row.items()):
        return []
    if number(row.get(ASWAP_ROW_VOID_COLUMN)) is not None:
        # A row of the mode that gives its own verdict: aswap_row_void judges it (mode_failure),
        # and aswap_void is reported for the cell and voids nothing.
        return []
    void = number(row.get(schema.ASWAP_VOID_COLUMN))
    if void is None:
        return [f"no {schema.ASWAP_VOID_COLUMN} value, so the build cannot tell whether the read-back ran"]
    if void > 0:
        return [f"{schema.ASWAP_VOID_COLUMN}={void:g} (the read-back before a re-wake is void: pages were in swap "
                "and none was read)"]
    return []


HORIZON_TURN_COLUMNS = ("open_turns", "unstarted_turns")  # of a replay row whose fleet file has a horizon


def fleet_failure(row: dict[str, object], spec: dict, *, required: bool = True) -> list[str]:
    """Why a fleet run failed by its counts. ``required``: a missing column is itself a reason."""
    why: list[str] = []
    got: dict[str, float] = {}
    for col in ("errors", "oom_kills", "verified_agents", "completed_turns"):
        x = number(row.get(col))
        if x is not None:
            got[col] = x
        elif required or col in row:  # a column that is there and holds no number cannot be judged either
            why.append(f"no {col} value, so the failure rule cannot judge the run")
    planned = _planned_turns(row, spec)
    if planned is None and (required or "completed_turns" in got):
        why.append("no planned turns (a planned_turns column or the config's planned_turns), so "
                   "completed_turns cannot be judged")
    if got.get("errors", 0) > 0:
        why.append(f"errors={got['errors']:g}")
    if got.get("oom_kills", 0) > 0:
        why.append(f"oom_kills={got['oom_kills']:g}")
    # verify_planned: the agents that the harness was to verify. A replayed agent with no tool
    # step is never verified, so in a replay of a trace fleet it is below the fleet size. Where
    # the row has the column, every one of those agents must be verified, and no other count
    # is good. Where it has not, every agent of the fleet must be.
    to_verify = number(row.get("verify_planned"))
    if "verified_agents" in got and to_verify is not None:
        if got["verified_agents"] != to_verify:
            why.append(f"verified_agents={got['verified_agents']:g} of {to_verify:g} planned (verify_planned)")
    elif "verified_agents" in got and got["verified_agents"] < float(row["fleet_n"]):  # type: ignore[arg-type]
        why.append(f"verified_agents={got['verified_agents']:g} of {row['fleet_n']}")
    # A replay with a horizon closes the calls that have no whole answer at the horizon
    # (open_turns) and does not send the later ones (unstarted_turns). Neither is a failed turn.
    # The three counts must add to the calls of the file when the run had no error.
    at_horizon = [number(row.get(c)) for c in HORIZON_TURN_COLUMNS]
    if planned is not None and "completed_turns" in got and any(x is not None for x in at_horizon):
        total = got["completed_turns"] + sum(x or 0.0 for x in at_horizon)
        if got.get("errors", 0) == 0 and total != planned:
            why.append(f"completed_turns + {' + '.join(HORIZON_TURN_COLUMNS)} = {total:g}, and the file has "
                       f"{planned:g} call(s)")
    elif planned is not None and "completed_turns" in got and got["completed_turns"] < planned:
        why.append(f"completed_turns={got['completed_turns']:g} of {planned:g}")
    # A rollback means agents lost state. Only the Firecracker runtime writes the count, so a row
    # without the column is not judged by it, unless the config names the column.
    column = spec.get("rollback_column", DEFAULT_ROLLBACK_COLUMN)
    rollbacks = number(row.get(column))
    if rollbacks is None and ("rollback_column" in spec or str(row.get(column, "")).strip()):
        why.append(f"no {column} value, so the failure rule cannot judge the run")
    elif rollbacks is not None and rollbacks > 0:
        why.append(f"{column}={rollbacks:g}")
    return why


def screen(exp: str, spec: dict, cells: list[Cell]) -> list[str]:
    """Apply the failure rule and the no-value rule to every run of an experiment.

    Excluded runs move from ``cell.runs`` to ``cell.failed``. Returns notes
    for the build report. Raises ``FailedRunError`` with every run that the
    config does not list.
    """
    rule = failure_rule(exp, spec, cells)
    listed: dict[str, dict] = spec.get("runs", {})
    metrics = list(spec.get("metrics") or [])
    notes: list[str] = []
    stop: list[str] = []
    seen: set[str] = set()
    if "end_causes" in spec:
        notes.append(f"{exp}: the config gives the experiment its own valid ends "
                     f"({', '.join(spec['end_causes']['valid'])}). Reason in the config: {spec['end_causes']['reason']}")
    for cell in cells:
        for key in sorted(cell.runs):
            row = cell.runs[key]
            run_id = str(row["run_id"])
            seen.add(run_id)
            entry = listed.get(run_id)
            why = run_failure(rule, row, spec)
            # above_zero: a count that a row of the named cells must show, or the factor of the
            # cell did nothing in the run (a gate that never made a reload yield).
            for need in spec.get("above_zero", []):
                at = dict(cell.key)
                if any(all(at.get(k) == str(v) for k, v in want.items()) for want in need["cells"]):
                    x = number(row.get(need["column"]))
                    if x is None:
                        why.append(f"no {need['column']} value, so the build cannot tell whether the cell's "
                                   "factor acted in the run")
                    elif x <= 0:
                        why.append(f"{need['column']}={x:g} (the run is void: {need['why']})")
            lacks = lacking(row, metrics)
            if not why and not lacks:
                if str(row.get("first_error") or "").strip() and not (entry and entry["action"] == "exclude"):
                    notes.append(f"{exp}: run {run_id} counts as a good run, and its first_error is not empty")
                if entry and entry["action"] == "exclude":
                    cell.failed[key] = cell.runs.pop(key)
                    notes.append(f"{exp}: run {run_id} is excluded by the config ({entry['reason']})")
                continue
            what = "; ".join(([f"failed ({', '.join(why)})"] if why else [])
                             + ([f"no value for {', '.join(lacks)}"] if lacks else []))
            if entry is None:
                stop.append(f"run {run_id} ({row['_file']}): {what}")
            elif entry["action"] == "exclude":
                cell.failed[key] = cell.runs.pop(key)
                notes.append(f"{exp}: run {run_id} is excluded: {what}. Reason in the config: {entry['reason']}")
            elif lacks:
                # Every cell of an experiment uses the same replicates, so a run cannot stay for one
                # metric and leave another.
                stop.append(f"run {run_id} ({row['_file']}): {what}. The config keeps it, but a run with no "
                            "value cannot stay in the statistics: list it with exclude")
            else:
                notes.append(f"{exp}: run {run_id} is kept: {what}. Reason in the config: {entry['reason']}")
    seen |= {str(r["run_id"]) for c in cells for rows in c.twins.values() for r in rows}  # excluded twins
    for run_id in sorted(set(listed) - seen):
        notes.append(f"{exp}: the config lists run {run_id}, which no row has")
    if stop:
        raise FailedRunError(
            f"{exp}: {len(stop)} run(s) failed or lack a value, and the config does not list them with a reason "
            f"and an action (exclude or keep): " + " | ".join(stop))
    return notes
