"""One-command local demo: watch RAM "breathe" between sandboxes and KV cache.

    copack-agents demo            # ~35 s
    copack-agents demo --fast     # ~10 s
    python3 -m copack_agents.demo --fast --no-color

What is REAL here (the same code paths used on the NVIDIA DGX Spark runs):
  * ``ElasticSlabPool`` holding KV chunks in real OS ``mmap`` slabs; shrinking or
    reaping a slab calls ``munmap`` and physical RAM goes back to the OS (you can
    watch this process's RSS drop).
  * ``BudgetSHM`` seqlock channel between the orchestrator and the KV pool, with the
    pool's own watcher thread acknowledging budget changes.
  * ``ElasticMemoryOrchestrator`` two-phase protocol: KV must confirm the munmap
    BEFORE the sandbox cap grows; the sandbox cap must shrink BEFORE KV is granted
    more slabs (shrink-before-grow).
  * ``PhaseMapSHM`` agent phases (THINKING / ACTING / CLOSED) and proactive
    reaping of CLOSED agents' KV chunks by the pool's watcher thread.

What is SIMULATED: there is no GPU and no LLM. "LLM agents" write fixed-size KV
chunks into the pool, and sandbox memory demand comes from a small scripted
accounting model (``_SimSandboxes``) instead of Firecracker VMs. The workload mirrors
Paper 2's E3 phase shift (LLM wave -> sandbox burst -> LLM wave), scaled down so that
one 8 MiB slab here plays the role of ~1 GiB on the DGX Spark.

Stdlib only; no root; runs on macOS and Linux.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from copack_agents.runtime.adapters import read_pid_rss_bytes
from copack_agents.ipc.budget_shm import BudgetSHM
from copack_agents.ipc.phase_shm import PhaseMapSHM
from copack_agents.memory.elastic_slab_pool import ElasticSlabPool
from copack_agents.memory.rebalancer import ElasticMemoryOrchestrator, SandboxPressure, VLLMMetricsSnapshot
from copack_agents.scheduling.vllm_phase_policy import PHASE_ACTING, PHASE_CLOSED, PHASE_THINKING

MiB = 1024 * 1024
LABEL = "local simulation with real mmap/munmap; no GPU/LLM"

# Scaled-down E3 geometry: 1 slab (8 MiB) here ~ 1 GiB on the DGX Spark.
SLAB_MB = 8
SLOT_KB = 512
PINNED_MB = 32  # Tier-1 pinned KV (accounting only, like the 4 GiB pinned on Spark)
SHARED_MB = 160  # one fixed elastic pool shared by sandboxes + Tier-2 KV (20 slabs)
TOTAL_MB = PINNED_MB + SHARED_MB
INIT_SB_MB = 96  # 12 slabs to sandboxes / 8 slabs to KV at start (like 12 / 8 GiB)
MIN_SB_MB = 24
MIN_KV_MB = 24
SANDBOX_MB = 5.75  # memory demand of one simulated sandbox (20 of them need ~17 slabs)

# (name, first tick, last tick inclusive)
WAVES = (
    ("Wave 1: LLM", 0, 44),
    ("Wave 2: sandbox burst", 45, 74),
    ("Wave 3: LLM", 75, 134),
)
N_TICKS = WAVES[-1][2] + 1


def _wave_at(tick: int) -> int:
    for i, (_, lo, hi) in enumerate(WAVES):
        if lo <= tick <= hi:
            return i
    return len(WAVES) - 1


def _rss_mb() -> float:
    b = read_pid_rss_bytes(os.getpid())
    return b / float(MiB) if b > 0 else 0.0


class _SimSandboxes:
    """Scripted sandbox demand + admission against the live sandbox cap (accounting only)."""

    def __init__(self, cap_bytes: int) -> None:
        self.cap_bytes = int(cap_bytes)
        self.want = 0
        self.admitted = 0
        self.max_waiting = 0

    def set_cap(self, new_cap: int) -> bool:  # post_resize_hook: the "driver" accepts the cap
        self.cap_bytes = int(new_cap)
        self._admit()
        return True

    def can_shrink_to(self, target_cap: int) -> bool:  # pre_shrink_hook
        # Refuse a shrink that would push running sandboxes over the admission line
        # (a real deployment would first freeze/park idle sandboxes here).
        return self.used_bytes <= int(target_cap * 0.85)

    @property
    def used_bytes(self) -> int:
        return int(self.admitted * SANDBOX_MB * MiB)

    def _admit(self) -> None:
        usable = int(self.cap_bytes * 0.85)
        fit = int(usable // (SANDBOX_MB * MiB))
        self.admitted = max(0, min(self.want, fit))

    @property
    def waiting(self) -> int:
        return max(0, self.want - self.admitted)

    def update(self, want: int) -> None:
        self.want = max(0, int(want))
        self._admit()
        self.max_waiting = max(self.max_waiting, self.waiting)

    def pressure(self) -> SandboxPressure:
        w = self.waiting
        return SandboxPressure(
            memory_current_bytes=self.used_bytes,
            memory_max_bytes=self.cap_bytes,
            psi_some_avg10=min(15.0, 1.5 * w),
            waiting_admitters=w,
            live_count=self.admitted,
            avg_sandbox_bytes=int(SANDBOX_MB * MiB),
        )


def _sandbox_demand(tick: int) -> int:
    """Number of sandboxes that want to run at `tick` (E3 shape, scaled 80 -> 20)."""
    w = _wave_at(tick)
    if w == 0:
        return 2
    if w == 1:
        return min(20, 2 + 6 * (tick - WAVES[1][1] + 1))  # ramp to a 20-sandbox burst
    return max(1, 20 - 3 * (tick - WAVES[2][1] + 1))  # burst drains in wave 3


@dataclass
class _Tick:
    tick: int
    wave: int
    sb_cap_mb: float
    sb_used_mb: float
    kv_budget_mb: float
    kv_alloc_mb: float
    kv_used_mb: float
    rss_mb: float
    waiting: int
    action: str


@dataclass
class DemoResult:
    ticks: list[_Tick] = field(default_factory=list)
    shifts_to_kv: int = 0
    shifts_to_sb: int = 0
    aborts: int = 0
    conservation_violations: int = 0
    violation_msgs: list[str] = field(default_factory=list)
    slab_allocations: int = 0
    slab_releases: int = 0
    closed_reaped_chunks: int = 0
    reaped_slabs_released: int = 0
    evictions: int = 0
    kv_hits: int = 0
    max_waiting: int = 0
    rss_start_mb: float = 0.0
    rss_peak_mb: float = 0.0
    rss_after_burst_mb: float = 0.0
    rss_end_mb: float = 0.0
    rss_after_close_mb: float = 0.0
    sb_cap_min_mb: float = 0.0
    sb_cap_max_mb: float = 0.0
    runtime_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d.pop("ticks")
        d["n_ticks"] = len(self.ticks)
        return d


# ---------------------------------------------------------------- rendering


class _Painter:
    def __init__(self, out: TextIO, color: bool, live: bool, width: int = 48) -> None:
        self.out = out
        self.color = color
        self.live = live
        self.width = width
        self._drawn_lines = 0

    def c(self, code: str, s: str) -> str:
        return f"\x1b[{code}m{s}\x1b[0m" if self.color else s

    def _bar(self, mb: float, code: str, ch: str = "█") -> str:
        n = int(round(self.width * max(0.0, mb) / SHARED_MB))
        over = n > self.width
        n = min(n, self.width)
        s = self.c(code, ch * n) + self.c("2", "·" * (self.width - n))
        return s + (self.c(code, "+") if over else " ")

    def frame(self, t: _Tick, total_ticks: int) -> list[str]:
        pool = self.pool_bar(t.sb_cap_mb, self.width)
        act = t.action
        if act.startswith("shift_kv_to_sb"):
            act = self.c("1;34", "◀ shift KV→sandbox")
        elif act.startswith("shift_sb_to_kv"):
            act = self.c("1;36", "▶ shift sandbox→KV")
        elif act == "abort_sb_busy":
            act = self.c("33", "⊘ shrink refused (sandboxes busy)")
        hdr = f"tick {t.tick + 1:3d}/{total_ticks}  {self.c('1', f'{WAVES[t.wave][0]:<24}')}  {act}"
        if t.waiting:
            hdr += f"  ({t.waiting} sandboxes waiting)"
        return [
            hdr,
            f"  shared pool   {pool}  {SHARED_MB} MiB = "
            + self.c("34", f"sandbox {t.sb_cap_mb:5.0f}")
            + " + "
            + self.c("36", f"KV {t.kv_budget_mb:5.0f}"),
            f"  sandbox cap   {self._bar(t.sb_cap_mb, '34')} {t.sb_cap_mb:6.0f} MiB  (in use {t.sb_used_mb:4.0f})",
            f"  KV budget     {self._bar(t.kv_budget_mb, '36')} {t.kv_budget_mb:6.0f} MiB  (mmap'd {t.kv_alloc_mb:4.0f})",
            f"  KV used       {self._bar(t.kv_used_mb, '33')} {t.kv_used_mb:6.0f} MiB",
            f"  process RSS   {self._bar(t.rss_mb, '35')} {t.rss_mb:6.0f} MiB",
        ]

    def pool_bar(self, sb_mb: float, w: int) -> str:
        sb_n = int(round(w * sb_mb / SHARED_MB))
        kv_ch = "█" if self.color else "░"
        return self.c("34", "█" * sb_n) + self.c("36", kv_ch * (w - sb_n))

    def compact(self, t: _Tick) -> str:
        pool = self.pool_bar(t.sb_cap_mb, 40)
        act = ""
        if t.action.startswith("shift_kv_to_sb"):
            act = self.c("1;34", " ◀ KV→sandbox")
        elif t.action.startswith("shift_sb_to_kv"):
            act = self.c("1;36", " ▶ sandbox→KV")
        elif t.action == "abort_sb_busy":
            act = self.c("33", " ⊘ sb busy")
        wait = f" ({t.waiting} waiting)" if t.waiting else ""
        return (
            f"t{t.tick + 1:4d} W{t.wave + 1} {pool} "
            + self.c("34", f"sb {t.sb_cap_mb:3.0f}")
            + f" (use {t.sb_used_mb:3.0f}) | "
            + self.c("36", f"kv {t.kv_budget_mb:3.0f}")
            + f" (mmap {t.kv_alloc_mb:3.0f}, used {t.kv_used_mb:3.0f}) | "
            + self.c("35", f"rss {t.rss_mb:3.0f}")
            + " MiB"
            + act
            + wait
        )

    def draw(self, t: _Tick, total_ticks: int, force: bool = False) -> None:
        lines = self.frame(t, total_ticks)
        if self.live:
            if self._drawn_lines:
                self.out.write(f"\x1b[{self._drawn_lines}F")
            for ln in lines:
                self.out.write("\x1b[2K" + ln + "\n")
            self._drawn_lines = len(lines)
            self.out.flush()
        elif force:
            self.out.write(self.compact(t) + "\n")
            self.out.flush()

    def line(self, s: str = "") -> None:
        self.out.write(s + "\n")
        self.out.flush()

    def detach(self) -> None:
        self._drawn_lines = 0


# ---------------------------------------------------------------- workload


def run_demo(
    fast: bool = False,
    color: bool = True,
    out: TextIO | None = None,
    live: bool | None = None,
    tick_s: float | None = None,
) -> DemoResult:
    """Run the scripted 3-wave workload; returns a DemoResult with the honest summary."""
    out = out if out is not None else sys.stdout
    if live is None:
        live = bool(getattr(out, "isatty", lambda: False)())
    if tick_s is None:
        tick_s = 0.055 if fast else 0.24
    paint = _Painter(out, color=color, live=live)
    res = DemoResult()
    wall0 = time.monotonic()

    paint.line(paint.c("1", "copack-agents demo") + f" — {LABEL}")
    paint.line(
        f"One fixed {SHARED_MB} MiB shared pool ({SHARED_MB // SLAB_MB} x {SLAB_MB} MiB slabs, "
        f"+{PINNED_MB} MiB pinned KV) is split between "
        + paint.c("34", "sandboxes")
        + " and "
        + paint.c("36", "Tier-2 KV cache")
        + "."
    )
    paint.line(f"Scaled E3 phase shift: 1 slab here ~ 1 GiB on the DGX Spark; 80-sandbox burst -> 20.")
    paint.line()

    td = Path(tempfile.mkdtemp(prefix="copack_demo_"))
    pshm = PhaseMapSHM(td / "phases.shm", create=True)
    bshm = BudgetSHM(td / "budget.shm", create=True)
    sandboxes = _SimSandboxes(INIT_SB_MB * MiB)
    pool: ElasticSlabPool | None = None
    try:
        orch = ElasticMemoryOrchestrator(
            total_budget_bytes=TOTAL_MB * MiB,
            kv_pinned_bytes=PINNED_MB * MiB,
            initial_sandbox_bytes=INIT_SB_MB * MiB,
            min_sandbox_bytes=MIN_SB_MB * MiB,
            min_kv_elastic_bytes=MIN_KV_MB * MiB,
            slab_size_bytes=SLAB_MB * MiB,
            step_slabs=1,
            max_step_slabs=4,
            min_interval_s=2.0,  # simulated seconds (one tick = one simulated second)
            shrink_ack_timeout_s=2.0,
            budget_shm=bshm,
            pre_shrink_hook=sandboxes.can_shrink_to,
            post_resize_hook=sandboxes.set_cap,
        )
        pool = ElasticSlabPool(
            slab_size_bytes=SLAB_MB * MiB,
            slot_size_bytes=SLOT_KB * 1024,
            initial_budget_bytes=orch.kv_elastic_bytes,
            max_budget_bytes=(SHARED_MB - MIN_SB_MB) * MiB,
            phase_shm_path=td / "phases.shm",
            budget_shm_path=td / "budget.shm",  # starts the pool's own watcher/reaper thread
            proactive_reap_closed=True,
            reap_interval_s=0.02,
            watcher_poll_s=0.002,
        )
        chunk = bytes([0xA5]) * (SLOT_KB * 1024)
        res.rss_start_mb = _rss_mb()
        res.rss_peak_mb = res.rss_start_mb
        res.sb_cap_min_mb = res.sb_cap_max_mb = orch.sandbox_cap_bytes / MiB

        sim0 = time.monotonic()
        agents: list[str] = []
        next_chunk: dict[str, int] = {}
        prev_wave = -1
        for tick in range(N_TICKS):
            t_start = time.monotonic()
            wave = _wave_at(tick)
            now_ts = time.monotonic()

            # --- phase transitions (PhaseMapSHM is what the pool's policy/reaper reads)
            if wave != prev_wave:
                if wave == 0:
                    agents = [f"w1_llm_{i}" for i in range(8)]
                elif wave == 1:
                    # Wave-1 agents finish: 6 of 8 CLOSE (proactively reaped & compacted),
                    # 2 go ACTING (waiting on tools).
                    for aid in agents[:6]:
                        pshm.set_agent(aid, PHASE_CLOSED, ts=now_ts)
                    for aid in agents[6:]:
                        pshm.set_agent(aid, PHASE_ACTING, ts=now_ts, expected_tool_s=20.0)
                    pool.reap_closed_agents(compact=True)
                    agents = agents[6:]
                else:
                    for aid in agents:
                        pshm.set_agent(aid, PHASE_CLOSED, ts=now_ts)
                    pool.reap_closed_agents(compact=True)
                    agents = [f"w3_llm_{i}" for i in range(8)]
                if wave != 1:
                    for aid in agents:
                        pshm.set_agent(aid, PHASE_THINKING, ts=now_ts, expected_tool_s=1.0)
                        next_chunk.setdefault(aid, 0)
                prev_wave = wave
                if not live:
                    paint.line(paint.c("1", f"== {WAVES[wave][0]} (tick {tick + 1}) =="))

            # --- LLM agents write fresh KV chunks into real mmap slabs and re-read recent ones
            if wave != 1:
                for aid in agents:
                    for _ in range(2):
                        pool.put((aid, next_chunk[aid]), chunk, agent_id=aid)
                        next_chunk[aid] += 1
                    if next_chunk[aid] > 2 and pool.get((aid, next_chunk[aid] - 3), agent_id=aid) is not None:
                        res.kv_hits += 1
            elif tick % 3 == 0:
                for aid in agents:  # the two ACTING survivors trickle a little KV
                    pool.put((aid, next_chunk[aid]), chunk, agent_id=aid)
                    next_chunk[aid] += 1

            # --- simulated sandbox demand (admission is limited by the live sandbox cap)
            sandboxes.update(_sandbox_demand(tick))
            pool.poll_budget_shm()  # publish fresh Tier-2 fill/eviction telemetry

            # --- one REAL two-phase orchestrator decision
            _, _, action = orch.step(
                sandboxes.pressure(), VLLMMetricsSnapshot(), now=sim0 + float(tick)
            )
            if action.startswith("abort"):
                res.aborts += 1
            pool.poll_budget_shm()

            # --- conservation checks (every tick)
            ack = bshm.read_ack()
            shared_b = SHARED_MB * MiB
            checks = [
                (
                    orch.sandbox_cap_bytes + orch.kv_elastic_bytes == shared_b,
                    "sandbox_cap + kv_target != shared pool",
                ),
                (
                    sandboxes.cap_bytes + PINNED_MB * MiB + pool.allocated_bytes <= TOTAL_MB * MiB,
                    "sandbox_cap + pinned + kv_mmapd > total",
                ),
                (
                    sandboxes.cap_bytes + PINNED_MB * MiB + ack.allocated_kv_bytes <= TOTAL_MB * MiB,
                    "sandbox_cap + pinned + kv_acked_alloc > total",
                ),
                (pool.budget_bytes <= orch.kv_elastic_bytes, "pool budget > orchestrator KV target"),
                (sandboxes.cap_bytes == orch.sandbox_cap_bytes, "driver cap != orchestrator cap"),
            ]
            for ok, msg in checks:
                if not ok:
                    res.conservation_violations += 1
                    res.violation_msgs.append(f"tick {tick}: {msg}")

            rss = _rss_mb()
            res.rss_peak_mb = max(res.rss_peak_mb, rss)
            if tick == WAVES[1][2]:
                res.rss_after_burst_mb = rss
            sb_cap_mb = orch.sandbox_cap_bytes / MiB
            res.sb_cap_min_mb = min(res.sb_cap_min_mb, sb_cap_mb)
            res.sb_cap_max_mb = max(res.sb_cap_max_mb, sb_cap_mb)
            t = _Tick(
                tick=tick,
                wave=wave,
                sb_cap_mb=sb_cap_mb,
                sb_used_mb=sandboxes.used_bytes / MiB,
                kv_budget_mb=orch.kv_elastic_bytes / MiB,
                kv_alloc_mb=pool.allocated_bytes / MiB,
                kv_used_mb=pool.used_bytes / MiB,
                rss_mb=rss,
                waiting=sandboxes.waiting,
                action=action,
            )
            res.ticks.append(t)
            shifted = action.startswith("shift")
            paint.draw(t, N_TICKS, force=(not live) and (shifted or tick % 5 == 0 or tick == N_TICKS - 1))

            spare = tick_s - (time.monotonic() - t_start)
            if spare > 0:
                time.sleep(spare)

        paint.detach()
        st = pool.stats()
        res.shifts_to_kv = orch.shifts_to_kv
        res.shifts_to_sb = orch.shifts_to_sandbox
        res.slab_allocations = st["slab_allocations"]
        res.slab_releases = st["slab_releases"]
        res.closed_reaped_chunks = st["closed_reaped"]
        res.reaped_slabs_released = st["reaped_slabs_released"]
        res.evictions = st["evictions"]
        res.max_waiting = sandboxes.max_waiting
        res.rss_end_mb = _rss_mb()
    finally:
        if pool is not None:
            pool.close()
        res.rss_after_close_mb = _rss_mb()
        pshm.close()
        bshm.close()
        shutil.rmtree(td, ignore_errors=True)
    res.runtime_s = time.monotonic() - wall0
    _print_summary(paint, res)
    return res


def _print_summary(p: _Painter, r: DemoResult) -> None:
    ok = r.conservation_violations == 0
    burst = [t for t in r.ticks if t.wave == 1]
    waited = [t.tick for t in burst if t.waiting > 0]
    if not burst or not waited:
        admitted_txt = "no sandbox had to wait"
    elif waited[-1] < burst[-1].tick:
        admitted_txt = f"burst fully admitted {waited[-1] + 2 - burst[0].tick} ticks into wave 2"
    else:
        admitted_txt = "burst NOT fully admitted"
    p.line()
    p.line(p.c("1", f"Summary ({LABEL})"))
    p.line(
        f"  shifts sandbox→KV: {r.shifts_to_kv}   shifts KV→sandbox: {r.shifts_to_sb}   "
        f"two-phase shrink refusals: {r.aborts}"
    )
    p.line(
        f"  sandbox cap moved {r.sb_cap_min_mb:.0f} ↔ {r.sb_cap_max_mb:.0f} MiB inside a fixed "
        f"{SHARED_MB} MiB pool (peak {r.max_waiting} sandboxes waiting; {admitted_txt})"
    )
    p.line(
        f"  KV slabs mmap'd: {r.slab_allocations}   munmap'd: {r.slab_releases}   "
        f"(CLOSED-agent chunks reaped: {r.closed_reaped_chunks}, slabs freed by reaping: "
        f"{r.reaped_slabs_released}, chunks evicted: {r.evictions})"
    )
    verdict = p.c("1;32", "0 ✔") if ok else p.c("1;31", f"{r.conservation_violations} ✘")
    p.line(f"  conservation violations: {verdict}  (sandbox cap + pinned + mmap'd KV <= {TOTAL_MB} MiB, every tick)")
    for m in r.violation_msgs[:5]:
        p.line(f"    {m}")
    p.line(
        f"  process RSS: start {r.rss_start_mb:.0f} MiB, peak {r.rss_peak_mb:.0f}, "
        f"end of burst {r.rss_after_burst_mb:.0f}, end {r.rss_end_mb:.0f}, "
        f"after pool.close() {r.rss_after_close_mb:.0f}"
    )
    p.line(f"  runtime: {r.runtime_s:.1f} s")
    p.line(
        "  Note: sandbox demand is a scripted accounting model; KV chunks are synthetic bytes. "
        "The real DGX Spark trace is in results/paper2_dgx_spark/traces/."
    )


def build_arg_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    ap = parser or argparse.ArgumentParser(prog="copack-agents demo", description=__doc__.split("\n\n")[0])
    ap.add_argument("--fast", action="store_true", help="~10 s run (same workload, shorter ticks)")
    ap.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    ap.add_argument("--no-live", action="store_true", help="print periodic snapshots instead of redrawing")
    return ap


def main_from_args(args: argparse.Namespace) -> int:
    color = (not args.no_color) and sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    live = sys.stdout.isatty() and not args.no_live
    res = run_demo(fast=args.fast, color=color, live=live)
    return 0 if res.conservation_violations == 0 else 1


def main(argv: list[str] | None = None) -> int:
    return main_from_args(build_arg_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
