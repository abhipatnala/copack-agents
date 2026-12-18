"""Hard Admission Invariant & Split-Phase Memory Budget (Zero Artificial Agent Cap).

Core theme: maximize true concurrent stateful agent density inside a tight RAM budget
with zero swap and zero OOM kills — NEVER capping total concurrent agents behind an
artificial active-set or SLA queue.

  - AdmissionTimeoutError: raised ONLY if a caller supplies an explicit finite deadline
    (hard admission NEVER bypasses memory.max into an OOM spawn).
  - SplitPhaseMemoryBudget: tracks per-agent real observed VmRSS + transient tool-burst
    leases (reserved only while pytest/compilers execute) + Linux cgroup v2 PSI dynamic
    headroom adjustment.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class AdmissionTimeoutError(TimeoutError):
    """Raised ONLY when a caller supplies an explicit finite SLA deadline and it expires."""


@dataclass
class SplitPhaseMemoryBudget:
    """Tracks per-agent observed daemon RSS + transient tool-burst leases + PSI dynamic cap."""

    memory_max_bytes: int
    base_admit_frac: float = 0.84
    max_admit_frac: float = 0.90
    min_admit_frac: float = 0.78
    base_rss_ewma_bytes: float = field(default=150.0 * 1024 * 1024)
    tool_burst_bytes: int = field(default=80 * 1024 * 1024)
    current_admit_frac: float = field(default=0.84)

    def observe_daemon_rss(self, rss_bytes: int) -> None:
        if rss_bytes > 16 * 1024 * 1024:
            self.base_rss_ewma_bytes = 0.30 * float(rss_bytes) + 0.70 * self.base_rss_ewma_bytes

    def observe_psi(self, psi_some_avg10: float) -> float:
        """Dynamically reclaim stranded RAM headroom when PSI is quiet; back off immediately on pressure."""
        if psi_some_avg10 >= 2.0:
            self.current_admit_frac = max(self.min_admit_frac, self.current_admit_frac - 0.03)
        elif psi_some_avg10 < 0.2:
            self.current_admit_frac = min(self.max_admit_frac, self.current_admit_frac + 0.01)
        return self.current_admit_frac

    def base_reserve_bytes(self, observed_agent_rss_bytes: int = 0) -> int:
        """Reserve 1.08x actual observed agent VmRSS (or global live EWMA on cold first boot)."""
        est = float(observed_agent_rss_bytes) if observed_agent_rss_bytes > 0 else self.base_rss_ewma_bytes
        return int(max(64 * 1024 * 1024, est * 1.08))

    def admit_cap_bytes(self) -> int:
        return int(self.memory_max_bytes * self.current_admit_frac)
