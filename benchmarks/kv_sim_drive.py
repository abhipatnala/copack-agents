"""Drivers for the KV simulator: one fleet of agents against one server.

`run_fleet` runs every agent of a trace in its own thread against a
`CalibratedNVMeKVServer`, the way `benchmarks/fc_e2e_runner.py` drives it
(THINKING through `run_turn`, ACTING with the observed tool time, IDLE on a
human wait), without the Firecracker side.

Two clocks:

- real time (`virtual=False`): threads sleep for real. A run takes as long
  as the trace, and thread timing makes two runs of one seed differ.
- virtual time (`virtual=True`, the default): `time.sleep`, `time.monotonic`
  and the server's `threading.Event` are replaced for the length of the run.
  Exactly one agent thread runs at a time, and the clock jumps to the next
  wake-up when every thread is parked. The server's own code runs unchanged.
  A run takes well under a second and gives the same result every time.
  Limit: code between two sleeps takes no time, so the cost of the policy's
  own computation is not in the result.

This module imports nothing from the repository at import time, so the same
driver can run an older checkout of the server for a comparison.
"""

from __future__ import annotations

import concurrent.futures
import heapq
import statistics
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator
from unittest import mock

VIRTUAL_START_S = 1000.0


class VirtualTime:
    """A clock and a baton for cooperative threads.

    A thread that calls `sleep` parks. When every thread is parked, the
    thread with the earliest wake time runs next and the clock moves to that
    time. Ties go to the thread with the lower `order`, then to the earlier
    call, so a run is reproducible.
    """

    def __init__(self, n_threads: int, start: float = VIRTUAL_START_S) -> None:
        self.now = float(start)
        self._mu = threading.Lock()
        self._heap: list[tuple[float, int, int, threading.Semaphore]] = []
        self._seq = 0
        self._active = int(n_threads)
        self._local = threading.local()

    def attach(self, order: int) -> None:
        """Call first in each participating thread."""
        self._local.sem = threading.Semaphore(0)
        self._local.order = int(order)

    def monotonic(self) -> float:
        return self.now

    def _park_locked(self) -> None:
        self._active -= 1
        if self._active == 0 and self._heap:
            wake, _, _, sem = heapq.heappop(self._heap)
            if wake > self.now:
                self.now = wake
            self._active = 1
            sem.release()

    def sleep(self, dt: float) -> None:
        sem = getattr(self._local, "sem", None)
        if sem is None:  # a thread outside the fleet: nothing to wait for
            return
        with self._mu:
            self._seq += 1
            wake = self.now + max(0.0, float(dt))
            heapq.heappush(self._heap, (wake, self._local.order, self._seq, sem))
            self._park_locked()
        sem.acquire()

    def make_runnable(self, sem: threading.Semaphore, order: int) -> None:
        with self._mu:
            self._seq += 1
            heapq.heappush(self._heap, (self.now, order, self._seq, sem))

    def wait_parked(self) -> None:
        with self._mu:
            self._park_locked()
        self._local.sem.acquire()

    def detach(self) -> None:
        """Call last in each participating thread."""
        with self._mu:
            self._park_locked()

    def event_class(self) -> type:
        vt = self

        class CoopEvent:
            """Stand-in for threading.Event under the baton."""

            def __init__(self) -> None:
                self._flag = False
                self._waiter: tuple[threading.Semaphore, int] | None = None

            def is_set(self) -> bool:
                return self._flag

            def set(self) -> None:
                self._flag = True
                if self._waiter is not None:
                    sem, order = self._waiter
                    self._waiter = None
                    vt.make_runnable(sem, order)

            def wait(self, timeout: float | None = None) -> bool:
                del timeout
                if self._flag:
                    return True
                self._waiter = (vt._local.sem, vt._local.order)
                vt.wait_parked()
                return True

        return CoopEvent


class _ThreadingProxy:
    """The `threading` module with `Event` replaced."""

    def __init__(self, event_cls: type) -> None:
        self.Event = event_cls

    def __getattr__(self, name: str) -> Any:
        return getattr(threading, name)


@contextmanager
def virtual_time(n_threads: int, server_module: Any) -> Iterator[VirtualTime]:
    """Patch the clock, the sleep and the server module's Event for a run."""
    vt = VirtualTime(n_threads)
    proxy = _ThreadingProxy(vt.event_class())
    with mock.patch("time.monotonic", vt.monotonic), mock.patch("time.sleep", vt.sleep), \
            mock.patch.object(server_module, "threading", proxy):
        yield vt


def percentile(xs: list[float], p: float) -> float:
    """Nearest-rank percentile."""
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = min(len(xs) - 1, max(0, int(round(p / 100.0 * (len(xs) - 1)))))
    return xs[k]


def run_fleet(
    make_server: Callable[[], Any],
    trace: dict[str, Any],
    *,
    virtual: bool = True,
    server_module: Any = None,
    close_on_exit: bool = False,
    oracle: bool = False,
) -> dict[str, Any]:
    """Run one trace against one server and return the summary.

    `make_server` builds the server (inside the patched clock when
    `virtual`). `server_module` is the module that defines the server class;
    it is needed for `virtual` only.

    `close_on_exit`: publish CLOSED when an agent has run its last turn, as
    the fleet harness does on teardown. Off by default: then
    an agent stays ACTING or IDLE for ever after its last turn.

    `oracle`: pass the trace's true time to the agent's next request (tool
    time plus idle time, and "never" after the last turn) as `eta_s`. It
    needs a server whose `set_agent_phase` takes `eta_s`.
    """
    agents = trace["agents"]
    n = len(agents)
    ttfts: list[float] = []
    heavy: list[float] = []
    rec_lock = threading.Lock()

    def body(srv: Any, vt: VirtualTime | None, idx: int, a: dict[str, Any]) -> None:
        if vt is not None:
            vt.attach(idx)
        try:
            aid = a["agent_id"]
            heavy_agent = int(a["numeric_id"]) % 2 == 1
            turns = a["turns"]
            time.sleep(float(a["stagger_s"]))
            for i, t in enumerate(turns):
                r = srv.run_turn(aid, int(t["prompt_tokens"]), int(t["new_tokens"]), int(t["output_tokens"]))
                with rec_lock:
                    ttfts.append(r.ttft_ms)
                    if heavy_agent:
                        heavy.append(r.ttft_ms)
                tool_s = float(t["tool_sleep_s"])
                idle_s = float(t["human_idle_s"])
                last = i == len(turns) - 1
                if oracle:
                    eta = 1.0e9 if last else tool_s + idle_s
                    srv.set_agent_phase(aid, "ACTING", est_prefill_toks=int(t["new_tokens"]),
                                        expected_tool_s=None, eta_s=eta)
                else:
                    srv.set_agent_phase(aid, "ACTING", est_prefill_toks=int(t["new_tokens"]),
                                        expected_tool_s=None)
                time.sleep(tool_s)
                srv.pri_helper.observe_tool_duration(aid, tool_s)
                if idle_s > 0:
                    if oracle:
                        srv.set_agent_phase(aid, "IDLE", eta_s=(1.0e9 if last else idle_s))
                    else:
                        srv.set_agent_phase(aid, "IDLE")
                    time.sleep(idle_s)
            if close_on_exit:
                srv.set_agent_phase(aid, "CLOSED")
        finally:
            if vt is not None:
                vt.detach()

    def go(srv: Any, vt: VirtualTime | None) -> float:
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
            futs = [pool.submit(body, srv, vt, i, a) for i, a in enumerate(agents)]
            for f in futs:
                f.result()
        return time.monotonic() - t0

    if virtual:
        if server_module is None:
            raise ValueError("virtual=True needs server_module")
        with virtual_time(n, server_module) as vt:
            srv = make_server()
            # The helper took its epoch from the real clock when the class
            # was defined. Put it on the virtual clock.
            srv.pri_helper._epoch_ts = vt.now
            makespan = go(srv, vt)
            out = _summary(srv, makespan, ttfts, heavy)
            srv.close()
    else:
        srv = make_server()
        makespan = go(srv, None)
        out = _summary(srv, makespan, ttfts, heavy)
        srv.close()
    return out


def _summary(srv: Any, makespan: float, ttfts: list[float], heavy: list[float]) -> dict[str, Any]:
    pol = getattr(srv, "_phase_pol", None)
    return {
        "makespan_s": round(makespan, 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "heavy_p95_ms": round(percentile(heavy, 95), 1),
        "ttft_mean_ms": round(statistics.mean(ttfts), 1) if ttfts else 0.0,
        "gpu_hit_blocks": srv.total_gpu_hits,
        "cpu_hit_blocks": srv.total_cpu_hits,
        "nvme_hit_blocks": srv.total_nvme_hits,
        "cold_blocks": srv.total_cold_blocks,
        "nvme_read_gib": round(srv.total_nvme_read_bytes / 2**30, 2),
        "policy_stats": dict(pol.stats) if pol is not None else {},
    }
