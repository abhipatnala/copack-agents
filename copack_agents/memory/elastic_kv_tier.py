"""Out-of-tree vLLM 0.35.0 Tier-2 Elastic RAM Slab SecondaryTierManager Plugin.

Plugs into stock `vLLM 0.35.0`'s `TieringOffloadingSpec` via `secondary_tiers` with
zero vLLM fork. Targets single-node unified-memory deployments (`TP = 1`: NVIDIA DGX
Spark, AMD Strix Halo, Apple Silicon Macs) and fails fast on multi-rank `TP > 1`
configurations to guarantee strict memory conservation.
"""

from __future__ import annotations

import collections
import concurrent.futures
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Sequence

from copack_agents.memory.elastic_slab_pool import ElasticSlabPool
from copack_agents.scheduling.vllm_phase_policy import _extract_agent_id_from_req

log = logging.getLogger("copack_agents.elastic_kv_tier")

# Dynamically bind to vLLM 0.35.0's SecondaryTierManager ABC when running inside vLLM,
# falling back cleanly to standalone protocol-compatible types for local/CI tests.
_HAS_VLLM_TIERING = False
_VLLM_SECONDARY_BASE: type = object
_VLLM_LOOKUP_RESULT: Any = None
_VLLM_JOB_RESULT: Any = None
_VLLM_MEDIUM: Any = None

try:
    _tmod = __import__(
        "vllm.v1.kv_offload.tiering.base",
        fromlist=["SecondaryTierManager", "JobResult"],
    )
    _bmod = __import__(
        "vllm.v1.kv_offload.base",
        fromlist=["LookupResult", "Medium"],
    )
    _cand = getattr(_tmod, "SecondaryTierManager", None)
    if isinstance(_cand, type):
        _VLLM_SECONDARY_BASE = _cand
        _VLLM_JOB_RESULT = getattr(_tmod, "JobResult", None)
        _VLLM_LOOKUP_RESULT = getattr(_bmod, "LookupResult", None)
        _VLLM_MEDIUM = getattr(_bmod, "Medium", None)
        _HAS_VLLM_TIERING = True
except Exception:
    _HAS_VLLM_TIERING = False


class StandaloneLookupResult(str, Enum):
    HIT = "HIT"
    MISS = "MISS"
    RETRY = "RETRY"


@dataclass(frozen=True)
class StandaloneJobResult:
    job_id: Any
    success: bool
    successful_keys: tuple[Any, ...] | None = None
    transfer_time: float | None = None
    transfer_bytes: int | None = None
    error: str | None = None


@dataclass
class StandaloneJobMetadata:
    """Protocol-compatible job descriptor for local tests & mock vLLM harnesses."""

    job_id: Any
    keys: Sequence[Any]
    buffers: Sequence[memoryview | bytearray | bytes] | None = None
    chunk_ids: Sequence[int] | None = None
    is_promotion: bool = False
    req_context: Any = None


def _lookup_hit() -> Any:
    if _VLLM_LOOKUP_RESULT is not None and hasattr(_VLLM_LOOKUP_RESULT, "HIT"):
        return _VLLM_LOOKUP_RESULT.HIT
    return StandaloneLookupResult.HIT


def _lookup_miss() -> Any:
    if _VLLM_LOOKUP_RESULT is not None and hasattr(_VLLM_LOOKUP_RESULT, "MISS"):
        return _VLLM_LOOKUP_RESULT.MISS
    return StandaloneLookupResult.MISS


def _make_job_result(
    job_id: Any,
    success: bool,
    successful_keys: Sequence[Any] | None = None,
    transfer_time: float | None = None,
    transfer_bytes: int | None = None,
    error: str | None = None,
) -> Any:
    if _VLLM_JOB_RESULT is not None:
        return _VLLM_JOB_RESULT(
            job_id=job_id,
            success=success,
            successful_keys=list(successful_keys) if successful_keys is not None else None,
            transfer_time=transfer_time,
            transfer_bytes=transfer_bytes,
        )
    return StandaloneJobResult(
        job_id=job_id,
        success=success,
        successful_keys=tuple(successful_keys) if successful_keys is not None else None,
        transfer_time=transfer_time,
        transfer_bytes=transfer_bytes,
        error=error,
    )


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _check_single_rank_deployment(offloading_spec: Any) -> None:
    """Enforce single-node unified-memory (TP=1) boundary cleanly at startup."""
    tp_size = 1
    if offloading_spec is not None:
        vllm_cfg = getattr(offloading_spec, "vllm_config", None)
        p_cfg = getattr(vllm_cfg, "parallel_config", None) if vllm_cfg is not None else None
        if p_cfg is not None:
            tp_size = int(getattr(p_cfg, "tensor_parallel_size", 1) or 1)
        elif hasattr(offloading_spec, "tensor_parallel_size"):
            tp_size = int(getattr(offloading_spec, "tensor_parallel_size", 1) or 1)

    if tp_size > 1:
        raise RuntimeError(
            f"ElasticRAMSlabTierManager requires tensor_parallel_size=1 (got {tp_size}). "
            "CoPack-Agents targets single-node unified-memory hardware (DGX Spark, AMD Strix Halo, Apple Silicon)."
        )

    for env_key in ("WORLD_SIZE",):
        raw = os.environ.get(env_key)
        if raw:
            try:
                if int(raw) > 1:
                    raise RuntimeError(
                        f"ElasticRAMSlabTierManager detected {env_key}={raw} (>1). "
                        "Multi-rank/multi-GPU tensor parallelism is unsupported."
                    )
            except ValueError:
                pass
    for env_key in ("RANK", "LOCAL_RANK", "VLLM_DP_RANK"):
        raw = os.environ.get(env_key)
        if raw:
            try:
                if int(raw) > 0:
                    raise RuntimeError(
                        f"ElasticRAMSlabTierManager detected non-zero {env_key}={raw}. "
                        "Multi-rank/multi-GPU tensor parallelism is unsupported."
                    )
            except ValueError:
                pass


def _resolve_job_items(
    job_metadata: Any,
    flat_primary_view: memoryview | None,
    block_size_bytes: int,
    parent_ctx: Any = None,
) -> list[tuple[Any, Any]]:
    """Extract (key, buffer_like) pairs from vLLM 0.35.0 TransferJob or standalone jobs."""
    keys = getattr(job_metadata, "keys", None)
    if keys is None:
        keys = getattr(job_metadata, "block_hashes", None)

    # 1. Exact vLLM 0.35.0 TransferJob contract: keys + chunk_ids + primary_kv_view
    chunk_ids = getattr(job_metadata, "chunk_ids", None)
    if chunk_ids is not None and keys is not None and flat_primary_view is not None and block_size_bytes > 0:
        out: list[tuple[Any, Any]] = []
        total_len = len(flat_primary_view)
        for k, cid in zip(keys, chunk_ids, strict=True):
            off = int(cid) * block_size_bytes
            if off < 0 or off + block_size_bytes > total_len:
                raise ValueError(
                    f"chunk_id {cid} offset {off} (+{block_size_bytes}) out of bounds ({total_len})"
                )
            out.append((k, flat_primary_view[off : off + block_size_bytes]))
        return out

    # 2. Direct per-key buffers (standalone unit test path)
    for attr in ("buffers", "views", "memory_views", "host_views"):
        bufs = getattr(job_metadata, attr, None)
        if bufs is not None and keys is not None:
            return list(zip(keys, bufs, strict=True))

    # 3. Legacy/mock spec with page_ids into parent_ctx.kv_view
    spec = getattr(job_metadata, "spec", None)
    if spec is not None:
        s_keys = keys if keys is not None else getattr(spec, "keys", None)
        page_ids = getattr(spec, "page_ids", None) or getattr(spec, "slot_ids", None)
        if page_ids is not None and s_keys is not None and parent_ctx is not None:
            kv_view = getattr(parent_ctx, "kv_view", None)
            page_bytes = getattr(parent_ctx, "page_size_bytes", None) or getattr(spec, "page_size_bytes", None)
            if kv_view is not None and page_bytes:
                mv = memoryview(kv_view).cast("B")
                pb = int(page_bytes)
                return [
                    (k, mv[int(pid) * pb : (int(pid) + 1) * pb])
                    for k, pid in zip(s_keys, page_ids, strict=True)
                ]

    raise ValueError(
        f"Unable to extract (key, buffer) pairs from job_metadata of type {type(job_metadata).__name__}"
    )


class ElasticRAMSlabTierManager(_VLLM_SECONDARY_BASE):  # type: ignore[misc,valid-type]
    """Out-of-tree vLLM 0.35.0 SecondaryTierManager backed by OS mmap/munmap elastic slabs."""

    if _HAS_VLLM_TIERING and _VLLM_MEDIUM is not None:
        medium: ClassVar[Any] = _VLLM_MEDIUM.CPU
        tolerates_off_thread_polling: ClassVar[bool] = True

    def __init__(
        self,
        offloading_spec: Any = None,
        primary_kv_view: memoryview | None = None,
        tier_type: str = "ElasticRAMSlabTierManager",
        slab_size_bytes: int | None = None,
        slot_size_bytes: int | None = None,
        initial_budget_bytes: int | None = None,
        max_budget_bytes: int | None = None,
        budget_shm_path: str | Path | None = None,
        phase_shm_path: str | Path | None = None,
        phase_map_path: str | Path | None = None,
        policy_mode: str | None = None,
        n_workers: int | None = None,
        evacuate_hot_chunks: bool = True,
        proactive_reap_closed: bool = True,
        reap_interval_s: float = 0.25,
        compact_threshold_frac: float = 0.50,
        spill_dir: str | Path | None = None,
        max_spill_bytes: int | None = None,
        max_spill_pending_bytes: int = 256 * 1024 * 1024,
        promote_on_spill_hit: bool = True,
        fadvise_dontneed: bool = True,
        stats_out_path: str | Path | None = None,
        backpressure_detector: Any = None,
        access_mode: Any = "readwrite",
        parent_ctx: Any = None,
        **extra_kwargs: Any,
    ) -> None:
        del extra_kwargs
        _check_single_rank_deployment(offloading_spec)

        if _HAS_VLLM_TIERING and primary_kv_view is not None:
            super().__init__(
                offloading_spec=offloading_spec,
                primary_kv_view=primary_kv_view,
                tier_type=tier_type,
                backpressure_detector=backpressure_detector,
                access_mode=access_mode,
            )
            self._flat_primary_view: memoryview | None = primary_kv_view.cast("B")
            resolved_slot_bytes: int | None = self._block_size_bytes
        else:
            self._offloading_spec = offloading_spec
            self._primary_kv_view = primary_kv_view
            self.tier_type = tier_type
            self._bp_detector = backpressure_detector
            self.access_mode = access_mode
            if primary_kv_view is not None:
                self._flat_primary_view = primary_kv_view.cast("B")
                if primary_kv_view.strides:
                    resolved_slot_bytes = int(primary_kv_view.strides[0])
                else:
                    resolved_slot_bytes = slot_size_bytes
            else:
                self._flat_primary_view = None
                resolved_slot_bytes = slot_size_bytes
            self._block_size_bytes = int(resolved_slot_bytes or 0)

        self.parent_ctx = parent_ctx

        default_slab_sz = int(os.environ.get("COPACK_ELASTIC_SLAB_MB", "128")) * 1024 * 1024
        if slab_size_bytes is not None:
            slab_sz = int(slab_size_bytes)
        elif resolved_slot_bytes and resolved_slot_bytes > 0:
            # Auto-align slab size to whole slots when user did not force an explicit value
            slab_sz = ElasticSlabPool.recommend_slab_size(resolved_slot_bytes, default_slab_sz)
        else:
            slab_sz = default_slab_sz

        if resolved_slot_bytes and slab_sz < resolved_slot_bytes:
            slab_sz = resolved_slot_bytes

        init_b = int(
            initial_budget_bytes
            if initial_budget_bytes is not None
            else int(os.environ.get("COPACK_ELASTIC_INIT_MB", "0")) * 1024 * 1024
        )
        max_b = int(
            max_budget_bytes
            if max_budget_bytes is not None
            else max(init_b, int(os.environ.get("COPACK_ELASTIC_MAX_MB", "4096")) * 1024 * 1024)
        )
        b_shm = (
            budget_shm_path
            if budget_shm_path is not None
            else (os.environ.get("COPACK_BUDGET_SHM_PATH") or None)
        )
        p_shm = (
            phase_shm_path
            if phase_shm_path is not None
            else (os.environ.get("COPACK_PHASE_SHM_PATH") or os.environ.get("COLOC_PHASE_SHM_PATH") or None)
        )
        p_map = (
            phase_map_path
            if phase_map_path is not None
            else (os.environ.get("COPACK_PHASE_MAP_PATH") or os.environ.get("COLOC_PHASE_MAP_PATH") or None)
        )
        mode = (
            policy_mode
            or os.environ.get("COPACK_POLICY_MODE")
            or os.environ.get("COLOC_POLICY_MODE")
            or "auto_belady_v2"
        )
        self._stats_out = (
            Path(stats_out_path)
            if stats_out_path
            else (Path(os.environ["COPACK_ELASTIC_STATS_OUT"]) if os.environ.get("COPACK_ELASTIC_STATS_OUT") else None)
        )
        s_dir = (
            spill_dir
            if spill_dir is not None
            else (os.environ.get("COPACK_ELASTIC_SPILL_DIR") or None)
        )
        s_max = max_spill_bytes
        if s_max is None and os.environ.get("COPACK_ELASTIC_SPILL_MAX_GB"):
            try:
                s_max = int(float(os.environ["COPACK_ELASTIC_SPILL_MAX_GB"]) * (1024**3))
            except ValueError:
                s_max = None

        self.pool = ElasticSlabPool(
            slab_size_bytes=slab_sz,
            slot_size_bytes=resolved_slot_bytes,
            initial_budget_bytes=init_b,
            max_budget_bytes=max_b,
            phase_shm_path=p_shm,
            phase_map_path=p_map,
            policy_mode=mode,
            budget_shm_path=b_shm,
            evacuate_hot_chunks=evacuate_hot_chunks,
            proactive_reap_closed=proactive_reap_closed,
            reap_interval_s=reap_interval_s,
            compact_threshold_frac=compact_threshold_frac,
            spill_dir=s_dir,
            max_spill_bytes=s_max,
            max_spill_pending_bytes=max_spill_pending_bytes,
            promote_on_spill_hit=promote_on_spill_hit,
            fadvise_dontneed=fadvise_dontneed,
        )

        workers = int(n_workers) if n_workers is not None else min(16, max(4, os.cpu_count() or 4))
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, workers),
            thread_name_prefix="copack-tier2-io",
        )
        self._job_lock = threading.Lock()
        self._in_flight: dict[concurrent.futures.Future[Any], Any] = {}
        self._finished: collections.deque[Any] = collections.deque()
        self._ops_completed = 0

    # --- SecondaryTierManager contract ---

    def lookup(self, key: Any, req_context: Any = None) -> Any:
        aid = _extract_agent_id_from_req(req_context)
        if self.pool.contains(key, agent_id=aid):
            return _lookup_hit()
        return _lookup_miss()

    def submit_store(self, job_metadata: Any) -> None:
        job_id = getattr(job_metadata, "job_id", id(job_metadata))
        req_ctx = getattr(job_metadata, "req_context", None)
        aid = _extract_agent_id_from_req(req_ctx)
        items = _resolve_job_items(
            job_metadata,
            self._flat_primary_view,
            self._block_size_bytes,
            self.parent_ctx,
        )

        def _do_store() -> Any:
            t0 = time.monotonic()
            ok_keys: list[Any] = []
            all_ok = True
            total_bytes = 0
            err_msg: str | None = None
            try:
                for key, buf in items:
                    if self.pool.put(key, buf, agent_id=aid):
                        ok_keys.append(key)
                        total_bytes += len(buf)
                    else:
                        all_ok = False
            except Exception as exc:
                all_ok = False
                err_msg = str(exc)
            dt = max(1e-6, time.monotonic() - t0)
            return _make_job_result(
                job_id=job_id,
                success=all_ok,
                successful_keys=None if all_ok else ok_keys,
                transfer_time=dt,
                transfer_bytes=total_bytes,
                error=err_msg,
            )

        self._submit_job(job_id, _do_store)

    def submit_load(self, job_metadata: Any) -> None:
        job_id = getattr(job_metadata, "job_id", id(job_metadata))
        req_ctx = getattr(job_metadata, "req_context", None)
        aid = _extract_agent_id_from_req(req_ctx)
        items = _resolve_job_items(
            job_metadata,
            self._flat_primary_view,
            self._block_size_bytes,
            self.parent_ctx,
        )

        def _do_load() -> Any:
            t0 = time.monotonic()
            ok_keys: list[Any] = []
            total_bytes = 0
            all_ok = True
            err_msg: str | None = None
            try:
                for key, dst_buf in items:
                    mv = dst_buf if isinstance(dst_buf, memoryview) else memoryview(dst_buf)
                    n = self.pool.get_into(key, mv, agent_id=aid)
                    if n > 0:
                        ok_keys.append(key)
                        total_bytes += n
                    else:
                        all_ok = False
            except Exception as exc:
                all_ok = False
                err_msg = str(exc)
            dt = max(1e-6, time.monotonic() - t0)
            return _make_job_result(
                job_id=job_id,
                success=all_ok,
                successful_keys=None if all_ok else ok_keys,
                transfer_time=dt,
                transfer_bytes=total_bytes,
                error=err_msg,
            )

        self._submit_job(job_id, _do_load)

    def _submit_job(self, job_id: Any, fn: Any) -> None:
        # Register future in _in_flight BEFORE attaching callback so _on_job_done
        # can never race ahead of registration or lose the real job_id.
        with self._job_lock:
            fut = self._executor.submit(fn)
            self._in_flight[fut] = job_id
        fut.add_done_callback(self._on_job_done)

    def _on_job_done(self, fut: concurrent.futures.Future[Any]) -> None:
        with self._job_lock:
            saved_job_id = self._in_flight.pop(fut, 0)
        try:
            res = fut.result()
        except Exception as exc:
            res = _make_job_result(job_id=saved_job_id, success=False, error=str(exc))
        with self._job_lock:
            self._finished.append(res)
            self._ops_completed += 1
            should_flush = self._stats_out is not None and (self._ops_completed % 25 == 0)
        if should_flush:
            self._flush_stats()

    def get_finished_jobs(self) -> list[Any]:
        out: list[Any] = []
        with self._job_lock:
            while self._finished:
                out.append(self._finished.popleft())
        return out

    def has_pending_work(self) -> bool:
        with self._job_lock:
            return bool(self._in_flight or self._finished)

    def drain_jobs(self, timeout_s: float = 10.0) -> None:
        with self._job_lock:
            pending = list(self._in_flight.keys())
        if pending:
            concurrent.futures.wait(pending, timeout=timeout_s)

    def reset_cache(self) -> None:
        self.drain_jobs()
        cur_budget = self.pool.budget_bytes
        self.pool.set_budget_bytes(0, urgent=True)
        self.pool.set_budget_bytes(cur_budget)

    def _flush_stats(self) -> None:
        if self._stats_out is None:
            return
        _atomic_write_json(self._stats_out, self.pool.stats())

    def shutdown(self) -> None:
        self.drain_jobs()
        self._flush_stats()
        self._executor.shutdown(wait=True)
        self.pool.close()

    def reap_closed_agents(self, compact: bool = True) -> dict[str, int]:
        rep = self.pool.reap_closed_agents(compact=compact)
        if rep["reaped_chunks"] > 0 or rep["slabs_released"] > 0:
            self._flush_stats()
        return rep

    def stats(self) -> dict[str, Any]:
        return self.pool.stats()

    def __enter__(self) -> "ElasticRAMSlabTierManager":
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown()
