"""A stand-in for the base class that the vLLM plugin extends, for hosts without vLLM.

It is modelled on the source of vLLM 0.35.0, read from the wheel without
installing or importing it (`vllm/v1/kv_offload/cpu/policies/lru.py` and
`base.py`). It is a model for timing and tests, not a copy:

Same as the source
  - `LRUCachePolicy(cache_capacity)`; the manager passes the capacity by
    keyword, in chunks (cpu/manager.py:90).
  - A chunk has `ref_cnt` (-1 until its store completes), `lease_cnt`,
    `chunk_id` and the read-only property `retained` (base.py:25-63). It has
    no size: a chunk is one fixed-size slot of the CPU buffer.
  - `chunks` and `_ranks` are dicts; `_unindex(key)` drops a key from the
    eviction order; `_iter_evictable()` yields (rank, key), unretained
    chunks first, then retained ones (lru.py:165-217).
  - Only a chunk with `ref_cnt == 0` is in the eviction order:
    `mark_evictable` and `mark_non_evictable` move it in and out
    (lru.py:220-235, 320-330).
  - `evict(n, protected)` walks that order, skips protected keys, and
    returns n (key, chunk) pairs or None with no change (lru.py:284-309).
  - A request context has `req_id` and `kv_transfer_params`
    (kv_offload/base.py:101-108).

Simpler than the source
  - The order inside one retention class is a plain OrderedDict in the
    order of the last use. The source keeps exact (rank, key) order with a
    sorted side list, and ranks the keys of one request by token position
    (later positions first).
  - `on_request_finished` does nothing here. In the source it commits the
    request's recency.
  - No ARC, no retention leases, no request-scoped state.

So the walk here costs about what the source's walk costs when the sorted
side list is empty, and less when it is not.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from collections import OrderedDict
from itertools import chain
from typing import Any, Iterable, Iterator
from unittest import mock

LRU_MODULE = "vllm.v1.kv_offload.cpu.policies.lru"


class StandInChunk:
    """The fields of vLLM's ChunkStatus that a policy reads."""

    __slots__ = ("ref_cnt", "lease_cnt", "chunk_id")

    def __init__(self, chunk_id: int = 0, ready: bool = True) -> None:
        self.ref_cnt = 0 if ready else -1
        self.lease_cnt = 0
        self.chunk_id = chunk_id

    @property
    def retained(self) -> bool:
        return self.lease_cnt > 0

    @property
    def is_ready(self) -> bool:
        return self.ref_cnt >= 0


class StandInReq:
    """The fields of vLLM's ReqContext that the plugin and the base read."""

    def __init__(self, agent_id: str | None, req_id: str = "") -> None:
        self.req_id = req_id
        self.kv_transfer_params = {"agent_id": agent_id} if agent_id else None

    def get_offload_key_position(self, key: Any) -> int | None:
        return None


class StandInLRUCachePolicy:
    def __init__(self, cache_capacity: int) -> None:
        self.cache_capacity = cache_capacity
        self.chunks: dict[Any, StandInChunk] = {}
        self._ranks: dict[Any, tuple[int, int]] = {}
        self._evictable: dict[Any, bool] = {}
        self._indexes: tuple[OrderedDict, OrderedDict] = (OrderedDict(), OrderedDict())  # unretained, retained
        self._next_rank = 0

    def _unindex(self, key: Any) -> None:
        retained = self._evictable.pop(key, None)
        if retained is not None:
            self._indexes[retained].pop(key, None)

    def _push_evictable(self, key: Any) -> None:
        self._unindex(key)
        retained = self.chunks[key].retained
        self._evictable[key] = retained
        self._indexes[retained][key] = self._ranks[key]

    def _iter_evictable(self) -> Iterator[tuple[tuple[int, int], Any]]:
        return chain.from_iterable(((rank, key) for key, rank in index.items()) for index in self._indexes)

    def get(self, key: Any) -> StandInChunk | None:
        return self.chunks.get(key)

    def insert(self, key: Any, chunk: StandInChunk, req_context: Any) -> None:
        self.chunks[key] = chunk
        self._next_rank += 1
        self._ranks[key] = (self._next_rank, 0)
        if chunk.ref_cnt == 0:
            self._push_evictable(key)

    def remove(self, key: Any) -> None:
        del self.chunks[key]
        self._ranks.pop(key, None)
        self._unindex(key)

    def on_request_access(self, keys: Iterable[Any], req_context: Any) -> None:
        for key in keys:
            if key not in self.chunks:
                continue
            self._next_rank += 1
            self._ranks[key] = (self._next_rank, 0)
            retained = self._evictable.get(key)
            if retained is not None:
                index = self._indexes[retained]
                index.pop(key, None)
                index[key] = self._ranks[key]

    def on_request_finished(self, key_groups: Any, insertion_only_keys: Any, reused_keys: Any, req_context: Any) -> None:
        return None

    def clear(self) -> None:
        self.chunks.clear()
        self._ranks.clear()
        self._evictable.clear()
        for index in self._indexes:
            index.clear()
        self._next_rank = 0

    def evict(self, n: int, protected: set[Any]) -> list[tuple[Any, StandInChunk]] | None:
        if n <= 0:
            return []
        selected = []
        for _, key in self._iter_evictable():
            if key in protected:
                continue
            selected.append(key)
            if len(selected) == n:
                break
        if len(selected) < n:
            return None
        out = []
        for key in selected:
            chunk = self.chunks[key]
            self._unindex(key)
            del self.chunks[key]
            del self._ranks[key]
            out.append((key, chunk))
        return out

    def on_retention_changed(self, key: Any, retained: bool) -> None:
        previous = self._evictable.get(key)
        if previous is None or previous == retained:
            return
        self._indexes[previous].pop(key, None)
        self._evictable[key] = retained
        self._indexes[retained][key] = self._ranks[key]

    def mark_evictable(self, key: Any) -> None:
        self._push_evictable(key)

    def mark_non_evictable(self, key: Any) -> None:
        retained = self._evictable.pop(key)
        self._indexes[retained].pop(key, None)


def standin_modules() -> dict[str, types.ModuleType]:
    """Module objects named like vLLM's, with the stand-in as LRUCachePolicy."""
    mods: dict[str, types.ModuleType] = {}
    parts = LRU_MODULE.split(".")
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        mods[name] = types.ModuleType(name)
    mods[LRU_MODULE].LRUCachePolicy = StandInLRUCachePolicy  # type: ignore[attr-defined]
    return mods


def load_plugin_module(name: str = "copack_agents.vllm_phase_policy_standin") -> Any:
    """Load a second copy of the policy module whose plugin extends the stand-in.

    vLLM itself is not imported. The copy is cached under `name`.
    """
    cached = sys.modules.get(name)
    if cached is not None:
        return cached
    import copack_agents.vllm_phase_policy as real

    with mock.patch.dict(sys.modules, standin_modules()):
        spec = importlib.util.spec_from_file_location(name, real.__file__)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    sys.modules[name] = mod  # patch.dict restored sys.modules; keep the copy
    return mod
