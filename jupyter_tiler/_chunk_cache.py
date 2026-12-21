"""In-memory cache of computed Dask chunks, for serving lazy arrays as tiles."""

import itertools
from collections import OrderedDict
from collections.abc import Hashable
from threading import Lock
from typing import TYPE_CHECKING, Any

import dask.array as da
import numpy as np
import xarray as xr
from dask.highlevelgraph import HighLevelGraph
from xarray.backends import BackendArray
from xarray.core import indexing

if TYPE_CHECKING:
    from dask.typing import Key

DEFAULT_MAX_BYTES = 2**30
"""Default memory budget of a chunk cache: 1 GiB."""


class ChunkCache:
    """Computed chunks of Dask arrays, kept in memory within a shared budget.

    One cache can hold chunks of several arrays: the least recently used chunks,
    whichever array they belong to, are evicted when the budget is exceeded.
    Each chunk is computed at most once while it is cached, and concurrent
    requests for a chunk wait for a single computation.

    Chunks are computed with the active Dask scheduler, e.g. a
    ``distributed.Client`` if one is set up, the threaded scheduler otherwise.
    """

    def __init__(self, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        _check_max_bytes(max_bytes)
        self._max_bytes = max_bytes
        self._chunks: OrderedDict[Hashable, np.ndarray] = OrderedDict()
        self._nbytes = 0
        self._lock = Lock()
        self._chunk_locks: dict[Hashable, Lock] = {}
        self._ids = itertools.count()

    @property
    def nbytes(self) -> int:
        """Total size of the cached chunks."""
        return self._nbytes

    @property
    def max_bytes(self) -> int:
        """Memory budget for cached chunks.

        Lowering it evicts the least recently used chunks right away.
        """
        return self._max_bytes

    @max_bytes.setter
    def max_bytes(self, value: int) -> None:
        _check_max_bytes(value)
        with self._lock:
            self._max_bytes = value
            self._evict()

    def _evict(self) -> None:
        """Evict least recently used chunks beyond the budget. Hold the lock."""
        while self._nbytes > self._max_bytes and len(self._chunks) > 1:
            _, evicted = self._chunks.popitem(last=False)
            self._nbytes -= evicted.nbytes

    def _get_cached(self, key: Hashable) -> np.ndarray | None:
        with self._lock:
            chunk = self._chunks.get(key)
            if chunk is not None:
                self._chunks.move_to_end(key)
            return chunk

    def get(
        self, array_id: int, array: da.Array, block_id: tuple[int, ...]
    ) -> np.ndarray:
        """Return a chunk of ``array``, computing it on a cache miss."""
        key = (array_id, block_id)
        chunk = self._get_cached(key)
        if chunk is not None:
            return chunk

        with self._lock:
            chunk_lock = self._chunk_locks.setdefault(key, Lock())
        with chunk_lock:
            chunk = self._get_cached(key)
            if chunk is not None:
                return chunk
            chunk = np.asarray(array.blocks[block_id].compute())
            with self._lock:
                old = self._chunks.pop(key, None)
                if old is not None:
                    self._nbytes -= old.nbytes
                self._chunks[key] = chunk
                self._nbytes += chunk.nbytes
                self._evict()
                self._chunk_locks.pop(key, None)
            return chunk

    def wrap(self, data_array: xr.DataArray) -> xr.DataArray:
        """Serve the values of a Dask-backed DataArray from this cache.

        The returned DataArray is lazy, but not Dask-backed: indexing it is
        lazy, and loading values assembles them from the cached chunks,
        computing the missing ones. Non-Dask arrays are returned as is.
        """
        array = data_array.data
        if not isinstance(array, da.Array):
            return data_array
        backend = _CachedArray(self, next(self._ids), array)
        return data_array.copy(data=indexing.LazilyIndexedArray(backend))


def _check_max_bytes(max_bytes: int) -> None:
    if max_bytes < 0:
        raise ValueError(f"max_bytes must be positive or zero, got {max_bytes}")


class _CachedArray(BackendArray):
    """Lazily indexed view of a Dask array, whose chunks come from a cache."""

    def __init__(self, cache: ChunkCache, array_id: int, array: da.Array) -> None:
        self.shape = array.shape
        self.dtype = array.dtype
        name = f"cached-{array.name}"
        layer: dict[Key, Any] = {
            (name, *block_id): (cache.get, array_id, array, block_id)
            for block_id in np.ndindex(*array.numblocks)
        }
        graph = HighLevelGraph.from_collections(name, layer, dependencies=[])
        self._cached = da.Array(  # type: ignore[no-untyped-call]
            graph, name, chunks=array.chunks, dtype=array.dtype
        )

    def __getitem__(self, key: indexing.ExplicitIndexer) -> np.ndarray:
        return indexing.explicit_indexing_adapter(  # type: ignore[no-any-return]
            key, self.shape, indexing.IndexingSupport.BASIC, self._getitem
        )

    def _getitem(self, key: tuple[Any, ...]) -> np.ndarray:
        # Assemble the selection in the calling thread: only the cache computes,
        # with the active scheduler, the chunks it does not hold yet.
        return np.asarray(self._cached[key].compute(scheduler="synchronous"))


def cache_chunks(
    data_array: xr.DataArray, *, max_bytes: int = DEFAULT_MAX_BYTES
) -> xr.DataArray:
    """Keep computed chunks of a lazy DataArray in memory, computing them on demand.

    :func:`jupyter_tiler.titiler.add_data_array` already does this for
    Dask-backed arrays, with a memory budget shared by all the arrays it serves.
    Use this function for a separate budget, e.g. with
    ``add_data_array(cache_chunks(array, max_bytes=...), cache=False)``.

    Expensive reductions (like :func:`~jupyter_tiler.datacube.select_at_max` over
    a long time series) are recomputed from the source assets every time a tile
    needs them, and neighbouring tiles or tiles at other zoom levels usually need
    the same chunks. With the returned DataArray, each chunk is computed at most
    once, on first access, then served from memory. Concurrent requests for a
    chunk wait for a single computation.

    The returned DataArray is lazy, but no longer Dask-backed: it is meant to be
    served as tiles, not further processed. Chunks are computed with the active
    Dask scheduler, and the cache lives in the current process.

    Args:
        data_array: A Dask-backed DataArray. Non-Dask arrays are returned as is.
        max_bytes: Memory budget for cached chunks. The least recently used
            chunks are evicted beyond it.

    Returns:
        A lazy DataArray with the same values and coordinates.
    """
    return ChunkCache(max_bytes).wrap(data_array)
