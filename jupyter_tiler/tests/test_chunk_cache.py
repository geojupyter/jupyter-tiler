from typing import Any

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr

from jupyter_tiler._chunk_cache import ChunkCache, cache_chunks
from jupyter_tiler.titiler import _get_server, add_data_array, set_chunk_cache_size


def _recording_array(
    calls: list[tuple[int, ...]],
    chunks: tuple[tuple[int, ...], ...],
    dtype: str = "float32",
) -> da.Array:
    """A Dask array whose chunks record their block id when computed."""

    def make_chunk(block_id: tuple[int, ...] | None = None) -> np.ndarray:
        assert block_id is not None
        calls.append(tuple(block_id))
        shape = tuple(c[i] for c, i in zip(chunks, block_id, strict=True))
        return np.full(shape, sum(block_id), dtype=dtype)

    return da.map_blocks(  # type: ignore[no-untyped-call,no-any-return]
        make_chunk, chunks=chunks, dtype=dtype
    )


def test_cache_chunks_computes_each_chunk_once() -> None:
    calls: list[tuple[int, ...]] = []
    lazy = _recording_array(calls, ((2, 2), (2, 2)))
    array = xr.DataArray(lazy, dims=["y", "x"], coords={"y": np.arange(4)})
    expected = array.values
    calls.clear()

    cached = cache_chunks(array)

    assert calls == []
    assert cached.dims == array.dims
    assert cached["y"].values.tolist() == [0, 1, 2, 3]
    np.testing.assert_array_equal(cached.values, expected)
    assert sorted(calls) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    calls.clear()

    cached.values  # noqa: B018
    np.testing.assert_array_equal(cached.isel(x=slice(1, 3)).values, expected[:, 1:3])
    np.testing.assert_array_equal(cached.isel(y=3).values, expected[3])
    assert calls == []


def test_cache_chunks_only_computes_the_chunks_it_needs() -> None:
    calls: list[tuple[int, ...]] = []
    cached = cache_chunks(
        xr.DataArray(_recording_array(calls, ((2, 2), (2, 2))), dims=["y", "x"])
    )

    cached.isel(y=slice(0, 2), x=slice(2, 4)).values  # noqa: B018

    assert calls == [(0, 1)]


def test_cache_chunks_evicts_least_recently_used() -> None:
    calls: list[tuple[int, ...]] = []
    lazy = _recording_array(calls, ((4, 4),), dtype="uint8")
    cached = cache_chunks(xr.DataArray(lazy, dims=["x"]), max_bytes=4)

    cached.isel(x=slice(0, 4)).values  # noqa: B018
    cached.isel(x=slice(4, 8)).values  # evicts the first chunk  # noqa: B018
    cached.isel(x=slice(0, 4)).values  # noqa: B018

    assert calls == [(0,), (1,), (0,)]


def test_cache_budget_is_shared_between_arrays() -> None:
    cache = ChunkCache(max_bytes=4)
    first_calls: list[tuple[int, ...]] = []
    second_calls: list[tuple[int, ...]] = []
    first = cache.wrap(
        xr.DataArray(_recording_array(first_calls, ((4,),), "uint8"), dims=["x"])
    )
    second = cache.wrap(
        xr.DataArray(_recording_array(second_calls, ((4,),), "uint8"), dims=["x"])
    )

    first.values  # noqa: B018
    second.values  # evicts the chunk of the first array  # noqa: B018
    first.values  # noqa: B018

    assert first_calls == [(0,), (0,)]
    assert second_calls == [(0,)]
    assert cache.nbytes == 4


def test_cache_computes_chunks_with_the_active_scheduler() -> None:
    used: list[int] = []

    def scheduler(dsk: Any, keys: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        used.append(1)
        return dask.get(dsk, keys, **kwargs)  # type: ignore[attr-defined]

    cached = cache_chunks(xr.DataArray(da.zeros(4, chunks=2), dims=["x"]))

    with dask.config.set(scheduler=scheduler):
        cached.values  # noqa: B018

    assert len(used) == 2  # one computation per chunk


def test_cache_chunks_passes_numpy_through() -> None:
    array = xr.DataArray(np.zeros(3), dims=["x"])

    assert cache_chunks(array) is array


@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.usefixtures("clean_titiler_api")
@pytest.mark.asyncio
async def test_add_data_array_caches_dask_arrays(
    cache: bool,  # noqa: FBT001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    added: list[xr.DataArray] = []
    monkeypatch.setattr(
        _get_server(),
        "_add_data_array_route",
        lambda *, data_array, **_: added.append(data_array),
    )
    array = xr.DataArray(da.zeros((4, 4), chunks=2), dims=["y", "x"])

    await add_data_array(array, cache=cache)

    # Cached arrays are served from the cache, not from Dask
    assert isinstance(added[0].data, da.Array) is not cache
    np.testing.assert_array_equal(added[0].values, array.values)


def test_lowering_max_bytes_evicts_right_away() -> None:
    cache = ChunkCache(max_bytes=8)
    calls: list[tuple[int, ...]] = []
    cached = cache.wrap(
        xr.DataArray(_recording_array(calls, ((4, 4),), "uint8"), dims=["x"])
    )
    cached.isel(x=slice(0, 4)).values  # noqa: B018
    cached.isel(x=slice(4, 8)).values  # noqa: B018
    assert cache.nbytes == 8

    cache.max_bytes = 4

    assert cache.nbytes == 4
    cached.isel(x=slice(4, 8)).values  # still cached  # noqa: B018
    assert calls == [(0,), (1,)]


def test_max_bytes_must_not_be_negative() -> None:
    with pytest.raises(ValueError, match="max_bytes"):
        ChunkCache(max_bytes=-1)
    with pytest.raises(ValueError, match="max_bytes"):
        ChunkCache().max_bytes = -1


@pytest.mark.usefixtures("clean_titiler_api")
@pytest.mark.asyncio
async def test_set_chunk_cache_size() -> None:
    set_chunk_cache_size(1234)

    assert _get_server().chunk_cache.max_bytes == 1234
