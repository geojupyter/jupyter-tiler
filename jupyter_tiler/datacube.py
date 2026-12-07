"""Build lazy Xarray datacubes from STAC catalogs and reduce them for tiling.

These helpers produce **lazy** (Dask-backed) ``DataArray`` objects: nothing is
read from the STAC assets until pixel values are requested, e.g. by the TiTiler
server when a map asks for a tile. They are meant to be chained, then handed to
:func:`jupyter_tiler.titiler.add_data_array`:

.. code-block:: python

    from jupyter_tiler.datacube import (
        cache_chunks,
        search_stac_items,
        select_at_max,
        stack_stac_items,
    )
    from jupyter_tiler.titiler import add_data_array

    bbox = (-2.95, 47.50, -2.65, 47.68)
    items = search_stac_items(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime="2024-01-01/2024-12-31",
    )
    cube = stack_stac_items(items, bbox=bbox, assets=["B02", "B03", "B04", "B08"])

    # Greenest pixel composite: RGB at the date of maximum NDVI
    red, nir = cube.sel(band="B04"), cube.sel(band="B08")
    ndvi = (nir - red) / (nir + red)
    composite = select_at_max(cube.sel(band=["B04", "B03", "B02"]), ndvi)

    url = await add_data_array(cache_chunks(composite), colormap_range=(0, 3000))
"""

from collections import OrderedDict
from collections.abc import Sequence
from threading import Lock
from typing import TYPE_CHECKING, Any

import dask
import dask.array as da
import numpy as np
import pystac
import rioxarray  # noqa: F401  (registers the ``.rio`` accessor)
import stackstac
import xarray as xr
from dask.highlevelgraph import HighLevelGraph
from pystac_client import ItemSearch
from rasterio.enums import Resampling

from jupyter_tiler._stac import (
    GDAL_ENV,
    is_planetary_computer,
    make_stac_api_io,
    sign_planetary_computer_items,
)

if TYPE_CHECKING:
    from dask.typing import Key


def _with_crs_of(result: xr.DataArray, source: xr.DataArray) -> xr.DataArray:
    """Re-attach ``source``'s CRS, which some xarray operations drop."""
    if source.rio.crs is None:
        return result
    with_crs: xr.DataArray = result.rio.write_crs(source.rio.crs)
    return with_crs


def search_stac_items(  # noqa: PLR0913
    stac_url: str,
    *,
    collections: Sequence[str],
    bbox: tuple[float, float, float, float],
    datetime: str | None = None,
    query: dict[str, Any] | None = None,
    max_items: int | None = None,
    **search_kwargs: Any,  # noqa: ANN401
) -> list[pystac.Item]:
    """Search a STAC API for the items intersecting an area of interest.

    Asset URLs of items from Microsoft Planetary Computer are SAS-signed, so they
    can be read directly.

    Args:
        stac_url: Root STAC API URL.
        collections: STAC collection IDs to search.
        bbox: Area of interest as ``(west, south, east, north)`` in EPSG:4326.
        datetime: Optional datetime or interval, e.g. ``"2024-01-01/2024-12-31"``.
        query: Optional STAC query extension filter, e.g.
            ``{"eo:cloud_cover": {"lt": 30}}``.
        max_items: Optional maximum number of items to return.
        search_kwargs: Extra parameters passed to ``pystac_client.ItemSearch``.

    Returns:
        The matching STAC items.
    """
    search = ItemSearch(
        f"{stac_url.rstrip('/')}/search",
        stac_io=make_stac_api_io(),
        collections=list(collections),
        bbox=bbox,
        datetime=datetime,
        query=query,
        max_items=max_items,
        **search_kwargs,
    )
    items = list(search.items())
    if is_planetary_computer(stac_url):
        items = sign_planetary_computer_items(items)
    return items


def stack_stac_items(  # noqa: PLR0913
    items: Sequence[pystac.Item],
    *,
    bbox: tuple[float, float, float, float],
    assets: Sequence[str],
    resolution: float = 30.0,
    epsg: int = 3857,
    chunksize: int = 512,
    resampling: Resampling = Resampling.nearest,
) -> xr.DataArray:
    """Stack STAC items into a lazy ``(time, band, y, x)`` datacube.

    The cube is clipped to ``bbox`` and gridded in ``epsg`` at ``resolution``.
    Defaulting to Web Mercator (EPSG:3857) means map tiles never need to be
    reprojected across CRSs, only resampled. Raw digital numbers are kept
    (no scale/offset applied), as ``float32`` with ``NaN`` for nodata.

    Args:
        items: STAC items, e.g. from :func:`search_stac_items`.
        bbox: Area of interest as ``(west, south, east, north)`` in EPSG:4326.
        assets: STAC asset names to stack; they become the ``band`` coordinate.
        resolution: Output pixel size in units of ``epsg``. In Web Mercator, a
            unit is smaller than a metre on the ground by ``cos(latitude)``:
            30 units are about 20 m at 47°N.
        epsg: EPSG code of the output grid.
        chunksize: Spatial (y, x) Dask chunk size in pixels. Each chunk spans the
            whole time axis, which makes temporal reductions chunk-local.
        resampling: Resampling used when warping assets onto the output grid.

    Returns:
        A lazy DataArray with a CRS, ready for ``rioxarray`` and TiTiler.
    """
    if not items:
        raise ValueError("No STAC items to stack.")

    cube = stackstac.stack(
        [item.to_dict(transform_hrefs=False) for item in items],
        assets=list(assets),
        epsg=epsg,
        bounds_latlon=bbox,
        resolution=resolution,
        chunksize=(-1, 1, chunksize, chunksize),
        resampling=resampling,
        dtype="float32",
        fill_value=np.float32(np.nan),
        rescale=False,
        gdal_env=GDAL_ENV,
    )
    with_crs: xr.DataArray = cube.rio.write_crs(f"EPSG:{epsg}").rio.write_nodata(np.nan)
    return with_crs


def _take_along_last_axis(data: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Pick ``data[..., index]`` element-wise: ``data`` is ``(..., dim)``.

    ``index`` may lack leading (e.g. ``band``) axes: it is broadcast over them.
    """
    index = index[..., np.newaxis]
    index = index.reshape((1,) * (data.ndim - index.ndim) + index.shape)
    return np.take_along_axis(data, index, axis=-1)[..., 0]


def select_at_max(
    data: xr.DataArray,
    score: xr.DataArray,
    *,
    dim: str = "time",
) -> xr.DataArray:
    """Reduce ``dim`` by keeping, element-wise, the values where ``score`` is maximal.

    For each element (e.g. each pixel), find the position along ``dim`` where
    ``score`` is highest (an ``argmax``), and take the values of ``data`` at that
    position. ``data`` may have extra dimensions (e.g. ``band``): they are all
    taken at the same position. This is the "quality mosaic" pattern of Google
    Earth Engine (``ImageCollection.qualityMosaic``), e.g. a greenest pixel
    composite selects the RGB bands at the date of maximum NDVI.

    The result is lazy if the inputs are: the reduction is computed chunk by
    chunk, each chunk spanning the whole ``dim`` axis.

    Args:
        data: The values to select from, with a ``dim`` dimension.
        score: The score to maximize, with a ``dim`` dimension and dimensions
            broadcastable against ``data``. ``NaN`` scores are ignored.
        dim: The dimension to reduce.

    Returns:
        ``data`` without the ``dim`` dimension, and with its CRS if it has one.
        Elements where ``score`` is ``NaN`` all along ``dim`` are ``NaN``.

    Example:
        Greenest pixel composite of a ``(time, band, y, x)`` cube:

        .. code-block:: python

            red, nir = cube.sel(band="red"), cube.sel(band="nir")
            ndvi = (nir - red) / (nir + red)
            composite = select_at_max(
                cube.sel(band=["red", "green", "blue"]), ndvi, dim="time"
            )
    """
    if data.chunks is not None:
        data = data.chunk({dim: -1})
    if score.chunks is not None:
        score = score.chunk({dim: -1})

    score = score.where(np.isfinite(score))
    has_valid_score = score.notnull().any(dim)
    index = score.fillna(-np.inf).argmax(dim)

    selected = xr.apply_ufunc(
        _take_along_last_axis,
        data,
        index,
        input_core_dims=[[dim], []],
        dask="parallelized",
        output_dtypes=[data.dtype],
    )
    selected = selected.where(has_valid_score)
    selected = selected.transpose(*(d for d in data.dims if d != dim), ...)
    selected.name = data.name
    with_nodata: xr.DataArray = _with_crs_of(selected, data).rio.write_nodata(np.nan)
    return with_nodata


class _ChunkCache:
    """Compute each chunk of a Dask array at most once, on demand, LRU-bounded."""

    def __init__(self, array: da.Array, max_bytes: int) -> None:
        self._array = array
        self._max_bytes = max_bytes
        self._chunks: OrderedDict[tuple[int, ...], np.ndarray] = OrderedDict()
        self._nbytes = 0
        self._lock = Lock()
        self._chunk_locks: dict[tuple[int, ...], Lock] = {}

    def _chunk_lock(self, block_id: tuple[int, ...]) -> Lock:
        with self._lock:
            return self._chunk_locks.setdefault(block_id, Lock())

    def _get_cached(self, block_id: tuple[int, ...]) -> np.ndarray | None:
        with self._lock:
            chunk = self._chunks.get(block_id)
            if chunk is not None:
                self._chunks.move_to_end(block_id)
            return chunk

    def get(self, block_id: tuple[int, ...]) -> np.ndarray:
        chunk = self._get_cached(block_id)
        if chunk is not None:
            return chunk

        # One lock per chunk: concurrent tile requests needing the same chunk
        # wait for a single computation instead of each running their own.
        with self._chunk_lock(block_id):
            chunk = self._get_cached(block_id)
            if chunk is not None:
                return chunk
            with dask.config.set(scheduler="threads"):
                chunk = np.asarray(self._array.blocks[block_id].compute())
            with self._lock:
                self._chunks[block_id] = chunk
                self._nbytes += chunk.nbytes
                while self._nbytes > self._max_bytes and len(self._chunks) > 1:
                    _, evicted = self._chunks.popitem(last=False)
                    self._nbytes -= evicted.nbytes
            return chunk


def cache_chunks(data_array: xr.DataArray, *, max_bytes: int = 2**30) -> xr.DataArray:
    """Keep computed chunks of a lazy DataArray in memory, computing them on demand.

    Expensive reductions (like :func:`select_at_max` over a long time series) are
    recomputed from the source assets every time a tile needs them, and
    neighbouring tiles or tiles at other zoom levels usually need the same
    chunks. The returned
    DataArray is still lazy, but each chunk is computed at most once, on first
    access, then served from memory. Concurrent requests for a chunk wait for a
    single computation.

    Chunks are computed with Dask's threaded scheduler, and the cache lives in
    the current process.

    Args:
        data_array: A Dask-backed DataArray. Non-Dask arrays are returned as is.
        max_bytes: Memory budget for cached chunks. The least recently used
            chunks are evicted beyond it.

    Returns:
        A lazy DataArray with the same values, coordinates and chunks.
    """
    array = data_array.data
    if not isinstance(array, da.Array):
        return data_array

    cache = _ChunkCache(array, max_bytes)
    name = f"cached-{array.name}"
    layer: dict[Key, Any] = {
        (name, *block_id): (cache.get, block_id)
        for block_id in np.ndindex(*array.numblocks)
    }
    graph = HighLevelGraph.from_collections(name, layer, dependencies=[])
    cached = da.Array(  # type: ignore[no-untyped-call]
        graph, name, chunks=array.chunks, dtype=array.dtype
    )
    return data_array.copy(data=cached)
