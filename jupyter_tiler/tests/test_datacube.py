import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import dask.array as da
import httpx
import morecantile
import numpy as np
import pystac
import pytest
import rasterio
import xarray as xr
from PIL import Image
from rasterio.transform import from_origin

from jupyter_tiler import _stac as stac_module
from jupyter_tiler import datacube
from jupyter_tiler.datacube import (
    cache_chunks,
    search_stac_items,
    select_at_max,
    stack_stac_items,
)
from jupyter_tiler.titiler import add_data_array
from jupyter_tiler.titiler._server import _is_rgb


def _cube(values: dict[str, list[float]]) -> xr.DataArray:
    """A (time, band, y, x) cube with one constant value per band and date."""
    bands = list(values)
    n_times = len(next(iter(values.values())))
    data = np.empty((n_times, len(bands), 2, 2), dtype="float32")
    for b, band in enumerate(bands):
        for t in range(n_times):
            data[t, b] = values[band][t]
    cube = xr.DataArray(
        data,
        dims=["time", "band", "y", "x"],
        coords={
            "time": np.arange(n_times),
            "band": bands,
            "y": [1.0, 0.0],
            "x": [0.0, 1.0],
        },
    )
    with_crs: xr.DataArray = cube.rio.write_crs("EPSG:3857")
    return with_crs


def test_select_at_max_takes_all_bands_at_max_score() -> None:
    cube = _cube({"a": [1, 2, 3], "b": [10, 20, 30]})
    score = xr.DataArray([0.1, 0.9, 0.5], dims=["time"])

    selected = select_at_max(cube, score)

    assert selected.dims == ("band", "y", "x")
    assert selected["band"].values.tolist() == ["a", "b"]
    np.testing.assert_array_equal(selected.sel(band="a"), 2)
    np.testing.assert_array_equal(selected.sel(band="b"), 20)
    assert selected.rio.crs == "EPSG:3857"


def test_select_at_max_is_lazy_and_element_wise() -> None:
    cube = _cube({"a": [1, 2], "b": [10, 20]})
    # Score per pixel: (0, 0) peaks at t=0, (0, 1) at t=1, (1, 1) is never valid
    score = xr.DataArray(
        [[[0.9, 0.1], [0.5, np.nan]], [[0.1, 0.8], [0.6, np.nan]]],
        dims=["time", "y", "x"],
    )
    chunks = {"time": 1, "y": 1, "x": 1}

    selected = select_at_max(
        cube.chunk({**chunks, "band": 1}), score.chunk(chunks), dim="time"
    )

    assert isinstance(selected.data, da.Array)
    values = selected.sel(band="b").compute().values
    assert values[0, 0] == 10
    assert values[0, 1] == 20
    assert values[1, 0] == 20
    assert np.isnan(values[1, 1])


def test_select_at_max_ignores_nan_and_infinite_scores() -> None:
    cube = _cube({"a": [1, 2, 3]})
    score = xr.DataArray([0.5, np.inf, np.nan], dims=["time"])

    selected = select_at_max(cube, score)

    np.testing.assert_array_equal(selected.sel(band="a"), 1)


def test_select_at_max_along_another_dim() -> None:
    data = xr.DataArray([[1, 2], [3, 4]], dims=["member", "x"])
    score = xr.DataArray([[0, 1], [1, 0]], dims=["member", "x"])

    selected = select_at_max(data, score, dim="member")

    assert selected.values.tolist() == [3, 2]


def test_cache_chunks_computes_each_chunk_once() -> None:
    calls: list[tuple[int, ...]] = []

    def make_chunk(block_id: tuple[int, ...] | None = None) -> np.ndarray:
        assert block_id is not None
        calls.append(tuple(block_id))
        return np.full((2, 2), sum(block_id), dtype="float32")

    lazy = da.map_blocks(  # type: ignore[no-untyped-call]
        make_chunk, chunks=((2, 2), (2, 2)), dtype="float32"
    )
    array = xr.DataArray(lazy, dims=["y", "x"], coords={"y": np.arange(4)})

    cached = cache_chunks(array)

    assert isinstance(cached.data, da.Array)
    assert cached.chunks == array.chunks
    assert cached["y"].values.tolist() == [0, 1, 2, 3]
    np.testing.assert_array_equal(cached.values, array.values)
    calls.clear()

    cached.values  # noqa: B018
    cached.isel(x=slice(0, 1)).values  # noqa: B018
    assert calls == []


def test_cache_chunks_evicts_least_recently_used() -> None:
    calls: list[tuple[int, ...]] = []

    def make_chunk(block_id: tuple[int, ...] | None = None) -> np.ndarray:
        assert block_id is not None
        calls.append(tuple(block_id))
        return np.zeros(4, dtype="uint8")

    lazy = da.map_blocks(  # type: ignore[no-untyped-call]
        make_chunk, chunks=((4, 4),), dtype="uint8"
    )
    cached = cache_chunks(xr.DataArray(lazy, dims=["x"]), max_bytes=4)

    cached.isel(x=slice(0, 4)).values  # noqa: B018
    cached.isel(x=slice(4, 8)).values  # evicts the first chunk  # noqa: B018
    cached.isel(x=slice(0, 4)).values  # noqa: B018

    assert calls == [(0,), (1,), (0,)]


def test_cache_chunks_passes_numpy_through() -> None:
    array = xr.DataArray(np.zeros(3), dims=["x"])

    assert cache_chunks(array) is array


def test_is_rgb() -> None:
    def make(n_bands: int) -> xr.DataArray:
        return xr.DataArray(np.zeros((n_bands, 2, 2)), dims=["band", "y", "x"])

    assert _is_rgb(make(3))
    assert _is_rgb(make(4))
    assert not _is_rgb(make(1))
    assert not _is_rgb(xr.DataArray(np.zeros((2, 2)), dims=["y", "x"]))
    assert not _is_rgb(xr.DataArray(np.zeros((3, 2)), dims=["a", "b"]))


def _item(item_id: str) -> pystac.Item:
    return pystac.Item(
        id=item_id,
        geometry={"type": "Point", "coordinates": [0, 0]},
        bbox=[0, 0, 1, 1],
        datetime=datetime(2024, 6, 15, tzinfo=UTC),
        properties={},
    )


def test_search_stac_items_signs_planetary_computer_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    searches: list[dict[str, Any]] = []
    blob_href = "https://sentinel2l2a01.blob.core.windows.net/sentinel2-l2/x/B04.tif"

    class FakeItemSearch:
        def __init__(self, url: str, **params: Any) -> None:  # noqa: ANN401
            searches.append({"url": url, **params})

        def items(self) -> list[pystac.Item]:
            item = _item("item-0")
            item.add_asset("B04", pystac.Asset(href=blob_href))
            return [item]

    monkeypatch.setattr(datacube, "ItemSearch", FakeItemSearch)
    monkeypatch.setattr(stac_module, "pc_sas_token", lambda *_args: "sig=fake")

    items = search_stac_items(
        "https://planetarycomputer.microsoft.com/api/stac/v1/",
        collections=["sentinel-2-l2a"],
        bbox=(-3.0, 47.0, -2.0, 48.0),
        datetime="2024",
        query={"eo:cloud_cover": {"lt": 30}},
    )

    assert searches[0]["url"] == (
        "https://planetarycomputer.microsoft.com/api/stac/v1/search"
    )
    assert searches[0]["collections"] == ["sentinel-2-l2a"]
    assert searches[0]["query"] == {"eo:cloud_cover": {"lt": 30}}
    assert items[0].assets["B04"].href == f"{blob_href}?sig=fake"


def test_stack_stac_items_rejects_empty_items() -> None:
    with pytest.raises(ValueError, match="No STAC items"):
        stack_stac_items([], bbox=(0, 0, 1, 1), assets=["B04"])


# Extent of the fake STAC items: lon [-3.0, -2.5], lat [47.2, 47.7]
_ITEM_BOUNDS = (-3.0, 47.2, -2.5, 47.7)
_RASTER_SIZE = 50

# Values per date. Date 1 has the highest NDVI: (1100 - 100) / (1100 + 100).
_BANDS: dict[str, list[int]] = {
    "red": [500, 100, 300],
    "green": [1000, 900, 2000],
    "blue": [1000, 600, 2000],
    "nir": [1000, 1100, 600],
}


def _make_local_items(tmp_path: Path) -> list[pystac.Item]:
    """Constant-valued local COGs, one per band and date."""
    west, south, east, north = _ITEM_BOUNDS
    res = (east - west) / _RASTER_SIZE
    transform = from_origin(west, north, res, res)
    items = []
    for t in range(3):
        item = pystac.Item(
            id=f"item-{t}",
            collection="test",
            geometry={
                "type": "Polygon",
                "coordinates": [
                    [
                        [west, south],
                        [east, south],
                        [east, north],
                        [west, north],
                        [west, south],
                    ]
                ],
            },
            bbox=[west, south, east, north],
            datetime=datetime(2024, 4 + t, 1, tzinfo=UTC),
            properties={},
        )
        for band, values in _BANDS.items():
            tif = tmp_path / f"item-{t}-{band}.tif"
            with rasterio.open(
                tif,
                "w",
                driver="GTiff",
                width=_RASTER_SIZE,
                height=_RASTER_SIZE,
                count=1,
                dtype="uint16",
                crs="EPSG:4326",
                transform=transform,
                nodata=0,
            ) as ds:
                ds.write(np.full((_RASTER_SIZE, _RASTER_SIZE), values[t], "uint16"), 1)
            item.add_asset(
                band,
                pystac.Asset(
                    href=str(tif),
                    extra_fields={
                        "proj:epsg": 4326,
                        "proj:shape": [_RASTER_SIZE, _RASTER_SIZE],
                        "proj:transform": [res, 0, west, 0, -res, north],
                    },
                ),
            )
        items.append(item)
    return items


def test_stack_stac_items_builds_lazy_cube_with_crs(tmp_path: Path) -> None:
    cube = stack_stac_items(
        _make_local_items(tmp_path),
        bbox=(-2.8, 47.4, -2.7, 47.5),
        assets=["red", "nir"],
        resolution=500,
    )

    assert cube.dims == ("time", "band", "y", "x")
    assert cube["band"].values.tolist() == ["red", "nir"]
    assert isinstance(cube.data, da.Array)
    assert cube.dtype == np.float32
    assert cube.rio.crs == "EPSG:3857"
    red = cube.sel(band="red").isel(y=0, x=0).values
    assert red.tolist() == [500, 100, 300]


@pytest.mark.usefixtures("clean_titiler_api")
@pytest.mark.asyncio
async def test_quality_mosaic_from_stac_serves_rgb_tiles(tmp_path: Path) -> None:
    """STAC items -> lazy cube -> max-NDVI selection -> RGB map tiles."""
    cube = stack_stac_items(
        _make_local_items(tmp_path),
        bbox=(-2.8, 47.4, -2.7, 47.5),
        assets=list(_BANDS),
        resolution=50,
    )
    red, nir = cube.sel(band="red"), cube.sel(band="nir")
    composite = select_at_max(cube.sel(band=["red", "green", "blue"]), nir - red)

    url = await add_data_array(cache_chunks(composite), colormap_range=(0, 3000))

    assert "colormap_name" not in url
    base_url = f"http://localhost:{url.removeprefix('/proxy/')}"
    tile = morecantile.tms.get("WebMercatorQuad").tile(-2.75, 47.45, 12)
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            base_url.format(z=tile.z, x=tile.x, y=tile.y), timeout=60
        )

    assert resp.status_code == 200, resp.text[:300]
    with Image.open(io.BytesIO(resp.content)) as img:
        rgba = np.asarray(img.convert("RGBA"))
    center = rgba[128, 128]
    # Date 1: R=100, G=900, B=600, rescaled from 0-3000 to 0-255
    np.testing.assert_allclose(center[:3], [8.5, 76.5, 51], atol=1.5)
    assert center[3] == 255
