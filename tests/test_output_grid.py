"""One pixel grid for every provider (Issue #17, "standardise reprojection across providers").

`output_grid(bbox)` fixes CRS, transform, dimensions and dtype from the AOI bbox alone. These
tests build the same synthetic scene three ways — as a Planetary Computer COG (raw DN, with
the +1000 baseline offset), as an Earth Search COG (offset already applied) and as a CDSE
Process API response — and check all three come back on the same grid, georeferenced
correctly, with the same values. No network: COGs are local GeoTIFFs in a temp dir, the CDSE
HTTP call is mocked. (They need a working PROJ database, like the other rasterio tests.)
"""

from __future__ import annotations

import functools
import io
from datetime import date
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import transform, transform_bounds

from pipeline.cdse_source import CdseSource
from pipeline.earth_search_source import EarthSearchSource
from pipeline.lakes import LAKES
from pipeline.stac_source import (
    BAND_DTYPE,
    PlanetaryComputerSource,
    SceneRef,
    output_grid,
    remove_dn_offset,
    sentinel2_dn_offset,
)

BBOX = (74.6, 36.39, 74.62, 36.41)
BANDS = ["B03", "B08", "SCL"]


# --- the grid itself ---------------------------------------------------------------------


def test_output_grid_is_a_pure_function_of_the_bbox_in_wgs84_at_about_ten_metres():
    grid = output_grid(BBOX)

    assert grid.crs == "EPSG:4326"
    assert grid.shape == (223, 179)  # 0.02 deg lat = 2226 m / 10; 0.02 deg lon at 36.4N = 1793 m / 10
    assert (grid.width, grid.height) == (179, 223)
    assert grid.transform == from_bounds(*BBOX, 179, 223)
    assert output_grid(BBOX) == grid


def test_every_lake_gets_a_grid_whose_pixels_are_about_ten_metres():
    for slug, lake in LAKES.items():
        grid = output_grid(lake.bbox())
        west, south, east, north = lake.bbox()
        mid_lat = np.radians((south + north) / 2)
        pixel_w_m = (east - west) / grid.width * 111_320 * np.cos(mid_lat)
        pixel_h_m = (north - south) / grid.height * 111_320
        assert 9.5 < pixel_w_m < 10.5 and 9.5 < pixel_h_m < 10.5, slug


# --- a synthetic scene, three ways ---------------------------------------------------------


# True reflectance x 10000 as a smooth function of UTM position, so any mis-registration of
# the output grid shows up as a value error of several DN per pixel of shift.
@functools.cache
def _utm() -> CRS:
    # Built on first use, not at import: a PROJ database problem should fail these tests,
    # not abort collection of the whole suite.
    return CRS.from_epsg(32643)


@functools.cache
def _frame() -> tuple[float, float, float, float]:
    """(e0, n0, e1, n1): UTM origin (north-west corner) and far corner of the synthetic scene."""
    west, south, east, north = transform_bounds("EPSG:4326", _utm(), *BBOX)
    e0 = np.floor((west - 500) / 20) * 20  # 20 m aligned, so the 10 m and 20 m grids share an origin
    n0 = np.ceil((north + 500) / 20) * 20
    return e0, n0, east + 500, south - 500


def _true_b03(e, n):
    e0, n0, _, _ = _frame()
    return 2000 + 2 * (e - e0) / 10 + 3 * (n0 - n) / 10


def _true_b08(e, n):
    return _true_b03(e, n) + 300


def _true_scl(e, n):
    e0, n0, _, _ = _frame()
    return (np.floor((e - e0) / 20) + np.floor((n0 - n) / 20)) % 12


def _write_cog(path, array, res_m):
    e0, n0, _, _ = _frame()
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=array.dtype,
        crs=_utm(),
        transform=from_origin(e0, n0, res_m, res_m),
    ) as dst:
        dst.write(array, 1)
    return str(path)


def _synthetic_hrefs(tmp_path, offset_dn: int) -> dict[str, str]:
    """Local GeoTIFFs of the synthetic scene: B03/B08 at 10 m, SCL at 20 m (as in Sentinel-2),
    reflectance DN = truth + offset_dn."""
    e0, n0, e1, n1 = _frame()
    cols10 = int(np.ceil((e1 - e0) / 10))
    rows10 = int(np.ceil((n0 - n1) / 10))
    c, r = np.meshgrid(np.arange(cols10), np.arange(rows10))
    e, n = e0 + (c + 0.5) * 10, n0 - (r + 0.5) * 10
    cols20, rows20 = cols10 // 2 + 1, rows10 // 2 + 1
    c2, r2 = np.meshgrid(np.arange(cols20), np.arange(rows20))
    e2, n2 = e0 + (c2 + 0.5) * 20, n0 - (r2 + 0.5) * 20
    return {
        "B03": _write_cog(tmp_path / "b03.tif", (_true_b03(e, n) + offset_dn).astype(np.uint16), 10),
        "B08": _write_cog(tmp_path / "b08.tif", (_true_b08(e, n) + offset_dn).astype(np.uint16), 10),
        "SCL": _write_cog(tmp_path / "scl.tif", _true_scl(e2, n2).astype(np.uint8), 20),
    }


def _hrefs(tmp_path, name, offset_dn):
    folder = tmp_path / name
    folder.mkdir()
    return _synthetic_hrefs(folder, offset_dn)


def _grid_pixel_centres_in_utm():
    grid = output_grid(BBOX)
    cols, rows = np.meshgrid(np.arange(grid.width), np.arange(grid.height))
    lon, lat = grid.transform * (cols + 0.5, rows + 0.5)
    e, n = transform("EPSG:4326", _utm(), lon.ravel().tolist(), lat.ravel().tolist())
    return np.array(e).reshape(grid.shape), np.array(n).reshape(grid.shape)


def _cdse_response(request: dict) -> bytes:
    """What the Process API returns for `request`: the requested bbox at the requested size,
    in EPSG:4326, UINT16, true reflectance x 10000 (no baseline offset)."""
    width, height = request["output"]["width"], request["output"]["height"]
    west, south, east, north = request["input"]["bounds"]["bbox"]
    grid_transform = from_bounds(west, south, east, north, width, height)
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    lon, lat = grid_transform * (cols + 0.5, rows + 0.5)
    e, n = transform("EPSG:4326", _utm(), lon.ravel().tolist(), lat.ravel().tolist())
    e, n = np.array(e).reshape(height, width), np.array(n).reshape(height, width)
    layers = [_true_b03(e, n), _true_b08(e, n), _true_scl(e, n)]
    buf = io.BytesIO()
    with rasterio.open(
        buf, "w", driver="GTiff", height=height, width=width, count=3, dtype="uint16",
        crs="EPSG:4326", transform=grid_transform,
    ) as dst:  # fmt: skip
        for i, layer in enumerate(layers, start=1):
            dst.write(layer.astype(np.uint16), i)
    return buf.getvalue()


@pytest.fixture
def cdse_bands():
    with patch("pipeline.cdse_source.Client.open"):
        source = CdseSource(client_id="id", client_secret="secret")
    source._access_token = lambda: "token"
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["request"] = json
        return MagicMock(status_code=200, content=_cdse_response(json))

    scene = SceneRef("cdse-scene", date(2026, 7, 20), 5.0, {}, provider="cdse")
    with patch("pipeline.cdse_source.requests.post", side_effect=fake_post):
        bands = source.read_bands(scene, BANDS, BBOX)
    return bands, captured["request"]


def _cog_source(cls, hrefs, dn_offset):
    source = object.__new__(cls)  # skip __init__, which opens a real STAC client
    scene = SceneRef("cog-scene", date(2026, 7, 20), 5.0, hrefs, dn_offset=dn_offset)
    return source.read_bands(scene, BANDS, BBOX)


def test_cdse_requests_exactly_the_shared_grid(cdse_bands):
    bands, request = cdse_bands
    grid = output_grid(BBOX)

    assert request["input"]["bounds"]["bbox"] == list(BBOX)
    assert (request["output"]["width"], request["output"]["height"]) == (grid.width, grid.height)
    assert all(arr.shape == grid.shape and arr.dtype == BAND_DTYPE for arr in bands.values())


@pytest.mark.parametrize("slug", list(LAKES))
def test_cdse_request_size_matches_the_shared_grid_for_every_lake(slug):
    lake_bbox = LAKES[slug].bbox()
    with patch("pipeline.cdse_source.Client.open"):
        source = CdseSource(client_id="id", client_secret="secret")
    source._access_token = lambda: "token"
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.update(json["output"])
        return MagicMock(status_code=200, content=_cdse_response(json))

    scene = SceneRef("s", date(2026, 7, 20), 5.0, {})
    with patch("pipeline.cdse_source.requests.post", side_effect=fake_post):
        source.read_bands(scene, BANDS, lake_bbox)

    grid = output_grid(lake_bbox)
    assert (seen["width"], seen["height"]) == (grid.width, grid.height)


@pytest.mark.parametrize(
    ("cls", "dn_offset"),
    [(PlanetaryComputerSource, 1000), (EarthSearchSource, 0)],
    ids=["planetary-computer-raw-dn", "earth-search-offset-applied"],
)
def test_cog_sources_return_the_shared_grid_with_correct_georeferencing(tmp_path, cls, dn_offset):
    grid = output_grid(BBOX)
    e, n = _grid_pixel_centres_in_utm()

    bands = _cog_source(cls, _synthetic_hrefs(tmp_path, offset_dn=dn_offset), dn_offset)

    assert {k: (v.shape, v.dtype) for k, v in bands.items()} == {k: (grid.shape, BAND_DTYPE) for k in BANDS}
    # Nearest-neighbour sampling is off by at most one source pixel, i.e. a few DN here; a
    # half-pixel registration error of the output grid would be the same order, so also check
    # the gradient direction is right by comparing against the truth at each pixel centre.
    assert np.abs(bands["B03"].astype(float) - _true_b03(e, n)).max() <= 6
    assert np.abs(bands["B08"].astype(float) - _true_b08(e, n)).max() <= 6
    assert (bands["SCL"] == _true_scl(e, n)).mean() > 0.97  # blocky classes: only block edges can differ


def test_all_three_providers_return_the_same_pixels_for_the_same_scene(tmp_path, cdse_bands):
    cdse, _ = cdse_bands
    pc = _cog_source(PlanetaryComputerSource, _hrefs(tmp_path, "pc", 1000), 1000)
    es = _cog_source(EarthSearchSource, _hrefs(tmp_path, "es", 0), 0)

    # Same grid, dtype and (offset-free) value scale. Planetary Computer and Earth Search read
    # the identical grid, so they match exactly; CDSE samples the truth directly rather than
    # resampling a raster, hence a few DN of tolerance.
    for band in ("B03", "B08"):
        assert np.array_equal(pc[band], es[band]), band
        assert np.abs(cdse[band].astype(float) - es[band].astype(float)).max() <= 6, band
    assert np.array_equal(pc["SCL"], es["SCL"])
    assert (cdse["SCL"] == es["SCL"]).mean() > 0.97
    assert {a.shape for a in (*cdse.values(), *pc.values(), *es.values())} == {output_grid(BBOX).shape}
    assert {a.dtype for a in (*cdse.values(), *pc.values(), *es.values())} == {np.dtype(BAND_DTYPE)}


def test_pixels_outside_the_cog_footprint_are_zero_like_cdse_no_data(tmp_path):
    # A raster covering only the western half of the AOI: the eastern half must read as 0.
    e0, n0, e1, n1 = _frame()
    mid_e = e0 + (e1 - e0) / 2
    cols = int(np.ceil((mid_e - e0) / 10))
    rows = int(np.ceil((n0 - n1) / 10))
    data = np.full((rows, cols), 3000, dtype=np.uint16)
    hrefs = {k: _write_cog(tmp_path / f"{k}.tif", data, 10) for k in ("B03", "B08")}
    hrefs["SCL"] = _write_cog(tmp_path / "SCL.tif", np.full((rows // 2, cols // 2), 6, np.uint8), 20)

    bands = _cog_source(EarthSearchSource, hrefs, 0)

    grid = output_grid(BBOX)
    assert bands["B03"].shape == grid.shape
    assert (bands["B03"][:, : grid.width // 4] == 3000).all()  # inside the footprint
    assert (bands["B03"][:, -(grid.width // 4) :] == 0).all()  # outside it


# --- reflectance scale: the +1000 baseline offset ----------------------------------------------


def test_remove_dn_offset_gives_reflectance_times_ten_thousand():
    raw = np.array([0, 500, 1000, 1001, 2500, 11000], dtype=np.uint16)

    assert remove_dn_offset(raw, 1000).tolist() == [
        0,
        0,
        0,
        1,
        1500,
        10000,
    ]  # 0 stays no-data; <= offset -> 0
    assert remove_dn_offset(raw, 0) is raw  # nothing to remove: untouched
    assert remove_dn_offset(raw, 1000).dtype == raw.dtype


@pytest.mark.parametrize(
    ("baseline", "offset"),
    [("05.13", 1000), ("04.00", 1000), ("03.01", 0), ("02.14", 0), (None, 0), ("", 0), ("n/a", 0)],
)
def test_dn_offset_follows_the_processing_baseline(baseline, offset):
    assert sentinel2_dn_offset(baseline) == offset


def test_scl_class_codes_are_never_offset(tmp_path):
    hrefs = _hrefs(tmp_path, "pc", 1000)

    with_offset = _cog_source(PlanetaryComputerSource, hrefs, 1000)
    without = _cog_source(PlanetaryComputerSource, hrefs, 0)

    assert np.array_equal(with_offset["SCL"], without["SCL"])
    assert (without["B03"].astype(int) - with_offset["B03"].astype(int))[with_offset["B03"] > 0].min() == 1000
