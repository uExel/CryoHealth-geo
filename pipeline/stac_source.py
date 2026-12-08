"""Where scenes come from, kept behind one small interface. Every SceneSource.read_bands
implementation returns bands already pixel-aligned on one grid — any resampling or
windowing quirk a particular source needs is handled inside that source, never leaked
to the caller. That contract is what let CdseSource (pipeline/cdse_source.py) get built
later without poc.py needing to know which source has which quirks.

The grid itself is the same for every source: `output_grid(bbox)` (EPSG:4326, ~10 m,
dimensions and transform fixed by the AOI bbox alone). CDSE asks its Process API for
exactly that grid; the COG sources (Planetary Computer, Earth Search) reproject onto it.
So a lake's bands have identical CRS, transform, dimensions and dtype whichever provider
supplied the scene, which is what makes provider failover safe for the time series.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Protocol

import numpy as np
import planetary_computer
import rasterio
from affine import Affine
from pystac_client import Client
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

# ~10 m/pixel target resolution. 1 degree of longitude shrinks with latitude (cos(lat));
# latitude itself doesn't. Computed per AOI, not hardcoded, since lake AOIs sit across a
# ~1.2 degree latitude spread (Ghizer to Hunza).
METERS_PER_DEGREE_LAT = 111_320
TARGET_RESOLUTION_M = 10
GRID_CRS = "EPSG:4326"
BAND_DTYPE = np.uint16
# Sentinel-2 L2A processing baseline 04.00+ (acquisitions from 2022-01-25) adds 1000 to every
# reflectance DN so that small negative reflectances fit in an unsigned integer.
BASELINE_OFFSET_DN = 1000
BASELINE_WITH_OFFSET = 4.0


@dataclass(frozen=True)
class SceneRef:
    scene_id: str
    captured_at: date
    cloud_cover_pct: float
    # STAC asset href per band, already access-signed if the source needs that.
    assets: dict[str, str]
    # Name of the provider that supplied this scene ("cdse", "planetary-computer",
    # "earth-search"). Every source tags its own scenes, which is what makes the stored
    # Observation.source correct even when a source is used directly (backfill CLI).
    # MultiProviderSceneSource sets it to its own configured name for the provider and routes
    # read_bands back by it. Empty only for a custom source that does not tag.
    provider: str = ""
    # DN offset still present in this scene's reflectance bands as the provider serves them
    # (1000 for baseline >= 04.00 data that has not had it removed, else 0). read_bands
    # subtracts it, so every provider returns reflectance x 10000 — see remove_dn_offset.
    dn_offset: int = 0


class ProviderHTTPError(RuntimeError):
    """An HTTP failure from a scene provider, carrying the status code so callers can tell
    a transient failure (429, 5xx) from a permanent one (401, 404)."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class OutputGrid:
    """The pixel grid every provider's bands are returned on for one AOI."""

    crs: str
    width: int
    height: int
    transform: Affine

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)


def output_grid(bbox: tuple[float, float, float, float]) -> OutputGrid:
    """The one grid for `bbox` (west, south, east, north in WGS84): ~10 m pixels in
    EPSG:4326, width/height from the bbox's ground size at its mid-latitude. A pure function
    of the bbox, so every provider gets the same answer without sharing any state."""
    west, south, east, north = bbox
    lat_center = (south + north) / 2
    width_m = (east - west) * METERS_PER_DEGREE_LAT * math.cos(math.radians(lat_center))
    height_m = (north - south) * METERS_PER_DEGREE_LAT
    width = max(1, round(width_m / TARGET_RESOLUTION_M))
    height = max(1, round(height_m / TARGET_RESOLUTION_M))
    return OutputGrid(GRID_CRS, width, height, transform_from_bounds(west, south, east, north, width, height))


def remove_dn_offset(band: np.ndarray, offset: int) -> np.ndarray:
    """Reflectance DN with the processing-baseline offset removed, i.e. reflectance x 10000 —
    what CDSE's Process API returns and what Earth Search serves (it sets
    `earthsearch:boa_offset_applied`). Planetary Computer serves the raw DN, 1000 higher.
    0 stays 0 (no-data), and anything at or below the offset clips to 0, as in the other two.
    NDWI's sign (the water threshold) does not depend on this; its magnitude does."""
    if not offset:
        return band
    return np.where(band > offset, band - offset, 0).astype(band.dtype)


def sentinel2_dn_offset(processing_baseline: str | None) -> int:
    """Offset present in the raw DN of a scene with this `s2:processing_baseline` ("05.13")."""
    try:
        baseline = float(processing_baseline) if processing_baseline else 0.0
    except ValueError:
        return 0
    return BASELINE_OFFSET_DN if baseline >= BASELINE_WITH_OFFSET else 0


def read_band_on_grid(src: rasterio.DatasetReader, bbox: tuple[float, float, float, float]) -> np.ndarray:
    """Read one band of an open COG, nearest-neighbour resampled onto output_grid(bbox).

    The AOI is windowed in the COG's own CRS first (reading the whole ~110 km tile would
    be absurd), with a one-pixel margin so resampling never samples past the window. Doing
    the resample here means the 20 m SCL band and the 10 m bands all land on the same grid
    by construction — there is no second 'upsample and crop' step to get subtly wrong.
    Pixels outside the COG's footprint are 0, the Sentinel-2 no-data value (and what CDSE's
    Process API returns for them)."""
    grid = output_grid(bbox)
    utm_bbox = transform_bounds(GRID_CRS, src.crs, *bbox)
    w = from_bounds(*utm_bbox, transform=src.transform)
    col0, row0 = math.floor(w.col_off) - 1, math.floor(w.row_off) - 1
    col1, row1 = math.ceil(w.col_off + w.width) + 1, math.ceil(w.row_off + w.height) + 1
    window = Window(col0, row0, col1 - col0, row1 - row0).intersection(Window(0, 0, src.width, src.height))
    data = src.read(1, window=window)
    out = np.zeros(grid.shape, dtype=BAND_DTYPE)
    reproject(
        source=data,
        destination=out,
        src_transform=src.window_transform(window),
        src_crs=src.crs,
        dst_transform=grid.transform,
        dst_crs=grid.crs,
        resampling=Resampling.nearest,
        src_nodata=0,
        dst_nodata=0,
    )
    return out


class SceneSource(Protocol):
    def find_recent_scenes(self, bbox: tuple[float, float, float, float], limit: int) -> list[SceneRef]: ...

    def find_scenes_in_range(
        self, bbox: tuple[float, float, float, float], start: date, end: date
    ) -> list[SceneRef]: ...

    def read_bands(
        self, scene: SceneRef, bands: list[str], bbox: tuple[float, float, float, float]
    ) -> dict[str, np.ndarray]: ...


class PlanetaryComputerSource:
    """Anonymous, no account needed — see ADR 0001 for why this is the PoC source and
    not the production choice."""

    STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
    COLLECTION = "sentinel-2-l2a"
    PROVIDER_NAME = "planetary-computer"

    def __init__(self) -> None:
        self._client = Client.open(self.STAC_URL)

    def find_recent_scenes(self, bbox: tuple[float, float, float, float], limit: int = 12) -> list[SceneRef]:
        """Newest first, up to `limit` candidates. Scene-level cloud_cover% (STAC
        metadata) is an average over the whole tile, not the tiny AOI — a scene can
        read 58% cloud overall while the AOI itself is 100% obscured (confirmed live
        against Shishper). Returning several candidates lets the caller pick the first
        one that's actually usable *at the AOI*, which is what R2's staleness rule
        needs: check recent scenes until one works, not just the literal latest."""
        return self._search(bbox, max_items=limit)

    def find_scenes_in_range(
        self, bbox: tuple[float, float, float, float], start: date, end: date
    ) -> list[SceneRef]:
        """Every candidate in [start, end], not just the newest usable one — backfill
        wants a full time series, so every scene gets evaluated (and either written as
        an observation or skipped for being too cloudy), not just the latest state."""
        return self._search(bbox, max_items=None, datetime_range=f"{start.isoformat()}/{end.isoformat()}")

    def _search(
        self,
        bbox: tuple[float, float, float, float],
        max_items: int | None,
        datetime_range: str | None = None,
    ) -> list[SceneRef]:
        search = self._client.search(
            collections=[self.COLLECTION],
            bbox=bbox,
            datetime=datetime_range,
            sortby=[{"field": "properties.datetime", "direction": "desc"}],
            max_items=max_items,
            query={"eo:cloud_cover": {"lt": 80}},
        )
        return [
            SceneRef(
                scene_id=item.id,
                captured_at=item.datetime.date(),
                cloud_cover_pct=item.properties.get("eo:cloud_cover", 100.0),
                assets=self._assets_for(item),
                provider=self.PROVIDER_NAME,
                dn_offset=self._dn_offset_for(item),
            )
            for item in search.items()
        ]

    def _assets_for(self, item) -> dict[str, str]:
        """Band name (B03, B08, SCL) -> signed asset href. Subclasses on a different STAC
        catalogue override this (and STAC_URL / COLLECTION); read_bands is shared."""
        return {k: a.href for k, a in planetary_computer.sign(item).assets.items()}

    def _dn_offset_for(self, item) -> int:
        """Planetary Computer serves raw L2A DN, offset included for baseline >= 04.00."""
        return sentinel2_dn_offset(item.properties.get("s2:processing_baseline"))

    def read_bands(
        self, scene: SceneRef, bands: list[str], bbox: tuple[float, float, float, float]
    ) -> dict[str, np.ndarray]:
        """bbox is WGS84 (lon/lat) — Sentinel-2 COGs are served in their native UTM zone, so
        it's reprojected per band before windowing (getting this wrong doesn't error, it
        silently reads the wrong window). Each band is then resampled onto output_grid(bbox)
        by read_band_on_grid, so callers never see misaligned or provider-specific arrays,
        including the 20 m SCL band against the 10 m B03/B08 (confirmed live earlier: B03
        was one row taller than 2x SCL for a real scene, which the old crop step papered over)."""
        out: dict[str, np.ndarray] = {}
        for band in bands:
            with rasterio.open(scene.assets[band]) as src:
                out[band] = read_band_on_grid(src, bbox)
            if band != "SCL":  # SCL holds class codes, not reflectance
                out[band] = remove_dn_offset(out[band], scene.dn_offset)
        return out
