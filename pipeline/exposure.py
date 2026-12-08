"""Downstream population exposure (PRD §8): WorldPop population along the D8-modelled
downstream inundation corridor from the lake outlet dam.

Replaces the straight-line radial buffer from the original implementation (Issue #19,
ADR 0003) with a flow-routed downstream drainage corridor (modelled, not yet validated):
  1. Fetch GLO-30 DEM around the outlet (pipeline/dem.py)
  2. Trace D8 downstream flowline up to FLOWLINE_MAX_KM (50 km)
  3. Buffer the flowline by CORRIDOR_HALF_WIDTH_M (500 m) → corridor mask
  4. Intersect with WorldPop 100 m raster → exposed population count

Backward compatibility: population_within_buffer(lon, lat) remains the public API
called by hazard_batch.py — signature and return key are unchanged. The function
internally looks up the lake's outlet coordinates from pipeline/lakes.py and calls
population_along_flowline(). Falls back to the original radial buffer if D8 routing
fails (FlowRoutingError), logging a WARNING so the fallback is visible in logs.

WorldPop note: the server ignores HTTP Range requests (confirmed live: advertises
Accept-Ranges: bytes but always returns the full body), so the national raster (~140 MB)
is downloaded once and cached locally, then read with ordinary local-file windowing.

Validation against Shishper/Passu GLOF footprints is pending Issue #26 (sub-issue of
#19). Until that lands, the 'verified against historical GLOF inundation footprint'
acceptance criterion is NOT yet met — see HAZARD_METHODOLOGY.md and ADR 0003.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.windows import from_bounds

from pipeline.dem import FlowRoutingError, downstream_flowline, fetch_dem_for_flowrouting

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# WorldPop constants (unchanged)
# ---------------------------------------------------------------------------

CACHE_DIR = Path(
    os.environ.get("CRYOHEALTH_CACHE_DIR", Path(__file__).resolve().parent.parent / ".cache" / "worldpop")
)
POPULATION_URL = (
    "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/PAK/v1/"
    "100m/constrained/pak_pop_2025_CN_100m_R2025A_v1.tif"
)
POPULATION_SOURCE_ID = "worldpop_pak_2025_constrained_100m"

BUFFER_RADIUS_KM = 5.0
METERS_PER_DEGREE_LAT = 111_320

# ---------------------------------------------------------------------------
# D8 corridor constants (Issue #19)
# ---------------------------------------------------------------------------

FLOWLINE_MAX_KM = 50.0
# Memory budget for one distance block in flowline_corridor_mask (bytes).
_MASK_CHUNK_BYTES = 32 * 1024 * 1024
# 500 m half-width → 1 km total corridor; overridable via env var.
CORRIDOR_HALF_WIDTH_M = float(os.environ.get("EXPOSURE_CORRIDOR_HALF_WIDTH_M", 500.0))


# ---------------------------------------------------------------------------
# WorldPop download (unchanged)
# ---------------------------------------------------------------------------


def _local_path() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / POPULATION_URL.rsplit("/", 1)[-1]


def ensure_downloaded() -> Path:
    """Downloads the national population raster once; a no-op if already cached."""
    path = _local_path()
    if path.exists():
        return path
    tmp = path.with_suffix(".tif.part")
    with requests.get(POPULATION_URL, stream=True, timeout=600) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
    tmp.rename(path)
    return path


# ---------------------------------------------------------------------------
# D8 corridor geometry helpers (Issue #19)
# ---------------------------------------------------------------------------


def _flowline_to_lonlat(
    flowline: list[tuple[int, int]],
    transform: object,  # affine.Affine
) -> list[tuple[float, float]]:
    """Convert DEM (row, col) flowline cells to (lon, lat) WGS84 coordinates.

    Uses the centre of each pixel. The affine transform maps (col, row) → (x, y).
    """
    coords = []
    for r, c in flowline:
        lon = transform.c + (c + 0.5) * transform.a
        lat = transform.f + (r + 0.5) * transform.e
        coords.append((lon, lat))
    return coords


def flowline_corridor_mask(
    flowline_lonlat: list[tuple[float, float]],
    corridor_half_width_m: float,
    pop_transform: object,  # affine.Affine for the WorldPop raster
    pop_shape: tuple[int, int],
    chunk_size: int | None = None,
) -> np.ndarray:
    """Build a boolean mask (H×W) on the WorldPop grid for pixels within the corridor.

    For each WorldPop pixel centre, computes the minimum geographic distance to any
    flowline point and marks it True if within corridor_half_width_m.

    Pure NumPy, no scipy. Flowline cells are processed in chunks, keeping a running
    per-pixel minimum, so peak memory is bounded by _MASK_CHUNK_BYTES instead of growing
    as rows x cols x flowline-cells (a 50 km corridor needed gigabytes that way).

    Args:
        flowline_lonlat: List of (lon, lat) tuples of flowline cell centres.
        corridor_half_width_m: Half-width of the corridor in metres.
        pop_transform: Affine geo-transform of the WorldPop raster window.
        pop_shape: (rows, cols) of the WorldPop raster window.
        chunk_size: Flowline cells handled per step. Default sizes it from
            _MASK_CHUNK_BYTES; exposed so tests can force many small chunks.

    Returns:
        bool (H×W) mask, True where pixel is within the corridor.
    """
    rows, cols = pop_shape

    if not flowline_lonlat:
        return np.zeros(pop_shape, dtype=bool)

    # Pixel sizes in metres at the grid latitude centre.
    lat_centre = pop_transform.f + (rows / 2) * pop_transform.e
    dx_m = abs(pop_transform.a) * METERS_PER_DEGREE_LAT * math.cos(math.radians(lat_centre))
    dy_m = abs(pop_transform.e) * METERS_PER_DEGREE_LAT

    # Build raster with True = flowline cell present.
    flowline_raster = np.zeros(pop_shape, dtype=bool)
    for lon, lat in flowline_lonlat:
        # floor, not int(): int() rounds a slightly-outside negative index to 0 and
        # would wrongly count it as inside the window.
        c = math.floor((lon - pop_transform.c) / pop_transform.a)
        r = math.floor((lat - pop_transform.f) / pop_transform.e)
        if 0 <= r < rows and 0 <= c < cols:
            flowline_raster[r, c] = True

    if not flowline_raster.any():
        # No flowline cells fall within the WorldPop window — return empty mask.
        return np.zeros(pop_shape, dtype=bool)

    row_idx, col_idx = np.nonzero(flowline_raster)
    if chunk_size is None:
        chunk_size = max(1, _MASK_CHUNK_BYTES // (rows * cols * 8))

    # Squared distance to the nearest flowline cell, built up one chunk at a time.
    # Only one (rows, cols, chunk) float64 block exists at once. Comparing squared
    # distance to half_width**2 avoids a sqrt over the whole block.
    r_grid = np.arange(rows, dtype=np.float64)[:, np.newaxis, np.newaxis] * dy_m
    c_grid = np.arange(cols, dtype=np.float64)[np.newaxis, :, np.newaxis] * dx_m
    min_sq = np.full(pop_shape, np.inf)
    for i in range(0, len(row_idx), chunk_size):
        rr = row_idx[i : i + chunk_size].astype(np.float64) * dy_m
        cc = col_idx[i : i + chunk_size].astype(np.float64) * dx_m
        sq = (r_grid - rr) ** 2 + (c_grid - cc) ** 2
        np.minimum(min_sq, sq.min(axis=2), out=min_sq)
    return min_sq <= corridor_half_width_m**2


# ---------------------------------------------------------------------------
# Main D8 corridor population function (Issue #19)
# ---------------------------------------------------------------------------


def population_along_flowline(
    outlet_lon: float,
    outlet_lat: float,
    max_km: float = FLOWLINE_MAX_KM,
    corridor_half_width_m: float = CORRIDOR_HALF_WIDTH_M,
) -> dict:
    """Population within the D8 downstream drainage corridor from a lake outlet.

    The corridor is a buffered flowline, not a flood-extent model (no discharge, volume or
    depth), and it has not been validated against real flood footprints.

    Fetches the GLO-30 DEM, computes the D8 flowline, buffers it by
    corridor_half_width_m, and intersects with WorldPop.

    Args:
        outlet_lon: Dam-toe longitude (WGS84) — NOT the lake centroid.
        outlet_lat: Dam-toe latitude (WGS84).
        max_km: Maximum corridor length in km (default 50).
        corridor_half_width_m: Corridor half-width in metres (default 500).

    Returns:
        dict with keys:
          "source": POPULATION_SOURCE_ID
          "method": "d8_flowline_corridor"
          "corridor_km": float — actual traced flowline length
          "corridor_half_width_m": float
          "population_along_corridor": float
          "flowline_cells": int — number of DEM pixels in flowline
          "outlet_lon", "outlet_lat": the outlet coordinates actually routed from
          "max_km": the corridor length cap used for this run
          "start_elevation_m": GLO-30 elevation at the start cell, after pit
                                    filling (the surface the routing actually walked)
          "population_within_buffer": float — same as population_along_corridor
                                       (backward-compat alias)
          "note": str

    Raises:
        FlowRoutingError: propagated from dem.py if DEM fetch or routing fails.
            Callers should catch this and fall back to the radial buffer.
    """
    filled, transform, direction, dx_m, dy_m = fetch_dem_for_flowrouting(
        outlet_lon, outlet_lat, max_km
    )

    # Convert outlet lon/lat → DEM pixel (row, col).
    outlet_col = int((outlet_lon - transform.c) / transform.a)
    outlet_row = int((outlet_lat - transform.f) / transform.e)
    outlet_rc = (outlet_row, outlet_col)

    flowline = downstream_flowline(direction, outlet_rc, transform, max_km)

    # Corridor length in km.
    pixel_size_x_deg = abs(transform.a)
    pixel_size_y_deg = abs(transform.e)
    lat_c = transform.f + outlet_row * transform.e
    dx = pixel_size_x_deg * METERS_PER_DEGREE_LAT * math.cos(math.radians(lat_c))
    dy = pixel_size_y_deg * METERS_PER_DEGREE_LAT
    diag = math.sqrt(dx**2 + dy**2)

    _code_to_dist = {1: dx, 2: diag, 4: dy, 8: diag, 16: dx, 32: diag, 64: dy, 128: diag}
    corridor_m = sum(
        _code_to_dist.get(int(direction[r, c]), dx) for r, c in flowline[:-1]
    )
    corridor_km = corridor_m / 1000.0

    flowline_lonlat = _flowline_to_lonlat(flowline, transform)

    # Bounding box of corridor + corridor_half_width_m margin.
    lons = [p[0] for p in flowline_lonlat]
    lats = [p[1] for p in flowline_lonlat]
    lat_mid = (min(lats) + max(lats)) / 2
    lon_margin = corridor_half_width_m / (METERS_PER_DEGREE_LAT * math.cos(math.radians(lat_mid)))
    lat_margin = corridor_half_width_m / METERS_PER_DEGREE_LAT
    bbox = (
        min(lons) - lon_margin,
        min(lats) - lat_margin,
        max(lons) + lon_margin,
        max(lats) + lat_margin,
    )

    pop_path = ensure_downloaded()
    with rasterio.open(pop_path) as src:
        window = from_bounds(*bbox, transform=src.transform)
        pop_data = src.read(1, window=window, boundless=True, fill_value=0)
        pop_transform = src.window_transform(window)

    corridor_mask = flowline_corridor_mask(
        flowline_lonlat, corridor_half_width_m, pop_transform, pop_data.shape
    )
    pop_clipped = np.clip(pop_data, 0, None)
    total_pop = float((pop_clipped * corridor_mask).sum())

    logger.info(
        "D8 corridor exposure: outlet=(%.4f,%.4f) flowline=%d cells (%.1f km) "
        "corridor=%.0fm pop=%.0f",
        outlet_lon, outlet_lat, len(flowline), corridor_km, corridor_half_width_m, total_pop,
    )

    return {
        "source": POPULATION_SOURCE_ID,
        "method": "d8_flowline_corridor",
        "corridor_km": round(corridor_km, 2),
        "corridor_half_width_m": corridor_half_width_m,
        "population_along_corridor": round(total_pop, 1),
        "population_within_buffer": round(total_pop, 1),  # backward-compat alias
        "flowline_cells": len(flowline),
        "outlet_lon": outlet_lon,
        "outlet_lat": outlet_lat,
        "max_km": max_km,
        "start_elevation_m": round(float(filled[outlet_row, outlet_col]), 1),
        "note": (
            f"D8 downstream corridor from lake outlet dam, GLO-30 DEM, "
            f"{max_km:.0f} km max, {corridor_half_width_m:.0f} m half-width. "
            f"Validation vs. GLOF footprints pending Issue #26."
        ),
    }


# ---------------------------------------------------------------------------
# Backward-compatible public API (unchanged caller signature)
# ---------------------------------------------------------------------------


def _find_lake_by_centroid(lon: float, lat: float):
    """Return the LakeAoi whose centroid is closest to (lon, lat)."""
    from pipeline.lakes import LAKES  # noqa: PLC0415 — avoid circular at module load
    min_sq = float("inf")
    closest = None
    for lake in LAKES.values():
        sq = (lake.lon - lon) ** 2 + (lake.lat - lat) ** 2
        if sq < min_sq:
            min_sq = sq
            closest = lake
    return closest


def population_within_buffer(lon: float, lat: float, radius_km: float = BUFFER_RADIUS_KM) -> dict:
    """Downstream population exposure. Backward-compatible public API.

    Internally calls population_along_flowline() using the lake's outlet coordinates
    (looked up by centroid proximity from pipeline/lakes.py).

    Falls back to the original straight-line square buffer on FlowRoutingError,
    logging a WARNING. The 'population_within_buffer' key is always present in the
    returned dict regardless of which path ran. A 'method' field records the path.

    Args:
        lon: Lake centroid longitude — used to look up the matching LakeAoi.
        lat: Lake centroid latitude.
        radius_km: Fallback buffer radius in km (used only when routing fails).

    Returns:
        dict always containing:
          "source": POPULATION_SOURCE_ID
          "population_within_buffer": float — exposed population count
          "method": "d8_flowline_corridor" | "radial_buffer_fallback"
    """
    lake = _find_lake_by_centroid(lon, lat)
    if lake is not None:
        try:
            return population_along_flowline(lake.outlet_lon, lake.outlet_lat)
        except FlowRoutingError as exc:
            logger.warning(
                "D8 flow routing failed for lake near (%.4f, %.4f) — "
                "falling back to radial buffer: %s",
                lon, lat, exc,
            )

    # Original radial-buffer fallback (kept for safety).
    return _radial_buffer_fallback(lon, lat, radius_km)


def _radial_buffer_fallback(lon: float, lat: float, radius_km: float) -> dict:
    """Original straight-line square buffer implementation (fallback only)."""
    path = ensure_downloaded()
    lat_deg = radius_km * 1000 / METERS_PER_DEGREE_LAT
    lon_deg = radius_km * 1000 / (METERS_PER_DEGREE_LAT * math.cos(math.radians(lat)))
    bbox = (lon - lon_deg, lat - lat_deg, lon + lon_deg, lat + lat_deg)

    with rasterio.open(path) as src:
        window = from_bounds(*bbox, transform=src.transform)
        data = src.read(1, window=window, boundless=True, fill_value=0)

    total_population = float(np.clip(data, 0, None).sum())

    return {
        "source": POPULATION_SOURCE_ID,
        "method": "radial_buffer_fallback",
        "buffer_km": radius_km,
        "buffer_shape": "square",
        "population_within_buffer": round(total_population, 1),
        "note": (
            "Straight-line square buffer fallback — D8 routing failed. "
            "Not flow-path routed. See HAZARD_METHODOLOGY.md and ADR 0003."
        ),
    }
