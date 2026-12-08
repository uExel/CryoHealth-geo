"""Shared pytest setup. Runs before any test module imports rasterio."""

import importlib.util
import os
from pathlib import Path


def _use_bundled_proj_data() -> None:
    """Point PROJ at the data bundled with the installed rasterio wheel.

    A machine-wide PROJ_LIB left by another install (for example PostgreSQL/PostGIS) can
    point rasterio at an incompatible proj.db, which breaks every test that builds a
    GeoTIFF with an EPSG code. PROJ 9.1+ prefers PROJ_DATA over PROJ_LIB, so setting it
    here fixes the test process only.

    Does nothing when PROJ_DATA is already set (an explicit choice wins) or when the
    wheel ships no proj_data directory (e.g. conda builds), so other setups are untouched.
    """
    if "PROJ_DATA" in os.environ:
        return
    spec = importlib.util.find_spec("rasterio")  # locates the package without importing it
    if spec is None or spec.origin is None:
        return
    bundled = Path(spec.origin).parent / "proj_data"
    if bundled.is_dir():
        os.environ["PROJ_DATA"] = str(bundled)


_use_bundled_proj_data()
