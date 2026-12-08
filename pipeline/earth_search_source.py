"""Third failover provider: Element84 Earth Search (AWS), anonymous, no account needed.

Sentinel-2 L2A as cloud-optimised GeoTIFFs on the public `sentinel-cogs` S3 bucket. Same
data product as Planetary Computer, but NOT the same digital numbers: for baseline 05.13
scenes Earth Search sets `earthsearch:boa_offset_applied` and its values are exactly 1000
lower than Planetary Computer's raw DN (checked pixel by pixel on 2026-12-08), i.e. it is
already reflectance x 10000. Its raster:bands metadata still advertises offset -0.1, which
is therefore not to be trusted on its own. Whether a scene still carries the offset is read
from `earthsearch:boa_offset_applied`, falling back to the processing baseline if absent.

What differs from Planetary Computer is only the catalogue: the STAC endpoint, and asset
keys named by common name (`green`, `nir`, `scl`) rather than band id (`B03`, `B08`,
`SCL`). The COG windowing, UTM reprojection and SCL 2x upsample in
`PlanetaryComputerSource.read_bands` are inherited unchanged, so the "pre-aligned bands"
contract of SceneSource holds here exactly as it does there.

Asset keys, collection id and the `eo:cloud_cover` query were checked against the live
API on 2026-12-08 (item S2A_43SDA_20261207_1_L2A).
"""

from __future__ import annotations

from pipeline.stac_source import PlanetaryComputerSource, sentinel2_dn_offset

# The pipeline's band names -> Earth Search asset keys.
ASSET_KEYS: dict[str, str] = {"B03": "green", "B08": "nir", "SCL": "scl"}


class EarthSearchSource(PlanetaryComputerSource):
    STAC_URL = "https://earth-search.aws.element84.com/v1"
    COLLECTION = "sentinel-2-l2a"
    PROVIDER_NAME = "earth-search"

    def _assets_for(self, item) -> dict[str, str]:
        # Hrefs are public https URLs — no signing step, unlike Planetary Computer.
        return {band: item.assets[key].href for band, key in ASSET_KEYS.items() if key in item.assets}

    def _dn_offset_for(self, item) -> int:
        if item.properties.get("earthsearch:boa_offset_applied"):
            return 0
        return sentinel2_dn_offset(item.properties.get("s2:processing_baseline"))
