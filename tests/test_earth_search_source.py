"""EarthSearchSource and the PlanetaryComputerSource hook it relies on — offline: the STAC
client is replaced by a recording fake, so these check the request we send and how items
map to SceneRefs, not the live API (asset keys were checked live on 2026-12-08; see
pipeline/earth_search_source.py)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from types import SimpleNamespace
from unittest.mock import patch

from pipeline.earth_search_source import ASSET_KEYS, EarthSearchSource
from pipeline.stac_source import PlanetaryComputerSource

HREF = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/43/S/DA/2026/12/S2A_43SDA_20261207_1_L2A"


def _item(asset_keys, item_id="S2A_43SDA_20261207_1_L2A", cloud=7.3, **properties):
    return SimpleNamespace(
        id=item_id,
        datetime=datetime(2026, 12, 7, 5, 58, 57, tzinfo=UTC),
        properties={"eo:cloud_cover": cloud, **properties},
        assets={key: SimpleNamespace(href=f"{HREF}/{key}.tif") for key in asset_keys},
    )


class RecordingClient:
    def __init__(self, items):
        self._items = items
        self.search_kwargs = None

    def search(self, **kwargs):
        self.search_kwargs = kwargs
        return SimpleNamespace(items=lambda: iter(self._items))


def _source(cls, items):
    source = object.__new__(cls)  # skip __init__: it opens a real STAC client over the network
    source._client = RecordingClient(items)
    return source


def test_asset_keys_map_the_pipelines_band_names_to_earth_search_common_names():
    assert ASSET_KEYS == {"B03": "green", "B08": "nir", "SCL": "scl"}


def test_search_targets_the_earth_search_catalogue_with_the_same_filters_as_planetary_computer():
    source = _source(EarthSearchSource, [])

    source.find_scenes_in_range((74.6, 36.39, 74.62, 36.41), date(2026, 12, 1), date(2026, 12, 7))

    kwargs = source._client.search_kwargs
    assert EarthSearchSource.STAC_URL == "https://earth-search.aws.element84.com/v1"
    assert kwargs["collections"] == ["sentinel-2-l2a"]
    assert kwargs["datetime"] == "2026-12-01/2026-12-07"
    assert kwargs["query"] == {"eo:cloud_cover": {"lt": 80}}
    assert kwargs["sortby"] == [{"field": "properties.datetime", "direction": "desc"}]


def test_items_become_scene_refs_keyed_by_the_pipelines_band_names_with_public_hrefs():
    source = _source(EarthSearchSource, [_item(["green", "nir", "scl", "blue", "visual"])])

    [scene] = source.find_recent_scenes((74.6, 36.39, 74.62, 36.41), limit=1)

    assert scene.scene_id == "S2A_43SDA_20261207_1_L2A"
    assert scene.captured_at == date(2026, 12, 7)
    assert scene.cloud_cover_pct == 7.3
    assert scene.assets == {
        "B03": f"{HREF}/green.tif",
        "B08": f"{HREF}/nir.tif",
        "SCL": f"{HREF}/scl.tif",
    }


def test_an_item_missing_an_asset_just_lacks_that_band():
    source = _source(EarthSearchSource, [_item(["green", "nir"])])

    [scene] = source.find_recent_scenes((74.6, 36.39, 74.62, 36.41))

    assert set(scene.assets) == {"B03", "B08"}  # read_bands will then fail visibly, not misread


def test_planetary_computer_still_signs_every_asset_href():
    source = _source(PlanetaryComputerSource, [_item(["B03", "B08", "SCL"])])

    with patch("pipeline.stac_source.planetary_computer.sign", side_effect=lambda item: item) as sign:
        [scene] = source.find_recent_scenes((74.6, 36.39, 74.62, 36.41))

    sign.assert_called_once()
    assert scene.assets == {key: f"{HREF}/{key}.tif" for key in ("B03", "B08", "SCL")}
    assert scene.provider == "planetary-computer"  # each source tags its own scenes


def test_planetary_computer_scenes_carry_the_baseline_offset_their_raw_dn_still_has():
    items = [
        _item(["B03"], "new", **{"s2:processing_baseline": "05.13"}),
        _item(["B03"], "old", **{"s2:processing_baseline": "03.00"}),
        _item(["B03"], "unknown"),
    ]
    source = _source(PlanetaryComputerSource, items)

    with patch("pipeline.stac_source.planetary_computer.sign", side_effect=lambda item: item):
        scenes = source.find_recent_scenes((74.6, 36.39, 74.62, 36.41))

    assert {s.scene_id: s.dn_offset for s in scenes} == {"new": 1000, "old": 0, "unknown": 0}


def test_earth_search_scenes_carry_no_offset_when_it_has_already_been_applied():
    # Checked live 2026-12-08: baseline 05.13 scenes set earthsearch:boa_offset_applied and
    # their DN is exactly 1000 below Planetary Computer's for the same pixels.
    applied = _item(
        ["green"], "a", **{"s2:processing_baseline": "05.13", "earthsearch:boa_offset_applied": True}
    )
    not_applied = _item(
        ["green"], "b", **{"s2:processing_baseline": "05.13", "earthsearch:boa_offset_applied": False}
    )
    unmarked = _item(["green"], "c", **{"s2:processing_baseline": "05.13"})
    source = _source(EarthSearchSource, [applied, not_applied, unmarked])

    scenes = source.find_recent_scenes((74.6, 36.39, 74.62, 36.41))

    assert {s.scene_id: s.dn_offset for s in scenes} == {"a": 0, "b": 1000, "c": 1000}
