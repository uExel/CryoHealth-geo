"""Observation.source / sceneId are correct for every provider, in both run_latest and
run_backfill, with the source used directly (as `backfill --source ...` does) and behind the
multi-provider composite. Regression for backfill labelling every Planetary Computer row
'sentinel2-cdse'. Network-free: each real source class gets a fake STAC client and a stubbed
read_bands, so these exercise the real _search / SceneRef tagging and the real batch code."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, date, datetime
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from pipeline import backfill, cdse_source
from pipeline.batch import run_backfill, run_latest
from pipeline.cdse_source import CdseSource
from pipeline.earth_search_source import EarthSearchSource
from pipeline.source_manager import MultiProviderSceneSource, build_default_source
from pipeline.stac_source import PlanetaryComputerSource, output_grid

DAY = date(2026, 7, 20)

# provider name -> (source class, scene id its fake catalogue returns, expected stored source)
PROVIDERS = {
    "cdse": (CdseSource, "S2A_CDSE_SCENE", "sentinel2-cdse"),
    "planetary-computer": (PlanetaryComputerSource, "S2A_PC_SCENE", "sentinel2-planetary-computer"),
    "earth-search": (EarthSearchSource, "S2A_43SDA_ES_SCENE", "sentinel2-earth-search"),
}


def _item(scene_id: str, asset_keys=("B03", "B08", "SCL", "green", "nir", "scl")):
    return SimpleNamespace(
        id=scene_id,
        datetime=datetime(2026, 7, 20, 5, 58, tzinfo=UTC),
        properties={"eo:cloud_cover": 5.0},
        assets={k: SimpleNamespace(href=f"https://example.invalid/{scene_id}/{k}.tif") for k in asset_keys},
    )


class _Catalogue:
    def __init__(self, scene_id):
        self._item = _item(scene_id)

    def search(self, **kwargs):
        return SimpleNamespace(items=lambda: iter([self._item]))


def _good_bands(scene, bands, bbox):
    shape = output_grid(bbox).shape
    return {
        "B03": np.full(shape, 100, np.uint16),
        "B08": np.full(shape, 20, np.uint16),
        "SCL": np.full(shape, 6, np.uint16),
    }


def make_source(name: str):
    """A real source object of the right class: STAC client faked, read_bands stubbed."""
    cls, scene_id, _ = PROVIDERS[name]
    source = object.__new__(cls)  # skip __init__: it opens a real STAC client / needs credentials
    catalogue = _Catalogue(scene_id)
    if cls is CdseSource:
        source._stac = catalogue
    else:
        source._client = catalogue
    source.read_bands = _good_bands
    return source


@contextmanager
def _fake_connect():
    yield object()


@contextmanager
def fake_db():
    with (
        patch("pipeline.batch.connect", _fake_connect),
        patch("pipeline.batch.lake_id_for_slug", return_value="lake-1"),
        patch("pipeline.batch.upsert_observation", return_value=True) as upsert,
        patch("pipeline.batch.refresh_staleness", return_value=False),
        patch("pipeline.stac_source.planetary_computer.sign", side_effect=lambda item: item),
    ):
        yield upsert


def _run(runner_name: str, source):
    runner = {"latest": run_latest, "backfill": lambda s, **kw: run_backfill(s, DAY, DAY, **kw)}[runner_name]
    with fake_db() as upsert:
        results = runner(source, lake_slugs=["shishper"])
    assert results[0].error is None and results[0].observations_written == 1
    upsert.assert_called_once()
    return upsert.call_args.args[1]


@pytest.mark.parametrize("name", list(PROVIDERS))
def test_every_source_tags_the_scenes_it_finds_with_its_own_provider_name(name):
    # CDSE's untagged default would store the same label, so this is checked on the scene
    # itself: the composite routes read_bands by it, and a custom label must not depend on a default.
    with fake_db():
        [scene] = make_source(name).find_recent_scenes((74.6, 36.39, 74.62, 36.41), limit=1)

    assert scene.provider == name


@pytest.mark.parametrize("runner", ["latest", "backfill"])
@pytest.mark.parametrize("name", list(PROVIDERS))
def test_a_source_used_directly_labels_its_own_observations(name, runner):
    _, scene_id, expected_source = PROVIDERS[name]

    obs = _run(runner, make_source(name))

    assert (obs.source, obs.scene_id) == (expected_source, scene_id)


@pytest.mark.parametrize("runner", ["latest", "backfill"])
@pytest.mark.parametrize("name", list(PROVIDERS))
def test_the_composite_labels_observations_with_the_provider_that_supplied_them(name, runner):
    _, scene_id, expected_source = PROVIDERS[name]
    manager = MultiProviderSceneSource([(name, lambda: make_source(name))], sleep=lambda s: None)

    obs = _run(runner, manager)

    assert (obs.source, obs.scene_id) == (expected_source, scene_id)


def test_composite_provider_names_match_what_each_source_class_tags_itself_with():
    # The composite re-tags scenes with its configured names. If those drifted from the
    # classes' own names, a source used directly and the same source in the composite would
    # store different labels.
    manager = build_default_source({"CDSE_CLIENT_ID": "id"})

    assert list(manager.health()) == [cdse_source.PROVIDER_NAME] + [
        PlanetaryComputerSource.PROVIDER_NAME,
        EarthSearchSource.PROVIDER_NAME,
    ]
    assert list(manager.health()) == list(PROVIDERS)


# --- the CLI the bug was reported against: `backfill --source ...` ----------------------------


@pytest.mark.parametrize(
    ("cli_source", "patch_target", "provider"),
    [
        ("planetary-computer", "pipeline.stac_source.PlanetaryComputerSource", "planetary-computer"),
        ("cdse", "pipeline.cdse_source.CdseSource", "cdse"),
    ],
)
def test_backfill_cli_stores_the_label_of_the_source_it_was_asked_to_use(cli_source, patch_target, provider):
    _, scene_id, expected_source = PROVIDERS[provider]
    with fake_db() as upsert, patch(patch_target, side_effect=lambda: make_source(provider)):
        exit_code = backfill.main(
            ["--start", "2026-07-20", "--end", "2026-07-20", "--lakes", "shishper", "--source", cli_source]
        )

    assert exit_code == 0
    obs = upsert.call_args.args[1]
    assert (obs.source, obs.scene_id) == (expected_source, scene_id)
    assert obs.run_id.startswith("backfill-")
