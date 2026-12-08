"""MultiProviderSceneSource tests (Issue #17) — fully offline: providers are in-memory fakes
raising the same errors the real ones do (HTTP 503/429 via requests/pystac/CDSE types), the
backoff sleep and the breaker clock are injected, so nothing here waits or touches a network.

Acceptance criteria covered:
- "switches to the secondary provider without unhandled exceptions": the failover, retry,
  read_bands and run_latest end-to-end tests.
- "metrics log provider health and failover events": the caplog and health() tests.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from datetime import date
from unittest.mock import patch

import numpy as np
import pytest
import requests
from pystac_client.exceptions import APIError
from rasterio.errors import RasterioIOError

from pipeline.batch import run_backfill, run_latest
from pipeline.cdse_source import CdseAuthError
from pipeline.db import ObservationWrite
from pipeline.source_manager import (
    AllProvidersFailedError,
    CircuitBreaker,
    CircuitState,
    MultiProviderSceneSource,
    build_default_source,
    is_transient,
    observation_source,
)
from pipeline.stac_source import ProviderHTTPError, SceneRef, output_grid

BBOX = (74.6, 36.39, 74.62, 36.41)
GRID_SHAPE = output_grid(BBOX).shape
DAY = date(2026, 7, 20)
LOGGER = "pipeline.source_manager"


def http_error(status: int) -> ProviderHTTPError:
    return ProviderHTTPError(f"provider request failed ({status})", status)


def requests_http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} error", response=response)


def scene(scene_id: str, day: date = DAY, cloud: float = 5.0) -> SceneRef:
    return SceneRef(scene_id=scene_id, captured_at=day, cloud_cover_pct=cloud, assets={})


def good_bands(value: float = 1.0) -> dict[str, np.ndarray]:
    """Bands on the AOI's output grid, in the contract's dtype (all-water, cloud-free)."""
    return {
        "B03": np.full(GRID_SHAPE, int(100 * value), dtype=np.uint16),
        "B08": np.full(GRID_SHAPE, 20, dtype=np.uint16),
        "SCL": np.full(GRID_SHAPE, 6, dtype=np.uint16),
    }


class FakeProvider:
    """A SceneSource that raises `*_error` for the first `*_failures` calls (forever when
    `*_failures` is None) and otherwise returns its scenes / bands."""

    def __init__(
        self,
        scenes: list[SceneRef] | None = None,
        *,
        find_error: Exception | None = None,
        find_failures: int | None = None,
        read_error: Exception | None = None,
        read_failures: int | None = None,
        bands: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.scenes = scenes if scenes is not None else []
        self.find_error, self.find_failures = find_error, find_failures
        self.read_error, self.read_failures = read_error, read_failures
        self.bands = bands if bands is not None else good_bands()
        self.find_calls: list[tuple] = []
        self.read_calls: list[SceneRef] = []

    @staticmethod
    def _maybe_raise(error: Exception | None, failures: int | None, calls: int) -> None:
        if error is not None and (failures is None or calls <= failures):
            raise error

    def find_recent_scenes(self, bbox, limit=12):
        self.find_calls.append(("recent", bbox, limit))
        self._maybe_raise(self.find_error, self.find_failures, len(self.find_calls))
        return list(self.scenes)

    def find_scenes_in_range(self, bbox, start, end):
        self.find_calls.append(("range", bbox, start, end))
        self._maybe_raise(self.find_error, self.find_failures, len(self.find_calls))
        return list(self.scenes)

    def read_bands(self, scene, bands, bbox):
        self.read_calls.append(scene)
        self._maybe_raise(self.read_error, self.read_failures, len(self.read_calls))
        return self.bands


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def build(*named_sources, **kwargs):
    """-> (manager, sleeps, clock). Backoff sleeps are recorded, never waited."""
    sleeps: list[float] = []
    clock = Clock()
    providers = [(name, (lambda s=source: s)) for name, source in named_sources]
    manager = MultiProviderSceneSource(providers, sleep=sleeps.append, clock=clock, **kwargs)
    return manager, sleeps, clock


def events(caplog, name: str) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.getMessage().startswith(name)]


# --- CircuitBreaker ---------------------------------------------------------------------


def test_breaker_opens_after_consecutive_failures_and_blocks_requests():
    clock = Clock()
    breaker = CircuitBreaker("p", failure_threshold=3, cooldown_seconds=60, clock=clock)

    for _ in range(2):
        breaker.record_failure()
    assert breaker.state is CircuitState.CLOSED
    assert breaker.allow_request()

    breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
    assert not breaker.allow_request()


def test_breaker_success_resets_the_consecutive_failure_count():
    breaker = CircuitBreaker("p", failure_threshold=3, cooldown_seconds=60, clock=Clock())
    breaker.record_failure()
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.state is CircuitState.CLOSED  # 2 + 2 failures, never 3 in a row


def test_breaker_goes_half_open_after_cooldown_and_lets_exactly_one_probe_through():
    clock = Clock()
    breaker = CircuitBreaker("p", failure_threshold=1, cooldown_seconds=60, clock=clock)
    breaker.record_failure()

    clock.advance(59)
    assert breaker.state is CircuitState.OPEN
    clock.advance(1)
    assert breaker.state is CircuitState.HALF_OPEN

    assert breaker.allow_request() is True  # the probe
    assert breaker.allow_request() is False  # nobody else until the probe resolves


def test_breaker_closes_when_the_probe_succeeds():
    clock = Clock()
    breaker = CircuitBreaker("p", failure_threshold=1, cooldown_seconds=60, clock=clock)
    breaker.record_failure()
    clock.advance(60)
    assert breaker.allow_request()

    breaker.record_success()

    assert breaker.state is CircuitState.CLOSED
    assert breaker.consecutive_failures == 0
    assert breaker.allow_request()


def test_breaker_reopens_for_a_full_cooldown_when_the_probe_fails():
    clock = Clock()
    breaker = CircuitBreaker("p", failure_threshold=1, cooldown_seconds=60, clock=clock)
    breaker.record_failure()
    clock.advance(60)
    assert breaker.allow_request()

    breaker.record_failure()

    assert breaker.state is CircuitState.OPEN
    clock.advance(59)
    assert breaker.state is CircuitState.OPEN  # cooldown restarted from the failed probe
    clock.advance(1)
    assert breaker.state is CircuitState.HALF_OPEN


def test_breaker_rejects_a_threshold_below_one():
    with pytest.raises(ValueError):
        CircuitBreaker("p", failure_threshold=0)


# --- transient vs permanent errors -------------------------------------------------------


def _api_error(status: int) -> APIError:
    error = APIError("boom")
    error.status_code = status
    return error


@pytest.mark.parametrize(
    "exc",
    [
        http_error(429),
        http_error(503),
        http_error(502),
        http_error(504),
        http_error(408),
        requests_http_error(429),
        requests_http_error(503),
        _api_error(503),
        CdseAuthError("token request failed (503)", 503),
        requests.Timeout("timed out"),
        requests.ConnectionError("connection reset"),
        TimeoutError("timed out"),
        RasterioIOError("HTTP error reading COG"),
    ],
)
def test_transient_errors_are_retried(exc):
    assert is_transient(exc) is True


@pytest.mark.parametrize(
    "exc",
    [
        http_error(400),
        http_error(401),
        http_error(404),
        requests_http_error(403),
        _api_error(404),
        CdseAuthError("token request failed (401)", 401),
        CdseAuthError("CDSE_CLIENT_ID must be set"),
        KeyError("B03"),
        ValueError("bad"),
    ],
)
def test_permanent_errors_are_not_retried(exc):
    assert is_transient(exc) is False


# --- find_*: retry, failover, breaker ----------------------------------------------------


def test_healthy_primary_serves_the_request_and_scenes_are_tagged_with_it(caplog):
    primary = FakeProvider([scene("s1")])
    secondary = FakeProvider([scene("other")])
    manager, sleeps, _ = build(("primary", primary), ("secondary", secondary))

    with caplog.at_level(logging.INFO, logger=LOGGER):
        found = manager.find_recent_scenes(BBOX, limit=5)

    assert [s.scene_id for s in found] == ["s1"]
    assert found[0].provider == "primary"
    assert primary.find_calls == [("recent", BBOX, 5)]
    assert secondary.find_calls == []
    assert sleeps == []
    assert events(caplog, "provider_failover") == []


def test_find_scenes_in_range_passes_the_range_through():
    primary = FakeProvider([scene("s1")])
    manager, _, _ = build(("primary", primary))

    manager.find_scenes_in_range(BBOX, date(2026, 1, 1), date(2026, 2, 1))

    assert primary.find_calls == [("range", BBOX, date(2026, 1, 1), date(2026, 2, 1))]


def test_transient_503_is_retried_with_exponential_backoff_on_the_same_provider():
    primary = FakeProvider([scene("s1")], find_error=http_error(503), find_failures=2)
    secondary = FakeProvider([scene("other")])
    manager, sleeps, _ = build(("primary", primary), ("secondary", secondary))

    found = manager.find_recent_scenes(BBOX)

    assert found[0].provider == "primary"  # recovered on attempt 3, no failover
    assert len(primary.find_calls) == 3
    assert sleeps == [1.0, 2.0]
    assert secondary.find_calls == []
    assert manager.health()["primary"]["consecutive_failures"] == 0


def test_backoff_doubles_each_attempt_and_is_capped():
    primary = FakeProvider(find_error=http_error(503))
    secondary = FakeProvider([scene("s")])
    manager, sleeps, _ = build(
        ("primary", primary),
        ("secondary", secondary),
        max_attempts=5,
        backoff_base_seconds=1.0,
        backoff_max_seconds=5.0,
    )

    manager.find_recent_scenes(BBOX)

    assert sleeps == [1.0, 2.0, 4.0, 5.0]  # 8 capped to 5; no sleep after the last attempt


@pytest.mark.parametrize(
    "error", [http_error(503), http_error(429), requests_http_error(429), _api_error(503)]
)
def test_persistent_transient_failure_falls_over_to_the_secondary(error, caplog):
    primary = FakeProvider(find_error=error)
    secondary = FakeProvider([scene("s2")])
    manager, sleeps, _ = build(("primary", primary), ("secondary", secondary))

    with caplog.at_level(logging.INFO, logger=LOGGER):
        found = manager.find_recent_scenes(BBOX)

    assert [(s.scene_id, s.provider) for s in found] == [("s2", "secondary")]
    assert len(primary.find_calls) == 3  # retried to exhaustion first
    assert sleeps == [1.0, 2.0]
    assert manager.health()["primary"]["failures"] == 1  # one failed operation, not three attempts

    failover = events(caplog, "provider_failover")
    assert len(failover) == 1
    assert "from=primary" in failover[0].getMessage() and "to=secondary" in failover[0].getMessage()
    assert len(events(caplog, "provider_retry")) == 2
    assert len(events(caplog, "provider_failure")) == 1


def test_permanent_error_fails_over_immediately_without_retrying():
    primary = FakeProvider(find_error=CdseAuthError("token request failed (401)", 401))
    secondary = FakeProvider([scene("s2")])
    manager, sleeps, _ = build(("primary", primary), ("secondary", secondary))

    found = manager.find_recent_scenes(BBOX)

    assert found[0].provider == "secondary"
    assert len(primary.find_calls) == 1
    assert sleeps == []


def test_chain_falls_through_to_the_third_provider():
    first = FakeProvider(find_error=http_error(503))
    second = FakeProvider(find_error=http_error(429))
    third = FakeProvider([scene("s3")])
    manager, _, _ = build(("cdse", first), ("pc", second), ("earth-search", third))

    found = manager.find_recent_scenes(BBOX)

    assert [(s.scene_id, s.provider) for s in found] == [("s3", "earth-search")]


def test_all_providers_failing_raises_one_controlled_error_naming_each_failure():
    manager, _, _ = build(
        ("primary", FakeProvider(find_error=http_error(503))),
        ("secondary", FakeProvider(find_error=http_error(429))),
    )

    with pytest.raises(AllProvidersFailedError) as excinfo:
        manager.find_recent_scenes(BBOX)

    assert set(excinfo.value.errors) == {"primary", "secondary"}
    assert "503" in excinfo.value.errors["primary"]
    assert "429" in excinfo.value.errors["secondary"]
    assert "find_recent_scenes" in str(excinfo.value)


def test_an_empty_result_is_a_success_not_a_failure():
    primary = FakeProvider([])  # e.g. indexing lag: reachable, nothing new yet
    secondary = FakeProvider([scene("s2")])
    manager, _, _ = build(("primary", primary), ("secondary", secondary))

    assert manager.find_recent_scenes(BBOX) == []
    assert secondary.find_calls == []
    assert manager.health()["primary"]["failures"] == 0


def test_breaker_opens_then_skips_the_provider_until_cooldown_then_recovers(caplog):
    primary = FakeProvider([scene("s1")], find_error=http_error(503), find_failures=9)  # 3 ops x 3 attempts
    secondary = FakeProvider([scene("s2")])
    manager, _, clock = build(
        ("primary", primary), ("secondary", secondary), failure_threshold=3, cooldown_seconds=60
    )

    with caplog.at_level(logging.INFO, logger=LOGGER):
        for _ in range(3):
            assert manager.find_recent_scenes(BBOX)[0].provider == "secondary"
        assert manager.health()["primary"]["state"] == "open"
        assert len(events(caplog, "circuit_open")) == 1

        primary_calls = len(primary.find_calls)
        assert manager.find_recent_scenes(BBOX)[0].provider == "secondary"
        assert len(primary.find_calls) == primary_calls  # skipped, not even tried
        assert len(events(caplog, "provider_skipped")) == 1

        clock.advance(60)  # cooldown over: the next call is the half-open probe
        found = manager.find_recent_scenes(BBOX)

    assert found[0].provider == "primary"  # primary has recovered (its 9 failures are used up)
    assert manager.health()["primary"]["state"] == "closed"
    assert len(events(caplog, "circuit_half_open")) == 1
    assert len(events(caplog, "circuit_closed")) == 1


def test_a_provider_that_cannot_even_be_constructed_fails_over_and_is_retried_later():
    secondary = FakeProvider([scene("s2")])
    attempts = {"n": 0}

    def flaky_factory():  # e.g. Client.open() hits a STAC root that is down
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise http_error(503)
        return FakeProvider([scene("s1")])

    sleeps: list[float] = []
    manager = MultiProviderSceneSource(
        [("primary", flaky_factory), ("secondary", lambda: secondary)],
        sleep=sleeps.append,
        clock=Clock(),
    )

    assert manager.find_recent_scenes(BBOX)[0].provider == "secondary"
    assert manager.find_recent_scenes(BBOX)[0].provider == "primary"  # built on a later call
    assert attempts["n"] == 4


def test_constructor_validation():
    with pytest.raises(ValueError, match="unique"):
        MultiProviderSceneSource([("a", FakeProvider), ("a", FakeProvider)])
    with pytest.raises(ValueError, match="max_attempts"):
        MultiProviderSceneSource([("a", FakeProvider)], max_attempts=0)


# --- read_bands: routing and failover ---------------------------------------------------


def test_read_bands_goes_to_the_provider_that_supplied_the_scene():
    primary = FakeProvider(find_error=http_error(503), bands=good_bands(1.0))
    secondary = FakeProvider([scene("s2")], bands=good_bands(2.0))
    manager, _, _ = build(("primary", primary), ("secondary", secondary))
    found = manager.find_recent_scenes(BBOX)  # primary is down, so this scene is secondary's
    assert found[0].provider == "secondary"

    bands = manager.read_bands(found[0], ["B03", "B08", "SCL"], BBOX)

    assert secondary.read_calls == [found[0]]
    assert primary.read_calls == []
    assert bands["B03"][0, 0] == 200.0


def test_read_bands_fails_over_to_the_same_day_scene_on_another_provider(caplog):
    primary = FakeProvider([scene("p-scene")], read_error=http_error(503))
    secondary = FakeProvider(
        [scene("other-day", date(2026, 7, 1)), scene("s-scene", DAY, cloud=3.0)], bands=good_bands(2.0)
    )
    manager, sleeps, _ = build(("primary", primary), ("secondary", secondary))
    found = manager.find_recent_scenes(BBOX)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        bands = manager.read_bands(found[0], ["B03", "B08", "SCL"], BBOX)

    assert bands["B03"][0, 0] == 200.0  # pixels came from the secondary
    assert len(primary.read_calls) == 3 and sleeps == [1.0, 2.0]
    assert secondary.find_calls[-1] == ("range", BBOX, DAY, DAY)  # same-day lookup
    assert [s.scene_id for s in secondary.read_calls] == ["s-scene"]  # not the other day's scene
    failover = events(caplog, "provider_failover")
    assert len(failover) == 1 and "op=read_bands" in failover[0].getMessage()


def test_read_bands_skips_the_supplying_provider_when_its_circuit_is_open():
    primary = FakeProvider([scene("p-scene")], read_error=http_error(503))
    secondary = FakeProvider([scene("s-scene")])
    manager, _, _ = build(("primary", primary), ("secondary", secondary), failure_threshold=1)
    found = manager.find_recent_scenes(BBOX)

    manager.read_bands(found[0], ["B03", "B08", "SCL"], BBOX)  # trips primary's breaker
    reads_before = len(primary.read_calls)
    manager.read_bands(found[0], ["B03", "B08", "SCL"], BBOX)

    assert len(primary.read_calls) == reads_before


def test_read_bands_when_no_provider_has_the_scene_raises_the_controlled_error():
    primary = FakeProvider([scene("p-scene")], read_error=http_error(503))
    secondary = FakeProvider([])  # answers fine, has nothing for that day
    manager, _, _ = build(("primary", primary), ("secondary", secondary))
    found = manager.find_recent_scenes(BBOX)

    with pytest.raises(AllProvidersFailedError) as excinfo:
        manager.read_bands(found[0], ["B03", "B08", "SCL"], BBOX)

    assert "no scene for 2026-07-20" in excinfo.value.errors["secondary"]
    assert manager.health()["secondary"]["failures"] == 0  # absent scene is not a health problem


def test_read_bands_rejects_a_scene_that_did_not_come_from_this_source():
    manager, _, _ = build(("primary", FakeProvider()))

    with pytest.raises(ValueError, match="not one of"):
        manager.read_bands(scene("loose"), ["B03"], BBOX)


def _zeros(shape=GRID_SHAPE, dtype=np.uint16):
    return np.zeros(shape, dtype=dtype)


@pytest.mark.parametrize(
    "bad_bands",
    [
        {"B03": _zeros(), "B08": _zeros()},  # SCL missing
        {"B03": _zeros(), "B08": _zeros((223, 180)), "SCL": _zeros()},  # bands on different grids
        {"B03": _zeros((16,)), "B08": _zeros((16,)), "SCL": _zeros((16,))},  # not 2-D
        {
            "B03": _zeros((4, 4)),
            "B08": _zeros((4, 4)),
            "SCL": _zeros((4, 4)),
        },  # consistent, but not the AOI grid
        {"B03": _zeros(dtype=np.float64), "B08": _zeros(), "SCL": _zeros()},  # wrong dtype
    ],
    ids=["missing-band", "mixed-grids", "not-2d", "wrong-grid", "wrong-dtype"],
)
def test_bands_that_break_the_scene_source_contract_count_as_a_provider_failure(bad_bands):
    primary = FakeProvider([scene("p-scene")], bands=bad_bands)
    secondary = FakeProvider([scene("s-scene")], bands=good_bands(2.0))
    manager, sleeps, _ = build(("primary", primary), ("secondary", secondary))
    found = manager.find_recent_scenes(BBOX)

    bands = manager.read_bands(found[0], ["B03", "B08", "SCL"], BBOX)

    assert bands["B03"][0, 0] == 200.0
    assert sleeps == []  # a contract violation is permanent, not retried
    assert manager.health()["primary"]["failures"] == 1


# --- provenance: which scene/provider actually supplied the pixels -----------------------------


def test_read_scene_returns_the_requested_scene_when_its_provider_supplies_the_pixels():
    primary = FakeProvider([scene("p-scene")])
    manager, _, _ = build(("primary", primary), ("secondary", FakeProvider([scene("s-scene")])))
    found = manager.find_recent_scenes(BBOX)

    _, supplier = manager.read_scene(found[0], ["B03", "B08", "SCL"], BBOX)

    assert supplier == found[0]
    assert (supplier.scene_id, supplier.provider) == ("p-scene", "primary")


def test_read_scene_names_the_provider_and_scene_that_actually_supplied_the_pixels_after_failover():
    primary = FakeProvider([scene("p-scene")], read_error=http_error(503))
    secondary = FakeProvider([scene("s-scene")], bands=good_bands(2.0))
    manager, _, _ = build(("primary", primary), ("secondary", secondary))
    found = manager.find_recent_scenes(BBOX)
    assert found[0].provider == "primary"  # what the caller was handed

    bands, supplier = manager.read_scene(found[0], ["B03", "B08", "SCL"], BBOX)

    assert bands["B03"][0, 0] == 200.0  # the secondary's pixels...
    assert (supplier.scene_id, supplier.provider) == ("s-scene", "secondary")  # ...and its identity
    assert supplier.captured_at == found[0].captured_at


def test_observation_source_label_is_derived_from_the_supplying_provider():
    assert observation_source(scene("x")) is None  # untagged scene: caller keeps its default
    assert observation_source(SceneRef("x", DAY, 1.0, {}, provider="cdse")) == "sentinel2-cdse"
    assert (
        observation_source(SceneRef("x", DAY, 1.0, {}, provider="earth-search")) == "sentinel2-earth-search"
    )


@contextmanager
def _fake_connect():
    yield object()


def _run_with_fake_db(runner, source, **kwargs):
    with (
        patch("pipeline.batch.connect", _fake_connect),
        patch("pipeline.batch.lake_id_for_slug", return_value="lake-1"),
        patch("pipeline.batch.upsert_observation", return_value=True) as upsert,
        patch("pipeline.batch.refresh_staleness", return_value=False),
    ):
        results = runner(source, lake_slugs=["shishper"], **kwargs)
    return results, upsert


def _stored(upsert) -> ObservationWrite:
    upsert.assert_called_once()
    return upsert.call_args.args[1]


def test_stored_observation_names_the_primary_when_it_supplied_the_pixels():
    manager, _, _ = build(("cdse", FakeProvider([scene("p-scene")])), ("planetary-computer", FakeProvider()))

    _, upsert = _run_with_fake_db(run_latest, manager)

    stored = _stored(upsert)
    assert (stored.scene_id, stored.source) == ("p-scene", "sentinel2-cdse")  # the label rows always had


def test_stored_observation_names_the_fallback_after_read_bands_failover_in_run_latest():
    primary = FakeProvider([scene("p-scene")], read_error=http_error(503))
    secondary = FakeProvider([scene("s-scene")])
    manager, _, _ = build(("cdse", primary), ("planetary-computer", secondary))

    results, upsert = _run_with_fake_db(run_latest, manager)

    stored = _stored(upsert)
    assert results[0].error is None
    assert (stored.scene_id, stored.source) == ("s-scene", "sentinel2-planetary-computer")
    assert stored.captured_at == DAY


def test_stored_observation_names_the_fallback_after_read_bands_failover_in_run_backfill():
    primary = FakeProvider([scene("p-scene")], read_error=http_error(429))
    secondary = FakeProvider([scene("s-scene")])
    manager, _, _ = build(("cdse", primary), ("earth-search", secondary))

    _, upsert = _run_with_fake_db(run_backfill, manager, start=date(2026, 7, 1), end=date(2026, 7, 31))

    stored = _stored(upsert)
    assert (stored.scene_id, stored.source) == ("s-scene", "sentinel2-earth-search")


def test_a_plain_non_composite_source_is_stored_exactly_as_before():
    plain = FakeProvider([scene("only-scene")])  # no provider tag, no read_scene

    _, upsert = _run_with_fake_db(run_latest, plain)

    stored = _stored(upsert)
    assert (stored.scene_id, stored.source) == ("only-scene", "sentinel2-cdse")  # ObservationWrite's default


# --- health / metrics log -----------------------------------------------------------------


def test_health_reports_state_counters_and_last_error_per_provider():
    primary = FakeProvider(find_error=http_error(503))
    secondary = FakeProvider([scene("s2")])
    manager, _, _ = build(("primary", primary), ("secondary", secondary), failure_threshold=1)
    manager.find_recent_scenes(BBOX)

    health = manager.health()

    assert health["primary"]["state"] == "open"
    assert health["primary"]["failures"] == 1 and health["primary"]["successes"] == 0
    assert "503" in health["primary"]["last_error"]
    assert health["primary"]["last_success_at"] is None
    assert health["secondary"]["state"] == "closed"
    assert health["secondary"]["successes"] == 1
    assert health["secondary"]["last_success_at"] is not None
    assert health["secondary"]["last_error"] is None


def test_log_health_emits_one_line_per_provider(caplog):
    manager, _, _ = build(("primary", FakeProvider([scene("s")])), ("secondary", FakeProvider()))
    manager.find_recent_scenes(BBOX)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        manager.log_health()

    lines = [m for m in (r.getMessage() for r in caplog.records) if m.startswith("provider_health")]
    assert len(lines) == 2
    assert "provider=primary state=closed successes=1" in lines[0]
    assert "provider=secondary state=closed successes=0" in lines[1]


# --- end to end through batch.run_latest ---------------------------------------------------


def _run_latest_with_fake_db(source):
    return _run_with_fake_db(run_latest, source)


def test_run_latest_keeps_writing_observations_when_the_primary_provider_is_down():
    primary = FakeProvider(find_error=http_error(503))
    secondary = FakeProvider([scene("s2")])
    manager, _, _ = build(("cdse", primary), ("planetary-computer", secondary))

    results, upsert = _run_latest_with_fake_db(manager)

    assert results[0].error is None
    assert results[0].observations_written == 1
    assert upsert.call_args.args[1].scene_id == "s2"


def test_run_latest_survives_the_primary_failing_mid_read():
    primary = FakeProvider([scene("p-scene")], read_error=http_error(429))
    secondary = FakeProvider([scene("s-scene")])
    manager, _, _ = build(("cdse", primary), ("planetary-computer", secondary))

    results, _ = _run_latest_with_fake_db(manager)

    assert results[0].error is None
    assert results[0].observations_written == 1


def test_run_latest_records_a_lake_error_instead_of_crashing_when_every_provider_is_down():
    manager, _, _ = build(
        ("cdse", FakeProvider(find_error=http_error(503))),
        ("planetary-computer", FakeProvider(find_error=http_error(429))),
        ("earth-search", FakeProvider(find_error=requests.Timeout("timed out"))),
    )

    results, upsert = _run_latest_with_fake_db(manager)

    assert results[0].observations_written == 0
    assert "all scene providers failed" in results[0].error
    assert "cdse" in results[0].error and "earth-search" in results[0].error
    upsert.assert_not_called()


# --- default wiring ---------------------------------------------------------------------------


def test_default_source_chain_is_cdse_then_planetary_computer_then_earth_search():
    manager = build_default_source({"CDSE_CLIENT_ID": "id"})

    assert list(manager.health()) == ["cdse", "planetary-computer", "earth-search"]


def test_default_source_without_cdse_credentials_starts_at_planetary_computer(caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        manager = build_default_source({})

    assert list(manager.health()) == ["planetary-computer", "earth-search"]
    assert any("CDSE_CLIENT_ID not set" in r.getMessage() for r in caplog.records)
