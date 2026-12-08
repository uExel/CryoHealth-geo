"""A lake-date measured by two providers (Issue #17): a fallback provider supplied the day,
then CDSE supplied the same day on a later run. The unique index is (lake, capturedAt,
source), so both rows are valid and both are stored. These tests pin the policy:

- storing never deletes or overwrites the other provider's row (provenance is preserved);
- hazard scoring counts the date once, from the highest-priority source, so the seasonal
  baseline is not weighted twice just because two providers measured the same day.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, date, datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pipeline.batch import run_latest
from pipeline.db import ObservationWrite, upsert_observation
from pipeline.hazard import seasonal_anomaly
from pipeline.hazard_batch import _observations, one_observation_per_date
from pipeline.source_manager import MultiProviderSceneSource, source_rank
from pipeline.stac_source import ProviderHTTPError, SceneRef, output_grid

CDSE = "sentinel2-cdse"
PC = "sentinel2-planetary-computer"
ES = "sentinel2-earth-search"


def _midnight(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)  # capturedAt is stored at midnight UTC


# --- policy: one row per date for scoring -------------------------------------------------


@pytest.mark.parametrize("order", ["fallback-first", "cdse-first"])
def test_a_fallback_row_and_a_cdse_row_for_the_same_date_count_once_as_the_cdse_value(order):
    day = date(2025, 7, 10)
    rows = [(day, 1.4, PC), (day, 1.0, CDSE)]
    if order == "cdse-first":
        rows.reverse()

    assert one_observation_per_date(rows) == [(day, 1.0)]  # CDSE wins whichever came first


def test_priority_is_cdse_then_planetary_computer_then_earth_search_then_unknown():
    day = date(2025, 7, 10)
    rows = [(day, 4.0, "sentinel2"), (day, 3.0, ES), (day, 2.0, PC)]

    assert one_observation_per_date(rows) == [(day, 2.0)]
    assert one_observation_per_date(rows[:2]) == [(day, 3.0)]  # Earth Search beats an unlabelled row
    assert [source_rank(s) for s in (CDSE, PC, ES, "sentinel2")] == [0, 1, 2, 3]


def test_dates_measured_once_are_untouched_and_the_result_is_sorted_by_date():
    rows = [(date(2025, 8, 1), 2.0, PC), (date(2025, 7, 1), 1.0, CDSE), (date(2025, 9, 1), 3.0, ES)]

    assert one_observation_per_date(rows) == [
        (date(2025, 7, 1), 1.0),
        (date(2025, 8, 1), 2.0),
        (date(2025, 9, 1), 3.0),
    ]


def test_unknown_sources_with_the_same_rank_are_chosen_by_name_not_by_row_order():
    day = date(2025, 7, 10)

    assert one_observation_per_date([(day, 1.0, "b"), (day, 2.0, "a")]) == [(day, 2.0)]
    assert one_observation_per_date([(day, 2.0, "a"), (day, 1.0, "b")]) == [(day, 2.0)]


# --- the actual query path ----------------------------------------------------------------


class _Cursor:
    def __init__(self, rows):
        self._rows, self.executed = rows, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        return self._rows


class _Conn:
    def __init__(self, rows):
        self.cursor_obj = _Cursor(rows)

    def cursor(self):
        return self.cursor_obj


def _rows_prior_july_with_a_duplicate():
    return [
        (_midnight(date(2025, 7, 10)), 1.4, PC),  # fallback measurement of 10 July
        (_midnight(date(2025, 7, 10)), 1.0, CDSE),  # CDSE measured the same day later
        (_midnight(date(2025, 7, 25)), 3.0, CDSE),
        (_midnight(date(2026, 7, 20)), 2.0, CDSE),
    ]


def test_observations_query_returns_each_date_once_and_keeps_both_rows_in_the_table(caplog):
    conn = _Conn(_rows_prior_july_with_a_duplicate())

    with caplog.at_level("INFO", logger="pipeline.hazard_batch"):
        result = _observations(conn, "lake-1", date(2026, 7, 21))

    assert result == [(date(2025, 7, 10), 1.0), (date(2025, 7, 25), 3.0), (date(2026, 7, 20), 2.0)]
    ((sql, _),) = conn.cursor_obj.executed
    assert "DELETE" not in sql.upper() and "UPDATE" not in sql.upper()  # read-only
    assert "source" in sql
    assert any("share a date" in r.getMessage() for r in caplog.records)  # the collapse is not silent


def test_the_seasonal_baseline_is_not_pulled_by_a_duplicated_date():
    rows = _rows_prior_july_with_a_duplicate()
    # What the old query would have fed hazard.py: every row, the duplicated day twice.
    uncollapsed = [(ts.date(), area) for ts, area, _ in rows]

    collapsed = _observations(_Conn(rows), "lake-1", date(2026, 7, 21))

    # latest = 2.0 on 2026-07-20; the July 2025 baseline is the mean of {10 Jul, 25 Jul}.
    assert seasonal_anomaly(collapsed, date(2026, 7, 21)) == pytest.approx(
        (2.0 - 2.0) / 2.0
    )  # mean(1.0, 3.0)
    assert seasonal_anomaly(uncollapsed, date(2026, 7, 21)) != pytest.approx(0.0)  # mean(1.4, 1.0, 3.0) = 1.8


# --- storing: the CDSE row is added next to the fallback row, nothing is overwritten ------------


def test_storing_a_cdse_row_for_a_date_that_has_a_fallback_row_adds_a_row_and_never_updates_or_deletes():
    day = date(2026, 7, 20)
    fallback = ObservationWrite("lake-1", day, 1.4, 0.1, "pc-scene", "run-1", source=PC)
    cdse = ObservationWrite("lake-1", day, 1.0, 0.1, "cdse-scene", "run-2", source=CDSE)
    conn = MagicMock()
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = ("new-row-id",)

    assert upsert_observation(conn, fallback) is True
    assert upsert_observation(conn, cdse) is True

    cursor = conn.cursor.return_value.__enter__.return_value
    statements = [call.args for call in cursor.execute.call_args_list]
    assert len(statements) == 2
    for sql, _params in statements:
        assert "DELETE" not in sql.upper() and "DO UPDATE" not in sql.upper()
        assert 'ON CONFLICT ("lakeId", "capturedAt", source) DO NOTHING' in " ".join(sql.split())
    assert [params[2] for _, params in statements] == [PC, CDSE]  # each row keeps its own source
    assert [params[5] for _, params in statements] == ["pc-scene", "cdse-scene"]


# --- end to end: day 1 falls back, day 2 CDSE answers --------------------------------------


@contextmanager
def _fake_connect():
    yield object()


class _Source:
    def __init__(self, provider, scene_id, *, fail_reads=False):
        self.provider, self.scene_id, self.fail_reads = provider, scene_id, fail_reads

    def _scene(self):
        return SceneRef(self.scene_id, date(2026, 7, 20), 5.0, {}, provider=self.provider)

    def find_recent_scenes(self, bbox, limit=12):
        return [self._scene()]

    def find_scenes_in_range(self, bbox, start, end):
        return [self._scene()]

    def read_bands(self, scene, bands, bbox):
        if self.fail_reads:
            raise ProviderHTTPError("503", 503)
        shape = output_grid(bbox).shape
        return {
            "B03": np.full(shape, 100, np.uint16),
            "B08": np.full(shape, 20, np.uint16),
            "SCL": np.full(shape, 6, np.uint16),
        }


def _run_once(cdse_down: bool):
    cdse = _Source("cdse", "cdse-scene", fail_reads=cdse_down)
    pc = _Source("planetary-computer", "pc-scene")
    manager = MultiProviderSceneSource(
        [("cdse", lambda: cdse), ("planetary-computer", lambda: pc)], sleep=lambda s: None
    )
    with (
        patch("pipeline.batch.connect", _fake_connect),
        patch("pipeline.batch.lake_id_for_slug", return_value="lake-1"),
        patch("pipeline.batch.upsert_observation", return_value=True) as upsert,
        patch("pipeline.batch.refresh_staleness", return_value=False),
    ):
        run_latest(manager, lake_slugs=["shishper"])
    return upsert.call_args.args[1]


def test_a_cdse_row_after_a_fallback_row_for_the_same_date_keeps_each_rows_own_provenance():
    first = _run_once(cdse_down=True)  # CDSE reads fail: Planetary Computer supplies the day
    second = _run_once(cdse_down=False)  # a later run: CDSE supplies the same day

    assert first.captured_at == second.captured_at == date(2026, 7, 20)
    assert (first.source, first.scene_id) == (PC, "pc-scene")
    assert (second.source, second.scene_id) == (CDSE, "cdse-scene")  # stored, not skipped or merged
    # ...and scoring sees that date once, from CDSE:
    both = [(first.captured_at, 1.4, first.source), (second.captured_at, 1.0, second.source)]
    assert one_observation_per_date(both) == [(date(2026, 7, 20), 1.0)]
