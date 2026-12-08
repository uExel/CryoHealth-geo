"""pipeline/hazard.py is pure math (no I/O) — see docs/HAZARD_METHODOLOGY.md for the
weights/thresholds these tests exercise. Every assertion here should also make sense
read against that doc; the two are meant to be kept in lockstep."""

from __future__ import annotations

from datetime import date

import pytest

from pipeline.hazard import (
    STALE_AFTER_DAYS,
    WEIGHTS,
    LakeStaticInputs,
    compute_hazard_score,
    growth_rate,
    input_coverage,
    observation_freshness,
    seasonal_anomaly,
    tier_for_score,
)


def test_weights_sum_to_one():
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)


def test_growth_rate_computes_fractional_change_between_nearest_observations():
    obs = [(date(2026, 6, 1), 1.0), (date(2026, 7, 1), 1.5)]
    rate = growth_rate(obs, as_of=date(2026, 7, 1), window_days=30)
    assert rate == pytest.approx(0.5)


def test_growth_rate_is_none_without_an_observation_near_the_window_start():
    obs = [(date(2026, 7, 1), 1.5)]
    assert growth_rate(obs, as_of=date(2026, 7, 1), window_days=30) is None


def test_growth_rate_is_none_without_a_latest_observation_on_or_before_as_of():
    obs = [(date(2026, 8, 1), 1.5)]  # only observation is in the future relative to as_of
    assert growth_rate(obs, as_of=date(2026, 7, 1), window_days=30) is None


def test_seasonal_anomaly_compares_against_other_years_same_month():
    obs = [
        (date(2024, 7, 15), 1.0),
        (date(2025, 7, 15), 1.0),
        (date(2026, 7, 15), 1.4),
    ]
    anomaly = seasonal_anomaly(obs, as_of=date(2026, 7, 15))
    assert anomaly == pytest.approx(0.4)  # 1.4 vs baseline mean(1.0, 1.0) = 1.0


def test_seasonal_anomaly_is_none_without_another_years_data_for_the_month():
    obs = [(date(2026, 7, 15), 1.4)]
    assert seasonal_anomaly(obs, as_of=date(2026, 7, 15)) is None


def test_tier_for_score_picks_the_highest_threshold_met():
    assert tier_for_score(0.0) == "normal"
    assert tier_for_score(0.24) == "normal"
    assert tier_for_score(0.25) == "watch"
    assert tier_for_score(0.44) == "watch"
    assert tier_for_score(0.45) == "high"
    assert tier_for_score(0.64) == "high"
    assert tier_for_score(0.65) == "critical"
    assert tier_for_score(1.0) == "critical"


def test_compute_hazard_score_worst_case_inputs_reach_critical():
    # Rapid growth, moraine dam, glacier contact, steep slope, real GLOF history —
    # every component maxed out should land at or above the critical threshold.
    obs = [(date(2026, 4, 1), 1.0), (date(2026, 7, 1), 2.0)]  # +100% over ~90d
    static = LakeStaticInputs(dam_type="moraine", glacier_contact=True, historical_glof=True)
    result = compute_hazard_score(obs, static, slope_deg=40.0, as_of=date(2026, 7, 1))
    assert result.tier == "critical"
    assert result.score >= 0.65


def test_compute_hazard_score_best_case_inputs_stay_normal():
    # No growth signal available, bedrock dam, no glacier contact, flat terrain, no
    # GLOF history — nothing here should push the score into an elevated tier.
    obs = [(date(2026, 7, 1), 1.0)]
    static = LakeStaticInputs(dam_type="bedrock", glacier_contact=False, historical_glof=False)
    result = compute_hazard_score(obs, static, slope_deg=0.0, as_of=date(2026, 7, 1))
    assert result.tier == "normal"


def test_compute_hazard_score_components_are_self_contained_for_reproducibility():
    obs = [(date(2026, 6, 1), 1.0), (date(2026, 7, 1), 1.2)]
    static = LakeStaticInputs(dam_type="ice", glacier_contact=True, historical_glof=False)
    result = compute_hazard_score(obs, static, slope_deg=20.0, as_of=date(2026, 7, 1))

    assert result.components["weights"] == WEIGHTS
    assert "tier_thresholds" in result.components
    assert result.components["raw_inputs"]["dam_type"] == "ice"
    assert result.components["raw_inputs"]["slope_deg"] == 20.0
    assert set(result.components["normalized_risks"]) == set(WEIGHTS)


def test_compute_hazard_score_includes_exposure_without_affecting_tier():
    obs = [(date(2026, 7, 1), 1.0)]
    static = LakeStaticInputs(dam_type="bedrock", glacier_contact=False, historical_glof=False)
    exposure = {"population_within_buffer": 12345.6}

    without = compute_hazard_score(obs, static, slope_deg=0.0, as_of=date(2026, 7, 1))
    with_exposure = compute_hazard_score(
        obs, static, slope_deg=0.0, as_of=date(2026, 7, 1), exposure=exposure
    )

    assert with_exposure.score == without.score
    assert with_exposure.tier == without.tier
    assert with_exposure.components["exposure"] == exposure


# --- confidence: informational data-quality indicator, never affects score/tier ---


def test_stale_after_days_matches_the_db_staleness_rule():
    from pipeline.db import STALE_AFTER_DAYS as DB_STALE_AFTER_DAYS

    assert STALE_AFTER_DAYS == DB_STALE_AFTER_DAYS


def test_input_coverage_is_full_with_every_signal_and_a_known_dam_type():
    assert input_coverage(0.1, 0.2, 0.05, "moraine") == pytest.approx(1.0)


def test_input_coverage_drops_by_each_missing_signals_weight():
    # no 90d window: half of area_growth's weight; no seasonal baseline; unknown dam type
    assert input_coverage(0.1, None, 0.05, "moraine") == pytest.approx(1.0 - WEIGHTS["area_growth"] / 2)
    assert input_coverage(0.1, 0.2, None, "moraine") == pytest.approx(1.0 - WEIGHTS["seasonal_anomaly"])
    assert input_coverage(0.1, 0.2, 0.05, "unknown") == pytest.approx(1.0 - WEIGHTS["dam_type"])
    assert input_coverage(0.1, 0.2, 0.05, "typo") == pytest.approx(1.0 - WEIGHTS["dam_type"])


def test_observation_freshness_full_then_linear_decay_then_zero():
    as_of = date(2026, 7, 1)
    assert observation_freshness([(date(2026, 6, 20), 1.0)], as_of) == (1.0, 11)
    mid, age = observation_freshness([(date(2026, 5, 17), 1.0)], as_of)  # 45 days old
    assert age == 45 and mid == pytest.approx(1 / 3)
    assert observation_freshness([(date(2026, 4, 1), 1.0)], as_of)[0] == 0.0


def test_observation_freshness_with_no_observation_is_zero_not_fresh():
    assert observation_freshness([], date(2026, 7, 1)) == (0.0, None)


def _static():
    return LakeStaticInputs(dam_type="moraine", glacier_contact=True, historical_glof=False)


def test_confidence_is_stored_with_both_factors_and_a_not_statistical_note():
    obs = [(date(2026, 6, 1), 1.0), (date(2026, 7, 1), 1.5)]
    conf = compute_hazard_score(obs, _static(), 20.0, date(2026, 7, 1)).components["confidence"]
    assert conf["value"] == pytest.approx(conf["input_coverage"] * conf["freshness"])
    assert conf["freshness"] == 1.0 and conf["latest_observation_age_days"] == 0
    assert conf["method"] == "input_coverage_x_freshness_v1"
    assert "NOT a statistical" in conf["note"]


# Keys CryoHealth-api reads from components.confidence (ConfidenceComponent in its
# src/lakes/lakes.service.ts). A rename here silently turns the API's field into null.
API_CONFIDENCE_KEYS = {
    "value", "method", "input_coverage", "freshness", "latest_observation_age_days", "note",
}


def test_confidence_block_carries_every_key_cryohealth_api_reads():
    obs = [(date(2026, 6, 1), 1.0), (date(2026, 7, 1), 1.5)]
    conf = compute_hazard_score(obs, _static(), 20.0, date(2026, 7, 1)).components["confidence"]
    assert API_CONFIDENCE_KEYS <= conf.keys()


def test_confidence_never_changes_score_or_tier():
    as_of = date(2026, 7, 1)
    fresh = [(date(2026, 6, 1), 1.0), (date(2026, 7, 1), 1.5)]
    stale_view = compute_hazard_score(fresh, _static(), 20.0, date(2026, 9, 1))  # 62 days later
    fresh_view = compute_hazard_score(fresh, _static(), 20.0, as_of)
    assert stale_view.components["confidence"]["value"] == 0.0
    assert fresh_view.components["confidence"]["value"] > 0.0
    # Same raw inputs except as_of shifts the growth windows; confidence itself must not
    # be an input: recomputing the score from normalized_risks alone reproduces it.
    for r in (stale_view, fresh_view):
        risks = r.components["normalized_risks"]
        assert r.score == pytest.approx(sum(WEIGHTS[k] * risks[k] for k in WEIGHTS))


def test_confidence_with_no_observations_is_zero():
    conf = compute_hazard_score([], _static(), 20.0, date(2026, 7, 1)).components["confidence"]
    assert conf["value"] == 0.0 and conf["latest_observation_age_days"] is None
