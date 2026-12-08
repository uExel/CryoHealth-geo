# Hazard index methodology

Version `1.0` (`pipeline/hazard.py`'s `METHODOLOGY_VERSION` — bump this whenever weights
or thresholds change, and update this doc in the same commit; the two must never drift).

This is a **prototype methodology** per PRD §8: a transparent, documented composite
score, not a calibrated or peer-reviewed hazard model. None of the six monitored lakes
has had a GLOF event in the observed period, so there is no labeled outcome to calibrate
weights or thresholds against yet — they're a defensible starting point, not a final
answer. Revisit if/when there's a real event to learn from.

## Reproducibility

Every `HazardScore` row's `components` field stores everything needed to recompute the
score by hand: the raw inputs, the normalized per-component risk values, the weights and
thresholds used *at the time*, and this doc's version tag. A score is reproducible from
what's in the database alone — you should never need `pipeline/hazard.py`'s source to
verify one, only this document and the stored `components`.

## Composite score

Six components, each normalized to a risk value in `[0, 1]`, combined as a weighted sum:

```
score = Σ (weight_i × risk_i)
```

| Component | Weight | Why this weight |
|---|---|---|
| Area growth rate (30d/90d) | 0.30 | The most direct precursor signal — a lake that's actively expanding is the closest thing to a real-time warning this composite has. |
| Historical GLOF record | 0.15 | A proven precedent at this specific lake is strong evidence, but it's a static fact, not a live signal. |
| Dam type | 0.20 | Moraine dams fail far more often than bedrock in the GLOF literature — a strong static predictor of *whether* an outburst can happen at all. |
| Glacier contact | 0.10 | Real but weaker on its own — matters more for whether a lake *can* keep growing than for predicting an imminent event. |
| Slope | 0.10 | Matters more for downstream energy/exposure once a breach happens than for triggering probability — weighted accordingly. |
| Seasonal anomaly | 0.15 | Real signal, but noisier and partially redundant with area growth — demoted to avoid double-counting the same underlying trend. |

Weights sum to 1.0 (enforced by an assertion in `pipeline/hazard.py`).

### Area growth rate (30d / 90d)

Fractional change in `areaKm2` from the closest observation to (today − 30 days) [or
90 days] to the latest observation, using the closest available observation within a
15-day tolerance of the target date. `None` (no risk contribution) if no observation
falls within tolerance — a missing signal is scored as zero risk, not fabricated.

Only **growth** counts as risk; a shrinking lake is not scored as more hazardous. This is
a deliberate, documented simplification: rapid shrink can mean an active drainage event
already underway, which is a different, more urgent signal than a precursor index is
designed to catch, and isn't handled by this composite (**known limitation**, not solved
here — a real-time drainage detector would be a different mechanism).

Growth is clamped to `[0, 50%]` and linearly mapped to `[0, 1]` risk (50%+ growth over
the window = maximum risk from that window). The 30d and 90d windows are averaged with
equal weight before applying the component's 0.30 weight.

### Seasonal anomaly

Fractional deviation of the latest observed area from the mean area observed in the same
calendar month in *other* years. `None` if there's no other year's data for that month
(a lake with under a year of history has no seasonal baseline yet). Only positive anomaly
(larger than the seasonal norm) counts as risk, clamped to `[0, 30%]` → `[0, 1]`.

### Dam type

| Dam type | Risk |
|---|---|
| moraine | 1.0 |
| ice | 0.8 |
| unknown | 0.5 |
| bedrock | 0.2 |

`unknown` is scored as moderate risk, not zero — an unclassified dam is not assumed safe.

### Glacier contact

`1.0` if the lake is still in contact with its parent glacier (can keep receiving
ice/water, calving-triggered surges remain possible), else `0.3` (detached lakes carry
real but lower residual risk, not none).

### Slope

Mean terrain slope (degrees) within the lake's AOI, from the Copernicus GLO-30 DEM
(`pipeline/dem.py`). Clamped to `[0°, 40°]` → `[0, 1]` risk.

### Historical GLOF record

`1.0` if `Lake.historicalGlof` is true, else `0.0`.

## Tier bands

Checked highest-first; the first threshold the score meets or exceeds wins:

| Score | Tier |
|---|---|
| ≥ 0.65 | critical |
| ≥ 0.45 | high |
| ≥ 0.25 | watch |
| < 0.25 | normal |

## Exposure (prioritization only — does not affect the tier)

Per PRD §8, downstream population exposure informs *prioritization*, not the hazard
tier itself, and is computed separately from the weighted score above.

**Method (Issue #19)**: `pipeline/exposure.py` traces a D8 steepest-descent flowline
from the lake outlet dam using the Copernicus GLO-30 DEM, up to **50 km downstream**.
Population is WorldPop Pakistan 2025 (100 m, constrained) within a **500 m half-width
corridor** (1 km total) along that flowline — intended to capture valley-floor settlements
along the modelled drainage path (a buffered flowline, not a flood-extent model, and not
validated against real flood footprints; see Validation status below).

- **DEM**: Copernicus GLO-30 (same source as slope), via Planetary Computer STAC.
- **Algorithm**: Priority-Flood pit filling → D8 flow direction → downstream flowline
  trace → corridor mask → WorldPop intersection.
- **Corridor parameters**: 50 km max length; 500 m half-width (configurable via
  `EXPOSURE_CORRIDOR_HALF_WIDTH_M` env var).
- **Corridor mask**: each WorldPop pixel is tested against its distance to the nearest
  flowline cell, computed in NumPy in fixed-size chunks (no scipy; peak memory ~67 MB for
  a 50 km corridor, independent of corridor length).
- **Recorded in `components.exposure`**: `method`, `outlet_lon`/`outlet_lat` (the outlet
  actually routed from), `max_km`, `start_elevation_m` (GLO-30 elevation at the start
  cell *after pit filling*), `corridor_km`, `corridor_half_width_m`, `flowline_cells`,
  `population_along_corridor` and the `population_within_buffer` alias.
- **Outlet coordinates**: Each lake has an `outlet_lon`/`outlet_lat` (dam-toe point,
  not lake centroid) recorded in `pipeline/lakes.py` with provenance comments.
  Shishper is flagged as LOW confidence (dynamic ice dam). All six require visual
  verification against current satellite imagery before production use.
- **Fallback**: If D8 routing fails (e.g. flat DEM at outlet), the pipeline falls back
  to the original 5 km radial buffer with a WARNING log; `method` field records which
  path ran. The radial result has no `corridor_km`, `outlet_*`, `max_km` or
  `start_elevation_m` (CryoHealth-api treats all of them as optional).

> **Validation status**: The acceptance criterion — verified against Shishper and Passu
> historical GLOF inundation footprints — is **pending Issue #26** (sub-issue of #19).
> No public GeoJSON/Shapefile for these events was found (Dartmouth Flood Observatory,
> Copernicus EMS, HDX searched 2026-09-10). Until Issue #26 is resolved, the D8
> corridor infrastructure is delivered but the footprint-comparison criterion is not yet
> met. See ADR 0003 for details.

## Confidence (data quality — informational only)

`components.confidence` says how much real data stood behind a score. It is
**a heuristic data-quality indicator, not a statistical confidence**: no error bars, no
probability, not calibrated against GLOF outcomes. It **never changes the score or the
tier**.

```
value = input_coverage × freshness        (each in [0, 1])
```

- **input_coverage** — share of the composite's weight (the table above) backed by real
  data. Area growth counts half per window (30d / 90d) that found an endpoint within
  tolerance; seasonal anomaly counts when another year's same-month baseline exists; dam
  type counts unless it is `unknown` or unrecognised; glacier contact, historical GLOF
  and slope are always supplied and always count.
- **freshness** — age of the latest observation on or before `as_of`: `1.0`
  up to 15 days old, falling linearly to `0.0` at 60 days (the same 60 days that marks a
  lake `stale` in `pipeline/db.py`; a test keeps the two equal). No observation → `0.0`.

Stored fields: `value`, `method` (`input_coverage_x_freshness_v1`), `input_coverage`,
`freshness`, `latest_observation_age_days`, `fresh_within_days`, `stale_after_days`, and a
`note` repeating the "not statistical" caveat.

How to read it: a missing signal is scored as zero risk (see above), so a **low value
means the score may be understated**, not that the lake is safe. The factors are
multiplied so either gap alone pulls it down; the 15/60-day breakpoints and the weighting
are judgment calls, uncalibrated, and should not be compared across lakes as if they were
probabilities. `METHODOLOGY_VERSION` is unchanged because the score formula is.

## Known limitations (honest, not hidden)

- **Shishper's configured outlet may be on a mountain peak, not the dam.** A live run
  recorded in CryoHealth-api's 2026-11-06 handoff put its start cell at 6,252 m (every
  lake's start was at glacier level, 2,958-5,011 m). A 20 km run here on 2026-12-07
  reproduced it for Shishper: start 6,236.5 m (91st percentile of terrain within 3 km,
  median 6,075 m within 1 km), against 4,046 m from the lake centroid; population along
  the corridor 2,434 vs 5,297. The 50 km run is still pending, and the outlet source search
  found no reliable coordinates (ADR 0003). The other five lakes were also run at 20 km
  on 2026-12-08: every start sits at 2,961-5,012 m (high-mountain terrain, not shown to be
  at a lake outlet), and outlet-vs-lake-point populations differ by -16% to +45% (Passu
  833 / 847, Ghulkin 1,312 / 1,557, Badswat 1,815 / 1,939, Batura 3.9 / 3.9, Khurdopin
  4.5 / 3.1), against -54% for Shishper; they match the 2026-11-06 record. All six outlets
  are unverified, so none is a validated estimate (ADR 0003). The
  coordinates are deliberately unchanged, so Shishper's `population_along_corridor` is a
  **diagnostic number, not a validated estimate** — compare `start_elevation_m` against
  the lake's real elevation before trusting any lake's figure. What evidence would fix it
  is listed in ADR 0003, "Shishper outlet: known problem".
- `confidence` is a heuristic data-quality number, not a statistical measure (see above).
- Thresholds are a documented starting point, not calibrated against a real GLOF event.
- Growth-only risk scoring misses rapid shrink as a possible active-drainage signal.
- Exposure outlet coordinates (dam-toe) are manual estimates from satellite imagery
  (2026-09-10); Shishper is LOW confidence (dynamic ice dam). Formal survey data from
  GLOF-II project reports or ICIMOD would supersede these estimates.
- Exposure validation against Shishper/Passu GLOF flood footprints is pending
  Issue #26 — see ADR 0003.
- Facilities/population *within* the corridor aren't broken out by type (school, clinic,
  settlement) — only a total population count.
- Small, sub-pixel-scale lakes (e.g. Khurdopin, ~0.01–0.17 km²) have genuinely noisy
  day-to-day area readings even at zero cloud fraction — real NDWI detection instability
  at that size, not a data pipeline bug. When the observation closest to a growth
  window's target date is one of these noisy readings, the growth percentage can be
  large and spurious; the 50% saturation clamp bounds any single such outlier's
  contribution to the same maximum as a real 50%+ growth, so it can't distort the
  composite beyond that ceiling, but it doesn't eliminate the underlying noise. (A real,
  reproducible instance of this was found and fixed during this methodology's initial
  live verification: `_observations`'s SQL query lacked `ORDER BY "capturedAt"`, so when
  two observations tied for closest-to-target-date, which one won was non-deterministic
  — and it initially picked a noisy near-zero khurdopin reading over its more
  representative same-distance neighbor. Fixed by ordering the query; ties now
  deterministically resolve to the earlier date.)
