# ADR 0003 — D8 Flow Accumulation for Downstream Population Exposure

## Status

Accepted — 2026-09-10
Author: laiba-107 (Collaborator)
Implements: [GitHub Issue #19](https://github.com/uExel/CryoHealth-geo/issues/19)
Validation sub-issue: [Issue #26](https://github.com/uExel/CryoHealth-geo/issues/26)

---

## Context

`pipeline/exposure.py` used a straight-line 5 km square buffer around each lake centroid
to estimate downstream exposed population. This approach was explicitly documented as a
simplification in the module docstring, `HAZARD_METHODOLOGY.md`, and each returned dict's
`note` field. It was always intended as a PoC placeholder pending proper flow routing.

In steep alpine valleys (all six monitored Karakoram/Gilgit-Baltistan lakes), the error
profile of the radial buffer is systematic and directional:

- **Overestimates**: includes hillside and ridge populations that a channelled GLOF
  floodwave cannot reach
- **Underestimates**: misses valley-floor settlements 10–50 km downstream that are
  within the drainage corridor but outside the 5 km radius

This directly affects the prioritization component of `HazardScore.components.exposure`
(used for triage, not the tier — PRD §8 is explicit on this).

---

## Decision

Replace the radial buffer with a **D8 flow-accumulation corridor** computed from the
Copernicus GLO-30 DEM (already used in `pipeline/dem.py` for slope). The pipeline:

1. Fetch a DEM bounding box covering the lake outlet + 50 km downstream
2. Fill depressions (Priority-Flood algorithm)
3. Compute D8 steepest-descent flow direction
4. Trace the downstream flowline from the lake outlet up to 50 km
5. Buffer the flowline by 500 m half-width → corridor mask
6. Intersect corridor mask with WorldPop 100 m raster → exposed population

---

## Algorithm Choices

### D8, not D-Infinity

D-Infinity (Tarboton 1997) distributes flow between two neighbors using an angular
interpolation. This is superior for continuous flow accumulation maps but produces a
**fractional flow path** — not a single discrete corridor. D8 assigns all flow to one
downslope neighbor, producing a single connected flowline. For the purpose of tracing
one inundation corridor (not a continuous flow distribution), D8 is the right choice.

### Pure NumPy, No External Flow-Routing Library

Available alternatives: pysheds, whitebox, TauDEM, richdem. All require either native
compiled extensions or external binary dependencies that are difficult to pin and audit.

The three D8 operations needed (pit fill, flow direction, flowline trace) are each
straightforward NumPy operations:
- Pit filling: Priority-Flood using `heapq` (stdlib) — O(n log n)
- D8 direction: vectorized 8-neighbor slope comparison with `np.pad` — O(n)
- Flowline trace: iterative cell walk following direction codes — O(path length)

No new mandatory compiled dependency is introduced. This keeps the base install clean.
The corridor mask in `exposure.py` is also pure NumPy (chunked nearest-flowline-cell
distance, see *Amendment — Issue #29*); scipy is **not** used or required.

### Outlet Coordinates, Not Lake Centroid

D8 flowline tracing is sensitive to the seed cell. Starting from the lake centroid
produces a meaningless path for lakes where the centroid is in open water — the lowest
point on the dam (where water exits) is the physically correct seed. For Shishper, the
configured outlet is ~5.7 km from the centroid (5.2 km E-W, 2.3 km N-S, measured from
`pipeline/lakes.py` on 2026-12-07), about 210 columns and 75 rows of GLO-30 — enough to
route the flowline into a different tributary valley entirely. (This ADR originally said
~3.5 km / ~350 pixels; that figure did not match the coordinates in `lakes.py`.)

`LakeAoi` now carries `outlet_lon` / `outlet_lat` with per-lake provenance comments.
All six outlet coordinates are manual estimates from Google Maps satellite imagery
(2026-09-10). **Visual verification required before production use** — see comment per
lake in `pipeline/lakes.py`. Shishper is flagged as dynamic (ice dam changes yearly).

### Corridor Half-Width: 500 m (Configurable)

Karakoram valley floors vary: Hassanabad Nallah is 150–400 m wide; the lower Hunza
gorges widen to 600–1200 m. A 500 m half-width (1 km total corridor) is a conservative
starting estimate that captures the valley floor without extending onto slopes.
Configurable via `EXPOSURE_CORRIDOR_HALF_WIDTH_M` env var.

### Backward-Compatible Wrapper

`population_within_buffer(lon, lat)` remains the public API called by `hazard_batch.py`.
It now internally:
1. Looks up the lake's outlet coordinates by centroid proximity (exact for 6 lakes)
2. Calls `population_along_flowline(outlet_lon, outlet_lat)`
3. Falls back to the original radial buffer on `FlowRoutingError` with a WARNING log

No changes to `hazard_batch.py`. (Issue #29 later added a `confidence` field to
`hazard.py` — unrelated to this routing; see the amendment.) The `population_within_buffer` key is
always present in the returned dict. A new `method` field records which path ran
(`"d8_flowline_corridor"` or `"radial_buffer_fallback"`).

---

## Validation Status (Acceptance Criterion)

The issue acceptance criterion requires validation against historical Shishper and Passu
GLOF inundation footprints. This data is not publicly available as GeoJSON/Shapefile
(confirmed: Dartmouth Flood Observatory, Copernicus EMS, HDX searched 2026-09-10).

**This PR**: delivers the D8 infrastructure. The `@pytest.mark.slow` validation test
has `TODO(#26-validation)` — the footprint sourcing is tracked in Issue #26 (sub-issue
of #19). `HAZARD_METHODOLOGY.md` explicitly states this criterion is pending #26.

---

## Consequences

- **No new mandatory dependencies** — base install unchanged; the corridor mask is pure
  NumPy with bounded memory (no scipy, no optional extra needed)
- **DEM fetch is larger** — full 50 km corridor bbox vs. small AOI for slope.
  Cached by `(outlet_lon, outlet_lat, max_km)` via `@functools.cache`
- **GEE/network call** — the DEM fetch hits Planetary Computer STAC (same as slope).
  For hazard batch runs that already call `mean_slope_degrees()`, the DEM tiles may
  already be cached by the HTTP client
- **HAZARD_METHODOLOGY.md version unchanged** — exposure is a prioritization component
  not in the scored formula; no METHODOLOGY_VERSION bump needed

---

## Amendment — Issue #29 (landing #19 on `main`)

Commit `87e475a` (laiba-107) was merged onto `main` unchanged in substance, plus the
fixes below. Authorship of the original implementation is preserved.

### Corridor mask: chunked NumPy, bounded memory

The original mask used `scipy.ndimage.distance_transform_edt` when importable and
otherwise a numpy fallback that built a `(rows, cols, flowline_cells)` float64 array.
scipy is not a base dependency, so the fallback was the path production would take, and
it does not scale: measured on a diagonal flowline, 1.08 GB peak at a 30 km corridor and
an `ArrayMemoryError` at 40 km (the real corridor is 50 km). The comment justifying it
("fine for ~500x500") ignored the third dimension.

`flowline_corridor_mask` now walks the flowline cells in chunks, keeping a running
per-pixel minimum of *squared* distance, so one `(rows, cols, chunk)` block exists at a
time. Chunk size comes from `_MASK_CHUNK_BYTES` (32 MiB). Measured peak is ~67 MB and flat
from 20 km to 70 km; a 50 km corridor takes ~2 s. Results match the old implementation
pixel-for-pixel (`tests/test_exposure.py` compares against the all-pairs reference, and a
memory test asserts a 50 km corridor stays under 100 MB). scipy remains unneeded.
Chosen over a scipy dependency to keep the base install unchanged.
A flowline point just outside the window is also no longer snapped onto row/col 0
(`int()` truncation replaced by `math.floor`).

### Exposure result records its routing inputs

`population_along_flowline` now also returns `outlet_lon`, `outlet_lat`, `max_km` and
`start_elevation_m` (GLO-30 elevation at the start cell, **after pit filling** — the
surface the router actually walked). These flow into `components.exposure` unchanged, so a
stored score shows which outlet and cap produced its population, and a start cell that
sits implausibly high or low on the DEM is visible after the fact.

### Per-score `confidence` (informational)

`hazard.py` adds `components.confidence`: `input_coverage x freshness`, a
heuristic **data-quality** indicator, not a statistical confidence. It never changes the
score or tier (a test asserts the score is reproducible from `normalized_risks` alone), so
`METHODOLOGY_VERSION` is unchanged. Definition and limits: `HAZARD_METHODOLOGY.md`
§Confidence. Added to unblock CryoHealth-api#13.

The `confidence` block carries `value`, `method` (`input_coverage_x_freshness_v1`),
`input_coverage`, `freshness`, `latest_observation_age_days` and `note`. Field names,
here and in `components.exposure` (`start_elevation_m`, `outlet_lon`, `outlet_lat`,
`max_km`), are the ones CryoHealth-api reads (`ExposureComponent` / `ConfidenceComponent`
in its `src/lakes/lakes.service.ts`); two contract tests pin them so a rename cannot
silently turn the API's fields into `null`.

### Shishper outlet: known problem (coordinates NOT changed)

CryoHealth-api's 2026-11-06 handoff records a live D8 run from Shishper's configured
outlet `(74.552, 36.421)` whose start cell sat at **6,252 m** — a mountain peak, not a
lake dam or outlet. The same note found every lake's start cell at glacier level
(2,958-5,011 m) rather than at an outlet, and a ~2x spread for Shishper between routing
from the outlet (2,434 people) and from the lake centroid (5,297) at 20 km. Those figures
come from that note; they have not been re-measured in this repository, and the 50 km
setting has not been run live.

Decision: the coordinates are **not** edited here. Shishper's flow-path population is a
**diagnostic number, not a validated estimate** until the outlet is established.
`tests/test_exposure.py::test_shishper_outlet_vs_centroid_diagnostic` (`slow`) reports
both starts side by side and asserts only that routing ran, never a population range.

Evidence needed to set the correct outlet (any one of the first two, plus the checks):

1. **A surveyed or published breach/dam location**: GLOF-II / ICIMOD technical reports,
   Gilgit-Baltistan disaster-management or NDMA records, or reports of the 2022 Shishper
   event (the lake's outburst point at Hassanabad Nallah), with coordinates and a date.
2. **Dated high-resolution imagery** (Sentinel-2 plus a sub-metre source) of the lake and
   its outflow: the point where the water surface ends and a channel begins. The ice dam
   moves with the surge cycle, so the point must carry an imagery date.
3. **DEM consistency check**: the start cell's `start_elevation_m` should be close to the
   lake's water-surface elevation (taken from the DEM under the NDWI water mask) and the
   cell must not be a local maximum or ridge.
4. **Downstream plausibility**: the flowline from the candidate outlet should follow
   Hassanabad Nallah to the Hunza River near Hassanabad, and, once Issue #26's reference
   footprint exists, overlap the 2022 inundation.

### Test hygiene

`slow` is a registered pytest marker and `addopts = "-m 'not slow'"` keeps the three live
DEM/WorldPop tests out of the default run and CI; `uv run pytest -m slow` runs them.

---

## References

- `pipeline/dem.py` — existing DEM fetch + slope calculation
- `pipeline/exposure.py` — existing WorldPop fetch
- `docs/HAZARD_METHODOLOGY.md` §Exposure — updated in this PR
- Issue #19: https://github.com/uExel/CryoHealth-geo/issues/19
- Issue #26 (validation): https://github.com/uExel/CryoHealth-geo/issues/26
- Wang & Liu (2006) — Priority-Flood pit filling algorithm
- Tarboton (1997) — D-Infinity (referenced for contrast; D8 chosen instead)
