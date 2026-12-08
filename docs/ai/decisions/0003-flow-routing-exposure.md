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
one drainage corridor (not a continuous flow distribution), D8 is the right choice. The
corridor is a buffered flowline, not a flood-extent model.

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

Commit `87e475a` (laiba-107) is brought onto the `fix/issue-29-flowpath-memory` branch
(PR #31) unchanged in substance, plus the fixes below. Authorship of the original implementation is preserved.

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

### Audit, 2026-12-08 (end-to-end review before human review of PR #31)

Fixed:

- **Wording that overclaimed:** "physically correct" and "inundation corridor" in two
  module docstrings, and a slow test named `..._traces_hassanabad_nallah` that only counted
  cells (renamed `..._has_at_least_100_cells`; its docstring now says so).

Checked, no change needed (2026-12-08, on the cached WorldPop raster and one GLO-30 tile):

- Both rasters are EPSG:4326 (WorldPop float32, nodata -99999, clipped to 0 by the code;
  GLO-30 float32, nodata None), which the code assumes but does not assert.
- The D8 flowline cannot loop: a direction is only assigned toward a strictly lower cell,
  so the `visited` check is only a safeguard.
- The radial fallback's result lacks `corridor_km`, `outlet_*`, `max_km` and
  `start_elevation_m`; CryoHealth-api declares all of them optional.

Observed, not changed (outside Issue #29's scope; behaviour is as it was in #19):

- `dem.fetch_dem_for_flowrouting` uses an unbounded `@functools.cache`. One 50 km result
  is about 140 MB (an estimate from the 15.7M-cell count, not a measurement), so a
  long-running service would keep roughly 0.85 GB for 6 lakes and 3.5 GB for 25. The
  trade-off: later runs in the same process skip the DEM fetch and `fill_pits`.
- Only `FlowRoutingError` is handled around the exposure step in
  `hazard_batch.run_hazard_pass`. A download error or out-of-memory there reaches the
  per-lake `except Exception`, so that lake gets no score or alert in that pass, although
  exposure never changes the tier (PRD 8). Scoring with `components.exposure = null`
  instead would be a policy change for a human to decide.
- `exposure._find_lake_by_centroid` has no distance limit, so a location that is not a
  lake centroid would use the nearest lake's outlet. The batch only passes exact lake
  centroids, so monitored lakes are unaffected.

Still open:

- **50 km time and memory are unmeasured.** `fill_pits` is a pure-Python heap; at 20 km it
  took 26-38 s per start, and the 50 km window has about 4.8x the cells. A six-lake pass
  could take tens of minutes, which matters for `POST /run-hazard` (synchronous).
- `dem.flow_accumulation` is not used by the pipeline (and loops in pure Python); it is
  tested but not part of the exposure calculation.
- GLO-30 has no nodata value, so an area missing from a tile mosaic would read as 0 m. Not
  expected in these tiles; untested elsewhere.
- Outlet coordinates, the 500 m half-width, validation against a flood footprint and the
  50 km run remain unverified (see below).

### Shishper outlet: known problem (coordinates NOT changed)

CryoHealth-api's 2026-11-06 handoff records a live D8 run from Shishper's configured
outlet `(74.552, 36.421)` whose start cell sat at **6,252 m** — a mountain peak, not a
lake dam or outlet. The same note found every lake's start cell at glacier level
(2,958-5,011 m) rather than at an outlet, and a ~2x spread for Shishper between routing
from the outlet (2,434 people) and from the lake centroid (5,297) at 20 km. Those figures
come from that note. The 20 km figures were re-measured in this repository on 2026-12-07
and reproduce it (see *Live diagnostic, 20 km*, below); the 50 km setting has not been
run live and is still pending.

Decision: the coordinates are **not** edited here. Shishper's flow-path population is a
**diagnostic number, not a validated estimate** until the outlet is established.
`tests/test_exposure.py::test_shishper_outlet_vs_centroid_diagnostic` (`slow`) reports
both starts side by side and asserts only that routing ran, never a population range.

### Live diagnostic, 20 km (2026-12-07) — diagnostic, NOT validated

Run: `pytest -m slow` (`test_shishper_outlet_vs_centroid_diagnostic[20.0]`) plus a
read-only inspection of each flowline, on this branch before the Issue #29 commit.
Inputs: Copernicus GLO-30 (`cop-dem-glo-30`, Planetary Computer), WorldPop Pakistan 2025
100 m constrained, 500 m corridor half-width. Each start fetched its own 1617 x 2009 cell
DEM window, so each start is the centre cell of its own window.

| | Configured outlet (74.5520, 36.4210) | Lake centroid (74.6100, 36.4000) |
|---|---|---|
| Start elevation (pit-filled GLO-30) | **6,236.5 m** | **4,046.1 m** |
| Terrain within 1 km (min / median / max) | 5,275 / 6,075 / 6,953 m | 3,291 / 3,590 / 4,615 m |
| Terrain within 3 km (min / median / max) | 3,755 / 5,152 / 6,953 m | 2,956 / 4,005 / 6,018 m |
| Start's percentile in the 3 km window | 91% | 52% |
| Higher than all 8 neighbours | no | no |
| Flowline | 605 cells, 20.0 km, 6,237 -> 2,035 m (drop 4,201 m) | 597 cells, 20.0 km, 4,046 -> 2,000 m (drop 2,046 m) |
| Flowline end point | (74.6117, 36.2910), DEM edge not reached | (74.6000, 36.2731), DEM edge not reached |
| Population along 20 km corridor | 2,434 | 5,297 |

Run cost: 846 s wall time (DEM fetch 262 s, `fill_pits` 54 s, D8 1 s, first-time
WorldPop download 583 s — the ~140 MB raster is now cached in `.cache/worldpop/`). Peak
process memory 289 MB working set / 438 MB commit.

What this does support:

- It reproduces the API handoff's 20 km figures (2,434 and 5,297). The start elevation is
  6,236.5 m here against the note's 6,252 m (15.5 m apart; this value is after pit
  filling, and the note does not say which it reports).
- The configured outlet is not at lake level. It sits in high terrain (median 6,075 m
  within 1 km, 91st percentile within 3 km) and the flowline drops 4.2 km vertically in
  20 km. It is **not** a strict local maximum, so "on a peak" is not proven; "on or beside
  a high ridge or peak flank" is what the numbers show.
- The two starts route down different channels: sampled flowline points are roughly
  2-5 km apart at every sample and still 2.3 km apart at 20 km. The 2.2x difference in
  population is the sum over different corridors, not noise.

What it does not support, and the uncertainty:

- **The population figures are diagnostic, not validated.** No inundation footprint
  exists to compare them against (Issue #26). WorldPop is a modelled 100 m surface, not a
  census, and the sums are fractional-person raster totals — read them to the nearest
  hundred at best.
- **The centroid is not shown to be correct either.** 4,046 m is a plausible
  glacier/lake-basin elevation, but the lake's water-surface elevation was not measured,
  and a centroid is not a dam outlet. It is a comparison baseline only.
- **Not verified:** that either flowline follows Hassanabad Nallah to the Hunza River.
  Only coordinates and elevations were inspected; there was no channel or imagery overlay.
- GLO-30 is a single-vintage surface model; an ice dam that moves with the surge cycle
  can differ from it. D8 on a pit-filled DEM routes one flowpath, and a constant 500 m
  half-width ignores real valley width.
- **50 km is pending.** It has not been completed on this machine: one attempt aborted
  in `rasterio.merge` and a retry hit `ArrayMemoryError` (60 MiB) while Windows commit
  headroom was exhausted and C: was nearly full. That points at the machine, not at a code
  defect, but it is not proven; rerun when roughly 2 GB of commit headroom is available.

### Other five lakes, 20 km (fresh run 2026-12-08) — diagnostic, NOT validated

Run: a scratch harness outside the repo (not committed) called
`population_along_flowline(lon, lat, max_km=20)` from this branch for each lake's
configured outlet and lake point (`LAKES[slug]` coordinates), one process per lake. Same
data and settings as the Shishper run above: GLO-30 (Planetary Computer), WorldPop Pakistan
2025 100 m constrained (already cached), 500 m half-width. rasterio's bundled PROJ data was
used (see *Test hygiene*). Machine: 3.9 GB RAM Windows development box.

| Lake | Start elevation, outlet / lake point | Population, outlet / lake point | Outlet vs lake point | Outlet to lake point |
|---|---|---|---|---|
| Passu | 3,904.8 / 3,982.1 m | 832.9 / 846.8 | -2% | 0.52 km |
| Ghulkin | 2,961.0 / 3,337.2 m | 1,312.1 / 1,556.6 | -16% | 0.51 km |
| Badswat | 5,011.9 / 4,949.7 m | 1,815.2 / 1,939.1 | -6% | 0.78 km |
| Batura | 4,120.1 / 3,827.6 m | 3.9 / 3.9 | 0% | 0.52 km |
| Khurdopin | 3,991.2 / 3,513.9 m | 4.5 / 3.1 | +45% (tiny counts) | 1.31 km |

All ten routings reached the full 20.0 km and returned `d8_flowline_corridor`. Cost: 33-54 s
per start (26-38 s of it in `fill_pits`; WorldPop was cached), about 7 minutes for all ten;
peak per lake process 327-332 MB working set and 433-439 MB commit (both starts; a single
start peaked near 300 MB / 405 MB).

**Comparison with the 2026-11-06 record** (run by the maintainer, husni0041, with Claude,
on `feat/flowpath-exposure-and-confidence`, commit `6ed5a32`, PR #30, closed unmerged; it
used that branch's own corridor mask and kept no per-lake start elevations). That record
gave populations outlet / lake point of Passu 833 / 847, Ghulkin 1,312 / 1,557, Badswat
1,815 / 1,939, Batura 3.9 / 3.9, Khurdopin 4.5 / 3.1.

- **Agreement:** all ten fresh populations equal the earlier ones at the precision that was
  recorded. Two different mask implementations giving the same corridor populations is
  consistent behaviour, not validation.
- **Difference 1, start-elevation range:** the earlier record gave 2,958-5,011 m for these
  starts; the fresh range is 2,961.0-5,011.9 m. The top end differs only by rounding. The
  bottom end is 3 m off and **unexplained**. At the two bounding cells (Ghulkin outlet,
  Badswat outlet) the raw and pit-filled DEM values are identical (2,960.97 / 5,011.87 m),
  so pit filling is not the cause. Untested possibilities: a different DEM window or
  resampling in the earlier code, or a different start cell.
- **Difference 2, run time:** the DEM fetch took 34-54 s per start here, against about
  131 s per start in the earlier Shishper run on the same day. `fill_pits` took about the
  same, so the gap was in the download; the cause is not known.

What this does and does not show:

- **Agreement between the two starts is a sensitivity check, not accuracy.** The starts are
  only 0.5-1.3 km apart for these lakes, and both could be wrong. Shishper (-54%, 5.7 km
  apart) is the sensitivity outlier.
- **Start elevations differ by hundreds of metres over about a kilometre** (Ghulkin 2,961
  vs 3,337 m; Khurdopin 3,991 vs 3,514 m; Batura 4,120 vs 3,828 m). Every start lies at
  2,961-5,012 m, i.e. high-mountain terrain. No lake's water-surface elevation was
  measured, so the numbers do not show whether any start is at its lake or outlet.
- **All six outlets remain unverified hand estimates** (see the Shishper source search
  above), so none of these populations is a validated estimate or a flood prediction.
- **Batura and Khurdopin are near zero** (a handful of people). Whether 20 km stops before
  the populated valley is untested; only the 50 km run can show it. Batura gives exactly
  3.9 from both starts; why was not investigated.
- **The 50 km setting is still pending for all six lakes.** Populations are fractional
  raster sums; read them to the nearest person at best.

### What would settle the outlets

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

### Outlet source search, 2026-12-07: nothing reliable found, coordinates unchanged

- **In this repo:** `lakes.py` cites a study-area latitude/longitude range from the
  literature (about 36.42 N, 74.50-74.61 E). That is an area, not an outlet or dam point.
  The configured outlet is the author's manual Google Maps estimate, marked LOW confidence.
- **In CryoHealth-api:** its ADR 0005 notes Shishper's lake coordinate has two decimals
  (about 1 km resolution) and that the lake is ice-dammed, so a lake seen in one dated
  scene may be absent in another. Nothing there is a surveyed outlet.
- **Web search (2 queries):** news and journal pages describe the May 2022 outburst, the
  Hassanabad bridge damage and the lake dammed by the surging glacier, but none gives
  breach-point or outlet coordinates. Only search snippets were read; no paper or report
  was opened in full. Leads, unverified: the Journal of Glaciology study of the lake
  dammed by the Shisper surge, Gilgit-Baltistan Disaster Management Authority reports,
  and the ICIMOD glacial lake inventory.
- **Not tried:** a DEM-only search for flat, low-lying cells near the lake. It would
  suggest candidates but not verify one, so it would not meet the evidence bar above.

Status: **unresolved.** No coordinate in the repo can be verified, so none is changed.
Shishper's flow-path population stays a diagnostic number until a dated, sourced outlet
exists.

### Test hygiene

`slow` is a registered pytest marker and `addopts = "-m 'not slow'"` keeps the five `slow`
tests out of the default run and CI: four live DEM/WorldPop runs (two Shishper checks and
the diagnostic at 20 km and at 50 km) and the #26 footprint stub, which only skips.
`uv run pytest -m slow` selects them; the 50 km one is not run on the 3.9 GB development
machine (see *Still open*).

`tests/conftest.py` points `PROJ_DATA` at the PROJ data bundled in the installed rasterio
wheel when the variable is unset and that directory exists. Reason: on a machine where
another install (observed: PostgreSQL/PostGIS) sets a machine-wide `PROJ_LIB` to an older
`proj.db`, rasterio follows it and every test that builds a GeoTIFF with an EPSG code
fails with a PROJ layout-version error. `PROJ_DATA` takes precedence over `PROJ_LIB` in
PROJ 9.1+. It is a no-op where `PROJ_DATA` is already set or the wheel has no bundled
data (for example a conda build), and it changes only the pytest process.

---

## References

- `pipeline/dem.py` — existing DEM fetch + slope calculation
- `pipeline/exposure.py` — existing WorldPop fetch
- `docs/HAZARD_METHODOLOGY.md` §Exposure — updated in this PR
- Issue #19: https://github.com/uExel/CryoHealth-geo/issues/19
- Issue #26 (validation): https://github.com/uExel/CryoHealth-geo/issues/26
- Wang & Liu (2006) — Priority-Flood pit filling algorithm
- Tarboton (1997) — D-Infinity (referenced for contrast; D8 chosen instead)
