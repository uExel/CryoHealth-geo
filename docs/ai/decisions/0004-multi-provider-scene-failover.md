# ADR 0004 — Multi-provider scene ingestion with retry and circuit-breaker failover

## Status
Accepted for Issue #17. Implemented in `pipeline/source_manager.py`.

## Context
The daily pass reads scenes from one provider. CDSE (production) or Planetary Computer
can rate-limit (429), time out, return 5xx or fail token requests, and a failure there
stalls the whole pass: `run_latest` records a per-lake error and every lake goes stale.
Issue #17 asks for automatic failover `CDSE -> Planetary Computer -> Earth Search`, with
health and failover events logged.

## Decision
`MultiProviderSceneSource` is a `SceneSource` that wraps an ordered list of providers.

- **Retry**: transient errors (HTTP 408/425/429/500/502/503/504, timeouts, connection and
  raster-read errors) are retried on the same provider, 3 attempts, delays 1 s, 2 s
  (doubling, capped at 30 s). No jitter: calls are sequential from one process. A
  `RasterioIOError` is always treated as transient, so a 401 on a COG host is retried
  needlessly (about 3 s); rasterio does not expose the status.
- **Failover**: a provider that still fails — or fails permanently (401, 404, an auth
  error, bands that break the grid contract below) — has one failure recorded and the
  next provider is tried. All providers failing raises `AllProvidersFailedError`, naming
  each provider's failure; `batch.py` records it as that lake's error as it already did
  for any provider error.
- **Circuit breaker** per provider: closed -> open after 3 consecutive failed operations
  -> half-open after 300 s, letting exactly one probe through -> closed on success,
  re-opened for a full cooldown on failure. An open provider is skipped without a call.
- **Routing**: `SceneRef.provider` (new, defaults to empty) is set by the composite.
  `read_bands` goes to the provider that supplied the scene, since asset hrefs (signed for
  Planetary Computer) and scene ids are provider-specific. If that read fails or its
  breaker is open, the same acquisition day is looked up on the remaining providers
  (`find_scenes_in_range(bbox, day, day)`, lowest tile-level cloud cover) and read there; a
  provider that answers but has no scene that day is not counted as unhealthy.
- **Empty result = success.** "No new scene yet" (indexing lag) is not provider health,
  so it does not trigger failover. Only exceptions do.
- **Lazy construction.** Real sources open a STAC client in `__init__` (network), so
  providers are built inside the guarded call; a provider that is down at construction
  fails over like any other failure and is rebuilt on a later call.
- **Metrics**: `key=value` log events — `provider_retry`, `provider_failure`,
  `provider_failover`, `provider_skipped`, `circuit_open`, `circuit_half_open`,
  `circuit_closed`, `provider_health` — and `health()` for a per-provider snapshot
  (breaker state, successes, failures, last error, last success time). `service.py` logs
  `provider_health` lines after each observation run. There is no metrics endpoint.
- **State lives in the instance.** `service.py` builds one composite per run, so breaker
  state spans every lake in that run and nothing carries to the next daily run. With a
  24 h schedule and a 300 s cooldown, persisting it would change nothing for scheduled
  runs; manual `/run` calls within 5 minutes of each other each start with closed breakers.

## One output grid for every provider
Before this, the three sources returned the same lake on different grids: the COG sources
(Planetary Computer, and Earth Search by inheritance) windowed the native UTM raster
(222 rows x 180 columns for the Shishper AOI, with a crop step to align SCL), while CDSE's
Process API returned an EPSG:4326 grid of 223 x 179. A failover therefore changed the
pixel grid mid-series.

`stac_source.output_grid(bbox)` now fixes it: EPSG:4326, about 10 m pixels, width and
height from the bbox's ground size at its mid-latitude, transform from the bbox. It is a
pure function of the bbox.

- **CDSE** requests exactly that grid. The width/height formula moved from
  `cdse_source.py` to `output_grid` unchanged, so the request is the same as before and
  stored CDSE observations are unaffected.
- **COG sources** read the AOI window, then nearest-neighbour resample onto the grid
  (`read_band_on_grid`). The 20 m SCL band and the 10 m bands land on the same grid by
  construction, which replaces the old "upsample SCL 2x and crop to the smallest shape" step.
  Pixels outside the COG footprint are 0, as CDSE returns for no-data.
- **dtype** is `uint16` for every band (SCL included, as CDSE returns it).
- **Enforced**: the composite rejects a read whose shape is not `output_grid(bbox).shape`
  or whose dtype is not `uint16`, counting it as that provider failing.

Measured effect (live, 2026-12-07 scene, Shishper AOI): resampling onto the 4326 grid moved
the NDWI water area from 1.4017 km² (native UTM window) to 1.4111 km² (+0.7%). That affects
only observations read through Planetary Computer or Earth Search, which are the fallback
sources; the production CDSE series is unchanged. Passu: 3.2706 km² on the shared grid.

## One value scale: reflectance x 10000
This was found by comparing providers pixel by pixel, and an earlier version of this ADR
had it wrong. For a baseline 05.13 scene the same pixels differ by exactly 1000 DN:

| Provider | Values | How known |
|---|---|---|
| Planetary Computer | raw L2A DN, **+1000 baseline offset still present** | minimum non-zero B03 1356 on the AOI |
| Earth Search | offset already removed, i.e. reflectance x 10000 | item property `earthsearch:boa_offset_applied: true`; minimum B03 356; its `raster:bands` still advertises `offset: -0.1` |
| CDSE Process API | reflectance x 10000 (evalscript scales reflectance x 10000) | `cdse_source.py` evalscript; not run live here |

The standard is reflectance x 10000 (CDSE and Earth Search already). `SceneRef.dn_offset`
records what a scene still carries, from `earthsearch:boa_offset_applied`, else from
`s2:processing_baseline >= 04.00`. `read_bands` removes it from the reflectance bands
(never SCL); 0 stays 0 and anything at or below the offset clips to 0. After this,
Earth Search and Planetary Computer return identical arrays for the same scene (Shishper
and Passu, checked).

The NDWI > 0 water threshold does not depend on this: the offset cancels in the numerator,
so the earlier observation that both providers gave the same water area held regardless.
NDWI magnitudes, and any future threshold other than 0, do depend on it.

## Provenance after failover
`read_scene(scene, bands, bbox)` is `read_bands` plus the scene that supplied the pixels:
the requested scene, or after a failover the other provider's same-day scene with its own
id and `provider`. `batch._process_scene` uses it, so `run_latest` and `run_backfill`
store:

- `sceneId` = the supplying scene's id;
- `source` = `sentinel2-<provider>` (`sentinel2-cdse`, `sentinel2-planetary-computer`,
  `sentinel2-earth-search`). `sentinel2-cdse` is the value every row had until now, so the
  existing CDSE rows are consistent.

Every source tags its own scenes (`SceneRef.provider`: `cdse`, `planetary-computer`,
`earth-search`), so the label is right however a source is used, not only behind the
composite. This fixed `backfill --source planetary-computer`, which called
`PlanetaryComputerSource` directly and stored every row as `sentinel2-cdse`. The composite
re-tags with its own configured names, which `build_default_source` keeps equal to the
classes' (a test pins that). Only a custom source that does not tag still gets
ObservationWrite's default `sentinel2-cdse`.

Rows already stored by a Planetary Computer backfill before this change carry the wrong
label `sentinel2-cdse`. They were not rewritten: there is no reliable way to tell them from
real CDSE rows, and silently relabelling stored data was ruled out. If such a backfill was
ever run, the operator who ran it can correct those rows by hand.

### Two providers for one lake-date
`(lakeId, capturedAt, source)` is the unique index, so a day supplied by a fallback and
later by CDSE is two valid rows. Policy:

- **Stored data is never deleted, overwritten or skipped.** Both rows stay, each with its own
  `source` and `sceneId`; the writer still uses `ON CONFLICT ... DO NOTHING` on the same
  index and nothing else.
- **Scoring counts a date once.** `hazard_batch._observations` reads `source` too and
  `one_observation_per_date` keeps, per date, the row from the highest-priority source:
  `sentinel2-cdse`, then `-planetary-computer`, then `-earth-search`, then anything else
  (ties by source name, so row order never matters). That fixes two things in `hazard.py`
  without changing it: the seasonal baseline no longer weights a date twice, and
  growth-window tie-breaking no longer depends on which duplicate came first.
- **Why CDSE wins:** it is the production reference and the long series; the fallbacks are
  resampled onto its grid but are a different processing path. A date with no CDSE row uses
  the fallback's value.
- The collapse is logged at INFO (how many rows were folded), not silent.
- Not changed: CryoHealth-api. Nothing in its `src/lakes` filters on `Observation.source`,
  but any API endpoint that lists raw observations would show both rows. Not checked beyond that.
- `hazard.py` and `docs/HAZARD_METHODOLOGY.md` are untouched (the latter is also edited by
  PR #31); this rule is an input-selection step in `hazard_batch.py`, documented here.

Other consequences:
- CryoHealth-api declares `Observation.source` as a free string (default `sentinel2`) and
  its `src/lakes` code has no filter on it, so the new labels are accepted. No other
  consumer was checked.
- `captured_at` is still the requested scene's date; the supplier is the same day by
  construction.

## Third provider: Earth Search, not USGS
The issue title says "USGS", its body says "Earth Search (Element84 AWS)". The body is
right for this pipeline, which needs Sentinel-2 L2A bands B03, B08 and the SCL mask. The
USGS LandsatLook STAC server lists 14 collections (checked 2026-12-08), all Landsat or
EO-1, none Sentinel-2. Earth Search serves Sentinel-2 L2A as public COGs: collection
`sentinel-2-l2a`, assets `green` / `nir` / `scl`, `eo:cloud_cover` query and `sortby`
accepted (all checked live). The issue title should be corrected.

`EarthSearchSource` subclasses `PlanetaryComputerSource` and overrides the STAC URL, the
collection, `_assets_for` and `_dn_offset_for`, so the windowing and resampling are the same
code, not a copy.

## Not covered
- **CDSE was not run live.** No CDSE credentials are available in this environment. That
  its Process API returns exactly the requested bbox at the requested width/height, and
  which resampling it uses for the 20 m SCL band, rests on the existing request code and
  Sentinel Hub's documented behaviour, not on a measurement here. The offline tests use a
  mock that does return that grid. First thing to check on the next live CDSE run: shape
  `(223, 179)` for Shishper, and B03 values comparable to Earth Search on the same day.
- **Live outages were not exercised.** Failover is proven with simulated errors, with real
  503/429/401 responses from a local server through the real client libraries, and once
  with a real Earth Search call behind a fake dead primary. No real CDSE or Planetary
  Computer outage was observed.
- **Cross-provider agreement** was compared on two scenes (Shishper, Passu) between Earth
  Search and Planetary Computer only.
- The same-day lookup picks the lowest tile-level cloud cover, which says little about the
  AOI; two tiles overlapping the AOI on one day are not distinguished further.
- Breaker thresholds, cooldown and retry counts are defaults, not tuned against real
  outage behaviour. No metrics endpoint or alerting on `circuit_open`; logs only.
