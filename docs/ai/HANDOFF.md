# HANDOFF — CryoHealth-geo — 2026-12-08
Session: issue-17-multi-provider-failover  Model: claude-sonnet-5-5  Branch: feat/17-multi-provider-failover  Goal: none  Task: Issue #17

## State
Deployed and running on Hetzner, stable, real CDSE credentials wired in; a full
observation+hazard pass against real Sentinel-2 data has completed end-to-end (confirmed via
CryoHealth-api's `/lakes` returning real, non-default hazard tiers). That is `main`'s state;
nothing below is deployed.

Issue #17 is implemented on `feat/17-multi-provider-failover` (cut from `main` a8a210c), not
yet merged. Scene ingestion goes through `MultiProviderSceneSource`
(`pipeline/source_manager.py`): CDSE -> Planetary Computer -> Earth Search, with retry +
exponential backoff on transient errors, a per-provider circuit breaker, read_bands routed
to the supplying provider (same-day lookup elsewhere if that read fails), and
`provider_*` / `circuit_*` log events. All providers return the same grid
(`stac_source.output_grid`), dtype and value scale (reflectance x 10000), and a fallback
read is stored under the scene id and `source` that supplied it. Design and limits: ADR 0004.
PR #31 (Issue #29) is a separate open branch; nothing here touches it.

## Done this session
- `source_manager.py` (breaker, retry, failover, routing, `read_scene`, `health()`),
  `earth_search_source.py` (subclass of `PlanetaryComputerSource` via `_assets_for` /
  `_dn_offset_for` hooks), `SceneRef.provider` / `dn_offset`, typed HTTP status on CDSE
  errors, `service._make_source()` now builds the composite.
- Shared output grid: the COG sources now resample onto CDSE's EPSG:4326 ~10 m grid instead of
  windowing native UTM; Shishper water area moved 1.4017 -> 1.4111 km2 (+0.7%) for those
  fallback sources, CDSE unchanged. Planetary Computer's +1000 baseline offset is removed
  so every provider is reflectance x 10000 (found by pixel comparison; ES and PC are now
  identical on Shishper and Passu).
- Provenance: `batch.py` stores the supplying scene's id and `source=sentinel2-<provider>`.
  Every source tags its own scenes, so `backfill --source planetary-computer` now stores
  `sentinel2-planetary-computer` (it used to store `sentinel2-cdse`; already-stored rows from
  such a run were NOT relabelled).
- Duplicate lake-dates (fallback row + later CDSE row): both rows are stored; hazard scoring
  counts each date once, preferring CDSE > Planetary Computer > Earth Search
  (`hazard_batch.one_observation_per_date`). ADR 0004 has the policy.
- Issue says "USGS" in the title but "Earth Search" in the body; Earth Search is right
  (LandsatLook has no Sentinel-2). The issue title should be corrected.
- Offline tests: `tests/test_source_manager.py`, `tests/test_output_grid.py`,
  `tests/test_earth_search_source.py`, two additions to `tests/test_cdse_source.py`.

## Not done / deferred
- Only 6 lakes seeded/monitored against the eventual 25+ target (see Next action)
- CDSE was not run live (no credentials where this was built): on the next live CDSE run
  check the Shishper bands are shape (223, 179) and B03 is comparable to Earth Search for
  the same day. Failover was never exercised against a real outage. See ADR 0004.
- Any CryoHealth-api endpoint that lists raw observations would show both rows of a
  duplicated lake-date; only the geo hazard scoring collapses them.
- Rows stored by a past `backfill --source planetary-computer` carry the wrong label
  `sentinel2-cdse`; not rewritten, no reliable way to identify them.
- Breaker/retry numbers are defaults, not tuned. No metrics endpoint, log events only.

## Next action
Review and merge the Issue #17 PR, then watch the first scheduled run's `provider_health`
log lines. After that, Issue **#4** (p1): import the full ICIMOD/GLOF-II lake inventory (25+) from a real
geodata source.

## Open questions for a human
- none blocking

## Failed approaches (do not retry)
- GitHub Actions "Re-run failed jobs" without confirming the modal — does nothing
  silently; always screenshot to confirm
- Making GHCR packages public instead of using a PAT — blocked by uExel org policy
- `python:3.12-slim` + rasterio's wheel alone is not enough — needs `libexpat1` from apt;
  always test-boot a freshly built image locally before assuming a slim base suffices

## Loops run
- ruff + pytest on the new modules; one-off live Earth Search vs Planetary Computer comparison

## Files touched
pipeline/source_manager.py (new), pipeline/earth_search_source.py (new), pipeline/stac_source.py,
pipeline/cdse_source.py, pipeline/batch.py, pipeline/hazard_batch.py, pipeline/service.py,
tests/test_source_manager.py (new), tests/test_output_grid.py (new),
tests/test_observation_dedupe.py (new), tests/test_observation_provenance.py (new),
tests/test_earth_search_source.py (new), tests/test_cdse_source.py,
docs/ai/decisions/0004-multi-provider-scene-failover.md (new), docs/ai/HANDOFF.md

## Verification status
`ruff check .` clean; `pytest` all passing with rasterio's bundled PROJ data. On this Windows
machine 4 older tests (`test_exposure` x3, `test_cdse_source::test_read_multiband_tiff...`) fail
in the default environment because rasterio finds PostgreSQL's older `proj.db`; they fail
identically on untouched `main`, and the new rasterio tests need the same working PROJ. Live
Earth Search / Planetary Computer comparisons were one-off scripts, not part of the suite.

## Resume with
/uexel:orient
