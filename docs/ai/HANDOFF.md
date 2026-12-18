# HANDOFF — CryoHealth-geo — 2026-12-18
Session: alert-supersede  Model: claude-opus-5-5  Branch: fix/alert-created-deduped  Goal: lake tiers follow hazard scores again  Task: stop reporting a deduped alert as a created one

## State
Deployed and running on Hetzner; the daily job and manual `POST /run` / `/run-hazard` (via CryoHealth-api `/admin/health/*`) work. A manual run on 2026-12-18 returned `alert_created: true` for shishper, khurdopin, badswat and passu while none of those lakes changed tier and no alert appeared. Root cause is in CryoHealth-api (old alerts never cleared, so the new alert deduped into an existing one and the tier update was skipped); the fix there is CryoHealth-api branch `fix/alert-supersede`. This branch fixes geo's side: it reported that dedupe as a created alert. Not merged, not deployed.

## Done this session
- `pipeline/hazard_batch.py`: `alert_created` is true only when the API returns an alert **and** `deduped` is false. The API answers a dedupe with the existing alert, so `alert is not None` alone was wrong.
- Test for the deduped case in `tests/test_hazard_batch.py`.

## Not done / deferred
- No live check; after deploy, the next `/run-hazard` response should only say `alert_created: true` for lakes whose tier actually changed.
- `ruff format --check` flags a few long lines in `hazard_batch.py` and `tests/test_hazard_batch.py` that are already that way on `main`; CI runs only `ruff check`, which passes. Left alone.
- Still open from earlier: inbound `/run` and `/run-hazard` have no auth (private network only).

## Next action
Merge after (or with) the CryoHealth-api PR; order does not matter for correctness.

## Open questions for a human
- none

## Failed approaches (do not retry)
- Always test-boot a freshly built image before assuming a slim base is sufficient (`libexpat1` lesson, see LEARNINGS).

## Loops run
- none

## Files touched
pipeline/hazard_batch.py, tests/test_hazard_batch.py, docs/ai/HANDOFF.md

## Verification status
tests: `pytest` 57 passed  lint: `ruff check .` clean  review: none  qa: none (no live run)

## Resume with
/uexel:orient   (then: gh pr list --head fix/alert-created-deduped)
