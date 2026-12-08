"""Multi-provider scene ingestion with retry, circuit-breaker failover and health logging
(Issue #17).

`MultiProviderSceneSource` is itself a SceneSource, so batch.py / backfill.py use it
without knowing there are several providers behind it. Providers are tried in priority
order (CDSE -> Planetary Computer -> Earth Search in production):

- A transient failure (HTTP 408/425/429/5xx, timeout, connection or raster-read error) is
  retried with exponential backoff on the same provider.
- A provider that still fails — or fails with a permanent error such as 401 — records one
  failure on its circuit breaker and the next provider is tried. After `failure_threshold`
  consecutive failures the breaker opens and the provider is skipped until `cooldown`
  passes; then one probe call is let through (half-open) — success closes the breaker,
  failure re-opens it.
- Scenes are tagged with the provider that supplied them, and `read_bands` goes back to
  that provider (its asset hrefs and scene ids mean nothing to the others). If that read
  fails, the same-day scene is looked up on the remaining providers and read from there.
- `read_scene` is `read_bands` plus provenance: it also returns the scene that actually
  supplied the pixels. After a failover that is the other provider's scene (its own id and
  provider name), not the one the caller asked about; batch.py stores that id and
  `observation_source()` instead of the requested scene's, so an observation row never
  names a provider or scene its pixels did not come from.
- Every provider's bands are on the same grid (`stac_source.output_grid(bbox)`) and dtype,
  and the composite checks it: a read whose shape or dtype differs counts as that provider
  failing, so failover cannot change a lake's pixel grid.
- If every provider fails, `AllProvidersFailedError` is raised: a controlled error naming
  each provider's failure, which batch.py already records per lake instead of crashing.

Decisions worth knowing:
- An *empty* result is a success, not a failure: "no scene yet" (e.g. indexing lag) is not
  provider health. Only exceptions count.
- Every failure, failover and breaker transition is logged as a `key=value` event line
  (`provider_retry`, `provider_failure`, `provider_failover`, `circuit_open`,
  `circuit_half_open`, `circuit_closed`, `provider_skipped`), and `health()` /
  `log_health()` give a per-provider snapshot — that is the "metrics log" of the issue.
- Breaker state lives in the instance. service.py builds one per run, which is what
  matters: a run is where hundreds of calls hit a failing provider. Nothing persists
  between daily runs.
- No jitter on the backoff: calls are sequential from one process, so there is no herd.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from enum import StrEnum

import numpy as np
import requests
from rasterio.errors import RasterioIOError

from pipeline.stac_source import BAND_DTYPE, SceneRef, SceneSource, output_grid

logger = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]

# HTTP statuses worth retrying: timeouts, rate limits and server-side failures.
TRANSIENT_STATUS_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_BASE_SECONDS = 1.0
DEFAULT_BACKOFF_MAX_SECONDS = 30.0
DEFAULT_FAILURE_THRESHOLD = 3
DEFAULT_COOLDOWN_SECONDS = 300.0


class AllProvidersFailedError(RuntimeError):
    """Every provider failed or was skipped for `operation`. `errors` maps provider name to
    the reason, so the per-lake error recorded by batch.py says what actually went wrong."""

    def __init__(self, operation: str, errors: dict[str, str]) -> None:
        self.operation = operation
        self.errors = errors
        detail = (
            "; ".join(f"{name}: {reason}" for name, reason in errors.items()) or "no providers configured"
        )
        super().__init__(f"all scene providers failed for {operation} ({detail})")


class InvalidBandsError(ValueError):
    """A provider returned bands that break the SceneSource contract (missing band, not 2-D,
    or bands of different shapes) — treated as that provider failing, not passed on."""


def _status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)  # ProviderHTTPError, CdseAuthError, pystac APIError
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)  # requests.HTTPError
    if response is not None and isinstance(getattr(response, "status_code", None), int):
        return response.status_code
    return None


def is_transient(exc: BaseException) -> bool:
    """True when retrying the same call on the same provider might succeed."""
    status = _status_code(exc)
    if status is not None:
        return status in TRANSIENT_STATUS_CODES
    return isinstance(
        exc, (requests.ConnectionError, requests.Timeout, ConnectionError, TimeoutError, RasterioIOError)
    )


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """closed -> open after `failure_threshold` consecutive failures; open -> half_open once
    `cooldown_seconds` have passed (exactly one probe call is allowed); half_open -> closed
    on success, -> open again on failure. Thread-safe: the service runs jobs on threads."""

    def __init__(
        self,
        name: str,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1")
        self.name = name
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._probing = False

    def _state_locked(self) -> CircuitState:
        if self._opened_at is None:
            return CircuitState.CLOSED
        if self._clock() - self._opened_at >= self._cooldown:
            return CircuitState.HALF_OPEN
        return CircuitState.OPEN

    @property
    def state(self) -> CircuitState:
        with self._lock:
            return self._state_locked()

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    def allow_request(self) -> bool:
        with self._lock:
            state = self._state_locked()
            if state is CircuitState.CLOSED:
                return True
            if state is CircuitState.HALF_OPEN and not self._probing:
                self._probing = True
                logger.info("circuit_half_open provider=%s probing", self.name)
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            if self._opened_at is not None:
                logger.info("circuit_closed provider=%s recovered", self.name)
            self._consecutive_failures = 0
            self._opened_at = None
            self._probing = False

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            if self._opened_at is not None:
                if self._state_locked() is CircuitState.HALF_OPEN:  # the probe failed
                    self._open_locked("probe failed")
            elif self._consecutive_failures >= self._threshold:
                self._open_locked(f"{self._consecutive_failures} consecutive failures")

    def _open_locked(self, reason: str) -> None:
        self._opened_at = self._clock()
        self._probing = False
        logger.warning("circuit_open provider=%s reason=%r cooldown_s=%s", self.name, reason, self._cooldown)


@dataclass
class _Provider:
    name: str
    factory: Callable[[], SceneSource]
    breaker: CircuitBreaker
    source: SceneSource | None = None
    successes: int = 0
    failures: int = 0
    last_error: str | None = None
    last_success_at: str | None = None


class MultiProviderSceneSource:
    """`providers` is (name, factory) in priority order. Factories are called lazily, inside
    the guarded call, because building a real source touches the network (STAC `Client.open`):
    a provider that is down at construction time must fail over like any other failure."""

    def __init__(
        self,
        providers: Sequence[tuple[str, Callable[[], SceneSource]]],
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        backoff_max_seconds: float = DEFAULT_BACKOFF_MAX_SECONDS,
        failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        names = [name for name, _ in providers]
        if len(set(names)) != len(names):
            raise ValueError(f"provider names must be unique, got {names}")
        self._providers = [
            _Provider(name, factory, CircuitBreaker(name, failure_threshold, cooldown_seconds, clock))
            for name, factory in providers
        ]
        self._by_name = {p.name: p for p in self._providers}
        self._max_attempts = max_attempts
        self._backoff_base = backoff_base_seconds
        self._backoff_max = backoff_max_seconds
        self._sleep = sleep

    # --- SceneSource ---------------------------------------------------------------

    def find_recent_scenes(self, bbox: BBox, limit: int = 12) -> list[SceneRef]:
        return self._find("find_recent_scenes", lambda src: src.find_recent_scenes(bbox, limit))

    def find_scenes_in_range(self, bbox: BBox, start: date, end: date) -> list[SceneRef]:
        return self._find("find_scenes_in_range", lambda src: src.find_scenes_in_range(bbox, start, end))

    def read_bands(self, scene: SceneRef, bands: list[str], bbox: BBox) -> dict[str, np.ndarray]:
        return self.read_scene(scene, bands, bbox)[0]

    def read_scene(
        self, scene: SceneRef, bands: list[str], bbox: BBox
    ) -> tuple[dict[str, np.ndarray], SceneRef]:
        """Like read_bands, but also returns the scene that supplied the pixels: `scene`
        itself unless its provider failed and another provider's same-day scene was read."""
        primary = self._by_name.get(scene.provider)
        if primary is None:
            raise ValueError(
                f"scene {scene.scene_id!r} has provider {scene.provider!r}, which is not one of "
                f"{list(self._by_name)} — scenes must come from this source's find_* methods"
            )

        errors: dict[str, str] = {}
        failed: list[str] = []
        if primary.breaker.allow_request():
            try:
                pixels = self._attempt(
                    primary,
                    "read_bands",
                    lambda src: _checked(src.read_bands(scene, bands, bbox), bands, bbox),
                )
                return pixels, scene
            except Exception as exc:  # noqa: BLE001 — recorded in _attempt; fail over below
                errors[primary.name] = _describe(exc)
        else:
            errors[primary.name] = "circuit open"
            logger.info("provider_skipped provider=%s op=read_bands reason='circuit open'", primary.name)
        failed.append(primary.name)

        # The supplying provider is unavailable: read the same acquisition day elsewhere.
        for provider in self._providers:
            if provider is primary:
                continue
            if not provider.breaker.allow_request():
                errors[provider.name] = "circuit open"
                logger.info("provider_skipped provider=%s op=read_bands reason='circuit open'", provider.name)
                continue
            try:
                result = self._attempt(
                    provider, "read_bands", lambda src: self._read_same_day(src, scene, bands, bbox)
                )
            except Exception as exc:  # noqa: BLE001 — recorded in _attempt
                errors[provider.name] = _describe(exc)
                failed.append(provider.name)
                continue
            if result is None:
                errors[provider.name] = f"no scene for {scene.captured_at}"
                continue
            pixels, supplier = result
            logger.warning(
                "provider_failover op=read_bands scene=%s day=%s from=%s to=%s supplied_by=%s",
                scene.scene_id,
                scene.captured_at,
                ",".join(failed),
                provider.name,
                supplier.scene_id,
            )
            return pixels, replace(supplier, provider=provider.name)
        raise AllProvidersFailedError("read_bands", errors)

    # --- health --------------------------------------------------------------------

    def health(self) -> dict[str, dict]:
        """Per-provider snapshot: breaker state, counters and the last error."""
        return {
            p.name: {
                "state": p.breaker.state.value,
                "consecutive_failures": p.breaker.consecutive_failures,
                "successes": p.successes,
                "failures": p.failures,
                "last_error": p.last_error,
                "last_success_at": p.last_success_at,
            }
            for p in self._providers
        }

    def log_health(self) -> None:
        for name, h in self.health().items():
            logger.info(
                "provider_health provider=%s state=%s successes=%d failures=%d "
                "consecutive_failures=%d last_error=%r",
                name,
                h["state"],
                h["successes"],
                h["failures"],
                h["consecutive_failures"],
                h["last_error"],
            )

    # --- internals -----------------------------------------------------------------

    def _find(self, operation: str, call: Callable[[SceneSource], list[SceneRef]]) -> list[SceneRef]:
        errors: dict[str, str] = {}
        for provider in self._providers:
            if not provider.breaker.allow_request():
                errors[provider.name] = "circuit open"
                logger.info(
                    "provider_skipped provider=%s op=%s reason='circuit open'", provider.name, operation
                )
                continue
            try:
                scenes = self._attempt(provider, operation, call)
            except Exception as exc:  # noqa: BLE001 — recorded in _attempt
                errors[provider.name] = _describe(exc)
                continue
            if errors:
                logger.warning(
                    "provider_failover op=%s from=%s to=%s", operation, ",".join(errors), provider.name
                )
            return [replace(scene, provider=provider.name) for scene in scenes]
        raise AllProvidersFailedError(operation, errors)

    @staticmethod
    def _read_same_day(
        src: SceneSource, scene: SceneRef, bands: list[str], bbox: BBox
    ) -> tuple[dict[str, np.ndarray], SceneRef] | None:
        """Find the acquisition from `scene`'s day on `src` and read it, returning the pixels
        and the scene they came from; None if `src` answers but has no scene that day (not a
        provider failure). Scene ids differ per provider, so the day (plus the AOI bbox) is
        the only thing that identifies the acquisition."""
        candidates = [
            s
            for s in src.find_scenes_in_range(bbox, scene.captured_at, scene.captured_at)
            if s.captured_at == scene.captured_at
        ]
        if not candidates:
            return None
        best = min(candidates, key=lambda s: s.cloud_cover_pct)
        return _checked(src.read_bands(best, bands, bbox), bands, bbox), best

    def _attempt(self, provider: _Provider, operation: str, call: Callable[[SceneSource], object]):
        """Run `call` against `provider` with retry on transient errors. Records exactly one
        success or failure on the breaker per call, however many attempts it took."""
        for attempt in range(1, self._max_attempts + 1):
            try:
                if provider.source is None:
                    provider.source = provider.factory()
                result = call(provider.source)
            except Exception as exc:  # noqa: BLE001 — anything a provider raises is a provider failure
                if is_transient(exc) and attempt < self._max_attempts:
                    delay = min(self._backoff_base * 2 ** (attempt - 1), self._backoff_max)
                    logger.warning(
                        "provider_retry provider=%s op=%s attempt=%d/%d delay_s=%s error=%r",
                        provider.name,
                        operation,
                        attempt,
                        self._max_attempts,
                        delay,
                        _describe(exc),
                    )
                    self._sleep(delay)
                    continue
                provider.failures += 1
                provider.last_error = _describe(exc)
                provider.breaker.record_failure()
                logger.warning(
                    "provider_failure provider=%s op=%s attempts=%d transient=%s error=%r",
                    provider.name,
                    operation,
                    attempt,
                    is_transient(exc),
                    _describe(exc),
                )
                raise
            provider.successes += 1
            provider.last_success_at = datetime.now(UTC).isoformat()
            provider.breaker.record_success()
            return result
        raise AssertionError("unreachable: the loop always returns or raises")  # pragma: no cover


def _checked(bands_out: dict[str, np.ndarray], requested: list[str], bbox: BBox) -> dict[str, np.ndarray]:
    """Enforce the SceneSource contract before a provider's pixels reach NDWI: every requested
    band present, on the one grid `output_grid(bbox)` defines, in the one dtype. A provider
    that violates it is treated as failing rather than silently feeding a different grid
    downstream — which is what would make a failover change a lake's time series."""
    missing = [b for b in requested if b not in bands_out]
    if missing:
        raise InvalidBandsError(f"provider returned no data for bands {missing}")
    expected = output_grid(bbox).shape
    shapes = {b: np.shape(bands_out[b]) for b in requested}
    if any(shape != expected for shape in shapes.values()):
        raise InvalidBandsError(f"provider bands are not on the {expected} output grid: {shapes}")
    dtypes = {b: str(bands_out[b].dtype) for b in requested}
    if any(bands_out[b].dtype != BAND_DTYPE for b in requested):
        raise InvalidBandsError(f"provider bands are not {np.dtype(BAND_DTYPE)}: {dtypes}")
    return bands_out


def observation_source(scene: SceneRef) -> str | None:
    """The Observation.source label for the provider that supplied `scene`'s pixels:
    "sentinel2-<provider>" ("sentinel2-cdse" for CDSE, exactly what was always stored), or
    None for a scene whose source did not tag it, where the caller keeps its default."""
    return f"sentinel2-{scene.provider}" if scene.provider else None


# Which Observation.source wins when one lake-date was measured by more than one provider
# (a fallback day, then CDSE later supplying the same day). CDSE is the production reference
# measurement and the long-running series; the others are fallbacks. Anything not listed
# (an older label such as the API's default 'sentinel2') ranks after all of them.
SOURCE_PRIORITY = tuple(f"sentinel2-{name}" for name in ("cdse", "planetary-computer", "earth-search"))


def source_rank(source: str) -> int:
    return SOURCE_PRIORITY.index(source) if source in SOURCE_PRIORITY else len(SOURCE_PRIORITY)


def build_default_source(environ: dict[str, str] | None = None) -> MultiProviderSceneSource:
    """Production priority order: CDSE (when credentials are set) -> Planetary Computer ->
    Earth Search. Imports are local so tests and tools that never build a real source don't
    pay for the STAC/rasterio client modules."""
    env = os.environ if environ is None else environ
    providers: list[tuple[str, Callable[[], SceneSource]]] = []
    if env.get("CDSE_CLIENT_ID"):
        from pipeline.cdse_source import CdseSource

        providers.append(("cdse", CdseSource))
    else:
        logger.warning("CDSE_CLIENT_ID not set — CDSE (the production source) is not in the failover chain")
    from pipeline.earth_search_source import EarthSearchSource
    from pipeline.stac_source import PlanetaryComputerSource

    providers.append(("planetary-computer", PlanetaryComputerSource))
    providers.append(("earth-search", EarthSearchSource))
    return MultiProviderSceneSource(providers)


__all__ = [
    "AllProvidersFailedError",
    "CircuitBreaker",
    "CircuitState",
    "InvalidBandsError",
    "MultiProviderSceneSource",
    "build_default_source",
    "is_transient",
    "SOURCE_PRIORITY",
    "observation_source",
    "source_rank",
]
