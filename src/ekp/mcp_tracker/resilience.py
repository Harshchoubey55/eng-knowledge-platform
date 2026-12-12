"""Retry, circuit breaking and OAuth token handling for calls to the upstream tracker.

Each piece is small, synchronous in its decisions and takes injectable clocks/sleeps,
so the behaviour is unit-tested without real waiting.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx

RETRYABLE_STATUS = frozenset({429, 502, 503, 504})


class TrackerError(Exception):
    """A tracker call that failed in a way the caller should handle (not a bug).

    kind: auth | forbidden | not_found | invalid | unavailable | circuit_open
    """

    def __init__(self, kind: str, message: str, *, status: int | None = None, attempts: int = 1) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.attempts = attempts

    @property
    def retryable_later(self) -> bool:
        return self.kind in {"unavailable", "circuit_open"}


@dataclass
class RetryPolicy:
    """Exponential backoff with full jitter; honours Retry-After up to `max_delay_s`."""

    max_attempts: int = 4
    base_delay_s: float = 0.2
    max_delay_s: float = 5.0
    rng: random.Random = field(default_factory=random.Random)

    def delay(self, attempt: int, retry_after: float | None = None) -> float:
        """Seconds to wait before attempt `attempt + 1` (attempt counts from 1)."""
        if retry_after is not None:
            return min(max(retry_after, 0.0), self.max_delay_s)
        return self.rng.uniform(0, min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1)))


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None  # HTTP-date form is not used by this tracker; fall back to backoff


@dataclass
class CircuitBreaker:
    """Stop calling an upstream that keeps failing, then probe it after a cool-down.

    closed -> (failure_threshold consecutive failures) -> open -> (reset_timeout_s) -> half_open
    half_open -> one success -> closed; one failure -> open again.
    """

    failure_threshold: int = 5
    reset_timeout_s: float = 30.0
    clock: Callable[[], float] = time.monotonic
    state: str = "closed"
    failures: int = 0
    opened_at: float = 0.0

    def allow(self) -> bool:
        if self.state == "open" and self.clock() - self.opened_at >= self.reset_timeout_s:
            self.state = "half_open"
        return self.state != "open"

    def record_success(self) -> None:
        self.state, self.failures = "closed", 0

    def record_failure(self) -> None:
        self.failures += 1
        if self.state == "half_open" or self.failures >= self.failure_threshold:
            self.state, self.opened_at = "open", self.clock()


class TokenProvider:
    """OAuth 2.0 client-credentials token cache.

    The token is refreshed `skew_s` before it expires, and on demand after a 401
    (the upstream may revoke tokens early). The client secret is held only here.
    """

    def __init__(self, http: httpx.AsyncClient, token_url: str, client_id: str, client_secret: str,
                 scopes: tuple[str, ...] = ("issues:read",), skew_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._http = http
        self._url = token_url
        self._id = client_id
        self._secret = client_secret
        self._scopes = scopes
        self._skew = skew_s
        self._clock = clock
        self._token: str | None = None
        self._expires_at = 0.0
        self._lock = asyncio.Lock()
        self.fetches = 0

    async def get(self, force_refresh: bool = False) -> str:
        async with self._lock:
            if force_refresh or self._token is None or self._clock() >= self._expires_at - self._skew:
                await self._fetch()
            assert self._token is not None
            return self._token

    async def _fetch(self) -> None:
        resp = await self._http.post(self._url, data={
            "grant_type": "client_credentials", "client_id": self._id, "client_secret": self._secret,
            "scope": " ".join(self._scopes)})
        if resp.status_code in (400, 401):
            raise TrackerError("auth", "tracker rejected the client credentials", status=resp.status_code)
        if resp.status_code >= 400:
            raise TrackerError("unavailable", f"token endpoint returned {resp.status_code}", status=resp.status_code)
        body = resp.json()
        self._token = body["access_token"]
        self._expires_at = self._clock() + float(body.get("expires_in", 300))
        self.fetches += 1


Sleep = Callable[[float], Awaitable[None]]
