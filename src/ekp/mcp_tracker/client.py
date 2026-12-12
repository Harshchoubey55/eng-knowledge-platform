"""Typed async client for the upstream tracker: auth, retries, circuit breaker, error mapping."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx

from ekp.logging import get_logger
from ekp.mcp_tracker.resilience import (
    RETRYABLE_STATUS,
    CircuitBreaker,
    RetryPolicy,
    Sleep,
    TokenProvider,
    TrackerError,
    parse_retry_after,
)

log = get_logger(__name__)


@dataclass
class CallStats:
    """What one logical call cost: surfaced in tool results and agent traces."""

    attempts: int = 0
    retries: list[str] = field(default_factory=list)  # reason per retry, e.g. "503", "429 retry-after=1.0"
    token_refreshes: int = 0
    latency_ms: float = 0.0


class TrackerClient:
    def __init__(self, base_url: str, client_id: str, client_secret: str, *,
                 transport: httpx.AsyncBaseTransport | None = None, timeout_s: float = 5.0,
                 retry: RetryPolicy | None = None, breaker: CircuitBreaker | None = None,
                 scopes: tuple[str, ...] = ("issues:read",), sleep: Sleep = asyncio.sleep) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, transport=transport, timeout=timeout_s)
        self.tokens = TokenProvider(self._http, "/oauth/token", client_id, client_secret, scopes)
        self.retry = retry or RetryPolicy()
        self.breaker = breaker or CircuitBreaker()
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._http.aclose()

    async def request(self, method: str, path: str, *, params: dict | None = None, json: dict | None = None,
                      idempotency_key: str | None = None) -> tuple[Any, CallStats]:
        """One logical call. Retries transient failures; refreshes the token once on 401.

        POSTs are only retried because they carry an Idempotency-Key, so a retry after a
        lost response cannot create a second issue.
        """
        stats = CallStats()
        t0 = time.perf_counter()
        if method != "GET" and idempotency_key is None:
            idempotency_key = str(uuid.uuid4())
        refreshed = False
        attempt = 0
        try:
            while True:
                attempt += 1
                stats.attempts = attempt
                if not self.breaker.allow():
                    raise TrackerError("circuit_open", "tracker circuit is open after repeated failures; "
                                       "not calling it until the cool-down ends", attempts=attempt - 1)
                headers = {"Authorization": f"Bearer {await self.tokens.get()}"}
                if idempotency_key:
                    headers["Idempotency-Key"] = idempotency_key
                retry_after: float | None = None
                try:
                    resp = await self._http.request(method, path, params=params, json=json, headers=headers)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    self.breaker.record_failure()
                    reason = type(exc).__name__
                else:
                    if resp.status_code == 401 and not refreshed:
                        refreshed = True
                        stats.token_refreshes += 1
                        await self.tokens.get(force_refresh=True)
                        attempt -= 1  # an auth refresh is not a failed attempt
                        continue
                    if resp.status_code in RETRYABLE_STATUS:
                        self.breaker.record_failure()
                        retry_after = parse_retry_after(resp.headers.get("Retry-After"))
                        reason = str(resp.status_code) + (f" retry-after={retry_after}" if retry_after else "")
                    else:
                        self.breaker.record_success()
                        return self._result(resp, attempt), stats
                if attempt >= self.retry.max_attempts:
                    raise TrackerError("unavailable", f"tracker unavailable after {attempt} attempts ({reason})",
                                       attempts=attempt)
                stats.retries.append(reason)
                delay = self.retry.delay(attempt, retry_after)
                log.info("tracker retry", extra={"path": path, "reason": reason, "delay_s": round(delay, 3)})
                await self._sleep(delay)
        finally:
            stats.latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    @staticmethod
    def _result(resp: httpx.Response, attempts: int) -> Any:
        if resp.status_code < 400:
            return resp.json()
        detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith(
            "application/json") else resp.text
        kind = {401: "auth", 403: "forbidden", 404: "not_found", 422: "invalid", 400: "invalid"}.get(
            resp.status_code, "unavailable")
        raise TrackerError(kind, f"tracker returned {resp.status_code}: {detail}", status=resp.status_code,
                           attempts=attempts)

    # ----- typed operations -------------------------------------------------

    async def search_issues(self, query: str, component: str | None = None, status: str | None = None,
                            limit: int = 5) -> tuple[dict, CallStats]:
        params = {"q": query, "limit": limit, **({"component": component} if component else {}),
                  **({"status": status} if status else {})}
        return await self.request("GET", "/issues", params=params)

    async def get_issue(self, issue_id: str) -> tuple[dict, CallStats]:
        return await self.request("GET", f"/issues/{issue_id}")

    async def get_oncall(self, team: str) -> tuple[dict, CallStats]:
        return await self.request("GET", f"/oncall/{team}")

    async def create_issue(self, payload: dict, idempotency_key: str) -> tuple[dict, CallStats]:
        return await self.request("POST", "/issues", json=payload, idempotency_key=idempotency_key)
