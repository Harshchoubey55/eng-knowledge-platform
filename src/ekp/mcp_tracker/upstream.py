"""A stand-in for an enterprise issue-tracker REST API.

It exists so that the MCP wrapper is exercised against the things real trackers do:

- OAuth 2.0 client-credentials tokens that expire (`POST /oauth/token`).
- Scopes: `issues:read` and `issues:write`.
- 401 on an expired or revoked token, 403 on a missing scope.
- 429 with `Retry-After`, 503 and slow responses, injected deterministically
  (a fault script) or randomly (a seeded failure rate).

It is a mock: the data is the fictional tracker in `data/tracker/`, and the state lives in memory.
Run it standalone with `uvicorn ekp.mcp_tracker.upstream:create_app --factory --port 8081`.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import Depends, FastAPI, Form, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ekp.config import DATA_DIR
from ekp.embedding.text import tokenize

TRACKER_DIR = DATA_DIR / "tracker"


@dataclass
class Fault:
    """One scripted failure: the next request matching `path_prefix` gets this response."""

    status: int  # 429, 503, 500, or 0 for "delay only"
    path_prefix: str = "/"
    retry_after: float | None = None
    delay_s: float = 0.0


@dataclass
class UpstreamState:
    issues: dict[str, dict]
    oncall: dict[str, dict]
    client_id: str
    client_secret: str
    token_ttl_s: float = 300.0
    failure_rate: float = 0.0
    rng: random.Random = field(default_factory=lambda: random.Random(7))
    tokens: dict[str, tuple[float, frozenset[str]]] = field(default_factory=dict)  # token -> (expiry, scopes)
    faults: deque[Fault] = field(default_factory=deque)
    requests: list[tuple[str, str, int]] = field(default_factory=list)  # (method, path, status) audit log
    next_id: int = 0

    @classmethod
    def load(cls, directory: Path = TRACKER_DIR, **kw) -> UpstreamState:
        issues = {i["id"]: i for i in json.loads((directory / "issues.json").read_text())}
        oncall = json.loads((directory / "oncall.json").read_text())
        kw.setdefault("client_id", os.environ.get("EKP_TRACKER_CLIENT_ID", "ekp-agent"))
        kw.setdefault("client_secret", os.environ.get("EKP_TRACKER_CLIENT_SECRET", "dev-tracker-secret"))
        state = cls(issues=issues, oncall=oncall, **kw)
        state.next_id = max(int(i.split("-")[1]) for i in issues) + 1
        return state

    def expire_all_tokens(self) -> None:
        self.tokens = {t: (0.0, s) for t, (_, s) in self.tokens.items()}


class NewIssue(BaseModel):
    title: str = Field(min_length=5, max_length=200)
    component: str
    severity: str = Field(pattern=r"^S[1-4]$")
    description: str = Field(max_length=5000)
    failure_mode: str | None = None
    signature: str | None = None
    platform: str | None = None
    reported_on: str | None = None
    duplicate_of: str | None = None
    labels: list[str] = Field(default_factory=list)


def _score(issue: dict, terms: set[str]) -> float:
    title = set(tokenize(issue["title"]))
    body = set(tokenize(" ".join(str(issue.get(k) or "") for k in ("description", "signature", "component"))))
    return 2.0 * len(terms & title) + len(terms & body)


def create_app(state: UpstreamState | None = None) -> FastAPI:
    state = state or UpstreamState.load(failure_rate=float(os.environ.get("EKP_TRACKER_FAILURE_RATE", "0")))
    app = FastAPI(title="Mock issue tracker", version="1.0")
    app.state.tracker = state

    @app.middleware("http")
    async def faults(request: Request, call_next):
        path = request.url.path
        if path != "/oauth/token":
            fault = None
            if state.faults and path.startswith(state.faults[0].path_prefix):
                fault = state.faults.popleft()
            elif state.failure_rate and state.rng.random() < state.failure_rate:
                fault = Fault(status=state.rng.choice([429, 503]), retry_after=0.01)
            if fault:
                if fault.delay_s:
                    await asyncio.sleep(fault.delay_s)
                if fault.status:
                    state.requests.append((request.method, path, fault.status))
                    headers = {"Retry-After": str(fault.retry_after)} if fault.retry_after is not None else {}
                    return JSONResponse({"error": "injected fault"}, status_code=fault.status, headers=headers)
        response = await call_next(request)
        state.requests.append((request.method, path, response.status_code))
        return response

    def scopes_for(authorization: str | None = Header(default=None)) -> frozenset[str]:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "missing bearer token", headers={"WWW-Authenticate": "Bearer"})
        entry = state.tokens.get(authorization[7:])
        if entry is None or entry[0] < time.monotonic():
            raise HTTPException(401, "invalid or expired token",
                                headers={"WWW-Authenticate": 'Bearer error="invalid_token"'})
        return entry[1]

    def need(scope: str):
        def check(scopes: frozenset[str] = Depends(scopes_for)) -> None:
            if scope not in scopes:
                raise HTTPException(403, f"token lacks scope {scope}")
        return check

    @app.post("/oauth/token")
    async def token(grant_type: str = Form(...), client_id: str = Form(...), client_secret: str = Form(...),
                    scope: str = Form("issues:read")):
        if grant_type != "client_credentials":
            raise HTTPException(400, "unsupported_grant_type")
        if not (secrets.compare_digest(client_id, state.client_id)
                and secrets.compare_digest(client_secret, state.client_secret)):
            raise HTTPException(401, "invalid_client")
        granted = frozenset(scope.split()) & {"issues:read", "issues:write"}
        tok = secrets.token_urlsafe(24)
        state.tokens[tok] = (time.monotonic() + state.token_ttl_s, granted)
        return {"access_token": tok, "token_type": "Bearer", "expires_in": state.token_ttl_s,
                "scope": " ".join(sorted(granted))}

    @app.get("/issues", dependencies=[Depends(need("issues:read"))])
    async def search(q: str = "", component: str | None = None, status: str | None = None, limit: int = 10):
        terms = set(tokenize(q))
        hits = []
        for issue in state.issues.values():
            if component and issue["component"] != component:
                continue
            if status and issue["status"] != status:
                continue
            score = _score(issue, terms) if terms else 1.0
            if score > 0:
                hits.append((score, issue))
        hits.sort(key=lambda h: (-h[0], h[1]["id"]))
        return {"total": len(hits), "items": [dict(i, score=s) for s, i in hits[: max(1, min(limit, 50))]]}

    @app.get("/issues/{issue_id}", dependencies=[Depends(need("issues:read"))])
    async def get_issue(issue_id: str):
        if issue_id not in state.issues:
            raise HTTPException(404, f"issue {issue_id} not found")
        return state.issues[issue_id]

    @app.post("/issues", status_code=201, dependencies=[Depends(need("issues:write"))])
    async def create(issue: NewIssue, idempotency_key: str | None = Header(default=None)):
        if idempotency_key:
            for existing in state.issues.values():
                if existing.get("idempotency_key") == idempotency_key:
                    return JSONResponse(existing, status_code=200)
        new_id = f"BUG-{state.next_id}"
        state.next_id += 1
        record = {"id": new_id, **issue.model_dump(), "status": "open", "fixed_in": None,
                  "idempotency_key": idempotency_key}
        state.issues[new_id] = record
        return record

    @app.get("/oncall/{team}", dependencies=[Depends(need("issues:read"))])
    async def oncall(team: str):
        if team not in state.oncall:
            raise HTTPException(404, f"no on-call rota for {team}")
        return {"team": team, **state.oncall[team]}

    return app
