"""MCP server exposing the issue tracker as four tools.

Read tools: search_issues, get_issue, get_oncall. Write tool: create_issue, which
requires an approval token bound to its exact arguments (see ekp.security.approvals).

Every tool:
- validates arguments with Pydantic constraints before any network call (malformed
  arguments never reach the tracker);
- maps upstream failures to a ToolError with a stable `kind:` prefix the agent can branch on
  (`unavailable:`, `not_found:`, `circuit_open:` ...), instead of leaking stack traces;
- reports attempts/retries/latency in its structured result so traces show tool behaviour.

See docs/TOOLS.md for the interaction contract.
"""

from __future__ import annotations

import hashlib
import secrets
from typing import Annotated, Literal

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from ekp.config import Settings
from ekp.mcp_tracker.client import CallStats, TrackerClient
from ekp.mcp_tracker.resilience import TrackerError
from ekp.security.approvals import ApprovalSigner

IssueId = Annotated[str, Field(pattern=r"^BUG-\d{1,6}$", description="Tracker id, e.g. BUG-1001")]
TeamId = Annotated[str, Field(pattern=r"^team-[a-z0-9-]{1,40}$", description="Team id, e.g. team-camera")]
Severity = Literal["S1", "S2", "S3", "S4"]


class ToolMeta(BaseModel):
    attempts: int
    retries: list[str]
    token_refreshes: int
    latency_ms: float

    @classmethod
    def of(cls, s: CallStats) -> ToolMeta:
        return cls(attempts=s.attempts, retries=s.retries, token_refreshes=s.token_refreshes, latency_ms=s.latency_ms)


class Issue(BaseModel):
    id: str
    component: str
    title: str
    description: str = ""
    signature: str | None = None
    failure_mode: str | None = None
    severity: str
    status: str
    fixed_in: str | None = None
    platform: str | None = None
    reported_on: str | None = None
    duplicate_of: str | None = None
    score: float | None = None


class SearchResult(BaseModel):
    total: int
    items: list[Issue]
    meta: ToolMeta


class IssueResult(BaseModel):
    issue: Issue
    meta: ToolMeta


class OnCall(BaseModel):
    team: str
    primary: str
    secondary: str
    meta: ToolMeta


class CreatedIssue(BaseModel):
    issue: Issue
    approved_run: str
    meta: ToolMeta


def _tool_error(exc: TrackerError) -> ToolError:
    return ToolError(f"{exc.kind}: {exc} (attempts={exc.attempts})")


def build_server(client: TrackerClient, signer: ApprovalSigner, components: set[str] | None = None) -> MCPServer:
    srv = MCPServer(
        "ekp-tracker",
        instructions="Issue tracker for the Aurora platform. Read tools are safe to call. create_issue "
                     "writes and only succeeds with an approval_token issued after human review.",
    )

    def check_component(component: str | None) -> None:
        if component is not None and components is not None and component not in components:
            raise ToolError(f"invalid: unknown component '{component}'")

    @srv.tool()
    async def search_issues(
        query: Annotated[str, Field(min_length=2, max_length=500, description="Free-text query")],
        component: Annotated[str | None, Field(description="Ontology component id, e.g. CameraISP")] = None,
        status: Literal["open", "fixed", "wontfix"] | None = None,
        limit: Annotated[int, Field(ge=1, le=10)] = 5,
    ) -> SearchResult:
        """Search existing issues (for duplicate detection). Ranked by term overlap; read-only."""
        check_component(component)
        try:
            data, stats = await client.search_issues(query, component, status, limit)
        except TrackerError as exc:
            raise _tool_error(exc) from exc
        return SearchResult(total=data["total"], items=[Issue(**i) for i in data["items"]], meta=ToolMeta.of(stats))

    @srv.tool()
    async def get_issue(issue_id: IssueId) -> IssueResult:
        """Fetch one issue by id. Errors with `not_found:` if it does not exist."""
        try:
            data, stats = await client.get_issue(issue_id)
        except TrackerError as exc:
            raise _tool_error(exc) from exc
        return IssueResult(issue=Issue(**data), meta=ToolMeta.of(stats))

    @srv.tool()
    async def get_oncall(team: TeamId) -> OnCall:
        """Current primary and secondary on-call handles for a team."""
        try:
            data, stats = await client.get_oncall(team)
        except TrackerError as exc:
            raise _tool_error(exc) from exc
        return OnCall(team=data["team"], primary=data["primary"], secondary=data["secondary"],
                      meta=ToolMeta.of(stats))

    @srv.tool()
    async def create_issue(
        title: Annotated[str, Field(min_length=5, max_length=200)],
        component: str,
        severity: Severity,
        description: Annotated[str, Field(min_length=1, max_length=5000)],
        approval_token: Annotated[str, Field(min_length=10, max_length=400)],
        failure_mode: str | None = None,
        signature: Annotated[str | None, Field(max_length=80)] = None,
        platform: Annotated[str | None, Field(max_length=40)] = None,
        reported_on: Annotated[str | None, Field(max_length=80)] = None,
    ) -> CreatedIssue:
        """Create an issue. CONSEQUENTIAL: requires an approval_token minted for exactly these arguments.

        Idempotent per approval: retrying with the same token returns the same issue.
        """
        check_component(component)
        payload = {"title": title, "component": component, "severity": severity, "description": description,
                   "failure_mode": failure_mode, "signature": signature, "platform": platform,
                   "reported_on": reported_on}
        try:
            run_id = signer.verify(approval_token, "create_issue", payload)
        except ValueError as exc:
            raise ToolError(f"unapproved: {exc}") from exc
        key = hashlib.sha256(approval_token.encode()).hexdigest()[:32]
        try:
            data, stats = await client.create_issue(payload, idempotency_key=key)
        except TrackerError as exc:
            raise _tool_error(exc) from exc
        return CreatedIssue(issue=Issue(**data), approved_run=run_id, meta=ToolMeta.of(stats))

    return srv


def make_tracker_client(settings: Settings, transport: httpx.AsyncBaseTransport | None = None,
                        **kw) -> TrackerClient:
    """Client for the configured tracker; with no URL, the mock tracker runs in-process (ASGI)."""
    base = settings.tracker_url
    configured = settings.tracker_client_secret
    secret = (configured.get_secret_value() if configured is not None else "") or None
    if not base:
        from ekp.mcp_tracker.upstream import UpstreamState, create_app

        secret = secret or secrets.token_urlsafe(24)  # both ends are in this process
        app = create_app(UpstreamState.load(failure_rate=settings.tracker_failure_rate,
                                            client_id=settings.tracker_client_id, client_secret=secret))
        transport = transport or httpx.ASGITransport(app=app)
        base = "http://tracker.local"
    elif not secret:
        raise ValueError("EKP_TRACKER_CLIENT_SECRET is required when EKP_TRACKER_URL is set")
    return TrackerClient(base, settings.tracker_client_id, secret,
                         transport=transport, scopes=("issues:read", "issues:write"), **kw)


def build_server_from_settings(settings: Settings, signer: ApprovalSigner | None = None) -> MCPServer:
    from ekp.knowledge.ontology import Ontology

    return build_server(make_tracker_client(settings), signer or ApprovalSigner(settings.approval_secret),
                        set(Ontology().components))
