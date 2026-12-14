"""MCP tracker wrapper: auth, retries, circuit breaker, validation, approval-bound writes.

All tests run the mock tracker in-process over ASGI and use the real MCP client/server
protocol path (`mcp.Client(server)`), so tool schemas and error mapping are exercised too.
"""

import httpx
import pytest
from mcp import Client

from ekp.mcp_tracker.client import TrackerClient
from ekp.mcp_tracker.resilience import CircuitBreaker, RetryPolicy, TrackerError
from ekp.mcp_tracker.server import build_server
from ekp.mcp_tracker.upstream import Fault, UpstreamState, create_app
from ekp.security.approvals import ApprovalSigner

COMPONENTS = {"CameraISP", "GPU", "DDR", "Boot"}


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def upstream():
    return UpstreamState.load(client_id="cid", client_secret="csecret")


@pytest.fixture
def sleeps():
    return []


def make_client(upstream, sleeps, scopes=("issues:read", "issues:write"), secret="csecret", **kw):
    async def fake_sleep(s):
        sleeps.append(s)

    return TrackerClient("http://tracker", "cid", secret, transport=httpx.ASGITransport(app=create_app(upstream)),
                         sleep=fake_sleep, scopes=scopes, **kw)


@pytest.fixture
def signer():
    return ApprovalSigner("test-key")


@pytest.fixture
def server(upstream, sleeps, signer):
    return build_server(make_client(upstream, sleeps), signer, COMPONENTS)


def upstream_calls(upstream, path_prefix="/issues"):
    return [r for r in upstream.requests if r[1].startswith(path_prefix)]


async def test_search_and_get(server):
    async with Client(server) as c:
        r = await c.call_tool("search_issues", {"query": "ISP_TIMEOUT 4K60 HDR crash", "limit": 3})
        assert not r.is_error
        assert r.structured_content["items"][0]["id"] == "BUG-1001"
        assert r.structured_content["meta"]["attempts"] == 1
        r = await c.call_tool("get_issue", {"issue_id": "BUG-1001"})
        assert r.structured_content["issue"]["fixed_in"] == "cam_isp 3.4.0"


async def test_token_is_cached_and_refreshed_after_revocation(upstream, sleeps):
    client = make_client(upstream, sleeps)
    await client.get_issue("BUG-1001")
    await client.get_issue("BUG-1002")
    assert client.tokens.fetches == 1
    upstream.expire_all_tokens()  # tracker revokes tokens early
    data, stats = await client.get_issue("BUG-1003")
    assert data["id"] == "BUG-1003"
    assert stats.token_refreshes == 1 and client.tokens.fetches == 2
    assert stats.attempts == 1, "an auth refresh is not counted as a failed attempt"


async def test_retries_transient_errors_and_honours_retry_after(upstream, sleeps):
    upstream.faults.extend([Fault(503), Fault(429, retry_after=1.5)])
    client = make_client(upstream, sleeps, retry=RetryPolicy(max_attempts=4, base_delay_s=0.1))
    data, stats = await client.get_issue("BUG-1001")
    assert data["id"] == "BUG-1001"
    assert stats.attempts == 3
    assert stats.retries == ["503", "429 retry-after=1.5"]
    assert sleeps[1] == 1.5 and 0 <= sleeps[0] <= 0.1


async def test_gives_up_with_typed_error(server, upstream):
    upstream.faults.extend([Fault(503)] * 4)
    async with Client(server) as c:
        r = await c.call_tool("get_issue", {"issue_id": "BUG-1001"})
    assert r.is_error
    assert "unavailable: tracker unavailable after 4 attempts" in r.content[0].text


async def test_not_found_is_not_retried(server, upstream):
    async with Client(server) as c:
        r = await c.call_tool("get_issue", {"issue_id": "BUG-999999"})
    assert r.is_error and "not_found:" in r.content[0].text
    assert len(upstream_calls(upstream)) == 1


async def test_circuit_opens_then_recovers(upstream, sleeps):
    clock = Clock()
    breaker = CircuitBreaker(failure_threshold=3, reset_timeout_s=30, clock=clock)
    client = make_client(upstream, sleeps, retry=RetryPolicy(max_attempts=3), breaker=breaker)
    upstream.faults.extend([Fault(503)] * 3)
    with pytest.raises(TrackerError) as e:
        await client.get_issue("BUG-1001")
    assert e.value.kind == "unavailable" and breaker.state == "open"
    before = len(upstream_calls(upstream))
    with pytest.raises(TrackerError) as e:
        await client.get_issue("BUG-1001")
    assert e.value.kind == "circuit_open"
    assert len(upstream_calls(upstream)) == before, "an open circuit must not call the upstream"
    clock.t += 31  # cool-down passes: one probe is allowed and succeeds
    data, _ = await client.get_issue("BUG-1001")
    assert data["id"] == "BUG-1001" and breaker.state == "closed"


async def test_malformed_arguments_never_reach_upstream(server, upstream):
    bad_calls = [
        ("get_issue", {"issue_id": "BUG-1; DROP TABLE"}),
        ("get_issue", {"issue_id": "../../admin"}),
        ("search_issues", {"query": "x" * 501}),
        ("search_issues", {"query": "camera", "limit": 1000}),
        ("search_issues", {"query": "camera", "component": "NotAComponent"}),
        ("get_oncall", {"team": "team-camera\nX-Injected: 1"}),
        ("create_issue", {"title": "t", "component": "GPU", "severity": "S0", "description": "d",
                          "approval_token": "x" * 20}),
    ]
    async with Client(server) as c:
        for name, args in bad_calls:
            r = await c.call_tool(name, args)
            assert r.is_error, (name, args)
    assert upstream_calls(upstream) == [] and upstream_calls(upstream, "/oncall") == []


def issue_args(**over):
    args = {"title": "GPU hang in new title", "component": "GPU", "severity": "S2",
            "description": "Hang with GFX_HANG_DETECTED", "failure_mode": "Hang", "signature": "GFX_HANG_DETECTED",
            "platform": "Aurora A7", "reported_on": None}
    args.update(over)
    return args


async def test_create_issue_requires_matching_approval(server, signer, upstream):
    args = issue_args()
    token = signer.sign("run-1", "create_issue", args)
    async with Client(server) as c:
        r = await c.call_tool("create_issue", {**args, "approval_token": "run-1.9999999999.deadbeef"})
        assert r.is_error and "unapproved:" in r.content[0].text
        tampered = {**args, "severity": "S1"}  # approved S2, agent tries S1
        r = await c.call_tool("create_issue", {**tampered, "approval_token": token})
        assert r.is_error and "arguments changed" in r.content[0].text
        assert not [x for x in upstream.requests if x[0] == "POST" and x[1] == "/issues"]
        r = await c.call_tool("create_issue", {**args, "approval_token": token})
        assert not r.is_error, r.content
        created = r.structured_content
        assert created["approved_run"] == "run-1" and created["issue"]["status"] == "open"


async def test_create_issue_is_idempotent_across_retries(server, signer, upstream):
    args = issue_args()
    token = signer.sign("run-2", "create_issue", args)
    n_before = len(upstream.issues)
    upstream.faults.append(Fault(503, path_prefix="/issues"))
    async with Client(server) as c:
        r1 = await c.call_tool("create_issue", {**args, "approval_token": token})
        r2 = await c.call_tool("create_issue", {**args, "approval_token": token})  # replay
    assert r1.structured_content["meta"]["retries"] == ["503"]
    assert r1.structured_content["issue"]["id"] == r2.structured_content["issue"]["id"]
    assert len(upstream.issues) == n_before + 1


async def test_expired_approval_rejected(signer):
    token = signer.sign("run-3", "create_issue", {"a": 1}, now=0)
    with pytest.raises(ValueError, match="expired"):
        signer.verify(token, "create_issue", {"a": 1})


async def test_read_only_scope_cannot_write(upstream, sleeps, signer):
    srv = build_server(make_client(upstream, sleeps, scopes=("issues:read",)), signer, COMPONENTS)
    args = issue_args()
    async with Client(srv) as c:
        r = await c.call_tool("create_issue", {**args, "approval_token": signer.sign("r", "create_issue", args)})
    assert r.is_error and "forbidden:" in r.content[0].text


async def test_bad_client_secret_is_auth_error(upstream, sleeps):
    client = make_client(upstream, sleeps, secret="wrong")
    with pytest.raises(TrackerError) as e:
        await client.get_issue("BUG-1001")
    assert e.value.kind == "auth"


async def test_tool_schemas_are_constrained(server):
    async with Client(server) as c:
        tools = {t.name: t for t in (await c.list_tools()).tools}
    assert set(tools) == {"search_issues", "get_issue", "get_oncall", "create_issue"}
    assert tools["get_issue"].input_schema["properties"]["issue_id"]["pattern"] == r"^BUG-\d{1,6}$"
    assert "approval_token" in tools["create_issue"].input_schema["required"]
