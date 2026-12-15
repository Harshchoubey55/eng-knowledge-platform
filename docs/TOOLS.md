# Tool interactions

The agent workflows reach the outside world only through the tools below. Each tool says what it does, what it refuses, and how it fails. Workflows branch on the failure **kind**, never on message text.

```
LangGraph node ──> ToolRegistry ──┬─> local tools (retrieval, document versions, publish)
  (per-workflow     (permission,  │
   allowlist)        budget,      └─> MCP client ──> MCP server "ekp-tracker" ──> TrackerClient ──> tracker REST API
                     trace)                           (arg validation,           (OAuth, retry,
                                                       approval check)            circuit breaker)
```

## Who may call what

| Tool | Kind | triage | compare | Writes? |
|---|---|:---:|:---:|---|
| `search_issues` | MCP | ✓ | | no |
| `get_issue` | MCP | | | no (exposed over MCP for other clients) |
| `get_oncall` | MCP | ✓ | | no |
| `create_issue` | MCP | ✓ | | **yes**, needs an approval token |
| `retrieve_runbooks` | local | ✓ | | no |
| `get_versions`, `load_sections`, `find_mentions` | local | | ✓ | no |
| `publish_report` | local | | ✓ | **yes**, needs an approval token |

- Calling a tool outside the workflow's allowlist returns `denied` and is traced (`test_workflow_permissions`).
- Each run invocation has a tool budget (`EKP_AGENT_MAX_TOOL_CALLS`, default 10) and a graph step limit (`EKP_AGENT_MAX_STEPS`, default 25). Exceeding either fails the run with a recorded reason (`test_tool_budget_stops_run`, `test_step_limit_stops_run`).

## Failure kinds

| kind | Meaning | Retried by the client? | What the triage workflow does |
|---|---|---|---|
| `invalid` | Arguments failed schema validation (pattern, length, enum, unknown component). The request never left the server | no | n/a: workflow arguments are built from validated state |
| `not_found` | 404 from the tracker | no | n/a |
| `auth` | Credentials rejected, or 401 after one token refresh | no | run fails; fix configuration |
| `forbidden` | Token lacks a scope (e.g. `issues:write`) | no | `execute` reports `failed` |
| `unavailable` | 429/502/503/504 or a transport error, after `max_attempts` | yes, with backoff | duplicate check: **skip and disclose to the approver**; on-call: fall back to the team channel; create: report `failed` (safe to retry, idempotent) |
| `circuit_open` | Breaker open after repeated failures; upstream not called | no | same as `unavailable` |
| `unapproved` | `create_issue` without a token valid for these exact arguments | no | cannot happen on the normal path; an attempt is visible in the trace |
| `denied` / `budget` | Agent-side refusal (permission, budget) | no | budget stops the run |

## Resilience details (`src/ekp/mcp_tracker/`)

- **OAuth client credentials.** The token is cached and refreshed 30 s before it expires. On a 401 it is refreshed once, for example after early revocation. A refresh does not count as a failed attempt (`test_token_is_cached_and_refreshed_after_revocation`). The client secret comes from `EKP_TRACKER_CLIENT_SECRET` and is held only by `TokenProvider`.
- **Retry.** Exponential backoff with full jitter (base 0.2 s, cap 5 s, 4 attempts), retrying 429/502/503/504 and transport errors. `Retry-After` is honoured up to the cap (`test_retries_transient_errors_and_honours_retry_after`).
- **Idempotency.** Writes are retried only because they carry an `Idempotency-Key`. For `create_issue` the key is derived from the approval token, so a retried or replayed approved call returns the same issue (`test_create_issue_is_idempotent_across_retries`).
- **Circuit breaker.** It opens after 5 consecutive failures and allows one probe after 30 s. While it is open, no request reaches the upstream (`test_circuit_opens_then_recovers`).
- **Result metadata.** Every tool result includes `meta: {attempts, retries, token_refreshes, latency_ms}`, so the trace shows what a call cost.

## Approval tokens (`src/ekp/security/approvals.py`)

1. The workflow pauses before any write (LangGraph `interrupt`). The pending proposal is stored on the run.
2. A **different user** approves through the API, optionally editing whitelisted fields: severity and component for triage, title for compare. The edits are validated.
3. The runner mints `HMAC(run id, tool, expiry, canonical JSON of the final arguments)`.
4. The tool re-verifies the token against the arguments it actually received. A changed argument, a forged token or an expired token gives `unapproved` (`test_create_issue_requires_matching_approval`, `test_publish_requires_matching_approval`).

The token is redacted in traces and removed from stored run output.

This does not stop a person from approving a bad proposal. It stops the agent, or text injected into its inputs, from turning one approval into a different write.

## Traces

Every node and every tool call adds one event to the run's trace (`agent_runs.trace`):

```json
{"type": "tool", "step": "find_duplicates", "tool": "search_issues",
 "args": {"query": "ISP_TIMEOUT", "component": "CameraISP", "limit": 5},
 "ok": true, "meta": {"attempts": 2, "retries": ["503"], "token_refreshes": 0, "latency_ms": 9.1},
 "latency_ms": 12.4}
```

Arguments pass through secret redaction. Keys named like credentials (`approval_token`, `client_secret`, ...) are replaced with `[redacted]`.

## The mock tracker

`src/ekp/mcp_tracker/upstream.py` stands in for an enterprise tracker. It has:

- OAuth client credentials with expiry, and `issues:read`/`issues:write` scopes;
- an idempotency-key store;
- scripted faults (`Fault(status, path_prefix, retry_after, delay_s)`) or a seeded random failure rate (`EKP_TRACKER_FAILURE_RATE`).

It is a mock. Real trackers differ in pagination, rate-limit headers and error bodies, and adapting `TrackerClient` to a real one is the work that remains. Run it standalone with `uvicorn ekp.mcp_tracker.upstream:create_app --factory --port 8081` and set `EKP_TRACKER_URL`. Run the MCP server on stdio for other MCP clients with `ekp mcp-tracker`.
