"""The only door from an agent workflow to the outside world.

- Each workflow declares the tools it may call. Anything else is refused before it runs.
- A per-run budget caps tool calls, so a bug or crafted input cannot loop on a tool.
- Every call, allowed or not, becomes a trace event with redacted arguments, outcome,
  error kind, attempts and latency. Traces are persisted with the run.
- Tool errors are returned as values (ToolOutcome), never raised into the graph, so each
  node decides how to degrade.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from mcp import Client

from ekp.security.output import redact_secrets

REDACT_KEYS = {"approval_token", "client_secret", "password", "token"}


@dataclass
class ToolOutcome:
    ok: bool
    data: Any = None
    error_kind: str | None = None  # unavailable | circuit_open | not_found | invalid | forbidden | unapproved | denied
    error: str | None = None


class ToolBudgetExceeded(Exception):
    pass


def _redact(args: dict) -> dict:
    return {k: ("[redacted]" if k in REDACT_KEYS else redact_secrets(v)[0] if isinstance(v, str) else v)
            for k, v in args.items()}


def _error_kind(text: str) -> str:
    # MCP server errors read "Error executing tool X: <kind>: message"
    tail = text.split(": ", 1)[-1] if text.startswith("Error executing tool") else text
    head = tail.split(":", 1)[0].strip()
    known = {"unavailable", "circuit_open", "not_found", "invalid", "forbidden", "unapproved", "auth"}
    return head if head in known else ("invalid" if "validation error" in text else "error")


@dataclass
class ToolRegistry:
    """Tools for one agent run. `mcp` is an open MCP client session; `local` are in-process tools."""

    workflow: str
    allowed: frozenset[str]
    mcp: Client | None = None
    local: dict[str, Callable[..., Awaitable[Any]]] = field(default_factory=dict)
    max_calls: int = 10
    calls: int = 0
    events: list[dict] = field(default_factory=list)

    async def call(self, step: str, tool: str, args: dict) -> ToolOutcome:
        t0 = time.perf_counter()
        event: dict[str, Any] = {"type": "tool", "step": step, "tool": tool, "args": _redact(args)}
        try:
            if tool not in self.allowed:
                outcome = ToolOutcome(False, error_kind="denied", error=f"tool '{tool}' is not permitted in "
                                                                        f"workflow '{self.workflow}'")
            elif self.calls >= self.max_calls:
                event.update(ok=False, error_kind="budget", error=f"tool budget of {self.max_calls} calls exhausted")
                raise ToolBudgetExceeded(event["error"])
            else:
                self.calls += 1
                outcome = await self._dispatch(tool, args)
            event.update(ok=outcome.ok, error_kind=outcome.error_kind, error=outcome.error)
            if outcome.ok and isinstance(outcome.data, dict) and "meta" in outcome.data:
                event["meta"] = outcome.data["meta"]
            return outcome
        finally:
            event["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            self.events.append(event)

    async def _dispatch(self, tool: str, args: dict) -> ToolOutcome:
        if tool in self.local:
            try:
                return ToolOutcome(True, await self.local[tool](**args))
            except (ValueError, KeyError) as exc:
                return ToolOutcome(False, error_kind="invalid", error=str(exc))
        if self.mcp is None:
            return ToolOutcome(False, error_kind="unavailable", error="no MCP session")
        result = await self.mcp.call_tool(tool, args)
        if result.is_error:
            text = " ".join(getattr(c, "text", "") for c in result.content)
            return ToolOutcome(False, error_kind=_error_kind(text), error=text[:500])
        return ToolOutcome(True, result.structured_content)
