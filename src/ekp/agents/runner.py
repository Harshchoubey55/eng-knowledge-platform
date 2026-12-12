"""Runs agent workflows: persistence, durable human approval, limits, failure handling.

A run is a LangGraph thread (thread_id = run id) checkpointed in SQLite or Postgres, so a run
waiting for approval survives a restart. The AgentRun row is the queryable record (status,
pending approval, trace) used by the API and UI.

Approval flow: the graph interrupts at its approval node. `decide()` checks the decision
(separate approver, allowed edits), mints an approval token bound to the exact final
arguments, and resumes the graph. The MCP server re-verifies that token before writing.
"""

from __future__ import annotations

import uuid
from contextlib import AsyncExitStack
from typing import Any

from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from mcp import Client
from mcp.server.mcpserver import MCPServer
from pydantic import ValidationError

from ekp.agents.compare import COMPARE_TOOLS, CompareContext, CompareInput, build_compare_graph, make_compare_tools
from ekp.agents.tools import ToolBudgetExceeded, ToolRegistry
from ekp.agents.triage import SEVERITIES, TRIAGE_TOOLS, TriageContext, TriageInput, build_triage_graph
from ekp.config import Settings
from ekp.knowledge.ontology import Ontology
from ekp.logging import get_logger
from ekp.platform import Platform
from ekp.retrieval.corpus import AccessFilter
from ekp.security.approvals import ApprovalSigner
from ekp.storage.models import AgentRun

log = get_logger(__name__)

WORKFLOWS = {"triage": TriageInput, "compare": CompareInput}
EDITABLE = {"triage": {"severity", "component"}, "compare": {"title"}}


class RunError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class AgentRunner:
    def __init__(self, platform: Platform, mcp_server: MCPServer | None, signer: ApprovalSigner,
                 ontology: Ontology | None = None, require_separate_approver: bool = True) -> None:
        self.platform = platform
        self.settings: Settings = platform.settings
        self.mcp_server = mcp_server
        self.signer = signer
        self.ontology = ontology or Ontology()
        self.require_separate_approver = require_separate_approver
        self._stack = AsyncExitStack()
        self._saver = None

    # ----- checkpointer -------------------------------------------------------

    async def saver(self):
        if self._saver is None:
            url = self.settings.database_url
            if url.startswith("postgresql"):
                from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
                from psycopg import AsyncConnection
                from psycopg.rows import dict_row

                conn = await AsyncConnection.connect(url.replace("+psycopg", ""), autocommit=True,
                                                     prepare_threshold=0, row_factory=dict_row)
                self._stack.push_async_callback(conn.close)
                self._saver = AsyncPostgresSaver(conn)
            else:
                import aiosqlite
                from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

                self.settings.var_dir.mkdir(parents=True, exist_ok=True)
                conn = await aiosqlite.connect(str(self.settings.var_dir / "checkpoints.db"))
                self._stack.push_async_callback(conn.close)
                self._saver = AsyncSqliteSaver(conn)
            await self._saver.setup()
        return self._saver

    async def aclose(self) -> None:
        await self._stack.aclose()
        self._saver = None

    # ----- tools ----------------------------------------------------------------

    def _local_tools(self, groups: frozenset[str]) -> dict:
        platform = self.platform

        async def retrieve_runbooks(query: str, k: int = 3) -> list[dict]:
            if not (2 <= len(query) <= 1000) or not (1 <= k <= 5):
                raise ValueError("query must be 2-1000 chars and k 1-5")
            access = AccessFilter(groups=groups, doc_classes=frozenset({"runbook", "known_issue"}),
                                  include_quarantined=False)
            res = platform.retriever().retrieve(query, access, k=k, mode=self.settings.retriever, rerank=False)
            return [{"filename": c.chunk.filename, "section": c.chunk.section, "page": c.chunk.page_start,
                     "chunk_id": c.chunk.id, "score": round(c.score, 4), "excerpt": c.chunk.text[:300]}
                    for c in res.chunks]

        return {"retrieve_runbooks": retrieve_runbooks, **make_compare_tools(platform, groups, self.signer)}

    def _graph(self, workflow: str, tools: ToolRegistry):
        if workflow == "triage":
            return build_triage_graph(TriageContext(tools=tools, ontology=self.ontology))
        return build_compare_graph(CompareContext(tools=tools, platform=self.platform))

    # ----- lifecycle --------------------------------------------------------------

    async def start(self, workflow: str, payload: dict, user: str, groups: frozenset[str]) -> dict:
        if workflow not in WORKFLOWS:
            raise RunError(f"unknown workflow '{workflow}'", 404)
        try:
            inp = WORKFLOWS[workflow].model_validate(payload)
        except ValidationError as exc:
            raise RunError(f"invalid input: {exc.errors(include_url=False)}", 422) from exc
        run_id = uuid.uuid4().hex
        with self.platform.db.session() as s:
            s.add(AgentRun(id=run_id, workflow=workflow, status="running", created_by=user,
                           input={**inp.model_dump(), "_groups": sorted(groups)}, trace=[]))
        state = {"run_id": run_id, "input": inp.model_dump()}
        return await self._advance(run_id, workflow, groups, state)

    async def decide(self, run_id: str, user: str, approved: bool, comment: str = "",
                     edits: dict | None = None, approver_groups: frozenset[str] | None = None) -> dict:
        run = self.get(run_id)
        if run["status"] != "awaiting_approval":
            raise RunError(f"run is {run['status']}, not awaiting approval", 409)
        if self.require_separate_approver and user == run["created_by"]:
            raise RunError("the requester cannot approve their own run", 403)
        groups = frozenset(run["input"].get("_groups", []))
        # The proposal can quote documents the requester could read; the approver must be able to read them too.
        if approver_groups is not None and not groups <= approver_groups:
            raise RunError("approver lacks access to some of the run's document groups", 403)
        decision: dict[str, Any] = {"approved": approved, "by": user, "comment": comment[:500]}
        if approved:
            pending = run["pending_approval"]
            final = dict(pending["proposal"])
            edits = edits or {}
            bad = set(edits) - EDITABLE[run["workflow"]]
            if bad:
                raise RunError(f"fields not editable at approval: {sorted(bad)}", 422)
            if "severity" in edits and edits["severity"] not in SEVERITIES:
                raise RunError("severity must be S1-S4", 422)
            if "component" in edits and edits["component"] not in self.ontology.components:
                raise RunError(f"unknown component {edits['component']}", 422)
            final.update(edits)
            decision.update(proposal=final, edited=sorted(edits),
                            approval_token=self.signer.sign(run_id, pending["action"], final))
        return await self._advance(run_id, run["workflow"], groups, Command(resume=decision))

    async def _advance(self, run_id: str, workflow: str, groups: frozenset[str], graph_input: Any) -> dict:
        allowed = TRIAGE_TOOLS if workflow == "triage" else COMPARE_TOOLS
        config = {"configurable": {"thread_id": run_id}, "recursion_limit": self.settings.agent_max_steps}
        status, error, pending, values = "failed", None, None, {}
        async with AsyncExitStack() as stack:
            mcp = await stack.enter_async_context(Client(self.mcp_server)) if self.mcp_server else None
            tools = ToolRegistry(workflow, allowed, mcp=mcp, local=self._local_tools(groups),
                                 max_calls=self.settings.agent_max_tool_calls)
            graph = self._graph(workflow, tools).compile(checkpointer=await self.saver())
            try:
                result = await graph.ainvoke(graph_input, config)
                values = {k: v for k, v in result.items() if k != "__interrupt__"}
                if result.get("__interrupt__"):
                    status, pending = "awaiting_approval", result["__interrupt__"][0].value
                else:
                    status = "failed" if values.get("outcome") == "failed" else "completed"
            except GraphRecursionError:
                error = f"step limit exceeded ({self.settings.agent_max_steps} graph steps)"
            except ToolBudgetExceeded as exc:
                error = str(exc)
            except Exception as exc:  # recorded on the run; never leaves the run in 'running'
                log.exception("agent run failed", extra={"run_id": run_id})
                error = f"{type(exc).__name__}: {exc}"[:500]
            if not values:
                snap = await graph.aget_state(config)
                values = dict(snap.values or {})
            trace = list(values.get("trace", [])) + [e for e in tools.events if e not in values.get("trace", [])]
        output = {k: v for k, v in values.items() if k not in ("trace", "input")}
        if "decision" in output:
            output["decision"] = {k: v for k, v in output["decision"].items() if k != "approval_token"}
        with self.platform.db.session() as s:
            run = s.get(AgentRun, run_id)
            run.status, run.error, run.pending_approval = status, error, pending
            run.output, run.trace = output, trace
        return self.get(run_id)

    def get(self, run_id: str) -> dict:
        with self.platform.db.session() as s:
            run = s.get(AgentRun, run_id)
            if run is None:
                raise RunError("run not found", 404)
            return {"id": run.id, "workflow": run.workflow, "status": run.status, "created_by": run.created_by,
                    "input": run.input, "output": run.output, "pending_approval": run.pending_approval,
                    "trace": run.trace, "error": run.error, "created_at": run.created_at.isoformat(),
                    "updated_at": run.updated_at.isoformat() if run.updated_at else None}

    def list(self, limit: int = 50) -> list[dict]:
        with self.platform.db.session() as s:
            runs = s.query(AgentRun).order_by(AgentRun.created_at.desc()).limit(limit).all()
            return [{"id": r.id, "workflow": r.workflow, "status": r.status, "created_by": r.created_by,
                     "outcome": (r.output or {}).get("outcome"), "created_at": r.created_at.isoformat()}
                    for r in runs]
