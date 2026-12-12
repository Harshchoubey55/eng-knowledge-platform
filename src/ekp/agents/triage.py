"""Bug-triage workflow (LangGraph).

intake -> classify -> retrieve_runbooks -> find_duplicates -> assess_severity -> route
       -> propose -> approval (human, interrupt) -> execute -> finalize

Short circuits to finalize: needs_info (no component evidence, or a fixed issue matched
but no version given), duplicate (open or wontfix issue with the same component and
signature), known_fixed (matched issue fixed in a later version than the reporter runs).

Decisions come from the ontology (component, owner, base severity, escalation), the
written severity policy (KB-GEN-001, encoded as rules) and tracker data. Retrieved
runbook text informs the engineer but never changes routing: it is untrusted and
unvalidated (see docs/decisions/knowledge-placement.md). No LLM is in the decision path.
"""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from ekp.agents.tools import ToolBudgetExceeded, ToolRegistry
from ekp.knowledge.ontology import Ontology
from ekp.security.injection import scan

TRIAGE_TOOLS = frozenset({"search_issues", "get_oncall", "create_issue", "retrieve_runbooks"})
SEVERITIES = ["S1", "S2", "S3", "S4"]


class TriageInput(BaseModel):
    title: str = Field(min_length=5, max_length=200)
    description: str = Field(min_length=10, max_length=5000)
    logs: str = Field(default="", max_length=20000)
    platform: str | None = Field(default=None, max_length=40)
    reported_on: str | None = Field(default=None, max_length=80, description="driver and version, e.g. cam_isp 3.4.1")
    customer_reported: bool = False
    blocks_release: bool = False
    repro_rate: Literal["always", "often", "rare", "once"] | None = None


class TriageState(TypedDict, total=False):
    run_id: str
    input: dict
    signatures: list[str]
    platform: str | None
    failure_mode: str | None
    component: str | None
    candidates: list[dict]
    confidence: str
    runbooks: list[dict]
    duplicate_check: str  # done | skipped
    matches: list[dict]
    duplicate_of: str | None
    regression_of: str | None
    severity: str
    severity_reasons: list[str]
    route: dict
    proposal: dict
    decision: dict
    outcome: str
    message: str
    result: dict
    warnings: Annotated[list[str], operator.add]
    trace: Annotated[list[dict], operator.add]


@dataclass
class TriageContext:
    tools: ToolRegistry
    ontology: Ontology


# ----- helpers -----------------------------------------------------------------

_VERSION = re.compile(r"^\s*([a-z][a-z0-9_]*)\s+v?(\d+(?:\.\d+)*)\s*$", re.I)


def parse_version(text: str | None) -> tuple[str, tuple[int, ...]] | None:
    """'cam_isp 3.4.1' -> ('cam_isp', (3, 4, 1))."""
    m = _VERSION.match(text or "")
    return (m.group(1).lower(), tuple(int(p) for p in m.group(2).split("."))) if m else None


def shift(severity: str, levels: int) -> str:
    """levels < 0 raises severity (towards S1)."""
    return SEVERITIES[min(max(SEVERITIES.index(severity) + levels, 0), len(SEVERITIES) - 1)]


def report_text(inp: dict) -> str:
    return "\n".join(x for x in (inp["title"], inp["description"], inp.get("logs", "")) if x)


def node_event(step: str, **data: Any) -> dict:
    return {"type": "node", "step": step, **data}


def drain(ctx: TriageContext) -> list[dict]:
    events, ctx.tools.events[:] = list(ctx.tools.events), []
    return events


# ----- graph -------------------------------------------------------------------


def build_triage_graph(ctx: TriageContext) -> StateGraph:
    onto = ctx.ontology

    async def intake(state: TriageState) -> dict:
        inp = state["input"]
        text = report_text(inp)
        warnings = []
        findings = scan(text)
        if findings:
            # The report is untrusted input. Injection text cannot steer decisions (no LLM, fixed
            # tools), but it is flagged so the human approver sees it.
            warnings.append(f"report contains instruction-like text ({', '.join(sorted({f.rule for f in findings}))});"
                            " treated as data")
        sigs = onto.extract_signatures(text)
        platform = inp.get("platform") or onto.detect_platform(text)
        fm = onto.detect_failure_mode(text)
        return {"signatures": sigs, "platform": platform, "failure_mode": fm, "warnings": warnings,
                "trace": [node_event("intake", signatures=sigs, platform=platform, failure_mode=fm,
                                     injection_findings=len(findings))]}

    async def classify(state: TriageState) -> dict:
        ranked = onto.rank_components(report_text(state["input"]), state["signatures"])
        cands = [c.model_dump() for c in ranked[:3]]
        if not ranked:
            return {"candidates": [], "component": None, "confidence": "none", "outcome": "needs_info",
                    "message": "No component could be identified. Please add the log signature (e.g. ISP_TIMEOUT), "
                               "the affected feature, or the driver name.",
                    "trace": [node_event("classify", candidates=[], confidence="none")]}
        top = ranked[0]
        margin = top.score - (ranked[1].score if len(ranked) > 1 else 0.0)
        confidence = "high" if top.score >= 3 and margin >= 1.5 else "low"
        warnings = [] if confidence == "high" else [
            f"component is uncertain: {', '.join(f'{c.component} ({c.score:g})' for c in ranked[:3])}"]
        return {"candidates": cands, "component": top.component, "confidence": confidence, "warnings": warnings,
                "trace": [node_event("classify", candidates=cands, confidence=confidence)]}

    async def retrieve_runbooks(state: TriageState) -> dict:
        comp = onto.components[state["component"]]
        query = " ".join([state["input"]["title"], *state["signatures"][:3], comp.label])
        out = await ctx.tools.call("retrieve_runbooks", "retrieve_runbooks", {"query": query, "k": 3})
        runbooks = out.data if out.ok else []
        warnings = [] if out.ok else [f"runbook retrieval failed: {out.error}"]
        return {"runbooks": runbooks, "warnings": warnings,
                "trace": [*drain(ctx), node_event("retrieve_runbooks", found=[r["filename"] for r in runbooks])]}

    async def find_duplicates(state: TriageState) -> dict:
        inp, comp = state["input"], state["component"]
        sig = state["signatures"][0] if state["signatures"] else None
        query = sig or inp["title"]
        out = await ctx.tools.call("find_duplicates", "search_issues", {"query": query, "component": comp, "limit": 5})
        if not out.ok:
            # Degrade: continue to a proposal, but tell the approver the check did not happen.
            return {"duplicate_check": "skipped", "matches": [],
                    "warnings": [f"duplicate check skipped: tracker {out.error_kind} ({out.error})"],
                    "trace": [*drain(ctx), node_event("find_duplicates", status="skipped")]}
        items = out.data["items"]
        same = [i for i in items if sig and i.get("signature") == sig and i["component"] == comp]
        update: dict[str, Any] = {"duplicate_check": "done",
                                  "matches": [{k: i.get(k) for k in ("id", "title", "status", "fixed_in", "signature",
                                                                     "score")} for i in items[:5]]}
        verdict = "new"
        if same:
            match = same[0]
            if match["status"] in ("open", "wontfix"):
                verdict = "duplicate"
                update.update(outcome="duplicate", duplicate_of=match["id"],
                              message=f"Duplicate of {match['id']} ({match['status']}): {match['title']}")
            elif match["status"] == "fixed":
                fixed, seen = parse_version(match.get("fixed_in")), parse_version(inp.get("reported_on"))
                if seen is None or fixed is None or seen[0] != fixed[0]:
                    verdict = "needs_version"
                    update.update(outcome="needs_info",
                                  message=f"Matches {match['id']}, fixed in {match.get('fixed_in')}. Which "
                                          f"{fixed[0] if fixed else 'driver'} version shows the problem?")
                elif seen[1] >= fixed[1]:
                    verdict = "regression"
                    update["regression_of"] = match["id"]
                else:
                    verdict = "known_fixed"
                    update.update(outcome="known_fixed",
                                  message=f"Known issue {match['id']}, fixed in {match['fixed_in']}; the report is on "
                                          f"{inp['reported_on']}. Upgrade and re-test.")
        return {**update, "trace": [*drain(ctx), node_event("find_duplicates", verdict=verdict,
                                                            match=same[0]["id"] if same else None)]}

    async def assess_severity(state: TriageState) -> dict:
        inp = state["input"]
        fm = state.get("failure_mode")
        sev = onto.failure_modes[fm].base_severity if fm else "S3"
        reasons = [f"base {sev} from failure mode {fm}" if fm else "base S3: failure mode not identified"]
        if inp.get("customer_reported") or inp.get("blocks_release"):
            sev = shift(sev, -1)
            reasons.append("raised one level: " + ("customer-reported" if inp.get("customer_reported")
                                                   else "blocks a release"))
        elif inp.get("repro_rate") in ("rare", "once"):
            sev = shift(sev, +1)
            reasons.append(f"lowered one level: reproduces {inp['repro_rate']} and seen only in engineering")
        if state.get("regression_of"):
            reasons.append(f"regression of {state['regression_of']} (linked; policy does not change severity)")
        return {"severity": sev, "severity_reasons": reasons,
                "trace": [node_event("assess_severity", severity=sev, reasons=reasons)]}

    async def route(state: TriageState) -> dict:
        comp = onto.components[state["component"]]
        r = {"team": comp.team, "channel": comp.team_channel, "escalation": None, "oncall": None}
        if state["severity"] == "S1" and comp.escalation_team:
            r["escalation"] = comp.escalation_team
        out = await ctx.tools.call("route", "get_oncall", {"team": comp.team})
        warnings = []
        if out.ok:
            r["oncall"] = {"primary": out.data["primary"], "secondary": out.data["secondary"]}
        else:
            warnings.append(f"on-call lookup failed ({out.error_kind}); notify {comp.team_channel} instead")
        return {"route": r, "warnings": warnings, "trace": [*drain(ctx), node_event("route", **r)]}

    async def propose(state: TriageState) -> dict:
        inp = state["input"]
        desc = inp["description"]
        if state.get("regression_of"):
            desc += f"\n\nRegression of {state['regression_of']} (reported on {inp.get('reported_on')})."
        if state.get("runbooks"):
            desc += "\n\nRelevant runbooks: " + "; ".join(
                f"{r['filename']} — {r['section']}" for r in state["runbooks"])
        proposal = {
            "title": inp["title"], "component": state["component"], "severity": state["severity"],
            "description": desc[:5000], "failure_mode": state.get("failure_mode"),
            "signature": state["signatures"][0] if state["signatures"] else None,
            "platform": state.get("platform"), "reported_on": inp.get("reported_on"),
        }
        return {"proposal": proposal, "trace": [node_event("propose", proposal=proposal)]}

    async def approval(state: TriageState) -> dict:
        decision = interrupt({"action": "create_issue", "proposal": state["proposal"], "route": state["route"],
                              "warnings": state.get("warnings", []), "confidence": state.get("confidence")})
        update: dict[str, Any] = {"decision": {k: v for k, v in decision.items() if k != "proposal"}}
        if decision.get("approved") and decision.get("proposal"):
            update["proposal"] = decision["proposal"]  # approver edits, already validated and signed by the runner
        update["trace"] = [node_event("approval", approved=decision.get("approved"), by=decision.get("by"),
                                      edited=decision.get("edited", []))]
        return update

    async def execute(state: TriageState) -> dict:
        args = {**state["proposal"], "approval_token": state["decision"]["approval_token"]}
        out = await ctx.tools.call("execute", "create_issue", args)
        if out.ok:
            return {"outcome": "created", "result": out.data["issue"],
                    "message": f"Created {out.data['issue']['id']} for {state['route']['team']}",
                    "trace": [*drain(ctx), node_event("execute", created=out.data["issue"]["id"])]}
        return {"outcome": "failed", "message": f"create_issue failed ({out.error_kind}): {out.error}",
                "trace": [*drain(ctx), node_event("execute", error_kind=out.error_kind)]}

    async def finalize(state: TriageState) -> dict:
        outcome = state.get("outcome")
        if outcome is None and state.get("decision") and not state["decision"].get("approved"):
            return {"outcome": "rejected", "message": f"Rejected by {state['decision'].get('by')}: "
                                                      f"{state['decision'].get('comment', '')}",
                    "trace": [node_event("finalize", outcome="rejected")]}
        return {"trace": [node_event("finalize", outcome=outcome)]}

    def after(field_set: str):
        def pick(state: TriageState) -> str:
            return "finalize" if state.get("outcome") else field_set
        return pick

    g = StateGraph(TriageState)
    for name, fn in [("intake", intake), ("classify", classify), ("retrieve_runbooks", retrieve_runbooks),
                     ("find_duplicates", find_duplicates), ("assess_severity", assess_severity), ("route", route),
                     ("propose", propose), ("approval", approval), ("execute", execute), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "classify")
    g.add_conditional_edges("classify", after("retrieve_runbooks"), ["retrieve_runbooks", "finalize"])
    g.add_edge("retrieve_runbooks", "find_duplicates")
    g.add_conditional_edges("find_duplicates", after("assess_severity"), ["assess_severity", "finalize"])
    g.add_edge("assess_severity", "route")
    g.add_edge("route", "propose")
    g.add_edge("propose", "approval")
    g.add_conditional_edges("approval", lambda s: "execute" if s["decision"].get("approved") else "finalize",
                            ["execute", "finalize"])
    g.add_edge("execute", "finalize")
    g.add_edge("finalize", END)
    return g


__all__ = ["TRIAGE_TOOLS", "ToolBudgetExceeded", "TriageContext", "TriageInput", "build_triage_graph"]
