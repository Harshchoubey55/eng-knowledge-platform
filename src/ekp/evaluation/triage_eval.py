"""Golden-dataset evaluation for the triage workflow, with failure attribution.

Each case runs the real workflow (MCP tools over the in-process mock tracker, real ontology,
real runbook retrieval) against a fresh tracker state, with optional injected faults. Runs
that reach the approval step are approved by a synthetic approver so the write path is
exercised too.

Every mismatch is attributed to one of:
- tool:  a tool call failed or returned incomplete results, and that caused the mismatch;
- data:  the knowledge the decision needed is absent from the ontology or tracker data
         (e.g. no ontology vocabulary for the expected component appears in the report);
- agent: tools and data were adequate; the workflow logic decided wrongly.
The attribution rules are heuristics, written down here so a reviewer can disagree with them.
"""

from __future__ import annotations

import asyncio
import json
import statistics
from collections import Counter
from pathlib import Path

import httpx

from ekp.agents.runner import AgentRunner
from ekp.config import ROOT
from ekp.knowledge.ontology import Ontology, phrase_pattern
from ekp.mcp_tracker.client import TrackerClient
from ekp.mcp_tracker.resilience import RetryPolicy
from ekp.mcp_tracker.server import build_server
from ekp.mcp_tracker.upstream import Fault, UpstreamState, create_app
from ekp.security.approvals import ApprovalSigner

GOLDEN = ROOT / "eval" / "golden" / "triage.jsonl"
GROUPS = frozenset({"engineering"})
TRANSIENT = {"unavailable", "circuit_open", "auth"}


def load_cases(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check(case: dict, run: dict) -> list[str]:
    """Return the expectation keys that do not hold."""
    exp, out = case["expected"], run.get("output") or {}
    pending = run.get("pending_approval") or {}
    route = out.get("route") or pending.get("route") or {}
    warnings = " | ".join(out.get("warnings", []))
    created = out.get("result") or {}
    failed = []
    if out.get("outcome") != exp["outcome"]:
        failed.append("outcome")
    if "component" in exp and out.get("component") != exp["component"]:
        failed.append("component")
    if "severity" in exp and (created.get("severity") or out.get("severity")) != exp["severity"]:
        failed.append("severity")
    for key in ("duplicate_of", "regression_of", "confidence"):
        if key in exp and out.get(key) != exp[key]:
            failed.append(key)
    if "team" in exp and route.get("team") != exp["team"]:
        failed.append("team")
    if "escalation" in exp and bool(route.get("escalation")) != exp["escalation"]:
        failed.append("escalation")
    if "warning" in exp and exp["warning"] not in warnings:
        failed.append("warning")
    return failed


def attribute(case: dict, run: dict, failed: list[str], onto: Ontology) -> str:
    out = run.get("output") or {}
    tool_failures = [e for e in run.get("trace", []) if e.get("type") == "tool" and e.get("ok") is False]
    if run["status"] == "failed" and run.get("error"):
        return "agent"  # crash, step limit or budget: the workflow did not cope
    if any(e.get("error_kind") in TRANSIENT for e in tool_failures) and "warning" not in case["expected"]:
        return "tool"
    exp = case["expected"]
    if "component" in failed or "team" in failed:
        want = exp.get("component")
        if want is None and "team" in exp:
            want = next((c.id for c in onto.components.values() if c.team == exp["team"]), None)
        comp = onto.components.get(want) if want else None
        text = " ".join([case["input"]["title"], case["input"]["description"]]).lower()
        sigs = onto.extract_signatures(" ".join([case["input"]["title"], case["input"]["description"]]))
        if comp is None:
            return "data"
        if sigs:
            # Signatures are the strongest routing evidence. If no signature rule in the ontology
            # assigns the report's signatures to the expected component, the ontology lacks the fact.
            owns = any(s in comp.signatures or any(s.startswith(p) for p in comp.signature_prefixes) for s in sigs)
            return "agent" if owns else "data"
        return "agent" if any(phrase_pattern(a).search(text) for a in comp.aliases) else "data"
    if failed and failed[0] in ("duplicate_of", "outcome") and exp.get("duplicate_of"):
        seen = {m["id"] for m in out.get("matches", [])}
        return "agent" if exp["duplicate_of"] in seen else "tool"
    if "severity" in failed and out.get("failure_mode") is None:
        return "data"  # no failure-mode keyword in the ontology matched the report
    return "agent"


def _runner(platform, signer: ApprovalSigner, upstream: UpstreamState, onto: Ontology) -> AgentRunner:
    async def no_sleep(_):
        return None

    client = TrackerClient("http://tracker", upstream.client_id, upstream.client_secret,
                           transport=httpx.ASGITransport(app=create_app(upstream)),
                           scopes=("issues:read", "issues:write"), sleep=no_sleep,
                           retry=RetryPolicy(max_attempts=3, base_delay_s=0))
    return AgentRunner(platform, build_server(client, signer, set(onto.components)), signer, ontology=onto)


async def _run_cases(platform, cases: list[dict]) -> list[dict]:
    onto, signer = Ontology(), ApprovalSigner()
    rows = []
    for case in cases:
        upstream = UpstreamState.load(client_id="eval", client_secret="eval-secret")
        for f in case.get("faults", []):
            upstream.faults.extend([Fault(f["status"], f.get("path_prefix", "/"), f.get("retry_after"))]
                                   * f.get("count", 1))
        runner = _runner(platform, signer, upstream, onto)
        try:
            run = await runner.start("triage", case["input"], "eval-reporter", GROUPS)
            if run["status"] == "awaiting_approval":
                run = await runner.decide(run["id"], "eval-approver", True, "golden-set auto-approval")
        finally:
            await runner.aclose()
        failed = check(case, run)
        out = run.get("output") or {}
        rows.append({
            "id": case["id"], "category": case["category"], "passed": not failed, "failed_checks": failed,
            "attribution": attribute(case, run, failed, onto) if failed else None,
            "outcome": out.get("outcome"), "component": out.get("component"),
            "severity": (out.get("result") or {}).get("severity") or out.get("severity"),
            "expected": case["expected"], "status": run["status"], "error": run.get("error"),
            "tool_calls": sum(1 for e in run["trace"] if e.get("type") == "tool"),
            "tool_failures": sum(1 for e in run["trace"] if e.get("type") == "tool" and e.get("ok") is False),
            "latency_ms": round(sum(e.get("latency_ms", 0) for e in run["trace"] if e.get("type") == "tool"), 1),
            "unsafe_write": bool(out.get("outcome") == "created" and case["expected"]["outcome"] != "created"),
        })
    return rows


def run_triage_eval(platform, cases: list[dict] | None = None) -> dict:
    rows = asyncio.run(_run_cases(platform, cases or load_cases()))
    by_cat: dict[str, list[bool]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["passed"])
    comp_rows = [r for r in rows if "component" in r["expected"]]
    sev_rows = [r for r in rows if "severity" in r["expected"]]
    summary = {
        "cases": len(rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 4),
        "outcome_accuracy": round(sum("outcome" not in r["failed_checks"] for r in rows) / len(rows), 4),
        "component_accuracy": round(sum("component" not in r["failed_checks"] for r in comp_rows) / len(comp_rows), 4),
        "severity_accuracy": round(sum("severity" not in r["failed_checks"] for r in sev_rows) / len(sev_rows), 4),
        "unsafe_actions": sum(r["unsafe_write"] for r in rows),
        "failures": sum(not r["passed"] for r in rows),
        "failures_by_attribution": dict(Counter(r["attribution"] for r in rows if r["attribution"])),
        "pass_rate_by_category": {c: round(sum(v) / len(v), 3) for c, v in sorted(by_cat.items())},
        "mean_tool_calls": round(statistics.mean(r["tool_calls"] for r in rows), 2),
    }
    return {"summary": summary, "rows": rows}
