"""Document version comparison workflow (LangGraph).

resolve -> align -> diff -> stale_check -> propose -> approval (human) -> execute -> finalize

Given the newer version of a document, it compares against the previous version,
reports changed numeric values sentence by sentence with page/section citations, finds
other current documents that still state the old value (stale knowledge), and, after
human approval, publishes the change report into the knowledge base.

Publishing is approval-gated because it changes what every user retrieves. The report's
audience is everyone who can read both versions, and it quotes other documents only if that
whole audience can already read them, so publishing cannot widen access.
Everything is deterministic and extractive: values and sentences are quoted from the
documents, not generated.
"""

from __future__ import annotations

import difflib
import operator
import re
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from sqlalchemy import select

from ekp.agents.tools import ToolRegistry
from ekp.chunking.strategies import split_sentences
from ekp.generation.answerer import _QUANTITY
from ekp.ingestion.pipeline import acl_covers
from ekp.platform import Platform
from ekp.retrieval.corpus import PUBLIC, AccessFilter
from ekp.security.approvals import ApprovalSigner
from ekp.storage.models import Chunk, Document

COMPARE_TOOLS = frozenset({"get_versions", "load_sections", "find_mentions", "publish_report"})


class CompareInput(BaseModel):
    filename: str = Field(min_length=3, max_length=255,
                          description="the newer version, e.g. thermal-design-guide-v2.0.pdf")
    base_filename: str | None = Field(default=None, max_length=255, description="defaults to the previous version")


class CompareState(TypedDict, total=False):
    run_id: str
    input: dict
    new: dict
    old: dict
    sections: dict
    changes: list[dict]
    stale: list[dict]
    proposal: dict
    decision: dict
    outcome: str
    message: str
    result: dict
    warnings: Annotated[list[str], operator.add]
    trace: Annotated[list[dict], operator.add]


@dataclass
class CompareContext:
    tools: ToolRegistry
    platform: Platform


# ----- text helpers ------------------------------------------------------------


def section_key(section: str | None) -> str:
    last = (section or "").split(" > ")[-1]
    return re.sub(r"^\s*[\d.]+\s*", "", last).strip().lower()


def strip_breadcrumb(text: str) -> str:
    return re.sub(r"^\[[^\]]*\]\n", "", text)


def mask_numbers(sentence: str) -> str:
    return re.sub(r"\d+(?:\.\d+)?", "#", sentence.lower())


def quantities(sentence: str) -> list[str]:
    return [" ".join(v.split()) + " " + u for v, u in _QUANTITY.findall(sentence)]


def numeric_changes(old_text: str, new_text: str) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Pair sentences that are identical once numbers are masked but differ in their numbers.

    Returns (changed pairs, sentences only in old, sentences only in new). Sentences reported
    as removed/added are those with no counterpart at similarity >= 0.6.
    """
    old_s = [" ".join(x.split()) for x in split_sentences(old_text)]
    new_s = [" ".join(x.split()) for x in split_sentences(new_text)]
    changed, matched_old, matched_new = [], set(), set()
    for j, ns in enumerate(new_s):
        best, best_i = 0.0, None
        for i, os_ in enumerate(old_s):
            if i in matched_old:
                continue
            r = difflib.SequenceMatcher(None, mask_numbers(os_), mask_numbers(ns)).ratio()
            if r > best:
                best, best_i = r, i
        if best_i is not None and best >= 0.6:
            matched_old.add(best_i)
            matched_new.add(j)
            if old_s[best_i] != ns and best >= 0.9 and quantities(old_s[best_i]) != quantities(ns):
                changed.append((old_s[best_i], ns))
    removed = [s for i, s in enumerate(old_s) if i not in matched_old]
    added = [s for j, s in enumerate(new_s) if j not in matched_new]
    return changed, removed, added


def make_compare_tools(platform: Platform, groups: frozenset[str], signer: ApprovalSigner) -> dict:
    access = AccessFilter(groups=groups)

    async def get_versions(filename: str, base_filename: str | None = None) -> dict:
        with platform.db.session() as s:
            new = s.execute(select(Document).where(Document.filename == filename,
                                                   Document.status == "indexed")).scalars().first()
            if new is None or not access.can_read(new.acl_groups):
                raise ValueError(f"document '{filename}' not found")  # unreadable looks the same as missing
            if base_filename:
                old = s.execute(select(Document).where(Document.filename == base_filename,
                                                       Document.status == "indexed")).scalars().first()
            else:
                old = s.get(Document, new.previous_version_id) if new.previous_version_id else None
            if old is None or not access.can_read(old.acl_groups):
                raise ValueError(f"no earlier readable version of '{filename}'")
            meta = lambda d: {"id": d.id, "filename": d.filename, "title": d.title, "version": d.version,  # noqa: E731
                              "acl": list(d.acl_groups)}
            return {"new": meta(new), "old": meta(old)}

    async def load_sections(document_id: str) -> list[dict]:
        with platform.db.session() as s:
            doc = s.get(Document, document_id)
            if doc is None or not access.can_read(doc.acl_groups):
                raise ValueError("document not found")
            rows = s.execute(select(Chunk).where(Chunk.document_id == document_id)
                             .order_by(Chunk.chunk_index)).scalars().all()
            return [{"section": c.section, "page": c.page_start, "text": strip_breadcrumb(c.text)} for c in rows]

    async def find_mentions(value: str, context: str, exclude_ids: list[str]) -> list[dict]:
        """Current, readable chunks that state `value` in a passage similar to `context`."""
        res = platform.retriever().retrieve(context, AccessFilter(groups=groups, include_quarantined=False),
                                            k=8, mode="hybrid", rerank=False)
        number, unit = value.rsplit(" ", 1)
        # "4 to 6" is also written "4-6" or "4–6"
        num = r"\s*(?:to|-|–)\s*".join(re.escape(n) for n in number.split(" to "))
        pattern = re.compile(rf"(?<![\d.]){num}\s*{re.escape(unit)}\b")
        hits = []
        for c in res.chunks:
            if c.chunk.document_id in exclude_ids:
                continue
            text = strip_breadcrumb(c.chunk.text)
            for sent in split_sentences(text):
                sent = " ".join(sent.split())
                if pattern.search(sent):
                    hits.append({"filename": c.chunk.filename, "section": c.chunk.section,
                                 "page": c.chunk.page_start, "sentence": sent, "acl": list(c.chunk.acl_groups)})
        return hits

    async def publish_report(filename: str, markdown: str, acl: list[str], approval_token: str,
                             title: str) -> dict:
        payload = {"filename": filename, "markdown": markdown, "acl": acl, "title": title}
        run_id = signer.verify(approval_token, "publish_report", payload)  # raises ValueError -> invalid
        if not re.fullmatch(r"change-report-[a-z0-9.-]+\.md", filename):
            raise ValueError("report filename must match change-report-*.md")
        if not acl:
            raise ValueError("report needs a non-empty ACL")
        result = platform.pipeline.ingest(markdown.encode(), filename, acl_groups=acl, uploaded_by=f"agent:{run_id}")
        return {"document_id": result.document_id, "status": result.status, "chunks": result.chunks}

    return {"get_versions": get_versions, "load_sections": load_sections, "find_mentions": find_mentions,
            "publish_report": publish_report}


def report_acl(old_acl: list[str], new_acl: list[str]) -> list[str]:
    """The audience that can read both versions: publishing a report must never widen access."""
    if PUBLIC in old_acl:
        return [PUBLIC] if PUBLIC in new_acl else sorted(new_acl)
    if PUBLIC in new_acl:
        return sorted(old_acl)
    return sorted(set(old_acl) & set(new_acl))


def report_markdown(old: dict, new: dict, changes: list[dict], stale: list[dict], sections: dict) -> str:
    lines = [f"# Change report: {old['title']} -> {new['title']}", "",
             f"Compares `{old['filename']}` (v{old['version']}) with `{new['filename']}` (v{new['version']}). "
             "All statements are quoted from the documents.", ""]
    lines += ["## Changed values", ""]
    if not changes:
        lines.append("No numeric values changed.")
    for c in changes:
        lines.append(f"- **{c['section']}** (p.{c['old_page'] or '-'} -> p.{c['new_page'] or '-'}): "
                     f"{', '.join(c['old_values'])} -> {', '.join(c['new_values'])}")
        lines.append(f"  - before: \"{c['old_sentence']}\"")
        lines.append(f"  - after: \"{c['new_sentence']}\"")
    if sections["added"] or sections["removed"]:
        lines += ["", "## Sections", ""]
        lines += [f"- added: {s}" for s in sections["added"]] + [f"- removed: {s}" for s in sections["removed"]]
    lines += ["", "## Possibly stale documents", ""]
    if not stale:
        lines.append("No other current document states a superseded value.")
    for s in stale:
        lines.append(f"- `{s['filename']}` ({s['section']}) still says {s['old_value']} "
                     f"(new value {s['new_value']}): \"{s['sentence']}\"")
    return "\n".join(lines) + "\n"


def build_compare_graph(ctx: CompareContext) -> StateGraph:
    def drain() -> list[dict]:
        events, ctx.tools.events[:] = list(ctx.tools.events), []
        return events

    async def resolve(state: CompareState) -> dict:
        inp = state["input"]
        out = await ctx.tools.call("resolve", "get_versions",
                                   {"filename": inp["filename"], "base_filename": inp.get("base_filename")})
        if not out.ok:
            return {"outcome": "failed", "message": out.error,
                    "trace": [*drain(), {"type": "node", "step": "resolve", "error": out.error}]}
        event = {"type": "node", "step": "resolve", "old": out.data["old"]["filename"],
                 "new": out.data["new"]["filename"]}
        return {**out.data, "trace": [*drain(), event]}

    async def align(state: CompareState) -> dict:
        old = await ctx.tools.call("align", "load_sections", {"document_id": state["old"]["id"]})
        new = await ctx.tools.call("align", "load_sections", {"document_id": state["new"]["id"]})
        if not (old.ok and new.ok):
            return {"outcome": "failed", "message": "could not load sections", "trace": drain()}

        def group(rows):
            out: dict[str, dict] = {}
            for r in rows:
                key = section_key(r["section"])
                if " > " not in (r["section"] or ""):
                    continue  # the title block
                entry = out.setdefault(key, {"label": r["section"].split(" > ")[-1], "page": r["page"], "text": ""})
                entry["text"] += ("\n" if entry["text"] else "") + r["text"]
            return out

        o, n = group(old.data), group(new.data)
        sections = {"old": o, "new": n, "matched": sorted(set(o) & set(n)),
                    "added": sorted(n[k]["label"] for k in set(n) - set(o)),
                    "removed": sorted(o[k]["label"] for k in set(o) - set(n))}
        return {"sections": sections, "trace": [*drain(), {"type": "node", "step": "align",
                                                           "matched": len(sections["matched"]),
                                                           "added": sections["added"], "removed": sections["removed"]}]}

    async def diff(state: CompareState) -> dict:
        sec = state["sections"]
        changes = []
        for key in sec["matched"]:
            o, n = sec["old"][key], sec["new"][key]
            pairs, _, _ = numeric_changes(o["text"], n["text"])
            for old_s, new_s in pairs:
                changes.append({"section": n["label"], "old_page": o["page"], "new_page": n["page"],
                                "old_sentence": old_s, "new_sentence": new_s,
                                "old_values": quantities(old_s), "new_values": quantities(new_s)})
        return {"changes": changes, "trace": [{"type": "node", "step": "diff", "changes": len(changes)}]}

    async def stale_check(state: CompareState) -> dict:
        exclude = [state["old"]["id"], state["new"]["id"]]
        stale, seen = [], set()
        for c in state["changes"]:
            for old_v, new_v in zip(c["old_values"], c["new_values"], strict=False):
                if old_v == new_v:
                    continue
                out = await ctx.tools.call("stale_check", "find_mentions",
                                           {"value": old_v, "context": c["new_sentence"], "exclude_ids": exclude})
                for h in out.data if out.ok else []:
                    key = (h["filename"], h["sentence"], old_v)
                    if key not in seen:
                        seen.add(key)
                        stale.append({**h, "old_value": old_v, "new_value": new_v})
        return {"stale": stale, "trace": [*drain(), {"type": "node", "step": "stale_check",
                                                     "stale": sorted({s["filename"] for s in stale})}]}

    async def propose(state: CompareState) -> dict:
        old, new = state["old"], state["new"]
        acl = report_acl(old["acl"], new["acl"])
        # The report quotes other documents (stale mentions). Quote only those every reader of the
        # report can already read; the requester may see more than the report's audience.
        stale = [x for x in state["stale"] if acl_covers(x.get("acl", []), acl)]
        withheld = len(state["stale"]) - len(stale)
        stem = re.sub(r"[^a-z0-9.-]+", "-", new["filename"].rsplit(".", 1)[0].lower()).strip("-")
        proposal = {"title": f"Change report: {old['title']} -> {new['title']}",
                    "filename": f"change-report-{stem}.md", "acl": acl,
                    "markdown": report_markdown(old, new, state["changes"], stale, state["sections"])}
        blocked = {} if acl else {"outcome": "blocked",
                                  "message": "the two versions share no ACL group; the report cannot be published"}
        warnings = [f"{withheld} stale mention(s) left out of the report: their documents are not readable "
                    f"by the report's audience {acl}"] if withheld and acl else []
        return {"proposal": proposal, **blocked, "warnings": warnings,
                "trace": [{"type": "node", "step": "propose", "filename": proposal["filename"], "acl": acl,
                           "stale_withheld": withheld}]}

    async def approval(state: CompareState) -> dict:
        decision = interrupt({"action": "publish_report", "proposal": state["proposal"],
                              "changes": len(state["changes"]), "stale": len(state["stale"]),
                              "warnings": state.get("warnings", [])})
        update: dict[str, Any] = {"decision": {k: v for k, v in decision.items() if k != "proposal"}}
        if decision.get("approved") and decision.get("proposal"):
            update["proposal"] = decision["proposal"]
        update["trace"] = [{"type": "node", "step": "approval", "approved": decision.get("approved"),
                            "by": decision.get("by")}]
        return update

    async def execute(state: CompareState) -> dict:
        args = {**state["proposal"], "approval_token": state["decision"]["approval_token"]}
        out = await ctx.tools.call("execute", "publish_report", args)
        if out.ok:
            return {"outcome": "published", "result": out.data,
                    "message": f"Published {state['proposal']['filename']} ({out.data['status']})",
                    "trace": [*drain(), {"type": "node", "step": "execute", "document": out.data["document_id"]}]}
        return {"outcome": "failed", "message": f"publish failed: {out.error}",
                "trace": [*drain(), {"type": "node", "step": "execute", "error": out.error}]}

    async def finalize(state: CompareState) -> dict:
        if state.get("outcome") is None and state.get("decision") and not state["decision"].get("approved"):
            return {"outcome": "rejected", "message": f"Rejected by {state['decision'].get('by')}",
                    "trace": [{"type": "node", "step": "finalize", "outcome": "rejected"}]}
        return {"trace": [{"type": "node", "step": "finalize", "outcome": state.get("outcome")}]}

    g = StateGraph(CompareState)
    for name, fn in [("resolve", resolve), ("align", align), ("diff", diff), ("stale_check", stale_check),
                     ("propose", propose), ("approval", approval), ("execute", execute), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "resolve")
    g.add_conditional_edges("resolve", lambda s: "finalize" if s.get("outcome") else "align", ["align", "finalize"])
    g.add_conditional_edges("align", lambda s: "finalize" if s.get("outcome") else "diff", ["diff", "finalize"])
    g.add_edge("diff", "stale_check")
    g.add_edge("stale_check", "propose")
    g.add_conditional_edges("propose", lambda s: "finalize" if s.get("outcome") else "approval",
                            ["approval", "finalize"])
    g.add_conditional_edges("approval", lambda s: "execute" if s["decision"].get("approved") else "finalize",
                            ["execute", "finalize"])
    g.add_edge("execute", "finalize")
    g.add_edge("finalize", END)
    return g
