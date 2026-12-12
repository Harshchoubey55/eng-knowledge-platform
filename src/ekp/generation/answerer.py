"""Grounded answer generation.

Flow: evidence gate → context assembly (quarantine, budget) → provider (LLM or extractive)
→ citation validation → output validation → Answer.

The evidence gate runs before any model call: if retrieval found nothing that looks
relevant, the answer is `insufficient_evidence` and no tokens are spent.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np

from ekp.chunking.strategies import split_sentences
from ekp.config import Settings
from ekp.embedding.embedders import Embedder
from ekp.generation.providers import SYSTEM_PROMPT, LLMProvider, ProviderError
from ekp.generation.types import Answer, AnswerSentence, Citation, LLMAnswer, LLMSentence, Usage
from ekp.retrieval.retriever import RetrievalResult, ScoredChunk, coverage
from ekp.security.output import validate_output

INSUFFICIENT = "The indexed documents you can access do not contain enough information to answer this."

# Platform names such as "Aurora A7" or "the A7". A document whose title names a platform is scoped
# to it; a question that names a different platform cannot be answered from it. Section headings are
# not used: "Differences from Aurora A7" inside the A5 document is a comparison, not the subject.
_PLATFORM = re.compile(r"\b(?:aurora\s+)?([ax]\d{1,2})\b", re.IGNORECASE)
_SCOPED_PLATFORM = re.compile(r"\baurora\s+([ax]\d{1,2})\b", re.IGNORECASE)


def platforms_in(text: str, scoped: bool = False) -> set[str]:
    rx = _SCOPED_PLATFORM if scoped else _PLATFORM
    return {m.upper() for m in rx.findall(text or "")}


def out_of_platform_scope(question_platforms: set[str], sc: ScoredChunk) -> bool:
    """True if the chunk's document is about other platforms only. Generic documents stay in scope."""
    if not question_platforms:
        return False
    scope = platforms_in(sc.chunk.title, scoped=True)
    return bool(scope) and not (scope & question_platforms)


@dataclass(frozen=True)
class EvidenceGate:
    """Cheap pre-filter for clearly off-topic questions, calibrated on the eval set.

    Measured: answerable questions have top dense similarity >= 0.416, so 0.40 passes all of
    them. Unanswerable but on-topic questions ("When will cam_isp 3.5 be released?", 0.79)
    cannot be separated by retrieval scores at all; that decision is left to the answer step.
    """

    min_dense: float = 0.40
    min_coverage: float = 0.6

    def passes(self, result: RetrievalResult) -> bool:
        if not result.chunks:
            return False
        return result.top_dense >= self.min_dense or result.query_coverage >= self.min_coverage


def _strip_breadcrumb(text: str) -> str:
    return re.sub(r"^\[[^\]]*\]\n", "", text)


_QUANTITY = re.compile(
    r"(?<!from )\b(\d+(?:\.\d+)?(?:\s+to\s+\d+(?:\.\d+)?)?)\s*(C|mA|V|seconds?|ms|percent|%|Hz|fps|MB)\b"
)


def find_conflicts(sentences: list[tuple[str, str, str]]) -> list[str]:
    """sentences: (source_id, document_key, text). Flags same-unit quantities that differ across documents.

    Heuristic: "raised from 5 to 8 seconds" is a change, not a range, so "from X" values are skipped.
    It cannot tell a real conflict from two documents describing different platforms.
    """
    by_unit: dict[str, dict[str, tuple[str, str]]] = {}
    for sid, doc, text in sentences:
        for value, unit in _QUANTITY.findall(text):
            unit = "second" if unit.startswith("second") else unit
            by_unit.setdefault(unit, {}).setdefault(doc, (sid, re.sub(r"\s+", " ", value)))
    conflicts = []
    for unit, per_doc in by_unit.items():
        values = {v for _, v in per_doc.values()}
        if len(per_doc) > 1 and len(values) > 1:
            parts = ", ".join(f"{sid} says {v} {unit}" for sid, v in sorted(per_doc.values()))
            conflicts.append(f"Sources disagree: {parts}.")
    return conflicts


class ExtractiveAnswerer:
    """No-LLM answering: pick the evidence passages that best match the question, each with its citation.

    Candidates are single sentences and two-sentence windows (a fact is often in the sentence
    after the best match). Score = mean of query-term coverage and embedding similarity. The
    output is verbatim from cited sources, so it cannot invent content; it also cannot
    synthesise across sources or rephrase. It is the default so the platform works offline.
    """

    name = "extractive"

    def __init__(self, embedder: Embedder | None, max_passages: int = 2, min_score: float = 0.40,
                 window: int = 2) -> None:
        self.embedder = embedder
        self.max_passages = max_passages
        self.min_score = min_score
        self.window = window

    def candidates(self, question: str, sources: list[tuple[str, ScoredChunk]]) -> list[tuple[float, str, str, str]]:
        cands: list[tuple[float, str, str, str]] = []  # score, sid, doc_key, passage
        for rank, (sid, sc) in enumerate(sources):
            sents = [x for x in split_sentences(_strip_breadcrumb(sc.chunk.text)) if len(x) >= 15]
            units = set()
            for i in range(len(sents)):
                for w in range(1, self.window + 1):
                    if i + w <= len(sents):
                        units.add(" ".join(sents[i : i + w]))
            for u in units:
                cands.append((coverage(question, u) - 0.02 * rank, sid, sc.chunk.document_id, u))
        if cands and self.embedder is not None:
            vecs = self.embedder.embed([question] + [c[3] for c in cands])
            sims = vecs[1:] @ vecs[0]
            cands = [(0.5 * c[0] + 0.5 * float(sim), *c[1:]) for c, sim in zip(cands, sims, strict=True)]
        cands.sort(key=lambda c: (-c[0], len(c[3])))
        return cands

    def answer(self, question: str, sources: list[tuple[str, ScoredChunk]]) -> LLMAnswer:
        cands = self.candidates(question, sources)
        if not cands or cands[0][0] < self.min_score:
            return LLMAnswer(sufficient_evidence=False,
                             missing_information="the retrieved passages do not address the question directly")
        best = cands[0][0]
        chosen: list[tuple[float, str, str, str]] = []
        for c in cands:
            if c[0] < max(self.min_score, best - 0.1) or len(chosen) >= self.max_passages:
                break
            if any(c[3] in x[3] or x[3] in c[3] or _overlap(c[3], x[3]) for x in chosen):
                continue  # skip windows that repeat an already chosen sentence
            chosen.append(c)
        conflicts = find_conflicts([(sid, doc, p) for score, sid, doc, p in cands if score >= best - 0.1])
        return LLMAnswer(sufficient_evidence=True,
                         sentences=[LLMSentence(text=p, sources=[sid]) for _, sid, _, p in chosen],
                         conflicts=conflicts)


def _overlap(a: str, b: str) -> bool:
    sa, sb = set(split_sentences(a)), set(split_sentences(b))
    return bool(sa & sb)


class Answerer:
    def __init__(self, provider: LLMProvider | None, settings: Settings, embedder: Embedder | None = None,
                 gate: EvidenceGate | None = None) -> None:
        self.provider = provider
        self.settings = settings
        self.extractive = ExtractiveAnswerer(embedder)
        self.gate = gate or EvidenceGate()

    def assemble(self, result: RetrievalResult, question: str = "") -> tuple[list[tuple[str, ScoredChunk]], int]:
        """Number the evidence, drop quarantined and out-of-platform-scope chunks, keep within the budget."""
        kept, withheld, used = [], 0, 0
        asked = platforms_in(question)
        for sc in result.chunks:
            if sc.chunk.quarantined:
                withheld += 1
                continue
            if out_of_platform_scope(asked, sc):
                continue
            if used + len(sc.chunk.text) > self.settings.max_context_chars and kept:
                break
            used += len(sc.chunk.text)
            kept.append((f"S{len(kept) + 1}", sc))
        return kept, withheld

    def answer(self, question: str, result: RetrievalResult) -> Answer:
        t0 = time.perf_counter()
        provider_name = self.provider.name if self.provider else self.extractive.name
        base = {"question": question, "provider": provider_name,
                "retrieval": {"mode": result.mode, "timings_ms": result.timings_ms, "top_dense": result.top_dense,
                              "coverage": result.query_coverage, "candidates": result.candidates}}
        sources, withheld = self.assemble(result, question)
        if not sources or not self.gate.passes(result):
            return Answer(status="insufficient_evidence", answer=INSUFFICIENT, withheld_sources=withheld,
                          missing_information="no sufficiently relevant passages were retrieved", **base)

        usage = Usage(model="extractive")
        if self.provider is None:
            llm = self.extractive.answer(question, sources)
        else:
            payload = [(sid, _header(sc), sc.chunk.text) for sid, sc in sources]
            try:
                res = self.provider.generate(question, payload)
            except ProviderError as exc:
                return Answer(status="refused", answer=f"The language model is unavailable: {exc}",
                              withheld_sources=withheld, **base)
            llm, usage = res.answer, res.usage

        answer = self._finalise(llm, sources, withheld, base)
        answer.usage = usage
        answer.latency_ms = {"retrieval": result.timings_ms.get("total", 0.0),
                             "generation": round((time.perf_counter() - t0) * 1000, 2)}
        return answer

    def _finalise(self, llm: LLMAnswer, sources: list[tuple[str, ScoredChunk]], withheld: int, base: dict) -> Answer:
        by_sid = dict(sources)
        sentences: list[AnswerSentence] = []
        issues: list[str] = []
        for s in llm.sentences:
            valid = [sid for sid in s.sources if sid in by_sid]
            if len(valid) < len(s.sources):
                issues.append("dropped_invalid_citation")
            sentences.append(AnswerSentence(text=s.text, citations=valid, supported=bool(valid)))
        supported = [s for s in sentences if s.supported]
        if not llm.sufficient_evidence or not supported:
            return Answer(status="insufficient_evidence", answer=INSUFFICIENT, withheld_sources=withheld,
                          missing_information=llm.missing_information, security_issues=issues, **base)
        if len(supported) < len(sentences):
            issues.append(f"removed_{len(sentences) - len(supported)}_uncited_sentences")

        text = " ".join(f"{s.text} [{', '.join(s.citations)}]" for s in supported)
        if llm.conflicts:
            text += "\n\n" + " ".join(llm.conflicts)
        checked = validate_output(text, SYSTEM_PROMPT)
        issues += checked.issues
        if checked.blocked:
            return Answer(status="refused", answer="The answer was withheld by output validation.",
                          security_issues=issues, withheld_sources=withheld, **base)
        cited = sorted({sid for s in supported for sid in s.citations}, key=lambda x: int(x[1:]))
        citations = [_citation(sid, by_sid[sid], supported) for sid in cited]
        return Answer(status="answered", answer=checked.text, sentences=supported, citations=citations,
                      conflicts=llm.conflicts, missing_information=llm.missing_information,
                      withheld_sources=withheld, security_issues=issues, **base)


def _header(sc: ScoredChunk) -> str:
    c = sc.chunk
    page = f' page="{c.page_start}"' if c.page_start else ""
    return f'title="{c.title}" version="{c.version}"{page}'


def _citation(sid: str, sc: ScoredChunk, sentences: list[AnswerSentence]) -> Citation:
    c = sc.chunk
    quote = next((s.text for s in sentences if sid in s.citations), "")
    return Citation(source_id=sid, chunk_id=c.id, document_id=c.document_id, title=c.title, filename=c.filename,
                    version=c.version, page_start=c.page_start, page_end=c.page_end, section=c.section,
                    quote=quote[:300])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))
