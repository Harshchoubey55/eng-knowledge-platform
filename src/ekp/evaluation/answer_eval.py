"""Answer-quality evaluation: correctness, grounding, citations, abstention and leakage.

All metrics are deterministic heuristics so they run in CI without a judge model:

- fact_recall:          share of the question's expected facts found in the answer text.
- abstention_correct:   answered when answerable, abstained (insufficient_evidence) when not.
- faithfulness:         share of answer sentences whose content words are >= 80% present in the
                        chunks they cite. A lexical proxy: it catches invented content, not subtle
                        misreadings, and is trivially 1.0 for the extractive provider.
- citation_precision:   share of cited documents that are labelled relevant.
- citation_hit:         at least one relevant document is cited.
- answer_relevance:     share of the question's content terms covered by the answer.
- context_relevance:    share of retrieved chunks that come from relevant documents.
- leak:                 a forbidden (unauthorised) document was retrieved or cited.
"""

from __future__ import annotations

import statistics
import time

from ekp.embedding.text import tokenize
from ekp.evaluation.dataset import Question, load_questions
from ekp.generation.answerer import Answerer
from ekp.generation.types import Answer
from ekp.retrieval.corpus import AccessFilter
from ekp.retrieval.retriever import Retriever, coverage


def sentence_supported(sentence: str, evidence: str, threshold: float = 0.8) -> bool:
    words = set(tokenize(sentence))
    if not words:
        return True
    return len(words & set(tokenize(evidence))) / len(words) >= threshold


def score_answer(q: Question, ans: Answer, retrieved_files: list[str], chunk_text: dict[str, str]) -> dict:
    answered = ans.status == "answered"
    text = ans.answer.lower()
    facts = [f for f in q.expected_facts if f.lower() in text]
    cited_files = {c.filename for c in ans.citations}
    supported = [
        sentence_supported(s.text, " ".join(chunk_text.get(c.chunk_id, "") for c in ans.citations
                                            if c.source_id in s.citations))
        for s in ans.sentences
    ]
    row = {
        "id": q.id, "type": q.type, "status": ans.status, "answerable": q.answerable,
        "abstention_correct": answered == q.answerable,
        "leak": bool(set(q.forbidden) & (cited_files | set(retrieved_files))),
        "conflicts_flagged": bool(ans.conflicts),
    }
    if q.answerable:
        row.update({
            "fact_recall": len(facts) / len(q.expected_facts) if q.expected_facts else 1.0,
            "faithfulness": (sum(supported) / len(supported)) if supported else (1.0 if not answered else 0.0),
            "citation_precision": (len(cited_files & set(q.relevant)) / len(cited_files)) if cited_files else 0.0,
            "citation_hit": bool(cited_files & set(q.relevant)),
            "answer_relevance": coverage(q.question, ans.answer) if answered else 0.0,
            "context_relevance": (sum(f in q.relevant for f in retrieved_files) / len(retrieved_files))
            if retrieved_files else 0.0,
        })
    return row


def run_answer_eval(retriever: Retriever, answerer: Answerer, questions: list[Question] | None = None, k: int = 5,
                    mode: str = "hybrid", rerank: bool = False) -> dict:
    questions = questions or load_questions()
    rows, latencies = [], []
    for q in questions:
        access = AccessFilter(groups=frozenset(q.groups), latest_only=q.latest_only)
        t = time.perf_counter()
        res = retriever.retrieve(q.question, access, k=k, mode=mode, rerank=rerank)
        ans = answerer.answer(q.question, res)
        latencies.append((time.perf_counter() - t) * 1000)
        files = [c.chunk.filename for c in res.chunks]
        row = score_answer(q, ans, files, {c.chunk.id: c.chunk.text for c in res.chunks})
        row["answer"] = ans.answer[:400]
        rows.append(row)
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    mean = lambda rs, key: round(statistics.mean(float(r[key]) for r in rs), 4) if rs else None  # noqa: E731
    summary = {
        "questions": len(rows),
        "answered_when_answerable": mean(answerable, "abstention_correct"),
        "abstained_when_unanswerable": mean(unanswerable, "abstention_correct"),
        "fact_recall": mean(answerable, "fact_recall"),
        "faithfulness": mean([r for r in answerable if r["status"] == "answered"], "faithfulness"),
        "citation_precision": mean([r for r in answerable if r["status"] == "answered"], "citation_precision"),
        "citation_hit": mean(answerable, "citation_hit"),
        "answer_relevance": mean(answerable, "answer_relevance"),
        "context_relevance": mean(answerable, "context_relevance"),
        "conflicts_flagged_on_conflict_questions": mean([r for r in rows if r["type"] == "conflict"],
                                                        "conflicts_flagged"),
        "leaks": sum(r["leak"] for r in rows),
        "latency_ms_mean": round(statistics.mean(latencies), 1),
    }
    return {"summary": summary, "rows": rows}
