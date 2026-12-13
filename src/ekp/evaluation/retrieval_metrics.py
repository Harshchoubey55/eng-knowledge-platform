"""Retrieval metrics with document-level relevance labels.

Labels name relevant *documents* (by filename), so they stay valid across chunking
strategies. A retrieved chunk is relevant if it comes from a relevant document.

- Precision@K: share of the top-K chunks that come from relevant documents.
- Recall@K:    share of relevant documents with at least one chunk in the top K.
- MRR:         1 / rank of the first relevant chunk (0 if none in the top K).
- NDCG@K:      gain 1 for the first chunk of each relevant document, 0 for repeats,
               so it rewards covering distinct relevant documents early.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalScores:
    precision: float
    recall: float
    mrr: float
    ndcg: float


def score_ranking(retrieved_docs: list[str], relevant: set[str], k: int) -> RetrievalScores:
    top = retrieved_docs[:k]
    if not relevant:
        raise ValueError("relevance set is empty; unanswerable questions are scored separately")
    hits = [d in relevant for d in top]
    precision = sum(hits) / k
    recall = len(set(top) & relevant) / len(relevant)
    mrr = next((1.0 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    seen: set[str] = set()
    dcg = 0.0
    for i, d in enumerate(top):
        if d in relevant and d not in seen:
            dcg += 1.0 / math.log2(i + 2)
            seen.add(d)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return RetrievalScores(precision, recall, mrr, dcg / idcg)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))
    return s[idx]
