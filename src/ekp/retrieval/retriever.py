"""Retriever: dense, BM25 or hybrid (reciprocal rank fusion), optional rerank, thresholds, ACL filters.

Each stage is replaceable: the dense index (numpy or pgvector), the keyword index,
the fusion rule and the reranker are separate objects with small interfaces.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ekp.embedding.embedders import Embedder
from ekp.embedding.text import tokenize
from ekp.retrieval.bm25 import BM25Index
from ekp.retrieval.corpus import AccessFilter, ChunkRecord, CorpusSnapshot
from ekp.retrieval.dense import DenseIndex

Mode = Literal["dense", "bm25", "hybrid"]


@dataclass
class ScoredChunk:
    chunk: ChunkRecord
    score: float
    scores: dict[str, float] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    query: str
    mode: str
    chunks: list[ScoredChunk]
    timings_ms: dict[str, float]
    candidates: int
    filtered_below_threshold: int = 0

    @property
    def top_dense(self) -> float:
        return max((c.scores.get("dense", 0.0) for c in self.chunks), default=0.0)

    @property
    def query_coverage(self) -> float:
        """Best fraction of the query's content terms that appear in any single retrieved chunk."""
        return max((c.scores.get("coverage", 0.0) for c in self.chunks), default=0.0)


_IDENT = re.compile(r"[a-z0-9]+[._][a-z0-9._]+")


def coverage(query: str, text: str) -> float:
    """Weighted share of query terms found in the text; identifiers (ISP_TIMEOUT, 3.4.0) weigh double."""
    q_terms = set(tokenize(query))
    if not q_terms:
        return 0.0
    t_terms = set(tokenize(text))
    weight = {t: 2.0 if _IDENT.fullmatch(t) else 1.0 for t in q_terms}
    return sum(w for t, w in weight.items() if t in t_terms) / sum(weight.values())


class FeatureReranker:
    """Re-score fused candidates with query-term coverage, then de-duplicate near-identical chunks.

    A cross-encoder would be the stronger choice; it is not shipped because its model could
    not be downloaded and benchmarked in this environment (see docs/ARCHITECTURE.md §5).
    """

    name = "feature"

    def __init__(self, w_fused: float = 0.5, w_coverage: float = 0.5, mmr_lambda: float = 0.8) -> None:
        self.w_fused, self.w_coverage, self.mmr_lambda = w_fused, w_coverage, mmr_lambda

    def rerank(self, query: str, cands: list[ScoredChunk], k: int) -> list[ScoredChunk]:
        if not cands:
            return []
        top = max(c.score for c in cands) or 1.0
        for c in cands:
            c.scores["rerank"] = self.w_fused * (c.score / top) + self.w_coverage * c.scores.get("coverage", 0.0)
        pool = sorted(cands, key=lambda c: -c.scores["rerank"])
        chosen: list[ScoredChunk] = []
        token_sets = {id(c): set(tokenize(c.chunk.text)) for c in pool}
        while pool and len(chosen) < k:
            def mmr(c: ScoredChunk) -> float:
                if not chosen:
                    return c.scores["rerank"]
                a = token_sets[id(c)]
                overlap = max(len(a & token_sets[id(s)]) / (len(a | token_sets[id(s)]) or 1) for s in chosen)
                return self.mmr_lambda * c.scores["rerank"] - (1 - self.mmr_lambda) * overlap

            best = max(pool, key=mmr)
            pool.remove(best)
            best.score = best.scores["rerank"]
            chosen.append(best)
        return chosen


class Retriever:
    def __init__(self, snapshot: CorpusSnapshot, embedder: Embedder, dense: DenseIndex, bm25: BM25Index | None = None,
                 rrf_k: int = 60, reranker: FeatureReranker | None = None) -> None:
        self.snapshot = snapshot
        self.embedder = embedder
        self.dense = dense
        self.bm25 = bm25 or BM25Index(snapshot)
        self.rrf_k = rrf_k
        self.reranker = reranker or FeatureReranker()

    def retrieve(self, query: str, access: AccessFilter, k: int = 5, mode: Mode = "hybrid", rerank: bool = True,
                 min_score: float = 0.0, candidate_multiplier: int = 4) -> RetrievalResult:
        timings: dict[str, float] = {}
        n_cand = max(k * candidate_multiplier, 20)
        t0 = time.perf_counter()
        qvec = self.embedder.embed([query])[0] if mode in ("dense", "hybrid") else None
        timings["embed"] = _ms(t0)

        dense_hits: list[tuple[str, float]] = []
        bm25_hits: list[tuple[str, float]] = []
        if qvec is not None:
            t = time.perf_counter()
            dense_hits = self.dense.search(qvec, access, n_cand)
            timings["dense"] = _ms(t)
        if mode in ("bm25", "hybrid"):
            t = time.perf_counter()
            scores = self.bm25.scores(query)
            scores[~self.snapshot.mask(access)] = -np.inf
            order = np.argsort(-scores, kind="stable")[:n_cand]
            bm25_hits = [(self.snapshot.records[i].id, float(scores[i])) for i in order
                         if np.isfinite(scores[i]) and scores[i] > 0]
            timings["bm25"] = _ms(t)

        t = time.perf_counter()
        fused: dict[str, ScoredChunk] = {}
        if mode == "hybrid":
            for hits, key in ((dense_hits, "dense"), (bm25_hits, "bm25")):
                for rank, (cid, s) in enumerate(hits):
                    sc = fused.setdefault(cid, ScoredChunk(self.snapshot.by_id[cid], 0.0))
                    sc.scores[key] = s
                    sc.score += 1.0 / (self.rrf_k + rank + 1)
        else:
            for cid, s in dense_hits or bm25_hits:
                fused[cid] = ScoredChunk(self.snapshot.by_id[cid], s, {mode: s})
        cands = sorted(fused.values(), key=lambda c: -c.score)
        if qvec is not None:  # dense similarity for every candidate: used by thresholds and evidence gating
            missing = [c.chunk.id for c in cands if "dense" not in c.scores]
            for cid, s in self.dense.similarity(qvec, missing).items():
                fused[cid].scores["dense"] = s
        for c in cands:
            c.scores["coverage"] = coverage(query, c.chunk.text)
        timings["fuse"] = _ms(t)

        before = len(cands)
        if min_score > 0:
            gate = "dense" if qvec is not None else "coverage"
            cands = [c for c in cands if c.scores.get(gate, 0.0) >= min_score]
        dropped = before - len(cands)

        t = time.perf_counter()
        chosen = self.reranker.rerank(query, cands, k) if rerank else cands[:k]
        timings["rerank"] = _ms(t) if rerank else 0.0
        timings["total"] = round(sum(timings.values()), 3)
        return RetrievalResult(query=query, mode=mode + ("+rerank" if rerank else ""), chunks=chosen,
                               timings_ms=timings, candidates=before, filtered_below_threshold=dropped)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 3)
