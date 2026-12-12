"""Okapi BM25 over the corpus snapshot."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ekp.embedding.text import tokenize
from ekp.retrieval.corpus import CorpusSnapshot


class BM25Index:
    def __init__(self, snapshot: CorpusSnapshot, k1: float = 1.5, b: float = 0.75) -> None:
        self.snapshot = snapshot
        self.k1, self.b = k1, b
        docs = [tokenize(r.text) for r in snapshot.records]  # chunk text only: no title bonus for any strategy
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.len.mean()) if len(docs) else 0.0
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, tf in enumerate(self.tf):
            for t in tf:
                self.postings.setdefault(t, []).append(i)

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tf), dtype=np.float32)
        if not self.tf:
            return out
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i in self.postings[term]:
                f = self.tf[i][term]
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
                out[i] += idf * f * (self.k1 + 1) / denom
        return out
