"""Dense retrieval: numpy brute force over the snapshot, or pgvector in Postgres."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from sqlalchemy import bindparam, text

from ekp.embedding.embedders import Embedder
from ekp.retrieval.corpus import PUBLIC, AccessFilter, CorpusSnapshot
from ekp.storage.db import Database


class DenseIndex(Protocol):
    def search(self, query_vec: np.ndarray, access: AccessFilter, k: int) -> list[tuple[str, float]]: ...

    def similarity(self, query_vec: np.ndarray, chunk_ids: list[str]) -> dict[str, float]: ...


class InMemoryDenseIndex:
    """Exact cosine search. Uses stored embeddings when present, otherwise embeds (and fits) the snapshot."""

    def __init__(self, snapshot: CorpusSnapshot, embedder: Embedder) -> None:
        self.snapshot = snapshot
        self.embedder = embedder
        stored = [r.embedding for r in snapshot.records]
        if snapshot.records and all(e is not None for e in stored) and not embedder.needs_fit:
            self.matrix = np.vstack(stored).astype(np.float32)
        else:
            texts = [r.text for r in snapshot.records]
            if embedder.needs_fit:
                embedder.fit(texts or [""])
            self.matrix = embedder.embed(texts) if texts else np.zeros((0, max(embedder.dim, 1)), dtype=np.float32)
        self.row = {r.id: i for i, r in enumerate(snapshot.records)}

    def search(self, query_vec: np.ndarray, access: AccessFilter, k: int) -> list[tuple[str, float]]:
        if not len(self.snapshot):
            return []
        sims = self.matrix @ query_vec.astype(np.float32)
        sims[~self.snapshot.mask(access)] = -np.inf
        top = np.argsort(-sims, kind="stable")[:k]
        return [(self.snapshot.records[i].id, float(sims[i])) for i in top if np.isfinite(sims[i])]

    def similarity(self, query_vec: np.ndarray, chunk_ids: list[str]) -> dict[str, float]:
        return {cid: float(self.matrix[self.row[cid]] @ query_vec) for cid in chunk_ids if cid in self.row}


class PgVectorDenseIndex:
    """HNSW cosine search in Postgres with the same filters as AccessFilter.allows, in one SQL statement."""

    _SEARCH = text(
        """
        SELECT c.id, 1 - (c.embedding <=> CAST(:q AS vector)) AS score
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE d.status = 'indexed' AND c.embedding IS NOT NULL
          AND (d.acl_groups ?| :groups)
          AND (:latest_only = false OR d.is_latest)
          AND (:doc_ids_any OR d.id = ANY(:doc_ids))
          AND (:classes_any OR d.doc_class = ANY(:classes))
          AND (:include_quarantined OR NOT (c.flags ? 'prompt_injection_suspected'))
        ORDER BY c.embedding <=> CAST(:q AS vector)
        LIMIT :k
        """
    ).bindparams(bindparam("groups"), bindparam("doc_ids"), bindparam("classes"))

    def __init__(self, db: Database, ef_search: int = 100) -> None:
        if not db.is_postgres:
            raise ValueError("PgVectorDenseIndex requires PostgreSQL")
        self.db = db
        self.ef_search = ef_search

    @staticmethod
    def _vec(v: np.ndarray) -> str:
        return "[" + ",".join(f"{x:.6f}" for x in v.tolist()) + "]"

    def search(self, query_vec: np.ndarray, access: AccessFilter, k: int) -> list[tuple[str, float]]:
        with self.db.engine.begin() as conn:
            # Filtered HNSW scans can return fewer than k rows when ef_search is small; raise it per query.
            conn.execute(text(f"SET LOCAL hnsw.ef_search = {int(max(self.ef_search, k * 4))}"))
            rows = conn.execute(self._SEARCH, {
                "q": self._vec(query_vec), "groups": sorted(access.groups | {PUBLIC}),
                "latest_only": access.latest_only and access.document_ids is None,
                "doc_ids_any": access.document_ids is None, "doc_ids": sorted(access.document_ids or []),
                "classes_any": access.doc_classes is None, "classes": sorted(access.doc_classes or []),
                "include_quarantined": access.include_quarantined, "k": k,
            }).all()
        return [(r.id, float(r.score)) for r in rows]

    def similarity(self, query_vec: np.ndarray, chunk_ids: list[str]) -> dict[str, float]:
        if not chunk_ids:
            return {}
        q = text("SELECT id, 1 - (embedding <=> CAST(:q AS vector)) AS s FROM chunks WHERE id = ANY(:ids)")
        with self.db.engine.connect() as conn:
            rows = conn.execute(q, {"q": self._vec(query_vec), "ids": chunk_ids}).all()
        return {r.id: float(r.s) for r in rows}
