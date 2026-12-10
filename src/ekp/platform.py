"""Composition root: wires storage, ingestion, retrieval and generation from Settings."""

from __future__ import annotations

import threading
from pathlib import Path

from ekp.config import Settings
from ekp.embedding.embedders import Embedder, make_embedder
from ekp.ingestion.pipeline import IngestionPipeline, IngestResult
from ekp.retrieval.corpus import AccessFilter, SnapshotHolder
from ekp.retrieval.dense import InMemoryDenseIndex, PgVectorDenseIndex
from ekp.retrieval.retriever import Retriever
from ekp.storage.db import Database


class Platform:
    def __init__(self, settings: Settings, embedder: Embedder | None = None, migrate: bool = True) -> None:
        self.settings = settings
        self.db = Database(settings.database_url)
        if migrate:
            self.db.migrate()
        self.embedder = embedder or make_embedder(settings.embedder, settings.model_dir)
        self.snapshots = SnapshotHolder(self.db)
        self.pipeline = IngestionPipeline(self.db, settings, self.embedder, on_indexed=self.snapshots.invalidate)
        self._lock = threading.Lock()
        self._retriever: Retriever | None = None
        self._generation = -1
        self._answerer = None

    def retriever(self) -> Retriever:
        with self._lock:
            snapshot = self.snapshots.get()
            if self._retriever is None or self._generation != self.snapshots.generation:
                if self.db.is_postgres and not self.embedder.needs_fit:
                    dense = PgVectorDenseIndex(self.db)
                else:
                    # A corpus-fitted embedder (TF-IDF) is refitted in place, so every holder of
                    # self.embedder (answerer, agents) sees the same vocabulary as the index.
                    dense = InMemoryDenseIndex(snapshot, self.embedder)
                self._retriever = Retriever(snapshot, self.embedder, dense, rrf_k=self.settings.rrf_k)
                self._generation = self.snapshots.generation
            return self._retriever

    def access(self, groups: list[str] | set[str], **kw) -> AccessFilter:
        return AccessFilter(groups=frozenset(groups), **kw)

    def ingest_directory(self, directory: Path, chunker: str | None = None) -> list[IngestResult]:
        results = []
        for path in sorted(p for p in directory.iterdir() if p.suffix.lower() in self.settings.allowed_extensions):
            results.append(self.pipeline.ingest(path.read_bytes(), path.name, chunker=chunker))
        return results

    def answerer(self):
        from ekp.generation.answerer import Answerer
        from ekp.generation.providers import make_provider

        if self._answerer is None:
            self._answerer = Answerer(make_provider(self.settings), self.settings, embedder=self.embedder)
        return self._answerer
