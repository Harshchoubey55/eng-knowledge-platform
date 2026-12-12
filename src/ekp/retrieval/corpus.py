"""In-memory snapshot of indexed chunks with their document metadata, plus the access filter.

BM25 and the numpy dense index work over this snapshot. It is rebuilt after each
ingestion (cheap at this scale: tens of thousands of chunks fit comfortably).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import select

from ekp.storage.db import Database
from ekp.storage.models import Chunk, Document

PUBLIC = "all"


@dataclass(frozen=True)
class ChunkRecord:
    id: str
    document_id: str
    text: str
    section: str | None
    page_start: int | None
    page_end: int | None
    title: str
    filename: str
    source_key: str
    version: int
    is_latest: bool
    acl_groups: tuple[str, ...]
    doc_class: str
    flags: tuple[str, ...]
    embedding: np.ndarray | None = field(default=None, compare=False, repr=False)

    @property
    def quarantined(self) -> bool:
        return "prompt_injection_suspected" in self.flags


@dataclass(frozen=True)
class AccessFilter:
    """Who is asking and which documents are in scope. Applied before ranking, never after generation."""

    groups: frozenset[str]
    latest_only: bool = True
    document_ids: frozenset[str] | None = None
    doc_classes: frozenset[str] | None = None
    include_quarantined: bool = True

    def can_read(self, acl: tuple[str, ...] | list[str]) -> bool:
        return PUBLIC in acl or bool(self.groups.intersection(acl))

    def allows(self, rec: ChunkRecord) -> bool:
        if not self.can_read(rec.acl_groups):
            return False
        if self.latest_only and not rec.is_latest and self.document_ids is None:
            return False
        if self.document_ids is not None and rec.document_id not in self.document_ids:
            return False
        if self.doc_classes is not None and rec.doc_class not in self.doc_classes:
            return False
        return self.include_quarantined or not rec.quarantined


class CorpusSnapshot:
    def __init__(self, records: list[ChunkRecord]) -> None:
        self.records = records
        self.by_id = {r.id: r for r in records}

    def __len__(self) -> int:
        return len(self.records)

    def mask(self, access: AccessFilter) -> np.ndarray:
        return np.fromiter((access.allows(r) for r in self.records), dtype=bool, count=len(self.records))


def load_snapshot(db: Database) -> CorpusSnapshot:
    with db.session() as s:
        rows = s.execute(
            select(Chunk, Document).join(Document, Chunk.document_id == Document.id)
            .where(Document.status == "indexed").order_by(Document.filename, Document.version, Chunk.chunk_index)
        ).all()
        records = [
            ChunkRecord(
                id=c.id, document_id=d.id, text=c.text, section=c.section, page_start=c.page_start,
                page_end=c.page_end, title=d.title, filename=d.filename, source_key=d.source_key, version=d.version,
                is_latest=d.is_latest, acl_groups=tuple(d.acl_groups or ()), doc_class=d.doc_class,
                flags=tuple(c.flags or ()), embedding=c.embedding,
            )
            for c, d in rows
        ]
    return CorpusSnapshot(records)


class SnapshotHolder:
    """Thread-safe holder so ingestion can swap in a new snapshot while queries run."""

    def __init__(self, db: Database) -> None:
        self.db = db
        self._lock = threading.Lock()
        self._snapshot: CorpusSnapshot | None = None
        self.generation = 0

    def get(self) -> CorpusSnapshot:
        with self._lock:
            if self._snapshot is None:
                self._snapshot = load_snapshot(self.db)
                self.generation += 1
            return self._snapshot

    def invalidate(self) -> None:
        with self._lock:
            self._snapshot = None
