"""Ingestion pipeline: validate → parse → dedup → version → classify → scan → chunk → embed → index.

Every stage writes an `ingestion_events` row and the document's `status` is updated as it
moves, so a failure is visible as `failed` with a message rather than a silently
missing document.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from ekp.chunking.strategies import make_chunker
from ekp.config import Settings
from ekp.embedding.embedders import Embedder
from ekp.ingestion import dedup
from ekp.ingestion.classify import classify
from ekp.ingestion.parsers import ParseError, parse
from ekp.ingestion.validation import ValidationError, validate_upload
from ekp.logging import get_logger
from ekp.security.injection import scan
from ekp.storage.db import Database
from ekp.storage.models import Chunk, Document, IngestionEvent

log = get_logger(__name__)

PUBLIC = "all"


@dataclass
class IngestResult:
    document_id: str
    status: str
    version: int = 1
    duplicate_of: str | None = None
    near_duplicate_of: str | None = None
    chunks: int = 0
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def acl_covers(outer: list[str], inner: list[str]) -> bool:
    """True if everyone who can read a document with ACL `inner` can also read one with ACL `outer`.

    Dedup, version chains and near-duplicate warnings only link documents when this holds, so an
    upload can neither hide nor supersede a document of another audience, nor learn its id or title.
    """
    o, i = set(outer or ()), set(inner or ())
    if PUBLIC in o:
        return True
    return PUBLIC not in i and i <= o


def source_key_for(title: str, meta: dict) -> str:
    """Key that links versions of the same document: explicit `source_key`, else the title without version tags."""
    if meta.get("source_key"):
        return str(meta["source_key"]).strip().lower()
    t = title.lower()
    t = re.sub(r"\b(v|ver\.?|version|rev\.?|revision)\s*[\d.]+[a-z]?\b", "", t)
    t = re.sub(r"\(\s*\)|\[\s*\]", "", t)
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-") or "untitled"


class IngestionPipeline:
    def __init__(self, db: Database, settings: Settings, embedder: Embedder | None,
                 on_indexed: Callable[[], None] | None = None) -> None:
        self.db = db
        self.settings = settings
        self.embedder = embedder
        self.on_indexed = on_indexed
        self._lock = threading.Lock()

    # The CLI and tests call ingest(). The API calls register() in the request (so a bad upload is
    # rejected with a 4xx before anything is stored) and process() in a background task.
    def ingest(self, data: bytes, filename: str, *, acl_groups: list[str] | None = None,
               uploaded_by: str | None = None, chunker: str | None = None) -> IngestResult:
        doc_id, clean_name = self.register(data, filename, acl_groups=acl_groups, uploaded_by=uploaded_by)
        return self.process(doc_id, data, clean_name, acl_groups=acl_groups, chunker=chunker)

    def register(self, data: bytes, filename: str, *, acl_groups: list[str] | None = None,
                 uploaded_by: str | None = None) -> tuple[str, str]:
        """Validate the upload and create its document row (status 'processing'). Raises ValidationError."""
        s = self.settings
        vf = validate_upload(data, filename, s.max_upload_mb * 1024 * 1024, s.allowed_extensions)

        with self.db.session() as session:
            doc = Document(filename=vf.filename, title=vf.filename, source_key="pending", content_hash="pending",
                           media_type=vf.media_type, size_bytes=vf.size_bytes, status="processing",
                           acl_groups=list(acl_groups or [PUBLIC]), uploaded_by=uploaded_by, security_flags=[],
                           meta={})
            session.add(doc)
            session.flush()
            doc_id = doc.id
            self._event(session, doc_id, "validate", "ok", f"{vf.media_type}, {vf.size_bytes} bytes")
        return doc_id, vf.filename

    def process(self, doc_id: str, data: bytes, filename: str, *, acl_groups: list[str] | None = None,
                chunker: str | None = None) -> IngestResult:
        # Serialised: version chains and duplicate checks read then write, so two concurrent
        # uploads of the same document must not interleave (one process; see docs/ARCHITECTURE.md).
        with self._lock:
            return self._process_guarded(doc_id, data, filename, acl_groups, chunker)

    def _process_guarded(self, doc_id: str, data: bytes, filename: str, acl_groups: list[str] | None,
                         chunker: str | None) -> IngestResult:
        try:
            return self._process(doc_id, data, filename, acl_groups, chunker)
        except (ParseError, ValueError, RuntimeError) as exc:
            self._fail(doc_id, exc)
            return IngestResult(document_id=doc_id, status="failed", error=str(exc))
        except Exception as exc:  # unexpected: record, then re-raise for the caller's error handling
            self._fail(doc_id, exc)
            raise

    def _process(self, doc_id: str, data: bytes, filename: str, acl_groups: list[str] | None,
                 chunker_name: str | None) -> IngestResult:
        s = self.settings
        t0 = time.perf_counter()
        parsed = parse(data, filename)
        with self.db.session() as session:
            self._event(session, doc_id, "parse", "ok",
                        f"{len(parsed.blocks)} blocks, {parsed.page_count or '-'} pages", t0)

        text = parsed.text
        chash = dedup.content_hash(text)
        shash = dedup.simhash(text)
        meta = dict(parsed.meta)
        result = IngestResult(document_id=doc_id, status="processing", warnings=list(parsed.warnings))

        with self.db.session() as session:
            doc = session.get(Document, doc_id)
            doc.title = parsed.title[:500]
            doc.page_count = parsed.page_count
            doc.content_hash = chash
            doc.simhash = shash
            doc.meta = {k: v for k, v in meta.items() if isinstance(v, str | int | float | bool | list)}
            if acl_groups is None and isinstance(meta.get("acl"), list):
                doc.acl_groups = [str(g) for g in meta["acl"]]

            # 1. exact duplicate of a document all its readers can already read → keep the row for
            #    traceability, index nothing
            acl = list(doc.acl_groups)
            existing = next((d for d in session.scalars(
                select(Document).where(Document.content_hash == chash, Document.status == "indexed",
                                       Document.id != doc_id).order_by(Document.created_at)
            ) if acl_covers(d.acl_groups, acl)), None)
            if existing:
                doc.status = "duplicate"
                doc.duplicate_of_id = existing.id
                doc.source_key = existing.source_key
                self._event(session, doc_id, "dedup", "duplicate", f"identical content to {existing.id}")
                result.status, result.duplicate_of = "duplicate", existing.id
                return result

            doc.source_key = source_key_for(parsed.title, meta)
            # 2. version chain, only within the same audience: otherwise anyone could upload a document
            #    with a matching title (or front-matter source_key) and mark another group's document stale.
            prev = next((d for d in session.scalars(
                select(Document).where(Document.source_key == doc.source_key, Document.is_latest.is_(True),
                                       Document.status == "indexed", Document.id != doc_id)
                .order_by(Document.created_at)
            ) if acl_covers(d.acl_groups, acl) and acl_covers(acl, d.acl_groups)), None)
            if prev:
                doc.version = prev.version + 1
                doc.previous_version_id = prev.id
                prev.is_latest = False
                self._event(session, doc_id, "version", "ok", f"version {doc.version}, supersedes {prev.id}")
            else:
                doc.version = 1
            doc.is_latest = True
            result.version = doc.version

            # 3. near duplicates under a different key are flagged, not merged (could be a fork worth reviewing)
            for other in session.scalars(
                select(Document).where(Document.is_latest.is_(True), Document.status == "indexed",
                                       Document.source_key != doc.source_key, Document.simhash.is_not(None))
            ):
                near = dedup.hamming(other.simhash, shash) <= dedup.NEAR_DUPLICATE_BITS
                if near and acl_covers(other.acl_groups, acl):
                    doc.near_duplicate_of_id = other.id
                    result.near_duplicate_of = other.id
                    result.warnings.append(f"near-duplicate of '{other.title}' ({other.id})")
                    break

            doc.doc_class = classify(parsed.title, text, meta.get("doc_type"))

            # 4. security scan (flag, do not silently drop: reviewers need to see what was found)
            findings = scan(text)
            doc.security_flags = [{"rule": f.rule, "excerpt": f.excerpt[:200]} for f in findings]
            if findings:
                result.warnings.append(
                    f"{len(findings)} prompt-injection pattern(s) found; affected chunks quarantined")
            self._event(session, doc_id, "classify_scan", "ok",
                        f"class={doc.doc_class}, injection_findings={len(findings)}")

        # 5. chunk + embed + index
        t1 = time.perf_counter()
        chunker = make_chunker(chunker_name or s.chunker, s.chunk_size, s.chunk_overlap)
        drafts = chunker.split(parsed)
        if not drafts:
            raise ParseError("chunking produced no chunks")
        vectors = None
        if self.embedder is not None and not self.embedder.needs_fit:
            vectors = self.embedder.embed([d.text for d in drafts])
        with self.db.session() as session:
            doc = session.get(Document, doc_id)
            for i, d in enumerate(drafts):
                flags = ["prompt_injection_suspected"] if scan(d.text) else []
                session.add(Chunk(
                    id=f"{doc_id}:{i}", document_id=doc_id, chunk_index=i, text=d.text, section=d.section,
                    page_start=d.page_start, page_end=d.page_end, char_count=len(d.text), strategy=d.strategy,
                    flags=flags, embedding=None if vectors is None else vectors[i],
                ))
            doc.chunk_strategy = chunker.name
            doc.status = "indexed"
            self._event(session, doc_id, "chunk_embed_index", "ok",
                        f"{len(drafts)} chunks via {chunker.name}; embedder={getattr(self.embedder, 'name', None)}", t1)
        result.status, result.chunks = "indexed", len(drafts)
        log.info("document indexed", extra={"document_id": doc_id, "chunks": len(drafts), "version": result.version})
        if self.on_indexed:
            self.on_indexed()
        return result

    def fail_interrupted(self) -> int:
        """Mark documents a previous process left in 'processing' as failed.

        Upload bytes are held in memory until processed, so after a restart they are gone and the
        document can only be re-uploaded. Call once at startup, before accepting uploads (one API
        process per database; see docs/ARCHITECTURE.md).
        """
        with self.db.session() as session:
            stuck = session.scalars(select(Document).where(Document.status == "processing")).all()
            for doc in stuck:
                doc.status = "failed"
                doc.error = "interrupted: the server stopped before this upload was processed; upload it again"
                self._event(session, doc.id, "error", "failed", doc.error)
        if stuck:
            log.warning("marked interrupted uploads as failed", extra={"documents": len(stuck)})
        return len(stuck)

    def _fail(self, doc_id: str, exc: Exception) -> None:
        log.warning("ingestion failed", extra={"document_id": doc_id, "error": str(exc)})
        with self.db.session() as session:
            doc = session.get(Document, doc_id)
            if doc is not None:
                doc.status = "failed"
                doc.error = f"{type(exc).__name__}: {exc}"[:2000]
                self._event(session, doc_id, "error", "failed", doc.error)

    @staticmethod
    def _event(session: Session, doc_id: str, stage: str, status: str, message: str, t0: float | None = None) -> None:
        session.add(IngestionEvent(document_id=doc_id, stage=stage, status=status, message=message,
                                   duration_ms=None if t0 is None else round((time.perf_counter() - t0) * 1000, 2)))


__all__ = ["IngestResult", "IngestionPipeline", "ValidationError", "acl_covers", "source_key_for"]
