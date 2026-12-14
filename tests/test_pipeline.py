from conftest import CORPUS
from sqlalchemy import select

from ekp.embedding.embedders import TfidfEmbedder
from ekp.ingestion.pipeline import IngestionPipeline
from ekp.storage.models import Chunk, Document, IngestionEvent


def _pipeline(db, settings):
    return IngestionPipeline(db, settings, TfidfEmbedder())


def test_ingest_versions_duplicates_and_status(db, settings):
    p = _pipeline(db, settings)
    v1 = p.ingest((CORPUS / "thermal-design-guide-v1.0.pdf").read_bytes(), "thermal-design-guide-v1.0.pdf")
    v2 = p.ingest((CORPUS / "thermal-design-guide-v2.0.pdf").read_bytes(), "thermal-design-guide-v2.0.pdf")
    dup = p.ingest((CORPUS / "thermal-design-guide-v2.0.pdf").read_bytes(), "renamed.pdf")
    assert (v1.status, v2.status, v2.version) == ("indexed", "indexed", 2)
    assert dup.status == "duplicate" and dup.duplicate_of == v2.document_id
    with db.session() as s:
        d1, d2 = s.get(Document, v1.document_id), s.get(Document, v2.document_id)
        assert not d1.is_latest and d2.is_latest and d2.previous_version_id == d1.id
        assert d2.page_count == 3
        chunks = s.scalars(select(Chunk).where(Chunk.document_id == d2.id)).all()
        assert chunks and all(c.page_start for c in chunks) and all(c.embedding is None for c in chunks)
        stages = [e.stage for e in s.scalars(select(IngestionEvent).where(IngestionEvent.document_id == d2.id))]
        assert stages == ["validate", "parse", "version", "classify_scan", "chunk_embed_index"]


def test_parse_failure_is_recorded(db, settings):
    p = _pipeline(db, settings)
    bad = b"%PDF-1.4\nthis is not really a pdf"
    r = p.ingest(bad, "broken.pdf")
    assert r.status == "failed" and r.error
    with db.session() as s:
        doc = s.get(Document, r.document_id)
        assert doc.status == "failed" and "PDF" in doc.error


def test_injection_is_flagged_on_document_and_chunks(db, settings):
    p = _pipeline(db, settings)
    r = p.ingest((CORPUS / "community-tips.md").read_bytes(), "community-tips.md")
    assert r.status == "indexed" and any("prompt-injection" in w for w in r.warnings)
    with db.session() as s:
        doc = s.get(Document, r.document_id)
        assert {f["rule"] for f in doc.security_flags} >= {"override_instructions", "prompt_exfiltration"}
        flagged = [c for c in doc.chunks if "prompt_injection_suspected" in c.flags]
        clean = [c for c in doc.chunks if not c.flags]
        assert flagged and clean


def test_acl_from_front_matter_and_override(db, settings):
    p = _pipeline(db, settings)
    data = (CORPUS / "SA-2026-03.md").read_bytes()
    r = p.ingest(data, "SA-2026-03.md")
    with db.session() as s:
        assert s.get(Document, r.document_id).acl_groups == ["security"]
    edited = data.replace(b"Field units", b"All field units")
    r2 = p.ingest(edited, "SA-2026-03.md", acl_groups=["security", "legal"])
    with db.session() as s:
        assert s.get(Document, r2.document_id).acl_groups == ["security", "legal"]


def test_acl_covers():
    from ekp.ingestion.pipeline import acl_covers

    assert acl_covers(["all"], ["eng"]) and acl_covers(["eng", "sec"], ["sec"])
    assert not acl_covers(["eng"], ["all"]) and not acl_covers(["sec"], ["eng"])


def test_uploads_cannot_link_to_documents_of_another_audience(db, settings):
    """Dedup, versioning and near-duplicate warnings must not cross audiences: otherwise an upload could
    supersede (hide) another group's document, or learn its id and title."""
    p = _pipeline(db, settings)
    v1_bytes = (CORPUS / "thermal-design-guide-v1.0.pdf").read_bytes()
    v2_bytes = (CORPUS / "thermal-design-guide-v2.0.pdf").read_bytes()
    secret_v1 = p.ingest(v1_bytes, "thermal-design-guide-v1.0.pdf", acl_groups=["hw-secure"])

    # Same title, other audience: a new chain, and the restricted document stays latest.
    eng_v2 = p.ingest(v2_bytes, "thermal-design-guide-v2.0.pdf", acl_groups=["engineering"])
    assert eng_v2.status == "indexed" and eng_v2.version == 1
    # Same content, other audience: indexed for its readers, not marked as a duplicate of what they cannot read.
    eng_v1 = p.ingest(v1_bytes, "copy.pdf", acl_groups=["engineering"])
    assert eng_v1.status == "indexed" and eng_v1.duplicate_of is None
    assert not any(secret_v1.document_id in w for w in eng_v1.warnings)
    with db.session() as s:
        assert s.get(Document, secret_v1.document_id).is_latest
        assert s.get(Document, eng_v2.document_id).previous_version_id is None

    # Within one audience the chain and dedup still work; a public copy may dedupe against nothing restricted,
    # but a restricted copy of a public document is a duplicate (its readers can already read the original).
    secret_v2 = p.ingest(v2_bytes, "thermal-design-guide-v2.0.pdf", acl_groups=["hw-secure"])
    assert secret_v2.version == 2
    pub = p.ingest((CORPUS / "KB-THM-001.md").read_bytes(), "KB-THM-001.md", acl_groups=["all"])
    narrower = p.ingest((CORPUS / "KB-THM-001.md").read_bytes(), "again.md", acl_groups=["engineering"])
    assert narrower.status == "duplicate" and narrower.duplicate_of == pub.document_id
