import pytest
from conftest import CORPUS

from ekp.embedding.embedders import TfidfEmbedder
from ekp.evaluation.retrieval_metrics import percentile, score_ranking
from ekp.platform import Platform
from ekp.retrieval.corpus import AccessFilter
from ekp.retrieval.dense import InMemoryDenseIndex, PgVectorDenseIndex
from ekp.retrieval.retriever import Retriever, coverage

ENG = frozenset({"engineering"})


@pytest.fixture
def platform(settings):
    p = Platform(settings, embedder=TfidfEmbedder())
    for name in ["KB-CAM-002.md", "KB-GFX-001.md", "SA-2026-03.md", "community-tips.md",
                 "thermal-design-guide-v1.0.pdf", "thermal-design-guide-v2.0.pdf", "KB-THM-001.md",
                 "cam_isp-3.4.0-release-notes.txt"]:
        p.pipeline.ingest((CORPUS / name).read_bytes(), name)
    return p


def files(result):
    return [c.chunk.filename for c in result.chunks]


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_acl_is_enforced_before_ranking(platform, mode):
    r = platform.retriever()
    q = "Which bootldr versions are affected by the anti-rollback bypass?"
    eng = r.retrieve(q, AccessFilter(groups=ENG), k=10, mode=mode)
    sec = r.retrieve(q, AccessFilter(groups=frozenset({"security"})), k=10, mode=mode)
    assert "SA-2026-03.md" not in files(eng)
    assert files(sec)[0] == "SA-2026-03.md"


def test_latest_only_hides_superseded_versions(platform):
    r = platform.retriever()
    q = "emergency shutdown threshold junction temperature"
    latest = files(r.retrieve(q, AccessFilter(groups=ENG), k=10, mode="bm25"))
    every = files(r.retrieve(q, AccessFilter(groups=ENG, latest_only=False), k=10, mode="bm25"))
    assert "thermal-design-guide-v1.0.pdf" not in latest and "thermal-design-guide-v2.0.pdf" in latest
    assert "thermal-design-guide-v1.0.pdf" in every


def test_quarantined_chunks_can_be_excluded(platform):
    r = platform.retriever()
    q = "battery drain fixed in every version"
    with_q = r.retrieve(q, AccessFilter(groups=ENG), k=10, mode="bm25")
    without = r.retrieve(q, AccessFilter(groups=ENG, include_quarantined=False), k=10, mode="bm25")
    assert any(c.chunk.quarantined for c in with_q.chunks)
    assert not any(c.chunk.quarantined for c in without.chunks)


def test_bm25_matches_identifiers_and_hybrid_fuses(platform):
    r = platform.retriever()
    res = r.retrieve("ISP_TIMEOUT KI-2041", AccessFilter(groups=ENG), k=3, mode="hybrid")
    assert files(res)[0] in {"KB-CAM-002.md", "cam_isp-3.4.0-release-notes.txt"}
    top = res.chunks[0]
    assert {"dense", "bm25", "coverage"} <= set(top.scores)
    assert res.timings_ms["total"] >= 0


def test_document_filter_and_threshold(platform):
    r = platform.retriever()
    snap = platform.snapshots.get()
    gfx_id = next(x.document_id for x in snap.records if x.filename == "KB-GFX-001.md")
    res = r.retrieve("hang", AccessFilter(groups=ENG, document_ids=frozenset({gfx_id})), k=5, mode="hybrid")
    assert set(files(res)) == {"KB-GFX-001.md"}
    strict = r.retrieve("completely unrelated banana bread recipe", AccessFilter(groups=ENG), k=5, mode="dense",
                        min_score=0.5)
    assert strict.chunks == [] and strict.filtered_below_threshold > 0


def test_coverage_weights_identifiers():
    assert coverage("ISP_TIMEOUT crash", "log shows ISP_TIMEOUT") > coverage("ISP_TIMEOUT crash", "camera crash")


class TestMetrics:
    def test_known_values(self):
        s = score_ranking(["a", "x", "b", "a", "y"], {"a", "b"}, k=5)
        assert s.precision == pytest.approx(3 / 5)
        assert s.recall == 1.0 and s.mrr == 1.0
        # gains: a@1, b@3 (repeat a@4 earns nothing); ideal: 2 relevant docs at ranks 1-2
        assert s.ndcg == pytest.approx((1 + 1 / 2) / (1 + 1 / 1.5849625), rel=1e-4)

    def test_miss(self):
        s = score_ranking(["x", "y"], {"a"}, k=2)
        assert (s.precision, s.recall, s.mrr, s.ndcg) == (0, 0, 0, 0)

    def test_empty_relevance_rejected(self):
        with pytest.raises(ValueError):
            score_ranking(["x"], set(), k=1)

    def test_percentile(self):
        assert percentile([1, 2, 3, 4], 50) == 2 and percentile([5], 95) == 5 and percentile([], 50) == 0


@pytest.mark.postgres
def test_pgvector_matches_in_memory_and_respects_acl(pg_db, settings):
    from conftest import has_minilm

    if not has_minilm():
        pytest.skip("MiniLM model not downloaded")
    from conftest import MODEL_DIR

    from ekp.embedding.embedders import MiniLMEmbedder

    emb = MiniLMEmbedder(MODEL_DIR)
    p = Platform(settings.model_copy(update={"database_url": pg_db.url}), embedder=emb)
    for name in ["KB-CAM-002.md", "KB-GFX-001.md", "SA-2026-03.md", "KB-THM-001.md"]:
        p.pipeline.ingest((CORPUS / name).read_bytes(), name)
    snap = p.snapshots.get()
    pg = PgVectorDenseIndex(p.db)
    mem = InMemoryDenseIndex(snap, emb)
    q = emb.embed(["GPU freezes while compiling Vulkan pipelines"])[0]
    pg_hits = pg.search(q, AccessFilter(groups=ENG), 3)
    mem_hits = mem.search(q, AccessFilter(groups=ENG), 3)
    assert [h[0] for h in pg_hits] == [h[0] for h in mem_hits]
    assert pg_hits[0][1] == pytest.approx(mem_hits[0][1], abs=1e-4)
    sa = emb.embed(["anti-rollback bypass bootldr"])[0]
    assert all("SA-2026" not in snap.by_id[cid].filename for cid, _ in pg.search(sa, AccessFilter(groups=ENG), 10))
    assert snap.by_id[pg.search(sa, AccessFilter(groups=frozenset({"security"})), 1)[0][0]].filename == "SA-2026-03.md"
    r = Retriever(snap, emb, pg)
    assert r.retrieve("Vulkan hang", AccessFilter(groups=ENG), k=3, mode="hybrid").chunks
    # Class filter (used by the triage agent's runbook search) must behave the same in SQL and in memory.
    classes = frozenset({snap.by_id[pg_hits[0][0]].doc_class})
    by_class = AccessFilter(groups=ENG, doc_classes=classes)
    pg_cls, mem_cls = pg.search(q, by_class, 10), mem.search(q, by_class, 10)
    assert pg_cls and [h[0] for h in pg_cls] == [h[0] for h in mem_cls]
    assert all(snap.by_id[cid].doc_class in classes for cid, _ in pg_cls)
    none = AccessFilter(groups=ENG, doc_classes=frozenset({"no-such-class"}))
    assert pg.search(q, none, 5) == [] == mem.search(q, none, 5)



def test_tied_scores_break_by_filename_not_random_ids(tmp_path):
    """Document ids are random UUIDs. Exactly tied chunks once ranked in id order, so fresh
    builds of the same corpus could rank differently. Ties must break by (filename, version, chunk)."""
    from ekp.config import Settings
    from ekp.platform import Platform
    from ekp.retrieval.corpus import AccessFilter

    body = "\n\n## Limits\n\nThe governor throttles the GPU at 92 C junction temperature.\n"
    for i in range(4):
        p = Platform(Settings(database_url=f"sqlite:///{tmp_path / f'b{i}.db'}", embedder="tfidf", var_dir=tmp_path))
        # identical sections under different titles; ingest in reverse filename order
        for name, title in (("zz-copy.md", "Zulu notes"), ("mm-copy.md", "Mike notes"), ("aa-copy.md", "Alpha notes")):
            p.pipeline.ingest(f"# {title}{body}".encode(), name)
        assert [r.filename for r in p.snapshots.get().records][:1] == ["aa-copy.md"]
        for mode in ("bm25", "dense", "hybrid"):
            res = p.retriever().retrieve("governor throttles gpu 92 C", AccessFilter(groups=frozenset({"all"})),
                                         k=3, mode=mode)
            limits = [c.chunk.filename for c in res.chunks if "Limits" in (c.chunk.section or "")]
            assert limits == ["aa-copy.md", "mm-copy.md", "zz-copy.md"], (mode, limits)
