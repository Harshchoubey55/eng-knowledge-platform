from itertools import pairwise

import pytest
from conftest import CORPUS

from ekp.chunking.strategies import CHUNKERS, make_chunker, split_sentences
from ekp.ingestion.parsers import parse


@pytest.fixture(scope="module")
def pdf_doc():
    return parse((CORPUS / "thermal-design-guide-v2.0.pdf").read_bytes(), "t.pdf")


@pytest.fixture(scope="module")
def md_doc():
    return parse((CORPUS / "KB-GFX-001.md").read_bytes(), "g.md")


def test_sentence_split_keeps_versions_and_abbreviations():
    s = split_sentences("Fixed in gfx_kmd 12.2. Use e.g. FP16 instead. Done!")
    assert s == ["Fixed in gfx_kmd 12.2.", "Use e.g. FP16 instead.", "Done!"]


@pytest.mark.parametrize("name", sorted(CHUNKERS))
@pytest.mark.parametrize("size", [200, 500])
def test_size_bound_and_full_coverage(name, size, md_doc):
    chunks = make_chunker(name, size=size, overlap=40).split(md_doc)
    assert chunks, "no chunks"
    slack = 1.6 if name == "structure" else 1.15  # structure keeps tables/lists whole, plus breadcrumb
    assert all(len(c.text) <= size * slack for c in chunks), max(len(c.text) for c in chunks)
    joined = " ".join(c.text for c in chunks)
    for needle in ("GFX_HANG_DETECTED", "GFX_PAGE_FAULT", "`gfx_kmd` 12.2", "pipeline caching"):
        assert needle in joined, f"{name} lost '{needle}'"
    assert [c.index for c in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize("name", sorted(CHUNKERS))
def test_pages_are_tracked(name, pdf_doc):
    chunks = make_chunker(name, size=300, overlap=0).split(pdf_doc)
    assert {c.page_start for c in chunks} >= {1, 2, 3}
    assert all(c.page_start <= c.page_end for c in chunks)


def test_structure_never_crosses_sections_and_has_breadcrumb(md_doc):
    chunks = make_chunker("structure", size=2000, overlap=0).split(md_doc)
    sections = [c.section for c in chunks]
    assert len(sections) == len(set(sections)), "a big budget should give one chunk per section"
    known = next(c for c in chunks if "KI-3302" in c.section)
    assert known.text.startswith("[GPU hang and page-fault triage guide > Known issue KI-3302")


def test_fixed_chunks_ignore_structure(md_doc):
    # With the same generous budget, fixed-size chunks run across section boundaries,
    # so there are fewer of them than there are sections.
    fixed = make_chunker("fixed", size=2000, overlap=0).split(md_doc)
    structure = make_chunker("structure", size=2000, overlap=0).split(md_doc)
    assert len(fixed) < len(structure)


def test_overlap_repeats_content():
    from ekp.ingestion.parsers import Block, ParsedDocument

    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    doc = ParsedDocument(title="t", blocks=[Block(text=text, section="t")], media_type="text/plain")
    for name in ("fixed", "recursive", "sentence"):
        chunks = make_chunker(name, size=200, overlap=60).split(doc)
        assert any(set(a.text.split()[-4:]) & set(b.text.split()[:15]) for a, b in pairwise(chunks)), name


def test_invalid_config():
    with pytest.raises(ValueError):
        make_chunker("fixed", size=100, overlap=100)
    with pytest.raises(ValueError):
        make_chunker("semantic-magic")
