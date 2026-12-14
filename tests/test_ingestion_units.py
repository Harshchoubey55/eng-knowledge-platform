import pytest
from conftest import CORPUS, make_docx, make_pdf

from ekp.ingestion import dedup
from ekp.ingestion.classify import classify
from ekp.ingestion.normalize import normalize_text
from ekp.ingestion.parsers import ParseError, parse
from ekp.ingestion.pipeline import source_key_for
from ekp.ingestion.validation import ValidationError, sanitize_filename, validate_upload

ALLOWED = (".pdf", ".docx", ".txt", ".md")


class TestValidation:
    def test_accepts_markdown(self):
        vf = validate_upload(b"# hi\n\ntext", "notes.md", 1000, ALLOWED)
        assert vf.media_type == "text/markdown"

    @pytest.mark.parametrize(
        ("data", "name", "msg"),
        [
            (b"MZ\x90\x00", "tool.exe", "not allowed"),
            (b"", "empty.txt", "empty"),
            (b"x" * 2000, "big.txt", "limit"),
            (b"hello", "fake.pdf", "not a PDF"),
            (b"hello", "fake.docx", "not a DOCX"),
            (b"PK\x03\x04garbage", "bad.docx", "corrupt"),
            (b"abc\x00def", "bin.txt", "NUL"),
            (b"\xff\xfe bad", "x.md", "UTF-8"),
        ],
    )
    def test_rejects(self, data, name, msg):
        with pytest.raises(ValidationError, match=msg):
            validate_upload(data, name, 1000, ALLOWED)

    def test_filename_path_traversal_is_stripped(self):
        assert sanitize_filename("../../etc/passwd.md") == "passwd.md"
        assert sanitize_filename("C:\\Users\\x\\report<1>.pdf") == "report_1_.pdf"


class TestNormalize:
    def test_hyphenation_whitespace_and_hidden_characters(self):
        raw = "tempera-\nture   is\u200b high\x07\r\n\r\n\r\n\r\nnext"
        assert normalize_text(raw) == "temperature is high\n\nnext"

    def test_nfkc(self):
        assert normalize_text("ﬁrmware ①") == "firmware 1"


class TestParsers:
    def test_markdown_front_matter_and_sections(self):
        doc = parse((CORPUS / "KB-CAM-002.md").read_bytes(), "KB-CAM-002.md")
        assert doc.meta["id"] == "KB-CAM-002"
        assert doc.title.startswith("Known issue KI-2041")
        fix = next(b for b in doc.blocks if "fix shipped in" in b.text)
        assert fix.section.endswith("> Workaround and fix")

    def test_markdown_bad_front_matter(self):
        with pytest.raises(ParseError):
            parse(b"---\n: [unclosed\n---\n# t", "x.md")

    def test_pdf_pages_and_running_header_removed(self):
        header = "ACME confidential"
        pages = [[header, "1 Intro", "Alpha text on page one."], [header, "2 Details", "Bravo text on page two."],
                 [header, "3 End", "Charlie text on page three."]]
        doc = parse(make_pdf(pages, title="Test Guide"), "g.pdf")
        assert doc.page_count == 3
        assert doc.title == "Test Guide"
        assert not any(header in b.text for b in doc.blocks)
        bravo = next(b for b in doc.blocks if "Bravo" in b.text)
        assert bravo.page == 2 and bravo.section.endswith("2 Details")

    def test_pdf_without_text_layer_fails_clearly(self):
        with pytest.raises(ParseError, match="no extractable text"):
            parse(make_pdf([[" "]]), "scan.pdf")

    def test_docx_headings_and_tables(self):
        doc = parse((CORPUS / "power-integration-guide-v2.1.docx").read_bytes(), "p.docx")
        assert doc.title == "Aurora Power Management Integration Guide v2.1"
        table = next(b for b in doc.blocks if b.kind == "table")
        assert "3 to 5 mA" in table.text and table.section.endswith("Suspend current targets")

    def test_docx_minimal(self):
        doc = parse(make_docx([("h1", "Setup"), ("p", "Install the driver.")], title="Mini"), "m.docx")
        assert [b.kind for b in doc.blocks] == ["heading", "paragraph"]
        assert doc.blocks[1].section == "Mini > Setup"

    def test_text_headings(self):
        doc = parse((CORPUS / "gfx_kmd-12.2-release-notes.txt").read_bytes(), "n.txt")
        assert doc.title == "gfx_kmd 12.2 release notes"
        assert any(b.kind == "heading" and b.text == "Known limitations" for b in doc.blocks)


class TestDedupAndClassify:
    def test_content_hash_ignores_whitespace_and_case(self):
        assert dedup.content_hash("Hello  World\n") == dedup.content_hash("hello world")

    def test_simhash_near_duplicate_vs_unrelated(self):
        base = (CORPUS / "KB-WLAN-001.md").read_text()
        reworded = base.replace("Collect the firmware dump", "Please gather the firmware dump")
        other = (CORPUS / "KB-AUD-001.md").read_text()
        assert dedup.hamming(dedup.simhash(base), dedup.simhash(reworded)) <= dedup.NEAR_DUPLICATE_BITS
        assert dedup.hamming(dedup.simhash(base), dedup.simhash(other)) > dedup.NEAR_DUPLICATE_BITS * 2

    def test_classify(self):
        assert classify("Known issue KI-1", "Symptom ... Root cause ... Workaround ... fixed in 1.2") == "known_issue"
        assert classify("Anything", "text", declared="policy") == "policy"
        assert classify("Lunch menu", "soup and bread") == "other"

    def test_source_key_strips_versions(self):
        v1, v2 = "Aurora Thermal Design Guide v1.0", "Aurora Thermal Design Guide v2.0"
        assert source_key_for(v2, {}) == source_key_for(v1, {})
        assert source_key_for("X", {"source_key": "Custom"}) == "custom"
