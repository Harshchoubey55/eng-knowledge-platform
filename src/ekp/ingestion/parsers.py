"""Format-specific parsers that all produce a `ParsedDocument` made of typed blocks.

Downstream code (chunking, citations) never needs to know the source format: every
block carries its page number (when the format has pages) and its section path.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass, field

import yaml

from ekp.ingestion.normalize import normalize_text


class ParseError(Exception):
    """Raised when a file passes validation but its content cannot be extracted."""


@dataclass
class Block:
    text: str
    kind: str = "paragraph"  # heading | paragraph | table | list
    page: int | None = None
    section: str | None = None  # "Title > Heading > Subheading"
    level: int = 0  # heading level for kind == "heading"


@dataclass
class ParsedDocument:
    title: str
    blocks: list[Block]
    media_type: str
    page_count: int | None = None
    meta: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


def _assign_sections(blocks: list[Block], title: str) -> None:
    """Walk blocks in order and give each one the heading path it sits under."""
    stack: list[tuple[int, str]] = []
    for b in blocks:
        if b.kind == "heading":
            while stack and stack[-1][0] >= b.level:
                stack.pop()
            stack.append((b.level, b.text))
        path = [h for _, h in stack]
        if path and path[0] != title:
            path = [title, *path]
        b.section = " > ".join(path) if path else title


# ----- Markdown / text -------------------------------------------------------

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def parse_markdown(data: bytes, filename: str) -> ParsedDocument:
    raw = data.decode("utf-8")
    meta: dict = {}
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            try:
                meta = yaml.safe_load(parts[1]) or {}
            except yaml.YAMLError as exc:
                raise ParseError(f"invalid front matter: {exc}") from exc
            if not isinstance(meta, dict):
                raise ParseError("front matter must be a mapping")
            raw = parts[2]
    blocks: list[Block] = []
    para: list[str] = []
    in_code = False

    def flush() -> None:
        if para:
            text = normalize_text("\n".join(para))
            if text:
                kind = "list" if all(re.match(r"\s*([-*]|\d+\.)\s", p) for p in para) else "paragraph"
                blocks.append(Block(text=text, kind=kind))
            para.clear()

    for line in raw.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            para.append(line)
            continue
        m = None if in_code else _MD_HEADING.match(line)
        if m:
            flush()
            blocks.append(Block(text=normalize_text(m.group(2)), kind="heading", level=len(m.group(1))))
        elif not line.strip() and not in_code:
            flush()
        else:
            para.append(line)
    flush()
    first_h1 = next((b.text for b in blocks if b.kind == "heading" and b.level == 1), None)
    title = str(meta.get("title") or first_h1 or _stem(filename))
    _assign_sections(blocks, title)
    return ParsedDocument(title=title, blocks=blocks, media_type="text/markdown", meta=meta)


def parse_text(data: bytes, filename: str) -> ParsedDocument:
    warnings = []
    try:
        raw = data.decode("utf-8")
    except UnicodeDecodeError:
        raw = data.decode("latin-1")
        warnings.append("file was not valid UTF-8; decoded as latin-1")
    blocks: list[Block] = []
    for para in re.split(r"\n\s*\n", raw):
        lines = [ln for ln in para.splitlines() if ln.strip()]
        if not lines:
            continue
        # Plain text has no markup; a short first line without end punctuation that is followed by
        # more text, or that looks like a heading on its own, is treated as a heading.
        first = lines[0].strip()
        if _short_label(first) and (len(lines) > 1 or _looks_like_heading(first)):
            blocks.append(Block(text=normalize_text(first), kind="heading", level=2))
            lines = lines[1:]
        if lines:
            text = normalize_text("\n".join(lines))
            if text:
                blocks.append(Block(text=text))
    first_line = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    title = normalize_text(first_line) if _short_label(first_line) else _stem(filename)
    if blocks and blocks[0].text == title:
        blocks[0].kind, blocks[0].level = "heading", 1
    _assign_sections(blocks, title)
    return ParsedDocument(title=title, blocks=blocks, media_type="text/plain", warnings=warnings)


def _short_label(line: str) -> bool:
    return 0 < len(line) <= 80 and not line.endswith((".", ",", ";", ":", "?", "!")) and len(line.split()) <= 10


# ----- PDF --------------------------------------------------------------------

_NUMBERED_HEADING = re.compile(r"^(\d+(\.\d+)*)\.?\s+[A-Z][^.!?]{2,80}$")


def _looks_like_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 90 or line.endswith((".", ",", ";", ":")):
        return False
    if _NUMBERED_HEADING.match(line):
        return True
    words = line.split()
    return 1 <= len(words) <= 10 and (line.isupper() or all(w[:1].isupper() or not w[:1].isalpha() for w in words))


def _strip_repeated_lines(pages: list[list[str]]) -> tuple[list[list[str]], int]:
    """Remove running headers/footers: short lines that repeat on more than half the pages."""
    if len(pages) < 3:
        return pages, 0
    counts = Counter()
    for page in pages:
        for line in {ln.strip() for ln in page if ln.strip()}:
            counts[re.sub(r"\d+", "#", line)] += 1
    repeated = {k for k, v in counts.items() if v > len(pages) / 2 and len(k) < 80}
    removed = 0
    cleaned = []
    for page in pages:
        keep = []
        for ln in page:
            if re.sub(r"\d+", "#", ln.strip()) in repeated:
                removed += 1
            else:
                keep.append(ln)
        cleaned.append(keep)
    return cleaned, removed


def parse_pdf(data: bytes, filename: str) -> ParsedDocument:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ParseError("encrypted PDFs are not supported")
        pages = [(p.extract_text() or "").splitlines() for p in reader.pages]
    except PdfReadError as exc:
        raise ParseError(f"unreadable PDF: {exc}") from exc
    warnings = []
    pages, removed = _strip_repeated_lines(pages)
    if removed:
        warnings.append(f"removed {removed} repeated header/footer lines")
    blocks: list[Block] = []
    for page_no, lines in enumerate(pages, start=1):
        buf: list[str] = []

        def flush(page_no: int = page_no, buf: list[str] = buf) -> None:
            if buf:
                text = normalize_text("\n".join(buf))
                if text:
                    blocks.append(Block(text=text, page=page_no))
                buf.clear()

        for ln in lines:
            if _looks_like_heading(ln):
                flush()
                level = ln.strip().split()[0].count(".") + 1 if _NUMBERED_HEADING.match(ln.strip()) else 2
                blocks.append(Block(text=normalize_text(ln), kind="heading", level=min(level + 1, 6), page=page_no))
            elif not ln.strip():
                flush()
            else:
                buf.append(ln)
        flush()
    total_chars = sum(len(b.text) for b in blocks)
    if total_chars < 20 * max(1, len(pages)):
        raise ParseError("PDF has no extractable text layer (scanned?); OCR is not supported")
    meta_title = (reader.metadata.title if reader.metadata and reader.metadata.title else None) or None
    title = meta_title or next((b.text for b in blocks if b.kind == "heading"), _stem(filename))
    for b in blocks:
        if b.kind == "heading" and b.text == title:
            b.level = 1
    _assign_sections(blocks, title)
    return ParsedDocument(title=title, blocks=blocks, media_type="application/pdf", page_count=len(pages),
                          warnings=warnings)


# ----- DOCX -------------------------------------------------------------------


def parse_docx(data: bytes, filename: str) -> ParsedDocument:
    import docx
    from docx.opc.exceptions import PackageNotFoundError

    try:
        document = docx.Document(io.BytesIO(data))
    except (PackageNotFoundError, KeyError, ValueError) as exc:
        raise ParseError(f"unreadable DOCX: {exc}") from exc
    blocks: list[Block] = []
    body = document.element.body
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, document)
            text = normalize_text(p.text)
            if not text:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            m = re.match(r"Heading (\d)", style)
            if style == "Title":
                blocks.append(Block(text=text, kind="heading", level=1))
            elif m:
                blocks.append(Block(text=text, kind="heading", level=min(int(m.group(1)) + 1, 6)))
            elif "List" in style:
                blocks.append(Block(text=f"- {text}", kind="list"))
            else:
                blocks.append(Block(text=text))
        elif tag == "tbl":
            table = Table(child, document)
            rows = [" | ".join(normalize_text(c.text) for c in row.cells) for row in table.rows]
            if rows:
                blocks.append(Block(text="\n".join(rows), kind="table"))
    core_title = document.core_properties.title or None
    title = core_title or next((b.text for b in blocks if b.kind == "heading"), _stem(filename))
    _assign_sections(blocks, title)
    return ParsedDocument(title=title, blocks=blocks, media_type=(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"))


def _stem(filename: str) -> str:
    return re.sub(r"[_-]+", " ", filename.rsplit("/", 1)[-1].rsplit(".", 1)[0]).strip() or "untitled"


PARSERS = {".md": parse_markdown, ".txt": parse_text, ".pdf": parse_pdf, ".docx": parse_docx}


def parse(data: bytes, filename: str) -> ParsedDocument:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    try:
        parser = PARSERS[ext]
    except KeyError as exc:
        raise ParseError(f"no parser for extension {ext!r}") from exc
    doc = parser(data, filename)
    if not doc.blocks:
        raise ParseError("document contains no text")
    return doc
