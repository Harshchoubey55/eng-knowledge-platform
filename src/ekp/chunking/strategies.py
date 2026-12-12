"""Four chunking strategies over a ParsedDocument.

All strategies keep page and section metadata so citations can point at
"document, page, section" regardless of how the text was split.

- fixed:      character windows with overlap (baseline; ignores structure)
- recursive:  paragraph -> line -> sentence -> word splitting, merged up to size
- sentence:   packs whole sentences; overlap is measured in whole sentences
- structure:  never crosses a section boundary; each chunk carries its heading path
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from typing import Protocol

from ekp.ingestion.parsers import Block, ParsedDocument


@dataclass
class ChunkDraft:
    index: int
    text: str
    strategy: str
    section: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    meta: dict = field(default_factory=dict)


class Chunker(Protocol):
    name: str
    size: int
    overlap: int

    def split(self, doc: ParsedDocument) -> list[ChunkDraft]: ...


# ----- shared helpers ---------------------------------------------------------

# Sentence boundary: end punctuation followed by space + capital/digit/backtick, but not inside
# version numbers (3.4.0), decimals or common abbreviations.
_ABBREV = ("e.g.", "i.e.", "etc.", "vs.", "approx.", "fig.", "no.", "dr.", "mr.", "ms.")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])")


def split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    for para in re.split(r"\n{2,}", text):
        buf = ""
        for p in _SENT_SPLIT.split(para.strip()):
            buf = f"{buf} {p}".strip() if buf else p
            if not buf.lower().endswith(_ABBREV):
                parts.append(buf)
                buf = ""
        if buf:
            parts.append(buf)
    return [p for p in (s.strip() for s in parts) if p]


class _Concat:
    """Concatenated document text with a map from character offset back to the source block."""

    def __init__(self, blocks: list[Block], sep: str = "\n\n") -> None:
        self.blocks = blocks
        self.starts: list[int] = []
        pieces = []
        pos = 0
        for b in blocks:
            self.starts.append(pos)
            pieces.append(b.text)
            pos += len(b.text) + len(sep)
        self.text = sep.join(pieces)

    def block_at(self, offset: int) -> Block:
        i = max(0, bisect.bisect_right(self.starts, offset) - 1)
        return self.blocks[i]

    def span_meta(self, start: int, end: int) -> tuple[str | None, int | None, int | None]:
        first, last = self.block_at(start), self.block_at(max(start, end - 1))
        return first.section, first.page, last.page if last.page is not None else first.page


def _snap_end(text: str, start: int, end: int) -> int:
    if end >= len(text):
        return len(text)
    space = text.rfind(" ", start + 1, end)
    newline = text.rfind("\n", start + 1, end)
    cut = max(space, newline)
    return cut if cut > start + (end - start) // 2 else end


def _drafts_from_spans(concat: _Concat, spans: list[tuple[int, int]], strategy: str) -> list[ChunkDraft]:
    out = []
    for start, end in spans:
        text = concat.text[start:end].strip()
        if not text:
            continue
        section, p0, p1 = concat.span_meta(start, end)
        out.append(ChunkDraft(index=len(out), text=text, strategy=strategy, section=section, page_start=p0,
                              page_end=p1))
    return out


# ----- strategies -------------------------------------------------------------


class FixedChunker:
    def __init__(self, size: int = 800, overlap: int = 100) -> None:
        if not 0 <= overlap < size:
            raise ValueError("require 0 <= overlap < size")
        self.size, self.overlap = size, overlap
        self.name = "fixed"

    def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        concat = _Concat(doc.blocks, sep=" ")
        text = concat.text
        spans, start = [], 0
        while start < len(text):
            end = _snap_end(text, start, min(start + self.size, len(text)))
            spans.append((start, end))
            if end >= len(text):
                break
            start = max(end - self.overlap, start + 1)
            while start < end and not text[start - 1].isspace():  # start on a word boundary
                start += 1
        return _drafts_from_spans(concat, spans, self.name)


_SEPARATORS = ["\n\n", "\n", ". ", " "]


def _recursive(text: str, size: int, seps: list[str], offset: int = 0) -> list[tuple[int, int]]:
    """Return (start, end) spans no longer than `size`, splitting on the coarsest separator possible."""
    if len(text) <= size or not seps:
        return [(offset, offset + len(text))]
    sep, rest = seps[0], seps[1:]
    pieces, pos = [], 0
    while True:
        idx = text.find(sep, pos)
        if idx == -1:
            pieces.append((pos, len(text)))
            break
        pieces.append((pos, idx + len(sep)))
        pos = idx + len(sep)
    if len(pieces) == 1:
        return _recursive(text, size, rest, offset)
    spans: list[tuple[int, int]] = []
    cur_start, cur_end = None, None
    for s, e in pieces:
        if e - s > size:
            if cur_start is not None:
                spans.append((offset + cur_start, offset + cur_end))
                cur_start = None
            spans.extend(_recursive(text[s:e], size, rest, offset + s))
        elif cur_start is None:
            cur_start, cur_end = s, e
        elif e - cur_start <= size:
            cur_end = e
        else:
            spans.append((offset + cur_start, offset + cur_end))
            cur_start, cur_end = s, e
    if cur_start is not None:
        spans.append((offset + cur_start, offset + cur_end))
    return spans


class RecursiveChunker:
    def __init__(self, size: int = 800, overlap: int = 100) -> None:
        if not 0 <= overlap < size:
            raise ValueError("require 0 <= overlap < size")
        self.size, self.overlap = size, overlap
        self.name = "recursive"

    def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        concat = _Concat(doc.blocks)
        spans = _recursive(concat.text, self.size - self.overlap, _SEPARATORS)
        if self.overlap:
            widened = []
            for s, e in spans:
                ns = max(0, s - self.overlap)
                while ns > 0 and not concat.text[ns - 1].isspace():
                    ns += 1
                widened.append((min(ns, s), e))
            spans = widened
        return _drafts_from_spans(concat, spans, self.name)


def _pack_sentences(sentences: list[str], size: int, overlap: int) -> list[list[str]]:
    """Greedy packing of whole sentences; carry trailing sentences (<= overlap chars) into the next group."""
    groups: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    for s in sentences:
        if cur and cur_len + len(s) + 1 > size:
            groups.append(cur)
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(cur):
                if carry_len + len(prev) + 1 > overlap:
                    break
                carry.insert(0, prev)
                carry_len += len(prev) + 1
            cur, cur_len = list(carry), carry_len
        cur.append(s)
        cur_len += len(s) + 1
    if cur and (not groups or cur != groups[-1][-len(cur):]):
        groups.append(cur)
    return groups


class SentenceChunker:
    def __init__(self, size: int = 800, overlap: int = 100) -> None:
        if not 0 <= overlap < size:
            raise ValueError("require 0 <= overlap < size")
        self.size, self.overlap = size, overlap
        self.name = "sentence"

    def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        tagged: list[tuple[str, Block]] = []
        for b in doc.blocks:
            for s in split_sentences(b.text) if b.kind not in ("table",) else [b.text]:
                tagged.append((s, b))
        sentences = [s for s, _ in tagged]
        owner = {}
        for s, b in tagged:
            owner.setdefault(s, b)
        out = []
        for group in _pack_sentences(sentences, self.size, self.overlap):
            first, last = owner[group[0]], owner[group[-1]]
            out.append(ChunkDraft(index=len(out), text=" ".join(group), strategy=self.name, section=first.section,
                                  page_start=first.page, page_end=last.page or first.page))
        return out


class StructureChunker:
    """Section-aware: chunks never span two sections and are prefixed with the heading path.

    Runbooks and specs are organised by heading, and a section such as "Workaround and fix"
    is ambiguous without its title, so the breadcrumb travels with the text into the
    embedding and into BM25.
    """

    def __init__(self, size: int = 800, overlap: int = 100) -> None:
        if not 0 <= overlap < size:
            raise ValueError("require 0 <= overlap < size")
        self.size, self.overlap = size, overlap
        self.name = "structure"

    def split(self, doc: ParsedDocument) -> list[ChunkDraft]:
        sections: list[tuple[str, list[Block]]] = []
        for b in doc.blocks:
            if b.kind == "heading":
                sections.append((b.section or doc.title, []))
                continue
            if not sections or sections[-1][0] != b.section:
                sections.append((b.section or doc.title, []))
            sections[-1][1].append(b)
        out: list[ChunkDraft] = []
        for section, blocks in sections:
            if not blocks:
                continue
            prefix = f"[{section}]\n"
            budget = max(100, self.size - len(prefix))
            units: list[tuple[str, Block]] = []
            for b in blocks:
                if b.kind in ("table", "list") and len(b.text) <= budget * 1.5:
                    units.append((b.text, b))  # keep tables and lists whole
                else:
                    units.extend((s, b) for s in split_sentences(b.text))
            owner = {}
            for t, b in units:
                owner.setdefault(t, b)
            for group in _pack_sentences([t for t, _ in units], budget, self.overlap):
                first, last = owner[group[0]], owner[group[-1]]
                out.append(ChunkDraft(index=len(out), text=prefix + " ".join(group), strategy=self.name,
                                      section=section, page_start=first.page, page_end=last.page or first.page))
        return out


CHUNKERS: dict[str, type] = {
    "fixed": FixedChunker,
    "recursive": RecursiveChunker,
    "sentence": SentenceChunker,
    "structure": StructureChunker,
}


def make_chunker(name: str, size: int = 800, overlap: int = 100) -> Chunker:
    try:
        return CHUNKERS[name](size=size, overlap=overlap)
    except KeyError as exc:
        raise ValueError(f"unknown chunker {name!r}; choose from {sorted(CHUNKERS)}") from exc
