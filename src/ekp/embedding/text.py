"""Tokenisation shared by TF-IDF and BM25.

Engineering text is full of identifiers (ISP_TIMEOUT, cam_isp, 3.4.0). Each identifier
is kept as one token *and* split into its parts, so "ISP_TIMEOUT" matches a query for
"isp timeout" as well as the exact signature.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:[._][a-z0-9]+)*")
STOPWORDS = frozenset(
    [
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "how", "if", "in", "into",
        "is", "it", "its", "of", "on", "or", "that", "the", "their", "then", "there", "these", "this", "to", "was",
        "were", "what", "when", "where", "which", "who", "why", "will", "with", "does", "do", "did", "can", "should",
        "would", "not", "no",
    ]
)


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        out.append(tok)
        if "_" in tok or ("." in tok and not tok.replace(".", "").isdigit()):
            out.extend(p for p in re.split(r"[._]", tok) if p and p not in STOPWORDS)
    return out
