"""Text normalisation applied to every extracted block."""

from __future__ import annotations

import re
import unicodedata

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


def normalize_text(text: str) -> str:
    """NFKC, drop control and zero-width characters, join hyphenated line breaks, collapse whitespace.

    Zero-width characters are removed deliberately: they are a known way to hide
    instructions from human reviewers while keeping them visible to a model.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = _CONTROL.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
