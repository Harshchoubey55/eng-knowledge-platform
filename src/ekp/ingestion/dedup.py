"""Exact (SHA-256) and near-duplicate (64-bit SimHash) detection."""

from __future__ import annotations

import hashlib
import re


def content_hash(text: str) -> str:
    """Hash of normalised text, so re-saving a file (new timestamps, same words) is still an exact duplicate."""
    canonical = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _shingles(text: str, n: int = 3) -> list[str]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return [" ".join(words[i : i + n]) for i in range(max(1, len(words) - n + 1))]


def simhash(text: str) -> str:
    weights = [0] * 64
    for sh in _shingles(text):
        h = int.from_bytes(hashlib.blake2b(sh.encode(), digest_size=8).digest(), "big")
        for i in range(64):
            weights[i] += 1 if (h >> i) & 1 else -1
    value = sum(1 << i for i, w in enumerate(weights) if w > 0)
    return f"{value:016x}"


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


NEAR_DUPLICATE_BITS = 6  # out of 64; tuned on tests/fixtures (reworded copies ~2-5, unrelated docs ~25-35)
