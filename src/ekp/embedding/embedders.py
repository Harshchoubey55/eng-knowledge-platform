"""Embedding models behind one interface.

- MiniLMEmbedder: all-MiniLM-L6-v2 exported to ONNX, run with onnxruntime (no PyTorch).
- TfidfEmbedder:  corpus-fitted sparse-as-dense TF-IDF; no download, deterministic.
"""

from __future__ import annotations

import hashlib
import math
import tarfile
import threading
from collections import Counter
from pathlib import Path
from typing import Protocol

import numpy as np

from ekp.embedding.text import tokenize
from ekp.logging import get_logger

log = get_logger(__name__)


class Embedder(Protocol):
    name: str
    dim: int
    needs_fit: bool

    def fit(self, texts: list[str]) -> None: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _l2(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class TfidfEmbedder:
    needs_fit = True

    def __init__(self, max_features: int = 8000) -> None:
        self.name = "tfidf"
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)

    @property
    def dim(self) -> int:
        return len(self.vocab)

    def fit(self, texts: list[str]) -> None:
        df: Counter[str] = Counter()
        for t in texts:
            df.update(set(tokenize(t)))
        terms = [t for t, _ in df.most_common(self.max_features)]
        self.vocab = {t: i for i, t in enumerate(sorted(terms))}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in sorted(terms)], dtype=np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.vocab:
            raise RuntimeError("TfidfEmbedder.embed called before fit")
        m = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row, t in enumerate(texts):
            for term, count in Counter(tokenize(t)).items():
                j = self.vocab.get(term)
                if j is not None:
                    m[row, j] = (1 + math.log(count)) * self.idf[j]
        return _l2(m)


MINILM_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MINILM_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"


def ensure_minilm(model_dir: Path) -> Path:
    """Download and verify the ONNX export once; return the directory holding model.onnx."""
    target = model_dir / "all-MiniLM-L6-v2" / "onnx"
    if (target / "model.onnx").exists() and (target / "tokenizer.json").exists():
        return target
    import httpx

    model_dir.mkdir(parents=True, exist_ok=True)
    archive = model_dir / "minilm-onnx.tar.gz"
    log.info("downloading embedding model", extra={"url": MINILM_URL})
    with httpx.stream("GET", MINILM_URL, timeout=120.0, follow_redirects=True) as resp:
        resp.raise_for_status()
        digest = hashlib.sha256()
        with archive.open("wb") as fh:
            for chunk in resp.iter_bytes():
                digest.update(chunk)
                fh.write(chunk)
    if digest.hexdigest() != MINILM_SHA256:
        archive.unlink(missing_ok=True)
        raise RuntimeError("embedding model checksum mismatch; refusing to load it")
    with tarfile.open(archive) as tar:
        tar.extractall(model_dir / "all-MiniLM-L6-v2", filter="data")
    archive.unlink(missing_ok=True)
    return target


class MiniLMEmbedder:
    needs_fit = False
    dim = 384

    def __init__(self, model_dir: Path, batch_size: int = 32, max_tokens: int = 256) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.name = "minilm"
        path = ensure_minilm(model_dir)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_tokens)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.batch_size = batch_size
        self._lock = threading.Lock()

    def fit(self, texts: list[str]) -> None:  # pretrained; nothing to fit
        return None

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer.encode_batch(texts[i : i + self.batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            with self._lock:
                hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask,
                                                 "token_type_ids": np.zeros_like(ids)})[0]
            m = mask[..., None].astype(np.float32)
            out.append((hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None))  # mean pooling
        return _l2(np.vstack(out))


def make_embedder(name: str, model_dir: Path) -> Embedder:
    if name == "minilm":
        return MiniLMEmbedder(model_dir)
    if name == "tfidf":
        return TfidfEmbedder()
    raise ValueError(f"unknown embedder {name!r}")
