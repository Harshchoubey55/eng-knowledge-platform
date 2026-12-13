"""Retrieval evaluation and the chunking x retrieval configuration grid.

Every configuration is built from scratch (fresh database, same corpus, same
questions), so the only thing that differs between rows is the configuration.
"""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from ekp.config import DATA_DIR, Settings
from ekp.embedding.embedders import Embedder, MiniLMEmbedder, TfidfEmbedder
from ekp.evaluation.dataset import Question, load_questions
from ekp.evaluation.retrieval_metrics import percentile, score_ranking
from ekp.platform import Platform
from ekp.retrieval.corpus import AccessFilter
from ekp.retrieval.dense import InMemoryDenseIndex
from ekp.retrieval.retriever import Retriever


@dataclass(frozen=True)
class RetrievalVariant:
    embedder: str  # minilm | tfidf | none
    mode: str  # dense | bm25 | hybrid
    rerank: bool

    @property
    def label(self) -> str:
        emb = "" if self.mode == "bm25" else f"{self.embedder} "
        return f"{emb}{self.mode}{' + rerank' if self.rerank else ''}"


DEFAULT_VARIANTS = [
    RetrievalVariant("none", "bm25", False),
    RetrievalVariant("tfidf", "dense", False),
    RetrievalVariant("minilm", "dense", False),
    RetrievalVariant("minilm", "hybrid", False),
    RetrievalVariant("minilm", "hybrid", True),
]
DEFAULT_CHUNKINGS = [(name, size) for name in ("fixed", "recursive", "sentence", "structure") for size in (400, 800)]


def scored_questions(questions: list[Question]) -> list[Question]:
    return [q for q in questions if q.answerable and q.relevant]


def evaluate(retriever: Retriever, questions: list[Question], k: int, mode: str, rerank: bool) -> dict:
    per_q = []
    latencies = []
    for q in scored_questions(questions):
        access = AccessFilter(groups=frozenset(q.groups), latest_only=q.latest_only)
        t = time.perf_counter()
        res = retriever.retrieve(q.question, access, k=k, mode=mode, rerank=rerank)
        latencies.append((time.perf_counter() - t) * 1000)
        docs = [c.chunk.filename for c in res.chunks]
        s = score_ranking(docs, set(q.relevant), k)
        per_q.append({"id": q.id, "type": q.type, "retrieved": docs, **asdict(s)})
    agg = {m: round(statistics.mean(p[m] for p in per_q), 4) for m in ("precision", "recall", "mrr", "ndcg")}
    by_type: dict[str, list[float]] = {}
    for p in per_q:
        by_type.setdefault(p["type"], []).append(p["recall"])
    return {
        **agg,
        "recall_by_type": {t: round(statistics.mean(v), 3) for t, v in sorted(by_type.items())},
        "latency_ms_p50": round(percentile(latencies, 50), 2),
        "latency_ms_p95": round(percentile(latencies, 95), 2),
        "n_questions": len(per_q),
        "per_question": per_q,
    }


def build_platform(chunker: str, size: int, minilm: Embedder, workdir: Path, corpus: Path) -> Platform:
    overlap = size // 8
    settings = Settings(database_url=f"sqlite:///{workdir / f'{chunker}-{size}.db'}", chunker=chunker,
                        chunk_size=size, chunk_overlap=overlap, embedder="minilm")
    platform = Platform(settings, embedder=minilm)
    platform.ingest_directory(corpus)
    return platform


def run_grid(model_dir: Path, k: int = 5, chunkings=None, variants=None, corpus: Path | None = None,
             questions: list[Question] | None = None) -> dict:
    questions = questions or load_questions()
    corpus = corpus or DATA_DIR / "corpus"
    minilm = MiniLMEmbedder(model_dir)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for chunker, size in chunkings or DEFAULT_CHUNKINGS:
            platform = build_platform(chunker, size, minilm, Path(tmp), corpus)
            snapshot = platform.snapshots.get()
            dense_by_emb = {"minilm": InMemoryDenseIndex(snapshot, minilm)}
            tfidf = TfidfEmbedder()
            dense_by_emb["tfidf"] = InMemoryDenseIndex(snapshot, tfidf)
            for v in variants or DEFAULT_VARIANTS:
                emb = tfidf if v.embedder == "tfidf" else minilm
                dense = dense_by_emb.get(v.embedder, dense_by_emb["minilm"])
                retriever = Retriever(snapshot, emb, dense)
                result = evaluate(retriever, questions, k, v.mode, v.rerank)
                rows.append({"chunker": chunker, "chunk_size": size, "chunks": len(snapshot), "retrieval": v.label,
                             **result})
    return {"k": k, "questions": len(scored_questions(questions)), "rows": rows}


def render_markdown(report: dict) -> str:
    k = report["k"]
    lines = [
        f"| Chunker | Size | Chunks | Retrieval | P@{k} | R@{k} | MRR | NDCG@{k} | p50 ms | p95 ms |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["rows"]:
        lines.append(
            f"| {r['chunker']} | {r['chunk_size']} | {r['chunks']} | {r['retrieval']} | {r['precision']:.3f} | "
            f"{r['recall']:.3f} | {r['mrr']:.3f} | {r['ndcg']:.3f} | {r['latency_ms_p50']:.1f} | "
            f"{r['latency_ms_p95']:.1f} |"
        )
    return "\n".join(lines)


def save(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1))
