"""Regenerate the grid tables in docs/EXPERIMENTS.md §1 from eval/reports/retrieval-grid-k{3,5}.json.

Replaces the text between the "### k = 5" heading and the "### Findings" heading, so the tables
cannot drift from the reports. Bold marks the best value in each quality column.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "EXPERIMENTS.md"
K3_ROWS = [("fixed", 400, "bm25"), ("fixed", 400, "minilm dense"), ("fixed", 400, "minilm hybrid"),
           ("fixed", 800, "minilm dense"), ("sentence", 800, "minilm hybrid"), ("recursive", 400, "minilm dense"),
           ("recursive", 800, "minilm dense"), ("structure", 400, "bm25"), ("structure", 400, "minilm dense"),
           ("structure", 400, "minilm hybrid"), ("structure", 800, "minilm hybrid"),
           ("structure", 800, "minilm hybrid + rerank")]
TYPE_K3 = [("fixed", 800, "bm25"), ("fixed", 800, "minilm dense"), ("sentence", 800, "minilm hybrid"),
           ("structure", 800, "bm25"), ("structure", 800, "tfidf dense"), ("structure", 800, "minilm dense"),
           ("structure", 800, "minilm hybrid")]
TYPE_K5 = [("fixed", 800, "bm25"), ("fixed", 800, "minilm dense"), ("fixed", 800, "minilm hybrid"),
           ("structure", 800, "minilm dense"), ("structure", 800, "minilm hybrid")]
QUALITY = ("precision", "recall", "mrr", "ndcg")


def load(k: int) -> dict:
    return json.loads((ROOT / "eval" / "reports" / f"retrieval-grid-k{k}.json").read_text())


def find(rows: list[dict], key: tuple) -> dict:
    return next(r for r in rows if (r["chunker"], r["chunk_size"], r["retrieval"]) == key)


def cell(value: float, best: float) -> str:
    return f"**{value:.3f}**" if abs(value - best) < 1e-9 else f"{value:.3f}"


def main() -> None:
    g5, g3 = load(5), load(3)
    best5 = {m: max(r[m] for r in g5["rows"]) for m in QUALITY}
    out = ["### k = 5", "",
           "| Chunker | Size | Chunks | Retrieval | P@5 | R@5 | MRR | NDCG@5 | p50 ms | p95 ms |",
           "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in g5["rows"]:
        q = " | ".join(cell(r[m], best5[m]) for m in QUALITY)
        out.append(f"| {r['chunker']} | {r['chunk_size']} | {r['chunks']} | {r['retrieval']} | {q} | "
                   f"{r['latency_ms_p50']:.1f} | {r['latency_ms_p95']:.1f} |")
    rows3 = [find(g3["rows"], key) for key in K3_ROWS]
    best3 = {m: max(r[m] for r in rows3) for m in QUALITY}
    out += ["", "### k = 3 (harder: less room for a lucky fifth slot)", "",
            "| Chunker | Size | Retrieval | P@3 | R@3 | MRR | NDCG@3 |", "|---|---:|---|---:|---:|---:|---:|"]
    for r in rows3:
        out.append(f"| {r['chunker']} | {r['chunk_size']} | {r['retrieval']} | "
                   + " | ".join(cell(r[m], best3[m]) for m in QUALITY) + " |")
    out += ["", "The full 40-row k=3 table is in `eval/reports/retrieval-grid-k3.json`.", "",
            "### Recall by question type (where the methods actually differ)", "",
            "Every method scores 1.0 on single, multi-section, conflict and restricted questions at k=5. "
            "They differ on paraphrases and on multi-document questions:", "",
            "| Config (k=3) | paraphrase R@3 | multi_doc R@3 | version R@3 | platform R@3 |",
            "|---|---:|---:|---:|---:|"]
    for key in TYPE_K3:
        t = find(g3["rows"], key)["recall_by_type"]
        out.append(f"| {key[0]}-{key[1]} {key[2]} | {t['paraphrase']:.3f} | {t['multi_doc']:.3f} | "
                   f"{t['version']:.3f} | {t.get('platform', float('nan')):.3f} |")
    out += ["", "| Config (k=5) | paraphrase R@5 | multi_doc R@5 |", "|---|---:|---:|"]
    for key in TYPE_K5:
        t = find(g5["rows"], key)["recall_by_type"]
        out.append(f"| {key[0]}-{key[1]} {key[2]} | {t['paraphrase']:.3f} | {t['multi_doc']:.3f} |")
    text = DOC.read_text()
    new, n = re.subn(r"### k = 5\n.*?(?=\n### Findings)", "\n".join(out) + "\n", text, flags=re.S)
    if n != 1:
        raise SystemExit("could not find the table section in docs/EXPERIMENTS.md")
    DOC.write_text(new)
    print(f"tables rewritten from {g5['questions']} (k=5) and {g3['questions']} (k=3) questions")


if __name__ == "__main__":
    main()
