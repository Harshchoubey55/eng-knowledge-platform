"""Sweep the extractive answerer's abstention threshold and print the answer/abstain tradeoff.

    python scripts/sweep_abstention.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from ekp.config import ROOT, Settings
from ekp.evaluation.answer_eval import run_answer_eval
from ekp.generation.answerer import Answerer, ExtractiveAnswerer
from ekp.platform import Platform

logging.disable(logging.INFO)
db = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "var" / "eval.db"
platform = Platform(Settings(database_url=f"sqlite:///{db}"))
if not platform.snapshots.get().records:
    platform.ingest_directory(ROOT / "data" / "corpus")
retriever = platform.retriever()
print("| min_score | answered (answerable) | abstained (unanswerable) | fact recall | citation precision |")
print("|---:|---:|---:|---:|---:|")
for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
    answerer = Answerer(None, platform.settings, embedder=platform.embedder)
    answerer.extractive = ExtractiveAnswerer(platform.embedder, min_score=t)
    s = run_answer_eval(retriever, answerer)["summary"]
    print(f"| {t:.2f} | {s['answered_when_answerable']:.3f} | {s['abstained_when_unanswerable']:.3f} | "
          f"{s['fact_recall']:.3f} | {s['citation_precision']:.3f} |")
