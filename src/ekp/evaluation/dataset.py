"""Evaluation dataset loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ekp.config import ROOT

QUESTIONS = ROOT / "eval" / "datasets" / "questions.jsonl"


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    type: str
    relevant: list[str]
    expected_facts: list[str]
    answerable: bool = True
    groups: list[str] = field(default_factory=lambda: ["engineering"])
    latest_only: bool = True
    forbidden: list[str] = field(default_factory=list)
    note: str | None = None


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    return [Question(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
