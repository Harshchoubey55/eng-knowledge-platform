"""Answer data model shared by all providers, the API and the evaluator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    source_id: str  # "S1"
    chunk_id: str
    document_id: str
    title: str
    filename: str
    version: int
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    quote: str = ""


class AnswerSentence(BaseModel):
    text: str
    citations: list[str] = Field(default_factory=list)  # source ids
    supported: bool = True


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    model: str | None = None


class Answer(BaseModel):
    question: str
    status: Literal["answered", "insufficient_evidence", "refused"]
    answer: str
    sentences: list[AnswerSentence] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    missing_information: str | None = None
    conflicts: list[str] = Field(default_factory=list)
    withheld_sources: int = 0
    security_issues: list[str] = Field(default_factory=list)
    provider: str = ""
    usage: Usage = Field(default_factory=Usage)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    retrieval: dict = Field(default_factory=dict)


# Structured output schema requested from LLM providers (Claude, Ollama).
class LLMSentence(BaseModel):
    text: str = Field(description="One factual sentence taken from or directly supported by the sources.")
    sources: list[str] = Field(description="Ids of the sources that support this sentence, e.g. ['S1'].")


class LLMAnswer(BaseModel):
    sufficient_evidence: bool = Field(description="False when the sources do not contain the answer.")
    sentences: list[LLMSentence] = Field(default_factory=list)
    missing_information: str | None = Field(default=None, description="What the sources do not cover.")
    conflicts: list[str] = Field(default_factory=list, description="Disagreements between sources, with ids.")
