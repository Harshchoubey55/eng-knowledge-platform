"""Configuration from environment variables (prefix EKP_). No credentials have defaults."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


class Principal(dict):
    """Parsed API-key entry: {"user": str, "groups": [str]}."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EKP_", env_file=".env", extra="ignore")

    # Persistence
    database_url: str = f"sqlite:///{ROOT / 'var' / 'ekp.db'}"
    var_dir: Path = ROOT / "var"

    # Ingestion
    max_upload_mb: int = 20
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt", ".md")

    # Chunking
    chunker: Literal["fixed", "recursive", "sentence", "structure"] = "structure"
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Embeddings
    embedder: Literal["minilm", "tfidf"] = "minilm"
    model_dir: Path = ROOT / "var" / "models"

    # Retrieval
    retriever: Literal["dense", "bm25", "hybrid"] = "hybrid"
    rerank: bool = False  # the lexical reranker lowered paraphrase recall in the grid (docs/EXPERIMENTS.md)
    top_k: int = 5
    min_score: float = 0.0
    rrf_k: int = 60

    # Generation
    llm_provider: Literal["extractive", "ollama", "anthropic"] = "extractive"
    llm_model: str = "claude-opus-5-5"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    max_context_chars: int = 6000
    anthropic_api_key: SecretStr | None = None

    # Agents
    agent_max_steps: int = 25  # LangGraph recursion limit per invocation
    agent_max_tool_calls: int = 10  # tool budget per invocation

    # Auth: JSON object mapping API key -> {"user": ..., "groups": [...]}
    api_keys_json: SecretStr = Field(default=SecretStr("{}"))

    # Issue tracker behind the MCP server. Empty URL = run the mock tracker in-process.
    tracker_url: str = ""
    tracker_client_id: str = "ekp-agent"
    tracker_client_secret: SecretStr | None = None  # required with tracker_url; the mock gets a random one
    tracker_failure_rate: float = 0.0  # fault injection for the in-process mock only

    # HMAC key that binds a human approval to the exact tool call it approved. Unset = a random
    # per-process key (fine when the API and the MCP server share a process, as by default).
    approval_secret: SecretStr | None = None

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_smaller(cls, v: int, info) -> int:
        size = info.data.get("chunk_size", 800)
        if v >= size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return v

    def api_keys(self) -> dict[str, dict]:
        try:
            data = json.loads(self.api_keys_json.get_secret_value() or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError("EKP_API_KEYS_JSON is not valid JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("EKP_API_KEYS_JSON must be a JSON object")
        return data


@lru_cache
def get_settings() -> Settings:
    return Settings()
