from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _positive_int(values: Mapping[str, str], name: str, default: int) -> int:
    raw = values.get(name, str(default))
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class APISettings:
    app_name: str = "Advanced RAG Search Engine"
    api_version: str = "1.0.0"
    model: str = "gemini-3.6-flash"
    default_mode: str = "quality"
    retrieval_result_limit: int = 10
    maximum_context_items: int = 10
    context_token_budget: int = 2000
    full_input_token_budget: int = 4000
    maximum_output_tokens: int = 512
    thinking_level: str = "low"
    question_max_length: int = 2000
    provider_timeout_seconds: float = 90.0
    max_concurrent_queries: int = 1
    database_path: Path = PROJECT_ROOT / "data/vector_store/attention.db"
    vector_store_backend: str = "qdrant"
    qdrant_mode: str = "local"
    qdrant_path: Path = PROJECT_ROOT / "data/vector_store/qdrant"
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "attention_chunks"

    def __post_init__(self) -> None:
        if self.default_mode != "quality":
            raise ValueError("default retrieval mode must remain quality")
        if self.model != "gemini-3.6-flash":
            raise ValueError("unsupported model")
        for name in (
            "retrieval_result_limit", "maximum_context_items", "context_token_budget",
            "full_input_token_budget", "maximum_output_tokens", "question_max_length",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_concurrent_queries != 1:
            raise ValueError("the shared pipeline currently requires serialized queries")
        if self.provider_timeout_seconds <= 0:
            raise ValueError("provider timeout must be positive")
        if self.vector_store_backend not in {"sqlite", "qdrant"}:
            raise ValueError("vector_store_backend must be sqlite or qdrant")
        if self.qdrant_mode not in {"local", "server"}:
            raise ValueError("qdrant_mode must be local or server")

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> "APISettings":
        values = os.environ if environ is None else environ
        database = values.get("RAG_DATABASE_PATH")
        timeout = values.get("RAG_PROVIDER_TIMEOUT_SECONDS", "90")
        try:
            timeout_value = float(timeout)
        except (TypeError, ValueError) as exc:
            raise ValueError("RAG_PROVIDER_TIMEOUT_SECONDS must be positive") from exc
        return cls(
            question_max_length=_positive_int(values, "RAG_QUESTION_MAX_LENGTH", 2000),
            provider_timeout_seconds=timeout_value,
            database_path=Path(database).expanduser() if database else cls.database_path,
            vector_store_backend=values.get("VECTOR_STORE_BACKEND", "qdrant").lower(),
            qdrant_mode=values.get("QDRANT_MODE", "local").lower(),
            qdrant_path=Path(values.get("QDRANT_LOCAL_PATH", PROJECT_ROOT / "data/vector_store/qdrant")),
            qdrant_url=values.get("QDRANT_URL", "http://127.0.0.1:6333"),
            qdrant_collection=values.get("QDRANT_COLLECTION", "attention_chunks"),
        )
