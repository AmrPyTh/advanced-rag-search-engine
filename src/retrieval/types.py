from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RetrievalMode(str, Enum):
    QUALITY = "quality"
    FAST = "fast"

    @classmethod
    def parse(cls, value: "RetrievalMode | str") -> "RetrievalMode":
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unsupported retrieval mode: {value!r}") from exc


@dataclass(frozen=True)
class RetrievalResult:
    chunk_id: str
    document_id: str
    source_filename: str | None
    page_number: int | None
    text: str
    final_rank: int
    retrieval_mode: RetrievalMode
    score: float
    score_type: str
    candidate_sources: tuple[str, ...] = ()
    dense_source_rank: int | None = None
    dense_similarity_score: float | None = None
    bm25_source_rank: int | None = None
    bm25_score: float | None = None
    cross_encoder_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_query_and_limit(query: str, result_limit: int) -> None:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if type(result_limit) is not int or result_limit <= 0:
        raise ValueError("result_limit must be a positive integer")
