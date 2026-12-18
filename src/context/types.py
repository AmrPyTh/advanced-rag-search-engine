from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from src.retrieval.types import RetrievalMode


def immutable_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a request-local, read-only shallow copy of retrieval metadata."""
    return MappingProxyType(dict(value))


@dataclass(frozen=True)
class Evidence:
    source_id: str
    chunk_id: str
    document_id: str
    source_filename: str | None
    page_number: int | None
    text: str
    original_rank: int
    retrieval_mode: RetrievalMode
    score: float
    score_type: str
    candidate_sources: tuple[str, ...]
    metadata: Mapping[str, Any] = field(compare=True)


@dataclass(frozen=True)
class SourceMapping:
    source_id: str
    chunk_id: str
    document_id: str
    source_filename: str | None
    page_number: int | None
    original_rank: int


@dataclass(frozen=True)
class EvidenceExclusion:
    chunk_id: str | None
    original_rank: int | None
    reason: str


@dataclass(frozen=True)
class ContextDiagnostics:
    input_count: int
    selected_count: int
    excluded_count: int
    duplicate_exclusions: int
    invalid_exclusions: int
    item_limit_exclusions: int
    budget_exclusions: int
    estimated_tokens: int
    remaining_estimated_budget: int
    estimation_method: str
    original_ranks: tuple[int, ...]
    selected_ranks: tuple[int, ...]


@dataclass(frozen=True)
class ContextResult:
    selected_evidence: tuple[Evidence, ...]
    source_mapping: tuple[SourceMapping, ...]
    formatted_context: str
    estimated_context_tokens: int
    token_estimation_method: str
    token_budget: int
    input_result_count: int
    selected_evidence_count: int
    excluded_evidence_count: int
    exclusions: tuple[EvidenceExclusion, ...]
    budget_exhausted: bool
    context_empty: bool
    empty_reason: str | None
    diagnostics: ContextDiagnostics
