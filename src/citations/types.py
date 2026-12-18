from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any

class CitationStatus(str, Enum):
    VALID = "valid"
    INVALID = "invalid"
    NOT_APPLICABLE = "not_applicable"
    NOT_ATTEMPTED = "not_attempted"
    PROVENANCE_INCONSISTENT = "provenance_inconsistent"

@dataclass(frozen=True)
class ResolvedCitation:
    source_id: str
    chunk_id: str
    document_id: str
    source_filename: str | None
    page_number: int | None
    retrieval_rank: int
    retrieval_mode: str | None

@dataclass(frozen=True)
class InvalidReference:
    index: int
    value_type: str
    safe_value: str
    reason: str

@dataclass(frozen=True)
class DuplicateReference:
    source_id: str
    first_index: int
    duplicate_index: int

@dataclass(frozen=True)
class CitationValidationResult:
    status: CitationStatus
    original_references: tuple[Any, ...]
    authorized_source_ids: tuple[str, ...]
    resolved_citations: tuple[ResolvedCitation, ...]
    unknown_references: tuple[str, ...]
    unauthorized_references: tuple[str, ...]
    duplicates: tuple[DuplicateReference, ...]
    invalid_references: tuple[InvalidReference, ...]
    source_mapping_integrity: bool
    failure_reason: str | None
    duration_ms: float
    answer_validation_status: str
    semantic_groundedness_verified: bool = False
