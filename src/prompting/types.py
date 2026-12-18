from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.context.types import SourceMapping
from src.generation.types import GenerationRequest


class PromptStatus(str, Enum):
    READY = "ready"
    NO_CONTEXT = "no_context"
    BUDGET_EXCEEDED = "budget_exceeded"


@dataclass(frozen=True)
class PromptDiagnostics:
    template_id: str
    template_version: str
    evidence_count: int
    authorized_source_ids: tuple[str, ...]
    estimated_input_tokens: int
    estimated_context_tokens: int
    estimated_schema_tokens: int
    input_token_budget: int
    remaining_estimated_budget: int
    outcome: PromptStatus
    failure_reason: str | None


@dataclass(frozen=True)
class PromptResult:
    template_id: str
    template_version: str
    template_checksum: str
    schema_id: str
    schema_version: str
    system_instruction: str | None
    user_message: str | None
    generation_request: GenerationRequest | None
    included_source_ids: tuple[str, ...]
    source_mapping: tuple[SourceMapping, ...]
    estimated_input_tokens: int
    token_estimation_method: str
    diagnostics: PromptDiagnostics
    empty_context: bool
    status: PromptStatus
    failure_reason: str | None
