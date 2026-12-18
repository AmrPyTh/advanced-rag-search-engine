from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator


Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
RetrievalModeValue = Literal["quality", "fast"]


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question
    mode: RetrievalModeValue = "quality"

    @field_validator("question")
    @classmethod
    def reject_control_only_question(cls, value: str) -> str:
        if not any(character.isprintable() and not character.isspace() for character in value):
            raise ValueError("question must contain printable text")
        return value


class CitationResponse(BaseModel):
    source_id: str
    chunk_id: str
    document_id: str
    source_filename: str | None
    page_number: int | None
    retrieval_rank: int
    retrieval_mode: str | None


class EvidenceResponse(CitationResponse):
    """Safe evidence provenance exposed by the validated citation resolver."""


class TokenUsageResponse(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    total_tokens: int | None = None


class QueryResponse(BaseModel):
    answer: str | None
    outcome: str
    reason_code: str
    insufficient_evidence: bool | None
    citations: list[CitationResponse]
    evidence: list[EvidenceResponse]
    retrieval_mode: RetrievalModeValue
    end_to_end_latency_ms: float
    token_usage: TokenUsageResponse
    generation_attempted: bool
    abstention_origin: str | None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    ready: Literal[True] = True
    local_pipeline_initialized: Literal[True] = True
    vector_store_backend: Literal["sqlite", "qdrant"]
    qdrant_mode: Literal["local", "server"] | None
    external_provider_availability_verified: Literal[False] = False


class DefaultsResponse(BaseModel):
    retrieval_mode: RetrievalModeValue
    retrieval_result_limit: int
    maximum_context_items: int
    context_token_budget: int
    full_input_token_budget: int
    maximum_output_tokens: int
    thinking_level: str


class InfoResponse(BaseModel):
    name: str
    api_version: str
    model: str
    vector_store_backend: Literal["sqlite", "qdrant"]
    qdrant_mode: Literal["local", "server"] | None
    supported_retrieval_modes: list[RetrievalModeValue]
    defaults: DefaultsResponse
    external_provider_availability_verified: Literal[False] = False
    exposure: Literal["local-development-only"] = "local-development-only"


class ErrorDetail(BaseModel):
    code: str
    message: str
    retryable: bool = False


class ErrorResponse(BaseModel):
    error: ErrorDetail
