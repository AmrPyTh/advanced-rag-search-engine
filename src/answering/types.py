from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

from src.context.types import SourceMapping
from src.generation.types import GenerationResponse, TokenUsage


class ExecutionStatus(str, Enum):
    COMPLETED = "completed"
    NOT_ATTEMPTED = "not_attempted"
    FAILED = "failed"


class ResponseValidationStatus(str, Enum):
    UNVALIDATED = "unvalidated"
    NOT_AVAILABLE = "not_available"


@dataclass(frozen=True)
class GenerationFailure:
    category: str
    message: str
    retryable: bool
    http_status: int | None = None
    provider_code: str | None = None
    retry_after_seconds: float | None = None
    request_id: str | None = None


@dataclass(frozen=True)
class ProviderResponseSnapshot:
    text: str
    provider: str
    model: str
    finish_reason: str | None
    usage: TokenUsage
    request_id: str | None
    latency_ms: float
    structured_output: Any | None
    provider_metadata: Mapping[str, Any]

    @classmethod
    def from_response(cls, response: GenerationResponse) -> "ProviderResponseSnapshot":
        return cls(
            text=response.text, provider=response.provider, model=response.model,
            finish_reason=response.finish_reason, usage=response.usage,
            request_id=response.request_id, latency_ms=response.latency_ms,
            structured_output=_freeze(response.structured_output),
            provider_metadata=_freeze_mapping(response.provider_metadata),
        )


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})


@dataclass(frozen=True)
class AnswerGenerationResult:
    execution_status: ExecutionStatus
    validation_status: ResponseValidationStatus
    provider_id: str | None
    model_id: str | None
    generated_text: str | None
    provider_response: ProviderResponseSnapshot | None
    template_id: str
    template_version: str
    template_checksum: str
    schema_id: str
    schema_version: str
    authorized_source_ids: tuple[str, ...]
    source_mapping: tuple[SourceMapping, ...]
    retrieval_mode: str | None
    evidence_count: int
    finish_reason: str | None
    usage: TokenUsage
    provider_latency_ms: float | None
    application_latency_ms: float
    failure: GenerationFailure | None
    not_attempted_reason: str | None
    estimated_context_tokens: int
    estimated_prompt_tokens: int
