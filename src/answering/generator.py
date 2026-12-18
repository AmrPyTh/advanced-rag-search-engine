from __future__ import annotations

import time

from src.generation.exceptions import (
    AuthenticationError, ConfigurationError, EmptyResponseError, GenerationError,
    InterruptedStreamError, InvalidProviderResponseError, InvalidRequestError,
    ModelUnavailableError, NetworkError, PermissionDeniedError, RateLimitError,
    RequestTimeoutError, SafetyBlockedError, ServiceUnavailableError,
    TruncatedResponseError, UnknownRequestOutcomeError, UnsupportedCapabilityError,
)
from src.generation.provider import LLMProvider
from src.generation.types import GenerationResponse, ThinkingLevel, TokenUsage
from src.prompting.config import SCHEMA_ID, SCHEMA_VERSION, TEMPLATE_ID, TEMPLATE_VERSION
from src.prompting.templates import template_checksum
from src.prompting.types import PromptResult, PromptStatus

from .types import (
    AnswerGenerationResult, ExecutionStatus, GenerationFailure,
    ProviderResponseSnapshot, ResponseValidationStatus,
)


class AnswerInputError(ValueError):
    pass


class AnswerGenerator:
    def __init__(self, provider: LLMProvider, *, clock=None) -> None:
        if not isinstance(provider, LLMProvider):
            raise TypeError("provider must implement the LLMProvider protocol")
        self.provider = provider
        self.clock = clock or time.monotonic

    def generate(self, prompt: PromptResult) -> AnswerGenerationResult:
        self._validate_prompt(prompt)
        if prompt.status is not PromptStatus.READY:
            return self._base_result(
                prompt, ExecutionStatus.NOT_ATTEMPTED, ResponseValidationStatus.NOT_AVAILABLE,
                application_latency_ms=0.0,
                not_attempted_reason=prompt.failure_reason or prompt.status.value,
            )
        capability_failure = self._capability_failure(prompt)
        if capability_failure is not None:
            return self._base_result(
                prompt, ExecutionStatus.FAILED, ResponseValidationStatus.NOT_AVAILABLE,
                application_latency_ms=0.0, failure=capability_failure,
            )

        started = self.clock()
        try:
            response = self.provider.generate(prompt.generation_request)
            elapsed = self._elapsed_ms(started)
        except GenerationError as exc:
            elapsed = self._elapsed_ms(started)
            return self._base_result(
                prompt, ExecutionStatus.FAILED, ResponseValidationStatus.NOT_AVAILABLE,
                application_latency_ms=elapsed, failure=self._failure(exc),
            )
        if not isinstance(response, GenerationResponse):
            failure = GenerationFailure(
                category="invalid_provider_response", message="Provider returned an invalid response contract.",
                retryable=False,
            )
            return self._base_result(
                prompt, ExecutionStatus.FAILED, ResponseValidationStatus.NOT_AVAILABLE,
                application_latency_ms=elapsed, failure=failure,
            )
        snapshot = ProviderResponseSnapshot.from_response(response)
        return self._base_result(
            prompt, ExecutionStatus.COMPLETED, ResponseValidationStatus.UNVALIDATED,
            application_latency_ms=elapsed, response=snapshot,
        )

    def _validate_prompt(self, prompt: PromptResult) -> None:
        if not isinstance(prompt, PromptResult):
            raise AnswerInputError("prompt must be a PromptResult")
        if (prompt.template_id, prompt.template_version, prompt.template_checksum) != (
            TEMPLATE_ID, TEMPLATE_VERSION, template_checksum(),
        ):
            raise AnswerInputError("prompt template metadata is not approved")
        if (prompt.schema_id, prompt.schema_version) != (SCHEMA_ID, SCHEMA_VERSION):
            raise AnswerInputError("prompt schema metadata is not approved")
        mapping_ids = tuple(item.source_id for item in prompt.source_mapping)
        if mapping_ids != prompt.included_source_ids or len(set(mapping_ids)) != len(mapping_ids):
            raise AnswerInputError("prompt evidence provenance is inconsistent")
        if prompt.diagnostics.authorized_source_ids != prompt.included_source_ids:
            raise AnswerInputError("prompt authorized source diagnostics are inconsistent")
        if prompt.status is PromptStatus.READY:
            if prompt.generation_request is None:
                raise AnswerInputError("ready prompt has no GenerationRequest")
            if prompt.empty_context or not prompt.included_source_ids:
                raise AnswerInputError("ready prompt has no usable evidence")
            if prompt.diagnostics.remaining_estimated_budget < 0:
                raise AnswerInputError("ready prompt exceeds its application input budget")
        elif prompt.generation_request is not None:
            raise AnswerInputError("not-ready prompt must not contain a GenerationRequest")

    def _capability_failure(self, prompt: PromptResult) -> GenerationFailure | None:
        request = prompt.generation_request
        capabilities = self.provider.capabilities
        unsupported = None
        if not capabilities.text:
            unsupported = "text generation"
        elif request.system_instruction is not None and not capabilities.system_instructions:
            unsupported = "system instructions"
        elif request.response_schema is not None and not capabilities.structured_output:
            unsupported = "structured output"
        elif request.thinking_level is not None and request.thinking_level not in capabilities.thinking_levels:
            unsupported = f"thinking level {request.thinking_level.value}"
        if unsupported is None:
            return None
        return GenerationFailure(
            category="unsupported_capability",
            message=f"Injected provider does not support required {unsupported}.", retryable=False,
        )

    def _elapsed_ms(self, started: float) -> float:
        return round(max(0.0, (self.clock() - started) * 1000), 3)

    @staticmethod
    def _failure(exc: GenerationError) -> GenerationFailure:
        categories = (
            (AuthenticationError, "authentication"), (PermissionDeniedError, "permission"),
            (RateLimitError, "rate_limit"), (ServiceUnavailableError, "service_unavailable"),
            (RequestTimeoutError, "timeout"), (UnknownRequestOutcomeError, "unknown_outcome"),
            (EmptyResponseError, "empty_response"), (SafetyBlockedError, "safety_blocked"),
            (TruncatedResponseError, "truncated_response"), (InterruptedStreamError, "interrupted_stream"),
            (InvalidProviderResponseError, "invalid_provider_response"),
            (UnsupportedCapabilityError, "unsupported_capability"),
            (InvalidRequestError, "invalid_request"), (ModelUnavailableError, "model_unavailable"),
            (ConfigurationError, "configuration"), (NetworkError, "network"),
        )
        category = next((name for kind, name in categories if isinstance(exc, kind)), "provider_error")
        return GenerationFailure(
            category=category, message=f"Generation failed: {category}.", retryable=exc.retryable,
            http_status=exc.http_status, provider_code=exc.provider_code,
            retry_after_seconds=exc.retry_after_seconds, request_id=exc.request_id,
        )

    def _base_result(
        self, prompt, status, validation, *, application_latency_ms,
        response=None, failure=None, not_attempted_reason=None,
    ) -> AnswerGenerationResult:
        return AnswerGenerationResult(
            execution_status=status, validation_status=validation,
            provider_id=response.provider if response else getattr(self.provider, "provider_id", None),
            model_id=response.model if response else getattr(self.provider, "model_id", None),
            generated_text=response.text if response else None, provider_response=response,
            template_id=prompt.template_id, template_version=prompt.template_version,
            template_checksum=prompt.template_checksum, schema_id=prompt.schema_id,
            schema_version=prompt.schema_version,
            authorized_source_ids=tuple(prompt.included_source_ids),
            source_mapping=tuple(prompt.source_mapping), retrieval_mode=None,
            evidence_count=len(prompt.included_source_ids),
            finish_reason=response.finish_reason if response else None,
            usage=response.usage if response else TokenUsage(),
            provider_latency_ms=response.latency_ms if response else None,
            application_latency_ms=application_latency_ms, failure=failure,
            not_attempted_reason=not_attempted_reason,
            estimated_context_tokens=prompt.diagnostics.estimated_context_tokens,
            estimated_prompt_tokens=prompt.estimated_input_tokens,
        )
