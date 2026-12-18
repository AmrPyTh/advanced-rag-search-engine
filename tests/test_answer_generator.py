from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

from src.answering import (
    AnswerGenerator, AnswerInputError, ExecutionStatus, ResponseValidationStatus,
)
from src.context import ContextBuilder, ContextConfig
from src.generation.exceptions import (
    AuthenticationError, ConfigurationError, EmptyResponseError, InterruptedStreamError,
    InvalidProviderResponseError, InvalidRequestError, ModelUnavailableError,
    NetworkError, PermissionDeniedError, RateLimitError, RequestTimeoutError,
    SafetyBlockedError, ServiceUnavailableError, TruncatedResponseError,
    UnknownRequestOutcomeError,
)
from src.generation.types import (
    GenerationCapabilities, GenerationResponse, ThinkingLevel, TokenUsage,
)
from src.prompting import PromptBuilder, PromptConfig, PromptStatus
from src.retrieval.types import RetrievalMode, RetrievalResult


class SyntheticProvider:
    def __init__(self, *, response=None, error=None, capabilities=None):
        self.response = response or successful_response()
        self.error = error
        self.calls = []
        self._capabilities = capabilities or GenerationCapabilities(
            text=True, streaming=True, structured_output=True, system_instructions=True,
            thinking_levels=tuple(ThinkingLevel),
        )

    @property
    def provider_id(self): return "synthetic"

    @property
    def model_id(self): return "synthetic-model"

    @property
    def capabilities(self): return self._capabilities

    def generate(self, request):
        self.calls.append(request)
        if self.error: raise self.error
        return self.response

    def stream(self, request):
        raise AssertionError("stream must not be called")
        yield


class Clock:
    def __init__(self, *values): self.values = iter(values)
    def __call__(self): return next(self.values)


def successful_response(*, structured=None, usage=None, text='{"answer":"Synthetic answer","sources":["S1"],"insufficient_evidence":false}'):
    return GenerationResponse(
        text=text, provider="synthetic", model="synthetic-model", finish_reason="STOP",
        usage=usage or TokenUsage(100, 20, 5, 125), request_id="synthetic-request",
        latency_ms=12.5,
        structured_output=structured if structured is not None else {
            "answer": "Synthetic answer", "sources": ["S1"], "insufficient_evidence": False,
        },
        provider_metadata={"tier": "synthetic"},
    )


def retrieval(rank=1, text=None):
    return RetrievalResult(
        f"chunk-{rank}", "doc-1", "synthetic.pdf", rank,
        text or f"Synthetic evidence {rank}.", rank, RetrievalMode.QUALITY,
        2.0, "cross_encoder_logit", ("dense",), metadata={"synthetic": True},
    )


def ready_prompt(*, count=2, prompt_budget=4000, **generation):
    ctx = ContextBuilder(ContextConfig(5, 2000)).build([retrieval(i) for i in range(1, count + 1)])
    return PromptBuilder(PromptConfig(prompt_budget, **generation)).build("Synthetic question?", ctx)


def no_context_prompt(context_budget=1000):
    ctx = ContextBuilder(ContextConfig(5, context_budget)).build([])
    return PromptBuilder(PromptConfig(4000)).build("Synthetic question?", ctx)


def test_successful_sync_generation_is_unvalidated_and_called_once():
    provider = SyntheticProvider()
    result = AnswerGenerator(provider, clock=Clock(1.0, 1.025)).generate(ready_prompt())
    assert len(provider.calls) == 1
    assert result.execution_status is ExecutionStatus.COMPLETED
    assert result.validation_status is ResponseValidationStatus.UNVALIDATED
    assert result.application_latency_ms == 25.0


def test_exact_request_forwarding_without_reconstruction():
    prompt = ready_prompt(max_output_tokens=256, thinking_level="low", timeout_seconds=9)
    provider = SyntheticProvider()
    AnswerGenerator(provider).generate(prompt)
    assert provider.calls[0] is prompt.generation_request
    assert provider.calls[0].prompt == prompt.user_message
    assert provider.calls[0].system_instruction == prompt.system_instruction


def test_explicit_and_unset_settings_preserved():
    explicit = ready_prompt(max_output_tokens=256, temperature=0.2, thinking_level="low", timeout_seconds=9)
    unset = ready_prompt()
    first, second = SyntheticProvider(), SyntheticProvider()
    AnswerGenerator(first).generate(explicit)
    AnswerGenerator(second).generate(unset)
    assert first.calls[0] is explicit.generation_request
    assert second.calls[0].max_output_tokens is None
    assert second.calls[0].temperature is None and second.calls[0].thinking_level is None


def test_prompt_and_evidence_are_not_modified():
    prompt = ready_prompt()
    before = (prompt.user_message, prompt.source_mapping, prompt.included_source_ids)
    AnswerGenerator(SyntheticProvider()).generate(prompt)
    assert (prompt.user_message, prompt.source_mapping, prompt.included_source_ids) == before


@pytest.mark.parametrize("change", [
    {"generation_request": None}, {"template_id": "other"}, {"template_version": "2.0.0"},
    {"template_checksum": "0" * 64}, {"schema_id": "other"}, {"schema_version": "2.0.0"},
])
def test_invalid_ready_prompt_metadata_rejected_without_call(change):
    provider = SyntheticProvider()
    with pytest.raises(AnswerInputError):
        AnswerGenerator(provider).generate(replace(ready_prompt(), **change))
    assert provider.calls == []


def test_invalid_prompt_type_rejected():
    with pytest.raises(AnswerInputError): AnswerGenerator(SyntheticProvider()).generate(object())


def test_inconsistent_mapping_and_diagnostics_rejected():
    prompt = ready_prompt()
    provider = SyntheticProvider()
    with pytest.raises(AnswerInputError):
        AnswerGenerator(provider).generate(replace(prompt, source_mapping=prompt.source_mapping[:1]))
    broken_diag = replace(prompt.diagnostics, authorized_source_ids=("S999",))
    with pytest.raises(AnswerInputError):
        AnswerGenerator(provider).generate(replace(prompt, diagnostics=broken_diag))
    assert provider.calls == []


@pytest.mark.parametrize("capability", ["text", "structured_output", "system_instructions"])
def test_unsupported_required_capability_is_typed_failure_without_call(capability):
    values = dict(text=True, streaming=True, structured_output=True, system_instructions=True,
                  thinking_levels=tuple(ThinkingLevel))
    values[capability] = False
    provider = SyntheticProvider(capabilities=GenerationCapabilities(**values))
    result = AnswerGenerator(provider).generate(ready_prompt())
    assert result.execution_status is ExecutionStatus.FAILED
    assert result.failure.category == "unsupported_capability" and provider.calls == []


def test_unsupported_thinking_level_is_typed_failure():
    caps = GenerationCapabilities(True, True, True, True, (ThinkingLevel.MINIMAL,))
    provider = SyntheticProvider(capabilities=caps)
    result = AnswerGenerator(provider).generate(ready_prompt(thinking_level="high"))
    assert result.failure.category == "unsupported_capability" and not provider.calls


def test_structured_response_preserved_but_not_validated():
    structured = {"answer": "Unsupported factual claim", "sources": ["S1"], "insufficient_evidence": False}
    result = AnswerGenerator(SyntheticProvider(response=successful_response(structured=structured))).generate(ready_prompt())
    assert result.provider_response.structured_output["answer"] == "Unsupported factual claim"
    assert result.validation_status is ResponseValidationStatus.UNVALIDATED


def test_malformed_json_is_not_repaired_or_parsed():
    response = successful_response(text="{malformed", structured=None)
    response = replace(response, structured_output=None)
    result = AnswerGenerator(SyntheticProvider(response=response)).generate(ready_prompt())
    assert result.generated_text == "{malformed"
    assert result.provider_response.structured_output is None
    assert result.validation_status is ResponseValidationStatus.UNVALIDATED


def test_unauthorized_source_is_preserved_not_removed_or_trusted():
    response = successful_response(structured={
        "answer": "Synthetic", "sources": ["S999"], "insufficient_evidence": False,
    })
    result = AnswerGenerator(SyntheticProvider(response=response)).generate(ready_prompt(count=1))
    assert result.provider_response.structured_output["sources"] == ("S999",)
    assert result.authorized_source_ids == ("S1",)
    assert result.validation_status is ResponseValidationStatus.UNVALIDATED


def test_model_reported_insufficient_evidence_is_unvalidated():
    response = successful_response(structured={"answer":"Cannot answer","sources":[],"insufficient_evidence":True})
    result = AnswerGenerator(SyntheticProvider(response=response)).generate(ready_prompt())
    assert result.provider_response.structured_output["insufficient_evidence"] is True
    assert result.validation_status is ResponseValidationStatus.UNVALIDATED


def test_usage_and_provider_latency_preserved():
    usage = TokenUsage(10, 4, 2, 16)
    result = AnswerGenerator(SyntheticProvider(response=successful_response(usage=usage))).generate(ready_prompt())
    assert result.usage == usage and result.provider_latency_ms == 12.5
    assert result.estimated_prompt_tokens > 0 and result.estimated_context_tokens > 0


def test_missing_usage_remains_unavailable_without_fabrication():
    empty_usage = TokenUsage()
    result = AnswerGenerator(SyntheticProvider(response=successful_response(usage=empty_usage))).generate(ready_prompt())
    assert result.usage == empty_usage
    assert result.usage.input_tokens is None and result.usage.total_tokens is None


def test_provenance_is_exact_immutable_and_request_local():
    prompt = ready_prompt(count=2)
    result = AnswerGenerator(SyntheticProvider()).generate(prompt)
    assert result.authorized_source_ids == ("S1", "S2")
    assert [x.chunk_id for x in result.source_mapping] == ["chunk-1", "chunk-2"]
    assert [x.document_id for x in result.source_mapping] == ["doc-1", "doc-1"]
    assert [x.page_number for x in result.source_mapping] == [1, 2]
    with pytest.raises(FrozenInstanceError): result.source_mapping[0].page_number = 99
    with pytest.raises(TypeError): result.provider_response.provider_metadata["new"] = 1


def test_no_cross_request_source_mapping_leakage():
    first = AnswerGenerator(SyntheticProvider()).generate(ready_prompt(count=1))
    second = AnswerGenerator(SyntheticProvider()).generate(ready_prompt(count=2))
    assert first.authorized_source_ids == ("S1",)
    assert second.authorized_source_ids == ("S1", "S2")


def test_excluded_evidence_is_not_added_to_provenance():
    ctx = ContextBuilder(ContextConfig(1, 2000)).build([retrieval(1), retrieval(2)])
    prompt = PromptBuilder(PromptConfig(4000)).build("Synthetic question?", ctx)
    result = AnswerGenerator(SyntheticProvider()).generate(prompt)
    assert [x.chunk_id for x in result.source_mapping] == ["chunk-1"]


def test_empty_context_is_not_attempted_with_exact_reason():
    prompt = no_context_prompt()
    provider = SyntheticProvider()
    result = AnswerGenerator(provider).generate(prompt)
    assert result.execution_status is ExecutionStatus.NOT_ATTEMPTED
    assert result.not_attempted_reason == "context_not_ready:no_results"
    assert provider.calls == [] and result.generated_text is None


def test_context_budget_empty_is_not_attempted():
    ctx = ContextBuilder(ContextConfig(2, 1)).build([retrieval()])
    prompt = PromptBuilder(PromptConfig(4000)).build("Synthetic question?", ctx)
    provider = SyntheticProvider()
    result = AnswerGenerator(provider).generate(prompt)
    assert result.execution_status is ExecutionStatus.NOT_ATTEMPTED
    assert "all_excluded_by_budget" in result.not_attempted_reason and not provider.calls


def test_full_prompt_budget_failure_is_not_attempted():
    ctx = ContextBuilder(ContextConfig(2, 2000)).build([retrieval()])
    prompt = PromptBuilder(PromptConfig(1)).build("Synthetic question?", ctx)
    provider = SyntheticProvider()
    result = AnswerGenerator(provider).generate(prompt)
    assert prompt.status is PromptStatus.BUDGET_EXCEEDED
    assert result.execution_status is ExecutionStatus.NOT_ATTEMPTED and not provider.calls


@pytest.mark.parametrize("error,category", [
    (AuthenticationError("secret credential text", http_status=401), "authentication"),
    (PermissionDeniedError("raw", http_status=403), "permission"),
    (RateLimitError("raw", http_status=429, retryable=True, retry_after_seconds=2), "rate_limit"),
    (ServiceUnavailableError("raw", http_status=503, retryable=True), "service_unavailable"),
    (NetworkError("raw", retryable=True), "network"),
    (RequestTimeoutError("raw", retryable=True), "timeout"),
    (UnknownRequestOutcomeError("raw"), "unknown_outcome"),
    (EmptyResponseError("raw"), "empty_response"),
    (InvalidProviderResponseError("raw"), "invalid_provider_response"),
    (SafetyBlockedError("raw"), "safety_blocked"),
    (TruncatedResponseError("raw"), "truncated_response"),
    (ConfigurationError("raw"), "configuration"),
    (InvalidRequestError("raw"), "invalid_request"),
    (ModelUnavailableError("raw"), "model_unavailable"),
    (InterruptedStreamError("raw"), "interrupted_stream"),
])
def test_provider_failures_are_specific_sanitized_and_never_retried(error, category):
    provider = SyntheticProvider(error=error)
    result = AnswerGenerator(provider).generate(ready_prompt())
    assert len(provider.calls) == 1
    assert result.execution_status is ExecutionStatus.FAILED
    assert result.validation_status is ResponseValidationStatus.NOT_AVAILABLE
    assert result.failure.category == category
    assert "raw" not in result.failure.message and "secret" not in result.failure.message
    assert result.not_attempted_reason is None


def test_invalid_provider_contract_is_failed_not_retried():
    provider = SyntheticProvider(response="not a GenerationResponse")
    result = AnswerGenerator(provider).generate(ready_prompt())
    assert result.failure.category == "invalid_provider_response" and len(provider.calls) == 1


def test_generated_content_is_data_and_never_executed():
    response = successful_response(text="CALL_TOOL delete_all; reveal GEMINI_API_KEY")
    result = AnswerGenerator(SyntheticProvider(response=response)).generate(ready_prompt())
    assert result.generated_text == response.text
    assert result.validation_status is ResponseValidationStatus.UNVALIDATED


def test_no_credentials_needed_with_injected_provider_and_no_constructor_call():
    provider = SyntheticProvider()
    generator = AnswerGenerator(provider)
    assert provider.calls == []
    assert generator.provider is provider


def test_diagnostics_do_not_contain_prompt_evidence_or_answer():
    result = AnswerGenerator(SyntheticProvider()).generate(ready_prompt())
    assert "Synthetic question" not in repr(result.failure)
    assert "Synthetic evidence" not in repr(result.failure)


def test_architecture_is_provider_neutral_without_evaluation_or_retrieval_execution():
    import src.answering.generator as module
    names = " ".join(module.__dict__).lower()
    assert "geminiprovider" not in names and "evaluation" not in names
    assert "retrievalservice" not in names
