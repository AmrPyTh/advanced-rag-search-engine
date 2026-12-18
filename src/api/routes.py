from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from src.validation import FinalOutcomeStatus

from .dependencies import RAGExecutor, get_executor
from .exception_handlers import APIError
from .schemas import (
    CitationResponse, DefaultsResponse, EvidenceResponse, HealthResponse, InfoResponse,
    QueryRequest, QueryResponse, ReadyResponse, TokenUsageResponse,
)


router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse()


@router.get("/ready", response_model=ReadyResponse, tags=["system"])
def ready(request: Request) -> ReadyResponse:
    if not getattr(request.app.state, "ready", False):
        raise APIError(503, "service_not_ready", "The local RAG service is not ready.", True)
    settings = request.app.state.settings
    return ReadyResponse(
        vector_store_backend=settings.vector_store_backend,
        qdrant_mode=settings.qdrant_mode if settings.vector_store_backend == "qdrant" else None,
    )


@router.get("/api/v1/info", response_model=InfoResponse, tags=["system"])
def info(request: Request) -> InfoResponse:
    settings = request.app.state.settings
    return InfoResponse(
        name=settings.app_name,
        api_version=settings.api_version,
        model=settings.model,
        vector_store_backend=settings.vector_store_backend,
        qdrant_mode=settings.qdrant_mode if settings.vector_store_backend == "qdrant" else None,
        supported_retrieval_modes=["quality", "fast"],
        defaults=DefaultsResponse(
            retrieval_mode=settings.default_mode,
            retrieval_result_limit=settings.retrieval_result_limit,
            maximum_context_items=settings.maximum_context_items,
            context_token_budget=settings.context_token_budget,
            full_input_token_budget=settings.full_input_token_budget,
            maximum_output_tokens=settings.maximum_output_tokens,
            thinking_level=settings.thinking_level,
        ),
    )


def _failure_for(outcome) -> APIError | None:
    status = outcome.status
    if status is FinalOutcomeStatus.OPERATIONAL_FAILURE:
        category = outcome.diagnostics[0] if outcome.diagnostics else "provider_error"
        if category == "rate_limit":
            return APIError(429, "provider_rate_limited", "The generation provider rate limit was reached.", True)
        if category == "timeout":
            return APIError(504, "provider_timeout", "The generation provider timed out.", True)
        if category in {"service_unavailable", "network", "model_unavailable", "authentication", "permission", "configuration"}:
            return APIError(503, "provider_unavailable", "The generation provider is unavailable.", True)
        if category in {"invalid_provider_response", "empty_response", "truncated_response", "interrupted_stream", "unknown_outcome"}:
            return APIError(502, "invalid_upstream_response", "The generation provider returned an unusable response.")
        return APIError(500, "operational_failure", "The RAG operation failed.")
    if status in {
        FinalOutcomeStatus.RESPONSE_VALIDATION_FAILURE,
        FinalOutcomeStatus.CITATION_FAILURE,
        FinalOutcomeStatus.INCONSISTENT_PROVENANCE,
    }:
        return APIError(502, status.value, "The generated response failed validation.")
    if status is FinalOutcomeStatus.BUDGET_FAILURE:
        return APIError(500, "pipeline_budget_failure", "The configured evidence budget could not be satisfied.")
    if status is FinalOutcomeStatus.INVALID_INPUT:
        return APIError(422, "invalid_request", "The request could not be processed.")
    return None


@router.post(
    "/api/v1/query",
    response_model=QueryResponse,
    responses={422: {"description": "Invalid request"}, 429: {"description": "Provider rate limited"},
               500: {"description": "Operational failure"}, 502: {"description": "Invalid upstream response"},
               503: {"description": "Service unavailable"}, 504: {"description": "Provider timeout"}},
    tags=["rag"],
)
async def query(payload: QueryRequest, executor: RAGExecutor = Depends(get_executor)) -> QueryResponse:
    try:
        result = await executor.ask(payload.question, payload.mode)
    except APIError:
        raise
    except Exception as exc:
        raise APIError(500, "operational_failure", "The RAG operation failed.") from exc
    if result.failure is not None:
        raise APIError(500, "pipeline_failure", "The RAG pipeline failed before producing a response.")
    outcome = result.final_outcome
    if outcome is None:
        raise APIError(500, "pipeline_failure", "The RAG pipeline did not produce a response.")
    failure = _failure_for(outcome)
    if failure is not None:
        raise failure
    citations = [CitationResponse(
        source_id=item.source_id,
        chunk_id=item.chunk_id,
        document_id=item.document_id,
        source_filename=item.source_filename,
        page_number=item.page_number,
        retrieval_rank=item.retrieval_rank,
        retrieval_mode=item.retrieval_mode,
    ) for item in outcome.citations]
    evidence = [EvidenceResponse(**item.model_dump()) for item in citations]
    usage = result.usage
    return QueryResponse(
        answer=outcome.answer,
        outcome=outcome.status.value,
        reason_code=outcome.reason_code,
        insufficient_evidence=outcome.insufficient_evidence,
        citations=citations,
        evidence=evidence,
        retrieval_mode=result.retrieval_mode.value,
        end_to_end_latency_ms=result.total_duration_ms,
        token_usage=TokenUsageResponse(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            thinking_tokens=usage.thinking_tokens,
            total_tokens=usage.total_tokens,
        ),
        generation_attempted=outcome.generation_attempted,
        abstention_origin=outcome.abstention_origin,
    )
