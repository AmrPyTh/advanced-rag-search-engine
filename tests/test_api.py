from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading
import time

from fastapi.testclient import TestClient
import pytest

from src.api.config import APISettings
from src.api.main import create_app
from src.generation.types import TokenUsage
from src.retrieval.types import RetrievalMode
from src.validation import FinalOutcomeStatus


def citation(source_id="S1"):
    return SimpleNamespace(
        source_id=source_id,
        chunk_id="chunk-1",
        document_id="attention",
        source_filename="Attention.pdf",
        page_number=5,
        retrieval_rank=1,
        retrieval_mode="quality",
    )


def result(
    status=FinalOutcomeStatus.VALIDATED_ANSWER,
    *,
    answer="Grounded answer.",
    insufficient=False,
    citations=None,
    mode=RetrievalMode.QUALITY,
    diagnostics=(),
    failure=None,
):
    outcome = SimpleNamespace(
        status=status,
        reason_code="STRUCTURALLY_VALIDATED",
        answer=answer,
        insufficient_evidence=insufficient,
        citations=tuple([citation()] if citations is None else citations),
        generation_attempted=True,
        abstention_origin="model" if insufficient else None,
        diagnostics=tuple(diagnostics),
    )
    return SimpleNamespace(
        final_outcome=outcome,
        retrieval_mode=mode,
        total_duration_ms=12.5,
        usage=TokenUsage(100, 20, None, 120),
        failure=failure,
    )


class FakeService:
    def __init__(self, response=None, error=None, delay=0.0):
        self.response = response or result()
        self.error = error
        self.delay = delay
        self.calls = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def ask(self, question, mode):
        with self._lock:
            self.calls.append((question, mode))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            if self.error:
                raise self.error
            return self.response
        finally:
            with self._lock:
                self.active -= 1


def client(service=None, factory=None):
    made = service or FakeService()
    selected_factory = factory or (lambda _: made)
    return TestClient(create_app(APISettings(), service_factory=selected_factory)), made


def test_health_and_ready_do_not_call_pipeline():
    api, service = client()
    with api:
        assert api.get("/health").json() == {"status": "ok"}
        ready = api.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["external_provider_availability_verified"] is False
    assert service.calls == []


def test_not_ready_is_503_but_health_remains_live():
    api, _ = client(factory=lambda _: (_ for _ in ()).throw(RuntimeError("secret path")))
    with api:
        assert api.get("/health").status_code == 200
        response = api.get("/ready")
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "service_not_ready"
        assert "secret" not in response.text


def test_info_is_safe_and_reports_frozen_defaults(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "do-not-expose")
    api, _ = client()
    with api:
        body = api.get("/api/v1/info").json()
    assert body["model"] == "gemini-3.6-flash"
    assert body["supported_retrieval_modes"] == ["quality", "fast"]
    assert body["defaults"]["context_token_budget"] == 2000
    assert body["defaults"]["maximum_output_tokens"] == 512
    assert "do-not-expose" not in str(body)


@pytest.mark.parametrize("mode", ["quality", "fast"])
def test_successful_quality_and_fast_queries(mode):
    service = FakeService(result(mode=RetrievalMode(mode)))
    api, _ = client(service)
    with api:
        response = api.post("/api/v1/query", json={"question": "What is attention?", "mode": mode})
    assert response.status_code == 200
    body = response.json()
    assert body["retrieval_mode"] == mode
    assert body["outcome"] == "validated_answer"
    assert body["token_usage"]["total_tokens"] == 120
    assert service.calls == [("What is attention?", mode)]


def test_default_mode_is_quality():
    api, service = client()
    with api:
        assert api.post("/api/v1/query", json={"question": "Question?"}).status_code == 200
    assert service.calls == [("Question?", "quality")]


@pytest.mark.parametrize("payload", [
    {}, {"question": ""}, {"question": "   "}, {"question": "Q?", "mode": "auto"},
    {"question": "Q?", "extra": True}, {"question": "x" * 2001},
])
def test_request_validation(payload):
    api, service = client()
    with api:
        response = api.post("/api/v1/query", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert not service.calls


def test_citation_and_evidence_serialization():
    api, _ = client()
    with api:
        body = api.post("/api/v1/query", json={"question": "Q?"}).json()
    expected = {
        "source_id": "S1", "chunk_id": "chunk-1", "document_id": "attention",
        "source_filename": "Attention.pdf", "page_number": 5,
        "retrieval_rank": 1, "retrieval_mode": "quality",
    }
    assert body["citations"] == [expected]
    assert body["evidence"] == [expected]


def test_partial_answer_and_appropriate_abstention_are_http_successes():
    partial = result(
        FinalOutcomeStatus.VALIDATED_ABSTENTION,
        answer="Supported portion only.", insufficient=True, citations=[citation()],
    )
    api, _ = client(FakeService(partial))
    with api:
        response = api.post("/api/v1/query", json={"question": "Q?"})
    assert response.status_code == 200
    assert response.json()["insufficient_evidence"] is True

    abstention = result(
        FinalOutcomeStatus.VALIDATED_ABSTENTION,
        answer="", insufficient=True, citations=[],
    )
    api, _ = client(FakeService(abstention))
    with api:
        response = api.post("/api/v1/query", json={"question": "Q?"})
    assert response.status_code == 200
    assert response.json()["outcome"] == "validated_abstention"


@pytest.mark.parametrize("category,status_code,code", [
    ("rate_limit", 429, "provider_rate_limited"),
    ("timeout", 504, "provider_timeout"),
    ("service_unavailable", 503, "provider_unavailable"),
    ("invalid_provider_response", 502, "invalid_upstream_response"),
])
def test_provider_failures_map_to_safe_http_errors(category, status_code, code):
    failed = result(FinalOutcomeStatus.OPERATIONAL_FAILURE, diagnostics=[category], citations=[])
    api, _ = client(FakeService(failed))
    with api:
        response = api.post("/api/v1/query", json={"question": "Q?"})
    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code


def test_validation_and_pipeline_failures_are_distinct():
    invalid = result(FinalOutcomeStatus.CITATION_FAILURE, citations=[])
    api, _ = client(FakeService(invalid))
    with api:
        response = api.post("/api/v1/query", json={"question": "Q?"})
    assert (response.status_code, response.json()["error"]["code"]) == (502, "citation_failure")

    broken = result(failure=SimpleNamespace(stage="retrieval"))
    api, _ = client(FakeService(broken))
    with api:
        response = api.post("/api/v1/query", json={"question": "Q?"})
    assert (response.status_code, response.json()["error"]["code"]) == (500, "pipeline_failure")


def test_unexpected_exception_redacts_secret():
    secret = "private-api-key-value"
    api, _ = client(FakeService(error=RuntimeError(secret)))
    with api:
        response = api.post("/api/v1/query", json={"question": "Q?"})
    assert response.status_code == 500
    assert secret not in response.text


def test_lifespan_builds_one_reused_service_and_releases_it():
    calls = []
    service = FakeService()

    def factory(_):
        calls.append(service)
        return service

    api, _ = client(factory=factory)
    with api:
        api.post("/api/v1/query", json={"question": "A?"})
        api.post("/api/v1/query", json={"question": "B?"})
        assert api.app.state.rag_executor.service is service
    assert calls == [service]
    assert len(service.calls) == 2
    assert api.app.state.rag_executor is None


def test_concurrent_requests_are_serialized_for_shared_pipeline():
    service = FakeService(delay=0.05)
    api, _ = client(service)
    with api:
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(
                lambda question: api.post("/api/v1/query", json={"question": question}),
                ["A?", "B?"],
            ))
    assert [response.status_code for response in responses] == [200, 200]
    assert service.max_active == 1


def test_openapi_and_swagger_are_available_without_pipeline_calls():
    api, service = client()
    with api:
        schema = api.get("/openapi.json")
        docs = api.get("/docs")
    assert schema.status_code == docs.status_code == 200
    assert "/api/v1/query" in schema.json()["paths"]
    assert not service.calls
