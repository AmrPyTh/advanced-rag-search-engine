from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from src.ui.api_client import APIClient, FrontendAPIError
from src.ui.components import result_kind
from src.ui.config import FrontendConfig
from src.ui.evaluation import load_evaluation_dashboard
from src.ui.state import accept_submission, clear_query_state


def query_response(*, outcome="validated_answer", answer="Grounded answer.", insufficient=False):
    citation = {
        "source_id": "S1", "chunk_id": "chunk-1", "document_id": "attention",
        "source_filename": "Attention.pdf", "page_number": 5,
        "retrieval_rank": 1, "retrieval_mode": "quality",
    }
    return {
        "answer": answer,
        "outcome": outcome,
        "reason_code": "STRUCTURALLY_VALIDATED",
        "insufficient_evidence": insufficient,
        "citations": [] if outcome == "validated_abstention" and not answer else [citation],
        "evidence": [] if outcome == "validated_abstention" and not answer else [citation],
        "retrieval_mode": "quality",
        "end_to_end_latency_ms": 1234.5,
        "token_usage": {"input_tokens": 100, "output_tokens": 20, "thinking_tokens": None, "total_tokens": 120},
        "generation_attempted": True,
        "abstention_origin": "model" if insufficient else None,
    }


def transport(handler):
    return httpx.MockTransport(handler)


def test_frontend_config_defaults_and_safe_environment():
    assert FrontendConfig.from_environment({}).api_base_url == "http://127.0.0.1:8000"
    config = FrontendConfig.from_environment({
        "RAG_API_BASE_URL": "http://localhost:9000/",
        "RAG_UI_CONNECT_TIMEOUT_SECONDS": "2",
        "RAG_UI_READ_TIMEOUT_SECONDS": "30",
    })
    assert config.api_base_url == "http://localhost:9000"
    assert config.read_timeout_seconds == 30
    with pytest.raises(ValueError, match="credentials"):
        FrontendConfig(api_base_url="http://user:secret@localhost:8000")


@pytest.mark.parametrize("mode", ["quality", "fast"])
def test_api_client_constructs_query_and_mode(mode):
    captured = {}

    def handler(request):
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=query_response())

    with APIClient(FrontendConfig(), transport=transport(handler)) as client:
        result = client.query("  What is attention?  ", mode)
    assert captured == {
        "method": "POST", "path": "/api/v1/query",
        "body": {"question": "What is attention?", "mode": mode},
    }
    assert result["outcome"] == "validated_answer"


def test_health_readiness_and_info_handling():
    def handler(request):
        payloads = {
            "/health": {"status": "ok"},
            "/ready": {"ready": True, "local_pipeline_initialized": True, "vector_store_backend": "qdrant"},
            "/api/v1/info": {
                "name": "Advanced RAG Search Engine", "api_version": "1.0.0",
                "model": "gemini-3.6-flash", "vector_store_backend": "qdrant",
                "supported_retrieval_modes": ["quality", "fast"],
            },
        }
        return httpx.Response(200, json=payloads[request.url.path])

    with APIClient(FrontendConfig(), transport=transport(handler)) as client:
        assert client.health()["status"] == "ok"
        assert client.ready()["vector_store_backend"] == "qdrant"
        assert client.info()["model"] == "gemini-3.6-flash"


def test_partial_answer_and_abstention_classification():
    partial = query_response(outcome="validated_abstention", answer="Supported portion.", insufficient=True)
    abstention = query_response(outcome="validated_abstention", answer="", insufficient=True)
    assert result_kind(partial) == ("warning", "Partial answer / insufficient evidence")
    assert result_kind(abstention) == ("info", "Validated abstention")


def test_missing_optional_usage_metrics_are_preserved_not_fabricated():
    payload = query_response()
    payload["token_usage"] = {
        "input_tokens": None, "output_tokens": None,
        "thinking_tokens": None, "total_tokens": None,
    }
    with APIClient(
        FrontendConfig(), transport=transport(lambda _: httpx.Response(200, json=payload)),
    ) as client:
        result = client.query("Question?")
    assert all(value is None for value in result["token_usage"].values())


def test_backend_unavailability_and_timeout_are_safe():
    def unavailable(request):
        raise httpx.ConnectError("private host details", request=request)

    with APIClient(FrontendConfig(), transport=transport(unavailable)) as client:
        with pytest.raises(FrontendAPIError) as failure:
            client.health()
    assert failure.value.code == "backend_unavailable"
    assert "private host" not in failure.value.safe_message

    def timeout(request):
        raise httpx.ReadTimeout("secret timeout detail", request=request)

    with APIClient(FrontendConfig(), transport=transport(timeout)) as client:
        with pytest.raises(FrontendAPIError) as failure:
            client.query("Question?")
    assert failure.value.code == "backend_timeout"
    assert "secret" not in failure.value.safe_message


@pytest.mark.parametrize("status,code,expected", [
    (429, "provider_rate_limited", "rate limit"),
    (504, "provider_timeout", "timed out"),
    (503, "provider_unavailable", "unavailable"),
    (502, "invalid_upstream_response", "unusable"),
])
def test_provider_errors_remain_distinct_and_redacted(status, code, expected):
    payload = {"error": {"code": code, "message": "secret upstream details", "retryable": True}}
    with APIClient(
        FrontendConfig(), transport=transport(lambda _: httpx.Response(status, json=payload)),
    ) as client:
        with pytest.raises(FrontendAPIError) as failure:
            client.query("Question?")
    assert failure.value.code == code
    assert expected in failure.value.safe_message
    assert "secret" not in failure.value.safe_message


def test_duplicate_submission_prevention_and_reset():
    state = {}
    assert accept_submission(state, "Question?", "quality", False) is False
    assert accept_submission(state, "Question?", "quality", True) is True
    assert accept_submission(state, "Question?", "quality", True) is False
    assert accept_submission(state, "Question?", "fast", False) is False
    assert accept_submission(state, "Question?", "fast", True) is True
    state.update({"query_result": {}, "query_error": "x", "question_input": "Question?"})
    clear_query_state(state)
    assert state == {}


def test_evaluation_artifact_loading_uses_authoritative_values():
    data = load_evaluation_dashboard()
    assert data["retrieval"]["question_count"] == 25
    assert data["retrieval"]["baseline"]["precision_at_10"] == pytest.approx(0.124)
    assert data["retrieval"]["optimized"]["recall_at_10"] == pytest.approx(0.7213333333333333)
    assert data["answer"]["question_count"] == 10
    assert data["answer"]["unanswerable_count"] == 2
    assert data["answer"]["quality"]["answer_correctness"] == pytest.approx(0.875)
    assert data["answer"]["latency_ms"]["p95"] == pytest.approx(28629.45)


def test_invalid_evaluation_artifact_fails_closed(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete"):
        load_evaluation_dashboard(retrieval_path=bad)


def test_ui_source_has_no_production_imports_or_unsafe_html():
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in Path("src/ui").glob("*.py")
    )
    forbidden = (
        "src.embeddings", "src.retrieval", "src.generation", "src.rag",
        "unsafe_allow_html", "GEMINI_API_KEY", "QDRANT_API_KEY",
    )
    assert all(item not in source for item in forbidden)


class MockBackend:
    def __init__(self):
        self.query_count = 0
        self.last_mode = None


@pytest.fixture
def mock_backend(monkeypatch):
    state = MockBackend()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass

        def _send(self, status, value):
            raw = json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            payloads = {
                "/health": {"status": "ok"},
                "/ready": {
                    "ready": True, "local_pipeline_initialized": True,
                    "vector_store_backend": "qdrant", "qdrant_mode": "local",
                    "external_provider_availability_verified": False,
                },
                "/api/v1/info": {
                    "name": "Advanced RAG Search Engine", "api_version": "1.0.0",
                    "model": "gemini-3.6-flash", "vector_store_backend": "qdrant",
                    "qdrant_mode": "local", "supported_retrieval_modes": ["quality", "fast"],
                },
            }
            self._send(200, payloads[self.path])

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length))
            state.query_count += 1
            state.last_mode = request["mode"]
            if request["question"] == "Please abstain":
                self._send(200, query_response(
                    outcome="validated_abstention", answer="", insufficient=True,
                ))
            elif request["question"] == "Trigger provider error":
                self._send(429, {"error": {
                    "code": "provider_rate_limited", "message": "internal provider detail",
                    "retryable": True,
                }})
            else:
                self._send(200, query_response())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("RAG_API_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_streamlit_app_layout_dashboard_and_explicit_submission(mock_backend):
    script = Path(__file__).resolve().parents[1] / "src/ui/app.py"
    app = AppTest.from_file(script, default_timeout=10).run(timeout=10)
    assert not app.exception
    assert app.title[0].value == "Advanced RAG Search Engine"
    assert {tab.label for tab in app.tabs} == {"Ask a question", "Evaluation dashboard"}
    assert any(metric.label == "Answer correctness" and metric.value == "87.50%" for metric in app.metric)
    assert mock_backend.query_count == 0

    app.selectbox[0].select("fast")
    app.text_area[0].set_value("What is multi-head attention?")
    generate = next(button for button in app.button if button.label == "Generate Answer")
    generate.click()
    app.run(timeout=10)
    assert not app.exception
    assert mock_backend.query_count == 1
    assert mock_backend.last_mode == "fast"
    assert any("Grounded answer." in markdown.value for markdown in app.markdown)
    assert any(expander.label.startswith("Source citations (1)") for expander in app.expander)
    assert any(expander.label.startswith("Retrieved evidence (1)") for expander in app.expander)

    app.run(timeout=10)
    assert mock_backend.query_count == 1

    app.text_area[0].set_value("Please abstain")
    next(button for button in app.button if button.label == "Generate Answer").click()
    app.run(timeout=10)
    assert mock_backend.query_count == 2
    assert any(message.value == "Validated abstention" for message in app.info)

    app.text_area[0].set_value("Trigger provider error")
    next(button for button in app.button if button.label == "Generate Answer").click()
    app.run(timeout=10)
    assert mock_backend.query_count == 3
    assert any("rate limit" in message.value for message in app.error)
    assert all("internal provider detail" not in message.value for message in app.error)
