from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import httpx

from .config import FrontendConfig


@dataclass(eq=False)
class FrontendAPIError(Exception):
    code: str
    safe_message: str
    status_code: int | None = None

    def __str__(self) -> str:
        return self.safe_message


class APIClient:
    def __init__(self, config: FrontendConfig, *, transport: httpx.BaseTransport | None = None):
        self.config = config
        timeout = httpx.Timeout(
            connect=config.connect_timeout_seconds,
            read=config.read_timeout_seconds,
            write=10.0,
            pool=config.connect_timeout_seconds,
        )
        self._client = httpx.Client(
            base_url=config.api_base_url,
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
        )

    def __enter__(self) -> "APIClient":
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        self._client.close()

    def health(self) -> dict:
        value = self._request("GET", "/health")
        if value.get("status") != "ok":
            raise FrontendAPIError("invalid_backend_response", "The backend returned an invalid health response.")
        return value

    def ready(self) -> dict:
        value = self._request("GET", "/ready")
        if value.get("ready") is not True or value.get("local_pipeline_initialized") is not True:
            raise FrontendAPIError("service_not_ready", "The local RAG service is not ready.", 503)
        if value.get("vector_store_backend") not in {"sqlite", "qdrant"}:
            raise FrontendAPIError("invalid_backend_response", "The backend returned invalid readiness metadata.")
        return value

    def info(self) -> dict:
        value = self._request("GET", "/api/v1/info")
        required = ("name", "api_version", "model", "vector_store_backend", "supported_retrieval_modes")
        if any(key not in value for key in required):
            raise FrontendAPIError("invalid_backend_response", "The backend returned invalid system information.")
        return value

    def query(self, question: str, mode: str = "quality") -> dict:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        if mode not in {"quality", "fast"}:
            raise ValueError("mode must be quality or fast")
        value = self._request(
            "POST", "/api/v1/query",
            json={"question": question.strip(), "mode": mode},
        )
        required = (
            "answer", "outcome", "reason_code", "insufficient_evidence",
            "citations", "evidence", "retrieval_mode", "end_to_end_latency_ms",
            "token_usage", "generation_attempted", "abstention_origin",
        )
        if any(key not in value for key in required):
            raise FrontendAPIError("invalid_backend_response", "The backend returned an invalid query response.")
        if value["outcome"] not in {"validated_answer", "validated_abstention"}:
            raise FrontendAPIError("invalid_backend_response", "The backend returned an unsupported query outcome.")
        if not isinstance(value["citations"], list) or not isinstance(value["evidence"], list):
            raise FrontendAPIError("invalid_backend_response", "The backend returned invalid evidence metadata.")
        if not isinstance(value["token_usage"], Mapping):
            raise FrontendAPIError("invalid_backend_response", "The backend returned invalid usage metadata.")
        return value

    def _request(self, method: str, path: str, **kwargs) -> dict[str, Any]:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise FrontendAPIError("backend_timeout", "The backend request timed out.") from exc
        except httpx.RequestError as exc:
            raise FrontendAPIError("backend_unavailable", "The backend is unavailable.") from exc
        try:
            value = response.json()
        except ValueError as exc:
            raise FrontendAPIError(
                "invalid_backend_response", "The backend returned a non-JSON response.", response.status_code,
            ) from exc
        if not isinstance(value, dict):
            raise FrontendAPIError(
                "invalid_backend_response", "The backend returned an invalid response.", response.status_code,
            )
        if response.is_error:
            detail = value.get("error") if isinstance(value.get("error"), dict) else {}
            code = detail.get("code") if isinstance(detail.get("code"), str) else "backend_error"
            message = _safe_error_message(code, response.status_code)
            raise FrontendAPIError(code, message, response.status_code)
        return value


def _safe_error_message(code: str, status_code: int) -> str:
    messages = {
        "invalid_request": "The question or retrieval mode is invalid.",
        "service_not_ready": "The local RAG service is not ready.",
        "provider_rate_limited": "The generation provider rate limit was reached. Try again later.",
        "provider_timeout": "The generation provider timed out.",
        "provider_unavailable": "The generation provider is unavailable.",
        "invalid_upstream_response": "The generation provider returned an unusable response.",
        "response_validation_failure": "The generated response failed structural validation.",
        "citation_failure": "The generated response failed citation validation.",
        "pipeline_failure": "The RAG pipeline failed before producing a response.",
        "operational_failure": "The RAG operation failed.",
    }
    return messages.get(code, f"The backend request failed with HTTP {status_code}.")
