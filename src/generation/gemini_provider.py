from __future__ import annotations

import json
import socket
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from typing import Any

from .config import APPROVED_MODEL, GenerationConfig
from .exceptions import (
    AuthenticationError, EmptyResponseError, GenerationError,
    InterruptedStreamError, InvalidProviderResponseError, InvalidRequestError,
    ModelUnavailableError, NetworkError, PermissionDeniedError, RateLimitError,
    RequestTimeoutError, SafetyBlockedError, ServiceUnavailableError,
    TruncatedResponseError, UnknownRequestOutcomeError, UnsupportedCapabilityError,
)
from .types import (
    GenerationCapabilities, GenerationChunk, GenerationRequest, GenerationResponse,
    ThinkingLevel, TokenUsage,
)


API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
SAFE_SCHEMA_KEYS = {
    "type", "properties", "required", "items", "enum", "description",
    "nullable", "additionalProperties", "minItems", "maxItems", "minimum", "maximum",
}


class GeminiProvider:
    def __init__(self, config: GenerationConfig, *, transport=None, clock=None) -> None:
        if config.model != APPROVED_MODEL:
            raise UnsupportedCapabilityError(f"Gemini model is not validated: {config.model!r}")
        self._config = config
        self._transport = transport or urllib.request.urlopen
        self._clock = clock or time.perf_counter

    @property
    def provider_id(self) -> str:
        return "gemini"

    @property
    def model_id(self) -> str:
        return self._config.model

    @property
    def capabilities(self) -> GenerationCapabilities:
        return GenerationCapabilities(
            text=True, streaming=True, structured_output=True, system_instructions=True,
            thinking_levels=(ThinkingLevel.MINIMAL, ThinkingLevel.LOW, ThinkingLevel.MEDIUM, ThinkingLevel.HIGH),
        )

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        payload = self._translate_request(request)
        started = self._clock()
        response = self._dispatch("generateContent", payload, self._timeout(request))
        raw = response.read()
        if not raw:
            raise EmptyResponseError("Gemini returned an empty response")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidProviderResponseError("Gemini returned malformed JSON") from exc
        latency_ms = round((self._clock() - started) * 1000, 3)
        return self._translate_response(body, request, latency_ms, self._safe_request_id(response.headers))

    def stream(self, request: GenerationRequest) -> Iterator[GenerationChunk]:
        payload = self._translate_request(request)
        started = self._clock()
        response = self._dispatch("streamGenerateContent?alt=sse", payload, self._timeout(request))
        first_event_ms: float | None = None
        first_text_ms: float | None = None
        terminal_finish: str | None = None
        terminal_usage = TokenUsage()
        emitted_text = False
        provider_request_id = self._safe_request_id(response.headers)
        try:
            for data in self._iter_sse_data(response):
                if first_event_ms is None:
                    first_event_ms = round((self._clock() - started) * 1000, 3)
                if data == "[DONE]":
                    continue
                try:
                    body = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise InvalidProviderResponseError("Gemini stream contained malformed JSON") from exc
                self._raise_if_blocked(body)
                candidates = body.get("candidates") or []
                text = ""
                finish = None
                if candidates:
                    candidate = candidates[0]
                    finish = candidate.get("finishReason")
                    text = self._answer_text(candidate)
                usage = self._usage(body.get("usageMetadata"))
                if finish:
                    terminal_finish = finish
                    terminal_usage = usage
                if text:
                    emitted_text = True
                    if first_text_ms is None:
                        first_text_ms = round((self._clock() - started) * 1000, 3)
                    yield GenerationChunk(
                        text=text, provider=self.provider_id, model=self.model_id,
                        usage=usage, request_id=provider_request_id,
                        elapsed_ms=round((self._clock() - started) * 1000, 3),
                        first_network_event_ms=first_event_ms,
                        first_answer_text_ms=first_text_ms,
                    )
        except GenerationError:
            raise
        except (TimeoutError, socket.timeout) as exc:
            raise RequestTimeoutError("Gemini stream timed out", retryable=True) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise NetworkError("Gemini stream transport failed", retryable=True) from exc
        except Exception as exc:
            raise UnknownRequestOutcomeError("Gemini stream ended with an unknown outcome") from exc
        if terminal_finish is None:
            raise InterruptedStreamError(
                "Gemini stream ended without terminal completion evidence", retryable=False,
                request_id=provider_request_id,
            )
        self._raise_for_finish(terminal_finish, provider_request_id)
        if not emitted_text:
            raise EmptyResponseError("Gemini stream completed without answer text", request_id=provider_request_id)
        yield GenerationChunk(
            text="", provider=self.provider_id, model=self.model_id,
            finish_reason=terminal_finish, usage=terminal_usage,
            request_id=provider_request_id,
            elapsed_ms=round((self._clock() - started) * 1000, 3),
            first_network_event_ms=first_event_ms, first_answer_text_ms=first_text_ms,
            is_final=True,
        )

    def _translate_request(self, request: GenerationRequest) -> dict[str, Any]:
        if request.temperature is not None:
            raise UnsupportedCapabilityError(
                "temperature is unsupported for the validated Gemini 3.6 model configuration"
            )
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": request.prompt}]}]
        }
        if request.system_instruction is not None:
            payload["systemInstruction"] = {"parts": [{"text": request.system_instruction}]}
        generation: dict[str, Any] = {}
        if request.max_output_tokens is not None:
            if request.max_output_tokens > 65536:
                raise InvalidRequestError("max_output_tokens exceeds gemini-3.6-flash limit")
            generation["maxOutputTokens"] = request.max_output_tokens
        if request.thinking_level is not None:
            generation["thinkingConfig"] = {"thinkingLevel": request.thinking_level.value}
        if request.response_schema is not None:
            schema = self._validate_schema(dict(request.response_schema))
            generation["responseMimeType"] = "application/json"
            generation["responseJsonSchema"] = schema
        if generation:
            payload["generationConfig"] = generation
        return payload

    def _validate_schema(self, schema: Any, path: str = "$") -> Any:
        if isinstance(schema, Mapping):
            unsupported = set(schema) - SAFE_SCHEMA_KEYS
            if unsupported:
                raise UnsupportedCapabilityError(
                    f"unsupported JSON Schema keyword at {path}: {sorted(unsupported)[0]}"
                )
            result = {}
            for key, value in schema.items():
                if key == "properties":
                    if not isinstance(value, Mapping):
                        raise UnsupportedCapabilityError(f"properties must be an object at {path}")
                    result[key] = {
                        str(name): self._validate_schema(child, f"{path}.properties.{name}")
                        for name, child in value.items()
                    }
                else:
                    result[key] = self._validate_schema(value, f"{path}.{key}")
            return result
        if isinstance(schema, list):
            return [self._validate_schema(item, f"{path}[]") for item in schema]
        if schema is None or isinstance(schema, (str, int, float, bool)):
            return schema
        raise UnsupportedCapabilityError(f"unsupported JSON Schema value at {path}")

    def _dispatch(self, method: str, payload: dict[str, Any], timeout: float):
        url = f"{API_ROOT}/{self.model_id}:{method}"
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"x-goog-api-key": self._config.api_key, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            return self._transport(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            raise self._translate_http_error(exc) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise RequestTimeoutError("Gemini request timed out", retryable=True) from exc
        except socket.gaierror as exc:
            raise NetworkError("Gemini DNS resolution failed", retryable=True) from exc
        except ssl.SSLError as exc:
            raise NetworkError("Gemini TLS connection failed", retryable=False) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise RequestTimeoutError("Gemini request timed out", retryable=True) from exc
            raise NetworkError("Gemini network request failed", retryable=True) from exc
        except GenerationError:
            raise
        except Exception as exc:
            raise UnknownRequestOutcomeError("Gemini request outcome is unknown") from exc

    def _translate_http_error(self, exc: urllib.error.HTTPError) -> GenerationError:
        try:
            error = json.loads(exc.read().decode("utf-8")).get("error", {})
        except Exception:
            error = {}
        code = error.get("status")
        retry_after = self._retry_after(exc.headers)
        request_id = self._safe_request_id(exc.headers)
        kwargs = dict(http_status=exc.code, provider_code=code, retry_after_seconds=retry_after, request_id=request_id)
        if exc.code == 400: return InvalidRequestError("Gemini rejected the request", **kwargs)
        if exc.code == 401: return AuthenticationError("Gemini authentication failed", **kwargs)
        if exc.code == 403: return PermissionDeniedError("Gemini permission denied", **kwargs)
        if exc.code == 404: return ModelUnavailableError("Gemini model is unavailable", **kwargs)
        if exc.code == 429: return RateLimitError("Gemini rate limit exceeded", retryable=True, **kwargs)
        if exc.code in {500, 502, 503, 504}:
            return ServiceUnavailableError("Gemini service is unavailable", retryable=True, **kwargs)
        return GenerationError("Gemini HTTP request failed", retryable=500 <= exc.code < 600, **kwargs)

    def _translate_response(
        self, body: dict[str, Any], request: GenerationRequest, latency_ms: float,
        header_request_id: str | None,
    ) -> GenerationResponse:
        self._raise_if_blocked(body)
        candidates = body.get("candidates") or []
        if not candidates:
            raise InvalidProviderResponseError("Gemini response has no candidates")
        candidate = candidates[0]
        finish = candidate.get("finishReason")
        self._raise_for_finish(finish, header_request_id)
        text = self._answer_text(candidate)
        if not text:
            raise EmptyResponseError("Gemini response contains no answer text", request_id=header_request_id)
        structured = None
        if request.response_schema is not None:
            try:
                structured = json.loads(text)
            except json.JSONDecodeError as exc:
                raise InvalidProviderResponseError("Gemini structured response is malformed JSON") from exc
        return GenerationResponse(
            text=text, provider=self.provider_id, model=body.get("modelVersion") or self.model_id,
            finish_reason=finish, usage=self._usage(body.get("usageMetadata")),
            request_id=body.get("responseId") or header_request_id,
            latency_ms=latency_ms, structured_output=structured,
            provider_metadata={"service_tier": (body.get("usageMetadata") or {}).get("serviceTier")},
        )

    @staticmethod
    def _answer_text(candidate: Mapping[str, Any]) -> str:
        parts = candidate.get("content", {}).get("parts", [])
        return "".join(part.get("text", "") for part in parts if not part.get("thought"))

    @staticmethod
    def _usage(value: Mapping[str, Any] | None) -> TokenUsage:
        value = value or {}
        return TokenUsage(
            input_tokens=value.get("promptTokenCount"),
            output_tokens=value.get("candidatesTokenCount"),
            thinking_tokens=value.get("thoughtsTokenCount"),
            total_tokens=value.get("totalTokenCount"),
        )

    @staticmethod
    def _raise_if_blocked(body: Mapping[str, Any]) -> None:
        block = (body.get("promptFeedback") or {}).get("blockReason")
        if block:
            raise SafetyBlockedError("Gemini blocked the request for safety", provider_code=block)

    @staticmethod
    def _raise_for_finish(finish: str | None, request_id: str | None) -> None:
        if finish is None:
            raise InvalidProviderResponseError(
                "Gemini response is missing terminal finish evidence", request_id=request_id
            )
        if finish == "SAFETY":
            raise SafetyBlockedError("Gemini blocked the response for safety", provider_code=finish, request_id=request_id)
        if finish == "MAX_TOKENS":
            raise TruncatedResponseError("Gemini response was truncated", provider_code=finish, request_id=request_id)
        if finish not in {"STOP"}:
            raise InvalidProviderResponseError("Gemini returned an unsuccessful finish reason", provider_code=finish, request_id=request_id)

    @staticmethod
    def _iter_sse_data(response) -> Iterator[str]:
        buffer = ""
        for raw in response:
            buffer += raw.decode("utf-8", "replace")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.rstrip("\r")
                if line.startswith("data:"):
                    yield line[5:].strip()
        if buffer.strip().startswith("data:"):
            yield buffer.strip()[5:].strip()

    def _timeout(self, request: GenerationRequest) -> float:
        return float(request.timeout_seconds or self._config.default_timeout_seconds)

    @staticmethod
    def _safe_request_id(headers: Any) -> str | None:
        values = {str(k).lower(): str(v) for k, v in dict(headers or {}).items()}
        return values.get("x-request-id") or values.get("x-goog-request-id")

    @staticmethod
    def _retry_after(headers: Any) -> float | None:
        values = {str(k).lower(): str(v) for k, v in dict(headers or {}).items()}
        raw = values.get("retry-after")
        try:
            return float(raw) if raw is not None else None
        except ValueError:
            return None
