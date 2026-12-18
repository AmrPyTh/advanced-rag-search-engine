from __future__ import annotations

import io
import json
import socket
import urllib.error

import pytest

from src.generation.config import GenerationConfig
from src.generation.exceptions import (
    AuthenticationError, ConfigurationError, EmptyResponseError, InterruptedStreamError,
    InvalidProviderResponseError, InvalidRequestError, MissingCredentialError,
    ModelUnavailableError, NetworkError, PermissionDeniedError, RateLimitError,
    RequestTimeoutError, SafetyBlockedError, ServiceUnavailableError,
    TruncatedResponseError, UnknownRequestOutcomeError, UnsupportedCapabilityError,
)
from src.generation.factory import create_generation_provider
from src.generation.gemini_provider import GeminiProvider
from src.generation.provider import LLMProvider
from src.generation.types import GenerationRequest, ThinkingLevel


KEY = "synthetic-test-key-never-live"


class Response:
    def __init__(self, body=b"", *, status=200, headers=None, lines=None):
        self.body = body
        self.status = status
        self.headers = headers or {}
        self.lines = lines

    def read(self): return self.body
    def __iter__(self): return iter(self.lines or [])


def success_body(text="ok", *, finish="STOP", usage=True, parts=None):
    result = {
        "candidates": [{"content": {"parts": parts or [{"text": text}]}, "finishReason": finish}],
        "modelVersion": "gemini-3.6-flash", "responseId": "response-1",
    }
    if usage:
        result["usageMetadata"] = {
            "promptTokenCount": 3, "candidatesTokenCount": 2,
            "thoughtsTokenCount": 4, "totalTokenCount": 9, "serviceTier": "standard",
        }
    return result


def transport_for(body, *, headers=None):
    payload = json.dumps(body).encode()
    return lambda request, timeout: Response(payload, headers=headers)


def provider(transport, clock=None):
    return GeminiProvider(GenerationConfig(api_key=KEY), transport=transport, clock=clock)


def http_error(status, provider_code="ERROR", headers=None):
    def raise_error(request, timeout):
        body = json.dumps({"error": {"status": provider_code, "message": "secret details"}}).encode()
        raise urllib.error.HTTPError(request.full_url, status, "failed", headers or {}, io.BytesIO(body))
    return raise_error


def request(**kwargs):
    return GenerationRequest(prompt="synthetic prompt", **kwargs)


def test_valid_config_defaults():
    config = GenerationConfig(api_key=KEY)
    assert config.provider == "gemini" and config.model == "gemini-3.6-flash"


def test_config_from_environment():
    config = GenerationConfig.from_environment({"GEMINI_API_KEY": KEY})
    assert config.model == "gemini-3.6-flash"


def test_missing_credential():
    with pytest.raises(MissingCredentialError): GenerationConfig(api_key="")


@pytest.mark.parametrize("provider_id", ["openai", "", "GEMINI"])
def test_unknown_provider(provider_id):
    with pytest.raises(ConfigurationError): GenerationConfig(provider=provider_id, api_key=KEY)


def test_unsupported_model():
    with pytest.raises(ConfigurationError): GenerationConfig(model="gemini-latest", api_key=KEY)


def test_invalid_default_timeout_type():
    with pytest.raises(ConfigurationError): GenerationConfig(api_key=KEY, default_timeout_seconds="late")


def test_credential_redacted():
    assert KEY not in repr(GenerationConfig(api_key=KEY))


@pytest.mark.parametrize("kwargs", [
    {"prompt": ""}, {"prompt": "x", "max_output_tokens": 0},
    {"prompt": "x", "temperature": 2}, {"prompt": "x", "timeout_seconds": 0},
])
def test_invalid_generation_parameters(kwargs):
    with pytest.raises(ValueError): GenerationRequest(**kwargs)


def test_basic_request_translation():
    captured = {}
    def transport(req, timeout):
        captured.update(json.loads(req.data)); captured["timeout"] = timeout
        return Response(json.dumps(success_body()).encode())
    provider(transport).generate(request(max_output_tokens=64, thinking_level="low", timeout_seconds=12))
    assert captured["generationConfig"] == {"maxOutputTokens": 64, "thinkingConfig": {"thinkingLevel": "low"}}
    assert captured["timeout"] == 12


def test_system_instruction_translation():
    captured = {}
    def transport(req, timeout):
        captured.update(json.loads(req.data)); return Response(json.dumps(success_body()).encode())
    provider(transport).generate(request(system_instruction="be concise"))
    assert captured["systemInstruction"]["parts"][0]["text"] == "be concise"


def test_optional_parameters_omitted():
    captured = {}
    def transport(req, timeout):
        captured.update(json.loads(req.data)); return Response(json.dumps(success_body()).encode())
    provider(transport).generate(request())
    assert "generationConfig" not in captured


def test_structured_schema_translation_and_parse():
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    captured = {}
    def transport(req, timeout):
        captured.update(json.loads(req.data)); return Response(json.dumps(success_body('{"ok":true}')).encode())
    response = provider(transport).generate(request(response_schema=schema))
    assert captured["generationConfig"]["responseJsonSchema"] == schema
    assert response.structured_output == {"ok": True}


@pytest.mark.parametrize("level", list(ThinkingLevel))
def test_supported_thinking_levels(level):
    captured = {}
    def transport(req, timeout):
        captured.update(json.loads(req.data)); return Response(json.dumps(success_body()).encode())
    provider(transport).generate(request(thinking_level=level))
    assert captured["generationConfig"]["thinkingConfig"]["thinkingLevel"] == level.value


def test_unsupported_temperature_rejected():
    with pytest.raises(UnsupportedCapabilityError):
        provider(transport_for(success_body())).generate(request(temperature=0.2))


def test_unsupported_schema_keyword_rejected():
    with pytest.raises(UnsupportedCapabilityError):
        provider(transport_for(success_body())).generate(request(response_schema={"oneOf": []}))


def test_excessive_output_limit_rejected():
    with pytest.raises(InvalidRequestError):
        provider(transport_for(success_body())).generate(request(max_output_tokens=65537))


def test_successful_text_response():
    response = provider(transport_for(success_body("hello"))).generate(request())
    assert response.text == "hello" and response.finish_reason == "STOP"


def test_multiple_text_parts_and_thinking_exclusion():
    parts = [{"text": "hidden", "thought": True}, {"text": "one"}, {"text": "two"}]
    response = provider(transport_for(success_body(parts=parts))).generate(request())
    assert response.text == "onetwo"


def test_usage_metadata():
    usage = provider(transport_for(success_body())).generate(request()).usage
    assert (usage.input_tokens, usage.output_tokens, usage.thinking_tokens, usage.total_tokens) == (3, 2, 4, 9)


def test_missing_usage_is_none():
    usage = provider(transport_for(success_body(usage=False))).generate(request()).usage
    assert usage.input_tokens is None and usage.total_tokens is None


def test_empty_response_body():
    with pytest.raises(EmptyResponseError): provider(lambda *_a, **_k: Response(b"")).generate(request())


def test_malformed_response():
    with pytest.raises(InvalidProviderResponseError): provider(lambda *_a, **_k: Response(b"bad")).generate(request())


def test_missing_finish_reason():
    body = success_body()
    del body["candidates"][0]["finishReason"]
    with pytest.raises(InvalidProviderResponseError): provider(transport_for(body)).generate(request())


def test_safety_blocked_prompt():
    with pytest.raises(SafetyBlockedError):
        provider(transport_for({"promptFeedback": {"blockReason": "SAFETY"}})).generate(request())


def test_safety_blocked_finish():
    with pytest.raises(SafetyBlockedError): provider(transport_for(success_body(finish="SAFETY"))).generate(request())


def test_truncated_finish():
    with pytest.raises(TruncatedResponseError): provider(transport_for(success_body(finish="MAX_TOKENS"))).generate(request())


@pytest.mark.parametrize("status,error_type", [
    (400, InvalidRequestError), (401, AuthenticationError), (403, PermissionDeniedError),
    (404, ModelUnavailableError), (429, RateLimitError), (500, ServiceUnavailableError),
    (503, ServiceUnavailableError),
])
def test_http_error_mapping(status, error_type):
    with pytest.raises(error_type): provider(http_error(status)).generate(request())


def test_retry_after_and_request_id():
    with pytest.raises(RateLimitError) as caught:
        provider(http_error(429, "RESOURCE_EXHAUSTED", {"Retry-After": "3", "x-goog-request-id": "r1"})).generate(request())
    assert caught.value.retry_after_seconds == 3 and caught.value.request_id == "r1"


def test_network_failure():
    with pytest.raises(NetworkError):
        provider(lambda *_a, **_k: (_ for _ in ()).throw(urllib.error.URLError("offline"))).generate(request())


def test_timeout():
    with pytest.raises(RequestTimeoutError):
        provider(lambda *_a, **_k: (_ for _ in ()).throw(socket.timeout("late"))).generate(request())


def test_unknown_outcome():
    with pytest.raises(UnknownRequestOutcomeError):
        provider(lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("unknown"))).generate(request())


def sse_lines(*bodies, done=False):
    lines = [f"data: {json.dumps(body)}\n".encode() for body in bodies]
    if done: lines.append(b"data: [DONE]\n")
    return lines


def test_complete_sse_without_done_and_multiple_text_events():
    first = {"candidates": [{"content": {"parts": [{"text": "a"}]}}]}
    final = success_body("b")
    chunks = list(provider(lambda *_a, **_k: Response(lines=sse_lines(first, final))).stream(request()))
    assert "".join(c.text for c in chunks) == "ab"
    assert chunks[-1].is_final and chunks[-1].finish_reason == "STOP"


def test_stream_usage_and_thinking_exclusion():
    final = success_body(parts=[{"text": "secret", "thought": True}, {"text": "answer"}])
    chunks = list(provider(lambda *_a, **_k: Response(lines=sse_lines(final))).stream(request()))
    assert chunks[0].text == "answer" and chunks[-1].usage.total_tokens == 9


def test_malformed_sse():
    with pytest.raises(InvalidProviderResponseError):
        list(provider(lambda *_a, **_k: Response(lines=[b"data: bad\n"])).stream(request()))


def test_interrupted_stream_missing_completion():
    partial = {"candidates": [{"content": {"parts": [{"text": "partial"}]}}]}
    iterator = provider(lambda *_a, **_k: Response(lines=sse_lines(partial))).stream(request())
    assert next(iterator).text == "partial"
    with pytest.raises(InterruptedStreamError): next(iterator)


def test_partial_network_reads():
    final = json.dumps(success_body("ok"))
    lines = [b"data: " + final[:10].encode(), final[10:].encode() + b"\n"]
    chunks = list(provider(lambda *_a, **_k: Response(lines=lines)).stream(request()))
    assert chunks[0].text == "ok"


def test_no_automatic_retry_default():
    calls = {"count": 0}
    def transport(req, timeout):
        calls["count"] += 1
        return http_error(503)(req, timeout)
    with pytest.raises(ServiceUnavailableError): provider(transport).generate(request())
    assert calls["count"] == 1


def test_no_stream_restart_after_partial_failure():
    calls = {"count": 0}
    def transport(req, timeout):
        calls["count"] += 1
        return Response(lines=sse_lines({"candidates": [{"content": {"parts": [{"text": "part"}]}}]}))
    iterator = provider(transport).stream(request())
    next(iterator)
    with pytest.raises(InterruptedStreamError): next(iterator)
    assert calls["count"] == 1


def test_factory_protocol_and_injection_without_network():
    calls = {"count": 0}
    def transport(req, timeout): calls["count"] += 1
    instance = create_generation_provider(GenerationConfig(api_key=KEY), transport=transport)
    assert isinstance(instance, LLMProvider) and calls["count"] == 0


def test_no_evaluation_imports():
    from pathlib import Path
    text = "\n".join(path.read_text(encoding="utf-8") for path in Path("src/generation").glob("*.py"))
    assert "evaluation" not in text


def test_no_key_in_exception_message():
    with pytest.raises(AuthenticationError) as caught:
        provider(http_error(401)).generate(request())
    assert KEY not in str(caught.value)
