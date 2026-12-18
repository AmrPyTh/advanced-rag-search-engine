from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class ThinkingLevel(str, Enum):
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

    @classmethod
    def parse(cls, value: "ThinkingLevel | str | None") -> "ThinkingLevel | None":
        if value is None or isinstance(value, cls):
            return value
        try:
            return cls(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unsupported thinking level: {value!r}") from exc


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    system_instruction: str | None = None
    response_schema: Mapping[str, Any] | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    thinking_level: ThinkingLevel | str | None = None
    timeout_seconds: float | None = None
    request_id: str | None = None
    extensions: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if self.system_instruction is not None and (
            not isinstance(self.system_instruction, str) or not self.system_instruction.strip()
        ):
            raise ValueError("system_instruction must be a non-empty string when set")
        if self.max_output_tokens is not None and (
            type(self.max_output_tokens) is not int or self.max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer when set")
        if self.temperature is not None and (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not 0 <= self.temperature <= 1
        ):
            raise ValueError("temperature must be between 0 and 1 when set")
        if self.timeout_seconds is not None and (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive when set")
        if self.request_id is not None and (
            not isinstance(self.request_id, str) or not self.request_id.strip()
        ):
            raise ValueError("request_id must be a non-empty string when set")
        if self.response_schema is not None and not isinstance(self.response_schema, Mapping):
            raise ValueError("response_schema must be a mapping when set")
        object.__setattr__(self, "thinking_level", ThinkingLevel.parse(self.thinking_level))
        if self.extensions:
            raise ValueError("provider extensions are not supported in Phase D.2")


@dataclass(frozen=True)
class GenerationResponse:
    text: str
    provider: str
    model: str
    finish_reason: str | None
    usage: TokenUsage
    request_id: str | None
    latency_ms: float
    structured_output: Any | None = None
    provider_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationChunk:
    text: str
    provider: str
    model: str
    finish_reason: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    request_id: str | None = None
    elapsed_ms: float | None = None
    first_network_event_ms: float | None = None
    first_answer_text_ms: float | None = None
    is_final: bool = False


@dataclass(frozen=True)
class GenerationCapabilities:
    text: bool
    streaming: bool
    structured_output: bool
    system_instructions: bool
    thinking_levels: tuple[ThinkingLevel, ...]
