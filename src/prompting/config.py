from __future__ import annotations

from dataclasses import dataclass

from src.generation.types import ThinkingLevel


TEMPLATE_ID = "grounded_qa"
TEMPLATE_VERSION = "1.0.0"
SCHEMA_ID = "grounded_qa_response"
SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class PromptConfig:
    application_input_token_budget: int
    template_id: str = TEMPLATE_ID
    template_version: str = TEMPLATE_VERSION
    schema_id: str = SCHEMA_ID
    schema_version: str = SCHEMA_VERSION
    model_input_token_limit: int | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    thinking_level: ThinkingLevel | str | None = None
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if type(self.application_input_token_budget) is not int or self.application_input_token_budget <= 0:
            raise ValueError("application_input_token_budget must be a positive integer")
        if self.model_input_token_limit is not None and (
            type(self.model_input_token_limit) is not int or self.model_input_token_limit <= 0
        ):
            raise ValueError("model_input_token_limit must be a positive integer when set")
        if self.model_input_token_limit is not None and self.application_input_token_budget > self.model_input_token_limit:
            raise ValueError("application input budget cannot exceed model input limit")
        if (self.template_id, self.template_version) != (TEMPLATE_ID, TEMPLATE_VERSION):
            raise ValueError("unsupported prompt template identifier or version")
        if (self.schema_id, self.schema_version) != (SCHEMA_ID, SCHEMA_VERSION):
            raise ValueError("unsupported response schema identifier or version")
        if self.max_output_tokens is not None and (type(self.max_output_tokens) is not int or self.max_output_tokens <= 0):
            raise ValueError("max_output_tokens must be a positive integer when set")
        if self.temperature is not None and (
            isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float))
            or not 0 <= self.temperature <= 1
        ):
            raise ValueError("temperature must be between 0 and 1 when set")
        if self.timeout_seconds is not None and (
            isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float))
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive when set")
        object.__setattr__(self, "thinking_level", ThinkingLevel.parse(self.thinking_level))
