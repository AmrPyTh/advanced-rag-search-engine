from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContextConfig:
    """Explicit, evaluation-time context limits; no values are production-frozen."""

    max_evidence_items: int
    context_token_budget: int
    model_input_token_limit: int | None = None
    application_input_token_budget: int | None = None
    reserved_prompt_instruction_tokens: int = 0
    reserved_question_tokens: int = 0
    output_token_allowance: int | None = None

    def __post_init__(self) -> None:
        positive = ("max_evidence_items", "context_token_budget")
        for name in positive:
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        optional_positive = (
            "model_input_token_limit", "application_input_token_budget",
            "output_token_allowance",
        )
        for name in optional_positive:
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer when set")
        for name in ("reserved_prompt_instruction_tokens", "reserved_question_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if (
            self.application_input_token_budget is not None
            and self.model_input_token_limit is not None
            and self.application_input_token_budget > self.model_input_token_limit
        ):
            raise ValueError("application input budget cannot exceed model input limit")
        if self.application_input_token_budget is not None:
            reserved = self.reserved_prompt_instruction_tokens + self.reserved_question_tokens
            if self.context_token_budget + reserved > self.application_input_token_budget:
                raise ValueError("context and reserved input budgets exceed application input budget")
