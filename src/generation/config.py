from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Mapping

from .exceptions import ConfigurationError, MissingCredentialError


APPROVED_PROVIDER = "gemini"
APPROVED_MODEL = "gemini-3.6-flash"


@dataclass(frozen=True)
class GenerationConfig:
    provider: str = APPROVED_PROVIDER
    model: str = APPROVED_MODEL
    api_key: str = field(default="", repr=False)
    default_timeout_seconds: float = 90.0

    def __post_init__(self) -> None:
        if self.provider != APPROVED_PROVIDER:
            raise ConfigurationError(f"unsupported generation provider: {self.provider!r}")
        if self.model != APPROVED_MODEL:
            raise ConfigurationError(f"unsupported Gemini model: {self.model!r}")
        if not self.api_key:
            raise MissingCredentialError("GEMINI_API_KEY is not configured")
        if (
            isinstance(self.default_timeout_seconds, bool)
            or not isinstance(self.default_timeout_seconds, (int, float))
            or self.default_timeout_seconds <= 0
        ):
            raise ConfigurationError("default_timeout_seconds must be positive")

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> "GenerationConfig":
        values = os.environ if environ is None else environ
        provider = values.get("LLM_PROVIDER", APPROVED_PROVIDER)
        model = values.get("LLM_MODEL", APPROVED_MODEL)
        key = values.get("GEMINI_API_KEY", "")
        return cls(provider=provider, model=model, api_key=key)

    def __repr__(self) -> str:
        return (
            f"GenerationConfig(provider={self.provider!r}, model={self.model!r}, "
            f"api_key='[REDACTED]', default_timeout_seconds={self.default_timeout_seconds!r})"
        )
