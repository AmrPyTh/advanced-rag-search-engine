from __future__ import annotations

from typing import Any

from .config import GenerationConfig
from .exceptions import ConfigurationError
from .gemini_provider import GeminiProvider
from .provider import LLMProvider


def create_generation_provider(
    config: GenerationConfig | None = None,
    *,
    transport: Any | None = None,
    clock=None,
) -> LLMProvider:
    selected = config or GenerationConfig.from_environment()
    if selected.provider != "gemini":
        raise ConfigurationError(f"unsupported generation provider: {selected.provider!r}")
    return GeminiProvider(selected, transport=transport, clock=clock)
