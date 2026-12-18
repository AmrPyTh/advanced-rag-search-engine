from __future__ import annotations

from typing import Iterator, Protocol, runtime_checkable

from .types import GenerationCapabilities, GenerationChunk, GenerationRequest, GenerationResponse


@runtime_checkable
class LLMProvider(Protocol):
    @property
    def provider_id(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    @property
    def capabilities(self) -> GenerationCapabilities: ...

    def generate(self, request: GenerationRequest) -> GenerationResponse: ...

    def stream(self, request: GenerationRequest) -> Iterator[GenerationChunk]: ...
