from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class VectorStore(Protocol):
    def search(self, query_embedding, top_k: int = 5, document_id: str | None = None) -> list[dict]: ...
    def corpus(self) -> list[dict]: ...
    def close(self) -> None: ...
