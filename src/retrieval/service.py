from __future__ import annotations

from collections.abc import Callable

from .types import RetrievalMode, RetrievalResult, validate_query_and_limit


class RetrievalService:
    def __init__(self, fast_retriever, quality_factory: Callable[[], object], *, resource=None):
        self.fast_retriever = fast_retriever
        self.quality_factory = quality_factory
        self._quality_retriever = None
        self._resource = resource
        self._closed = False

    @property
    def quality_initialized(self) -> bool:
        return self._quality_retriever is not None

    def retrieve(
        self,
        query: str,
        *,
        result_limit: int,
        mode: RetrievalMode | str = RetrievalMode.QUALITY,
        document_id: str | None = None,
        similarity_threshold: float | None = None,
    ) -> list[RetrievalResult]:
        if self._closed:
            raise RuntimeError("retrieval service is closed")
        validate_query_and_limit(query, result_limit)
        selected = RetrievalMode.parse(mode)
        if selected is RetrievalMode.FAST:
            return self.fast_retriever.retrieve(
                query, result_limit=result_limit, document_id=document_id,
                similarity_threshold=similarity_threshold,
            )
        if document_id is not None or similarity_threshold is not None:
            raise ValueError(
                "document_id and similarity_threshold are unsupported in Quality Mode"
            )
        if self._quality_retriever is None:
            self._quality_retriever = self.quality_factory()
        return self._quality_retriever.retrieve(query, result_limit=result_limit)

    def close(self) -> None:
        if not self._closed and self._resource is not None:
            self._resource.close()
        self._closed = True
