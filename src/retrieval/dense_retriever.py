from __future__ import annotations

from .types import RetrievalMode, RetrievalResult, validate_query_and_limit


def _source_filename(metadata: dict) -> str | None:
    return metadata.get("filename") or metadata.get("source_filename") or metadata.get("source")


class DenseRetrieverAdapter:
    def __init__(self, retriever):
        self.retriever = retriever

    def retrieve_candidates(
        self, query: str, *, top_k: int, document_id: str | None = None,
        similarity_threshold: float | None = None,
    ) -> list[dict]:
        validate_query_and_limit(query, top_k)
        return self.retriever.retrieve(
            query, top_k=top_k, document_id=document_id,
            similarity_threshold=similarity_threshold,
        )

    def retrieve(
        self, query: str, *, result_limit: int, document_id: str | None = None,
        similarity_threshold: float | None = None,
    ) -> list[RetrievalResult]:
        rows = self.retrieve_candidates(
            query, top_k=result_limit, document_id=document_id,
            similarity_threshold=similarity_threshold,
        )
        results = []
        for rank, row in enumerate(rows, start=1):
            metadata = dict(row.get("metadata") or {})
            results.append(RetrievalResult(
                chunk_id=row["chunk_id"], document_id=row["document_id"],
                source_filename=_source_filename(metadata),
                page_number=metadata.get("page_number"), text=row["text"],
                final_rank=rank, retrieval_mode=RetrievalMode.FAST,
                score=float(row["score"]), score_type="cosine_similarity",
                candidate_sources=("dense",), dense_source_rank=rank,
                dense_similarity_score=float(row["score"]), metadata=metadata,
            ))
        return results
