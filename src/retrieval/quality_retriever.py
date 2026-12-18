from __future__ import annotations

from .candidate_union import deduplicate_union
from .types import RetrievalMode, RetrievalResult, validate_query_and_limit


DENSE_CANDIDATE_DEPTH = 30
BM25_CANDIDATE_DEPTH = 30


class QualityRetriever:
    def __init__(self, dense_retriever, bm25_index, reranker, documents):
        self.dense_retriever = dense_retriever
        self.bm25_index = bm25_index
        self.reranker = reranker
        if not documents:
            raise ValueError("documents must not be empty")
        self.metadata = {row["chunk_id"]: dict(row) for row in documents}
        if len(self.metadata) != len(documents):
            raise ValueError("duplicate corpus chunk IDs")

    def retrieve(self, query: str, *, result_limit: int) -> list[RetrievalResult]:
        validate_query_and_limit(query, result_limit)
        dense = self.dense_retriever.retrieve_candidates(
            query, top_k=DENSE_CANDIDATE_DEPTH
        )
        bm25 = self.bm25_index.search(query, top_k=BM25_CANDIDATE_DEPTH)
        pool = deduplicate_union(dense, bm25)
        if not pool:
            return []
        reranked = self.reranker.rerank(query, pool, self.metadata)
        results = []
        for row in reranked[:result_limit]:
            record = self.metadata.get(row["chunk_id"])
            if record is None:
                raise ValueError(f"missing chunk metadata: {row['chunk_id']}")
            metadata = dict(record.get("metadata") or {})
            cross_score = float(row["cross_encoder_score"])
            results.append(RetrievalResult(
                chunk_id=row["chunk_id"], document_id=record["document_id"],
                source_filename=metadata.get("filename") or metadata.get("source_filename") or metadata.get("source"),
                page_number=record.get("page_number", metadata.get("page_number")),
                text=record["text"], final_rank=row["reranked_position"],
                retrieval_mode=RetrievalMode.QUALITY, score=cross_score,
                score_type="cross_encoder_logit",
                candidate_sources=tuple(row["sources"]),
                dense_source_rank=row["source_ranks"].get("dense"),
                dense_similarity_score=row["source_scores"].get("dense"),
                bm25_source_rank=row["source_ranks"].get("bm25"),
                bm25_score=row["source_scores"].get("bm25"),
                cross_encoder_score=cross_score, metadata=metadata,
            ))
        return results
