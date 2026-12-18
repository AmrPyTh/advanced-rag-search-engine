import pytest

from src.retrieval.bm25_index import BM25Index
from src.retrieval.cross_encoder_reranker import CrossEncoderReranker, rank_scores
from src.retrieval.quality_retriever import QualityRetriever
from src.retrieval.types import RetrievalMode


DOCS = [
    {"chunk_id": "a", "document_id": "d", "page_number": 1, "text": "alpha", "metadata": {"filename": "x.pdf", "page_number": 1}},
    {"chunk_id": "b", "document_id": "d", "page_number": 2, "text": "beta alpha", "metadata": {"filename": "x.pdf", "page_number": 2}},
    {"chunk_id": "c", "document_id": "d", "page_number": 3, "text": "gamma", "metadata": {"filename": "x.pdf", "page_number": 3}},
]


class Dense:
    def __init__(self):
        self.top_k = None

    def retrieve_candidates(self, query, *, top_k):
        self.top_k = top_k
        return [{**DOCS[0], "score": .9}, {**DOCS[1], "score": .8}]


class Reranker:
    def rerank(self, question, pool, metadata):
        scores = [1.0 if row["chunk_id"] == "b" else .5 for row in pool]
        return rank_scores(pool, scores)


def test_synthetic_quality_end_to_end_contract_and_top_k():
    dense = Dense()
    pipeline = QualityRetriever(dense, BM25Index(DOCS), Reranker(), DOCS)
    rows = pipeline.retrieve("alpha", result_limit=2)
    assert dense.top_k == 30
    assert [row.chunk_id for row in rows] == ["b", "a"]
    assert [row.final_rank for row in rows] == [1, 2]
    assert all(row.retrieval_mode is RetrievalMode.QUALITY for row in rows)
    assert rows[0].candidate_sources == ("dense", "bm25")
    assert rows[0].dense_source_rank == 2 and rows[0].bm25_source_rank == 2
    assert rows[0].source_filename == "x.pdf" and rows[0].page_number == 2
    assert rows[0].score_type == "cross_encoder_logit"


class EmptyDense:
    def retrieve_candidates(self, query, *, top_k):
        return []


class EmptyBM25:
    def search(self, query, top_k):
        return []


def test_empty_candidate_pool_returns_empty_without_reranking():
    pipeline = QualityRetriever(
        EmptyDense(), EmptyBM25(),
        type("Never", (), {"rerank": lambda *_: pytest.fail("reranked")})(), DOCS,
    )
    assert pipeline.retrieve("query", result_limit=10) == []


def test_missing_metadata_and_duplicate_corpus_fail_explicitly():
    with pytest.raises(ValueError, match="duplicate corpus"):
        QualityRetriever(Dense(), BM25Index(DOCS), Reranker(), [DOCS[0], DOCS[0]])


def test_reranking_failure_is_explicit():
    class BrokenModel:
        def predict(self, *args, **kwargs):
            raise OSError("inference failed")

    reranker = CrossEncoderReranker(model=BrokenModel())
    with pytest.raises(RuntimeError, match="reranking failed"):
        reranker.rerank("q", [{"chunk_id": "a", "original_rank": 1}], {"a": DOCS[0]})
