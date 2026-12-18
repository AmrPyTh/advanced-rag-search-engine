import pytest

from evaluation.cross_encoder_reranking import deduplicate_union as reference_union
from evaluation.hybrid_retrieval import BM25Index as ReferenceBM25
from src.retrieval.bm25_index import BM25Index, bm25_tokenize
from src.retrieval.candidate_union import deduplicate_union
from src.retrieval.cross_encoder_reranker import rank_scores


DOCS = [
    {"chunk_id": "c1", "text": "multi-head self-attention uses several heads"},
    {"chunk_id": "c2", "text": "learning rate warmup and inverse square root decay"},
    {"chunk_id": "c3", "text": "attention attention attention key dimension"},
]


def test_bm25_exactly_matches_frozen_reference():
    assert bm25_tokenize("Multi-Head d_model Q/K") == ["multi-head", "d_model", "q/k"]
    actual = BM25Index(DOCS).search("attention key", 3)
    expected = ReferenceBM25(DOCS).search("attention key", 3)
    assert actual == expected


def test_union_exactly_matches_frozen_reference():
    dense = [{"chunk_id": "a", "score": .9}, {"chunk_id": "b", "score": .8}]
    bm25 = [{"chunk_id": "b", "score": 4}, {"chunk_id": "c", "score": 3}]
    assert deduplicate_union(dense, bm25) == reference_union(dense, bm25)


def test_union_rejects_duplicate_source_candidates():
    with pytest.raises(ValueError, match="duplicate dense"):
        deduplicate_union([{"chunk_id": "a"}, {"chunk_id": "a"}], [])


def test_cross_encoder_ties_are_deterministic():
    pool = [
        {"chunk_id": "b", "original_rank": 2},
        {"chunk_id": "c", "original_rank": 1},
        {"chunk_id": "a", "original_rank": 1},
    ]
    ranked = rank_scores(pool, [.5, .5, .5])
    assert [row["chunk_id"] for row in ranked] == ["a", "c", "b"]
    assert [row["reranked_position"] for row in ranked] == [1, 2, 3]
