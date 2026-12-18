import pytest

from evaluation.hybrid_retrieval import (
    BM25Index,
    bm25_tokenize,
    candidate_coverage,
    reciprocal_rank_fusion,
    validate_baseline_ranking,
)
from evaluation.retrieval_metrics import recall_at_k


def _documents():
    return [
        {"chunk_id": "c1", "text": "multi-head self-attention uses several heads"},
        {"chunk_id": "c2", "text": "learning rate warmup and inverse square root decay"},
        {"chunk_id": "c3", "text": "attention attention attention key dimension"},
    ]


def test_tokenization_preserves_technical_compounds_and_normalizes_case():
    assert bm25_tokenize("Multi-Head d_model Q/K β1") == [
        "multi-head", "d_model", "q/k", "β1"
    ]


def test_bm25_ranking_and_chunk_id_mapping_are_deterministic():
    index = BM25Index(_documents())
    first = index.search("attention key", 3)
    second = index.search("attention key", 3)
    assert [item["chunk_id"] for item in first] == ["c3", "c1", "c2"]
    assert first == second
    assert len({item["chunk_id"] for item in first}) == 3


def test_duplicate_document_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        BM25Index([_documents()[0], _documents()[0]])


def test_empty_query_returns_empty_results():
    assert BM25Index(_documents()).search("   ") == []


def test_rrf_score_and_deterministic_tie_breaking():
    fused = reciprocal_rank_fusion(
        [{"chunk_id": "b", "score": 0.9}, {"chunk_id": "a", "score": 0.8}],
        [{"chunk_id": "a", "score": 4.0}, {"chunk_id": "c", "score": 3.0}],
    )
    assert [item["chunk_id"] for item in fused] == ["a", "b", "c"]
    assert fused[0]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_prevents_duplicates_and_rejects_duplicate_input():
    fused = reciprocal_rank_fusion(
        [{"chunk_id": "a"}], [{"chunk_id": "a"}]
    )
    assert len(fused) == 1 and fused[0]["method_hits"] == ["dense", "bm25"]
    with pytest.raises(ValueError, match="duplicate dense"):
        reciprocal_rank_fusion([{"chunk_id": "a"}, {"chunk_id": "a"}], [])


def test_candidate_union_distinguishes_ranked_and_union_coverage():
    result = candidate_coverage(["a", "b"], ["b", "c"], {"a", "c", "z"})
    assert result["dense_candidate_recall"] == pytest.approx(1 / 3)
    assert result["bm25_candidate_recall"] == pytest.approx(1 / 3)
    assert result["union_recall"] == pytest.approx(2 / 3)
    assert result["union_size"] == 3
    assert result["dense_unique_relevant"] == ["a"]
    assert result["bm25_unique_relevant"] == ["c"]


def test_metric_correctness_and_baseline_preservation():
    assert recall_at_k(["a", "b", "c"], {"b", "z"}, 3) == 0.5
    validate_baseline_ranking(
        [{"chunk_id": "a"}, {"chunk_id": "b"}], ["a", "b"]
    )
    with pytest.raises(ValueError, match="frozen baseline"):
        validate_baseline_ranking([{"chunk_id": "b"}], ["a"])
