import pytest

from evaluation.multi_query_retrieval import (
    decompose_query,
    metrics_at_ks,
    reciprocal_rank_fusion,
)


def test_decomposition_preserves_original_and_limits_subqueries():
    question = "How do A compare in cost, speed, and path length?"
    variants = decompose_query(question)
    assert variants[0] == question
    assert len(variants) == 4
    assert variants[1:] == [
        "How do A compare in cost?",
        "How do A compare in speed?",
        "How do A compare in path length?",
    ]


def test_simple_query_has_no_added_variant_and_zero_limit_is_supported():
    question = "What is self-attention?"
    assert decompose_query(question) == [question]
    assert decompose_query("How do A compare in cost and speed?", 0) == [
        "How do A compare in cost and speed?"
    ]


def test_empty_query_and_invalid_maximum_are_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        decompose_query(" ")
    with pytest.raises(ValueError, match="0 through 3"):
        decompose_query("Question?", 4)


def test_tradeoff_subquery_keeps_the_subject_instead_of_an_orphan_pronoun():
    variants = decompose_query(
        "Why might attention be restricted to a neighborhood, and what trade-off does this introduce?"
    )
    assert variants[-1] == "What trade-off results from attention being restricted to a neighborhood?"


def test_rrf_calculation_deduplication_and_variant_provenance():
    fused = reciprocal_rank_fusion(
        {
            "original": [{"chunk_id": "a", "score": 0.9}, {"chunk_id": "b", "score": 0.8}],
            "aspect": [{"chunk_id": "b", "score": 0.7}, {"chunk_id": "c", "score": 0.6}],
        },
        rrf_k=60,
    )
    assert [item["chunk_id"] for item in fused] == ["b", "a", "c"]
    assert fused[0]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0]["variant_hits"] == ["original", "aspect"]


def test_rrf_uses_chunk_id_for_deterministic_ties():
    fused = reciprocal_rank_fusion(
        {"q1": [{"chunk_id": "b"}], "q2": [{"chunk_id": "a"}]}
    )
    assert [item["chunk_id"] for item in fused] == ["a", "b"]


def test_rrf_rejects_duplicate_or_invalid_chunk_ids():
    with pytest.raises(ValueError, match="duplicate"):
        reciprocal_rank_fusion({"q": [{"chunk_id": "a"}, {"chunk_id": "a"}]})
    with pytest.raises(ValueError, match="non-empty chunk_id"):
        reciprocal_rank_fusion({"q": [{"chunk_id": ""}]})


def test_metric_calculation_uses_exact_ids():
    metrics = metrics_at_ks(["a", "b", "c"], {"b", "z"}, (1, 3))
    assert metrics["1"] == {"precision": 0.0, "recall": 0.0, "reciprocal_rank": 0.0}
    assert metrics["3"] == pytest.approx(
        {"precision": 1 / 3, "recall": 1 / 2, "reciprocal_rank": 1 / 2}
    )
