import pytest

from evaluation.retrieval_metrics import (
    macro_average,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)


def test_precision_and_recall_at_k_use_exact_ids():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"b", "d", "x"}

    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)


def test_reciprocal_rank_first_relevant_at_rank_one_and_rank_k():
    assert reciprocal_rank_at_k(["a", "b", "c"], {"a"}, 3) == 1.0
    assert reciprocal_rank_at_k(["a", "b", "c"], {"c"}, 3) == pytest.approx(1 / 3)


def test_no_relevant_result_within_k():
    retrieved = ["a", "b", "c"]
    relevant = {"z"}

    assert precision_at_k(retrieved, relevant, 3) == 0.0
    assert recall_at_k(retrieved, relevant, 3) == 0.0
    assert reciprocal_rank_at_k(retrieved, relevant, 3) == 0.0


def test_macro_average_is_unweighted():
    assert macro_average({"Q1": 1.0, "Q2": 0.5, "Q3": 0.0}) == 0.5


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError, match="positive integer"):
        precision_at_k(["a"], {"a"}, k)


def test_duplicate_retrieved_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        recall_at_k(["a", "a"], {"a"}, 1)


def test_empty_relevance_set_and_fewer_than_k_are_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        reciprocal_rank_at_k(["a"], set(), 1)
    with pytest.raises(ValueError, match="at least 2 required"):
        precision_at_k(["a"], {"a"}, 2)
