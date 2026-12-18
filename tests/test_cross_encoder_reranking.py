import pytest

from evaluation.cross_encoder_reranking import (
    deduplicate_union,
    oracle_recall_at_10,
    prepare_ranked_pool,
    rank_cross_encoder_scores,
    truncation_record,
    validate_candidate_pool,
    validate_frozen_prefix,
)
from evaluation.retrieval_metrics import recall_at_k


def test_candidate_union_deduplicates_and_preserves_provenance():
    union = deduplicate_union(
        [{"chunk_id": "a", "score": .9}, {"chunk_id": "b", "score": .8}],
        [{"chunk_id": "b", "score": 4}, {"chunk_id": "c", "score": 3}],
    )
    assert [item["chunk_id"] for item in union] == ["a", "b", "c"]
    assert union[1]["sources"] == ["dense", "bm25"]
    assert union[1]["source_ranks"] == {"dense": 2, "bm25": 1}


def test_ranked_pool_mapping_and_integrity_validation():
    pool = prepare_ranked_pool([{"chunk_id": "a", "score": .5}], "dense")
    validate_candidate_pool(pool, {"a", "b"})
    assert pool[0]["original_rank"] == 1
    with pytest.raises(ValueError, match="unknown"):
        validate_candidate_pool(pool, {"b"})


def test_duplicate_candidates_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        prepare_ranked_pool([{"chunk_id": "a"}, {"chunk_id": "a"}], "dense")


def test_cross_encoder_score_ordering_and_deterministic_ties():
    pool = [
        {"chunk_id": "b", "original_rank": 2},
        {"chunk_id": "c", "original_rank": 1},
        {"chunk_id": "a", "original_rank": 1},
    ]
    ranked = rank_cross_encoder_scores(pool, [.5, .5, .5])
    assert [item["chunk_id"] for item in ranked] == ["a", "c", "b"]
    assert [item["reranked_position"] for item in ranked] == [1, 2, 3]


def test_empty_pool_and_nonfinite_scores_are_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        rank_cross_encoder_scores([], [])
    with pytest.raises(ValueError, match="finite"):
        rank_cross_encoder_scores([{"chunk_id": "a", "original_rank": 1}], [float("nan")])


def test_metric_and_oracle_recall_correctness():
    assert recall_at_k(["a", "b", "c"], {"b", "z"}, 3) == .5
    assert oracle_recall_at_10(["a", "b"], {"a", "b", "c"}) == pytest.approx(2 / 3)
    assert oracle_recall_at_10([str(i) for i in range(20)], {str(i) for i in range(20)}) == .5


class FakeTokenizer:
    def __call__(self, first, second, **kwargs):
        return {"input_ids": list(range(len((first + " " + second).split()) + 3))}


def test_truncation_reporting():
    record = truncation_record(FakeTokenizer(), "one two", "three four five", 7)
    assert record["untruncated_pair_tokens"] == 8
    assert record["truncated"] is True
    assert record["tokens_removed_at_least"] == 1


def test_frozen_baseline_preservation():
    validate_frozen_prefix([{"chunk_id": "a"}, {"chunk_id": "b"}], ["a", "b"])
    with pytest.raises(ValueError, match="frozen"):
        validate_frozen_prefix([{"chunk_id": "b"}], ["a"])
