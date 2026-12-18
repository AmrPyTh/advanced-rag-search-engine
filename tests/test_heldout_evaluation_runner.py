from types import SimpleNamespace

import pytest

from evaluation import run_heldout_evaluation as runner


def test_manual_metrics_macro_and_candidate_terminology():
    data = SimpleNamespace(
        questions={"a": "first", "b": "second"},
        categories={"a": "definition", "b": "definition"},
        relevant_ids={"a": frozenset({"c1", "c2"}), "b": frozenset({"c3"})},
        all_chunk_ids=frozenset(f"c{i}" for i in range(1, 13)),
    )
    dense_a = ["c1", *[f"c{i}" for i in range(4, 13)]]
    dense_b = ["c1", "c3", *[f"c{i}" for i in range(4, 12)]]
    optimized_a = ["c2", "c1", *[f"c{i}" for i in range(4, 12)]]
    optimized_b = ["c3", *[f"c{i}" for i in range(4, 13)]]
    rankings = {
        "dense": {"a": {"ranked_ids": dense_a}, "b": {"ranked_ids": dense_b}},
        "optimized": {
            "a": {"ranked_ids": optimized_a, "dense_candidate_ids": dense_a, "bm25_candidate_ids": ["c2"]},
            "b": {"ranked_ids": optimized_b, "dense_candidate_ids": dense_b, "bm25_candidate_ids": ["c3"]},
        },
    }
    scored = runner.score_rankings(data, rankings)
    assert scored["macro"]["dense"]["1"]["recall"] == .25
    assert scored["macro"]["optimized"]["1"]["recall"] == .75
    assert scored["per_question"]["a"]["candidate_pool"]["union_candidate_recall_at_up_to_60"] == 1
    assert scored["per_question"]["a"]["candidate_pool"]["dense_candidate_recall_at_30"] == .5
    assert scored["per_question"]["a"]["paired_delta_optimized_minus_dense"]["1"]["recall"] == 0


def test_guard_rejects_execution_before_loading(monkeypatch):
    monkeypatch.setattr(runner, "validate_frozen_environment", lambda: pytest.fail("must not load"))
    with pytest.raises(SystemExit):
        runner.main(["--execute", "--output-dir", "unused"])


def test_validation_only_never_retrieves(monkeypatch, capsys):
    monkeypatch.setattr(runner, "validate_frozen_environment", lambda: (None, None, {"question_count": 25}))
    monkeypatch.setattr(runner, "execute_actual", lambda *_: pytest.fail("retrieval forbidden"))
    monkeypatch.setattr(runner, "execute_synthetic", lambda *_: pytest.fail("synthetic execution forbidden"))
    assert runner.main(["--validate-only"]) == 0
    assert '"retrieval_queries_executed": false' in capsys.readouterr().out


def test_union_deduplication_and_ranking_ties():
    from evaluation.cross_encoder_reranking import deduplicate_union, rank_cross_encoder_scores
    pool = deduplicate_union([{"chunk_id": "b", "score": .9}, {"chunk_id": "a", "score": .8}], [{"chunk_id": "a", "score": 2}, {"chunk_id": "c", "score": 1}])
    assert len(pool) == 3
    assert [row["chunk_id"] for row in rank_cross_encoder_scores(pool, [0, 0, 0])] == ["a", "b", "c"]
