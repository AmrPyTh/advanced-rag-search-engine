import hashlib
import json
import shutil

import pytest

from evaluation import run_heldout_evaluation as runner
from evaluation.heldout_result_evidence import read_jsonl
from evaluation.validate_heldout_evaluation_results import validate_result_package


def synthetic_run(tmp_path):
    output = tmp_path / "synthetic"
    runner.execute_synthetic(output, {"status": "passed", "files_checked": 122})
    return output


def test_synthetic_end_to_end_preserves_all_evidence(tmp_path):
    output = synthetic_run(tmp_path)
    required = {
        "complete_rankings.jsonl", "top10_rankings.jsonl", "candidate_evidence.jsonl", "raw_timings.jsonl",
        "aggregate_metrics.json", "per_question_metrics.json", "per_category_metrics.json",
        "candidate_coverage.jsonl", "paired_comparisons.jsonl", "latency_summary.json",
        "setup_timings.json", "environment.json", "independent_validation.json",
        "execution_report.md", "result_manifest.json", "execution_state.json",
    }
    assert required <= {path.name for path in output.iterdir()}
    validation = validate_result_package(output, "synthetic")
    assert validation["status"] == "passed"
    assert validation["retrieval_calls_executed"] == 0
    assert json.loads((output / "environment.json").read_text())["real_heldout_questions_used"] is False
    manifest = json.loads((output / "result_manifest.json").read_text(encoding="utf-8"))
    for relative_path, expected in manifest["artifacts_sha256"].items():
        assert hashlib.sha256((output / relative_path).read_bytes()).hexdigest() == expected


def test_ranking_candidate_metadata_scores_and_order_are_preserved(tmp_path):
    output = synthetic_run(tmp_path)
    rankings = read_jsonl(output / "complete_rankings.jsonl")
    candidates = read_jsonl(output / "candidate_evidence.jsonl")
    first = rankings[0]
    assert {"system", "question_id", "rank", "chunk_id", "document_id", "page_number", "score", "score_type", "candidate_sources", "relevance_label"} <= set(first)
    assert {"dense_source_rank", "dense_similarity_score", "bm25_source_rank", "bm25_score", "cross_encoder_score", "final_reranked_position"} <= set(candidates[0])
    for qid in {row["question_id"] for row in rankings}:
        for system in ("dense", "optimized"):
            rows = [row for row in rankings if row["question_id"] == qid and row["system"] == system]
            assert [row["rank"] for row in rows] == list(range(1, len(rows) + 1))
    checkpoints = list((output / "checkpoints").glob("*.json"))
    assert checkpoints
    assert all("relevance" not in path.read_text(encoding="utf-8") for path in checkpoints)


def test_timing_coverage_oracle_relative_and_pair_diagnostics(tmp_path):
    output = synthetic_run(tmp_path)
    timings = read_jsonl(output / "raw_timings.jsonl")
    assert len(timings) == 5
    assert {"query_embedding_ms", "dense_retrieval_ms", "bm25_retrieval_ms", "candidate_union_ms", "cross_encoder_inference_ms", "optimized_end_to_end_ms"} <= set(timings[0])
    summaries = json.loads((output / "latency_summary.json").read_text())
    assert all({"mean", "median", "p95", "minimum", "maximum", "count"} <= set(value) for value in summaries.values())
    coverage = read_jsonl(output / "candidate_coverage.jsonl")
    assert all(row["dense_bm25_overlap_count"] >= 0 and 0 <= row["oracle_recall_at_10"] <= 1 for row in coverage)
    assert all(set(row["final_reranked_relevant_counts"]) == {"1", "3", "5", "10"} for row in coverage)
    paired = read_jsonl(output / "paired_comparisons.jsonl")
    assert all({"newly_retrieved_relevant_ids_top10", "lost_relevant_ids_top10", "shared_relevant_ids_top10", "relative_differences"} <= set(row) for row in paired)
    assert any(value is None for row in paired for cutoff in row["relative_differences"].values() for value in cutoff.values())


@pytest.mark.parametrize("corruption", ["missing", "rank", "latency", "candidate", "source_rank"])
def test_independent_validator_detects_corruption(tmp_path, corruption):
    output = synthetic_run(tmp_path)
    if corruption == "missing":
        (output / "per_category_metrics.json").unlink()
    elif corruption == "rank":
        path = output / "complete_rankings.jsonl"
        rows = read_jsonl(path)
        rows[0]["rank"] = 2
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    elif corruption == "latency":
        path = output / "latency_summary.json"
        value = json.loads(path.read_text())
        value["query_embedding_ms"]["mean"] += 1
        path.write_text(json.dumps(value), encoding="utf-8")
    elif corruption == "candidate":
        path = output / "candidate_coverage.jsonl"
        rows = read_jsonl(path)
        rows[0]["dense_bm25_overlap_count"] += 1
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    else:
        path = output / "candidate_evidence.jsonl"
        rows = read_jsonl(path)
        row = next(item for item in rows if item["dense_source_rank"] is not None)
        row["dense_source_rank"] += 1
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_result_package(output, "synthetic")


def test_completed_output_cannot_be_overwritten(tmp_path):
    output = synthetic_run(tmp_path)
    with pytest.raises(FileExistsError):
        runner.execute_synthetic(output, {"status": "passed"})


def test_synthetic_cli_path_cannot_call_actual(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "validate_frozen_environment", lambda: (None, None, {"protected_files_checked": 1, "protected_checksums": {"fixture": "sha256"}}))
    monkeypatch.setattr(runner, "execute_actual", lambda *_: pytest.fail("actual retrieval forbidden"))
    called = []
    monkeypatch.setattr(runner, "execute_synthetic", lambda *args: called.append(args) or {"status": "synthetic_complete", "mode": "synthetic"})
    assert runner.main(["--synthetic-dry-run", "--output-dir", str(tmp_path / "out")]) == 0
    assert called
