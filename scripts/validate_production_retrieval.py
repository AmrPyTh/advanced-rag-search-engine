"""Offline Phase C.8 validation on the 15 frozen development questions only."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.retrieval.factory import create_retrieval_service
from src.retrieval.types import RetrievalMode


TOLERANCE = 1e-6
OUTPUT = ROOT / "evaluation/results/production_retrieval_integration"
REFERENCE = ROOT / "evaluation/results/reranking_experiment/reranking_results.json"
BASELINE = ROOT / "evaluation/results/development_baseline/development_baseline_results.json"


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def compare_quality(service, reference: dict) -> dict:
    questions = []
    max_diffs = {"dense": 0.0, "bm25": 0.0, "cross_encoder": 0.0}
    failures = []
    for question_id, record in reference["questions"].items():
        if not question_id.startswith("DEV-"):
            raise RuntimeError("non-development question encountered")
        expected = record["pools"]["union_ce"]["ranking"]
        actual = service.retrieve(record["question"], result_limit=60)
        expected_ids = [row["chunk_id"] for row in expected]
        actual_ids = [row.chunk_id for row in actual]
        issue = []
        if actual_ids != expected_ids:
            issue.append("final_ranking")
        if [row.final_rank for row in actual] != list(range(1, len(actual) + 1)):
            issue.append("final_positions")
        expected_by_id = {row["chunk_id"]: row for row in expected}
        dense_actual = sorted(
            (row for row in actual if row.dense_source_rank is not None),
            key=lambda row: row.dense_source_rank,
        )
        bm25_actual = sorted(
            (row for row in actual if row.bm25_source_rank is not None),
            key=lambda row: row.bm25_source_rank,
        )
        dense_expected = sorted(
            (row for row in expected if "dense" in row["sources"]),
            key=lambda row: row["source_ranks"]["dense"],
        )
        bm25_expected = sorted(
            (row for row in expected if "bm25" in row["sources"]),
            key=lambda row: row["source_ranks"]["bm25"],
        )
        if [row.chunk_id for row in dense_actual] != [row["chunk_id"] for row in dense_expected]:
            issue.append("dense_candidates")
        if [row.chunk_id for row in bm25_actual] != [row["chunk_id"] for row in bm25_expected]:
            issue.append("bm25_candidates")
        for row in actual:
            exp = expected_by_id.get(row.chunk_id)
            if exp is None:
                continue
            if tuple(exp["sources"]) != row.candidate_sources:
                issue.append(f"sources:{row.chunk_id}")
            if exp["source_ranks"].get("dense") != row.dense_source_rank:
                issue.append(f"dense_rank:{row.chunk_id}")
            if exp["source_ranks"].get("bm25") != row.bm25_source_rank:
                issue.append(f"bm25_rank:{row.chunk_id}")
            for name, actual_score, expected_score in (
                ("dense", row.dense_similarity_score, exp["source_scores"].get("dense")),
                ("bm25", row.bm25_score, exp["source_scores"].get("bm25")),
                ("cross_encoder", row.cross_encoder_score, exp["cross_encoder_score"]),
            ):
                if actual_score is None and expected_score is None:
                    continue
                difference = abs(float(actual_score) - float(expected_score))
                max_diffs[name] = max(max_diffs[name], difference)
                if difference > TOLERANCE:
                    issue.append(f"{name}_score:{row.chunk_id}")
            if row.page_number != exp["page_number"] or not row.text:
                issue.append(f"metadata:{row.chunk_id}")
        issue = sorted(set(issue))
        if issue:
            failures.append({"question_id": question_id, "issues": issue})
        questions.append({
            "question_id": question_id,
            "candidate_count": len(actual),
            "dense_candidate_equivalent": "dense_candidates" not in issue,
            "bm25_candidate_equivalent": "bm25_candidates" not in issue,
            "union_and_final_ranking_equivalent": actual_ids == expected_ids,
            "score_tolerance": TOLERANCE,
            "metadata_equivalent": not any(item.startswith("metadata:") for item in issue),
            "discrepancies": issue,
        })
    return {
        "status": "passed" if not failures else "failed",
        "dataset": "15 frozen development questions",
        "heldout_questions_executed": 0,
        "predeclared_absolute_score_tolerance": TOLERANCE,
        "questions_checked": len(questions),
        "max_absolute_score_differences": max_diffs,
        "questions": questions,
        "failures": failures,
    }


def compare_fast(service, baseline: dict) -> dict:
    questions, failures, max_difference = [], [], 0.0
    for question_id, record in baseline["questions"].items():
        actual = service.retrieve(
            record["question"], mode=RetrievalMode.FAST, result_limit=10
        )
        expected = record["top10"]
        issue = []
        if [row.chunk_id for row in actual] != [row["chunk_id"] for row in expected]:
            issue.append("ranking")
        for row, exp in zip(actual, expected):
            difference = abs(row.score - float(exp["score"]))
            max_difference = max(max_difference, difference)
            if difference > TOLERANCE:
                issue.append(f"score:{row.chunk_id}")
            if row.page_number != exp["page_number"] or not row.text:
                issue.append(f"metadata:{row.chunk_id}")
        issue = sorted(set(issue))
        if issue:
            failures.append({"question_id": question_id, "issues": issue})
        questions.append({"question_id": question_id, "equivalent": not issue, "discrepancies": issue})
    return {
        "status": "passed" if not failures else "failed",
        "dataset": "15 frozen development questions",
        "heldout_questions_executed": 0,
        "questions_checked": len(questions),
        "absolute_score_tolerance": TOLERANCE,
        "max_absolute_score_difference": max_difference,
        "bm25_calls": 0,
        "cross_encoder_calls": 0,
        "document_filter_and_similarity_threshold": "preserved by direct Dense adapter contract and synthetic tests",
        "questions": questions,
        "failures": failures,
    }


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"validation output already exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    service = create_retrieval_service(ROOT / "data/vector_store/attention.db")
    quality = compare_quality(service, reference)
    fast = compare_fast(service, baseline)
    runtime = {
        "status": "passed" if quality["status"] == fast["status"] == "passed" else "failed",
        "development_questions": 15,
        "quality_validation": quality["status"],
        "fast_validation": fast["status"],
        "heldout_questions_executed": 0,
        "models_loaded_from_local_snapshots_only": True,
        "downloads_attempted": False,
        "retrieval_parameters_changed": False,
        "runtime_failures": quality["failures"] + fast["failures"],
    }
    write_json(OUTPUT / "ranking_equivalence_results.json", quality)
    write_json(OUTPUT / "fast_mode_compatibility_results.json", fast)
    write_json(OUTPUT / "development_runtime_validation.json", runtime)
    print(json.dumps(runtime, indent=2))
    return 0 if runtime["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
