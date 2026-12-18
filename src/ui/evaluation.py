from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RETRIEVAL_APPROVAL = PROJECT_ROOT / "evaluation/results/pipeline_adoption/final_retrieval_approval_manifest.json"
RETRIEVAL_QUESTIONS = PROJECT_ROOT / "evaluation/results/heldout_evaluation/per_question_metrics.json"
ANSWER_METRICS = PROJECT_ROOT / "evaluation/results/answer_evaluation/aggregate_evaluation_metrics.json"


def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"evaluation artifact must contain an object: {path.name}")
    return value


def load_evaluation_dashboard(
    retrieval_path: Path = RETRIEVAL_APPROVAL,
    question_path: Path = RETRIEVAL_QUESTIONS,
    answer_path: Path = ANSWER_METRICS,
) -> dict:
    retrieval = _load_json(retrieval_path)
    questions = _load_json(question_path)
    answer = _load_json(answer_path)
    supporting = retrieval.get("supporting_results_full_precision") or {}
    baseline = supporting.get("dense") or {}
    optimized = supporting.get("optimized") or {}
    names = ("precision_at_10", "recall_at_10", "mrr_at_10")
    if len(questions) != 25 or any(name not in baseline or name not in optimized for name in names):
        raise ValueError("retrieval evaluation artifacts are incomplete")
    quality = answer.get("quality") or {}
    latency = answer.get("latency_ms") or {}
    outcomes = answer.get("outcome_classes") or {}
    required_quality = (
        "answer_correctness", "answer_completeness", "faithfulness_to_selected_context",
        "citation_structural_validity", "false_abstention_rate", "operational_success_rate",
    )
    if answer.get("question_count") != 10 or any(name not in quality for name in required_quality):
        raise ValueError("answer evaluation artifacts are incomplete")
    relative = {
        name: ((float(optimized[name]) - float(baseline[name])) / float(baseline[name]))
        for name in names
    }
    return {
        "retrieval": {
            "question_count": len(questions),
            "baseline": {name: float(baseline[name]) for name in names},
            "optimized": {name: float(optimized[name]) for name in names},
            "relative_improvement": relative,
            "historical_backend": "SQLite",
        },
        "answer": {
            "question_count": int(answer["question_count"]),
            "answerable_count": int(answer["answerable_count"]),
            "unanswerable_count": int(answer["unanswerable_count"]),
            "quality": {name: float(quality[name]) for name in required_quality},
            "citation_semantic_support": float(quality.get("citation_semantic_support", 0.0)),
            "outcomes": {key: int(value) for key, value in outcomes.items()},
            "latency_ms": {key: float(value) for key, value in latency.items()},
            "judgment_label": str(answer.get("judgment_label", "")),
        },
    }
