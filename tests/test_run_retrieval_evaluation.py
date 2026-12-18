from types import MappingProxyType

import pytest

from evaluation.ground_truth_loader import GroundTruth
from evaluation.run_retrieval_evaluation import QUESTIONS, evaluate_questions


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def retrieve(self, query, top_k):
        self.calls.append((query, top_k))
        return [result.copy() for result in self.results[:top_k]]


def _ground_truth():
    chunk_ids = frozenset(f"chunk_{index:02d}" for index in range(10))
    relevant = MappingProxyType(
        {
            question: frozenset({f"chunk_{index:02d}"})
            for index, question in enumerate(QUESTIONS)
        }
    )
    return GroundTruth(chunk_ids, relevant, "synthetic", 10)


def _results():
    return [
        {"chunk_id": f"chunk_{index:02d}", "score": float(10 - index)}
        for index in range(10)
    ]


def test_runner_retrieves_top_ten_once_per_question_and_calculates_metrics():
    retriever = FakeRetriever(_results())

    output = evaluate_questions(retriever, _ground_truth())

    assert retriever.calls == [(query, 10) for query in QUESTIONS.values()]
    assert output["questions"]["Q1"]["metrics"]["1"]["precision"] == 1.0
    assert output["questions"]["Q2"]["metrics"]["1"]["recall"] == 0.0
    assert output["questions"]["Q2"]["metrics"]["3"]["reciprocal_rank"] == 0.5
    assert output["macro"]["10"]["recall"] == 1.0


def test_runner_rejects_fewer_than_ten_results():
    retriever = FakeRetriever(_results()[:9])

    with pytest.raises(ValueError, match="returned 9 results"):
        evaluate_questions(retriever, _ground_truth())


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda rows: rows.__setitem__(1, rows[0].copy()), "duplicate chunk IDs"),
        (
            lambda rows: rows[0].__setitem__("chunk_id", "unknown"),
            "unknown chunk ID",
        ),
        (lambda rows: rows[0].__setitem__("score", float("nan")), "non-finite"),
        (lambda rows: rows[1].__setitem__("score", 20.0), "incorrectly ordered"),
    ],
)
def test_runner_rejects_invalid_rankings(mutate, message):
    results = _results()
    mutate(results)

    with pytest.raises(ValueError, match=message):
        evaluate_questions(FakeRetriever(results), _ground_truth())
