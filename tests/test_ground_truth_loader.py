import csv
import hashlib

import pytest

from evaluation.ground_truth_loader import EXPECTED_COLUMNS, load_ground_truth


def _write_ground_truth(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=EXPECTED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row(chunk_id, labels=None):
    labels = labels or {}
    return {
        "chunk_id": chunk_id,
        "document_id": "doc",
        "page_number": "1",
        "text": f"text {chunk_id}",
        **{question: str(labels.get(question, 0)) for question in ("Q1", "Q2", "Q3", "Q4", "Q5")},
    }


def test_ground_truth_loader_builds_relevant_sets(tmp_path):
    path = tmp_path / "ground_truth.csv"
    digest = _write_ground_truth(
        path,
        [_row("chunk_a", {"Q1": 1}), _row("chunk_b", {"Q2": 1})],
    )

    ground_truth = load_ground_truth(
        path,
        expected_sha256=digest,
        expected_total_chunks=2,
        expected_relevant_counts={"Q1": 1, "Q2": 1, "Q3": 0, "Q4": 0, "Q5": 0},
    )

    assert ground_truth.all_chunk_ids == {"chunk_a", "chunk_b"}
    assert ground_truth.relevant_ids["Q1"] == {"chunk_a"}
    assert ground_truth.relevant_ids["Q2"] == {"chunk_b"}


def test_ground_truth_loader_rejects_hash_mismatch(tmp_path):
    path = tmp_path / "ground_truth.csv"
    _write_ground_truth(path, [_row("chunk_a")])

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_ground_truth(
            path,
            expected_sha256="0" * 64,
            expected_total_chunks=1,
            expected_relevant_counts={question: 0 for question in ("Q1", "Q2", "Q3", "Q4", "Q5")},
        )


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([_row("chunk_a"), _row("chunk_a")], "duplicate chunk IDs"),
        ([_row("chunk_a", {"Q3": 2})], "invalid Q3 label"),
        ([_row("chunk_a", {"Q4": ""})], "invalid Q4 label"),
    ],
)
def test_ground_truth_loader_rejects_invalid_rows(tmp_path, rows, message):
    path = tmp_path / "ground_truth.csv"
    digest = _write_ground_truth(path, rows)

    with pytest.raises(ValueError, match=message):
        load_ground_truth(
            path,
            expected_sha256=digest,
            expected_total_chunks=len(rows),
            expected_relevant_counts={question: 0 for question in ("Q1", "Q2", "Q3", "Q4", "Q5")},
        )
