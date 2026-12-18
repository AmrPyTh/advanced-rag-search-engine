import csv
from pathlib import Path

import pytest

from evaluation.heldout_dataset_adapter import load_heldout_dataset


def test_frozen_dataset_loads_with_approved_counts():
    data = load_heldout_dataset()
    assert len(data.questions) == 25
    assert len(data.all_chunk_ids) == 350
    assert sum(data.relevant_counts.values()) == 68
    assert all(len(data.relevant_ids[q] | data.nonrelevant_ids[q]) == 350 for q in data.questions)


def test_pairwise_rejections_on_synthetic_copy(tmp_path):
    source = Path(__file__).resolve().parents[1] / "evaluation/heldout"
    for filename in ("heldout_questions.csv", "heldout_ground_truth.csv", "heldout_ground_truth_distribution.csv"):
        (tmp_path / filename).write_bytes((source / filename).read_bytes())
    path = tmp_path / "heldout_ground_truth.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
        fields = list(rows[0])

    def write(changed):
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(changed)

    variants = [
        (rows[:-1], "count"),
        (rows[:-1] + [rows[0]], "Duplicate pair"),
        ([{**rows[0], "relevance_label": ""}, *rows[1:]], "Invalid or unresolved"),
        ([{**rows[0], "relevance_label": "2"}, *rows[1:]], "Invalid or unresolved"),
        ([{**rows[0], "question": "altered"}, *rows[1:]], "Question identity"),
        ([{**rows[0], "document_id": "altered"}, *rows[1:]], "Chunk identity"),
        ([{**rows[0], "category": "altered"}, *rows[1:]], "Question identity"),
    ]
    for changed, message in variants:
        write(changed)
        with pytest.raises(ValueError, match=message):
            load_heldout_dataset(tmp_path, frozen=False)
