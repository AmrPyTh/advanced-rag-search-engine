import csv
import json
import sys

import pytest

from evaluation.apply_annotations import (
    EXPECTED_COLUMNS,
    apply_annotations,
    apply_corrections,
    parse_args,
    read_annotations,
    read_corrections,
    update_csv,
    update_corrections_csv,
)


def _row(chunk_id: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": "doc_test",
        "page_number": "1",
        "text": f"text for {chunk_id}",
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }


def _annotation(chunk_id: str, label: int = 0) -> dict:
    return {
        "chunk_id": chunk_id,
        "Q1": label,
        "Q2": label,
        "Q3": label,
        "Q4": label,
        "Q5": label,
    }


def _correction(
    chunk_id: str,
    question: str = "Q1",
    expected_old_label: int = 1,
    new_label: int = 0,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "question": question,
        "expected_old_label": expected_old_label,
        "new_label": new_label,
    }


def _reviewed_row(chunk_id: str, label: int = 1) -> dict:
    row = _row(chunk_id)
    for question in EXPECTED_COLUMNS[4:]:
        row[question] = str(label)
    return row


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=EXPECTED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, annotations):
    path.write_text(json.dumps(annotations), encoding="utf-8")


def test_update_csv_is_atomic_and_preserves_unreviewed_rows(tmp_path):
    csv_path = tmp_path / "review.csv"
    annotation_path = tmp_path / "annotations.json"
    original_rows = [_row("chunk_one"), _row("chunk_two")]
    _write_csv(csv_path, original_rows)
    _write_json(annotation_path, [_annotation("chunk_one")])

    counts = update_csv(csv_path, annotation_path)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert counts == (1, 1, 1, 0)
    assert all(rows[0][label] == "0" for label in EXPECTED_COLUMNS[4:])
    assert rows[1] == original_rows[1]
    assert csv_path.read_bytes().startswith(b"\xef\xbb\xbf")


def test_existing_labels_require_explicit_overwrite():
    row = _row("chunk_one")
    row["Q1"] = "0"

    with pytest.raises(ValueError, match="already has labels"):
        apply_annotations([row], [_annotation("chunk_one")], overwrite=False)


def test_unknown_chunk_id_is_rejected():
    with pytest.raises(ValueError, match="Unknown chunk IDs"):
        apply_annotations(
            [_row("chunk_one")],
            [_annotation("chunk_unknown")],
            overwrite=False,
        )


@pytest.mark.parametrize(
    ("annotations", "message"),
    [
        (
            [_annotation("chunk_one"), _annotation("chunk_one")],
            "Duplicate annotation chunk ID",
        ),
        (
            [{key: value for key, value in _annotation("chunk_one").items() if key != "Q5"}],
            "is missing",
        ),
        (
            [{**_annotation("chunk_one"), "Q3": 2}],
            "labels must be integer 0 or 1",
        ),
    ],
)
def test_invalid_annotation_files_are_rejected(
    tmp_path,
    annotations,
    message,
):
    annotation_path = tmp_path / "annotations.json"
    _write_json(annotation_path, annotations)

    with pytest.raises(ValueError, match=message):
        read_annotations(annotation_path)


def test_successful_field_level_correction_preserves_unrelated_labels(tmp_path):
    csv_path = tmp_path / "review.csv"
    correction_path = tmp_path / "corrections.json"
    original = _reviewed_row("chunk_one")
    original["Q2"] = "0"
    _write_csv(csv_path, [original])
    _write_json(correction_path, [_correction("chunk_one")])

    counts = update_corrections_csv(csv_path, correction_path)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        updated = next(csv.DictReader(csv_file))
    assert counts == (1, 1, 0, 0)
    assert updated["Q1"] == "0"
    assert updated["Q2"] == "0"
    assert updated["Q3"] == original["Q3"]
    assert updated["Q4"] == original["Q4"]
    assert updated["Q5"] == original["Q5"]
    assert updated["text"] == original["text"]


def test_multiple_corrections_in_different_rows():
    rows = [_reviewed_row("chunk_one"), _reviewed_row("chunk_two", 0)]
    corrections = [
        _correction("chunk_one", "Q1", 1, 0),
        _correction("chunk_two", "Q4", 0, 1),
    ]

    updated, targets = apply_corrections(rows, corrections)

    assert updated[0]["Q1"] == "0"
    assert updated[1]["Q4"] == "1"
    assert len(targets) == 2


def test_incorrect_expected_old_label_is_rejected():
    with pytest.raises(ValueError, match="Expected old label mismatch"):
        apply_corrections(
            [_reviewed_row("chunk_one")],
            [_correction("chunk_one", expected_old_label=0)],
        )


def test_unknown_correction_chunk_id_is_rejected():
    with pytest.raises(ValueError, match="Unknown chunk IDs"):
        apply_corrections(
            [_reviewed_row("chunk_one")],
            [_correction("chunk_unknown")],
        )


@pytest.mark.parametrize(
    ("corrections", "message"),
    [
        ([_correction("chunk_one", question="Q6")], "invalid question"),
        (
            [_correction("chunk_one", new_label=2)],
            "labels must be integer 0 or 1",
        ),
        (
            [
                _correction("chunk_one"),
                _correction("chunk_one"),
            ],
            "Duplicate correction target",
        ),
    ],
)
def test_invalid_correction_files_are_rejected(
    tmp_path,
    corrections,
    message,
):
    correction_path = tmp_path / "corrections.json"
    _write_json(correction_path, corrections)

    with pytest.raises(ValueError, match=message):
        read_corrections(correction_path)


def test_correction_rejects_empty_cell():
    with pytest.raises(ValueError, match="Cannot correct unreviewed cell"):
        apply_corrections(
            [_row("chunk_one")],
            [_correction("chunk_one")],
        )


def test_invalid_correction_causes_no_partial_file_modification(tmp_path):
    csv_path = tmp_path / "review.csv"
    correction_path = tmp_path / "corrections.json"
    rows = [_reviewed_row("chunk_one"), _reviewed_row("chunk_two")]
    _write_csv(csv_path, rows)
    original_bytes = csv_path.read_bytes()
    _write_json(
        correction_path,
        [
            _correction("chunk_one", "Q1", 1, 0),
            _correction("chunk_two", "Q2", 0, 1),
        ],
    )

    with pytest.raises(ValueError, match="Expected old label mismatch"):
        update_corrections_csv(csv_path, correction_path)

    assert csv_path.read_bytes() == original_bytes


def test_cli_rejects_combining_batch_and_correction_modes(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "apply_annotations.py",
            "annotations.json",
            "--corrections",
            "corrections.json",
        ],
    )

    with pytest.raises(SystemExit) as error:
        parse_args()

    assert error.value.code == 2
