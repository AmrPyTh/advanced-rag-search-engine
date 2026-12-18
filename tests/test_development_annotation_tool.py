import csv
import hashlib
import json

import pytest

from evaluation.development_annotation_tool import (
    PRESERVED_COLUMNS,
    completion_report,
    generate_matrix_and_manifest,
    load_question_schema,
    read_matrix,
    update_matrix,
    validate_manifest,
)


def _write_source(path, count=4):
    fields = [*PRESERVED_COLUMNS, "Q1"]
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for index in range(count):
            writer.writerow({"chunk_id": f"chunk_{index}", "document_id": "doc", "page_number": str(index + 1), "text": f"text {index}", "Q1": "1"})


def _write_questions(path, count=15):
    categories = [f"category_{index}" for index in range(5)]
    candidates = []
    for category in categories:
        for number in range(count // 5):
            question_id = f"{category}_{number}"
            candidates.append({"id": question_id, "question": f"Question {question_id}?", "category": category, "expected_answer_outline": ["answer"], "supporting_evidence": [{"chunk_id": "chunk_0"}], "potential_ambiguity": "none", "estimated_difficulty": "easy", "quality_audit": {}})
    path.write_text(json.dumps({"candidates": candidates}), encoding="utf-8")


def _schema_files(tmp_path, rows=4):
    source = tmp_path / "source.csv"; questions = tmp_path / "questions.json"
    matrix = tmp_path / "matrix.csv"; manifest = tmp_path / "manifest.json"
    _write_source(source, rows); _write_questions(questions, 15)
    return source, questions, matrix, manifest


def test_matrix_generation_has_empty_labels_and_bom(tmp_path):
    source, questions, matrix, manifest = _schema_files(tmp_path)
    schema, generated = generate_matrix_and_manifest(source, questions, matrix, manifest, expected_rows=4, batch_size=1)
    rows = read_matrix(matrix, schema, expected_rows=4)
    assert matrix.read_bytes().startswith(b"\xef\xbb\xbf")
    assert all(row[q] == "" for row in rows for q in schema.question_ids)
    assert completion_report(generated, schema).unreviewed_decisions == 60


def test_duplicate_matrix_ids_and_invalid_labels_are_rejected(tmp_path):
    source, questions, matrix, manifest = _schema_files(tmp_path)
    schema, _ = generate_matrix_and_manifest(source, questions, matrix, manifest, expected_rows=4, batch_size=1)
    rows = list(csv.DictReader(matrix.open(encoding="utf-8-sig", newline="")))
    rows[1]["chunk_id"] = rows[0]["chunk_id"]
    with matrix.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=[*PRESERVED_COLUMNS, *schema.question_ids]); writer.writeheader(); writer.writerows(rows)
    with pytest.raises(ValueError, match="duplicate"):
        read_matrix(matrix, schema, expected_rows=4)
    rows[1]["chunk_id"] = "chunk_1"; rows[0][schema.question_ids[0]] = "2"
    with matrix.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=[*PRESERVED_COLUMNS, *schema.question_ids]); writer.writeheader(); writer.writerows(rows)
    with pytest.raises(ValueError, match="invalid"):
        read_matrix(matrix, schema, expected_rows=4)


def test_missing_matrix_columns_are_rejected(tmp_path):
    source, questions, matrix, manifest = _schema_files(tmp_path)
    schema, _ = generate_matrix_and_manifest(source, questions, matrix, manifest, expected_rows=4, batch_size=1)
    matrix.write_text("chunk_id\nchunk_0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected matrix columns"):
        read_matrix(matrix, schema, expected_rows=4)


def test_manifest_detects_overlap_and_coverage_errors(tmp_path):
    source, questions, matrix, manifest = _schema_files(tmp_path)
    schema, rows = generate_matrix_and_manifest(source, questions, matrix, manifest, expected_rows=4, batch_size=1)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["batches"] = payload["batches"] * 4
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="14 batches"):
        validate_manifest(manifest, [row["chunk_id"] for row in rows], schema)


def test_manifest_covers_all_350_chunks_in_order(tmp_path):
    source, questions, matrix, manifest = _schema_files(tmp_path, rows=350)
    schema, rows = generate_matrix_and_manifest(
        source, questions, matrix, manifest, expected_rows=350, batch_size=25
    )
    payload = validate_manifest(
        manifest, [row["chunk_id"] for row in rows], schema
    )
    assert len(payload["batches"]) == 14
    assert all(len(batch["chunk_ids"]) == 25 for batch in payload["batches"])


def test_unknown_question_in_annotations_is_rejected(tmp_path):
    source, questions, matrix, manifest = _schema_files(tmp_path)
    schema, _ = generate_matrix_and_manifest(source, questions, matrix, manifest, expected_rows=4, batch_size=1)
    annotations = tmp_path / "annotations.json"
    labels = {q: None for q in schema.question_ids}; labels["UNKNOWN"] = 1
    annotations.write_text(json.dumps([{"chunk_id": "chunk_0", "labels": labels}]), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown or missing questions"):
        update_matrix(matrix, questions, annotations_path=annotations, dry_run=True, expected_rows=4)


def test_dry_run_distinguishes_empty_zero_and_preserves_file(tmp_path):
    source, questions, matrix, manifest = _schema_files(tmp_path)
    schema, _ = generate_matrix_and_manifest(source, questions, matrix, manifest, expected_rows=4, batch_size=1)
    original = matrix.read_bytes(); annotations = tmp_path / "annotations.json"
    labels = {q: None for q in schema.question_ids}; labels[schema.question_ids[0]] = 0
    annotations.write_text(json.dumps([{"chunk_id": "chunk_0", "labels": labels}]), encoding="utf-8")
    changed, report = update_matrix(matrix, questions, annotations_path=annotations, dry_run=True, expected_rows=4)
    assert changed == 1 and report.negative_decisions == 1 and report.unreviewed_decisions == 59
    assert matrix.read_bytes() == original


def test_field_correction_rejects_stale_value_and_is_atomic(tmp_path):
    source, questions, matrix, manifest = _schema_files(tmp_path)
    schema, _ = generate_matrix_and_manifest(source, questions, matrix, manifest, expected_rows=4, batch_size=1)
    annotations = tmp_path / "annotations.json"; labels = {q: None for q in schema.question_ids}; labels[schema.question_ids[0]] = 0
    annotations.write_text(json.dumps([{"chunk_id": "chunk_0", "labels": labels}]), encoding="utf-8")
    update_matrix(matrix, questions, annotations_path=annotations, expected_rows=4)
    original = matrix.read_bytes(); corrections = tmp_path / "corrections.json"
    corrections.write_text(json.dumps([{"chunk_id": "chunk_0", "question_id": schema.question_ids[0], "expected_old_label": 1, "new_label": 0}]), encoding="utf-8")
    with pytest.raises(ValueError, match="Stale correction"):
        update_matrix(matrix, questions, corrections_path=corrections, expected_rows=4)
    assert matrix.read_bytes() == original


def test_duplicate_correction_target_is_rejected(tmp_path):
    source, questions, matrix, manifest = _schema_files(tmp_path)
    schema, _ = generate_matrix_and_manifest(source, questions, matrix, manifest, expected_rows=4, batch_size=1)
    corrections = tmp_path / "corrections.json"; item={"chunk_id":"chunk_0","question_id":schema.question_ids[0],"expected_old_label":0,"new_label":1}
    corrections.write_text(json.dumps([item, item]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate correction"):
        update_matrix(matrix, questions, corrections_path=corrections, expected_rows=4)


def test_unknown_annotation_chunk_id_is_rejected(tmp_path):
    source, questions, matrix, manifest = _schema_files(tmp_path)
    schema, _ = generate_matrix_and_manifest(
        source, questions, matrix, manifest, expected_rows=4, batch_size=1
    )
    annotations = tmp_path / "annotations.json"
    labels = {question_id: None for question_id in schema.question_ids}
    labels[schema.question_ids[0]] = 1
    annotations.write_text(
        json.dumps([{"chunk_id": "unknown", "labels": labels}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown chunk IDs"):
        update_matrix(
            matrix,
            questions,
            annotations_path=annotations,
            dry_run=True,
            expected_rows=4,
        )


def test_successful_field_level_correction_changes_only_target(tmp_path):
    source, questions, matrix, manifest = _schema_files(tmp_path)
    schema, _ = generate_matrix_and_manifest(
        source, questions, matrix, manifest, expected_rows=4, batch_size=1
    )
    annotations = tmp_path / "annotations.json"
    labels = {question_id: None for question_id in schema.question_ids}
    labels[schema.question_ids[0]] = 0
    annotations.write_text(
        json.dumps([{"chunk_id": "chunk_0", "labels": labels}]),
        encoding="utf-8",
    )
    update_matrix(matrix, questions, annotations_path=annotations, expected_rows=4)
    corrections = tmp_path / "corrections.json"
    corrections.write_text(
        json.dumps(
            [
                {
                    "chunk_id": "chunk_0",
                    "question_id": schema.question_ids[0],
                    "expected_old_label": 0,
                    "new_label": 1,
                }
            ]
        ),
        encoding="utf-8",
    )
    changed, report = update_matrix(
        matrix, questions, corrections_path=corrections, expected_rows=4
    )
    rows = read_matrix(matrix, schema, expected_rows=4)
    assert changed == 1 and report.positive_decisions == 1
    assert rows[0][schema.question_ids[0]] == "1"
    assert all(rows[0][question_id] == "" for question_id in schema.question_ids[1:])
