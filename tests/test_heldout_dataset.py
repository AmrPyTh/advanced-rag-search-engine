import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HELDOUT = ROOT / "evaluation" / "heldout"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_heldout_questions_are_unique_and_balanced():
    with (HELDOUT / "heldout_questions.csv").open("r", encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 25
    assert len({row["question_id"] for row in rows}) == 25
    assert len({row["question"] for row in rows}) == 25
    categories = {category: sum(row["category"] == category for row in rows) for category in {row["category"] for row in rows}}
    assert categories == {"definition": 5, "mechanism": 5, "why": 5, "architecture": 5, "comparison": 5}
    assert (HELDOUT / "heldout_questions.csv").read_bytes().startswith(b"\xef\xbb\xbf")


def test_annotation_matrix_is_complete_unique_and_unreviewed():
    with (HELDOUT / "heldout_annotation_matrix.csv").open("r", encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 8750
    assert len({(row["question_id"], row["chunk_id"]) for row in rows}) == 8750
    assert len({row["question_id"] for row in rows}) == 25
    assert len({row["chunk_id"] for row in rows}) == 350
    assert all(row["relevance_label"] == "" for row in rows)
    assert all(row["annotation_status"] == "unreviewed" for row in rows)
    assert all(row["annotation_source"] == row["reviewer"] == row["review_notes"] == "" for row in rows)
    assert (HELDOUT / "heldout_annotation_matrix.csv").read_bytes().startswith(b"\xef\xbb\xbf")


def test_manifest_hashes_and_safety_flags_match():
    manifest = json.loads((HELDOUT / "heldout_manifest.json").read_text(encoding="utf-8"))
    assert manifest["question_set"]["questions"] == 25
    assert manifest["annotation_matrix"]["pairs"] == 8750
    assert manifest["annotation_matrix"]["relevance_labels_filled"] == 0
    assert manifest["selection_policy"] == {"retrieval_rankings_used": False, "cross_encoder_scores_used": False, "ground_truth_labels_generated": False}
    for filename, expected in manifest["artifacts"].items():
        assert _sha(HELDOUT / filename) == expected


def test_no_exact_overlap_with_development_or_historical_questions():
    with (HELDOUT / "heldout_questions.csv").open("r", encoding="utf-8-sig", newline="") as source:
        heldout = {row["question"].casefold() for row in csv.DictReader(source)}
    development = json.loads((ROOT / "evaluation" / "development_questions.json").read_text(encoding="utf-8"))
    existing = {row["question"].casefold() for row in development["candidates"]}
    existing |= {
        "what is multi-head attention?",
        "what is scaled dot-product attention?",
        "why does the transformer use positional encoding?",
        "what are the main components of the transformer encoder?",
        "what is the purpose of residual connections and layer normalization?",
    }
    assert heldout.isdisjoint(existing)
