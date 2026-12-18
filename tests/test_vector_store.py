import numpy as np
import pytest

from src.vector_store.sqlite_store import SQLiteVectorStore


def _chunk(chunk_id: str, document_id: str, text: str, page_number: int) -> dict:
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "page_id": f"page_{page_number}",
        "text": text,
        "metadata": {"filename": "sample.pdf", "page_number": page_number},
    }


def test_store_persists_metadata_and_returns_most_similar_chunk(tmp_path):
    database_path = tmp_path / "vectors.db"
    store = SQLiteVectorStore(database_path)
    chunks = [
        _chunk("chunk_cats", "doc_one", "Cats purr.", 1),
        _chunk("chunk_quantum", "doc_one", "Quantum circuits.", 2),
    ]

    assert store.upsert_chunks(chunks, np.array([[1, 0], [0, 1]])) == 2

    reopened_store = SQLiteVectorStore(database_path)
    results = reopened_store.search(np.array([0.9, 0.1]), top_k=1)

    assert reopened_store.count() == 2
    assert results[0]["chunk_id"] == "chunk_cats"
    assert results[0]["metadata"]["page_number"] == 1
    assert results[0]["score"] == pytest.approx(0.9938, abs=0.001)


def test_upsert_replaces_existing_chunk_instead_of_duplicating_it(tmp_path):
    store = SQLiteVectorStore(tmp_path / "vectors.db")
    original = _chunk("chunk_one", "doc_one", "old text", 1)
    updated = _chunk("chunk_one", "doc_one", "new text", 3)

    store.upsert_chunks([original], np.array([[1, 0]]))
    store.upsert_chunks([updated], np.array([[0, 1]]))

    assert store.count() == 1
    result = store.search(np.array([0, 1]), top_k=1)[0]
    assert result["text"] == "new text"
    assert result["metadata"]["page_number"] == 3


def test_store_rejects_mismatched_chunks_and_embeddings(tmp_path):
    store = SQLiteVectorStore(tmp_path / "vectors.db")

    with pytest.raises(ValueError, match="same length"):
        store.upsert_chunks(
            [_chunk("chunk_one", "doc_one", "text", 1)],
            np.empty((0, 2)),
        )
