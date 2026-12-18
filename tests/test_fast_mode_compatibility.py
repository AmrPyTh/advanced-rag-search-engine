import numpy as np
import json
import sqlite3
import pytest

from src.retrieval.dense_retriever import DenseRetrieverAdapter
from src.retrieval.read_only_vector_store import ReadOnlySQLiteVectorStore
from src.retrieval.retriever import Retriever


class Embedding:
    def encode(self, texts):
        return np.array([[1.0, 0.0]], dtype=np.float32)


class Store:
    def search(self, embedding, top_k, document_id=None):
        rows = [
            {"chunk_id": "a", "document_id": "d", "text": "A", "metadata": {"filename": "f.pdf", "page_number": 1}, "score": .9},
            {"chunk_id": "b", "document_id": "d", "text": "B", "metadata": {"filename": "f.pdf", "page_number": 2}, "score": .4},
        ]
        return rows[:top_k]


def test_fast_adapter_matches_existing_retriever_ids_scores_and_metadata():
    legacy = Retriever(Embedding(), Store())
    expected = legacy.retrieve("query", top_k=2, document_id="d", similarity_threshold=.5)
    actual = DenseRetrieverAdapter(legacy).retrieve(
        "query", result_limit=2, document_id="d", similarity_threshold=.5
    )
    assert [row.chunk_id for row in actual] == [row["chunk_id"] for row in expected]
    assert [row.score for row in actual] == [row["score"] for row in expected]
    assert actual[0].metadata == expected[0]["metadata"]
    assert actual[0].dense_source_rank == 1


def test_production_vector_store_is_read_only_and_deterministic(tmp_path):
    path = tmp_path / "vectors.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, document_id TEXT, page_id TEXT, text TEXT, metadata_json TEXT, embedding BLOB, embedding_dimension INTEGER)")
        for chunk_id in ("b", "a"):
            vector = np.array([1.0, 0.0], dtype=np.float32)
            connection.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)", (chunk_id, "d", "p1", chunk_id, json.dumps({"page_number": 1}), vector.tobytes(), 2))
    store = ReadOnlySQLiteVectorStore(path)
    assert [row["chunk_id"] for row in store.search(np.array([1.0, 0.0]), 2)] == ["a", "b"]
    with store._connect() as connection, pytest.raises(sqlite3.OperationalError):
        connection.execute("DELETE FROM chunks")
