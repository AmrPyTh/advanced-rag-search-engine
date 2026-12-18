import hashlib
import json
import sqlite3

import numpy as np
import pytest

from evaluation.read_only_retrieval import (
    ReadOnlyDeterministicVectorStore,
    ReadOnlyRetrievalAdapter,
)


class FakeEmbeddingModel:
    def encode(self, texts):
        assert len(texts) == 1
        return np.array([[1.0, 0.0]], dtype=np.float32)


def _create_database(path):
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            page_id TEXT NOT NULL,
            text TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            embedding BLOB NOT NULL,
            embedding_dimension INTEGER NOT NULL
        )
        """
    )
    for chunk_id, vector in (
        ("chunk_b", np.array([1.0, 0.0], dtype=np.float32)),
        ("chunk_a", np.array([1.0, 0.0], dtype=np.float32)),
        ("chunk_c", np.array([0.0, 1.0], dtype=np.float32)),
    ):
        connection.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                chunk_id,
                "doc",
                "page_1",
                chunk_id,
                json.dumps({"page_number": 1}),
                vector.tobytes(),
                2,
            ),
        )
    connection.commit()
    connection.close()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_deterministic_tie_breaking_and_read_only_integrity(tmp_path):
    path = tmp_path / "vectors.db"
    digest = _create_database(path)
    adapter = ReadOnlyRetrievalAdapter(
        path,
        expected_sha256=digest,
        embedding_model=FakeEmbeddingModel(),
    )

    results = adapter.retrieve("query", top_k=3)

    assert [result["chunk_id"] for result in results] == [
        "chunk_a",
        "chunk_b",
        "chunk_c",
    ]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_database_connection_rejects_writes(tmp_path):
    path = tmp_path / "vectors.db"
    digest = _create_database(path)
    store = ReadOnlyDeterministicVectorStore(path, expected_sha256=digest)

    with store._connect() as connection, pytest.raises(sqlite3.OperationalError):
        connection.execute("DELETE FROM chunks")

    assert store.all_chunk_ids() == {"chunk_a", "chunk_b", "chunk_c"}
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_document_filtering_is_disabled(tmp_path):
    path = tmp_path / "vectors.db"
    digest = _create_database(path)
    store = ReadOnlyDeterministicVectorStore(path, expected_sha256=digest)

    with pytest.raises(ValueError, match="document filtering is disabled"):
        store.search(np.array([1.0, 0.0]), top_k=1, document_id="doc")
