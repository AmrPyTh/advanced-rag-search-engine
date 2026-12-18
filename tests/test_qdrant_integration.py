from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import uuid

import numpy as np
from fastapi.testclient import TestClient
import pytest
from qdrant_client import QdrantClient
from qdrant_client.http import models

from scripts.migrate_sqlite_to_qdrant import ensure_collection, migrate
from src.api.config import APISettings
from src.api.main import create_app
from src.retrieval.factory import create_retrieval_service
from src.retrieval.qdrant_vector_store import (
    QdrantVectorStore, VECTOR_DIMENSION, point_id_for_chunk, validate_collection,
)
from src.retrieval.vector_store_factory import VectorStoreConfig, create_vector_store


def vector(index: int) -> np.ndarray:
    value = np.zeros(VECTOR_DIMENSION, dtype=np.float32)
    value[index] = 1.0
    return value


def sqlite_fixture(path: Path) -> list[dict]:
    rows = []
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL, "
            "page_id TEXT NOT NULL, text TEXT NOT NULL, metadata_json TEXT NOT NULL, "
            "embedding BLOB NOT NULL, embedding_dimension INTEGER NOT NULL)"
        )
        for index, (chunk_id, document_id) in enumerate((
            ("chunk-a", "doc-1"), ("chunk-b", "doc-1"), ("chunk-c", "doc-2"),
        )):
            metadata = {
                "filename": "Attention.pdf", "page_number": index + 1,
                "total_pages": 3, "chunking_strategy": "synthetic",
                "chunk_index": index, "token_count": 2,
            }
            item = {
                "chunk_id": chunk_id, "document_id": document_id,
                "page_id": f"page-{index + 1}", "text": f"attention evidence {index}",
                "metadata": metadata, "vector": vector(index),
            }
            rows.append(item)
            connection.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                (chunk_id, document_id, item["page_id"], item["text"],
                 json.dumps(metadata), item["vector"].tobytes(), VECTOR_DIMENSION),
            )
    return rows


def migrated_store(tmp_path: Path):
    sqlite_path = tmp_path / "source.db"
    rows = sqlite_fixture(sqlite_path)
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    report = migrate(sqlite_path, client, "chunks", batch_size=2)
    return sqlite_path, rows, client, QdrantVectorStore(client, "chunks"), report


def test_collection_configuration_and_deterministic_qdrant_ids(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    try:
        assert ensure_collection(client, "chunks") is True
        assert ensure_collection(client, "chunks") is False
        validate_collection(client, "chunks")
        assert str(uuid.UUID(point_id_for_chunk("sha256-like-chunk-id"))) == point_id_for_chunk("sha256-like-chunk-id")
        assert point_id_for_chunk("x") == point_id_for_chunk("x")
    finally:
        client.close()


def test_incompatible_collection_fails_explicitly(tmp_path):
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    try:
        client.create_collection("bad", vectors_config=models.VectorParams(size=3, distance=models.Distance.DOT))
        with pytest.raises(RuntimeError, match="incompatible"):
            validate_collection(client, "bad")
    finally:
        client.close()


def test_migration_correctness_idempotency_and_metadata(tmp_path):
    sqlite_path, rows, client, store, report = migrated_store(tmp_path)
    try:
        assert report["source_count"] == report["migrated_count"] == 3
        assert report["vector_dimension"] == 384
        assert report["embeddings_regenerated"] is False
        second = migrate(sqlite_path, client, "chunks")
        assert second["collection_created"] is False
        assert client.count("chunks", exact=True).count == 3
        corpus = store.corpus()
        assert [row["chunk_id"] for row in corpus] == ["chunk-a", "chunk-b", "chunk-c"]
        assert corpus[0]["metadata"] == rows[0]["metadata"]
        assert corpus[0]["text"] == rows[0]["text"]
    finally:
        client.close()


def test_migration_refuses_unrelated_existing_points(tmp_path):
    sqlite_path = tmp_path / "source.db"
    sqlite_fixture(sqlite_path)
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    try:
        ensure_collection(client, "chunks")
        client.upsert("chunks", [models.PointStruct(
            id=str(uuid.uuid4()), vector=vector(0).tolist(),
            payload={"chunk_id": "unrelated"},
        )], wait=True)
        with pytest.raises(RuntimeError, match="unrelated"):
            migrate(sqlite_path, client, "chunks")
    finally:
        client.close()


def test_dense_search_document_filter_and_metadata(tmp_path):
    _, _, client, store, _ = migrated_store(tmp_path)
    try:
        result = store.search(vector(0), top_k=3)
        assert result[0]["chunk_id"] == "chunk-a"
        assert result[0]["score"] == pytest.approx(1.0, abs=1e-6)
        filtered = store.search(vector(0), top_k=3, document_id="doc-2")
        assert [row["chunk_id"] for row in filtered] == ["chunk-c"]
        assert filtered[0]["metadata"]["filename"] == "Attention.pdf"
    finally:
        client.close()


def test_similarity_threshold_and_fast_mode_integration(tmp_path):
    sqlite_path, _, client, store, _ = migrated_store(tmp_path)

    class Embedding:
        def encode(self, _): return np.asarray([vector(0)])

    try:
        service = create_retrieval_service(sqlite_path, embedding_model=Embedding(), vector_store=store)
        results = service.retrieve("attention", result_limit=3, mode="fast", similarity_threshold=0.5)
        assert [row.chunk_id for row in results] == ["chunk-a"]
        assert results[0].source_filename == "Attention.pdf"
        assert results[0].page_number == 1
    finally:
        client.close()


def test_quality_mode_preserves_candidate_union_and_citation_fields(tmp_path):
    sqlite_path, _, client, store, _ = migrated_store(tmp_path)

    class Embedding:
        def encode(self, _): return np.asarray([vector(0)])

    class Reranker:
        def rerank(self, _, pool, __):
            return [{**item, "cross_encoder_score": 10.0 - index, "reranked_position": index + 1}
                    for index, item in enumerate(pool)]

    try:
        service = create_retrieval_service(
            sqlite_path, embedding_model=Embedding(), vector_store=store,
            reranker_factory=Reranker,
        )
        results = service.retrieve("attention", result_limit=3, mode="quality")
        assert {row.chunk_id for row in results} == {"chunk-a", "chunk-b", "chunk-c"}
        assert all(row.candidate_sources for row in results)
        assert all(row.source_filename == "Attention.pdf" for row in results)
        assert all(row.page_number is not None for row in results)
    finally:
        client.close()


def test_tied_results_are_sorted_by_original_chunk_id(tmp_path):
    sqlite_path = tmp_path / "source.db"
    sqlite_fixture(sqlite_path)
    with sqlite3.connect(sqlite_path) as connection:
        connection.execute("UPDATE chunks SET embedding=? WHERE chunk_id='chunk-b'", (vector(0).tobytes(),))
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    try:
        migrate(sqlite_path, client, "chunks")
        result = QdrantVectorStore(client, "chunks").search(vector(0), top_k=3)
        assert [row["chunk_id"] for row in result[:2]] == ["chunk-a", "chunk-b"]
    finally:
        client.close()


def test_backend_configuration_and_selection(tmp_path):
    assert VectorStoreConfig.from_environment({}).backend == "qdrant"
    assert APISettings.from_environment({}).vector_store_backend == "qdrant"
    sqlite_path = tmp_path / "source.db"
    sqlite_fixture(sqlite_path)
    sqlite_store = create_vector_store(VectorStoreConfig(backend="sqlite", sqlite_path=sqlite_path))
    assert sqlite_store.corpus()[0]["chunk_id"] == "chunk-a"
    sqlite_store.close()

    client = QdrantClient(path=str(tmp_path / "qdrant"))
    migrate(sqlite_path, client, "chunks")
    client.close()
    qdrant_store = create_vector_store(VectorStoreConfig(
        backend="qdrant", qdrant_mode="local",
        qdrant_path=tmp_path / "qdrant", qdrant_collection="chunks",
    ))
    try:
        assert len(qdrant_store.corpus()) == 3
    finally:
        qdrant_store.close()


def test_environment_selection_has_no_automatic_fallback(tmp_path):
    config = VectorStoreConfig.from_environment({
        "VECTOR_STORE_BACKEND": "qdrant", "QDRANT_MODE": "local",
        "QDRANT_LOCAL_PATH": str(tmp_path / "missing"), "QDRANT_COLLECTION": "missing",
    })
    with pytest.raises(RuntimeError, match="does not exist"):
        create_vector_store(config)


def test_fastapi_info_reports_backend_without_sensitive_location():
    class Service:
        def close(self): pass

    settings = APISettings(vector_store_backend="qdrant", qdrant_mode="server", qdrant_url="https://secret-host")
    app = create_app(settings, service_factory=lambda _: Service())
    with TestClient(app) as api:
        body = api.get("/api/v1/info").json()
    assert body["vector_store_backend"] == "qdrant"
    assert body["qdrant_mode"] == "server"
    assert "secret-host" not in str(body)


def test_resource_lifecycle_closes_store(tmp_path):
    _, _, client, store, _ = migrated_store(tmp_path)
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.search(vector(0))
    client.close()
