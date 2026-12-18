import json
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np


class SQLiteVectorStore:
    """A small persistent vector store backed by SQLite."""

    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._create_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _create_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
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
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_document_id "
                "ON chunks(document_id)"
            )

    def upsert_chunks(
        self,
        chunks: Iterable[dict],
        embeddings: np.ndarray,
    ) -> int:
        chunks = list(chunks)
        vectors = np.asarray(embeddings, dtype=np.float32)

        if not chunks:
            if vectors.size:
                raise ValueError("embeddings must be empty when chunks are empty")
            return 0
        if vectors.ndim != 2:
            raise ValueError("embeddings must be a two-dimensional array")
        if len(chunks) != len(vectors):
            raise ValueError("chunks and embeddings must have the same length")
        if vectors.shape[1] == 0:
            raise ValueError("embeddings must have at least one dimension")
        if not np.isfinite(vectors).all():
            raise ValueError("embeddings must contain only finite values")

        rows = [
            (
                chunk["chunk_id"],
                chunk["document_id"],
                chunk["page_id"],
                chunk["text"],
                json.dumps(chunk["metadata"], ensure_ascii=False, sort_keys=True),
                vector.tobytes(),
                vectors.shape[1],
            )
            for chunk, vector in zip(chunks, vectors)
        ]

        with self._connect() as connection:
            connection.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, page_id, text, metadata_json,
                    embedding, embedding_dimension
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    document_id = excluded.document_id,
                    page_id = excluded.page_id,
                    text = excluded.text,
                    metadata_json = excluded.metadata_json,
                    embedding = excluded.embedding,
                    embedding_dimension = excluded.embedding_dimension
                """,
                rows,
            )

        return len(rows)

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS count FROM chunks").fetchone()
        return int(row["count"])

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        document_id: str | None = None,
    ) -> list[dict]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim == 2 and query.shape[0] == 1:
            query = query[0]
        if query.ndim != 1 or query.size == 0:
            raise ValueError("query_embedding must be a non-empty vector")
        if not np.isfinite(query).all():
            raise ValueError("query_embedding must contain only finite values")

        sql = "SELECT * FROM chunks WHERE embedding_dimension = ?"
        parameters: list[object] = [query.size]
        if document_id is not None:
            sql += " AND document_id = ?"
            parameters.append(document_id)

        with self._connect() as connection:
            rows = connection.execute(sql, parameters).fetchall()

        query_norm = np.linalg.norm(query)
        results = []
        for row in rows:
            vector = np.frombuffer(row["embedding"], dtype=np.float32)
            denominator = query_norm * np.linalg.norm(vector)
            score = float(np.dot(query, vector) / denominator) if denominator else 0.0
            results.append({
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "page_id": row["page_id"],
                "text": row["text"],
                "metadata": json.loads(row["metadata_json"]),
                "score": score,
            })

        results.sort(key=lambda result: result["score"], reverse=True)
        return results[:top_k]
