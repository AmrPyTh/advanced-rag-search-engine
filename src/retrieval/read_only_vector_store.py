from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import numpy as np


class ReadOnlySQLiteVectorStore:
    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path).resolve()
        if not self.database_path.is_file():
            raise FileNotFoundError(f"vector-store database not found: {self.database_path}")

    def _connect(self):
        connection = sqlite3.connect(
            self.database_path.as_uri() + "?mode=ro", uri=True
        )
        connection.row_factory = sqlite3.Row
        return connection

    def search(self, query_embedding, top_k=5, document_id=None):
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim == 2 and query.shape[0] == 1:
            query = query[0]
        if query.ndim != 1 or query.size == 0 or not np.isfinite(query).all():
            raise ValueError("query_embedding must be a finite non-empty vector")
        sql = "SELECT * FROM chunks WHERE embedding_dimension = ?"
        parameters = [query.size]
        if document_id is not None:
            sql += " AND document_id = ?"
            parameters.append(document_id)
        with self._connect() as connection:
            rows = connection.execute(sql, parameters).fetchall()
        query_norm, results = np.linalg.norm(query), []
        for row in rows:
            vector = np.frombuffer(row["embedding"], dtype=np.float32)
            denominator = query_norm * np.linalg.norm(vector)
            score = float(np.dot(query, vector) / denominator) if denominator else 0.0
            results.append({
                "chunk_id": row["chunk_id"], "document_id": row["document_id"],
                "page_id": row["page_id"], "text": row["text"],
                "metadata": json.loads(row["metadata_json"]), "score": score,
            })
        results.sort(key=lambda row: (-row["score"], row["chunk_id"]))
        return results[:top_k]

    def corpus(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT chunk_id, document_id, page_id, text, metadata_json "
                "FROM chunks ORDER BY chunk_id"
            ).fetchall()
        if not rows:
            raise ValueError("vector-store corpus is empty")
        return [{
            "chunk_id": row["chunk_id"],
            "document_id": row["document_id"],
            "page_id": row["page_id"],
            "page_number": int(json.loads(row["metadata_json"])["page_number"]),
            "text": row["text"],
            "metadata": json.loads(row["metadata_json"]),
        } for row in rows]

    def close(self) -> None:
        # Connections are request-scoped context managers; there is no retained handle.
        return None
