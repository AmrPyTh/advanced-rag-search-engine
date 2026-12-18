from __future__ import annotations

from collections.abc import Mapping
import math
import uuid

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models


VECTOR_DIMENSION = 384
DISTANCE = models.Distance.COSINE
POINT_NAMESPACE = uuid.UUID("f54bab1a-448c-54c5-8c42-1da9aedfb5fd")


def point_id_for_chunk(chunk_id: str) -> str:
    if not isinstance(chunk_id, str) or not chunk_id:
        raise ValueError("chunk_id must be a non-empty string")
    return str(uuid.uuid5(POINT_NAMESPACE, chunk_id))


def validate_collection(client: QdrantClient, collection_name: str) -> None:
    if not client.collection_exists(collection_name):
        raise RuntimeError(f"Qdrant collection does not exist: {collection_name}")
    vectors = client.get_collection(collection_name).config.params.vectors
    if not isinstance(vectors, models.VectorParams):
        raise RuntimeError("named or missing Qdrant vectors are incompatible")
    if vectors.size != VECTOR_DIMENSION or vectors.distance != DISTANCE:
        raise RuntimeError(
            f"incompatible Qdrant collection configuration: expected {VECTOR_DIMENSION}/Cosine"
        )


class QdrantVectorStore:
    def __init__(self, client: QdrantClient, collection_name: str, *, owns_client: bool = False):
        if not collection_name or not isinstance(collection_name, str):
            raise ValueError("collection_name must be a non-empty string")
        validate_collection(client, collection_name)
        self.client = client
        self.collection_name = collection_name
        self.owns_client = owns_client
        self._closed = False

    @classmethod
    def local(cls, path, collection_name: str) -> "QdrantVectorStore":
        return cls(QdrantClient(path=str(path)), collection_name, owns_client=True)

    @classmethod
    def server(
        cls, url: str, collection_name: str, *, api_key: str | None = None,
        timeout: int = 30,
    ) -> "QdrantVectorStore":
        return cls(
            QdrantClient(url=url, api_key=api_key, timeout=timeout),
            collection_name,
            owns_client=True,
        )

    @staticmethod
    def _query_vector(query_embedding) -> list[float]:
        query = np.asarray(query_embedding, dtype=np.float32)
        if query.ndim == 2 and query.shape[0] == 1:
            query = query[0]
        if query.ndim != 1 or query.size != VECTOR_DIMENSION or not np.isfinite(query).all():
            raise ValueError(f"query_embedding must be a finite {VECTOR_DIMENSION}-dimensional vector")
        return query.tolist()

    @staticmethod
    def _payload_row(payload: Mapping, score: float | None = None) -> dict:
        required = {"chunk_id", "document_id", "page_id", "text", "metadata"}
        if not required.issubset(payload):
            raise RuntimeError("Qdrant point payload is incompatible")
        metadata = payload["metadata"]
        if not isinstance(metadata, Mapping):
            raise RuntimeError("Qdrant point metadata is incompatible")
        row = {
            "chunk_id": str(payload["chunk_id"]),
            "document_id": str(payload["document_id"]),
            "page_id": str(payload["page_id"]),
            "text": str(payload["text"]),
            "metadata": dict(metadata),
        }
        if score is not None:
            if not math.isfinite(score):
                raise RuntimeError("Qdrant returned a non-finite score")
            row["score"] = float(score)
        return row

    def search(self, query_embedding, top_k=5, document_id=None):
        if self._closed:
            raise RuntimeError("Qdrant vector store is closed")
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        query_filter = None
        if document_id is not None:
            if not isinstance(document_id, str) or not document_id:
                raise ValueError("document_id must be a non-empty string when set")
            query_filter = models.Filter(must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
            ])
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=self._query_vector(query_embedding),
            query_filter=query_filter,
            search_params=models.SearchParams(exact=True),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        rows = [self._payload_row(point.payload or {}, point.score) for point in response.points]
        rows.sort(key=lambda row: (-row["score"], row["chunk_id"]))
        return rows

    def corpus(self) -> list[dict]:
        if self._closed:
            raise RuntimeError("Qdrant vector store is closed")
        rows, offset = [], None
        while True:
            records, offset = self.client.scroll(
                self.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            rows.extend(self._payload_row(record.payload or {}) for record in records)
            if offset is None:
                break
        rows.sort(key=lambda row: row["chunk_id"])
        if not rows:
            raise ValueError("vector-store corpus is empty")
        for row in rows:
            row["page_number"] = int(row["metadata"]["page_number"])
        return rows

    def close(self) -> None:
        if not self._closed and self.owns_client:
            self.client.close()
        self._closed = True
