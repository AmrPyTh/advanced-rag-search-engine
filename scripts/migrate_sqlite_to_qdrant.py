from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models

from src.retrieval.qdrant_vector_store import (
    DISTANCE, VECTOR_DIMENSION, point_id_for_chunk, validate_collection,
)
from src.retrieval.vector_store_factory import DEFAULT_COLLECTION


def read_sqlite_chunks(path: Path) -> list[dict]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite vector store not found: {resolved}")
    with sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            "SELECT chunk_id, document_id, page_id, text, metadata_json, "
            "embedding, embedding_dimension FROM chunks ORDER BY chunk_id"
        ).fetchall()
    if not rows:
        raise ValueError("SQLite corpus is empty")
    chunks, seen = [], set()
    for row in rows:
        chunk_id = row["chunk_id"]
        if chunk_id in seen:
            raise ValueError(f"duplicate SQLite chunk ID: {chunk_id}")
        seen.add(chunk_id)
        if row["embedding_dimension"] != VECTOR_DIMENSION:
            raise ValueError(f"incompatible embedding dimension for chunk: {chunk_id}")
        vector = np.frombuffer(row["embedding"], dtype=np.float32).copy()
        if vector.size != VECTOR_DIMENSION or not np.isfinite(vector).all():
            raise ValueError(f"invalid stored embedding for chunk: {chunk_id}")
        metadata = json.loads(row["metadata_json"])
        if int(metadata.get("page_number", 0)) <= 0:
            raise ValueError(f"invalid page metadata for chunk: {chunk_id}")
        chunks.append({
            "chunk_id": chunk_id,
            "document_id": row["document_id"],
            "page_id": row["page_id"],
            "text": row["text"],
            "metadata": metadata,
            "vector": vector,
        })
    return chunks


def ensure_collection(client: QdrantClient, collection_name: str) -> bool:
    if client.collection_exists(collection_name):
        validate_collection(client, collection_name)
        return False
    client.create_collection(
        collection_name,
        vectors_config=models.VectorParams(size=VECTOR_DIMENSION, distance=DISTANCE),
        on_disk_payload=True,
    )
    validate_collection(client, collection_name)
    return True


def _all_existing(client: QdrantClient, collection_name: str):
    records, offset = [], None
    while True:
        batch, offset = client.scroll(
            collection_name, limit=256, offset=offset,
            with_payload=True, with_vectors=False,
        )
        records.extend(batch)
        if offset is None:
            return records


def migrate(
    sqlite_path: Path,
    client: QdrantClient,
    collection_name: str = DEFAULT_COLLECTION,
    *,
    batch_size: int = 64,
) -> dict:
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    chunks = read_sqlite_chunks(sqlite_path)
    source_ids = {row["chunk_id"] for row in chunks}
    created = ensure_collection(client, collection_name)
    existing = _all_existing(client, collection_name)
    for point in existing:
        payload = point.payload or {}
        chunk_id = payload.get("chunk_id")
        if chunk_id not in source_ids or str(point.id) != point_id_for_chunk(chunk_id):
            raise RuntimeError("collection contains an unrelated or incompatible point")
    for start in range(0, len(chunks), batch_size):
        points = []
        for row in chunks[start:start + batch_size]:
            points.append(models.PointStruct(
                id=point_id_for_chunk(row["chunk_id"]),
                vector=row["vector"].tolist(),
                payload={
                    "chunk_id": row["chunk_id"],
                    "document_id": row["document_id"],
                    "page_id": row["page_id"],
                    "text": row["text"],
                    "metadata": row["metadata"],
                },
            ))
        client.upsert(collection_name, points=points, wait=True)
    migrated = _all_existing(client, collection_name)
    migrated_ids = {str((point.payload or {}).get("chunk_id")) for point in migrated}
    if len(migrated) != len(chunks) or migrated_ids != source_ids:
        raise RuntimeError("migrated Qdrant corpus failed identity coverage verification")
    vector_digest = hashlib.sha256()
    for row in chunks:
        vector_digest.update(row["chunk_id"].encode("utf-8"))
        vector_digest.update(row["vector"].tobytes())
    return {
        "status": "passed",
        "collection_created": created,
        "collection": collection_name,
        "source_count": len(chunks),
        "migrated_count": len(migrated),
        "unique_chunk_ids": len(migrated_ids),
        "vector_dimension": VECTOR_DIMENSION,
        "distance": DISTANCE.value,
        "embeddings_regenerated": False,
        "source_vector_digest": vector_digest.hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate stored SQLite vectors to Qdrant")
    parser.add_argument("--sqlite", type=Path, default=Path("data/vector_store/attention.db"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local-path", type=Path)
    mode.add_argument("--url")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.local_path:
        args.local_path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(args.local_path.resolve()))
    else:
        client = QdrantClient(
            url=args.url,
            api_key=os.environ.get("QDRANT_API_KEY") or None,
        )
    try:
        report = migrate(args.sqlite, client, args.collection, batch_size=args.batch_size)
    finally:
        client.close()
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
