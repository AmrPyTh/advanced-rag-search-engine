from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np

from src.retrieval.qdrant_vector_store import QdrantVectorStore
from src.retrieval.read_only_vector_store import ReadOnlySQLiteVectorStore


def compare(
    sqlite_path: Path, qdrant_path: Path | None, collection: str, *,
    qdrant_url: str | None = None, top_k: int = 10,
) -> dict:
    resolved = sqlite_path.resolve()
    with sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute(
            "SELECT chunk_id, embedding FROM chunks ORDER BY chunk_id"
        ).fetchall()
    if len(rows) < 3:
        raise ValueError("compatibility comparison requires at least three stored vectors")
    sample = [rows[0], rows[len(rows) // 2], rows[-1]]
    sqlite_store = ReadOnlySQLiteVectorStore(resolved)
    if (qdrant_path is None) == (qdrant_url is None):
        raise ValueError("exactly one Qdrant location must be selected")
    qdrant_store = (
        QdrantVectorStore.local(qdrant_path.resolve(), collection)
        if qdrant_path is not None
        else QdrantVectorStore.server(qdrant_url, collection)
    )
    comparisons = []
    try:
        for query_chunk_id, blob in sample:
            query = np.frombuffer(blob, dtype=np.float32)
            expected = sqlite_store.search(query, top_k=top_k)
            actual = qdrant_store.search(query, top_k=top_k)
            expected_ids = [row["chunk_id"] for row in expected]
            actual_ids = [row["chunk_id"] for row in actual]
            score_differences = [
                abs(expected[index]["score"] - actual[index]["score"])
                for index in range(min(len(expected), len(actual)))
                if expected[index]["chunk_id"] == actual[index]["chunk_id"]
            ]
            expected_metadata = {row["chunk_id"]: row["metadata"] for row in expected}
            actual_metadata = {row["chunk_id"]: row["metadata"] for row in actual}
            comparisons.append({
                "query_chunk_id": query_chunk_id,
                "sqlite_ids": expected_ids,
                "qdrant_ids": actual_ids,
                "chunk_id_set_match": set(expected_ids) == set(actual_ids),
                "ranking_match": expected_ids == actual_ids,
                "metadata_match": expected_metadata == actual_metadata,
                "maximum_aligned_score_difference": max(score_differences, default=None),
            })
    finally:
        qdrant_store.close()
    return {
        "status": "passed" if all(
            item["ranking_match"] and item["metadata_match"]
            and item["maximum_aligned_score_difference"] is not None
            and item["maximum_aligned_score_difference"] <= 1e-6
            for item in comparisons
        ) else "failed",
        "method": "three deterministic stored vectors; exact Qdrant search; no embedding inference",
        "top_k": top_k,
        "score_tolerance": 1e-6,
        "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite", type=Path, default=Path("data/vector_store/attention.db"))
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--qdrant-path", type=Path)
    location.add_argument("--qdrant-url")
    parser.add_argument("--collection", default="attention_chunks")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    result = compare(
        args.sqlite, args.qdrant_path, args.collection,
        qdrant_url=args.qdrant_url, top_k=args.top_k,
    )
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result["status"] == "passed" else 2)


if __name__ == "__main__":
    main()
