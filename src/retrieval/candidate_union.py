from __future__ import annotations

from collections.abc import Mapping, Sequence


def deduplicate_union(
    dense_results: Sequence[Mapping], bm25_results: Sequence[Mapping]
) -> list[dict]:
    merged: dict[str, dict] = {}
    for method, results in (("dense", dense_results), ("bm25", bm25_results)):
        seen = set()
        for rank, result in enumerate(results, start=1):
            chunk_id = result.get("chunk_id")
            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError("candidate chunk IDs must be non-empty strings")
            if chunk_id in seen:
                raise ValueError(f"duplicate {method} candidate: {chunk_id}")
            seen.add(chunk_id)
            item = merged.setdefault(
                chunk_id,
                {"chunk_id": chunk_id, "sources": [], "source_ranks": {}, "source_scores": {}},
            )
            item["sources"].append(method)
            item["source_ranks"][method] = rank
            item["source_scores"][method] = float(result.get("score", 0.0))
        
    for item in merged.values():
        item["original_rank"] = min(item["source_ranks"].values())
    return sorted(merged.values(), key=lambda item: (item["original_rank"], item["chunk_id"]))
