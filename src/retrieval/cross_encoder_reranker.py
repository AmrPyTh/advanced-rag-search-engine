from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import os
from pathlib import Path


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
BATCH_SIZE = 16
MAX_SEQUENCE_LENGTH = 512


def rank_scores(pool: Sequence[Mapping], scores: Sequence[float]) -> list[dict]:
    if not pool:
        raise ValueError("candidate pool must not be empty")
    if len(pool) != len(scores):
        raise ValueError("candidate and score counts differ")
    ranked = []
    for candidate, score in zip(pool, scores):
        value = float(score)
        if not math.isfinite(value):
            raise ValueError("Cross-Encoder scores must be finite")
        ranked.append({**candidate, "cross_encoder_score": value})
    ranked.sort(
        key=lambda item: (-item["cross_encoder_score"], item["original_rank"], item["chunk_id"])
    )
    for position, item in enumerate(ranked, start=1):
        item["reranked_position"] = position
    return ranked


class CrossEncoderReranker:
    def __init__(self, model=None):
        if model is None:
            try:
                from sentence_transformers import CrossEncoder
                configured = os.environ.get("CROSS_ENCODER_MODEL_PATH")
                if configured:
                    snapshot = Path(configured)
                    if not snapshot.is_dir():
                        raise RuntimeError("configured Cross-Encoder model path is unavailable")
                else:
                    from huggingface_hub import snapshot_download
                    snapshot = snapshot_download(
                        MODEL_NAME, revision=MODEL_REVISION, local_files_only=True
                    )
                model = CrossEncoder(
                    str(snapshot),
                    device="cpu",
                    max_length=MAX_SEQUENCE_LENGTH,
                    local_files_only=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    "failed to load the pinned Cross-Encoder from local files"
                ) from exc
        self.model = model

    def rerank(self, question: str, pool: Sequence[Mapping], metadata: Mapping[str, Mapping]) -> list[dict]:
        if not pool:
            raise ValueError("candidate pool must not be empty")
        pairs = []
        for candidate in pool:
            record = metadata.get(candidate["chunk_id"])
            if record is None or not isinstance(record.get("text"), str):
                raise ValueError(f"missing chunk metadata: {candidate['chunk_id']}")
            pairs.append((question, record["text"]))
        try:
            scores = self.model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False)
        except Exception as exc:
            raise RuntimeError("Cross-Encoder reranking failed") from exc
        return rank_scores(pool, scores)
