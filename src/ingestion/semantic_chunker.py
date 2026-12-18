import hashlib
import re

import numpy as np

from src.embeddings.embedding_model import EmbeddingModel
from src.ingestion.chunker import tokenizer


CHUNK_SIZE = 200
SIMILARITY_THRESHOLD = 0.50
STRATEGY = "semantic_v1"
SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def calculate_adjacent_similarities(
    sentences: list[str],
    embedding_model: EmbeddingModel,
) -> np.ndarray:
    if len(sentences) < 2:
        return np.array([], dtype=np.float32)

    embeddings = np.asarray(embedding_model.encode(sentences))
    norms = np.linalg.norm(embeddings, axis=1)
    normalized = np.divide(
        embeddings,
        norms[:, np.newaxis],
        out=np.zeros_like(embeddings, dtype=np.float32),
        where=norms[:, np.newaxis] != 0,
    )

    return np.sum(
        normalized[:-1] * normalized[1:],
        axis=1,
    )


def detect_semantic_boundaries(
    similarities: np.ndarray,
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[int]:
    if not -1 <= threshold <= 1:
        raise ValueError("threshold must be between -1 and 1")

    return [
        index + 1
        for index, similarity in enumerate(similarities)
        if similarity < threshold
    ]


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    start = 0

    for match in SENTENCE_BOUNDARY_PATTERN.finditer(text):
        spans.append((start, match.end()))
        start = match.end()

    if start < len(text):
        spans.append((start, len(text)))

    return spans


def _token_count(text: str) -> int:
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
        )
    )


def _split_oversized_spans(
    text: str,
    spans: list[tuple[int, int]],
    chunk_size: int,
) -> list[tuple[int, int]]:
    result = []

    for start, end in spans:
        segment = text[start:end]
        encoded = tokenizer(
            segment,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        offsets = encoded["offset_mapping"]

        if len(offsets) <= chunk_size:
            result.append((start, end))
            continue

        for token_start in range(0, len(offsets), chunk_size):
            token_end = min(token_start + chunk_size, len(offsets))
            chunk_start = (
                start
                if token_start == 0
                else start + offsets[token_start][0]
            )
            chunk_end = (
                end
                if token_end == len(offsets)
                else start + offsets[token_end][0]
            )
            result.append((chunk_start, chunk_end))

    return result


def semantic_chunk_document(
    document: dict,
    embedding_model: EmbeddingModel | None = None,
    chunk_size: int = CHUNK_SIZE,
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if not -1 <= threshold <= 1:
        raise ValueError("threshold must be between -1 and 1")

    text = document["text"]
    if not text.strip():
        return []

    spans = _split_oversized_spans(
        text,
        _sentence_spans(text),
        chunk_size,
    )
    if not spans:
        return []

    if embedding_model is None:
        embedding_model = EmbeddingModel()

    sentences = [text[start:end].strip() for start, end in spans]
    similarities = calculate_adjacent_similarities(
        sentences,
        embedding_model,
    )
    boundaries = set(detect_semantic_boundaries(similarities, threshold))

    ranges = []
    current_start, current_end = spans[0]

    for index, (next_start, next_end) in enumerate(spans[1:], start=1):
        candidate = text[current_start:next_end]

        if index in boundaries or _token_count(candidate) > chunk_size:
            ranges.append((current_start, current_end))
            current_start = next_start

        current_end = next_end

    ranges.append((current_start, current_end))

    chunks = []
    for index, (start, end) in enumerate(ranges):
        chunk_text = text[start:end]
        chunk_hash = hashlib.sha256(
            (
                f"{document['page_id']}:{STRATEGY}:"
                f"{chunk_size}:{threshold}:{index}"
            ).encode("utf-8")
        ).hexdigest()

        chunks.append({
            "chunk_id": f"chunk_{chunk_hash}",
            "document_id": document["document_id"],
            "page_id": document["page_id"],
            "text": chunk_text,
            "metadata": {
                **document["metadata"],
                "chunk_index": index,
                "token_count": _token_count(chunk_text),
                "char_start": start,
                "char_end": end,
                "chunking_strategy": STRATEGY,
                "chunk_size": chunk_size,
                "semantic_threshold": threshold,
            },
        })

    return chunks


def semantic_chunk_documents(
    documents: list[dict],
    embedding_model: EmbeddingModel | None = None,
    chunk_size: int = CHUNK_SIZE,
    threshold: float = SIMILARITY_THRESHOLD,
) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if not -1 <= threshold <= 1:
        raise ValueError("threshold must be between -1 and 1")

    if embedding_model is None and any(
        document["text"].strip() for document in documents
    ):
        embedding_model = EmbeddingModel()

    chunks = []
    for document in documents:
        chunks.extend(
            semantic_chunk_document(
                document,
                embedding_model=embedding_model,
                chunk_size=chunk_size,
                threshold=threshold,
            )
        )

    return chunks
