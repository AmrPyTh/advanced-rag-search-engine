import numpy as np

from src.ingestion.semantic_chunker import (
    calculate_adjacent_similarities,
    semantic_chunk_document,
)


class FakeEmbeddingModel:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([
            [1.0, 0.0] if "quantum" not in text.lower() else [0.0, 1.0]
            for text in texts
        ])


def _document(text: str) -> dict:
    return {
        "document_id": "doc_test",
        "page_id": "page_test",
        "text": text,
        "metadata": {"page_number": 1},
    }


def test_semantic_chunking_splits_at_topic_change():
    text = (
        "Cats purr. Cats are furry. "
        "Quantum circuits use qubits."
    )

    chunks = semantic_chunk_document(
        _document(text),
        embedding_model=FakeEmbeddingModel(),
        chunk_size=200,
        threshold=0.5,
    )

    assert len(chunks) == 2
    assert "Cats purr." in chunks[0]["text"]
    assert "Quantum circuits" in chunks[1]["text"]
    assert "".join(chunk["text"] for chunk in chunks) == text
    assert all(
        chunk["metadata"]["chunking_strategy"] == "semantic_v1"
        for chunk in chunks
    )


def test_oversized_sentence_is_split_without_losing_text():
    text = (
        "alpha beta gamma delta epsilon zeta eta theta "
        "iota kappa lambda."
    )

    chunks = semantic_chunk_document(
        _document(text),
        embedding_model=FakeEmbeddingModel(),
        chunk_size=5,
        threshold=0.5,
    )

    assert len(chunks) > 1
    assert "".join(chunk["text"] for chunk in chunks) == text
    assert all(chunk["metadata"]["token_count"] <= 5 for chunk in chunks)


def test_adjacent_similarities_are_cosine_similarities():
    class UnnormalizedEmbeddingModel:
        def encode(self, texts: list[str]) -> np.ndarray:
            return np.array([[3.0, 0.0], [6.0, 0.0], [0.0, 2.0]])

    similarities = calculate_adjacent_similarities(
        ["first", "second", "third"],
        UnnormalizedEmbeddingModel(),
    )

    np.testing.assert_allclose(similarities, [1.0, 0.0])
