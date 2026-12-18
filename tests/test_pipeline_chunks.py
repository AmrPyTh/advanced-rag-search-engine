import numpy as np
import pytest

from src.ingestion import pipeline
from src.vector_store.sqlite_store import SQLiteVectorStore


class FakeEmbeddingModel:
    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([
            [1.0, 0.0] if "quantum" not in text.lower() else [0.0, 1.0]
            for text in texts
        ])


def test_process_pdf_chunks_cleans_and_semantically_chunks_pdf(monkeypatch):
    raw_document = {
        "document_id": "doc_test",
        "page_id": "page_test",
        "text": "Cats purr.\nCats are furry.\nQuantum circuits use qubits.",
        "metadata": {
            "filename": "Attention.pdf",
            "page_number": 1,
        },
    }
    monkeypatch.setattr(
        pipeline,
        "load_pdf",
        lambda _: [raw_document],
    )

    chunks = pipeline.process_pdf_chunks(
        "Attention.pdf",
        embedding_model=FakeEmbeddingModel(),
    )

    assert len(chunks) == 2
    assert "Cats purr." in chunks[0]["text"]
    assert "Quantum circuits" in chunks[1]["text"]
    assert chunks[0]["metadata"]["filename"] == "Attention.pdf"
    assert all(
        chunk["metadata"]["chunking_strategy"] == "semantic_v1"
        for chunk in chunks
    )


def test_process_pdf_chunks_rejects_unknown_strategy_before_loading(monkeypatch):
    def fail_if_loaded(_):
        raise AssertionError("PDF should not be loaded for an invalid strategy")

    monkeypatch.setattr(pipeline, "load_pdf", fail_if_loaded)

    with pytest.raises(ValueError, match="Unknown chunking strategy"):
        pipeline.process_pdf_chunks("Attention.pdf", strategy="unknown")


def test_process_and_store_pdf_chunks_embeds_and_persists_chunks(
    monkeypatch,
    tmp_path,
):
    raw_document = {
        "document_id": "doc_test",
        "page_id": "page_test",
        "text": "Cats purr. Quantum circuits use qubits.",
        "metadata": {"filename": "Attention.pdf", "page_number": 1},
    }
    model = FakeEmbeddingModel()
    store = SQLiteVectorStore(tmp_path / "vectors.db")
    monkeypatch.setattr(pipeline, "load_pdf", lambda _: [raw_document])

    chunks = pipeline.process_and_store_pdf_chunks(
        "Attention.pdf",
        vector_store=store,
        embedding_model=model,
    )

    assert len(chunks) == 2
    assert store.count() == 2
    result = store.search(model.encode(["quantum question"]), top_k=1)[0]
    assert "Quantum circuits" in result["text"]
    assert result["metadata"]["filename"] == "Attention.pdf"
