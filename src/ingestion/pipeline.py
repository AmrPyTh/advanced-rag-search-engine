from typing import Literal

from src.embeddings.embedding_model import EmbeddingModel
from src.ingestion.chunker import chunk_documents
from src.ingestion.document_loader import load_pdf
from src.ingestion.recursive_chunker import recursive_chunk_documents
from src.ingestion.semantic_chunker import semantic_chunk_documents
from src.ingestion.text_cleaner import clean_text
from src.vector_store.sqlite_store import SQLiteVectorStore


ChunkingStrategy = Literal["fixed", "recursive", "semantic"]


def process_pdf(file_path: str) -> list[dict]:

    documents = load_pdf(file_path)

    processed_documents = []

    for document in documents:

        cleaned_text = clean_text(document["text"])

        if not cleaned_text:
            continue

        processed_document = {
            **document,
            "text": cleaned_text
        }

        processed_documents.append(processed_document)

    return processed_documents


def process_pdf_chunks(
    file_path: str,
    strategy: ChunkingStrategy = "semantic",
    chunk_size: int = 200,
    chunk_overlap: int = 40,
    semantic_threshold: float = 0.50,
    embedding_model: EmbeddingModel | None = None,
) -> list[dict]:
    """Load and clean a PDF, then split its pages into chunks."""
    if strategy not in ("fixed", "recursive", "semantic"):
        raise ValueError(f"Unknown chunking strategy: {strategy}")

    documents = process_pdf(file_path)

    if strategy == "fixed":
        return chunk_documents(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    if strategy == "recursive":
        return recursive_chunk_documents(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    return semantic_chunk_documents(
        documents,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        threshold=semantic_threshold,
    )


def process_and_store_pdf_chunks(
    file_path: str,
    vector_store: SQLiteVectorStore,
    strategy: ChunkingStrategy = "semantic",
    chunk_size: int = 200,
    chunk_overlap: int = 40,
    semantic_threshold: float = 0.50,
    embedding_model: EmbeddingModel | None = None,
) -> list[dict]:
    """Process a PDF, embed its chunks, and persist them in the vector store."""
    if embedding_model is None:
        embedding_model = EmbeddingModel()

    chunks = process_pdf_chunks(
        file_path=file_path,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        semantic_threshold=semantic_threshold,
        embedding_model=embedding_model,
    )
    embeddings = embedding_model.encode([chunk["text"] for chunk in chunks])
    vector_store.upsert_chunks(chunks, embeddings)
    return chunks
