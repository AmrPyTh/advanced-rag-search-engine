from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3

from src.embeddings.embedding_model import EmbeddingModel
from src.retrieval.retriever import Retriever

from .bm25_index import BM25Index
from .cross_encoder_reranker import CrossEncoderReranker
from .dense_retriever import DenseRetrieverAdapter
from .quality_retriever import QualityRetriever
from .read_only_vector_store import ReadOnlySQLiteVectorStore
from .service import RetrievalService


DEFAULT_DATABASE = Path("data/vector_store/attention.db")


def load_corpus(database_path: str | Path) -> list[dict]:
    path = Path(database_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"vector-store database not found: {path}")
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute(
            "SELECT chunk_id, document_id, page_id, text, metadata_json "
            "FROM chunks ORDER BY chunk_id"
        ).fetchall()
    if not rows:
        raise ValueError("vector-store corpus is empty")
    documents = []
    for chunk_id, document_id, page_id, text, metadata_json in rows:
        metadata = json.loads(metadata_json)
        if "page_number" not in metadata:
            raise ValueError(f"missing page_number metadata: {chunk_id}")
        documents.append({
            "chunk_id": chunk_id, "document_id": document_id,
            "page_id": page_id, "page_number": int(metadata["page_number"]),
            "text": text, "metadata": metadata,
        })
    return documents


def create_retrieval_service(
    database_path: str | Path = DEFAULT_DATABASE,
    *, embedding_model=None, vector_store=None, reranker_factory=None,
) -> RetrievalService:
    path = Path(database_path)
    if embedding_model is None:
        configured = os.environ.get("DENSE_MODEL_PATH")
        if configured:
            dense_snapshot = Path(configured)
            if not dense_snapshot.is_dir():
                raise RuntimeError("configured Dense model path is unavailable")
        else:
            try:
                from huggingface_hub import snapshot_download
                dense_snapshot = snapshot_download(
                    "sentence-transformers/all-MiniLM-L6-v2",
                    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                    local_files_only=True,
                )
            except Exception as exc:
                raise RuntimeError("failed to locate the pinned Dense model locally") from exc
        embedding = EmbeddingModel(str(dense_snapshot))
    else:
        embedding = embedding_model
    store = vector_store or ReadOnlySQLiteVectorStore(path)
    dense = DenseRetrieverAdapter(Retriever(embedding, store))
    reranker_factory = reranker_factory or CrossEncoderReranker

    def quality_factory():
        documents = store.corpus()
        bm25 = BM25Index(documents, k1=1.5, b=0.75)
        return QualityRetriever(dense, bm25, reranker_factory(), documents)

    return RetrievalService(dense, quality_factory, resource=store)
