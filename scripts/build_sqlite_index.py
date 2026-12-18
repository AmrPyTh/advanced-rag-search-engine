from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.embeddings.embedding_model import EmbeddingModel
from src.ingestion.pipeline import process_and_store_pdf_chunks
from src.vector_store.sqlite_store import SQLiteVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a local SQLite index from an owner-supplied PDF.")
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--sqlite", type=Path, required=True)
    parser.add_argument("--dense-model", type=Path, required=True)
    args = parser.parse_args()

    pdf = args.pdf.resolve()
    database = args.sqlite.resolve()
    model_path = args.dense_model.resolve()
    if not pdf.is_file():
        raise FileNotFoundError("source PDF is unavailable")
    if not model_path.is_dir():
        raise FileNotFoundError("dense model snapshot is unavailable")
    if database.exists():
        raise FileExistsError("refusing to overwrite an existing SQLite database")

    os.environ.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
    })
    database.parent.mkdir(parents=True, exist_ok=True)
    model = EmbeddingModel(str(model_path))
    store = SQLiteVectorStore(database)
    chunks = process_and_store_pdf_chunks(str(pdf), store, embedding_model=model)
    print(json.dumps({
        "status": "passed",
        "chunks": len(chunks),
        "database": database.name,
        "model_downloads": 0,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
