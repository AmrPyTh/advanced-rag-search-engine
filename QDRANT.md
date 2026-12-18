# Qdrant vector-store integration

Qdrant is the portfolio default after local compatibility validation. SQLite remains fully supported and the original database stays read-only.

## Install

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-api.txt
```

## Migrate the existing vectors

The migration reads the stored 384-dimensional float32 embeddings from SQLite. It does not reprocess PDFs or call an embedding model.

```powershell
.venv\Scripts\python.exe -m scripts.migrate_sqlite_to_qdrant `
  --sqlite data/vector_store/attention.db `
  --local-path data/vector_store/qdrant `
  --collection attention_chunks
```

The command is idempotent. It rejects incompatible collection dimensions/distance and refuses collections containing unrelated points. It never deletes a collection.

## Backend selection

Local persistent Qdrant, the default:

```powershell
$env:VECTOR_STORE_BACKEND = 'qdrant'
$env:QDRANT_MODE = 'local'
$env:QDRANT_LOCAL_PATH = 'data/vector_store/qdrant'
$env:QDRANT_COLLECTION = 'attention_chunks'
```

Original SQLite backend:

```powershell
$env:VECTOR_STORE_BACKEND = 'sqlite'
$env:RAG_DATABASE_PATH = 'data/vector_store/attention.db'
```

Future Qdrant server or Docker Compose deployment:

```powershell
$env:VECTOR_STORE_BACKEND = 'qdrant'
$env:QDRANT_MODE = 'server'
$env:QDRANT_URL = 'http://127.0.0.1:6333'
$env:QDRANT_COLLECTION = 'attention_chunks'
# Set QDRANT_API_KEY only when the selected server requires it.
```

Optional `QDRANT_TIMEOUT_SECONDS` defaults to 30. Public API information reports only the backend and local/server mode; paths, URLs, and API keys are not exposed.

## Compatibility check

```powershell
.venv\Scripts\python.exe -m scripts.compare_vector_stores `
  --sqlite data/vector_store/attention.db `
  --qdrant-path data/vector_store/qdrant `
  --collection attention_chunks `
  --top-k 10
```

The check uses three deterministic stored vectors, not embedding inference. It compares exact Qdrant search against SQLite for chunk IDs, order, cosine scores, and metadata.

## Limitations

- Local persistent mode permits one process to own the storage directory. Use Qdrant server mode for multi-process deployment.
- Qdrant replaces only dense vector storage/search. BM25, candidate union, and Cross-Encoder reranking remain application-side.
- No automatic fallback occurs. A selected backend failure is explicit.
- Historical SQLite evaluation metrics were not rerun on Qdrant.
