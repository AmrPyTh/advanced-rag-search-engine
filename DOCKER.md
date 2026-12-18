# Docker deployment

This Compose stack runs three long-lived services:

- `api`: the FastAPI RAG backend on `http://127.0.0.1:8000`
- `ui`: the Streamlit frontend on `http://127.0.0.1:8501`
- `qdrant`: Qdrant on the private Compose network only

Two one-shot services prepare persistent state before the API starts. `model-cache-init` copies the two pinned model snapshots from an existing host Hugging Face cache without network downloads. `qdrant-init` idempotently copies the 350 existing vectors and payloads from the read-only SQLite database without regenerating embeddings.

## Prerequisites

- Docker Desktop with Linux containers and Compose
- At least 4 CPU cores and 6 GB allocated to Docker
- About 4 GB of free Docker image/volume capacity
- The pinned model snapshots already present in the host Hugging Face hub cache
- A Gemini API key in the process environment or an uncommitted `.env` file

The validated images are CPU-only and target Linux `amd64`. Qdrant is pinned to `qdrant/qdrant:v1.20.4-unprivileged`.

## Configuration

Copy `.env.example` to `.env`, replace the credential placeholder, and set `HF_CACHE_HOST_PATH` to the existing host cache. Never commit `.env`.

PowerShell can use the existing Windows user environment without creating a file:

```powershell
$env:HF_CACHE_HOST_PATH = Join-Path $env:USERPROFILE '.cache\huggingface\hub'
```

Compose passes the credential only to `api`. It is not a build argument, image layer, UI variable, or Qdrant setting.

## Build and start

Validate configuration without rendering secrets:

```powershell
docker compose --project-name advanced-rag config --quiet
```

Build the separated images and start the stack:

```powershell
docker compose --project-name advanced-rag build api ui
docker compose --project-name advanced-rag up -d
docker compose --project-name advanced-rag ps -a
```

The initial start can take roughly a minute while the API loads both models from the named cache volume. No model download occurs during image build or startup.

Health checks:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8501/_stcore/health
```

API documentation is available at `http://127.0.0.1:8000/docs`.

## State, shutdown, and restart

`advanced-rag_qdrant_data` persists the collection and `advanced-rag_model_cache` persists the copied model snapshots. Normal shutdown preserves both:

```powershell
docker compose --project-name advanced-rag down
docker compose --project-name advanced-rag up -d
```

Do not add `-v` to `down` unless deleting the migrated collection and prepared model cache is intentional. Re-running either initializer is safe: the model initializer recognizes matching pinned revisions, and the Qdrant initializer upserts the same deterministic point IDs.

## Diagnostics

```powershell
docker compose --project-name advanced-rag logs --no-color api ui qdrant
docker compose --project-name advanced-rag ps -a
docker stats --no-stream advanced-rag-api-1 advanced-rag-ui-1 advanced-rag-qdrant-1
```

If `api` is live but not ready, confirm that both one-shot services exited with code 0, the host cache contains the exact pinned revisions, and Qdrant is healthy. The API intentionally uses offline model flags and will not repair a missing cache by downloading weights.

The deployment binds API and UI ports to loopback only. It is a local portfolio deployment, not a hardened public internet configuration.
