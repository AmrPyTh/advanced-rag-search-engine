# Phase I Docker implementation report

Date: 2026-12-15  
Status: passed

## Outcome

The FastAPI backend, Streamlit frontend, and Qdrant vector database now run as separated Linux containers under Docker Compose. Actual image builds, offline model-cache preparation, SQLite-to-Qdrant migration, service health checks, internal networking, vector equivalence, restart persistence, cold-stack recovery, and graceful shutdown were executed successfully.

No live Gemini generation, production RAG query, embedding regeneration, model download, SQLite mutation, or paid API activity occurred.

## Implemented deployment

- `Dockerfile.api`: Python 3.10 slim, CPU-only pinned ML dependencies, Uvicorn, non-root UID/GID 10001.
- `Dockerfile.ui`: separate minimal Streamlit/HTTP client image, non-root UID/GID 10001.
- `compose.yaml`: long-running `api`, `ui`, and internal-only pinned Qdrant; guarded one-shot model-cache and migration services; health-gated startup; loopback API/UI ports; persistent named volumes.
- `model-cache-init`: resolves exact existing host-cache revisions in offline mode, dereferences Windows cache links into a Linux-readable volume, normalizes copied permissions, and is idempotent.
- `qdrant-init`: reads SQLite through a read-only bind, migrates 350 stored vectors and payloads, uses deterministic IDs, regenerates no embeddings, and is idempotent.
- Runtime retrieval factories accept explicit container model paths while preserving the prior pinned local-cache behavior outside containers.
- The vector comparison utility now supports either embedded local Qdrant or a server URL.

## Runtime validation

Docker Engine 29.10.1, Docker Desktop 4.102.0, and Compose 5.8.1 were used with 4 CPUs and 5.79 GiB assigned to Docker. The built image sizes were 1,912,187,423 bytes for the API, 777,456,462 bytes for the UI, and 292,658,314 bytes for pinned Qdrant.

The first model-cache run initialized both pinned snapshots with zero downloads. Repeated and cold-restart runs reported both snapshots already initialized. API startup loaded the models as the non-root runtime user.

The first migration created `attention_chunks` with 350 unique points, 384-dimensional cosine vectors, and source digest `2e508fc00572167097656e19ddfb4687751404dfc3f33859689a61bc874e3d4c`. A repeat migration did not recreate the collection and retained exactly 350 points.

Direct server-mode compatibility compared three deterministic stored vectors at top 10. All three rankings, ID sets, and metadata matched SQLite. The maximum aligned score difference was `1.4430389405628574e-7`, below the `1e-6` tolerance.

The API returned healthy and ready, reported Qdrant server mode, and served OpenAPI docs. Streamlit returned HTTP 200 and `ok`; its internal request to `http://api:8000/ready` returned 200/true. External Gemini availability remained intentionally unverified.

One resource snapshot measured approximately 364.1 MiB for API, 43.8 MiB for UI, and 33.65 MiB for Qdrant. The Qdrant count remained 350 after a service restart. After a full `compose down` and cold `up`, both initializers remained idempotent, API/UI were healthy, and the count remained 350. The final stack was gracefully stopped without deleting either named volume.

## Corrective findings during validation

Actual runtime validation found and corrected two packaging issues:

1. File-launched initialization scripts needed `/app` on `PYTHONPATH` inside the backend image.
2. Host-cache copies needed Linux read/traverse permissions for the non-root API user, and the dense model path needed conversion to the string type expected by sentence-transformers 6.2.0.

Both corrections were covered by focused tests and the subsequent full runtime sequence.

## Tests and integrity

- Initial Docker/API/UI/Qdrant focus: 61 passed.
- Post-correction retrieval/API/deployment focus: 48 passed.
- Docker deployment unit tests: 10 passed.
- Complete maintained suite: 608 passed, 0 failed, 0 skipped in 114.69 seconds.
- Two unchanged informational warnings remain: a transitive OpenTelemetry deprecation and Qdrant local-mode exact-search notice.

Protected artifacts matched their authoritative hashes after implementation: Phase H, Phase G, Phase F, Phase E, and the SQLite database. The SQLite SHA-256 remained `6f3e455ef34c976c2984ca02888b5c521aecca455784929d5130d0e2bba187ab`.

## Security and limitations

The credential is injected only into the API runtime and was never printed, persisted, or placed in an image. API and UI use read-only root filesystems, all long-running services use non-root users, and all capabilities are dropped. Qdrant publishes no host port. API and UI bind only to loopback.

This remains a local portfolio deployment without public authentication or internet-facing hardening. The CPU-only backend image is intentionally substantial because it contains the pinned PyTorch and sentence-transformers runtime. Persistent volumes remain available for the next local start; `docker compose down -v` would delete them and was not executed.
