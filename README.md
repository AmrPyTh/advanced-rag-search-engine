# Advanced RAG Search Engine

## Project overview

Advanced RAG Search Engine is a portfolio implementation of retrieval-augmented generation for evidence-grounded question answering over a user-supplied PDF corpus. It combines local dense retrieval, lexical retrieval, Cross-Encoder reranking, bounded context construction, structured Gemini generation, citation validation, and explicit abstention handling behind FastAPI and Streamlit.

The project emphasizes reproducibility and evidence: retrieval and answer-generation results are reported with their evaluation scope, the production services run locally through Docker Compose, and CI uses synthetic fixtures without credentials, model downloads, or paid APIs.

The final Dockerized live demonstration confirmed Qdrant-backed retrieval, Gemini generation, a grounded Quality Mode answer, operational Fast Mode, and appropriate abstention. The owner accepted the project for portfolio publication with documented limitations: DEMO-02 returned a supported partial abstention instead of its frozen full-answer expectation, and only DEMO-01 completed through Streamlit submission while DEMO-02 and DEMO-03 used the Dockerized FastAPI endpoint. This is portfolio acceptance, not a claim that every original demonstration criterion passed.

## Key features

- Low-latency **Fast Mode** and higher-quality **Quality Mode**.
- Semantic chunking, with fixed-size and recursive alternatives also implemented.
- Qdrant server storage with an optional read-only SQLite retrieval backend.
- Local `all-MiniLM-L6-v2` embeddings and `ms-marco-MiniLM-L-6-v2` reranking.
- Context and full-input token budgets with deterministic evidence selection.
- Structured Gemini responses, citation resolution, grounding checks, and abstention policy.
- FastAPI health, readiness, metadata, and query endpoints.
- Streamlit query workflow and frozen evaluation dashboard.
- Separate non-root API/UI images, internal-only Qdrant, persistent volumes, and idempotent initialization.
- Offline GitHub Actions configuration with 442 portable tests.

## System architecture

The browser and retrieval components run locally. Only the bounded prompt and selected evidence are sent to the configured Gemini model when generation is eligible.

```mermaid
flowchart LR
    U[User browser] --> UI[Streamlit frontend]
    subgraph Local[Local Docker Compose environment]
        UI -->|HTTP| API[FastAPI backend]
        API --> RAG[RAG orchestrator]
        RAG --> E[Local embedding model]
        RAG --> R[Local Cross-Encoder]
        RAG --> Q[Qdrant server]
        RAG -. optional backend .-> S[Read-only SQLite]
        MC[(Persistent model cache)] --> E
        MC --> R
        QV[(Persistent Qdrant volume)] --> Q
    end
    RAG -->|bounded prompt and evidence| G[Gemini API]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete system, ingestion, and online pipeline diagrams.

## Document ingestion pipeline

The offline pipeline extracts PDF pages with PyMuPDF, normalizes text, preserves page/document metadata, deduplicates documents by content hash, chunks the text, embeds each chunk, and writes vectors plus provenance to SQLite. Fixed-size, recursive, and semantic chunking are implemented; the evaluated 350-chunk corpus used semantic chunking.

Source documents and derived vector stores are intentionally not published because redistribution permission was not established. The fresh-clone procedure below builds a local index from a legally obtained PDF and an exact local model snapshot.

## Advanced retrieval pipeline

Quality Mode retrieves 30 dense candidates and 30 BM25 candidates, forms a deterministic deduplicated union, scores the pool with the Cross-Encoder, and returns the best 10. Fast Mode uses only query embedding and dense vector search. Both modes return the same typed evidence contract to context construction.

## Fast Mode versus Quality Mode

| Mode | Retrieval path | Default use |
|---|---|---|
| Fast | Query embedding → dense vector search → top 10 | Interactive use where retrieval latency matters most |
| Quality | Dense top 30 + BM25 top 30 → union → Cross-Encoder → top 10 | Default mode when answer evidence quality matters most |

The historical held-out evaluation measured mean retrieval latency of **39.54 ms** for dense retrieval and **875.42 ms** for the optimized pipeline. Cross-Encoder inference is the dominant additional cost, so both modes remain available.

In the final live demonstration, Fast Mode executed successfully at the operational level using the Qdrant-backed dense-only path. For the positional-encoding question, however, the selected evidence did not include enough preceding context to explain the requested rationale. The model returned a cited, supported partial abstention rather than the frozen expected full answer; this limitation is preserved rather than relabeled as a pass.

## Grounded answer generation

Retrieved items pass through a context builder capped at 10 evidence items, a 2,000-token context budget, and a 4,000-token full-input budget. The prompt builder assigns source identifiers and requests a schema-constrained response from `gemini-3.6-flash` with a 512-token output allowance and low thinking level.

The production order is retrieval, context construction, prompt building, pre-generation evidence assessment, generation when eligible, citation validation, post-generation abstention assessment, and final structured-response validation.

## Citation and abstention mechanisms

The citation resolver accepts only source identifiers present in the constructed context and returns safe provenance: document, page, chunk, rank, and retrieval mode. The abstention policy can block generation when evidence is inadequate or validate a partial/full abstention when support is insufficient.

These controls reduce unsupported output; they do **not** guarantee hallucination-free operation or semantic correctness for arbitrary inputs.

## Evaluation methodology and results

### Retrieval

The authoritative historical evaluation used 25 held-out questions over 350 semantic chunks from the same document. Relevance labels were AI-assisted with targeted human adjudication.

| Metric | Dense Baseline | Optimized Pipeline | Relative Improvement |
|---|---:|---:|---:|
| Precision@10 | 12.40% | 16.00% | +29.03% |
| Recall@10 | 61.00% | 72.13% | +18.25% |
| MRR@10 | 0.5167 | 0.7324 | +41.76% |

These are historical **SQLite-based** results. Qdrant migration and limited deterministic exact-search compatibility were validated separately; the complete held-out evaluation was not rerun on Qdrant.

Multi-Query Retrieval was not adopted because its measured gains did not justify added complexity and latency. Standalone RRF fusion was also rejected as the final ranker: candidate union followed by the Cross-Encoder produced the approved ranking quality.

### Answer generation

Phase E evaluated 10 questions: 8 answerable and 2 unanswerable.

| Measure | Result |
|---|---:|
| Correctness | 87.50% |
| Required-element completeness | 67.71% |
| Evaluated faithfulness | 100% |
| Structural citation validity | 100% |
| Semantic citation support | 100% |
| Full-answer rate among answerable questions | 50.00% |
| Appropriate abstention | 2/2 |
| False-abstention rate | 12.50% |
| Operational success | 10/10 |
| Mean end-to-end latency | 14.19 s |

Outcomes were 4 full answers, 3 partial answers, 2 appropriate abstentions, 1 inappropriate abstention, and 0 operational failures. Correctness includes factually correct partial answers.

This was a small AI-assisted, source-based assessment without independent human verification. It does not establish broad production reliability.

## Technology stack

- Python 3.10, NumPy 2.2.6, PyMuPDF 1.28.2.
- PyTorch 2.14.1 CPU, Transformers 5.20.2, Sentence Transformers 6.2.0.
- `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- `cross-encoder/ms-marco-MiniLM-L-6-v2` revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`.
- BM25, Qdrant 1.20.4, SQLite, direct HTTPS Gemini provider integration.
- FastAPI 0.162.5, Pydantic 2.14.4, Uvicorn 0.54.0.
- Streamlit 1.65.0, HTTPX 0.29.0, pandas 2.3.3.
- Docker, Docker Compose, Pytest 9.2.0, Git, and GitHub Actions configuration.

## Repository structure

```text
.
├── src/                         # Application packages
│   ├── ingestion/               # PDF loading, cleanup, chunking, metadata
│   ├── retrieval/               # Dense, BM25, union, reranking, Qdrant
│   ├── context/                 # Evidence selection and token budgets
│   ├── prompting/               # Versioned grounded prompt construction
│   ├── generation/              # Gemini provider abstraction
│   ├── citations/               # Citation resolution and validation
│   ├── abstention/              # Insufficient-evidence policy
│   ├── validation/              # Final structured-response validation
│   ├── rag/                     # End-to-end orchestration
│   ├── api/                     # FastAPI service
│   └── ui/                      # Streamlit client
├── scripts/                     # Index, cache, migration, CI, smoke utilities
├── tests/                       # Maintained local and portable test scopes
├── docs/                        # Architecture, screenshots, and demo script
├── evaluation/results/          # Publication-safe aggregate evidence only
├── .github/workflows/ci.yml     # Offline CI configuration
├── Dockerfile.api
├── Dockerfile.ui
└── compose.yaml
```

## Prerequisites

- Git and Python 3.10.
- Docker Desktop with Linux containers and Docker Compose.
- Approximately 4 CPU cores, 6 GB allocated Docker memory, and 4 GB free Docker storage.
- A legally obtained source PDF.
- The two exact model revisions above in a Hugging Face hub cache.
- A Gemini API key for live generation, stored only in the environment or an untracked `.env`.

## Quick start with Docker Compose

A fresh clone needs a local SQLite corpus and model cache before Compose can initialize Qdrant. `docker compose up --build` alone is intentionally insufficient.

### 1. Clone and configure

```powershell
git clone https://github.com/<owner>/<repository>.git
Set-Location <repository>
Copy-Item .env.example .env
```

Edit the untracked `.env`: replace the Gemini placeholder, set `HF_CACHE_HOST_PATH` to the host Hugging Face `hub` directory, and leave `SQLITE_DB_PATH` pointing to the database prepared below.

### 2. Prepare Python and exact model snapshots

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-ingestion.txt
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41')"
.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/ms-marco-MiniLM-L-6-v2', revision='233902d25c440f23af6f7d6e94d2946bac0bee0a')"
```

Those two explicit commands download model files. Compose builds and runtime initialization never download models.

### 3. Prepare the local corpus

Obtain the intended PDF from an authorized source and save it as `data/raw/Attention.pdf`.

```powershell
$denseModel = .venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; print(snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', local_files_only=True))"
.venv\Scripts\python.exe scripts/build_sqlite_index.py `
  --pdf data/raw/Attention.pdf `
  --sqlite data/vector_store/attention.db `
  --dense-model $denseModel
```

The builder runs offline, refuses to overwrite a database, and emits no document text. It prepares a functional corpus; reproducing historical metrics additionally requires the exact historical source bytes and frozen evaluation protocol.

### 4. Start and verify

```powershell
docker compose --project-name advanced-rag config --quiet
docker compose --project-name advanced-rag build api ui
docker compose --project-name advanced-rag up -d
docker compose --project-name advanced-rag ps -a
```

Open Streamlit at `http://127.0.0.1:8501`, API docs at `http://127.0.0.1:8000/docs`, and readiness at `http://127.0.0.1:8000/ready`. The one-shot services copy exact cached models into a persistent volume and idempotently migrate SQLite vectors to internal Qdrant.

### 5. Stop without deleting state

```powershell
docker compose --project-name advanced-rag down
```

Do not add `-v` unless deleting both persistent volumes is intentional. See [DOCKER.md](DOCKER.md) for recovery and diagnostics.

## Local development setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-backend.txt
.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
```

See [API.md](API.md), [QDRANT.md](QDRANT.md), [STREAMLIT.md](STREAMLIT.md), and [DOCKER.md](DOCKER.md) for detailed operation.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Process liveness; no retrieval or provider call |
| GET | `/ready` | Local pipeline initialization status |
| GET | `/api/v1/info` | Safe public configuration and supported modes |
| POST | `/api/v1/query` | Execute one serialized RAG request |

The API is local-development-only and has no authentication layer.

## Testing and Continuous Integration

```powershell
.venv\Scripts\python.exe scripts/validate_repository.py
.venv\Scripts\python.exe scripts/run_portable_ci_tests.py
.venv\Scripts\python.exe -m pytest -q
```

The locally validated portable scope contains **442 tests**. The latest complete maintained local run contains **624 tests**. GitHub Actions is configured, but no passing badge is shown until an actual hosted run succeeds.

## Application screenshots and demonstration

The screenshots below are publication-reviewed captures from the actual Dockerized application. They show live backend readiness, Qdrant selection, the configured Gemini model, an actual Quality Mode answer with resolved citations, and the frozen historical evaluation dashboard.

| Live application | Live Quality answer and provenance | Live evaluation dashboard |
|---|---|---|
| ![Live Streamlit application overview](docs/images/live/live-application-overview.png) | ![Live Quality Mode answer and citations](docs/images/live/demo-01-quality.png) | ![Live frozen evaluation dashboard](docs/images/live/live-evaluation-dashboard.png) |

Only DEMO-01 completed through actual Streamlit submission. DEMO-02 and DEMO-03 were executed once through the Dockerized FastAPI endpoint after a non-consuming UI automation action was verified not to have reached the API. No Fast Mode or abstention screenshot is fabricated. The earlier synthetic smoke assets remain under `docs/images/` for offline UI-validation provenance and are clearly separate from the `docs/images/live/` captures.

See [docs/DEMO.md](docs/DEMO.md) for a 60–90 second recording script and disclosure language.

## Limitations and future improvements

- Retrieval results cover one document and same-document question generalization.
- Answer evaluation contains only 10 questions and uses AI-assisted assessment.
- Historical held-out metrics were not rerun on Qdrant.
- Quality Mode adds substantial CPU reranking latency.
- The final Fast Mode demonstration returned a supported partial abstention rather than the frozen expected complete answer.
- Only the Quality answer was captured through Streamlit submission; the Fast and abstention scenarios completed through FastAPI.
- API/UI are local-development-only: no public authentication, TLS termination, rate limiting, or multi-user load validation.
- Provider availability, quota, and model behavior remain external dependencies.
- Future work should expand multi-document/human evaluation, verify hosted CI, measure concurrent load, and add deployment authentication before public exposure.

## License

Original project code is available under the [MIT License](LICENSE), copyright 2026 Amr Khaled. This project license does not grant rights to third-party source documents, datasets, model weights, dependencies, or other materials governed by their own terms. Those assets are not automatically included in the publication candidate.
