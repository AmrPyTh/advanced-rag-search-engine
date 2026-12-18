# Streamlit frontend

The frontend is a local-development client for the FastAPI backend. It communicates exclusively over HTTP and does not import or initialize retrieval, vector-store, embedding, reranking, Gemini, or RAG pipeline components.

## Install

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
```

## Start the backend

Qdrant is the portfolio default:

```powershell
$env:VECTOR_STORE_BACKEND = 'qdrant'
$env:QDRANT_MODE = 'local'
$env:QDRANT_LOCAL_PATH = 'data/vector_store/qdrant'
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

The API process—not Streamlit—requires `GEMINI_API_KEY` for live queries. See `QDRANT.md` for migration and SQLite selection.

## Start Streamlit

In a second terminal:

```powershell
$env:RAG_API_BASE_URL = 'http://127.0.0.1:8000'
.venv\Scripts\python.exe -m streamlit run src/ui/app.py `
  --server.address 127.0.0.1 `
  --server.port 8501 `
  --server.headless true `
  --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501`.

Optional frontend variables:

- `RAG_API_BASE_URL` — defaults to `http://127.0.0.1:8000`.
- `RAG_UI_CONNECT_TIMEOUT_SECONDS` — defaults to 5.
- `RAG_UI_READ_TIMEOUT_SECONDS` — defaults to 120, allowing for observed generation latency.

The client performs no automatic retry or backend fallback.

## Workflow

1. Confirm that the sidebar reports the API as healthy and locally ready.
2. Select Quality Mode (default) or Fast Mode.
3. Enter a question or use an example button to populate the input.
4. Explicitly select **Generate Answer**.
5. Review the outcome, answer, citations, evidence provenance, latency, and token usage.
6. Open the evaluation tab to view frozen historical retrieval and answer-generation results.

Example buttons populate the input only. Mode changes, tab navigation, and normal Streamlit reruns never submit a query.

## Offline UI smoke mode

For interface testing without retrieval or Gemini:

```powershell
.venv\Scripts\python.exe -m scripts.run_api_mock_smoke --host 127.0.0.1 --port 8765
$env:RAG_API_BASE_URL = 'http://127.0.0.1:8765'
.venv\Scripts\python.exe -m streamlit run src/ui/app.py --server.address 127.0.0.1 --server.port 8501
```

## Evaluation disclosures

- Retrieval metrics cover 25 held-out questions from the same indexed document.
- Retrieval results are historical SQLite-based results and were not reproduced on Qdrant.
- Answer metrics cover ten questions and use AI-assisted source-based assessment without independent human verification.
- Correctness includes correct partial answers; abstention correctness included two unanswerable questions.
- The dashboard is not a production-readiness claim and never runs retrieval or generation.

## Security and deployment limitations

The frontend and backend are local-development-only. They do not implement authentication, TLS termination, CSRF deployment controls, or unrestricted public-network hardening. Untrusted answers and metadata are rendered through Streamlit primitives without raw HTML. The frontend has no need for `GEMINI_API_KEY` or `QDRANT_API_KEY`. See `DOCKER.md` for the validated container configuration.
