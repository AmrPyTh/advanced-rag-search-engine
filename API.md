# FastAPI backend

This API is intended for local development. It has no authentication layer and must not be exposed directly to an unrestricted public network.

## Environment

- Python 3.10 and the project `.venv`.
- Install `requirements-api.txt`.
- Set `GEMINI_API_KEY` in the process environment.
- The portfolio default is local Qdrant at `data/vector_store/qdrant`; set `VECTOR_STORE_BACKEND=sqlite` to use the original read-only SQLite store.
- Optional settings: `RAG_PROVIDER_TIMEOUT_SECONDS` and `RAG_QUESTION_MAX_LENGTH`.

The application never returns the credential or its value. Readiness validates local initialization only and does not call Gemini.

See `QDRANT.md` for migration, local/server configuration, and backend selection.

## Start locally

```powershell
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open Swagger UI at `http://127.0.0.1:8000/docs` or the OpenAPI document at `http://127.0.0.1:8000/openapi.json`.

## Endpoints

- `GET /health` — process liveness; performs no retrieval or generation.
- `GET /ready` — local pipeline initialization; does not assert provider availability.
- `GET /api/v1/info` — safe public configuration and supported retrieval modes.
- `POST /api/v1/query` — execute the existing RAG pipeline.

Example request:

```powershell
$body = @{ question = 'What is multi-head attention?'; mode = 'quality' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/v1/query -ContentType application/json -Body $body
```

Example response shape:

```json
{
  "answer": "A grounded answer.",
  "outcome": "validated_answer",
  "reason_code": "STRUCTURALLY_VALIDATED",
  "insufficient_evidence": false,
  "citations": [{
    "source_id": "S1",
    "chunk_id": "chunk-id",
    "document_id": "document-id",
    "source_filename": "Attention.pdf",
    "page_number": 5,
    "retrieval_rank": 1,
    "retrieval_mode": "quality"
  }],
  "evidence": [{
    "source_id": "S1",
    "chunk_id": "chunk-id",
    "document_id": "document-id",
    "source_filename": "Attention.pdf",
    "page_number": 5,
    "retrieval_rank": 1,
    "retrieval_mode": "quality"
  }],
  "retrieval_mode": "quality",
  "end_to_end_latency_ms": 1250.0,
  "token_usage": {
    "input_tokens": 1800,
    "output_tokens": 80,
    "thinking_tokens": null,
    "total_tokens": 1880
  },
  "generation_attempted": true,
  "abstention_origin": null
}
```

`mode` is either `quality` (the default) or `fast`. Questions are stripped, must be non-empty, and are limited to 2,000 characters. Evidence-based abstentions are successful HTTP responses. Provider rate limits, timeouts, unavailability, invalid upstream responses, and internal failures use distinct safe error statuses without stack traces.
