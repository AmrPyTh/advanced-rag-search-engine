# Portfolio demo script

Target duration: 60–90 seconds.

## Recording setup

Use the publication-safe offline UI smoke mode from `STREAMLIT.md`. Keep the sidebar warning visible: **Synthetic offline demo backend — no retrieval or Gemini request.** The displayed answer is a deterministic fixture, not a new live generation.

Do not show terminals containing environment values, local filesystem paths, account dashboards, or private source text.

## Script

**0–10 seconds — Open the application**

“This is my Advanced RAG Search Engine: a local FastAPI and Streamlit application with Qdrant storage, grounded structured generation, citation validation, and explicit abstention handling.”

Point to the backend status and Qdrant label. State that this recording uses the synthetic offline demo backend.

**10–25 seconds — Explain retrieval modes**

“Quality Mode is the default. It unions dense top-30 and BM25 top-30 candidates, then reranks them with a local Cross-Encoder. Fast Mode uses dense retrieval alone for lower latency.”

Toggle the mode selector only; this does not submit a request.

**25–45 seconds — Show the response contract**

Enter a publication-safe example question and select **Generate Answer** once. The synthetic fixture makes no retrieval or Gemini request.

“The UI distinguishes validated answers and abstentions, resolves citations back to source metadata, exposes retrieved evidence, and reports latency and provider token usage.”

Expand **Source citations** and **Retrieved evidence**. Keep the synthetic disclosure visible.

**45–65 seconds — Show evaluation evidence**

Open **Evaluation dashboard**.

“On 25 held-out questions, the historical optimized SQLite pipeline improved Precision@10 by 29%, Recall@10 by 18%, and MRR@10 by 42% relative to dense retrieval. A separate ten-question answer evaluation achieved 87.5% correctness, with all citations supported in the evaluated sample.”

“These are small historical evaluations, not a general production-readiness claim, and the full held-out study was not rerun on Qdrant.”

**65–85 seconds — Close with architecture**

Show `docs/ARCHITECTURE.md` or the README architecture diagram.

“The system runs as separate non-root API and UI containers with internal Qdrant and persistent model/vector volumes. Only bounded evidence is sent to Gemini. The repository includes offline CI, reproducible corpus preparation, and 442 portable tests.”

## Live-demo budget if desired later

A genuine live version needs separate owner authorization for exactly:

- 1 production retrieval invocation.
- 1 Gemini generation request.
- No retry, fallback, model discovery, or token-count request.
- Free Tier only.

The recorded synthetic demonstration is sufficient for Phase K and must not be described as live generation.
