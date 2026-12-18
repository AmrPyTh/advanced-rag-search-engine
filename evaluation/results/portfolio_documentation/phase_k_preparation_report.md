# Phase K documentation and portfolio preparation report

Date: 2026-12-15  
Status: passed with disclosed visual-inspection limits

## Documentation created and updated

`README.md` was rebuilt as the professional repository entry point with all 18 requested sections. It documents actual production behavior, evaluation scope, direct dependency/model versions, repository layout, fresh-clone data preparation, Compose operation, API endpoints, tests, screenshots, and limitations.

Created:

- `docs/ARCHITECTURE.md` with the three primary Mermaid diagrams.
- `docs/DEMO.md` with a 60–90 second recording script and explicit synthetic/live disclosures.
- Three actual Streamlit screenshots under `docs/images/`.
- `scripts/capture_portfolio_screenshots.mjs` for deterministic local screenshot capture.
- `scripts/validate_documentation.py` and `tests/test_documentation.py`.

Updated:

- `README.md`, `STREAMLIT.md`, `.gitignore`, and the publication validator.
- The offline mock backend and UI to show a visible synthetic-demo warning.
- Backend requirements to pin the already validated Transformers 5.20.2 dependency explicitly.

## Architecture and evaluation content

The diagrams cover local/external component boundaries, persistent storage, all three implemented chunking strategies, Fast and Quality retrieval branches, and the exact RAG stage order. Multi-Query Retrieval and standalone RRF are identified as rejected experiments and are not depicted as active production components.

The README includes the authoritative 25-question SQLite retrieval metrics and their latency trade-off, plus the ten-question Phase E answer metrics and outcome distribution. It explicitly states that the full held-out evaluation was not reproduced on Qdrant, correctness includes correct partial answers, the assessment was small and AI-assisted, and the system is not guaranteed hallucination-free or production reliable.

## Fresh-clone setup

The setup now makes every prerequisite explicit. Users must legally obtain the PDF, cache the two exact model revisions, build a non-overwriting local SQLite index, configure an untracked credential, and then allow the Compose initializers to copy models and migrate vectors into internal Qdrant.

The Phase K isolated-clone simulation copied only 164 Git-eligible files. Repository/documentation guards and all 442 portable tests passed without ignored datasets, vector stores, model caches, or credentials. Functional setup is documented; exact historical-metric reproduction still requires the historical source bytes and frozen protocols and is not implied.

## Visual inspection and screenshots

The Windows computer-use helper failed initialization twice, including its required reset/retry. The available in-app browser helper failed for the same sandbox-refresh reason. Actual screenshots were therefore captured from the live local Streamlit server with the installed Edge browser through its headless DevTools protocol at 1440×1000.

The inspected application used the deterministic mock API and displayed a persistent warning: “Synthetic offline demo backend — no retrieval or Gemini request.” The main layout, question input, mode control, backend readiness, Qdrant label, synthetic answer, citation/evidence expanders, latency, token usage, and frozen evaluation dashboard were visually checked and readable. No credential, local path, restricted source text, or live response appears.

Captured screenshots:

- `docs/images/application-overview.png`
- `docs/images/answer-and-citations.png`
- `docs/images/evaluation-dashboard.png`

Error and abstention presentation remain covered by Streamlit AppTest but were not separately exercised in the browser capture. GitHub-hosted Mermaid rendering was not available and is not claimed; four Mermaid blocks passed local structural validation.

## Validation

- Documentation validator: passed 18 sections, four Mermaid blocks, local links, metrics, disclosures, commands, and three 1440×1000 PNGs.
- Focused documentation/UI/repository scope: 32 passed.
- Portable CI scope: 442 passed, 0 failed, two informational warnings.
- Expanded full maintained suite: 624 passed, 0 failed, 0 skipped in 44.68 seconds.
- Dependency compatibility: passed.
- Docker Compose configuration: passed.
- Publication guard and secret scan: passed.
- Fresh-clone simulation: passed repository guard, documentation guard, and 442 portable tests.
- Phase J, I, H, G, F, E, and SQLite protected hashes: unchanged.

The warnings remain the transitive OpenTelemetry deprecation and Qdrant local-mode exact-search notice.

## Publication and invocation status

Before adding Phase K evidence, the candidate contained 164 files totaling 882,438 bytes. No files are staged, no remote is configured, no commit or push was performed, and no license was selected.

Actual Gemini requests: 0. Production retrieval queries: 0. Paid operations: 0. The displayed answer and provenance are synthetic fixtures and are not represented as live generation.

## Remaining owner decisions and blockers

- Select a license if reuse rights should be granted.
- Approve the GitHub remote, repository visibility, staging, commit, and push.
- Verify the first hosted Actions run and GitHub Mermaid rendering.
- Supply legally obtained source/model data for production setup.
- If a genuine live recording is desired, separately approve the documented budget of one production retrieval invocation and one Gemini generation request, with no retries or fallback.
