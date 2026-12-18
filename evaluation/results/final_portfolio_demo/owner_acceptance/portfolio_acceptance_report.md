# Phase L.1 owner-approved portfolio acceptance

Date: 2026-12-16  
Decision: **Accepted for portfolio publication with documented limitations**

## Decision boundary

The owner accepts the completed Advanced RAG Search Engine application for portfolio publication despite the documented DEMO-02 mismatch. This is a portfolio acceptance decision; it does not assert that every frozen Phase L.1 demonstration criterion passed, does not revise the original report, and does not retroactively mark DEMO-02 as successful.

The original Phase L.1 manifest remains unchanged at SHA-256 `7178eec4858f493172524c7a05d8feb90295617e8c6c0b97e032bf8082538c28` with status `incomplete_due_demo_02_acceptance_mismatch`.

## Preserved demonstration outcomes

| Scenario | Original outcome | Portfolio interpretation |
|---|---|---|
| DEMO-01 | Passed — validated grounded Quality answer | Accepted successful live demonstration evidence |
| DEMO-02 | Acceptance mismatch — supported partial abstention instead of expected full answer | Fast Mode was operationally successful, but retrieved evidence was insufficient for a complete answer; mismatch remains preserved |
| DEMO-03 | Passed — appropriate abstention without fabricated citations | Accepted successful abstention evidence |

Only DEMO-01 completed through actual Streamlit submission. DEMO-02 and DEMO-03 executed once through the Dockerized FastAPI endpoint. No Fast Mode or abstention screenshot was fabricated.

## Runtime accounting

This acceptance phase executed no retrieval, generation, model discovery, `countTokens`, retry, fallback, experiment, or optimization request. Cumulative accounting remains:

- Production retrieval invocations: **39**.
- Gemini generation attempts: **28**.

## Publication-safe assets

The following previously reviewed actual live captures are adopted in the README:

- `docs/images/live/live-application-overview.png` — live Dockerized application readiness, Qdrant backend, and configured Gemini model.
- `docs/images/live/demo-01-quality.png` — actual Quality Mode answer with resolved citations.
- `docs/images/live/live-evaluation-dashboard.png` — actual application dashboard preserving the historical SQLite/Qdrant disclosure.

The README explicitly distinguishes these assets from the retained synthetic offline smoke captures. It preserves the Fast completeness limitation, the frontend/API execution boundary, the small evaluation scope, historical SQLite metrics, and the absence of a comprehensive production-readiness claim.

## MIT license

`LICENSE` contains the standard MIT License for original project code, copyright 2026 Amr Khaled. The README states that this license does not grant rights to third-party documents, datasets, model weights, dependencies, or other materials under separate terms. Restricted source documents, derived stores, model caches, private runtime evidence, credentials, and local paths remain excluded from the publication candidate.

## Validation

- Focused documentation/publication tests: **17 passed**, 0 failed.
- Portable offline CI scope: **442 passed**, 0 failed.
- Full maintained regression suite: **625 passed**, 0 failed, 0 skipped.
- Warnings: 2 known warnings (FastAPI telemetry deprecation and Qdrant local exact-search notice).
- Documentation guard: passed.
- SQLite `quick_check`: `ok`; full `integrity_check`: `ok`.
- Protected Phase E–K and original Phase L.1 evidence checksums: unchanged.
- Additional live invocations: zero.

The repository publication guard and secret scan are rerun after this acceptance record is included. Their final outcomes and the final acceptance manifest checksum are recorded in the sealed acceptance manifest.

## Repository status

The application is accepted as a portfolio project with the documented limitations above and is ready for owner-controlled Phase L.2 publication preparation. This record does not create a remote, stage files, commit, push, or publish the repository.
