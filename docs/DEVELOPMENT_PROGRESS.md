# BYTE — Development Progress Tracker

## Latest Baseline

- **Repository**: `https://github.com/ayush09-15/byte-rag`
- **Latest merged PR**: **PR #28** — *"Validate live investigations and preserve log download diversity"*
- **Latest `main` commit**: `11f0dd1` (merges `8d8c33c` from `feat/phase1-live-validation-fixes`)
- **Active branch**: `feat/csv-retrieval`
- **Pinecone index status**: `byte-semantic-evidence`, namespace `mwi`, dimension `1536`, expected vectors `1,288`

---

## Completed Features

- FastAPI + Pydantic v2 backend foundation, configuration loader (`REPO_ROOT` / `../mwi_dataset`), and health endpoints (`/health`, `/api/v1/health`).
- React 19 + Vite 6 + TypeScript + Tailwind CSS v4 frontend foundation with Vite dev proxy.
- Dataset profiling & schema validation across all 5 MWI modalities (`documents`, `emails` + attachments, `slack`, `logs`/CSVs, `database/mwi_enterprise.db`).
- Deterministic ingestion & chunking pipeline with canonical `Evidence` schema and exact citation formatting.
- Gemini & Cohere embedding providers and Pinecone vector store integration (`byte-semantic-evidence`, namespace `mwi`).
- Read-only SQLite investigation engine (`SQLiteReadOnlyInvestigator`).
- Deterministic log investigation engine (`LogInvestigator`).
- Semantic retriever (`SemanticRetriever`) with single-query vector reuse (`embed_query` / `search_with_vector`).
- Multi-source orchestrator (`InvestigationOrchestrator`) with target-aware SQL entity ordering/follow-up and quality-aware semantic modality coverage.
- Cohere chat provider & provider factory (`create_chat_provider`).
- Grounded `AnswerGenerator` with:
  - Question-aware prompt evidence budgeting
  - Citation-backed `conflicts_or_gaps` validation
  - Deterministic final `answer` construction from validated claims (no raw prose bypass, no naive period splitting)
  - Inline claim-statement citation verification & inference-only `ANSWERED` -> `PARTIAL` downgrade
- End-to-end `InvestigationService` and FastAPI `POST /api/v1/investigate` endpoint with sanitized error responses.

---

## Verification & Test Results

- **Backend test suite (`feat/csv-retrieval`)**: `391 passed, 6 skipped` (includes `test_csv_retriever.py`, orchestrator CSV routing/error tests, and sanitized API error tests).
- **Live Q1 & Q2 validation**: Completed and verified in PR #28 (`docs/LIVE_INVESTIGATION_VALIDATION.md`).
- **Frontend baseline (`frontend/`)**: `npm --prefix frontend run typecheck` passes cleanly (`0` errors).

---

## Current & Remaining Tasks

- **Completed up to Phase 1**: PR #28 merged into `main` (`11f0dd1`).
- **Current task**: **Phase 2 — Task 2.1**: Deterministic CSV event retrieval (`CsvEventInvestigator` for `gifting_events.csv` & `payment_gateway.csv`, wired into `InvestigationOrchestrator`, `AnswerGenerator` `<log_aggregates>`, and API error sanitization) (`PR opened` on `feat/csv-retrieval`).
- **Next task (after PR merge)**: **Phase 2 — Task 2.2 / 2.3**: Audit broader SQL/log entity coverage and expose retrieved `Evidence` metadata on `InvestigateResponse` for clickable frontend citations.
- **Remaining phases**:
  - **Phase 2**: Tasks 2.2 & 2.3 (broader entity correlation audit + clickable citation evidence payload).
  - **Phase 3**: React investigation chat workspace, structured answer breakdown, clickable citation inspector, and full UX state handling.
  - **Phase 4**: Frontend ↔ FastAPI end-to-end integration verification.
  - **Phase 5**: Documentation overhaul (`README.md`, `docs/architecture.md`, demo guide) and final release QA.

---

## Known Limitations

- **No semantic entailment verification**: Answer grounding checks exact retrieved citation allowlist membership and prevents unsupported raw prose bypass, without proving semantic entailment.
- **Citation preview payload missing from API response**: `InvestigateResponse.citations` returns citation IDs only (`list[str]`); Task 2.3 will add retrieved `Evidence` excerpts for clickable UI inspection.
- **Frontend UI is still foundation-only**: `frontend/src/App.tsx` renders backend health status only and is not yet connected to `POST /api/v1/investigate`.
- **Docs behind code**: `README.md`, `docs/architecture.md`, and `docs/evaluation.md` still describe the initial foundation milestone.

---

## Next Action

1. Review and merge the `feat/csv-retrieval` PR into `main`.
2. Pull updated `main` and proceed to **Phase 2 — Task 2.3 (Expose Retrieved Citation Metadata in Investigation API)** + Task 2.2 audit so the frontend can immediately support clickable citations.
