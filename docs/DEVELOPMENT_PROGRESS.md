# BYTE — Development Progress Tracker

## Latest Baseline

- **Repository**: `https://github.com/ayush09-15/byte-rag`
- **Latest merged PR**: **PR #29** — *"Add deterministic CSV event retrieval and orchestrator routing"*
- **Latest `main` commit**: `89f5c5e` (merges `cab9fff` from `feat/csv-retrieval`)
- **Active branch**: `feat/citation-details-api`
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

- **Backend test suite (`feat/citation-details-api`)**: `392 passed, 6 skipped` (adds `citation_details` API coverage without fabricating missing records).
- **Live Q1 & Q2 validation**: Completed and verified in PR #28 (`docs/LIVE_INVESTIGATION_VALIDATION.md`).
- **Frontend baseline (`frontend/`)**: `npm --prefix frontend run typecheck` passes cleanly (`0` errors).

---

## Current & Remaining Tasks

- **Completed up to Task 2.1**: PR #29 (`feat/csv-retrieval`) merged into `main` (`89f5c5e`).
- **Current task**: **Phase 2 — Task 2.3**: Expose `citation_details` (`CitationDetailResponse`) on `InvestigateResponse` backed strictly by `InvestigationResult.evidences` (`PR opened` on `feat/citation-details-api`).
- **Next task (after PR merge)**: **Phase 3 — Tasks 3.1 & 3.2**: Build the React investigation UI workspace, structured answer sections, clickable citation inspector, and full UX states.
- **Remaining phases**:
  - **Phase 2**: Optional broader non-Q1/Q2 log/SQL audit (`Task 2.2`).
  - **Phase 3**: React investigation workspace & clickable citation inspector (`Tasks 3.1 & 3.2`).
  - **Phase 4**: Frontend ↔ FastAPI end-to-end integration verification.
  - **Phase 5**: Documentation overhaul (`README.md`, `docs/architecture.md`, demo guide) and final release QA.

---

## Known Limitations

- **No semantic entailment verification**: Answer grounding checks exact retrieved citation allowlist membership and prevents unsupported raw prose bypass, without proving semantic entailment.
- **Frontend UI is still foundation-only**: `frontend/src/App.tsx` renders backend health status only and is not yet connected to `POST /api/v1/investigate`.
- **Docs behind code**: `README.md`, `docs/architecture.md`, and `docs/evaluation.md` still describe the initial foundation milestone.

---

## Next Action

1. Review and merge the `feat/citation-details-api` PR into `main`.
2. Pull updated `main` and begin **Phase 3 (React Investigation UI & Clickable Citations)**.
