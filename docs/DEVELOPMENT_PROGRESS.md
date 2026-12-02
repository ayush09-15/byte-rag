# BYTE — Development Progress Tracker

## Latest Baseline

- **Repository**: `https://github.com/ayush09-15/byte-rag`
- **Latest merged PR**: **PR #26** — *"Improve investigation retrieval and answer grounding"*
- **Latest `main` commit**: `b35bf37` (merges `55a1d48` from `feat/investigation-grounding`)
- **Active planning branch**: `docs/remaining-work-plan`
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

- **Backend test suite on `main` (`b35bf37`)**: `383 passed, 6 skipped` (6 pre-existing external-dataset integration tests skipped unless explicitly enabled).
- **Frontend baseline (`frontend/`)**: `npm --prefix frontend run typecheck` passes cleanly (`0` errors).
- **Running services**: Backend FastAPI server is currently **not running** (`127.0.0.1:8000` unreachable).

---

## Current & Remaining Tasks

- **Current task**: **Task 0** — Repository sync verification & Remaining Work Plan PR (`docs/remaining-work-plan`).
- **Next task (after PR merge)**: **Phase 1 — Task 1.1 & Task 1.2**: Start FastAPI server locally and run live validation against `POST /api/v1/investigate` for Sample Question 1 (AetherStream `CR-208` / `PAY-8801` KYC exception) and Sample Question 2 (`s3://mwi-staging-webrtc-sdk-01` exposure), documenting results in `docs/LIVE_INVESTIGATION_VALIDATION.md`.
- **Remaining phases**:
  - **Phase 1**: Live Q1 & Q2 validation + targeted retrieval/grounding fixes (if uncovered).
  - **Phase 2**: CSV deterministic retrieval integration (`gifting_events.csv`, `payment_gateway.csv`), broader SQL/log coverage audit, and clickable citation metadata in `InvestigateResponse`.
  - **Phase 3**: React investigation chat workspace, structured answer breakdown, clickable citation inspector, and full UX state handling.
  - **Phase 4**: Frontend ↔ FastAPI end-to-end integration verification.
  - **Phase 5**: Documentation overhaul (`README.md`, `docs/architecture.md`, demo guide) and final release QA.

---

## Known Limitations

- **No semantic entailment verification**: Answer grounding verifies exact syntax and retrieved-citation allowlist membership on claims, conflicts, and inline tokens, and blocks unsupported raw prose—however, it does not prove semantic entailment between a claim sentence and its cited record.
- **CSV retrieval not yet wired into orchestrator**: `csv_events.py` loads and validates `gifting_events.csv` and `payment_gateway.csv`, but live retrieval in `InvestigationOrchestrator` does not query CSV logs yet.
- **Citation preview payload missing from API response**: `InvestigateResponse.citations` returns citation IDs only (`list[str]`), without the underlying `Evidence` text/metadata needed for rich clickable citation inspection in the UI.
- **Frontend UI is still foundation-only**: `frontend/src/App.tsx` renders backend health status only and is not yet connected to `POST /api/v1/investigate`.
- **Docs behind code**: `README.md`, `docs/architecture.md`, and `docs/evaluation.md` still describe the initial foundation milestone.

---

## Next Action

1. Review and merge the `docs/remaining-work-plan` PR into `main`.
2. Pull updated `main`, start the local backend server, and begin **Phase 1 (Task 1.1 & Task 1.2: Live Investigation Validation for Q1 and Q2)**.
