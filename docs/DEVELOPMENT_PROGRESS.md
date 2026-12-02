# BYTE — Development Progress Tracker

## Latest Baseline

- **Repository**: `https://github.com/ayush09-15/byte-rag`
- **Latest merged PR**: **PR #27** — *"Add remaining work plan and development progress tracker"*
- **Latest `main` commit**: `2c164e4` (merges `f6a13e2` from `docs/remaining-work-plan`)
- **Active branch**: `feat/phase1-live-validation-fixes`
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

- **Backend test suite (`feat/phase1-live-validation-fixes`)**: `385 passed, 6 skipped` (6 pre-existing external-dataset integration tests skipped unless explicitly enabled).
- **Live Q1 & Q2 validation**: Completed and verified against `POST /api/v1/investigate` + `../mwi_dataset` (documented in `docs/LIVE_INVESTIGATION_VALIDATION.md`).
- **Frontend baseline (`frontend/`)**: `npm --prefix frontend run typecheck` passes cleanly (`0` errors).
- **Note on local port `8000`**: An older user-started `uvicorn` process (`PID 58561`, started `00:45` without `--reload`) was still listening on port `8000`; live Phase 1 validation ran against a fresh updated instance on `127.0.0.1:8001` (later stopped). Restarting the port `8000` server is recommended once this PR merges.

---

## Current & Remaining Tasks

- **Completed up to Task 0**: PR #27 (`docs/remaining-work-plan`) merged into `main`.
- **Current task**: **Phase 1 (Tasks 1.1, 1.2, 1.3)** — Live investigation validation + targeted log diversity / `<log_aggregates>` / forensic detail prompt fixes (`PR opened` on `feat/phase1-live-validation-fixes`).
- **Next task (after PR merge)**: **Phase 2 — Task 2.1**: Integrate deterministic CSV retrieval (`gifting_events.csv`, `payment_gateway.csv`) cleanly with `InvestigationOrchestrator` + offline regression tests.
- **Remaining phases**:
  - **Phase 2**: CSV retrieval integration (Task 2.1), broader SQL/log coverage audit (Task 2.2), and clickable citation evidence metadata in `InvestigateResponse` (Task 2.3).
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

1. Review and merge the `feat/phase1-live-validation-fixes` PR into `main`.
2. Restart any older local `uvicorn` instance running on port `8000` (started without `--reload` before PR #26/#28) once `main` is updated.
3. Pull updated `main` and begin **Phase 2 — Task 2.1 (Deterministic CSV Event Retrieval Integration)**.
