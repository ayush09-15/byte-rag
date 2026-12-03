# BYTE — Remaining Work Action Plan

This document tracks all remaining development, validation, integration, and documentation work for **BYTE** (Multi-Source Enterprise Investigation Chatbot for RAG-Quest 2026), starting from the synchronized `main` baseline after **PR #26**.

## Status Legend

- **Not started** — Planned, work has not begun.
- **In progress** — Actively being designed or implemented.
- **Implemented** — Code or documentation written locally.
- **Tested** — Automated/manual checks run and passing.
- **PR opened** — Pushed to a feature branch and ready for review/merge.
- **Merged** — Merged into `main`.
- **Verified** — Merged and confirmed end-to-end against acceptance criteria.

---

## Completed Baseline Summary (Merged on `main` as of `2c164e4`)

All core backend ingestion, vector store, retrieval, synthesis, and API layers up through **PR #26** (`feat/investigation-grounding`, `55a1d48`) and **PR #27** (`docs/remaining-work-plan`, `2c164e4`) are merged into `main`:
- Project foundation, config (`Settings`, `REPO_ROOT`, `DATASET_DIR`), health routes, and frontend foundation (`App.tsx` health check).
- Dataset inventory and loaders: PDF/DOCX/MD/TXT, emails + attachments, Slack (`messages`, `channels`, `users`), plain-text/JSONL logs, and CSV event loader (`csv_events.py`).
- Deterministic chunking, Gemini & Cohere embeddings, Pinecone adapter & full corpus indexing (`byte-semantic-evidence`, namespace `mwi`, 1,288 vectors, dim 1536).
- Read-only SQLite investigator (`sqlite_store.py`), deterministic log investigator (`log_search.py`), semantic retriever (`semantic_search.py`), multi-source orchestrator (`orchestrator.py`), answer generator (`answer_generator.py`), Cohere chat provider, investigation service, and `POST /api/v1/investigate`.
- Retrieval & grounding improvements (PR #26): target-aware SQL prioritization, semantic modality relevance + query vector reuse, citation-backed `conflicts_or_gaps`, deterministic final `answer` construction from validated claims, inline statement citation validation, and inference-only status downgrade (`ANSWERED` -> `PARTIAL`).
- Verified backend test suite on `main`: **383 passed, 6 skipped** (expanded to **385 passed, 6 skipped** on `feat/phase1-live-validation-fixes`). Frontend `tsc -b --noEmit` passes.

---

## Remaining Work Backlog

### Task 0 — Synchronize Baseline & Create Remaining Work Plan
- **Status**: `Merged` (PR #27 merged at `2c164e4`)
- **Priority**: `P0 - Highest`
- **Dependencies**: PR #26 merged into `origin/main` (confirmed at `b35bf37`)
- **Files involved**:
  - `docs/REMAINING_WORK_PLAN.md`
  - `docs/DEVELOPMENT_PROGRESS.md`
- **Acceptance criteria**:
  - Local `main` synchronized with `origin/main`.
  - Complete status audit of backend, frontend, CSV retrieval, and API contracts.
  - Clear phased plan committed on a feature branch with PR link ready for merge.
- **Estimated effort**: Small (0.5 hr)

---

### Phase 1 — Live Investigation Validation (`P0 - Highest`)

#### Task 1.1 — Live Validation: Sample Question 1 (CR-208 / PAY-8801 KYC Exception)
- **Status**: `Verified` (merged in PR #28 at `11f0dd1`)
- **Priority**: `P0 - Highest`
- **Dependencies**: Task 0 merged; local FastAPI server running; valid `.env` credentials (`PINECONE_API_KEY`, `COHERE_API_KEY`, `DATASET_DIR`)
- **Files likely involved**:
  - `docs/LIVE_INVESTIGATION_VALIDATION.md` (new report)
  - Read-only inspection of `../mwi_dataset` records and `POST /api/v1/investigate` response
- **Acceptance criteria**:
  - Run Q1 once through `POST /api/v1/investigate` and inspect full JSON payload (`status`, `answer`, `supported_facts`, `inferences`, `conflicts_or_gaps`, `citations`, `route`, `selected_sources`, `source_outcomes`, `source_errors`).
  - Verify SQL records (`creators:CR-208`, `payouts:PAY-8801`, `employees:EMP-031`, `employees:EMP-040`), policy PDF (`MWI_Creator_Monetization_Policy_v4.pdf`), emails (`EM-0013`, `EM-0014`), and Slack (`SL-0158`, `SL-0159`, `SL-0196`–`SL-0198`) against actual dataset contents.
  - Confirm gross (`₹6,00,000`), fee (`₹1,80,000`), net (`₹4,20,000`), payment date (`2026-10-05`), requestor/approver, KYC gap, verified facts vs inferences, and citation accuracy.
  - Record all real gaps/unsupported claims in `docs/LIVE_INVESTIGATION_VALIDATION.md`.
- **Estimated effort**: Small–Medium (1–1.5 hrs)

#### Task 1.2 — Live Validation: Sample Question 2 (Public S3 Bucket Exposure)
- **Status**: `Verified` (merged in PR #28 at `11f0dd1`)
- **Priority**: `P0 - Highest`
- **Dependencies**: Task 1.1
- **Files likely involved**:
  - `docs/LIVE_INVESTIGATION_VALIDATION.md`
- **Acceptance criteria**:
  - Run Q2 once through `POST /api/v1/investigate` and inspect full JSON response.
  - Verify exact bucket (`s3://mwi-staging-webrtc-sdk-01`), both exposed files (`webrtc_sdk_v3_internal.tar.gz`, `payout_ledger_q3_2026.csv`), ACL change (`[LOG: cloud_acl_audit.json:7108]`), 45 anonymous `GET_OBJECT` events (`7219`–`7268`), remediation (`7275`), policy doc (`Cloud_Configuration_Standard.pdf`), Slack (`SL-0318`, `SL-0346`), and email (`EM-0041`, `EM-0048`) against `../mwi_dataset`.
  - Confirm impact is bounded strictly to retrieved evidence and document findings in `docs/LIVE_INVESTIGATION_VALIDATION.md`.
- **Estimated effort**: Small–Medium (1–1.5 hrs)

#### Task 1.3 — Targeted Retrieval or Grounding Fixes from Live Q1/Q2 Findings
- **Status**: `Verified` (merged in PR #28 at `11f0dd1`)
- **Priority**: `P0 - Highest`
- **Dependencies**: Tasks 1.1 & 1.2
- **Files likely involved**:
  - `backend/app/retrieval/orchestrator.py`
  - `backend/app/retrieval/sqlite_store.py` / `log_search.py` / `semantic_search.py`
  - `backend/app/generation/answer_generator.py`
  - Corresponding `backend/tests/test_*.py`
  - `docs/LIVE_INVESTIGATION_VALIDATION.md`
- **Acceptance criteria**:
  - Address only genuine retrieval/grounding defects proven by live Q1/Q2 JSON inspection.
  - Back every fix with offline regression tests before a single bounded live re-verification check.
  - Both Q1 and Q2 pass acceptance checks and are documented with evidence in `docs/LIVE_INVESTIGATION_VALIDATION.md`.
- **Estimated effort**: Medium (2–4 hrs, depending on findings)

---

### Phase 2 — Retrieval Completeness & API Evidence Support (`P1 - High`)

#### Task 2.1 — Deterministic CSV Event Retrieval Integration (`gifting_events.csv`, `payment_gateway.csv`)
- **Status**: `Verified` (merged in PR #29 at `89f5c5e`)
- **Priority**: `P1 - High`
- **Dependencies**: Phase 1 complete
- **Current finding**: `backend/app/ingestion/loaders/csv_events.py` loads and validates both CSVs (`SourceType.CSV`, `[LOG: <file>:<line>]`), but `LogInvestigator` currently rejects `.csv` files (`SUPPORTED_AUDIT_LOG_FILENAMES` excludes them) and `InvestigationOrchestrator` does not query CSV events.
- **Files likely involved**:
  - `backend/app/retrieval/csv_search.py` (or focused module alongside `log_search.py`)
  - `backend/app/retrieval/orchestrator.py`
  - `backend/tests/test_csv_event_loader.py` / `backend/tests/test_csv_retriever.py` / `backend/tests/test_investigation_orchestrator.py`
- **Acceptance criteria**:
  - Query `gifting_events.csv` (`creator_id`, `viewer_id`, `viewer_ip`) and `payment_gateway.csv` (`txn_id`, `gateway_ref`, `status`, `error_code`) deterministically without embedding CSV rows in Pinecone.
  - Preserve exact 1-based physical line `[LOG: filename:line_number]` citations and aggregations.
  - Integrate clean routing and `SourceOutcome` tracking in `InvestigationOrchestrator` with offline unit tests.
- **Estimated effort**: Medium (2–3 hrs)

#### Task 2.2 — Audit Broader Cross-Source Log & SQL Entity Coverage
- **Status**: `Not started`
- **Priority**: `P2 - Medium`
- **Dependencies**: Task 2.1
- **Files likely involved**:
  - `backend/app/retrieval/sqlite_store.py`
  - `backend/app/retrieval/log_search.py`
  - `backend/app/retrieval/orchestrator.py`
  - Associated retrieval tests
- **Acceptance criteria**:
  - Verify `auth_access.log`, `moderation_audit.log`, `rtmp_ingest.log`, and SQLite lookups (`incidents`, `transactions`, `dmca_strikes`, `fraud_overrides`) correlate cleanly for `INC-*`, IP addresses, and creator/employee queries without regressing Q1/Q2.
- **Estimated effort**: Medium (2–3 hrs)

#### Task 2.3 — Expose Retrieved Citation Metadata for Clickable UI Inspection
- **Status**: `Verified` (merged in PR #30 at `198e9b1`)
- **Priority**: `P1 - High`
- **Dependencies**: Phase 1 complete (needed before clickable citations in Phase 3)
- **Current finding**: `InvestigateResponse` (`backend/app/schemas/investigate.py`) currently returns `citations: list[str]` (identifiers only), whereas `InvestigationServiceResult.investigation.evidences` holds the full `Evidence` (`source_type`, `source_file`, `source_record_id`, `content`, `timestamp_utc`, `citation`).
- **Files likely involved**:
  - `backend/app/schemas/investigate.py`
  - `backend/app/api/routes/investigate.py`
  - `backend/tests/test_investigate_api.py`
- **Acceptance criteria**:
  - Add a backward-compatible evidence/citation details field (e.g. `evidence_details` or `citation_details` keyed/matched by `citation`) populated strictly from `result.investigation.evidences`—never invented.
  - Preserve all existing fields in `InvestigateResponse` cleanly.
  - Update and pass API unit tests.
- **Estimated effort**: Small (1–1.5 hrs)

---

### Phase 3 — Frontend Investigation UI (`P1 - High`)

#### Task 3.1 — Investigation Workspace, Question Flow & Structured Answer Display
- **Status**: `Verified` (merged in PR #31 at `9c11fe7`, verified live in browser E2E)
- **Priority**: `P1 - High`
- **Dependencies**: Task 2.3 (or cleanly layered after Phase 1)
- **Current finding**: `frontend/src/App.tsx` currently contains only the Phase 1 backend health-check card.
- **Files likely involved**:
  - `frontend/src/App.tsx`
  - Focused UI components & typed API client under `frontend/src/`
  - `frontend/src/index.css`
- **Acceptance criteria**:
  - BYTE branding, conversation history, question input, send button, loading state, clickable example investigation questions, and clear conversation button.
  - Visually separated answer sections: final answer, supported facts, inferences, conflicts/evidence gaps, citations, and retrieval/source status (`selected_sources`, `source_outcomes`, `source_errors`).
  - Handle empty state, loading, answered, partial, insufficient evidence, API errors, and source retrieval failures cleanly.
  - Pass `npm --prefix frontend run typecheck` and `npm --prefix frontend run build` using existing stack (`React 19`, `Tailwind v4`, `TypeScript`).
- **Estimated effort**: Medium–Large (3–4 hrs)

#### Task 3.2 — Interactive Clickable Citations Inspector
- **Status**: `Verified` (merged in PR #31 at `9c11fe7`, verified live in browser E2E)
- **Priority**: `P1 - High`
- **Dependencies**: Task 2.3 and Task 3.1
- **Files likely involved**:
  - `frontend/src/` citation inspector / modal or side-panel component
- **Acceptance criteria**:
  - Clicking any citation pill (in answer summary, supported facts, inferences, or citations list) displays exact citation identifier, `source_type`, `source_file` / record identifier, and retrieved evidence excerpt from backend response.
  - Gracefully handles any citation whose full excerpt is unavailable without inventing data.
- **Estimated effort**: Small–Medium (1.5–2 hrs)

---

### Phase 4 — Frontend / Backend Integration (`P2 - Medium`)

#### Task 4.1 — Full-Stack Integration & Multi-Turn UX Verification
- **Status**: `Verified` (merged in **PR #32** at `6b76842`; live UI <-> FastAPI flow, `CitationModal`, `Clear Conversation`, and Gemini Q1/Q2 `Answered` runs verified)
- **Priority**: `P2 - Medium`
- **Dependencies**: Tasks 3.1 & 3.2
- **Files likely involved**:
  - `frontend/vite.config.ts` (verify proxy timeouts if needed for long investigations)
  - `frontend/src/` (any integration bug fixes discovered)
  - `backend/tests/test_investigate_api.py`
- **Acceptance criteria**:
  - Verify live full-stack flow through Vite (`127.0.0.1:5173`) -> FastAPI (`127.0.0.1:8000`) -> real backend retrievers & LLM for: question submission, answer/facts/inferences display, clickable citations, source failures, insufficient evidence, long responses, API outage errors, and multi-question sessions.
  - Confirm zero API keys or credentials leak to frontend bundle or browser network responses.
- **Estimated effort**: Medium (1.5–2 hrs)

---

### Phase 5 — Final Quality, Documentation & Demo Preparation (`P2 - Medium`)

#### Task 5.1 — Refresh Documentation, `.env.example`, Architecture Diagram & Demo Guide
- **Status**: `Verified` (merged in **PR #32** at `6b76842`; synced with Gemini provider & `160`-evidence budget on `docs/sync-gemini-and-final-status`)
- **Priority**: `P2 - Medium`
- **Dependencies**: Phase 4 complete
- **Files likely involved**:
  - `README.md`
  - `docs/architecture.md`
  - `docs/evaluation.md`
  - `docs/DEMO_GUIDE.md` (or demo section + verified Q1/Q2 expected answers)
  - `.env.example` (verify all current settings reflected safely with placeholder values only)
- **Acceptance criteria**:
  - Update `README.md` and `docs/architecture.md` from foundation-stage wording to accurate full-system documentation (problem statement, architecture diagram, stack, RAG pipeline, multi-source retrieval, citation handling, setup, backend/frontend run commands, sample Q1/Q2 walkthrough).
  - Verify zero real secrets or `.env` values appear anywhere in docs or examples.
- **Estimated effort**: Medium (2 hrs)

#### Task 5.2 — Final End-to-End Release Verification
- **Status**: `Verified` (backend **`426 passed, 6 skipped`** on `main` `8e9bcd7`, frontend typecheck & Vite build passing, live Q1 & Q2 verified `Answered` under Gemini `gemini-3.5-flash-lite`)
- **Priority**: `P0 - Highest` (pre-demo gate)
- **Dependencies**: All previous tasks merged
- **Files likely involved**:
  - `docs/DEVELOPMENT_PROGRESS.md`
  - `docs/REMAINING_WORK_PLAN.md`
- **Acceptance criteria**:
  - Full backend `pytest` passes cleanly.
  - `npm --prefix frontend run typecheck` and `npm --prefix frontend run build` succeed cleanly.
  - `git diff --check` passes cleanly; working tree contains no `.env` or stray probe script commits.
  - Live Q1 & Q2 E2E verification confirmed on updated `main`.
- **Estimated effort**: Small (1 hr)

---

### Phase 6 — Gemini Answer Provider & Evidence Budget (`P0 - Post-Demo Hardening`)

#### Task 6.1 — Add Configurable `GeminiChatProvider`, `160`-Evidence Budget & `gemini-3.5-flash-lite` Default
- **Status**: `Verified` (merged in **PRs #33–#36**, latest `main` at `8e9bcd7`)
- **Priority**: `P0 - Highest`
- **Files involved**:
  - `backend/app/core/config.py`, `.env.example`
  - `backend/app/generation/gemini_provider.py`, `factory.py`, `__init__.py`
  - `backend/app/services/investigation_service.py`
  - `backend/tests/test_chat_provider_factory.py`, `test_gemini_chat_provider.py`, `test_investigation_service.py`
- **Outcome**:
  - `CHAT_PROVIDER=gemini` selects `GeminiChatProvider` (`gemini-3.5-flash-lite`) with `gemini_max_evidences_in_prompt=160` while keeping Cohere `embed-v4.0` semantic search and Cohere chat fallback (`cohere_max_evidences_in_prompt=30`) intact.
  - Live Q1 (`payout_kyc`) and Q2 (`s3_exposure`) both achieved **`Answered`** status with zero truncation/filtered warnings.
