# Evaluation & Hallucination Resistance Results

> Status: **Active & Verified** — Automated offline test suite (`426 passed, 6 skipped`), frontend build checks, and live Phase 1, Phase 4, and Gemini UI validations completed.

## Objectives

BYTE operates across heterogeneous enterprise evidence (documents, SQLite, emails, Slack, audit logs, CSV event ledgers). Answers must be **verifiable**, **cross-source consistent**, and **resistant to hallucination**.

## Implemented Guardrails & Evaluation Coverage

1. **Citation Precision & Exact Allowlist Verification**
   - Every statement in `supported_facts`, `inferences`, and `conflicts_or_gaps` (plus inline statement tokens) is validated deterministically in `AnswerGenerator` against `{ev.citation for ev in selected_evidences}`.
   - Uncited factual assertions or fabricated/range citations drop offending claims/conflicts cleanly and trigger status downgrades (`ANSWERED` -> `PARTIAL`, or `INSUFFICIENT_EVIDENCE` when no claims survive).
   - Verified offline across 30 unit/regression tests in `backend/tests/test_answer_generator.py`.

2. **Cross-Source Synthesis & Modality Coverage**
   - `InvestigationOrchestrator` combines deterministic SQL, Log, and CSV retrieval with quality-aware semantic modality checks (`DOCUMENT`, `EMAIL`, `SLACK`) and single-query Cohere vector reuse.
   - Tested in `backend/tests/test_investigation_orchestrator.py` and `backend/tests/test_csv_retriever.py`.

3. **Structured SQL, Log & CSV Correctness**
   - Read-only SQLite URI guards (`sqlite_store.py`), 1-based physical line preservation in `LogInvestigator` / `CsvEventInvestigator`, and `Decimal` monetary aggregation tested across `test_sqlite_investigator.py`, `test_log_investigator.py`, and `test_csv_retriever.py`.

4. **Abstention & Inference Separation**
   - Empty retrieval short-circuits before calling the LLM (`INSUFFICIENT_EVIDENCE`).
   - Inference-only answers (`supported_facts=[]`, non-empty `inferences`) automatically downgrade `ANSWERED` -> `PARTIAL` and render under `Inferences: ...`.

5. **Live End-to-End Benchmark Validation**
   - Sample Question 1 (`CR-208` / `PAY-8801` KYC exception) and Sample Question 2 (`s3://mwi-staging-webrtc-sdk-01` exposure) were executed live against `POST /api/v1/investigate`, verified record-by-record against `../mwi_dataset`, and documented in [`docs/LIVE_INVESTIGATION_VALIDATION.md`](LIVE_INVESTIGATION_VALIDATION.md).
   - Configurable `ChatProvider` selection (`GeminiChatProvider` using `gemini-3.5-flash-lite` with `160`-evidence prompt budget; `CohereChatProvider` using `command-a-03-2025` with `30`-evidence budget) verified in `test_chat_provider_factory.py`, `test_gemini_chat_provider.py`, `test_cohere_chat_provider.py`, and `test_investigation_service.py`.
   - Full-stack browser integration (React UI -> Vite proxy -> FastAPI `citation_details` modal & source status) verified live on Q1 (`payout_kyc`) and Q2 (`s3_exposure`), both returning `Answered` cleanly under `CHAT_PROVIDER=gemini`.

## Known Evaluation Boundary

- **No automated semantic entailment judge**: Citation validation guarantees exact syntax/allowlist membership and prevents unsupported raw prose from bypassing claim validation, but it does not run a secondary NLI model to prove semantic entailment between a claim and its cited excerpt.
