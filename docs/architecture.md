# Architecture — BYTE Enterprise Investigation Chatbot

## 1. System Overview

BYTE is a decoupled full-stack enterprise investigation platform built around exact cross-source provenance:
- **Backend (`backend/`)**: Python 3.13 + FastAPI + Pydantic v2 REST service exposing `/health`, `/api/v1/health`, and `POST /api/v1/investigate`.
- **Frontend (`frontend/`)**: React 19 + Vite 6 + TypeScript + Tailwind CSS v4 SPA displaying 6 structured answer sections and an interactive Citation Evidence Inspector modal.
- **External Dataset (`../mwi_dataset`)**: Strictly read-only sibling directory resolved from `REPO_ROOT` via `Settings.resolved_dataset_dir`.

## 2. End-to-End Request Flow

```text
Browser (http://127.0.0.1:5173)
   │
   ▼
Vite Dev Proxy (/api, /health -> http://127.0.0.1:8000)
   │
   ▼
FastAPI POST /api/v1/investigate (backend/app/api/routes/investigate.py)
   │  Validates InvestigateRequest, sanitizes domain/source errors
   ▼
InvestigationService (backend/app/services/investigation_service.py)
   │
   ├──► InvestigationOrchestrator (backend/app/retrieval/orchestrator.py)
   │       ├── Entity extraction (`CR-*`, `PAY-*`, `EMP-*`, `INC-*`, `TXN-*`, `VWR-*`, `PGW-*`, IPv4, `s3://`)
   │       ├── Route classification (`payout_kyc`, `s3_exposure`, `hybrid_fallback`, `semantic`)
   │       ├── SQLiteReadOnlyInvestigator (sqlite_store.py) + discovered SQL follow-ups
   │       ├── LogInvestigator (log_search.py) -> audit logs & S3 BucketExposureResult
   │       ├── CsvEventInvestigator (csv_search.py) -> gifting_events.csv & payment_gateway.csv
   │       └── SemanticRetriever (semantic_search.py) -> Cohere embed_query + Pinecone top-k + modality fallbacks
   │
   └──► AnswerGenerator (backend/app/generation/answer_generator.py)
           ├── Provider-aware prompt budgeting (`160` for Gemini, `30` for Cohere) + diverse LOG selection + <log_aggregates>
           ├── ChatProvider (`GeminiChatProvider` / `CohereChatProvider` JSON response)
           ├── Deterministic validation of claims, inline tokens, and conflicts_or_gaps
           └── Reconstructs final answer strictly from validated facts & separated inferences
   │
   ▼
InvestigateResponse (+ citation_details mapped strictly from InvestigationResult.evidences)
```

## 3. Storage & Modality Design

| Source | Storage / Engine | Citation Format | Notes |
| :--- | :--- | :--- | :--- |
| Corporate Docs (`.pdf`, `.docx`, `.md`, `.txt`) | Pinecone (`byte-semantic-evidence`, ns `mwi`) | `[DOC: <file>#p<page>]` / `#<section>` | Page/section-aware chunking (`1,288` total vectors across semantic sources) |
| Emails & Attachments | Pinecone (`mwi`) | `[EMAIL: <email_id>]` | Thread + attachment content indexed with metadata |
| Slack Messages | Pinecone (`mwi`) | `[SLACK: <message_id>]` | Enriched with channel name & employee identity |
| SQLite (`mwi_enterprise.db`) | `SQLiteReadOnlyInvestigator` | `[SQL: <table>:<pk>]` | Allowlisted parameterized read-only SQLite URI queries |
| Security & App Audit Logs | `LogInvestigator` | `[LOG: <file>:<line>]` | 1-based physical lines + deterministic S3 exposure aggregates |
| CSV Event Ledgers | `CsvEventInvestigator` | `[LOG: <file>:<line>]` | Exact `csv.reader.line_num` + `Decimal` sums (`gifting_events.csv`, `payment_gateway.csv`) |

## 4. Security & Grounding Guarantees

- Credentials stay server-side in `<repo_root>/.env` (`SecretStr`); frontend bundles receive zero secrets and API routes sanitize internal paths/provider traces.
- Evidence text is wrapped in XML tags as `UNTRUSTED DATA` in prompts.
- Final answers are assembled deterministically from validated `supported_facts` and `inferences`; inline citations in statements, answers, and `conflicts_or_gaps` are checked against exact retrieved citation strings.
