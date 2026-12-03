# BYTE — Multi-Source Enterprise Investigation Chatbot

An AI-powered multi-source enterprise investigation chatbot built for **RAG-Quest 2026** to investigate cross-source corporate evidence for **Media Wave Interactive Pvt. Ltd. (MWI)** with verifiable inline citations and strict hallucination resistance.

---

## Problem Statement

Enterprise incidents rarely live in a single PDF. Answering compliance or security questions—such as why an unverified creator received a payout or what sensitive files leaked from a staging S3 bucket—requires correlating **relational database records**, **policy documents**, **corporate emails**, **Slack threads**, **operational/security logs**, and **structured CSV event ledgers**, while refusing unsupported speculation.

**BYTE** solves this by pairing **deterministic structured retrieval** (read-only SQLite, JSONL/audit logs, CSV event ledgers) with **metadata-aware Pinecone vector search** (documents, emails, Slack) and a **strict claim-verification generator** that reconstructs final answers solely from citation-backed claims.

---

## Architecture

```text
React 19 + TypeScript + Tailwind v4 SPA (http://127.0.0.1:5173)
   │  Vite Dev Proxy (/api, /health -> http://127.0.0.1:8000)
   ▼
FastAPI Application (http://127.0.0.1:8000)
   ├── GET  /health, /api/v1/health
   └── POST /api/v1/investigate
          │
          ▼
   InvestigationService ──► InvestigationOrchestrator
          │                    ├── SQLiteReadOnlyInvestigator (database/mwi_enterprise.db)
          │                    ├── LogInvestigator (logs/*.log, cloud_acl_audit.json)
          │                    ├── CsvEventInvestigator (gifting_events.csv, payment_gateway.csv)
          │                    └── SemanticRetriever (Pinecone `byte-semantic-evidence` / ns `mwi`)
          │                           └── Cohere Embeddings (`embed-v4.0`, single-query vector reuse)
          ▼
   AnswerGenerator (Gemini `gemini-3.5-flash-lite` / Cohere `command-a-03-2025` JSON synthesis + deterministic verification)
          └── Validates citations in claims, inline tokens, conflicts/gaps; synthesizes answer
```

### Technology Stack
- **Backend**: Python 3.13, FastAPI, Pydantic v2, SQLite (read-only URI mode), PyMuPDF, `python-docx`, `pytest`
- **Embeddings & Chat LLM**: Cohere (`embed-v4.0` semantic search + `command-a-03-2025` fallback chat), Google Gemini (`gemini-3.5-flash-lite` chat synthesis via `CHAT_PROVIDER=gemini` with `160`-evidence prompt budget + embedding provider support)
- **Vector Store**: Pinecone (`byte-semantic-evidence`, namespace `mwi`, `1,288` vectors, dimension `1536`)
- **Frontend**: React 19, Vite 6, TypeScript (strict), Tailwind CSS v4

---

## Multi-Source RAG & Grounding Pipeline

1. **Right Tool per Data Modality**:
   - **SQLite (`database/mwi_enterprise.db`)**: Read-only allowlisted parameterized queries (`payout_detail`, `creator_overview`, `creator_payouts`, `fraud_overrides_by_creator`, `unverified_paid_payouts`, `employee_profile`).
   - **Audit Logs (`logs/*.log`, `cloud_acl_audit.json`)**: Line-indexed deterministic scanning and S3 exposure/remediation aggregation (`BucketExposureResult`).
   - **CSV Event Logs (`gifting_events.csv`, `payment_gateway.csv`)**: Deterministic streaming filters (`CsvEventInvestigator`) preserving exact physical line numbers and `Decimal` sums without embedding 20,000 CSV rows.
   - **Documents, Emails & Slack (`Pinecone`)**: Semantic vector retrieval with single-investigation query embedding reuse (`embed_query` + `search_with_vector`) and quality-aware per-modality fallback coverage checks.
2. **Evidence Prioritization & Context Budgeting**:
   - Target-aware SQL lookup runs before broad discovery; prompt selection prioritizes target IDs (`CR-*`, `PAY-*`, `EMP-*`, S3 URIs), diversifies repetitive `LOG` clones across distinct exposed files, and forwards deterministic `<log_aggregates>`.
3. **Citation Validation & Grounded Synthesis (`AnswerGenerator`)**:
   - Every item in `supported_facts`, `inferences`, and `conflicts_or_gaps` must carry exact citations from the prompt's retrieved `<evidence_set>`.
   - Invalid/fabricated citations drop offending claims or conflicts, downgrade `answered` -> `partial` when citation gaps or source omissions occur (or `insufficient_evidence` if zero claims survive), and downgrade inference-only answers (`supported_facts=[]`) from `answered` -> `partial`.
   - `GeneratedAnswer.answer` is reconstructed deterministically from accepted claims and separated `Inferences:`—unsupported raw prose never leaks through.
   - `InvestigateResponse.citation_details` exposes exact retrieved excerpts so users can click any citation in the UI to inspect its source record.

---

## External Dataset Setup

The official MWI dataset lives **outside** this repository as a sibling directory (`../mwi_dataset`, configured via `DATASET_DIR` in `.env` and resolved relative to `REPO_ROOT`):
- Reference repo: https://github.com/Application-Club-MNNIT/mwi_dataset
- Never commit dataset files or `.env` into Git.

---

## Local Setup & Running BYTE

### 1. Environment Configuration
Copy `.env.example` to `.env` at the repository root and fill in your API keys (`PINECONE_API_KEY`, `COHERE_API_KEY`, plus `GOOGLE_API_KEY` when using Gemini chat or embeddings; set `CHAT_PROVIDER=gemini` to use Gemini `gemini-3.5-flash-lite` for answer synthesis while keeping Cohere query embeddings):

```bash
cp .env.example .env
```

### 2. Backend (Python 3.13 + FastAPI)
```bash
.venv/bin/pip install -e "./backend[dev]"
.venv/bin/uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```
- API Docs: http://127.0.0.1:8000/docs
- Health Check: http://127.0.0.1:8000/api/v1/health

Run backend tests (offline by default):
```bash
.venv/bin/pytest backend/tests
```

### 3. Frontend (React + Vite + Tailwind CSS)
Use Node.js 24 (`/opt/homebrew/opt/node@24/bin`):
```bash
export PATH="/opt/homebrew/opt/node@24/bin:$PATH"
npm --prefix frontend install
npm --prefix frontend run dev
```
Open **http://127.0.0.1:5173**. Vite proxies `/api` and `/health` requests to `http://127.0.0.1:8000` (configurable via `VITE_DEV_PROXY_TARGET`).

Type-check and build for production:
```bash
export PATH="/opt/homebrew/opt/node@24/bin:$PATH"
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

---

## Sample Investigations

1. **Creator Payout Exception**: `"Why did AetherStream (CR-208) receive payout PAY-8801 despite pending KYC?"`
   - Correlates `creators:CR-208` (`kyc_status=PENDING`, `48,200` watch hours), `payouts:PAY-8801` (`INR 600,000` gross / `180,000` fee / `420,000` net, approved by `EMP-040` Priya Sharma), exception emails (`EM-0013`, `EM-0014` PIN-code OCR mismatch & Diwali retention risk), and policy documents (`MWI_Creator_Monetization_Policy_v4.pdf#p2`, `Creator_Onboarding_Checklist.docx`).
2. **Public S3 Bucket Exposure**: `"What happened with the publicly exposed S3 bucket, what data was downloaded, and how was it remediated?"`
   - Correlates `cloud_acl_audit.json:7108` (`public-read` ACL exposure), `45` anonymous downloads from `198.51.100.77` of `webrtc_sdk_v3_internal.tar.gz` and `payout_ledger_q3_2026.csv` (`SL-0343`, `EM-0041`, `EM-0043`, `EM-0048`), remediation (`cloud_acl_audit.json:7275` private ACL restoration, WAF IP block, forced RTMP stream-key rotation), and `Cloud_Configuration_Standard.pdf#p3`.
3. **CSV Gifting / Payment Gateway Correlation**: `"Inspect gifting events for CR-208 and payment gateway status for TXN-00001."`

---

## Documentation

- [Remaining Work Plan](docs/REMAINING_WORK_PLAN.md)
- [Development Progress](docs/DEVELOPMENT_PROGRESS.md)
- [Live Investigation Validation Report](docs/LIVE_INVESTIGATION_VALIDATION.md)
- [Demo Guide](docs/DEMO_GUIDE.md)
- [Architecture Overview](docs/architecture.md)
- [Dataset Inventory](docs/dataset_inventory.md)
- [Architecture Decision Records](docs/decisions.md)
- [Evaluation Plan](docs/evaluation.md)
