# BYTE — Demo & Verification Guide

Quick guide to running and demonstrating **BYTE** locally for RAG-Quest 2026.

---

## 1. Prerequisites

- External dataset cloned at `../mwi_dataset` (sibling to `byte-rag/`).
- Root `.env` configured from `.env.example` with valid `PINECONE_API_KEY` and `COHERE_API_KEY`.
- Python 3.13 `.venv` installed (`pip install -e "./backend[dev]"`).
- Node.js 24 (`/opt/homebrew/opt/node@24/bin`) with frontend dependencies installed (`npm --prefix frontend install`).

---

## 2. Start Backend & Frontend

**Terminal 1 — Backend (port `8000`):**
```bash
.venv/bin/uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — Frontend (port `5173`):**
```bash
export PATH="/opt/homebrew/opt/node@24/bin:$PATH"
npm --prefix frontend run dev
```

Open **http://127.0.0.1:5173** and confirm the header displays **API Online (0.1.0)**.

---

## 3. Demo Script (Sample Investigations)

### Demo 1 — Creator Payout Despite Pending KYC (SQL + Policy PDF + Email + Slack)
Click the first example prompt:
> `"Why did AetherStream (CR-208) receive payout PAY-8801 despite pending KYC?"`

**What to highlight:**
- **Status**: `Answered`, route `payout_kyc`.
- **Supported Facts**: CR-208 `kyc_status=PENDING` (PAN/passbook PIN-code OCR mismatch), `48,200` Q3 watch hours (> `10,000` threshold), `PAY-8801` (`INR 600,000` gross / `180,000` fee / `420,000` net), approved by Priya Sharma (`EMP-040`), requested by Partnerships before Diwali campaign rollout.
- **Inferences vs Facts**: Separated under section **3. Inferences**.
- **Policy Conflicts**: Section **4** highlights explicit conflicts against `[DOC: MWI_Creator_Monetization_Policy_v4.pdf#p2]` and `[DOC: Creator_Onboarding_Checklist.docx#...]`.
- **Clickable Citations**: Click `[SQL: payouts:PAY-8801]` or `[EMAIL: EM-0013]` to inspect raw database row / email text in the **Evidence Source Inspector** modal.

### Demo 2 — Public S3 Bucket Exposure (Audit Log Aggregates + Policy + Email + Slack)
Submit:
> `"What happened with the publicly exposed S3 bucket, what data was downloaded, and how was it remediated?"`

**What to highlight:**
- **Status**: `Partial Evidence` (honestly flags `28` repetitive `GET_OBJECT` rows omitted from prompt context).
- **Timeline**: Bucket `s3://mwi-staging-webrtc-sdk-01` set `public-read` (`[LOG: cloud_acl_audit.json:7108]`), `45` objects downloaded by external IP `198.51.100.77` (`[SLACK: SL-0343]`, `[EMAIL: EM-0048]`) including `webrtc_sdk_v3_internal.tar.gz` and `payout_ledger_q3_2026.csv`, ACL restored private (`[LOG: cloud_acl_audit.json:7275]`), IP blocked at WAF, RTMP stream keys rotated, and conflict with `[DOC: Cloud_Configuration_Standard.pdf#p3]`.

### Demo 3 — CSV Event Retrieval + Multi-Turn UI Controls
- Click **Show operations** under section **6. Retrieval & Source Status** to inspect per-source queries and hit counts.
- Click **Clear Conversation** to reset cleanly.

---

## 4. Pre-Demo Quality Checks
```bash
.venv/bin/pytest backend/tests
export PATH="/opt/homebrew/opt/node@24/bin:$PATH"
npm --prefix frontend run typecheck && npm --prefix frontend run build
git diff --check
```
