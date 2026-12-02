# BYTE — Enterprise Investigation Chatbot

An AI-powered multi-source enterprise investigation chatbot built for **RAG-Quest 2026**.

## Objective

Answer investigative queries across heterogeneous corporate data sources—documents (PDF, DOCX, Markdown, TXT), structured SQLite records, corporate emails, Slack conversations, and operational/security/payment logs—with exact source citations and hallucination resistance.

## Current Status

**Phase 1 — Project Foundation** (branch `chore/project-setup`):
- Python 3.13 + FastAPI + Pydantic backend foundation (`backend/`)
- React + Vite + TypeScript + Tailwind CSS frontend foundation (`frontend/`)
- Centralized environment configuration (`.env.example`) resolving `DATASET_DIR=../mwi_dataset` relative to the repository root
- Initial architecture, ADR, development log, and evaluation docs (`docs/`)
- Health check endpoints (`GET /health` and `GET /api/v1/health`)

> RAG ingestion, chunking, embeddings, Pinecone indexing, hybrid retrieval, and LLM synthesis are intentionally deferred to upcoming increments.

## Repository Structure

```text
byte-rag/
├── .env.example
├── .gitignore
├── README.md
├── docs/
│   ├── architecture.md
│   ├── decisions.md
│   ├── development_log.md
│   └── evaluation.md
├── backend/
│   ├── pyproject.toml          # Canonical Python dependency definition
│   ├── app/
│   │   ├── main.py             # FastAPI app entrypoint
│   │   ├── core/config.py      # Pydantic Settings (loads root .env, resolves DATASET_DIR)
│   │   ├── schemas/health.py   # HealthResponse Pydantic schema
│   │   └── api/
│   │       ├── router.py       # /api/v1 router
│   │       └── routes/health.py
│   └── tests/
│       └── test_health.py
└── frontend/
    ├── .env.example
    ├── package.json
    ├── vite.config.ts          # Dev proxy (/api, /health -> http://127.0.0.1:8000)
    └── src/
        ├── App.tsx
        ├── index.css
        └── main.tsx
```

## External Dataset

The official MWI dataset is maintained outside this repository as a sibling directory (`../mwi_dataset`, configured via `DATASET_DIR` in `.env` and resolved relative to the repository root). Do not copy dataset files into this repository.

Reference repository: https://github.com/Application-Club-MNNIT/mwi_dataset

## Local Setup & Startup

### 1. Environment Variables (Optional for Foundation)

```bash
cp .env.example .env
```

### 2. Backend (Python 3.13 `.venv` + FastAPI)

Dependencies are defined canonically in `backend/pyproject.toml`:

```bash
.venv/bin/pip install -e "./backend[dev]"
```

Run the backend server from the repository root (or `backend/`):

```bash
.venv/bin/uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

Verify health endpoints:
- http://127.0.0.1:8000/health
- http://127.0.0.1:8000/api/v1/health
- OpenAPI docs: http://127.0.0.1:8000/docs

Run backend tests:

```bash
.venv/bin/pytest backend/tests
```

### 3. Frontend (React + Vite + TypeScript + Tailwind CSS)

Use Node.js 24 (`/opt/homebrew/opt/node@24/bin`):

```bash
export PATH="/opt/homebrew/opt/node@24/bin:$PATH"
npm --prefix frontend install
npm --prefix frontend run dev
```

Open http://127.0.0.1:5173. Vite proxies `/api` and `/health` requests to `http://127.0.0.1:8000`.

Type-check and build for production:

```bash
export PATH="/opt/homebrew/opt/node@24/bin:$PATH"
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Architecture Decision Records](docs/decisions.md)
- [Development Log](docs/development_log.md)
- [Evaluation Plan](docs/evaluation.md)
