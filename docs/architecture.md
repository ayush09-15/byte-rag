# Architecture — BYTE Enterprise Investigation Chatbot

## 1. System Overview

BYTE is organized as a decoupled full-stack application:
- **Backend (`backend/`)**: Python 3.13 + FastAPI + Pydantic service exposing versioned REST endpoints (`/api/v1/*`) and root health probes (`/health`).
- **Frontend (`frontend/`)**: React + Vite + TypeScript + Tailwind CSS single-page application communicating with the backend via the Vite dev proxy during local development.
- **External Dataset (`../mwi_dataset`)**: Kept strictly outside the repository and resolved relative to `REPO_ROOT` via `Settings.resolved_dataset_dir`.

## 2. Current Foundation Architecture

```text
Browser (http://127.0.0.1:5173)
   │
   ▼
Vite Dev Server (/api, /health proxy)
   │
   ▼
FastAPI Application (http://127.0.0.1:8000)
   ├── GET /health
   ├── GET /api/v1/health
   └── Settings (backend/app/core/config.py)
         └── loads <repo_root>/.env
         └── resolves DATASET_DIR relative to <repo_root>
```

## 3. Planned Multi-Source Investigation Layers (Future Increments)

These layers are **not yet implemented** in the foundation phase and will be added incrementally after dataset inspection:

1. **Dataset Inspection & Profiling**:
   - Inspect schemas, document formats (PDF, DOCX, Markdown, TXT), email JSON/attachments, Slack JSON exports, SQLite tables, and security/moderation/payment/system logs.
2. **Ingestion & Normalization**:
   - Source-specific parsers preserving canonical metadata (`source_type`, `source_id`, `timestamp`, `author`/`participants`, `file_path`, section/page/line offsets) for exact citations.
3. **Storage & Indexing**:
   - **Pinecone** (mandatory vector index) for semantic retrieval across unstructured/semi-structured chunks with source metadata filters.
   - **Structured SQL Layer** for read-only deterministic queries over the SQLite database and structured log tables.
4. **Cross-Source Retrieval & Query Planning**:
   - Query routing and fusion across semantic retrieval (Pinecone), lexical/keyword matching, and structured SQL retrieval.
5. **Grounded Synthesis & Verification**:
   - LLM response generation constrained to retrieved evidence, returning clickable/inspectable exact citations and explicit abstention when evidence is missing.
