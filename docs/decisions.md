# Architecture Decision Records (ADRs)

## ADR-001: Separate `backend/` and `frontend/` Root Directories
- **Context**: BYTE combines a Python 3.13 FastAPI API with a React/Vite/TypeScript frontend.
- **Decision**: Place Python application code and tests under `backend/` and the SPA under `frontend/`, while keeping `.env.example`, `.gitignore`, `README.md`, and `docs/` at the repository root.
- **Consequences**: Clean toolchain separation (`.venv` vs `node_modules`), zero path collisions, and straightforward independent execution.

## ADR-002: `backend/pyproject.toml` as Canonical Python Dependency Manifest
- **Context**: Maintaining both `pyproject.toml` and `requirements.txt` introduces drift risk.
- **Decision**: Use `backend/pyproject.toml` (PEP 621) as the single canonical dependency definition, installed editable into `.venv` via `.venv/bin/pip install -e "./backend[dev]"`.
- **Consequences**: Single source of truth for runtime dependencies, dev/test extras, and pytest configuration.

## ADR-003: Resolve `DATASET_DIR` Relative to Repository Root
- **Context**: The official dataset lives at `../mwi_dataset` (sibling to `byte-rag/`), while developers or test runners may invoke commands from either `byte-rag/` or `byte-rag/backend/`.
- **Decision**: Compute `REPO_ROOT` from `backend/app/core/config.py` (`Path(__file__).resolve().parents[3]`), load `<REPO_ROOT>/.env`, and resolve relative `DATASET_DIR` values against `REPO_ROOT`.
- **Consequences**: Consistent dataset path resolution regardless of current working directory, without copying dataset files into Git.

## ADR-004: Vite Development Proxy Instead of Early CORS Complexity
- **Context**: In local development, the frontend runs on `127.0.0.1:5173` and the backend runs on `127.0.0.1:8000`.
- **Decision**: Proxy `/api` and `/health` requests through `frontend/vite.config.ts` to `http://127.0.0.1:8000` and omit `CORSMiddleware` until cross-origin deployment requirements are established.
- **Consequences**: Simpler backend configuration with zero browser CORS issues during local development.

## ADR-005: TypeScript + Tailwind CSS for Frontend Foundation
- **Context**: Future investigation UIs will render structured SQL tables, log timelines, and typed citation metadata matching backend Pydantic schemas.
- **Decision**: Adopt TypeScript (`strict: true`) and Tailwind CSS v4 (`@tailwindcss/vite`) from day one, without adding heavyweight UI component libraries or state frameworks prematurely.
- **Consequences**: Strong compile-time contract checks and fast styling iteration with minimal bundle weight.

## ADR-006: Defer LLM, Embedding, and Pinecone Selection Until Dataset Inspection
- **Context**: Effective chunking, embedding dimensionality, and retrieval routing depend on actual document lengths, schemas, and query patterns in `../mwi_dataset`.
- **Decision**: Do not install or configure Pinecone, LLM SDKs, or RAG frameworks in the foundation phase.
- **Consequences**: Lean foundation and evidence-driven provider/index decisions in the next milestone.
