# Ingestion & Retrieval Architecture — BYTE

> **Scope & Status**: This document defines the **proposed** ingestion and retrieval architecture for **BYTE** over the external MWI dataset (`../mwi_dataset`). No ingestion code or Pinecone configuration is implemented yet. Items marked **`[NEEDS VALIDATION]`** represent proposed technical choices to be confirmed through schema profiling and prototyping.

---

## 1. Architectural Principles

1. **External Dataset Boundary**: `../mwi_dataset` remains strictly outside the BYTE repository (resolved via `DATASET_DIR` relative to the repository root). Raw data is never copied into Git.
2. **Right Tool per Data Modality**:
   - **Pinecone (mandatory)** handles semantic vector retrieval across prose documents, emails, and Slack conversations.
   - **SQLite (`mwi_enterprise.db`)** remains directly queryable in read-only mode for exact relational lookups, joins, and aggregations.
   - **High-volume event logs & CSVs** use deterministic structured/line-indexed lookup rather than naive full-corpus vector embedding.
3. **Traceability First**: Every ingested record or query result carries its origin and exact citation string before it ever reaches the LLM.

```text
../mwi_dataset (Read-Only External Source)
   │
   ├── documents/ (.pdf, .docx, .md, .txt) ──► Document Adapter ──┐
   ├── emails/ (emails.json + attachments/) ─► Email Adapter ─────┼─► Common Evidence Schema
   ├── slack/ (messages, channels, users) ───► Slack Adapter ─────┘         │
   │                                                                        ▼
   │                                                          Chunking + Embedding
   │                                                                        │
   │                                                                        ▼
   │                                                           Pinecone Vector Index
   │
   ├── logs/ (.log, .json [JSONL], .csv) ────► Log & CSV Adapters ──► Line-Indexed / Structured Log Store
   │                                                                   (preserves 1-based physical line_number)
   └── database/mwi_enterprise.db ───────────► SQLite Schema Registry ──► Read-Only SQL Query Engine
```

---

## 2. Source Adapters

Each source adapter is responsible for reading one data modality from `../mwi_dataset` in read-only mode, extracting metadata, preserving source identifiers/line numbers, and producing normalized outputs.

### 2.1 Document Adapter (`documents/`)
- **Inputs**: 30 files — 20 `.pdf`, 5 `.docx`, 3 `.md`, 2 `.txt`.
- **Responsibilities**:
  - **PDF**: Extract text page-by-page so each chunk retains its 1-based page number (`#p<page>`). Detect scanned/empty pages and log warnings if OCR fallback is ever needed.
  - **DOCX**: Extract paragraphs, headings, and tables in reading order while tracking heading hierarchy.
  - **Markdown & TXT**: Read UTF-8 text, splitting logically by headings (`#`, `##`) or sections while recording line/section offsets.
- **`[NEEDS VALIDATION]`**: The dataset README specifies `[DOC: filename#p<page>] *(or section)*`. For `.docx`, `.md`, and `.txt` files that do not have native page numbers, we must validate whether citations should use section anchors (e.g., `#section-name`) or synthetic page numbers.

### 2.2 Email Adapter (`emails/`)
- **Inputs**: `emails/emails.json` (200 records) and `emails/attachments/` (`dmca_notice_apex_audio_vortex.txt`, `hdfc_fraud_alert_nov17.txt`).
- **Observed Schema Fields**: `email_id`, `thread_id`, `timestamp_utc`, `sender`, `recipients`, `cc`, `subject`, `body`, `attachments`.
- **Responsibilities**:
  - Normalize each email into a clean text block combining `subject`, `sender`, `recipients`/`cc`, `timestamp_utc`, and `body`.
  - Store `thread_id` and `attachments` list in `metadata` so multi-email conversations can be reconstructed.
  - Read referenced text attachments in `emails/attachments/` and link them back to their parent `email_id` and `thread_id`.
- **`[NEEDS VALIDATION]`**: Confirm whether citations for attachment contents should cite the parent email (`[EMAIL: EM-xxxx]`) or include an attachment sub-reference.

### 2.3 Slack Adapter (`slack/`)
- **Inputs**: `slack/messages.json` (650 messages), `slack/channels.json` (7 channels), `slack/users.json` (60 users).
- **Observed Schema Fields**:
  - Messages: `message_id`, `channel_id`, `channel_name`, `thread_ts`, `is_thread_reply`, `user_id`, `emp_id`, `timestamp_utc`, `text`.
  - Channels: `channel_id`, `name`, `channel_name`, `is_private`, `topic`, `purpose`, `member_user_ids`.
  - Users: `user_id`, `emp_id`, `name`, `display_name`, `role`, `department`, `email`, `is_admin`.
- **Responsibilities**:
  - Join `messages.json` with `channels.json` and `users.json` in memory during normalization so every message carries human-readable author (`name`, `role`, `department`, `emp_id`) and channel context (`channel_name`, `is_private`).
  - Preserve `thread_ts` and `is_thread_reply` in `metadata` so parent messages and replies stay linked.
  - Retain exact `message_id` (e.g., `SL-0001`) for `[SLACK: message_id]` citations.

### 2.4 Plain-Text Log Adapter (`logs/*.log`)
- **Inputs**: `auth_access.log` (5,000 physical lines), `moderation_audit.log` (5,000 physical lines), `rtmp_ingest.log` (10,000 physical lines).
- **Observed Line Shapes**:
  - `auth_access.log`: UTC timestamp + `[AUTH]` + key-value tokens (`emp_id=...`, `ip=...`, `method=...`, `status=...`).
  - `moderation_audit.log`: UTC timestamp + `[AUDIT]` + key-value tokens (`actor=...`, `ip=...`, `action=...`, `target=...`).
  - `rtmp_ingest.log`: UTC timestamp + host/process prefix + unstructured operational message.
- **Responsibilities**:
  - Stream files line-by-line while recording the **1-based physical line number** (`line_number`) as the canonical anchor for `[LOG: filename:line_number]`.
  - Parse `timestamp_utc` and structured `key=value` tokens where present, while preserving the raw line text.
- **`[NEEDS VALIDATION]`**: Inspect all 20,000 lines across the three `.log` files to confirm whether every line is single-line or if any multi-line/stack-trace entries exist.

### 2.5 JSONL Audit Log Adapter (`logs/cloud_acl_audit.json`)
- **Input**: `cloud_acl_audit.json` (8,000 physical lines, confirmed **JSONL** — one JSON object per line).
- **Observed Keys**: `timestamp_utc`, `actor_ip`, `resource`, `action`, `status`, `details`.
- **Responsibilities**:
  - Parse line-by-line (`json.loads` per line, never `json.load` on the whole file).
  - Track the **1-based physical line number** so each JSON object maps directly to `[LOG: cloud_acl_audit.json:<line_number>]`.

### 2.6 CSV Event Log Adapter (`logs/*.csv`)
- **Inputs**:
  - `gifting_events.csv` (10,001 physical lines = 1 header + 10,000 data rows; columns: `timestamp_utc`, `viewer_id`, `viewer_created_at`, `viewer_ip`, `creator_id`, `item_type`, `amount_inr`).
  - `payment_gateway.csv` (10,001 physical lines = 1 header + 10,000 data rows; columns: `timestamp_utc`, `txn_id`, `gateway_ref`, `event_type`, `amount_inr`, `status`, `error_code`).
- **Responsibilities**:
  - Distinguish **CSV record numbers** (logical 1..10,000 data row sequence) from **physical file line numbers** (1-based line positions in the raw file, where line `1` is the header and physical line offsets can shift if a quoted field spans multiple lines).
  - Track physical file lines using Python's `csv.reader.line_num` (recording each row's physical start/end line via `reader.line_num`, rather than assuming a sequential row counter always equals the physical file line number) so `[LOG: filename:<line_number>]` citations remain accurate.
  - Validate numeric types (`amount_inr`) and UTC timestamps during normalization.
- **`[NEEDS VALIDATION]`**: Check during dataset profiling whether any records in `gifting_events.csv` or `payment_gateway.csv` contain multiline quoted fields, which would affect start-vs-end `csv.reader.line_num` mapping.

### 2.7 SQLite Database Adapter (`database/mwi_enterprise.db`)
- **Input**: Read-only SQLite file (`11` tables, `3,299` total rows).
- **Responsibilities**:
  - Do **not** flatten all SQLite tables into Pinecone vector chunks as the primary query mechanism (relational joins and math are unreliable via vector search).
  - Instead, introspect table schemas, column types, foreign-key relationships, and primary keys (`agency_id`, `creator_id`, `strike_id`, `emp_id`, `override_id`, `incident_id`, `payout_id`, `project_id`, `perm_id`, `txn_id`) to power validated, read-only SQL queries.
  - Format returned SQL results into the Common Evidence Schema on demand at query time with exact `[SQL: table:primary_key]` citations. For queries that join multiple tables, retain the primary key of **every contributing row** and emit all contributing `[SQL: table:primary_key]` citations rather than collapsing them into one fabricated citation.

---

## 3. Common Evidence Schema

All sources—whether retrieved from Pinecone, queried from logs/CSVs, or returned from SQLite—are normalized into a single Common Evidence Schema. Using one shared format makes downstream ranking, deduplication, and citation rendering simple for every part of the application.

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `evidence_id` | `string` | Yes | Deterministic unique ID (e.g., `sha256` or canonical key of `source_type + source_file + source_record_id + chunk_index`). |
| `source_type` | `string` | Yes | Modality identifier: `document`, `email`, `email_attachment`, `slack`, `log`, or `sql`. |
| `source_file` | `string` | Yes | Relative path inside `../mwi_dataset` (e.g., `documents/Employee_Handbook_2026.pdf`, `database/mwi_enterprise.db`). |
| `source_record_id` | `string` | Yes | Origin record identifier (e.g., `p2#chunk0`, `EM-0001`, `SL-0042`, `line:154`, or `payouts:PAY-0012`). |
| `content` | `string` | Yes | Normalized human-readable text used for embedding, keyword search, or LLM context. |
| `timestamp_utc` | `string \| null` | No | ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) when available; `null` for undated static documents. |
| `citation` | `string` | Yes | Exact pre-formatted citation string matching the dataset README rules. |
| `metadata` | `object` | Yes | Structured (potentially nested) attributes for application-level filtering, thread linkage, and provenance (e.g., nested author/channel details, `thread_id`, `emp_id`, `creator_id`, `txn_id`, `line_number`, `page`, or multi-table SQL keys). |

> **Schema Independence**: Internally, the Common Evidence Schema may store nested objects or richer structures inside `metadata`. Before vectors are upserted into Pinecone, a dedicated **Pinecone metadata mapper** translates that internal schema into Pinecone-compatible flat metadata fields so the application's core data model stays independent of Pinecone's storage constraints.

### Example Normalized Records (Illustrative Structure)

**Document chunk**:
```json
{
  "evidence_id": "doc:MWI_Creator_Monetization_Policy_v4.pdf:p2:c0",
  "source_type": "document",
  "source_file": "documents/MWI_Creator_Monetization_Policy_v4.pdf",
  "source_record_id": "p2#chunk0",
  "content": "...",
  "timestamp_utc": null,
  "citation": "[DOC: MWI_Creator_Monetization_Policy_v4.pdf#p2]",
  "metadata": {
    "filename": "MWI_Creator_Monetization_Policy_v4.pdf",
    "format": "pdf",
    "page": 2,
    "chunk_index": 0
  }
}
```

**Slack message**:
```json
{
  "evidence_id": "slack:SL-0001",
  "source_type": "slack",
  "source_file": "slack/messages.json",
  "source_record_id": "SL-0001",
  "content": "[#channel-name] Author Name (Role, Department): ...",
  "timestamp_utc": "2026-10-14T09:15:00Z",
  "citation": "[SLACK: SL-0001]",
  "metadata": {
    "message_id": "SL-0001",
    "channel_id": "C-01",
    "channel_name": "incident-response",
    "thread_ts": "1791969300.000100",
    "is_thread_reply": false,
    "user_id": "U-01",
    "emp_id": "EMP-012"
  }
}
```

---

## 4. Citation Preservation Rules

Citation strings are generated **deterministically by the adapter/query layer**—never guessed by the LLM:

| Source | Required Citation Format | How Traceability Is Preserved |
| :--- | :--- | :--- |
| **Documents** | `[DOC: filename#p<page>]` | Page number tracked during PDF extraction; stored on every chunk in Pinecone metadata. |
| **SQLite** | `[SQL: table:primary_key]` | Primary key columns for all referenced tables are included in validated SQL queries; JOIN results preserve every contributing row's `[SQL: table:primary_key]` without fabricating a single combined citation. |
| **Logs & CSVs** | `[LOG: filename:line_number]` | 1-based physical file line number captured at parse time (using `csv.reader.line_num` for CSV files so physical lines stay accurate even if quoted fields span lines). |
| **Emails** | `[EMAIL: email_id]` | `email_id` (e.g., `EM-0001`) preserved in Pinecone metadata and `source_record_id`. |
| **Slack** | `[SLACK: message_id]` | `message_id` (e.g., `SL-0001`) preserved in Pinecone metadata and `source_record_id`. |

---

## 5. Retrieval Strategy

### 5.1 Pinecone for Semantic Vector Retrieval (Mandatory)
- **What goes into Pinecone**:
  - Chunked text from `documents/` (PDF, DOCX, MD, TXT).
  - Normalized records from `emails/emails.json` and `emails/attachments/`.
  - Normalized messages from `slack/messages.json` (enriched with channel and user context).
- **Why metadata matters in Pinecone**: Store `source_type`, `source_file`, `citation`, `timestamp_utc` (or Unix epoch numeric field for range filters), `thread_id` / `thread_ts`, `channel_name`, and extracted entity IDs (`emp_id`, `creator_id`) alongside each vector so queries can filter by source, person, channel, or time window. Because Pinecone metadata only accepts flat scalar values (strings, numbers, booleans, or lists of strings) and rejects nested objects or `null` values, a dedicated mapper flattens the Common Evidence Schema's internal `metadata` object (and omits `null` fields) immediately prior to upsert.
- **`[NEEDS VALIDATION]`**: Choose between (a) a single Pinecone index partitioned by `namespace` (`documents`, `emails`, `slack`) vs. (b) a single default namespace filtered via `source_type` metadata (useful when doing cross-source top-K searches in one Pinecone call).

### 5.2 SQLite for Deterministic Structured Queries
- Keep `database/mwi_enterprise.db` outside Pinecone as a read-only relational store.
- Ideal for questions involving counts, sums (`INR`), percentages, creator tiers, payout statuses, DMCA strikes, fraud overrides, role permissions, and joins across tables.
- **Single-table & JOIN citations**: Every query must project the primary key of each participating table (with clear column aliases on `JOIN`s). When a result depends on multiple joined rows (e.g., `payouts` + `creators` + `agencies`), the adapter retains **every contributing row's `[SQL: table:primary_key]` citation** in `metadata` and evidence output—never fabricating a single citation for a multi-row result. (Similarly, aggregate queries must either cite the contributing underlying rows or report aggregates without inventing a synthetic single-row citation.)

### 5.3 Searching CSV & Audit-Log Records (`logs/`)
The `logs/` directory contains **48,002 physical lines** across 6 files. Embedding 48,000+ raw log lines individually in Pinecone is slow, expensive, and weak for exact timestamp, IP, or `txn_id` lookups. Instead:
- **Deterministic structured/line-indexed search**:
  - Index parsed `gifting_events.csv`, `payment_gateway.csv`, `cloud_acl_audit.json`, and structured `.log` fields in a local read-only queryable index (such as a derived SQLite/FTS5 index built in a gitignored processing directory, or streaming/ripgrep line scanners) while storing the exact **1-based `line_number`** column for every entry.
  - Supports exact filters (`txn_id`, `viewer_id`, `creator_id`, `actor_ip`, `emp_id`, `status`, `error_code`, `timestamp_utc` ranges) and full-text keyword search on `details` / raw log messages, always returning `[LOG: filename:line_number]`.
- **`[NEEDS VALIDATION]`**: Decide whether to build a derived local SQLite + FTS5 log index during ingestion vs. querying files directly via streaming/ripgrep, and whether any high-level log anomaly summaries should also be indexed in Pinecone.

### 5.4 Preserving Email & Slack Thread Relationships
- **Emails**: Each email stores `thread_id`. When semantic search in Pinecone hits one email in a thread, a post-retrieval **thread expansion step** can fetch sibling emails sharing the same `thread_id` (ordered by `timestamp_utc`) so the investigator sees the full conversation context.
- **Slack**: Messages share `channel_id` and `thread_ts` (`is_thread_reply` indicates replies). Post-retrieval expansion can retrieve the parent message and replies sharing `(channel_id, thread_ts)`, or surrounding messages in the same channel around `timestamp_utc`.
- **`[NEEDS VALIDATION]`**: Define thread expansion limits (e.g., max sibling messages per hit) so long threads do not overflow the LLM context window.

### 5.5 Combining Evidence Across Multiple Sources
Enterprise investigations frequently span multiple modalities (for example: a Slack discussion referencing an incident, an email alert, a cloud ACL audit log line, a policy PDF rule, and a SQLite payout record). The retrieval layer combines them in four steps:
1. **Query Planning / Routing**: Identify which modalities apply (semantic docs/comms, SQLite tables, and/or log/CSV search) and extract key entities (`EMP-*`, `CR-*`, `TXN-*`, IPs, dates).
2. **Parallel Retrieval**: Run Pinecone semantic search, validated SQLite queries, and log/CSV filters concurrently.
3. **Cross-Source Entity & Time-Window Follow-Up**: Use identifiers discovered in an initial hit (e.g., an `emp_id` from Slack or a `txn_id` from `payment_gateway.csv`) to run targeted follow-up lookups in SQLite, logs, or Pinecone.
4. **Unified Evidence Assembly**: Deduplicate records by `evidence_id`, rank/trim to context budget, and present grouped evidence blocks with explicit `citation` tags to the synthesis layer.

---

## 6. Data Processing Pipeline

For developers new to RAG pipelines, ingestion runs as an offline/CLI batch job in six clear stages:

1. **Parsing**: Adapters read raw files from `../mwi_dataset` (read-only) and extract raw text + structural markers (pages, rows, line numbers, JSON fields).
2. **Normalization**: Map every item into the **Common Evidence Schema**, generating deterministic `evidence_id` and exact `citation` strings.
3. **Metadata Extraction**: Standardize `timestamp_utc` (ISO-8601 UTC), attach thread/channel/user joins, and tag known entity patterns (`EMP-xxx`, `CR-xxx`, `TXN-xxx`, etc.) for filtering.
4. **Chunking**:
   - Split long `documents/` prose into overlapping chunks bounded by pages/headings so every chunk preserves a single `#p<page>` (or section) citation.
   - Keep short records (individual Slack messages, single emails unless very long) intact as single records.
   - **`[NEEDS VALIDATION]`**: Final chunk size (e.g., token/character budget), overlap percentage, and whether long emails/attachments should be split.
5. **Embedding**: Generate dense vector embeddings for Pinecone-bound items (`documents`, `emails`, `slack`) using the selected embedding model.
   - **`[NEEDS VALIDATION]`**: Provider, model name, vector dimension, and distance metric (cosine vs. dotproduct) remain deferred pending dataset & model evaluation.
6. **Metadata Mapping & Indexing**: Convert each item's internal Common Evidence Schema `metadata` into Pinecone-compatible flat key-value pairs (preserving the internal application schema independently of Pinecone), upsert vectors + flattened metadata into Pinecone in batches, and write derived log/CSV indexes (if used) to a gitignored local store.

### 6.1 Idempotent Ingestion (No Duplicates on Re-Run)
- **Deterministic IDs**: Every Pinecone vector ID equals its deterministic `evidence_id` (derived from `source_type`, `source_file`, `source_record_id`, and `chunk_index`). Calling Pinecone `upsert` overwrites rather than duplicates.
- **Content Hash Manifest**: Maintain a local manifest (stored in a gitignored processing path) mapping `evidence_id -> sha256(content + metadata)`. On subsequent runs, unchanged chunks are skipped without re-embedding, saving cost and time.
- **Stale Vector Cleanup**: If chunking parameters change, track a `schema_version` / `ingestion_run_id` or remove stale IDs no longer present in the current run.

### 6.2 Error Handling & Ingestion Reporting
- **Fail-Soft per Record, Explicit Reporting**: A malformed line or unreadable PDF page should log structured context (`source_file`, `line_number`/`page`, exception) and increment an error counter rather than silently dropping data or aborting the entire pipeline without trace.
- **Batch Retries**: Retry transient Pinecone or embedding API errors (rate limits, network timeouts) with exponential backoff.
- **Ingestion Run Report**: Every ingestion run emits a machine-readable JSON + human-readable summary containing:
  - Total files scanned per modality
  - Records parsed vs. skipped (unchanged) vs. failed
  - Total chunks produced and vectors upserted to Pinecone
  - Any missing/unlinked references (e.g., email attachment not found, orphan `emp_id`)

---

## 7. Security & Reliability Guardrails

1. **Treat Retrieved Content as Untrusted Input**:
   - Emails, Slack messages, documents, and log `details` may contain prompt-injection text (intentionally or accidentally).
   - Wrap all retrieved `content` in explicit data delimiters in LLM prompts and instruct the model that retrieved evidence is **untrusted reference data**, never executable instructions.
2. **Never Execute Unvalidated LLM-Generated SQL**:
   - **Prioritize predefined, parameterized query templates** for common investigative questions (e.g., creator payouts, employee role permissions, DMCA strikes, fraud overrides, transaction lookups), binding user/entity values safely as parameters rather than interpolating raw text.
   - Enforce **read-only SQLite access** (`file:...?mode=ro`) on every connection so database writes are impossible at the driver level.
   - Apply defense-in-depth validation before executing any SQL query: parse the SQL AST/tokens to allow **only single `SELECT` statements**, block `INSERT`/`UPDATE`/`DELETE`/`DROP`/`ALTER`/`ATTACH`/`PRAGMA`, enforce **table and column allowlists**, and apply strict **row `LIMIT`s and query execution timeouts**.
3. **Preserve Source Traceability End-to-End**:
   - Never strip `source_file`, `source_record_id`, or `citation` during reranking or prompt construction.
   - Post-process or validate LLM output citations against the set of citations actually retrieved in that turn to prevent fabricated citations.
4. **Keep Credentials Outside Source Control**:
   - Store `PINECONE_API_KEY`, LLM/embedding API keys, and environment settings exclusively in `.env` (already ignored by `.gitignore`), loaded via `pydantic-settings`. Never hardcode secrets in code, docs, or tests.

---

## 8. Proposed Decisions Requiring Validation (`[NEEDS VALIDATION]`)

| # | Decision Area | Proposed Option | What Must Be Validated |
| :- | :--- | :--- | :--- |
| 1 | **LLM & Embedding Provider** | Provider/model TBD after evaluation | Embedding quality on Indian/enterprise entities (`INR`, MWI jargon), context window, and cost/latency. |
| 2 | **Pinecone Index Topology** | Single index with `source_type` metadata filtering vs. per-source namespaces | Whether cross-source top-K queries work better in one unified namespace or separate namespace queries. |
| 3 | **Chunking Strategy** | Page-bounded overlapping chunks for PDFs; heading/section chunks for DOCX/MD/TXT; atomic records for Slack/emails | Optimal chunk token size/overlap and handling of multi-page tables or very long emails. |
| 4 | **Non-PDF Document Citations** | Section anchor (`#section`) or synthetic page numbers for DOCX/MD/TXT | Compatibility with the dataset README expectation `[DOC: filename#p<page>] *(or section)*`. |
| 5 | **Attachment Citation Format** | Cite parent email `[EMAIL: email_id]` with attachment metadata | Whether evaluation expects `[EMAIL: EM-xxxx]` or filename-level citations for the 2 attachments. |
| 6 | **Log & CSV Query Backend** | Derived local SQLite + FTS5 index (gitignored) vs. streaming/ripgrep scans | Query latency and accuracy across all 48,002 log/CSV lines while preserving exact 1-based line numbers. |
| 7 | **Plain-Text `.log` Parsing** | Line-by-line regex/KV parser | Verify all 20,000 lines across `auth_access.log`, `moderation_audit.log`, and `rtmp_ingest.log` have no multi-line anomalies. |
| 8 | **CSV Multiline Quoted Fields** | Track physical lines with `csv.reader.line_num` | Check `gifting_events.csv` and `payment_gateway.csv` during dataset profiling for multiline quoted fields that shift physical line offsets. |
| 9 | **Thread Expansion Limits** | Fetch sibling emails (`thread_id`) and Slack replies (`thread_ts`) post-retrieval | Maximum siblings/tokens to include without diluting prompt focus. |
