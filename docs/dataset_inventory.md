# Dataset Inventory — MWI Enterprise Investigation Dataset

> **Location**: External sibling directory `../mwi_dataset` (configured via `DATASET_DIR` in `.env`, resolved relative to the repository root). Dataset files are never copied into this repository.

## 1. Dataset Overview & Directory Structure

The **Media Wave Interactive Pvt. Ltd. ("MWI")** dataset (`mwi_dataset`) is a multi-source enterprise investigation corpus for **RAG-Quest 2026**.

- **Time Window**: `2026-07-01T00:00:00Z` to `2026-11-25T23:59:59Z`
- **Timezone**: Strict UTC (`YYYY-MM-DDTHH:MM:SSZ`)
- **Currency**: Indian Rupees (`INR` / `₹`)

```text
../mwi_dataset/
├── README.md
├── database/
│   └── mwi_enterprise.db       # SQLite database (11 tables)
├── documents/                  # 30 corporate & technical documents (.pdf, .docx, .md, .txt)
├── emails/
│   ├── emails.json             # 200 email records
│   └── attachments/            # 2 text attachments
├── logs/                       # 6 operational, security, moderation, and payment log files
│   ├── auth_access.log
│   ├── cloud_acl_audit.json    # JSONL
│   ├── gifting_events.csv      # CSV with header
│   ├── moderation_audit.log
│   ├── payment_gateway.csv     # CSV with header
│   └── rtmp_ingest.log
└── slack/
    ├── channels.json           # 7 channels
    ├── messages.json           # 650 messages
    └── users.json              # 60 users
```

---

## 2. Documents (`documents/`)

Total files: **30**

| Format | Extension | Count |
| :--- | :--- | ---: |
| PDF | `.pdf` | 20 |
| Word Document | `.docx` | 5 |
| Markdown | `.md` | 3 |
| Plain Text | `.txt` | 2 |

---

## 3. Emails (`emails/`)

| Source | Confirmed Records / Files | Physical Lines | Notes |
| :--- | ---: | ---: | :--- |
| `emails/emails.json` | 200 email records | 2,925 | Multi-line JSON array |
| `emails/attachments/` | 2 files | — | `dmca_notice_apex_audio_vortex.txt`, `hdfc_fraud_alert_nov17.txt` |

---

## 4. Slack (`slack/`)

| Source | Confirmed Records | Physical Lines | Notes |
| :--- | ---: | ---: | :--- |
| `slack/messages.json` | 650 messages | 7,152 | Multi-line JSON array |
| `slack/channels.json` | 7 channels | 329 | Multi-line JSON array |
| `slack/users.json` | 60 users | 602 | Multi-line JSON array |

---

## 5. SQLite Database (`database/mwi_enterprise.db`)

All **11 tables** and their confirmed row counts:

| Table | Confirmed Record Count |
| :--- | ---: |
| `agencies` | 12 |
| `channel_status` | 120 |
| `creators` | 120 |
| `dmca_strikes` | 25 |
| `employees` | 60 |
| `fraud_overrides` | 15 |
| `incidents` | 12 |
| `payouts` | 300 |
| `projects` | 15 |
| `role_permissions` | 120 |
| `transactions` | 2,500 |
| **Total** | **3,299** |

---

## 6. Logs (`logs/`) — Physical Line Counts & Confirmed Formats

Physical line counts reflect raw file lines (`\n`-delimited) and are distinguished from confirmed parsed record counts where applicable:

| File | Confirmed Format | Physical Line Count | Confirmed Record Count | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `auth_access.log` | Plain-text log | 5,000 | Not separately parsed | Physical lines only |
| `moderation_audit.log` | Plain-text log | 5,000 | Not separately parsed | Physical lines only |
| `rtmp_ingest.log` | Plain-text log | 10,000 | Not separately parsed | Physical lines only |
| `cloud_acl_audit.json` | **JSONL** (newline-delimited JSON) | 8,000 | 8,000 JSON objects | Keys: `timestamp_utc`, `actor_ip`, `resource`, `action`, `status`, `details` |
| `gifting_events.csv` | **CSV with header** | 10,001 | 10,000 data rows | Header (line 1): `timestamp_utc`, `viewer_id`, `viewer_created_at`, `viewer_ip`, `creator_id`, `item_type`, `amount_inr` |
| `payment_gateway.csv` | **CSV with header** | 10,001 | 10,000 data rows | Header (line 1): `timestamp_utc`, `txn_id`, `gateway_ref`, `event_type`, `amount_inr`, `status`, `error_code` |

---

## 7. Required Citation Formats

Per `../mwi_dataset/README.md`, investigation responses must ground claims using these exact citation formats:

| Source | Required Format | Example |
| :--- | :--- | :--- |
| **Documents** | `[DOC: filename#p<page>]` *(or section)* | `[DOC: MWI_Creator_Monetization_Policy_v4.pdf#p2]` |
| **SQLite** | `[SQL: table:primary_key]` | `[SQL: employees:EMP-001]` |
| **Logs** | `[LOG: filename:line_number]` | `[LOG: cloud_acl_audit.json:1]` |
| **Emails** | `[EMAIL: email_id]` | `[EMAIL: EM-0001]` |
| **Slack** | `[SLACK: message_id]` | `[SLACK: SL-0001]` |

---

## 8. Retrieval Modality Mapping (Structured vs. Text/Vector)

In line with the established architecture plan (deferring detailed schema/index design until deeper schema inspection):

### Structured Querying (SQL / Deterministic Filtering & Aggregation)
- **`database/mwi_enterprise.db` (all 11 tables)**: Requires read-only SQL querying for exact lookups, relational joins (e.g., creators, agencies, payouts, transactions, DMCA strikes, incidents), aggregations (`COUNT`, `SUM`, `GROUP BY`), and primary-key retrieval for `[SQL: table:primary_key]` citations.
- **Structured & semi-structured logs (`gifting_events.csv`, `payment_gateway.csv`, `cloud_acl_audit.json`, and `.log` files)**: High-volume event streams (5,000–10,001 lines each) containing timestamps, IDs (`txn_id`, `viewer_id`, `creator_id`), IP addresses, status flags, and error codes. These require deterministic filtering, time-window correlation, aggregation, and exact 1-based line-number tracking for `[LOG: filename:line_number]` citations rather than vector similarity alone.

### Text / Vector Retrieval (Semantic & Hybrid Search via Pinecone)
- **`documents/` (20 PDF, 5 DOCX, 3 MD, 2 TXT)**: Unstructured policy, compliance, architecture, runbook, postmortem, and financial/meeting prose well suited to page/section-preserving chunking and semantic/hybrid retrieval for `[DOC: filename#p<page>]` citations.
- **`emails/emails.json` & `emails/attachments/` (200 emails, 2 attachments)**: Natural-language threads, escalations, and external notices suited to text/vector retrieval paired with metadata filtering (sender, recipient, subject, timestamp, `email_id`).
- **`slack/messages.json` (650 messages + `channels.json` / `users.json`)**: Conversational engineering, operational, and policy discussions suited to text/vector retrieval enriched with channel and user metadata for `[SLACK: message_id]` citations.

*(Note: Exact lexical/keyword search also complements structured filtering on log `details` or unstructured `.log` lines, and metadata filtering complements semantic retrieval on emails and Slack.)*
