# Evaluation & Hallucination Resistance Plan

> Status: **Planned** (foundation stage — no retrieval or generation implemented yet).

## Objectives

Because BYTE is an enterprise investigation chatbot operating over multi-source evidence (documents, SQLite, emails, Slack, logs), answers must be **verifiable**, **cross-source consistent**, and **resistant to hallucination**.

## Planned Evaluation Dimensions

1. **Citation Precision & Recall**
   - Every factual claim must map to an exact retrieved record (`file_path`, `page`/`section`, `message_id`, `email_id`, `log_line`, or SQL `table`/`row_id`).
   - Verify cited identifiers actually exist in the source dataset and support the stated claim.
2. **Cross-Source Synthesis Accuracy**
   - Test investigative questions requiring correlation across at least two modalities (e.g., Slack message + payment log + SQLite record, or email + policy PDF).
3. **Structured SQL Correctness**
   - Validate generated/parameterized SQL queries against expected aggregations, joins, and row counts on the SQLite database (read-only).
4. **Abstention & Unanswerable Query Handling**
   - Include negative/out-of-scope test cases where the dataset contains insufficient or conflicting evidence; verify BYTE explicitly reports the gap rather than fabricating facts.
5. **Retrieval Quality Metrics**
   - Track Recall@K / MRR for semantic (Pinecone) and hybrid retrieval stages prior to LLM synthesis.

## Planned Test Harness

- Curate an evaluation benchmark dataset (`evals/`) after inspecting `../mwi_dataset` (storing only synthetic/reference evaluation queries and expected citation IDs, never copying raw dataset files).
- Run automated regression checks via `pytest` whenever chunking, retrieval, or prompt/synthesis logic changes.
