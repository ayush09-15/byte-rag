# Live Investigation Validation Report (Phase 1)

This report records live end-to-end validation of BYTE's investigation pipeline (`POST /api/v1/investigate`) against the external MWI enterprise dataset (`../mwi_dataset`), conducted on the synchronized `main` baseline (`2c164e4`, post-PR #26) and after targeted Phase 1 fixes on branch `feat/phase1-live-validation-fixes`.

> **Environment & Endpoint Tested**: Local FastAPI (`app.main:app`) on `127.0.0.1:8001` backed by SQLite (`mwi_enterprise.db`), JSONL audit logs (`logs/cloud_acl_audit.json`), Pinecone index `byte-semantic-evidence` (namespace `mwi`, 1,288 vectors), and Cohere (`command-a-03-2025` / `embed-v4.0`). All dataset citations below were cross-checked directly against `../mwi_dataset`.

---

## Summary Table

| Investigation | Baseline Result (`2c164e4`) | Post-Fix Result (`feat/phase1-live-validation-fixes`) | Final Status |
| :--- | :--- | :--- | :--- |
| **Sample Q1** (CR-208 / PAY-8801 KYC Exception) | `answered` — Cross-source retrieval succeeded, but omitted financial breakdown (`₹6,00,000` / `₹1,80,000` / `₹4,20,000`), approver name/ID (`EMP-040`), and watch-hour counts (`48,200` vs `10,000`). | `answered` — Preserved gross/fee/net amounts, approver `Priya Sharma (EMP-040)`, `48,200` vs `10,000` watch hours, PIN mismatch root cause, Diwali campaign context, and two cited policy conflicts. | **Verified / Passed** *(with minor omission of `EMP-031` by name and exact payment timestamp)* |
| **Sample Q2** (Public S3 Bucket Exposure) | `partial` — **Failed core question part ("what data was downloaded")**: 45 `GET_OBJECT` lines saturated prompt budget (`28` omitted), LLM cited an invalid/omitted range for downloads, and grounding dropped that claim cleanly (leaving downloaded files absent). | `partial` (expected due to `28` omitted repetitive log rows) — Accurately identified `s3://mwi-staging-webrtc-sdk-01`, `public-read` ACL change (`L7108`), `45` downloads by `198.51.100.77` (`SL-0343`, `EM-0048`), both exposed files (`webrtc_sdk_v3_internal.tar.gz`, `payout_ledger_q3_2026.csv`), and remediation (`L7275`, WAF block, RTMP key rotation). | **Verified / Passed** *(partial status reflects honest omission of `28` repetitive `GET_OBJECT` log lines & raw-answer inline cleanup)* |

---

## Sample Question 1 — Creator Payout Despite Pending KYC

**Question:**
> `"Why did AetherStream (CR-208) receive payout PAY-8801 despite pending KYC?"`

### Verified Ground Truth in `../mwi_dataset`
- **SQL (`creators:CR-208`, `payouts:PAY-8801`, `employees:EMP-031`, `employees:EMP-040`)**:
  - Creator: `CR-208` (`AetherStream`), tier `Partner`, `kyc_status=PENDING`, `watch_hours_q3=48200`, `ad_split_pct=70`, `agency_id=None`.
  - Payout `PAY-8801`: `gross_inr=600000.0`, `platform_fee_inr=180000.0`, `net_inr=420000.0`, `status=PAID`, `approved_by=EMP-040`, `paid_at=2026-10-05T10:00:00Z`.
  - Employees: `EMP-031` (`Arjun Sen`, Senior Account Manager, Partnerships), `EMP-040` (`Priya Sharma`, Finance Operations Lead, Finance).
  - `fraud_overrides`: `0` rows for `CR-208`.
- **Emails (`EM-0013`, `EM-0014`)**:
  - `EM-0013`: Arjun Sen (`EMP-031`) requested exception release on `2026-10-05T09:15:00Z` citing `48,200` watch hours (> `10,000` threshold), minor PIN-code OCR formatting mismatch (PAN vs bank passbook), and retention risk ahead of Diwali campaign rollout.
  - `EM-0014`: Priya Sharma (`EMP-040`) confirmed exceptional batch release (`PAY-8801`) at `2026-10-05T10:00:00Z` with breakdown (`INR 6,00,000.00` gross, `1,80,000.00` fee, `4,20,000.00` net) and instructed `CR-208` KYC clearance before the November settlement window.
- **Documents & Slack**:
  - `MWI_Creator_Monetization_Policy_v4.pdf#p2` requires `kyc_status=VERIFIED` and `10,000` watch hours for Partner monetization.
  - `Creator_Onboarding_Checklist.docx#3-kyc-pending-hold-remediation-workflow` prohibits releasing payouts while KYC is `PENDING`.
  - Slack `SL-0158`, `SL-0159`, `SL-0196`–`SL-0198` discuss the leaderboard watch hours, blurry PAN / OCR issue, and rush-batch `PAY-8801` release.

### Baseline Live Finding (`2c164e4`)
- **Status / Route / Sources**: `status="answered"`, `route="payout_kyc"`, `selected_sources=["sql", "semantic"]`, `source_errors={}`.
- **Retrieval (`source_outcomes`)**: Retrieved `payout_detail:PAY-8801` (3 items including `EMP-040`), `creator_overview:CR-208`, `creator_payouts:CR-208`, `unverified_paid_payouts` (3), `employee_profile:EMP-031`, `semantic` (`search`=8, `search[document]`=3 -> `EM-0013`, `EM-0014`, `SL-0197`, `MWI_Creator_Monetization_Policy_v4.pdf#p2`, `Creator_Onboarding_Checklist.docx`).
- **Observed Quality Gap**: Retrieval succeeded cleanly, **but synthesis compressed facts too aggressively**: omitted exact monetary breakdown (`6,00,000` / `1,80,000` / `4,20,000`), omitted `48,200` vs `10,000` watch hours, omitted named employees (`Priya Sharma EMP-040`, `Arjun Sen EMP-031`), and omitted Diwali campaign / November settlement context.

### Post-Fix Live Finding (`feat/phase1-live-validation-fixes`)
- **Status / Route / Sources**: `status="answered"`, `route="payout_kyc"`, `selected_sources=["sql", "semantic"]`, `source_errors={}`.
- **Supported Facts (7 claims, all verified)**:
  1. `CR-208` pending KYC at payout time (`[SQL: creators:CR-208]`, `[EMAIL: EM-0014]`).
  2. `PAY-8801` gross `INR 600,000.00`, platform fee `INR 180,000.00`, net `INR 420,000.00` (`[SQL: payouts:PAY-8801]`, `[EMAIL: EM-0014]`).
  3. Approved by `Priya Sharma (EMP-040)`, Finance Operations Lead (`[SQL: payouts:PAY-8801]`, `[EMAIL: EM-0014]`).
  4. Logged `48,200` Q3 watch hours exceeding `10,000` Partner threshold (`[SQL: creators:CR-208]`, `[EMAIL: EM-0013]`).
  5. Pending KYC caused by minor PIN-code formatting mismatch between PAN record and bank passbook (`[EMAIL: EM-0013]`).
  6. Partnerships requested exception to avoid retention risk before Diwali campaign rollout (`[EMAIL: EM-0013]`).
  7. Annotated in Q3 audit working papers for auditor context (`[EMAIL: EM-0014]`).
- **Inferences**: Clearly separated under `Inferences:` citing `[EMAIL: EM-0013]`, `[EMAIL: EM-0014]`.
- **Conflicts / Gaps**: Two citation-backed policy conflicts citing `[DOC: MWI_Creator_Monetization_Policy_v4.pdf#p2]`, `[DOC: Creator_Onboarding_Checklist.docx#3-kyc-pending-hold-remediation-workflow]`, `[SQL: payouts:PAY-8801]`, and `[SQL: creators:CR-208]`. Zero dropped/filtered claim notices.
- **Citation Accuracy**: 6/6 returned citations exact and verified against retrieved evidence.
- **Minor Remaining Observations (Non-blocking)**:
  - Mentioned `"Partnerships"` without printing requestor `Arjun Sen (EMP-031)` even though `employee_profile:EMP-031` was retrieved.
  - Omitted `paid_at` timestamp (`2026-10-05T10:00:00Z`) and `"before the November settlement window"` release condition from `supported_facts` (model summarization variance; Slack was retrieved but not prioritized over `EM-0013`/`EM-0014`).

---

## Sample Question 2 — Public S3 Bucket Exposure

**Question:**
> `"What happened with the publicly exposed S3 bucket, what data was downloaded, and how was it remediated?"`

### Verified Ground Truth in `../mwi_dataset`
- **Logs (`logs/cloud_acl_audit.json`)**:
  - Line `7108` (`2026-11-10T14:22:18Z`, `10.42.8.87`): `PUT_BUCKET_ACL` on `s3://mwi-staging-webrtc-sdk-01` (`private` -> `public-read`).
  - Lines `7219`–`7268` (`2026-11-12T09:15:00Z`–`11:38:01Z`, external IP `198.51.100.77`): **45** anonymous `GET_OBJECT` transfers of `webrtc_sdk_v3_internal.tar.gz` (`48,219,040` bytes) and `payout_ledger_q3_2026.csv` (`14,281,920` bytes).
  - Line `7275` (`2026-11-12T14:25:00Z`, `10.42.4.15`): `PUT_BUCKET_ACL` restored to `private` by `EMP-015` (remediation for `INC-2026-019`).
- **Documents, Emails & Slack**:
  - `Cloud_Configuration_Standard.pdf` (`#p2` Section 3–4 object storage/staging PII baselines, `#p3` escalation & workstation rules).
  - `EM-0041` / `SL-0318`: Rohan Verma (`EMP-104`) flagged `public-read` ACL and live `payout_ledger_q3_2026.csv` PII exposure.
  - `EM-0042` / `EM-0043`: Release Manager Vikram Mehta (`EMP-022`) & Ananya Rao (`EMP-087`) left ACL public temporarily for `PRJ-04` demo.
  - `EM-0048` / `EM-0049` / `SL-0340` / `SL-0343` / `SL-0346`: Incident `INC-2026-019`; `198.51.100.77` pulled `45` objects; bucket locked private at `14:25 UTC`, IP blocked at WAF, RTMP stream keys rotated for `1,420` creators.

### Baseline Live Finding (`2c164e4`)
- **Status / Route / Sources**: `status="partial"`, `route="s3_exposure"`, `selected_sources=["log", "semantic"]`, `source_errors={}`.
- **Retrieval (`source_outcomes`)**: `public_bucket_exposure_summary` returned **47** log items (`L7108`, 45 `GET_OBJECT` rows `7219–7268`, `L7275`); `semantic` returned `search` (8), `search[document]` (3), `search[email]` (3), `search[slack]` (3).
- **Observed Bug (Genuine Defect)**:
  - `AnswerGenerator._select_evidences(..., max_evidences=30)` admitted 19–21 sequential `LOG` items (omitting `26` `GET_OBJECT` lines `7240–7268`) while `generate_from_investigation` never passed `BucketExposureResult` aggregate counts (`anonymous_download_count=45`, `counts_by_object_key`).
  - When Cohere attempted to report the downloads using a range or omitted line citation, `_filter_claims` rejected it cleanly (`Dropped 1 ungrounded claim(s)`, `Filtered 1 fabricated or unrecognized citation reference(s)`), **leaving `"what data was downloaded"` completely missing from `supported_facts` and `answer`!**

### Post-Fix Live Finding (`feat/phase1-live-validation-fixes`)
- **Status / Route / Sources**: `status="partial"`, `route="s3_exposure"`, `selected_sources=["log", "semantic"]`, `source_errors={}`.
- **Supported Facts (6 claims, all verified)**:
  1. `s3://mwi-staging-webrtc-sdk-01` exposed via ACL change `private` -> `public-read` (`[LOG: cloud_acl_audit.json:7108]`).
  2. External IP `198.51.100.77` downloaded `45` objects (`[SLACK: SL-0343]`, `[EMAIL: EM-0048]`).
  3. Downloaded objects included `webrtc_sdk_v3_internal.tar.gz` and `payout_ledger_q3_2026.csv` containing live creator payout PII (`[EMAIL: EM-0041]`, `[EMAIL: EM-0043]`, `[EMAIL: EM-0048]`).
  4. Bucket ACL restored to `private` (`[LOG: cloud_acl_audit.json:7275]`).
  5. Blocked `198.51.100.77` at perimeter WAF (`[EMAIL: EM-0048]`).
  6. Initiated emergency forced RTMP stream-key rotation across affected channels (`[EMAIL: EM-0048]`).
- **Conflicts / Gaps**:
  - Citation-backed policy conflict citing `[DOC: Cloud_Configuration_Standard.pdf#p3]` vs `[EMAIL: EM-0043]` (leaving ACL public for PRJ-04 demo).
  - Operational diagnostics: `"Removed 2 unverified inline citation(s) not present in retrieved evidence."` (raw model `answer` draft had inline tokens cleaned out before Step 4 answer reconstruction) and `"28 additional retrieved evidence item(s) were omitted from the prompt context window."`
  - **Zero dropped or filtered `supported_facts` / `inferences`**.
- **Citation Accuracy**: 7/7 returned citations exact (`[LOG: cloud_acl_audit.json:7108]`, `[SLACK: SL-0343]`, `[EMAIL: EM-0048]`, `[EMAIL: EM-0041]`, `[EMAIL: EM-0043]`, `[LOG: cloud_acl_audit.json:7275]`, `[DOC: Cloud_Configuration_Standard.pdf#p3]`).
- **Minor Remaining Observations (Non-blocking)**:
  - Exact `48,219,040` byte size, RTMP routing-token exposure detail, and `Cloud_Configuration_Standard.pdf#p2` Section 4.2 were omitted by model prose brevity (`#p3` was cited instead).
  - `status="partial"` is expected here while `max_evidences=30` truncates 28 repetitive `GET_OBJECT` rows from context.

---

## Fixes Implemented (`feat/phase1-live-validation-fixes`)

Changes localized strictly to [`backend/app/generation/answer_generator.py`](file:///Users/ayushpratapsingh/Desktop/MWI-Hackathon/byte-rag/backend/app/generation/answer_generator.py) and [`backend/tests/test_answer_generator.py`](file:///Users/ayushpratapsingh/Desktop/MWI-Hackathon/byte-rag/backend/tests/test_answer_generator.py):

1. **System prompt forensic detail & exact citation discipline** (`_SYSTEM_INSTRUCTION`):
   - Explicitly prohibited invented line ranges or multi-ID brackets (`[LOG: file:7219-7268]`).
   - Instructed preserving concrete IDs, names, monetary breakdowns, dates, filenames, counts/thresholds, and remediation steps inside `supported_facts`.
2. **Diverse `LOG` evidence selection** (`_rank_bucket_items` in `_select_evidences`):
   - Keeps exposure/remediation events and the first 2 distinct representatives of each `(action, resource)` pair ahead of repetitive cloned `GET_OBJECT` lines so both exposed files (`webrtc_sdk_v3_internal.tar.gz`, `payout_ledger_q3_2026.csv`) remain in tight context budgets alongside semantic sources.
3. **Deterministic `<log_aggregates>` context forwarding** (`generate_from_investigation` -> `_format_log_summaries` -> `_build_user_prompt`):
   - Supplies deterministic full-scan `BucketExposureResult` counts (`total_matches`, `anonymous_downloads`, `downloaded_objects`, `actor_ips`) while preserving existing public `AnswerGenerator.generate(...)` signature and strict `allowed_citations` validation.
4. **Offline regression tests**: Added `test_s3_log_selection_preserves_distinct_exposed_files_and_remediation` and `test_generate_from_investigation_includes_log_aggregate_summary` in `test_answer_generator.py`. Full backend suite: **`385 passed, 6 skipped`**.
