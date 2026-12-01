# Outpeer Data Science Capstone — rubric alignment

**Source:** Outpeer document `DS Capstone requirements.docx.pdf` (4 pages).  
**Project:** AI Sales ML Capstone — ML classification and prioritization of B2B customer requests.  
**Evidence boundary:** all datasets and metrics are synthetic; no real customer validation is claimed.

| Criterion | Weight | Evidence in this project | Status / remaining check |
|---|---:|---|---|
| Business Understanding + EDA | 25% | Business problem, stakeholders, four operational classes, literature and product review, functional/non-functional requirements, success metrics, data-quality checks, class distribution and message-length analysis. | Prepared. EDA summary and class counts are available in `reports/eda/`; charts are included in the report package. |
| ML Modeling | 25% | TF-IDF feature extraction, Logistic Regression, DummyClassifier baseline, stratified train/test split, diagnostic holdout, frozen final test, stress suite, per-class metrics and error analysis. | CI-tested: fixed Logistic Regression reference, tuned Logistic Regression, LinearSVC and char_wb TF-IDF were compared with 3-fold CV inside the training partition and a descriptive internal development split. LR and SVM tied at CV Macro-F1 0.973; frozen final test was not used. Template-held-out CV (0.665 ± 0.098) documents template leakage behind the internal 0.892; stress values (v2 0.875, v1 0.755) are diagnostic only. |
| Originality / topic and dataset | 20% | Domain-specific B2B medical-equipment requests with price, technical, delivery and service categories. | Domain relevance is demonstrated. The dataset is synthetic, so originality is in the applied problem framing and taxonomy, not in a claim of real customer discovery. |
| Presentation (rubric: Demo Day; for Dec'2025 replaced by a recorded defense video) | 15% | 10-slide presentation, recorded video defense script (≤10 min target), model explanation, EDA visuals, confusion matrix, limitations and Q&A preparation. | Prepared. Primary live demo is local Streamlit. The TezPharm CRM «Песочница» (isolated QA service) is optional and shown only after acceptance passes; rehearse the 10-minute limit. |
| Deployment | 10% | GitHub repository, Python source, committed synthetic sample data, local Streamlit demo (primary), CI on Python 3.11 and 3.13; optional TezPharm CRM «Песочница» with isolated QA backend and hash-pinned Capstone classifier (acceptance pending). | CRM QA runtime loaded the hash-pinned Capstone artifact and completed ML warmup; authenticated QA send/history endpoints returned HTTP 200; QA telemetry recorded ML abstentions below the configured threshold, with no business actions from shadow telemetry. The QA backend change remains a draft in the private CRM repository and is deployed only to the isolated QA service. Final browser acceptance through the main CRM UI and local artifact checksum reconciliation remain. |
| Intermediate report | 5% | Updated six-page report with business context, data, EDA, methodology, results, limitations and references. | Prepared as v1.2 (Word). Actual Google Classroom submission status is not confirmed by the available records. |

## Formal assessment conditions

- The rubric states that the project score must be **above 50%** to receive the certificate.
- The rubric PDF limits the Demo Day presentation to **10 minutes**. Official Outpeer update relayed by the author on 2026-12-01: for Data Science Dec'2025 there is no Demo Day or online defense. Required: final Capstone project, recorded defense video, final presentation and Final Report, all in one Google Drive folder; the link goes to the Outpeer curator via Telegram; deadline 31.12.2026 inclusive. Video length is not specified; ≤10 minutes is used as a working assumption.
- The project may be individual or pair-based. If pair-based, the report and presentation must state each participant's contribution.
- The project submission requires a GitHub/Streamlit (or equivalent) project with example data, source code and a reproducible demonstration.

## Non-negotiable evaluation safeguards

1. All reported metrics must be labelled synthetic.
2. The frozen final test contains 40 examples and remains untouched by model selection or hyperparameter tuning.
3. The 32-case diagnostic holdout was already inspected; it is not an independent final test.
4. Priority is rule-based, not an ML prediction.
5. The maximum `predict_proba` value is not calibrated on real customer traffic.
6. The current prototype is not production-ready and does not demonstrate measured business impact.

## Final closeout checks

- [x] PR #8 CI passes on Python 3.11 and 3.13; merge only after the final PR head is checked.
- [ ] Verify the contents of Defense Package v1.3 against the latest `main` snapshot and the v5 presentation/report v1.2; package contents have not yet been independently audited.
- [ ] Verify the local Python environment against pinned scikit-learn 1.9.1 and load the trusted saved local model without a version warning; compare its SHA-256 with the QA runtime hash.
- [ ] Run a fresh synthetic acceptance through the main CRM «Песочница» after the current QA backend deployment; inspect model ID/hash, ML status and confidence in the trace, then rehearse the 10-minute presentation.
- [ ] Reconcile the local Capstone `models/classifier.joblib` SHA-256 with `7327f142f08df29f0d5e433ea44018ec1eec492712698ea6c96e71e82f9a6eb2`. Streamlit is the primary demo; the CRM Sandbox is optional.
- [ ] Confirm the intermediate report submission in Google Classroom.
- [x] Submission channel and deadline confirmed by Outpeer (relayed 2026-12-01): Google Drive folder → curator via Telegram, by 31.12.2026.
- [ ] Record the defense video (Streamlit live demo) and place all four required items in the Google Drive folder.
