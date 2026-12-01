# Capstone — defense readiness and next steps

**Current status (2026-11-13; updated 2026-12-01):** the four-class NLP/ML prototype, synthetic evaluation, source code, sample data, defense report and 10-slide presentation are prepared. Decision 2026-12-01: the primary live demo is local Streamlit; the TezPharm CRM «Песочница» (isolated QA backend) is an optional additional demo, only after acceptance passes. The current task is academic defense readiness — not expansion or acceptance testing of the commercial TezPharm AI Sales Agent.

## 1. Frozen results to use consistently

- Training v2: 294 synthetic requests, four classes.
- Internal split: 74 examples; TF-IDF + Logistic Regression Macro-F1 = **0.892**; DummyClassifier Macro-F1 = **0.102**. Optimistic because of template leakage (55 of 74 test rows share a template with train).
- Template-held-out CV (diagnostic, training data only): Macro-F1 = **0.665 ± 0.098**.
- Previously inspected diagnostic holdout: 32 examples; Macro-F1 = **0.719**, 9 errors. It is not an untouched final test.
- Frozen final synthetic test: 40 examples; Macro-F1 = **0.622**, accuracy = **0.625**, 25 correct and 15 errors.
- Stress suite (diagnostic; inspected during development): 24 examples; model v2 Macro-F1 = **0.875**, accuracy = 0.875; historical model v1 Macro-F1 = **0.755**, accuracy = 0.750.
- Priority is determined by explicit rules, not a trained ML model.
- No real-customer validation, calibrated probabilities or measured economic effect is available.
- Confidence diagnostic (2026-12-01, `reports/confidence_analysis.json`): on wording not seen in training the max `predict_proba` never reaches 0.72, so the QA Sandbox would abstain on all such messages. Expect abstention in any CRM demo with new wording.

These values are the reporting baseline. Keep README, evaluation protocol, intermediate report, slides and oral script synchronized. Do not rerun the frozen final evaluation or tune against its 40 examples.

## 2. Deployment/demo evidence

Historical record of the optional CRM demo (Streamlit is the primary demo since 2026-12-01). The CRM «Песочница» page's server-side bridge forwards sandbox requests to the pinned QA backend; the CRM Production UI is only the entry point. The model inference itself runs only in QA.

Verified on 2026-11-13:
- The latest QA backend deployment succeeded and the service is online.
- QA runtime loaded `outpeer-capstone-classifier-v1`; recorded artifact SHA-256: `7327f142f08df29f0d5e433ea44018ec1eec492712698ea6c96e71e82f9a6eb2`.
- Runtime warmup for the same model ID and hash reported ready.
- Authenticated QA internal send/history requests returned HTTP 200; invalid-secret negative checks returned HTTP 401.
- QA Outbox delivery is disabled; shadow telemetry records no business actions.
- QA Preview end-to-end runner scenarios completed PASS after the latest QA backend deployment. One intermediate scenario failed a repeated-request assertion, then a subsequent rerun passed all checks.
- The QA ML result may correctly be `abstained_low_confidence` when confidence is below 0.72. This is safe abstention, not a classification success and not a model-loading failure.
- The QA runtime marks the artifact as `synthetic_capstone_artifact_unvalidated_on_live_data`.

Important: Preview acceptance is not the same as a fresh test through the main CRM UI. The main CRM UI had successful sandbox requests on 2026-11-12, before the latest QA backend deployment. A new post-deployment main-CRM UI acceptance is still open.

## 3. Closeout checklist

1. **Main CRM UI acceptance — open.** From the main CRM UI, submit one synthetic message through «Песочница». Confirm the result appears in history and the technical trace shows the Capstone model ID, hash, ML status and confidence. Confirm the request is routed to QA and no external delivery or Production inference occurs.
2. **Local artifact provenance — open.** Compare the local `models/classifier.joblib` SHA-256 with `7327f142f08df29f0d5e433ea44018ec1eec492712698ea6c96e71e82f9a6eb2`. The binary model is intentionally excluded from GitHub, so the comparison must use the user's local artifact. Do not replace or retrain it merely to make the hashes match. Note (2026-12-01): the joblib SHA-256 depends on the Python/numpy environment (a rebuild on Python 3.11 and 3.13 gives different hashes with identical `predict_proba`), so a hash mismatch alone does not prove a different model; compare predictions on the holdout and stress suites as well.
3. **Local environment — partly prepared.** Python 3.11/3.13, VS Code and Git are installed. Repository `requirements.txt` pins scikit-learn to **1.9.1**, the recorded serialization version. Verify the local environment loads the trusted saved artifact without `InconsistentVersionWarning`; do not silently substitute another model.
4. **Reproducibility — code/CI evidence prepared.** The repository has safe demo paths and tests; the earlier CI verification covers Python 3.11 and 3.13. Use the README's isolated demo output paths. Do not run the frozen final evaluation.
5. **Defense rehearsal — open.** Rehearse the 10-minute presentation with Streamlit as the primary demo. Add the CRM «Песочница» only after acceptance passes. Explain abstention honestly: on new wording the confidence stays below 0.72 (see `reports/confidence_analysis.json`), so abstention is the expected result.
6. **Submission confirmation — open.** Confirm that the intermediate report v1.2 was actually submitted in Google Classroom and retain evidence of submission.
7. **Submission logistics — confirmed 2026-12-01 (relayed by the author).** No Demo Day; recorded defense video + final presentation + Final Report + final project in one Google Drive folder, link to the Outpeer curator via Telegram, deadline 31.12.2026. Open: record the video.
8. **Package integrity — open.** The v1.3 ZIP was generated after the v5 presentation files, but its internal manifest has not yet been independently checked against the latest repository and report. Verify contents before treating it as the final submission archive.

## 4. Model comparison and interpretation

A separate 3-fold GridSearchCV comparison was run on the training partition of synthetic v2, with a descriptive check on the internal development split. Logistic Regression and LinearSVC tied at CV Macro-F1 0.973. This development-only comparison was run after the classifier was frozen and does not justify changing the saved Capstone classifier or claiming real-world performance.

The internal-to-final score drop (0.892 to 0.622) is a key finding: performance on templated internal synthetic data does not establish robust generalization to new wording. The weakest final-test class is `service_request` (F1 = 0.50; recall = 0.40). A confidence score from `predict_proba` is not calibrated on real customer traffic.

## 5. Non-negotiable integrity and safety rules

- All training, diagnostic, final and stress examples are synthetic. Never present them as real customer data.
- Do not rerun `src/evaluate_final` or tune against the frozen 40 final examples.
- Do not describe the 32-case diagnostic holdout as independent final validation.
- Do not claim a learned ML priority model, calibrated confidence, production readiness or measured business impact.
- Do not merge the QA-only ML integration change or deploy new Production code for this Capstone demo.
- Do not change Production environment variables, databases, model flags, channels or Outbox.
- Do not expose credentials, customer identifiers or raw conversation logs.
- Keep this academic project separate from commercial TezPharm AI Sales Agent feature acceptance.

## 6. Future research after the academic defense

A later real-world study would require permission to use anonymized inquiries, an independently agreed labeling guide, independent labeling, customer/conversation-level splits, a newly frozen external test set, class-level evaluation and human review. This is future work, not evidence already established by the current Capstone.
