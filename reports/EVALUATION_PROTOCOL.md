# Evaluation protocol — AI Sales ML Capstone

**Status:** results frozen for the current defense version  
**Data scope:** synthetic examples only; no real customer messages were used.

## 1. Dataset and task

The v2 training dataset contains **294 synthetic requests** across four mutually exclusive classes:

- `price_request`
- `technical_question`
- `delivery_request`
- `service_request`

The recorded internal split contains 220 training and 74 test examples. The project also has:
- a 32-example manually authored synthetic diagnostic holdout, already inspected during development;
- a separate frozen synthetic final test of 40 examples (10 per class);
- a 24-example synthetic stress suite.

## 2. Recorded evaluation results

| Evaluation set | N | Macro-F1 | Accuracy | Errors | Interpretation |
|---|---:|---:|---:|---:|---|
| Internal v2 split | 74 | 0.892 | 0.892 | 8 | Internal development estimate; optimistic because of template leakage (§2.1) |
| Diagnostic holdout | 32 | 0.719 | 0.719 | 9 | Previously inspected; not an independent final test |
| Frozen final synthetic test | 40 | 0.622 | 0.625 | 15 | Primary final estimate for this prototype version |
| Stress suite, model v2 | 24 | 0.875 | 0.875 | 3 | Diagnostic only; suite was inspected during development (§2.2) |
| Stress suite, model v1 (historical) | 24 | 0.755 | 0.750 | 6 | Historical value for the earlier 240-row model v1; diagnostic only |
| Template-held-out CV (training data only) | 294 rows, 85 templates | 0.665 ± 0.098 | — | — | Separate diagnostic estimate; 4 folds × 5 seeds (§2.1) |

The internal DummyClassifier baseline on the 74-example split has Macro-F1 **0.102**. It is compared with Logistic Regression on the same split.

The frozen final test correctly classified 25 of 40 examples. The weakest reported class is `service_request` (F1 = 0.50; recall = 0.40). The difference between the internal score (0.892) and the final synthetic score (0.622) is an important finding: performance on templated internal data does not establish robust generalization to new wording.

These are the values recorded in the project README and intermediate report. Do not replace them with the earlier stale holdout value (approximately 0.624 / 11 errors).

### 2.1 Template leakage in the internal split

The v2 dataset combines 240 generator rows (31 templates × 5 item names × a running number) with 54 hand-written phrases. `src/train.py` splits by row, so the same template can appear in both train and test. In the recorded 74-row internal test:

| Subset of internal test | Rows | Macro-F1 | Errors |
|---|---:|---:|---:|
| All rows (recorded) | 74 | 0.892 | 8 |
| Template also present in train (item and/or number differ) | 55 | 1.000 | 0 |
| — of which differ from a train row only by the number | 30 | 1.000 | 0 |
| Hand-written phrases with no template in train | 19 | 0.571 | 8 |

`src/evaluate_grouped_cv.py` re-fits the recorded configuration (word TF-IDF (1,2) + Logistic Regression, C=1.0) inside cross-validation on the 294 training rows only. Row-level StratifiedKFold gives Macro-F1 0.942 ± 0.025; StratifiedGroupKFold with each template held out in one fold gives **0.665 ± 0.098** (min 0.447, max 0.844). Output: `reports/template_heldout_cv.json`. The 0.892 figure is correctly computed but mostly measures recall of seen templates; the template-held-out estimate is closer to the frozen final 0.622. The saved model, training data and frozen final test are unchanged.

### 2.2 Stress suite lineage

The 24-case stress suite (`src/evaluate_stress.py`, unchanged since commit `892b182`) was added before the training data was expanded. The same cases, metric and training script give:

| Model | Training data | Stress Macro-F1 | Errors |
|---|---|---:|---:|
| v0 | 12 base templates, 240 rows | 0.525 | 11 |
| v1 | + `EXTRA_TEMPLATES` (31 templates), 240 rows | 0.755 | 6 |
| v2 (saved Capstone model) | v1 + 54 hand-written `EXAMPLES`, 294 rows | 0.875 | 3 |

The earlier 0.755 value was recorded for v1 and was not recomputed when v2 became the saved model. The added templates and examples include close paraphrases of stress cases, so the suite was effectively inspected during development. Report both stress values only as diagnostic results, never as an independent test.

## 3. Method and interpretation

- Text representation: TF-IDF.
- Classifier: Logistic Regression.
- Baseline: DummyClassifier.
- Priority: separate transparent business rules; **not** a trained ML prediction.
- The displayed maximum `predict_proba` score is not calibrated on real customer traffic and must not be described as a calibrated probability.
- The configured QA abstention threshold is 0.72. A result of `abstained_low_confidence` means the system deliberately withholds a category below that threshold; it does not mean the model failed to load.

### 3.1 Confidence and abstention diagnostic (added 2026-12-01)

`src/evaluate_confidence.py` measures how much traffic each documented threshold lets through. It uses template-held-out out-of-fold predictions on the training data (1,470 predictions, 4 folds × 5 seeds) and the two already inspected sets; the frozen final test is not loaded and no threshold is tuned. Output: `reports/confidence_analysis.json`.

| Set | N | Median max-proba | Max | Share ≥ 0.50 | Share ≥ 0.72 | Share ≥ 0.80 |
|---|---:|---:|---:|---:|---:|---:|
| Template-held-out OOF (training data) | 1,470 | 0.341 | 0.656 | 2.6% | 0% | 0% |
| Diagnostic holdout (inspected) | 32 | 0.372 | 0.617 | 12.5% | 0% | 0% |
| Stress suite (inspected) | 24 | 0.418 | 0.599 | 16.7% | 0% | 0% |

Findings: (1) with four classes and C=1.0 the probabilities are compressed (uniform guess = 0.25), so the QA threshold 0.72 abstains on every new wording observed here, and the `src/confidence_gate.py` "auto candidate" route (≥ 0.80) never fires; (2) confidence ranks correctness only weakly (OOF AUROC 0.668; accuracy is 0.50 in the < 0.30 bin and 0.93 in the 0.40–0.50 bin, but 0.50 above 0.50 on 38 cases). No threshold is validated. The honest operating rule for this prototype is: every prediction is a suggestion for a manager. Calibration or a new threshold would require a new model version and a new untouched test set; it is not done in this Capstone version.

## 4. Evaluation integrity rules

1. Do **not** rerun `python -m src.evaluate_final` for tuning or score improvement. The 40-example final set is frozen and has already been evaluated.
2. Do not copy final-test texts into training or use final-test errors to tune the current model while continuing to call the result an independent final evaluation.
3. The 32-example diagnostic holdout and the 24-example stress suite have already been inspected. Their scores are development evidence, not untouched tests.
4. Report sample counts, Macro-F1, accuracy, per-class results and confusion matrix together where available.
5. Clearly label every dataset and metric as synthetic.
6. Do not claim real-world accuracy, business impact, calibrated confidence, or autonomous routing.

## 5. Limitations and next research stage

All datasets are synthetic and relatively small. The frozen final set has only 40 examples, so its estimate is uncertain and does not establish production readiness. A single-label classifier cannot represent multiple simultaneous intents in one message. Priority is rule-based.

A future real-world study requires permission to use anonymized messages, an independently agreed labeling guide, customer/conversation-level splits to prevent leakage, a newly frozen external test set, and human review. This is future work, not a prerequisite to honestly presenting the current educational prototype.

## 6. Deployment/demo scope and system boundary

The primary live demonstration is local Streamlit, reproducible from this repository. An optional additional demonstration — shown only after acceptance passes; it has not passed yet — uses the existing TezPharm CRM «Песочница» page as the UI and an isolated QA backend as the inference environment:

```text
CRM «Песочница» UI
       |
       v
server-side QA bridge
       |
       v
isolated QA backend
       |
       +--> frozen Capstone TF-IDF + Logistic Regression classifier
       +--> QA-only history and technical trace
       |
       v
separate QA database / persistent volume
```

The CRM Production UI is only the entry point. The Capstone classifier runs in QA only; there is no Production ML inference, no Production fallback, and QA Outbox delivery is disabled. The QA runtime identifies the artifact as synthetic and unvalidated on live customer data. Low-confidence results may abstain below 0.72.

The evidence establishes that the QA runtime loaded a hash-pinned model and processed QA requests. It does **not** establish quality on real customer traffic, calibrated probabilities, business impact or production readiness. A fresh end-to-end acceptance through the main CRM UI after the latest QA backend deployment and reconciliation of the local model file hash remain separate closeout checks.

Streamlit is the primary defense demonstration interface. The CRM Sandbox is optional and is shown only after successful acceptance through the main CRM UI.

The academic scope remains four-class text classification plus separate rule-based prioritization. This is not an expansion into the commercial TezPharm AI Sales Agent, and it does not authorize changes to Production configuration, data, model flags, channels or Outbox.

## 7. Project and data safety

Do not publish personal data, customer BINs, credentials or raw conversations. Do not use real customer data in the defense demo. Load joblib only from trusted sources. Do not merge the QA-only ML integration change or deploy new Production code as part of this Capstone preparation.
