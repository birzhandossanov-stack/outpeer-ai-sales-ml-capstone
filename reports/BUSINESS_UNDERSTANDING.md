# Business Understanding — AI Sales ML Capstone

**Scope:** academic offline prototype; synthetic data only  
**Prepared:** 2026-11-13  
**Decision boundary:** classify a short incoming B2B request into one of four intent categories. Priority is a separate rule-based demonstration, not an ML output.

## 1. Business problem

A medical equipment supplier receives short, unstructured B2B messages through several communication channels. Before a specialist can respond, the message must be understood and assigned to the appropriate work stream. Manual first-line sorting can consume employee attention and may lead to inconsistent categorization; this project studies whether a lightweight text classifier can support that first step.

The project does **not** measure the current volume of requests, manual handling time, misrouting rate, SLA breach rate, or financial loss. Therefore, these are plausible operational pain points and future measurement targets, not quantified findings from this Capstone.

## 2. Stakeholders and decisions

| Stakeholder | Need | What this prototype provides |
|---|---|---|
| Sales / account manager | Recognize price-related inquiries | Predicted intent label |
| Product / technical specialist | Identify specification and compatibility questions | Predicted intent label |
| Logistics / supply coordinator | Identify delivery and availability questions | Predicted intent label |
| Service specialist | Identify repair, warranty and maintenance requests | Predicted intent label |
| Team lead | Consistent first-line triage | Demonstration output and transparent rule rationale |
| Customer | Timely response by a suitable specialist | Potential future benefit; not measured here |

The classifier is a decision-support prototype. A human must verify the predicted class before any real routing decision.

## 3. Scope and class definitions

| Class | Operational meaning | Example signals (illustrative, not exhaustive) |
|---|---|---|
| `price_request` | Price, quotation, invoice, budget or commercial terms | стоимость, прайс, счёт, смета |
| `technical_question` | Product characteristics, compatibility, configuration or specifications | мощность, точность, HL7, размеры |
| `delivery_request` | Availability, shipment, delivery dates, tracking or transport | доставка, отгрузка, наличие, срок |
| `service_request` | Failure, repair, warranty, calibration or maintenance | неисправность, ремонт, гарантия, обслуживание |

**Out of scope:** multi-intent classification, sentiment, sales probability, automatic assignment to a named employee, response generation, quotation/pricing decisions, CRM/telephony integration, and autonomous customer communication.

## 4. Existing approaches and rationale

Existing ticket-management products already expose AI-based intent/topic classification and routing workflows. Zendesk documents automated classification of ticket topic, sentiment, language and entities, which can feed agent workflows. Microsoft Dynamics 365 documents intent-driven queue routing and skill-based assignment. These are examples of the broader operational pattern, not products benchmarked in this experiment.

| Approach | Strengths | Limitations / fit for this Capstone |
|---|---|---|
| Manual sorting / keyword rules | Transparent, low technical cost, easy to audit | Requires staff attention; brittle when wording varies; useful as a transparent baseline or fallback |
| TF-IDF + Logistic Regression | Lightweight, reproducible, fast to train, sparse text features are interpretable at feature level | Depends on vocabulary and wording; limited semantic understanding; chosen as the educational baseline |
| TF-IDF + linear SVM | Evaluated with GridSearchCV on the training partition and a separate development split | CV Macro-F1 0.973; development Macro-F1 0.891. No convincing advantage over the Logistic Regression reference; synthetic-only result |
| Transformer / contextual language model | Better contextual representation may help with paraphrases and ambiguous language | More compute and operational complexity; data volume and evaluation quality still matter; not required to demonstrate a reproducible baseline |
| Hybrid rules + ML + human review | Combines transparent handling of known patterns with a learned fallback and human control | Requires carefully designed rules, confidence policy and real validation; current project only demonstrates a simple rule-based priority alongside ML intent classification |

Research on ticket automation surveys traditional NLP and contextual language models and highlights classification as a key subtask; it also notes the importance of label hierarchy and dataset-specific generalization. A 2025 open-access study of support-ticket classification reports a hybrid knowledge-based / ML design and evaluates TF-IDF + Logistic Regression alongside embedding methods. Its results motivate this design space but cannot be transferred to this project's synthetic data. The project's selected TF-IDF + Logistic Regression model is therefore a deliberately simple, reproducible starting point—not a claim that it is universally best.

## 4.1 Development-only model comparison and hyperparameter search

A separate experiment was added to address the rubric's model-comparison and hyperparameter-tuning criteria. It uses the same 294-row synthetic v2 dataset and the same stratified 220/74 internal split as the recorded baseline. Three-fold StratifiedKFold cross-validation and GridSearchCV are confined to the 220-row training partition; the 74-row development partition is used only for descriptive comparison. The frozen 40-case final test is not loaded.

| Candidate | CV Macro-F1 | Development Macro-F1 | Selected parameters |
|---|---:|---:|---|
| Recorded word TF-IDF + Logistic Regression reference | 0.968 | 0.892 | ngram (1,2), C=1.0 |
| Tuned word TF-IDF + Logistic Regression | 0.973 | 0.878 | ngram (1,1), C=0.1 |
| Tuned word TF-IDF + LinearSVC | 0.973 | 0.891 | ngram (1,1), C=0.1 |
| Tuned char_wb TF-IDF + Logistic Regression | 0.968 | 0.919 | ngram (2,5), C=1.0 |

Interpretation: Logistic Regression and LinearSVC tie on cross-validation Macro-F1 to three decimals; LinearSVC does not show a convincing advantage on the development split. The char_wb variant has the highest development score, but its cross-validation score is not higher. Because the dataset is synthetic and the development split has already served development purposes, these results do not establish a winning model or real-world generalization. The saved Capstone classifier and frozen final metrics remain unchanged. GridSearchCV was a later experiment (13.11.2026) run after the classifier had been frozen (15.10.2026); the 0.005 CV advantage of C=0.1 is within noise, so the C=1.0 model was kept to preserve the validity of the frozen final test.

## 5. Business and system requirements

### Functional requirements

1. Accept one short text request.
2. Predict exactly one of the four defined intent classes.
3. Display the predicted class and a confidence-like model score with a clear warning that it is not calibrated on real traffic.
4. Calculate a separate priority using transparent deterministic rules and show the rule rationale.
5. Keep the output available for human review; do not automatically contact a customer or assign a real case.

### Non-functional requirements

- Run locally/offline with a reproducible Python environment.
- Keep the pipeline and evaluation code inspectable.
- Use synthetic examples in the public repository.
- Do not include customer personal data, client identifiers, credentials or production logs.
- Keep the Capstone isolated from CRM, WhatsApp, Binotel, Railway and production systems.
- Load only trusted local model artifacts.

## 5.1 EDA hypothesis tests (synthetic training data)

Hypotheses were stated before testing; alpha = 0.05; output `reports/eda/hypothesis_tests.json` (`python -m src.eda_hypotheses`).

| Hypothesis (H0) | Test | Statistic | p-value | Effect size | Result |
|---|---|---:|---:|---:|---|
| H1: character length is equal across the four classes | Kruskal-Wallis | H = 37.34 | 3.9e-08 | epsilon² = 0.118 | H0 rejected; `technical_question` is longer (median 75.5 vs 61–65) |
| H2: word length is equal across the four classes | Kruskal-Wallis | H = 30.12 | 1.3e-06 | epsilon² = 0.094 | H0 rejected; small effect (medians 8–9 words) |
| H3: presence of a digit is independent of the class | Chi-square, dof = 3 | χ² = 0.37 | 0.946 | Cramér's V = 0.036 | H0 not rejected; 80–83 % of rows in every class contain a number |

Interpretation: length carries a weak class signal in this synthetic set; digits do not, because most of them are the generator's running number. That supports the template-leakage finding in `reports/EVALUATION_PROTOCOL.md` §2.1: many test rows differ from train rows only by that number. These are properties of the synthetic dataset, not of real customer messages.

## 6. Success measures

### Measures available in this Capstone

- Primary ML metric: **Macro-F1**, so each of the four classes contributes equally to the summary score.
- Supporting measures: accuracy, per-class precision/recall/F1, confusion matrix and error count.
- Baseline: DummyClassifier evaluated on the same internal split.
- Data quality: row counts, class counts, missing/empty values, duplicate texts and label conflicts.
- Reproducibility: automated test suite and recorded artifact checksums.

### Current recorded results

| Evaluation | N | Macro-F1 | Accuracy | Interpretation |
|---|---:|---:|---:|---|
| Internal split | 74 | 0.892 | 0.892 | Development estimate; optimistic: 55 of 74 test rows share a template with train |
| Template-held-out CV (training data only) | 294 | 0.665 ± 0.098 | — | Separate diagnostic estimate |
| Diagnostic holdout | 32 | 0.719 | 0.719 | Already inspected; not independent |
| Frozen final synthetic test | 40 | 0.622 | 0.625 | Primary final estimate for this prototype version |
| Stress suite, model v2 | 24 | 0.875 | 0.875 | Diagnostic only; inspected during development |
| Stress suite, model v1 (historical) | 24 | 0.755 | 0.750 | Earlier model; diagnostic only |

The frozen final test has 15 errors. The weakest class is `service_request` (F1 0.50; recall 0.40). These figures describe only the stated synthetic sets and do not establish real-world performance.

### Business KPIs not yet measurable

Before any real deployment, collect an approved baseline and evaluate:
- median time from message receipt to correct queue / responsible specialist;
- first-pass routing accuracy and human correction rate;
- time to first meaningful response and SLA attainment;
- unresolved / re-opened cases by category;
- false-negative rate for service and urgent cases;
- human override rate and model coverage at an agreed confidence threshold.

No target values are assigned here because the business baseline and risk tolerance have not been measured or approved.

## 7. Current product boundary and risk controls

- Intent classification is ML; priority is a separate rule-based heuristic.
- The UI's maximum `predict_proba` value is not a calibrated probability.
- All datasets are synthetic; the frozen test has only 40 cases.
- No real customer validation, business-impact study or production deployment has occurred.
- Do not automate routing solely on the current model output. Human review is required.
- Do not tune against the frozen 40-case final test or reuse its errors while continuing to call it an independent final evaluation.

## 8. Research and next validation

1. Obtain permission to use anonymized historical requests, if available.
2. Agree a labeling guide with domain specialists; measure inter-annotator agreement.
3. Preserve customer / conversation groups when splitting data to reduce leakage.
4. Freeze a new external test set before model comparison or tuning.
5. The current synthetic experiment includes a development-only comparison of Logistic Regression, LinearSVC and character n-grams. Repeat model comparison and hyperparameter selection only after obtaining approved real data and freezing a new independent external test set.
6. Report class-level metrics, uncertainty, error types and performance by language/channel.
7. Establish business KPI baselines and human-review thresholds before a controlled pilot.

This is future research, not evidence that the current prototype is production-ready.

## 9. References

1. scikit-learn, *Feature extraction — text feature extraction and TF-IDF*: https://scikit-learn.org/stable/modules/feature_extraction.html
2. Zangari, A. et al. (2023), *Ticket automation: An insight into current research with applications to multi-level classification scenarios*, Expert Systems with Applications, 225, 119984. https://doi.org/10.1016/j.eswa.2023.119984
3. *A hybrid knowledge-based machine learning approach for ticket classification in the AWS cloud* (2025), Procedia Computer Science, 270, 4796–4803. https://doi.org/10.1016/j.procs.2025.09.605
4. Zendesk, *Automatically classifying tickets with intelligent triage*: https://support.zendesk.com/hc/en-us/articles/4550640560538-Automatically-classifying-customer-intent-sentiment-and-language
5. Microsoft Learn, *Configure intent-driven routing*: https://learn.microsoft.com/en-us/dynamics365/customer-service/administer/configure-intent-based-routing
