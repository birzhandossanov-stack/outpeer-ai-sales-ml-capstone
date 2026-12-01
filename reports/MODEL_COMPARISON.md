# Development-only model comparison and hyperparameter search

**Purpose:** address the Outpeer Capstone ML Modeling criterion by comparing a fixed reference classifier with alternative classical models and tuning parameters without touching the frozen final test.

## Protocol

- Dataset: synthetic training v2, 294 rows, four classes.
- Split: stratified 220 training / 74 development, `random_state=42`, matching the recorded internal split.
- Hyperparameter search: 3-fold `StratifiedKFold` inside the 220-row training partition only.
- Search: `C ∈ {0.1, 1.0, 10.0}`; word n-grams `(1,1)` and `(1,2)`; character-window n-grams `(2,4)` and `(2,5)`.
- Development partition: used once for descriptive comparison after fitting on the training partition.
- Frozen final test (40 cases): not loaded, scored, or used for selection.

## Results

| Candidate | CV Macro-F1 | Development Macro-F1 | Parameters |
|---|---:|---:|---|
| Recorded Capstone reference: word TF-IDF + Logistic Regression | 0.968 | 0.892 | n-grams (1,2), C=1.0 |
| Tuned word TF-IDF + Logistic Regression | 0.973 | 0.878 | n-grams (1,1), C=0.1 |
| Tuned word TF-IDF + LinearSVC | 0.973 | 0.891 | n-grams (1,1), C=0.1 |
| Tuned char_wb TF-IDF + Logistic Regression | 0.968 | 0.919 | n-grams (2,5), C=1.0 |

The CI comparison produced the same rounded results on Python 3.11 and 3.13 with the pinned project dependencies.

## Interpretation

1. Logistic Regression and LinearSVC tie at CV Macro-F1 0.973 to three decimal places; LinearSVC does not show a convincing advantage over the existing reference.
2. The character n-gram variant has the highest development score (0.919), but its CV score (0.968) is not higher than the word-based candidates. This difference is not sufficient to replace the saved model.
3. The recorded classifier remains word TF-IDF + Logistic Regression. Its previously reported internal Macro-F1 is 0.892 and its frozen final synthetic-test Macro-F1 remains 0.622.
4. These experiments use synthetic data and a development split already used during development. They do not establish real-world generalization or a production-ready model.

## Why C=0.1 was not adopted

- Timing: the saved classifier (word TF-IDF (1,2) + Logistic Regression, C=1.0) was trained and frozen on 2026-10-15, before the final test was run. GridSearchCV was added later, on 2026-11-13 (PR #8), as a separate development experiment. `src/compare_models.py` does not save a model.
- Size of the difference: the best tuned configuration (word (1,1), C=0.1) beats the reference by 0.005 CV Macro-F1. One misclassified row in a 73-row fold moves fold Macro-F1 by roughly 0.014, so the difference is within noise. LinearSVC ties at the same CV value; `selected_by_training_cv` breaks the tie by candidate order, not by a rule.
- Evaluation integrity: replacing the model would leave the frozen final 0.622 describing a model that is no longer used, and the final test must not be rerun for a new model.
- All published metrics (internal 0.892, holdout 0.719, final 0.622, stress v2 0.875) refer to the C=1.0 configuration produced by `src/train.py`; internal, holdout and stress values were re-computed from a clean rebuild on 2026-12-01, the final value is the recorded one-time result. Tuned configurations were not evaluated on the holdout, stress or final sets.

The exact output of this comparison is committed as `reports/model_comparison.json`. Since 2026-12-01 the JSON states the tie explicitly (`tied_at_best_cv`, `tie_break`); all scores are unchanged.

**Decision:** retain the existing Capstone classifier and frozen final evaluation. Repeat the comparison only after obtaining approved, independently labelled real requests and freezing a new external test set.
