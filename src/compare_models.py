"""Compare and tune classical text classifiers on a development split only.

Grid search is confined to the training partition. A separate development
partition is used for comparison. The frozen final test is never loaded here.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def compare(csv_path="data/demo_training_v2_synthetic.csv", output_path="reports/model_comparison.json"):
    df = pd.read_csv(csv_path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("CSV must contain text and label columns")
    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["label"] != "")].drop_duplicates(subset=["text"])
    counts = df["label"].value_counts()
    if len(counts) < 2 or counts.min() < 4:
        raise ValueError("Need >=2 classes and >=4 unique examples per class")

    x_train, x_dev, y_train, y_dev = train_test_split(
        df["text"], df["label"], test_size=0.25, stratify=df["label"], random_state=42
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    candidates = {
        "word_tfidf_logreg": (
            Pipeline([
                ("tfidf", TfidfVectorizer(analyzer="word")),
                ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
            ]),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        "word_tfidf_linear_svc": (
            Pipeline([
                ("tfidf", TfidfVectorizer(analyzer="word")),
                ("classifier", LinearSVC(class_weight="balanced", random_state=42)),
            ]),
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        "char_wb_tfidf_logreg": (
            Pipeline([
                ("tfidf", TfidfVectorizer(analyzer="char_wb")),
                ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
            ]),
            {
                "tfidf__ngram_range": [(2, 4), (2, 5)],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
    }

    results = {}
    # Fixed reference: the exact word-TF-IDF + Logistic Regression configuration
    # used by the recorded Capstone internal-split baseline.
    reference = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ])
    reference_cv = float(cross_val_score(reference, x_train, y_train, scoring="f1_macro", cv=cv, n_jobs=1).mean())
    reference.fit(x_train, y_train)
    reference_dev = float(f1_score(y_dev, reference.predict(x_dev), average="macro", zero_division=0))
    results["capstone_reference_word_lr"] = {
        "cv_macro_f1": reference_cv,
        "dev_macro_f1": reference_dev,
        "best_params": {"tfidf__ngram_range": [1, 2], "classifier__C": 1.0},
        "tuning": "fixed recorded Capstone baseline; no search",
    }
    print(f"capstone_reference_word_lr: CV macro-F1={reference_cv:.3f}; development macro-F1={reference_dev:.3f}")

    for name, (pipeline, parameter_grid) in candidates.items():
        search = GridSearchCV(
            pipeline,
            parameter_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        search.fit(x_train, y_train)
        dev_score = float(f1_score(y_dev, search.predict(x_dev), average="macro", zero_division=0))
        results[name] = {
            "cv_macro_f1": float(search.best_score_),
            "dev_macro_f1": dev_score,
            "best_params": search.best_params_,
        }
        print(
            f"{name}: CV macro-F1={search.best_score_:.3f}; "
            f"development macro-F1={dev_score:.3f}; params={search.best_params_}"
        )

    best_cv = max(item["cv_macro_f1"] for item in results.values())
    tied = [name for name, item in results.items() if abs(item["cv_macro_f1"] - best_cv) <= 1e-9]
    report = {
        "dataset": "synthetic_demo",
        "evaluation": "internal_development_split_only",
        "not_real_world_validation": True,
        "not_frozen_final_test": True,
        "random_state": 42,
        "cv": "3-fold StratifiedKFold within training partition only",
        "train_count": len(x_train),
        "dev_count": len(x_dev),
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "models": results,
        "selected_by_training_cv": tied[0],
        "selection_rule": "Highest mean CV Macro-F1 within the training partition; development split is descriptive only.",
        "tied_at_best_cv": tied,
        "tie_break": (
            "No statistical winner: the listed models share the best CV Macro-F1; the first one in "
            "definition order is reported." if len(tied) > 1 else "No tie."
        ),
        "interpretation": (
            "Exploratory development comparison and hyperparameter search only. "
            "The saved Capstone classifier and frozen final metrics remain unchanged."
        ),
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Comparison saved: {target}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/demo_training_v2_synthetic.csv")
    parser.add_argument("--output", default="reports/model_comparison.json")
    args = parser.parse_args()
    compare(args.csv, args.output)
