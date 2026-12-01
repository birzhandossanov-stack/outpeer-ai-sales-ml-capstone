"""Template-held-out cross-validation on the synthetic training data only.

Diagnostic for template leakage. The internal 220/74 split in ``src.train`` is a
row-level random split, so the same generator template (differing only in the
item name or the number) can appear in both train and test. This script groups
rows by template and keeps every template entirely in one fold.

It re-fits the recorded Capstone configuration (word TF-IDF (1,2) + Logistic
Regression, C=1.0) inside each fold. It does NOT load, change or replace the
frozen model, the frozen final test, or any recorded historical result.

Run:
    python -m src.build_training_v2 --output data/demo_training_v2_synthetic.csv
    python -m src.evaluate_grouped_cv --csv data/demo_training_v2_synthetic.csv
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline

from src.generate_demo_data import ITEMS

N_SPLITS = 4
SEEDS = (0, 1, 2, 3, 4)


def template_key(text: str) -> str:
    """Collapse generator variants: lower-case, digits -> '#', item names -> '{item}'."""
    key = re.sub(r"\d+", "#", str(text).lower()).strip()
    for item in ITEMS:
        key = key.replace(item, "{item}")
    return key


def reference_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    )


def _scores(splitter, x, y, groups=None):
    scores = []
    for seed in SEEDS:
        cv = splitter(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for train_idx, test_idx in cv.split(x, y, groups):
            model = reference_model().fit(x.iloc[train_idx], y.iloc[train_idx])
            predicted = model.predict(x.iloc[test_idx])
            scores.append(float(f1_score(y.iloc[test_idx], predicted, average="macro", zero_division=0)))
    return scores


def _summary(scores):
    return {
        "mean_macro_f1": float(np.mean(scores)),
        "std_macro_f1": float(np.std(scores)),
        "min_macro_f1": float(np.min(scores)),
        "max_macro_f1": float(np.max(scores)),
        "fold_count": len(scores),
    }


def evaluate(csv_path="data/demo_training_v2_synthetic.csv", output_path="reports/template_heldout_cv.json"):
    df = pd.read_csv(csv_path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("CSV must contain text and label columns")
    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["label"] != "")].drop_duplicates(subset=["text"]).reset_index(drop=True)
    x, y = df["text"], df["label"]
    groups = x.map(template_key)

    row_level = _scores(StratifiedKFold, x, y)
    template_heldout = _scores(StratifiedGroupKFold, x, y, groups)
    report = {
        "dataset": "synthetic_demo",
        "evaluation": "diagnostic_cross_validation_on_training_data_only",
        "not_real_world_validation": True,
        "not_frozen_final_test": True,
        "model": "word TF-IDF (1,2) + LogisticRegression C=1.0 (recorded Capstone configuration, re-fitted per fold)",
        "frozen_model_changed": False,
        "row_count": int(len(df)),
        "template_group_count": int(groups.nunique()),
        "cv": f"{N_SPLITS}-fold x {len(SEEDS)} seeds {list(SEEDS)}; std is population std over all folds",
        "row_level_stratified_kfold": _summary(row_level),
        "template_heldout_stratified_group_kfold": _summary(template_heldout),
        "interpretation": (
            "Row-level CV lets the same template appear in train and test. Template-held-out CV keeps each "
            "template in one fold and is the more conservative diagnostic estimate. Neither is the frozen final test."
        ),
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    t = report["template_heldout_stratified_group_kfold"]
    r = report["row_level_stratified_kfold"]
    print(f"Row-level CV Macro-F1: {r['mean_macro_f1']:.3f} +/- {r['std_macro_f1']:.3f}")
    print(f"Template-held-out CV Macro-F1: {t['mean_macro_f1']:.3f} +/- {t['std_macro_f1']:.3f} "
          f"(min {t['min_macro_f1']:.3f}, max {t['max_macro_f1']:.3f}; {report['template_group_count']} templates)")
    print(f"Saved: {target}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/demo_training_v2_synthetic.csv")
    parser.add_argument("--output", default="reports/template_heldout_cv.json")
    args = parser.parse_args()
    evaluate(args.csv, args.output)
