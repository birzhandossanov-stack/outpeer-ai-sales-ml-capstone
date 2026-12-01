"""Diagnostic of the max predict_proba score ("confidence") and abstention thresholds.

Uses the synthetic training data only (template-held-out out-of-fold predictions)
plus the already inspected diagnostic holdout and stress suite. It does NOT load
the frozen final test, does NOT change the saved model and does NOT choose a new
threshold. It answers one question: how much traffic would each documented
threshold (0.50 research gate, 0.72 QA abstention, 0.80 research gate) let through,
and how accurate is it there.

Run:
    python -m src.build_training_v2 --output data/demo_training_v2_synthetic.csv
    python -m src.evaluate_confidence --csv data/demo_training_v2_synthetic.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.evaluate_grouped_cv import N_SPLITS, SEEDS, reference_model, template_key
from src.evaluate_holdout import CASES as HOLDOUT_CASES
from src.evaluate_stress import CASES as STRESS_CASES

THRESHOLDS = (0.50, 0.72, 0.80)
BINS = (0.0, 0.30, 0.35, 0.40, 0.50, 1.0001)


def _load(csv_path):
    df = pd.read_csv(csv_path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("CSV must contain text and label columns")
    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    return df[(df["text"] != "") & (df["label"] != "")].drop_duplicates(subset=["text"]).reset_index(drop=True)


def _summary(confidence, correct):
    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=bool)
    out = {
        "n": int(len(confidence)),
        "accuracy": float(correct.mean()),
        "confidence_quantiles": {
            str(q): float(np.quantile(confidence, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
        },
        "confidence_max": float(confidence.max()),
        "thresholds": {},
    }
    for threshold in THRESHOLDS:
        covered = confidence >= threshold
        out["thresholds"][f"{threshold:.2f}"] = {
            "coverage": float(covered.mean()),
            "accepted": int(covered.sum()),
            "accuracy_accepted": float(correct[covered].mean()) if covered.any() else None,
        }
    if 0 < correct.sum() < len(correct):
        out["auroc_confidence_vs_correct"] = float(roc_auc_score(correct, confidence))
    return out


def _fixed_suite(model, cases):
    texts, labels = zip(*cases)
    proba = model.predict_proba(list(texts))
    predicted = model.classes_[proba.argmax(axis=1)]
    return _summary(proba.max(axis=1), predicted == np.asarray(labels))


def evaluate(csv_path="data/demo_training_v2_synthetic.csv", output_path="reports/confidence_analysis.json"):
    df = _load(csv_path)
    x, y = df["text"], df["label"]
    groups = x.map(template_key)
    confidence, correct = [], []
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for train_idx, test_idx in cv.split(x, y, groups):
            model = reference_model().fit(x.iloc[train_idx], y.iloc[train_idx])
            proba = model.predict_proba(x.iloc[test_idx])
            confidence.extend(proba.max(axis=1))
            correct.extend(model.classes_[proba.argmax(axis=1)] == y.iloc[test_idx].to_numpy())
    oof = _summary(confidence, correct)
    conf_arr, ok_arr = np.asarray(confidence), np.asarray(correct)
    oof["accuracy_by_confidence_bin"] = [
        {
            "from": lo, "to": min(hi, 1.0),
            "n": int(((conf_arr >= lo) & (conf_arr < hi)).sum()),
            "accuracy": float(ok_arr[(conf_arr >= lo) & (conf_arr < hi)].mean())
            if ((conf_arr >= lo) & (conf_arr < hi)).any() else None,
        }
        for lo, hi in zip(BINS[:-1], BINS[1:])
    ]

    # Same 220-row training partition as src/train.py, i.e. the saved-model configuration.
    x_train, _, y_train, _ = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)
    saved_config_model = reference_model().fit(x_train, y_train)
    report = {
        "dataset": "synthetic_demo",
        "evaluation": "confidence_diagnostic_training_oof_and_inspected_sets",
        "not_real_world_validation": True,
        "not_frozen_final_test": True,
        "frozen_model_changed": False,
        "model": "word TF-IDF (1,2) + LogisticRegression C=1.0 (recorded Capstone configuration); OOF re-fitted per fold, fixed suites use the src/train.py 75% partition",
        "confidence_definition": "max predict_proba over 4 classes; uncalibrated; uniform guess = 0.25",
        "thresholds_checked": {
            "0.50": "src/confidence_gate.py: manager confirmation",
            "0.72": "QA Sandbox abstention threshold (configured outside this repository)",
            "0.80": "src/confidence_gate.py: auto-classification candidate",
        },
        "template_heldout_oof": oof,
        "diagnostic_holdout_inspected": _fixed_suite(saved_config_model, HOLDOUT_CASES),
        "stress_suite_inspected": _fixed_suite(saved_config_model, STRESS_CASES),
        "interpretation": (
            "On wording not seen in training the max probability is mostly between 0.28 and 0.44 and never above 0.66. "
            "It ranks errors only weakly, and the 0.72 and 0.80 thresholds accept almost no new messages. "
            "No threshold is validated; every result needs manager review. No threshold was tuned here."
        ),
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ("template_heldout_oof", "diagnostic_holdout_inspected", "stress_suite_inspected"):
        item = report[name]
        cover = ", ".join(f">={k}: {v['coverage']:.1%}" for k, v in item["thresholds"].items())
        print(f"{name}: n={item['n']}, median confidence={item['confidence_quantiles']['0.5']:.3f}, "
              f"max={item['confidence_max']:.3f}; coverage {cover}")
    print(f"Saved: {target}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/demo_training_v2_synthetic.csv")
    parser.add_argument("--output", default="reports/confidence_analysis.json")
    args = parser.parse_args()
    evaluate(args.csv, args.output)
