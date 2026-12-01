"""Diagnostic evaluation of the frozen classifier on an anonymised sample of real inbound messages.

The input CSV is NOT stored in Git (it contains real, anonymised client messages; data/ is git-ignored).
Required columns: case_id, text, final_status, final_primary.
  final_status in {valid, ambiguous, out_of_scope, insufficient_context};
  final_primary is one of the four model classes when final_status == valid.
No retraining, no threshold tuning: the saved model is applied as is. Only aggregates are written.
Run: python -m src.evaluate_real_world --csv data/real_world/sample_labeled.csv \
       --model models/classifier.joblib --output reports/real_world_validation.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

CLASSES = ["delivery_request", "price_request", "service_request", "technical_question"]
STATUSES = ["valid", "ambiguous", "out_of_scope", "insufficient_context"]
THRESHOLDS = [0.50, 0.72, 0.80]


def _conf_summary(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "min": round(float(values.min()), 4),
        "median": round(float(np.median(values)), 4),
        "max": round(float(values.max()), 4),
        **{f"share_ge_{t:.2f}": round(float((values >= t).mean()), 4) for t in THRESHOLDS},
    }


def bootstrap_macro_f1(y_true, y_pred, labels, n_boot=2000, seed=20261201):
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def evaluate(df, model, main_classes):
    df = df.copy()
    bad = set(df.final_status) - set(STATUSES)
    if bad:
        raise ValueError(f"unknown final_status values: {bad}")
    proba = model.predict_proba(df.text.tolist())
    model_classes = [str(c) for c in model.classes_]
    df["pred"] = [model_classes[i] for i in proba.argmax(1)]
    df["conf"] = proba.max(1)
    valid = df[df.final_status == "valid"]
    if set(valid.final_primary) - set(CLASSES):
        raise ValueError("valid rows must carry one of the four classes")
    main = valid[valid.final_primary.isin(main_classes)]
    y, p = main.final_primary.tolist(), main.pred.tolist()
    majority = Counter(y).most_common(1)[0][0]
    result = {
        "evaluation_type": "real_world_anonymised_sample_diagnostic",
        "frozen_model_no_retraining_no_threshold_tuning": True,
        "n_total": int(len(df)),
        "status_counts": {s: int((df.final_status == s).sum()) for s in STATUSES},
        "status_shares": {s: round(float((df.final_status == s).mean()), 4) for s in STATUSES},
        "valid_class_counts": {c: int((valid.final_primary == c).sum()) for c in CLASSES},
        "main_metric": {
            "definition": "Macro-F1 over valid rows whose true class is in main_classes; predictions of any class count",
            "main_classes": main_classes,
            "n": int(len(main)),
            "macro_f1": round(float(f1_score(y, p, labels=main_classes, average="macro", zero_division=0)), 4),
            "macro_f1_bootstrap_95ci": bootstrap_macro_f1(y, p, main_classes),
            "accuracy": round(float(np.mean(np.array(y) == np.array(p))), 4),
            "per_class_f1": dict(zip(main_classes, [round(float(x), 4) for x in
                                 f1_score(y, p, labels=main_classes, average=None, zero_division=0)])),
            "majority_baseline": {"predict": majority,
                                  "macro_f1": round(float(f1_score(y, [majority] * len(y), labels=main_classes,
                                                                   average="macro", zero_division=0)), 4)},
        },
        "all_valid_4class_reference": {
            "n": int(len(valid)),
            "macro_f1": round(float(f1_score(valid.final_primary, valid.pred, labels=CLASSES, average="macro",
                                             zero_division=0)), 4),
            "accuracy": round(float((valid.final_primary == valid.pred).mean()), 4),
            "confusion_matrix_labels": CLASSES,
            "confusion_matrix_rows_true_cols_pred": confusion_matrix(valid.final_primary, valid.pred,
                                                                     labels=CLASSES).tolist(),
        },
        "minor_classes_not_informative": {
            c: {"n": int((valid.final_primary == c).sum()),
                "correct": int(((valid.final_primary == c) & (valid.pred == c)).sum())}
            for c in CLASSES if c not in main_classes
        },
        "confidence_valid_correct": _conf_summary(valid.conf[valid.final_primary == valid.pred]),
        "confidence_valid_wrong": _conf_summary(valid.conf[valid.final_primary != valid.pred]),
        "confidence_all": _conf_summary(df.conf),
        "non_valid_behaviour": {
            s: {"predicted_class_counts": {c: int((df[df.final_status == s].pred == c).sum()) for c in CLASSES},
                "confidence": _conf_summary(df.conf[df.final_status == s])}
            for s in ["out_of_scope", "insufficient_context", "ambiguous"]
        },
        "predicted_class_counts_all": {c: int((df.pred == c).sum()) for c in CLASSES},
    }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", default="models/classifier.joblib")
    ap.add_argument("--output", default="reports/real_world_validation.json")
    ap.add_argument("--min-class-n", type=int, default=5,
                    help="classes with fewer valid rows are reported separately, not in the main Macro-F1")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = Path(a.output)
    if out.exists() and not a.overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite deliberately")
    df = pd.read_csv(a.csv, dtype=str).fillna("")
    counts = df[df.final_status == "valid"].final_primary.value_counts()
    main_classes = sorted(c for c in CLASSES if counts.get(c, 0) >= a.min_class_n)
    model = joblib.load(a.model)  # trusted, locally generated artifact only
    res = evaluate(df, model, main_classes)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    m = res["main_metric"]
    print(f"Main Macro-F1 ({len(main_classes)} classes, n={m['n']}): {m['macro_f1']} CI95 {m['macro_f1_bootstrap_95ci']}")


if __name__ == "__main__":
    main()
