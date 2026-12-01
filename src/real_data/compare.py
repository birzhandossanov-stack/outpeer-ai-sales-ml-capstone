"""Final comparison on the independent real-world test set (200 cases, labelled before this work).

Run ONCE after model selection in src.real_data.experiments; nothing here is tuned on the test set.
Systems:
  A  frozen Capstone model (synthetic-only), as is: 4 classes, never says "other";
  B  frozen model + product gate v1 (UNKNOWN -> other when p1 < 0.30, no known words, or out-of-scope rule);
  C  model selected on development CV, trained on the 700 real training replicas (5 labels incl. other).
Metrics: Macro-F1 over delivery / other / price / technical on all 200 (service n=2 reported, not averaged);
the earlier comparable metric (3 classes, valid rows only, N=72); per-class P/R/F1; paired bootstrap of the
difference C-A and C-B; McNemar on per-case correctness; sensitivity to an independent blind re-annotation;
calibration (ECE, 10 bins) and abstention computed with a threshold fixed on training OOF predictions.
Only aggregates are written.

Run: python -m src.real_data.compare --train data/real_world/train_labeled_v1.csv \
        --test data/real_world/test_labeled_v1.csv --frozen-model models/demo/classifier.joblib \
        --experiments reports/real_data/model_experiments.json --output reports/real_data/baseline_vs_improved.json \
        [--save-model models/real_v2/classifier.joblib] [--label-col human_label5]
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from classifier_core.rules_engine import RulesEngine
from src.real_data.experiments import LABELS5, SELECT_LABELS, candidates

MAIN3 = ["delivery_request", "price_request", "technical_question"]
GATE_UNKNOWN_BELOW = 0.30
SEED = 20261201


def macro(y, p, labels):
    return float(f1_score(y, p, labels=labels, average="macro", zero_division=0))


def boot_ci(y, p, labels, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    s = [macro(y[i], p[i], labels) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return [round(float(v), 4) for v in np.percentile(s, [2.5, 97.5])]


def paired_boot(y, pa, pb, labels, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, pa, pb = map(np.asarray, (y, pa, pb))
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(macro(y[i], pb[i], labels) - macro(y[i], pa[i], labels))
    d = np.array(d)
    return {"mean_diff": round(float(d.mean()), 4), "ci95": [round(float(v), 4) for v in np.percentile(d, [2.5, 97.5])],
            "share_diff_le_0": round(float((d <= 0).mean()), 4)}


def mcnemar(y, pa, pb):
    a_ok, b_ok = np.asarray(pa) == np.asarray(y), np.asarray(pb) == np.asarray(y)
    b01, b10 = int((~a_ok & b_ok).sum()), int((a_ok & ~b_ok).sum())
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return {"only_new_correct": b01, "only_old_correct": b10, "exact_p": round(float(p), 6)}


def ece(conf, correct, bins=10):
    conf, correct = np.asarray(conf), np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return round(float(total), 4)


def block(y, p, name):
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=LABELS5, zero_division=0)
    return {
        "system": name,
        "macro_f1_4": round(macro(y, p, SELECT_LABELS), 4),
        "macro_f1_4_ci95": boot_ci(y, p, SELECT_LABELS),
        "weighted_f1_5": round(float(f1_score(y, p, labels=LABELS5, average="weighted", zero_division=0)), 4),
        "accuracy": round(float(np.mean(np.asarray(y) == np.asarray(p))), 4),
        "per_class": {c: {"precision": round(float(a), 3), "recall": round(float(b), 3), "f1": round(float(d), 3),
                          "support": int(s)} for c, a, b, d, s in zip(LABELS5, prec, rec, f1, sup)},
        "confusion_rows_true_cols_pred": {"labels": LABELS5,
                                          "matrix": confusion_matrix(y, p, labels=LABELS5).tolist()},
    }


def comparable3(test, p):
    v = test.final_status.eq("valid") & test.final_primary.isin(MAIN3)
    y, q = test.final_primary[v].values, np.asarray(p)[v.values]
    return {"n": int(v.sum()), "macro_f1_3": round(macro(y, q, MAIN3), 4), "ci95": boot_ci(y, q, MAIN3),
            "accuracy": round(float(np.mean(y == q)), 4)}


def abstention_threshold(model, X, y, target_precision=0.80):
    """Lowest threshold on OOF max-probability at which in-scope predictions reach the target precision."""
    proba = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                              method="predict_proba")
    classes = np.array(sorted(set(y)))
    pred, conf = classes[proba.argmax(1)], proba.max(1)
    inscope = pred != "other"
    for t in np.round(np.arange(0.30, 0.95, 0.05), 2):
        m = inscope & (conf >= t)
        if m.sum() >= 20 and (pred[m] == y[m]).mean() >= target_precision:
            return float(t), {"oof_precision": round(float((pred[m] == y[m]).mean()), 3), "oof_n": int(m.sum())}
    return None, {}


def run(train_csv, test_csv, frozen_path, experiments_json, save_model=None, label_col="label5"):
    tr = pd.read_csv(train_csv, keep_default_na=False)
    te = pd.read_csv(test_csv, keep_default_na=False)
    y = te[label_col].values
    sel = json.loads(Path(experiments_json).read_text())["selected"]
    assert sel["train_data"] == "real_700", "this script expects the real-only configuration"

    frozen = joblib.load(frozen_path)
    proba_a = frozen.predict_proba(te.text.tolist())
    pred_a = np.array([str(c) for c in frozen.classes_])[proba_a.argmax(1)]
    vec = frozen.steps[0][1]
    known = np.asarray((vec.transform(te.text.tolist()) != 0).sum(1)).ravel()
    rules_v2 = RulesEngine("v2", path=Path("config/rules_v2.yaml"))
    oos = np.array([rules_v2.assess(t).out_of_scope_signal for t in te.text])
    pred_b = np.where((proba_a.max(1) < GATE_UNKNOWN_BELOW) | (known == 0) | oos, "other", pred_a)

    model = candidates()[sel["model"]]
    t0 = time.time()
    fitted = clone(model).fit(tr.text.tolist(), tr.label5.tolist())
    fit_s = time.time() - t0
    t0 = time.time()
    proba_c = fitted.predict_proba(te.text.tolist())
    infer_ms = (time.time() - t0) / len(te) * 1000
    classes_c = np.array([str(c) for c in fitted.classes_])
    pred_c, conf_c = classes_c[proba_c.argmax(1)], proba_c.max(1)
    size_kb = len(pickle.dumps(fitted)) / 1024
    if save_model:
        Path(save_model).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted, save_model)

    res = {"test_set": {"n": int(len(te)), "label_counts": te.label5.value_counts().to_dict(),
                        "labels": "AI annotator, two independent passes, adjudicated (01.12.2026); not human-verified"},
           "train_set": {"n": int(len(tr)), "labels": "AI annotator, single pass (this work); not human-verified"},
           "selected_model": sel,
           "systems": {"A_frozen": block(y, pred_a, "A frozen synthetic model"),
                       "B_frozen_gate": block(y, pred_b, "B frozen + product gate v1"),
                       "C_real_v2": block(y, pred_c, f"C {sel['model']} trained on 700 real")},
           "comparable_3class_valid_rows": {"A_frozen": comparable3(te, pred_a), "B_frozen_gate": comparable3(te, pred_b),
                                            "C_real_v2": comparable3(te, pred_c)},
           "paired_bootstrap_macro_f1_4": {"C_minus_A": paired_boot(y, pred_a, pred_c, SELECT_LABELS),
                                           "C_minus_B": paired_boot(y, pred_b, pred_c, SELECT_LABELS)},
           "mcnemar_accuracy": {"C_vs_A": mcnemar(y, pred_a, pred_c), "C_vs_B": mcnemar(y, pred_b, pred_c)},
           "cost": {"C_fit_seconds": round(fit_s, 2), "C_inference_ms_per_message": round(infer_ms, 3),
                    "C_model_pickle_kb": round(size_kb, 1)}}
    if "label5_pass3" in te.columns:
        y3 = te.label5_pass3.values
        res["sensitivity_blind_reannotation"] = {
            "agreement_with_reference_5label": round(float((y3 == y).mean()), 4),
            "A_frozen_macro_f1_4": round(macro(y3, pred_a, SELECT_LABELS), 4),
            "B_frozen_gate_macro_f1_4": round(macro(y3, pred_b, SELECT_LABELS), 4),
            "C_real_v2_macro_f1_4": round(macro(y3, pred_c, SELECT_LABELS), 4)}
    correct_c = pred_c == y
    thr, info = abstention_threshold(clone(model), tr.text.values, tr.label5.values)
    abst = {"rule": "in-scope prediction shown only if max proba >= threshold fixed on training OOF (precision >= 0.80)",
            "threshold": thr, **info}
    if thr is not None:
        shown = (pred_c != "other") & (conf_c >= thr)
        abst.update({"test_shown_n": int(shown.sum()), "test_shown_precision": round(float(correct_c[shown].mean()), 3)
                     if shown.any() else None,
                     "test_inscope_true_n": int((y != "other").sum()),
                     "test_inscope_covered_correct": int((shown & correct_c).sum())})
    res["confidence"] = {
        "C_ece_10bins": ece(conf_c, correct_c), "A_ece_10bins": ece(proba_a.max(1), pred_a == y),
        "C_conf_median_correct": round(float(np.median(conf_c[correct_c])), 3),
        "C_conf_median_wrong": round(float(np.median(conf_c[~correct_c])), 3),
        "C_conf_max": round(float(conf_c.max()), 3),
        "abstention": abst}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--frozen-model", required=True)
    ap.add_argument("--experiments", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--save-model")
    ap.add_argument("--label-col", default="label5",
                    help="test label column, e.g. a human-review column added later (same 5 labels)")
    a = ap.parse_args()
    res = run(a.train, a.test, a.frozen_model, a.experiments, a.save_model, a.label_col)
    res["test_label_column"] = a.label_col
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    for k, v in res["systems"].items():
        print(k, v["macro_f1_4"], v["macro_f1_4_ci95"], "acc", v["accuracy"])
    print(json.dumps({k: res[k] for k in ("comparable_3class_valid_rows", "paired_bootstrap_macro_f1_4",
                                          "mcnemar_accuracy", "confidence", "cost")}, ensure_ascii=False))
    print(res.get("sensitivity_blind_reannotation"))


if __name__ == "__main__":
    main()
