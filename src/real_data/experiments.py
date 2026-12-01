"""Controlled experiments on anonymised real messages (development only; the test set is NOT used here).

Target: 5 labels = the four Capstone classes + `other` (out_of_scope / insufficient_context / ambiguous).
Development protocol: repeated stratified 5-fold CV on the training sample (one replica per chat and
near-duplicates removed upstream, so folds never share a chat). Model selection uses the mean dev
Macro-F1 over the four labels with enough data (price, delivery, technical, other); service is reported
but excluded from the selection average (n=6).
A temporal diagnostic trains on years <= 2024 and evaluates on 2025-2026 inside the training sample.

Run: python -m src.real_data.experiments --train data/real_world/train_labeled_v1.csv \
        --synthetic data/demo_training_v2_synthetic.csv --output reports/real_data/model_experiments.json
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

LABELS5 = ["delivery_request", "other", "price_request", "service_request", "technical_question"]
SELECT_LABELS = ["delivery_request", "other", "price_request", "technical_question"]
SEEDS = [11, 22, 33, 44, 55]


def normalize(text):
    """Unify anonymisation masks (<NAME>, [NAME], ...) into plain tokens; lower case."""
    t = re.sub(r"[<\[](NAME|ORG|ADDR|ADDRESS|PHONE|EMAIL|URL|ID|NUM|IBAN|BIK)[>\]]", r" mask\1 ", str(text))
    return " ".join(t.lower().split())


def candidates():
    word = dict(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    char = dict(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)
    return {
        "word_lr": make_pipeline(TfidfVectorizer(**word),
                                 LogisticRegression(max_iter=3000, class_weight="balanced", C=3.0, random_state=42)),
        "char_lr": make_pipeline(TfidfVectorizer(**char),
                                 LogisticRegression(max_iter=3000, class_weight="balanced", C=3.0, random_state=42)),
        "word_char_lr": make_pipeline(FeatureUnion([("w", TfidfVectorizer(**word)), ("c", TfidfVectorizer(**char))]),
                                      LogisticRegression(max_iter=3000, class_weight="balanced", C=3.0,
                                                         random_state=42)),
        "char_svm": make_pipeline(TfidfVectorizer(**char), LinearSVC(C=0.3, class_weight="balanced", random_state=42)),
        "word_cnb": make_pipeline(TfidfVectorizer(**word), ComplementNB(alpha=0.3)),
    }


def macro(y, p, labels):
    return float(f1_score(y, p, labels=labels, average="macro", zero_division=0))


def cv_eval(model, X, y, extra_X=None, extra_y=None, seeds=SEEDS):
    scores, oof_all = [], []
    for seed in seeds:
        oof = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            Xtr, ytr = list(X[tr]), list(y[tr])
            if extra_X is not None:
                Xtr += list(extra_X)
                ytr += list(extra_y)
            m = clone(model).fit(Xtr, ytr)
            oof[te] = m.predict(list(X[te]))
        scores.append(macro(y, oof, SELECT_LABELS))
        oof_all.append(oof)
    per_class = f1_score(y, oof_all[0], labels=LABELS5, average=None, zero_division=0)
    return {"dev_macro_f1_4": round(float(np.mean(scores)), 4), "dev_macro_f1_4_sd": round(float(np.std(scores)), 4),
            "dev_per_class_f1_seed11": dict(zip(LABELS5, [round(float(v), 3) for v in per_class]))}


def run(train_csv, synthetic_csv):
    tr = pd.read_csv(train_csv, keep_default_na=False)
    X, y = tr.text.values, tr.label5.values
    syn = pd.read_csv(synthetic_csv)
    sX, sy = syn.text.values, syn.label.values
    rows = []
    for name, model in candidates().items():
        t0 = time.time()
        res = cv_eval(model, X, y)
        rows.append({"model": name, "train_data": "real_700", **res, "cv_seconds": round(time.time() - t0, 1)})
    for name in ("word_lr", "char_lr"):
        res = cv_eval(candidates()[name], X, y, extra_X=sX, extra_y=sy)
        rows.append({"model": name, "train_data": "real_700+synthetic_294", **res})
    best = max(rows, key=lambda r: r["dev_macro_f1_4"])
    # temporal diagnostic for the selected configuration
    m = candidates()[best["model"]]
    early, late = tr.year <= 2024, tr.year >= 2025
    Xtr, ytr = list(X[early]), list(y[early])
    if best["train_data"] != "real_700":
        Xtr += list(sX)
        ytr += list(sy)
    fitted = clone(m).fit(Xtr, ytr)
    temporal = {"train_years": "<=2024", "n_train": int(early.sum()), "eval_years": "2025-2026",
                "n_eval": int(late.sum()),
                "macro_f1_4": round(macro(y[late], fitted.predict(list(X[late])), SELECT_LABELS), 4)}
    return {"protocol": "repeated stratified 5-fold CV x5 seeds on the real training sample; test set not used",
            "n_train": int(len(tr)), "label_counts": tr.label5.value_counts().to_dict(),
            "selection_metric": "mean dev Macro-F1 over delivery, other, price, technical",
            "experiments": rows, "selected": {"model": best["model"], "train_data": best["train_data"]},
            "temporal_diagnostic": temporal}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--synthetic", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    res = run(a.train, a.synthetic)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    for r in res["experiments"]:
        print(f'{r["model"]:14s} {r["train_data"]:24s} {r["dev_macro_f1_4"]:.4f} ± {r["dev_macro_f1_4_sd"]:.4f}')
    print("selected", res["selected"], "temporal", res["temporal_diagnostic"])


if __name__ == "__main__":
    main()
