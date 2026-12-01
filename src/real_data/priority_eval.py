"""Evaluate priority rules v1 / v2 / v3 on real anonymised replicas (aggregates only).

Two views:
 1. labelled replicas (700 training + 200 test, urgency labelled by the AI annotator before rules v3 existed):
    precision / recall of "HIGH or CRITICAL" against urgency in {high, critical};
 2. the whole replica corpus: how often each level and rule fires (alert volume).
Manual precision checks of random rule hits are recorded separately (reports/PRIORITY_RULES_EVALUATION.md),
because they are judgements, not computations.

Run: python -m src.real_data.priority_eval --replicas data/real_world/replicas.csv \
        --labelled data/real_world/train_labeled_v1.csv data/real_world/test_labeled_v1.csv \
        --output reports/real_data/priority_rules_evaluation.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from classifier_core.rules_engine import RulesEngine

ROOT = Path(__file__).resolve().parents[2]


def engines():
    return {"v1": RulesEngine("v1"),
            "v2": RulesEngine("v2", path=ROOT / "config" / "rules_v2.yaml"),
            "v3": RulesEngine("v3", path=ROOT / "config" / "rules_v3.yaml")}


def labelled_view(texts, urgency):
    gold = np.isin(urgency, ["high", "critical"])
    out = {"n": int(len(texts)), "gold_high_or_critical": int(gold.sum()),
           "gold_counts": dict(Counter(urgency))}
    for name, e in engines().items():
        levels = np.array([e.assess(t).level for t in texts])
        pred = np.isin(levels, ["HIGH", "CRITICAL"])
        tp = int((pred & gold).sum())
        out[name] = {"predicted_high_or_critical": int(pred.sum()), "true_positive": tp,
                     "precision": round(tp / pred.sum(), 3) if pred.sum() else None,
                     "recall": round(tp / gold.sum(), 3) if gold.sum() else None,
                     "false_positive": int((pred & ~gold).sum()), "false_negative": int((~pred & gold).sum())}
    return out


def corpus_view(texts):
    out = {"n_replicas": int(len(texts))}
    for name, e in engines().items():
        res = [e.assess(t) for t in texts]
        out[name] = {"levels": dict(Counter(r.level for r in res)),
                     "manager_required": int(sum(r.manager_required for r in res)),
                     "rule_hits": dict(Counter(f.id for r in res for f in r.rules_fired).most_common())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicas", required=True)
    ap.add_argument("--labelled", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    lab = pd.concat([pd.read_csv(p, keep_default_na=False)[["text", "urgency"]] for p in a.labelled])
    rep = pd.read_csv(a.replicas, keep_default_na=False)
    res = {"labelled_note": "urgency labels: AI annotator, set before rules v3 were written; the same replicas were "
                            "then used to refine v3 (development view, optimistic for v3)",
           "labelled": labelled_view(lab.text.values, lab.urgency.values),
           "corpus": corpus_view(rep.text_anon.values)}
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res["labelled"], ensure_ascii=False))
    print({k: v["levels"] for k, v in res["corpus"].items() if k != "n_replicas"})


if __name__ == "__main__":
    main()
