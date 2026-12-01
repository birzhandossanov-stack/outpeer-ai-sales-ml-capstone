"""Statistical hypothesis checks for the EDA stage (synthetic training data only).

The hypotheses are stated before the test and are descriptive checks of the
synthetic dataset. They do not describe the real customer flow.

H1: message length in characters does not differ between the four classes
    (Kruskal-Wallis H-test, effect size epsilon squared).
H2: message length in words does not differ between the four classes
    (Kruskal-Wallis H-test).
H3: the presence of a digit in the message is independent of the class
    (chi-square test of independence, effect size Cramer's V).

Run:
    python -m src.build_training_v2 --output data/demo_training_v2_synthetic.csv
    python -m src.eda_hypotheses --csv data/demo_training_v2_synthetic.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal

ALPHA = 0.05


def _kruskal(values: pd.Series, labels: pd.Series) -> dict:
    groups = [values[labels == label].to_numpy() for label in sorted(labels.unique())]
    statistic, p_value = kruskal(*groups)
    n, k = len(values), len(groups)
    epsilon_sq = float((statistic - k + 1) / (n - k)) if n > k else float("nan")
    return {
        "test": "Kruskal-Wallis H",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "epsilon_squared": max(epsilon_sq, 0.0),
        "medians_by_class": {
            str(label): float(values[labels == label].median()) for label in sorted(labels.unique())
        },
        "reject_h0_at_0_05": bool(p_value < ALPHA),
    }


def analyze(csv_path="data/demo_training_v2_synthetic.csv", output_path="reports/eda/hypothesis_tests.json"):
    df = pd.read_csv(csv_path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("CSV must contain text and label columns")
    df = df[["text", "label"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[(df["text"] != "") & (df["label"] != "")].drop_duplicates(subset=["text"]).reset_index(drop=True)

    chars = df["text"].str.len()
    words = df["text"].str.split().str.len()
    has_digit = df["text"].str.contains(r"\d", regex=True)

    table = pd.crosstab(df["label"], has_digit)
    chi2, p_value, dof, _ = chi2_contingency(table)
    n = int(table.to_numpy().sum())
    cramers_v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))) if min(table.shape) > 1 else float("nan")

    report = {
        "dataset": "synthetic_demo",
        "evaluation": "eda_hypothesis_tests_on_training_data_only",
        "not_real_world_validation": True,
        "row_count": int(len(df)),
        "alpha": ALPHA,
        "H1_char_length_equal_across_classes": _kruskal(chars, df["label"]),
        "H2_word_length_equal_across_classes": _kruskal(words, df["label"]),
        "H3_digit_presence_independent_of_class": {
            "test": "Chi-square test of independence",
            "statistic": float(chi2),
            "p_value": float(p_value),
            "dof": int(dof),
            "cramers_v": cramers_v,
            "share_with_digit_by_class": {
                str(label): float(has_digit[df["label"] == label].mean()) for label in sorted(df["label"].unique())
            },
            "reject_h0_at_0_05": bool(p_value < ALPHA),
        },
        "interpretation": (
            "Descriptive checks of the synthetic generator and hand-written phrases. A significant result shows a "
            "property of this synthetic dataset (for example, a template that always contains a number), not of "
            "real customer messages."
        ),
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for key in ("H1_char_length_equal_across_classes", "H2_word_length_equal_across_classes",
                "H3_digit_presence_independent_of_class"):
        item = report[key]
        print(f"{key}: {item['test']} statistic={item['statistic']:.3f}, p={item['p_value']:.4g}, "
              f"reject H0={item['reject_h0_at_0_05']}")
    print(f"Saved: {target}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/demo_training_v2_synthetic.csv")
    parser.add_argument("--output", default="reports/eda/hypothesis_tests.json")
    args = parser.parse_args()
    analyze(args.csv, args.output)
