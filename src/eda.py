"""Reproducible EDA on synthetic Capstone training data; no customer data."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def analyze(csv_path="data/training_v2_synthetic.csv", output_dir="reports/eda"):
    df = pd.read_csv(csv_path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError("Expected columns: text, label")
    df = df[["text", "label"]].copy()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["label"] = df["label"].fillna("").astype(str).str.strip()
    missing = int(((df["text"] == "") | (df["label"] == "")).sum())
    valid = df[(df["text"] != "") & (df["label"] != "")].copy()
    valid["char_count"] = valid["text"].str.len()
    valid["word_count"] = valid["text"].str.split().str.len()
    duplicates = int(valid["text"].str.casefold().duplicated().sum())
    conflicting = int((valid.groupby(valid["text"].str.casefold())["label"].nunique() > 1).sum())
    counts = valid["label"].value_counts().sort_index()
    summary = {
        "source": "synthetic_training_v2",
        "total_rows": int(len(df)),
        "valid_rows": int(len(valid)),
        "empty_text_or_label_rows": missing,
        "duplicate_text_rows": duplicates,
        "conflicting_label_texts": conflicting,
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "char_length": {
            "min": int(valid["char_count"].min()),
            "median": float(valid["char_count"].median()),
            "max": int(valid["char_count"].max()),
        },
        "word_length": {
            "min": int(valid["word_count"].min()),
            "median": float(valid["word_count"].median()),
            "max": int(valid["word_count"].max()),
        },
        "limitations": "Synthetic data only. EDA does not establish real customer distribution.",
    }
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    counts.rename_axis("label").reset_index(name="count").to_csv(dest / "class_counts.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts.plot.bar(ax=ax)
    ax.set_title("Synthetic training requests by category")
    ax.set_xlabel("Request category")
    ax.set_ylabel("Number of requests")
    ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(dest / "class_distribution.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(valid["word_count"], bins=15)
    ax.set_title("Synthetic request length distribution")
    ax.set_xlabel("Words per request")
    ax.set_ylabel("Number of requests")
    fig.tight_layout()
    fig.savefig(dest / "request_lengths.png", dpi=160)
    plt.close(fig)
    print(f"EDA: {len(valid)} valid rows; {len(counts)} classes; {duplicates} duplicate texts")
    print(f"Saved: {dest}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/training_v2_synthetic.csv")
    parser.add_argument("--output-dir", default="reports/eda")
    args = parser.parse_args()
    analyze(args.csv, args.output_dir)
