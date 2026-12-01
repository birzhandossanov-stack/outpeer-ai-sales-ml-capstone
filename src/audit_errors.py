"""Audit the existing holdout errors without changing model or training data.

Run: python -m src.audit_errors
The holdout was already inspected; do not present future tuning on it as independent validation.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABEL_RU = {
    "price_request": "Запрос цены",
    "technical_question": "Технический вопрос",
    "delivery_request": "Поставка и логистика",
    "service_request": "Сервис и ремонт",
}


def audit(source="models/holdout_metrics.json", output="reports/holdout_error_audit.csv"):
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    if data.get("evaluation_type") != "fresh_handwritten_synthetic_holdout":
        raise ValueError("Expected the original synthetic holdout report")
    errors = data["errors"]
    rows = []
    for error in errors:
        expected, predicted = error["expected"], error["predicted"]
        rows.append({
            "case": error["case"],
            "text": error["text"],
            "expected": expected,
            "expected_ru": LABEL_RU.get(expected, expected),
            "predicted": predicted,
            "predicted_ru": LABEL_RU.get(predicted, predicted),
            "error_pair": f"{expected} -> {predicted}",
            "review_note": "",
        })
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "case", "text", "expected", "expected_ru", "predicted",
            "predicted_ru", "error_pair", "review_note"
        ])
        writer.writeheader()
        writer.writerows(rows)
    pairs = Counter(row["error_pair"] for row in rows)
    print(f"Cases: {data['case_count']}; errors: {len(rows)}; macro-F1: {data['macro_f1']:.3f}")
    for pair, count in pairs.most_common():
        print(f"{pair}: {count}")
    print(f"Error audit: {target}")
    print("NOTE: This holdout has been inspected and is now a development set.")
    print("Before claiming improvement, evaluate on a NEW untouched test set.")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="models/holdout_metrics.json")
    parser.add_argument("--output", default="reports/holdout_error_audit.csv")
    args = parser.parse_args()
    audit(args.input, args.output)
