"""Reproduce the recorded, non-frozen Capstone numbers from the committed code.

The frozen final test (src/evaluate_final.py) is deliberately NOT run here.
"""
import hashlib
import json
from pathlib import Path

import pytest

from src.build_training_v2 import build
from src.evaluate_grouped_cv import template_key
from src.evaluate_holdout import evaluate as evaluate_holdout
from src.evaluate_stress import evaluate as evaluate_stress
from src.train import train

ROOT = Path(__file__).resolve().parents[1]
TRAINING_V2_SHA256 = "0ae86d05b55b57898fdf853d3c3fa5dc366cbddfb6552451a09aefa36b564636"


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory):
    base = tmp_path_factory.mktemp("recorded")
    csv_path = base / "training_v2.csv"
    rows = build(output=str(csv_path), base=str(ROOT / "data" / "demo_synthetic.csv"))
    metrics = train(str(csv_path), str(base / "models"), demo=True)
    return base, csv_path, rows, metrics


def test_training_v2_rebuilds_byte_identical(rebuilt):
    _, csv_path, rows, _ = rebuilt
    assert len(rows) == 294
    assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == TRAINING_V2_SHA256


def test_internal_split_matches_record(rebuilt):
    *_, metrics = rebuilt
    assert (metrics["train_count"], metrics["test_count"]) == (220, 74)
    logreg = metrics["models"]["logreg"]
    assert round(logreg["macro_f1"], 3) == 0.892
    assert round(metrics["models"]["dummy"]["macro_f1"], 3) == 0.102
    errors = sum(sum(row) - row[i] for i, row in enumerate(logreg["confusion_matrix"]))
    assert errors == 8


def test_holdout_and_stress_match_record(rebuilt):
    base, *_ = rebuilt
    model = base / "models" / "classifier.joblib"
    holdout = evaluate_holdout(str(model), str(base / "holdout.json"))
    stress = evaluate_stress(str(model), str(base / "stress.json"))
    assert (round(holdout["macro_f1"], 3), holdout["error_count"]) == (0.719, 9)
    assert (round(stress["macro_f1"], 3), len(stress["errors"])) == (0.875, 3)


def test_committed_template_cv_and_comparison_reports_are_current():
    cv = json.loads((ROOT / "reports" / "template_heldout_cv.json").read_text(encoding="utf-8"))
    held = cv["template_heldout_stratified_group_kfold"]
    assert (cv["row_count"], cv["template_group_count"]) == (294, 85)
    assert (round(held["mean_macro_f1"], 3), round(held["std_macro_f1"], 3)) == (0.665, 0.098)
    comparison = json.loads((ROOT / "reports" / "model_comparison.json").read_text(encoding="utf-8"))
    reference = comparison["models"]["capstone_reference_word_lr"]
    assert reference["best_params"] == {"tfidf__ngram_range": [1, 2], "classifier__C": 1.0}
    assert set(comparison["tied_at_best_cv"]) == {"word_tfidf_logreg", "word_tfidf_linear_svc"}


def test_evaluation_sets_do_not_share_text_or_template_with_training(rebuilt):
    from src.evaluate_final import CASES as final_cases
    from src.evaluate_holdout import CASES as holdout_cases
    from src.evaluate_stress import CASES as stress_cases

    _, _, rows, _ = rebuilt
    texts = {row["text"].strip().casefold() for row in rows}
    templates = {template_key(row["text"]) for row in rows}
    for cases in (final_cases, holdout_cases, stress_cases):
        assert not {text.strip().casefold() for text, _ in cases} & texts
        assert not {template_key(text) for text, _ in cases} & templates
