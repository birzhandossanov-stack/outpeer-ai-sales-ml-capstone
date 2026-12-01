"""Uses a tiny synthetic fixture only; real messages are never stored in the repository."""
import pandas as pd
import pytest

from src.evaluate_real_world import evaluate


class _Fixed:
    classes_ = ["delivery_request", "price_request", "service_request", "technical_question"]

    def predict_proba(self, texts):
        import numpy as np
        out = []
        for t in texts:
            row = [0.1, 0.1, 0.1, 0.1]
            row[1 if "цена" in t else 3] = 0.7
            out.append(row)
        return np.array(out)


def _df():
    return pd.DataFrame({
        "case_id": list("abcdef"),
        "text": ["цена?", "цена", "наличие", "параметры", "спасибо", "алматы"],
        "final_status": ["valid", "valid", "valid", "valid", "out_of_scope", "insufficient_context"],
        "final_primary": ["price_request", "price_request", "delivery_request", "technical_question", "", ""],
    })


def test_real_world_metrics_shape():
    r = evaluate(_df(), _Fixed(), ["delivery_request", "price_request", "technical_question"])
    assert r["frozen_model_no_retraining_no_threshold_tuning"] is True
    assert r["status_counts"] == {"valid": 4, "ambiguous": 0, "out_of_scope": 1, "insufficient_context": 1}
    assert r["main_metric"]["n"] == 4
    assert r["main_metric"]["per_class_f1"]["delivery_request"] == 0.0
    assert r["main_metric"]["per_class_f1"]["price_request"] == 1.0
    assert r["non_valid_behaviour"]["out_of_scope"]["predicted_class_counts"]["technical_question"] == 1
    assert sum(map(sum, r["all_valid_4class_reference"]["confusion_matrix_rows_true_cols_pred"])) == 4


def test_real_world_rejects_unknown_status():
    df = _df()
    df.loc[0, "final_status"] = "other"
    with pytest.raises(ValueError):
        evaluate(df, _Fixed(), ["price_request"])
