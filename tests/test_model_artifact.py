import hashlib
import json
import warnings
from pathlib import Path

import joblib
import pytest
from sklearn.exceptions import InconsistentVersionWarning


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "classifier.joblib"
FINAL_METRICS_PATH = ROOT / "models" / "final_synthetic_metrics.json"

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists() or not FINAL_METRICS_PATH.exists(),
    reason="Local model artifact is intentionally excluded from Git; run the local training step first.",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_saved_model_loads_without_sklearn_version_warning():
    model_path = ROOT / "models" / "classifier.joblib"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = joblib.load(model_path)

    mismatches = [item for item in caught if isinstance(item.message, InconsistentVersionWarning)]
    assert not mismatches, (
        "Saved model was serialized with a different scikit-learn version. "
        "Install the pinned requirements before loading the artifact."
    )

    predictions = model.predict(["Сообщите стоимость медицинского оборудования"])
    probabilities = model.predict_proba(["Сообщите стоимость медицинского оборудования"])
    assert len(predictions) == 1
    assert predictions[0] in {
        "price_request",
        "technical_question",
        "delivery_request",
        "service_request",
    }
    assert probabilities.shape == (1, 4)


def test_frozen_model_and_training_data_checksums_match_record():
    record = json.loads((ROOT / "models" / "final_synthetic_metrics.json").read_text(encoding="utf-8"))
    assert sha256(ROOT / "models" / "classifier.joblib") == record["model_sha256"]
    assert sha256(ROOT / "data" / "training_v2_synthetic.csv") == record["training_sha256"]
