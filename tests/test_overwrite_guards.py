"""Guards that keep recorded local artifacts from being silently replaced."""
import pytest

import src.build_training_v2 as build_module
import src.train as train_module
from src.evaluate_holdout import evaluate as evaluate_holdout
from src.evaluate_stress import evaluate as evaluate_stress
from src.generate_demo_data import generate


def test_train_refuses_to_replace_frozen_model(tmp_path, monkeypatch):
    frozen = tmp_path / "models"
    frozen.mkdir()
    (frozen / "classifier.joblib").write_bytes(b"frozen")
    monkeypatch.setattr(train_module, "FROZEN_MODEL_DIR", frozen.resolve())
    data = tmp_path / "demo.csv"
    generate(data, 8)
    with pytest.raises(FileExistsError, match="frozen Capstone model"):
        train_module.train(str(data), str(frozen), demo=True)
    assert (frozen / "classifier.joblib").read_bytes() == b"frozen"
    train_module.train(str(data), str(tmp_path / "models" / "demo"), demo=True)


def test_build_refuses_to_replace_frozen_training_csv(tmp_path, monkeypatch):
    frozen = tmp_path / "training_v2_synthetic.csv"
    frozen.write_text("text,label\n", encoding="utf-8")
    monkeypatch.setattr(build_module, "FROZEN_TRAINING_PATH", frozen.resolve())
    with pytest.raises(FileExistsError, match="frozen training set"):
        build_module.build(output=str(frozen), base=str(tmp_path / "base.csv"))
    assert frozen.read_text(encoding="utf-8") == "text,label\n"


@pytest.mark.parametrize("evaluate", [evaluate_holdout, evaluate_stress])
def test_diagnostic_reports_are_not_overwritten(tmp_path, evaluate):
    report = tmp_path / "recorded.json"
    report.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="recorded result"):
        evaluate(str(tmp_path / "missing.joblib"), str(report))
    assert report.read_text(encoding="utf-8") == "{}"
