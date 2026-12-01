import os
from pathlib import Path

import pytest
import yaml

from src.build_training_v2 import build
from src.train import train

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def demo_model_path(tmp_path_factory) -> Path:
    """The demo model exactly as Run Demo.bat / setup_windows.bat build it, in a temp dir."""
    base = tmp_path_factory.mktemp("product_model")
    csv_path = base / "demo_training_v2_synthetic.csv"
    build(output=str(csv_path), base=str(ROOT / "data" / "demo_synthetic.csv"))
    train(str(csv_path), str(base / "models"), demo=True)
    return base / "models" / "classifier.joblib"


@pytest.fixture(scope="session")
def scenarios() -> dict:
    return yaml.safe_load((ROOT / "tests" / "fixtures" / "product_scenarios.yaml").read_text(encoding="utf-8"))


@pytest.fixture()
def config(demo_model_path, tmp_path):
    from classifier_core.config import load_config

    env = {"CLASSIFIER_MODEL_PATH": str(demo_model_path), "CLASSIFIER_DB_PATH": str(tmp_path / "history.sqlite3")}
    return load_config(env=env)


@pytest.fixture()
def service(config):
    from classifier_core.service import ClassifierService

    svc = ClassifierService(config)
    yield svc
    svc.history.close()


@pytest.fixture()
def product_env(demo_model_path, tmp_path, monkeypatch):
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", str(demo_model_path))
    monkeypatch.setenv("CLASSIFIER_DB_PATH", str(tmp_path / "ui_history.sqlite3"))
    monkeypatch.delenv("CLASSIFIER_API_KEY", raising=False)
    return os.environ
