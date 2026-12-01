"""Load the frozen Capstone classifier and verify it by a prediction fingerprint.

The SHA-256 of a joblib file depends on the Python/numpy build (3.11 and 3.13 differ while
predict_proba is identical, see README). Identity is therefore checked by predictions:
SHA-256 over predict_proba (rounded to 6 decimals) on the fixed holdout + stress texts.
Those texts are only read; src/evaluate_holdout.py and src/evaluate_stress.py are not changed.
joblib uses pickle: load only artifacts produced locally by this repository's code.
"""
from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import sklearn

from src.evaluate_holdout import CASES as HOLDOUT_CASES
from src.evaluate_stress import CASES as STRESS_CASES

FINGERPRINT_TEXTS = [text for text, _ in HOLDOUT_CASES] + [text for text, _ in STRESS_CASES]
EXPECTED_CLASSES = ["delivery_request", "price_request", "service_request", "technical_question"]


class ModelNotReady(RuntimeError):
    pass


@dataclass
class ModelInfo:
    model_id: str
    path: str | None
    sha256: str | None
    fingerprint: str | None
    fingerprint_ok: bool
    sklearn_version: str
    classes: list[str] = field(default_factory=list)
    data: str = "synthetic"
    problem: str | None = None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prediction_fingerprint(model) -> str:
    proba = np.round(model.predict_proba(FINGERPRINT_TEXTS), 6)
    payload = json.dumps({"classes": [str(c) for c in model.classes_], "proba": proba.tolist()})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_card(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_model(paths: list[Path], card: dict, require_fingerprint: bool = True):
    """Return (model, ModelInfo). Raises ModelNotReady when no acceptable artifact exists."""
    problems = []
    for path in paths:
        if not path.exists():
            problems.append(f"{path}: не найден")
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error", category=getattr(sklearn.exceptions, "InconsistentVersionWarning", Warning))
            try:
                model = joblib.load(path)
            except Exception as exc:  # noqa: BLE001 - report any load failure to the operator
                problems.append(f"{path}: не загружается ({type(exc).__name__})")
                continue
        classes = [str(c) for c in getattr(model, "classes_", [])]
        if classes != EXPECTED_CLASSES or not hasattr(model, "predict_proba"):
            problems.append(f"{path}: неожиданные классы {classes}")
            continue
        fingerprint = prediction_fingerprint(model)
        ok = fingerprint == card["prediction_fingerprint"]
        info = ModelInfo(
            model_id=card["model_id"] if ok else "unverified",
            path=str(path), sha256=file_sha256(path), fingerprint=fingerprint,
            fingerprint_ok=ok, sklearn_version=sklearn.__version__, classes=classes,
            problem=None if ok else "предсказания не совпадают с эталоном модели v1",
        )
        if ok or not require_fingerprint:
            return model, info
        problems.append(f"{path}: {info.problem}")
    raise ModelNotReady("; ".join(problems) or "пути к модели не заданы")
