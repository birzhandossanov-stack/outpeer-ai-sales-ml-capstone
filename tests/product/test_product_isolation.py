"""Product scenarios must not overlap any evaluation suite (frozen final, holdout, stress, training)."""
import re
from pathlib import Path

import pytest
import yaml

from src.build_training_v2 import EXAMPLES
from src.evaluate_final import CASES as FINAL
from src.evaluate_holdout import CASES as HOLDOUT
from src.evaluate_stress import CASES as STRESS

ROOT = Path(__file__).resolve().parents[2]


def key(text: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", text.lower().replace("ё", "е"))).strip(" .!?")


def test_no_overlap_with_evaluation_or_training_texts():
    data = yaml.safe_load((ROOT / "tests" / "fixtures" / "product_scenarios.yaml").read_text(encoding="utf-8"))
    product = {key(c["text"]) for group in data.values() for c in group}
    evaluation = {key(t) for t, _ in FINAL + HOLDOUT + STRESS}
    training = {key(t) for texts in EXAMPLES.values() for t in texts}
    assert not product & evaluation
    assert not product & training


@pytest.mark.parametrize("module", ["classifier_core", "api", "app"])
def test_product_code_never_touches_frozen_final(module):
    for path in (ROOT / module).rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "evaluate_final" not in source, path
        assert "training_v2_synthetic.csv" not in source or "demo_training_v2_synthetic.csv" in source, path
