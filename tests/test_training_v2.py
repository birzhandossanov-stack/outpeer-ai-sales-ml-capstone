from collections import Counter

from src.build_training_v2 import EXAMPLES, build
from src.evaluate_holdout import CASES


def test_training_v2_is_diverse_and_excludes_inspected_holdout(tmp_path):
    rows = build(str(tmp_path / "training.csv"), str(tmp_path / "base.csv"))
    counts = Counter(row["label"] for row in rows)
    assert len(counts) == 4
    assert min(counts.values()) >= 60
    texts = {row["text"].strip().casefold() for row in rows}
    assert not texts.intersection(text.strip().casefold() for text, _ in CASES)
    assert len(texts) == len(rows)
    assert sum(map(len, EXAMPLES.values())) >= 50
