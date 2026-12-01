from collections import Counter

from src.evaluate_final import CASES


def test_final_suite_balanced_unique_and_disjoint():
    from src.evaluate_holdout import CASES as old_cases
    from src.build_training_v2 import EXAMPLES
    labels = Counter(label for _, label in CASES)
    assert len(CASES) == 40
    assert set(labels.values()) == {10}
    final = {text.strip().casefold() for text, _ in CASES}
    assert len(final) == len(CASES)
    old = {text.strip().casefold() for text, _ in old_cases}
    additions = {text.strip().casefold() for values in EXAMPLES.values() for text in values}
    assert not final & (old | additions)
