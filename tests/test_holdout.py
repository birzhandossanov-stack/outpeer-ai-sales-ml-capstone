from src.evaluate_holdout import CASES, evaluate
from src.generate_demo_data import TEMPLATES, EXTRA_TEMPLATES


def test_holdout_balanced_and_distinct():
    assert len(CASES) == 32
    for label in TEMPLATES:
        assert sum(y == label for _, y in CASES) == 8
    assert len(set(text for text, _ in CASES)) == len(CASES)
    training_patterns = [x for group in list(TEMPLATES.values()) + list(EXTRA_TEMPLATES.values()) for x in group]
    assert all(text not in training_patterns for text, _ in CASES)


def test_holdout_report(tmp_path):
    from src.generate_demo_data import generate
    from src.train import train
    data = tmp_path / "demo.csv"
    generate(data, 20)
    train(str(data), str(tmp_path / "models"), demo=True)
    result = evaluate(str(tmp_path / "models" / "classifier.joblib"), str(tmp_path / "holdout.json"))
    assert result["case_count"] == 32
    assert result["not_real_world_validation"] is True
    assert result["not_used_for_training"] is True
    assert 0 <= result["macro_f1"] <= 1
    assert (tmp_path / "holdout.json").exists()
