from src.evaluate_stress import CASES, evaluate
from src.generate_demo_data import TEMPLATES

def test_stress_set_balanced():
    counts = {label: sum(y == label for _, y in CASES) for label in TEMPLATES}
    assert counts == {label: 6 for label in TEMPLATES}

def test_stress_no_exact_template_leakage():
    templates = [s.split("{item}")[0].strip().lower() for group in TEMPLATES.values() for s in group]
    assert all(not text.lower().startswith(prefix) for text, _ in CASES for prefix in templates)

def test_stress_output(tmp_path):
    from src.generate_demo_data import generate
    from src.train import train
    data = tmp_path / "demo.csv"
    generate(data, 12)
    train(str(data), str(tmp_path / "models"), demo=True)
    result = evaluate(str(tmp_path / "models" / "classifier.joblib"), str(tmp_path / "stress.json"))
    assert result["case_count"] == 24
    assert result["not_real_world_validation"] is True
    assert 0 <= result["macro_f1"] <= 1
    assert (tmp_path / "stress.json").exists()
