from src.compare_models import compare
from src.generate_demo_data import generate


def test_comparison_and_tuning_use_development_split_only(tmp_path):
    csv_path = tmp_path / "synthetic.csv"
    output_path = tmp_path / "comparison.json"
    generate(csv_path, count_per_class=12)

    result = compare(str(csv_path), str(output_path))

    assert result["evaluation"] == "internal_development_split_only"
    assert result["not_real_world_validation"] is True
    assert result["not_frozen_final_test"] is True
    assert result["cv"] == "3-fold StratifiedKFold within training partition only"
    assert result["train_count"] == 36
    assert result["dev_count"] == 12
    assert "capstone_reference_word_lr" in result["models"]
    assert "word_tfidf_logreg" in result["models"]
    assert "word_tfidf_linear_svc" in result["models"]
    assert "best_params" in result["models"]["word_tfidf_logreg"]
    assert result["selection_rule"].startswith("Highest mean CV Macro-F1")
    assert result["selected_by_training_cv"] in result["models"]
    assert all(0 <= item["dev_macro_f1"] <= 1 for item in result["models"].values())
    assert output_path.exists()
