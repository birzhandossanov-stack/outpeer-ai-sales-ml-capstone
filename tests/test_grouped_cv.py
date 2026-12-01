from src.evaluate_grouped_cv import evaluate, template_key
from src.generate_demo_data import generate


def test_template_key_collapses_item_and_number_only():
    a = template_key("Когда возможна доставка стерилизатора на объект 22")
    b = template_key("Когда возможна доставка операционного стола на объект 57")
    c = template_key("Сколько времени занимает доставка до клиники?")
    assert a == b
    assert a != c


def test_template_heldout_cv_uses_training_data_only(tmp_path):
    csv_path = tmp_path / "synthetic.csv"
    output_path = tmp_path / "cv.json"
    generate(csv_path, count_per_class=40)

    result = evaluate(str(csv_path), str(output_path))

    assert result["not_frozen_final_test"] is True
    assert result["frozen_model_changed"] is False
    assert result["evaluation"] == "diagnostic_cross_validation_on_training_data_only"
    assert result["template_group_count"] < result["row_count"]
    for key in ("row_level_stratified_kfold", "template_heldout_stratified_group_kfold"):
        assert 0 <= result[key]["mean_macro_f1"] <= 1
        assert result[key]["fold_count"] == 20
    assert output_path.exists()
