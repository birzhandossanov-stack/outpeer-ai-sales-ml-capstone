from src.eda_hypotheses import analyze
from src.generate_demo_data import generate


def test_hypothesis_tests_use_training_data_only(tmp_path):
    csv_path = tmp_path / "synthetic.csv"
    output_path = tmp_path / "hypotheses.json"
    generate(csv_path, count_per_class=40)

    result = analyze(str(csv_path), str(output_path))

    assert result["evaluation"] == "eda_hypothesis_tests_on_training_data_only"
    assert result["not_real_world_validation"] is True
    for key in ("H1_char_length_equal_across_classes", "H2_word_length_equal_across_classes",
                "H3_digit_presence_independent_of_class"):
        assert 0 <= result[key]["p_value"] <= 1
        assert isinstance(result[key]["reject_h0_at_0_05"], bool)
    assert output_path.exists()
