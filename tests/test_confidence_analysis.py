from src.evaluate_confidence import evaluate
from src.generate_demo_data import generate


def test_confidence_analysis_reports_threshold_coverage(tmp_path):
    csv_path = tmp_path / "synthetic.csv"
    output_path = tmp_path / "confidence.json"
    generate(csv_path, count_per_class=40)

    result = evaluate(str(csv_path), str(output_path))

    assert result["not_frozen_final_test"] is True
    assert result["frozen_model_changed"] is False
    for key in ("template_heldout_oof", "diagnostic_holdout_inspected", "stress_suite_inspected"):
        assert set(result[key]["thresholds"]) == {"0.50", "0.72", "0.80"}
        for item in result[key]["thresholds"].values():
            assert 0 <= item["coverage"] <= 1
    assert result["template_heldout_oof"]["n"] == 160 * 5
    assert output_path.exists()
