import pandas as pd
from src.eda import analyze


def test_eda_creates_reproducible_reports(tmp_path):
    data = tmp_path / "data.csv"
    pd.DataFrame({
        "text": ["Сколько стоит?", "Какая мощность?", "Когда доставите?", "Нужен ремонт."],
        "label": ["price_request", "technical_question", "delivery_request", "service_request"],
    }).to_csv(data, index=False)
    output = tmp_path / "eda"
    report = analyze(str(data), str(output))
    assert report["valid_rows"] == 4
    assert report["duplicate_text_rows"] == 0
    for filename in ["summary.json", "class_counts.csv", "class_distribution.png", "request_lengths.png"]:
        assert (output / filename).is_file()
