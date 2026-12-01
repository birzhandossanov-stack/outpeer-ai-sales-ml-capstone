import joblib

from src.build_training_v2 import build
from src.train import train


def test_demo_training_reproduces_defense_example(tmp_path):
    csv_path = tmp_path / "demo_training_v2.csv"
    model_dir = tmp_path / "models" / "demo"
    build(output=str(csv_path), base="data/demo_synthetic.csv")

    metrics = train(str(csv_path), str(model_dir), demo=True)
    model = joblib.load(model_dir / "classifier.joblib")

    message = "Нужен медицинский холодильник 400 л. Сообщите стоимость и срок поставки в Алматы"
    prediction = model.predict([message])[0]
    probabilities = dict(zip(model.classes_, model.predict_proba([message])[0]))

    assert prediction == "delivery_request"
    assert abs(float(probabilities["delivery_request"]) - 0.473771) < 0.02
    assert abs(metrics["models"]["logreg"]["macro_f1"] - 0.892) < 0.01
    assert abs(metrics["models"]["dummy"]["macro_f1"] - 0.102) < 0.01
