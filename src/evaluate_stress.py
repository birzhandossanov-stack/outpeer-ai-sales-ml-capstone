"""Evaluate the locally trained classifier on separate hand-written synthetic cases.

This is a diagnostic stress test, NOT real-world validation.
Run: python -m src.evaluate_stress
"""
import argparse
import json
from pathlib import Path

import joblib
from sklearn.metrics import classification_report, confusion_matrix, f1_score

CASES = [
    ("Сколько будет стоить аппарат УЗИ для частной клиники?", "price_request"),
    ("Подготовьте расчет стоимости кардиографа с аксессуарами.", "price_request"),
    ("Хотим сравнить коммерческие предложения на хирургические лампы.", "price_request"),
    ("Какова ориентировочная цена стерилизатора для бюджета?", "price_request"),
    ("Просим выслать прайс на медицинские кровати.", "price_request"),
    ("Укажите диапазон цен на диагностическое оборудование.", "price_request"),
    ("Какая электрическая мощность нужна для подключения томографа?", "technical_question"),
    ("Совместим ли аппарат с больничной информационной системой?", "technical_question"),
    ("Предоставьте размеры оборудования и требования к помещению.", "technical_question"),
    ("Какие датчики поддерживает ультразвуковая система?", "technical_question"),
    ("Есть ли возможность интеграции по HL7?", "technical_question"),
    ("Какая комплектация входит в стандартный набор?", "technical_question"),
    ("Успеете привезти холодильник до конца месяца?", "delivery_request"),
    ("Когда оборудование прибудет на склад в Алматы?", "delivery_request"),
    ("Нам нужна отгрузка до пятницы, подтвердите дату.", "delivery_request"),
    ("Как организуется перевозка операционного стола?", "delivery_request"),
    ("Можно ли получить заказ на следующей неделе?", "delivery_request"),
    ("Уточните наличие и время доставки по Казахстану.", "delivery_request"),
    ("После включения кардиограф выдает ошибку, нужна помощь.", "service_request"),
    ("Прибор перестал работать, оформите ремонт.", "service_request"),
    ("Необходимо провести плановое техническое обслуживание.", "service_request"),
    ("Как вызвать инженера для гарантийного случая?", "service_request"),
    ("Оборудование не проходит самотестирование, нужна диагностика.", "service_request"),
    ("Прошу организовать замену неисправного блока.", "service_request"),
]


def evaluate(model_path="models/classifier.joblib", output_path="models/stress_metrics.json", overwrite=False):
    target = Path(output_path)
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"{target} already exists and may hold a recorded result. "
            "Write to a new --output path, or pass --overwrite deliberately."
        )
    model = joblib.load(model_path)  # Load only locally generated, trusted artifacts.
    texts = [text for text, _ in CASES]
    expected = [label for _, label in CASES]
    predicted = [str(x) for x in model.predict(texts)]
    labels = sorted(set(expected) | set(predicted))
    result = {
        "evaluation_type": "hand_written_synthetic_stress_test",
        "not_real_world_validation": True,
        "case_count": len(CASES),
        "macro_f1": float(f1_score(expected, predicted, labels=labels, average="macro", zero_division=0)),
        "classification_report": classification_report(expected, predicted, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
        "labels": labels,
        "errors": [
            {"text": text, "expected": truth, "predicted": guess}
            for (text, truth), guess in zip(CASES, predicted)
            if truth != guess
        ],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Synthetic stress test: {len(CASES)} cases")
    print(f"Macro-F1: {result['macro_f1']:.3f}; errors: {len(result['errors'])}")
    print(f"Report: {target}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/classifier.joblib")
    parser.add_argument("--output", default="models/stress_metrics.json")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing report")
    args = parser.parse_args()
    evaluate(args.model, args.output, overwrite=args.overwrite)
