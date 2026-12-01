"""One-time, frozen synthetic final evaluation for the Capstone.

Not real customer data. Do not edit these cases or retrain based on the results
and still describe this suite as untouched. The suite is authored after model v2
was trained, and must be run before any further model changes.
"""
import csv
import hashlib
import json
from pathlib import Path

import joblib
from sklearn.metrics import classification_report, confusion_matrix, f1_score

CASES = [
    ("Нужно оценить затраты на оснащение процедурной двумя инфузоматами.", "price_request"),
    ("Пришлите расчет с налогами для закупки трех аппаратов УЗИ.", "price_request"),
    ("Предложите экономичный вариант покупки монитора пациента.", "price_request"),
    ("Сколько будет стоить набор для стерилизационной?", "price_request"),
    ("Подготовьте финансовое предложение на эндоскопическую стойку.", "price_request"),
    ("В какую сумму обойдется оборудование для кабинета?", "price_request"),
    ("Есть ли скидка при покупке пяти анализаторов?", "price_request"),
    ("Нужна ориентировочная стоимость комплекта расходников.", "price_request"),
    ("Можете выставить счет на лабораторный термостат?", "price_request"),
    ("Хотим получить коммерческое предложение по дефибриллятору.", "price_request"),
    ("Допускается ли работа аппарата при напряжении 110 В?", "technical_question"),
    ("Можно ли интегрировать прибор с системой электронных медкарт?", "technical_question"),
    ("Подскажите разрешение изображения на выходе видеосистемы.", "technical_question"),
    ("Какие стандарты передачи данных поддерживает устройство?", "technical_question"),
    ("Совместим ли монитор с датчиками стороннего производителя?", "technical_question"),
    ("Сколько одновременно пациентов обслуживает станция?", "technical_question"),
    ("Нужна схема размещения и требования к вентиляционным зазорам.", "technical_question"),
    ("Какой уровень шума указан в характеристиках установки?", "technical_question"),
    ("Есть ли возможность выгружать данные в XML?", "technical_question"),
    ("Какова точность регулирования температуры у инкубатора?", "technical_question"),
    ("Отправите партию оборудования в Уральск на следующей неделе?", "delivery_request"),
    ("На какую дату планируется прибытие контейнера?", "delivery_request"),
    ("Можно забрать товар со склада собственным транспортом?", "delivery_request"),
    ("Сколько суток идет груз до областной больницы?", "delivery_request"),
    ("Товар уже передан курьерской службе?", "delivery_request"),
    ("Уточните сроки отгрузки после поступления предоплаты.", "delivery_request"),
    ("Есть ли остаток на складе для отправки сегодня?", "delivery_request"),
    ("Просим организовать доставку к дате открытия филиала.", "delivery_request"),
    ("Где можно отследить перемещение нашей поставки?", "delivery_request"),
    ("Нужна информация о транспортной упаковке при перевозке.", "delivery_request"),
    ("У аппарата перестала работать сенсорная панель.", "service_request"),
    ("К кому обращаться для гарантийной замены неисправного блока?", "service_request"),
    ("Просим направить техника для устранения сбоя.", "service_request"),
    ("После профилактики система выдает ошибку при запуске.", "service_request"),
    ("Как оформить заявку на диагностику оборудования?", "service_request"),
    ("Нужна внеплановая калибровка измерительного модуля.", "service_request"),
    ("Подскажите порядок сервисного обслуживания по договору.", "service_request"),
    ("Прибор выключается во время исследования, требуется ремонт.", "service_request"),
    ("Кто может заменить вышедший из строя кабель?", "service_request"),
    ("После обновления аппарат не распознает подключенные модули.", "service_request"),
]


def evaluate(model_path="models/classifier.joblib",
             training_path="data/training_v2_synthetic.csv",
             output_path="models/final_synthetic_metrics.json"):
    model_file = Path(model_path)
    training_file = Path(training_path)
    output_file = Path(output_path)
    if output_file.exists():
        raise FileExistsError(
            f"{output_file} already exists. Frozen final evaluation must not be rerun "
            "as a new independent test. Preserve the original report."
        )
    if not model_file.is_file() or not training_file.is_file():
        raise FileNotFoundError("Train model v2 and build its training CSV before final evaluation.")
    with training_file.open(encoding="utf-8", newline="") as handle:
        training_texts = {row["text"].strip().casefold() for row in csv.DictReader(handle)}
    from src.evaluate_holdout import CASES as inspected
    inspected_texts = {text.strip().casefold() for text, _ in inspected}
    final_texts = [text.strip().casefold() for text, _ in CASES]
    if len(final_texts) != len(set(final_texts)):
        raise ValueError("Final evaluation contains duplicate texts")
    if set(final_texts) & (training_texts | inspected_texts):
        raise ValueError("Final cases overlap with training or inspected holdout")
    model = joblib.load(model_file)  # Load only locally trained, trusted artifact.
    expected = [label for _, label in CASES]
    predicted = [str(v) for v in model.predict([text for text, _ in CASES])]
    labels = sorted(set(expected) | set(predicted))
    errors = [
        {"case": i, "text": text, "expected": label, "predicted": prediction}
        for i, ((text, label), prediction) in enumerate(zip(CASES, predicted), start=1)
        if label != prediction
    ]
    frozen_payload = json.dumps(CASES, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    result = {
        "evaluation_type": "frozen_synthetic_final_test",
        "not_real_world_validation": True,
        "case_count": len(CASES),
        "class_counts": {label: expected.count(label) for label in sorted(set(expected))},
        "dataset_sha256": hashlib.sha256(frozen_payload).hexdigest(),
        "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        "training_sha256": hashlib.sha256(training_file.read_bytes()).hexdigest(),
        "macro_f1": float(f1_score(expected, predicted, average="macro", zero_division=0)),
        "accuracy": sum(a == b for a, b in zip(expected, predicted)) / len(CASES),
        "error_count": len(errors),
        "classification_report": classification_report(
            expected, predicted, labels=labels, output_dict=True, zero_division=0
        ),
        "labels": labels,
        "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
        "errors": errors,
        "limitations": [
            "All test cases are synthetic and manually authored.",
            "No prospective evaluation on real client inquiries has been performed.",
            "Do not tune on these results and claim a fresh final test.",
        ],
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"Frozen synthetic final test: {len(CASES)} cases")
    print(f"Macro-F1: {result['macro_f1']:.3f}; errors: {len(errors)}")
    print(f"Dataset SHA-256: {result['dataset_sha256']}")
    print(f"Report: {output_file}")
    return result


if __name__ == "__main__":
    evaluate()
