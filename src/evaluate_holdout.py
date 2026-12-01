"""Fresh synthetic holdout: separate from demo generator and earlier stress suite.

Run: python -m src.evaluate_holdout
No training, no network, no production connections.
"""
import argparse
import json
from pathlib import Path

import joblib
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# Independently authored examples. Not real customer data.
CASES = [
    ("Сориентируйте по бюджету на два монитора пациента.", "price_request"),
    ("Во сколько обойдется оснащение кабинета спирометром?", "price_request"),
    ("Можно получить расчет с НДС на три инфузионных насоса?", "price_request"),
    ("Нужна стоимость комплекта для эндоскопии под ключ.", "price_request"),
    ("Предложите несколько ценовых вариантов дефибриллятора.", "price_request"),
    ("Какая сумма потребуется на закупку операционных светильников?", "price_request"),
    ("Пришлите ценовое предложение на лабораторную центрифугу.", "price_request"),
    ("Сколько нужно заложить денег на стоматологический компрессор?", "price_request"),
    ("Подойдет ли этот аппарат для работы от сети 220 вольт?", "technical_question"),
    ("Сколько каналов измерения поддерживает система?", "technical_question"),
    ("Есть ли экспорт результатов в формате DICOM?", "technical_question"),
    ("Можно ли подключить устройство к нашей ЛИС?", "technical_question"),
    ("Уточните допустимую влажность в помещении для установки.", "technical_question"),
    ("Какие расходные материалы совместимы с анализатором?", "technical_question"),
    ("Работает ли система с датчиком линейного типа?", "technical_question"),
    ("Требуется схема электроподключения и требования к вентиляции.", "technical_question"),
    ("Сможете доставить аппарат в Костанай к 20 числу?", "delivery_request"),
    ("Сколько дней занимает перевозка со склада производителя?", "delivery_request"),
    ("Когда можно забрать заказ самовывозом?", "delivery_request"),
    ("Просим подтвердить готовность к отгрузке до понедельника.", "delivery_request"),
    ("Есть ли оборудование на складе в Астане для быстрой отправки?", "delivery_request"),
    ("Какой транспорт используется для перевозки хрупкого прибора?", "delivery_request"),
    ("Сообщите дату прибытия груза и номер накладной.", "delivery_request"),
    ("Уточните условия доставки до районной больницы.", "delivery_request"),
    ("После установки монитор не включается, помогите устранить сбой.", "service_request"),
    ("Нужен инженер для диагностики неисправного насоса.", "service_request"),
    ("Подскажите порядок обращения по гарантии.", "service_request"),
    ("Прибор показывает код ошибки E04 при запуске.", "service_request"),
    ("Требуется профилактическая калибровка оборудования.", "service_request"),
    ("Можно оформить заявку на выезд сервисного специалиста?", "service_request"),
    ("Необходимо заменить поврежденный датчик по гарантии.", "service_request"),
    ("После обновления программного обеспечения аппарат зависает.", "service_request"),
]


def evaluate(model_path="models/classifier.joblib", output_path="models/holdout_metrics.json", overwrite=False):
    target = Path(output_path)
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"{target} already exists and may hold a recorded result. "
            "Write to a new --output path, or pass --overwrite deliberately."
        )
    model = joblib.load(model_path)  # Trusted local model only.
    texts, expected = zip(*CASES)
    predicted = [str(v) for v in model.predict(list(texts))]
    labels = sorted(set(expected) | set(predicted))
    errors = [
        {"case": i + 1, "text": text, "expected": truth, "predicted": guess}
        for i, (text, truth, guess) in enumerate(zip(texts, expected, predicted))
        if truth != guess
    ]
    result = {
        "evaluation_type": "fresh_handwritten_synthetic_holdout",
        "not_real_world_validation": True,
        "not_used_for_training": True,
        "case_count": len(CASES),
        "macro_f1": float(f1_score(expected, predicted, labels=labels, average="macro", zero_division=0)),
        "accuracy": sum(a == b for a, b in zip(expected, predicted)) / len(CASES),
        "error_count": len(errors),
        "labels": labels,
        "classification_report": classification_report(expected, predicted, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(expected, predicted, labels=labels).tolist(),
        "errors": errors,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Fresh synthetic holdout: {len(CASES)} cases")
    print(f"Macro-F1: {result['macro_f1']:.3f}; errors: {len(errors)}")
    print(f"Report: {target}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/classifier.joblib")
    parser.add_argument("--output", default="models/holdout_metrics.json")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing report")
    args = parser.parse_args()
    evaluate(args.model, args.output, overwrite=args.overwrite)
