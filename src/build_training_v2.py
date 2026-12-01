"""Create diverse, explicitly synthetic training data without using holdout cases.

Use: python -m src.build_training_v2 --output data/demo_training_v2_synthetic.csv
Then: python -m src.train data/demo_training_v2_synthetic.csv --output-dir models/demo --demo
"""
import argparse
import csv
from pathlib import Path

from src.generate_demo_data import generate

EXAMPLES = {
    "price_request": [
        "Подготовьте смету на оснащение кабинета функциональной диагностики.",
        "Какова итоговая сумма с учетом НДС?",
        "Есть ли бюджетная комплектация аппарата?",
        "Нужно ценовое предложение для финансового отдела.",
        "Сколько обойдутся три комплекта расходников?",
        "Можете рассчитать стоимость оборудования под ключ?",
        "Нужна ориентировочная сумма закупки.",
        "Какой прайс действует для клиник?",
        "Предложите варианты по разным ценовым категориям.",
        "Прошу выставить счет на покупку прибора.",
        "Хотим сравнить цены на две модели.",
        "Подскажите стоимость базового набора.",
    ],
    "technical_question": [
        "Система передает результаты по HL7?",
        "Какая точность измерений у анализатора?",
        "Возможно ли соединение с больничной информационной системой?",
        "Какие требования к электросети для установки прибора?",
        "Поддерживается ли подключение по Ethernet?",
        "Сколько измерительных каналов предусмотрено?",
        "Можно ли выгрузить исследования в PDF?",
        "Укажите рабочий диапазон температур устройства.",
        "С каким программным обеспечением совместим прибор?",
        "Какие размеры помещения необходимы для монтажа?",
        "Есть ли интерфейс для интеграции с лабораторной системой?",
        "Какова потребляемая мощность при работе?",
        "Какие датчики можно использовать с этим аппаратом?",
        "Предусмотрен ли разъем USB для передачи данных?",
        "Какая погрешность измерения указана в паспорте?",
        "Какой формат файлов поддерживает экспорт?",
    ],
    "delivery_request": [
        "Есть возможность отправить заказ в другой регион?",
        "Успеет ли груз прийти до открытия отделения?",
        "Сколько времени занимает доставка до клиники?",
        "Когда оборудование будет передано перевозчику?",
        "Можно организовать самовывоз со склада?",
        "Где сейчас находится отправленная партия?",
        "Нужна дата поступления товара в филиал.",
        "Как оформить транспортировку в районный центр?",
        "Подтвердите срок отгрузки после оплаты.",
        "Какая транспортная компания привозит приборы?",
        "Можно получить номер отслеживания груза?",
        "Есть ли товар в наличии для немедленной отправки?",
        "Поставку нужно осуществить до конца месяца.",
        "Сообщите условия получения товара на складе.",
    ],
    "service_request": [
        "При включении устройство выдает сообщение об ошибке.",
        "Нужно вызвать специалиста для ремонта аппарата.",
        "Как подать гарантийную претензию?",
        "После замены детали оборудование перестало запускаться.",
        "Требуется плановое техническое обслуживание.",
        "Кто проводит поверку и калибровку прибора?",
        "Устройство зависает после обновления прошивки.",
        "Нужно устранить неисправность блока питания.",
        "Прибор перестал корректно измерять показатели.",
        "Можно направить сервисного инженера на объект?",
        "Нужна диагностика неработающего оборудования.",
        "Прошу оформить гарантийный ремонт.",
    ],
}


FROZEN_TRAINING_PATH = Path(__file__).resolve().parents[1] / "data" / "training_v2_synthetic.csv"


def build(output="data/demo_training_v2_synthetic.csv", base="data/demo_synthetic.csv", overwrite=False):
    if Path(output).resolve() == FROZEN_TRAINING_PATH and FROZEN_TRAINING_PATH.exists() and not overwrite:
        raise FileExistsError(
            f"{FROZEN_TRAINING_PATH} is the frozen training set of the saved model. "
            "Write demo data to data/demo_training_v2_synthetic.csv, or pass --overwrite deliberately."
        )
    base_path = Path(base)
    if not base_path.exists():
        generate(base_path)
    rows = []
    with base_path.open(encoding="utf-8", newline="") as handle:
        rows.extend(csv.DictReader(handle))
    rows.extend({"text": text, "label": label} for label, texts in EXAMPLES.items() for text in texts)
    seen = set()
    unique = []
    for row in rows:
        key = row["text"].strip().casefold()
        if key not in seen:
            seen.add(key)
            unique.append(row)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(unique)
    print(f"SYNTHETIC TRAINING V2: {len(unique)} rows saved to {path}")
    return unique


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a separate synthetic demo dataset; do not overwrite frozen Capstone data.")
    parser.add_argument("--output", default="data/demo_training_v2_synthetic.csv")
    parser.add_argument("--base", default="data/demo_synthetic.csv")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing the frozen training CSV (not for normal use)")
    args = parser.parse_args()
    build(output=args.output, base=args.base, overwrite=args.overwrite)
