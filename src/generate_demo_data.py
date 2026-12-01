"""Generate explicitly synthetic examples for an offline pipeline smoke test."""
import argparse
import csv
from pathlib import Path

TEMPLATES = {
    'price_request': [
        'Просим сообщить стоимость {item} для бюджета клиники {n}',
        'Нужна цена и коммерческое предложение на {item} для отдела {n}',
        'Уточните прайс на {item} для планирования закупки {n}',
    ],
    'technical_question': [
        'Уточните технические характеристики {item} и требования к монтажу {n}',
        'Подскажите параметры подключения и комплектацию {item} версия {n}',
        'Нужны габариты и техническое описание {item} для проекта {n}',
    ],
    'delivery_request': [
        'Когда возможна доставка {item} на объект {n}',
        'Уточните срок поставки {item} и условия отгрузки партия {n}',
        'Сообщите логистику и дату получения {item} заказ {n}',
    ],
    'service_request': [
        'Нужен сервис и обслуживание {item} по обращению {n}',
        'Требуется ремонт и диагностика {item} заявка {n}',
        'Запрос на гарантийную проверку {item} случай {n}',
    ],
}
EXTRA_TEMPLATES = {
    'price_request': [
        'Можно узнать цену на {item} для закупки {n}',
        'Рассчитайте бюджет приобретения {item}, запрос {n}',
        'Сколько стоит {item} с дополнительными принадлежностями, номер {n}',
        'Предоставьте коммерческий расчет для {item}, отдел {n}',
    ],
    'technical_question': [
        'Поддерживает ли {item} обмен данными с медицинской системой, проект {n}',
        'Укажите мощность электропитания для {item}, объект {n}',
        'Какие интерфейсы и протоколы предусмотрены для {item}, версия {n}',
        'Нас интересует совместимость {item} с существующим оборудованием, заявка {n}',
        'Перечислите поддерживаемые функции и характеристики {item}, номер {n}',
        'Из чего состоит базовая комплектация {item}, проект {n}',
    ],
    'delivery_request': [
        'Можно ли привезти {item} к указанной дате, заказ {n}',
        'Сообщите доступность {item} на складе и график доставки, номер {n}',
        'Как организовать перевозку {item} до филиала, заявка {n}',
        'Подтвердите, успеет ли {item} прибыть к сроку, объект {n}',
    ],
    'service_request': [
        'При эксплуатации {item} появилась ошибка, обращение {n}',
        'Как оформить выезд инженера для {item}, случай {n}',
        'Нужна гарантийная поддержка по {item}, заявка {n}',
        'После запуска {item} не работает корректно, номер {n}',
        'Требуется устранить неисправность {item}, обращение {n}',
    ],
}

ITEMS = ['медицинского холодильника', 'электрокардиографа', 'операционного стола', 'стерилизатора', 'медицинской кровати']


def generate(path: Path, count_per_class: int = 60):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['text', 'label'])
        for label, templates in TEMPLATES.items():
            templates = templates + EXTRA_TEMPLATES[label]
            for i in range(count_per_class):
                writer.writerow([templates[i % len(templates)].format(item=ITEMS[(i // len(templates)) % len(ITEMS)], n=i + 1), label])
    print(f'SYNTHETIC DEMO ONLY: {path} ({len(TEMPLATES) * count_per_class} rows)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data/demo_synthetic.csv')
    parser.add_argument('--count-per-class', type=int, default=60)
    args = parser.parse_args()
    if args.count_per_class < 8:
        parser.error('--count-per-class must be >= 8')
    generate(Path(args.output), args.count_per_class)
