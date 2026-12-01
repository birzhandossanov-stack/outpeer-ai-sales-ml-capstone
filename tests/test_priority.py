from src.priority import assess_priority

def test_urgent():
    assert assess_priority("Срочно нужен холодильник, закупка в течение недели")[0] == "Высокий"

def test_low():
    assert assess_priority("Пока изучаем предложения, сроки закупки не определены")[0] == "Низкий"

def test_normal():
    assert assess_priority("Просим направить стоимость оборудования")[0] == "Средний"

def test_urgent_overrides_low():
    assert assess_priority("Пока изучаем, но срочно нужна доставка")[0] == "Высокий"


def test_negated_urgency_is_not_high():
    assert assess_priority("Не срочно, пришлите прайс")[0] == "Низкий"
    assert assess_priority("Это не очень срочно, но нужна цена")[0] == "Низкий"


def test_urgency_with_extra_spaces_and_yo():
    assert assess_priority("Нужно  СРОЧНО,   ещё сегодня")[0] == "Высокий"
