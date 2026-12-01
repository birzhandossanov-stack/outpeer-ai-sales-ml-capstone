"""Human-readable labels shared by API and UI."""
CATEGORY_LABELS = {
    "price_request": "Запрос цены",
    "technical_question": "Технический вопрос",
    "delivery_request": "Вопрос поставки",
    "service_request": "Сервисное обращение",
}
PRIORITY_LABELS = {"CRITICAL": "Критический", "HIGH": "Высокий", "MEDIUM": "Средний", "LOW": "Низкий"}
PRIORITY_ORDER = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
STATUS_LABELS = {
    "UNKNOWN": "Не определено",
    "NEEDS_REVIEW": "Требует проверки",
    "SUGGESTED": "Предложено (подтвердите)",
}
SUGGESTED_ACTIONS = {
    "price_request": "Менеджер проверяет категорию и готовит коммерческое предложение.",
    "technical_question": "Менеджер проверяет категорию и передаёт вопрос техническому специалисту.",
    "delivery_request": "Менеджер проверяет категорию и уточняет наличие и сроки поставки.",
    "service_request": "Менеджер проверяет категорию и передаёт обращение в сервис.",
    None: "Менеджер вручную определяет суть обращения и ответственного.",
}
DISCLAIMER = (
    "Модель обучена на синтетических данных и на реальных сообщениях не откалибрована. "
    "Результат — рекомендация; решение принимает менеджер."
)
