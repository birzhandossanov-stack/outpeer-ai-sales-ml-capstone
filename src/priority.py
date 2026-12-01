"""Transparent demonstration rules, not an ML priority model."""
import re

URGENT = (r"(?<!не )(?<!не очень )\bсрочно\b", r"\bсегодня\b", r"\bзавтра\b", r"\bв течение (?:недели|[1-7] дней)\b", r"\bдо конца недели\b")
LOW = (r"\bне (?:очень )?срочно\b", r"\bпока изучаем\b", r"\bсроки? (?:закупки )?не определены\b", r"\bв следующем году\b", r"\bна перспективу\b")

def assess_priority(text: str) -> tuple[str, str]:
    """Heuristic priority and human-readable rationale; no inferred sales probability."""
    value = re.sub(r"\s+", " ", str(text).lower().replace("ё", "е"))
    if any(re.search(pattern, value) for pattern in URGENT):
        return "Высокий", "В запросе указан срочный срок; требуется проверка менеджером."
    if any(re.search(pattern, value) for pattern in LOW):
        return "Низкий", "Закупка предварительная или сроки не определены."
    return "Средний", "Явных признаков срочности или отложенной закупки не найдено."
