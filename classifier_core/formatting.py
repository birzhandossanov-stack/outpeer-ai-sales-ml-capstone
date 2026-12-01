"""Russian number formatting and qualitative confidence labels for the UI."""


def percent(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}".replace(".", ",") + " %"


def confidence_level(value: float | None, unknown_below: float = 0.30, suggest_from: float = 0.40) -> str:
    """Words for the same bands the gate uses (reports/confidence_analysis.json OOF bins)."""
    if value is None:
        return "нет оценки"
    if value < unknown_below:
        return "очень низкая"
    if value < suggest_from:
        return "низкая"
    return "умеренная"
