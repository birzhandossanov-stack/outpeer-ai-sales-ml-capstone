import math

import pytest

from src.confidence_gate import decide_route

MANAGER = "Передать менеджеру"


@pytest.mark.parametrize("value", [None, True, False, "0.9", math.nan, math.inf, -0.01, 1.01])
def test_invalid_confidence_goes_to_manager(value):
    assert decide_route(value) == MANAGER


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.0, MANAGER),
        (0.4999, MANAGER),
        (0.5, "Подтверждение менеджером"),
        (0.7999, "Подтверждение менеджером"),
        (0.8, "Кандидат на автоматическую классификацию (после валидации)"),
        (1, "Кандидат на автоматическую классификацию (после валидации)"),
    ],
)
def test_threshold_boundaries(value, expected):
    assert decide_route(value) == expected
