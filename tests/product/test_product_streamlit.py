"""UI scenarios with Streamlit AppTest: T1-T3, empty input, review, history, model page."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py")


def run_text(text: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.text_area(key="text").input(text)
    at.button(key="analyze").click()
    at.run()
    assert not at.exception
    return at


def metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


def all_text(at: AppTest) -> str:
    parts = [e.value for e in at.markdown] + [e.value for e in at.info] + [e.value for e in at.warning]
    parts += [e.value for e in at.error] + [e.value for e in at.success] + [e.value for e in at.caption]
    return "\n".join(str(p) for p in parts)


def test_t1_t2_t3_in_ui(product_env, scenarios):
    t1, t2, t3 = (case["text"] for case in scenarios["mandatory"])
    at = run_text(t1)
    assert metric(at, "Категория (ML)") == "Запрос цены" and metric(at, "Приоритет (правила)") == "Высокий"
    assert "Вопрос поставки" in all_text(at)  # close alternative shown
    at = run_text(t2)
    assert metric(at, "Категория (ML)") == "Не определено" and metric(at, "Уверенность модели") == "—"
    assert "Не определено" in all_text(at)
    at = run_text(t3)
    assert metric(at, "Приоритет (правила)") == "Критический"
    assert "КРИТИЧЕСКИЙ ПРИОРИТЕТ" in all_text(at)


def test_empty_input(product_env):
    at = run_text("   ")
    assert "Введите текст обращения" in all_text(at)
    assert not at.metric


def test_review_and_history(product_env):
    at = run_text("Хотим обсудить сотрудничество")
    at.radio(key="review_action").set_value("correct")
    at.selectbox(key="review_category").set_value("price_request")
    at.button[-1].click()  # form submit
    at.run()
    assert not at.exception
    assert "Решение сохранено" in all_text(at)
    rows = at.dataframe[0].value
    assert len(rows) == 1 and rows.iloc[0]["Итог"] == "Запрос цены"


def test_model_page_shows_fingerprint_and_limits(product_env):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    text = all_text(at)
    assert "outpeer-capstone-classifier-v1" in text and "пройдена" in text
    assert "синтетическ" in text


def test_missing_model_message(monkeypatch, tmp_path):
    monkeypatch.setenv("CLASSIFIER_MODEL_PATH", str(tmp_path / "none.joblib"))
    monkeypatch.setenv("CLASSIFIER_DB_PATH", str(tmp_path / "h.db"))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception and "Модель не найдена" in all_text(at)
