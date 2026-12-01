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


def all_text(at: AppTest) -> str:
    parts = [e.value for e in at.markdown] + [e.value for e in at.info] + [e.value for e in at.warning]
    parts += [e.value for e in at.error] + [e.value for e in at.success] + [e.value for e in at.caption]
    return "\n".join(str(p) for p in parts)


def test_t1_t2_t3_in_ui(product_env, scenarios):
    t1, t2, t3 = (case["text"] for case in scenarios["mandatory"])
    text = all_text(run_text(t1))
    assert "Запрос цены" in text and "Приоритет: Высокий" in text and "Требует проверки" in text
    assert "39,5 %" in text  # same number the author saw in the Capstone UI
    assert "Возможно также: Вопрос поставки" in text
    text = all_text(run_text(t2))
    assert "Не определено" in text and "Справочно, модель: Технический вопрос" in text and "44,9 %" in text
    text = all_text(run_text(t3))
    assert "Критический приоритет" in text and "Нужен менеджер" in text
    assert "35,2 %" in text  # rounded once, as in the Capstone UI (not 35,1)


def test_empty_input(product_env):
    at = run_text("   ")
    assert "Введите текст обращения" in all_text(at)
    assert "Почему такой результат" not in all_text(at)


def test_review_and_history(product_env):
    at = run_text("Хотим обсудить сотрудничество")
    rid = at.session_state["result"].request_id
    assert at.selectbox(key=f"review_category_{rid}").value is None  # form starts from this result, not a stale one
    at.radio(key=f"review_action_{rid}").set_value("correct")
    at.selectbox(key=f"review_category_{rid}").set_value("price_request")
    at.button[-1].click()  # form submit
    at.run()
    assert not at.exception
    assert "Решение сохранено" in all_text(at)
    rows = at.dataframe[0].value
    assert len(rows) == 1 and rows.iloc[0]["Итог"] == "Запрос цены"


def test_review_form_is_fresh_for_each_result(product_env):
    at = run_text("Нужна цена на монитор пациента сегодня")
    first = at.session_state["result"].request_id
    at.text_area(key="text").input("Хотим обсудить сотрудничество")
    at.button(key="analyze").click()
    at.run()
    rid = at.session_state["result"].request_id
    assert rid != first
    assert at.selectbox(key=f"review_category_{rid}").value is None
    assert at.selectbox(key=f"review_priority_{rid}").value == "MEDIUM"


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


def test_example_selector_fills_text(product_env):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.selectbox(key="example").set_value("Пример: вне темы")
    at.run()
    assert at.text_area(key="text").value.startswith("Предлагаем вам свои услуги")
    at.button(key="analyze").click()
    at.run()
    assert "Не определено" in all_text(at)
