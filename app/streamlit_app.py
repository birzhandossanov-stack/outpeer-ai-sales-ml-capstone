"""Standalone offline demonstration. No production integrations."""
from pathlib import Path
import joblib
import streamlit as st
from src.priority import assess_priority

LABELS = {
    "price_request": "Запрос цены",
    "technical_question": "Технический вопрос",
    "delivery_request": "Вопрос поставки",
    "service_request": "Сервисное обращение",
}

st.title("AI Sales ML Capstone — классификация и приоритизация")
st.caption("Учебная демонстрация. Не подключена к TezPharm Production.")
st.warning("Модель обучена на синтетических примерах. Приоритет определяется правилами, а не ML.")
demo_model_path = Path("models/demo/classifier.joblib")
frozen_model_path = Path("models/classifier.joblib")
model_path = demo_model_path if demo_model_path.exists() else frozen_model_path
if not model_path.exists():
    st.info("Модель ещё не обучена. Запустите src/train.py с CSV-файлом.")
    st.stop()

model = joblib.load(model_path)  # Only load artifacts created locally by trusted code.
st.caption(f"Локальная модель: {model_path}")
text = st.text_area("Обезличенный текст запроса")
if st.button("Анализировать"):
    if not text.strip():
        st.info("Введите текст запроса.")
    else:
        prediction = str(model.predict([text])[0])
        st.write("**Тип запроса (ML):**", LABELS.get(prediction, prediction))
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba([text]).max())
            st.write("**Уверенность модели:**", f"{probability:.1%}")
            st.caption("Оценка модели, не гарантия правильности. На реальных запросах не откалибрована.")
        priority, reason = assess_priority(text)
        st.write("**Приоритет (правила):**", priority)
        st.caption(reason)
