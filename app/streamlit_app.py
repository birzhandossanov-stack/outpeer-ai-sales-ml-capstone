"""AI Sales Request Classifier — local demo UI on top of classifier_core.

Standalone offline demonstration. No production integrations. The UI never calls the model
directly: every result comes from classifier_core.service, the same code path as the API.
"""
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classifier_core.config import load_config  # noqa: E402
from classifier_core.history import AlreadyReviewed  # noqa: E402
from classifier_core.labels import CATEGORY_LABELS, PRIORITY_LABELS, STATUS_LABELS  # noqa: E402
from classifier_core.schemas import ClassifyRequest, ReviewRequest  # noqa: E402
from classifier_core.service import ClassifierService  # noqa: E402

EXAMPLES = {
    "— свой текст —": "",
    "Синтетический пример: цена": "Пришлите, пожалуйста, стоимость двух мониторов пациента с НДС.",
    "Синтетический пример: доставка": "Когда сможете отгрузить заказ и какой срок доставки до Караганды?",
    "Синтетический пример: технический вопрос": "Какие интерфейсы передачи данных поддерживает анализатор?",
    "Синтетический пример: сервис": "Аппарат выдаёт ошибку при включении, нужен сервисный инженер.",
    "Синтетический пример: вне темы": "Предлагаем вам свои услуги по продвижению сайта.",
    "Синтетический пример: критично": "Авария на линии, производство остановлено, нужна помощь сегодня.",
}
STATUS_BOX = {"UNKNOWN": st.warning, "NEEDS_REVIEW": st.info, "SUGGESTED": st.success}
ACTIONS = {"confirm": "Подтвердить", "correct": "Исправить", "reject_out_of_scope": "Вне темы / не наш запрос"}


@st.cache_resource
def get_service(env_key: tuple) -> ClassifierService:
    # env_key makes the cache follow configuration overrides (one service per configuration).
    return ClassifierService(load_config())


st.set_page_config(page_title="AI Sales Request Classifier", layout="wide")
st.title("AI Sales Request Classifier")
st.caption("Учебная демонстрация Capstone. Не подключена к TezPharm Production.")
st.warning("Модель обучена на синтетических примерах. Приоритет определяется правилами, а не ML. "
           "Каждый результат — рекомендация; решение принимает менеджер.")

service = get_service(tuple(os.environ.get(k, "") for k in ("CLASSIFIER_CONFIG", "CLASSIFIER_MODEL_PATH", "CLASSIFIER_DB_PATH")))
if not service.ready:
    st.info("Модель не найдена или не прошла проверку. Запустите scripts\\setup_windows.bat "
            "(или Run Demo.bat) и обновите страницу.")
    st.caption(service.not_ready_reason or "")
    st.stop()

tab_analyze, tab_queue, tab_about = st.tabs(["Анализ обращения", "Очередь и история", "О модели"])

with tab_analyze:
    choice = st.selectbox("Пример", list(EXAMPLES), key="example")
    if EXAMPLES[choice] and st.session_state.get("_example_applied") != choice:
        st.session_state["text"] = EXAMPLES[choice]
        st.session_state["_example_applied"] = choice
    text = st.text_area("Обезличенный текст обращения", key="text", height=140,
                        help="Не вводите персональные данные клиентов. Текст по умолчанию не сохраняется.")
    if st.button("Анализировать", key="analyze", type="primary"):
        try:
            st.session_state["result"] = service.classify(ClassifyRequest(text=text, channel="ui"))
            st.session_state.pop("review_done", None)
        except ValueError:
            st.session_state.pop("result", None)
            st.info("Введите текст обращения (буквы или цифры, до 2000 символов).")

    result = st.session_state.get("result")
    if result is not None:
        if result.priority.level == "CRITICAL":
            st.error("КРИТИЧЕСКИЙ ПРИОРИТЕТ: " + result.priority.reason)
        STATUS_BOX[result.decision.status](f"Статус: **{result.decision.label}**")
        col1, col2, col3 = st.columns(3)
        col1.metric("Категория (ML)", result.category.label)
        col2.metric("Приоритет (правила)", result.priority.label)
        col3.metric("Уверенность модели",
                    f"{result.category.confidence:.1%}" if result.category.confidence is not None else "—")
        st.caption("Уверенность — оценка модели, не вероятность правильности; на реальных обращениях не откалибрована.")
        if result.category.code is None:
            top = result.category.model_top1
            st.caption(f"Справочно: модель выбрала бы «{top.label}» ({top.confidence:.1%}).")
        if result.category.second is not None:
            st.write(f"Возможна и другая категория: **{result.category.second.label}** "
                     f"({result.category.second.confidence:.1%}).")
        st.markdown("**Почему так**")
        st.write(result.explanation.text)
        st.write("Приоритет: " + result.priority.reason)
        if result.priority.rules_fired:
            st.write("Сработавшие правила: " + ", ".join(f"«{r.match}»" for r in result.priority.rules_fired))
        st.markdown("**Действие менеджера**")
        st.write(result.decision.suggested_action)

        if st.session_state.get("review_done"):
            st.success(st.session_state["review_done"])
        else:
            with st.form("review"):
                action = st.radio("Решение", list(ACTIONS), format_func=ACTIONS.get, key="review_action",
                                  horizontal=True)
                codes = [None, *CATEGORY_LABELS]
                default = codes.index(result.category.code)
                category = st.selectbox("Итоговая категория", codes, index=default, key="review_category",
                                        format_func=lambda c: "— не определена —" if c is None else CATEGORY_LABELS[c])
                levels = list(PRIORITY_LABELS)
                priority = st.selectbox("Итоговый приоритет", levels, index=levels.index(result.priority.level),
                                        key="review_priority", format_func=PRIORITY_LABELS.get)
                reviewer = st.text_input("Проверяющий", value="manager", key="reviewer")
                comment = st.text_input("Комментарий (необязательно)", key="review_comment")
                if st.form_submit_button("Сохранить решение"):
                    try:
                        record = service.review(result.request_id, ReviewRequest(
                            action=action, category=category if action == "correct" else None,
                            priority=priority, reviewer=reviewer or "manager", comment=comment or None))
                        final = CATEGORY_LABELS.get(record.final_category, "не определена")
                        st.session_state["review_done"] = (
                            f"Решение сохранено: {ACTIONS[action]}; категория — {final}, "
                            f"приоритет — {PRIORITY_LABELS[record.final_priority]}.")
                        st.rerun()
                    except AlreadyReviewed:
                        st.session_state["review_done"] = "Решение по этому обращению уже сохранено."
                        st.rerun()
                    except ValueError as exc:
                        st.info(str(exc))

with tab_queue:
    status = st.selectbox("Статус", [None, *STATUS_LABELS], key="queue_status",
                          format_func=lambda s: "Все" if s is None else STATUS_LABELS[s])
    records = service.list(status=status, limit=50)
    st.caption("Сначала непроверенные, затем по приоритету. Тексты обращений не хранятся.")
    if not records:
        st.write("История пуста.")
    else:
        st.dataframe([{
            "Время (UTC)": r.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            "Статус": STATUS_LABELS[r.status],
            "Категория": CATEGORY_LABELS.get(r.category, "не определена"),
            "Приоритет": PRIORITY_LABELS[r.priority],
            "Уверенность": round(r.model_confidence, 3),
            "Проверено": ACTIONS.get(r.review_action, "нет"),
            "Итог": CATEGORY_LABELS.get(r.final_category, "—") if r.review_action else "—",
            "ID": r.request_id[:8],
        } for r in records], hide_index=True)

with tab_about:
    info = service.info()
    st.write(f"**Модель:** `{info.model_id}` · проверка по предсказаниям: "
             f"{'пройдена' if info.fingerprint_ok else 'НЕ пройдена'}")
    st.write(f"**Файл:** `{info.path}` · scikit-learn {info.sklearn_version}")
    st.write(f"**Правила:** {info.rules_version} · **Слой решений:** {info.gate_version}")
    st.markdown("**Ограничения**")
    for item in info.limitations:
        st.write("• " + item)
    st.caption("Опубликованные метрики Capstone: README.md и reports/EVALUATION_PROTOCOL.md (не изменялись).")
