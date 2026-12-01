"""AI Sales Request Classifier — local demo UI on top of classifier_core.

Standalone offline demonstration. No production integrations. The UI never calls the model
directly: every result comes from classifier_core.service, the same code path as the API.
"""
import html
import os
import sys
from datetime import timezone
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classifier_core.config import load_config  # noqa: E402
from classifier_core.formatting import confidence_level, percent  # noqa: E402
from classifier_core.history import AlreadyReviewed  # noqa: E402
from classifier_core.labels import CATEGORY_LABELS, PRIORITY_LABELS, STATUS_LABELS  # noqa: E402
from classifier_core.schemas import ClassifyRequest, ReviewRequest  # noqa: E402
from classifier_core.service import ClassifierService  # noqa: E402

EXAMPLES = {
    "— свой текст —": "",
    "Пример: запрос цены": "Пришлите, пожалуйста, стоимость двух мониторов пациента с НДС.",
    "Пример: вопрос поставки": "Когда сможете отгрузить заказ и какой срок доставки до Караганды?",
    "Пример: технический вопрос": "Какие интерфейсы передачи данных поддерживает анализатор?",
    "Пример: сервисное обращение": "Аппарат выдаёт ошибку при включении, нужен сервисный инженер.",
    "Пример: вне темы": "Предлагаем вам свои услуги по продвижению сайта.",
    "Пример: критическая ситуация": "Авария на линии, производство остановлено, нужна помощь сегодня.",
}
ACTIONS = {"confirm": "Подтвердить", "correct": "Исправить", "reject_out_of_scope": "Вне темы"}
STATUS_STYLE = {"UNKNOWN": "unknown", "NEEDS_REVIEW": "review", "SUGGESTED": "suggested"}
PRIORITY_STYLE = {"CRITICAL": "critical", "HIGH": "high", "MEDIUM": "medium", "LOW": "low"}
ENV_KEYS = ("CLASSIFIER_CONFIG", "CLASSIFIER_MODEL_PATH", "CLASSIFIER_DB_PATH")

CSS = """
<style>
.block-container {max-width: 1080px; padding-top: 2.2rem;}
.app-sub {color:#5B6470; margin:-0.6rem 0 0.8rem 0; font-size:0.95rem;}
.badge {display:inline-block; padding:0.18rem 0.65rem; border-radius:999px; font-size:0.85rem;
        font-weight:600; margin-right:0.4rem; border:1px solid transparent;}
.badge.unknown {background:#FFF4E5; color:#8A4B00; border-color:#F3C98B;}
.badge.review {background:#E8F0FA; color:#1F4E79; border-color:#B7CCE6;}
.badge.suggested {background:#E7F5EC; color:#1E6B3A; border-color:#A9D8B8;}
.badge.critical {background:#FDE8E8; color:#A61B1B; border-color:#F2B1B1;}
.badge.high {background:#FFF0E0; color:#9A4A00; border-color:#F4C79A;}
.badge.medium {background:#F1F3F6; color:#3D4652; border-color:#D5DAE1;}
.badge.low {background:#F1F3F6; color:#5B6470; border-color:#D5DAE1;}
.card {border:1px solid #DDE2E8; border-radius:10px; padding:0.9rem 1.1rem; margin:0.4rem 0 0.9rem 0; min-height:118px;}
.card h4 {margin:0 0 0.3rem 0; font-size:0.8rem; color:#5B6470; text-transform:uppercase; letter-spacing:0.04em;}
.card .big {font-size:1.45rem; font-weight:650; color:#1B1F24; line-height:1.25;}
.card .note {font-size:0.85rem; color:#5B6470; margin-top:0.25rem;}
.alert-critical {background:#FDE8E8; border-left:5px solid #C62828; padding:0.7rem 1rem; border-radius:6px;
                 color:#7F1414; font-weight:600; margin:0.4rem 0 0.8rem 0;}
.bar {height:8px; background:#EEF1F5; border-radius:4px; overflow:hidden; margin:0.15rem 0 0.55rem 0;}
.bar > span {display:block; height:100%; background:#1F4E79;}
.muted {color:#5B6470; font-size:0.85rem;}
</style>
"""


@st.cache_resource
def get_service(env_key: tuple) -> ClassifierService:
    # env_key makes the cache follow configuration overrides (one service per configuration).
    return ClassifierService(load_config())


def badge(text: str, style: str) -> str:
    return f'<span class="badge {style}">{html.escape(text)}</span>'


def card(title: str, value: str, note: str = "") -> str:
    note_html = f'<div class="note">{html.escape(note)}</div>' if note else ""
    return (f'<div class="card"><h4>{html.escape(title)}</h4><div class="big">{html.escape(value)}</div>'
            f"{note_html}</div>")


def md_escape(text: str) -> str:
    """User text must not be interpreted as Markdown/HTML (links, images, formatting)."""
    return "".join("\\" + ch if ch in "\\`*_{}[]()<>#+-.!|~" else ch for ch in text)


def local_time(value) -> str:
    return value.replace(tzinfo=value.tzinfo or timezone.utc).astimezone().strftime("%d.%m.%Y %H:%M")


st.set_page_config(page_title="AI Sales Request Classifier", page_icon="📨", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.title("AI Sales Request Classifier")
st.markdown('<div class="app-sub">Категория и приоритет входящего B2B-обращения — подсказка менеджеру. '
            "Учебная демонстрация Capstone, не подключена к TezPharm Production.</div>", unsafe_allow_html=True)

service = get_service(tuple(os.environ.get(k, "") for k in ENV_KEYS))
if not service.ready:
    st.error("Модель не найдена или не прошла проверку. Запустите scripts\\setup_windows.bat "
             "(или Run Demo.bat) и обновите страницу.")
    st.caption(service.not_ready_reason or "")
    st.stop()

gate = service.config.gate
st.info("Модель обучена только на синтетических примерах и на реальных сообщениях не откалибрована. "
        "Приоритет определяют правила, а не ML. Каждый результат — рекомендация: решение принимает менеджер.")

tab_analyze, tab_queue, tab_about = st.tabs(["Анализ обращения", "Очередь и история", "О модели и ограничениях"])

with tab_analyze:
    choice = st.selectbox("Пример (синтетический)", list(EXAMPLES), key="example")
    if EXAMPLES[choice] and st.session_state.get("_example_applied") != choice:
        st.session_state["text"] = EXAMPLES[choice]
    st.session_state["_example_applied"] = choice
    text = st.text_area("Текст обращения", key="text", height=130,
                        placeholder="Вставьте обезличенный текст обращения клиента",
                        help="Не вводите персональные данные. Текст обращения по умолчанию не сохраняется.")
    if st.button("Анализировать", key="analyze", type="primary"):
        try:
            st.session_state["result"] = service.classify(ClassifyRequest(text=text, channel="ui"))
        except ValueError:
            st.session_state.pop("result", None)
            st.warning("Введите текст обращения: буквы или цифры, до 2000 символов.")

    result = st.session_state.get("result")
    if result is not None:
        cat, pri, dec = result.category, result.priority, result.decision
        if pri.level == "CRITICAL":
            st.markdown(f'<div class="alert-critical">Критический приоритет. {html.escape(pri.reason)}</div>',
                        unsafe_allow_html=True)
        badges = badge(dec.label, STATUS_STYLE[dec.status]) + badge(f"Приоритет: {pri.label}", PRIORITY_STYLE[pri.level])
        if pri.manager_required:
            badges += badge("Нужен менеджер", "critical" if pri.level == "CRITICAL" else "high")
        if pri.conflict:
            badges += badge("Противоречивые сроки", "high")
        st.markdown(badges, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        if cat.code is None:
            col1.markdown(card("Категория", "Не определено",
                               f"Справочно, модель: {cat.model_top1.label}"), unsafe_allow_html=True)
            shown_conf = cat.model_top1.confidence
        else:
            note = f"Возможно также: {cat.second.label} ({percent(cat.second.confidence)})" if cat.second else ""
            col1.markdown(card("Категория (ML)", cat.label, note), unsafe_allow_html=True)
            shown_conf = cat.confidence
        col2.markdown(card("Приоритет (правила)", pri.label), unsafe_allow_html=True)
        conf_note = ("справочно: категория не принята" if cat.code is None else
                     f"{confidence_level(shown_conf, gate.unknown_below, gate.suggest_from)}; не откалибрована")
        col3.markdown(card("Уверенность модели", percent(shown_conf), conf_note), unsafe_allow_html=True)

        left, right = st.columns([3, 2])
        with left:
            st.markdown("**Почему такой результат**")
            st.write(result.explanation.text)
            st.write("Приоритет: " + pri.reason)
            if pri.rules_fired:
                st.markdown("Сработавшие правила: " + ", ".join(f"«{md_escape(r.match)}»" for r in pri.rules_fired))
            st.markdown("**Рекомендуемое действие**")
            st.write(dec.suggested_action)
        with right:
            st.markdown("**Оценки модели по классам**")
            for code, label in CATEGORY_LABELS.items():
                value = cat.probabilities.get(code, 0.0)
                st.markdown(f'<div class="muted">{html.escape(label)} — {percent(value)}</div>'
                            f'<div class="bar"><span style="width:{value * 100:.1f}%"></span></div>',
                            unsafe_allow_html=True)
            st.caption(f"Пороги слоя решений: ниже {percent(gate.unknown_below, 0)} — «Не определено»; "
                       f"от {percent(gate.suggest_from, 0)} при отрыве от второго класса — «Предложено». "
                       "Автоматического режима нет.")

        st.divider()
        st.markdown("**Решение менеджера**")
        done_key = f"review_done_{result.request_id}"
        if st.session_state.get(done_key):
            st.success(st.session_state[done_key])
        else:
            rid = result.request_id
            with st.form(f"review_{rid}"):
                action = st.radio("Решение", list(ACTIONS), format_func=ACTIONS.get, key=f"review_action_{rid}",
                                  horizontal=True)
                codes = [None, *CATEGORY_LABELS]
                c1, c2 = st.columns(2)
                category = c1.selectbox("Итоговая категория (для «Исправить»)", codes, index=codes.index(cat.code),
                                        key=f"review_category_{rid}",
                                        format_func=lambda c: "— не определена —" if c is None else CATEGORY_LABELS[c])
                levels = list(PRIORITY_LABELS)
                priority = c2.selectbox("Итоговый приоритет", levels, index=levels.index(pri.level),
                                        key=f"review_priority_{rid}", format_func=PRIORITY_LABELS.get)
                c3, c4 = st.columns(2)
                reviewer = c3.text_input("Проверяющий", value="Менеджер", key=f"reviewer_{rid}", max_chars=64)
                comment = c4.text_input("Комментарий", key=f"review_comment_{rid}", max_chars=500)
                if st.form_submit_button("Сохранить решение", type="primary"):
                    try:
                        record = service.review(rid, ReviewRequest(
                            action=action, category=category if action == "correct" else None,
                            priority=priority, reviewer=reviewer.strip() or "Менеджер", comment=comment or None))
                        final = CATEGORY_LABELS.get(record.final_category, "не определена")
                        st.session_state[done_key] = (
                            f"Решение сохранено: {ACTIONS[action].lower()}; категория — {final}, "
                            f"приоритет — {PRIORITY_LABELS[record.final_priority].lower()}.")
                    except AlreadyReviewed:
                        st.session_state[done_key] = "Решение по этому обращению уже сохранено."
                    except ValueError:
                        st.session_state[done_key] = None
                        st.warning("Для «Исправить» выберите другую категорию или приоритет.")
                    if st.session_state.get(done_key):
                        st.rerun()

with tab_queue:
    status = st.selectbox("Статус", [None, *STATUS_LABELS], key="queue_status",
                          format_func=lambda s: "Все" if s is None else STATUS_LABELS[s])
    records = service.list(status=status, limit=50)
    st.caption("Сначала непроверенные, затем по приоритету. Тексты обращений не хранятся: только результат анализа.")
    if not records:
        st.write("История пуста.")
    else:
        st.dataframe([{
            "Время": local_time(r.created_at),
            "Статус": STATUS_LABELS[r.status],
            "Категория (ML)": CATEGORY_LABELS.get(r.category, "не определена"),
            "Приоритет": PRIORITY_LABELS[r.priority],
            "Уверенность": percent(r.model_confidence),
            "Проверено": ACTIONS.get(r.review_action, "нет"),
            "Итог": (CATEGORY_LABELS.get(r.final_category, "не определена") if r.review_action else "—"),
            "ID": r.request_id[:8],
        } for r in records], hide_index=True)

with tab_about:
    info = service.info()
    st.markdown(f"**Модель:** `{info.model_id}` — проверка по предсказаниям "
                f"{'пройдена' if info.fingerprint_ok else 'НЕ пройдена'}")
    st.markdown(f"**Файл:** `{info.path}` · scikit-learn {info.sklearn_version}")
    st.markdown(f"**Правила приоритета:** {info.rules_version} · **Слой решений:** {info.gate_version}")
    st.markdown("**Ограничения**")
    for item in info.limitations:
        st.markdown("- " + item)
    st.caption("Опубликованные метрики Capstone (README.md, reports/EVALUATION_PROTOCOL.md) не изменялись: "
               "frozen final 0,622 на синтетике; 0,324 на 200 реальных репликах (разметка ИИ, не проверена человеком).")
