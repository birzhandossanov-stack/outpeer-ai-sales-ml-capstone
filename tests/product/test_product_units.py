"""Unit tests: config, rules v2, gate, redaction, explanation, model registry."""
import shutil
from pathlib import Path

import joblib
import pytest
from pydantic import ValidationError

from classifier_core.config import ROOT, GateSettings, load_config
from classifier_core.gate import decide
from classifier_core.ml_engine import MlEngine, MlResult
from classifier_core.model_registry import ModelNotReady, load_card, load_model, prediction_fingerprint
from classifier_core.redaction import redact
from classifier_core.rules_engine import RulesEngine, RulesResult
from classifier_core.schemas import ClassifyRequest

CARD = load_card(ROOT / "config" / "model_card_v1.json")
RULES = RulesEngine("v2", ROOT / "config" / "rules_v2.yaml")


# --- config -------------------------------------------------------------------------------
def test_default_config_loads():
    cfg = load_config(env={})
    assert cfg.gate.auto_enabled is False
    assert cfg.history.store_masked_text is False and cfg.history.allow_raw_text is False
    assert cfg.rules.version == "v3"


def test_env_overrides(tmp_path):
    cfg = load_config(env={"CLASSIFIER_MODEL_PATH": "x.joblib", "CLASSIFIER_DB_PATH": str(tmp_path / "h.db")})
    assert cfg.model.paths == ["x.joblib"] and cfg.history.db_path.endswith("h.db")


def test_unknown_config_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("model: {paths: [a], card: b}\nunexpected: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="unexpected"):
        load_config(path, env={})


def test_auto_mode_cannot_be_enabled():
    with pytest.raises(ValidationError):
        GateSettings(auto_enabled=True)


# --- rules v2 -----------------------------------------------------------------------------
@pytest.mark.parametrize("text, level", [
    ("Срочно нужен холодильник, закупка в течение недели", "HIGH"),
    ("Пока изучаем предложения, сроки закупки не определены", "LOW"),
    ("Просим направить стоимость оборудования", "MEDIUM"),
    ("Пока изучаем, но срочно нужна доставка", "HIGH"),
    ("Не срочно, пришлите прайс", "LOW"),
    ("Это не очень срочно, но нужна цена", "LOW"),
    ("Нужно  СРОЧНО,   ещё сегодня", "HIGH"),
    ("Нужна срочная помощь", "HIGH"),
    ("Ответ нужен в кратчайшие сроки", "HIGH"),
    ("Это не срочная закупка", "LOW"),
    ("Критическая ситуация на объекте", "CRITICAL"),
    ("Производство остановлено", "CRITICAL"),
    ("Остановка производства из-за поломки", "CRITICAL"),
    ("Линия встала", "CRITICAL"),
    ("Авария в лаборатории", "CRITICAL"),
    ("Оборудование простаивает", "CRITICAL"),
    ("Простите за беспокойство, нужна цена", "MEDIUM"),
    ("Простой вопрос по цене", "MEDIUM"),
    ("Закупка в следующем году", "LOW"),
])
def test_rules_v2_levels(text, level):
    assert RULES.assess(text).level == level


def test_rules_v2_keeps_every_v1_level_on_v1_tests():
    v1 = RulesEngine("v1")
    for text in ["Срочно нужен холодильник, закупка в течение недели",
                 "Пока изучаем предложения, сроки закупки не определены",
                 "Просим направить стоимость оборудования", "Пока изучаем, но срочно нужна доставка",
                 "Не срочно, пришлите прайс", "Это не очень срочно, но нужна цена", "Нужно  СРОЧНО,   ещё сегодня"]:
        assert RULES.assess(text).level == v1.assess(text).level


def test_rules_flags():
    assert RULES.assess("Пока изучаем, но срочно").conflict
    assert RULES.assess("Производство остановлено").manager_required
    assert RULES.assess("Направляем претензию").manager_required
    assert RULES.assess("Хотим обсудить сотрудничество").out_of_scope_signal
    assert not RULES.assess("Нужна рекламация по браку").out_of_scope_signal  # рекламация is a claim, not advertising
    assert RULES.assess("Нужна рекламация по браку").manager_required


def test_rules_v1_baseline_is_src_priority():
    from src.priority import assess_priority

    result = RulesEngine("v1").assess("Нужно сегодня")
    assert result.label == assess_priority("Нужно сегодня")[0] and result.version == "v1"


def test_duplicate_rule_ids_rejected(tmp_path):
    path = tmp_path / "r.yaml"
    path.write_text("groups:\n  urgent:\n    rules:\n      - {id: a, pattern: x}\n      - {id: a, pattern: y}\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        RulesEngine("v2", path)


# --- gate -----------------------------------------------------------------------------------
def ml(p1=0.45, p2=0.2, known=5, top1="price_request", top2="delivery_request"):
    return MlResult(probs={}, top1=top1, top2=top2, p1=p1, p2=p2, margin=p1 - p2, known_tokens=known, top_features=[])


def rules(level="MEDIUM", oos=False, mgr=False, conflict=False):
    return RulesResult(level=level, label="", version="v2", out_of_scope_signal=oos, manager_required=mgr,
                       conflict=conflict)


G = GateSettings()


@pytest.mark.parametrize("m, r, status, category", [
    (ml(known=0, p1=0.284, p2=0.245), rules(), "UNKNOWN", None),
    (ml(p1=0.29, p2=0.25), rules(), "UNKNOWN", None),
    (ml(p1=0.60, p2=0.10), rules(oos=True), "UNKNOWN", None),
    (ml(p1=0.30, p2=0.25), rules(), "NEEDS_REVIEW", "price_request"),
    (ml(p1=0.39, p2=0.10), rules(), "NEEDS_REVIEW", "price_request"),
    (ml(p1=0.45, p2=0.40), rules(), "NEEDS_REVIEW", "price_request"),
    (ml(p1=0.40, p2=0.30), rules(), "SUGGESTED", "price_request"),
    (ml(p1=0.66, p2=0.10), rules(), "SUGGESTED", "price_request"),
    (ml(p1=0.66, p2=0.10), rules(level="CRITICAL", mgr=True), "NEEDS_REVIEW", "price_request"),
    (ml(p1=0.66, p2=0.10), rules(mgr=True), "NEEDS_REVIEW", "price_request"),
    (ml(p1=0.66, p2=0.10), rules(conflict=True), "NEEDS_REVIEW", "price_request"),
    (ml(known=0, p1=0.284, p2=0.245), rules(level="CRITICAL", mgr=True), "UNKNOWN", None),
])
def test_gate_table(m, r, status, category):
    decision = decide(m, r, G)
    assert (decision.status, decision.category) == (status, category)
    assert decision.review_required is True


def test_gate_never_automatic_on_grid():
    for p1 in [i / 20 for i in range(5, 21)]:
        for p2 in [0.0, 0.1, 0.2, 0.3]:
            for known in [0, 1, 5]:
                for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
                    if p2 > p1:
                        continue
                    decision = decide(ml(p1=p1, p2=p2, known=known), rules(level=level), G)
                    assert decision.status in {"UNKNOWN", "NEEDS_REVIEW", "SUGGESTED"}
                    assert decision.review_required


def test_second_category_shown_only_when_close():
    assert decide(ml(p1=0.40, p2=0.36), rules(), G).show_second
    assert not decide(ml(p1=0.60, p2=0.10), rules(), G).show_second


# --- redaction ------------------------------------------------------------------------------
@pytest.mark.parametrize("text, mask", [
    ("звоните +7 701 123 45 67", "[PHONE]"), ("тел. 8(727)1234567", "[PHONE]"), ("+7-701-123-45-67", "[PHONE]"),
    ("почта test.user@example.com", "[EMAIL]"), ("БИН 123456789012", "[ID12]"),
    ("карта 4111 1111 1111 1111", "[CARD]"),
])
def test_redaction_masks(text, mask):
    masked, counts = redact(text)
    assert mask in masked and counts[mask] == 1


@pytest.mark.parametrize("text", ["Нужно 20 штук", "Артикул 1234567890", "Заказ 2026-12-01", "Модель X-300"])
def test_redaction_keeps_ordinary_numbers(text):
    assert redact(text)[0] == text


# --- request validation ---------------------------------------------------------------------
@pytest.mark.parametrize("payload", [
    {"text": ""}, {"text": "   "}, {"text": "!!! ???"}, {"text": "x" * 2001},
    {"text": "ok", "channel": "fax"}, {"text": "ok", "external_id": "id with spaces"},
    {"text": "ok", "unexpected": 1},
])
def test_invalid_requests(payload):
    with pytest.raises(ValidationError):
        ClassifyRequest(**payload)


def test_request_text_is_stripped():
    assert ClassifyRequest(text="  цена  ").text == "цена"


# --- model registry and ML engine ------------------------------------------------------------
def test_fingerprint_matches_model_card(demo_model_path):
    model = joblib.load(demo_model_path)
    assert prediction_fingerprint(model) == CARD["prediction_fingerprint"]


def test_load_model_prefers_first_valid_path(demo_model_path, tmp_path):
    model, info = load_model([tmp_path / "missing.joblib", demo_model_path], CARD)
    assert info.fingerprint_ok and info.model_id == "outpeer-capstone-classifier-v1"


def test_wrong_model_is_rejected(tmp_path):
    from sklearn.dummy import DummyClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline

    texts = ["цена", "доставка", "ремонт", "характеристики"] * 2
    labels = ["price_request", "delivery_request", "service_request", "technical_question"] * 2
    fake = make_pipeline(TfidfVectorizer(), DummyClassifier(strategy="uniform", random_state=0)).fit(texts, labels)
    path = tmp_path / "fake.joblib"
    joblib.dump(fake, path)
    with pytest.raises(ModelNotReady, match="не совпадают"):
        load_model([path], CARD)
    _, info = load_model([path], CARD, require_fingerprint=False)
    assert not info.fingerprint_ok and info.model_id == "unverified"


def test_missing_model_raises(tmp_path):
    with pytest.raises(ModelNotReady, match="не найден"):
        load_model([tmp_path / "none.joblib"], CARD)


def test_ml_engine_zero_vector_behaviour(demo_model_path):
    engine = MlEngine(joblib.load(demo_model_path))
    result = engine.predict("Привет")
    assert result.known_tokens == 0
    assert result.top1 == "technical_question"
    assert result.p1 == pytest.approx(0.2842, abs=5e-4)


def test_ml_engine_matches_pipeline(demo_model_path):
    from src.evaluate_stress import CASES

    model = joblib.load(demo_model_path)
    engine = MlEngine(model)
    for text, _ in CASES:
        assert engine.predict(text).top1 == str(model.predict([text])[0])


def test_explanation_lists_meaningful_words(demo_model_path):
    engine = MlEngine(joblib.load(demo_model_path))
    features = [name for name, _ in engine.predict("Прошу направить коммерческое предложение на поставку.").top_features]
    assert any("коммерческое" in name for name in features)
    assert all(any(len(tok) > 2 for tok in name.split()) for name in features)


def test_model_file_is_not_modified_by_service(service, demo_model_path):
    before = demo_model_path.read_bytes()
    service.classify(ClassifyRequest(text="Нужна цена"))
    assert demo_model_path.read_bytes() == before


def test_service_not_ready_without_model(tmp_path):
    from classifier_core.service import ClassifierService

    cfg = load_config(env={"CLASSIFIER_MODEL_PATH": str(tmp_path / "none.joblib"),
                           "CLASSIFIER_DB_PATH": str(tmp_path / "h.db")})
    svc = ClassifierService(cfg)
    assert not svc.ready and "не найден" in svc.not_ready_reason
    with pytest.raises(ModelNotReady):
        svc.classify(ClassifyRequest(text="цена"))
