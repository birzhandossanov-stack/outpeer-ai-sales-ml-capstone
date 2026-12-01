"""Tests for the real-data pipeline (src/real_data). All texts here are synthetic; no client data in Git."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.real_data.anonymize import anonymize, build_name_set
from src.real_data.compare import ece, mcnemar, paired_boot
from src.real_data.experiments import LABELS5, candidates, normalize
from src.real_data.prepare import build_replicas, chat_key, dedup_key, noise_reason, prepare
from src.real_data.sample import draw, match_test_chats

ROOT = Path(__file__).resolve().parents[1]


# --- anonymisation ----------------------------------------------------------------------------
@pytest.mark.parametrize("text,mask", [
    ("Звоните +7 701 123 45 67", "[PHONE]"),
    ("пишите на buyer@example.com", "[EMAIL]"),
    ("БИН 123456789012", "[ID]"),
    ("счёт KZ12345678901234567890", "[IBAN]"),
    ("ТОО «Ромашка Мед» просит КП", "[ORG]"),
    ("доставка: ул. Абая 15", "[ADDRESS]"),
    ("сайт https://example.kz/page", "[URL]"),
])
def test_anonymize_masks_identifiers(text, mask):
    out, counts = anonymize(text)
    assert mask in out and counts


@pytest.mark.parametrize("text", ["Заявка принята", "а приблизительную цену подскажите", "прсят фискальный чек",
                                  "Нужен аппарат УЗИ", "Отгрузка в г.Алматы"])
def test_anonymize_keeps_ordinary_words(text):
    assert anonymize(text, {"алматы"})[0] == text


def test_anonymize_names_from_list_only_when_capitalised():
    names = build_name_set(["Айгерим Касымова", "клиника"])
    out, counts = anonymize("Айгерим, добрый день. касымова", names)
    assert out.startswith("[NAME]") and "касымова" in out and counts == {"[NAME]": 1}


# --- preparation ------------------------------------------------------------------------------
@pytest.mark.parametrize("text,reason", [("Здравствуйте!", "greeting_ack"), ("ок", "greeting_ack"), ("👍", "no_words"),
                                         ("Реабилитация остаток.xlsx", "file_name"),
                                         ("Привет, пишу с сайта tez-pharm.kz, хочу приобрести оборудование!",
                                          "site_template"), ("Сколько стоит?", "")])
def test_noise_reason(text, reason):
    assert noise_reason(text) == reason


def _msgs(rows):
    df = pd.DataFrame(rows, columns=["direction", "dt", "text"])
    df["dt"] = pd.to_datetime(df.dt)
    df["keep"] = True
    return df


def test_replica_breaks_on_outgoing_message_and_gap():
    g = _msgs([("IN", "2025-01-01 10:00", "a"), ("IN", "2025-01-01 10:03", "b"), ("OUT", "2025-01-01 10:04", "x"),
               ("IN", "2025-01-01 10:05", "c"), ("IN", "2025-01-01 10:20", "d")])
    assert [[r.text for r in rep] for rep in build_replicas(g)] == [["a", "b"], ["c"], ["d"]]


def test_dedup_key_ignores_digits_case_punctuation():
    assert dedup_key("Цена 100 тг? [NAME]") == dedup_key("цена, 250 ТГ [name]") == "цена 000 тг name"


def test_chat_key_is_salted_and_stable():
    assert chat_key("42", "s1") == chat_key("42", "s1") != chat_key("42", "s2")


def test_prepare_on_synthetic_export(tmp_path):
    raw = pd.DataFrame([
        (1, "10", "c10", "s.whatsapp.net", "x", "IN", "2025-03-01 10:00:00", "Здравствуйте"),
        (2, "10", "c10", "s.whatsapp.net", "x", "IN", "2025-03-01 10:01:00", "Сколько стоит монитор? +7 701 123 45 67"),
        (3, "10", "c10", "s.whatsapp.net", "x", "OUT", "2025-03-01 10:05:00", "Добрый день"),
        (4, "11", "c11", "g.us", "group", "IN", "2025-03-01 11:00:00", "Сколько стоит?"),
        (5, "12", "c12", "s.whatsapp.net", "y", "IN", "2025-03-02 09:00:00", "Сколько стоит монитор? 8 777 000 11 22"),
    ], columns=["message_id", "chat_id", "contact_id", "server", "chat_name", "direction", "datetime", "text"])
    master = pd.DataFrame({"chat_id": ["10", "11", "12"], "server": ["s.whatsapp.net", "g.us", "s.whatsapp.net"],
                           "primary_domain_v2": ["CLIENT_OR_LEAD", "CLIENT_OR_LEAD", "PRODUCT_MEDICAL"],
                           "saved_name": ["", "", ""], "resolved_name": ["", "", ""], "self_name": ["", "", ""]})
    raw.to_csv(tmp_path / "raw.csv", index=False)
    master.to_csv(tmp_path / "master.csv", index=False)
    rep, man = prepare(tmp_path / "raw.csv", tmp_path / "master.csv", "salt")
    assert man["chats_selected"] == 2 and man["inbound_dropped_noise"] == {"greeting_ack": 1}
    assert len(rep) == 2 and rep.dup_across_chats.all()
    assert not rep.text_anon.str.contains("701|777").any()
    assert set(rep.chat_key) == {chat_key("10", "salt"), chat_key("12", "salt")}


# --- sampling keeps the test set independent ----------------------------------------------------
def test_sampling_excludes_test_chats_and_near_duplicates():
    r = pd.DataFrame({"chat_key": ["a", "a", "b", "c", "d"], "replica_id": list("12345"),
                      "text_anon": ["сколько стоит монитор", "привет", "сколько стоит монитор!", "нужен ремонт узи",
                                    "есть ли в наличии бумага"],
                      "dedup_key": ["k1", "k2", "k1b", "k3", "k4"]})
    test_chats, near, _ = match_test_chats(r, ["Сколько стоит монитор"])
    assert "a" in test_chats and near[2]
    s, _, _ = draw(r, test_chats, near, n=10)
    assert set(s.chat_key) == {"c", "d"}
    s2, _, _ = draw(r, test_chats, near, n=10)
    assert s.equals(s2)


# --- experiments --------------------------------------------------------------------------------
def test_normalize_unifies_mask_styles():
    assert normalize("<NAME> и [NAME]") == normalize("[name] И <name>".upper()) == "maskname и maskname"


def test_candidates_fit_and_predict_five_labels():
    texts = ["сколько стоит", "цена монитора", "есть в наличии?", "когда доставка", "характеристики прибора",
             "подходит ли датчик", "нужен ремонт", "сломался аппарат", "спасибо", "ок жду"] * 3
    labels = ["price_request"] * 2 + ["delivery_request"] * 2 + ["technical_question"] * 2 + \
             ["service_request"] * 2 + ["other"] * 2
    for name, model in candidates().items():
        model.fit(texts, labels * 3)
        assert set(model.predict(["сколько стоит прибор"])) <= set(LABELS5), name


# --- evaluation helpers -------------------------------------------------------------------------
def test_mcnemar_counts_discordant_pairs():
    r = mcnemar(["a", "a", "b", "b"], ["a", "b", "a", "b"], ["a", "a", "b", "a"])
    assert r["only_new_correct"] == 2 and r["only_old_correct"] == 1


def test_ece_zero_for_perfect_calibration():
    assert ece([1.0, 1.0, 0.5, 0.5], [1, 1, 1, 0]) == 0.0


def test_paired_bootstrap_identical_systems_zero():
    y = ["a", "b"] * 20
    r = paired_boot(y, y, y, ["a", "b"], n=50)
    assert r["mean_diff"] == 0.0


# --- committed aggregates: privacy and consistency ----------------------------------------------
REAL_REPORTS = sorted((ROOT / "reports" / "real_data").glob("*.json"))


@pytest.mark.parametrize("path", REAL_REPORTS, ids=[p.name for p in REAL_REPORTS])
def test_real_data_reports_hold_aggregates_only(path):
    def strings(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield str(k)
                yield from strings(v)
        elif isinstance(o, list):
            for v in o:
                yield from strings(v)
        elif isinstance(o, str):
            yield o
    for s in strings(json.loads(path.read_text(encoding="utf-8"))):
        assert len(s) <= 160, f"long free text in {path.name}: {s[:40]}"
        assert "@" not in s and "+7" not in s


def test_recorded_comparison_matches_report():
    data = json.loads((ROOT / "reports" / "real_data" / "baseline_vs_improved.json").read_text(encoding="utf-8"))
    comp = data["comparable_3class_valid_rows"]
    assert comp["A_frozen"]["macro_f1_3"] == pytest.approx(0.3244, abs=1e-4)  # = reports/real_world_validation.json
    frozen = json.loads((ROOT / "reports" / "real_world_validation.json").read_text(encoding="utf-8"))
    assert comp["A_frozen"]["macro_f1_3"] == pytest.approx(frozen["main_metric"]["macro_f1"], abs=1e-4)
    doc = (ROOT / "reports" / "BASELINE_VS_IMPROVED_COMPARISON.md").read_text(encoding="utf-8")
    for key in ("A_frozen", "B_frozen_gate", "C_real_v2"):
        value = f'{data["systems"][key]["macro_f1_4"]:.3f}'.replace(".", ",")
        assert value in doc, (key, value)
