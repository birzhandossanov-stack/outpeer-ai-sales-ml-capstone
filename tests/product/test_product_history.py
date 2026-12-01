"""History: no text by default (D5), review workflow, ordering, idempotency, retention."""
import sqlite3

import pytest

from classifier_core.history import AlreadyReviewed, NotFound
from classifier_core.schemas import ClassifyRequest, ReviewRequest


def _all_text_columns(db_path):
    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT * FROM classifications").fetchall()
    conn.close()
    return " ".join(str(v) for row in rows for v in row)


def test_no_text_stored_by_default(service, config, scenarios):
    for case in scenarios["pii"] + scenarios["mandatory"]:
        response = service.classify(ClassifyRequest(text=case["text"], store_text=True))
        record = service.get(response.request_id)
        assert record.text_masked is None and service.history.raw_text(response.request_id) is None
        assert record.text_len == len(case["text"]) and len(record.text_sha256) == 64
    dump = _all_text_columns(config.resolve(config.history.db_path))
    for case in scenarios["pii"]:
        for fragment in case["must_not_store"]:
            assert fragment not in dump
    assert "запорной арматуры" not in dump


def test_masked_text_option(service, scenarios):
    service.config.history.store_masked_text = True
    case = scenarios["pii"][1]
    record = service.get(service.classify(ClassifyRequest(text=case["text"])).request_id)
    assert "[EMAIL]" in record.text_masked and "[ID12]" in record.text_masked
    for fragment in case["must_not_store"]:
        assert fragment not in record.text_masked


def test_raw_text_needs_config_and_request(service):
    first = service.classify(ClassifyRequest(text="Нужна цена на монитор", store_text=True))
    assert service.history.raw_text(first.request_id) is None
    service.config.history.allow_raw_text = True
    second = service.classify(ClassifyRequest(text="Нужна цена на монитор", store_text=True))
    third = service.classify(ClassifyRequest(text="Нужна цена на монитор"))
    assert service.history.raw_text(second.request_id) == "Нужна цена на монитор"
    assert service.history.raw_text(third.request_id) is None


def test_review_workflow(service):
    response = service.classify(ClassifyRequest(text="Хотим обсудить сотрудничество"))
    assert response.decision.status == "UNKNOWN"
    record = service.review(response.request_id, ReviewRequest(action="correct", category="price_request",
                                                               reviewer="Анна", comment="КП"))
    assert record.final_category == "price_request" and record.review_action == "correct"
    assert record.category is None and record.model_category  # model result kept next to the final one
    with pytest.raises(AlreadyReviewed):
        service.review(response.request_id, ReviewRequest(action="confirm"))
    with pytest.raises(NotFound):
        service.review("missing", ReviewRequest(action="confirm"))


def test_reject_out_of_scope_and_correct_requires_value(service):
    response = service.classify(ClassifyRequest(text="Нужна цена на монитор"))
    with pytest.raises(ValueError):
        service.review(response.request_id, ReviewRequest(action="correct"))
    record = service.review(response.request_id, ReviewRequest(action="reject_out_of_scope"))
    assert record.final_category is None


def test_queue_order_unreviewed_then_priority(service):
    low = service.classify(ClassifyRequest(text="Не срочно, пришлите прайс"))
    crit = service.classify(ClassifyRequest(text="Производство остановлено, нужна помощь"))
    service.classify(ClassifyRequest(text="Нужна цена сегодня"))
    order = [r.priority for r in service.list()]
    assert order == ["CRITICAL", "HIGH", "LOW"]
    service.review(crit.request_id, ReviewRequest(action="confirm"))
    assert service.list()[-1].request_id == crit.request_id
    assert {r.request_id for r in service.list(status="NEEDS_REVIEW")} >= {low.request_id}


def test_idempotent_external_id(service):
    a = service.classify(ClassifyRequest(text="Нужна цена", external_id="crm-1"))
    b = service.classify(ClassifyRequest(text="Нужна цена", external_id="crm-1"))
    c = service.classify(ClassifyRequest(text="Нужна цена на другое", external_id="crm-1"))
    assert a.request_id == b.request_id != c.request_id
    assert len(service.list()) == 2


def test_purge_and_clear(service):
    service.classify(ClassifyRequest(text="Нужна цена"))
    assert service.history.purge(older_than_days=1) == 0
    assert service.history.clear() == 1
