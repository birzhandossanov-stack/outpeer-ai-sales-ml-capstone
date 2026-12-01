"""API contract tests (docs/FINAL_PRODUCT_ARCHITECTURE.md §7)."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from classifier_core.config import load_config
from classifier_core.service import ClassifierService

SNAPSHOT = Path(__file__).with_name("openapi_snapshot.json")


@pytest.fixture()
def client(service):
    with TestClient(create_app(service=service, use_env_key=False)) as c:
        yield c


@pytest.fixture()
def secured(service):
    with TestClient(create_app(service=service, key="s3cret")) as c:
        yield c


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready")
    assert ready.status_code == 200 and ready.json()["model_id"] == "outpeer-capstone-classifier-v1"


def test_classify_t2_contract(client, scenarios):
    t2 = scenarios["mandatory"][1]["text"]
    body = client.post("/v1/classify", json={"text": t2, "channel": "crm", "external_id": "lead-42"}).json()
    assert body["api_version"] == "1.0"
    assert body["decision"]["status"] == "UNKNOWN" and body["category"]["code"] is None
    assert body["category"]["model_top1"]["code"] == "technical_question"
    assert body["decision"]["review_required"] is True
    for key in ("model", "rules_version", "gate_version", "disclaimer", "explanation", "priority"):
        assert key in body
    assert body["model"]["model_id"] == "outpeer-capstone-classifier-v1" and body["model"]["data"] == "synthetic"


def test_classify_t3_priority(client, scenarios):
    body = client.post("/v1/classify", json={"text": scenarios["mandatory"][2]["text"]}).json()
    assert body["priority"]["level"] == "CRITICAL" and body["priority"]["manager_required"] is True
    assert {r["group"] for r in body["priority"]["rules_fired"]} >= {"critical", "urgent"}


@pytest.mark.parametrize("payload, status, code", [
    ({"text": ""}, 422, "validation_error"),
    ({"text": "   "}, 422, "validation_error"),
    ({"text": "x" * 3000}, 422, "validation_error"),
    ({"text": "цена", "channel": "fax"}, 422, "validation_error"),
    ({}, 422, "validation_error"),
])
def test_validation_errors(client, payload, status, code):
    response = client.post("/v1/classify", json=payload)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code and response.json()["error"]["request_id"]


def test_malformed_json_and_large_body(client):
    bad = client.post("/v1/classify", content=b"{not json", headers={"content-type": "application/json"})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "bad_request"
    big = client.post("/v1/classify", content=b"x" * 20000, headers={"content-type": "application/json"})
    assert big.status_code == 413 and big.json()["error"]["code"] == "payload_too_large"


def test_history_and_review_flow(client):
    created = client.post("/v1/classify", json={"text": "Нужна цена на монитор пациента"}).json()
    rid = created["request_id"]
    record = client.get(f"/v1/requests/{rid}").json()
    assert record["request_id"] == rid and "text_raw" not in record and record["text_masked"] is None
    assert client.get("/v1/requests", params={"limit": 10}).json()[0]["request_id"] == rid
    reviewed = client.post(f"/v1/requests/{rid}/review", json={"action": "confirm", "reviewer": "Анна"})
    assert reviewed.status_code == 200 and reviewed.json()["review_action"] == "confirm"
    again = client.post(f"/v1/requests/{rid}/review", json={"action": "confirm"})
    assert again.status_code == 409 and again.json()["error"]["code"] == "already_reviewed"
    assert client.get("/v1/requests/nope").status_code == 404
    assert client.post("/v1/requests/nope/review", json={"action": "confirm"}).status_code == 404
    assert client.get("/v1/requests", params={"limit": 500}).status_code == 422


def test_model_endpoint(client):
    info = client.get("/v1/model").json()
    assert info["fingerprint_ok"] is True and info["classes"] == [
        "delivery_request", "price_request", "service_request", "technical_question"]
    assert info["limitations"]


def test_api_key(secured):
    assert secured.get("/health").status_code == 200
    denied = secured.post("/v1/classify", json={"text": "цена"})
    assert denied.status_code == 401 and denied.json()["error"]["code"] == "unauthorized"
    assert secured.post("/v1/classify", json={"text": "цена"}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert secured.post("/v1/classify", json={"text": "цена"}, headers={"X-API-Key": "s3cret"}).status_code == 200


def test_not_ready_returns_503(tmp_path):
    cfg = load_config(env={"CLASSIFIER_MODEL_PATH": str(tmp_path / "none.joblib"),
                           "CLASSIFIER_DB_PATH": str(tmp_path / "h.db")})
    with TestClient(create_app(service=ClassifierService(cfg), use_env_key=False)) as c:
        assert c.get("/ready").status_code == 503
        response = c.post("/v1/classify", json={"text": "цена"})
        assert response.status_code == 503 and response.json()["error"]["code"] == "model_not_ready"


def test_openapi_contract_snapshot(client):
    """Breaking the public contract must be a deliberate change: regenerate the snapshot on purpose."""
    schema = client.get("/openapi.json").json()
    paths = {path: sorted(ops) for path, ops in schema["paths"].items()}
    components = {name: sorted(spec.get("properties", {})) for name, spec in schema["components"]["schemas"].items()
                  if name in {"ClassifyRequest", "ClassifyResponse", "Category", "Priority", "DecisionOut",
                              "ReviewRequest", "HistoryRecord", "ModelInfoOut"}}
    current = {"paths": paths, "components": components}
    if not SNAPSHOT.exists():
        SNAPSHOT.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    assert current == json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def test_cli_refuses_public_bind_without_key(monkeypatch):
    from api.__main__ import main

    monkeypatch.delenv("CLASSIFIER_API_KEY", raising=False)
    assert main(["--host", "0.0.0.0"]) == 2
