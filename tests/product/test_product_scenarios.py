"""Mandatory regression: the author's manual tests T1-T3 + synthetic product scenarios.

These check product behaviour (rules, gate, contract). They are not model evaluation and are never
used to tune the model or the gate thresholds.
"""
from pathlib import Path

import pytest
import yaml

from classifier_core.rules_engine import RulesEngine
from classifier_core.schemas import ClassifyRequest

V1 = RulesEngine("v1")
_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "product_scenarios.yaml"
SYNTHETIC = yaml.safe_load(_FIXTURE.read_text(encoding="utf-8"))["synthetic"]


def _check(response, text, expect):
    if "status" in expect:
        assert response.decision.status == expect["status"]
    if "status_in" in expect:
        assert response.decision.status in expect["status_in"]
    if "category" in expect:
        assert response.category.code == expect["category"]
    if "second" in expect:
        assert response.category.second is not None and response.category.second.code == expect["second"]
    if "priority" in expect:
        assert response.priority.level == expect["priority"]
    if "priority_v1" in expect:
        assert V1.assess(text).level == expect["priority_v1"], "rules v1 baseline must stay unchanged"
    if expect.get("manager_required"):
        assert response.priority.manager_required
    if expect.get("conflict"):
        assert response.priority.conflict
    # Decision D6: never automatic.
    assert response.decision.review_required is True
    assert response.decision.status != "AUTO"


def test_mandatory_manual_tests_t1_t3(service, scenarios):
    for case in scenarios["mandatory"]:
        response = service.classify(ClassifyRequest(text=case["text"], channel="test"))
        _check(response, case["text"], case["expect"])
        # Raw model output pinned: any change of the frozen model becomes visible here.
        assert response.category.model_top1.code == case["raw_model"]["top1"], case["id"]
        assert response.category.model_top1.confidence == pytest.approx(case["raw_model"]["p1"], abs=5e-5), case["id"]


def test_t3_is_first_in_queue(service, scenarios):
    for case in scenarios["mandatory"]:
        service.classify(ClassifyRequest(text=case["text"], channel="test"))
    queue = service.list()
    assert queue[0].priority == "CRITICAL"


@pytest.mark.parametrize("case", SYNTHETIC, ids=[c["id"] for c in SYNTHETIC])
def test_synthetic_scenarios(service, case):
    response = service.classify(ClassifyRequest(text=case["text"], channel="test"))
    _check(response, case["text"], case["expect"])


def test_scenario_count(scenarios):
    assert len(scenarios["mandatory"]) == 3
    assert len(scenarios["synthetic"]) >= 25


RULES_V3 = yaml.safe_load(_FIXTURE.read_text(encoding="utf-8"))["rules_v3"]


@pytest.mark.parametrize("case", RULES_V3, ids=[c["id"] for c in RULES_V3])
def test_rules_v3_real_data_regressions(service, case):
    assert service.rules.version == "v3"
    response = service.classify(ClassifyRequest(text=case["text"], channel="test"))
    _check(response, case["text"], case["expect"])
