"""Decision gate v1: turns model output + rules into a status for the manager.

Statuses: UNKNOWN (not determined), NEEDS_REVIEW, SUGGESTED. There is no automatic status
(decision D6); every result requires manager confirmation. Thresholds come from
reports/confidence_analysis.json (template-held-out OOF on training data only) and are
never tuned on the frozen final test, the real-world sample or the manual tests T1-T3.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import GateSettings
from .labels import SUGGESTED_ACTIONS
from .ml_engine import MlResult
from .rules_engine import RulesResult


@dataclass
class Decision:
    status: str
    category: str | None
    show_second: bool
    review_required: bool = True
    reasons: list[str] = field(default_factory=list)
    suggested_action: str = ""


def decide(ml: MlResult, rules: RulesResult, cfg: GateSettings) -> Decision:
    reasons: list[str] = []
    if ml.known_tokens == 0:
        reasons.append("no_known_words")
    if ml.p1 < cfg.unknown_below:
        reasons.append("confidence_below_unknown_threshold")
    if rules.out_of_scope_signal:
        reasons.append("out_of_scope_signal")

    if reasons:
        status, category = "UNKNOWN", None
    else:
        category = ml.top1
        if ml.p1 >= cfg.suggest_from and ml.margin >= cfg.margin_low:
            status = "SUGGESTED"
        else:
            status = "NEEDS_REVIEW"
            reasons.append("weak_or_close_scores")
        if status == "SUGGESTED" and (rules.level == "CRITICAL" or rules.manager_required or rules.conflict):
            status = "NEEDS_REVIEW"
    if rules.level == "CRITICAL":
        reasons.append("critical_priority")
    if rules.manager_required:
        reasons.append("manager_required_by_rules")
    if rules.conflict:
        reasons.append("conflicting_priority_signals")
    reasons.append("model_v1_not_validated_for_automation")

    action = SUGGESTED_ACTIONS[category]
    if rules.level == "CRITICAL":
        action = "Срочно: менеджер связывается с клиентом немедленно. " + action
    return Decision(
        status=status, category=category,
        show_second=category is not None and ml.margin < cfg.margin_low,
        review_required=True, reasons=reasons, suggested_action=action,
    )
