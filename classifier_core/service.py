"""Orchestration: validate -> ML -> rules -> gate -> explanation -> history."""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone

from .config import ProductConfig
from .gate import decide
from .history import History
from .labels import CATEGORY_LABELS, DISCLAIMER, STATUS_LABELS
from .ml_engine import MlEngine
from .model_registry import ModelInfo, ModelNotReady, load_card, load_model
from .redaction import redact, text_sha256
from .rules_engine import RulesEngine
from .schemas import (
    Category, CategoryOption, ClassifyRequest, ClassifyResponse, DecisionOut, Explanation,
    FiredRuleOut, HistoryRecord, ModelInfoOut, ModelRef, Priority, ReviewRequest,
)

log = logging.getLogger("classifier")


class ClassifierService:
    def __init__(self, config: ProductConfig, history: History | None = None):
        self.config = config
        self.card = load_card(config.resolve(config.model.card))
        self.rules = RulesEngine(config.rules.version, config.resolve(config.rules.file))
        self.history = history or History(config.resolve(config.history.db_path))
        self.engine: MlEngine | None = None
        self.model_info: ModelInfo | None = None
        self.not_ready_reason: str | None = None
        try:
            model, self.model_info = load_model(
                [config.resolve(p) for p in config.model.paths], self.card, config.model.require_fingerprint
            )
            self.engine = MlEngine(model)
        except ModelNotReady as exc:
            self.not_ready_reason = str(exc)
            log.warning("model not ready: %s", exc)

    @property
    def ready(self) -> bool:
        return self.engine is not None

    def _option(self, code: str, probability: float) -> CategoryOption:
        return CategoryOption(code=code, label=CATEGORY_LABELS[code], confidence=round(probability, 6))

    def classify(self, request: ClassifyRequest) -> ClassifyResponse:
        if not self.ready:
            raise ModelNotReady(self.not_ready_reason or "model not loaded")
        if len(request.text) > self.config.limits.max_text_chars:
            raise ValueError(f"text longer than {self.config.limits.max_text_chars} characters")
        started = time.perf_counter()
        sha = text_sha256(request.text)
        previous = self.history.find_recent(request.external_id, sha) if request.external_id else None
        response, record = self._build(request, sha)
        if previous is not None:
            # Idempotent repeat (same external_id and text within 24 h): same id, nothing new stored.
            return response.model_copy(update={"request_id": previous["request_id"],
                                               "created_at": datetime.fromisoformat(previous["created_at"])})
        self.history.save(record)
        log.info("classified request_id=%s channel=%s len=%d status=%s priority=%s ms=%.1f",
                 response.request_id, request.channel, len(request.text), response.decision.status,
                 response.priority.level, (time.perf_counter() - started) * 1000)
        return response

    def _build(self, request: ClassifyRequest, sha: str):
        ml = self.engine.predict(request.text)
        rules = self.rules.assess(request.text)
        decision = decide(ml, rules, self.config.gate)

        if decision.category is None:
            explanation = "Категория не определена: " + ", ".join(_REASON_TEXT.get(r, r) for r in decision.reasons
                                                                    if r in _UNKNOWN_REASONS) + "."
        elif ml.top_features:
            explanation = "Категория предложена по словам: " + ", ".join(f"«{w}»" for w, _ in ml.top_features) + "."
        else:
            explanation = "Явных опорных слов нет."
        category = Category(
            code=decision.category,
            label=CATEGORY_LABELS[decision.category] if decision.category else STATUS_LABELS["UNKNOWN"],
            confidence=round(ml.p1, 6) if decision.category else None,
            second=self._option(ml.top2, ml.p2) if decision.show_second else None,
            margin=round(ml.margin, 6), known_tokens=ml.known_tokens,
            model_top1=self._option(ml.top1, ml.p1),
            probabilities={c: round(v, 6) for c, v in ml.probs.items()},
        )
        response = ClassifyResponse(
            request_id=str(uuid.uuid4()), created_at=datetime.now(timezone.utc), category=category,
            priority=Priority(level=rules.level, label=rules.label, reason=rules.reason,
                              rules_fired=[FiredRuleOut(id=r.id, group=r.group, match=r.match) for r in rules.rules_fired],
                              conflict=rules.conflict, manager_required=rules.manager_required),
            decision=DecisionOut(status=decision.status, label=STATUS_LABELS[decision.status],
                                 review_required=decision.review_required, reasons=decision.reasons,
                                 suggested_action=decision.suggested_action),
            explanation=Explanation(top_tokens=ml.top_features, text=explanation),
            model=ModelRef(model_id=self.model_info.model_id, sklearn=self.model_info.sklearn_version, data="synthetic"),
            rules_version=rules.version, gate_version=self.config.gate.version, disclaimer=DISCLAIMER,
        )
        hist = self.config.history
        record = {
            "request_id": response.request_id, "created_at": response.created_at.isoformat(),
            "channel": request.channel, "external_id": request.external_id,
            "text_sha256": sha, "text_len": len(request.text),
            "text_masked": redact(request.text)[0] if hist.store_masked_text else None,
            "text_raw": request.text if (request.store_text and hist.allow_raw_text) else None,
            "model_id": self.model_info.model_id, "model_category": ml.top1, "model_confidence": ml.p1,
            "second_category": ml.top2, "margin": ml.margin, "known_tokens": ml.known_tokens,
            "status": decision.status, "category": decision.category, "priority": rules.level,
            "rules_fired": [r.id for r in rules.rules_fired], "reasons": decision.reasons,
            "rules_version": rules.version, "gate_version": self.config.gate.version,
        }
        return response, record

    def review(self, request_id: str, review: ReviewRequest) -> HistoryRecord:
        current = self.history.get(request_id)
        if review.action == "confirm":
            category = current["category"] if review.category is None else review.category
        elif review.action == "reject_out_of_scope":
            category = None
        else:
            if review.category is None and review.priority is None:
                raise ValueError("correct requires category or priority")
            category = review.category or current["category"]
        priority = review.priority or current["priority"]
        record = self.history.review(request_id, review.action, category, priority, review.reviewer, review.comment)
        return HistoryRecord(**record)

    def get(self, request_id: str) -> HistoryRecord:
        return HistoryRecord(**self.history.get(request_id))

    def list(self, status: str | None = None, limit: int = 50, offset: int = 0) -> list[HistoryRecord]:
        return [HistoryRecord(**r) for r in self.history.list(status, limit, offset)]

    def info(self) -> ModelInfoOut:
        info = self.model_info
        return ModelInfoOut(
            model_id=info.model_id if info else "not_loaded", path=info.path if info else None,
            sha256=info.sha256 if info else None, fingerprint=info.fingerprint if info else None,
            fingerprint_ok=bool(info and info.fingerprint_ok), sklearn_version=info.sklearn_version if info else "",
            classes=info.classes if info else [], data="synthetic",
            rules_version=self.config.rules.version, gate_version=self.config.gate.version,
            limitations=self.card.get("limitations", []),
        )


_UNKNOWN_REASONS = {"no_known_words", "confidence_below_unknown_threshold", "out_of_scope_signal"}
_REASON_TEXT = {
    "no_known_words": "в тексте нет слов, известных модели",
    "confidence_below_unknown_threshold": "уверенность модели ниже порога «не определено»",
    "out_of_scope_signal": "обращение похоже на запрос вне четырёх категорий",
}
