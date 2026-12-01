"""Request/response contract shared by the API and the UI (docs/FINAL_PRODUCT_ARCHITECTURE.md §7)."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .text import has_letters_or_digits

API_VERSION = "1.0"
CategoryCode = Literal["price_request", "technical_question", "delivery_request", "service_request"]
Level = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
Status = Literal["UNKNOWN", "NEEDS_REVIEW", "SUGGESTED"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClassifyRequest(_Strict):
    text: str = Field(min_length=1, max_length=2000)
    external_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9._:-]+$")
    channel: Literal["ui", "api", "crm", "test"] = "api"
    store_text: bool = False

    @field_validator("text")
    @classmethod
    def _meaningful(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be empty")
        if not has_letters_or_digits(value):
            raise ValueError("text must contain letters or digits")
        return value


class CategoryOption(BaseModel):
    code: CategoryCode
    label: str
    confidence: float


class Category(BaseModel):
    code: CategoryCode | None
    label: str
    confidence: float | None
    second: CategoryOption | None
    margin: float
    known_tokens: int
    model_top1: CategoryOption
    probabilities: dict[str, float]


class FiredRuleOut(BaseModel):
    id: str
    group: str
    match: str


class Priority(BaseModel):
    level: Level
    label: str
    reason: str
    rules_fired: list[FiredRuleOut]
    conflict: bool
    manager_required: bool


class DecisionOut(BaseModel):
    status: Status
    label: str
    review_required: bool
    reasons: list[str]
    suggested_action: str


class Explanation(BaseModel):
    top_tokens: list[tuple[str, float]]
    text: str


class ModelRef(BaseModel):
    model_id: str
    sklearn: str
    data: str


class ClassifyResponse(BaseModel):
    request_id: str
    api_version: str = API_VERSION
    created_at: datetime
    category: Category
    priority: Priority
    decision: DecisionOut
    explanation: Explanation
    model: ModelRef
    rules_version: str
    gate_version: str
    disclaimer: str


class ReviewRequest(_Strict):
    action: Literal["confirm", "correct", "reject_out_of_scope"]
    category: CategoryCode | None = None
    priority: Level | None = None
    reviewer: str = Field(default="manager", min_length=1, max_length=64)
    comment: str | None = Field(default=None, max_length=500)


class HistoryRecord(BaseModel):
    request_id: str
    created_at: datetime
    channel: str
    external_id: str | None
    text_sha256: str
    text_len: int
    text_masked: str | None
    model_id: str
    model_category: str
    model_confidence: float
    second_category: str
    margin: float
    known_tokens: int
    status: Status
    category: str | None
    priority: Level
    rules_fired: list[str]
    reasons: list[str]
    rules_version: str
    gate_version: str
    review_action: str | None = None
    final_category: str | None = None
    final_priority: str | None = None
    reviewer: str | None = None
    reviewed_at: datetime | None = None
    review_comment: str | None = None


class ModelInfoOut(BaseModel):
    model_id: str
    path: str | None
    sha256: str | None
    fingerprint: str | None
    fingerprint_ok: bool
    sklearn_version: str
    classes: list[str]
    data: str
    rules_version: str
    gate_version: str
    limitations: list[str]


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: list | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
