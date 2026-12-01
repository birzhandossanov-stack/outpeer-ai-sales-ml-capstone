"""Typed product configuration: config/product.yaml + CLASSIFIER_* environment overrides."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "product.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSettings(_Strict):
    paths: list[str] = Field(min_length=1)
    card: str
    require_fingerprint: bool = True


class RulesSettings(_Strict):
    version: Literal["v1", "v2", "v3"] = "v3"
    file: str = "config/rules_v3.yaml"


class GateSettings(_Strict):
    version: Literal["v1"] = "v1"
    unknown_below: float = Field(0.30, ge=0, le=1)
    suggest_from: float = Field(0.40, ge=0, le=1)
    margin_low: float = Field(0.10, ge=0, le=1)
    auto_enabled: bool = False

    @model_validator(mode="after")
    def _order(self):
        if self.unknown_below > self.suggest_from:
            raise ValueError("gate.unknown_below must not exceed gate.suggest_from")
        if self.auto_enabled:
            raise ValueError("gate.auto_enabled is not supported in product v1 (decision D6)")
        return self


class HistorySettings(_Strict):
    db_path: str = "data/product/history.sqlite3"
    store_masked_text: bool = False
    allow_raw_text: bool = False
    retention_days: int = Field(30, ge=1, le=3650)


class LimitSettings(_Strict):
    max_text_chars: int = Field(2000, ge=1, le=20000)
    max_body_bytes: int = Field(16384, ge=1024, le=1_048_576)


class ApiSettings(_Strict):
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)


class ProductConfig(_Strict):
    model: ModelSettings
    rules: RulesSettings = RulesSettings()
    gate: GateSettings = GateSettings()
    history: HistorySettings = HistorySettings()
    limits: LimitSettings = LimitSettings()
    api: ApiSettings = ApiSettings()

    def resolve(self, value: str) -> Path:
        """Relative paths in the config are relative to the repository root."""
        path = Path(value)
        return path if path.is_absolute() else ROOT / path


def load_config(path: str | os.PathLike | None = None, env: dict | None = None) -> ProductConfig:
    env = os.environ if env is None else env
    path = Path(path or env.get("CLASSIFIER_CONFIG") or DEFAULT_CONFIG)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if env.get("CLASSIFIER_MODEL_PATH"):
        data.setdefault("model", {})["paths"] = [env["CLASSIFIER_MODEL_PATH"]]
    if env.get("CLASSIFIER_DB_PATH"):
        data.setdefault("history", {})["db_path"] = env["CLASSIFIER_DB_PATH"]
    return ProductConfig.model_validate(data)


def api_key(env: dict | None = None) -> str | None:
    env = os.environ if env is None else env
    value = env.get("CLASSIFIER_API_KEY", "").strip()
    return value or None
