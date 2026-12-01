"""Priority rules (business logic, not ML).

v1 = the Capstone baseline src/priority.py, kept unchanged and callable for comparison.
v2 = config/rules_v2.yaml: adds CRITICAL, word forms, manager-required and out-of-scope signals.
v3 = config/rules_v3.yaml: v2 corrected on real anonymised messages (reports/PRIORITY_RULES_EVALUATION.md):
     fewer false CRITICAL/HIGH hits, new equipment_failure group (HIGH + manager).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.priority import assess_priority as assess_priority_v1

from .labels import PRIORITY_LABELS
from .text import normalize

_V1_LEVELS = {"Высокий": "HIGH", "Средний": "MEDIUM", "Низкий": "LOW"}
_GROUPS = ("critical", "urgent", "equipment_failure", "deferred", "manager_required", "out_of_scope")


@dataclass
class FiredRule:
    id: str
    group: str
    match: str


@dataclass
class RulesResult:
    level: str
    label: str
    version: str
    rules_fired: list[FiredRule] = field(default_factory=list)
    conflict: bool = False
    manager_required: bool = False
    out_of_scope_signal: bool = False
    reason: str = ""


class RulesEngine:
    def __init__(self, version: str = "v2", path: Path | None = None):
        self.version = version
        self.groups: dict[str, list[tuple[str, re.Pattern]]] = {}
        if version in ("v2", "v3"):
            spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            if "version" in spec and str(spec["version"]) != version:
                raise ValueError(f"rules file {path} declares version {spec.get('version')}, expected {version}")
            unknown = set(spec["groups"]) - set(_GROUPS)
            if unknown:
                raise ValueError(f"unknown rule groups: {sorted(unknown)}")
            seen = set()
            for group in _GROUPS:
                compiled = []
                for rule in spec["groups"].get(group, {}).get("rules", []):
                    if rule["id"] in seen:
                        raise ValueError(f"duplicate rule id {rule['id']}")
                    seen.add(rule["id"])
                    compiled.append((rule["id"], re.compile(rule["pattern"])))
                self.groups[group] = compiled

    def assess(self, text: str) -> RulesResult:
        if self.version == "v1":
            label, reason = assess_priority_v1(text)
            level = _V1_LEVELS[label]
            return RulesResult(level=level, label=PRIORITY_LABELS[level], version="v1", reason=reason)
        value = normalize(text)
        fired: list[FiredRule] = []
        hit = {}
        for group, rules in self.groups.items():
            hit[group] = False
            for rule_id, pattern in rules:
                found = pattern.search(value)
                if found:
                    fired.append(FiredRule(rule_id, group, found.group(0)))
                    hit[group] = True
        if hit["critical"]:
            level, reason = "CRITICAL", "Признаки остановки работы или аварии; немедленно передать менеджеру."
        elif hit["urgent"]:
            level, reason = "HIGH", "Указан срочный срок; требуется быстрая реакция менеджера."
        elif hit["equipment_failure"]:
            level, reason = "HIGH", "Сообщение о неисправности оборудования; передать менеджеру или сервису."
        elif hit["deferred"]:
            level, reason = "LOW", "Закупка предварительная или сроки не определены."
        else:
            level, reason = "MEDIUM", "Явных признаков срочности или отложенной закупки не найдено."
        conflict = (hit["critical"] or hit["urgent"] or hit["equipment_failure"]) and hit["deferred"]
        if conflict:
            reason += " Есть и признаки отложенной закупки: проверьте вручную."
        return RulesResult(
            level=level, label=PRIORITY_LABELS[level], version=self.version, rules_fired=fired,
            conflict=conflict, manager_required=hit["critical"] or hit["equipment_failure"] or hit["manager_required"],
            out_of_scope_signal=hit["out_of_scope"], reason=reason,
        )
