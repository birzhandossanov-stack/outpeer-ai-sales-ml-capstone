"""Mask obvious personal data before optional storage. Names are NOT detected (documented limit)."""
import hashlib
import re

_RULES = [
    ("[EMAIL]", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("[CARD]", re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")),
    ("[PHONE]", re.compile(r"(?<![\w+])(?:\+7|8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)")),
    ("[ID12]", re.compile(r"(?<!\d)\d{12}(?!\d)")),
]


def redact(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for mask, pattern in _RULES:
        text, n = pattern.subn(mask, text)
        if n:
            counts[mask] = n
    return text, counts


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
