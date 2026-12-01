"""Text normalisation for rules and validation (never applied to the model input)."""
import re

_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _SPACES.sub(" ", str(text).lower().replace("ё", "е")).strip()


def has_letters_or_digits(text: str) -> bool:
    return any(ch.isalnum() for ch in str(text))
