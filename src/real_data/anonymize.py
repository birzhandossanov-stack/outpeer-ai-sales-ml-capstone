"""Reproducible masking of personal and company identifiers in Russian/Kazakh chat text.

Deterministic: the same input and the same name list always give the same output.
Limits (documented, not hidden): free-text person names are masked only when they appear in the
supplied name list (contact card names + a frequency-filtered list of first names); addresses
are masked by keyword patterns. Every text used for labelling is additionally read by the annotator,
who flags residual identifiers (column `pii_flag`).
"""
import re

_PATTERNS = [
    ("[EMAIL]", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("[URL]", re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+\.(?:kz|ru|com|org|net)(?:/\S*)?\b", re.I)),
    ("[PHONE]", re.compile(r"(?<![\w+])(?:\+?7|8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)")),
    ("[IBAN]", re.compile(r"\bKZ\d{2}[A-Z0-9]{13,}\b", re.I)),
    ("[ID]", re.compile(r"(?<!\d)\d{6,}(?!\d)")),
    ("[ID]", re.compile(r"\b(?:БИН|ИИН|ИИК|БИК|КБЕ|РНН)\s*[:№]?\s*\S+", re.I)),
    ("[ORG]", re.compile(
        r"\b(?:ТОО|ИП|АО|ГКП|КГП|ГУ|РГП|КГУ|ЧУ|ОО|LLP|LTD)\s*(?:на ПХВ\s*)?"
        r"(?:[«\"“][^»\"”]{1,60}[»\"”]|[A-ZА-ЯЁӘҒҚҢӨҰҮҺІ][\w-]+(?:\s+[A-ZА-ЯЁӘҒҚҢӨҰҮҺІ][\w-]+){0,2})")),
    ("[ADDRESS]", re.compile(
        r"\b(?:ул\.|ул\s|улица\s|пр\.|пр-т\.?\s?|проспект\s|мкр\.?\s?|микрорайон\s|д\.\s?|кв\.\s?|квартира\s|бульвар\s)\s*"
        r"[\w«»\"-]+(?:[\s,]+\d+[\w/-]*)?", re.I)),
]

# Capitalised words that are not personal identifiers (cities, regions, weekdays, brands kept for meaning).
NOT_NAMES = frozenset("""алматы астана нур султан шымкент караганда актобе атырау актау павлодар семей усть каменогорск
костанай кызылорда тараз уральск петропавловск кокшетау талдыкорган туркестан жезказган экибастуз темиртау
казахстан россия китай германия корея турция москва ташкент бишкек узбекистан кыргызстан
понедельник вторник среда четверг пятница суббота воскресенье""".split())

_TOKEN = re.compile(r"[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]+")


def build_name_set(values, min_len=3):
    """Capitalised words from contact-card name fields (saved/resolved/self-reported names)."""
    names = set()
    for v in values:
        for tok in _TOKEN.findall(str(v or "")):
            if len(tok) >= min_len and tok[0].isupper():
                names.add(tok.lower())
    return names


def anonymize(text, names=frozenset()):
    """Return (masked_text, counts). `names` is a set of lower-case tokens to replace with [NAME]."""
    counts = {}
    for mask, pat in _PATTERNS:
        text, n = pat.subn(mask, text)
        if n:
            counts[mask] = counts.get(mask, 0) + n
    if names:
        def repl(m):
            tok = m.group(0)
            if tok.lower() in names and tok.lower() not in NOT_NAMES and tok[0].isupper():
                counts["[NAME]"] = counts.get("[NAME]", 0) + 1
                return "[NAME]"
            return tok
        text = _TOKEN.sub(repl, text)
    return text, counts
