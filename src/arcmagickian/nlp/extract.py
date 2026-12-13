"""Rule-based field extraction. A trained checkpoint can add patterns later."""

from __future__ import annotations

import re

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL = re.compile(r"\bhttps?://[^\s<>\"]+")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b")
_MONEY = re.compile(
    r"[$£€]\s?\d{1,3}(?:[, ]\d{3})*(?:\.\d{2})?|\b\d{1,3}(?:[, ]\d{3})*(?:\.\d{2})?\s?(?:USD|EUR|GBP)\b",
    re.IGNORECASE,
)
_HEADING = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)

FIELDS = ("email", "url", "date", "money", "heading")


def _unique(values: list[str]) -> list[str]:
    seen: list[str] = []
    for value in values:
        cleaned = value.strip().rstrip(".,);")
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
    return seen


def extract_fields(text: str, fields: list[str] | None = None) -> dict[str, list[str]]:
    """Return the requested fields. Unknown field names are ignored."""

    wanted = [name for name in (fields or list(FIELDS)) if name in FIELDS]
    found: dict[str, list[str]] = {}
    if "email" in wanted:
        found["email"] = _unique(_EMAIL.findall(text))
    if "url" in wanted:
        found["url"] = _unique(_URL.findall(text))
    if "date" in wanted:
        found["date"] = _unique(_DATE.findall(text))
    if "money" in wanted:
        found["money"] = _unique(_MONEY.findall(text))
    if "heading" in wanted:
        found["heading"] = _unique([match.group(2).strip() for match in _HEADING.finditer(text)])
    return found
