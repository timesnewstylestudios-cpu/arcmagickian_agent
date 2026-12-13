"""File categories from the extension and a small keyword sample.

This is the fast path used before a checkpoint exists. Training can replace
the keyword score later; the labels stay the same.
"""

from __future__ import annotations

from pathlib import PurePosixPath

from arcmagickian.textutil import tokenize

CATEGORIES = ("code", "document", "data", "image", "archive", "other")

_EXTENSIONS = {
    ".py": "code",
    ".pyi": "code",
    ".js": "code",
    ".ts": "code",
    ".rs": "code",
    ".go": "code",
    ".c": "code",
    ".h": "code",
    ".cpp": "code",
    ".java": "code",
    ".rb": "code",
    ".sh": "code",
    ".md": "document",
    ".rst": "document",
    ".txt": "document",
    ".pdf": "document",
    ".docx": "document",
    ".odt": "document",
    ".json": "data",
    ".jsonl": "data",
    ".csv": "data",
    ".tsv": "data",
    ".xml": "data",
    ".yaml": "data",
    ".yml": "data",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".gif": "image",
    ".webp": "image",
    ".svg": "image",
    ".zip": "archive",
    ".tar": "archive",
    ".gz": "archive",
    ".tgz": "archive",
    ".7z": "archive",
}

_KEYWORDS = {
    "code": {"def", "class", "import", "function", "return", "const", "fn"},
    "document": {"invoice", "chapter", "abstract", "dear", "summary", "minutes"},
    "data": {"csv", "json", "column", "schema", "record"},
}


def classify_name(relative_path: str, sample: str = "") -> str:
    """Pick one category. ``relative_path`` uses forward slashes."""

    suffix = PurePosixPath(relative_path).suffix.lower()
    by_extension = _EXTENSIONS.get(suffix)
    if by_extension in {"image", "archive"}:
        return by_extension
    tokens = set(tokenize(sample))
    if tokens:
        scores = {label: len(tokens & words) for label, words in _KEYWORDS.items()}
        best = max(scores, key=scores.get)
        if scores[best] > 0:
            return best
    if by_extension:
        return by_extension
    return "other"
