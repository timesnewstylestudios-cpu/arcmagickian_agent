"""Sigil: a plain-text symbolic language for agent knowledge."""

from arcmagickian.sigil.ast import SigilDocument, SigilNode
from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.format import format_document, format_node
from arcmagickian.sigil.parser import parse
from arcmagickian.sigil.validate import CORE_FORMS, validate, validate_source

__all__ = [
    "CORE_FORMS",
    "SigilDocument",
    "SigilError",
    "SigilNode",
    "format_document",
    "format_node",
    "parse",
    "validate",
    "validate_source",
]
