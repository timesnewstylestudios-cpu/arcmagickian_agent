"""Semantic checks for the core Sigil forms."""

from __future__ import annotations

import re

from arcmagickian.sigil.ast import (
    ArrowNode,
    KeywordNode,
    ListNode,
    Node,
    NumberNode,
    SigilDocument,
    SigilNode,
    StringNode,
    SymbolNode,
    VariableNode,
)
from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.parser import parse

CORE_FORMS = (
    "sigil",
    "correspond",
    "fact",
    "rule",
    "will",
    "ritual",
    "propose",
    "module",
    "use",
    "goal",
    "agent",
    "hypothesis",
)
_LANG = re.compile(r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})?$")
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$")

_ALLOWED = {
    "sigil": None,  # any keyword attributes after :is-a
    "correspond": {":lang", ":unit", ":from", ":source", ":agent", ":confidence"},
    "fact": {":confidence", ":source", ":agent"},
    "rule": {":when", ":then", ":confidence", ":source", ":agent", ":reason"},
    "will": {":seek", ":done-when", ":agent", ":reason"},
    "ritual": set(),
    "propose": {":evidence", ":by", ":reason", ":id"},
    "module": {":defaults"},
    "use": None,
    "goal": set(),
    "agent": {":sense", ":act", ":max-steps", ":stop-when"},
    "hypothesis": {":claim", ":confidence", ":for", ":against", ":status"},
}


def validate_source(source: str) -> SigilDocument:
    document = parse(source)
    validate(document)
    return document


def validate(document: SigilDocument) -> None:
    for form in document.forms:
        validate_form(form)


def validate_form(form: SigilNode, *, allow_propose: bool = True) -> None:
    if not isinstance(form, ListNode) or not form.items:
        raise _error(form, "a top-level form must be a non-empty list")
    head = form.items[0]
    if not isinstance(head, SymbolNode) or head.name not in CORE_FORMS:
        name = head.name if isinstance(head, SymbolNode) else "form"
        raise _error(form, f"unknown form {name}")
    if head.name == "propose" and not allow_propose:
        raise _error(form, "a proposal cannot contain another proposal")
    checker = {
        "sigil": _check_sigil,
        "correspond": _check_correspond,
        "fact": _check_fact,
        "rule": _check_rule,
        "will": _check_will,
        "ritual": _check_ritual,
        "propose": _check_propose,
        "module": _check_module,
        "use": _check_use,
        "goal": _check_goal,
        "agent": _check_agent,
        "hypothesis": _check_hypothesis,
    }[head.name]
    checker(form)


def keyword_map(form: ListNode) -> tuple[list[SigilNode], dict[str, SigilNode]]:
    """Split positional items from ``:keyword value`` pairs. The head is excluded."""

    positional: list[SigilNode] = []
    keywords: dict[str, SigilNode] = {}
    items = form.items[1:]
    index = 0
    seen_keyword = False
    while index < len(items):
        item = items[index]
        if isinstance(item, KeywordNode):
            seen_keyword = True
            key = ":" + item.name
            if key in keywords:
                raise _error(item, f"duplicate keyword {key}")
            if index + 1 >= len(items) or isinstance(items[index + 1], KeywordNode):
                raise _error(item, f"keyword {key} needs a value")
            keywords[key] = items[index + 1]
            index += 2
            continue
        if seen_keyword:
            raise _error(item, "positional values must come before keywords")
        positional.append(item)
        index += 1
    return positional, keywords


def _check_sigil(form: ListNode) -> None:
    positional, keywords = keyword_map(form)
    if len(positional) != 1 or not isinstance(positional[0], (SymbolNode, VariableNode)):
        raise _error(form, "sigil needs one symbol name")
    if ":is-a" not in keywords:
        raise _error(form, "sigil needs :is-a")
    _require_name(keywords[":is-a"], ":is-a")
    for key, value in keywords.items():
        if key == ":confidence":
            _require_confidence(value)
        elif isinstance(value, ArrowNode):
            raise _error(value, "sigil attributes cannot be arrows")


def _check_correspond(form: ListNode) -> None:
    positional, keywords = keyword_map(form)
    _reject_unknown(form, keywords, "correspond")
    if len(positional) != 2:
        raise _error(form, "correspond needs a term and a symbol")
    if not isinstance(positional[0], (StringNode, SymbolNode)):
        raise _error(positional[0], "correspond term must be a string or symbol")
    _require_name(positional[1], "correspond symbol")
    if ":lang" not in keywords:
        raise _error(form, "correspond needs :lang")
    lang = keywords[":lang"]
    text = _atom_text(lang)
    if text is None or not _LANG.match(text):
        raise _error(lang, ":lang must be an ISO language code")
    if ":confidence" in keywords:
        _require_confidence(keywords[":confidence"])


def _check_fact(form: ListNode) -> None:
    positional, keywords = keyword_map(form)
    _reject_unknown(form, keywords, "fact")
    if not positional:
        raise _error(form, "fact needs a head")
    for item in positional:
        _reject_arrow(item)
    if ":confidence" in keywords:
        _require_confidence(keywords[":confidence"])
    for key in (":source", ":agent"):
        if key in keywords:
            _require_textish(keywords[key], key)


def _check_rule(form: ListNode) -> None:
    positional, keywords = keyword_map(form)
    _reject_unknown(form, keywords, "rule")
    if len(positional) != 1 or not isinstance(positional[0], SymbolNode):
        raise _error(form, "rule needs one symbol name")
    if ":when" not in keywords or ":then" not in keywords:
        raise _error(form, "rule needs :when and :then")
    _reject_arrow(keywords[":when"])
    _reject_arrow(keywords[":then"])
    if ":confidence" in keywords:
        _require_confidence(keywords[":confidence"])


def _check_will(form: ListNode) -> None:
    positional, keywords = keyword_map(form)
    _reject_unknown(form, keywords, "will")
    if len(positional) != 1 or not isinstance(positional[0], SymbolNode):
        raise _error(form, "will needs one symbol name")
    if ":seek" not in keywords or ":done-when" not in keywords:
        raise _error(form, "will needs :seek and :done-when")
    _reject_arrow(keywords[":seek"])
    _reject_arrow(keywords[":done-when"])


def _check_ritual(form: ListNode) -> None:
    items = form.items[1:]
    if not items or not isinstance(items[0], SymbolNode):
        raise _error(form, "ritual needs one symbol name")
    steps = items[1:]
    if not steps:
        raise _error(form, "ritual needs at least one step")
    expect_step = True
    for item in steps:
        if expect_step:
            if not isinstance(item, ListNode) or not item.items:
                raise _error(item, "ritual steps must be non-empty lists")
            if not isinstance(item.items[0], SymbolNode):
                raise _error(item, "ritual step must start with an action name")
            expect_step = False
        else:
            if not isinstance(item, ArrowNode):
                raise _error(item, "ritual steps must be separated by ->")
            expect_step = True
    if expect_step:
        raise _error(form, "ritual cannot end with ->")


def _check_propose(form: ListNode) -> None:
    positional, keywords = keyword_map(form)
    _reject_unknown(form, keywords, "propose")
    if len(positional) != 1 or not isinstance(positional[0], ListNode):
        raise _error(form, "propose needs one form")
    validate_form(positional[0], allow_propose=False)
    if ":by" not in keywords or ":reason" not in keywords:
        raise _error(form, "propose needs :by and :reason")
    by = _atom_text(keywords[":by"])
    if by is None or not _ID.match(by):
        raise _error(keywords[":by"], ":by must be an agent name")
    if not isinstance(keywords[":reason"], StringNode) or not keywords[":reason"].value.strip():
        raise _error(keywords[":reason"], ":reason must be a non-empty string")
    if ":evidence" in keywords and not isinstance(keywords[":evidence"], ListNode):
        raise _error(keywords[":evidence"], ":evidence must be a list")
    if ":id" in keywords:
        ident = _atom_text(keywords[":id"])
        if ident is None or not _ID.match(ident):
            raise _error(keywords[":id"], ":id must be a short name")


def _check_module(form: ListNode) -> None:
    items = form.items[1:]
    if len(items) < 2 or not isinstance(items[0], SymbolNode):
        raise _error(form, "module needs a name and a parameter list")
    if not isinstance(items[1], ListNode):
        raise _error(items[1], "module parameters must be a list")
    seen: set[str] = set()
    defaults_from_params = 0
    for item in items[1].items:
        if isinstance(item, SymbolNode):
            name = item.name
        elif (
            isinstance(item, ListNode)
            and len(item.items) == 2
            and isinstance(item.items[0], SymbolNode)
        ):
            name = item.items[0].name
            defaults_from_params += 1
            _reject_arrow(item.items[1])
        else:
            raise _error(item, "module parameters must be names or (name default) pairs")
        if name in seen:
            raise _error(item, f"duplicate module parameter {name}")
        seen.add(name)
    body = 0
    index = 2
    saw_defaults = False
    while index < len(items):
        item = items[index]
        if isinstance(item, KeywordNode):
            if item.name != "defaults":
                raise _error(item, f"module does not take :{item.name}")
            if saw_defaults:
                raise _error(item, "duplicate keyword :defaults")
            if index + 1 >= len(items):
                raise _error(item, "keyword :defaults needs a value")
            _check_defaults(items[index + 1], seen)
            saw_defaults = True
            index += 2
            continue
        if not isinstance(item, ListNode) or not item.items or not isinstance(item.items[0], SymbolNode):
            raise _error(item, "module body forms must be rule or use lists")
        if item.items[0].name not in {"rule", "use"}:
            raise _error(item, "a module may only contain rule and use forms")
        validate_form(item)
        body += 1
        index += 1
    if body == 0:
        raise _error(form, "module needs at least one rule or use")
    if defaults_from_params and saw_defaults:
        raise _error(form, "module defaults belong either in the parameter list or in :defaults")


def _check_defaults(node: SigilNode, params: set[str]) -> None:
    if not isinstance(node, ListNode):
        raise _error(node, ":defaults must be a list of (name value) pairs")
    for item in node.items:
        if not isinstance(item, ListNode) or len(item.items) != 2 or not isinstance(item.items[0], SymbolNode):
            raise _error(item, ":defaults entries must be (name value)")
        if item.items[0].name not in params:
            raise _error(item, f":defaults names unknown parameter {item.items[0].name}")


def _check_use(form: ListNode) -> None:
    positional, keywords = keyword_map(form)
    if not positional or not isinstance(positional[0], SymbolNode):
        raise _error(form, "use needs a module name")
    if ":as" in keywords and not isinstance(keywords[":as"], (SymbolNode, VariableNode)):
        raise _error(keywords[":as"], ":as must be a symbol")
    for item in positional[1:]:
        _reject_arrow(item)
    for key, value in keywords.items():
        if key == ":as":
            continue
        _reject_arrow(value)


def _check_goal(form: ListNode) -> None:
    positional, keywords = keyword_map(form)
    _reject_unknown(form, keywords, "goal")
    if len(positional) != 1:
        raise _error(form, "goal needs one fact name or pattern")
    _reject_arrow(positional[0])
    if not isinstance(positional[0], (SymbolNode, ListNode, VariableNode)):
        raise _error(positional[0], "goal must be a symbol or a pattern")


def _check_agent(form: ListNode) -> None:
    positional, keywords = keyword_map(form)
    _reject_unknown(form, keywords, "agent")
    if len(positional) != 1 or not isinstance(positional[0], SymbolNode):
        raise _error(form, "agent needs one symbol name")
    if ":sense" not in keywords or ":act" not in keywords:
        raise _error(form, "agent needs :sense and :act")
    for key in (":sense", ":act"):
        if not isinstance(keywords[key], ListNode):
            raise _error(keywords[key], f"{key} must be a list of fact names")
        for item in keywords[key].items:
            if not isinstance(item, SymbolNode):
                raise _error(item, f"{key} names must be symbols")
    if ":max-steps" in keywords:
        steps = keywords[":max-steps"]
        if not isinstance(steps, NumberNode) or int(steps.value) != steps.value or steps.value < 1 or steps.value > 64:
            raise _error(steps, ":max-steps must be an integer from 1 to 64")
    if ":stop-when" in keywords:
        _reject_arrow(keywords[":stop-when"])


def _check_hypothesis(form: ListNode) -> None:
    positional, keywords = keyword_map(form)
    _reject_unknown(form, keywords, "hypothesis")
    if len(positional) != 1 or not isinstance(positional[0], SymbolNode):
        raise _error(form, "hypothesis needs one symbol name")
    if ":claim" not in keywords or ":confidence" not in keywords or ":status" not in keywords:
        raise _error(form, "hypothesis needs :claim, :confidence, and :status")
    _reject_arrow(keywords[":claim"])
    _require_confidence(keywords[":confidence"])
    status = keywords[":status"]
    text = status.name if isinstance(status, SymbolNode) else getattr(status, "value", None)
    if text != "guess":
        raise _error(status, "hypothesis :status must be guess")
    for key in (":for", ":against"):
        if key in keywords and not isinstance(keywords[key], ListNode):
            raise _error(keywords[key], f"{key} must be a list")


def _reject_unknown(form: ListNode, keywords: dict[str, SigilNode], name: str) -> None:
    allowed = _ALLOWED[name]
    if allowed is None:
        return
    for key, value in keywords.items():
        if key not in allowed:
            raise _error(value, f"{name} does not take {key}")


def _require_name(node: SigilNode, label: str) -> None:
    if not isinstance(node, (SymbolNode, VariableNode)):
        raise _error(node, f"{label} must be a symbol")


def _require_textish(node: SigilNode, label: str) -> None:
    if not isinstance(node, (StringNode, SymbolNode, VariableNode)):
        raise _error(node, f"{label} must be a string or symbol")


def _require_confidence(node: SigilNode) -> None:
    if not isinstance(node, NumberNode) or isinstance(node.value, bool):
        raise _error(node, ":confidence must be a number")
    value = float(node.value)
    if value < 0 or value > 1:
        raise _error(node, ":confidence must be between 0 and 1")


def _reject_arrow(node: SigilNode) -> None:
    if isinstance(node, ArrowNode):
        raise _error(node, "unexpected ->")
    if isinstance(node, ListNode):
        for item in node.items:
            _reject_arrow(item)


def _atom_text(node: SigilNode) -> str | None:
    if isinstance(node, SymbolNode):
        return node.name
    if isinstance(node, StringNode):
        return node.value
    return None


def _error(node: Node, message: str) -> SigilError:
    span = node.span
    if span is None:
        return SigilError(message)
    return SigilError(message, line=span.line, column=span.column)
