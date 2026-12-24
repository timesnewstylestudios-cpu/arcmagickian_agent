"""Recursive-descent parser for Sigil documents."""

from __future__ import annotations

from arcmagickian.sigil.ast import (
    ArrowNode,
    KeywordNode,
    ListNode,
    NumberNode,
    SigilDocument,
    SigilNode,
    Span,
    StringNode,
    SymbolNode,
    VariableNode,
)
from arcmagickian.sigil.errors import SigilError
from arcmagickian.sigil.tokens import Token, tokenize

_MAX_DEPTH = 32
_MAX_FORMS = 4000


def parse(source: str) -> SigilDocument:
    """Parse a Sigil document. Raises ``SigilError`` with line and column."""

    tokens = tokenize(source)
    parser = _Parser(tokens)
    forms: list[SigilNode] = []
    while parser.peek().kind != "eof":
        if len(forms) >= _MAX_FORMS:
            token = parser.peek()
            raise SigilError("document has too many forms", line=token.line, column=token.column)
        forms.append(parser.expression(0))
    return SigilDocument(forms=forms)


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.index = 0

    def peek(self) -> Token:
        return self.tokens[self.index]

    def take(self) -> Token:
        token = self.tokens[self.index]
        if token.kind != "eof":
            self.index += 1
        return token

    def expression(self, depth: int) -> SigilNode:
        if depth > _MAX_DEPTH:
            token = self.peek()
            raise SigilError("expression is nested too deeply", line=token.line, column=token.column)
        token = self.peek()
        span = Span(line=token.line, column=token.column)
        if token.kind == "lparen":
            return self.list_form(depth, span)
        if token.kind == "rparen":
            raise SigilError("unexpected ')'", line=token.line, column=token.column)
        if token.kind == "eof":
            raise SigilError("unexpected end of document", line=token.line, column=token.column)
        self.take()
        if token.kind == "symbol":
            return SymbolNode(name=str(token.value), span=span)
        if token.kind == "keyword":
            return KeywordNode(name=str(token.value), span=span)
        if token.kind == "variable":
            return VariableNode(name=str(token.value), span=span)
        if token.kind == "number":
            value = token.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SigilError("invalid number", line=token.line, column=token.column)
            return NumberNode(value=value, span=span)
        if token.kind == "string":
            return StringNode(value=str(token.value), span=span)
        if token.kind == "arrow":
            return ArrowNode(span=span)
        raise SigilError(f"unexpected token {token.kind}", line=token.line, column=token.column)

    def list_form(self, depth: int, span: Span) -> ListNode:
        self.take()
        items: list[SigilNode] = []
        while True:
            token = self.peek()
            if token.kind == "eof":
                raise SigilError("unclosed list", line=span.line, column=span.column)
            if token.kind == "rparen":
                self.take()
                return ListNode(items=items, span=span)
            items.append(self.expression(depth + 1))
            if len(items) > 256:
                raise SigilError("list has more than 256 items", line=span.line, column=span.column)
