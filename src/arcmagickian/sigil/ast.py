"""Pydantic AST for Sigil. Equality ignores source spans."""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field


class Span(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    line: int = Field(ge=1)
    column: int = Field(ge=1)


class Node(BaseModel):
    """One Sigil expression. ``span`` is diagnostic only."""

    model_config = ConfigDict(extra="forbid")

    span: Span | None = None

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return False
        return _bare(self) == _bare(other)

    def __hash__(self) -> int:
        return hash(repr(_bare(self)))


class SymbolNode(Node):
    kind: Literal["symbol"] = "symbol"
    name: str = Field(min_length=1, max_length=128)


class KeywordNode(Node):
    kind: Literal["keyword"] = "keyword"
    name: str = Field(min_length=1, max_length=64)


class VariableNode(Node):
    kind: Literal["variable"] = "variable"
    name: str = Field(min_length=1, max_length=64)


class NumberNode(Node):
    kind: Literal["number"] = "number"
    value: int | float


class StringNode(Node):
    kind: Literal["string"] = "string"
    value: str = Field(max_length=8000)


class ArrowNode(Node):
    kind: Literal["arrow"] = "arrow"


class ListNode(Node):
    kind: Literal["list"] = "list"
    items: list["SigilNode"] = Field(default_factory=list)


SigilNode = Annotated[
    Union[SymbolNode, KeywordNode, VariableNode, NumberNode, StringNode, ArrowNode, ListNode],
    Field(discriminator="kind"),
]


class SigilDocument(BaseModel):
    """A sequence of top-level forms."""

    model_config = ConfigDict(extra="forbid")

    forms: list[SigilNode] = Field(default_factory=list)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SigilDocument):
            return False
        return self.forms == other.forms


ListNode.model_rebuild()


def _bare(value: object) -> object:
    if isinstance(value, Node):
        data = {}
        for name in type(value).model_fields:
            if name == "span":
                continue
            data[name] = _bare(getattr(value, name))
        return (type(value).__name__, data)
    if isinstance(value, list):
        return [_bare(item) for item in value]
    return value
