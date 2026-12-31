"""Sigil tokenizer. The pure-Python scanner is the reference implementation."""

from __future__ import annotations

from dataclasses import dataclass

from arcmagickian.sigil.errors import SigilError

_SYMBOL_START = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_+*/%<>=!")
_SYMBOL_CONT = _SYMBOL_START | set("0123456789-./+")


@dataclass(frozen=True)
class Token:
    kind: str
    value: object
    line: int
    column: int


def tokenize(source: str) -> list[Token]:
    """Scan ``source`` into tokens. Comments and whitespace are dropped."""

    if not isinstance(source, str):
        raise SigilError("Sigil source must be text")
    if len(source) > 1_000_000:
        raise SigilError("Sigil source is larger than 1000000 characters")
    return _scan(source)


def _scan(source: str) -> list[Token]:
    tokens: list[Token] = []
    index = 0
    line = 1
    column = 1
    length = len(source)

    def advance(count: int = 1) -> None:
        nonlocal index, line, column
        for _ in range(count):
            if index >= length:
                return
            char = source[index]
            index += 1
            if char == "\n":
                line += 1
                column = 1
            elif char == "\r":
                # Treat CR and CRLF as one line break. A following LF is consumed with the CR.
                if index < length and source[index] == "\n":
                    index += 1
                line += 1
                column = 1
            else:
                column += 1

    while index < length:
        char = source[index]
        if char in " \t\n\r":
            advance()
            continue
        if char == ";":
            while index < length and source[index] not in "\n\r":
                advance()
            continue
        start_line, start_col = line, column
        if char == "(":
            tokens.append(Token("lparen", "(", start_line, start_col))
            advance()
            continue
        if char == ")":
            tokens.append(Token("rparen", ")", start_line, start_col))
            advance()
            continue
        if char == "-" and index + 1 < length and source[index + 1] == ">":
            tokens.append(Token("arrow", "->", start_line, start_col))
            advance(2)
            continue
        if char == '"':
            tokens.append(Token("string", _read_string(source, index, start_line, start_col), start_line, start_col))
            # Re-scan the string span so line/column stay correct, including escapes.
            advance()
            while index < length:
                current = source[index]
                if current == "\\":
                    advance()
                    if index >= length:
                        raise SigilError("unterminated string", line=start_line, column=start_col)
                    advance()
                    continue
                if current == '"':
                    advance()
                    break
                if current in "\n\r":
                    raise SigilError("unterminated string", line=start_line, column=start_col)
                advance()
            else:
                raise SigilError("unterminated string", line=start_line, column=start_col)
            continue
        if char == ":" or char == "?":
            kind = "keyword" if char == ":" else "variable"
            advance()
            name = _read_name(source, index)
            if not name:
                raise SigilError(f"expected a name after {char}", line=start_line, column=start_col)
            tokens.append(Token(kind, name, start_line, start_col))
            advance(len(name))
            continue
        if char.isdigit() or (char == "-" and index + 1 < length and source[index + 1].isdigit()):
            raw, consumed = _read_number(source, index)
            tokens.append(Token("number", _number_value(raw), start_line, start_col))
            advance(consumed)
            continue
        if char == "-":
            tokens.append(Token("symbol", "-", start_line, start_col))
            advance()
            continue
        if char in _SYMBOL_START:
            name = _read_name(source, index)
            tokens.append(Token("symbol", name, start_line, start_col))
            advance(len(name))
            continue
        raise SigilError(f"unexpected character {char!r}", line=start_line, column=start_col)
    tokens.append(Token("eof", "", line, column))
    return tokens


def _read_name(source: str, index: int) -> str:
    if index >= len(source) or source[index] not in _SYMBOL_START:
        return ""
    # A lone minus is an operator symbol, handled by the scanner.
    if source[index] == "-":
        return "-"
    end = index + 1
    while end < len(source) and source[end] in _SYMBOL_CONT:
        end += 1
    name = source[index:end]
    if len(name) > 128:
        raise SigilError("name is longer than 128 characters")
    return name


def _read_number(source: str, index: int) -> tuple[str, int]:
    end = index
    if source[end] == "-":
        end += 1
    while end < len(source) and source[end].isdigit():
        end += 1
    if end < len(source) and source[end] == "." and end + 1 < len(source) and source[end + 1].isdigit():
        end += 1
        while end < len(source) and source[end].isdigit():
            end += 1
    raw = source[index:end]
    if end < len(source) and (source[end] in _SYMBOL_CONT or source[end] in _SYMBOL_START):
        raise SigilError(f"invalid number {raw}")
    return raw, end - index


def _number_value(raw: str) -> int | float:
    if "." in raw:
        return float(raw)
    return int(raw)


def _read_string(source: str, index: int, line: int, column: int) -> str:
    # index points at the opening quote.
    chars: list[str] = []
    cursor = index + 1
    while cursor < len(source):
        char = source[cursor]
        if char == '"':
            text = "".join(chars)
            if len(text) > 8000:
                raise SigilError("string is longer than 8000 characters", line=line, column=column)
            return text
        if char in "\n\r":
            raise SigilError("unterminated string", line=line, column=column)
        if char == "\\":
            cursor += 1
            if cursor >= len(source):
                raise SigilError("unterminated string", line=line, column=column)
            escape = source[cursor]
            mapped = {"\\": "\\", '"': '"', "n": "\n", "t": "\t", "r": "\r"}
            if escape not in mapped:
                raise SigilError(f"unknown escape \\{escape}", line=line, column=column)
            chars.append(mapped[escape])
            cursor += 1
            continue
        chars.append(char)
        cursor += 1
    raise SigilError("unterminated string", line=line, column=column)
