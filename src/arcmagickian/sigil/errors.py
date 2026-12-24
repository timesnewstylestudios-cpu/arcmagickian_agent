"""Sigil errors. Syntax failures carry a line and column."""

from arcmagickian.errors import ArcError


class SigilError(ArcError):
    """A Sigil document could not be read, checked, or stored."""

    def __init__(self, message: str, *, line: int | None = None, column: int | None = None) -> None:
        self.line = line
        self.column = column
        if line is not None and column is not None:
            super().__init__(f"line {line}, column {column}: {message}")
        else:
            super().__init__(message)
