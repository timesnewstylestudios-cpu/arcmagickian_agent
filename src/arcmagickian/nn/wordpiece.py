"""Bert WordPiece tokenizer. Pure Python, no Rust ``tokenizers`` wheel."""

from __future__ import annotations

import string
from pathlib import Path

_PUNCT = set(string.punctuation)


class WordPiece:
    """Lowercase English WordPiece with ``[CLS]`` / ``[SEP]`` wrapping."""

    def __init__(self, vocab: list[str]) -> None:
        self.vocab = list(vocab)
        self.ids = {token: index for index, token in enumerate(self.vocab)}
        self.unk_id = self.ids.get("[UNK]", 100)
        self.cls_id = self.ids.get("[CLS]", 101)
        self.sep_id = self.ids.get("[SEP]", 102)
        self.pad_id = self.ids.get("[PAD]", 0)

    @classmethod
    def from_vocab_file(cls, path: Path) -> "WordPiece":
        text = Path(path).read_text(encoding="utf-8")
        tokens = [line.strip() for line in text.splitlines() if line.strip()]
        if "[PAD]" not in tokens or "[CLS]" not in tokens:
            raise ValueError("vocab file is missing Bert special tokens")
        return cls(tokens)

    def encode(self, text: str, *, max_length: int = 64) -> tuple[list[int], list[int]]:
        """Return token ids and an attention mask, both length ``max_length``."""

        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        pieces: list[int] = [self.cls_id]
        room = max_length - 2
        for word in _basic_tokenize(text):
            for piece in self._split(word):
                if room <= 0:
                    break
                pieces.append(self.ids.get(piece, self.unk_id))
                room -= 1
            if room <= 0:
                break
        pieces.append(self.sep_id)
        mask = [1] * len(pieces)
        while len(pieces) < max_length:
            pieces.append(self.pad_id)
            mask.append(0)
        return pieces, mask

    def _split(self, word: str) -> list[str]:
        if word in self.ids:
            return [word]
        start = 0
        parts: list[str] = []
        while start < len(word):
            end = len(word)
            found = None
            while start < end:
                piece = word[start:end]
                if start > 0:
                    piece = "##" + piece
                if piece in self.ids:
                    found = piece
                    break
                end -= 1
            if found is None:
                return ["[UNK]"]
            parts.append(found)
            start = end
        return parts


def _basic_tokenize(text: str) -> list[str]:
    lowered = text.lower()
    words: list[str] = []
    buffer: list[str] = []
    for char in lowered:
        if char.isspace():
            if buffer:
                words.append("".join(buffer))
                buffer = []
        elif char in _PUNCT:
            if buffer:
                words.append("".join(buffer))
                buffer = []
            words.append(char)
        else:
            buffer.append(char)
    if buffer:
        words.append("".join(buffer))
    return words
