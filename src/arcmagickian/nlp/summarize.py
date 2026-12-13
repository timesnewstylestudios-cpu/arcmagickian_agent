"""Extractive summary. Sentence scores use term frequency, no neural net."""

from __future__ import annotations

import re

from arcmagickian.textutil import tokenize

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE.split(text) if part.strip()]
    return parts


def summarize(text: str, *, max_sentences: int = 3) -> str:
    """Return up to ``max_sentences`` original sentences, in their original order."""

    if max_sentences < 1:
        raise ValueError("max_sentences must be >= 1")
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return " ".join(sentences)
    tokenised = [tokenize(sentence) for sentence in sentences]
    document_count: dict[str, int] = {}
    for tokens in tokenised:
        for token in tokens:
            document_count[token] = document_count.get(token, 0) + 1
    scores: list[float] = []
    for index, tokens in enumerate(tokenised):
        if not tokens:
            scores.append(0.0)
            continue
        # Words that recur in the document mark the topic. Dividing by
        # sentence length keeps a long vague sentence from winning on mass.
        weight = sum(document_count[token] for token in tokens) / len(tokens)
        if index == 0:
            weight += 0.5
        scores.append(weight)
    chosen = sorted(range(len(sentences)), key=lambda item: scores[item], reverse=True)[:max_sentences]
    chosen.sort()
    return " ".join(sentences[index] for index in chosen)
