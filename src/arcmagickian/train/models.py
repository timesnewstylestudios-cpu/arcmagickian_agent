"""Tiny countable models. Training is resumable from the epoch stored in the checkpoint."""

from __future__ import annotations

import math
from typing import Iterable

from arcmagickian.nlp.extract import extract_fields
from arcmagickian.nlp.summarize import split_sentences, summarize as summarize_frequency
from arcmagickian.textutil import tokenize
from arcmagickian.train.checkpoint import Checkpoint

VOCAB_CAP = 800
REVIEW_LABELS = (
    "nested_loop",
    "loop_concat",
    "range_len",
    "bare_except",
    "swallow",
    "unused_import",
    "long_function",
)


def _index(vocab: dict[str, int], token: str) -> int | None:
    if token in vocab:
        return vocab[token]
    if len(vocab) >= VOCAB_CAP:
        return None
    vocab[token] = len(vocab)
    return vocab[token]


class BagModel:
    """Multinomial counts with Laplace smoothing. Used by the sorter and the review tagger."""

    def __init__(self, niche: str, labels: Iterable[str] | None = None) -> None:
        self.niche = niche
        self.labels = list(labels or [])
        self.vocab: dict[str, int] = {}
        self.counts: dict[str, dict[str, int]] = {}
        self.token_total: dict[str, int] = {}
        self.docs: dict[str, int] = {}
        self.epoch = 0
        self.step = 0

    def observe(self, tokens: list[str], label: str) -> None:
        if label not in self.labels:
            self.labels.append(label)
        seen: set[int] = set()
        for token in tokens:
            index = _index(self.vocab, token)
            if index is None or index in seen:
                continue
            seen.add(index)
            bucket = self.counts.setdefault(label, {})
            key = str(index)
            bucket[key] = bucket.get(key, 0) + 1
            self.token_total[label] = self.token_total.get(label, 0) + 1
        self.docs[label] = self.docs.get(label, 0) + 1
        self.step += 1

    def predict(self, tokens: list[str]) -> str | None:
        if not self.labels:
            return None
        total_docs = sum(self.docs.values())
        vocab_size = max(1, len(self.vocab))
        best_label = None
        best_score = None
        for label in self.labels:
            score = math.log((self.docs.get(label, 0) + 1) / (total_docs + len(self.labels)))
            total = self.token_total.get(label, 0)
            bucket = self.counts.get(label, {})
            for token in tokens:
                index = self.vocab.get(token)
                if index is None:
                    continue
                seen = bucket.get(str(index), 0)
                score += math.log((seen + 1) / (total + vocab_size))
            if best_score is None or score > best_score:
                best_label = label
                best_score = score
        return best_label

    def to_checkpoint(self) -> Checkpoint:
        return Checkpoint(
            niche=self.niche,
            epoch=self.epoch,
            step=self.step,
            state={
                "labels": self.labels,
                "vocab": self.vocab,
                "counts": self.counts,
                "token_total": self.token_total,
                "docs": self.docs,
            },
        )

    @classmethod
    def from_checkpoint(cls, checkpoint: Checkpoint) -> "BagModel":
        state = checkpoint.state
        model = cls(checkpoint.niche, state.get("labels") or [])
        model.vocab = {str(key): int(value) for key, value in (state.get("vocab") or {}).items()}
        model.counts = {
            str(label): {str(key): int(value) for key, value in counts.items()}
            for label, counts in (state.get("counts") or {}).items()
        }
        model.token_total = {str(key): int(value) for key, value in (state.get("token_total") or {}).items()}
        model.docs = {str(key): int(value) for key, value in (state.get("docs") or {}).items()}
        model.epoch = checkpoint.epoch
        model.step = checkpoint.step
        return model


class SummaryModel:
    """Four-feature linear sentence ranker. The prior favours the lead and topical overlap."""

    def __init__(self) -> None:
        self.weights = [0.2, 0.8, 0.2, 1.0]
        self.epoch = 0
        self.step = 0
        self.lr = 0.05

    def _features(self, sentence: str, index: int, total: int, doc_counts: dict[str, int]) -> list[float]:
        tokens = tokenize(sentence)
        if tokens and doc_counts:
            peak = max(doc_counts.values())
            overlap = sum(doc_counts.get(token, 0) for token in tokens) / len(tokens) / peak
        else:
            overlap = 0.0
        return [
            1.0,
            1.0 - (index / total if total else 0.0),
            min(len(tokens), 30) / 30.0,
            overlap,
        ]

    def _dot(self, features: list[float]) -> float:
        return sum(weight * value for weight, value in zip(self.weights, features))

    def observe_document(self, text: str, reference: str) -> None:
        sentences = split_sentences(text)
        if not sentences:
            return
        doc_counts: dict[str, int] = {}
        tokenised = [tokenize(sentence) for sentence in sentences]
        for tokens in tokenised:
            for token in tokens:
                doc_counts[token] = doc_counts.get(token, 0) + 1
        reference_tokens = set(tokenize(reference))
        for index, (sentence, tokens) in enumerate(zip(sentences, tokenised)):
            if not tokens:
                label = 0.0
            else:
                overlap = len(set(tokens) & reference_tokens) / len(set(tokens))
                label = 1.0 if overlap >= 0.5 or sentence in reference else 0.0
            features = self._features(sentence, index, len(sentences), doc_counts)
            self.observe_features(features, label)

    def observe_features(self, features: list[float], label: float) -> None:
        score = self._dot(features)
        if score >= 0:
            prediction = 1.0 / (1.0 + math.exp(-score))
        else:
            exponent = math.exp(score)
            prediction = exponent / (1.0 + exponent)
        error = prediction - label
        self.weights = [
            weight - self.lr * error * feature for weight, feature in zip(self.weights, features)
        ]
        self.step += 1

    def summarize(self, text: str, max_sentences: int = 3) -> str:
        sentences = split_sentences(text)
        if len(sentences) <= max_sentences:
            return " ".join(sentences)
        doc_counts: dict[str, int] = {}
        for sentence in sentences:
            for token in tokenize(sentence):
                doc_counts[token] = doc_counts.get(token, 0) + 1
        scored = []
        for index, sentence in enumerate(sentences):
            scored.append((self._dot(self._features(sentence, index, len(sentences), doc_counts)), index))
        chosen = [index for _, index in sorted(scored, reverse=True)[:max_sentences]]
        chosen.sort()
        return " ".join(sentences[index] for index in chosen)

    def to_checkpoint(self) -> Checkpoint:
        return Checkpoint(
            niche="research",
            epoch=self.epoch,
            step=self.step,
            state={"weights": self.weights, "lr": self.lr},
        )

    @classmethod
    def from_checkpoint(cls, checkpoint: Checkpoint) -> "SummaryModel":
        model = cls()
        weights = checkpoint.state.get("weights") or model.weights
        model.weights = [float(value) for value in weights][:4]
        while len(model.weights) < 4:
            model.weights.append(0.0)
        model.lr = float(checkpoint.state.get("lr") or model.lr)
        model.epoch = checkpoint.epoch
        model.step = checkpoint.step
        return model


class CueModel:
    """Remembers the token that preceded a labelled value."""

    def __init__(self) -> None:
        self.cues: dict[str, dict[str, int]] = {}
        self.epoch = 0
        self.step = 0

    def observe(self, text: str, fields: dict[str, list[str]]) -> None:
        for name, values in fields.items():
            for value in values:
                if not value:
                    continue
                position = text.find(value)
                if position < 0:
                    continue
                before = tokenize(text[max(0, position - 48) : position])
                if not before:
                    continue
                cue = before[-1]
                bucket = self.cues.setdefault(name, {})
                bucket[cue] = bucket.get(cue, 0) + 1
        self.step += 1

    def extra_values(self, text: str) -> dict[str, list[str]]:
        """Values that follow a learned cue, in addition to the regex extractor."""

        found: dict[str, list[str]] = {}
        parts = text.split()
        for index, word in enumerate(parts[:-1]):
            cues = tokenize(word)
            if not cues:
                continue
            cue = cues[-1]
            nxt = parts[index + 1].strip(".,);")
            if len(nxt) < 2:
                continue
            for name, bucket in self.cues.items():
                if bucket.get(cue, 0) <= 0:
                    continue
                found.setdefault(name, [])
                if nxt not in found[name]:
                    found[name].append(nxt)
        return found

    def to_checkpoint(self) -> Checkpoint:
        return Checkpoint(niche="extractor", epoch=self.epoch, step=self.step, state={"cues": self.cues})

    @classmethod
    def from_checkpoint(cls, checkpoint: Checkpoint) -> "CueModel":
        model = cls()
        model.cues = {
            str(name): {str(cue): int(count) for cue, count in bucket.items()}
            for name, bucket in (checkpoint.state.get("cues") or {}).items()
        }
        model.epoch = checkpoint.epoch
        model.step = checkpoint.step
        return model


def unigram_f1(prediction: str, reference: str) -> float:
    pred = tokenize(prediction)
    gold = tokenize(reference)
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    pred_counts: dict[str, int] = {}
    gold_counts: dict[str, int] = {}
    for token in pred:
        pred_counts[token] = pred_counts.get(token, 0) + 1
    for token in gold:
        gold_counts[token] = gold_counts.get(token, 0) + 1
    overlap = sum(min(pred_counts[token], gold_counts.get(token, 0)) for token in pred_counts)
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def merge_extraction(text: str, model: CueModel | None, fields: list[str] | None) -> dict[str, list[str]]:
    found = extract_fields(text, fields)
    if model is None:
        return found
    for name, values in model.extra_values(text).items():
        if fields and name not in fields:
            continue
        bucket = found.setdefault(name, [])
        for value in values:
            if value not in bucket:
                bucket.append(value)
    return found


def frequency_summary(text: str) -> str:
    return summarize_frequency(text)
