"""Train and evaluate one niche from a JSONL file."""

from __future__ import annotations

import json
from pathlib import Path

from arcmagickian.errors import ValidationFailure
from arcmagickian.textutil import tokenize
from arcmagickian.train.checkpoint import (
    Checkpoint,
    load_effective,
    load_seed,
    load_user,
    save,
)
from arcmagickian.train.models import (
    REVIEW_LABELS,
    BagModel,
    CueModel,
    SummaryModel,
    unigram_f1,
)
from arcmagickian.workspace import Workspace


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValidationFailure(
            f"dataset not found: {path}. "
            "Example: arcmagickian train --niche sorter --data train.jsonl --workspace ./ws --epochs 3"
        )
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValidationFailure(f"{path}:{number}: {exc}") from exc
        if not isinstance(item, dict):
            raise ValidationFailure(f"{path}:{number}: each line must be a JSON object")
        rows.append(item)
    if not rows:
        raise ValidationFailure(f"{path} has no rows")
    return rows


def train(
    niche: str,
    rows: list[dict],
    workspace: Workspace,
    *,
    epochs: int,
    resume: bool,
    from_scratch: bool,
) -> Checkpoint:
    if epochs < 1:
        raise ValidationFailure("epochs must be >= 1. Example: --epochs 3")
    if niche == "sorter":
        return _train_bag("sorter", rows, workspace, epochs=epochs, resume=resume, from_scratch=from_scratch, field="label")
    if niche == "code_review":
        return _train_review(rows, workspace, epochs=epochs, resume=resume, from_scratch=from_scratch)
    if niche == "research":
        return _train_summary(rows, workspace, epochs=epochs, resume=resume, from_scratch=from_scratch)
    if niche == "extractor":
        return _train_cues(rows, workspace, epochs=epochs, resume=resume, from_scratch=from_scratch)
    raise ValidationFailure(f"unknown niche {niche!r}")


def evaluate(niche: str, rows: list[dict], workspace: Workspace) -> dict[str, float]:
    checkpoint = load_effective(workspace, niche)
    if niche == "sorter":
        model = BagModel.from_checkpoint(checkpoint) if checkpoint else BagModel("sorter")
        correct = 0
        for row in rows:
            predicted = model.predict(tokenize(str(row.get("text", "")))) if model.labels else None
            if predicted == row.get("label"):
                correct += 1
        return {"accuracy": correct / len(rows), "rows": float(len(rows))}
    if niche == "research":
        model = SummaryModel.from_checkpoint(checkpoint) if checkpoint else SummaryModel()
        scores = [
            unigram_f1(model.summarize(str(row.get("text", ""))), str(row.get("summary", "")))
            for row in rows
        ]
        return {"unigram_f1": sum(scores) / len(scores), "rows": float(len(rows))}
    if niche == "extractor":
        model = CueModel.from_checkpoint(checkpoint) if checkpoint else CueModel()
        scores = []
        for row in rows:
            gold = {key: list(value) for key, value in (row.get("fields") or {}).items()}
            predicted = model.extra_values(str(row.get("text", "")))
            scores.append(_set_f1(predicted, gold))
        return {"field_f1": sum(scores) / len(scores), "rows": float(len(rows))}
    if niche == "code_review":
        model = BagModel.from_checkpoint(checkpoint) if checkpoint else None
        scores = []
        for row in rows:
            gold = set(row.get("labels") or [])
            predicted = set(_review_labels(model, tokenize(str(row.get("code", ""))))) if model else set()
            scores.append(_micro(predicted, gold))
        return {"label_f1": sum(scores) / len(scores), "rows": float(len(rows))}
    raise ValidationFailure(f"unknown niche {niche!r}")


def _train_bag(niche, rows, workspace, *, epochs, resume, from_scratch, field):
    model, start = _bag_start(niche, workspace, resume=resume, from_scratch=from_scratch)
    if start >= epochs:
        return model.to_checkpoint()
    for epoch in range(start, epochs):
        for row in rows:
            label = row.get(field)
            text = row.get("text", "")
            if not isinstance(label, str) or not label:
                raise ValidationFailure(f"{niche} rows need a string {field}")
            model.observe(tokenize(str(text)), label)
        model.epoch = epoch + 1
        save(workspace, model.to_checkpoint())
    return model.to_checkpoint()


def _train_summary(rows, workspace, *, epochs, resume, from_scratch):
    model, start = _summary_start(workspace, resume=resume, from_scratch=from_scratch)
    if start >= epochs:
        return model.to_checkpoint()
    for epoch in range(start, epochs):
        for row in rows:
            text = row.get("text")
            reference = row.get("summary")
            if not isinstance(text, str) or not isinstance(reference, str):
                raise ValidationFailure('research rows need string "text" and "summary"')
            model.observe_document(text, reference)
        model.epoch = epoch + 1
        save(workspace, model.to_checkpoint())
    return model.to_checkpoint()


def _train_cues(rows, workspace, *, epochs, resume, from_scratch):
    model, start = _cue_start(workspace, resume=resume, from_scratch=from_scratch)
    if start >= epochs:
        return model.to_checkpoint()
    for epoch in range(start, epochs):
        for row in rows:
            fields = row.get("fields")
            if not isinstance(fields, dict):
                raise ValidationFailure('extractor rows need an object "fields"')
            cleaned = {str(key): [str(item) for item in value] for key, value in fields.items() if isinstance(value, list)}
            model.observe(str(row.get("text", "")), cleaned)
        model.epoch = epoch + 1
        save(workspace, model.to_checkpoint())
    return model.to_checkpoint()


def _train_review(rows, workspace, *, epochs, resume, from_scratch):
    model, start = _bag_start("code_review", workspace, resume=resume, from_scratch=from_scratch)
    if start >= epochs:
        return model.to_checkpoint()
    for epoch in range(start, epochs):
        for row in rows:
            labels = row.get("labels")
            if not isinstance(labels, list) or not labels:
                raise ValidationFailure('code_review rows need a non-empty "labels" list')
            tokens = tokenize(str(row.get("code", "")))
            # One observation per label keeps the tagger multi-label without a second model.
            for label in labels:
                if not isinstance(label, str):
                    raise ValidationFailure("code_review labels must be strings")
                model.observe(tokens, label)
        model.epoch = epoch + 1
        save(workspace, model.to_checkpoint())
    return model.to_checkpoint()


def _bag_start(niche: str, workspace: Workspace, *, resume: bool, from_scratch: bool) -> tuple[BagModel, int]:
    if resume:
        current = load_user(workspace, niche)
        if current is None:
            raise ValidationFailure(
                f"no {niche} checkpoint to resume. "
                f"Example: arcmagickian train --niche {niche} --data train.jsonl --workspace ./ws --epochs 3"
            )
        model = BagModel.from_checkpoint(current)
        return model, model.epoch
    if from_scratch:
        return BagModel(niche), 0
    seed = load_user(workspace, niche) or load_seed(niche)
    if seed is None:
        return BagModel(niche), 0
    model = BagModel.from_checkpoint(seed)
    model.epoch = 0
    return model, 0


def _summary_start(workspace: Workspace, *, resume: bool, from_scratch: bool) -> tuple[SummaryModel, int]:
    if from_scratch and not resume:
        return SummaryModel(), 0
    current = load_user(workspace, "research") if resume or not from_scratch else None
    if resume and current is None:
        raise ValidationFailure(
            "no research checkpoint to resume. "
            "Example: arcmagickian train --niche research --data train.jsonl --workspace ./ws --epochs 3 --resume"
        )
    if current is None and not from_scratch:
        current = load_seed("research")
    if current is None:
        return SummaryModel(), 0
    model = SummaryModel.from_checkpoint(current)
    if not resume:
        model.epoch = 0
    return model, model.epoch if resume else 0


def _cue_start(workspace: Workspace, *, resume: bool, from_scratch: bool) -> tuple[CueModel, int]:
    if from_scratch and not resume:
        return CueModel(), 0
    current = load_user(workspace, "extractor") if resume or not from_scratch else None
    if resume and current is None:
        raise ValidationFailure(
            "no extractor checkpoint to resume. "
            "Example: arcmagickian train --niche extractor --data train.jsonl --workspace ./ws --epochs 3 --resume"
        )
    if current is None and not from_scratch:
        current = load_seed("extractor")
    if current is None:
        return CueModel(), 0
    model = CueModel.from_checkpoint(current)
    if not resume:
        model.epoch = 0
    return model, model.epoch if resume else 0


def _review_labels(model: BagModel | None, tokens: list[str]) -> list[str]:
    if model is None or not model.labels:
        return []
    # The stored label set is the positive tags. Predict() returns the single best tag.
    # For evaluation we treat every tag whose count is more likely than an equal prior
    # as present: the best tag, which is what this small model can support honestly.
    best = model.predict(tokens)
    return [best] if best else []


def _set_f1(predicted: dict[str, list[str]], gold: dict[str, list[str]]) -> float:
    keys = set(predicted) | set(gold)
    if not keys:
        return 1.0
    scores = []
    for key in keys:
        pred = set(predicted.get(key) or [])
        truth = set(gold.get(key) or [])
        if not pred and not truth:
            scores.append(1.0)
            continue
        overlap = len(pred & truth)
        precision = overlap / len(pred) if pred else 0.0
        recall = overlap / len(truth) if truth else 0.0
        if precision + recall == 0:
            scores.append(0.0)
        else:
            scores.append(2 * precision * recall / (precision + recall))
    return sum(scores) / len(scores)


def _micro(predicted: set[str], gold: set[str]) -> float:
    if not predicted and not gold:
        return 1.0
    overlap = len(predicted & gold)
    precision = overlap / len(predicted) if predicted else 0.0
    recall = overlap / len(gold) if gold else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
