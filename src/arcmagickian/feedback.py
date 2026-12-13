"""Owner marks on a reply, stored in the workspace and replayed into the ranker.

A mark is appended to ``.arcmagickian/feedback/feedback.jsonl``. The file is
replaced atomically. The trainer then replays every saved mark once, so a new
good or bad example does not wipe the earlier ones. When MiniLM weights are
installed the replay updates the sentence head. Otherwise it updates the
four-weight research ranker.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from arcmagickian.errors import ValidationFailure
from arcmagickian.nlp.summarize import split_sentences
from arcmagickian.textutil import tokenize
from arcmagickian.train.checkpoint import load_effective, save
from arcmagickian.train.models import SummaryModel
from arcmagickian.workspace import Workspace


class FeedbackRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=8000)
    reply: str = Field(min_length=1, max_length=8000)
    label: Literal["good", "bad"]
    created: str = Field(min_length=1, max_length=40)


def register_feedback(sub) -> None:
    from arcmagickian.cli import ArcParser

    command = sub.add_parser(
        "feedback",
        help="Mark a reply good or bad and replay that mark into the ranker.",
        formatter_class=__import__("argparse").RawDescriptionHelpFormatter,
    )
    command.example = 'arcmagickian feedback --workspace ./ws --good --text "Cats sleep. Cats hunt." --reply "Cats hunt."'
    command.add_argument("--workspace", required=True)
    mark = command.add_mutually_exclusive_group(required=True)
    mark.add_argument("--good", action="store_true", help="The reply was worth keeping.")
    mark.add_argument("--bad", action="store_true", help="The reply should not be repeated.")
    command.add_argument("--text", required=True, help="Source text the agent was given.")
    command.add_argument("--reply", required=True, help="Reply the owner is marking.")
    command.set_defaults(func=cmd_feedback)
    command.epilog = (
        "Examples:\n"
        '  arcmagickian feedback --workspace ./ws --good --text "Cats sleep. Cats hunt." --reply "Cats hunt."\n'
        '  arcmagickian feedback --workspace ./ws --bad --text "Cats sleep. Cats hunt." --reply "A short note."'
    )


def cmd_feedback(args) -> int:
    workspace = Workspace(args.workspace)
    record = record_feedback(workspace, args.text, args.reply, "good" if args.good else "bad")
    print(f"label: {record.label}")
    print(f"saved: {len(load_feedback(workspace))}")
    print("path: .arcmagickian/feedback/feedback.jsonl")
    return 0


def record_feedback(workspace: Workspace, text: str, reply: str, label: str) -> FeedbackRecord:
    record = FeedbackRecord(
        text=text,
        reply=reply,
        label=label,
        created=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    _append(workspace, record)
    records = load_feedback(workspace)
    _guarded_replay(workspace, records)
    return record


def load_feedback(workspace: Workspace) -> list[FeedbackRecord]:
    path = _file(workspace)
    if not path.is_file():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(FeedbackRecord.model_validate_json(line))
        except ValueError as exc:
            raise ValidationFailure(f"feedback line {number} is invalid: {exc}") from exc
    return records


def _append(workspace: Workspace, record: FeedbackRecord) -> None:
    path = _file(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = path.read_bytes() if path.is_file() else b""
    if previous and not previous.endswith(b"\n"):
        previous += b"\n"
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(previous + (record.model_dump_json() + "\n").encode("utf-8"))
    partial.replace(path)


def _guarded_replay(workspace: Workspace, records: list[FeedbackRecord]) -> str:
    from arcmagickian.train.guard import commit_update

    if len(records) < 2:
        _replay(workspace, records)
        return "accepted"
    held = [records[0]]
    train = records[1:]

    def score() -> float:
        return _held_score(workspace, held)

    def apply() -> None:
        _replay(workspace, train)

    return commit_update(workspace, apply, score)


def _held_score(workspace: Workspace, held: list[FeedbackRecord]) -> float:
    from arcmagickian.nlp.summarize import summarize
    from arcmagickian.nn.runtime import neural_summary
    from arcmagickian.train.checkpoint import load_effective
    from arcmagickian.train.models import SummaryModel, unigram_f1

    scores = []
    for record in held:
        if record.label != "good":
            continue
        found = neural_summary(workspace, record.text)
        if found is not None:
            predicted = found[0]
        else:
            learned = load_effective(workspace, "research")
            if learned is not None:
                predicted = SummaryModel.from_checkpoint(learned).summarize(record.text)
            else:
                predicted = summarize(record.text)
        scores.append(unigram_f1(predicted, record.reply))
    if not scores:
        return 1.0
    return sum(scores) / len(scores)


def _replay(workspace: Workspace, records: list[FeedbackRecord]) -> None:
    from arcmagickian.nn.runtime import load_minilm

    model = load_minilm(workspace)
    if model is not None:
        _replay_neural(workspace, model, records)
        return
    _replay_linear(workspace, records)


def _replay_linear(workspace: Workspace, records: list[FeedbackRecord]) -> None:
    checkpoint = load_effective(workspace, "research")
    ranker = SummaryModel.from_checkpoint(checkpoint) if checkpoint is not None else SummaryModel()
    for record in records:
        sentences = split_sentences(record.text)
        if not sentences:
            continue
        doc_counts: dict[str, int] = {}
        for sentence in sentences:
            for token in tokenize(sentence):
                doc_counts[token] = doc_counts.get(token, 0) + 1
        for index, sentence in enumerate(sentences):
            features = ranker._features(sentence, index, len(sentences), doc_counts)
            ranker.observe_features(features, _sentence_label(sentence, record))
    ranker.epoch = max(ranker.epoch, 1)
    save(workspace, ranker.to_checkpoint())


def _replay_neural(workspace: Workspace, model, records: list[FeedbackRecord]) -> None:
    from arcmagickian.nn.finetune import _fresh, _loss_and_grads, load_tune, save_tune

    import numpy as np

    tune = load_tune(workspace)
    if tune is None or tune.hidden != model.config.hidden_size:
        tune = _fresh(model, rank=0, lr=0.05)
    tune.lr = 0.05
    for record in records:
        for sentence in split_sentences(record.text):
            label = _sentence_label(sentence, record)
            _loss, grads = _loss_and_grads(model, tune, sentence, label)
            lr = np.float32(tune.lr)
            head = np.asarray(tune.head, dtype=np.float32)
            tune.head = (head - lr * grads["head"]).astype(np.float32).tolist()
            tune.bias = float(tune.bias - float(lr) * grads["bias"])
            if tune.lora is not None:
                for key in ("query_a", "query_b", "value_a", "value_b"):
                    current = np.asarray(tune.lora[key], dtype=np.float32)
                    tune.lora[key] = (current - lr * grads[key]).astype(np.float32).tolist()
            tune.step += 1
            del _loss
    save_tune(workspace, tune)


def _sentence_label(sentence: str, record: FeedbackRecord) -> float:
    tokens = set(tokenize(sentence))
    reply_tokens = set(tokenize(record.reply))
    if sentence and sentence in record.reply:
        kept = True
    elif tokens and reply_tokens:
        kept = len(tokens & reply_tokens) / len(tokens) >= 0.5
    else:
        kept = False
    if record.label == "good":
        return 1.0 if kept else 0.0
    return 0.0 if kept else 1.0


def _file(workspace: Workspace):
    return workspace.private_path("feedback", "feedback.jsonl")
