"""A tiny GRU summariser trained from scratch in NumPy.

Hidden size 16 and a few dozen vocabulary rows are small enough for the
N4020, and too small to write reliable abstracts. After a handful of JSONL
rows the output is often a short echo of frequent words. Research uses it
only when a generated summary shares a token with the source. Otherwise it
keeps the extractive summary. That is the honest quality bar, not a claim
that this replaces the extractive ranker.
"""

from __future__ import annotations

import json
from importlib import resources

from arcmagickian.errors import ValidationFailure
from arcmagickian.textutil import tokenize
from arcmagickian.workspace import Workspace

_HIDDEN = 16
_MAX_TOKENS = 12
_VOCAB_CAP = 80


def train_abstractive(workspace: Workspace, rows: list[dict], *, epochs: int = 1, lr: float = 0.2) -> dict:
    if epochs < 1:
        raise ValidationFailure("epochs must be >= 1")
    pairs = [(tokenize(str(row.get("text", "")))[:_MAX_TOKENS], tokenize(str(row.get("summary", "")))[:_MAX_TOKENS]) for row in rows]
    pairs = [(src, dst) for src, dst in pairs if src and dst]
    if not pairs:
        rows = _bundled_rows()
        pairs = [(tokenize(str(row["text"]))[:_MAX_TOKENS], tokenize(str(row["summary"]))[:_MAX_TOKENS]) for row in rows]
        pairs = [(src, dst) for src, dst in pairs if src and dst]
    if not pairs:
        raise ValidationFailure("abstractive training needs text and summary fields")
    vocab = _vocab(pairs)
    model = _init(len(vocab))
    index = {token: i for i, token in enumerate(vocab)}
    for _epoch in range(epochs):
        for source, target in pairs:
            _teacher_force(model, [index.get(token, 1) for token in source], [index.get(token, 1) for token in target], lr)
    _save(workspace, model, vocab)
    return {"vocab": len(vocab), "epochs": epochs, "rows": len(pairs), "hidden": _HIDDEN}


def generate(workspace: Workspace, text: str) -> str | None:
    from arcmagickian.numeric import backend_name

    if backend_name() != "numpy":
        return None
    import numpy as np
    loaded = _load(workspace)
    if loaded is None:
        return None
    model, vocab = loaded
    index = {token: i for i, token in enumerate(vocab)}
    source = [index.get(token, 1) for token in tokenize(text)[:_MAX_TOKENS]]
    if not source:
        return None
    hidden = np.zeros(_HIDDEN, dtype=np.float32)
    for token in source:
        hidden = _gru(hidden, model["embed"][token], model)
    produced = []
    token = index.get(vocab[2], 2) if len(vocab) > 2 else 1
    for _ in range(_MAX_TOKENS):
        hidden = _gru(hidden, model["embed"][token], model)
        logits = model["out"] @ hidden
        token = int(np.argmax(logits))
        if token <= 1:
            break
        produced.append(vocab[token])
    summary = " ".join(produced)
    if not _grounded(summary, text):
        return None
    return summary


def _grounded(summary: str, source: str) -> bool:
    made = set(tokenize(summary))
    origin = set(tokenize(source))
    return bool(made & origin)


def _teacher_force(model: dict, source: list[int], target: list[int], lr: float) -> None:
    import numpy as np

    hidden = np.zeros(_HIDDEN, dtype=np.float32)
    for token in source:
        hidden = _gru(hidden, model["embed"][token], model)
    for token in target:
        logits = model["out"] @ hidden
        probs = _softmax(logits)
        grad_logits = probs
        grad_logits[token] -= 1.0
        model["out"] -= np.float32(lr) * np.outer(grad_logits, hidden)
        grad_h = model["out"].T @ grad_logits
        # Nudge the embedding of the target token along the hidden gradient.
        model["embed"][token] -= np.float32(lr) * grad_h[: model["embed"].shape[1]] * 0.1
        hidden = _gru(hidden, model["embed"][token], model)


def _gru(hidden, token, model: dict):
    import numpy as np

    update = _sigmoid(model["wz"] @ token + model["uz"] @ hidden)
    reset = _sigmoid(model["wr"] @ token + model["ur"] @ hidden)
    candidate = np.tanh(model["wh"] @ token + model["uh"] @ (reset * hidden))
    return ((1.0 - update) * hidden + update * candidate).astype(np.float32)


def _init(vocab: int) -> dict:
    import numpy as np

    rng = np.random.default_rng(0)
    scale = 0.1
    return {
        "embed": rng.normal(0, scale, (vocab, _HIDDEN)).astype(np.float32),
        "wz": rng.normal(0, scale, (_HIDDEN, _HIDDEN)).astype(np.float32),
        "uz": rng.normal(0, scale, (_HIDDEN, _HIDDEN)).astype(np.float32),
        "wr": rng.normal(0, scale, (_HIDDEN, _HIDDEN)).astype(np.float32),
        "ur": rng.normal(0, scale, (_HIDDEN, _HIDDEN)).astype(np.float32),
        "wh": rng.normal(0, scale, (_HIDDEN, _HIDDEN)).astype(np.float32),
        "uh": rng.normal(0, scale, (_HIDDEN, _HIDDEN)).astype(np.float32),
        "out": rng.normal(0, scale, (vocab, _HIDDEN)).astype(np.float32),
    }


def _vocab(pairs: list[tuple[list[str], list[str]]]) -> list[str]:
    counts: dict[str, int] = {}
    for source, target in pairs:
        for token in source + target:
            counts[token] = counts.get(token, 0) + 1
    ranked = sorted(counts, key=lambda token: (-counts[token], token))[: _VOCAB_CAP - 3]
    return ["<pad>", "<unk>", "<bos>", *ranked]


def _softmax(values):
    import numpy as np

    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _sigmoid(values):
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.clip(values, -20, 20)))


def _save(workspace: Workspace, model: dict, vocab: list[str]) -> None:
    import numpy as np

    path = workspace.private_path("checkpoints", "abstractive.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name("abstractive.npz.partial")
    with staging.open("wb") as handle:
        np.savez_compressed(handle, vocab=np.array(vocab), **model)
    staging.replace(path)


def _load(workspace: Workspace):
    import numpy as np

    path = workspace.private_path("checkpoints", "abstractive.npz")
    if not path.is_file():
        return None
    store = np.load(path, allow_pickle=False)
    model = {key: np.asarray(store[key], dtype=np.float32) for key in ("embed", "wz", "uz", "wr", "ur", "wh", "uh", "out")}
    vocab = [str(token) for token in store["vocab"].tolist()]
    return model, vocab


def _bundled_rows() -> list[dict]:
    try:
        raw = resources.files("arcmagickian.data.corpus").joinpath("research.jsonl").read_text(encoding="utf-8")
    except OSError:
        return []
    rows = []
    for line in raw.splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def register_abstractive(sub) -> None:
    import argparse

    command = sub.add_parser(
        "train-abstractive",
        help="Train the tiny GRU summariser. It falls back to extractive output when weak.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.example = "arcmagickian train-abstractive --workspace ./ws --epochs 1"
    command.add_argument("--workspace", required=True)
    command.add_argument("--data", default="", help="JSONL with text and summary. The bundled corpus is the default.")
    command.add_argument("--epochs", type=int, default=1)
    command.set_defaults(func=cmd_abstractive)
    command.epilog = "Examples:\n  arcmagickian train-abstractive --workspace ./ws --epochs 1"


def cmd_abstractive(args) -> int:
    from pathlib import Path

    rows = []
    if args.data:
        for line in Path(args.data).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    report = train_abstractive(Workspace(args.workspace), rows, epochs=args.epochs)
    print(f"vocab: {report['vocab']}")
    print(f"rows: {report['rows']}")
    print(f"hidden: {report['hidden']}")
    print("path: .arcmagickian/checkpoints/abstractive.npz")
    print("quality: short and often weak; research keeps the extractive summary when the words are not in the source")
    return 0
