"""Distil the installed MiniLM into a smaller encoder.

The student is the same architecture with fewer layers and a smaller hidden
size. Training matches the teacher's mean-pooled embedding with mean squared
error. A linear map absorbs the width change. Token embeddings and the last
feed-forward bias are updated on the CPU with NumPy. The teacher is unchanged.

The real student is 2 layers and hidden size 128, about 30 times fewer
multiply-adds than the 6-layer width-384 teacher. On the N4020 that is
several times faster per sentence; small matrices do not reach the full
operation-count ratio. Tests use a tiny pair so CI never loads the 23 million
parameter teacher.
"""

from __future__ import annotations

import json
import math
import time
from importlib import resources
from pathlib import Path

import numpy as np

from arcmagickian.errors import ValidationFailure
from arcmagickian.nn.minilm import MiniLM, MiniLMConfig, _random_layer, save_int8
from arcmagickian.nn.runtime import load_minilm
from arcmagickian.workspace import Workspace

STUDENT_LAYERS = 2
STUDENT_HIDDEN = 128
STUDENT_HEADS = 4
STUDENT_INTERMEDIATE = 256


def distill(
    workspace: Workspace,
    *,
    epochs: int = 1,
    texts: list[str] | None = None,
    teacher: MiniLM | None = None,
    hidden: int = STUDENT_HIDDEN,
    layers: int = STUDENT_LAYERS,
    lr: float = 0.05,
) -> dict:
    if epochs < 1:
        raise ValidationFailure("epochs must be >= 1. Example: arcmagickian distill --workspace ./ws --epochs 1")
    source = teacher if teacher is not None else load_minilm(workspace)
    if source is None:
        raise ValidationFailure(
            "install the MiniLM teacher before distilling. "
            "Example: arcmagickian download-weights --workspace ./ws --model minilm-l6-v2"
        )
    if hidden < 4 or hidden % 2 != 0:
        raise ValidationFailure("student hidden size must be an even number >= 4")
    if layers < 1:
        raise ValidationFailure("student layers must be >= 1")
    rows = texts if texts is not None else collect_texts(workspace)
    if not rows:
        raise ValidationFailure("no text to distil. Add a .txt file or use the bundled research corpus.")
    student, mapping = build_student(source, hidden=hidden, layers=layers)
    before = _mean_cosine(source, student, mapping, rows[:8])
    started = time.perf_counter()
    for _epoch in range(epochs):
        for text in rows:
            _step(source, student, mapping, text, lr)
    trained_seconds = time.perf_counter() - started
    after = _mean_cosine(source, student, mapping, rows[:8])
    speed = _speed(source, student, rows[:4])
    _publish(workspace, student, mapping)
    report = {
        "teacher_parameters": _count(source),
        "student_parameters": _count(student),
        "student_layers": student.config.num_layers,
        "student_hidden": student.config.hidden_size,
        "texts": len(rows),
        "epochs": epochs,
        "train_seconds": round(trained_seconds, 4),
        "cosine_before": round(before, 4),
        "cosine_after": round(after, 4),
        "teacher_ms": speed["teacher_ms"],
        "student_ms": speed["student_ms"],
        "speedup": speed["speedup"],
    }
    path = workspace.private_path("weights", "minilm-student", "report.json")
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    return report


def build_student(teacher: MiniLM, *, hidden: int, layers: int) -> tuple[MiniLM, np.ndarray]:
    """A smaller encoder. Embeddings start as a down-projection of the teacher."""

    teacher_width = teacher.config.hidden_size
    heads = 2 if hidden < 32 else STUDENT_HEADS
    while hidden % heads != 0:
        heads //= 2
    intermediate = max(hidden * 2, 8)
    config = MiniLMConfig(
        vocab_size=teacher.config.vocab_size,
        hidden_size=hidden,
        num_layers=layers,
        num_heads=heads,
        intermediate_size=intermediate,
        max_position_embeddings=teacher.config.max_position_embeddings,
        max_seq=min(teacher.config.max_seq, teacher.config.max_position_embeddings),
        layer_norm_eps=teacher.config.layer_norm_eps,
        pad_token_id=teacher.config.pad_token_id,
    )
    rng = np.random.default_rng(1)
    down = rng.normal(0, 1.0 / math.sqrt(teacher_width), (teacher_width, hidden)).astype(np.float32)
    weights: dict[str, np.ndarray] = {
        "embeddings.word": teacher._matrix("embeddings.word") @ down,
        "embeddings.position": _fit_rows(teacher._matrix("embeddings.position"), hidden, rng),
        "embeddings.type": _fit_rows(teacher._matrix("embeddings.type"), hidden, rng),
        "embeddings.norm.weight": np.ones(hidden, dtype=np.float32),
        "embeddings.norm.bias": np.zeros(hidden, dtype=np.float32),
    }
    for index in range(layers):
        weights.update(_random_layer(rng, index, hidden, intermediate))
    mapping = rng.normal(0, 1.0 / math.sqrt(hidden), (hidden, teacher_width)).astype(np.float32)
    return MiniLM(config, weights, teacher.tokenizer), mapping


def load_student(workspace: Workspace) -> MiniLM | None:
    from arcmagickian.numeric import backend_name

    if backend_name() != "numpy":
        return None
    directory = workspace.private_path("weights", "minilm-student")
    required = ("meta.json", "model.int8.npz", "vocab.txt", "map.npz")
    if not all((directory / name).is_file() for name in required):
        return None
    from arcmagickian.nn.minilm import load_int8

    return load_int8(directory)


def collect_texts(workspace: Workspace, *, limit: int = 48) -> list[str]:
    found: list[str] = []
    try:
        raw = resources.files("arcmagickian.data.corpus").joinpath("research.jsonl").read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        raw = ""
    for line in raw.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        text = str(item.get("text", "")).strip()
        if text:
            found.append(text[:500])
    for relative in workspace.list_files("."):
        if len(found) >= limit:
            break
        if not relative.endswith(".txt"):
            continue
        try:
            text = workspace.read_text(relative).strip()
        except (OSError, ValueError):
            continue
        if text:
            found.append(text[:500])
    return found[:limit]


def _step(teacher: MiniLM, student: MiniLM, mapping: np.ndarray, text: str, lr: float) -> None:
    target = teacher.embed_text(text)
    ids, mask = student.tokenizer.encode(text, max_length=student.config.max_seq)
    pooled = student.embed_text(text)
    predicted = pooled @ mapping
    error = predicted - target
    mapping -= np.float32(lr) * np.outer(pooled, error) / np.float32(max(target.shape[0], 1))
    grad = mapping @ error
    used = [token for token, bit in zip(ids, mask) if bit]
    if not used:
        return
    step = (np.float32(lr) * grad / np.float32(len(used))).astype(np.float32)
    table = student.weights["embeddings.word"]
    for token in set(used):
        table[token] = table[token] - step
    last = f"layer.{student.config.num_layers - 1}.ffn.down.bias"
    student.weights[last] = student.weights[last] - step


def _mean_cosine(teacher: MiniLM, student: MiniLM, mapping: np.ndarray, texts: list[str]) -> float:
    scores = []
    for text in texts:
        left = student.embed_text(text) @ mapping
        right = teacher.embed_text(text)
        scores.append(_cosine(left, right))
    if not scores:
        return 0.0
    return float(sum(scores) / len(scores))


def _speed(teacher: MiniLM, student: MiniLM, texts: list[str]) -> dict[str, float]:
    sample = texts or ["w5"]
    repeats = 3

    def measure(model: MiniLM) -> float:
        started = time.perf_counter()
        for _ in range(repeats):
            for text in sample:
                model.embed_text(text)
        return (time.perf_counter() - started) * 1000.0 / (repeats * len(sample))

    teacher_ms = measure(teacher)
    student_ms = measure(student)
    speedup = teacher_ms / student_ms if student_ms > 0 else 1.0
    return {
        "teacher_ms": round(teacher_ms, 3),
        "student_ms": round(student_ms, 3),
        "speedup": round(speedup, 3),
    }


def _publish(workspace: Workspace, student: MiniLM, mapping: np.ndarray) -> None:
    final = workspace.private_path("weights", "minilm-student")
    staging = workspace.private_path("weights", "minilm-student.staging")
    if staging.exists():
        import shutil

        shutil.rmtree(staging)
    save_int8(staging, student)
    np.savez_compressed(staging / "map.npz", mapping=np.asarray(mapping, dtype=np.float32))
    if final.exists():
        import shutil

        backup = workspace.private_path("weights", "minilm-student.bak")
        if backup.exists():
            shutil.rmtree(backup)
        final.rename(backup)
        staging.rename(final)
        shutil.rmtree(backup, ignore_errors=True)
    else:
        staging.rename(final)


def _fit_rows(matrix: np.ndarray, hidden: int, rng: np.random.Generator) -> np.ndarray:
    width = matrix.shape[1]
    down = rng.normal(0, 1.0 / math.sqrt(width), (width, hidden)).astype(np.float32)
    return (np.asarray(matrix, dtype=np.float32) @ down).astype(np.float32)


def _count(model: MiniLM) -> int:
    return int(sum(int(np.asarray(value).size) for value in model.weights.values()))


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom == 0:
        return 0.0
    return float(np.dot(left, right) / denom)


def register_distill(sub) -> None:
    import argparse

    command = sub.add_parser(
        "distill",
        help="Train a smaller MiniLM student from the installed teacher.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    command.example = "arcmagickian distill --workspace ./ws --epochs 1"
    command.add_argument("--workspace", required=True)
    command.add_argument("--epochs", type=int, default=1)
    command.set_defaults(func=cmd_distill)
    command.epilog = "Examples:\n  arcmagickian distill --workspace ./ws --epochs 1"


def cmd_distill(args) -> int:
    report = distill(Workspace(args.workspace), epochs=args.epochs)
    print(f"student_parameters: {report['student_parameters']}")
    print(f"teacher_parameters: {report['teacher_parameters']}")
    print(f"cosine_before: {report['cosine_before']:.4f}")
    print(f"cosine_after: {report['cosine_after']:.4f}")
    print(f"speedup: {report['speedup']:.3f}")
    print("path: .arcmagickian/weights/minilm-student")
    return 0
