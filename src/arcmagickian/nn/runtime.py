"""Load a converted MiniLM from the workspace, or report that none is installed."""

from __future__ import annotations

from typing import TYPE_CHECKING

from arcmagickian.numeric import backend_name
from arcmagickian.workspace import Workspace

if TYPE_CHECKING:
    from arcmagickian.nn.minilm import MiniLM


def load_minilm(workspace: Workspace) -> "MiniLM | None":
    """Return the encoder when int8 weights are installed and NumPy is the backend.

    The pure-Python numeric backend does not run the 23 million-parameter
    network. Callers keep the count-based fallback in that case. NumPy is
    imported only after the backend check, so a CPU that cannot run NumPy
    never reaches this module's matmul code.
    """

    if backend_name() != "numpy":
        return None
    directory = workspace.private_path("weights", "minilm")
    required = ("meta.json", "model.int8.npz", "vocab.txt")
    if not all((directory / name).is_file() for name in required):
        return None
    from arcmagickian.nn.minilm import load_int8

    return load_int8(directory)


def load_active_encoder(workspace: Workspace) -> tuple["MiniLM", str] | None:
    """Student when one is installed, unless ``ARCMAGICKIAN_ENCODER=teacher``."""

    import os

    choice = os.environ.get("ARCMAGICKIAN_ENCODER", "auto").strip().lower() or "auto"
    if choice not in {"auto", "teacher", "student"}:
        choice = "auto"
    if choice != "teacher":
        from arcmagickian.nn.distill import load_student

        student = load_student(workspace)
        if student is not None:
            return student, "minilm-student"
    teacher = load_minilm(workspace)
    if teacher is None:
        return None
    return teacher, "minilm"


def neural_summary(workspace: Workspace, text: str) -> tuple[str, str] | None:
    """Return ``(summary, backend)`` when an encoder is installed."""

    found = load_active_encoder(workspace)
    if found is None:
        return None
    model, name = found
    from arcmagickian.nn.finetune import load_tune, rank_sentences

    tune = load_tune(workspace)
    summary = rank_sentences(model, text, tune, workspace=workspace)
    if not summary:
        return None
    if tune is not None and tune.hidden == model.config.hidden_size:
        name = f"{name}-head"
    return summary, name
