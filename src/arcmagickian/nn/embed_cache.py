"""Cache one embedding per text and model. Disk and file count stay bounded."""

from __future__ import annotations

import hashlib
import io

import numpy as np

from arcmagickian.workspace import Workspace

MAX_FILES = 256
MAX_BYTES = 8_000_000


def model_id(model) -> str:
    """Identity changes when the width, depth, vocab, or first embedding row changes."""

    row = np.asarray(model.weights["embeddings.word"][0])
    if row.dtype == np.int8:
        row = row.astype(np.float32)
    digest = hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()[:12]
    config = model.config
    return f"h{config.hidden_size}-l{config.num_layers}-v{config.vocab_size}-{digest}"


def cached_embed(workspace: Workspace, model, text: str, *, max_files: int = MAX_FILES, max_bytes: int = MAX_BYTES) -> np.ndarray:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    directory = workspace.private_path("cache", "embeddings", model_id(model))
    path = directory / f"{digest}.npy"
    if path.is_file():
        vector = np.load(path)
        path.touch()
        return np.asarray(vector, dtype=np.float32)
    vector = np.asarray(model.embed_text(text), dtype=np.float32)
    directory.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    np.save(buffer, vector)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(buffer.getvalue())
    partial.replace(path)
    _trim(directory, max_files=max_files, max_bytes=max_bytes)
    return vector


def _trim(directory, *, max_files: int, max_bytes: int) -> None:
    files = [path for path in directory.glob("*.npy") if path.is_file()]
    files.sort(key=lambda path: path.stat().st_mtime)
    total = sum(path.stat().st_size for path in files)
    while files and (len(files) > max_files or total > max_bytes):
        oldest = files.pop(0)
        total -= oldest.stat().st_size
        oldest.unlink(missing_ok=True)
