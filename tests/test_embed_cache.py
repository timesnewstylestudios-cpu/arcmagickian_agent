"""Embedding cache keys, invalidation, and the size cap."""

import numpy as np

from arcmagickian.nn.embed_cache import cached_embed, model_id
from arcmagickian.nn.minilm import tiny_minilm
from arcmagickian.workspace import Workspace


def test_cache_reuses_text_and_drops_old_files(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "numpy")
    from arcmagickian import numeric

    numeric.reset()
    model, _tokenizer = tiny_minilm()
    workspace = Workspace(tmp_path / "ws")
    first = cached_embed(workspace, model, "w5 w6", max_files=2)
    second = cached_embed(workspace, model, "w5 w6", max_files=2)
    assert np.allclose(first, second)
    directory = workspace.private_path("cache", "embeddings", model_id(model))
    assert len(list(directory.glob("*.npy"))) == 1
    cached_embed(workspace, model, "w7", max_files=2)
    cached_embed(workspace, model, "w8", max_files=2)
    names = list(directory.glob("*.npy"))
    assert len(names) == 2
    model.weights["embeddings.word"] = model.weights["embeddings.word"] + np.float32(0.01)
    other = workspace.private_path("cache", "embeddings", model_id(model))
    assert other != directory
    numeric.reset()
