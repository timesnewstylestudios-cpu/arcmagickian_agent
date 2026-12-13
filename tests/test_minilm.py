"""NumPy MiniLM. The real 23M-parameter weights are not downloaded here."""

import numpy as np

from arcmagickian.agents.tasks import run_task
from arcmagickian.models import TaskKind, TaskSpec
from arcmagickian.nn.catalog import MINILM_L6
from arcmagickian.nn.minilm import convert_hf_state, load_int8, save_int8, tiny_minilm
from arcmagickian.nn.quantize import dequantize, quantize_symmetric
from arcmagickian.nn.safetensors import dump_safetensors, load_safetensors
from arcmagickian.nn.wordpiece import WordPiece
from arcmagickian.workspace import Workspace


def test_catalog_pins_an_open_minilm():
    assert MINILM_L6["license"] == "apache-2.0"
    assert MINILM_L6["revision"] == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    assert len(MINILM_L6["files"]["model.safetensors"]["sha256"]) == 64
    assert MINILM_L6["parameters"] < 25_000_000


def test_wordpiece_wraps_and_pads():
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "cat", "##s", "hunt"]
    tokenizer = WordPiece(vocab)
    ids, mask = tokenizer.encode("cats hunt", max_length=8)
    assert ids[0] == tokenizer.cls_id
    assert tokenizer.sep_id in ids
    assert len(ids) == 8
    assert mask[0] == 1
    assert mask[-1] == 0
    assert ids[1] == vocab.index("cat")
    assert ids[2] == vocab.index("##s")


def test_safetensors_round_trip(tmp_path):
    original = {"w": np.arange(6, dtype=np.float32).reshape(2, 3)}
    path = tmp_path / "w.safetensors"
    dump_safetensors(path, original)
    loaded = load_safetensors(path)
    assert loaded["w"].shape == (2, 3)
    assert np.allclose(loaded["w"], original["w"])


def test_int8_round_trip_keeps_direction():
    model, _tokenizer = tiny_minilm()
    values = model.weights["embeddings.word"]
    quantized, scale = quantize_symmetric(values)
    restored = dequantize(quantized, scale)
    assert quantized.dtype == np.int8
    assert float(np.max(np.abs(restored - values))) < 0.01


def test_tiny_forward_is_deterministic_and_masks_padding():
    model, tokenizer = tiny_minilm()
    ids, mask = tokenizer.encode("w5 w6", max_length=8)
    _, first = model.forward(np.asarray(ids), np.asarray(mask, dtype=np.float32))
    _, second = model.forward(np.asarray(ids), np.asarray(mask, dtype=np.float32))
    assert first.shape == (16,)
    assert np.allclose(first, second)
    flipped = np.array(mask, dtype=np.float32)
    flipped[-1] = 1.0
    _, changed = model.forward(np.asarray(ids), flipped)
    assert not np.allclose(first, changed)


def test_lora_on_the_last_layer_changes_the_vector():
    model, tokenizer = tiny_minilm()
    ids, mask = tokenizer.encode("w5", max_length=8)
    _, plain = model.forward(np.asarray(ids), np.asarray(mask, dtype=np.float32))
    left = np.zeros((16, 4), dtype=np.float32)
    right = np.zeros((4, 16), dtype=np.float32)
    # A constant column is in the null space of layer-normed states.
    left[0, 0] = 3.0
    right[0, 0] = 3.0
    _, adapted = model.forward(
        np.asarray(ids),
        np.asarray(mask, dtype=np.float32),
        lora={"query": (left, right)},
    )
    assert not np.allclose(plain, adapted)


def test_int8_bundle_reloads(tmp_path):
    model, _tokenizer = tiny_minilm()
    text_ids, mask = model.tokenizer.encode("w5 w6", max_length=8)
    _, expected = model.forward(np.asarray(text_ids), np.asarray(mask, dtype=np.float32))
    save_int8(tmp_path / "bundle", model)
    loaded = load_int8(tmp_path / "bundle")
    assert loaded.weights["embeddings.word"].dtype == np.int8
    _, got = loaded.forward(np.asarray(text_ids), np.asarray(mask, dtype=np.float32))
    cosine = float(np.dot(expected, got) / (np.linalg.norm(expected) * np.linalg.norm(got)))
    assert cosine > 0.99


def test_hf_name_conversion_builds_a_runnable_model():
    model, tokenizer = tiny_minilm()
    config = model.config
    tensors = {
        "bert.embeddings.word_embeddings.weight": model.weights["embeddings.word"],
        "embeddings.position_embeddings.weight": model.weights["embeddings.position"],
        "embeddings.token_type_embeddings.weight": model.weights["embeddings.type"],
        "embeddings.LayerNorm.weight": model.weights["embeddings.norm.weight"],
        "embeddings.LayerNorm.bias": model.weights["embeddings.norm.bias"],
        "encoder.layer.0.attention.self.query.weight": model.weights["layer.0.query.weight"],
        "encoder.layer.0.attention.self.query.bias": model.weights["layer.0.query.bias"],
        "encoder.layer.0.attention.self.key.weight": model.weights["layer.0.key.weight"],
        "encoder.layer.0.attention.self.key.bias": model.weights["layer.0.key.bias"],
        "encoder.layer.0.attention.self.value.weight": model.weights["layer.0.value.weight"],
        "encoder.layer.0.attention.self.value.bias": model.weights["layer.0.value.bias"],
        "encoder.layer.0.attention.output.dense.weight": model.weights["layer.0.attention.out.weight"],
        "encoder.layer.0.attention.output.dense.bias": model.weights["layer.0.attention.out.bias"],
        "encoder.layer.0.attention.output.LayerNorm.weight": model.weights["layer.0.attention.norm.weight"],
        "encoder.layer.0.attention.output.LayerNorm.bias": model.weights["layer.0.attention.norm.bias"],
        "encoder.layer.0.intermediate.dense.weight": model.weights["layer.0.ffn.up.weight"],
        "encoder.layer.0.intermediate.dense.bias": model.weights["layer.0.ffn.up.bias"],
        "encoder.layer.0.output.dense.weight": model.weights["layer.0.ffn.down.weight"],
        "encoder.layer.0.output.dense.bias": model.weights["layer.0.ffn.down.bias"],
        "encoder.layer.0.output.LayerNorm.weight": model.weights["layer.0.ffn.norm.weight"],
        "encoder.layer.0.output.LayerNorm.bias": model.weights["layer.0.ffn.norm.bias"],
    }
    converted = convert_hf_state(tensors, config)
    rebuilt = type(model)(config, converted, tokenizer)
    ids, mask = tokenizer.encode("w5", max_length=8)
    _, left = model.forward(np.asarray(ids), np.asarray(mask, dtype=np.float32))
    _, right = rebuilt.forward(np.asarray(ids), np.asarray(mask, dtype=np.float32))
    assert np.allclose(left, right)


def test_research_uses_minilm_when_weights_are_installed(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "numpy")
    from arcmagickian import numeric

    numeric.reset()
    workspace = Workspace(tmp_path / "ws")
    model, _tokenizer = tiny_minilm()
    # The tiny vocab has no English words, so every piece is [UNK]. The
    # encoder still has to run and return original sentences.
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "cats", "sleep", "hunt"]
    vocab.extend(f"w{index}" for index in range(len(vocab), 32))
    model.tokenizer = WordPiece(vocab)
    save_int8(workspace.private_path("weights", "minilm"), model)
    text = "Cats sleep. Cats hunt. A short note."
    result = run_task(
        workspace,
        TaskSpec(id="n1", kind=TaskKind.research, text=text),
        agent="research1",
    )
    assert result.ok is True
    assert result.data["summary_backend"] == "minilm"
    assert "Cats" in result.summary
    numeric.reset()


def test_research_without_weights_stays_on_the_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCMAGICKIAN_FORCE_BACKEND", "python")
    from arcmagickian import numeric

    numeric.reset()
    workspace = Workspace(tmp_path / "ws")
    result = run_task(
        workspace,
        TaskSpec(id="n2", kind=TaskKind.research, text="Cats sleep. Cats hunt."),
        agent="research1",
    )
    assert result.ok is True
    assert result.data["summary_backend"] in {"linear", "frequency"}
    meta = workspace.private_path("weights", "minilm", "meta.json")
    assert not meta.exists()
    numeric.reset()
