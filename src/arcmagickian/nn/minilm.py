"""MiniLM encoder in NumPy.

``sentence-transformers/all-MiniLM-L6-v2`` is a 6-layer Bert (hidden 384,
about 22.7 million parameters, Apache-2.0). This module runs that
architecture, or a smaller config with the same math, without PyTorch.

Weights are per-tensor symmetric int8. One matrix is dequantized for each
matmul and then dropped. Sequence length defaults to 64 so a forward pass
stays in the tens of megabytes. A full T5-small seq2seq is about 60 million
parameters and is not run here; summaries are neural extractive rankings
over this encoder, which is the speed that fits a 1.1 GHz dual-core CPU.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from arcmagickian.nn.quantize import dequantize, quantize_symmetric
from arcmagickian.nn.wordpiece import WordPiece

_HF_NAMES = {
    "embeddings.word": "embeddings.word_embeddings.weight",
    "embeddings.position": "embeddings.position_embeddings.weight",
    "embeddings.type": "embeddings.token_type_embeddings.weight",
    "embeddings.norm.weight": "embeddings.LayerNorm.weight",
    "embeddings.norm.bias": "embeddings.LayerNorm.bias",
}


@dataclass(frozen=True)
class MiniLMConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    intermediate_size: int
    max_position_embeddings: int
    max_seq: int = 64
    layer_norm_eps: float = 1e-12
    pad_token_id: int = 0

    def to_dict(self) -> dict[str, int | float]:
        return {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "intermediate_size": self.intermediate_size,
            "max_position_embeddings": self.max_position_embeddings,
            "max_seq": self.max_seq,
            "layer_norm_eps": self.layer_norm_eps,
            "pad_token_id": self.pad_token_id,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MiniLMConfig":
        return cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=int(data["hidden_size"]),
            num_layers=int(data["num_layers"]),
            num_heads=int(data["num_heads"]),
            intermediate_size=int(data["intermediate_size"]),
            max_position_embeddings=int(data["max_position_embeddings"]),
            max_seq=int(data.get("max_seq", 64)),
            layer_norm_eps=float(data.get("layer_norm_eps", 1e-12)),
            pad_token_id=int(data.get("pad_token_id", 0)),
        )


class MiniLM:
    """One encoder. ``weights`` maps a short name to a float32 matrix."""

    def __init__(
        self,
        config: MiniLMConfig,
        weights: dict[str, np.ndarray],
        tokenizer: WordPiece,
        scales: dict[str, float] | None = None,
    ) -> None:
        if config.hidden_size % config.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.config = config
        self.weights = weights
        self.scales = scales or {}
        self.tokenizer = tokenizer

    def embed_text(self, text: str) -> np.ndarray:
        """Mean-pooled embedding, shape ``(hidden,)``."""

        ids, mask = self.tokenizer.encode(text, max_length=self.config.max_seq)
        _, pooled = self.forward(np.asarray(ids, dtype=np.int64), np.asarray(mask, dtype=np.float32))
        return pooled

    def rank_sentences(self, text: str, *, max_sentences: int = 3, workspace=None) -> str:
        """Keep the sentences closest to the document embedding, in original order."""

        from arcmagickian.nlp.summarize import split_sentences

        sentences = split_sentences(text)
        if len(sentences) <= max_sentences:
            return " ".join(sentences)
        vectors = [_embed_for_rank(self, sentence, workspace) for sentence in sentences]
        document = np.mean(np.stack(vectors, axis=0), axis=0)
        scores = [_cosine(vector, document) for vector in vectors]
        chosen = sorted(range(len(sentences)), key=lambda index: scores[index], reverse=True)[:max_sentences]
        chosen.sort()
        return " ".join(sentences[index] for index in chosen)

    def forward(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        *,
        lora: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return token states ``(seq, hidden)`` and the mean-pooled vector."""

        config = self.config
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        mask = np.asarray(attention_mask, dtype=np.float32).reshape(-1)
        if ids.shape[0] != mask.shape[0]:
            raise ValueError("input_ids and attention_mask must have the same length")
        if ids.shape[0] > config.max_position_embeddings:
            raise ValueError("sequence is longer than max_position_embeddings")
        hidden = self.prefix_states(ids, mask)
        hidden = self._layer(hidden, mask, config.num_layers - 1, lora)
        denom = float(mask.sum())
        if denom <= 0:
            pooled = np.zeros((config.hidden_size,), dtype=np.float32)
        else:
            pooled = (hidden * mask[:, None]).sum(axis=0) / np.float32(denom)
        return hidden, pooled.astype(np.float32)

    def prefix_states(self, input_ids: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
        """States entering the last layer. Earlier layers stay frozen during a LoRA step."""

        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        mask = np.asarray(attention_mask, dtype=np.float32).reshape(-1)
        positions = np.arange(ids.shape[0], dtype=np.int64)
        hidden = self._embed(ids, positions)
        for layer in range(self.config.num_layers - 1):
            hidden = self._layer(hidden, mask, layer, None)
        return hidden

    def _matrix(self, name: str) -> np.ndarray:
        """Dequantize one tensor. The int8 copy stays; the float32 matrix is temporary."""

        value = self.weights[name]
        if value.dtype == np.int8:
            return dequantize(value, self.scales[name])
        return np.asarray(value, dtype=np.float32)

    def _embed(self, ids: np.ndarray, positions: np.ndarray) -> np.ndarray:
        words = self._matrix("embeddings.word")[ids]
        positions_table = self._matrix("embeddings.position")[positions]
        types = self._matrix("embeddings.type")[np.zeros_like(ids)]
        hidden = words + positions_table + types
        return _layer_norm(
            hidden,
            self._matrix("embeddings.norm.weight"),
            self._matrix("embeddings.norm.bias"),
            self.config.layer_norm_eps,
        )

    def _layer(
        self,
        hidden: np.ndarray,
        mask: np.ndarray,
        index: int,
        lora: dict[str, tuple[np.ndarray, np.ndarray]] | None,
    ) -> np.ndarray:
        prefix = f"layer.{index}."
        attended = _attention(
            hidden,
            self._matrix(prefix + "query.weight"),
            self._matrix(prefix + "query.bias"),
            self._matrix(prefix + "key.weight"),
            self._matrix(prefix + "key.bias"),
            self._matrix(prefix + "value.weight"),
            self._matrix(prefix + "value.bias"),
            self._matrix(prefix + "attention.out.weight"),
            self._matrix(prefix + "attention.out.bias"),
            self.config.num_heads,
            mask,
            None if lora is None else lora.get("query"),
            None if lora is None else lora.get("value"),
        )
        hidden = _layer_norm(
            hidden + attended,
            self._matrix(prefix + "attention.norm.weight"),
            self._matrix(prefix + "attention.norm.bias"),
            self.config.layer_norm_eps,
        )
        mid = hidden @ self._matrix(prefix + "ffn.up.weight").T + self._matrix(prefix + "ffn.up.bias")
        mid = _gelu(mid)
        fed = mid @ self._matrix(prefix + "ffn.down.weight").T + self._matrix(prefix + "ffn.down.bias")
        return _layer_norm(
            hidden + fed,
            self._matrix(prefix + "ffn.norm.weight"),
            self._matrix(prefix + "ffn.norm.bias"),
            self.config.layer_norm_eps,
        )


def tiny_minilm(*, seed: int = 0) -> tuple[MiniLM, WordPiece]:
    """A 1-layer network with a 32-word vocab, for tests."""

    config = MiniLMConfig(
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        intermediate_size=32,
        max_position_embeddings=16,
        max_seq=8,
    )
    rng = np.random.default_rng(seed)
    weights: dict[str, np.ndarray] = {
        "embeddings.word": rng.normal(0, 0.02, (32, 16)).astype(np.float32),
        "embeddings.position": rng.normal(0, 0.02, (16, 16)).astype(np.float32),
        "embeddings.type": rng.normal(0, 0.02, (2, 16)).astype(np.float32),
        "embeddings.norm.weight": np.ones(16, dtype=np.float32),
        "embeddings.norm.bias": np.zeros(16, dtype=np.float32),
    }
    weights.update(_random_layer(rng, 0, 16, 32))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab.extend(f"w{index}" for index in range(len(vocab), 32))
    tokenizer = WordPiece(vocab)
    return MiniLM(config, weights, tokenizer), tokenizer


def save_int8(directory: Path, model: MiniLM) -> None:
    """Write ``meta.json``, ``model.int8.npz`` and ``vocab.txt``."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    scales: dict[str, float] = {}
    for name, value in model.weights.items():
        quantized, scale = quantize_symmetric(value)
        key = name.replace(".", "__")
        arrays[key] = quantized
        scales[name] = scale
    np.savez_compressed(directory / "model.int8.npz", **arrays)
    meta = {
        "format": "arcmagickian-minilm-int8-v1",
        "config": model.config.to_dict(),
        "scales": scales,
    }
    # Byte writes keep LF on Windows. Path.write_text would turn hashes into CRLF.
    (directory / "meta.json").write_bytes((json.dumps(meta, indent=2) + "\n").encode("utf-8"))
    (directory / "vocab.txt").write_bytes(("\n".join(model.tokenizer.vocab) + "\n").encode("utf-8"))


def load_int8(directory: Path) -> MiniLM:
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != "arcmagickian-minilm-int8-v1":
        raise ValueError("not an arcmagickian MiniLM int8 bundle")
    config = MiniLMConfig.from_dict(meta["config"])
    store = np.load(directory / "model.int8.npz")
    weights: dict[str, np.ndarray] = {}
    scales: dict[str, float] = {}
    for name, scale in meta["scales"].items():
        key = name.replace(".", "__")
        weights[name] = np.asarray(store[key], dtype=np.int8)
        scales[name] = float(scale)
    tokenizer = WordPiece.from_vocab_file(directory / "vocab.txt")
    return MiniLM(config, weights, tokenizer, scales)


def convert_hf_state(tensors: dict[str, np.ndarray], config: MiniLMConfig) -> dict[str, np.ndarray]:
    """Map a Bert safetensors dict onto the short names this module uses."""

    lookup = {}
    for name, value in tensors.items():
        bare = name[5:] if name.startswith("bert.") else name
        lookup[bare] = value
    weights: dict[str, np.ndarray] = {}
    for short, hf_name in _HF_NAMES.items():
        weights[short] = np.asarray(lookup[hf_name], dtype=np.float32)
    for layer in range(config.num_layers):
        base = f"encoder.layer.{layer}."
        prefix = f"layer.{layer}."
        pairs = {
            "query.weight": "attention.self.query.weight",
            "query.bias": "attention.self.query.bias",
            "key.weight": "attention.self.key.weight",
            "key.bias": "attention.self.key.bias",
            "value.weight": "attention.self.value.weight",
            "value.bias": "attention.self.value.bias",
            "attention.out.weight": "attention.output.dense.weight",
            "attention.out.bias": "attention.output.dense.bias",
            "attention.norm.weight": "attention.output.LayerNorm.weight",
            "attention.norm.bias": "attention.output.LayerNorm.bias",
            "ffn.up.weight": "intermediate.dense.weight",
            "ffn.up.bias": "intermediate.dense.bias",
            "ffn.down.weight": "output.dense.weight",
            "ffn.down.bias": "output.dense.bias",
            "ffn.norm.weight": "output.LayerNorm.weight",
            "ffn.norm.bias": "output.LayerNorm.bias",
        }
        for short, suffix in pairs.items():
            weights[prefix + short] = np.asarray(lookup[base + suffix], dtype=np.float32)
    return weights


def _random_layer(rng: np.random.Generator, index: int, hidden: int, intermediate: int) -> dict[str, np.ndarray]:
    prefix = f"layer.{index}."
    made: dict[str, np.ndarray] = {}
    for name, shape in (
        ("query.weight", (hidden, hidden)),
        ("key.weight", (hidden, hidden)),
        ("value.weight", (hidden, hidden)),
        ("attention.out.weight", (hidden, hidden)),
        ("ffn.up.weight", (intermediate, hidden)),
        ("ffn.down.weight", (hidden, intermediate)),
    ):
        made[prefix + name] = rng.normal(0, 0.02, shape).astype(np.float32)
    for name, width in (
        ("query.bias", hidden),
        ("key.bias", hidden),
        ("value.bias", hidden),
        ("attention.out.bias", hidden),
        ("ffn.up.bias", intermediate),
        ("ffn.down.bias", hidden),
    ):
        made[prefix + name] = np.zeros(width, dtype=np.float32)
    for name in ("attention.norm.weight", "ffn.norm.weight"):
        made[prefix + name] = np.ones(hidden, dtype=np.float32)
    for name in ("attention.norm.bias", "ffn.norm.bias"):
        made[prefix + name] = np.zeros(hidden, dtype=np.float32)
    return made


def _layer_norm(hidden: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float) -> np.ndarray:
    mean = hidden.mean(axis=-1, keepdims=True)
    var = hidden.var(axis=-1, keepdims=True)
    normed = (hidden - mean) / np.sqrt(var + np.float32(eps))
    return (normed * weight + bias).astype(np.float32)


def _gelu(values: np.ndarray) -> np.ndarray:
    """Bert GELU. erf is approximated in NumPy so a build without ``numpy.special`` still runs."""

    scaled = np.asarray(values, dtype=np.float32) / np.float32(math.sqrt(2.0))
    return (0.5 * values * (1.0 + _erf(scaled))).astype(np.float32)


def _erf(values: np.ndarray) -> np.ndarray:
    """Abramowitz and Stegun 7.1.26. Max absolute error is about 1.5e-7."""

    sign = np.sign(values).astype(np.float32)
    absolute = np.abs(values).astype(np.float32)
    t = 1.0 / (1.0 + np.float32(0.3275911) * absolute)
    poly = np.float32(0.254829592) * t
    poly += np.float32(-0.284496736) * t * t
    poly += np.float32(1.421413741) * t * t * t
    poly += np.float32(-1.453152027) * t ** 4
    poly += np.float32(1.061405429) * t ** 5
    return sign * (1.0 - poly * np.exp(-absolute * absolute))


def _attention(
    hidden: np.ndarray,
    query_weight: np.ndarray,
    query_bias: np.ndarray,
    key_weight: np.ndarray,
    key_bias: np.ndarray,
    value_weight: np.ndarray,
    value_bias: np.ndarray,
    out_weight: np.ndarray,
    out_bias: np.ndarray,
    num_heads: int,
    mask: np.ndarray,
    lora_query: tuple[np.ndarray, np.ndarray] | None,
    lora_value: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    seq, width = hidden.shape
    head = width // num_heads
    query = hidden @ query_weight.T + query_bias
    key = hidden @ key_weight.T + key_bias
    value = hidden @ value_weight.T + value_bias
    if lora_query is not None:
        left, right = lora_query
        query = query + (hidden @ left) @ right
    if lora_value is not None:
        left, right = lora_value
        value = value + (hidden @ left) @ right
    query = query.reshape(seq, num_heads, head).transpose(1, 0, 2)
    key = key.reshape(seq, num_heads, head).transpose(1, 0, 2)
    value = value.reshape(seq, num_heads, head).transpose(1, 0, 2)
    scores = np.matmul(query, np.swapaxes(key, -1, -2)) / np.float32(math.sqrt(head))
    additive = (1.0 - mask).astype(np.float32) * np.float32(-1.0e4)
    scores = scores + additive.reshape(1, 1, seq)
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    mixed = np.matmul(probs, value).transpose(1, 0, 2).reshape(seq, width)
    return (mixed @ out_weight.T + out_bias).astype(np.float32)


def _embed_for_rank(model: "MiniLM", text: str, workspace) -> np.ndarray:
    if workspace is not None:
        from arcmagickian.nn.embed_cache import cached_embed

        return cached_embed(workspace, model, text)
    return model.embed_text(text)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom == 0:
        return 0.0
    return float(np.dot(left, right) / denom)
