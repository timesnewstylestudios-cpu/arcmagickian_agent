"""Fine-tune a MiniLM sentence head, and optionally last-layer Q/V LoRA.

The encoder weights stay frozen. A step updates a linear head on the
mean-pooled vector. With LoRA, the same loss also updates rank-r adapters on
the last layer's query and value projections. Checkpoints are JSON and are
replaced atomically. Training repeats an epoch that was not saved.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from arcmagickian.errors import ValidationFailure
from arcmagickian.nlp.summarize import split_sentences
from arcmagickian.nn.minilm import MiniLM, _attention, _gelu, _layer_norm
from arcmagickian.nn.runtime import load_minilm
from arcmagickian.textutil import tokenize
from arcmagickian.workspace import Workspace


class MiniLMTune(BaseModel):
    """Head and optional LoRA. The 23 million encoder weights are not stored here."""

    model_config = ConfigDict(extra="forbid")

    version: int = Field(default=1, ge=1, le=1)
    epoch: int = Field(default=0, ge=0)
    step: int = Field(default=0, ge=0)
    hidden: int = Field(ge=1)
    rank: int = Field(default=0, ge=0)
    lr: float = 0.2
    head: list[float]
    bias: float = 0.0
    lora: dict[str, list[list[float]]] | None = None


def train_minilm(
    workspace: Workspace,
    rows: list[dict],
    *,
    epochs: int,
    resume: bool,
    from_scratch: bool,
    lora: bool,
    rank: int = 4,
    lr: float = 0.2,
) -> MiniLMTune:
    if epochs < 1:
        raise ValidationFailure("epochs must be >= 1. Example: --epochs 3")
    if rank < 1:
        raise ValidationFailure("rank must be >= 1")
    model = load_minilm(workspace)
    if model is None:
        raise ValidationFailure(
            "MiniLM weights are not installed, or the numeric backend is pure Python. "
            "Example: arcmagickian download-weights --workspace ./ws --model minilm-l6-v2"
        )
    tune = None if from_scratch else load_tune(workspace)
    if resume and tune is None:
        raise ValidationFailure(
            "no MiniLM head to resume. "
            "Example: arcmagickian train --niche research --data sum.jsonl --workspace ./ws --epochs 2 --neural"
        )
    if tune is None:
        tune = _fresh(model, rank=rank if lora else 0, lr=lr)
    elif not resume:
        tune.epoch = 0
    if tune.hidden != model.config.hidden_size:
        raise ValidationFailure("saved MiniLM head does not match the installed encoder")
    if lora and tune.rank == 0:
        if tune.step:
            raise ValidationFailure("saved head has no LoRA. Pass --from-scratch --lora to add adapters.")
        tune = _fresh(model, rank=rank, lr=lr)
    if tune.epoch >= epochs:
        return tune
    for epoch in range(tune.epoch, epochs):
        for row in rows:
            text = row.get("text")
            summary = row.get("summary")
            if not isinstance(text, str) or not isinstance(summary, str):
                raise ValidationFailure("neural research rows need string text and summary fields")
            _observe_document(model, tune, text, summary)
        tune.epoch = epoch + 1
        save_tune(workspace, tune)
    return tune


def load_tune(workspace: Workspace) -> MiniLMTune | None:
    path = _path(workspace)
    if not path.is_file():
        return None
    try:
        return MiniLMTune.model_validate_json(path.read_bytes().replace(b"\r\n", b"\n"))
    except (OSError, ValueError) as exc:
        raise ValidationFailure(f"could not read MiniLM head: {exc}") from exc


def save_tune(workspace: Workspace, tune: MiniLMTune) -> None:
    path = _path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".json.partial")
    partial.write_bytes((tune.model_dump_json(indent=2) + "\n").encode("utf-8"))
    partial.replace(path)


def rank_sentences(model: MiniLM, text: str, tune: MiniLMTune | None, *, max_sentences: int = 3, workspace=None) -> str:
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences or tune is None:
        if tune is None:
            return model.rank_sentences(text, max_sentences=max_sentences, workspace=workspace)
        return " ".join(sentences)
    if tune.hidden != model.config.hidden_size:
        return model.rank_sentences(text, max_sentences=max_sentences, workspace=workspace)
    head = np.asarray(tune.head, dtype=np.float32)
    lora = _lora_arg(tune)
    scores = []
    for sentence in sentences:
        pooled = _pooled(model, sentence, lora, workspace=workspace)
        scores.append(float(pooled @ head + np.float32(tune.bias)))
    chosen = sorted(range(len(sentences)), key=lambda index: scores[index], reverse=True)[:max_sentences]
    chosen.sort()
    return " ".join(sentences[index] for index in chosen)


def sentence_score(model: MiniLM, tune: MiniLMTune, text: str) -> float:
    head = np.asarray(tune.head, dtype=np.float32)
    pooled = _pooled(model, text, _lora_arg(tune))
    return float(pooled @ head + np.float32(tune.bias))


def lora_parameter_gradient(model: MiniLM, tune: MiniLMTune, text: str, label: float) -> float:
    """Analytic d(loss)/d(value B[0, 0]). Tests compare this with a finite difference."""

    if tune.lora is None:
        raise ValidationFailure("this checkpoint has no LoRA matrices")
    _loss, grads = _loss_and_grads(model, tune, text, label)
    return float(grads["value_b"][0, 0])


def _observe_document(model: MiniLM, tune: MiniLMTune, text: str, reference: str) -> None:
    sentences = split_sentences(text)
    if not sentences:
        return
    for sentence in sentences:
        label = _label(sentence, reference)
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


def _loss_and_grads(model: MiniLM, tune: MiniLMTune, text: str, label: float) -> tuple[float, dict[str, np.ndarray]]:
    ids, mask_list = model.tokenizer.encode(text, max_length=model.config.max_seq)
    mask = np.asarray(mask_list, dtype=np.float32)
    token_ids = np.asarray(ids, dtype=np.int64)
    lora = _lora_arg(tune)
    prefix = model.prefix_states(token_ids, mask)
    hidden, cache = _last_layer_forward(model, prefix, mask, lora)
    denom = float(mask.sum())
    pooled = (hidden * mask[:, None]).sum(axis=0) / np.float32(denom if denom else 1.0)
    head = np.asarray(tune.head, dtype=np.float32)
    score = float(pooled @ head + np.float32(tune.bias))
    pred = _sigmoid(score)
    loss = _bce(pred, label)
    error = pred - label
    grads: dict[str, np.ndarray] = {
        "head": (np.float32(error) * pooled).astype(np.float32),
        "bias": np.float32(error),
    }
    if lora is None:
        return loss, grads
    d_pooled = np.float32(error) * head
    d_hidden = mask[:, None] * d_pooled.reshape(1, -1) / np.float32(denom if denom else 1.0)
    layer_grads = _last_layer_backward(model, cache, d_hidden, lora)
    grads.update(layer_grads)
    return loss, grads


def _last_layer_forward(model: MiniLM, hidden: np.ndarray, mask: np.ndarray, lora):
    index = model.config.num_layers - 1
    prefix = f"layer.{index}."
    query_w = model._matrix(prefix + "query.weight")
    query_b = model._matrix(prefix + "query.bias")
    key_w = model._matrix(prefix + "key.weight")
    key_b = model._matrix(prefix + "key.bias")
    value_w = model._matrix(prefix + "value.weight")
    value_b = model._matrix(prefix + "value.bias")
    out_w = model._matrix(prefix + "attention.out.weight")
    out_b = model._matrix(prefix + "attention.out.bias")
    attended = _attention(
        hidden,
        query_w,
        query_b,
        key_w,
        key_b,
        value_w,
        value_b,
        out_w,
        out_b,
        model.config.num_heads,
        mask,
        None if lora is None else lora.get("query"),
        None if lora is None else lora.get("value"),
    )
    attn_sum = hidden + attended
    attn_norm_w = model._matrix(prefix + "attention.norm.weight")
    attn_norm_b = model._matrix(prefix + "attention.norm.bias")
    hidden2 = _layer_norm(attn_sum, attn_norm_w, attn_norm_b, model.config.layer_norm_eps)
    up_w = model._matrix(prefix + "ffn.up.weight")
    up_b = model._matrix(prefix + "ffn.up.bias")
    pre = hidden2 @ up_w.T + up_b
    mid = _gelu(pre)
    down_w = model._matrix(prefix + "ffn.down.weight")
    down_b = model._matrix(prefix + "ffn.down.bias")
    fed = mid @ down_w.T + down_b
    ffn_sum = hidden2 + fed
    ffn_norm_w = model._matrix(prefix + "ffn.norm.weight")
    ffn_norm_b = model._matrix(prefix + "ffn.norm.bias")
    hidden3 = _layer_norm(ffn_sum, ffn_norm_w, ffn_norm_b, model.config.layer_norm_eps)
    cache = {
        "x": hidden,
        "mask": mask,
        "query_w": query_w,
        "query_b": query_b,
        "key_w": key_w,
        "key_b": key_b,
        "value_w": value_w,
        "value_b": value_b,
        "out_w": out_w,
        "attn_sum": attn_sum,
        "attn_norm_w": attn_norm_w,
        "hidden2": hidden2,
        "up_w": up_w,
        "pre": pre,
        "down_w": down_w,
        "ffn_sum": ffn_sum,
        "ffn_norm_w": ffn_norm_w,
    }
    return hidden3, cache


def _last_layer_backward(model: MiniLM, cache: dict, d_hidden: np.ndarray, lora: dict) -> dict[str, np.ndarray]:
    eps = model.config.layer_norm_eps
    d_ffn_sum = _ln_backward(d_hidden, cache["ffn_sum"], cache["ffn_norm_w"], eps)
    d_hidden2 = d_ffn_sum
    d_fed = d_ffn_sum
    d_mid = d_fed @ cache["down_w"]
    d_pre = d_mid * _gelu_grad(cache["pre"])
    d_hidden2 = d_hidden2 + d_pre @ cache["up_w"]
    d_attn_sum = _ln_backward(d_hidden2, cache["attn_sum"], cache["attn_norm_w"], eps)
    d_attended = d_attn_sum
    d_query, d_value = _attention_input_grads(
        cache["x"],
        cache["mask"],
        d_attended,
        cache["query_w"],
        cache["query_b"],
        cache["key_w"],
        cache["key_b"],
        cache["value_w"],
        cache["value_b"],
        cache["out_w"],
        model.config.num_heads,
        lora,
    )
    x = cache["x"]
    query_a, query_b = lora["query"]
    value_a, value_b = lora["value"]
    return {
        "query_a": x.T @ (d_query @ query_b.T),
        "query_b": (x @ query_a).T @ d_query,
        "value_a": x.T @ (d_value @ value_b.T),
        "value_b": (x @ value_a).T @ d_value,
    }


def _attention_input_grads(
    hidden, mask, d_attended, query_w, query_b, key_w, key_b, value_w, value_b, out_w, num_heads, lora
):
    seq, width = hidden.shape
    head = width // num_heads
    scale = np.float32(math.sqrt(head))
    query = hidden @ query_w.T + query_b
    key = hidden @ key_w.T + key_b
    value = hidden @ value_w.T + value_b
    query = query + (hidden @ lora["query"][0]) @ lora["query"][1]
    value = value + (hidden @ lora["value"][0]) @ lora["value"][1]
    query_h = query.reshape(seq, num_heads, head).transpose(1, 0, 2)
    key_h = key.reshape(seq, num_heads, head).transpose(1, 0, 2)
    value_h = value.reshape(seq, num_heads, head).transpose(1, 0, 2)
    scores = np.matmul(query_h, np.swapaxes(key_h, -1, -2)) / scale
    additive = (1.0 - mask).astype(np.float32) * np.float32(-1.0e4)
    scores = scores + additive.reshape(1, 1, seq)
    scores = scores - scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    d_mixed = (d_attended @ out_w).reshape(seq, num_heads, head).transpose(1, 0, 2)
    d_probs = np.matmul(d_mixed, np.swapaxes(value_h, -1, -2))
    d_value_h = np.matmul(np.swapaxes(probs, -1, -2), d_mixed)
    dot = (d_probs * probs).sum(axis=-1, keepdims=True)
    d_scores = probs * (d_probs - dot)
    d_query_h = np.matmul(d_scores, key_h) / scale
    d_query = d_query_h.transpose(1, 0, 2).reshape(seq, width).astype(np.float32)
    d_value = d_value_h.transpose(1, 0, 2).reshape(seq, width).astype(np.float32)
    return d_query, d_value


def _ln_backward(dout: np.ndarray, hidden: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    width = hidden.shape[-1]
    mean = hidden.mean(axis=-1, keepdims=True)
    var = hidden.var(axis=-1, keepdims=True)
    std = np.sqrt(var + np.float32(eps))
    centered = hidden - mean
    xhat = centered / std
    dxhat = dout * weight
    dvar = np.sum(dxhat * centered * np.float32(-0.5) * std ** -3, axis=-1, keepdims=True)
    dmean = np.sum(dxhat * (-1.0 / std), axis=-1, keepdims=True) + dvar * np.mean(
        -2.0 * centered, axis=-1, keepdims=True
    )
    return (dxhat / std + dvar * 2.0 * centered / width + dmean / width).astype(np.float32)


def _gelu_grad(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    erf_term = _imported_erf(x / np.float32(math.sqrt(2.0)))
    pdf = np.exp(np.float32(-0.5) * x * x) / np.float32(math.sqrt(2.0 * math.pi))
    return (np.float32(0.5) * (1.0 + erf_term) + x * pdf).astype(np.float32)


def _imported_erf(values: np.ndarray) -> np.ndarray:
    from arcmagickian.nn.minilm import _erf

    return _erf(values)


def _pooled(model: MiniLM, text: str, lora, workspace=None) -> np.ndarray:
    if workspace is not None and lora is None:
        from arcmagickian.nn.embed_cache import cached_embed

        return cached_embed(workspace, model, text)
    ids, mask = model.tokenizer.encode(text, max_length=model.config.max_seq)
    _hidden, pooled = model.forward(np.asarray(ids), np.asarray(mask, dtype=np.float32), lora=lora)
    return pooled


def _fresh(model: MiniLM, *, rank: int, lr: float) -> MiniLMTune:
    hidden = model.config.hidden_size
    lora = None
    if rank:
        rng = np.random.default_rng(0)
        query_a = rng.normal(0, 0.02, (hidden, rank)).astype(np.float32)
        value_a = rng.normal(0, 0.02, (hidden, rank)).astype(np.float32)
        zeros_b = np.zeros((rank, hidden), dtype=np.float32)
        lora = {
            "query_a": query_a.tolist(),
            "query_b": zeros_b.tolist(),
            "value_a": value_a.tolist(),
            "value_b": zeros_b.copy().tolist(),
        }
    return MiniLMTune(
        hidden=hidden,
        rank=rank,
        lr=lr,
        head=[0.0] * hidden,
        bias=0.0,
        lora=lora,
    )


def _lora_arg(tune: MiniLMTune) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    if tune.lora is None or tune.rank == 0:
        return None
    return {
        "query": (
            np.asarray(tune.lora["query_a"], dtype=np.float32),
            np.asarray(tune.lora["query_b"], dtype=np.float32),
        ),
        "value": (
            np.asarray(tune.lora["value_a"], dtype=np.float32),
            np.asarray(tune.lora["value_b"], dtype=np.float32),
        ),
    }


def _label(sentence: str, reference: str) -> float:
    if sentence and sentence in reference:
        return 1.0
    tokens = set(tokenize(sentence))
    reference_tokens = set(tokenize(reference))
    if not tokens:
        return 0.0
    overlap = len(tokens & reference_tokens) / len(tokens)
    return 1.0 if overlap >= 0.5 else 0.0


def _sigmoid(score: float) -> float:
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    exponent = math.exp(score)
    return exponent / (1.0 + exponent)


def _bce(pred: float, label: float) -> float:
    clipped = min(max(pred, 1e-6), 1.0 - 1e-6)
    return -(label * math.log(clipped) + (1.0 - label) * math.log(1.0 - clipped))


def _path(workspace: Workspace) -> Path:
    return workspace.private_path("checkpoints", "minilm.json")
