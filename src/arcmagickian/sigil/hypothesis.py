"""Hypothesis loop for missing or ambiguous model facts.

Guesses stay marked ``:status guess``. They are never written as facts.
The loop stops when the research questions are answered, when no new
candidate appears, or when the iteration cap is reached.
"""

from __future__ import annotations

from typing import Any

MAX_ITERS = 6
MIN_KEEP = 0.45
USEFUL_CONFIDENCE = 0.55
REQUIRED = ("family", "param-count", "hidden-size", "fits-n4020")


def usefulness(facts: dict[str, Any], hypotheses: list[dict[str, Any]]) -> dict[str, Any]:
    """A result is useful when every required question has a fact or a kept guess."""

    covered: dict[str, str] = {}
    weakest = 1.0
    guess_map = {item["field"]: item for item in hypotheses if item.get("kept")}
    for field in REQUIRED:
        if field in facts and facts[field] not in (None, "", "unknown"):
            covered[field] = "fact"
            continue
        guess = guess_map.get(field)
        if guess and float(guess["confidence"]) >= USEFUL_CONFIDENCE:
            covered[field] = "guess"
            weakest = min(weakest, float(guess["confidence"]))
            continue
        covered[field] = "missing"
        weakest = 0.0
    useful = all(status != "missing" for status in covered.values())
    return {
        "useful": useful,
        "covered": covered,
        "weakest": weakest if useful else 0.0,
        "criterion": (
            "useful when family, param-count, hidden-size, and fits-n4020 are each "
            f"a fact or a guess with confidence >= {USEFUL_CONFIDENCE}"
        ),
    }


def run_hypothesis_loop(
    facts: dict[str, Any],
    evidence: dict[str, Any],
    *,
    max_iters: int = MAX_ITERS,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Generate, score, and refine guesses. Returns hypotheses, trace, verdict."""

    trace: list[str] = [
        f"hypothesis loop cap {max_iters}; keep score >= {MIN_KEEP}; "
        f"useful confidence >= {USEFUL_CONFIDENCE}"
    ]
    kept: list[dict[str, Any]] = []
    verdict = usefulness(facts, kept)
    if verdict["useful"]:
        trace.append("stopped: required facts already present; no guesses needed")
        return kept, trace, verdict
    for iteration in range(1, max_iters + 1):
        candidates = generate_candidates(facts, evidence, kept)
        trace.append(f"iteration {iteration}: {len(candidates)} candidate(s)")
        if not candidates:
            trace.append("stopped: no new hypotheses")
            break
        changed = False
        for candidate in candidates:
            scored = score_candidate(candidate, facts, evidence)
            trace.append(
                f"iteration {iteration}: {scored['name']} score {scored['confidence']:.2f} "
                f"for {scored['field']}={scored['value']}"
            )
            if scored["confidence"] < MIN_KEEP:
                trace.append(f"dropped {scored['name']}: below keep threshold")
                continue
            previous = next((item for item in kept if item["field"] == scored["field"]), None)
            if previous is None or scored["confidence"] > previous["confidence"]:
                kept = [item for item in kept if item["field"] != scored["field"]]
                kept.append(scored)
                changed = True
        verdict = usefulness(_facts_with_guesses(facts, kept), kept)
        # Usefulness is judged on original facts plus kept guesses, without
        # promoting guesses into the fact table.
        verdict = usefulness(facts, kept)
        if verdict["useful"]:
            trace.append(f"stopped after iteration {iteration}: conclusions are useful for research")
            return kept, trace, verdict
        if not changed:
            trace.append(f"stopped after iteration {iteration}: scores did not improve")
            break
    else:
        trace.append(f"stopped: iteration cap {max_iters} reached")
    verdict = usefulness(facts, kept)
    if not verdict["useful"]:
        trace.append("result is partial: some required questions are still open")
    return kept, trace, verdict


def generate_candidates(
    facts: dict[str, Any],
    evidence: dict[str, Any],
    kept: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    have = {item["field"] for item in kept}
    out: list[dict[str, Any]] = []
    if _missing(facts, "hidden-size") and "hidden-size" not in have:
        hidden = evidence.get("hidden-size") or _hidden_from_embed(evidence)
        if hidden:
            out.append(_cand("hidden-from-embed", "hidden-size", int(hidden), ["embedding shape"], []))
        elif evidence.get("q-out"):
            out.append(_cand("hidden-from-q", "hidden-size", int(evidence["q-out"]), ["query projection rows"], []))
        else:
            out.append(
                _cand(
                    "hidden-unknown-default",
                    "hidden-size",
                    768,
                    ["BERT-style configs often use 768"],
                    ["no embedding or projection shape was available"],
                )
            )
    if _missing(facts, "num-layers") and "num-layers" not in have and evidence.get("layers-from-names"):
        out.append(
            _cand(
                "layers-from-names",
                "num-layers",
                int(evidence["layers-from-names"]),
                ["highest layer index in tensor names"],
                [],
            )
        )
    if _missing(facts, "num-heads") and "num-heads" not in have:
        hidden = facts.get("hidden-size") or evidence.get("hidden-size")
        if isinstance(hidden, int) and hidden % 64 == 0:
            out.append(_cand("heads-div-64", "num-heads", hidden // 64, ["hidden size divisible by 64"], ["head width is a convention"]))
        elif isinstance(hidden, int) and hidden % 32 == 0:
            out.append(_cand("heads-div-32", "num-heads", hidden // 32, ["hidden size divisible by 32"], ["head width is a convention"]))
    if _missing(facts, "num-kv-heads") and "num-kv-heads" not in have:
        q_out, k_out = evidence.get("q-out"), evidence.get("k-out")
        heads = facts.get("num-heads") or evidence.get("num-heads")
        if q_out and k_out and q_out == k_out and heads:
            out.append(_cand("kv-equals-q", "num-kv-heads", int(heads), ["q and k projections have the same rows"], []))
        elif q_out and k_out and k_out < q_out and heads:
            guess = max(1, int(heads) * int(k_out) // int(q_out))
            out.append(_cand("kv-from-shapes", "num-kv-heads", guess, ["k projection is narrower than q"], []))
        elif heads:
            out.append(_cand("kv-assume-mha", "num-kv-heads", int(heads), ["no KV-head field"], ["may actually be GQA"]))
    if _missing(facts, "family") and "family" not in have:
        hint = facts.get("arch-hint") or evidence.get("arch-hint") or "unknown"
        if hint != "unknown":
            out.append(_cand("family-from-hint", "family", hint, [f"arch-hint {hint}"], []))
        else:
            out.append(_cand("family-unknown-decoder", "family", "decoder", ["causal models are common on the Hub"], ["could be an encoder"]))
    if _missing(facts, "param-count") and "param-count" not in have:
        if evidence.get("tensor-params"):
            out.append(_cand("params-from-header", "param-count", int(evidence["tensor-params"]), ["safetensors shapes"], []))
        else:
            estimate = _estimate_params(facts)
            if estimate:
                out.append(_cand("params-from-formula", "param-count", estimate, ["layer/hidden/vocab formula"], ["formula ignores biases and norms"]))
    if _missing(facts, "fits-n4020") and "fits-n4020" not in have:
        params = facts.get("param-count") or evidence.get("tensor-params")
        budget = facts.get("ram-budget-bytes") or 2_684_354_560
        if params:
            fits = int(params) * 2 <= int(budget)
            out.append(_cand("fits-fp16-budget", "fits-n4020", fits, ["fp16 bytes versus RAM budget"], []))
    return out


def score_candidate(candidate: dict[str, Any], facts: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    score = 0.35
    against = list(candidate.get("against") or [])
    support = list(candidate.get("for") or [])
    field = candidate["field"]
    value = candidate["value"]
    if field == "hidden-size" and evidence.get("hidden-size") == value:
        score += 0.35
        support.append("header embedding width matches")
    if field == "num-layers" and evidence.get("layers-from-names") == value:
        score += 0.35
        support.append("tensor names agree")
    if field == "param-count" and evidence.get("tensor-params") == value:
        score += 0.4
        support.append("header parameter count matches")
    if field == "family" and (facts.get("arch-hint") == value or evidence.get("arch-hint") == value):
        score += 0.3
        support.append("architecture hint agrees")
    if field == "num-kv-heads" and evidence.get("q-out") and evidence.get("k-out"):
        score += 0.25
        support.append("projection shapes available")
    if field == "fits-n4020":
        score += 0.2
    if field == "hidden-size" and value == 768 and (facts.get("arch-hint") == "encoder" or facts.get("family") == "encoder"):
        score += 0.15
        support.append("encoder family often uses hidden size 768")
    # Consistency: heads should divide hidden size.
    hidden = facts.get("hidden-size") or evidence.get("hidden-size")
    if field == "num-heads" and isinstance(hidden, int) and isinstance(value, int) and value and hidden % value:
        score -= 0.3
        against.append("heads do not divide hidden size")
    if field == "family" and value == "decoder" and evidence.get("arch-hint") == "encoder":
        score -= 0.4
        against.append("tensor names look like an encoder")
    score = max(0.0, min(0.95, score))
    scored = dict(candidate)
    scored["confidence"] = round(score, 2)
    scored["for"] = support
    scored["against"] = against
    scored["status"] = "guess"
    scored["kept"] = score >= MIN_KEEP
    return scored


def _cand(name: str, field: str, value: Any, support: list[str], against: list[str]) -> dict[str, Any]:
    return {"name": name, "field": field, "value": value, "for": support, "against": against}


def _missing(facts: dict[str, Any], field: str) -> bool:
    return field not in facts or facts[field] in (None, "", "unknown")


def _hidden_from_embed(evidence: dict[str, Any]) -> int | None:
    shape = evidence.get("embed-shape")
    if isinstance(shape, str) and "x" in shape:
        parts = shape.split("x")
        if len(parts) == 2 and parts[1].isdigit():
            return int(parts[1])
    return None


def _estimate_params(facts: dict[str, Any]) -> int | None:
    hidden = facts.get("hidden-size")
    layers = facts.get("num-layers")
    vocab = facts.get("vocab-size")
    inter = facts.get("intermediate-size") or (4 * hidden if isinstance(hidden, int) else None)
    if not all(isinstance(item, int) and item > 0 for item in (hidden, layers, vocab, inter)):
        return None
    # Embeddings + per-layer attention (4 square) + FFN (2 * hidden * inter).
    return int(vocab * hidden + layers * (4 * hidden * hidden + 2 * hidden * inter))


def _facts_with_guesses(facts: dict[str, Any], kept: list[dict[str, Any]]) -> dict[str, Any]:
    merged = dict(facts)
    for item in kept:
        merged.setdefault(item["field"], item["value"])
    return merged
