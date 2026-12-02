"""Classify function AST sequences with an AstLSTM checkpoint."""

from pathlib import Path

import torch

from .checkpoint import CLASSES, load_checkpoint
from .model import AstLSTM
from .representation import REPRESENTATION, encode_tokens, validate_record


def predict_records(records: list[dict], checkpoint_path: Path) -> dict:
    """Score each function using the checkpoint's vocabulary, limit, and weights."""
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty list of function AST sequences.")
    model, checkpoint = load_checkpoint(checkpoint_path)
    vocab, limit, trained = checkpoint["vocab"], checkpoint["max_length"], checkpoint["trained"]
    predictions = []
    with torch.inference_mode():
        for record in records:
            validate_record(record)
            ids = encode_tokens(record["tokens"], vocab, limit)
            used = record["tokens"][: len(ids)]
            scores = _predict_scores(model, ids)
            predictions.append(_build_prediction(record, used, vocab, scores, trained))
    return _build_response(predictions, trained)


def _predict_scores(model: AstLSTM, ids: list[int]) -> list[float]:
    logits = model(torch.tensor([ids]), torch.tensor([len(ids)]))
    return logits.softmax(dim=1)[0].tolist()


def _build_prediction(record: dict, used: list[str], vocab: dict[str, int], scores: list[float], trained: bool) -> dict:
    return {
        "source": record["source"],
        "function": record["function"],
        "prediction": CLASSES[max(range(len(scores)), key=scores.__getitem__)] if trained else None,
        "scores": dict(zip(CLASSES, scores, strict=True)),
        "token_count": len(record["tokens"]),
        "used_token_count": len(used),
        "unknown_token_count": sum(token not in vocab for token in used),
        "truncated": len(record["tokens"]) > len(used),
    }


def _build_response(predictions: list[dict], trained: bool) -> dict:
    result = {
        "model_status": "trained" if trained else "untrained",
        "representation": REPRESENTATION,
        "assessment_available": trained,
        "predictions": predictions,
    }
    if not trained:
        result["warning"] = "Random weights: scores are for integration testing, not vulnerability assessment."
    return result
