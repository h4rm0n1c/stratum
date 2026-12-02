"""Checks at the causal-LM training boundary (calibration is not supervision)."""
from __future__ import annotations


def validate_training_record(row: dict) -> None:
    tokenization = row.get("tokenization", {})
    if tokenization.get("training_ready") is False or tokenization.get("purpose") == "inspection_calibration":
        raise ValueError("calibration/inspection artifact is not a supervised training record")
    if row.get("normalization", {}).get("training_ready") is False:
        raise ValueError("normalized evidence has not been exported as supervised training data")
    ids, labels = row.get("input_ids"), row.get("labels")
    if not isinstance(ids, list) or not isinstance(labels, list) or len(ids) != len(labels):
        raise ValueError("input_ids and labels must be aligned lists")
    if any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("input_ids must be nonnegative integers")
    if any(type(i) is not int or (i < 0 and i != -100) for i in labels):
        raise ValueError("labels must be token IDs or -100")
    mask = row.get("attention_mask", [1] * len(ids))
    if not isinstance(mask, list) or len(mask) != len(ids) or any(type(i) is not int or i not in (0, 1) for i in mask):
        raise ValueError("attention_mask must be aligned binary integers")
    if any(label != -100 and not visible for label, visible in zip(labels, mask)):
        raise ValueError("padding positions cannot be supervised targets")
    # Causal LM shifts labels: position zero is never a predicted target.
    if not any(label != -100 for label in labels[1:]):
        raise ValueError("record has no predicted supervised tokens after causal shifting")
