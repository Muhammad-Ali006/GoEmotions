"""Threshold selection and multi-label decoding policies.

Each emotion is an independent binary decision. A comment may therefore have
zero, one, two, three, or more predicted emotions.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from .config import DEFAULT_THRESHOLD


def apply_thresholds(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Convert probabilities into a binary multi-hot matrix."""
    scores = np.asarray(scores, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)

    if scores.ndim != 2:
        raise ValueError(f"scores must be 2-D, got shape {scores.shape}")
    if thresholds.shape != (scores.shape[1],):
        raise ValueError(
            f"expected one threshold per label ({scores.shape[1]}), got {thresholds.shape}"
        )

    return (scores >= thresholds).astype(np.int8)


def default_thresholds(
    num_labels: int, threshold: float = DEFAULT_THRESHOLD
) -> np.ndarray:
    """Return the same threshold for every label."""
    if num_labels <= 0:
        raise ValueError("num_labels must be positive")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must lie strictly between 0 and 1")
    return np.full(num_labels, threshold, dtype=float)


def tune_per_label_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
    candidates: np.ndarray | None = None,
) -> np.ndarray:
    """Choose the threshold that maximises binary F1 for each label.

    Tuning is done on the validation split only; the chosen thresholds are then
    reused unchanged on the test split.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)

    if y_true.shape != scores.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} != {scores.shape}")

    if candidates is None:
        candidates = np.linspace(0.05, 0.95, 91)

    thresholds = np.empty(scores.shape[1], dtype=float)

    for label_index in range(scores.shape[1]):
        truth = y_true[:, label_index]
        if truth.sum() == 0:
            thresholds[label_index] = DEFAULT_THRESHOLD
            continue

        best_threshold = DEFAULT_THRESHOLD
        best_f1 = -1.0

        for candidate in candidates:
            prediction = (scores[:, label_index] >= candidate).astype(int)
            score = f1_score(truth, prediction, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_threshold = float(candidate)

        thresholds[label_index] = best_threshold

    return thresholds


def decode(
    scores: np.ndarray,
    thresholds: np.ndarray,
    fallback: str = "top1",
) -> np.ndarray:
    """Apply thresholds and optionally guarantee at least one label.

    ``fallback="top1"`` assigns the highest-scoring emotion when every
    probability is below threshold. ``fallback="none"`` allows an empty
    prediction.
    """
    predictions = apply_thresholds(scores, thresholds)

    if fallback == "top1":
        empty_rows = np.flatnonzero(predictions.sum(axis=1) == 0)
        if empty_rows.size:
            best_labels = np.argmax(scores[empty_rows], axis=1)
            predictions[empty_rows, best_labels] = 1
    elif fallback != "none":
        raise ValueError(f"unknown fallback policy: {fallback}")

    return predictions
