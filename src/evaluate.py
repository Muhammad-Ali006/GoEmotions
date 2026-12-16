"""Multi-label metrics shared by every experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
)


@dataclass(frozen=True)
class MetricSet:
    """Aggregate scores for one multi-label prediction set."""

    macro_f1: float
    micro_f1: float
    weighted_f1: float
    subset_accuracy: float
    hamming_loss: float
    macro_precision: float
    macro_recall: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _validate_pairs(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} != {y_pred.shape}")
    if y_true.ndim != 2:
        raise ValueError(f"expected 2-D label matrices, got {y_true.ndim}-D")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> MetricSet:
    """Compute the aggregate metrics used to compare representations."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    _validate_pairs(y_true, y_pred)

    macro_precision, macro_recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    return MetricSet(
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        micro_f1=float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        weighted_f1=float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        subset_accuracy=float(accuracy_score(y_true, y_pred)),
        hamming_loss=float(hamming_loss(y_true, y_pred)),
        macro_precision=float(macro_precision),
        macro_recall=float(macro_recall),
    )


def per_label_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[str],
) -> pd.DataFrame:
    """Precision, recall, F1, and support for each emotion."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    _validate_pairs(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    return pd.DataFrame(
        {
            "label": list(labels),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )


def prediction_count_distribution(predictions: np.ndarray) -> dict[int, int]:
    """How many comments received 0, 1, 2, ... predicted emotions."""
    counts = np.asarray(predictions).sum(axis=1)
    histogram = np.bincount(counts, minlength=1)
    return {int(labels): int(frequency) for labels, frequency in enumerate(histogram)}
