"""Persisting experiment outputs in one consistent format."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .config import METRICS_DIR, PREDICTIONS_DIR
from .evaluate import (
    MetricSet,
    compute_metrics,
    per_label_report,
    prediction_count_distribution,
)
from .thresholds import decode


@dataclass(frozen=True)
class ExperimentResult:
    """Metrics, predictions, and thresholds for one model/split/policy."""

    name: str
    representation: str
    split: str
    threshold_policy: str
    texts: np.ndarray
    y_true: np.ndarray
    scores: np.ndarray
    thresholds: np.ndarray
    predictions: np.ndarray
    metrics: MetricSet
    label_report: pd.DataFrame

    @property
    def slug(self) -> str:
        return f"{self.representation}_{self.split}_{self.threshold_policy}"

    @classmethod
    def from_scores(
        cls,
        *,
        name: str,
        representation: str,
        split: str,
        threshold_policy: str,
        texts: np.ndarray,
        y_true: np.ndarray,
        scores: np.ndarray,
        thresholds: np.ndarray,
        label_columns: Sequence[str],
        fallback: str = "top1",
    ) -> "ExperimentResult":
        predictions = decode(scores, thresholds, fallback=fallback)
        metrics = compute_metrics(y_true, predictions)
        report = per_label_report(y_true, predictions, label_columns)

        return cls(
            name=name,
            representation=representation,
            split=split,
            threshold_policy=threshold_policy,
            texts=np.asarray(texts),
            y_true=np.asarray(y_true),
            scores=np.asarray(scores),
            thresholds=np.asarray(thresholds),
            predictions=predictions,
            metrics=metrics,
            label_report=report,
        )

    def save(
        self,
        metrics_dir: Path = METRICS_DIR,
        predictions_dir: Path = PREDICTIONS_DIR,
    ) -> None:
        metrics_dir.mkdir(parents=True, exist_ok=True)
        predictions_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "name": self.name,
            "representation": self.representation,
            "split": self.split,
            "threshold_policy": self.threshold_policy,
            "thresholds": self.thresholds.tolist(),
            "predicted_label_counts": prediction_count_distribution(
                self.predictions
            ),
            **self.metrics.to_dict(),
        }

        (metrics_dir / f"{self.slug}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        self.label_report.to_csv(
            metrics_dir / f"{self.slug}_per_label.csv", index=False
        )
        np.savez_compressed(
            predictions_dir / f"{self.slug}.npz",
            texts=self.texts.astype(str),
            y_true=self.y_true,
            scores=self.scores,
            thresholds=self.thresholds,
            predictions=self.predictions,
        )


def load_saved_predictions(
    slug: str, predictions_dir: Path = PREDICTIONS_DIR
) -> dict[str, np.ndarray]:
    """Load a saved prediction bundle without enabling pickle."""
    path = predictions_dir / f"{slug}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Prediction bundle not found: {path}")

    with np.load(path, allow_pickle=False) as bundle:
        return {key: bundle[key] for key in bundle.files}
