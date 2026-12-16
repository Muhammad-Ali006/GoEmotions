"""A small wrapper around scikit-learn multi-label pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.pipeline import Pipeline


@dataclass
class SklearnMultiLabelModel:
    """A fitted text pipeline that outputs one probability per emotion."""

    pipeline: Pipeline
    label_columns: tuple[str, ...]
    representation: str

    def predict_scores(self, texts: Sequence[str] | np.ndarray) -> np.ndarray:
        scores = np.asarray(self.pipeline.predict_proba(texts), dtype=float)
        expected = (len(texts), len(self.label_columns))
        if scores.shape != expected:
            raise ValueError(f"unexpected score shape {scores.shape}, expected {expected}")
        return scores

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "SklearnMultiLabelModel":
        if not path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {path}")
        return joblib.load(path)
