"""Loading, validation, and split handling for the GoEmotions dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .config import (
    BERT_TEXT_COLUMN,
    EKMAN_LABELS,
    PREPROCESSED_CSV,
    SPLIT_COLUMN,
    SPLIT_NAMES,
    TEXT_COLUMN,
)


@dataclass(frozen=True)
class TextDataset:
    """Text inputs paired with a multi-hot target matrix."""

    texts: np.ndarray
    targets: np.ndarray

    def __post_init__(self) -> None:
        if len(self.texts) != len(self.targets):
            raise ValueError(
                f"texts and targets differ in length: {len(self.texts)} != {len(self.targets)}"
            )

    def __len__(self) -> int:
        return len(self.texts)


@dataclass(frozen=True)
class DatasetSplits:
    """The official train, validation, and test splits."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    label_columns: tuple[str, ...]

    def as_dict(self) -> dict[str, pd.DataFrame]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }


def load_splits(
    csv_path: Path = PREPROCESSED_CSV,
    text_column: str = TEXT_COLUMN,
    label_columns: Sequence[str] = EKMAN_LABELS,
    drop_empty: bool = True,
) -> DatasetSplits:
    """Load the preprocessed CSV and return validated official splits.

    Args:
        csv_path: Location of the preprocessed GoEmotions CSV.
        text_column: Column used to detect empty comments.
        label_columns: Multi-hot emotion columns, in a fixed order.
        drop_empty: Remove rows whose selected text column is empty. This is
            useful for classical models; BERT should keep all rows and use
            ``bert_text`` instead.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Preprocessed dataset not found: {csv_path}")

    frame = pd.read_csv(csv_path, keep_default_na=False)
    labels = tuple(label_columns)

    required = {SPLIT_COLUMN, text_column, BERT_TEXT_COLUMN, *labels}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    if drop_empty:
        empty = frame[text_column].astype(str).str.strip().eq("")
        frame = frame.loc[~empty].copy()

    unknown_splits = set(frame[SPLIT_COLUMN].unique()).difference(SPLIT_NAMES)
    if unknown_splits:
        raise ValueError(f"Unexpected split values: {sorted(unknown_splits)}")

    label_frame = frame[list(labels)]
    if not label_frame.isin([0, 1]).all().all():
        raise ValueError("Label columns must contain only 0/1 values")

    splits = {
        name: frame.loc[frame[SPLIT_COLUMN] == name].reset_index(drop=True)
        for name in SPLIT_NAMES
    }

    for name, split in splits.items():
        if split.empty:
            raise ValueError(f"Split '{name}' is empty")
        if split[list(labels)].sum(axis=1).eq(0).any():
            raise ValueError(f"Split '{name}' contains rows without any emotion label")

    return DatasetSplits(
        train=splits["train"],
        validation=splits["validation"],
        test=splits["test"],
        label_columns=labels,
    )


def to_text_dataset(
    frame: pd.DataFrame,
    text_column: str = TEXT_COLUMN,
    label_columns: Sequence[str] = EKMAN_LABELS,
) -> TextDataset:
    """Extract model inputs and multi-hot targets from one split."""
    texts = frame[text_column].astype(str).to_numpy()
    targets = frame[list(label_columns)].to_numpy(dtype=np.int8)
    return TextDataset(texts=texts, targets=targets)


def split_label_counts(splits: DatasetSplits) -> pd.DataFrame:
    """Count positive examples per emotion in each split."""
    rows = {
        name: frame[list(splits.label_columns)].sum()
        for name, frame in splits.as_dict().items()
    }
    return pd.DataFrame(rows).T
