"""Central configuration for the GoEmotions emotion-detection project.

Every script imports its defaults from this module so that paths, label order,
and experiment hyperparameters stay consistent across runs.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _path_from_env(name: str, default: Path) -> Path:
    """Return an environment override or the project-relative default."""
    return Path(os.environ.get(name, str(default))).expanduser().resolve()


DATA_DIR = _path_from_env("DATA_DIR", PROJECT_ROOT / "data")
OUTPUT_DIR = _path_from_env("OUTPUT_DIR", PROJECT_ROOT / "outputs")
EMBEDDINGS_DIR = _path_from_env("EMBEDDINGS_DIR", PROJECT_ROOT / "embeddings")

PREPROCESSED_CSV = DATA_DIR / "goemotions_preprocessed.csv"

METRICS_DIR = OUTPUT_DIR / "metrics"
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
FEATURES_DIR = OUTPUT_DIR / "features"
FIGURES_DIR = OUTPUT_DIR / "figures"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"

LOCAL_MODELS_DIR = _path_from_env("GOEMOTIONS_MODELS_DIR", CHECKPOINTS_DIR)
LOCAL_THRESHOLDS_DIR = LOCAL_MODELS_DIR / "thresholds"

EKMAN_LABELS: tuple[str, ...] = (
    "anger",
    "disgust",
    "fear",
    "joy",
    "sadness",
    "surprise",
    "neutral",
)

SPLIT_COLUMN = "split"
TEXT_COLUMN = "clean_text"
BERT_TEXT_COLUMN = "bert_text"

TRAIN_SPLIT = "train"
VALIDATION_SPLIT = "validation"
TEST_SPLIT = "test"
SPLIT_NAMES: tuple[str, ...] = (TRAIN_SPLIT, VALIDATION_SPLIT, TEST_SPLIT)

RANDOM_SEED = 42
DEFAULT_THRESHOLD = 0.5


def slugify(value: str) -> str:
    """Convert a human-readable model name into a filesystem-safe slug."""
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


@dataclass(frozen=True)
class TfidfConfig:
    """Hyperparameters for the sparse lexical baseline."""

    max_features: int = 20_000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    max_df: float = 0.95
    sublinear_tf: bool = True
    regularization_c: float = 4.0
    max_iter: int = 2_000
    solver: str = "liblinear"
    class_weight: str | None = "balanced"


@dataclass(frozen=True)
class EmbeddingConfig:
    """Hyperparameters shared by Word2Vec, FastText, and GloVe heads."""

    regularization_c: float = 1.0
    max_iter: int = 2_000
    solver: str = "liblinear"
    class_weight: str | None = "balanced"


EMBEDDING_SOURCES: dict[str, str] = {
    "word2vec": "word2vec-google-news-300",
    "fasttext": "fasttext-wiki-news-subwords-300",
    "glove": "glove-wiki-gigaword-100",
}


@dataclass(frozen=True)
class TransformerConfig:
    """Fine-tuning settings for the BERT-family experiment."""

    model_name: str = "bert-base-uncased"
    max_length: int = 64
    learning_rate: float = 2e-5
    epochs: int = 3
    batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    fp16: bool = True
    seed: int = RANDOM_SEED
