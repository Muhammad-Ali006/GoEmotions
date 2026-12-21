"""Static word-embedding representations with a shared classifier head."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .compact_vectors import load_compact_vectors
from .config import EmbeddingConfig
from .models import SklearnMultiLabelModel

EMBEDDING_HEAD_FORMAT_VERSION = 1


def load_word_vectors(source: str, vectors_path: Path | None = None):
    """Load pretrained vectors from disk or through gensim's downloader.

    ``source`` is a gensim downloader name such as ``glove-wiki-gigaword-100``.
    If ``vectors_path`` is given, it is loaded instead; ``.npz`` uses the
    compact NumPy format, ``.kv`` uses gensim's native format, and
    ``.vec``/``.txt`` are read as word2vec text files.
    """
    if vectors_path is None:
        import gensim.downloader as api

        return api.load(source)

    vectors_path = Path(vectors_path)
    suffix = vectors_path.suffix.lower()
    if suffix == ".npz":
        return load_compact_vectors(vectors_path)

    from gensim.models import KeyedVectors

    if suffix == ".kv":
        return KeyedVectors.load(str(vectors_path))
    if suffix in {".vec", ".txt"}:
        return KeyedVectors.load_word2vec_format(str(vectors_path), binary=False)

    raise ValueError(
        f"Unsupported vectors file '{vectors_path}'. Use .npz, .kv, .vec, or .txt."
    )


class MeanPoolingEmbedder(BaseEstimator, TransformerMixin):
    """Average the vectors of the tokens that exist in the embedding vocabulary."""

    def __init__(self, word_vectors) -> None:
        self.word_vectors = word_vectors

    def fit(self, X, y=None) -> "MeanPoolingEmbedder":
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        matrix = np.zeros(
            (len(texts), self.word_vectors.vector_size), dtype=np.float32
        )

        for row, text in enumerate(texts):
            token_vectors = []
            for token in str(text).split():
                try:
                    token_vectors.append(self.word_vectors[token])
                except KeyError:
                    continue
            if token_vectors:
                matrix[row] = np.mean(token_vectors, axis=0)

        return matrix


def train_embedding_classifier(
    train_texts: Sequence[str] | np.ndarray,
    train_targets: np.ndarray,
    label_columns: Sequence[str],
    word_vectors,
    representation: str,
    config: EmbeddingConfig = EmbeddingConfig(),
) -> SklearnMultiLabelModel:
    """Mean-pool embeddings, scale them, and fit one binary head per emotion."""
    pipeline = Pipeline(
        [
            ("embed", MeanPoolingEmbedder(word_vectors)),
            ("scale", StandardScaler()),
            (
                "classifier",
                OneVsRestClassifier(
                    LogisticRegression(
                        C=config.regularization_c,
                        max_iter=config.max_iter,
                        solver=config.solver,
                        class_weight=config.class_weight,
                    )
                ),
            ),
        ]
    )
    pipeline.fit(train_texts, np.asarray(train_targets))

    return SklearnMultiLabelModel(
        pipeline=pipeline,
        label_columns=tuple(label_columns),
        representation=representation,
    )


def save_embedding_head(
    model: SklearnMultiLabelModel,
    path: Path,
    embedding_source: str,
) -> None:
    pipeline = model.pipeline
    embedder = pipeline.named_steps["embed"]
    payload = {
        "format_version": EMBEDDING_HEAD_FORMAT_VERSION,
        "representation": model.representation,
        "embedding_source": embedding_source,
        "label_columns": tuple(model.label_columns),
        "vector_size": int(getattr(embedder.word_vectors, "vector_size", 0)),
        "scaler": pipeline.named_steps["scale"],
        "classifier": pipeline.named_steps["classifier"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, path)


def load_embedding_head(path: Path, word_vectors) -> SklearnMultiLabelModel:
    if not path.exists():
        raise FileNotFoundError(f"Embedding head not found: {path}")

    payload = joblib.load(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid embedding head: {path}")
    if payload.get("format_version") != EMBEDDING_HEAD_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported embedding head format in {path}: "
            f"{payload.get('format_version')!r}"
        )

    vector_size = int(payload.get("vector_size", 0))
    if vector_size and vector_size != int(word_vectors.vector_size):
        raise ValueError(
            f"Vector size mismatch: head expects {vector_size}, "
            f"vectors provide {word_vectors.vector_size}"
        )

    pipeline = Pipeline(
        [
            ("embed", MeanPoolingEmbedder(word_vectors)),
            ("scale", payload["scaler"]),
            ("classifier", payload["classifier"]),
        ]
    )

    return SklearnMultiLabelModel(
        pipeline=pipeline,
        label_columns=tuple(payload["label_columns"]),
        representation=str(payload["representation"]),
    )
