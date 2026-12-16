"""Static word-embedding representations with a shared classifier head."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import EmbeddingConfig
from .models import SklearnMultiLabelModel


def load_word_vectors(source: str, vectors_path: Path | None = None):
    """Load pretrained vectors from disk or through gensim's downloader.

    ``source`` is a gensim downloader name such as ``glove-wiki-gigaword-100``.
    If ``vectors_path`` is given, it is loaded instead; ``.kv`` uses gensim's
    native format while ``.vec``/``.txt`` are read as word2vec text files.
    """
    from gensim.models import KeyedVectors

    if vectors_path is None:
        import gensim.downloader as api

        return api.load(source)

    suffix = vectors_path.suffix.lower()
    if suffix == ".kv":
        return KeyedVectors.load(str(vectors_path))
    if suffix in {".vec", ".txt"}:
        return KeyedVectors.load_word2vec_format(str(vectors_path), binary=False)

    raise ValueError(
        f"Unsupported vectors file '{vectors_path}'. Use .kv, .vec, or .txt."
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
