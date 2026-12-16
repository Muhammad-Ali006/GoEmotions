"""Sparse lexical baseline: TF-IDF with one-vs-rest logistic regression."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from .config import TfidfConfig
from .models import SklearnMultiLabelModel


def build_tfidf_pipeline(config: TfidfConfig = TfidfConfig()) -> Pipeline:
    """Create the vectorizer and the independent per-emotion classifiers."""
    vectorizer = TfidfVectorizer(
        lowercase=False,
        max_features=config.max_features,
        ngram_range=config.ngram_range,
        min_df=config.min_df,
        max_df=config.max_df,
        sublinear_tf=config.sublinear_tf,
    )
    classifier = OneVsRestClassifier(
        LogisticRegression(
            C=config.regularization_c,
            max_iter=config.max_iter,
            solver=config.solver,
            class_weight=config.class_weight,
        )
    )
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def train_tfidf_logreg(
    train_texts: Sequence[str] | np.ndarray,
    train_targets: np.ndarray,
    label_columns: Sequence[str],
    config: TfidfConfig = TfidfConfig(),
) -> SklearnMultiLabelModel:
    """Fit the TF-IDF baseline on the training split."""
    pipeline = build_tfidf_pipeline(config)
    pipeline.fit(train_texts, np.asarray(train_targets))

    return SklearnMultiLabelModel(
        pipeline=pipeline,
        label_columns=tuple(label_columns),
        representation="tfidf_logreg",
    )
