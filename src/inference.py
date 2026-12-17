from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .config import CHECKPOINTS_DIR, EMBEDDING_SOURCES, EKMAN_LABELS, slugify
from .embeddings import load_embedding_head, load_word_vectors
from .models import SklearnMultiLabelModel
from .thresholds import apply_thresholds, decode

EMBEDDING_MODELS = tuple(EMBEDDING_SOURCES)


def embedding_head_path(embedding_name: str) -> Path:
    if embedding_name not in EMBEDDING_SOURCES:
        raise ValueError(f"Unknown embedding model: {embedding_name}")
    return CHECKPOINTS_DIR / f"{embedding_name}_meanpool_head.joblib"


def bert_checkpoint_dir(model_name: str = "bert-base-uncased") -> Path:
    return CHECKPOINTS_DIR / slugify(model_name) / "best_model"


def load_tfidf_model(checkpoint: Path | None = None) -> SklearnMultiLabelModel:
    return SklearnMultiLabelModel.load(
        checkpoint or CHECKPOINTS_DIR / "tfidf_logreg.joblib"
    )


def score_tfidf(
    texts: Sequence[str], checkpoint: Path | None = None
) -> np.ndarray:
    return load_tfidf_model(checkpoint).predict_scores(texts)


def load_embedding_model(
    embedding_name: str,
    head_path: Path | None = None,
    vectors_path: Path | None = None,
) -> SklearnMultiLabelModel:
    if embedding_name not in EMBEDDING_SOURCES:
        raise ValueError(f"Unknown embedding model: {embedding_name}")

    word_vectors = load_word_vectors(
        EMBEDDING_SOURCES[embedding_name], vectors_path
    )
    return load_embedding_head(
        head_path or embedding_head_path(embedding_name), word_vectors
    )


def score_embedding(
    texts: Sequence[str],
    embedding_name: str,
    head_path: Path | None = None,
    vectors_path: Path | None = None,
) -> np.ndarray:
    return load_embedding_model(
        embedding_name, head_path=head_path, vectors_path=vectors_path
    ).predict_scores(texts)


def score_bert(
    texts: Sequence[str],
    checkpoint: Path | None = None,
    max_length: int = 64,
) -> np.ndarray:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    path = checkpoint or bert_checkpoint_dir()
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        logits = model(**encoded).logits
        probabilities = torch.sigmoid(logits).cpu().numpy()

    return probabilities


def build_results(
    texts: Sequence[str],
    scores: np.ndarray,
    thresholds: np.ndarray,
    fallback: str = "top1",
    labels: Sequence[str] = EKMAN_LABELS,
) -> list[dict]:
    score_matrix = np.atleast_2d(np.asarray(scores, dtype=float))
    threshold_vector = np.asarray(thresholds, dtype=float)
    raw_predictions = apply_thresholds(score_matrix, threshold_vector)
    final_predictions = decode(
        score_matrix, threshold_vector, fallback=fallback
    )

    results = []
    for text, row, raw, final in zip(
        texts, score_matrix, raw_predictions, final_predictions
    ):
        results.append(
            {
                "text": text,
                "probabilities": {
                    label: float(score) for label, score in zip(labels, row)
                },
                "raw_labels": [
                    label
                    for label, selected in zip(labels, raw)
                    if selected
                ],
                "final_labels": [
                    label
                    for label, selected in zip(labels, final)
                    if selected
                ],
            }
        )

    return results
