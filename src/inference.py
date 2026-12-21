from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .config import CHECKPOINTS_DIR, EMBEDDING_SOURCES, EKMAN_LABELS, slugify
from .embeddings import load_embedding_head, load_word_vectors
from .local_models import (
    local_compact_vectors_path,
    resolve_bert_path,
    resolve_embedding_head_path,
    resolve_tfidf_path,
)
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
    return SklearnMultiLabelModel.load(resolve_tfidf_path(checkpoint))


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

    if vectors_path is None:
        compact_path = local_compact_vectors_path(embedding_name)
        if compact_path.exists():
            vectors_path = compact_path

    word_vectors = load_word_vectors(
        EMBEDDING_SOURCES[embedding_name], vectors_path
    )
    return load_embedding_head(
        resolve_embedding_head_path(embedding_name, head_path),
        word_vectors,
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


class _PyTorchBertModel:
    def __init__(self, path: Path, max_length: int = 64) -> None:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        if not path.exists():
            raise FileNotFoundError(f"BERT model directory not found: {path}")

        self._torch = torch
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        self.model.eval()

    def predict_scores(self, texts: Sequence[str]) -> np.ndarray:
        texts = [str(text) for text in texts]
        if not texts:
            return np.empty((0, 0), dtype=float)

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with self._torch.inference_mode():
            logits = self.model(**encoded).logits
            return self._torch.sigmoid(logits).cpu().numpy()


def load_bert_model(
    checkpoint: Path | None = None,
    max_length: int = 64,
    batch_size: int = 32,
):
    path = resolve_bert_path(checkpoint)
    if path.is_dir() and (path / "model.onnx").exists():
        from .onnx_bert import OnnxBertModel

        return OnnxBertModel(
            path,
            max_length=max_length,
            batch_size=batch_size,
        )
    return _PyTorchBertModel(path, max_length=max_length)


def score_bert(
    texts: Sequence[str],
    checkpoint: Path | None = None,
    max_length: int = 64,
    batch_size: int = 32,
) -> np.ndarray:
    return load_bert_model(
        checkpoint=checkpoint,
        max_length=max_length,
        batch_size=batch_size,
    ).predict_scores(texts)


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
