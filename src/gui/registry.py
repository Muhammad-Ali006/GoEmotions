from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_THRESHOLD,
    EKMAN_LABELS,
    LOCAL_THRESHOLDS_DIR,
    OUTPUT_DIR,
)
from src.inference import (
    EMBEDDING_MODELS,
    load_bert_model,
    load_embedding_model,
    load_tfidf_model,
)
from src.local_models import (
    local_bert_onnx_dir,
    local_compact_vectors_path,
    local_embedding_head_path,
    local_tfidf_path,
    resolve_embedding_head_path,
    resolve_tfidf_path,
)
from src.preprocess import bert_text, clean_text


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    short_label: str
    representation: str
    threshold_filename: str
    uses_bert_text: bool
    threshold_locations: tuple[str, ...]


@dataclass(frozen=True)
class ModelStatus:
    key: str
    label: str
    short_label: str
    ready: bool
    primary_path: Path
    detail: str


@dataclass(frozen=True)
class ThresholdInfo:
    values: np.ndarray
    tuned: bool
    source: Path | None


MODEL_SPECS: dict[str, ModelSpec] = {
    "tfidf": ModelSpec(
        key="tfidf",
        label="TF-IDF + Logistic Regression",
        short_label="TF-IDF",
        representation="tfidf_logreg",
        threshold_filename="tfidf_logreg_validation_tuned.json",
        uses_bert_text=False,
        threshold_locations=("local", "metrics", "kaggle"),
    ),
    "word2vec": ModelSpec(
        key="word2vec",
        label="Word2Vec + Mean-Pooled LR",
        short_label="Word2Vec",
        representation="word2vec_meanpool_ovr",
        threshold_filename="word2vec_meanpool_ovr_validation_tuned.json",
        uses_bert_text=False,
        threshold_locations=("local", "kaggle", "metrics"),
    ),
    "fasttext": ModelSpec(
        key="fasttext",
        label="FastText + Mean-Pooled LR",
        short_label="FastText",
        representation="fasttext_meanpool_ovr",
        threshold_filename="fasttext_meanpool_ovr_validation_tuned.json",
        uses_bert_text=False,
        threshold_locations=("local", "kaggle", "metrics"),
    ),
    "glove": ModelSpec(
        key="glove",
        label="GloVe + Mean-Pooled LR",
        short_label="GloVe",
        representation="glove_meanpool_ovr",
        threshold_filename="glove_meanpool_ovr_validation_tuned.json",
        uses_bert_text=False,
        threshold_locations=("local", "kaggle", "metrics"),
    ),
    "bert": ModelSpec(
        key="bert",
        label="BERT-base-uncased (fine-tuned)",
        short_label="BERT",
        representation="bert_base_uncased_multilabel",
        threshold_filename="bert_base_uncased_multilabel_validation_tuned.json",
        uses_bert_text=True,
        threshold_locations=("local", "kaggle", "metrics"),
    ),
}

MODEL_KEYS = tuple(MODEL_SPECS)
_DISPLAY_BY_REPRESENTATION = {
    spec.representation: spec.label for spec in MODEL_SPECS.values()
}


def get_spec(model_key: str) -> ModelSpec:
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model: {model_key}")
    return MODEL_SPECS[model_key]


def display_name_for_representation(representation: str) -> str:
    return _DISPLAY_BY_REPRESENTATION.get(representation, representation)


def threshold_candidates(model_key: str) -> list[Path]:
    spec = get_spec(model_key)
    candidates: list[Path] = []
    for location in spec.threshold_locations:
        if location == "local":
            candidates.append(LOCAL_THRESHOLDS_DIR / spec.threshold_filename)
        elif location == "metrics":
            candidates.append(
                OUTPUT_DIR / "metrics" / spec.threshold_filename
            )
        elif location == "kaggle":
            candidates.append(
                OUTPUT_DIR
                / "kaggle_run"
                / "metrics"
                / spec.threshold_filename
            )
    return candidates


def model_status(model_key: str) -> ModelStatus:
    spec = get_spec(model_key)

    if model_key == "tfidf":
        primary = local_tfidf_path()
        resolved = resolve_tfidf_path()
        ready = resolved.exists()
        detail = "Ready" if ready else f"Missing: {primary}"
        return ModelStatus(
            key=model_key,
            label=spec.label,
            short_label=spec.short_label,
            ready=ready,
            primary_path=primary,
            detail=detail,
        )

    if model_key in EMBEDDING_MODELS:
        head = resolve_embedding_head_path(model_key)
        vectors = local_compact_vectors_path(model_key)
        if not vectors.exists():
            return ModelStatus(
                key=model_key,
                label=spec.label,
                short_label=spec.short_label,
                ready=False,
                primary_path=vectors,
                detail=f"Missing compact vectors: {vectors}",
            )
        if not head.exists():
            expected_head = local_embedding_head_path(model_key)
            return ModelStatus(
                key=model_key,
                label=spec.label,
                short_label=spec.short_label,
                ready=False,
                primary_path=expected_head,
                detail=f"Missing head: {expected_head}",
            )
        return ModelStatus(
            key=model_key,
            label=spec.label,
            short_label=spec.short_label,
            ready=True,
            primary_path=vectors,
            detail="Ready",
        )

    onnx_dir = local_bert_onnx_dir()
    ready = (onnx_dir / "model.onnx").exists() and (
        onnx_dir / "tokenizer.json"
    ).exists()
    return ModelStatus(
        key=model_key,
        label=spec.label,
        short_label=spec.short_label,
        ready=ready,
        primary_path=onnx_dir,
        detail="Ready" if ready else f"Missing ONNX artifacts: {onnx_dir}",
    )


def ready_model_keys() -> list[str]:
    return [
        model_key
        for model_key in MODEL_KEYS
        if model_status(model_key).ready
    ]


def load_model(model_key: str):
    get_spec(model_key)
    if model_key == "tfidf":
        return load_tfidf_model()
    if model_key in EMBEDDING_MODELS:
        return load_embedding_model(model_key)
    return load_bert_model()


def preprocess_texts(model_key: str, texts: Sequence[str]) -> list[str]:
    spec = get_spec(model_key)
    transform = bert_text if spec.uses_bert_text else clean_text
    return [transform(str(text)) for text in texts]


def threshold_info(model_key: str) -> ThresholdInfo:
    default_values = np.full(
        len(EKMAN_LABELS), DEFAULT_THRESHOLD, dtype=float
    )
    for path in threshold_candidates(model_key):
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            values = np.asarray(payload.get("thresholds", []), dtype=float)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if values.shape == (len(EKMAN_LABELS),):
            return ThresholdInfo(values=values, tuned=True, source=path)
    return ThresholdInfo(values=default_values, tuned=False, source=None)


def score_texts(
    model_key: str,
    model,
    texts: Sequence[str],
    progress_callback: Callable[[float], None] | None = None,
) -> np.ndarray:
    texts = list(texts)
    if not texts:
        return np.empty((0, len(EKMAN_LABELS)), dtype=float)

    batch_size = 32 if model_key == "bert" else 256
    batches = [
        texts[start : start + batch_size]
        for start in range(0, len(texts), batch_size)
    ]
    score_batches: list[np.ndarray] = []

    for index, batch in enumerate(batches):
        score_batches.append(
            np.asarray(model.predict_scores(batch), dtype=float)
        )
        if progress_callback is not None:
            progress_callback((index + 1) / len(batches))

    return np.vstack(score_batches)


def load_comparison_metrics() -> pd.DataFrame:
    path = OUTPUT_DIR / "kaggle_run" / "metrics" / "model_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(f"Model comparison metrics not found: {path}")
    return pd.read_csv(path)


def metrics_summary() -> pd.DataFrame:
    frame = load_comparison_metrics()

    def subset(split: str, policy: str) -> pd.DataFrame:
        selected = frame[
            (frame["split"] == split)
            & (frame["threshold_policy"] == policy)
        ].copy()
        return selected.set_index("representation")

    test_tuned = subset("test", "tuned")
    test_default = subset("test", "default")
    validation_tuned = subset("validation", "tuned")

    rows = []
    for representation in test_tuned.index:
        test_row = test_tuned.loc[representation]
        rows.append(
            {
                "Model": display_name_for_representation(representation),
                "Test macro-F1 (tuned)": float(test_row["macro_f1"]),
                "Test macro-F1 (default)": (
                    float(test_default.loc[representation, "macro_f1"])
                    if representation in test_default.index
                    else np.nan
                ),
                "Validation macro-F1 (tuned)": (
                    float(validation_tuned.loc[representation, "macro_f1"])
                    if representation in validation_tuned.index
                    else np.nan
                ),
                "Test micro-F1 (tuned)": float(test_row["micro_f1"]),
                "Test subset accuracy (tuned)": float(
                    test_row["subset_accuracy"]
                ),
                "Test hamming loss (tuned)": float(
                    test_row["hamming_loss"]
                ),
            }
        )

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(
        "Test macro-F1 (tuned)", ascending=False
    ).reset_index(drop=True)
    return summary
