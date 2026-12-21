from __future__ import annotations

from pathlib import Path

from .config import CHECKPOINTS_DIR, EMBEDDING_SOURCES, LOCAL_MODELS_DIR, slugify

DEFAULT_BERT_MODEL = "bert-base-uncased"


def _existing_or_primary(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def local_tfidf_path() -> Path:
    return LOCAL_MODELS_DIR / "tfidf_logreg.joblib"


def resolve_tfidf_path(checkpoint: Path | None = None) -> Path:
    if checkpoint is not None:
        return Path(checkpoint)
    return _existing_or_primary(
        local_tfidf_path(),
        CHECKPOINTS_DIR / "tfidf_logreg.joblib",
    )


def local_embedding_head_path(embedding_name: str) -> Path:
    if embedding_name not in EMBEDDING_SOURCES:
        raise ValueError(f"Unknown embedding model: {embedding_name}")
    return (
        LOCAL_MODELS_DIR
        / "embedding_heads"
        / f"{embedding_name}_meanpool_head.joblib"
    )


def resolve_embedding_head_path(
    embedding_name: str, head_path: Path | None = None
) -> Path:
    if head_path is not None:
        return Path(head_path)
    return _existing_or_primary(
        local_embedding_head_path(embedding_name),
        CHECKPOINTS_DIR / f"{embedding_name}_meanpool_head.joblib",
    )


def local_compact_vectors_path(embedding_name: str) -> Path:
    if embedding_name not in EMBEDDING_SOURCES:
        raise ValueError(f"Unknown embedding model: {embedding_name}")
    return LOCAL_MODELS_DIR / "embedding_vectors" / f"{embedding_name}.npz"


def local_bert_onnx_dir() -> Path:
    return LOCAL_MODELS_DIR / "bert_onnx"


def default_bert_checkpoint_dir(
    model_name: str = DEFAULT_BERT_MODEL,
) -> Path:
    return CHECKPOINTS_DIR / slugify(model_name) / "best_model"


def resolve_bert_path(checkpoint: Path | None = None) -> Path:
    if checkpoint is not None:
        return Path(checkpoint)
    onnx_dir = local_bert_onnx_dir()
    if (onnx_dir / "model.onnx").exists():
        return onnx_dir
    return default_bert_checkpoint_dir()
