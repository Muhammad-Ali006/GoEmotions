"""Fine-tuning a Hugging Face transformer for multi-label classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EvalPrediction,
    Trainer,
    TrainingArguments,
)

from .config import CHECKPOINTS_DIR, DEFAULT_THRESHOLD, TransformerConfig, slugify
from .data import TextDataset


class EmotionDataset(Dataset):
    """Tokenised comments with their multi-hot emotion targets."""

    def __init__(self, dataset: TextDataset, tokenizer, max_length: int) -> None:
        self.encodings = tokenizer(
            list(dataset.texts),
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        self.labels = np.asarray(dataset.targets, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            key: torch.tensor(value[index])
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.float32)
        return item


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable element-wise sigmoid."""
    logits = np.asarray(logits, dtype=float)
    result = np.empty_like(logits)

    positive = logits >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))

    exp_values = np.exp(logits[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)

    return result


def _compute_hf_metrics(eval_prediction: EvalPrediction) -> dict[str, float]:
    logits, labels = eval_prediction
    predictions = (_sigmoid(logits) >= DEFAULT_THRESHOLD).astype(int)

    return {
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "micro_f1": float(
            f1_score(labels, predictions, average="micro", zero_division=0)
        ),
    }


@dataclass(frozen=True)
class TransformerArtifacts:
    """Per-label probabilities and the saved best checkpoint."""

    validation_scores: np.ndarray
    test_scores: np.ndarray
    model_dir: Path


def train_transformer(
    train: TextDataset,
    validation: TextDataset,
    test: TextDataset,
    label_columns: Sequence[str],
    config: TransformerConfig = TransformerConfig(),
    output_dir: Path = CHECKPOINTS_DIR,
) -> TransformerArtifacts:
    """Fine-tune a BERT-family model and return validation/test probabilities."""
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    id2label = {index: label for index, label in enumerate(label_columns)}
    label2id = {label: index for index, label in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(label_columns),
        problem_type="multi_label_classification",
        id2label=id2label,
        label2id=label2id,
    )

    train_dataset = EmotionDataset(train, tokenizer, config.max_length)
    validation_dataset = EmotionDataset(validation, tokenizer, config.max_length)
    test_dataset = EmotionDataset(test, tokenizer, config.max_length)

    run_dir = output_dir / slugify(config.model_name)
    training_args = TrainingArguments(
        output_dir=str(run_dir),
        overwrite_output_dir=True,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.epochs,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=config.fp16 and torch.cuda.is_available(),
        seed=config.seed,
        report_to="none",
        save_total_limit=1,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        compute_metrics=_compute_hf_metrics,
    )
    trainer.train()

    validation_logits = trainer.predict(validation_dataset).predictions
    test_logits = trainer.predict(test_dataset).predictions

    model_dir = run_dir / "best_model"
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    return TransformerArtifacts(
        validation_scores=_sigmoid(validation_logits),
        test_scores=_sigmoid(test_logits),
        model_dir=model_dir,
    )
