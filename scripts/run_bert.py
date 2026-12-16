"""Fine-tune and evaluate a BERT-family transformer."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import (
    BERT_TEXT_COLUMN,
    PREPROCESSED_CSV,
    TransformerConfig,
    slugify,
)
from src.data import load_splits, to_text_dataset
from src.experiment import evaluate_predictions, print_summary
from src.transformer import train_transformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=TransformerConfig.model_name,
        help="Hugging Face model name (default: %(default)s)",
    )
    parser.add_argument("--epochs", type=int, default=TransformerConfig.epochs)
    parser.add_argument(
        "--batch-size", type=int, default=TransformerConfig.batch_size
    )
    parser.add_argument(
        "--max-length", type=int, default=TransformerConfig.max_length
    )
    parser.add_argument(
        "--learning-rate", type=float, default=TransformerConfig.learning_rate
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable mixed precision (useful on CPU).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PREPROCESSED_CSV,
        help="Preprocessed GoEmotions CSV (default: %(default)s)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    splits = load_splits(args.data, text_column=BERT_TEXT_COLUMN)

    train = to_text_dataset(splits.train, BERT_TEXT_COLUMN, splits.label_columns)
    datasets = {
        "validation": to_text_dataset(
            splits.validation, BERT_TEXT_COLUMN, splits.label_columns
        ),
        "test": to_text_dataset(
            splits.test, BERT_TEXT_COLUMN, splits.label_columns
        ),
    }

    config = TransformerConfig(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        learning_rate=args.learning_rate,
        fp16=not args.no_fp16,
    )
    artifacts = train_transformer(
        train,
        datasets["validation"],
        datasets["test"],
        splits.label_columns,
        config,
    )

    results = evaluate_predictions(
        name=f"{config.model_name} (multi-label)",
        representation=f"{slugify(config.model_name)}_multilabel",
        datasets=datasets,
        scores_by_split={
            "validation": artifacts.validation_scores,
            "test": artifacts.test_scores,
        },
        label_columns=splits.label_columns,
    )

    print_summary(results)
    print(f"\nBest checkpoint: {artifacts.model_dir}")


if __name__ == "__main__":
    main()
