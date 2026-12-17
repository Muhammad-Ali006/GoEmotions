"""Train and evaluate pretrained static word embeddings."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

from src.config import EMBEDDING_SOURCES, PREPROCESSED_CSV, TEXT_COLUMN
from src.data import load_splits, to_text_dataset
from src.embeddings import (
    load_word_vectors,
    save_embedding_head,
    train_embedding_classifier,
)
from src.experiment import evaluate_predictions, print_summary
from src.inference import embedding_head_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedding",
        choices=(*EMBEDDING_SOURCES, "all"),
        default="all",
        help="Which pretrained embedding to evaluate.",
    )
    parser.add_argument(
        "--vectors-path",
        type=Path,
        default=None,
        help="Optional local .kv/.vec/.txt vectors file (single embedding only).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PREPROCESSED_CSV,
        help="Preprocessed GoEmotions CSV (default: %(default)s)",
    )
    args = parser.parse_args()

    if args.vectors_path is not None and args.embedding == "all":
        parser.error("--vectors-path can only be used with a single --embedding")

    return args


def main() -> None:
    args = parse_args()
    splits = load_splits(args.data)

    train = to_text_dataset(splits.train, TEXT_COLUMN, splits.label_columns)
    datasets = {
        "validation": to_text_dataset(
            splits.validation, TEXT_COLUMN, splits.label_columns
        ),
        "test": to_text_dataset(splits.test, TEXT_COLUMN, splits.label_columns),
    }

    names = tuple(EMBEDDING_SOURCES) if args.embedding == "all" else (args.embedding,)

    for embedding_name in names:
        print(f"\n=== Loading {embedding_name} vectors ===")
        word_vectors = load_word_vectors(
            EMBEDDING_SOURCES[embedding_name], args.vectors_path
        )
        representation = f"{embedding_name}_meanpool_ovr"
        model = train_embedding_classifier(
            train.texts,
            train.targets,
            splits.label_columns,
            word_vectors,
            representation,
        )
        head_path = embedding_head_path(embedding_name)
        save_embedding_head(model, head_path, EMBEDDING_SOURCES[embedding_name])
        print(f"Head checkpoint: {head_path}")

        scores = {
            split_name: model.predict_scores(dataset.texts)
            for split_name, dataset in datasets.items()
        }
        results = evaluate_predictions(
            name=f"{embedding_name} + mean-pooled Logistic Regression",
            representation=representation,
            datasets=datasets,
            scores_by_split=scores,
            label_columns=splits.label_columns,
        )
        print_summary(results)

        del model, word_vectors
        gc.collect()

    print(
        "\nLightweight embedding heads were saved under outputs/checkpoints. "
        "The pretrained vector tables are loaded separately at inference time."
    )


if __name__ == "__main__":
    main()
