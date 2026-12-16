"""Train and evaluate the TF-IDF + logistic-regression baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.classical import train_tfidf_logreg
from src.config import CHECKPOINTS_DIR, PREPROCESSED_CSV, TEXT_COLUMN
from src.data import load_splits, to_text_dataset
from src.experiment import evaluate_predictions, print_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=PREPROCESSED_CSV,
        help="Preprocessed GoEmotions CSV (default: %(default)s)",
    )
    return parser.parse_args()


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

    model = train_tfidf_logreg(train.texts, train.targets, splits.label_columns)
    checkpoint = CHECKPOINTS_DIR / "tfidf_logreg.joblib"
    model.save(checkpoint)

    scores = {
        split_name: model.predict_scores(dataset.texts)
        for split_name, dataset in datasets.items()
    }
    results = evaluate_predictions(
        name="TF-IDF + Logistic Regression",
        representation=model.representation,
        datasets=datasets,
        scores_by_split=scores,
        label_columns=splits.label_columns,
    )

    print_summary(results)
    print(f"\nModel checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
