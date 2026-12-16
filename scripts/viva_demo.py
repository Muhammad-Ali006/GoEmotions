"""Show how independent sigmoid outputs handle 1, 2, or 3 emotions.

This is a command-line demo, not a GUI:

    python -m scripts.viva_demo --model tfidf --text "I feel happy but also sad."
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import CHECKPOINTS_DIR, DEFAULT_THRESHOLD, EKMAN_LABELS, slugify
from src.models import SklearnMultiLabelModel
from src.thresholds import apply_thresholds, decode

DEFAULT_EXAMPLES = (
    "I am so happy and grateful, but I also feel sad that it is over.",
    "Wow .. this is more terrifying than if they were a ghost ! Amazing twist",
    "I hate the message that's being pushed, and it's even worse that it is being pushed by this guy.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("tfidf", "bert"), default="tfidf")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Model file (TF-IDF) or directory (BERT).",
    )
    parser.add_argument(
        "--text",
        action="append",
        default=None,
        help="Text to score; repeat for several examples.",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD
    )
    parser.add_argument(
        "--fallback",
        choices=("top1", "none"),
        default="top1",
        help="Policy when no emotion crosses the threshold.",
    )
    parser.add_argument("--max-length", type=int, default=64)
    return parser.parse_args()


def score_tfidf(texts: list[str], checkpoint: Path) -> np.ndarray:
    model = SklearnMultiLabelModel.load(checkpoint)
    return model.predict_scores(texts)


def score_bert(texts: list[str], checkpoint: Path, max_length: int) -> np.ndarray:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        logits = model(**encoded).logits
        probabilities = torch.sigmoid(logits).cpu().numpy()

    return probabilities


def print_predictions(
    texts: list[str],
    scores: np.ndarray,
    threshold: float,
    fallback: str,
) -> None:
    thresholds = np.full(scores.shape[1], threshold, dtype=float)
    raw_predictions = apply_thresholds(scores, thresholds)
    final_predictions = decode(scores, thresholds, fallback=fallback)

    for text, row, raw, final in zip(
        texts, scores, raw_predictions, final_predictions
    ):
        print("\n" + "=" * 72)
        print(f"Text: {text}")
        print("-" * 72)
        order = np.argsort(row)[::-1]
        for index in order:
            marker = "YES" if row[index] >= threshold else "   "
            print(f"{EKMAN_LABELS[index]:<10} {row[index]:.4f}  {marker}")

        raw_labels = [EKMAN_LABELS[i] for i in np.flatnonzero(raw)]
        final_labels = [EKMAN_LABELS[i] for i in np.flatnonzero(final)]

        print("-" * 72)
        print(f"Above {threshold:.2f}: {', '.join(raw_labels) or 'none'}")
        print(f"Final prediction ({fallback} fallback): {', '.join(final_labels)}")


def main() -> None:
    args = parse_args()
    texts = args.text or list(DEFAULT_EXAMPLES)

    if args.model == "tfidf":
        checkpoint = args.checkpoint or (CHECKPOINTS_DIR / "tfidf_logreg.joblib")
        scores = score_tfidf(texts, checkpoint)
    else:
        checkpoint = args.checkpoint or (
            CHECKPOINTS_DIR / slugify("bert-base-uncased") / "best_model"
        )
        scores = score_bert(texts, checkpoint, args.max_length)

    print_predictions(texts, scores, args.threshold, args.fallback)


if __name__ == "__main__":
    main()
