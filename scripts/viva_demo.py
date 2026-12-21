"""Show how independent sigmoid outputs handle 1, 2, or 3 emotions.

This is a command-line demo, not a GUI:

    python -m scripts.viva_demo --model tfidf --text "I feel happy but also sad."
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import DEFAULT_THRESHOLD, EKMAN_LABELS
from src.inference import EMBEDDING_MODELS, score_bert, score_embedding, score_tfidf
from src.thresholds import apply_thresholds, decode

DEFAULT_EXAMPLES = (
    "I am so happy and grateful, but I also feel sad that it is over.",
    "Wow .. this is more terrifying than if they were a ghost ! Amazing twist",
    "I hate the message that's being pushed, and it's even worse that it is being pushed by this guy.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("tfidf", *EMBEDDING_MODELS, "bert", "bert-base-uncased"),
        default="tfidf",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="TF-IDF file, embedding head file, or BERT/ONNX directory.",
    )
    parser.add_argument(
        "--vectors-path",
        type=Path,
        default=None,
        help="Optional local .npz/.kv/.vec/.txt vectors file for embedding models.",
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
    args = parser.parse_args()

    if args.vectors_path is not None and args.model not in EMBEDDING_MODELS:
        parser.error("--vectors-path can only be used with embedding models")

    return args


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
        scores = score_tfidf(texts, args.checkpoint)
    elif args.model in ("bert", "bert-base-uncased"):
        scores = score_bert(texts, args.checkpoint, args.max_length)
    else:
        scores = score_embedding(
            texts,
            args.model,
            head_path=args.checkpoint,
            vectors_path=args.vectors_path,
        )

    print_predictions(texts, scores, args.threshold, args.fallback)


if __name__ == "__main__":
    main()
