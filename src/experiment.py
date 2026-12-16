"""Reusable evaluation loop: default thresholds versus tuned thresholds."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .data import TextDataset
from .results import ExperimentResult
from .thresholds import default_thresholds, tune_per_label_thresholds


def evaluate_predictions(
    *,
    name: str,
    representation: str,
    datasets: Mapping[str, TextDataset],
    scores_by_split: Mapping[str, np.ndarray],
    label_columns: Sequence[str],
    fallback: str = "top1",
) -> dict[str, dict[str, ExperimentResult]]:
    """Evaluate one model on every provided split and threshold policy.

    Per-label thresholds are tuned on the validation split only. Both the
    default 0.5 policy and the tuned policy are evaluated on every split so the
    effect of thresholding is explicit in the results.
    """
    if "validation" not in datasets or "validation" not in scores_by_split:
        raise ValueError("validation data is required to tune thresholds")

    validation = datasets["validation"]
    tuned = tune_per_label_thresholds(
        validation.targets, scores_by_split["validation"]
    )
    policies = {
        "default": default_thresholds(len(label_columns)),
        "tuned": tuned,
    }

    results: dict[str, dict[str, ExperimentResult]] = {}

    for split_name, dataset in datasets.items():
        if split_name not in scores_by_split:
            raise ValueError(f"missing scores for split '{split_name}'")

        for policy_name, thresholds in policies.items():
            result = ExperimentResult.from_scores(
                name=name,
                representation=representation,
                split=split_name,
                threshold_policy=policy_name,
                texts=dataset.texts,
                y_true=dataset.targets,
                scores=scores_by_split[split_name],
                thresholds=thresholds,
                label_columns=label_columns,
                fallback=fallback,
            )
            result.save()
            results.setdefault(split_name, {})[policy_name] = result

    return results


def print_summary(results: Mapping[str, Mapping[str, ExperimentResult]]) -> None:
    """Print a compact comparison table for the current run."""
    header = f"{'split':<10} {'policy':<8} {'macro-F1':>9} {'micro-F1':>9} {'weighted-F1':>12} {'subset-acc':>11} {'hamming':>8}"
    print(header)
    print("-" * len(header))

    for split_name, policies in results.items():
        for policy_name, result in policies.items():
            metrics = result.metrics
            print(
                f"{split_name:<10} {policy_name:<8} "
                f"{metrics.macro_f1:>9.4f} {metrics.micro_f1:>9.4f} "
                f"{metrics.weighted_f1:>12.4f} {metrics.subset_accuracy:>11.4f} "
                f"{metrics.hamming_loss:>8.4f}"
            )
