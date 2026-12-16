"""Tests for thresholding, decoding, and aggregate metrics."""

from __future__ import annotations

import unittest

import numpy as np

from src.evaluate import compute_metrics
from src.thresholds import (
    apply_thresholds,
    decode,
    default_thresholds,
    tune_per_label_thresholds,
)


class ThresholdTests(unittest.TestCase):
    def test_every_label_is_decided_independently(self) -> None:
        scores = np.array([[0.9, 0.8, 0.7, 0.1]])
        predictions = apply_thresholds(scores, default_thresholds(4))
        np.testing.assert_array_equal(predictions, [[1, 1, 1, 0]])

    def test_top1_fallback_fills_an_empty_prediction(self) -> None:
        scores = np.array([[0.2, 0.4, 0.1]])
        predictions = decode(scores, default_thresholds(3), fallback="top1")
        np.testing.assert_array_equal(predictions, [[0, 1, 0]])

    def test_none_fallback_allows_empty_predictions(self) -> None:
        scores = np.array([[0.2, 0.4, 0.1]])
        predictions = decode(scores, default_thresholds(3), fallback="none")
        np.testing.assert_array_equal(predictions, [[0, 0, 0]])

    def test_threshold_count_must_match_labels(self) -> None:
        with self.assertRaises(ValueError):
            apply_thresholds(np.zeros((2, 3)), np.array([0.5]))

    def test_tuning_returns_one_threshold_per_label(self) -> None:
        rng = np.random.default_rng(0)
        scores = rng.random((100, 3))
        targets = (scores > 0.5).astype(int)

        thresholds = tune_per_label_thresholds(targets, scores)

        self.assertEqual(thresholds.shape, (3,))
        self.assertTrue(((thresholds >= 0.05) & (thresholds <= 0.95)).all())


class MetricTests(unittest.TestCase):
    def test_perfect_predictions_score_one(self) -> None:
        targets = np.array([[1, 0, 1], [0, 1, 0]])
        metrics = compute_metrics(targets, targets)

        self.assertAlmostEqual(metrics.macro_f1, 1.0)
        self.assertAlmostEqual(metrics.micro_f1, 1.0)
        self.assertAlmostEqual(metrics.subset_accuracy, 1.0)
        self.assertAlmostEqual(metrics.hamming_loss, 0.0)

    def test_shape_mismatch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_metrics(np.zeros((2, 3)), np.zeros((3, 2)))


if __name__ == "__main__":
    unittest.main()
