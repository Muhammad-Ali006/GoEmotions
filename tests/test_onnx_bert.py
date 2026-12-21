from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.onnx_bert import OnnxBertModel, _sigmoid


class FakeEncoding:
    ids = [101, 2054, 102]
    attention_mask = [1, 1, 1]
    type_ids = [0, 0, 0]


class FakeTokenizer:
    def encode_batch(self, texts):
        return [FakeEncoding() for _ in texts]


class FakeSession:
    def __init__(self) -> None:
        self.calls = []

    def run(self, output_names, feeds):
        self.calls.append((output_names, feeds))
        batch_size = feeds["input_ids"].shape[0]
        logits = np.zeros((batch_size, 7), dtype=np.float64)
        return [logits]


class OnnxBertTests(unittest.TestCase):
    def test_sigmoid_is_stable(self) -> None:
        result = _sigmoid(np.array([0.0, 1000.0, -1000.0]))
        np.testing.assert_allclose(result, [0.5, 1.0, 0.0])

    def test_predict_scores_batches_and_builds_feeds(self) -> None:
        model = object.__new__(OnnxBertModel)
        model.session = FakeSession()
        model.tokenizer = FakeTokenizer()
        model.input_names = {
            "input_ids",
            "attention_mask",
            "token_type_ids",
        }
        model.output_name = "logits"
        model.max_length = 64
        model.batch_size = 2

        scores = model.predict_scores(["one", "two", "three"])

        self.assertEqual(scores.shape, (3, 7))
        np.testing.assert_allclose(scores, 0.5)
        self.assertEqual(len(model.session.calls), 2)
        first_output, first_feeds = model.session.calls[0]
        second_output, second_feeds = model.session.calls[1]
        self.assertEqual(first_output, ["logits"])
        self.assertEqual(second_output, ["logits"])
        self.assertEqual(first_feeds["input_ids"].shape, (2, 3))
        self.assertEqual(second_feeds["input_ids"].shape, (1, 3))
        self.assertIn("token_type_ids", first_feeds)

    def test_empty_input_returns_empty_scores(self) -> None:
        model = object.__new__(OnnxBertModel)
        model.batch_size = 2

        scores = model.predict_scores([])

        self.assertEqual(scores.shape, (0, 0))

    def test_missing_model_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                OnnxBertModel(Path(directory) / "missing")


if __name__ == "__main__":
    unittest.main()
