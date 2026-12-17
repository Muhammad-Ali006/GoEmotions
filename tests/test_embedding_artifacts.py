from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from src.embeddings import (
    load_embedding_head,
    save_embedding_head,
    train_embedding_classifier,
)


class FakeVectors:
    vector_size = 4

    def __init__(self) -> None:
        self._table = {
            "happy": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "sad": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "angry": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "calm": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        }

    def __getitem__(self, token: str) -> np.ndarray:
        if token not in self._table:
            raise KeyError(token)
        return self._table[token]


class WrongSizeVectors(FakeVectors):
    vector_size = 3


class EmbeddingArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vectors = FakeVectors()
        self.texts = ["happy happy", "sad sad", "happy calm", "sad angry"]
        self.targets = np.array(
            [
                [1, 0],
                [0, 1],
                [1, 0],
                [0, 1],
            ],
            dtype=int,
        )
        self.model = train_embedding_classifier(
            self.texts,
            self.targets,
            ("joy", "sadness"),
            self.vectors,
            "fake_meanpool_ovr",
        )

    def test_head_round_trip_does_not_store_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.joblib"
            save_embedding_head(self.model, path, "fake-vectors")

            payload = joblib.load(path)
            self.assertNotIn("word_vectors", payload)
            self.assertNotIn("embed", payload)
            self.assertEqual(payload["vector_size"], 4)
            self.assertEqual(tuple(payload["label_columns"]), ("joy", "sadness"))

            loaded = load_embedding_head(path, self.vectors)
            scores = loaded.predict_scores(["happy", "sad"])

            self.assertEqual(scores.shape, (2, 2))
            self.assertTrue(np.isfinite(scores).all())
            self.assertEqual(loaded.label_columns, ("joy", "sadness"))

    def test_vector_size_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.joblib"
            save_embedding_head(self.model, path, "fake-vectors")

            with self.assertRaises(ValueError):
                load_embedding_head(path, WrongSizeVectors())

    def test_missing_head_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.joblib"
            with self.assertRaises(FileNotFoundError):
                load_embedding_head(path, self.vectors)


if __name__ == "__main__":
    unittest.main()
