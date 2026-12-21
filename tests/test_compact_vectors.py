from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.compact_vectors import (
    CompactWordVectors,
    load_compact_vectors,
    save_compact_vectors,
)
from src.embeddings import MeanPoolingEmbedder, load_word_vectors


class CompactVectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tokens = ["happy", "sad", "angry"]
        self.vectors = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    def test_round_trip_and_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.npz"
            save_compact_vectors(path, self.tokens, self.vectors)
            loaded = load_compact_vectors(path)

        self.assertEqual(loaded.vector_size, 3)
        self.assertEqual(len(loaded), 3)
        self.assertIn("happy", loaded)
        self.assertNotIn("missing", loaded)
        np.testing.assert_allclose(loaded["happy"], [1.0, 0.0, 0.0])
        with self.assertRaises(KeyError):
            _ = loaded["missing"]

    def test_mean_pooling_with_compact_vectors(self) -> None:
        compact = CompactWordVectors(self.tokens, self.vectors)
        embedder = MeanPoolingEmbedder(compact)
        matrix = embedder.transform(["happy sad missing", ""])
        np.testing.assert_allclose(matrix[0], [0.5, 0.5, 0.0])
        np.testing.assert_allclose(matrix[1], [0.0, 0.0, 0.0])

    def test_load_word_vectors_accepts_npz_without_gensim(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.npz"
            save_compact_vectors(path, self.tokens, self.vectors)
            loaded = load_word_vectors("unused-source", path)
        self.assertIsInstance(loaded, CompactWordVectors)
        np.testing.assert_allclose(loaded["angry"], [0.0, 0.0, 1.0])

    def test_unsupported_extension_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            save_compact_vectors(Path("vectors.txt"), self.tokens, self.vectors)

    def test_length_mismatch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            save_compact_vectors(
                Path("vectors.npz"),
                ["happy"],
                self.vectors,
            )


if __name__ == "__main__":
    unittest.main()
