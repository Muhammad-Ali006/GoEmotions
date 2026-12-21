from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.gui import registry


class RegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        root = Path(self._temp.name)
        self.d_root = root / "d_models"
        self.c_root = root / "c_outputs"
        self.d_root.mkdir()
        self.c_root.mkdir()
        for patcher in (
            patch("src.local_models.LOCAL_MODELS_DIR", self.d_root),
            patch("src.local_models.CHECKPOINTS_DIR", self.c_root),
            patch(
                "src.gui.registry.LOCAL_THRESHOLDS_DIR",
                self.d_root / "thresholds",
            ),
            patch("src.gui.registry.OUTPUT_DIR", self.c_root),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self._temp.cleanup)

    def _write(self, path: Path, content: str = "") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def _write_thresholds(self, path: Path, value: float) -> None:
        self._write(
            path,
            json.dumps({"thresholds": [value] * len(registry.EKMAN_LABELS)}),
        )

    def test_tfidf_prefers_d_and_falls_back_to_c(self) -> None:
        self.assertFalse(registry.model_status("tfidf").ready)

        self._write(self.c_root / "tfidf_logreg.joblib")
        status = registry.model_status("tfidf")
        self.assertTrue(status.ready)
        self.assertEqual(status.primary_path, self.d_root / "tfidf_logreg.joblib")

        self._write(self.d_root / "tfidf_logreg.joblib")
        self.assertTrue(registry.model_status("tfidf").ready)

    def test_embedding_requires_head_and_compact_vectors(self) -> None:
        vectors = self.d_root / "embedding_vectors" / "word2vec.npz"
        head = (
            self.d_root
            / "embedding_heads"
            / "word2vec_meanpool_head.joblib"
        )

        self.assertFalse(registry.model_status("word2vec").ready)

        self._write(vectors)
        self.assertFalse(registry.model_status("word2vec").ready)

        self._write(head)
        self.assertTrue(registry.model_status("word2vec").ready)

        self._write(
            self.c_root / "word2vec_meanpool_head.joblib"
        )
        self._write(head)
        self.assertTrue(registry.model_status("word2vec").ready)

    def test_bert_requires_onnx_and_tokenizer(self) -> None:
        onnx_dir = self.d_root / "bert_onnx"
        self.assertFalse(registry.model_status("bert").ready)

        self._write(onnx_dir / "model.onnx")
        self.assertFalse(registry.model_status("bert").ready)

        self._write(onnx_dir / "tokenizer.json")
        self.assertTrue(registry.model_status("bert").ready)

    def test_thresholds_prefer_local_then_kaggle(self) -> None:
        local_path = (
            self.d_root
            / "thresholds"
            / "bert_base_uncased_multilabel_validation_tuned.json"
        )
        kaggle_path = (
            self.c_root
            / "kaggle_run"
            / "metrics"
            / "bert_base_uncased_multilabel_validation_tuned.json"
        )

        self._write_thresholds(local_path, 0.31)
        self._write_thresholds(kaggle_path, 0.42)

        info = registry.threshold_info("bert")
        self.assertTrue(info.tuned)
        self.assertEqual(info.source, local_path)
        self.assertTrue((info.values == 0.31).all())

        local_path.unlink()
        info = registry.threshold_info("bert")
        self.assertTrue(info.tuned)
        self.assertEqual(info.source, kaggle_path)
        self.assertTrue((info.values == 0.42).all())

        kaggle_path.unlink()
        info = registry.threshold_info("bert")
        self.assertFalse(info.tuned)
        self.assertIsNone(info.source)
        self.assertTrue((info.values == 0.5).all())

    def test_metrics_summary_sorts_by_test_macro_f1(self) -> None:
        rows = [
            (
                "BERT",
                "bert_base_uncased_multilabel",
                "test",
                "tuned",
                0.63,
                0.70,
                0.55,
                0.09,
            ),
            (
                "BERT",
                "bert_base_uncased_multilabel",
                "test",
                "default",
                0.62,
                0.69,
                0.63,
                0.09,
            ),
            (
                "BERT",
                "bert_base_uncased_multilabel",
                "validation",
                "tuned",
                0.64,
                0.71,
                0.57,
                0.09,
            ),
            (
                "TF-IDF",
                "tfidf_logreg",
                "test",
                "tuned",
                0.55,
                0.61,
                0.40,
                0.14,
            ),
            (
                "TF-IDF",
                "tfidf_logreg",
                "test",
                "default",
                0.53,
                0.60,
                0.42,
                0.14,
            ),
            (
                "TF-IDF",
                "tfidf_logreg",
                "validation",
                "tuned",
                0.54,
                0.61,
                0.41,
                0.14,
            ),
        ]
        frame = pd.DataFrame(
            rows,
            columns=[
                "name",
                "representation",
                "split",
                "threshold_policy",
                "macro_f1",
                "micro_f1",
                "subset_accuracy",
                "hamming_loss",
            ],
        )
        path = self.c_root / "kaggle_run" / "metrics" / "model_comparison.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)

        summary = registry.metrics_summary()

        self.assertEqual(summary.iloc[0]["Model"], "BERT-base-uncased (fine-tuned)")
        self.assertAlmostEqual(summary.iloc[0]["Test macro-F1 (tuned)"], 0.63)
        self.assertAlmostEqual(summary.iloc[1]["Test macro-F1 (tuned)"], 0.55)
        self.assertIn("Test macro-F1 (default)", summary.columns)
        self.assertIn("Validation macro-F1 (tuned)", summary.columns)


if __name__ == "__main__":
    unittest.main()
