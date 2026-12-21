from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    result = np.empty_like(logits)

    positive = logits >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))

    exp_values = np.exp(logits[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)

    return result


class OnnxBertModel:
    def __init__(
        self,
        model_dir: Path,
        max_length: int = 64,
        batch_size: int = 32,
    ) -> None:
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "model.onnx"
        self.tokenizer_path = self.model_dir / "tokenizer.json"

        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX BERT model not found: {self.model_path}")
        if not self.tokenizer_path.exists():
            raise FileNotFoundError(
                f"BERT tokenizer not found: {self.tokenizer_path}"
            )

        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.max_length = int(max_length)
        self.batch_size = int(batch_size)

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        self.input_names = {
            model_input.name for model_input in self.session.get_inputs()
        }
        output_names = [model_output.name for model_output in self.session.get_outputs()]
        self.output_name = (
            "logits" if "logits" in output_names else output_names[0]
        )

        missing_inputs = {"input_ids", "attention_mask"} - self.input_names
        if missing_inputs:
            raise ValueError(
                f"ONNX BERT model is missing inputs: {sorted(missing_inputs)}"
            )

        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        pad_id = self.tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            raise ValueError("Tokenizer is missing required token '[PAD]'")
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.enable_padding(pad_id=int(pad_id), pad_token="[PAD]")

    def _feeds(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        encodings = self.tokenizer.encode_batch([str(text) for text in texts])
        feeds = {
            "input_ids": np.asarray(
                [encoding.ids for encoding in encodings], dtype=np.int64
            ),
            "attention_mask": np.asarray(
                [encoding.attention_mask for encoding in encodings],
                dtype=np.int64,
            ),
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.asarray(
                [encoding.type_ids for encoding in encodings], dtype=np.int64
            )
        return feeds

    def predict_scores(self, texts: Sequence[str]) -> np.ndarray:
        texts = [str(text) for text in texts]
        if not texts:
            return np.empty((0, 0), dtype=np.float64)

        batches = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            logits = self.session.run(
                [self.output_name],
                self._feeds(batch),
            )[0]
            batches.append(_sigmoid(logits))

        return np.vstack(batches)
