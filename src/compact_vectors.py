from __future__ import annotations

from pathlib import Path

import numpy as np


class CompactWordVectors:
    def __init__(self, tokens, vectors) -> None:
        tokens = [str(token) for token in tokens]
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError(f"vectors must be 2-D, got shape {vectors.shape}")
        if len(tokens) != vectors.shape[0]:
            raise ValueError(
                f"token and vector counts differ: {len(tokens)} != {vectors.shape[0]}"
            )

        self._tokens = tuple(tokens)
        self._vectors = vectors
        self._index = {token: index for index, token in enumerate(self._tokens)}
        self.vector_size = int(vectors.shape[1])

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, token: object) -> bool:
        return token in self._index

    def __getitem__(self, token: str) -> np.ndarray:
        index = self._index.get(token)
        if index is None:
            raise KeyError(token)
        return self._vectors[index]


def save_compact_vectors(path: Path, tokens, vectors) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError(f"Compact vectors must use the .npz suffix: {path}")

    token_array = np.asarray([str(token) for token in tokens], dtype=np.str_)
    vector_array = np.asarray(vectors, dtype=np.float32)
    if vector_array.ndim != 2:
        raise ValueError(f"vectors must be 2-D, got shape {vector_array.shape}")
    if token_array.shape[0] != vector_array.shape[0]:
        raise ValueError(
            f"token and vector counts differ: {token_array.shape[0]} != {vector_array.shape[0]}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        tokens=token_array,
        vectors=vector_array,
    )
    return path


def load_compact_vectors(path: Path) -> CompactWordVectors:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Compact vectors not found: {path}")

    with np.load(path, allow_pickle=False) as data:
        if "tokens" not in data or "vectors" not in data:
            raise ValueError(
                f"Compact vectors must contain 'tokens' and 'vectors': {path}"
            )
        tokens = data["tokens"].tolist()
        vectors = data["vectors"]

    return CompactWordVectors(tokens, vectors)
