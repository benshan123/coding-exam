"""向量索引: numpy 矩阵 + 余弦相似度.

10-100 篇文档的场景下, 暴力 matmul 比任何 ANN 都简单且足够快.
"""
from __future__ import annotations

from threading import RLock

import numpy as np

from app.config import BGE_M3_DIM


class VectorIndex:
    def __init__(self, dim: int = BGE_M3_DIM) -> None:
        self._lock = RLock()
        self._dim = dim
        self._ids: list[str] = []
        self._matrix: np.ndarray = np.zeros((0, dim), dtype=np.float32)

    def upsert(self, doc_id: str, vec: np.ndarray) -> None:
        """已存在则覆盖, 否则追加."""
        if vec.shape != (self._dim,):
            raise ValueError(f"expected shape ({self._dim},), got {vec.shape}")
        with self._lock:
            if doc_id in self._ids:
                row = self._ids.index(doc_id)
                self._matrix[row] = vec
            else:
                self._ids.append(doc_id)
                self._matrix = np.vstack([self._matrix, vec[None, :]])

    def replace_all(self, ids: list[str], matrix: np.ndarray) -> None:
        if matrix.shape != (len(ids), self._dim):
            raise ValueError(
                f"expected shape ({len(ids)}, {self._dim}), got {matrix.shape}"
            )
        with self._lock:
            self._ids = list(ids)
            self._matrix = matrix.astype(np.float32)

    def search(self, q_vec: np.ndarray, top_k: int = 5, min_score: float = 0.25):
        """返回 [(doc_id, score), ...], 按 score 倒序."""
        with self._lock:
            if self._matrix.shape[0] == 0:
                return []
            sims = (self._matrix @ q_vec).astype(float)
            order = np.argsort(-sims)
            results = []
            for idx in order:
                score = float(sims[idx])
                if score < min_score:
                    break
                results.append((self._ids[idx], score))
                if len(results) >= top_k:
                    break
            return results

    def size(self) -> int:
        return len(self._ids)
