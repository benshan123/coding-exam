"""vLLM bge-m3 OpenAI 兼容 embedding 客户端.

vLLM 暴露的端点形如 POST {base_url}/v1/embeddings, 请求体:
  {"model": "BAAI/bge-m3", "input": ["text1", "text2"]}
响应体:
  {"data": [{"embedding": [...], "index": 0}, ...]}

我们直接用 httpx 打, 不引 openai SDK (省一个大依赖只为一个端点).
"""
from __future__ import annotations

import httpx
import numpy as np

from app.config import (
    BGE_M3_BASE_URL,
    BGE_M3_DIM,
    BGE_M3_MODEL_NAME,
    BGE_M3_TIMEOUT_SEC,
    embedding_configured,
)


class EmbeddingError(RuntimeError):
    pass


class EmbeddingClient:
    """同步客户端. demo 量级下不需要异步, 而且 ingest 流水线本身是同步的."""

    def __init__(
        self,
        base_url: str = BGE_M3_BASE_URL,
        model: str = BGE_M3_MODEL_NAME,
        timeout: float = BGE_M3_TIMEOUT_SEC,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._http = httpx.Client(timeout=timeout)

    def embed(self, texts: list[str]) -> np.ndarray:
        """编码一批文本, 返回 (N, dim) 的 L2 归一化矩阵.

        失败时抛 EmbeddingError, 调用方决定降级策略.
        """
        if not texts:
            return np.zeros((0, BGE_M3_DIM), dtype=np.float32)
        if not embedding_configured():
            raise EmbeddingError(
                f"BGE_M3_BASE_URL is still placeholder ({self.base_url}); "
                "set env var BGE_M3_BASE_URL or edit app/config.py."
            )
        try:
            resp = self._http.post(
                f"{self.base_url}/v1/embeddings",
                json={"model": self.model, "input": texts},
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"embedding request failed: {exc}") from exc

        data = resp.json().get("data", [])
        if len(data) != len(texts):
            raise EmbeddingError(
                f"embedding count mismatch: got {len(data)}, expected {len(texts)}"
            )
        # vLLM 不保证 sort by index; 按 index 重排稳一点
        data_sorted = sorted(data, key=lambda d: d.get("index", 0))
        arr = np.asarray([d["embedding"] for d in data_sorted], dtype=np.float32)
        return _l2_normalize(arr)


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


# 模块级单例; 测试通过 monkeypatch app.embeddings.client 注入 fake
client = EmbeddingClient()
