"""进程内文档库 + BM25 索引 + 向量索引.

向量索引支持两种模式:
  - 'whole-doc': 每个 doc 一条向量, 编码 title+headings+body[:2000].
                 没有 Doc2Query 扩展时的 fallback, 保留原 Phase 2 行为.
  - 'doc2query': 每个 chunk 一条向量, 编码 chunk_text + 分配到的 LLM 生成 query.
                 检索时 chunk-level 余弦, 然后按 doc_id max-pool.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from threading import RLock

import numpy as np
from rank_bm25 import BM25Okapi

from app import embeddings
from app.config import (
    DATA_DIR,
    DOC2QUERY_BLEND_ALPHA,
    DOC2QUERY_BLEND_BETA,
    DOC2QUERY_BLEND_GAMMA,
    DOC2QUERY_PER_CHUNK,
    EXPANSIONS_DIR,
    doc2query_available,
)
from app.embeddings import EmbeddingError
from app.ingest import Chunk, Document, ingest, tokenize_query
from app.vector_index import VectorIndex

logger = logging.getLogger(__name__)


_EMBED_INPUT_PREFIX_CHARS = 2000


@dataclass
class _IndexRow:
    """向量矩阵的一行对应的元信息.

    legacy 模式: row_id == doc_id, heading="", queries=[].
    doc2query 模式: row_id == chunk_id, 含 chunk heading 与分配 queries.
    """
    row_id: str
    doc_id: str
    heading: str = ""
    queries: list[str] = field(default_factory=list)


@dataclass
class VectorHit:
    doc: Document
    score: float
    matched_heading: str
    matched_queries: list[str]


def _whole_doc_input(doc: Document) -> str:
    headings = " / ".join(doc.headings) if doc.headings else ""
    body = doc.raw_text[:_EMBED_INPUT_PREFIX_CHARS]
    parts = [p for p in (doc.title, headings, body) if p]
    return "\n".join(parts)


def _chunk_input(chunk: Chunk, doc_title: str = "") -> str:
    """chunk 的 embed 输入: 把 doc title 作为前缀, 让每个 chunk 都携带 doc identity.

    没有 doc title 时退回 chunk_text-only (兼容旧逻辑/测试).
    带 queries 时追加"相关提问:" 段, 让 LLM 生成的口语 query 也参与 embed.
    """
    parts: list[str] = []
    if doc_title:
        parts.append(doc_title)
    parts.append(chunk.text)
    if chunk.queries:
        parts.append("相关提问:\n" + "\n".join(chunk.queries))
    return "\n".join(parts)


class _Store:
    def __init__(self) -> None:
        self._lock = RLock()
        self._docs: dict[str, Document] = {}
        self._bm25: BM25Okapi | None = None              # Phase 1 BM25, 只看原文 (replication 测例的红线)
        self._bm25_extended: BM25Okapi | None = None     # doc2query 模式额外加 LLM 生成的 query token
        self._ordered_ids: list[str] = []
        self._vector_index = VectorIndex()             # 主索引: chunks (doc2query 模式) 或 docs (whole-doc 模式)
        self._doc_vector_index = VectorIndex()         # doc2query 模式下额外的 doc-level 索引, 用于 score blend
        self._row_meta: dict[str, _IndexRow] = {}
        self.embedding_ready = False
        self.doc2query_mode = False
        self._embedding_last_error: str = ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def put(self, doc_id: str, html: str) -> Document:
        """v1/v2 共用的单文档入库. 走 legacy whole-doc embedding.

        热更新场景下 Doc2Query 扩展不会即时生成, 维持 demo 简单性.
        """
        with self._lock:
            doc = ingest(doc_id, html)
            self._docs[doc_id] = doc
            self._rebuild_keyword_index()
            self._try_embed_one_doc(doc)
            return doc

    def get(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def all_ids(self) -> list[str]:
        with self._lock:
            return list(self._ordered_ids)

    def embedding_status(self) -> dict:
        return {
            "ready": self.embedding_ready,
            "mode": "doc2query" if self.doc2query_mode else "whole-doc",
            "docs": len(self._docs),
            "vectors": self._vector_index.size(),
            # indexed 保留为旧别名: whole-doc 模式下等于 docs, doc2query 模式下等于 chunks
            "indexed": self._vector_index.size(),
            "last_error": self._embedding_last_error or None,
        }

    def search(self, query: str, top_k: int = 50) -> list[tuple[Document, float]]:
        """BM25 关键词检索 (Phase 1)."""
        with self._lock:
            if self._bm25 is None or not query:
                return []
            q_tokens = tokenize_query(query)
            if not q_tokens:
                return []
            scores = self._bm25.get_scores(q_tokens)
            hits = [
                (self._docs[self._ordered_ids[i]], float(scores[i]))
                for i in range(len(scores))
                if scores[i] > 0
            ]
            hits.sort(key=lambda x: x[1], reverse=True)
            return hits[:top_k]

    def vector_search(
        self, query: str, top_k: int = 5, min_score: float = 0.25
    ) -> list[VectorHit]:
        """语义检索.

        doc2query 模式: final = alpha*chunk_max + beta*doc_cos + gamma*bm25_norm
            - chunk 抓局部场景 (LLM 生成的口语 query 让 chunk 捕到通俗词)
            - doc 抓全局主题 (whole-doc embedding 防止单个 chunk 把整篇拉偏)
            - bm25 抓字面稀词 (例: "黑客" 在 sop-005 出现 4 次, sop-010 出现 0 次)
        whole-doc 模式: 退回单层余弦.
        """
        with self._lock:
            if not query.strip():
                return []
            if not self.embedding_ready:
                raise EmbeddingError(
                    self._embedding_last_error or "embedding index not initialized"
                )
            q_vec = embeddings.client.embed([query])[0]
            chunk_best = self._compute_chunk_best(q_vec)
            ranked = self._rank_blended(query, q_vec, chunk_best, min_score)
            return [
                VectorHit(
                    doc=self._docs[doc_id],
                    score=score,
                    matched_heading=row.heading,
                    matched_queries=row.queries,
                )
                for doc_id, score, row in ranked[:top_k]
            ]

    def _compute_chunk_best(
        self, q_vec
    ) -> dict[str, tuple[float, _IndexRow]]:
        raw_hits = self._vector_index.search(
            q_vec, top_k=self._vector_index.size(), min_score=0.0
        )
        chunk_best: dict[str, tuple[float, _IndexRow]] = {}
        for row_id, score in raw_hits:
            row = self._row_meta.get(row_id)
            if row is None:
                continue
            cur = chunk_best.get(row.doc_id)
            if cur is None or score > cur[0]:
                chunk_best[row.doc_id] = (score, row)
        return chunk_best

    def _doc_score_map(self, q_vec) -> dict[str, float]:
        if not (self.doc2query_mode and self._doc_vector_index.size()):
            return {}
        doc_hits = self._doc_vector_index.search(
            q_vec, top_k=self._doc_vector_index.size(), min_score=0.0
        )
        return dict(doc_hits)

    def _bm25_score_map(self, query: str) -> dict[str, float]:
        """blend 时用 extended BM25 (含 expansion query token); 与 Phase 1 隔离."""
        if not (self.doc2query_mode and self._bm25_extended is not None):
            return {}
        q_tokens = tokenize_query(query)
        if not q_tokens:
            return {}
        scores = self._bm25_extended.get_scores(q_tokens)
        peak = float(max(scores)) if len(scores) else 0.0
        if peak <= 0:
            return {}
        return {
            self._ordered_ids[i]: float(scores[i]) / peak
            for i in range(len(scores))
            if scores[i] > 0
        }

    def _rank_blended(
        self,
        query: str,
        q_vec,
        chunk_best: dict[str, tuple[float, _IndexRow]],
        min_score: float,
    ) -> list[tuple[str, float, _IndexRow]]:
        doc_scores = self._doc_score_map(q_vec)
        bm25_scores = self._bm25_score_map(query)
        ranked: list[tuple[str, float, _IndexRow]] = []
        for doc_id, (chunk_score, row) in chunk_best.items():
            if self.doc2query_mode:
                blended = (
                    DOC2QUERY_BLEND_ALPHA * chunk_score
                    + DOC2QUERY_BLEND_BETA * doc_scores.get(doc_id, 0.0)
                    + DOC2QUERY_BLEND_GAMMA * bm25_scores.get(doc_id, 0.0)
                )
            else:
                blended = chunk_score
            if blended < min_score:
                continue
            ranked.append((doc_id, blended, row))
        ranked.sort(key=lambda x: -x[1])
        return ranked

    def bootstrap_from_data_dir(self, use_doc2query: bool | None = None) -> int:
        """启动批量摄入.

        use_doc2query=None -> 自动检测 expansions/ 目录;
        True/False 显式覆盖, 主要用于 ablation 对比.
        """
        if use_doc2query is None:
            use_doc2query = doc2query_available()
        with self._lock:
            paths = sorted(DATA_DIR.glob("sop-*.html"))
            for path in paths:
                doc = ingest(path.stem, path.read_text(encoding="utf-8"))
                self._docs[doc.id] = doc
            self._rebuild_keyword_index()
            if use_doc2query:
                self._bootstrap_doc2query()
            else:
                self._bootstrap_whole_doc()
            return len(paths)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _rebuild_keyword_index(self) -> None:
        self._ordered_ids = sorted(self._docs.keys())
        corpus = [self._docs[i].tokens for i in self._ordered_ids]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def _reset_vector_state(self) -> None:
        self._vector_index = VectorIndex()
        self._doc_vector_index = VectorIndex()
        self._bm25_extended = None
        self._row_meta = {}
        self.embedding_ready = False
        self.doc2query_mode = False
        self._embedding_last_error = ""

    # ---- whole-doc (legacy) -----------------------------------------
    def _try_embed_one_doc(self, doc: Document) -> None:
        try:
            mat = embeddings.client.embed([_whole_doc_input(doc)])
        except EmbeddingError as exc:
            self._embedding_last_error = str(exc)
            logger.warning("embedding skipped for %s: %s", doc.id, exc)
            return
        self._vector_index.upsert(doc.id, mat[0])
        self._row_meta[doc.id] = _IndexRow(row_id=doc.id, doc_id=doc.id)
        self.embedding_ready = True
        self._embedding_last_error = ""

    def _bootstrap_whole_doc(self) -> None:
        self._reset_vector_state()
        if not self._docs:
            return
        ids = sorted(self._docs.keys())
        inputs = [_whole_doc_input(self._docs[i]) for i in ids]
        try:
            mat = embeddings.client.embed(inputs)
        except EmbeddingError as exc:
            self._embedding_last_error = str(exc)
            logger.warning("whole-doc bootstrap failed: %s", exc)
            return
        self._vector_index.replace_all(ids, mat)
        for d in ids:
            self._row_meta[d] = _IndexRow(row_id=d, doc_id=d)
        self.embedding_ready = True
        self.doc2query_mode = False
        self._embedding_last_error = ""

    # ---- doc2query (chunk-level) ------------------------------------
    def _load_expansions(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for path in EXPANSIONS_DIR.glob("*.json"):
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
                queries = obj.get("queries", [])
                if queries:
                    out[path.stem] = [str(q) for q in queries]
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("skip bad expansion %s: %s", path.name, exc)
        return out

    def _bootstrap_doc2query(self) -> None:
        self._reset_vector_state()
        expansions = self._load_expansions()
        if not expansions:
            logger.warning("doc2query mode requested but no expansions found; falling back")
            self._bootstrap_whole_doc()
            return
        try:
            self._assign_queries_to_chunks(expansions)
            self._embed_chunks()
            self._embed_doc_level()
        except EmbeddingError as exc:
            self._embedding_last_error = str(exc)
            logger.warning("doc2query bootstrap failed: %s", exc)
            return
        self._build_extended_bm25(expansions)
        self.embedding_ready = True
        self.doc2query_mode = True
        self._embedding_last_error = ""

    def _build_extended_bm25(self, expansions: dict[str, list[str]]) -> None:
        """corpus = 原文 tokens + 该 doc 所有 expansion query 的 tokens.

        让 BM25 也能匹配 LLM 生成的口语词 ("服务器挂了"、"黑客攻击" 等),
        但 Phase 1 用的 self._bm25 不变, 保持 q=replication 返空的红线.
        """
        ids = sorted(self._docs.keys())
        corpus = []
        for doc_id in ids:
            tokens = list(self._docs[doc_id].tokens)
            for q in expansions.get(doc_id, []):
                tokens.extend(tokenize_query(q))
            corpus.append(tokens)
        self._bm25_extended = BM25Okapi(corpus) if corpus else None

    def _embed_doc_level(self) -> None:
        """为 score blend 准备 doc-level 向量 (与 whole-doc 模式同一编码输入)."""
        ids = sorted(self._docs.keys())
        if not ids:
            return
        inputs = [_whole_doc_input(self._docs[i]) for i in ids]
        mat = embeddings.client.embed(inputs)
        self._doc_vector_index.replace_all(ids, mat)

    def _collect_assignment_inputs(
        self, expansions: dict[str, list[str]]
    ) -> tuple[list[str], list[tuple[str, str]]]:
        """拼接所有 (queries + chunk headings) 文本, 同步记录每行的 (doc_id, kind)."""
        inputs: list[str] = []
        slots: list[tuple[str, str]] = []
        for doc_id in sorted(self._docs.keys()):
            queries = expansions.get(doc_id, [])
            if not queries:
                continue
            for q in queries:
                inputs.append(q)
                slots.append((doc_id, "q"))
            for chunk in self._docs[doc_id].chunks:
                inputs.append(chunk.heading)
                slots.append((doc_id, "h"))
        return inputs, slots

    @staticmethod
    def _bucket_vecs(vecs, slots):
        qvs: dict[str, list[np.ndarray]] = {}
        hvs: dict[str, list[np.ndarray]] = {}
        for vec, (doc_id, kind) in zip(vecs, slots):
            target = qvs if kind == "q" else hvs
            target.setdefault(doc_id, []).append(vec)
        return qvs, hvs

    def _assign_queries_to_chunks(self, expansions: dict[str, list[str]]) -> None:
        """对每个 doc, 用 bge-m3 把 query 和 chunk headings 一起 embed,
        然后给每个 chunk 挑 cosine 最高的 N 条 query.
        所有 doc 拼成一个大 batch 减少 HTTP 次数.
        """
        inputs, slots = self._collect_assignment_inputs(expansions)
        if not inputs:
            return
        vecs = embeddings.client.embed(inputs)
        qvs_by_doc, hvs_by_doc = self._bucket_vecs(vecs, slots)
        for doc_id, doc in self._docs.items():
            queries = expansions.get(doc_id, [])
            qvs = qvs_by_doc.get(doc_id, [])
            hvs = hvs_by_doc.get(doc_id, [])
            if not (queries and qvs and hvs):
                continue
            q_mat = np.stack(qvs)
            for chunk, h_vec in zip(doc.chunks, hvs):
                sims = q_mat @ h_vec
                top_idx = np.argsort(-sims)[:DOC2QUERY_PER_CHUNK]
                chunk.queries = [queries[i] for i in top_idx]

    def _embed_chunks(self) -> None:
        chunks: list[Chunk] = []
        doc_titles: list[str] = []
        for doc_id in sorted(self._docs.keys()):
            title = self._docs[doc_id].title
            for c in self._docs[doc_id].chunks:
                chunks.append(c)
                doc_titles.append(title)
        if not chunks:
            return
        inputs = [_chunk_input(c, t) for c, t in zip(chunks, doc_titles)]
        mat = embeddings.client.embed(inputs)
        row_ids = [c.chunk_id for c in chunks]
        self._vector_index.replace_all(row_ids, mat)
        for c in chunks:
            self._row_meta[c.chunk_id] = _IndexRow(
                row_id=c.chunk_id,
                doc_id=c.doc_id,
                heading=c.heading,
                queries=list(c.queries),
            )


store = _Store()


def make_snippet(doc: Document, query: str, width: int = 40) -> str:
    """在原文中找 query 任一 token 的首次出现位置, 左右各取 width 字符."""
    q_tokens = tokenize_query(query)
    if not q_tokens:
        return doc.raw_text[: width * 2]

    lower = doc.raw_text.lower()
    best_pos = -1
    best_token = ""
    for tok in q_tokens:
        pos = lower.find(tok)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos
            best_token = tok
    if best_pos == -1:
        return doc.raw_text[: width * 2]

    start = max(0, best_pos - width)
    end = min(len(doc.raw_text), best_pos + len(best_token) + width)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(doc.raw_text) else ""
    return prefix + doc.raw_text[start:end] + suffix
