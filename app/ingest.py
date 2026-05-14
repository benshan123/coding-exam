"""HTML -> 可见文本 -> tokens 的摄入流水线.

为 Phase 1 解决三个陷阱:
  1. <script>/<style> 内的词不进索引 (replication 返空)
  2. HTML 实体解码 (& 才能召回)
  3. 中文分词 + 大小写归一化 (故障 / OOM / CDN)
"""
from __future__ import annotations

from dataclasses import dataclass
import unicodedata

import jieba
from bs4 import BeautifulSoup, Comment


@dataclass
class Document:
    id: str
    title: str
    raw_text: str          # 可见文本原文，保留大小写，用于截 snippet
    tokens: list[str]      # 归一化后的 token 列表，用于 BM25
    headings: list[str]    # h1/h2/h3 标题序列，做 embedding 的强语义前缀
    chunks: list["Chunk"]  # 按 h2/h3 切分的 chunk 列表, 用于 v2 chunk 级检索


@dataclass
class Chunk:
    """SOP 的一段, 通常对应一个 h2 节或 h3 场景.

    queries 字段在 ingest 阶段为空; 由 store 加载 Doc2Query 扩展后填充.
    embedding 也由 store 阶段计算, 不在 Document 上.
    """
    chunk_id: str          # f"{doc_id}#{idx}"
    doc_id: str
    heading: str           # 章节标题 (如 "二、监控指标" 或 "三、常见故障处理 / 场景一：...")
    text: str              # 章节正文 (含标题)
    queries: list[str]     # 该 chunk 分配到的扩展 query (默认空)


# jieba 首次调用会做一次大词典加载，这里预热掉
jieba.initialize()


def _extract_visible(html: str) -> tuple[str, str, list[str]]:
    """返回 (title, visible_text, headings). visible_text 已 HTML 实体解码,
    且不包含 <script>/<style>/<noscript>/<template> 以及注释.
    headings 是按 DOM 顺序收集的 h1/h2/h3 文本, 用作 embedding 强信号."""
    soup = BeautifulSoup(html, "lxml")

    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    # 剥 script / style / noscript / template (replication 陷阱的关键)
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()

    # 剥 HTML 注释
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()

    body = soup.find("body")
    if body is None:
        body = soup

    headings: list[str] = []
    for h in body.find_all(["h1", "h2", "h3"]):
        text = h.get_text(strip=True)
        if text:
            headings.append(text)

    # get_text 自动做 HTML 实体解码: &amp; -> &, &period; -> .
    visible = body.get_text(separator=" ", strip=True)
    return title, visible, headings


def _normalize(text: str) -> str:
    # NFKC 把全角数字/字母/标点折叠成半角, 再转小写
    return unicodedata.normalize("NFKC", text).lower()


def _tokenize(text: str) -> list[str]:
    normalized = _normalize(text)
    # cut_for_search 会输出更细的子串, 利于召回 (例: "故障" 在长复合词里也能命中)
    raw = jieba.lcut_for_search(normalized)
    # 去掉纯空白 token; 单字符 token 保留 (& / 中文单字 / 数字都要能搜)
    return [t for t in raw if t and not t.isspace()]


def ingest(doc_id: str, html: str) -> Document:
    title, raw_text, headings = _extract_visible(html)
    tokens = _tokenize(title + " " + raw_text)
    chunks = _split_chunks(doc_id, html)
    return Document(
        id=doc_id,
        title=title,
        raw_text=raw_text,
        tokens=tokens,
        headings=headings,
        chunks=chunks,
    )


def _format_heading(h2: str, h3: str) -> str:
    if h2 and h3:
        return f"{h2} / {h3}"
    return h3 or h2 or "(开头)"


def _make_chunk(doc_id: str, idx: int, h2: str, h3: str, body: str) -> Chunk:
    heading = _format_heading(h2, h3)
    return Chunk(
        chunk_id=f"{doc_id}#{idx}",
        doc_id=doc_id,
        heading=heading,
        text=f"{heading}\n{body}",
        queries=[],
    )


def _strip_for_chunking(html: str):
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()
    for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
        comment.extract()
    return soup.find("main") or soup.find("body") or soup


def _split_chunks(doc_id: str, html: str) -> list[Chunk]:
    """按 h2 边界切分; 若 h2 内有 h3 (如'场景一：...'), 进一步按 h3 切."""
    main = _strip_for_chunking(html)
    chunks: list[Chunk] = []
    h2, h3 = "", ""
    buf: list[str] = []

    def emit():
        text = " ".join(buf).strip()
        if text:
            chunks.append(_make_chunk(doc_id, len(chunks), h2, h3, text))
        buf.clear()

    for elem in main.children:
        name = getattr(elem, "name", None)
        if name in {None, "h1", "header", "footer"}:
            continue
        if name == "h2":
            emit()
            h2, h3 = elem.get_text(strip=True), ""
        elif name == "h3":
            emit()
            h3 = elem.get_text(strip=True)
        else:
            t = elem.get_text(separator=" ", strip=True)
            if t:
                buf.append(t)
    emit()
    return chunks


def tokenize_query(q: str) -> list[str]:
    """查询侧使用同一套归一化, 但不切 search-mode 以减少噪声.

    对于纯符号 query (如 '&'), jieba 会返回该符号本身.
    """
    return _tokenize(q)
