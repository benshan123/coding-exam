from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.config import TEMPLATES_DIR
from app.embeddings import EmbeddingError
from app.store import make_snippet, store

router = APIRouter(prefix="/v2")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class V2SearchHit(BaseModel):
    id: str
    title: str
    snippet: str
    score: float
    matched_heading: str = ""        # chunk 模式下命中的 h2/h3 标题
    matched_queries: list[str] = []  # 命中 chunk 关联的 LLM 扩展 query


class V2SearchResponse(BaseModel):
    query: str
    mode: str
    results: list[V2SearchHit]


@router.get(
    "/search",
    responses={503: {"description": "Embedding backend (vLLM bge-m3) unavailable"}},
)
def search(q: str = "") -> V2SearchResponse:
    if not q:
        return V2SearchResponse(query=q, mode=_mode(), results=[])
    try:
        hits = store.vector_search(q, top_k=5, min_score=0.25)
    except EmbeddingError as exc:
        raise HTTPException(
            status_code=503, detail=f"embedding service unavailable: {exc}"
        )

    results = [
        V2SearchHit(
            id=hit.doc.id,
            title=hit.doc.title,
            snippet=make_snippet(hit.doc, q),
            score=round(hit.score, 4),
            matched_heading=hit.matched_heading,
            matched_queries=hit.matched_queries,
        )
        for hit in hits
    ]
    return V2SearchResponse(query=q, mode=_mode(), results=results)


@router.get("/health")
def health() -> dict:
    return store.embedding_status()


@router.get("", response_class=HTMLResponse)
def search_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        "v2.html",
        {
            "request": request,
            "phase": "v2",
            "title": f"语义检索 (Phase 2) — {_mode()}",
        },
    )


def _mode() -> str:
    return "doc2query" if store.doc2query_mode else "whole-doc"
