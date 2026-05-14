from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.config import TEMPLATES_DIR
from app.store import make_snippet, store

router = APIRouter(prefix="/v1")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class DocumentIn(BaseModel):
    id: str
    html: str


class DocumentOut(BaseModel):
    id: str
    title: str


class SearchHit(BaseModel):
    id: str
    title: str
    snippet: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: list[SearchHit]


@router.post("/documents", status_code=201, response_model=DocumentOut)
def upload_document(payload: DocumentIn) -> DocumentOut:
    doc = store.put(payload.id, payload.html)
    return DocumentOut(id=doc.id, title=doc.title)


@router.get("/search", response_model=SearchResponse)
def search(q: str = "") -> SearchResponse:
    hits = store.search(q)
    results = [
        SearchHit(
            id=doc.id,
            title=doc.title,
            snippet=make_snippet(doc, q),
            score=round(score, 4),
        )
        for doc, score in hits
    ]
    return SearchResponse(query=q, results=results)


@router.get("", response_class=HTMLResponse)
def search_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        "v1.html",
        {"request": request, "phase": "v1", "title": "关键词检索 (Phase 1)"},
    )
