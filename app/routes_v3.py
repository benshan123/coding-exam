"""Phase 3: On-Call 助手 Agent 对话接口.

POST /v3/chat   -> SSE 流, 推送 candidate/tool_call/tool_result/token/done 事件
GET  /v3        -> 对话页面 (消息流 + 工具调用 trace 面板)
GET  /v3/health -> Agent 配置健康检查
POST /v3/reset  -> 清空指定 session 历史
"""
from __future__ import annotations

import json
from typing import Iterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app import agent
from app.config import (
    AGENT_CANDIDATE_TOP_K,
    AGENT_MAX_TURNS,
    MOONSHOT_MODEL,
    TEMPLATES_DIR,
    llm_configured,
)

router = APIRouter(prefix="/v3")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=2000)


class ResetRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)


def _sse_format(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _stream(session_id: str, message: str) -> Iterator[bytes]:
    for evt in agent.agent_chat(session_id, message):
        yield _sse_format(evt["event"], evt["data"]).encode("utf-8")


@router.post(
    "/chat",
    responses={
        503: {"description": "LLM (Kimi) or embedding backend unavailable"},
    },
)
def chat(payload: ChatRequest) -> StreamingResponse:
    if not llm_configured():
        raise HTTPException(
            status_code=503,
            detail="MOONSHOT_API_KEY not set; cannot run Agent.",
        )
    headers = {
        "Cache-Control": "no-cache",
        # 关键: 防止 nginx / proxy 缓冲 SSE
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        _stream(payload.session_id, payload.message),
        media_type="text/event-stream",
        headers=headers,
    )


@router.post("/reset")
def reset(payload: ResetRequest) -> dict:
    agent.reset_session(payload.session_id)
    return {"ok": True, "session_id": payload.session_id}


@router.get("/health")
def health() -> dict:
    return {
        "llm_configured": llm_configured(),
        "model": MOONSHOT_MODEL,
        "max_turns": AGENT_MAX_TURNS,
        "candidate_top_k": AGENT_CANDIDATE_TOP_K,
        "approach": "B (implicit-RAG + readFile)",
    }


@router.get("", response_class=HTMLResponse)
def chat_page(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        "v3.html",
        {"request": request, "phase": "v3", "title": "On-Call Agent (Phase 3)"},
    )
