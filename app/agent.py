"""Phase 3 Agent: 隐式 RAG 前置 + readFile 工具 loop.

方案 B (plan.md §7):
  1. 用户消息进来后, 后端先用 store.vector_search 拿 top-K 候选 SOP
  2. 把候选 (fname + title + 简要 snippet) 作为 system message 注入对话
  3. Agent (Kimi) 看候选 -> 决定调 readFile(fname) -> 拿全文 -> 综合回答
  4. 工具仅 readFile, 禁列目录, 禁通配 (按 fname 精确读取)
  5. 整个过程通过 SSE 事件流式推给前端
"""
from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from app import llm
from app.config import (
    AGENT_CANDIDATE_TOP_K,
    AGENT_HISTORY_TRIM,
    AGENT_MAX_TURNS,
    AGENT_TOOL_MAX_CHARS,
    DATA_DIR,
)
from app.embeddings import EmbeddingError
from app.store import store

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tool definition (OpenAI 兼容)
# ---------------------------------------------------------------------------
READFILE_TOOL = {
    "type": "function",
    "function": {
        "name": "readFile",
        "description": (
            "读取 data/ 目录下指定 SOP 文件的完整可见文本. "
            "只能按精确文件名读取, 不支持通配符、不支持列目录. "
            "返回的是经过 HTML 解析的纯文本 (已剥掉 <script>/<style>), "
            "比直接读 HTML 节省 token. "
            "fname 形如 'sop-001.html'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "fname": {
                    "type": "string",
                    "description": "SOP 文件名, 必须精确, 例如 sop-001.html",
                }
            },
            "required": ["fname"],
        },
    },
}


SYSTEM_PROMPT = (
    "你是一个 On-Call 助手 Agent. 你的任务是基于公司内部 SOP 文档, "
    "回答工程师在生产故障时提出的问题.\n\n"
    "**强制工作流程 (不可跳过任何一步):**\n"
    "1. 每次用户提问, 系统会同时给你一份'候选 SOP 列表'.\n"
    "2. **你必须先用 readFile(fname) 至少读取候选列表里 1 个 SOP**, 然后再基于其内容回答.\n"
    "   即使你已经知道答案, 也必须先调用 readFile 拿到本公司的 SOP 原文, 因为不同公司的处理流程不同.\n"
    "3. 如果一个 SOP 不够回答用户问题 (例如 P0 流程需要跨部门), 连续调用多次 readFile 读多个文件.\n"
    "4. 综合 readFile 返回的内容, 用简洁分点的方式给出可执行步骤; 末尾用 [Ref: sop-XXX.html] 形式列出引用.\n"
    "5. 禁止编造文件名 — 候选列表里没有的 fname 不要去读.\n"
    "6. 如果候选列表为空或全部不相关, 直接说'未找到对应 SOP', 然后用通用常识简短回答.\n"
    "7. 回答简洁、分点、可执行; 不要复述 SOP 全文."
)


# ---------------------------------------------------------------------------
# 工具实现: readFile
# ---------------------------------------------------------------------------
_FNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_\-]+\.(html|md|txt|json)$")


@dataclass
class ToolResult:
    ok: bool
    fname: str
    text: str
    chars: int
    error: str | None = None


def read_file(fname: str) -> ToolResult:
    """安全实现: 白名单文件名 + 路径穿越检查 + 长度截断.

    优先返回 store 里 SOP 的已解析可见文本 (省 token);
    其他 data/ 下文件 (例如未来加的 manifest) 走原始读取.
    """
    if not isinstance(fname, str) or not _FNAME_PATTERN.match(fname or ""):
        return ToolResult(False, fname or "", f"ERROR: invalid fname '{fname}'", 0, "invalid")

    try:
        target = (DATA_DIR / fname).resolve()
        target.relative_to(DATA_DIR.resolve())
    except (ValueError, OSError):
        return ToolResult(False, fname, "ERROR: path traversal denied", 0, "invalid")

    if not target.exists() or not target.is_file():
        return ToolResult(False, fname, f"ERROR: file '{fname}' not found", 0, "not_found")

    if fname.startswith("sop-") and fname.endswith(".html"):
        doc = store.get(fname[:-5])
        if doc is not None:
            text = doc.raw_text
            truncated = text[:AGENT_TOOL_MAX_CHARS]
            return ToolResult(True, fname, truncated, len(text))

    try:
        text = Path(target).read_text(encoding="utf-8")
    except OSError as exc:
        return ToolResult(False, fname, f"ERROR: read failed: {exc}", 0, "io")
    return ToolResult(True, fname, text[:AGENT_TOOL_MAX_CHARS], len(text))


# ---------------------------------------------------------------------------
# 会话状态 (单进程内存)
# ---------------------------------------------------------------------------
_sessions: dict[str, list[dict]] = {}
_sessions_lock = threading.Lock()


def get_history(session_id: str) -> list[dict]:
    with _sessions_lock:
        return list(_sessions.get(session_id, []))


def append_turn(session_id: str, user_msg: str, assistant_msg: str) -> None:
    with _sessions_lock:
        hist = _sessions.setdefault(session_id, [])
        hist.append({"role": "user", "content": user_msg})
        hist.append({"role": "assistant", "content": assistant_msg})
        if len(hist) > AGENT_HISTORY_TRIM * 2:
            del hist[: len(hist) - AGENT_HISTORY_TRIM * 2]


def reset_session(session_id: str) -> None:
    with _sessions_lock:
        _sessions.pop(session_id, None)


# ---------------------------------------------------------------------------
# Retrieval -> 候选注入
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    fname: str
    doc_id: str
    title: str
    matched_heading: str
    score: float


def retrieve_candidates(query: str, top_k: int = AGENT_CANDIDATE_TOP_K) -> list[Candidate]:
    try:
        hits = store.vector_search(query, top_k=top_k, min_score=0.20)
    except EmbeddingError as exc:
        logger.warning("candidate retrieval failed: %s", exc)
        return []
    return [
        Candidate(
            fname=f"{h.doc.id}.html",
            doc_id=h.doc.id,
            title=h.doc.title,
            matched_heading=h.matched_heading,
            score=round(h.score, 4),
        )
        for h in hits
    ]


def format_candidates_message(candidates: list[Candidate]) -> str:
    if not candidates:
        return "(本轮未检索到相关 SOP. 你可以基于常识简短回答, 并明确说'未找到对应 SOP'.)"
    lines = ["下列 SOP 文件可能与用户问题相关 (按相关度降序):"]
    for i, c in enumerate(candidates, 1):
        head = f" — 命中段: {c.matched_heading}" if c.matched_heading else ""
        lines.append(f"{i}. {c.fname}  [{c.title}]{head}  (score={c.score})")
    lines.append("\n请用 readFile(fname) 读你需要的文件后再回答.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------
def _safe_parse_args(raw: str) -> dict:
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}


def _build_initial_messages(
    user_msg: str, history: list[dict], candidates: list[Candidate]
) -> list[dict]:
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": format_candidates_message(candidates)},
    ]
    messages.extend(history)
    messages.append({"role": "user", "content": user_msg})
    return messages


def _handle_tool_calls(
    assistant_msg: dict, messages: list[dict]
) -> Iterator[dict]:
    """执行所有 tool_calls, 把结果 append 回 messages, yield SSE 事件."""
    messages.append(assistant_msg)
    for tc in assistant_msg.get("tool_calls", []):
        tc_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"
        fn = tc.get("function", {})
        name = fn.get("name", "")
        args = _safe_parse_args(fn.get("arguments", "{}"))
        fname = str(args.get("fname", ""))
        yield {
            "event": "tool_call",
            "data": {"id": tc_id, "name": name, "fname": fname},
        }
        if name != "readFile":
            result = ToolResult(False, fname, f"ERROR: unknown tool '{name}'", 0, "unknown_tool")
        else:
            result = read_file(fname)
        yield {
            "event": "tool_result",
            "data": {
                "id": tc_id,
                "fname": result.fname,
                "ok": result.ok,
                "chars": result.chars,
                "preview": result.text[:200],
                "error": result.error,
            },
        }
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": name or "readFile",
                "content": result.text,
            }
        )


def _fallback_to_server_side_read(
    session_id: str,
    user_msg: str,
    messages: list[dict],
    candidates: list[Candidate],
) -> Iterator[dict]:
    """当上游模型不接受 tool-calling payload 时, 服务器侧预读候选 SOP 后改用普通回答.

    仍然向前端暴露 tool_call/tool_result 事件, 保持调试面板可用.
    """
    preloaded_blocks: list[str] = []
    chosen = candidates[:2]
    for c in chosen:
        tc_id = f"call_{uuid.uuid4().hex[:8]}"
        yield {
            "event": "tool_call",
            "data": {"id": tc_id, "name": "readFile", "fname": c.fname},
        }
        result = read_file(c.fname)
        yield {
            "event": "tool_result",
            "data": {
                "id": tc_id,
                "fname": result.fname,
                "ok": result.ok,
                "chars": result.chars,
                "preview": result.text[:200],
                "error": result.error,
            },
        }
        if result.ok:
            preloaded_blocks.append(f"文件: {c.fname}\n标题: {c.title}\n内容:\n{result.text}")

    if not preloaded_blocks:
        final_content = "未找到可读取的相关 SOP，无法基于内部文档作答。"
        yield {"event": "token", "data": {"text": final_content}}
        yield {"event": "done", "data": {}}
        append_turn(session_id, user_msg, final_content)
        return

    messages.append(
        {
            "role": "system",
            "content": (
                "上游模型当前不接受 tool-calling 请求, 系统已为你预读候选 SOP。"
                "请严格基于以下文件内容回答, 不要再调用工具。\n\n"
                + "\n\n".join(preloaded_blocks)
            ),
        }
    )
    try:
        assistant_msg = llm.chat_with_tools(messages, tools=None)
        final_content = (assistant_msg.get("content") or "(无法生成回答)").strip()
    except llm.LLMError as exc:
        yield {
            "event": "error",
            "data": {"message": f"LLM error during server-side fallback: {exc}"},
        }
        return

    yield {"event": "token", "data": {"text": final_content}}
    yield {"event": "done", "data": {}}
    append_turn(session_id, user_msg, final_content)


def _should_fallback_to_server_side_read(exc: llm.LLMError, tools: list[dict] | None) -> bool:
    msg = str(exc).lower()
    if not tools:
        return False
    return "status=400" in msg or "tool" in msg or "function" in msg


def agent_chat(session_id: str, user_msg: str) -> Iterator[dict]:
    """生成器, yield SSE 事件 dict.

    事件类型:
      candidate    -> 检索候选列表
      tool_call    -> Agent 决定调一个工具
      tool_result  -> 工具返回, 含 preview
      token        -> 最终 assistant 回答 (一次性 dump, 非 token 流)
      done         -> 本轮结束
      error        -> 异常
    """
    if not user_msg.strip():
        yield {"event": "error", "data": {"message": "empty user message"}}
        return

    candidates = retrieve_candidates(user_msg)
    yield {
        "event": "candidate",
        "data": {
            "candidates": [
                {
                    "fname": c.fname,
                    "title": c.title,
                    "matched_heading": c.matched_heading,
                    "score": c.score,
                }
                for c in candidates
            ]
        },
    }

    history = get_history(session_id)
    messages = _build_initial_messages(user_msg, history, candidates)

    final_content: str | None = None
    for _ in range(AGENT_MAX_TURNS):
        try:
            assistant_msg = llm.chat_with_tools(messages, tools=[READFILE_TOOL])
        except llm.LLMError as exc:
            if _should_fallback_to_server_side_read(exc, tools=[READFILE_TOOL]):
                yield from _fallback_to_server_side_read(
                    session_id=session_id,
                    user_msg=user_msg,
                    messages=messages,
                    candidates=candidates,
                )
                return
            yield {"event": "error", "data": {"message": f"LLM error: {exc}"}}
            return

        if not assistant_msg.get("tool_calls"):
            final_content = (assistant_msg.get("content") or "").strip()
            messages.append(assistant_msg)
            break

        yield from _handle_tool_calls(assistant_msg, messages)

    if final_content is None:
        # 工具调用用满 5 轮还没收口, 强制再要一次最终回答
        messages.append(
            {
                "role": "system",
                "content": f"已达到工具调用上限 ({AGENT_MAX_TURNS} 轮), 请基于已读内容直接给出最终回答, 不要再调工具.",
            }
        )
        try:
            assistant_msg = llm.chat_with_tools(messages, tools=None)
            final_content = (assistant_msg.get("content") or "(无法生成回答)").strip()
        except llm.LLMError as exc:
            yield {"event": "error", "data": {"message": f"LLM error during finalize: {exc}"}}
            return

    yield {"event": "token", "data": {"text": final_content}}
    yield {"event": "done", "data": {}}
    append_turn(session_id, user_msg, final_content)
