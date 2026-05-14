"""Moonshot (Kimi) OpenAI 兼容 chat completions 客户端.

只暴露一个高阶函数 generate_doc_queries(text) -> list[str],
内部 JSON mode + 2 次重试. 同样不引 openai SDK, 用 httpx 直发.
"""
from __future__ import annotations

import json
import time

import httpx

from app.config import (
    MOONSHOT_API_KEY,
    MOONSHOT_BASE_URL,
    MOONSHOT_MODEL,
    MOONSHOT_TIMEOUT_SEC,
)


class LLMError(RuntimeError):
    pass


def _normalized_temperature(value: float) -> float:
    """Moonshot 不同模型对 temperature 的约束不同.

    kimi-k2.x 当前仅接受 1, 其余模型保持调用方给定值.
    """
    if MOONSHOT_MODEL.startswith("kimi-k2"):
        return 1.0
    return value


DOC2QUERY_SYSTEM_PROMPT = (
    "你是一个 on-call SRE 系统的索引扩展助手. "
    "你的任务是为一份 SOP 文档生成用户在故障时会用的口语化检索 query."
)


DOC2QUERY_USER_TEMPLATE = """你是 on-call SRE. 下面是一份 SOP 文档:

--- SOP 开始 ---
标题: {title}

{body}
--- SOP 结束 ---

请生成 {n} 条用户在生产故障时会用来检索这份 SOP 的口语化提问. 要求:

1. 覆盖该 SOP 的所有章节 (h2/h3 标题).
2. 必须混合三种风格 (每种至少 2 条):
   - 完全口语: 例如 "服务器挂了"、"用户打不开网站"、"页面白屏"
   - 半技术: 例如 "k8s 节点不行了"、"OOM 了"、"主从延迟超 30 秒"
   - 用户视角: 例如 "下单一直转圈"、"刷不出来"
3. 其中至少 1 条要使用**贴合本文档主题的最通俗短句**, 例如:
   - 后端/SRE/基础设施文档: "服务器挂了"、"整个集群宕机"
   - 安全文档: "服务器被黑客攻击"、"系统被入侵"
   - 前端/CDN: "用户打不开网站"、"页面白屏"
   - 数据库: "数据库炸了"、"主从断了"
   **重要**: 不要把"黑客攻击"塞进数据库 SOP, 不要把"宕机"塞进前端 SOP.
   只在对应主题的文档里用对应的通俗词.
4. 每条 5-25 字, 不要直接复用 SOP 里的章节标题原文.
5. 严格输出 JSON 对象, 形如 {{"queries": ["query1", "query2", ...]}}.
6. 不要任何额外文字、不要 markdown 包裹.

请直接输出 JSON:"""


def _post_chat(payload: dict) -> dict:
    """底层: 发 POST /chat/completions, 返回原始 JSON dict."""
    if not MOONSHOT_API_KEY:
        raise LLMError(
            "MOONSHOT_API_KEY is empty. Set env var or edit app/config.py."
        )
    api_key = MOONSHOT_API_KEY.strip()
    try:
        api_key.encode("ascii")
    except UnicodeEncodeError as exc:
        raise LLMError(
            "MOONSHOT_API_KEY contains non-ASCII characters. "
            "Re-enter the key using plain ASCII characters only."
        ) from exc
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        with httpx.Client(timeout=MOONSHOT_TIMEOUT_SEC) as cli:
            resp = cli.post(
                f"{MOONSHOT_BASE_URL.rstrip('/')}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        status = None
        body = ""
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            body = exc.response.text[:600]
        detail = f"status={status}; body={body}" if status is not None else str(exc)
        raise LLMError(f"moonshot HTTP error: {detail}") from exc
    try:
        return resp.json()
    except json.JSONDecodeError as exc:
        raise LLMError(f"non-JSON response: {resp.text[:300]}") from exc


def _chat_completions(messages: list[dict], json_mode: bool = True) -> str:
    payload = {
        "model": MOONSHOT_MODEL,
        "messages": messages,
        "temperature": _normalized_temperature(0.3),
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    body = _post_chat(payload)
    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise LLMError(f"unexpected moonshot response shape: {body}") from exc


def chat_with_tools(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.3,
    max_tokens: int = 1500,
) -> dict:
    """OpenAI 兼容的 tool-call 调用. 返回 assistant message dict, 形如:
        {"role": "assistant", "content": "...", "tool_calls": [...]?}
    """
    payload = {
        "model": MOONSHOT_MODEL,
        "messages": messages,
        "temperature": _normalized_temperature(temperature),
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    body = _post_chat(payload)
    try:
        return body["choices"][0]["message"]
    except (KeyError, IndexError) as exc:
        raise LLMError(f"unexpected moonshot response shape: {body}") from exc


def generate_doc_queries(title: str, body: str, n: int = 10) -> list[str]:
    """生成 n 条口语化 query. 失败重试 2 次, 共 3 次尝试."""
    user_msg = DOC2QUERY_USER_TEMPLATE.format(title=title, body=body, n=n)
    messages = [
        {"role": "system", "content": DOC2QUERY_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    last_err = None
    for attempt in range(3):
        try:
            raw = _chat_completions(messages, json_mode=True)
            obj = json.loads(raw)
            queries = obj.get("queries")
            if not isinstance(queries, list) or not queries:
                raise LLMError(f"missing 'queries' array in: {raw[:200]}")
            queries = [str(q).strip() for q in queries if str(q).strip()]
            if len(queries) < max(1, n // 2):
                raise LLMError(f"got only {len(queries)} queries, expected ~{n}")
            return queries[:n]
        except (json.JSONDecodeError, LLMError) as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    raise LLMError(f"doc2query failed after 3 attempts: {last_err}")


def estimate_tokens(text: str) -> int:
    """非常粗的 token 估算. 中文按字符算, 英文/数字按 0.25 比例.
    用于成本预估, 不需要精确."""
    cjk = sum(1 for c in text if "一" <= c <= "鿿")
    other = len(text) - cjk
    return cjk + max(1, other // 4)
